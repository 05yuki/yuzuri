"""Unit tests for tools/audit_results.py (2s dry-run plan diff, quick canary partial diff, and full-pass release gate)."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT_PATH = os.path.join(ROOT, "tools", "audit_results.py")
YUZURI_README = os.path.join(ROOT, "README.md")


def _load_audit():
    spec = importlib.util.spec_from_file_location("yuzuri_audit_results", AUDIT_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["yuzuri_audit_results"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestAuditResults(unittest.TestCase):
    def test_packed_speed(self):
        with tempfile.TemporaryDirectory() as old, tempfile.TemporaryDirectory() as new:
            def row(path, size, speed, long=None):
                with open(os.path.join(path, "serve.txt"), "w") as f:
                    f.write("test tp 1: hot 0, threads 8 on nodes [1], context 128")
                with open(os.path.join(path, "server.log"), "w") as f:
                    f.write(f"p12-linear: 3 layers, 30 MiB bf16 -> {size} MiB p12")
                with open(os.path.join(path, "check.json"), "w") as f:
                    json.dump({"model": "test", "pool": 128, "rows": {"decode": speed, "decode at 131072": long}}, f)
            row(old, 22, 80)
            for speed in (None, 79, 80, 81):
                row(new, 21, speed)
                self.assertEqual(self.ar._check_packed_speed(new, old) is None, speed == 81)

            row(old, 22, 80, 40)
            for long in (None, 39, 40, 41):
                row(new, 21, 81, long)
                self.assertEqual(self.ar._check_packed_speed(new, old) is None, long == 41)
            row(new, 21, 79, 39)
            for path, slots in ((old, 100), (new, 90)):
                with open(os.path.join(path, "server.log"), "a") as f:
                    f.write(f"\n[kt-mxfp4-cache] {slots} slots of 18.00 MiB (test)\n")
            issue = self.ar._check_packed_speed(new, old)
            for label in ("cache slots", "faster decode", "faster long decode"):
                self.assertIn(label, issue)
            with open(os.path.join(old, "serve.txt"), "w") as f:
                f.write("test tp 1: hot 0, threads 8 on nodes [0], context 128")
            self.assertIn("NUMA", self.ar._check_packed_speed(new, old))

    @classmethod
    def setUpClass(cls):
        cls.ar = _load_audit()

    def test_parses_real_yuzuri_readme_tp2_and_tp1_tables(self):
        rows = self.ar.parse_readme_tables(YUZURI_README)
        slugs = {r.slug for r in rows}
        for expected in (
            "qwen4-tp2",
            "fn-on",
            "fngguf-on",
            "fnbf-on",
            "gemma-on",
            "glm-on",
            "nemo-tp2",
            "nemo422-tp2",
            "qwen4-tp1",
            "fn1-on",
            "fngguf1-on",
            "fnbf1-on",
            "gemma1-on",
            "nemo-tp1",
        ):
            self.assertIn(expected, slugs)
        nemo422 = next(r for r in rows if r.slug == "nemo422-tp2")
        self.assertEqual(nemo422.pool, 1048576)
        self.assertIsNone(nemo422.prefill_131k)  # '—' in README

    def test_parses_dsv41_style_before_after_decode_and_nll_table(self):
        sample_md = """
# Recipe

| Config (`DeepSeek-V4.1-Flash-1214`) | RAM / Topology | Decode | 35K prefill | 131K prefill | 131K decode | Mean NLL | Qualification |
|---|---|---:|---:|---:|---:|---:|---|
| MXFP4 TP=2 | 512 GB, 2 sockets, 2× GPU | 61.9 / 61.9 tok/s | 3,576 tok/s | 3,887 tok/s | 43.1 tok/s | 0.6916 (`-0.0015`) | **all PASS** |
| GGUF IQ2_XXS 1-socket (128 GB) | 128 GB cgroup (8ch), 1× GPU | 39.6 / 32.2 tok/s | 2,234 tok/s | 1,882 tok/s | 24.6 tok/s | 0.9317 (`+0.0019`) | **all PASS** |
"""
        with tempfile.TemporaryDirectory() as tmp:
            rp = os.path.join(tmp, "README.md")
            with open(rp, "w", encoding="utf-8") as f:
                f.write(sample_md)
            rows = self.ar.parse_readme_tables(rp)
            self.assertEqual([r.slug for r in rows], ["v41-mxfp4-tp2", "v41-gguf-s1-128g"])
            self.assertAlmostEqual(rows[1].decode_cold, 39.6)
            self.assertAlmostEqual(rows[1].decode_primary, 32.2)
            self.assertAlmostEqual(rows[1].nll, 0.9317)

    def test_quick_canary_partial_audit_catches_throughput_pool_and_nll_regressions(self):
        baselines = [
            self.ar.BaselineRow(
                slug="fn1-on",
                section="TP=1",
                label="Flash-Next NVFP4 (TP=1)",
                fmt_or_topo="NVFP4",
                tp=1,
                pool=262144,
                decode_primary=48.0,
                decode_cold=None,
                prefill_35k=4040.0,
                prefill_131k=3898.0,
                long_decode=35.9,
                nll=1.5895,
            ),
            self.ar.BaselineRow(
                slug="nemo-tp1",
                section="TP=1",
                label="NemoChonk 95B (TP=1)",
                fmt_or_topo="MXFP4",
                tp=1,
                pool=1048576,
                decode_primary=78.4,
                decode_cold=None,
                prefill_35k=3179.0,
                prefill_131k=2773.0,
                long_decode=61.4,
                nll=1.5279,
            ),
        ]
        with tempfile.TemporaryDirectory() as pdir:
            # Only 1 canary row present (fn1-on): first passing, then regressed 131K & NLL
            r1 = os.path.join(pdir, "fn1-on")
            os.makedirs(r1)
            with open(os.path.join(r1, "check.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "pool": 262144,
                        "rows": {
                            "decode": 51.6,
                            "prefill 35000 #2": 3995.0,
                            "prefill 131072": 3840.0,
                            "decode at 131072": 39.8,
                        },
                        "errors": 0,
                    },
                    f,
                )
            with open(os.path.join(r1, "nll.out"), "w", encoding="utf-8") as f:
                f.write("scored 11496 tokens in 24 pieces, mean NLL 1.5902\n")

            ok_audits = self.ar.audit_pass_rows(baselines, pdir, allow_partial=True)
            self.assertEqual(len(ok_audits), 1)
            self.assertEqual(ok_audits[0].state, "PASS")

            # Requiring all rows fails because nemo-tp1 is missing
            full_audits = self.ar.audit_pass_rows(baselines, pdir, allow_partial=False)
            self.assertEqual([a.state for a in full_audits], ["PASS", "MISSING"])

            # Simulate QSA host-KV 131K regression (3898 -> 1774) + NLL drift
            with open(os.path.join(r1, "check.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "pool": 131072,  # pool shrank too!
                        "rows": {
                            "decode": 51.6,
                            "prefill 35000 #2": 3950.0,
                            "prefill 131072": 1774.0,
                            "decode at 131072": 39.8,
                        },
                        "errors": 0,
                    },
                    f,
                )
            with open(os.path.join(r1, "nll.out"), "w", encoding="utf-8") as f:
                f.write("scored 11496 tokens in 24 pieces, mean NLL 1.6200\n")

            bad_audits = self.ar.audit_pass_rows(baselines, pdir, allow_partial=True)
            self.assertEqual(bad_audits[0].state, "REGR")
            self.assertIn("Pool", bad_audits[0].reason)
            self.assertIn("131K prefill", bad_audits[0].reason)
            self.assertIn("NLL", bad_audits[0].reason)

    def test_2s_dry_run_plan_audit_catches_pool_shrink_and_stop(self):
        baselines = self.ar.parse_readme_tables(YUZURI_README)
        with tempfile.TemporaryDirectory() as pdir:
            with open(os.path.join(pdir, "nemo-tp1.json"), "w", encoding="utf-8") as f:
                json.dump({"context": 1048576, "tp": 1, "stop": None}, f)
            with open(os.path.join(pdir, "glm-on.json"), "w", encoding="utf-8") as f:
                json.dump({"context": 524288, "tp": 2, "stop": None}, f)

            audits = self.ar.audit_plan_dry_runs(baselines, pdir, allow_partial=True)
            by_slug = {a.slug: a for a in audits}
            self.assertEqual(by_slug["nemo-tp1"].state, "PASS")
            self.assertEqual(by_slug["glm-on"].state, "REGR")
            self.assertIn("Pool", by_slug["glm-on"].reason)

    def test_regrow_stall_regression_caught_even_when_decode_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = os.path.join(tmp, "ref")
            cur = os.path.join(tmp, "cur")
            os.makedirs(ref)
            os.makedirs(cur)
            for d, dec, ldec, p12, sl, rg in (
                (ref, 130.0, 91.4, 1508.5, 4185, 2349.0),
                (cur, 138.0, 91.7, 1429.5, 4499, 3034.0),
            ):
                with open(os.path.join(d, "check.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {"model": "/m", "pool": 1048576, "errors": 0, "rows": {"decode": dec, "decode at 131072": ldec}},
                        f,
                    )
                with open(os.path.join(d, "serve.txt"), "w", encoding="utf-8") as f:
                    f.write("tp 2: threads 60 on nodes [0, 1]\n")
                with open(os.path.join(d, "server.log"), "w", encoding="utf-8") as f:
                    f.write(f"[yuzuri] p12-linear: 100 layers, 2000.0 MiB bf16 -> {p12} MiB p12\n")
                    f.write(f"[kt-kv-hot 00:00:00] lend 3 after a window it stood through (1): {sl} slots mapped and filled again beside 0 in {rg} ms\n")
            issue = self.ar._check_packed_speed(cur, ref)
            self.assertIsNotNone(issue)
            self.assertIn("regrow stall regressed", issue)

    def test_e2e_internals_catch_round_latency_and_hit_drop(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = os.path.join(tmp, "ref")
            cur = os.path.join(tmp, "cur")
            os.makedirs(ref)
            os.makedirs(cur)
            with open(os.path.join(ref, "server.log"), "w", encoding="utf-8") as f:
                f.write("[kt-kv-hot 00:00:00] dynamic round 80: the GPU took 94.0% of the routes; period 48, bar 0.6; a round 2.20 ms, a swap 0.15 ms\n")
            with open(os.path.join(cur, "server.log"), "w", encoding="utf-8") as f:
                f.write("[kt-kv-hot 00:00:00] dynamic round 80: the GPU took 82.0% of the routes; period 97, bar 1.5; a round 6.80 ms, a swap 0.15 ms\n")
            issues = self.ar._check_e2e_internals(cur, ref)
            joined = "; ".join(issues)
            self.assertIn("hot-lend round latency regressed", joined)
            self.assertIn("hot-lend GPU hit dropped", joined)

    def test_e2e_internals_allow_paying_off_slot_reclaim(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = os.path.join(tmp, "ref")
            cur = os.path.join(tmp, "cur")
            os.makedirs(ref)
            os.makedirs(cur)
            with open(os.path.join(ref, "server.log"), "w", encoding="utf-8") as f:
                f.write("[kt-kv-hot 00:00:00] lend 2 after a window it stood through (1): 777 slots mapped and filled again beside 0 in 972.6 ms\n")
            with open(os.path.join(cur, "server.log"), "w", encoding="utf-8") as f:
                f.write("[kt-kv-hot 00:00:00] lend 2 after a window it stood through (1): 1049 slots mapped and filled again beside 0 in 1718.4 ms\n")
            # Paid off: +35% slots and faster long decode -> allowed
            self.assertEqual(
                self.ar._check_e2e_internals(cur, ref, before={"long_decode": 51.7}, after={"long_decode": 56.6}),
                [],
            )
            # Did NOT pay off: slower long decode -> still fails
            issues = self.ar._check_e2e_internals(cur, ref, before={"long_decode": 51.7}, after={"long_decode": 51.0})
            self.assertTrue(any("regrow stall regressed" in x for x in issues))

    def test_e2e_internals_catch_period_stretch_with_hit_drop(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = os.path.join(tmp, "ref")
            cur = os.path.join(tmp, "cur")
            os.makedirs(ref)
            os.makedirs(cur)
            with open(os.path.join(ref, "server.log"), "w", encoding="utf-8") as f:
                f.write("[kt-kv-hot 00:00:00] dynamic round 212: the GPU took 46.9% of the routes; period 20, bar 4.6; a round 3.50 ms, a swap 0.36 ms\n")
            with open(os.path.join(cur, "server.log"), "w", encoding="utf-8") as f:
                f.write("[kt-kv-hot 00:00:00] dynamic round 165: the GPU took 44.2% of the routes; period 52, bar 2.6; a round 3.24 ms, a swap 0.24 ms\n")
            issues = self.ar._check_e2e_internals(cur, ref)
            self.assertTrue(any("hot-lend period stretched" in x for x in issues))

    def test_e2e_internals_compare_highest_common_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = os.path.join(tmp, "ref")
            cur = os.path.join(tmp, "cur")
            os.makedirs(ref)
            os.makedirs(cur)
            with open(os.path.join(ref, "server.log"), "w", encoding="utf-8") as f:
                f.write("[kt-kv-hot 00:00:00] dynamic round 256: the GPU took 61.5% of the routes; period 32, bar 1.0; a round 4.00 ms, a swap 0.00 ms\n")
                f.write("[kt-kv-hot 00:00:01] dynamic round 384: the GPU took 55.4% of the routes; period 32, bar 1.0; a round 4.78 ms, a swap 0.00 ms\n")
            with open(os.path.join(cur, "server.log"), "w", encoding="utf-8") as f:
                f.write("[kt-kv-hot 00:00:00] dynamic round 256: the GPU took 61.9% of the routes; period 32, bar 1.0; a round 3.76 ms, a swap 0.00 ms\n")
                f.write("[kt-kv-hot 00:00:01] dynamic round 384: the GPU took 60.7% of the routes; period 32, bar 1.0; a round 4.06 ms, a swap 0.00 ms\n")
                f.write("[kt-kv-hot 00:00:02] dynamic round 512: the GPU took 35.8% of the routes; period 32, bar 1.0; a round 5.06 ms, a swap 0.00 ms\n")
            self.assertEqual(self.ar._check_e2e_internals(cur, ref), [])

    def test_ref_nll_drift_caught_even_without_readme_nll_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = os.path.join(tmp, "ref")
            cur = os.path.join(tmp, "cur")
            os.makedirs(ref)
            os.makedirs(cur)
            for d, dec, nll in ((ref, 33.0, 1.3978), (cur, 35.0, 2.3801)):
                with open(os.path.join(d, "check.json"), "w", encoding="utf-8") as f:
                    json.dump({"model": "/m", "pool": 1048576, "errors": 0, "rows": {"decode": dec}}, f)
                with open(os.path.join(d, "nll.out"), "w", encoding="utf-8") as f:
                    f.write(f"scored 11496 tokens in 24 pieces, mean NLL {nll}\n")
                with open(os.path.join(d, "serve.txt"), "w", encoding="utf-8") as f:
                    f.write("tp 2: threads 60 on nodes [0, 1]\n")
                with open(os.path.join(d, "server.log"), "w", encoding="utf-8") as f:
                    f.write("[yuzuri] p12-linear: 100 layers, 2000.0 MiB bf16 -> 1400.0 MiB p12\n")
            issue = self.ar._check_packed_speed(cur, ref)
            self.assertIsNotNone(issue)
            self.assertIn("NLL degraded from reference", issue)


if __name__ == "__main__":
    unittest.main()
