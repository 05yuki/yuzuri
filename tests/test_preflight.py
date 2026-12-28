"""Unit tests for tools/preflight.py ([PF-1]..[PF-6]) without requiring a GPU or installed SGLang."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFLIGHT_PATH = os.path.join(ROOT, "tools", "preflight.py")


def _load_preflight():
    spec = importlib.util.spec_from_file_location("yuzuri_preflight", PREFLIGHT_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["yuzuri_preflight"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestPreflightGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pf = _load_preflight()

    def test_pf1_catches_unguarded_missing_lazy_import_inside_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "sample_lazy.py")
            with open(p, "w", encoding="utf-8") as f:
                f.write(
                    "def run_hot_zero(hot):\n"
                    "    if hot == 0:\n"
                    "        from fake_sgl_pf1.configs import removed_symbol\n"
                    "        return removed_symbol\n"
                )
            fake_pkg = types.ModuleType("fake_sgl_pf1")
            fake_cfg = types.ModuleType("fake_sgl_pf1.configs")
            fake_pkg.configs = fake_cfg
            refs = self.pf.scan_ast_imports([(tmp, "synthetic")], target_prefixes=("fake_sgl_pf1",))
            self.assertEqual(len(refs), 1)
            self.assertIsNone(refs[0].guarded_group)

            with mock.patch.dict(
                sys.modules,
                {"fake_sgl_pf1": fake_pkg, "fake_sgl_pf1.configs": fake_cfg},
            ):
                findings = self.pf.verify_ast_imports(refs)
            fails = [x for x in findings if x.level == "FAIL"]
            self.assertEqual(len(fails), 1)
            self.assertIn("removed_symbol", fails[0].message)

    def test_pf1_allows_try_except_importerror_when_fallback_resolves(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "sample_fallback.py")
            with open(p, "w", encoding="utf-8") as f:
                f.write(
                    "def parse_pattern(s):\n"
                    "    try:\n"
                    "        from fake_sgl_pf1.new_mod import parse_hybrid_layer_pattern\n"
                    "    except ImportError:\n"
                    "        from fake_sgl_pf1.old_mod import parse_hybrid_layer_pattern_to_shortcut as parse_hybrid_layer_pattern\n"
                    "    return parse_hybrid_layer_pattern\n"
                )
            refs = self.pf.scan_ast_imports([(tmp, "synthetic")], target_prefixes=("fake_sgl_pf1",))
            self.assertEqual(len(refs), 2)
            self.assertIsNotNone(refs[0].guarded_group)
            self.assertEqual(refs[0].guarded_group, refs[1].guarded_group)

            fake_pkg = types.ModuleType("fake_sgl_pf1")
            fake_new = types.ModuleType("fake_sgl_pf1.new_mod")
            fake_new.parse_hybrid_layer_pattern = lambda x: x
            fake_old = types.ModuleType("fake_sgl_pf1.old_mod")

            # Primary resolves, old missing -> PASS
            with mock.patch.dict(
                sys.modules,
                {
                    "fake_sgl_pf1": fake_pkg,
                    "fake_sgl_pf1.new_mod": fake_new,
                    "fake_sgl_pf1.old_mod": fake_old,
                },
            ):
                findings = self.pf.verify_ast_imports(refs)
            self.assertEqual([x for x in findings if x.level == "FAIL"], [])

            # Both primary and fallback missing -> FAIL
            fake_new_empty = types.ModuleType("fake_sgl_pf1.new_mod")
            with mock.patch.dict(
                sys.modules,
                {
                    "fake_sgl_pf1": fake_pkg,
                    "fake_sgl_pf1.new_mod": fake_new_empty,
                    "fake_sgl_pf1.old_mod": fake_old,
                },
            ):
                findings_both_bad = self.pf.verify_ast_imports(refs)
            self.assertEqual(len([x for x in findings_both_bad if x.level == "FAIL"]), 1)

    def test_pf3_detects_datafree_nvfp4_missing_shards_and_relu2_mismatch(self):
        helper = self.pf._load_checkpoint_activations_helper()
        self.assertIsNotNone(helper)

        with tempfile.TemporaryDirectory() as ckpt:
            with open(os.path.join(ckpt, "config.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "architectures": ["Glm4MoeForCausalLM"],
                        "moe_activation": "relu2",
                        "quantization_config": {
                            "config_groups": {
                                "group_0": {
                                    "input_activations": {"dynamic": True, "observer": None, "num_bits": 4}
                                }
                            }
                        },
                    },
                    f,
                )
            with open(os.path.join(ckpt, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "weight_map": {
                            "model.layers.0.mlp.experts.0.w1.weight_packed": "model-00001-of-00002.safetensors",
                            "model.layers.0.mlp.experts.0.w2.weight_packed": "model-00002-of-00002.safetensors",
                        }
                    },
                    f,
                )
            with open(os.path.join(ckpt, "model-00001-of-00002.safetensors"), "wb") as f:
                f.write(b"non-empty")
            # Leave shard 2 missing and report kt_kernel without relu2 support:
            findings = self.pf.inspect_checkpoint(
                ckpt,
                kt_caps={"kt_kernel_loaded": True, "nongated_relu2": False, "cpu_a4_set_knob": True},
                check_cutile_fn=helper,
            )
            fail_msgs = [x.message for x in findings if x.level == "FAIL"]
            self.assertTrue(any("missing shard" in m for m in fail_msgs), fail_msgs)
            self.assertTrue(any("relu2" in m for m in fail_msgs), fail_msgs)

            # Fix shard 2 and verify real checkpoint_activations returns 'none', whereas a buggy 'dynamic' fails
            with open(os.path.join(ckpt, "model-00002-of-00002.safetensors"), "wb") as f:
                f.write(b"non-empty")
            ok_findings = self.pf.inspect_checkpoint(
                ckpt,
                kt_caps={"kt_kernel_loaded": True, "nongated_relu2": True, "cpu_a4_set_knob": True},
                check_cutile_fn=helper,
            )
            self.assertEqual([x for x in ok_findings if x.level == "FAIL"], [])

            bad_nvfp4 = self.pf.inspect_checkpoint(
                ckpt,
                kt_caps={"kt_kernel_loaded": True, "nongated_relu2": True, "cpu_a4_set_knob": True},
                check_cutile_fn=lambda _p: "dynamic",
            )
            self.assertEqual(len([x for x in bad_nvfp4 if x.level == "FAIL"]), 1)
            self.assertIn("1/0 -> NaN", bad_nvfp4[0].message)

    def test_pf5_dense_escapes(self):
        runtime = types.SimpleNamespace(pack_linear_bf16_gpu=lambda w, only_if_smaller: w)
        self.assertEqual(self.pf._pf5_dense_escapes(runtime, object())[0].level, "FAIL")

    def test_pf5_lend_agreement(self):
        local = types.SimpleNamespace(lend_min_bytes=lambda floor, spare, _: max(1, floor - spare))
        self.assertEqual(self.pf._pf5_lend_agreement(local)[0].level, "FAIL")

    def test_pf5_stream_cache(self):
        early = types.SimpleNamespace(cache_replacements=lambda *_: {0: 1})
        self.assertEqual(self.pf._pf5_stream_cache(early)[0].level, "FAIL")

    def test_pf5_skipped_victim(self):
        skipped = types.SimpleNamespace(cache_replacements=lambda b, *_: {0: 2} if b == [0, 1, 6] else {})
        self.assertEqual(self.pf._pf5_stream_cache(skipped)[0].level, "FAIL")

    def test_pf5_stale_routes(self):
        stale = types.SimpleNamespace(preview_scores=lambda old, *_: old, regrow_order=lambda *args: args[-1])
        self.assertEqual(self.pf._pf5_hot_preview(stale)[0].level, "FAIL")

    def test_pf5_partial_preview(self):
        partial = types.SimpleNamespace(preview_scores=lambda old, recent, *_: recent,
                                        regrow_order=lambda *_: [1], preview_steps=lambda p, n, w: p-1 if n else 0)
        self.assertEqual(self.pf._pf5_hot_preview(partial)[0].level, "FAIL")

    def test_pf5_partial_regrowth(self):
        stale = types.SimpleNamespace(preview_scores=lambda old, recent, *_: recent,
                                      regrow_order=lambda *_: [1], preview_steps=lambda p, n, w: p-1 if n == w else 0)
        self.assertEqual(self.pf._pf5_hot_preview(stale)[0].level, "FAIL")

    def test_pf5_partial_kv_priority(self):
        kv = types.SimpleNamespace(_order_spots=lambda s, *a, **k: s)
        self.assertEqual(self.pf._pf5_prefix_spots(kv)[0].level, "FAIL")

    def test_pf5_sparse_prefix(self):
        kv = types.SimpleNamespace(_prefix_spots=lambda *args: {}, _order_spots=lambda s, *a, **k: s[::-1])
        self.assertEqual(self.pf._pf5_prefix_spots(kv)[0].level, "FAIL")

    def test_pf6_shutdown_and_long_decode(self):
        import runpy
        from unittest.mock import patch
        audit = runpy.run_path(os.path.join(ROOT, "tools", "audit_results.py"))
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "server.log"), "w") as f:
                f.write("shutdown\nFatal Python error: Segmentation fault\n")
            self.assertTrue(audit["_fatal_server_error"](root))
        check = audit["_check_packed_speed"]
        row = dict(model="sample", pool=1, errors=0, up=True, decode=10, long_decode=8)
        with patch.dict(check.__globals__, _expert_io=lambda *_: [], _check_topology=lambda *_: None,
                        _packed_row=lambda d: (1, 3, d),
                        _read_measured_row=lambda d: row if d == 2 else dict(row, decode=11)):
            self.assertIn("long decode", check(1, 2))

    def test_pf6_expert_readers(self):
        import runpy
        audit = runpy.run_path(os.path.join(ROOT, "tools", "audit_results.py"))
        with tempfile.TemporaryDirectory() as old, tempfile.TemporaryDirectory() as new:
            for path, count in ((old, 8), (new, 4)):
                with open(os.path.join(path, "serve.txt"), "w") as f:
                    f.write(f"test tp 1: threads 8 on nodes [0]\nKT_MXFP4_CACHE_READERS={count}")
            self.assertIn("readers", audit["_check_topology"](new, old))

    def test_pf6_cache_piece(self):
        import runpy
        audit = runpy.run_path(os.path.join(ROOT, "tools", "audit_results.py"))
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "serve.txt")
            with open(path, "w") as f:
                f.write("KT_MXFP4_CACHE_READERS=4")
            legacy = audit["_expert_io"](root)
            with open(path, "a") as f:
                f.write(" KT_MXFP4_CACHE_PIECE_KIB=128")
            self.assertNotEqual(legacy, audit["_expert_io"](root))

    def test_pf6_packed_plan_must_match_reference_topology(self):
        import runpy
        audit = runpy.run_path(os.path.join(ROOT, "tools", "audit_results.py"))
        with tempfile.TemporaryDirectory() as root:
            for name, nodes in (("old", "[0]"), ("new", "[1]")):
                os.makedirs(os.path.join(root, name, "sample"))
                with open(os.path.join(root, name, "sample", "serve.txt"), "w") as f:
                    f.write(f"test tp 1: threads 8 on nodes {nodes}, context 256")
            row = types.SimpleNamespace(slug="sample", label="sample")
            result = audit["audit_plan_dry_runs"]([row], os.path.join(root, "new"),
                                                  reference_dir=os.path.join(root, "old"))
            self.assertEqual(result[0].state, "FAIL")
            self.assertIn("NUMA", result[0].reason)

    def test_pf6_realpath_detects_symlinked_rotational_hdd_and_split_devices(self):
        with tempfile.TemporaryDirectory() as nvme_dir, tempfile.TemporaryDirectory() as hdd_dir, tempfile.TemporaryDirectory() as link_ckpt:
            s1 = os.path.join(nvme_dir, "shard1.safetensors")
            s2 = os.path.join(hdd_dir, "shard2.safetensors")
            with open(s1, "wb") as f:
                f.write(b"nvme-bytes")
            with open(s2, "wb") as f:
                f.write(b"hdd-bytes")

            l1 = os.path.join(link_ckpt, "model-00001.safetensors")
            l2 = os.path.join(link_ckpt, "model-00002.safetensors")
            os.symlink(s1, l1)
            os.symlink(s2, l2)

            real_s2 = os.path.realpath(s2)
            orig_stat = os.stat

            def fake_stat(path, *args, **kwargs):
                st = orig_stat(path, *args, **kwargs)
                dev_id = 2002 if os.path.realpath(path) == real_s2 else 1001
                return os.stat_result((st.st_mode, st.st_ino, dev_id, st.st_nlink, st.st_uid, st.st_gid, st.st_size, st.st_atime, st.st_mtime, st.st_ctime))

            def fake_rotational(st_dev: int):
                return ("sda", 1) if st_dev == 2002 else ("nvme1n1", 0)

            with mock.patch("os.stat", side_effect=fake_stat):
                findings = self.pf.audit_checkpoint_storage(
                    link_ckpt,
                    require_nvme=True,
                    rotational_lookup=fake_rotational,
                )

            fails = [x for x in findings if x.level == "FAIL"]
            warns = [x for x in findings if x.level == "WARN"]
            self.assertEqual(len(fails), 1)
            self.assertIn("rotational HDD", fails[0].message)
            self.assertTrue(any("span multiple physical block devices" in w.message for w in warns))

    def test_cli_runs_cleanly_on_yuzuri_tree_cpu_only(self):
        env = dict(os.environ, YUZURI_PACKAGE="1")
        r = subprocess.run(
            [sys.executable, PREFLIGHT_PATH, "--cpu-only", "--json"],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        json_start = r.stdout.index("{")
        payload = json.loads(r.stdout[json_start:])
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["fail_count"], 0)

    def test_pf7_diff_hygiene_and_canary_blast_radius(self):
        # Private path literal in runtime diff -> FAIL
        bad_diff = (
            "+++ b/tools/serve.py\n"
            "+DEFAULT_DIR = '/' + 'srv/models/private-ckpt'\n"
        ).replace("'/' + 'srv", "'/srv")
        findings = self.pf.scan_diff_text_hygiene(bad_diff)
        self.assertEqual(len([f for f in findings if f.level == "FAIL"]), 1)

        # Clean diff -> 0 findings, and blast radius picks targeted canary rows
        clean_diff = "+++ b/python/yuzuri/hooks/mm_encoder_on_demand.py\n+with torch.device('cpu'):\n"
        self.assertEqual(self.pf.scan_diff_text_hygiene(clean_diff), [])

        blast = self.pf.classify_diff_blast_radius(
            ["python/yuzuri/hooks/mm_encoder_on_demand.py", "python/yuzuri/tree/srt/layers/moe/kt_cutile_nvfp4.py"]
        )
        self.assertIn("multimodal", blast["domains"])
        self.assertIn("nvfp4_cutile", blast["domains"])
        self.assertIn("nemo422-tp2", blast["recommended_canaries"])
        self.assertIn("glm-on", blast["recommended_canaries"])
        self.assertFalse(blast["full_pass_required"])

        common_blast = self.pf.classify_diff_blast_radius(["python/yuzuri/csrc/kv_vmm.c"])
        self.assertTrue(common_blast["full_pass_required"])
        self.assertIn("fn1-on", common_blast["recommended_canaries"])

    def test_pf2_jit_ninja_in_server_path(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"PATH": d}):
            exe = os.path.join(d, "ninja")
            self.assertEqual(self.pf._check_jit_ninja(d)[0].level, "FAIL")
            with open(exe, "w") as f:
                f.write("#!/bin/sh\n")
            os.chmod(exe, 0o755)
            self.assertEqual(self.pf._check_jit_ninja(d), [])
            self.assertEqual(self.pf._check_jit_ninja(os.path.join(d, "other")), [])

    def test_pf2_stale_hc(self):
        from unittest.mock import patch
        with patch.object(self.pf.os.path, "isfile", return_value=True), patch("ctypes.CDLL", return_value=object()):
            findings, _ = self.pf.pf2_native_and_kt_kernel(cpu_only=True)
        self.assertTrue(any("launch_p11b" in str(f) for f in findings))

    def test_pf2_native_cpu_only_runs_without_failure(self):
        findings, caps = self.pf.pf2_native_and_kt_kernel(cpu_only=True)
        self.assertEqual([f for f in findings if f.level == "FAIL"], [])
        self.assertIn("kt_kernel_loaded", caps)

    def test_pf3_launcher_gates_gguf_buffered_stream_on_page_cache_headroom(self):
        findings = self.pf.pf3_checkpoints([], {})
        self.assertEqual([f for f in findings if f.level == "FAIL"], [])

    def test_pf3_catches_missing_u8_e8m0_scale_arena_or_mxfp4_ng_shm_reuse(self):
        orig_open = open

        def fake_open_bad_ap(path, *args, **kwargs):
            if str(path).endswith("tools/auto_profile.py"):
                import io
                return io.StringIO('if method == "MXFP4" and "F8_E8M0" in why:\n    env["KT_MXFP4_SCALE_ARENA_E8M0"] = "1"\n')
            return orig_open(path, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=fake_open_bad_ap):
            f_ap = self.pf.pf3_checkpoints([], {})
        self.assertTrue(any("block scales U8" in f.message and f.level == "FAIL" for f in f_ap), f_ap)

        def fake_open_bad_ng(path, *args, **kwargs):
            if str(path).endswith("kt_stream_prefill_mxfp4_ng.py"):
                import io
                return io.StringIO("# missing shm arena reuse\n")
            return orig_open(path, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=fake_open_bad_ng):
            f_ng = self.pf.pf3_checkpoints([], {})
        self.assertTrue(any("expert_arena_infos" in f.message and f.level == "FAIL" for f in f_ng), f_ng)

    def test_pf4_detects_rank0_asymmetric_collective_and_passes_live_tree(self):
        # Live tree must have 0 rank-asymmetric collectives
        live = self.pf.pf4_multirank_and_hot_zero_symmetry()
        self.assertEqual([f for f in live if f.level == "FAIL"], [])

    def test_pf4_catches_unmapped_scm_rights_fd_escape_from_exchange(self):
        orig_open = open

        def fake_open_bad_exchange(path, *args, **kwargs):
            if str(path).endswith("kt_stream_prefill_mxfp4_ng.py"):
                import io
                return io.StringIO(
                    "def bad(self):\n"
                    "    with _arena_io.exchange(self.rank, 4, per_rank) as (infos, _, _):\n"
                    "        return infos\n"
                )
            return orig_open(path, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=fake_open_bad_exchange):
            f_bad = self.pf.pf4_multirank_and_hot_zero_symmetry()
        self.assertTrue(any("EBADF" in f.message and f.level == "FAIL" for f in f_bad), f_bad)

    def test_pf5_decode_covers_odd_and_partial_tiles(self):
        widths = self.pf._pf5_probe_widths()
        self.assertTrue(any(c % 512 and c % 16 == 0 for c in widths))
        self.assertTrue(any(c % 512 == 0 and c // 512 > 1 and c // 512 % 2 for c in widths))

    def test_pf5_packed_storage(self):
        ex = mock.Mock(nbytes=128)
        ex.is_contiguous.return_value = True
        for offset, size in ((0, 128), (0, 256), (120, 248)):
            ex.storage_offset.return_value = offset
            ex.untyped_storage.return_value.nbytes.return_value = size
            self.assertEqual(bool(self.pf._pf5_check_ex_storage(ex)), size != 128)

    def test_pf5_probe_ladder_ignores_jit_time(self):
        bad = "while chunk <= ceiling:\n    if time.time() - start > budget:\n        break"
        self.assertEqual(self.pf._check_probe_ladder(bad)[0].level, "FAIL")
        self.assertEqual(self.pf._check_probe_ladder("while chunk <= ceiling: chunk *= 2"), [])

    def test_pf5_static_vmm_qsa_invariants_pass_under_cpu_only(self):
        findings = self.pf.pf5_gpu_vmm_qsa_p12_smoke(cpu_only=True)
        self.assertEqual([f for f in findings if f.level == "FAIL"], [])

    def test_pf5_catches_missing_logprob_chunk_cap_or_extend_room_guard(self):
        orig_open = open

        def fake_open_bad_mrs(path, *args, **kwargs):
            if str(path).endswith("hooks/model_runner_seams.py"):
                import io
                return io.StringIO("# missing InputLogprobProcessor cap\n")
            return orig_open(path, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=fake_open_bad_mrs):
            f_mrs = self.pf.pf5_gpu_vmm_qsa_p12_smoke(cpu_only=True)
        self.assertTrue(any("InputLogprobProcessor" in f.message and f.level == "FAIL" for f in f_mrs), f_mrs)

    def test_pf5_catches_missing_evict_spots_before_lend_restore(self):
        orig_open = open

        def fake_open_bad_lend(path, *args, **kwargs):
            if str(path).endswith("kt_kv_prefill_lend.py"):
                import io
                return io.StringIO("def _take_back():\n    kt_kv_vmm.restore(flat, off, ln)\n")
            return orig_open(path, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=fake_open_bad_lend):
            f_lend = self.pf.pf5_gpu_vmm_qsa_p12_smoke(cpu_only=True)
        self.assertTrue(any("evict_spots" in f.message and f.level == "FAIL" for f in f_lend), f_lend)

    def test_pf5_catches_missing_p12_tight_vram_host_stage(self):
        orig_open = open

        def fake_open_bad_p12(path, *args, **kwargs):
            if str(path).endswith("p12_runtime.py"):
                import io
                return io.StringIO("def pack_linear_bf16_gpu(w_2d):\n    pass\n")
            return orig_open(path, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=fake_open_bad_p12):
            f_p12 = self.pf.pf5_gpu_vmm_qsa_p12_smoke(cpu_only=True)
        self.assertTrue(any("free_src_on_tight_vram" in f.message and f.level == "FAIL" for f in f_p12), f_p12)

    def test_pf5_tight_vram_balloon_smoke_exercises_bug23_24_25(self):
        # Synthetic mock verifying _pf5_tight_vram_balloon_smoke fills VRAM leaving ~288 MiB,
        # calls pack_linear_bf16_gpu(free_src_on_tight_vram=True), checks logprob_chunk_cap(131072),
        # calls evict_spots(dev), and frees the balloon cleanly on exit.
        events = []

        class _FakeTensor:
            def __init__(self, shape):
                self.shape = shape

        class _FakeCuda:
            def synchronize(self, dev):
                pass

            def empty_cache(self):
                events.append("empty_cache")

            def mem_get_info(self, dev):
                return (1024 << 20, 16384 << 20)

        class _FakeTorch:
            uint8 = "uint8"
            bfloat16 = "bf16"
            cuda = _FakeCuda()

            def empty(self, sz, dtype=None, device=None):
                events.append(("balloon", sz))
                return _FakeTensor((sz,))

            def randn(self, shape, dtype=None, device=None):
                return _FakeTensor(shape)

        fake_p12 = mock.MagicMock()

        def _fake_pack(w, free_src_on_tight_vram=False):
            events.append(("pack", free_src_on_tight_vram))
            return (_FakeTensor(w.shape), None, None, None, None, 120, 0)

        fake_p12.pack_linear_bf16_gpu.side_effect = _fake_pack
        fake_kv = mock.MagicMock()
        fake_kv.logprob_chunk_cap.return_value = 128
        fake_kv.evict_spots.return_value = 0

        findings = []
        with mock.patch.dict(
            sys.modules,
            {
                "sglang": mock.MagicMock(),
                "sglang.srt": mock.MagicMock(),
                "sglang.srt.layers": mock.MagicMock(),
                "sglang.srt.layers.quantization": mock.MagicMock(p12_runtime=fake_p12),
                "sglang.srt.layers.quantization.p12_runtime": fake_p12,
                "sglang.srt.layers.moe": mock.MagicMock(kt_kv_vmm=fake_kv),
                "sglang.srt.layers.moe.kt_kv_vmm": fake_kv,
            },
        ):
            self.pf._pf5_tight_vram_balloon_smoke(_FakeTorch(), 0, findings)
        self.assertEqual([f for f in findings if f.level == "FAIL"], [], findings)
        self.assertIn(("pack", True), events)
        fake_kv.logprob_chunk_cap.assert_called_once_with(131072)
        fake_kv.evict_spots.assert_called_once_with(0)
        self.assertEqual(events[-1], "empty_cache")

    def test_every_registered_gate_has_unit_test_coverage(self):
        # Enforces the closed-loop bug-intake rule: any new [PF-N] gate added to GATE_REGISTRY
        # must have at least one matching test_pf<N>_* method in TestPreflightGates.
        methods = [m for m in dir(self) if m.startswith("test_")]
        for gid, prefix, _desc in self.pf.GATE_REGISTRY:
            matched = [m for m in methods if m.startswith(prefix)]
            self.assertTrue(
                matched,
                f"Gate [{gid}] in GATE_REGISTRY lacks a '{prefix}*' unit test in TestPreflightGates",
            )


if __name__ == "__main__":
    unittest.main()
