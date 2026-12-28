"""CPU-only unit tests for secret redaction in tools/serve.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

_SERVE_PATH = Path(__file__).resolve().parents[1] / "tools" / "serve.py"
_SPEC = importlib.util.spec_from_file_location("yuzuri_tools_serve_redact", _SERVE_PATH)
assert _SPEC and _SPEC.loader
serve = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(serve)


class CacheReadTests(unittest.TestCase):
    def test_partial_wave_and_failed_samples(self):
        pieces = {"128": {"curve": [dict(threads=2, read_ms=1, gb_per_s=1)]},
                  "512": {"curve": [dict(threads=1, read_ms=1.5, gb_per_s=2),
                                    dict(threads=4, read_ms=0, gb_per_s=0)]}}
        self.assertEqual(serve._cache_reads(pieces, 256 * 1024), (1, 2, 128))
        self.assertEqual(serve._cache_reads(pieces, 256 * 1024 + 1), (1.5, 1, 512))
        self.assertIsNone(serve._cache_reads(pieces, 0))


class ServeRedactTests(unittest.TestCase):
    def test_redact_cmd_masks_api_keys(self):
        cmd = [
            "python", "-m", "sglang.launch_server",
            "--model-path", "/models/foo",
            "--api-key", "sk-super-secret",
            "--admin-api-key=adm-top-secret",
            "--port", "8080",
        ]
        redacted = serve.redact_cmd(cmd)
        self.assertEqual(
            redacted,
            [
                "python", "-m", "sglang.launch_server",
                "--model-path", "/models/foo",
                "--api-key", "<redacted>",
                "--admin-api-key=<redacted>",
                "--port", "8080",
            ],
        )
        # original command must not be mutated
        self.assertEqual(cmd[6], "sk-super-secret")

    def test_redact_env_masks_secret_keys_only(self):
        env = {
            "SGLANG_API_KEY": "sk-1234",
            "SGLANG_AUTH_TOKEN": "tok-abcd",
            "KT_CUSTOM_SECRET": "xyz",
            "KT_DB_PASSWORD": "pw",
            "KT_GPU_STREAM_PREFILL": "auto",
            "HF_TOKEN": "hf_abcd",
        }
        redacted = serve.redact_env(env)
        self.assertEqual(redacted["SGLANG_API_KEY"], "<redacted>")
        self.assertEqual(redacted["SGLANG_AUTH_TOKEN"], "<redacted>")
        self.assertEqual(redacted["KT_CUSTOM_SECRET"], "<redacted>")
        self.assertEqual(redacted["KT_DB_PASSWORD"], "<redacted>")
        self.assertEqual(redacted["KT_GPU_STREAM_PREFILL"], "auto")
        self.assertNotIn("HF_TOKEN", redacted)


class LaunchEnvTests(unittest.TestCase):
    def test_inherited_switches_do_not_silently_change(self):
        from unittest.mock import patch
        keys = ("KT_GPU_STREAM_PREFILL", "KT_GPU_STREAM_SCALE_PACK",
                "SGLANG_HOST_STAGED_ALLREDUCE", "SGLANG_LL_ALLREDUCE")
        inherited = dict.fromkeys(keys, "0")
        inherited["SGLANG_API_KEY"] = "hidden-value"
        with patch("sys.stderr") as err:
            serve.check_launch_env(inherited, {}, dict.fromkeys(keys, "1"))
        for key in keys:
            self.assertIn(key, str(err.write.call_args_list))
        self.assertNotIn("hidden-value", str(err.write.call_args_list))

    def test_explicit_override_wins_or_launch_stops(self):
        from unittest.mock import patch
        key = "KT_GPU_STREAM_PREFILL"
        with patch("sys.stderr") as err:
            serve.check_launch_env({key: "auto"}, {key: "0"}, {key: "0"})
            serve.check_launch_env({key: "auto"}, {key: ""}, {})
            err.write.assert_not_called()
        with self.assertRaisesRegex(SystemExit, key):
            serve.check_launch_env({}, {key: "0"}, {key: "auto"})


if __name__ == "__main__":
    unittest.main()
