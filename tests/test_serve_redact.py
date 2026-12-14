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


if __name__ == "__main__":
    unittest.main()
