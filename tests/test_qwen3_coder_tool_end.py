import importlib.util
import json
import unittest


def _stream_parse(text: str, chunk_size: int = 7):
    from sglang.srt.function_call import qwen3_coder_detector as mod
    from yuzuri.hooks import qwen3_coder_tool_end

    # Idempotent: _seam.rewrite marks cand_end_tool_call as carried if already attached
    qwen3_coder_tool_end._install(mod)
    det = mod.Qwen3CoderDetector()
    tools = []
    normal_parts = []
    by_idx = {}
    for i in range(0, len(text), chunk_size):
        res = det.parse_streaming_increment(text[i : i + chunk_size], tools)
        if res.normal_text:
            normal_parts.append(res.normal_text)
        for c in res.calls:
            entry = by_idx.setdefault(c.tool_index, {"name": None, "args": ""})
            if c.name:
                entry["name"] = c.name
            if c.parameters:
                entry["args"] += c.parameters
    return "".join(normal_parts), [by_idx[k] for k in sorted(by_idx)]


@unittest.skipIf(importlib.util.find_spec("sglang") is None, "sglang not installed")
class TestQwen3CoderToolEnd(unittest.TestCase):
    def test_normal_write_with_japanese_and_quotes(self):
        body = "「雨が降っている」\n彼は\"静かに\"言った。\n" * 200
        raw = (
            "<tool_call>\n<function=write>\n"
            "<parameter=file_path>drafts/ch1-1.txt</parameter>\n"
            f"<parameter=content>\n{body}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        normal, calls = _stream_parse(raw, chunk_size=13)
        self.assertEqual(normal, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "write")
        parsed = json.loads(calls[0]["args"])
        self.assertEqual(parsed["file_path"], "drafts/ch1-1.txt")
        self.assertEqual(parsed["content"], body)

    def test_omitted_parameter_and_function_close_before_tool_call_end(self):
        body = "長大な日本語本文「台詞」と改行\n" * 400
        raw = (
            "<tool_call>\n<function=write>\n"
            "<parameter=file_path>drafts/ch1-16.txt</parameter>\n"
            f"<parameter=content>\n{body}\n</tool_call>"
        )
        for step in (1, 5, 17, 1024):
            normal, calls = _stream_parse(raw, chunk_size=step)
            self.assertEqual(normal, "")
            self.assertEqual(len(calls), 1)
            parsed = json.loads(calls[0]["args"])
            self.assertEqual(parsed["file_path"], "drafts/ch1-16.txt")
            self.assertEqual(parsed["content"], body)

    def test_omitted_function_close_only(self):
        raw = (
            "<tool_call><function=write>"
            "<parameter=file_path>a.txt</parameter>"
            "<parameter=content>hello</parameter>"
            "</tool_call>"
        )
        _, calls = _stream_parse(raw, chunk_size=4)
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0]["args"]), {"file_path": "a.txt", "content": "hello"})

    def test_zero_param_function_closed_by_tool_call_end(self):
        raw = "<tool_call><function=ping></tool_call>"
        _, calls = _stream_parse(raw, chunk_size=3)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "ping")
        self.assertEqual(json.loads(calls[0]["args"]), {})

    def test_eos_without_tool_call_end_remains_unclosed(self):
        raw = (
            "<tool_call><function=write>"
            "<parameter=file_path>drafts/ch1-16.txt</parameter>"
            "<parameter=content>途切れた本文"
        )
        _, calls = _stream_parse(raw, chunk_size=11)
        self.assertEqual(len(calls), 1)
        with self.assertRaises(json.JSONDecodeError):
            json.loads(calls[0]["args"])

    def test_consecutive_omitted_then_normal_tool_calls(self):
        raw = (
            "<tool_call><function=write>"
            "<parameter=file_path>a.txt</parameter>"
            "<parameter=content>body1</tool_call>"
            "\n"
            "<tool_call><function=read>"
            "<parameter=file_path>b.txt</parameter>"
            "</function></tool_call>"
        )
        _, calls = _stream_parse(raw, chunk_size=5)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["name"], "write")
        self.assertEqual(json.loads(calls[0]["args"]), {"file_path": "a.txt", "content": "body1"})
        self.assertEqual(calls[1]["name"], "read")
        self.assertEqual(json.loads(calls[1]["args"]), {"file_path": "b.txt"})


if __name__ == "__main__":
    unittest.main()
