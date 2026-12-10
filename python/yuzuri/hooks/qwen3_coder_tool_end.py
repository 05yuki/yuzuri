"""Qwen3CoderDetector streaming parser: accept </tool_call> as a parameter/function terminator.

SGLang's Qwen3CoderDetector.parse_streaming_increment ends a parameter only on </parameter>,
<parameter=, or </function>. When a long generation omits </parameter></function> and closes
directly with </tool_call>, the buffered parameter value and closing '}' are dropped while
earlier parameters have already been emitted, leaving truncated JSON arguments. Non-streaming
detect_and_parse already handles this via tool_call_regex + trailing '$'.

This hook adds self.tool_call_end_token as an abnormal parameter terminator and closes any open
function JSON object on </tool_call>. Streams that hit EOS without </tool_call> remain unclosed
so clients retry instead of accepting truncated file contents.
"""
from yuzuri._finder import after_import
from yuzuri.hooks._seam import rewrite

REPLACES = ["srt/function_call/qwen3_coder_detector.py"]


def _install(m):
    rewrite(m.Qwen3CoderDetector, "parse_streaming_increment", [
        (
            """                cand_end_func = rest_of_slice.find(self.function_end_token)

                candidates = []
                if cand_end_param != -1:
                    candidates.append(
                        (cand_end_param, len(self.parameter_end_token))
                    )
                if cand_next_param != -1:
                    candidates.append((cand_next_param, 0))
                if cand_end_func != -1:
                    candidates.append((cand_end_func, 0))
""",
            """                cand_end_func = rest_of_slice.find(self.function_end_token)
                cand_end_tool_call = rest_of_slice.find(self.tool_call_end_token)

                candidates = []
                if cand_end_param != -1:
                    candidates.append(
                        (cand_end_param, len(self.parameter_end_token))
                    )
                if cand_next_param != -1:
                    candidates.append((cand_next_param, 0))
                if cand_end_func != -1:
                    candidates.append((cand_end_func, 0))
                if cand_end_tool_call != -1:
                    candidates.append((cand_end_tool_call, 0))
""",
        ),
        (
            """        if current_slice.startswith(self.tool_call_end_token):
            self.parsed_pos += len(self.tool_call_end_token)
            self.is_inside_tool_call = False  # [FIX] Exit tool call region
            continue
""",
            """        if current_slice.startswith(self.tool_call_end_token):
            if self.current_func_name is not None:
                if not self.json_started:
                    calls.append(
                        ToolCallItem(tool_index=self.current_tool_id, parameters="{")
                    )
                    self.json_started = True
                calls.append(
                    ToolCallItem(tool_index=self.current_tool_id, parameters="}")
                )
                self.current_func_name = None
            self.parsed_pos += len(self.tool_call_end_token)
            self.is_inside_tool_call = False  # [FIX] Exit tool call region
            continue
""",
        ),
    ], adds=("cand_end_tool_call",))


after_import("sglang.srt.function_call.qwen3_coder_detector", _install)
