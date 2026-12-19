#!/usr/bin/env python3
"""kt-kernel's SwiGLU clamp (swiglu_limit, GLM-5.x's 10.0) for NVFP4 experts as well: the clamp lives in the
shared AVX2 MoE activation, and NVFP4 weights run the same FP4 kernel as MXFP4 (only the scale encoding differs),
but three python gates refuse the limit for every method they do not name. They take NVFP4 too. The gates are
found by the statement around them, so the methods a kt-kernel version names there do not matter.

The swigluoai alpha (gate * sigmoid(alpha * gate) * (up + 1)) reached MOEConfig in the MXFP8 branch
only, so a swigluoai model's NVFP4 experts ran plain SiLU: layer 3 against a float32 reference from the checkpoint
bytes, cosine 0.06-0.17 a token (rel. error 0.99); with the alpha set for every method, cosine 1.0 (rel. 0.0043).

Usage: python kt-kernel-clamp-nvfp4.py <site-packages/kt_kernel>
"""
import re
import sys
from pathlib import Path


def add_nvfp4(root: Path, rel: str, head: str, tail: str) -> int:
    """`head (methods) tail` with "NVFP4" among the methods, whichever methods the tuple names and however it is
    laid out; 1 when the file changed."""
    p = root / rel
    s = p.read_text()
    found = list(re.finditer(re.escape(head) + r"\(([^()]*)\)(:[^\n]*\n)" + re.escape(tail), s))
    if len(found) != 1:
        raise SystemExit(f"anchor found {len(found)} times in {p}:\n{head}(...):\n{tail}")
    m = found[0]
    body = m.group(1)
    if '"NVFP4"' in body:
        return 0
    last = list(re.finditer(r'"[A-Z0-9_]+"', body))[-1]
    if "\n" in body:  # one method a line
        indent = body[: last.start()].rsplit("\n", 1)[1]
        body = body[: last.end()] + ",\n" + indent + '"NVFP4"' + body[last.end():]
    else:
        body = body[: last.end()] + ', "NVFP4"' + body[last.end():]
    p.write_text(s[: m.start(1)] + body + s[m.end(1):])
    return 1


def ensure_swiglu_alpha_after_limit(root: Path, rel: str = "utils/amx.py") -> int:
    """Ensure every `moe_config.swiglu_limit = self.swiglu_limit` block sets `moe_config.swiglu_alpha` immediately
    after it, even when another branch (e.g. MXFP8) elsewhere in the file already assigns `moe_config.swiglu_alpha`."""
    p = root / rel
    s = p.read_text()
    pattern = re.compile(r"^([ \t]*)moe_config\.swiglu_limit\s*=\s*self\.swiglu_limit[ \t]*$", re.MULTILINE)
    matches = list(pattern.finditer(s))
    if not matches:
        raise SystemExit(f"anchor `moe_config.swiglu_limit = self.swiglu_limit` not found in {p}")

    changed = 0
    out = []
    pos = 0
    mark = "moe_config.swiglu_alpha"
    for m in matches:
        out.append(s[pos:m.end()])
        indent = m.group(1)
        # Inspect consecutive same-indent statements immediately following swiglu_limit
        # (do not match an indented sub-branch such as `if self.method == "MXFP8":`).
        after = s[m.end():]
        next_lines = after.splitlines()[:8]
        same_level_lines = []
        for ln in next_lines[1:] if next_lines and next_lines[0] == "" else next_lines:
            stripped = ln.strip()
            if not stripped:
                break
            if stripped.startswith("#"):
                continue
            cur_indent = len(ln) - len(ln.lstrip())
            if cur_indent != len(indent) or stripped.endswith(":"):
                break
            same_level_lines.append(ln)
        if not any(mark in ln for ln in same_level_lines):
            out.append(
                f"\n{indent}# swigluoai (gate * sigmoid(alpha * gate) * (up + 1)) on every FP4/FP8 kernel; 0.0 is SiLU."
                f"\n{indent}moe_config.swiglu_alpha = getattr(self, \"_swiglu_alpha\", 0.0)"
            )
            changed += 1
        pos = m.end()
    out.append(s[pos:])
    if changed:
        p.write_text("".join(out))
    return changed


def patch_kt_kernel(root: Path) -> int:
    n = 0
    n += add_nvfp4(
        root,
        "experts.py",
        "    if method in ",
        '        extra_kwargs["swiglu_limit"] = swiglu_limit\n        extra_kwargs["swiglu_alpha"] = swiglu_alpha\n',
    )
    n += add_nvfp4(
        root,
        "utils/amx.py",
        "        if swiglu_limit != 0.0 and method not in ",
        '            raise ValueError(\n                f"NativeMoEWrapper received swiglu_limit=',
    )
    n += add_nvfp4(
        root,
        "utils/amx.py",
        "        if self.swiglu_limit != 0.0 and self.method not in ",
        '            raise ValueError(\n                f"NativeMoEWrapper.load_weights: swiglu_limit=',
    )
    n += ensure_swiglu_alpha_after_limit(root, "utils/amx.py")
    return n


def main() -> None:
    root = Path(sys.argv[1])
    n = patch_kt_kernel(root)
    print(f"patched {n} places under {root}" if n else f"already patched {root}")


if __name__ == "__main__":
    main()
