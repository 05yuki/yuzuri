"""LLM-Fold12 (p12) 12-bit exact lossless BF16 linear weights for Yuzuri.

On where libyuzuri_p12.so is installed; SGLANG_P12_LINEAR=0 or YUZURI_P12=0 turns it off.
Hooks UnquantizedLinearMethod.{process_weights_after_loading, apply}:
- Packs 2D CUDA BF16 linear weights on GPU into 12-bit exact p12 planes (~25% VRAM reduction, 0 bit loss).
- Registers p12_sm / p12_ex as nn.Parameter so kt_lend (prefill-lend) automatically lends and restores them.
- Decode (M <= 16): fused CUDA GEMV decoding exact BF16 in registers.
- Prefill (M > 16): unpacks to scratch (inside kt_lend.scratch_region() when active) + cuBLAS BF16 GEMM.
"""
import os

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = ["srt/layers/quantization/unquant.py"]
_STATS = {"layers": 0, "bf16_bytes": 0, "p12_bytes": 0, "esc": 0, "elems": 0, "logged": False}
_MODEL = [None]  # the model while the loader processes its weights
_DIRECT_WEIGHT_CACHE = {}  # module class -> {child attr name: "Class.method"} for runtime direct .weight reads
_SETUP_METHOD_NAMES = frozenset({
    "__init__",
    "__post_init__",
    "load_weights",
    "post_load_weights",
    "process_weights_after_loading",
    "get_embed_and_head",
})
_SETUP_METHOD_PREFIXES = ("setup_", "_setup_", "_fold_", "_prewarm_", "_load_", "load_")
_META_ATTRS = frozenset({"dtype", "device", "is_cuda", "requires_grad"})


def _direct_weight_reads(cls):
    """Child submodule attribute names whose `.weight` tensor is read directly by runtime methods of `cls`
    (bypassing the child linear module's forward / apply), cached per class."""
    cached = _DIRECT_WEIGHT_CACHE.get(cls)
    if cached is not None:
        return cached
    import dis
    import inspect

    hits = {}
    for base in cls.__mro__:
        if base.__module__.startswith(("torch.", "builtins")):
            continue
        for mname, fn in base.__dict__.items():
            if mname in _SETUP_METHOD_NAMES or mname.startswith(_SETUP_METHOD_PREFIXES):
                continue
            if isinstance(fn, (staticmethod, classmethod)):
                fn = fn.__func__
            elif isinstance(fn, property):
                fn = fn.fget
            if fn is None:
                continue
            try:
                fn = inspect.unwrap(fn)
            except Exception:
                pass
            code = getattr(fn, "__code__", None)
            if code is None:
                continue
            ins = list(dis.get_instructions(code))
            for i in range(len(ins) - 1):
                a, b = ins[i], ins[i + 1]
                if a.opname == "LOAD_ATTR" and b.opname == "LOAD_ATTR" and b.argval == "weight":
                    if i + 2 < len(ins) and ins[i + 2].opname == "LOAD_ATTR" and ins[i + 2].argval in _META_ATTRS:
                        continue
                    hits.setdefault(a.argval, f"{base.__name__}.{mname}")
    _DIRECT_WEIGHT_CACHE[cls] = hits
    return hits


def _read_elsewhere(w, layer=None):
    """The module attribute or runtime method through which the model also reads w's bytes (a stack of several weights
    the model made and multiplies by itself, or a parent module whose runtime method passes `self.<child>.weight`
    directly to a kernel), or None. Such a weight is not packed: its BF16 bytes stay for that caller, and planes beside
    them would hold the rows twice."""
    import torch

    model = _MODEL[0]
    if model is None or w.numel() == 0:
        return None
    lo, hi = w.data_ptr(), w.data_ptr() + w.numel() * w.element_size()
    for mod in model.modules():
        if layer is not None and mod is not layer:
            reads = _direct_weight_reads(type(mod))
            if reads:
                for attr, child in mod._modules.items():
                    if child is layer and attr in reads:
                        return f"{reads[attr]} ({attr}.weight)"
        for attr, val in vars(mod).items():
            if not torch.is_tensor(val) or isinstance(val, torch.nn.Parameter) or not val.is_cuda or val.numel() == 0:
                continue
            a0 = val.data_ptr()
            if a0 < hi and lo < a0 + val.numel() * val.element_size():
                return f"{type(mod).__name__}.{attr}"
    return None


def _enabled() -> bool:
    from yuzuri.tree.srt.layers.quantization import p12_runtime

    return p12_runtime.switched_on(os.environ.get("SGLANG_P12_LINEAR"))


def _install(m):
    import torch
    import torch.nn as nn

    if getattr(m, "_is_hip", False) or getattr(m, "_is_npu", False) or getattr(m, "_is_cpu", False):
        return

    cls = getattr(m, "UnquantizedLinearMethod", None)
    if cls is None:
        return

    min_elems = int(os.environ.get("SGLANG_P12_MIN_ELEMS", "131072") or 131072)
    skip_lm_head = os.environ.get("SGLANG_P12_SKIP_LM_HEAD", "0") == "1"

    def _pack_layer(layer: nn.Module) -> None:
        if not _enabled():
            return
        if getattr(layer, "_p12_packed", False):
            return
        w = getattr(layer, "weight", None)
        if w is None or not isinstance(w, torch.Tensor):
            return
        if not w.is_cuda or w.dtype != torch.bfloat16 or w.dim() != 2:
            return
        rows, cols = w.shape
        if cols % 16 != 0 or rows * cols < min_elems:
            return
        if type(layer).__name__ in ("ParallelLMHead", "VocabParallelEmbedding") or getattr(layer, "org_vocab_size", None) is not None:
            return

        held = _read_elsewhere(w, layer)
        if held is not None:
            _STATS.setdefault("kept", {}).setdefault(held, [0, 0])
            _STATS["kept"][held][0] += 1
            _STATS["kept"][held][1] += rows * cols * 2
            return

        from yuzuri.tree.srt.layers.quantization import p12_runtime

        sm, ex, rowptr, ecol, ev, base, n_esc = p12_runtime.pack_linear_bf16_gpu(w.data)
        dev = w.device
        orig_dtype = w.dtype

        # Register bulk planes as nn.Parameter so kt_lend automatically lends/restores them.
        layer.register_parameter("p12_sm", nn.Parameter(sm, requires_grad=False))
        layer.register_parameter("p12_ex", nn.Parameter(ex, requires_grad=False))
        # Small CSR escape metadata stays resident as non-persistent buffers.
        layer.register_buffer("p12_rowptr", rowptr, persistent=False)
        layer.register_buffer("p12_ecol", ecol, persistent=False)
        layer.register_buffer("p12_ev", ev, persistent=False)
        layer._p12_base = int(base)
        layer._p12_shape = (int(rows), int(cols))
        layer._p12_packed = True

        # Free the original BF16 weight storage while keeping layer.weight.dtype / .device valid.
        w.data = torch.empty((0,), dtype=orig_dtype, device=dev)
        torch.cuda.empty_cache()  # the BF16 rows' segment goes back before anything lasting is put in it

        bf16_b = rows * cols * 2
        p12_b = sm.nbytes + ex.nbytes + rowptr.nbytes + ecol.nbytes + ev.nbytes
        _STATS["layers"] += 1
        _STATS["bf16_bytes"] += bf16_b
        _STATS["p12_bytes"] += p12_b
        _STATS["esc"] += n_esc
        _STATS["elems"] += rows * cols

    def _make_process(orig):
        def process_weights_after_loading(self, layer):
            orig(self, layer)
            _pack_layer(layer)
        return process_weights_after_loading

    def _make_apply(orig):
        def apply(self, layer, x, bias=None):
            if getattr(layer, "_p12_packed", False):
                if not _STATS["logged"] and _STATS["layers"] > 0:
                    _STATS["logged"] = True
                    b0, b1 = _STATS["bf16_bytes"] / (1 << 20), _STATS["p12_bytes"] / (1 << 20)
                    ep = 100.0 * _STATS["esc"] / max(_STATS["elems"], 1)
                    print(f"[yuzuri] p12-linear: {_STATS['layers']} layers, {b0:.1f} MiB bf16 -> {b1:.1f} MiB p12 (saved {b0 - b1:.1f} MiB, esc {ep:.4f}%)", flush=True)
                    for held, (n, nb) in _STATS.get("kept", {}).items():
                        print(f"[yuzuri] p12-linear: {n} weights ({nb / (1 << 20):.1f} MiB) stay BF16: the model reads them through {held}", flush=True)
                from yuzuri.tree.srt.layers.quantization import p12_runtime

                rows, cols = layer._p12_shape
                return p12_runtime.linear_forward(
                    layer.p12_sm,
                    layer.p12_ex,
                    layer.p12_rowptr,
                    layer.p12_ecol,
                    layer.p12_ev,
                    layer._p12_base,
                    rows,
                    cols,
                    x,
                    bias=bias,
                )
            return orig(self, layer, x, bias)
        return apply

    wrap(cls, "process_weights_after_loading", ["self", "layer"], _make_process)
    wrap(cls, "apply", ["self", "layer", "x", "bias"], _make_apply)


after_import("sglang.srt.layers.quantization.unquant", _install)


def _pack_lm_head(model) -> None:
    import torch
    import torch.nn as nn

    if not _enabled() or os.environ.get("SGLANG_P12_SKIP_LM_HEAD", "0") == "1":
        return
    try:
        from sglang.srt.server_args import get_global_server_args
        sa = get_global_server_args()
        if sa is not None and getattr(sa, "enable_fp32_lm_head", False):
            return
    except Exception:
        pass
    lp = getattr(model, "logits_processor", None)
    if lp is not None and (getattr(lp, "use_fp32_lm_head", False) or getattr(lp, "use_fp32_lm_head_output", False)):
        return
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        return
    if getattr(lm_head, "_p12_packed", False):
        return
    # Skip tied embeddings (embed_tokens shares storage with lm_head)
    embed = getattr(getattr(model, "model", None), "embed_tokens", None)
    w = getattr(lm_head, "weight", None)
    if w is None or not isinstance(w, torch.Tensor):
        return
    if embed is not None and getattr(embed, "weight", None) is not None and embed.weight.data_ptr() == w.data_ptr():
        return
    if not w.is_cuda or w.dtype != torch.bfloat16 or w.dim() != 2:
        return
    rows, cols = w.shape
    if cols % 16 != 0 or rows * cols < 131072:
        return

    from yuzuri.tree.srt.layers.quantization import p12_runtime

    sm, ex, rowptr, ecol, ev, base, n_esc = p12_runtime.pack_linear_bf16_gpu(w.data)
    dev = w.device
    lm_head.register_parameter("p12_sm", nn.Parameter(sm, requires_grad=False))
    lm_head.register_parameter("p12_ex", nn.Parameter(ex, requires_grad=False))
    lm_head.register_buffer("p12_rowptr", rowptr, persistent=False)
    lm_head.register_buffer("p12_ecol", ecol, persistent=False)
    lm_head.register_buffer("p12_ev", ev, persistent=False)
    lm_head._p12_base = int(base)
    lm_head._p12_shape = (int(rows), int(cols))
    lm_head._p12_packed = True
    w.data = torch.empty((0,), dtype=w.dtype, device=dev)
    torch.cuda.empty_cache()  # the BF16 rows' segment goes back before anything lasting is put in it

    bf16_b = rows * cols * 2
    p12_b = sm.nbytes + ex.nbytes + rowptr.nbytes + ecol.nbytes + ev.nbytes
    _STATS["layers"] += 1
    _STATS["bf16_bytes"] += bf16_b
    _STATS["p12_bytes"] += p12_b
    _STATS["esc"] += n_esc
    _STATS["elems"] += rows * cols


def _install_logits(m):
    cls = getattr(m, "LogitsProcessor", None)
    if cls is None:
        return

    def _make_compute(orig):
        def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, out=None):
            if getattr(lm_head, "_p12_packed", False) and not (
                getattr(self, "use_fp32_lm_head", False) or getattr(self, "use_fp32_lm_head_output", False)
            ):
                from yuzuri.tree.srt.layers.quantization import p12_runtime

                rows, cols = lm_head._p12_shape
                res = p12_runtime.linear_forward(
                    lm_head.p12_sm, lm_head.p12_ex, lm_head.p12_rowptr,
                    lm_head.p12_ecol, lm_head.p12_ev, lm_head._p12_base,
                    rows, cols, hidden_states, bias=embedding_bias,
                )
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            return orig(self, hidden_states, lm_head, embedding_bias, out=out)

        return _compute_lm_head

    wrap(cls, "_compute_lm_head", ["self", "hidden_states", "lm_head", "embedding_bias", "out"], _make_compute)


def _install_loader(m):
    L = getattr(m, "DefaultModelLoader", None)
    if L is None:
        return

    def _make_postprocess(orig):
        def postprocess_weights(model, target_device):
            _MODEL[0] = model
            try:
                got = orig(model, target_device)
                _pack_lm_head(model)
            finally:
                _MODEL[0] = None
            return got

        return postprocess_weights

    wrap(L, "postprocess_weights", ["model", "target_device"], _make_postprocess)


after_import("sglang.srt.layers.logits_processor", _install_logits)
after_import("sglang.srt.model_loader.loader", _install_loader)
