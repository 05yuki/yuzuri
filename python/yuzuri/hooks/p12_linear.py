"""LLM-Fold12 (p12) 12-bit exact lossless BF16 linear weights for Yuzuri.

On where libyuzuri_p12.so is installed; SGLANG_P12_LINEAR=0 or YUZURI_P12=0 turns it off.
Hooks:
- UnquantizedLinearMethod.{process_weights_after_loading, apply}: packs 2D CUDA BF16 linears (~25% VRAM saved, 0-bit loss).
- Qwen3_5GatedDeltaNet._forward_input_proj: packs fused BF16 _fused_in_proj_weight (in_proj_qkvz + in_proj_ba).
- GatedResidual / hc_mix: packs input_mix_weight_down & input_mix_weight_up (unless KT_HC_MIX_FP8=1).
- LogitsProcessor._compute_lm_head: packs target lm_head (skips draft models that share target lm_head).
- Registers p12_sm / p12_ex as nn.Parameter so kt_lend (prefill-lend) automatically lends and restores them.
- Decode (M <= 16): fused CUDA GEMV decoding exact BF16 in registers (covers M=1 decode and MTP verify M=2..16).
- Prefill (M > 16): unpacks to bounded scratch (inside kt_lend.scratch_region() when active) + cuBLAS BF16 GEMM.
"""
import os

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = ["srt/layers/quantization/unquant.py"]
_STATS = {
    "layers": 0,
    "gdn_fused": 0,
    "hc_mix": 0,
    "bf16_bytes": 0,
    "p12_bytes": 0,
    "esc": 0,
    "elems": 0,
    "logged": False,
}
_MODEL = [None]  # the model while the loader processes its weights
_DIRECT_WEIGHT_CACHE = {}
_HC_CUDA_LIB = [None]
_HC_CUDA_TPART = {}


def _get_hc_cuda_lib():
    if _HC_CUDA_LIB[0] is not None:
        return _HC_CUDA_LIB[0] or None
    import ctypes
    so = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libyuzuri_hc_mix_p12.so")
    if not os.path.isfile(so):
        _HC_CUDA_LIB[0] = False
        return None
    try:
        lib = ctypes.CDLL(so)
        lib.launch_v4.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_uint32]
            + [ctypes.c_void_p] * 5 + [ctypes.c_uint32]
            + [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        _HC_CUDA_LIB[0] = lib
        return lib
    except Exception:
        _HC_CUDA_LIB[0] = False
        return None  # module class -> {child attr name: "Class.method"} for runtime direct .weight reads
_HC_GATE_KERNEL = [None]
_HC_FUSED_KERNELS = [None]
_HC_TBUFS = {}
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


def _maybe_log_stats() -> None:
    if not _STATS["logged"] and _STATS["layers"] > 0:
        _STATS["logged"] = True
        b0, b1 = _STATS["bf16_bytes"] / (1 << 20), _STATS["p12_bytes"] / (1 << 20)
        ep = 100.0 * _STATS["esc"] / max(_STATS["elems"], 1)
        extras = []
        if _STATS["gdn_fused"]:
            extras.append(f"{_STATS['gdn_fused']} gdn_fused")
        if _STATS["hc_mix"]:
            extras.append(f"{_STATS['hc_mix']} hc_mix")
        extra_s = f" (incl. {', '.join(extras)})" if extras else ""
        print(
            f"[yuzuri] p12-linear: {_STATS['layers']} layers{extra_s}, "
            f"{b0:.1f} MiB bf16 -> {b1:.1f} MiB p12 (saved {b0 - b1:.1f} MiB, esc {ep:.4f}%)",
            flush=True,
        )
        for held, (n, nb) in _STATS.get("kept", {}).items():
            if n > 0:
                print(
                    f"[yuzuri] p12-linear: {n} weights ({nb / (1 << 20):.1f} MiB) stay BF16: "
                    f"the model reads them through {held}",
                    flush=True,
                )


def _get_hc_gate_mean_kernel():
    k = _HC_GATE_KERNEL[0]
    if k is not None:
        return k
    import triton
    import triton.language as tl

    @triton.jit
    def _hc_gate_mean_p12(x_ptr, g_ptr, out_ptr, HS: tl.constexpr, HC: tl.constexpr, BJ: tl.constexpr):
        row = tl.program_id(0)
        pid_j = tl.program_id(1)
        j = pid_j * BJ + tl.arange(0, BJ)
        mj = j < HS
        acc = tl.zeros((BJ,), dtype=tl.float32)
        base = row * (HC * HS)
        for c in tl.static_range(HC):
            off = base + c * HS + j
            gv = tl.load(g_ptr + off, mask=mj, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + off, mask=mj, other=0.0).to(tl.float32)
            acc += tl.sigmoid(gv) * xv
        tl.store(out_ptr + row * HS + j, (acc * (1.0 / HC)).to(out_ptr.dtype.element_ty), mask=mj)

    _HC_GATE_KERNEL[0] = _hc_gate_mean_p12
    return _hc_gate_mean_p12


def _hc_gate_mean_run(x, g, hc, hs, out=None):
    import torch
    import triton

    rows = x.shape[0]
    if out is None:
        out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    if not x.is_contiguous():
        x = x.contiguous()
    if not g.is_contiguous():
        g = g.contiguous()
    k = _get_hc_gate_mean_kernel()
    bj = 256 if hs >= 256 else 64
    k[(rows, triton.cdiv(hs, bj))](x, g, out, HS=hs, HC=hc, BJ=bj, num_warps=4)
    return out


def _install(m):
    import torch
    import torch.nn as nn

    if getattr(m, "_is_hip", False) or getattr(m, "_is_npu", False) or getattr(m, "_is_cpu", False):
        return

    cls = getattr(m, "UnquantizedLinearMethod", None)
    if cls is None:
        return

    min_elems = int(os.environ.get("SGLANG_P12_MIN_ELEMS", "131072") or 131072)

    def _pack_layer(layer: nn.Module) -> None:
        spill_dev = getattr(layer, "_p12_cpu_spill", None)
        w = getattr(layer, "weight", None)
        if spill_dev is not None and isinstance(w, torch.Tensor) and not w.is_cuda:
            w.data = w.data.to(spill_dev)
            layer._p12_cpu_spill = None
        if not _enabled():
            return
        if getattr(layer, "_p12_packed", False):
            return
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
                _maybe_log_stats()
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

    def _make_create(orig):
        def create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        ):
            if _enabled() and params_dtype == torch.bfloat16 and torch.cuda.is_available():
                def_dev = torch.get_default_device()
                if def_dev.type == "cuda":
                    need = int(sum(output_partition_sizes)) * int(input_size_per_partition) * 2
                    free_b, _ = torch.cuda.mem_get_info(def_dev)
                    if free_b < need + (4096 << 20):
                        with torch.device("cpu"):
                            got = orig(
                                self, layer, input_size_per_partition, output_partition_sizes,
                                input_size, output_size, params_dtype, **extra_weight_attrs,
                            )
                        layer._p12_cpu_spill = def_dev
                        return got
            return orig(
                self, layer, input_size_per_partition, output_partition_sizes,
                input_size, output_size, params_dtype, **extra_weight_attrs,
            )
        return create_weights

    wrap(cls, "create_weights", [
        "self", "layer", "input_size_per_partition", "output_partition_sizes",
        "input_size", "output_size", "params_dtype", "...",
    ], _make_create)
    wrap(cls, "process_weights_after_loading", ["self", "layer"], _make_process)
    wrap(cls, "apply", ["self", "layer", "x", "bias"], _make_apply)


def _pack_one_fused_in_proj(mod) -> bool:
    import torch
    import torch.nn as nn

    if getattr(mod, "_p12_fused_packed", False):
        return False
    if getattr(mod, "_fused_in_proj_fp8_scale", None) is not None:
        return False
    fw = getattr(mod, "_fused_in_proj_weight", None)
    if not (
        fw is not None
        and isinstance(fw, torch.Tensor)
        and fw.is_cuda
        and fw.dim() == 2
        and fw.dtype == torch.bfloat16
        and fw.shape[1] % 16 == 0
        and hasattr(mod, "in_proj_qkvz")
        and hasattr(mod, "in_proj_ba")
        and getattr(mod, "_fused_in_proj_qkvz_width", 0) > 0
    ):
        return False

    from yuzuri.tree.srt.layers.quantization import p12_runtime

    rows, cols = fw.shape
    dev = fw.device
    sm, ex, rowptr, ecol, ev, base, n_esc = p12_runtime.pack_linear_bf16_gpu(fw)
    mod.register_parameter("p12_fused_sm", nn.Parameter(sm, requires_grad=False))
    mod.register_parameter("p12_fused_ex", nn.Parameter(ex, requires_grad=False))
    mod.register_buffer("p12_fused_rowptr", rowptr, persistent=False)
    mod.register_buffer("p12_fused_ecol", ecol, persistent=False)
    mod.register_buffer("p12_fused_ev", ev, persistent=False)
    mod._p12_fused_base = int(base)
    mod._p12_fused_shape = (int(rows), int(cols))
    mod._p12_fused_packed = True

    # Detach fused tensor and both child alias views so the BF16 storage returns to CUDA immediately.
    mod._fused_in_proj_weight = None
    mod.in_proj_qkvz.weight.data = torch.empty((0,), dtype=torch.bfloat16, device=dev)
    mod.in_proj_ba.weight.data = torch.empty((0,), dtype=torch.bfloat16, device=dev)
    del fw
    torch.cuda.empty_cache()

    bf16_b = rows * cols * 2
    p12_b = sm.nbytes + ex.nbytes + rowptr.nbytes + ecol.nbytes + ev.nbytes
    _STATS["layers"] += 1
    _STATS["gdn_fused"] += 1
    _STATS["bf16_bytes"] += bf16_b
    _STATS["p12_bytes"] += p12_b
    _STATS["esc"] += n_esc
    _STATS["elems"] += rows * cols
    cls_prefix = f"{type(mod).__name__}."
    kept = _STATS.get("kept", {})
    for k in [k for k in kept if k.startswith(cls_prefix)]:
        kept.pop(k, None)
    return True


def _pack_one_gated_residual(mod) -> bool:
    import torch
    import torch.nn as nn

    if type(mod).__name__ != "GatedResidual":
        return False
    wd_lin = getattr(mod, "input_mix_weight_down", None)
    wu_lin = getattr(mod, "input_mix_weight_up", None)
    if wd_lin is None or wu_lin is None:
        return False
    if getattr(wd_lin, "_p12_packed", False) or getattr(wu_lin, "_p12_packed", False):
        return False
    wd = getattr(wd_lin, "weight", None)
    wu = getattr(wu_lin, "weight", None)
    if wd is None or wu is None:
        return False
    if not (
        wd.is_cuda and wu.is_cuda
        and wd.dtype == torch.bfloat16 and wu.dtype == torch.bfloat16
        and wd.dim() == 2 and wu.dim() == 2
        and wd.shape[1] % 16 == 0 and wu.shape[1] % 16 == 0
    ):
        return False

    from yuzuri.tree.srt.layers.quantization import p12_runtime

    use_hc_cuda = _get_hc_cuda_lib() is not None
    hc_cnt = int(getattr(mod, "hc_count", None) or getattr(mod, "hc", 4) or 4)
    for is_up, (lin, w) in enumerate(((wd_lin, wd), (wu_lin, wu))):
        rows, cols = w.shape
        dev = w.device
        orig_dtype = w.dtype
        w_src = w.data
        contig_up = False
        if is_up == 1 and use_hc_cuda and hc_cnt == 4 and rows % hc_cnt == 0 and cols % 16 == 0:
            hs_dim = rows // hc_cnt
            w_src = w_src.view(hc_cnt, hs_dim, cols).transpose(0, 1).contiguous().view(rows, cols)
            contig_up = True
        sm, ex, rowptr, ecol, ev, base, n_esc = p12_runtime.pack_linear_bf16_gpu(w_src)
        lin._p12_hc_contig = contig_up
        lin.register_parameter("p12_sm", nn.Parameter(sm, requires_grad=False))
        lin.register_parameter("p12_ex", nn.Parameter(ex, requires_grad=False))
        lin.register_buffer("p12_rowptr", rowptr, persistent=False)
        lin.register_buffer("p12_ecol", ecol, persistent=False)
        lin.register_buffer("p12_ev", ev, persistent=False)
        lin._p12_base = int(base)
        lin._p12_shape = (int(rows), int(cols))
        lin._p12_packed = True
        w.data = torch.empty((0,), dtype=orig_dtype, device=dev)
        w._p12_hc_mod = lin
        torch.cuda.empty_cache()

        bf16_b = rows * cols * 2
        p12_b = sm.nbytes + ex.nbytes + rowptr.nbytes + ecol.nbytes + ev.nbytes
        _STATS["layers"] += 1
        _STATS["bf16_bytes"] += bf16_b
        _STATS["p12_bytes"] += p12_b
        _STATS["esc"] += n_esc
        _STATS["elems"] += rows * cols

    _STATS["hc_mix"] += 1
    return True


def _pack_extra_modules(model) -> None:
    """Pack GDN _fused_in_proj_weight and GatedResidual hc_mix weights before kt_lend.after_load(),
    closing each decoder layer's VMM span as it finishes to avoid transient VRAM spikes."""
    if not _enabled():
        return
    import torch

    skip_gdn = os.environ.get("SGLANG_P12_SKIP_GDN", "0") == "1"
    hc_env = os.environ.get("SGLANG_P12_SKIP_HC_MIX")
    if os.environ.get("KT_HC_MIX_FP8", "0") == "1":
        skip_hc = True
    elif hc_env is not None:
        skip_hc = hc_env == "1"
    else:
        # Auto-select: p12 fused Split-K hc_mix wins on MTP verify (M=2..4: -3.9 ms/step & -300 MiB/card),
        # while M=1 non-MTP keeps the faster BF16 Triton hc_mix_m1 kernel unless SGLANG_P12_SKIP_HC_MIX=0.
        has_spec = False
        try:
            from sglang.srt.server_args import get_global_server_args

            sa = get_global_server_args()
            has_spec = bool(sa is not None and getattr(sa, "speculative_algorithm", None))
        except Exception:
            has_spec = False
        skip_hc = (not has_spec) and (_get_hc_cuda_lib() is None)
    if skip_gdn and skip_hc:
        return

    try:
        from sglang.srt.layers.moe import kt_lend
    except ImportError:
        kt_lend = None

    cur = cur_mod = None

    def close():
        if cur_mod is not None and kt_lend is not None:
            kt_lend.after_module(cur_mod)
            torch.cuda.empty_cache()

    for _, mod in model.named_modules():
        i = getattr(mod, "_kt_lend_layer", None)
        if i is not None and i != cur:
            close()
            cur, cur_mod = i, mod
        if not skip_gdn:
            _pack_one_fused_in_proj(mod)
        if not skip_hc:
            _pack_one_gated_residual(mod)
    close()


def _pack_lm_head(model) -> None:
    import torch
    import torch.nn as nn

    if not _enabled() or os.environ.get("SGLANG_P12_SKIP_LM_HEAD", "0") == "1":
        return
    # Skip MTP draft models that immediately replace lm_head with the target's shared lm_head.
    if hasattr(model, "set_lm_head_from_target"):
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
    lm_head = getattr(model, "lm_head", None) or getattr(getattr(model, "language_model", None), "lm_head", None)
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


def _install_qwen35(m):
    import torch

    cls = getattr(m, "Qwen3_5GatedDeltaNet", None)
    if cls is None:
        return

    def _make_fwd(orig):
        def _forward_input_proj(self, hidden_states):
            if (
                getattr(self, "_p12_fused_packed", False)
                and not isinstance(hidden_states, tuple)
                and hidden_states.is_cuda
                and hidden_states.dtype in (torch.bfloat16, torch.float16)
            ):
                _maybe_log_stats()
                from yuzuri.tree.srt.layers.quantization import p12_runtime

                rows, cols = self._p12_fused_shape
                fused_out = p12_runtime.linear_forward(
                    self.p12_fused_sm,
                    self.p12_fused_ex,
                    self.p12_fused_rowptr,
                    self.p12_fused_ecol,
                    self.p12_fused_ev,
                    self._p12_fused_base,
                    rows,
                    cols,
                    hidden_states,
                    bias=None,
                )
                w1 = self._fused_in_proj_qkvz_width
                return fused_out[:, :w1], fused_out[:, w1:]
            return orig(self, hidden_states)

        return _forward_input_proj

    wrap(cls, "_forward_input_proj", ["self", "hidden_states"], _make_fwd)



def _get_hc_fused_p12_kernels():
    ks = _HC_FUSED_KERNELS[0]
    if ks is not None:
        return ks
    import triton
    import triton.language as tl

    @triton.jit
    def _hc_down_p12_sk(
        x_u32_ptr, x_bf16_ptr, sm_u16_ptr, ex_ptr, rowptr_ptr, ecol_ptr, ev_ptr, t_ptr,
        base_u32,
        M: tl.constexpr, K_HALF: tl.constexpr, LOW: tl.constexpr,
        BN: tl.constexpr, BK_HALF: tl.constexpr, SPLIT_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        n0 = pid_n * BN
        n = n0 + tl.arange(0, BN)
        mn = n < LOW
        k_per = K_HALF // SPLIT_K
        k_start = pid_k * k_per

        acc0 = tl.zeros((BN,), dtype=tl.float32)
        acc1 = tl.zeros((BN,), dtype=tl.float32)
        acc2 = tl.zeros((BN,), dtype=tl.float32)
        acc3 = tl.zeros((BN,), dtype=tl.float32)

        for k0 in range(k_start, k_start + k_per, BK_HALF):
            k2 = k0 + tl.arange(0, BK_HALF)
            off = n[:, None] * K_HALF + k2[None, :]
            sm_p = tl.load(sm_u16_ptr + off, mask=mn[:, None], other=0).to(tl.uint32)
            ex_p = tl.load(ex_ptr + off, mask=mn[:, None], other=0xFF).to(tl.uint32)

            s0 = sm_p & 0xFF
            e0 = ex_p & 0x0F
            w0 = tl.where(e0 == 15, 0, ((s0 & 0x80) << 8) | ((e0 + base_u32) << 7) | (s0 & 0x7F)).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

            s1 = (sm_p >> 8) & 0xFF
            e1 = (ex_p >> 4) & 0x0F
            w1 = tl.where(e1 == 15, 0, ((s1 & 0x80) << 8) | ((e1 + base_u32) << 7) | (s1 & 0x7F)).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

            xp0 = tl.load(x_u32_ptr + k2)
            x0_0 = (xp0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            x0_1 = ((xp0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            acc0 += tl.sum(w0 * x0_0[None, :] + w1 * x0_1[None, :], axis=1)

            if M >= 2:
                xp1 = tl.load(x_u32_ptr + K_HALF + k2)
                x1_0 = (xp1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                x1_1 = ((xp1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                acc1 += tl.sum(w0 * x1_0[None, :] + w1 * x1_1[None, :], axis=1)
            if M >= 3:
                xp2 = tl.load(x_u32_ptr + 2 * K_HALF + k2)
                x2_0 = (xp2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                x2_1 = ((xp2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                acc2 += tl.sum(w0 * x2_0[None, :] + w1 * x2_1[None, :], axis=1)
            if M >= 4:
                xp3 = tl.load(x_u32_ptr + 3 * K_HALF + k2)
                x3_0 = (xp3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                x3_1 = ((xp3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                acc3 += tl.sum(w0 * x3_0[None, :] + w1 * x3_1[None, :], axis=1)

        if pid_k == 0:
            rs_v = tl.load(rowptr_ptr + n, mask=mn, other=0)
            re_v = tl.load(rowptr_ptr + n + 1, mask=mn, other=0)
            if tl.max(re_v - rs_v, axis=0) > 0:
                K_FULL = K_HALF * 2
                for bi in tl.static_range(BN):
                    row_i = n0 + bi
                    if row_i < LOW:
                        rs = tl.load(rowptr_ptr + row_i)
                        re = tl.load(rowptr_ptr + row_i + 1)
                        if rs < re:
                            e0_acc = 0.0
                            e1_acc = 0.0
                            e2_acc = 0.0
                            e3_acc = 0.0
                            for idx in range(rs, re):
                                col = tl.load(ecol_ptr + idx)
                                val = tl.load(ev_ptr + idx)
                                e0_acc += val * tl.load(x_bf16_ptr + col).to(tl.float32)
                                if M >= 2:
                                    e1_acc += val * tl.load(x_bf16_ptr + K_FULL + col).to(tl.float32)
                                if M >= 3:
                                    e2_acc += val * tl.load(x_bf16_ptr + 2 * K_FULL + col).to(tl.float32)
                                if M >= 4:
                                    e3_acc += val * tl.load(x_bf16_ptr + 3 * K_FULL + col).to(tl.float32)
                            mask_bi = tl.arange(0, BN) == bi
                            acc0 += tl.where(mask_bi, e0_acc, 0.0)
                            if M >= 2:
                                acc1 += tl.where(mask_bi, e1_acc, 0.0)
                            if M >= 3:
                                acc2 += tl.where(mask_bi, e2_acc, 0.0)
                            if M >= 4:
                                acc3 += tl.where(mask_bi, e3_acc, 0.0)

        tl.store(t_ptr + pid_k * LOW + n, acc0, mask=mn)
        if M >= 2:
            tl.store(t_ptr + (SPLIT_K + pid_k) * LOW + n, acc1, mask=mn)
        if M >= 3:
            tl.store(t_ptr + (2 * SPLIT_K + pid_k) * LOW + n, acc2, mask=mn)
        if M >= 4:
            tl.store(t_ptr + (3 * SPLIT_K + pid_k) * LOW + n, acc3, mask=mn)

    @triton.jit
    def _hc_up_p12_sk(
        x_bf16_ptr, sm_u16_ptr, ex_ptr, rowptr_ptr, ecol_ptr, ev_ptr, t_ptr, out_ptr,
        base_u32,
        M: tl.constexpr, HS: tl.constexpr, LOW: tl.constexpr, LOW_HALF: tl.constexpr, LOW_HALF_PAD: tl.constexpr,
        HC: tl.constexpr, BJ: tl.constexpr, SPLIT_K: tl.constexpr, inv_hc,
    ):
        pid_j = tl.program_id(0)
        j0 = pid_j * BJ
        j = j0 + tl.arange(0, BJ)
        mj = j < HS
        rh = tl.arange(0, LOW_HALF_PAD)
        mrh = rh < LOW_HALF
        r0 = rh * 2
        r1 = r0 + 1

        a0_e = tl.zeros((LOW_HALF_PAD,), dtype=tl.float32)
        a0_o = tl.zeros((LOW_HALF_PAD,), dtype=tl.float32)
        for sk in tl.static_range(SPLIT_K):
            a0_e += tl.load(t_ptr + sk * LOW + r0, mask=mrh, other=0.0)
            a0_o += tl.load(t_ptr + sk * LOW + r1, mask=mrh, other=0.0)
        a0_e *= inv_hc
        a0_o *= inv_hc
        t0_e = (a0_e * tl.sigmoid(a0_e)).to(tl.bfloat16).to(tl.float32)
        t0_o = (a0_o * tl.sigmoid(a0_o)).to(tl.bfloat16).to(tl.float32)

        if M >= 2:
            a1_e = tl.zeros((LOW_HALF_PAD,), dtype=tl.float32)
            a1_o = tl.zeros((LOW_HALF_PAD,), dtype=tl.float32)
            for sk in tl.static_range(SPLIT_K):
                a1_e += tl.load(t_ptr + (SPLIT_K + sk) * LOW + r0, mask=mrh, other=0.0)
                a1_o += tl.load(t_ptr + (SPLIT_K + sk) * LOW + r1, mask=mrh, other=0.0)
            a1_e *= inv_hc
            a1_o *= inv_hc
            t1_e = (a1_e * tl.sigmoid(a1_e)).to(tl.bfloat16).to(tl.float32)
            t1_o = (a1_o * tl.sigmoid(a1_o)).to(tl.bfloat16).to(tl.float32)
        if M >= 3:
            a2_e = tl.zeros((LOW_HALF_PAD,), dtype=tl.float32)
            a2_o = tl.zeros((LOW_HALF_PAD,), dtype=tl.float32)
            for sk in tl.static_range(SPLIT_K):
                a2_e += tl.load(t_ptr + (2 * SPLIT_K + sk) * LOW + r0, mask=mrh, other=0.0)
                a2_o += tl.load(t_ptr + (2 * SPLIT_K + sk) * LOW + r1, mask=mrh, other=0.0)
            a2_e *= inv_hc
            a2_o *= inv_hc
            t2_e = (a2_e * tl.sigmoid(a2_e)).to(tl.bfloat16).to(tl.float32)
            t2_o = (a2_o * tl.sigmoid(a2_o)).to(tl.bfloat16).to(tl.float32)
        if M >= 4:
            a3_e = tl.zeros((LOW_HALF_PAD,), dtype=tl.float32)
            a3_o = tl.zeros((LOW_HALF_PAD,), dtype=tl.float32)
            for sk in tl.static_range(SPLIT_K):
                a3_e += tl.load(t_ptr + (3 * SPLIT_K + sk) * LOW + r0, mask=mrh, other=0.0)
                a3_o += tl.load(t_ptr + (3 * SPLIT_K + sk) * LOW + r1, mask=mrh, other=0.0)
            a3_e *= inv_hc
            a3_o *= inv_hc
            t3_e = (a3_e * tl.sigmoid(a3_e)).to(tl.bfloat16).to(tl.float32)
            t3_o = (a3_o * tl.sigmoid(a3_o)).to(tl.bfloat16).to(tl.float32)

        out0 = tl.zeros((BJ,), dtype=tl.float32)
        out1 = tl.zeros((BJ,), dtype=tl.float32)
        out2 = tl.zeros((BJ,), dtype=tl.float32)
        out3 = tl.zeros((BJ,), dtype=tl.float32)
        K_FULL = HC * HS

        for g in tl.static_range(HC):
            row = g * HS + j
            off = row[:, None] * LOW_HALF + rh[None, :]
            mask_w = mj[:, None] & mrh[None, :]
            sm_p = tl.load(sm_u16_ptr + off, mask=mask_w, other=0).to(tl.uint32)
            ex_p = tl.load(ex_ptr + off, mask=mask_w, other=0xFF).to(tl.uint32)

            s0 = sm_p & 0xFF
            e0 = ex_p & 0x0F
            w0 = tl.where(e0 == 15, 0, ((s0 & 0x80) << 8) | ((e0 + base_u32) << 7) | (s0 & 0x7F)).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            s1 = (sm_p >> 8) & 0xFF
            e1 = (ex_p >> 4) & 0x0F
            w1 = tl.where(e1 == 15, 0, ((s1 & 0x80) << 8) | ((e1 + base_u32) << 7) | (s1 & 0x7F)).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

            acc0 = tl.sum(w0 * t0_e[None, :] + w1 * t0_o[None, :], axis=1)
            if M >= 2:
                acc1 = tl.sum(w0 * t1_e[None, :] + w1 * t1_o[None, :], axis=1)
            if M >= 3:
                acc2 = tl.sum(w0 * t2_e[None, :] + w1 * t2_o[None, :], axis=1)
            if M >= 4:
                acc3 = tl.sum(w0 * t3_e[None, :] + w1 * t3_o[None, :], axis=1)

            rs_v = tl.load(rowptr_ptr + row, mask=mj, other=0)
            re_v = tl.load(rowptr_ptr + row + 1, mask=mj, other=0)
            if tl.max(re_v - rs_v, axis=0) > 0:
                for bi in tl.static_range(BJ):
                    row_i = g * HS + j0 + bi
                    if (j0 + bi) < HS:
                        rs = tl.load(rowptr_ptr + row_i)
                        re = tl.load(rowptr_ptr + row_i + 1)
                        if rs < re:
                            mask_bi = tl.arange(0, BJ) == bi
                            for idx in range(rs, re):
                                col = tl.load(ecol_ptr + idx)
                                val = tl.load(ev_ptr + idx)
                                a_s = 0.0
                                for sk in tl.static_range(SPLIT_K):
                                    a_s += tl.load(t_ptr + sk * LOW + col)
                                a_s *= inv_hc
                                acc0 += tl.where(mask_bi, val * (a_s * tl.sigmoid(a_s)).to(tl.bfloat16).to(tl.float32), 0.0)
                                if M >= 2:
                                    a_s = 0.0
                                    for sk in tl.static_range(SPLIT_K):
                                        a_s += tl.load(t_ptr + (SPLIT_K + sk) * LOW + col)
                                    a_s *= inv_hc
                                    acc1 += tl.where(mask_bi, val * (a_s * tl.sigmoid(a_s)).to(tl.bfloat16).to(tl.float32), 0.0)
                                if M >= 3:
                                    a_s = 0.0
                                    for sk in tl.static_range(SPLIT_K):
                                        a_s += tl.load(t_ptr + (2 * SPLIT_K + sk) * LOW + col)
                                    a_s *= inv_hc
                                    acc2 += tl.where(mask_bi, val * (a_s * tl.sigmoid(a_s)).to(tl.bfloat16).to(tl.float32), 0.0)
                                if M >= 4:
                                    a_s = 0.0
                                    for sk in tl.static_range(SPLIT_K):
                                        a_s += tl.load(t_ptr + (3 * SPLIT_K + sk) * LOW + col)
                                    a_s *= inv_hc
                                    acc3 += tl.where(mask_bi, val * (a_s * tl.sigmoid(a_s)).to(tl.bfloat16).to(tl.float32), 0.0)

            out0 += tl.sigmoid(acc0) * tl.load(x_bf16_ptr + row, mask=mj, other=0.0).to(tl.float32)
            if M >= 2:
                out1 += tl.sigmoid(acc1) * tl.load(x_bf16_ptr + K_FULL + row, mask=mj, other=0.0).to(tl.float32)
            if M >= 3:
                out2 += tl.sigmoid(acc2) * tl.load(x_bf16_ptr + 2 * K_FULL + row, mask=mj, other=0.0).to(tl.float32)
            if M >= 4:
                out3 += tl.sigmoid(acc3) * tl.load(x_bf16_ptr + 3 * K_FULL + row, mask=mj, other=0.0).to(tl.float32)

        tl.store(out_ptr + j, (out0 * inv_hc).to(out_ptr.dtype.element_ty), mask=mj)
        if M >= 2:
            tl.store(out_ptr + HS + j, (out1 * inv_hc).to(out_ptr.dtype.element_ty), mask=mj)
        if M >= 3:
            tl.store(out_ptr + 2 * HS + j, (out2 * inv_hc).to(out_ptr.dtype.element_ty), mask=mj)
        if M >= 4:
            tl.store(out_ptr + 3 * HS + j, (out3 * inv_hc).to(out_ptr.dtype.element_ty), mask=mj)

    _HC_FUSED_KERNELS[0] = (_hc_down_p12_sk, _hc_up_p12_sk)
    return _HC_FUSED_KERNELS[0]


def _p12_hc_mix_forward(hyper_input_normed, wd_mod, wu_mod, hc, hs):
    import torch
    import torch.nn.functional as F
    from yuzuri.tree.srt.layers.quantization import p12_runtime

    _maybe_log_stats()
    rows = hyper_input_normed.shape[0]
    r_d, c_d = wd_mod._p12_shape
    r_u, c_u = wu_mod._p12_shape

    # Fast-path M=1 decode (BF16, hc=4): fused contiguous CUDA C++ P12 hc_mix (15.7 us vs 19.2 us BF16 Triton, -315 MiB VRAM)
    if (
        rows == 1
        and hc == 4
        and getattr(wu_mod, "_p12_hc_contig", False)
        and hyper_input_normed.dtype == torch.bfloat16
        and hyper_input_normed.is_cuda
        and c_d == hc * hs
        and r_d % 16 == 0
    ):
        lib = _get_hc_cuda_lib()
        if lib is not None:
            x_c = hyper_input_normed if hyper_input_normed.is_contiguous() else hyper_input_normed.contiguous()
            dev = x_c.device
            tp_key = (dev, r_d)
            t_part = _HC_CUDA_TPART.get(tp_key)
            if t_part is None:
                t_part = _HC_CUDA_TPART[tp_key] = torch.empty((4, r_d), dtype=torch.float32, device=dev)
            out = torch.empty((1, hs), dtype=x_c.dtype, device=dev)
            st = torch.cuda.current_stream(dev).cuda_stream
            lib.launch_v4(
                x_c.data_ptr(),
                wd_mod.p12_sm.data_ptr(), wd_mod.p12_ex.data_ptr(),
                wd_mod.p12_rowptr.data_ptr(), wd_mod.p12_ecol.data_ptr(), wd_mod.p12_ev.data_ptr(), int(wd_mod._p12_base),
                wu_mod.p12_sm.data_ptr(), wu_mod.p12_ex.data_ptr(),
                wu_mod.p12_rowptr.data_ptr(), wu_mod.p12_ecol.data_ptr(), wu_mod.p12_ev.data_ptr(), int(wu_mod._p12_base),
                t_part.data_ptr(), out.data_ptr(), int(hs), int(r_d), int(hc), st,
            )
            return out

    # Fast-path decode & MTP verify (M in 1..4, BF16): single weight read across all M tokens via Split-K Triton
    if (
        1 <= rows <= 4
        and not getattr(wu_mod, "_p12_hc_contig", False)
        and hyper_input_normed.dtype == torch.bfloat16
        and hyper_input_normed.is_cuda
        and r_d <= 1024
        and r_d % 2 == 0
        and c_d == hc * hs
    ):
        k_half = c_d // 2
        if k_half % (10 * 256) == 0:
            sk, bk_half = 10, 256
        elif k_half % (8 * 128) == 0:
            sk, bk_half = 8, 128
        else:
            sk = 0
        if sk:
            import triton

            x_c = hyper_input_normed if hyper_input_normed.is_contiguous() else hyper_input_normed.contiguous()
            down_k, up_k = _get_hc_fused_p12_kernels()
            low_half = r_d // 2
            low_half_pad = 1 << (low_half - 1).bit_length()
            dev = x_c.device
            key = (dev, r_d, sk)
            t_buf = _HC_TBUFS.get(key)
            if t_buf is None:
                t_buf = _HC_TBUFS[key] = torch.empty((4, sk, r_d), dtype=torch.float32, device=dev)
            out = torch.empty((rows, hs), dtype=x_c.dtype, device=dev)
            down_k[(triton.cdiv(r_d, 4), sk)](
                x_c.view(torch.uint32), x_c,
                wd_mod.p12_sm.view(torch.uint16), wd_mod.p12_ex,
                wd_mod.p12_rowptr, wd_mod.p12_ecol, wd_mod.p12_ev, t_buf,
                wd_mod._p12_base,
                M=rows, K_HALF=k_half, LOW=r_d, BN=4, BK_HALF=bk_half, SPLIT_K=sk, num_warps=4,
            )
            up_k[(triton.cdiv(hs, 8),)](
                x_c,
                wu_mod.p12_sm.view(torch.uint16), wu_mod.p12_ex,
                wu_mod.p12_rowptr, wu_mod.p12_ecol, wu_mod.p12_ev, t_buf, out,
                wu_mod._p12_base,
                M=rows, HS=hs, LOW=r_d, LOW_HALF=low_half, LOW_HALF_PAD=low_half_pad,
                HC=hc, BJ=8, SPLIT_K=sk, inv_hc=1.0 / hc, num_warps=4,
            )
            return out

    if rows <= 4096:
        t = p12_runtime.linear_forward(
            wd_mod.p12_sm, wd_mod.p12_ex, wd_mod.p12_rowptr,
            wd_mod.p12_ecol, wd_mod.p12_ev, wd_mod._p12_base,
            r_d, c_d, hyper_input_normed, bias=None,
        )
        t = F.silu(t * (1.0 / hc))
        g = p12_runtime.linear_forward(
            wu_mod.p12_sm, wu_mod.p12_ex, wu_mod.p12_rowptr,
            wu_mod.p12_ecol, wu_mod.p12_ev, wu_mod._p12_base,
            r_u, c_u, t, bias=None,
        )
        if getattr(wu_mod, "_p12_hc_contig", False):
            g = g.view(rows, hs, hc).transpose(1, 2).contiguous().view(rows, hc * hs)
        return _hc_gate_mean_run(hyper_input_normed, g, hc, hs)

    # Long prefill (rows > 4096): unpack both weights once into bounded scratch, then chunk rows to cap g <= 80 MiB.
    dev = hyper_input_normed.device
    dt = hyper_input_normed.dtype
    need_d = r_d * c_d
    need_u = r_u * c_u
    kt_lend = p12_runtime._kt_lend_mod()
    if kt_lend is not None and kt_lend.phase() == "prefill":
        with kt_lend.scratch_region():
            flat = p12_runtime._get_lend_scratch(dev, need_d + need_u, dt)
        wd_buf = flat[:need_d].view(r_d, c_d)
        wu_buf = flat[need_d : need_d + need_u].view(r_u, c_u)
    else:
        wd_buf = torch.empty((r_d, c_d), dtype=dt, device=dev)
        wu_buf = torch.empty((r_u, c_u), dtype=dt, device=dev)
    p12_runtime.unpack_linear_bf16(
        wd_mod.p12_sm, wd_mod.p12_ex, wd_mod.p12_rowptr,
        wd_mod.p12_ecol, wd_mod.p12_ev, wd_mod._p12_base, r_d, c_d, out=wd_buf,
    )
    p12_runtime.unpack_linear_bf16(
        wu_mod.p12_sm, wu_mod.p12_ex, wu_mod.p12_rowptr,
        wu_mod.p12_ecol, wu_mod.p12_ev, wu_mod._p12_base, r_u, c_u, out=wu_buf,
    )
    out = torch.empty((rows, hs), dtype=dt, device=dev)
    inv_hc = 1.0 / hc
    for i in range(0, rows, 4096):
        j = min(i + 4096, rows)
        xc = hyper_input_normed[i:j].contiguous()
        t = F.silu(F.linear(xc, wd_buf) * inv_hc)
        g = F.linear(t, wu_buf)
        if getattr(wu_mod, "_p12_hc_contig", False):
            g = g.view(j - i, hs, hc).transpose(1, 2).contiguous().view(j - i, hc * hs)
        _hc_gate_mean_run(xc, g, hc, hs, out=out[i:j])
    return out


def _install_hc_mix(m):
    import torch

    if getattr(m, "_is_npu", False):
        return

    def _make_supported(orig):
        def fused_hc_mix_supported(hyper_input_normed, w_down, w_up):
            if (
                getattr(w_down, "_p12_hc_mod", None) is not None
                and getattr(w_up, "_p12_hc_mod", None) is not None
                and hyper_input_normed.is_cuda
                and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            ):
                return True
            return orig(hyper_input_normed, w_down, w_up)

        return fused_hc_mix_supported

    def _make_fused(orig):
        def fused_hc_mix(hyper_input_normed, w_down, w_up, hc, hs):
            wd_mod = getattr(w_down, "_p12_hc_mod", None)
            wu_mod = getattr(w_up, "_p12_hc_mod", None)
            if wd_mod is not None and wu_mod is not None:
                return _p12_hc_mix_forward(hyper_input_normed, wd_mod, wu_mod, hc, hs)
            return orig(hyper_input_normed, w_down, w_up, hc, hs)

        return fused_hc_mix

    wrap(m, "fused_hc_mix_supported", ["hyper_input_normed", "w_down", "w_up"], _make_supported)
    wrap(m, "fused_hc_mix", ["hyper_input_normed", "w_down", "w_up", "hc", "hs"], _make_fused)


def _install_logits(m):
    cls = getattr(m, "LogitsProcessor", None)
    if cls is None:
        return

    def _make_compute(orig):
        def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, out=None):
            if getattr(lm_head, "_p12_packed", False) and not (
                getattr(self, "use_fp32_lm_head", False) or getattr(self, "use_fp32_lm_head_output", False)
            ):
                _maybe_log_stats()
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


def _restore_cpu_spill(module, force=False):
    spill_dev = getattr(module, "_p12_cpu_spill", None)
    if spill_dev is None:
        return True
    import torch

    w = getattr(module, "weight", None)
    if isinstance(w, torch.Tensor) and not w.is_cuda:
        torch.cuda.empty_cache()
        if not force:
            free_b, _ = torch.cuda.mem_get_info(spill_dev)
            if free_b < w.numel() * w.element_size() + (64 << 20):
                return False
        w.data = w.data.to(spill_dev)
    module._p12_cpu_spill = None
    return True


def restore_deferred_spills(model):
    restored = 0
    _MODEL[0] = model
    try:
        for mod in model.modules():
            if getattr(mod, "_p12_cpu_spill", None) is not None:
                _restore_cpu_spill(mod, force=True)
                qm = getattr(mod, "quant_method", None)
                if qm is not None:
                    qm.process_weights_after_loading(mod)
                restored += 1
        if restored:
            _pack_lm_head(model)
    finally:
        _MODEL[0] = None
    return restored


def _install_loader(m):
    L = getattr(m, "DefaultModelLoader", None)
    if L is None:
        return

    def _make_with_quant(orig):
        def _modules_with_quant_method(model):
            for module, quant_method in orig(model):
                # Move construct-spilled BF16 weights to GPU *before* device_loading_context
                # enters, so unpacked layers are not bounced back to CPU on context exit.
                # If VRAM is too tight (e.g. before kt_lend.after_load reclaims dead holes),
                # skip yielding so device_loading_context does not stage it prematurely;
                # restore_deferred_spills() handles it right after kt_lend.after_load().
                if not _restore_cpu_spill(module, force=False):
                    continue
                yield module, quant_method

        return _modules_with_quant_method

    def _make_postprocess(orig):
        def postprocess_weights(model, target_device):
            _MODEL[0] = model
            try:
                _pack_lm_head(model)
                got = orig(model, target_device)
                for mod in model.modules():
                    _restore_cpu_spill(mod, force=False)
                _pack_extra_modules(model)
                _pack_lm_head(model)
            finally:
                _MODEL[0] = None
            return got

        return postprocess_weights

    if hasattr(m, "_modules_with_quant_method"):
        wrap(m, "_modules_with_quant_method", ["model"], _make_with_quant)
    wrap(L, "postprocess_weights", ["model", "target_device"], _make_postprocess)


after_import("sglang.srt.layers.quantization.unquant", _install)
after_import("sglang.srt.models.qwen3_5", _install_qwen35)
after_import("sglang.kernels.ops.gemm.hc_mix", _install_hc_mix)
after_import("sglang.srt.layers.logits_processor", _install_logits)
after_import("sglang.srt.model_loader.loader", _install_loader)
