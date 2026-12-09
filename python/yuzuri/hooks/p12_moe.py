"""LLM-Fold12 (p12) 12-bit exact lossless BF16 MoE weights for Yuzuri.

On where libyuzuri_p12.so is installed; SGLANG_P12_MOE=0 or YUZURI_P12=0 turns it off.
Hooks UnquantizedFusedMoEMethod.{process_weights_after_loading, apply}:
- Packs 3D CUDA BF16 MoE expert weights (w13_weight, w2_weight) into 12-bit exact p12 planes (~25% VRAM reduction).
- Leaves kt_kv_hot_lend shadow modules untouched so dynamic hot-slot lending keeps working cleanly.
- Decode (M <= 16): fused 2-kernel CUDA MoE GEMV (w13 + SwiGLU/GeGLU -> w2 + topk reduce) in registers.
- Prefill (M > 16): argsort + bincount + chunked range unpack (<= 24 MiB scratch) + cuBLAS GEMM.
"""
import os

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = ["srt/layers/quantization/unquant.py"]
_STATS = {"layers": 0, "experts": 0, "bf16_bytes": 0, "p12_bytes": 0, "esc": 0, "elems": 0, "logged": False}


def _enabled() -> bool:
    from yuzuri.tree.srt.layers.quantization import p12_runtime

    return p12_runtime.switched_on(os.environ.get("SGLANG_P12_MOE"))


def _install(m):
    import torch
    import torch.nn as nn

    if getattr(m, "_is_hip", False) or getattr(m, "_is_npu", False) or getattr(m, "_is_cpu", False):
        return

    cls = getattr(m, "UnquantizedFusedMoEMethod", None)
    if cls is None:
        return

    def _act_type(layer) -> int:
        cfg = getattr(layer, "moe_runner_config", None)
        if cfg is None:
            return -1
        if not getattr(cfg, "is_gated", True):
            return -1
        if getattr(cfg, "apply_router_weight_on_input", False):
            return -1
        if getattr(cfg, "swiglu_limit", None) is not None:
            return -1
        act = str(getattr(cfg, "activation", "")).lower()
        if act == "silu":
            return 1
        if act == "gelu_pytorch_tanh":
            return 0
        return -1

    def _pack_moe(layer: nn.Module) -> None:
        if not _enabled():
            return
        if getattr(layer, "_p12_moe_packed", False):
            return
        # Skip kt_kv_hot_lend bare nn.Module() shadows and KT-managed layers under hot-lend.
        if not isinstance(layer, nn.Module) or type(layer) is nn.Module:
            return
        qm = getattr(layer, "quant_method", None)
        if qm is not None and hasattr(qm, "kt_config") and os.environ.get("KT_KV_HOT_LEND", "1") == "1":
            return

        w13 = getattr(layer, "w13_weight", None)
        w2 = getattr(layer, "w2_weight", None)
        if w13 is None or w2 is None:
            return
        if not (isinstance(w13, torch.Tensor) and isinstance(w2, torch.Tensor)):
            return
        if not (w13.is_cuda and w2.is_cuda and w13.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16):
            return
        if w13.dim() != 3 or w2.dim() != 3:
            return
        if hasattr(layer, "w13_weight_bias") and layer.w13_weight_bias is not None:
            return
        if hasattr(layer, "w2_weight_bias") and layer.w2_weight_bias is not None:
            return
        act = _act_type(layer)
        if act < 0:
            return
        E, two_I, H = w13.shape
        E2, H2, I = w2.shape
        if E <= 0 or E != E2 or H != H2 or two_I != 2 * I or H % 16 != 0 or I % 16 != 0:
            return

        from yuzuri.tree.srt.layers.quantization import p12_runtime

        p13 = p12_runtime.pack_moe_bf16_gpu(w13.data)
        p2 = p12_runtime.pack_moe_bf16_gpu(w2.data)
        dev = w13.device

        for prefix, p in (("p12_w13", p13), ("p12_w2", p2)):
            layer.register_parameter(f"{prefix}_sm", nn.Parameter(p["sm"], requires_grad=False))
            layer.register_parameter(f"{prefix}_ex", nn.Parameter(p["ex"], requires_grad=False))
            layer.register_buffer(f"{prefix}_rowptr", p["rowptr"], persistent=False)
            layer.register_buffer(f"{prefix}_ecol", p["ecol"], persistent=False)
            layer.register_buffer(f"{prefix}_ev", p["ev"], persistent=False)
            layer.register_buffer(f"{prefix}_bases", p["bases"], persistent=False)

        layer._p12_moe_act = act
        layer._p12_moe_packed = True

        bf16_b = w13.nbytes + w2.nbytes
        p12_b = sum(
            p[k].nbytes for p in (p13, p2) for k in ("sm", "ex", "rowptr", "ecol", "ev", "bases")
        )
        w13.data = torch.empty((0,), dtype=torch.bfloat16, device=dev)
        w2.data = torch.empty((0,), dtype=torch.bfloat16, device=dev)
        torch.cuda.empty_cache()

        _STATS["layers"] += 1
        _STATS["experts"] += E
        _STATS["bf16_bytes"] += bf16_b
        _STATS["p12_bytes"] += p12_b
        _STATS["esc"] += p13["n_esc"] + p2["n_esc"]
        _STATS["elems"] += E * (two_I * H + H * I)

    def _make_process(orig):
        def process_weights_after_loading(self, layer):
            orig(self, layer)
            _pack_moe(layer)
        return process_weights_after_loading

    def _make_apply(orig):
        def apply(self, layer, dispatch_output):
            if getattr(layer, "_p12_moe_packed", False):
                if not _STATS["logged"] and _STATS["layers"] > 0:
                    _STATS["logged"] = True
                    b0, b1 = _STATS["bf16_bytes"] / (1 << 20), _STATS["p12_bytes"] / (1 << 20)
                    ep = 100.0 * _STATS["esc"] / max(_STATS["elems"], 1)
                    print(
                        f"[yuzuri] p12-moe: {_STATS['layers']} layers ({_STATS['experts']} experts), "
                        f"{b0:.1f} MiB bf16 -> {b1:.1f} MiB p12 (saved {b0 - b1:.1f} MiB, esc {ep:.4f}%)",
                        flush=True,
                    )
                from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
                from yuzuri.tree.srt.layers.quantization import p12_runtime

                x = dispatch_output.hidden_states
                topk = dispatch_output.topk_output
                out = p12_runtime.moe_forward(
                    layer.p12_w13_sm, layer.p12_w13_ex, layer.p12_w13_rowptr,
                    layer.p12_w13_ecol, layer.p12_w13_ev, layer.p12_w13_bases,
                    layer.p12_w2_sm, layer.p12_w2_ex, layer.p12_w2_rowptr,
                    layer.p12_w2_ecol, layer.p12_w2_ev, layer.p12_w2_bases,
                    x, topk.topk_ids, topk.topk_weights,
                    act_type=layer._p12_moe_act,
                )
                return StandardCombineInput(hidden_states=out)
            return orig(self, layer, dispatch_output)
        return apply

    wrap(cls, "process_weights_after_loading", ["self", "layer"], _make_process)
    wrap(cls, "apply", ["self", "layer", "dispatch_output"], _make_apply)


after_import("sglang.srt.layers.quantization.unquant", _install)
