"""Mistral Large 5 / NemoChonk consolidated-format MTP weight loader & shortcut-MoE MTP hook.

NemoChonk checkpoints store the built-in EAGLE MTP layer under Mistral-native keys
(`mtp_norm_e.weight`, `mtp_norm_h.weight`, `mtp_linear.{weight,qscale_weight}`,
`mtp_norm.weight`, `mtp_layers.0.*`) and train `mtp_layers.0` with `shortcut_moe: true`
(`mtp_layers.0.shortcut_moe_pre_norm.weight` feeding the routed branch before attention,
while `mtp_layers.0.ffn_norm.weight` feeds the shared branch after attention).

This hook wraps `NemotronShortcutForCausalLMMTP.load_weights` and
`NemotronShortcutMoEAttentionLayer.forward` so consolidated Mistral Large 5 checkpoints
work cleanly with SGLang EAGLE v2 without modifying the upstream SGLang checkout.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import torch

from yuzuri import _finder

logger = logging.getLogger(__name__)

_MTP_PREFIX = "model.language_model.mtp.layers.0."


def _map_ml5_mtp_name(raw_name: str) -> Optional[str]:
    if raw_name == "mtp_norm_e.weight":
        return f"{_MTP_PREFIX}enorm.weight"
    if raw_name == "mtp_norm_h.weight":
        return f"{_MTP_PREFIX}hnorm.weight"
    if raw_name == "mtp_norm.weight":
        return f"{_MTP_PREFIX}final_layernorm.weight"
    if raw_name == "mtp_linear.weight":
        return f"{_MTP_PREFIX}eh_proj.weight"
    if raw_name == "mtp_linear.qscale_weight":
        return f"{_MTP_PREFIX}eh_proj.weight_scale_inv"

    if not raw_name.startswith("mtp_layers.0."):
        return None

    rest = raw_name.removeprefix("mtp_layers.0.")
    if rest.startswith("attention.indexer."):
        return None

    if rest.endswith(".qscale_weight"):
        rest = rest.removesuffix(".qscale_weight") + ".weight_scale_inv"

    blk = f"{_MTP_PREFIX}block"
    if rest == "attention_norm.weight":
        return f"{blk}.input_layernorm.weight"
    if rest == "ffn_norm.weight":
        return f"{blk}.pre_moe_layernorm.weight"
    if rest == "shortcut_moe_pre_norm.weight":
        return f"{blk}.__shortcut_input_layernorm.weight"

    if rest.startswith("attention.wq."):
        return f"{blk}.self_attn.q_proj." + rest.removeprefix("attention.wq.")
    if rest.startswith("attention.wk."):
        return f"{blk}.self_attn.k_proj." + rest.removeprefix("attention.wk.")
    if rest.startswith("attention.wv."):
        return f"{blk}.self_attn.v_proj." + rest.removeprefix("attention.wv.")
    if rest.startswith("attention.wo."):
        return f"{blk}.self_attn.o_proj." + rest.removeprefix("attention.wo.")

    if rest == "gate.weight":
        return f"{blk}.moe.gate.weight"
    if rest == "router_biases":
        return f"{blk}.moe.gate.e_score_correction_bias"
    if rest.startswith("routed_expert_down_proj."):
        return f"{blk}.moe.fc1_latent_proj." + rest.removeprefix("routed_expert_down_proj.")
    if rest.startswith("routed_expert_norm."):
        return f"{blk}.moe.fc2_norm." + rest.removeprefix("routed_expert_norm.")
    if rest.startswith("routed_expert_up_proj."):
        return f"{blk}.moe.fc2_latent_proj." + rest.removeprefix("routed_expert_up_proj.")
    if rest.startswith("shared_experts.w1."):
        return f"{blk}.moe.shared_experts.up_proj." + rest.removeprefix("shared_experts.w1.")
    if rest.startswith("shared_experts.w2."):
        return f"{blk}.moe.shared_experts.down_proj." + rest.removeprefix("shared_experts.w2.")
    if rest.startswith("experts."):
        _, exp_id, exp_rest = rest.split(".", 2)
        if exp_rest.endswith(".weight_scale"):
            exp_rest = exp_rest + "_inv"
        if exp_rest.startswith("w1."):
            return f"{blk}.moe.experts.{exp_id}.up_proj." + exp_rest.removeprefix("w1.")
        if exp_rest.startswith("w2."):
            return f"{blk}.moe.experts.{exp_id}.down_proj." + exp_rest.removeprefix("w2.")

    return None


def _patch_moe_attn_layer(mod) -> None:
    cls = getattr(mod, "NemotronShortcutMoEAttentionLayer", None)
    if cls is None or getattr(cls, "_yuzuri_ml5_mtp_patched", False):
        return
    orig_forward = cls.forward

    def _forward(self, hidden_states, forward_batch):
        shortcut_norm = getattr(self, "shortcut_input_layernorm", None)
        if shortcut_norm is None:
            return orig_forward(self, hidden_states, forward_batch)
        routed_input = shortcut_norm(hidden_states)
        if not forward_batch.forward_mode.is_idle():
            hidden_states = hidden_states + self.self_attn(
                self.input_layernorm(hidden_states), forward_batch
            )
        shared_input = self.pre_moe_layernorm(hidden_states)
        return hidden_states + self.moe(routed_input, shared_input, forward_batch)

    cls.forward = _forward
    cls._yuzuri_ml5_mtp_patched = True


def _patch_mtp_model(mod) -> None:
    cls = getattr(mod, "NemotronShortcutForCausalLMMTP", None)
    if cls is None or getattr(cls, "_yuzuri_ml5_mtp_patched", False):
        return
    orig_init = cls.__init__

    def _init(self, *, config, quant_config=None, prefix=""):
        ql = getattr(quant_config, "quantized_layers", None)
        if isinstance(ql, dict):
            has_mxfp4 = any(
                isinstance(v, dict) and str(v.get("quant_algo", "")).upper() == "MXFP4"
                for v in ql.values()
            )
            if has_mxfp4:
                ql.setdefault(
                    "model.language_model.mtp.layers.0.block.moe.experts",
                    {"quant_algo": "MXFP4"},
                )
                ql.setdefault(
                    "model.language_model.mtp.layers.0.block.moe.experts.0.up_proj",
                    {"quant_algo": "MXFP4"},
                )
        return orig_init(self, config=config, quant_config=quant_config, prefix=prefix)

    cls.__init__ = _init
    orig_load = cls.load_weights

    def _load_weights(self, weights: Iterable[tuple[str, "torch.Tensor"]]) -> None:
        import torch
        from sglang.srt.layers.layernorm import RMSNorm
        try:
            from sglang.srt.models.mistral_large_5 import (
                quantize_mxfp8 as _quantize_bf16_to_mxfp8,
            )
        except ImportError:
            from sglang.srt.models.nemotron_shortcut import (
                MistralLarge5ForConditionalGeneration,
            )
            _quantize_bf16_to_mxfp8 = (
                MistralLarge5ForConditionalGeneration._quantize_bf16_to_mxfp8
            )

        params_dict = dict(self.named_parameters())
        pending_bf16: dict[str, torch.Tensor] = {}
        pending_qscale: dict[str, torch.Tensor] = {}
        ml5_count = 0

        def _is_fp8_target(mapped_prefix: str) -> bool:
            param_prefix = "mtp." + mapped_prefix.removeprefix(_MTP_PREFIX)
            p = params_dict.get(f"{param_prefix}.weight")
            if p is None and ".self_attn." in param_prefix:
                for qkv_name in ("q_proj", "k_proj", "v_proj"):
                    if param_prefix.endswith(f".{qkv_name}"):
                        p = params_dict.get(
                            param_prefix[: -len(qkv_name)] + "qkv_proj.weight"
                        )
                        break
            return p is not None and p.dtype == torch.float8_e4m3fn

        def _adapted() -> Iterable[tuple[str, torch.Tensor]]:
            nonlocal ml5_count
            for raw_name, tensor in weights:
                if raw_name.startswith(_MTP_PREFIX):
                    yield raw_name, tensor
                    continue
                mapped = _map_ml5_mtp_name(raw_name)
                if mapped is None:
                    continue
                ml5_count += 1

                if mapped.endswith(".__shortcut_input_layernorm.weight"):
                    blk = self.mtp.block
                    ref = blk.pre_moe_layernorm.weight
                    norm = RMSNorm(
                        self.text_config.hidden_size,
                        eps=self.text_config.rms_norm_eps,
                    ).to(device=ref.device, dtype=ref.dtype)
                    with torch.no_grad():
                        norm.weight.copy_(tensor.to(device=ref.device, dtype=ref.dtype))
                    blk.shortcut_input_layernorm = norm
                    continue

                layer_prefix, _, leaf = mapped.rpartition(".")
                if leaf == "weight_scale_inv" and raw_name.endswith(".qscale_weight"):
                    if not _is_fp8_target(layer_prefix):
                        continue
                    if layer_prefix in pending_bf16:
                        qweight, e8m0 = (
                            _quantize_bf16_to_mxfp8(
                                pending_bf16.pop(layer_prefix), tensor
                            )
                        )
                        yield f"{layer_prefix}.weight", qweight
                        yield f"{layer_prefix}.weight_scale_inv", e8m0
                    else:
                        pending_qscale[layer_prefix] = tensor
                    continue

                if (
                    leaf == "weight"
                    and tensor.dtype == torch.bfloat16
                    and _is_fp8_target(layer_prefix)
                ):
                    if layer_prefix in pending_qscale:
                        qweight, e8m0 = (
                            _quantize_bf16_to_mxfp8(
                                tensor, pending_qscale.pop(layer_prefix)
                            )
                        )
                        yield f"{layer_prefix}.weight", qweight
                        yield f"{layer_prefix}.weight_scale_inv", e8m0
                    else:
                        pending_bf16[layer_prefix] = tensor
                    continue

                if (
                    ".moe.experts." in mapped
                    and mapped.endswith(".weight_scale_inv")
                    and tensor.dtype == torch.uint8
                ):
                    target_name = (
                        "mtp.block.moe.experts.w13_weight_scale_inv"
                        if ".up_proj." in mapped
                        else "mtp.block.moe.experts.w2_weight_scale_inv"
                    )
                    target_param = params_dict.get(target_name)
                    if (
                        target_param is not None
                        and target_param.dtype == torch.float8_e8m0fnu
                    ):
                        tensor = tensor.view(torch.float8_e8m0fnu)

                yield mapped, tensor

            for layer_prefix, bf16_w in pending_bf16.items():
                yield f"{layer_prefix}.weight", bf16_w

        orig_load(self, _adapted())
        if ml5_count:
            has_sc = getattr(self.mtp.block, "shortcut_input_layernorm", None) is not None
            logger.info(
                "yuzuri.mistral5_mtp: loaded %d Mistral-native MTP tensors (shortcut_moe=%s)",
                ml5_count,
                has_sc,
            )

    cls.load_weights = _load_weights
    cls._yuzuri_ml5_mtp_patched = True


_finder.after_import("sglang.srt.models.nemotron_shortcut", _patch_moe_attn_layer)
_finder.after_import("sglang.srt.models.nemotron_shortcut_mtp", _patch_mtp_model)
