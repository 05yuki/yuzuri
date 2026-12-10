"""LoRA adapters on a server whose routed experts kt-kernel holds.

SGLang's LoRA takes the routed experts with the shared expert: "gate_up_proj" and "down_proj" among the targets wrap
every FusedMoE and allocate buffers for each expert (num_experts x rank x layers), whatever the adapter carries. Under
--kt-weight-path the experts are in kt-kernel's arenas and their GPU copies come and go (the hot slots, the streamer),
so an adapter on them has nowhere to run. What an adapter holds is read from its own tensor names:

  adapter_config.json's target_modules as a regular expression (PEFT's)   the names come from the adapter's tensors
  an adapter with routed-expert tensors, under KT                         refused when it is loaded, with the reason
  FusedMoE and the per-expert buffers, under KT                           left out of the LoRA set

The dense modules (attention, GDN linear attention, the shared expert's linears) are SGLang's own LoRA layers, as
without KT.

Additional PEFT compatibility provided here:
  - HF 2-way split GDN input projections (in_proj_qkv + in_proj_z, or either alone) normalized into SGLang's 4-slice
    in_proj_qkvz buffer (q, k, v, z), matching MergedColumnParallelLinearWithLoRA.
  - PEFT use_rslora=true scaling (lora_alpha / sqrt(r)) instead of SGLang's stock lora_alpha / r.

The buffers are sized by the model's get_hidden_dim. A multimodal wrapper that has none (SGLang then falls back to a
config-driven default that knows no attention output gate: qkv 3584 a rank where the weights are 6656 on a 2-GPU
Flash-Next) takes its text model's, when the text model defines one; with KT or without.
"""
import contextlib
import glob
import json
import math
import os
import re
import struct

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = [
    "srt/lora/lora_config.py",
    "srt/lora/lora.py",
    "srt/lora/lora_manager.py",
    "srt/lora/mem_pool.py",
    "srt/lora/utils.py",
]

_ROUTED = re.compile(r"(^|\.)experts(\.|$)")  # mlp.experts.17.gate_proj, mlp.experts.gate_up_proj; not shared_expert(s)
_PART = re.compile(r"\.lora_(A|B|embedding_A|embedding_B)(\.|$)")
_GDN_QKVZ_PARTS = frozenset({"in_proj_qkv", "in_proj_z", "in_proj_q", "in_proj_k", "in_proj_v"})


def safetensors_names(path: str) -> list:
    """The tensor names of a .safetensors file, from its header."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    return [k for k in head if k != "__metadata__"]


def adapter_names(adapter_dir) -> list:
    """The names of an adapter's tensors, [] when its files are not safetensors."""
    out = []
    for p in sorted(glob.glob(os.path.join(adapter_dir, "*.safetensors"))) if adapter_dir else []:
        out += safetensors_names(p)
    return out


def targets_of(names) -> list:
    """parent.leaf of every module the tensors adapt ("self_attn.q_proj", "shared_expert.gate_proj")."""
    mods = {_PART.split(n, maxsplit=1)[0] for n in names if _PART.search(n)}
    return sorted({".".join(m.split(".")[-2:]) for m in mods})


def routed_of(names) -> list:
    """The tensors that adapt a routed expert."""
    return [n for n in names if _ROUTED.search(n)]


def normalize_gdn_qkvz_targets(targets: set) -> set:
    """Map HF GDN split input projection names (in_proj_qkv / in_proj_z / q,k,v) to SGLang's packed in_proj_qkvz."""
    if targets & _GDN_QKVZ_PARTS:
        return (targets - _GDN_QKVZ_PARTS) | {"in_proj_qkvz"}
    return targets


def rslora_scaling(lora_alpha: float, r: int, use_rslora: bool) -> float:
    """LoRA scaling factor supporting PEFT rsLoRA (alpha / sqrt(r)) when use_rslora is true."""
    if use_rslora and r > 0:
        return lora_alpha / math.sqrt(r)
    return lora_alpha / r


def _gdn_dims(base_hf_config):
    """Return (qkv_dim, z_dim) for GDN layers from text config, or None if unavailable."""
    cfg = base_hf_config.get_text_config() if hasattr(base_hf_config, "get_text_config") else base_hf_config
    kh = getattr(cfg, "linear_key_head_dim", None)
    kn = getattr(cfg, "linear_num_key_heads", None)
    vh = getattr(cfg, "linear_value_head_dim", None)
    vn = getattr(cfg, "linear_num_value_heads", None)
    if all(isinstance(v, int) and v > 0 for v in (kh, kn, vh, vn)):
        key_dim = kh * kn
        val_dim = vh * vn
        return (2 * key_dim + val_dim, val_dim)
    return None


def normalize_gdn_qkv_z_weights(weights: dict, qkv_dim=None, z_dim=None) -> None:
    """Normalize HF 2-way split GDN adapters (in_proj_qkv + in_proj_z, or either alone) into in_proj_qkvz.

    SGLang's MergedColumnParallelLinear for in_proj_qkvz has 4 output slices [q, k, v, z] (stacked_multiply=4):
      - lora_A shape: [4 * r, hidden] -> [A_qkv, A_qkv, A_qkv, A_z]
      - lora_B shape: [qkv_dim + z_dim, r] -> cat([B_qkv, B_z], dim=-2)
    Missing half (qkv-only or z-only adapters) is zero-padded using (qkv_dim, z_dim).
    """
    import torch

    def _has_part(name: str, part: str) -> bool:
        return f".{part}." in name or name.startswith(f"{part}.")

    def _replace_part(name: str, old: str, new: str) -> str:
        if f".{old}." in name:
            return name.replace(f".{old}.", f".{new}.", 1)
        return name.replace(f"{old}.", f"{new}.", 1)

    for weight_name in list(weights.keys()):
        if weight_name not in weights or not _has_part(weight_name, "in_proj_qkv"):
            continue
        z_name = _replace_part(weight_name, "in_proj_qkv", "in_proj_z")
        qkvz_name = _replace_part(weight_name, "in_proj_qkv", "in_proj_qkvz")
        qkv_w = weights.pop(weight_name)
        z_w = weights.pop(z_name, None)
        cat_dim = qkv_w.dim() - 2
        if "lora_A" in weight_name:
            if z_w is None:
                z_w = torch.zeros_like(qkv_w)
            weights[qkvz_name] = torch.cat((qkv_w, qkv_w, qkv_w, z_w), dim=cat_dim)
        else:
            if z_w is None:
                if z_dim is None:
                    raise ValueError(
                        f"GDN adapter has {weight_name} without {z_name} and z_dim could not be inferred from config."
                    )
                z_shape = list(qkv_w.shape)
                z_shape[cat_dim] = z_dim
                z_w = torch.zeros(z_shape, dtype=qkv_w.dtype, device=qkv_w.device)
            weights[qkvz_name] = torch.cat((qkv_w, z_w), dim=cat_dim)

    for weight_name in list(weights.keys()):
        if weight_name not in weights or not _has_part(weight_name, "in_proj_z"):
            continue
        qkvz_name = _replace_part(weight_name, "in_proj_z", "in_proj_qkvz")
        z_w = weights.pop(weight_name)
        cat_dim = z_w.dim() - 2
        if "lora_A" in weight_name:
            zero = torch.zeros_like(z_w)
            weights[qkvz_name] = torch.cat((zero, zero, zero, z_w), dim=cat_dim)
        else:
            if qkv_dim is None:
                raise ValueError(
                    f"GDN adapter has {weight_name} without in_proj_qkv and qkv_dim could not be inferred from config."
                )
            qkv_shape = list(z_w.shape)
            qkv_shape[cat_dim] = qkv_dim
            qkv_w = torch.zeros(qkv_shape, dtype=z_w.dtype, device=z_w.device)
            weights[qkvz_name] = torch.cat((qkv_w, z_w), dim=cat_dim)


def _kt() -> bool:
    from sglang.srt.runtime_context import get_exec

    return getattr(get_exec().moe, "kt_weight_path", None) is not None


def _install_config(m):
    def make(orig):
        def __init__(self, path=None, config_dict=None, added_tokens_config=None, base_vocab_size=None):
            orig(self, path, config_dict, added_tokens_config, base_vocab_size)
            self.use_rslora = bool(self.hf_config.get("use_rslora", False))
            t = self.target_modules
            if isinstance(t, str) and t not in ("all", "all-linear") and self.path is not None and os.path.isdir(
                    self.path):
                names = targets_of(adapter_names(self.path))
                if names:  # none: SGLang's own message says what it cannot read
                    self.target_modules = names

        return __init__

    wrap(m.LoRAConfig, "__init__", ["self", "path", "config_dict", "added_tokens_config", "base_vocab_size"], make)


def _install_utils(m):
    def make(orig):
        def get_normalized_target_modules(target_modules):
            return normalize_gdn_qkvz_targets(orig(target_modules))

        return get_normalized_target_modules

    wrap(m, "get_normalized_target_modules", ["target_modules"], make)


def _install_lora(m):
    def make_init(orig):
        def __init__(self, uid, config, base_hf_config, load_config, lora_backend, base_model=None):
            orig(self, uid, config, base_hf_config, load_config, lora_backend, base_model)
            if getattr(self.config, "use_rslora", False) and self.config.r > 0:
                self.scaling = rslora_scaling(self.config.lora_alpha, self.config.r, True)

        return __init__

    wrap(
        m.LoRAAdapter,
        "__init__",
        ["self", "uid", "config", "base_hf_config", "load_config", "lora_backend", "base_model"],
        make_init,
    )

    def make_qkvz(orig):
        def _normalize_in_proj_qkvz(self, weights):
            orig(self, weights)
            dims = _gdn_dims(self.base_hf_config)
            qkv_dim, z_dim = dims if dims is not None else (None, None)
            normalize_gdn_qkv_z_weights(weights, qkv_dim=qkv_dim, z_dim=z_dim)

        return _normalize_in_proj_qkvz

    wrap(m.LoRAAdapter, "_normalize_in_proj_qkvz", ["self", "weights"], make_qkvz)


def inner_hidden_dim(model):
    """The attribute name of the text model whose get_hidden_dim model takes, when model has none of its own."""
    if hasattr(model, "get_hidden_dim"):
        return None
    for name in ("model", "language_model"):
        inner = getattr(model, name, None)
        if inner is not None and inner is not model and hasattr(inner, "get_hidden_dim"):
            model.__dict__["get_hidden_dim"] = inner.get_hidden_dim
            return name
    return None


def _install_manager(m):
    def make_state(orig):
        def init_state(self, max_lora_rank=None, target_modules=None, lora_paths=None):
            inner_hidden_dim(self.base_model)
            return orig(self, max_lora_rank, target_modules, lora_paths)

        return init_state

    wrap(m.LoRAManager, "init_state", ["self", "max_lora_rank", "target_modules", "lora_paths"], make_state)

    def refuse(lora_name, names):
        bad = routed_of(names) if _kt() else []
        if bad:
            raise ValueError(
                f"LoRA adapter {lora_name}: {len(bad)} tensors adapt routed experts ({bad[0]} ...), which kt-kernel "
                "serves from its own arenas under --kt-weight-path; an adapter on them cannot be applied. Merge it "
                "into the checkpoint instead.")

    def make_validate(orig):
        def validate_new_adapter(self, lora_config, lora_ref):
            if getattr(lora_config, "path", None) and os.path.isdir(lora_config.path):
                refuse(lora_ref.lora_name, adapter_names(lora_config.path))
            return orig(self, lora_config, lora_ref)

        return validate_new_adapter

    wrap(m.LoRAManager, "validate_new_adapter", ["self", "lora_config", "lora_ref"], make_validate)

    def make_tensors(orig):
        def load_lora_weights_from_tensors(self, lora_ref, tensors):
            refuse(lora_ref.lora_name, tensors)
            return orig(self, lora_ref, tensors)

        return load_lora_weights_from_tensors

    wrap(m.LoRAManager, "load_lora_weights_from_tensors", ["self", "lora_ref", "tensors"], make_tensors)

    def make_modules(orig):
        def init_lora_modules(self):
            if not _kt():
                got = orig(self)
                mirror_wrapped_params(self.base_model)
                return got
            with without(self.base_model, m.FusedMoE):
                got = orig(self)
            mirror_wrapped_params(self.base_model)
            return got

        return init_lora_modules

    wrap(m.LoRAManager, "init_lora_modules", ["self"], make_modules, needs=("FusedMoE", "self.base_model.named_modules"))


def mirror_wrapped_params(model) -> int:
    """Mirror extra nn.Parameter attributes (e.g. p12_sm/p12_ex) from base_layer onto LoRA wrappers.

    BaseLayerWithLoRA mirrors weight and bias; mirroring any additional base_layer parameters preserves
    module.get_parameter(...) paths recorded by kt_lend before LoRAManager wraps the layers.
    """
    mirrored = 0
    for mod in model.modules():
        base = getattr(mod, "base_layer", None)
        if base is None or not hasattr(base, "_parameters"):
            continue
        for pname, param in base._parameters.items():
            if param is not None and pname not in mod._parameters and not hasattr(mod, pname):
                mod._parameters[pname] = param
                mirrored += 1
    return mirrored


@contextlib.contextmanager
def without(model, cls):
    """model.named_modules() lists no cls while this holds (the instance attribute hides the class's method)."""
    real = model.named_modules

    def named_modules(*a, **k):
        for name, module in real(*a, **k):
            if not isinstance(module, cls):
                yield name, module

    model.__dict__["named_modules"] = named_modules
    try:
        yield
    finally:
        model.__dict__.pop("named_modules", None)


def _install_pool(m):
    def make(orig):
        def _has_moe_module(base_model):
            return False if _kt() else orig(base_model)

        return _has_moe_module

    wrap(m.LoRAMemoryPool, "_has_moe_module", ["base_model"], make)


after_import("sglang.srt.lora.lora_config", _install_config)
after_import("sglang.srt.lora.utils", _install_utils)
after_import("sglang.srt.lora.lora", _install_lora)
after_import("sglang.srt.lora.lora_manager", _install_manager)
after_import("sglang.srt.lora.mem_pool", _install_pool)
