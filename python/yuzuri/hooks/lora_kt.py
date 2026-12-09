"""LoRA adapters on a server whose routed experts kt-kernel holds.

SGLang's LoRA takes the routed experts with the shared expert: "gate_up_proj" and "down_proj" among the targets wrap
every FusedMoE and allocate buffers for each expert (num_experts x rank x layers), whatever the adapter carries. Under
--kt-weight-path the experts are in kt-kernel's arenas and their GPU copies come and go (the hot slots, the streamer),
so an adapter on them has nowhere to run. What an adapter holds is read from its own tensor names:

  adapter_config.json's target_modules as a regular expression (PEFT's)   the names come from the adapter's tensors
  an adapter with routed-expert tensors, under KT                         refused when it is loaded, with the reason
  FusedMoE and the per-expert buffers, under KT                           left out of the LoRA set

The dense modules (attention, the shared expert's linears) are SGLang's own LoRA layers, as without KT.

The buffers are sized by the model's get_hidden_dim. A multimodal wrapper that has none (SGLang then falls back to a
config-driven default that knows no attention output gate: qkv 3584 a rank where the weights are 6656 on a 2-GPU
Flash-Next) takes its text model's, when the text model defines one; with KT or without.
"""
import contextlib
import glob
import json
import os
import re
import struct

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = ["srt/lora/lora_config.py", "srt/lora/lora_manager.py", "srt/lora/mem_pool.py"]

_ROUTED = re.compile(r"(^|\.)experts(\.|$)")  # mlp.experts.17.gate_proj, mlp.experts.gate_up_proj; not shared_expert(s)
_PART = re.compile(r"\.lora_(A|B|embedding_A|embedding_B)(\.|$)")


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


def _kt() -> bool:
    from sglang.srt.runtime_context import get_exec

    return getattr(get_exec().moe, "kt_weight_path", None) is not None


def _install_config(m):
    def make(orig):
        def __init__(self, path=None, config_dict=None, added_tokens_config=None, base_vocab_size=None):
            orig(self, path, config_dict, added_tokens_config, base_vocab_size)
            t = self.target_modules
            if isinstance(t, str) and t not in ("all", "all-linear") and self.path is not None and os.path.isdir(
                    self.path):
                names = targets_of(adapter_names(self.path))
                if names:  # none: SGLang's own message says what it cannot read
                    self.target_modules = names

        return __init__

    wrap(m.LoRAConfig, "__init__", ["self", "path", "config_dict", "added_tokens_config", "base_vocab_size"], make)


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
after_import("sglang.srt.lora.lora_manager", _install_manager)
after_import("sglang.srt.lora.mem_pool", _install_pool)
