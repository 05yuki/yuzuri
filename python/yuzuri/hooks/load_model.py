"""Model loading:
- SGLANG_UNBALANCED_LOAD_TIMEOUT_S: the barrier after an unbalanced load (480 s upstream). Loading CPU experts can
  take longer than that.
- KT_SM75_BF16=1 keeps bf16 below SM80: DSV4's JIT kernels take bf16, not fp16."""
import os

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES = ["srt/model_executor/model_runner_components/load_model_utils.py"]


def _set_unbalanced_load_timeout(m, raw_timeout) -> None:
    from datetime import timedelta
    from yuzuri.hooks._seam import SeamError

    has_legacy = isinstance(getattr(m, "UNBALANCED_MODEL_LOADING_TIMEOUT_S", None), int)
    coord = None
    has_coord = False
    if not has_legacy:
        try:
            import importlib

            coord = importlib.import_module("sglang.srt.weight_cache.coordinator")
        except ImportError:
            coord = None
        kwdefs = getattr(getattr(coord, "sync_ranks", None), "__kwdefaults__", None) if coord is not None else None
        has_coord = (
            coord is not None
            and isinstance(getattr(coord, "_LOAD_TIMEOUT", None), timedelta)
            and isinstance(kwdefs, dict)
            and isinstance(kwdefs.get("timeout"), timedelta)
        )
    if not has_legacy and not has_coord:
        raise SeamError(
            f"yuzuri: neither {m.__name__}.UNBALANCED_MODEL_LOADING_TIMEOUT_S nor "
            "sglang.srt.weight_cache.coordinator._LOAD_TIMEOUT / sync_ranks(timeout=...) exists"
        )
    if raw_timeout:
        sec = int(raw_timeout)
        if has_legacy:
            m.UNBALANCED_MODEL_LOADING_TIMEOUT_S = sec
        else:
            td = timedelta(seconds=sec)
            coord._LOAD_TIMEOUT = td
            coord.sync_ranks.__kwdefaults__["timeout"] = td


def _install(m):
    _set_unbalanced_load_timeout(m, os.environ.get("SGLANG_UNBALANCED_LOAD_TIMEOUT_S"))

    def make(orig):
        def maybe_downgrade_dtype_for_legacy_gpu(*, model_config):
            import torch

            if torch.cuda.get_device_capability()[0] < 8 and os.environ.get("KT_SM75_BF16") == "1":
                return None
            return orig(model_config=model_config)

        return maybe_downgrade_dtype_for_legacy_gpu

    wrap(m, "maybe_downgrade_dtype_for_legacy_gpu", ["model_config"], make)


after_import("sglang.srt.model_executor.model_runner_components.load_model_utils", _install)
