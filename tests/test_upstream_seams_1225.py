"""Stand-in seam tests for SGLang d9a2c23665 hook layouts (window_retirement, v41_indexer.selector, frontier free).

No SGLang or GPU needed: exercises hooks/swa.py, hooks/indexer.py, and hooks/prefix_cache_replay_window.py
against stand-in modules matching both pre-December-2026 and late-December-2026 upstream shapes.
"""
import importlib.util
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))


def _make_file_module(test, dotted_name: str, source: str):
    d = tempfile.mkdtemp()
    rel = dotted_name.split(".")[-1] + ".py"
    path = os.path.join(d, rel)
    with open(path, "w", encoding="utf-8") as f:
        f.write(source)
    spec = importlib.util.spec_from_file_location(dotted_name, path)
    mod = importlib.util.module_from_spec(spec)
    old = sys.modules.get(dotted_name)
    sys.modules[dotted_name] = mod
    spec.loader.exec_module(mod)

    def _restore():
        if old is None:
            sys.modules.pop(dotted_name, None)
        else:
            sys.modules[dotted_name] = old

    test.addCleanup(_restore)
    return mod


def _ensure_pkg(test, dotted_name: str):
    parts = dotted_name.split(".")
    for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        if sub not in sys.modules:
            pkg = types.ModuleType(sub)
            pkg.__path__ = []
            sys.modules[sub] = pkg
            test.addCleanup(sys.modules.pop, sub, None)


class UpstreamSeamsTest(unittest.TestCase):
    def test_swa_window_retirement_adjusts_in_flight_chunk(self):
        from yuzuri.hooks import swa as swa_hook

        _ensure_pkg(self, "sglang.srt.layers.moe")
        fake_plan = types.ModuleType("sglang.srt.layers.moe.kt_prefill_plan")
        fake_plan.chunk_in_flight = lambda req, launch: 4096
        sys.modules["sglang.srt.layers.moe.kt_prefill_plan"] = fake_plan
        sys.modules["sglang.srt.layers.moe"].kt_prefill_plan = fake_plan
        self.addCleanup(sys.modules.pop, "sglang.srt.layers.moe.kt_prefill_plan", None)

        _ensure_pkg(self, "sglang.srt.mem_cache")
        wr = _make_file_module(self, "sglang.srt.mem_cache.window_retirement", '''
import types

retired = []

def get_schedule():
    return types.SimpleNamespace(chunked_prefill_size=16384, launches_before_result=True)

def window_retirement(*, shares_prefixes: bool):
    lag = 0 if shares_prefixes else 16384
    return types.SimpleNamespace(prefill_retire_lag=lag, prefill_waits_for_result=True)

def retire_window(req, frontier, tree_cache, *, eviction_interval=1):
    retired.append((req, frontier))

def _retire_prefill_windows(batch):
    cache = batch.tree_cache
    shared = cache.supports_prefix_sharing()
    retirement = window_retirement(shares_prefixes=shared)
    for i, req in enumerate(batch.reqs):
        lag = retirement.prefill_retire_lag
        retire_window(req, batch.prefix_lens[i] - lag, cache)

def retire_batch_windows(batch):
    _retire_prefill_windows(batch)
''')
        _ensure_pkg(self, "sglang.srt.managers")
        sb = _make_file_module(self, "sglang.srt.managers.schedule_batch", '''
from sglang.srt.mem_cache.window_retirement import retire_batch_windows

class ScheduleBatch:
    def maybe_evict_swa(self) -> None:
        retire_batch_windows(self)
''')
        swa_hook._install_chunk_in_flight(sb)

        cache = types.SimpleNamespace(supports_prefix_sharing=lambda: False)
        batch = sb.ScheduleBatch()
        batch.tree_cache = cache
        batch.reqs = ["r0"]
        batch.prefix_lens = [32768]
        batch.maybe_evict_swa()
        # upstream subtracted launch=16384 -> 16384; hook restores +16384 - flight(4096) -> 28672
        self.assertEqual(wr.retired, [("r0", 32768 - 4096)])

    def test_prefix_cache_replay_window_frontier_and_mamba_drop(self):
        from yuzuri.hooks import prefix_cache_replay_window as pcrw

        _ensure_pkg(self, "sglang.srt.mem_cache.unified_cache.components")
        swa_comp = _make_file_module(self, "sglang.srt.mem_cache.unified_cache.components.swa", '''
class SWAComponent:
    def __init__(self):
        self.freed = []

    def free_out_of_window_slots(self, req, pre_len, insert_params):
        self.freed.append((req, pre_len, insert_params.mamba_checkpoint_dropped))
''')
        sys.modules["sglang.srt.mem_cache.unified_cache.components"].swa = swa_comp

        urc = _make_file_module(self, "sglang.srt.mem_cache.unified_radix_cache", '''
import types

class UnifiedRadixCache:
    def __init__(self, comp):
        self._components_tuple = (comp,)

    def window_reprefill_tail_tokens(self, req):
        return 128

    def _checkpoint_into_tree(self, req, radix_key, token_ids, dropped=False):
        insert_params = types.SimpleNamespace(mamba_checkpoint_dropped=dropped)
        frontier = len(radix_key) - 1
        if insert_params.mamba_checkpoint_dropped:
            frontier = len(token_ids) - 1
        for comp in self._components_tuple:
            comp.free_out_of_window_slots(req, frontier, insert_params)

    def advance_unpublished_req(self, req):
        radix_key = list(range(500))
        insert_params = types.SimpleNamespace(mamba_checkpoint_dropped=False)
        for comp in self._components_tuple:
            comp.free_out_of_window_slots(req, len(radix_key) - 1, insert_params)
''')
        pcrw._install(urc)

        comp = swa_comp.SWAComponent()
        cache = urc.UnifiedRadixCache(comp)
        cache._checkpoint_into_tree("r1", list(range(1000)), list(range(1200)), dropped=False)
        cache._checkpoint_into_tree("r2", list(range(1000)), list(range(1200)), dropped=True)
        cache.advance_unpublished_req("r3")
        self.assertEqual(comp.freed, [
            ("r1", 999 - 128, False),
            ("r2", 1199, True),
            ("r3", 499 - 128, False),
        ])

    def test_mhc_decode_reduce_kernel_residual_ptr_compat(self):
        from unittest import mock
        from yuzuri.hooks import mhc_decode

        class _FakeTensor:
            def __init__(self, shape, dtype="f32", stride=(1, 1), is_cuda=True):
                self.shape = shape
                self.dtype = dtype
                self._stride = stride
                self.is_cuda = is_cuda
                self.device = "cuda:0"

            def stride(self, dim):
                return self._stride[dim]

            def is_contiguous(self):
                return True

        class _FakeKernel:
            def __init__(self, arg_names):
                self.arg_names = arg_names
                self.calls = []

            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    self.calls.append((grid, args, kwargs))
                return _call

        fake_torch = types.SimpleNamespace(
            Tensor=_FakeTensor,
            float32="f32",
            empty=lambda shape, dtype=None, device=None: _FakeTensor(shape, dtype=dtype),
        )
        fake_partial = _FakeKernel(())

        for has_res in (False, True):
            arg_names = (
                ("part_mix_ptr", "part_sq_ptr", "part_mix_residual_ptr")
                if has_res
                else ("part_mix_ptr", "part_sq_ptr")
            )
            rk = _FakeKernel(arg_names)
            mod = types.ModuleType(f"fake_mhc_{has_res}")
            mod._hc_mix_reduce_sinkhorn_kernel = rk
            mod.hc_mix_stats_sinkhorn = (
                lambda x_flat, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, rms_eps, hc_eps: ("orig",)
            )
            with mock.patch.dict(sys.modules, {"torch": fake_torch}), mock.patch.object(
                mhc_decode, "_get_kernel", return_value=fake_partial
            ):
                mhc_decode._install(mod)
                x = _FakeTensor((1, 4096), stride=(4096, 1))
                fn = _FakeTensor((24, 4096), stride=(4096, 1))
                sc = _FakeTensor((3,))
                bs = _FakeTensor((24,))
                mod.hc_mix_stats_sinkhorn(x, fn, sc, bs, 4, 20, 1e-6, 1e-6)
            self.assertEqual(len(rk.calls), 1)
            kw = rk.calls[0][2]
            if has_res:
                self.assertIn("part_mix_residual_ptr", kw)
                self.assertIsNone(kw["part_mix_residual_ptr"])
            else:
                self.assertNotIn("part_mix_residual_ptr", kw)

    def test_gguf_dense_v41_quantized_params_uses_extracted_remap(self):
        from unittest import mock

        for _m in ("numpy", "torch"):
            try:
                __import__(_m)
            except ImportError:
                pass

        fake_gguf = types.ModuleType("gguf")
        fake_gguf.GGUFReader = object
        fake_gguf.quants = types.ModuleType("gguf.quants")

        _ensure_pkg(self, "sglang.srt.model_loader")
        names_mod = types.ModuleType("sglang.srt.model_loader.deepseek_v4_names")
        names_mod.remap_weight_name_to_dpsk_hf_format = (
            lambda n: "model." + n.replace(".ffn.shared_experts.w1.", ".mlp.shared_experts.gate_proj.")
        )

        class _ModelWithoutClassRemap:
            def named_parameters(self):
                return [("model.layers.0.mlp.shared_experts.gate_up_proj.qweight", object())]

        patch_mods = {
            "gguf": fake_gguf,
            "gguf.quants": fake_gguf.quants,
            "sglang.srt.model_loader.deepseek_v4_names": names_mod,
        }
        if "numpy" not in sys.modules:
            patch_mods["numpy"] = types.ModuleType("numpy")
        if "torch" not in sys.modules:
            patch_mods["torch"] = types.SimpleNamespace(Tensor=object)

        with mock.patch.dict(sys.modules, patch_mods):
            from yuzuri.tree.srt.layers.moe import kt_gguf_dense_v41

            q = kt_gguf_dense_v41._quantized_params(_ModelWithoutClassRemap())
            self.assertTrue(q("layers.0.ffn.shared_experts.w1.weight"))
            self.assertFalse(q("layers.0.attn_norm.weight"))

    def test_load_model_timeout_supports_coordinator_and_legacy(self):
        from datetime import timedelta
        from unittest import mock
        from yuzuri.hooks import load_model as lm

        # 1) Legacy layout: UNBALANCED_MODEL_LOADING_TIMEOUT_S on load_model_utils
        legacy_m = types.ModuleType("sglang.srt.model_executor.model_runner_components.load_model_utils")
        legacy_m.UNBALANCED_MODEL_LOADING_TIMEOUT_S = 480
        legacy_m.maybe_downgrade_dtype_for_legacy_gpu = lambda *, model_config: None
        with mock.patch.dict(os.environ, {"SGLANG_UNBALANCED_LOAD_TIMEOUT_S": "1800"}):
            lm._install(legacy_m)
        self.assertEqual(legacy_m.UNBALANCED_MODEL_LOADING_TIMEOUT_S, 1800)

        # 2) d9a2c236 layout: weight_cache.coordinator._LOAD_TIMEOUT + sync_ranks(*, timeout=...)
        _ensure_pkg(self, "sglang.srt.weight_cache")
        coord = _make_file_module(self, "sglang.srt.weight_cache.coordinator", '''
from datetime import timedelta
_LOAD_TIMEOUT = timedelta(seconds=480)
def sync_ranks(*, group=None, message=None, timeout: timedelta = _LOAD_TIMEOUT):
    return timeout
''')
        new_m = types.ModuleType("sglang.srt.model_executor.model_runner_components.load_model_utils")
        new_m.maybe_downgrade_dtype_for_legacy_gpu = lambda *, model_config: None
        with mock.patch.dict(os.environ, {"SGLANG_UNBALANCED_LOAD_TIMEOUT_S": "1800"}):
            lm._install(new_m)
        self.assertEqual(coord._LOAD_TIMEOUT, timedelta(seconds=1800))
        self.assertEqual(coord.sync_ranks(), timedelta(seconds=1800))

    def test_mistral5_mx_and_gdp_sm120_seams(self):
        from unittest import mock
        from yuzuri.hooks import sm120_decode

        # 1) _gdp_prefill_backend returns "sm120" instead of raising NotImplementedError on SM12x
        gdp_mod = types.ModuleType("fake_gdp_backend")

        def _orig_backend(device):
            raise NotImplementedError("Nemotron Shortcut GDP needs an SM90 or SM100-family GPU, got SM12x.")

        gdp_mod._gdp_prefill_backend = _orig_backend
        gdp_mod.gdp_decode_flashinfer = lambda **kw: ("orig_dec", kw)
        gdp_mod.gdp_prefill_flashinfer = lambda **kw: ("orig_pf", kw)
        gdp_mod.gdp_verify_flashinfer = lambda **kw: ("orig_ver", kw)
        with mock.patch.object(sm120_decode, "_gpu_sm120_ok", return_value=True), mock.patch.object(
            sm120_decode, "_get_lib", return_value=None
        ):
            sm120_decode._install_gdp(gdp_mod)
            self.assertEqual(gdp_mod._gdp_prefill_backend("cuda:0"), "sm120")

        # 2) Mistral5MxConfig.get_quant_method falls back to Mxfp4NonGatedMoEMethod when cutedsl is not active
        class _FakeFusedMoEMethodBase:
            pass

        _ensure_pkg(self, "sglang.srt.layers.moe.fused_moe_triton")
        fake_fmoe_layer = types.ModuleType("sglang.srt.layers.moe.fused_moe_triton.layer")
        fake_fmoe_layer.FusedMoEMethodBase = _FakeFusedMoEMethodBase
        fake_moe_utils = types.ModuleType("sglang.srt.layers.moe.utils")
        fake_moe_utils.MoeRunnerBackend = types.SimpleNamespace(TRITON="triton")
        _ensure_pkg(self, "sglang.srt.layers.utils")
        fake_common = types.ModuleType("sglang.srt.layers.utils.common")
        fake_common.set_weight_attrs = lambda p, attrs: None

        class _FakeMistral5MxConfig:
            def get_quant_method(self, layer, prefix):
                raise NotImplementedError("Mistral 5 MXFP4 experts require flashinfer_cutedsl.")

        mx_mod = types.ModuleType("sglang.srt.layers.quantization.mistral5_mx")
        mx_mod.Mistral5MxConfig = _FakeMistral5MxConfig
        with mock.patch.dict(
            sys.modules,
            {
                "sglang.srt.layers.moe.fused_moe_triton.layer": fake_fmoe_layer,
                "sglang.srt.layers.moe.utils": fake_moe_utils,
                "sglang.srt.layers.utils.common": fake_common,
            },
        ):
            sm120_decode._install_mistral5_mx(mx_mod)
            method = mx_mod.Mistral5MxConfig().get_quant_method(object(), "model.layers.0.moe.experts")
            self.assertEqual(type(method).__name__, "Mxfp4NonGatedMoEMethod")

        # 3) MistralLarge5ForConditionalGeneration gets get_model_config_for_expert_location
        _ensure_pkg(self, "sglang.srt.eplb")
        fake_eplb = types.ModuleType("sglang.srt.eplb.expert_location")
        fake_eplb.ModelConfigForExpertLocation = lambda **kw: kw

        class _FakeML5:
            pass

        ml5_mod = types.ModuleType("sglang.srt.models.mistral_large_5")
        ml5_mod.MistralLarge5ForConditionalGeneration = _FakeML5
        sm120_decode._install_mistral_large_5(ml5_mod)
        with mock.patch.dict(sys.modules, {"sglang.srt.eplb.expert_location": fake_eplb}):
            tc = types.SimpleNamespace(num_hidden_layers=44, n_routed_experts=512, n_group=1)
            cfg = types.SimpleNamespace(get_text_config=lambda: tc)
            loc = _FakeML5.get_model_config_for_expert_location(cfg)
            self.assertEqual(loc, {"num_layers": 44, "num_logical_experts": 512, "num_groups": 1})

    def test_sparse_mla_by_layout_keyword_only_hook_with_extra_upstream_param(self):
        from yuzuri.hooks import sparse_mla_by_layout as smla

        _ensure_pkg(self, "sglang.kernels.ops.attention")
        fmla = _make_file_module(self, "sglang.kernels.ops.attention.flash_mla_sm120", '''
_NOPE_DIM = 512
_ROPE_DIM = 64
_GLM_DSA_MODEL_ARCHS = ("GlmMoeDsaForCausalLM",)

def _validate_flashinfer_sparse_mla_backend(
    *,
    model_arch: str,
    device_sm_major: int,
    kv_cache_dtype,
    prefill_impl: str,
    decode_impl: str,
    index_kpool: bool = False,
) -> bool:
    return (
        model_arch in _GLM_DSA_MODEL_ARCHS
        and device_sm_major == 12
        and kv_cache_dtype == "fp8"
        and prefill_impl == "flashinfer_sparse_mla"
        and decode_impl == "flashinfer_sparse_mla"
        and index_kpool
    )
''')
        smla._install_kernel(fmla)
        smla._BUILDING.fits = True
        try:
            ok = fmla._validate_flashinfer_sparse_mla_backend(
                model_arch="CustomDsaArch",
                device_sm_major=12,
                kv_cache_dtype="fp8",
                prefill_impl="flashinfer_sparse_mla",
                decode_impl="flashinfer_sparse_mla",
                index_kpool=True,
            )
            self.assertTrue(ok)
        finally:
            smla._BUILDING.fits = False


if __name__ == "__main__":
    unittest.main()
