import functools
"""Fast SM120 1-warp-per-row CUDA decode kernels for GDP and MXFP8 GEMV, plus cached GDP decay clamp."""
import ctypes
import math
import os
import sys
try:
    import torch
except ImportError:
    torch = None

from yuzuri._finder import after_import

_SO_PATH = os.path.join(os.path.dirname(__file__), "libyuzuri_sm120_decode.so")
_ENABLED = os.environ.get("YUZURI_SM120_DECODE", "1") != "0"
if _ENABLED and os.path.exists(_SO_PATH):
    os.environ.setdefault("KT_CUDA_DOORBELL_SO", _SO_PATH)
_LIB = None
_UNSUPPORTED = False
_LOGGED = set()


def _log_once(tag, msg):
    if tag not in _LOGGED:
        _LOGGED.add(tag)
        print(f"[yuzuri-sm120] {msg}", file=sys.stderr, flush=True)


def _gpu_sm120_ok() -> bool:
    if not _ENABLED:
        return False
    if os.environ.get("YUZURI_SM120_FORCE", "0") == "1":
        return True
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        cap = torch.cuda.get_device_capability()
    except Exception:
        return False
    if cap[0] < 12:
        _log_once("unsupported_gpu", f"skipped SM120 kernels on sm_{cap[0]}{cap[1]} (requires sm_120+)")
        return False
    return True


def _get_lib():
    global _LIB, _UNSUPPORTED
    if not _ENABLED or _UNSUPPORTED:
        return None
    if not _gpu_sm120_ok():
        if torch is not None and torch.cuda.is_available():
            _UNSUPPORTED = True
        return None
    if _LIB is None and os.path.exists(_SO_PATH):
        lib = ctypes.CDLL(_SO_PATH)
        lib.launch_gdp_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_gdp_decode.restype = ctypes.c_int

        lib.launch_mxfp8_gemv_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_mxfp8_gemv_bf16.restype = ctypes.c_int

        lib.launch_mxfp4_ng_lutfree.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_mxfp4_ng_lutfree.restype = ctypes.c_int
        lib.launch_mxfp4_dequant_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_mxfp4_dequant_bf16.restype = ctypes.c_int
        lib.launch_gdp_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_gdp_prefill.restype = ctypes.c_int
        lib.launch_gdp_verify.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_gdp_verify.restype = ctypes.c_int
        lib.launch_relu2_softcap_inplace_bf16.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_float, ctypes.c_void_p]
        lib.launch_relu2_softcap_inplace_bf16.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _install_gdp(m):
    orig_backend = getattr(m, "_gdp_prefill_backend", None)
    if orig_backend is not None:
        @functools.wraps(orig_backend)
        def _gdp_prefill_backend_sm120(device):
            if _gpu_sm120_ok():
                return "sm120"
            if torch is not None and torch.cuda.is_available():
                try:
                    if torch.cuda.get_device_capability(device)[0] >= 12:
                        return "sm120"
                except Exception:
                    pass
            return orig_backend(device)

        m._gdp_prefill_backend = _gdp_prefill_backend_sm120

    decode_attr = "gdp_decode_flashinfer" if hasattr(m, "gdp_decode_flashinfer") else "gdp_decode_triton"
    orig = getattr(m, decode_attr, None)
    if orig is None or _get_lib() is None:
        return

    def gdp_decode_fast(*, layer, query, key, value, a, b, ssm_states, cache_indices, **extra_kw):
        lib = _get_lib()
        bsz, n_hh, num_heads, hk = key.shape
        hv = value.shape[-1]
        if (
            lib is not None
            and hk == 128
            and (hv % 4 == 0)
            and query.dtype == torch.bfloat16
            and key.dtype == torch.bfloat16
            and value.dtype == torch.bfloat16
            and a.dtype == torch.bfloat16
            and b.dtype == torch.bfloat16
            and ssm_states.dtype in (torch.float32, torch.bfloat16)
            and cache_indices.dtype in (torch.int32, torch.int64)
        ):
            q = query.contiguous()
            k = key.contiguous()
            v = value.contiguous()
            a_c = a.view(bsz, num_heads).contiguous()
            b_c = b.view(bsz, n_hh, num_heads).contiguous()
            a_log = layer.A_log.contiguous()
            dt_bias = layer.dt_bias.contiguous()
            out = torch.empty((bsz, num_heads, hv), dtype=q.dtype, device=q.device)
            stream = torch.cuda.current_stream(q.device).cuda_stream
            state_is_bf16 = 1 if ssm_states.dtype == torch.bfloat16 else 0
            idx_is_i64 = 1 if cache_indices.dtype == torch.int64 else 0
            _log_once("gdp", f"gdp_decode_fast ACTIVE (state={ssm_states.dtype}, idx={cache_indices.dtype}, heads={num_heads}, nhh={n_hh})")
            err = lib.launch_gdp_decode(
                q.data_ptr(), k.data_ptr(), v.data_ptr(),
                a_c.data_ptr(), b_c.data_ptr(),
                a_log.data_ptr(), dt_bias.data_ptr(),
                ssm_states.data_ptr(), cache_indices.data_ptr(), out.data_ptr(),
                bsz, n_hh, num_heads, hv,
                q.stride(0), q.stride(1),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                a_c.stride(0), a_c.stride(1),
                b_c.stride(0), b_c.stride(1), b_c.stride(2),
                ssm_states.stride(0), ssm_states.stride(1), ssm_states.stride(2),
                out.stride(0), out.stride(1),
                float(1.0 / math.sqrt(hk)), state_is_bf16, idx_is_i64, stream,
            )
            if err == 0:
                return out
        _log_once("gdp_fb", f"gdp_decode_fast FALLBACK (q={query.dtype}, state={ssm_states.dtype}, idx={cache_indices.dtype}, hk={hk}, hv={hv})")
        return orig(
            layer=layer, query=query, key=key, value=value,
            a=a, b=b, ssm_states=ssm_states, cache_indices=cache_indices,
            **extra_kw,
        )

    setattr(m, decode_attr, gdp_decode_fast)

    prefill_attr = "gdp_prefill_flashinfer" if hasattr(m, "gdp_prefill_flashinfer") else "gdp_prefill_torch"
    orig_prefill = getattr(m, prefill_attr, None)
    if orig_prefill is not None:
        def gdp_prefill_fast(*, query, key, value, alpha, beta, ssm_states, cache_indices, query_start_loc, **extra_kw):
            lib = _get_lib()
            num_tokens, num_heads, hk = query.shape
            n_hh = key.shape[1]
            hv = value.shape[-1]
            num_reqs = query_start_loc.shape[0] - 1
            if (
                num_tokens >= 128
                and hk == 128
                and hv <= hk
                and query.is_cuda
                and query.dtype == torch.bfloat16
                and key.dtype == torch.bfloat16
                and value.dtype == torch.bfloat16
                and num_reqs >= 1
                and bool((cache_indices[:num_reqs] >= 0).all().item())
            ):
                try:
                    from flashinfer.gdn_prefill import chunk_gated_delta_rule as _fi_gdn
                    q3 = torch.zeros((num_tokens, n_hh, num_heads, hk), dtype=query.dtype, device=query.device)
                    q3[:, n_hh - 1] = query
                    q3 = q3.reshape(num_tokens * n_hh, num_heads, hk)
                    k3 = key.reshape(num_tokens * n_hh, num_heads, hk).contiguous()
                    if hv < hk:
                        v3 = torch.zeros((num_tokens * n_hh, num_heads, hk), dtype=value.dtype, device=query.device)
                        v3[:, :, :hv] = value.reshape(num_tokens * n_hh, num_heads, hv)
                    else:
                        v3 = value.reshape(num_tokens * n_hh, num_heads, hv).contiguous()
                    g3 = torch.ones((num_tokens, n_hh, num_heads), dtype=torch.float32, device=query.device)
                    g3[:, 0] = alpha.float().view(num_tokens, num_heads)
                    g3 = g3.reshape(num_tokens * n_hh, num_heads)
                    b3 = beta.float().view(num_tokens, n_hh, num_heads).reshape(num_tokens * n_hh, num_heads)
                    cu3 = (query_start_loc * n_hh).to(torch.int64)
                    slots_l = cache_indices[:num_reqs].long()
                    if hv < hk:
                        init_s = torch.zeros((num_reqs, num_heads, hk, hk), dtype=torch.float32, device=query.device)
                        init_s[:, :, :hv, :] = ssm_states[slots_l].float()
                    else:
                        init_s = ssm_states[slots_l].float().contiguous()
                    o3, final_s = _fi_gdn(
                        q=q3, k=k3, v=v3, g=g3, beta=b3,
                        scale=hk ** -0.5,
                        initial_state=init_s,
                        output_final_state=True,
                        cu_seqlens=cu3,
                        use_qk_l2norm_in_kernel=True,
                        gate_domain="linear",
                    )
                    ssm_states[slots_l] = final_s[:, :, :hv, :].to(ssm_states.dtype)
                    out = o3[:, :, :hv].view(num_tokens, n_hh, num_heads, hv)[:, n_hh - 1].contiguous()
                    _log_once("gdp_prefill_fi", f"gdp_prefill SM120 CuTe-DSL ACTIVE (T={num_tokens}, H={num_heads}, Dv={hv}, nhh={n_hh})")
                    return out
                except Exception as _e:
                    _log_once("gdp_prefill_fi_err", f"gdp_prefill SM120 CuTe-DSL fallback: {_e}")
            if (
                lib is not None
                and hk == 128
                and query.is_cuda
                and query.dtype == torch.bfloat16
                and key.dtype == torch.bfloat16
                and value.dtype == torch.bfloat16
                and ssm_states.dtype in (torch.float32, torch.bfloat16)
                and ssm_states.is_contiguous()
            ):
                q = query.contiguous()
                k = key.contiguous()
                v = value.contiguous()
                a = alpha.float().view(num_tokens, num_heads).contiguous()
                b = beta.float().view(num_tokens, n_hh, num_heads).contiguous()
                cu = query_start_loc.to(torch.int32).contiguous()
                sl = cache_indices.to(torch.int32).contiguous()
                out = torch.zeros((num_tokens, num_heads, hv), dtype=q.dtype, device=q.device)
                state_is_bf16 = 1 if ssm_states.dtype == torch.bfloat16 else 0
                stream = torch.cuda.current_stream(q.device).cuda_stream
                _log_once("gdp_prefill", f"gdp_prefill_fast ACTIVE (T={num_tokens}, H={num_heads}, Dv={hv}, nhh={n_hh}, state={ssm_states.dtype})")
                rc = lib.launch_gdp_prefill(
                    q.data_ptr(), k.data_ptr(), v.data_ptr(),
                    a.data_ptr(), b.data_ptr(), ssm_states.data_ptr(),
                    cu.data_ptr(), sl.data_ptr(), out.data_ptr(),
                    num_heads, hv, n_hh, num_reqs, state_is_bf16, stream,
                )
                if rc == 0:
                    return out
            return orig_prefill(
                query=query, key=key, value=value, alpha=alpha, beta=beta,
                ssm_states=ssm_states, cache_indices=cache_indices, query_start_loc=query_start_loc,
                **extra_kw,
            )

        setattr(m, prefill_attr, gdp_prefill_fast)

    orig_verify = getattr(m, "gdp_verify_flashinfer", None)
    if orig_verify is not None:
        def gdp_verify_fast(
            *,
            layer,
            query,
            key,
            value,
            a,
            b,
            ssm_states,
            cache_indices,
            scratch,
            scratch_rows,
            num_draft_tokens,
            **extra_kw,
        ):
            lib = _get_lib()
            num_tokens, n_hh, num_heads, hk = key.shape
            batch = num_tokens // num_draft_tokens
            hv = value.shape[-1]
            if (
                lib is not None
                and hk == 128
                and query.is_cuda
                and query.dtype == torch.bfloat16
                and ssm_states.dtype in (torch.float32, torch.bfloat16)
                and ssm_states.is_contiguous()
                and scratch.is_contiguous()
            ):
                q = query.contiguous()
                k = key.contiguous()
                v = value.contiguous()
                a_c = a.contiguous()
                b_c = b.contiguous()
                a_log = layer.A_log.float().contiguous()
                dt_bias = layer.dt_bias.float().contiguous()
                sl = cache_indices[:batch].to(torch.int32).contiguous()
                sr = scratch_rows[:batch].to(torch.int32).contiguous()
                out = torch.empty((num_tokens, num_heads, hv), dtype=q.dtype, device=q.device)
                state_is_bf16 = 1 if ssm_states.dtype == torch.bfloat16 else 0
                stream = torch.cuda.current_stream(q.device).cuda_stream
                _log_once("gdp_verify", f"gdp_verify_fast ACTIVE (B={batch}, T={num_draft_tokens}, H={num_heads}, Dv={hv}, nhh={n_hh}, state={ssm_states.dtype})")
                rc = lib.launch_gdp_verify(
                    q.data_ptr(), k.data_ptr(), v.data_ptr(),
                    a_c.data_ptr(), b_c.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(),
                    ssm_states.data_ptr(), sl.data_ptr(), scratch.data_ptr(), sr.data_ptr(),
                    out.data_ptr(), batch, num_draft_tokens, num_heads, hv, n_hh, state_is_bf16, stream,
                )
                if rc == 0:
                    return out
            return orig_verify(
                layer=layer, query=query, key=key, value=value, a=a, b=b,
                ssm_states=ssm_states, cache_indices=cache_indices,
                scratch=scratch, scratch_rows=scratch_rows, num_draft_tokens=num_draft_tokens,
                **extra_kw,
            )

        m.gdp_verify_flashinfer = gdp_verify_fast


def _try_mxfp8_gemv_fast(x, weight, weight_scale_inv, bias=None):
    lib = _get_lib()
    if lib is None or isinstance(x, tuple) or not getattr(x, "is_cuda", False):
        return None
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x_2d = x.reshape(-1, K)
    M = x_2d.shape[0]
    if (
        M <= 8
        and (K % 16 == 0)
        and x_2d.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight_scale_inv is not None
        and (bias is None or (bias.dtype == torch.bfloat16 and bias.is_contiguous()))
    ):
        x_c = x_2d.contiguous()
        s_u8 = weight_scale_inv.view(torch.uint8)
        out = torch.empty((M, N), dtype=x_c.dtype, device=x_c.device)
        stream = torch.cuda.current_stream(x_c.device).cuda_stream
        bias_ptr = bias.data_ptr() if bias is not None else 0
        _log_once("fp8", f"mxfp8_gemv_fast ACTIVE (M={M}, N={N}, K={K})")
        err = lib.launch_mxfp8_gemv_bf16(
            x_c.data_ptr(), weight.data_ptr(), s_u8.data_ptr(), bias_ptr, out.data_ptr(),
            M, N, K, s_u8.stride(0), stream,
        )
        if err == 0:
            return out.reshape(*orig_shape[:-1], N)
    return None


def _install_fp8(m):
    if _get_lib() is None:
        return
    orig = getattr(m, "_mxfp8_decode_gemv", None)
    if orig is not None:
        def mxfp8_gemv_fast(x, weight, weight_scale_inv, bias=None):
            fast = _try_mxfp8_gemv_fast(x, weight, weight_scale_inv, bias=bias)
            if fast is not None:
                return fast
            return orig(x, weight, weight_scale_inv, bias=bias)

        m._mxfp8_decode_gemv = mxfp8_gemv_fast

    fp8_cls = getattr(m, "Fp8LinearMethod", None)
    orig_apply = getattr(fp8_cls, "apply", None) if fp8_cls is not None else None
    if orig_apply is not None and not getattr(fp8_cls, "_yuzuri_sm120_mxfp8_patched", False):
        @functools.wraps(orig_apply)
        def apply_mxfp8_fast(self, layer, x, bias=None):
            if getattr(self, "use_mxfp8", False) and not getattr(self, "convert_mxfp8_to_block", False):
                fast = _try_mxfp8_gemv_fast(
                    x,
                    layer.weight,
                    getattr(layer, "weight_scale_inv", None),
                    bias=bias,
                )
                if fast is not None:
                    return fast
            return orig_apply(self, layer, x, bias)

        fp8_cls.apply = apply_mxfp8_fast
        fp8_cls._yuzuri_sm120_mxfp8_patched = True


def _install_clamp(m):
    cls = getattr(m, "NemotronShortcutGatedDeltaProduct", None)
    if cls is None:
        return
    orig = getattr(cls, "_clamp_decay_input", None)
    if orig is None:
        return

    def _clamp_decay_input_cached(self, a):
        if self.g_clamp_value is None:
            return a
        upper = self.__dict__.get("_yuzuri_a_upper")
        if upper is None or upper.device != a.device:
            bound = torch.expm1(self.g_clamp_value * torch.exp(-self.A_log))
            upper = (torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny)) - self.dt_bias).to(a.dtype)
            self.__dict__["_yuzuri_a_upper"] = upper
        return torch.minimum(a, upper)

    cls._clamp_decay_input = _clamp_decay_input_cached


after_import("sglang.srt.layers.attention.linear.gdp_backend", _install_gdp)
after_import("sglang.srt.layers.quantization.fp8", _install_fp8)


def _mxfp4_ng_scales(layer):
    s13 = getattr(layer, "w13_weight_scale_inv", None)
    if s13 is None:
        s13 = layer.w13_weight_scale
    s2 = getattr(layer, "w2_weight_scale_inv", None)
    if s2 is None:
        s2 = layer.w2_weight_scale
    return s13, s2


def _wrap_mxfp4_ng_apply(orig):
    @functools.wraps(orig)
    def apply_fast(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        lib = _get_lib()
        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights = topk_output.topk_weights
        topk_ids = topk_output.topk_ids
        if (
            lib is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and (x.shape[0] <= 32 or torch.cuda.is_current_stream_capturing())
            and layer.w13_weight.shape[0] > 0
            and topk_ids.dtype in (torch.int32, torch.int64)
            and topk_weights.dtype == torch.float32
            and layer.w13_weight.is_contiguous()
            and layer.w2_weight.is_contiguous()
            and (x.shape[1] % 32 == 0)
            and (layer.w13_weight.shape[1] % 32 == 0)
        ):
            s13, s2 = _mxfp4_ng_scales(layer)
            M, H = x.shape
            top_k = topk_ids.shape[1]
            E, N = layer.w13_weight.shape[0], layer.w13_weight.shape[1]
            clamp_val = getattr(layer, "gemm1_clamp_limit", None)
            if clamp_val is None:
                clamp_val = getattr(getattr(layer, "moe_runner_config", None), "gemm1_clamp_limit", None)
            routed_scale = getattr(getattr(layer, "moe_runner_config", None), "routed_scaling_factor", 1.0)
            apply_scale = not getattr(layer, "should_fuse_routed_scaling_factor_in_topk", True)
            scale_mul = float(routed_scale) if (apply_scale and routed_scale is not None) else 1.0

            x_c = x.contiguous()
            ids_c = topk_ids.contiguous()
            wts_c = topk_weights.contiguous()
            mid = torch.empty((M, top_k, N), dtype=x.dtype, device=x.device)
            out = torch.empty((M, H), dtype=x.dtype, device=x.device)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            idx_is_i64 = 1 if ids_c.dtype == torch.int64 else 0
            _log_once("mxfp4_ng", f"mxfp4_ng_lutfree ACTIVE (M={M}, E={E}, N={N}, H={H}, top_k={top_k}, idx={ids_c.dtype})")
            err = lib.launch_mxfp4_ng_lutfree(
                x_c.data_ptr(), layer.w13_weight.data_ptr(), s13.data_ptr(),
                layer.w2_weight.data_ptr(), s2.data_ptr(),
                ids_c.data_ptr(), wts_c.data_ptr(), mid.data_ptr(), out.data_ptr(),
                M, top_k, N, H, E,
                float(clamp_val) if clamp_val is not None else 0.0,
                scale_mul, idx_is_i64, stream,
            )
            if err == 0:
                return StandardCombineInput(hidden_states=out)
        elif (
            lib is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.shape[0] > 32
            and not torch.cuda.is_current_stream_capturing()
            and layer.w13_weight.shape[0] > 0
            and hasattr(torch, "_grouped_mm")
            and layer.w13_weight.is_contiguous()
            and layer.w2_weight.is_contiguous()
        ):
            s13, s2 = _mxfp4_ng_scales(layer)
            T, H = x.shape
            top_k = topk_ids.shape[1]
            E, N = layer.w13_weight.shape[0], layer.w13_weight.shape[1]
            clamp_val = getattr(layer, "gemm1_clamp_limit", None)
            if clamp_val is None:
                clamp_val = getattr(getattr(layer, "moe_runner_config", None), "gemm1_clamp_limit", None)
            routed_scale = getattr(getattr(layer, "moe_runner_config", None), "routed_scaling_factor", 1.0)
            apply_scale = not getattr(layer, "should_fuse_routed_scaling_factor_in_topk", True)
            scale_mul = float(routed_scale) if (apply_scale and routed_scale is not None) else 1.0

            flat_ids = topk_ids.reshape(-1)
            flat_w = topk_weights.reshape(-1)
            valid_mask = (flat_ids >= 0) & (flat_ids < E)
            valid_pos = valid_mask.nonzero(as_tuple=False).squeeze(-1)
            if valid_pos.numel() == 0:
                return StandardCombineInput(hidden_states=torch.zeros_like(x))

            valid_eids = flat_ids[valid_pos].to(torch.int64)
            order = torch.argsort(valid_eids)
            sorted_eids = valid_eids[order]
            sorted_pos = valid_pos[order]
            sorted_tok = torch.div(sorted_pos, top_k, rounding_mode="floor")
            sorted_w = flat_w[sorted_pos].float()
            if scale_mul != 1.0:
                sorted_w = sorted_w * scale_mul
            sorted_x = x[sorted_tok].contiguous()

            counts = torch.bincount(sorted_eids, minlength=E)
            cum = torch.cumsum(counts, dim=0, dtype=torch.int32)
            G = 16 if T > 1024 else 4
            n_groups = (E + G - 1) // G
            cum_host = cum.tolist()
            bounds = [0] + cum_host
            group_ends = [cum_host[min((g + 1) * G, E) - 1] for g in range(n_groups)]

            out_fp32 = torch.zeros((T, H), dtype=torch.float32, device=x.device)
            w1_bf16_full = torch.empty((min(G, E), N, H), dtype=torch.bfloat16, device=x.device)
            w2_bf16_full = torch.empty((min(G, E), H, N), dtype=torch.bfloat16, device=x.device)
            stream = torch.cuda.current_stream(x.device).cuda_stream

            for g in range(n_groups):
                tok_start = 0 if g == 0 else group_ends[g - 1]
                tok_end = group_ends[g]
                if tok_end <= tok_start:
                    continue
                start = g * G
                cnt = min(G, E - start)
                w1_bf16 = w1_bf16_full[:cnt]
                w2_bf16 = w2_bf16_full[:cnt]
                rc1 = lib.launch_mxfp4_dequant_bf16(
                    layer.w13_weight[start : start + cnt].data_ptr(),
                    s13[start : start + cnt].data_ptr(),
                    w1_bf16.data_ptr(), cnt * N, H, stream,
                )
                rc2 = lib.launch_mxfp4_dequant_bf16(
                    layer.w2_weight[start : start + cnt].data_ptr(),
                    s2[start : start + cnt].data_ptr(),
                    w2_bf16.data_ptr(), cnt * H, N, stream,
                )
                if rc1 != 0 or rc2 != 0:
                    return orig(self, layer, dispatch_output)
                grp_offs = cum[start : start + cnt] - tok_start
                gx = sorted_x[tok_start:tok_end]
                h = torch._grouped_mm(gx, w1_bf16.transpose(1, 2), offs=grp_offs)
                rc3 = lib.launch_relu2_softcap_inplace_bf16(
                    h.data_ptr(), h.numel(), float(clamp_val) if clamp_val is not None else 0.0, stream
                )
                if rc3 != 0:
                    raise RuntimeError(f"launch_relu2_softcap_inplace_bf16 failed with rc={rc3}")
                y = torch._grouped_mm(h, w2_bf16.transpose(1, 2), offs=grp_offs).float()
                y.mul_(sorted_w[tok_start:tok_end].unsqueeze(-1))
                t_slice = sorted_tok[tok_start:tok_end]
                for j in range(cnt):
                    a_i = max(bounds[start + j], tok_start) - tok_start
                    b_i = min(bounds[start + j + 1], tok_end) - tok_start
                    if b_i > a_i:
                        out_fp32.index_add_(0, t_slice[a_i:b_i], y[a_i:b_i])

            _log_once("mxfp4_ng_prefill", f"mxfp4_ng_grouped_mm ACTIVE (T={T}, E={E}, N={N}, H={H})")
            return StandardCombineInput(hidden_states=out_fp32.to(x.dtype))
        return orig(self, layer, dispatch_output)

    return apply_fast


def _install_mxfp4_ng(m):
    cls = getattr(m, "Mxfp4NonGatedMoEMethod", None)
    if cls is None or _get_lib() is None:
        return
    orig = getattr(cls, "apply", None)
    if orig is None:
        return
    cls.apply = _wrap_mxfp4_ng_apply(orig)


def _build_mxfp4_nongated_method_cls():
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoEMethodBase
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.utils.common import set_weight_attrs

    class Mxfp4NonGatedMoEMethod(FusedMoEMethodBase):
        """Non-gated MXFP4 routed experts (Mistral 5 / NemoChonk clamped relu2) for Triton/KT/SM120."""

        _FP4_LUT_VALUES = (
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        )

        def __init__(self, quant_config):
            super().__init__()
            self.quant_config = quant_config
            self.runner = None
            self.moe_runner_config = None
            self._lut_cache = {}

        def create_moe_runner(self, layer, moe_runner_config):
            self.moe_runner_config = moe_runner_config
            self.runner = None

        def get_moe_runner_backend(self, layer):
            return MoeRunnerBackend.TRITON

        def get_moe_routing_method_type(self, layer, requested_method):
            return requested_method

        def create_weights(
            self,
            layer,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype,
            **extra_weight_attrs,
        ):
            if hidden_size % 32 or intermediate_size_per_partition % 32:
                raise ValueError(
                    f"MXFP4 experts need hidden ({hidden_size}) and per-rank "
                    f"intermediate ({intermediate_size_per_partition}) sizes divisible by 32."
                )
            extra_weight_attrs.pop("with_bias", None)
            shapes = {
                "w13": (num_experts, intermediate_size_per_partition, hidden_size),
                "w2": (num_experts, hidden_size, intermediate_size_per_partition),
            }
            for name, (experts, rows, cols) in shapes.items():
                weight = torch.nn.Parameter(
                    torch.zeros(experts, rows, cols // 2, dtype=torch.uint8),
                    requires_grad=False,
                )
                layer.register_parameter(f"{name}_weight", weight)
                set_weight_attrs(weight, extra_weight_attrs)
                scale = torch.nn.Parameter(
                    torch.full((experts, rows, cols // 32), 127, dtype=torch.uint8),
                    requires_grad=False,
                )
                layer.register_parameter(f"{name}_weight_scale", scale)
                set_weight_attrs(scale, extra_weight_attrs)
                scale.quant_method = "group"

        def _dequant_mxfp4(self, u8_w, u8_s, out_dtype):
            dev = u8_w.device
            lut = self._lut_cache.get(dev)
            if lut is None:
                lut = torch.tensor(self._FP4_LUT_VALUES, dtype=torch.float32, device=dev)
                self._lut_cache[dev] = lut
            lo = lut[(u8_w & 0x0F).long()]
            hi = lut[((u8_w >> 4) & 0x0F).long()]
            vals = torch.stack((lo, hi), dim=-1).reshape(u8_w.shape[0], u8_w.shape[1] * 2)
            sc = (u8_s.to(torch.int32) << 23).view(torch.float32)
            return (vals.view(u8_w.shape[0], u8_s.shape[1], 32) * sc.unsqueeze(-1)).reshape(u8_w.shape[0], -1).to(out_dtype)

        def apply(self, layer, dispatch_output):
            from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

            x = dispatch_output.hidden_states
            topk_output = dispatch_output.topk_output
            topk_weights = topk_output.topk_weights
            topk_ids = topk_output.topk_ids
            E = layer.w13_weight.shape[0]
            if E == 0 or x.shape[0] == 0:
                return StandardCombineInput(hidden_states=torch.zeros_like(x))
            s13, s2 = _mxfp4_ng_scales(layer)
            out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
            clamp_val = getattr(layer, "gemm1_clamp_limit", None)
            if clamp_val is None:
                clamp_val = getattr(getattr(layer, "moe_runner_config", None), "gemm1_clamp_limit", None)
            routed_scale = getattr(getattr(layer, "moe_runner_config", None), "routed_scaling_factor", 1.0)
            apply_scale = not getattr(layer, "should_fuse_routed_scaling_factor_in_topk", True)
            scale_mul = float(routed_scale) if (apply_scale and routed_scale is not None) else 1.0
            for eid_t in topk_ids.unique():
                eid = int(eid_t.item())
                if eid < 0 or eid >= E:
                    continue
                mask = topk_ids == eid
                tok_idx, k_idx = mask.nonzero(as_tuple=True)
                w1 = self._dequant_mxfp4(layer.w13_weight[eid], s13[eid], x.dtype)
                w2 = self._dequant_mxfp4(layer.w2_weight[eid], s2[eid], x.dtype)
                h = torch.nn.functional.relu(x[tok_idx] @ w1.t())
                if clamp_val is not None and float(clamp_val) > 0.0:
                    h = h.clamp(max=float(clamp_val))
                h = h * h
                y = (h @ w2.t()).float() * (topk_weights[tok_idx, k_idx].float().unsqueeze(-1) * scale_mul)
                out.index_add_(0, tok_idx, y)
            return StandardCombineInput(hidden_states=out.to(x.dtype))

    Mxfp4NonGatedMoEMethod.apply = _wrap_mxfp4_ng_apply(Mxfp4NonGatedMoEMethod.apply)
    return Mxfp4NonGatedMoEMethod


def _install_mistral5_mx(m):
    cfg_cls = getattr(m, "Mistral5MxConfig", None)
    if cfg_cls is None or getattr(cfg_cls, "_yuzuri_mxfp4_ng_patched", False):
        return
    orig_get = cfg_cls.get_quant_method
    method_cls_box = [None]

    @functools.wraps(orig_get)
    def get_quant_method(self, layer, prefix):
        try:
            return orig_get(self, layer, prefix)
        except NotImplementedError as exc:
            if "flashinfer_cutedsl" not in str(exc):
                raise
            if method_cls_box[0] is None:
                method_cls_box[0] = _build_mxfp4_nongated_method_cls()
                m.Mxfp4NonGatedMoEMethod = method_cls_box[0]
            return method_cls_box[0](self)

    cfg_cls.get_quant_method = get_quant_method
    cfg_cls._yuzuri_mxfp4_ng_patched = True


def _attach_expert_location_config(cls):
    if cls is None or hasattr(cls, "get_model_config_for_expert_location"):
        return

    @classmethod
    def get_model_config_for_expert_location(klass, config):
        from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation

        tc = config.get_text_config() if hasattr(config, "get_text_config") else getattr(config, "text_config", config)
        return ModelConfigForExpertLocation(
            num_layers=tc.num_hidden_layers,
            num_logical_experts=tc.n_routed_experts,
            num_groups=getattr(tc, "n_group", 1) or 1,
        )

    cls.get_model_config_for_expert_location = get_model_config_for_expert_location


def _install_mistral_large_5(m):
    _attach_expert_location_config(getattr(m, "MistralLarge5ForConditionalGeneration", None))


def _install_nemotron_shortcut_model(m):
    _install_clamp(m)
    _attach_expert_location_config(getattr(m, "NemotronShortcutForConditionalGeneration", None))


after_import("sglang.srt.layers.quantization.modelopt_quant", _install_mxfp4_ng)
after_import("sglang.srt.layers.quantization.mistral5_mx", _install_mistral5_mx)
after_import("sglang.srt.models.mistral_large_5", _install_mistral_large_5)
after_import("sglang.srt.models.nemotron_shortcut", _install_nemotron_shortcut_model)

# --- Optional per-stage CUDA-event critical-path probe (YUZURI_STAGE_PROBE=1) ---
if os.environ.get("YUZURI_STAGE_PROBE", "0") == "1":
    _PROBE_STEPS = []
    _CUR = {}

    def _ev_start(name):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        return (name, s, e)

    def _ev_end(tok):
        name, s, e = tok
        e.record()
        _CUR.setdefault(name, []).append((s, e))

    def _install_probe_model(m):
        for cls_name, tag in [
            ("NemotronShortcutGatedDeltaProduct", "gdp_layer"),
            ("NemotronShortcutAttention", "attn_layer"),
            ("NemotronShortcutMoE", "moe_layer"),
        ]:
            cls = getattr(m, cls_name, None)
            if cls is None:
                continue
            orig = cls.forward

            def _make(o, t):
                @functools.wraps(o)
                def wrapped(self, *a, **kw):
                    x = a[0] if a else kw.get("hidden_states")
                    if x is not None and x.shape[0] == 1 and not torch.cuda.is_current_stream_capturing():
                        tk = _ev_start(t)
                        out = o(self, *a, **kw)
                        _ev_end(tk)
                        return out
                    return o(self, *a, **kw)
                return wrapped

            cls.forward = _make(orig, tag)

        mdl = getattr(m, "NemotronShortcutForConditionalGeneration", None)
        if mdl is not None:
            orig_fwd = mdl.forward

            @functools.wraps(orig_fwd)
            def wrapped_fwd(self, input_ids, positions, forward_batch, *a, **kw):
                is_dec = (input_ids.shape[0] == 1 and not torch.cuda.is_current_stream_capturing())
                if is_dec:
                    _CUR.clear()
                    tk = _ev_start("full_model")
                out = orig_fwd(self, input_ids, positions, forward_batch, *a, **kw)
                if is_dec:
                    _ev_end(tk)
                    torch.cuda.synchronize()
                    step = {k: sum(s.elapsed_time(e) for s, e in v) for k, v in _CUR.items()}
                    _PROBE_STEPS.append(step)
                    if len(_PROBE_STEPS) == 30 and torch.distributed.get_rank() == 0:
                        import statistics
                        print("\n=== [YUZURI_STAGE_PROBE] 30-step decode median (ms/tok) ===", file=sys.stderr, flush=True)
                        for k in sorted(step.keys()):
                            vals = [st.get(k, 0.0) for st in _PROBE_STEPS[5:]]
                            print(f"  {k:22s}: median={statistics.median(vals):6.3f} ms  mean={statistics.mean(vals):6.3f} ms  min={min(vals):6.3f}  max={max(vals):6.3f}", file=sys.stderr, flush=True)
                        print("===========================================================\n", file=sys.stderr, flush=True)
                return out

            mdl.forward = wrapped_fwd

    def _install_probe_kt_methods(m):
        for fn_name, tag in [("submit", "kt_submit")]:
            orig = getattr(m, fn_name, None)
            if orig is None:
                continue

            def _make(o, t):
                @functools.wraps(o)
                def wrapped(*a, **kw):
                    if not torch.cuda.is_current_stream_capturing() and _CUR:
                        tk = _ev_start(t)
                        out = o(*a, **kw)
                        _ev_end(tk)
                        return out
                    return o(*a, **kw)
                return wrapped

            setattr(m, fn_name, _make(orig, tag))

    def _install_probe_kt_sync(m):
        K = m.KTEPWrapperMethod
        orig = getattr(K, "sync", None)
        if orig is None:
            return

        @functools.wraps(orig)
        def wrapped(self, x):
            if not torch.cuda.is_current_stream_capturing() and _CUR:
                tk = _ev_start("kt_sync_wait")
                out = orig(self, x)
                _ev_end(tk)
                return out
            return orig(self, x)

        K.sync = wrapped

    def _install_probe_moe_gpu(m):
        cls = getattr(m, "Mxfp4NonGatedMoEMethod", None)
        if cls is None:
            return
        orig = cls.apply

        @functools.wraps(orig)
        def wrapped(self, *a, **kw):
            if not torch.cuda.is_current_stream_capturing() and _CUR:
                tk = _ev_start("moe_gpu_mxfp4")
                out = orig(self, *a, **kw)
                _ev_end(tk)
                return out
            return orig(self, *a, **kw)

        cls.apply = wrapped

    def _install_probe_ar(m):
        G = m.GroupCoordinator
        orig = G.all_reduce

        @functools.wraps(orig)
        def wrapped(self, input_):
            if not torch.cuda.is_current_stream_capturing() and _CUR and input_.shape[0] == 1:
                tk = _ev_start("tp_all_reduce")
                out = orig(self, input_)
                _ev_end(tk)
                return out
            return orig(self, input_)

        G.all_reduce = wrapped

    after_import("sglang.srt.models.nemotron_shortcut", _install_probe_model)
    after_import("sglang.srt.layers.moe.kt_ep_methods", _install_probe_kt_methods)
    after_import("sglang.srt.layers.moe.kt_ep_wrapper", _install_probe_kt_sync)
    after_import("sglang.srt.layers.quantization.modelopt_quant", _install_probe_moe_gpu)
    after_import("sglang.srt.distributed.parallel_state", _install_probe_ar)

# --- Lightweight Prefill Critical-Path Probe (YUZURI_PREFILL_PROBE=1) ---
if os.environ.get("YUZURI_PREFILL_PROBE", "0") == "1":
    _PF_EV = {}
    _PF_SEEN = [0]

    def _pf_wrap(tag, orig):
        @functools.wraps(orig)
        def wrapped(*a, **kw):
            if not torch.cuda.is_current_stream_capturing():
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                out = orig(*a, **kw)
                e.record()
                _PF_EV.setdefault(tag, []).append((s, e))
                return out
            return orig(*a, **kw)
        return wrapped

    def _pf_install_model(m):
        for cname, tag in [
            ("NemotronShortcutGatedDeltaProduct", "gdp_layer"),
            ("NemotronShortcutAttention", "attn_layer"),
            ("NemotronShortcutMoE", "moe_layer"),
            ("NemotronShortcutMLP", "dense_mlp"),
        ]:
            c = getattr(m, cname, None)
            if c is not None and hasattr(c, "forward"):
                c.forward = _pf_wrap(tag, c.forward)
        tm = getattr(m, "NemotronShortcutTextModel", None)
        if tm is not None:
            orig_fwd = tm.forward
            @functools.wraps(orig_fwd)
            def fwd_logged(self, *a, **kw):
                fb = a[2] if len(a) > 2 else kw.get("forward_batch")
                n_tok = fb.input_ids.shape[0] if fb is not None and hasattr(fb, "input_ids") else 0
                if n_tok >= 4096 and not torch.cuda.is_current_stream_capturing():
                    _PF_EV.clear()
                    t0 = torch.cuda.Event(enable_timing=True)
                    t1 = torch.cuda.Event(enable_timing=True)
                    t0.record()
                    out = orig_fwd(self, *a, **kw)
                    t1.record()
                    torch.cuda.synchronize()
                    tot = t0.elapsed_time(t1)
                    parts = []
                    for k, evs in sorted(_PF_EV.items()):
                        ms = sum(s.elapsed_time(e) for s, e in evs)
                        parts.append(f"{k}={ms:.1f}ms({len(evs)})")
                    print(f"[PREFILL-PROBE T={n_tok}] total={tot:.1f}ms ({n_tok/(tot/1000):.0f} tok/s) | " + " ".join(parts), flush=True)
                    _PF_EV.clear()
                    return out
                return orig_fwd(self, *a, **kw)
            tm.forward = fwd_logged

    def _pf_install_stream(m):
        c = getattr(m, "MXFP4NonGatedStreamPrefill", None)
        if c is not None:
            c.run = _pf_wrap("moe_cold_stream", c.run)

    def _pf_install_hot(m):
        c = getattr(m, "Mxfp4NonGatedMoEMethod", None)
        if c is not None:
            c.apply = _pf_wrap("moe_hot_gpu", c.apply)

    def _pf_install_gdp_fn(m):
        if hasattr(m, "gdp_prefill_torch"):
            m.gdp_prefill_torch = _pf_wrap("gdp_kernel", m.gdp_prefill_torch)

    after_import("sglang.srt.models.nemotron_shortcut", _pf_install_model)
    after_import("sglang.srt.layers.moe.kt_stream_prefill_mxfp4_ng", _pf_install_stream)
    after_import("sglang.srt.layers.quantization.modelopt_quant", _pf_install_hot)
    after_import("sglang.srt.layers.attention.linear.gdp_backend", _pf_install_gdp_fn)
