"""GPU-streamed prefill for non-gated (relu2) MXFP4 MoE layers (e.g. Mistral Large 5 / NemoChonk).

Streams non-resident experts from host memory to GPU in groups of G experts over a dedicated DMA
stream, double-buffered against branchless CUDA MXFP4->BF16 dequantization + PyTorch Tensor Core
torch._grouped_mm + fused in-place CUDA relu(c * tanh(x/c))^2.

By default (KT_GPU_STREAM_PIN_MODE=bounce), safetensors shards are memory-mapped read-only and copied
on demand through two small pinned bounce buffers (2 x G experts) plus a 4-slot single-expert
staging ring for dynamic hot-cache/KV-lend fills, cutting pinned host RAM by >99% and avoiding
a second full-model host copy. Set KT_GPU_STREAM_PIN_MODE=full to pin the entire host bank upfront.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import ctypes
import glob
import json
import mmap
import os
import re
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from yuzuri.tree.srt.layers.moe import _kt_stream_engine as engine
from sglang.srt.runtime_context import get_parallel
from sglang.srt.layers.moe import kt_stream_threshold

GROUP_SIZE = int(os.environ.get("KT_GPU_STREAM_GROUP", "16") or 16)
TIMING = os.environ.get("KT_GPU_STREAM_TIMING") == "1"
PIN_MODE = (os.environ.get("KT_GPU_STREAM_PIN_MODE", "bounce") or "bounce").strip().lower()


def _default_copy_workers() -> int:
    env = os.environ.get("KT_MXFP4_NG_COPY_WORKERS", "").strip()
    if env:
        return max(1, int(env))
    try:
        n_cpus = len(os.sched_getaffinity(0))
    except Exception:
        n_cpus = os.cpu_count() or 8
    return min(16, max(1, n_cpus // 4))


COPY_WORKERS = _default_copy_workers()

_LIB = None
_BOUNCE_LIB = None
_BOUNCE_LIB_TRIED = False
_THP_KEEP = []


def _get_bounce_copy_lib():
    global _BOUNCE_LIB, _BOUNCE_LIB_TRIED
    if not _BOUNCE_LIB_TRIED:
        _BOUNCE_LIB_TRIED = True
        so_path = os.path.normpath(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "..", "..", "..", "..", "hooks", "libyuzuri_mxfp4_bounce.so",
            )
        )
        if not os.path.exists(so_path):
            try:
                import yuzuri.hooks as _yh
                so_path = os.path.join(os.path.dirname(os.path.abspath(_yh.__file__)), "libyuzuri_mxfp4_bounce.so")
            except Exception:
                so_path = ""
        if so_path and os.path.exists(so_path):
            lib = ctypes.CDLL(so_path)
            lib.mxfp4_ng_copy_group.argtypes = [
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_size_t, ctypes.c_size_t,
                ctypes.c_int64, ctypes.c_size_t, ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.mxfp4_ng_copy_group.restype = None
            if hasattr(lib, "yuzuri_alloc_thp"):
                lib.yuzuri_alloc_thp.argtypes = [ctypes.c_size_t]
                lib.yuzuri_alloc_thp.restype = ctypes.c_void_p
            if hasattr(lib, "yuzuri_free_thp"):
                lib.yuzuri_free_thp.argtypes = [ctypes.c_void_p]
                lib.yuzuri_free_thp.restype = None
            _BOUNCE_LIB = lib
    return _BOUNCE_LIB


def _alloc_bounce_u8(shape, pin: bool = True) -> torch.Tensor:
    if pin and torch.cuda.is_available():
        nbytes = 1
        for d in shape:
            nbytes *= int(d)
        lib = _get_bounce_copy_lib()
        if lib is not None and hasattr(lib, "yuzuri_alloc_thp") and nbytes >= 2 * 1024 * 1024:
            ptr = lib.yuzuri_alloc_thp(nbytes)
            if ptr:
                rc = torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0)
                if int(rc) == 0:
                    buf = (ctypes.c_uint8 * nbytes).from_address(ptr)
                    t = torch.frombuffer(buf, dtype=torch.uint8).view(*shape)
                    _THP_KEEP.append((ptr, buf))
                    return t
                if hasattr(lib, "yuzuri_free_thp"):
                    lib.yuzuri_free_thp(ptr)
    return torch.empty(shape, dtype=torch.uint8, pin_memory=pin)


def _get_dequant_lib():
    global _LIB
    if _LIB is None:
        so_path = os.path.normpath(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "..", "..", "..", "..", "hooks", "libyuzuri_sm120_decode.so",
            )
        )
        if not os.path.exists(so_path):
            import yuzuri.hooks as _yh
            so_path = os.path.join(os.path.dirname(os.path.abspath(_yh.__file__)), "libyuzuri_sm120_decode.so")
        lib = ctypes.CDLL(so_path)
        lib.launch_mxfp4_dequant_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_mxfp4_dequant_bf16.restype = ctypes.c_int
        lib.launch_relu2_softcap_inplace_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_relu2_softcap_inplace_bf16.restype = ctypes.c_int
        lib.launch_mxfp4_ng_gather_dma.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_mxfp4_ng_gather_dma.restype = ctypes.c_int
        if hasattr(lib, "launch_weighted_add_routes_bf16_to_fp32"):
            lib.launch_weighted_add_routes_bf16_to_fp32.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.launch_weighted_add_routes_bf16_to_fp32.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def dequant_mxfp4_bf16(w_u8: torch.Tensor, s_u8: torch.Tensor, out_bf16: torch.Tensor) -> None:
    lib = _get_dequant_lib()
    K = out_bf16.shape[-1]
    total_rows = out_bf16.numel() // K
    st = torch.cuda.current_stream(out_bf16.device).cuda_stream
    rc = lib.launch_mxfp4_dequant_bf16(
        w_u8.data_ptr(), s_u8.data_ptr(), out_bf16.data_ptr(), total_rows, K, st
    )
    if rc != 0:
        raise RuntimeError(f"launch_mxfp4_dequant_bf16 failed with cudaError={rc}")


def _scan_safetensors_index(
    weight_dir: str,
) -> Tuple[Dict[str, Tuple[str, int, int, List[int]]], List[int]]:
    index: Dict[str, Tuple[str, int, int, List[int]]] = {}
    sublayers = set()
    pat = re.compile(r"^layers\.(\d+)\.experts\.0\.w1\.weight$")
    for path in sorted(glob.glob(os.path.join(weight_dir, "*.safetensors"))):
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            base_off = 8 + hdr_len
            for k, meta in hdr.items():
                if ".experts." not in k or k.startswith("mtp"):
                    continue
                o0, o1 = meta["data_offsets"]
                index[k] = (path, base_off + o0, o1 - o0, meta["shape"])
                m = pat.match(k)
                if m:
                    sublayers.add(int(m.group(1)))
    return index, sorted(sublayers)


class _MmapPool:
    """Keeps one read-only mmap per safetensors shard so zero-copy numpy views stay valid."""

    def __init__(self):
        self._files: Dict[str, object] = {}
        self._mmaps: Dict[str, mmap.mmap] = {}
        atexit.register(self.close)

    def get(self, path: str) -> mmap.mmap:
        mm = self._mmaps.get(path)
        if mm is None:
            f = open(path, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._files[path] = f
            self._mmaps[path] = mm
        return mm

    def close(self) -> None:
        for mm in self._mmaps.values():
            try:
                mm.close()
            except Exception:
                pass
        for f in self._files.values():
            try:
                f.close()
            except Exception:
                pass
        self._mmaps.clear()
        self._files.clear()


class _HostLayerBank:
    """Full-pinned host bank (legacy KT_GPU_STREAM_PIN_MODE=full)."""

    __slots__ = ("w1", "w1s", "w2", "w2s", "is_pinned")

    def __init__(self, num_experts: int, N: int, H: int):
        self.is_pinned = True
        self.w1 = torch.empty((num_experts, N, H // 2), dtype=torch.uint8, pin_memory=True)
        self.w1s = torch.empty((num_experts, N, H // 32), dtype=torch.uint8, pin_memory=True)
        self.w2 = torch.empty((num_experts, H, N // 2), dtype=torch.uint8, pin_memory=True)
        self.w2s = torch.empty((num_experts, H, N // 32), dtype=torch.uint8, pin_memory=True)


class _MmapLayerBank:
    """Zero-copy mmap-backed view bank (default KT_GPU_STREAM_PIN_MODE=bounce)."""

    __slots__ = (
        "w1_views", "w1s_views", "w2_views", "w2s_views", "is_pinned",
        "w1_ptrs", "w1s_ptrs", "w2_ptrs", "w2_strides", "w2s_ptrs", "w2s_strides",
        "w1_bytes", "w1s_bytes", "H", "w2_row_bytes", "w2s_row_bytes",
    )

    def __init__(
        self,
        w1_views: List[np.ndarray],
        w1s_views: List[np.ndarray],
        w2_views: List[np.ndarray],
        w2s_views: List[np.ndarray],
    ):
        self.is_pinned = False
        self.w1_views = w1_views
        self.w1s_views = w1s_views
        self.w2_views = w2_views
        self.w2s_views = w2s_views
        self.w1_ptrs = np.array([v.ctypes.data for v in w1_views], dtype=np.uint64)
        self.w1s_ptrs = np.array([v.ctypes.data for v in w1s_views], dtype=np.uint64)
        self.w2_ptrs = np.array([v.ctypes.data for v in w2_views], dtype=np.uint64)
        self.w2_strides = np.array([v.strides[0] for v in w2_views], dtype=np.int64)
        self.w2s_ptrs = np.array([v.ctypes.data for v in w2s_views], dtype=np.uint64)
        self.w2s_strides = np.array([v.strides[0] for v in w2s_views], dtype=np.int64)
        if w1_views:
            self.w1_bytes = int(w1_views[0].nbytes)
            self.w1s_bytes = int(w1s_views[0].nbytes)
            self.H = int(w2_views[0].shape[0])
            self.w2_row_bytes = int(w2_views[0].shape[1])
            self.w2s_row_bytes = int(w2s_views[0].shape[1])
        else:
            self.w1_bytes = self.w1s_bytes = self.H = self.w2_row_bytes = self.w2s_row_bytes = 0

    def copy_expert_into(
        self,
        b_idx: int,
        dst_w1: np.ndarray,
        dst_w1s: np.ndarray,
        dst_w2: np.ndarray,
        dst_w2s: np.ndarray,
    ) -> None:
        np.copyto(dst_w1, self.w1_views[b_idx])
        np.copyto(dst_w1s, self.w1s_views[b_idx])
        np.copyto(dst_w2, self.w2_views[b_idx])
        np.copyto(dst_w2s, self.w2s_views[b_idx])

    def copy_group_into(
        self,
        indices: Sequence[int],
        bounce: "_BounceSlot",
        pool: Optional[concurrent.futures.ThreadPoolExecutor] = None,
    ) -> None:
        cnt = len(indices)
        if cnt == 0:
            return
        clib = _get_bounce_copy_lib()
        if clib is not None:
            idx_arr = np.asarray(indices, dtype=np.int32)
            clib.mxfp4_ng_copy_group(
                cnt,
                idx_arr.ctypes.data,
                self.w1_ptrs.ctypes.data,
                self.w1s_ptrs.ctypes.data,
                self.w2_ptrs.ctypes.data,
                self.w2_strides.ctypes.data,
                self.w2s_ptrs.ctypes.data,
                self.w2s_strides.ctypes.data,
                bounce.w1.data_ptr(),
                bounce.w1s.data_ptr(),
                bounce.w2.data_ptr(),
                bounce.w2s.data_ptr(),
                self.w1_bytes,
                self.w1s_bytes,
                self.H,
                self.w2_row_bytes,
                self.w2s_row_bytes,
                COPY_WORKERS,
            )
            return

        w1_dst = bounce.w1_np
        w1s_dst = bounce.w1s_np
        w2_dst = bounce.w2_np
        w2s_dst = bounce.w2s_np
        w1_src = self.w1_views
        w1s_src = self.w1s_views
        w2_src = self.w2_views
        w2s_src = self.w2s_views

        def _copy_range(r0: int, r1: int) -> None:
            for i in range(r0, r1):
                b_idx = indices[i]
                np.copyto(w1_dst[i], w1_src[b_idx])
                np.copyto(w1s_dst[i], w1s_src[b_idx])
                np.copyto(w2_dst[i], w2_src[b_idx])
                np.copyto(w2s_dst[i], w2s_src[b_idx])

        if pool is None or cnt < 4:
            _copy_range(0, cnt)
            return

        n_chunks = min(COPY_WORKERS, cnt)
        step = (cnt + n_chunks - 1) // n_chunks
        futs = []
        for r0 in range(0, cnt, step):
            r1 = min(cnt, r0 + step)
            futs.append(pool.submit(_copy_range, r0, r1))
        for fut in futs:
            fut.result()


class _HostStage:
    __slots__ = (
        "dma_done", "dma_in_flight",
        "w1", "w1_np", "w1s", "w1s_np",
        "w2", "w2_np", "w2s", "w2s_np",
    )

    def _init_dma(self):
        self.w1_np = self.w1.numpy()
        self.w1s_np = self.w1s.numpy()
        self.w2_np = self.w2.numpy()
        self.w2s_np = self.w2s.numpy()
        self.dma_done = torch.cuda.Event() if torch.cuda.is_available() else None
        self.dma_in_flight = False

    def wait_ready(self) -> None:
        if self.dma_in_flight and self.dma_done is not None:
            self.dma_done.synchronize()
            self.dma_in_flight = False


class _BounceSlot(_HostStage):
    """Small pinned host staging slot for G experts, double-buffered with GPU _Slot."""

    __slots__ = ()

    def __init__(self, G: int, N: int, H: int, pin: bool = True):
        self.w1 = _alloc_bounce_u8((G, N, H // 2), pin=pin)
        self.w1s = _alloc_bounce_u8((G, N, H // 32), pin=pin)
        self.w2 = _alloc_bounce_u8((G, H, N // 2), pin=pin)
        self.w2s = _alloc_bounce_u8((G, H, N // 32), pin=pin)
        self._init_dma()


class _SingleExpertStage(_HostStage):
    """Pinned 1-expert staging slot for dynamic hot-cache / KV-lend fills."""

    __slots__ = ()

    def __init__(self, N: int, H: int, pin: bool = True):
        self.w1 = torch.empty((N, H // 2), dtype=torch.uint8, pin_memory=pin)
        self.w1s = torch.empty((N, H // 32), dtype=torch.uint8, pin_memory=pin)
        self.w2 = torch.empty((H, N // 2), dtype=torch.uint8, pin_memory=pin)
        self.w2s = torch.empty((H, N // 32), dtype=torch.uint8, pin_memory=pin)
        self._init_dma()


class _Slot:
    def __init__(self, G: int, N: int, H: int, device: torch.device):
        self.w1 = torch.empty((G, N, H // 2), dtype=torch.uint8, device=device)
        self.w1s = torch.empty((G, N, H // 32), dtype=torch.uint8, device=device)
        self.w2 = torch.empty((G, H, N // 2), dtype=torch.uint8, device=device)
        self.w2s = torch.empty((G, H, N // 32), dtype=torch.uint8, device=device)
        self.w1_bf16 = torch.empty((G, N, H), dtype=torch.bfloat16, device=device)
        self.w2_bf16 = torch.empty((G, H, N), dtype=torch.bfloat16, device=device)
        self.dma_done = torch.cuda.Event()
        self.compute_done = torch.cuda.Event()
        self.compute_used = False


class MXFP4NonGatedStreamPrefill:
    accumulates_into = False
    supports_compact_hybrid = False

    def __init__(self, method, layer):
        t0 = time.perf_counter()
        from sglang.srt.layers.moe.kt_ep_methods import KT_LAYERS
        from sglang.srt.layers.moe import kt_hot_cache
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

        par = get_parallel()
        self.rank = par.tp_rank
        self.world = par.tp_size
        self.device = layer.w13_weight.device
        self.num_gpu_experts = int(method.num_gpu_experts)
        self.global_num_experts = int(method.global_num_experts)
        self.dynamic_hot = bool(kt_hot_cache.ENABLED) or (os.environ.get("KT_KV_HOT_LEND", "0") == "1")
        self.full_banks = self.dynamic_hot
        self.bank_size = self.global_num_experts if self.full_banks else (self.global_num_experts - self.num_gpu_experts)
        self.G = min(GROUP_SIZE, max(1, self.bank_size))
        self.pin_mode = (os.environ.get("KT_GPU_STREAM_PIN_MODE", PIN_MODE) or "bounce").strip().lower()
        if self.pin_mode not in ("bounce", "full"):
            raise ValueError(f"Unsupported KT_GPU_STREAM_PIN_MODE={self.pin_mode!r} (expected bounce or full)")

        self.N = int(layer.w13_weight.shape[1])          # 2048
        self.H = int(layer.w13_weight.shape[2]) * 2      # 768
        self.w1_bytes = self.N * (self.H // 2)
        self.w1s_bytes = self.N * (self.H // 32)
        self.w2_bytes = self.H * (self.N // 2)
        self.w2s_bytes = self.H * (self.N // 32)
        self.expert_bytes = self.w1_bytes + self.w1s_bytes + self.w2_bytes + self.w2s_bytes

        weight_dir = method.kt_config.weight_path
        st_index, sublayers = _scan_safetensors_index(weight_dir)
        sorted_kt_layers = sorted(KT_LAYERS.keys())
        if len(sorted_kt_layers) != len(sublayers):
            params_path = os.path.join(weight_dir, "params.json")
            if os.path.exists(params_path):
                with open(params_path) as pf:
                    hp = json.load(pf).get("hybrid_layer_pattern", "")
                from sglang.srt.configs.nemotron_shortcut import MOE_LAYER_TYPES
                try:
                    from sglang.srt.configs.mistral_large_5 import (
                        parse_hybrid_layer_pattern as _parse_hybrid_pattern,
                    )
                except ImportError:
                    from sglang.srt.configs.nemotron_shortcut import (
                        parse_hybrid_layer_pattern_to_shortcut as _parse_hybrid_pattern,
                    )
                ltypes, _ = _parse_hybrid_pattern(hp)
                sorted_kt_layers = [i for i, lt in enumerate(ltypes) if lt in MOE_LAYER_TYPES]
        if len(sublayers) != len(sorted_kt_layers):
            raise RuntimeError(
                f"MXFP4 NG stream prefill: safetensors MoE layers ({len(sublayers)}) != KT_LAYERS ({len(sorted_kt_layers)})"
            )
        layer_to_sub = {lid: sublayers[i] for i, lid in enumerate(sorted_kt_layers)}

        meta = get_global_expert_location_metadata()
        self.p2l_gpu: Dict[int, torch.Tensor] = {}
        if meta is not None and getattr(meta, "physical_to_logical_map_cpu", None) is not None:
            for lid_k in sorted_kt_layers:
                self.p2l_gpu[lid_k] = meta.physical_to_logical_map_cpu[lid_k].to(device=self.device, dtype=torch.int64)
        self.host_banks: Dict[int, object] = {}
        self._mmap_pool: Optional[_MmapPool] = None
        self._shm_mmaps: List[mmap.mmap] = []
        self.bounce_slots: Optional[List[_BounceSlot]] = None
        self._single_ring: Optional[List[_SingleExpertStage]] = None
        self._single_cursor: int = 0
        self._copy_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._prefetch_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None

        w1_row_start = self.rank * self.N
        w2_col_byte_start = self.rank * (self.N // 2)
        w2_col_byte_len = self.N // 2
        w2s_col_start = self.rank * (self.N // 32)
        w2s_col_len = self.N // 32

        shm_source = False
        if self.pin_mode == "bounce":
            mapped_shm = self._try_exchange_expert_shm(sorted_kt_layers, KT_LAYERS)
            if mapped_shm:
                atexit.register(self._close_shm_mmaps)
                need_st_scales = False
                for lid in sorted_kt_layers:
                    arenas = mapped_shm[lid]
                    self._shm_mmaps.extend(a[0] for a in arenas)
                    st_w1s, st_w2s = arenas[2][2], arenas[3][2]
                    if not (
                        self.w1s_bytes <= st_w1s < 4 * self.w1s_bytes
                        and self.w2s_bytes <= st_w2s < 4 * self.w2s_bytes
                    ):
                        need_st_scales = True
                if need_st_scales:
                    self._mmap_pool = _MmapPool()

                for lid in sorted_kt_layers:
                    (mm_w1, _, st_w1), (mm_w2, _, st_w2), (mm_w1s, _, st_w1s), (mm_w2s, _, st_w2s) = mapped_shm[lid]
                    e8m0_scales = (
                        self.w1s_bytes <= st_w1s < 4 * self.w1s_bytes
                        and self.w2s_bytes <= st_w2s < 4 * self.w2s_bytes
                    )
                    p2l = (
                        meta.physical_to_logical_map_cpu[lid].tolist()
                        if (meta is not None and getattr(meta, "physical_to_logical_map_cpu", None) is not None)
                        else None
                    )
                    if self.dynamic_hot:
                        log_ids = list(range(self.global_num_experts))
                        if p2l is not None:
                            l2p = [0] * self.global_num_experts
                            for phys_i, log_i in enumerate(p2l):
                                l2p[int(log_i)] = phys_i
                            phys_ids = [l2p[log_e] for log_e in log_ids]
                        else:
                            phys_ids = log_ids
                    else:
                        phys_ids = [self.num_gpu_experts + c_idx for c_idx in range(self.bank_size)]
                        log_ids = (
                            [int(p2l[p_i]) for p_i in phys_ids]
                            if p2l is not None
                            else list(phys_ids)
                        )

                    sub = layer_to_sub[lid]
                    w1_views: List[np.ndarray] = []
                    w1s_views: List[np.ndarray] = []
                    w2_views: List[np.ndarray] = []
                    w2s_views: List[np.ndarray] = []
                    for phys_e, log_e in zip(phys_ids, log_ids):
                        w1_views.append(
                            np.frombuffer(
                                mm_w1, dtype=np.uint8, count=self.w1_bytes, offset=phys_e * st_w1,
                            ).reshape(self.N, self.H // 2)
                        )
                        w2_views.append(
                            np.frombuffer(
                                mm_w2, dtype=np.uint8, count=self.w2_bytes, offset=phys_e * st_w2,
                            ).reshape(self.H, w2_col_byte_len)
                        )
                        if e8m0_scales:
                            w1s_views.append(
                                np.frombuffer(
                                    mm_w1s, dtype=np.uint8, count=self.w1s_bytes, offset=phys_e * st_w1s,
                                ).reshape(self.N, self.H // 32)
                            )
                            w2s_views.append(
                                np.frombuffer(
                                    mm_w2s, dtype=np.uint8, count=self.w2s_bytes, offset=phys_e * st_w2s,
                                ).reshape(self.H, w2s_col_len)
                            )
                        else:
                            base_k = f"layers.{sub}.experts.{log_e}"
                            fp, off, _, _ = st_index[f"{base_k}.w1.weight_scale"]
                            mm = self._mmap_pool.get(fp)
                            w1s_views.append(
                                np.frombuffer(
                                    mm, dtype=np.uint8, count=self.w1s_bytes,
                                    offset=off + w1_row_start * (self.H // 32),
                                ).reshape(self.N, self.H // 32)
                            )
                            fp, off, _, shape = st_index[f"{base_k}.w2.weight_scale"]
                            mm = self._mmap_pool.get(fp)
                            w2s_views.append(
                                np.ndarray(
                                    shape=(self.H, w2s_col_len),
                                    dtype=np.uint8,
                                    buffer=mm,
                                    offset=off + w2s_col_start,
                                    strides=(shape[1], 1),
                                )
                            )
                    self.host_banks[lid] = _MmapLayerBank(w1_views, w1s_views, w2_views, w2s_views)
                shm_source = True
            else:
                self._mmap_pool = _MmapPool()
                for lid in sorted_kt_layers:
                    sub = layer_to_sub[lid]
                    if self.dynamic_hot:
                        log_ids = list(range(self.global_num_experts))
                    else:
                        p2l = meta.physical_to_logical_map_cpu[lid].tolist() if meta is not None else list(range(self.global_num_experts))
                        log_ids = [int(p2l[self.num_gpu_experts + c_idx]) for c_idx in range(self.bank_size)]

                    w1_views = []
                    w1s_views = []
                    w2_views = []
                    w2s_views = []
                    for log_e in log_ids:
                        base_k = f"layers.{sub}.experts.{log_e}"
                        fp, off, _, _ = st_index[f"{base_k}.w1.weight"]
                        mm = self._mmap_pool.get(fp)
                        w1_views.append(
                            np.frombuffer(
                                mm, dtype=np.uint8, count=self.w1_bytes,
                                offset=off + w1_row_start * (self.H // 2),
                            ).reshape(self.N, self.H // 2)
                        )
                        fp, off, _, _ = st_index[f"{base_k}.w1.weight_scale"]
                        mm = self._mmap_pool.get(fp)
                        w1s_views.append(
                            np.frombuffer(
                                mm, dtype=np.uint8, count=self.w1s_bytes,
                                offset=off + w1_row_start * (self.H // 32),
                            ).reshape(self.N, self.H // 32)
                        )
                        fp, off, _, shape = st_index[f"{base_k}.w2.weight"]
                        mm = self._mmap_pool.get(fp)
                        w2_views.append(
                            np.ndarray(
                                shape=(self.H, w2_col_byte_len),
                                dtype=np.uint8,
                                buffer=mm,
                                offset=off + w2_col_byte_start,
                                strides=(shape[1], 1),
                            )
                        )
                        fp, off, _, shape = st_index[f"{base_k}.w2.weight_scale"]
                        mm = self._mmap_pool.get(fp)
                        w2s_views.append(
                            np.ndarray(
                                shape=(self.H, w2s_col_len),
                                dtype=np.uint8,
                                buffer=mm,
                                offset=off + w2s_col_start,
                                strides=(shape[1], 1),
                            )
                        )
                    self.host_banks[lid] = _MmapLayerBank(w1_views, w1s_views, w2_views, w2s_views)

            self.bounce_slots = [_BounceSlot(self.G, self.N, self.H, pin=True) for _ in range(4)]
            self._single_ring = [_SingleExpertStage(self.N, self.H, pin=True) for _ in range(4)]
            self._copy_pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, COPY_WORKERS))
            self._prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            pinned_mib = (4 * self.G + 4) * self.expert_bytes / (1 << 20)
        else:
            def _load_layer(lid: int):
                sub = layer_to_sub[lid]
                if self.dynamic_hot:
                    log_ids = list(range(self.global_num_experts))
                else:
                    p2l = meta.physical_to_logical_map_cpu[lid].tolist() if meta is not None else list(range(self.global_num_experts))
                    log_ids = [int(p2l[self.num_gpu_experts + c_idx]) for c_idx in range(self.bank_size)]

                bank = _HostLayerBank(self.bank_size, self.N, self.H)
                w1_np = bank.w1.numpy()
                w1s_np = bank.w1s.numpy()
                w2_np = bank.w2.numpy()
                w2s_np = bank.w2s.numpy()

                by_file: Dict[str, List[Tuple[int, int, int, int, int, int]]] = {}
                for b_idx, log_e in enumerate(log_ids):
                    base_k = f"layers.{sub}.experts.{log_e}"
                    fp, off, _, _ = st_index[f"{base_k}.w1.weight"]
                    by_file.setdefault(fp, []).append(
                        (0, b_idx, off + w1_row_start * (self.H // 2), self.w1_bytes, 1, 0)
                    )
                    fp, off, _, _ = st_index[f"{base_k}.w1.weight_scale"]
                    by_file.setdefault(fp, []).append(
                        (1, b_idx, off + w1_row_start * (self.H // 32), self.w1s_bytes, 1, 0)
                    )
                    fp, off, _, shape = st_index[f"{base_k}.w2.weight"]
                    by_file.setdefault(fp, []).append(
                        (2, b_idx, off + w2_col_byte_start, w2_col_byte_len, self.H, shape[1])
                    )
                    fp, off, _, shape = st_index[f"{base_k}.w2.weight_scale"]
                    by_file.setdefault(fp, []).append(
                        (3, b_idx, off + w2s_col_start, w2s_col_len, self.H, shape[1])
                    )

                for fp, items in by_file.items():
                    items.sort(key=lambda x: x[2])
                    with open(fp, "rb") as f:
                        for kind, b_idx, file_off, chunk_len, n_rows, row_stride in items:
                            f.seek(file_off)
                            if kind == 0:
                                w1_np[b_idx].reshape(-1)[:] = np.frombuffer(f.read(chunk_len), dtype=np.uint8)
                            elif kind == 1:
                                w1s_np[b_idx].reshape(-1)[:] = np.frombuffer(f.read(chunk_len), dtype=np.uint8)
                            elif kind == 2:
                                span = (n_rows - 1) * row_stride + chunk_len
                                arr = np.frombuffer(f.read(span), dtype=np.uint8)
                                w2_np[b_idx][:] = np.lib.stride_tricks.as_strided(
                                    arr, shape=(n_rows, chunk_len), strides=(row_stride, 1)
                                )
                            else:
                                span = (n_rows - 1) * row_stride + chunk_len
                                arr = np.frombuffer(f.read(span), dtype=np.uint8)
                                w2s_np[b_idx][:] = np.lib.stride_tricks.as_strided(
                                    arr, shape=(n_rows, chunk_len), strides=(row_stride, 1)
                                )
                return lid, bank

            n_workers = min(8, len(sorted_kt_layers))
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
                for lid, bank in ex.map(_load_layer, sorted_kt_layers):
                    self.host_banks[lid] = bank
            pinned_mib = len(self.host_banks) * self.bank_size * self.expert_bytes / (1 << 20)

        self.dma_stream = torch.cuda.Stream(device=self.device)
        self.slots = None
        dt = time.perf_counter() - t0
        mode = "all-logical (KT_HOT_DYNAMIC)" if self.dynamic_hot else "cold-only"
        pin_tag = "bounce+shm" if shm_source else self.pin_mode
        print(
            f"[kt-stream-mxfp4-ng] rank {self.rank}: ready {len(self.host_banks)} layers x "
            f"{self.bank_size} experts [{mode}, pin={pin_tag}] ({pinned_mib:.1f} MiB pinned) in {dt:.2f}s (G={self.G})",
            flush=True,
        )

    def _close_shm_mmaps(self) -> None:
        for mm in self._shm_mmaps:
            try:
                mm.close()
            except Exception:
                pass
        self._shm_mmaps.clear()

    def _try_exchange_expert_shm(self, sorted_kt_layers: Sequence[int], kt_layers_map):
        """Map kt-kernel's 4 non-gated MXFP4 memfd arenas (w1, w2, w1s, w2s) across TP ranks when available,
        avoiding a second full-checkpoint safetensors page-cache copy in host RAM."""
        if os.environ.get("KT_EXPERT_SHM", "0")[:1] != "1":
            return {}
        if self.num_gpu_experts > 0 and self.dynamic_hot:
            return {}
        from yuzuri.tree.srt.layers.moe import _kt_stream_arenas as _arena_io

        per_rank = None
        if self.rank == 0:
            per_rank = {r: {} for r in range(self.world)}
            usable = True
            collected: Dict[int, List[List[Tuple[int, int, int]]]] = {}
            for lid in sorted_kt_layers:
                m = kt_layers_map.get(lid)
                moe = getattr(getattr(m, "wrapper", None), "moe", None)
                if moe is None or not hasattr(moe, "expert_arena_infos"):
                    usable = False
                    break
                parts = moe.expert_arena_infos()
                if not parts or len(parts) != self.world or len(parts[0]) != 4:
                    usable = False
                    break
                for p in parts:
                    if (
                        p[0][2] < self.w1_bytes
                        or p[1][2] < self.w2_bytes
                        or p[0][1] < self.global_num_experts * p[0][2]
                        or p[1][1] < self.global_num_experts * p[1][2]
                    ):
                        usable = False
                        break
                if not usable:
                    break
                collected[lid] = parts
            if usable:
                for r in range(self.world):
                    for lid in sorted_kt_layers:
                        per_rank[r][lid] = [collected[lid][r]]
        with _arena_io.exchange(self.rank, 4, per_rank) as (infos, _, _):
            if len(infos) != len(sorted_kt_layers):
                return {}
            mapped: Dict[int, Tuple[Tuple[mmap.mmap, int, int], ...]] = {}
            opened: List[mmap.mmap] = []
            try:
                for lid in sorted_kt_layers:
                    part = infos[lid][0]
                    arenas = []
                    for fd, sz, st in part:
                        mm = mmap.mmap(fd, sz, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
                        opened.append(mm)
                        arenas.append((mm, sz, st))
                    mapped[lid] = tuple(arenas)
            except Exception:
                for mm in opened:
                    try:
                        mm.close()
                    except Exception:
                        pass
                raise
            return mapped

    def copy_expert_to_gpu(
        self,
        lid: int,
        b_idx: int,
        dst_w1: torch.Tensor,
        dst_w1s: torch.Tensor,
        dst_w2: torch.Tensor,
        dst_w2s: torch.Tensor,
        mirrors: Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]] = None,
        mirror_slot: int = 0,
    ) -> int:
        """Copy one logical expert to GPU dst tensors (and optional CPU mirrors). Returns bytes copied."""
        bank = self.host_banks[lid]
        if getattr(bank, "is_pinned", False):
            w1, w1s, w2, w2s = bank.w1[b_idx], bank.w1s[b_idx], bank.w2[b_idx], bank.w2s[b_idx]
            dst_w1.view(torch.uint8).copy_(w1, non_blocking=True)
            dst_w1s.view(torch.uint8).copy_(w1s, non_blocking=True)
            dst_w2.view(torch.uint8).copy_(w2, non_blocking=True)
            dst_w2s.view(torch.uint8).copy_(w2s, non_blocking=True)
            if mirrors is not None:
                for m, src in zip(mirrors, (w1, w1s, w2, w2s)):
                    if m is not None:
                        m[mirror_slot].copy_(src)
            return w1.numel() + w1s.numel() + w2.numel() + w2s.numel()

        st = self._single_ring[self._single_cursor]
        self._single_cursor = (self._single_cursor + 1) % len(self._single_ring)
        st.wait_ready()
        bank.copy_expert_into(b_idx, st.w1_np, st.w1s_np, st.w2_np, st.w2s_np)
        dst_w1.view(torch.uint8).copy_(st.w1, non_blocking=True)
        dst_w1s.view(torch.uint8).copy_(st.w1s, non_blocking=True)
        dst_w2.view(torch.uint8).copy_(st.w2, non_blocking=True)
        dst_w2s.view(torch.uint8).copy_(st.w2s, non_blocking=True)
        if st.dma_done is not None and dst_w1.is_cuda:
            st.dma_done.record(torch.cuda.current_stream(dst_w1.device))
            st.dma_in_flight = True
        if mirrors is not None:
            for m, src in zip(mirrors, (st.w1, st.w1s, st.w2, st.w2s)):
                if m is not None:
                    m[mirror_slot].copy_(src)
        return self.expert_bytes

    def _enqueue_dma(self, slot: _Slot, bank: _HostLayerBank | _BounceSlot, start: int, cnt: int):
        end = start + cnt
        with torch.cuda.stream(self.dma_stream):
            if slot.compute_used:
                self.dma_stream.wait_event(slot.compute_done)
            slot.w1[:cnt].copy_(bank.w1[start:end], non_blocking=True)
            slot.w1s[:cnt].copy_(bank.w1s[start:end], non_blocking=True)
            slot.w2[:cnt].copy_(bank.w2[start:end], non_blocking=True)
            slot.w2s[:cnt].copy_(bank.w2s[start:end], non_blocking=True)
            slot.dma_done.record(self.dma_stream)

    def _submit_fill(self, bank, cold, count, group, index):
        start = group * self.G
        end = min(start + self.G, count)
        indices = cold[start:end] if cold is not None else list(range(start, end))
        bounce = self.bounce_slots[index % len(self.bounce_slots)]

        def fill():
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)
            bounce.wait_ready()
            bank.copy_group_into(indices, bounce, self._copy_pool)
            return bounce, len(indices)

        return self._prefetch_pool.submit(fill)

    def run(
        self,
        method,
        layer,
        dispatch_output,
        physical_ids: torch.Tensor,
        gpu_experts=None,
    ) -> torch.Tensor:
        from sglang.srt.layers.moe import kt_hot_cache

        t0 = time.perf_counter() if TIMING else 0.0
        x = dispatch_output.hidden_states
        topk_weights = dispatch_output.topk_output.topk_weights
        T, H = x.shape
        top_k = physical_ids.shape[1]
        lid = method.kt_config.layer_idx
        bank = self.host_banks[lid]

        clamp_val = getattr(layer, "gemm1_clamp_limit", None)
        if clamp_val is None:
            clamp_val = getattr(
                getattr(layer, "moe_runner_config", None), "gemm1_clamp_limit", None
            )
        routed_scale = getattr(
            getattr(layer, "moe_runner_config", None), "routed_scaling_factor", 1.0
        )
        apply_scale = not getattr(layer, "should_fuse_routed_scaling_factor_in_topk", True)
        scale_mul = float(routed_scale) if (apply_scale and routed_scale is not None) else 1.0

        flat_ids = physical_ids.reshape(-1)
        flat_w = topk_weights.reshape(-1)
        dyn_cold_list = None
        if self.dynamic_hot and kt_hot_cache._cache is not None and kt_hot_cache._cache.ready:
            slot_tab = kt_hot_cache._cache.log2slot[lid]
            cold_mask = slot_tab[flat_ids.to(torch.int64)] < 0
            cold_pos = cold_mask.nonzero(as_tuple=False).squeeze(-1)
            if cold_pos.numel() == 0:
                return torch.zeros_like(x)
            slot_cpu = kt_hot_cache._cache.log2slot_cpu[lid]
            dyn_cold_list = (slot_cpu < 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            n_eff = len(dyn_cold_list)
            if n_eff == 0:
                return torch.zeros_like(x)
            log2compact = torch.full((self.global_num_experts,), -1, dtype=torch.int64, device=x.device)
            log2compact[torch.tensor(dyn_cold_list, dtype=torch.int64, device=x.device)] = torch.arange(
                n_eff, dtype=torch.int64, device=x.device
            )
            cold_eids = log2compact[flat_ids[cold_pos].to(torch.int64)]
        else:
            n_eff = self.bank_size
            cold_mask = flat_ids >= self.num_gpu_experts
            cold_pos = cold_mask.nonzero(as_tuple=False).squeeze(-1)
            if cold_pos.numel() == 0:
                return torch.zeros_like(x)
            cold_phys = flat_ids[cold_pos].to(torch.int64)
            if self.full_banks:
                p2l = self.p2l_gpu.get(lid)
                cold_eids = p2l[cold_phys] if p2l is not None else cold_phys
            else:
                cold_eids = cold_phys - self.num_gpu_experts

        # Overlap group-0 CPU bounce copy with GPU argsort/bincount/sorted_x setup
        use_bounce = not getattr(bank, "is_pinned", False)
        early = self._submit_fill(bank, dyn_cold_list, n_eff, 0, 0) if use_bounce and n_eff else None

        order = torch.argsort(cold_eids)
        sorted_eids = cold_eids[order]
        sorted_pos = cold_pos[order]
        sorted_tok = torch.div(sorted_pos, top_k, rounding_mode="floor")
        sorted_w = flat_w[sorted_pos].float()
        if scale_mul != 1.0:
            sorted_w = sorted_w * scale_mul
        sorted_x = x[sorted_tok].contiguous()

        counts = torch.bincount(sorted_eids, minlength=n_eff)
        cum = torch.cumsum(counts, dim=0, dtype=torch.int32)

        G = self.G
        n_groups = (n_eff + G - 1) // G
        cum_host = cum.tolist()
        bounds = [0] + cum_host
        group_ends = [cum_host[min((g + 1) * G, n_eff) - 1] for g in range(n_groups)]

        active_groups = []
        for g in range(n_groups):
            ts = 0 if g == 0 else group_ends[g - 1]
            te = group_ends[g]
            if te > ts:
                active_groups.append((g, ts, te))
        if not active_groups:
            return torch.zeros_like(x)

        out_fp32 = torch.zeros((T, H), dtype=torch.float32, device=x.device)
        cur_stream = torch.cuda.current_stream(self.device)

        slots = [
            _Slot(G, self.N, self.H, self.device),
            _Slot(G, self.N, self.H, self.device),
        ]

        from sglang.srt.layers.moe.kt_stream_prefill import add_routes

        t_setup = (time.perf_counter() - t0) * 1000.0 if TIMING else 0.0
        n_active = len(active_groups)

        def _submit_cpu_fill(i):
            return self._submit_fill(bank, dyn_cold_list, n_eff, active_groups[i][0], i)

        def _enq_dma_ready(i, bounce, count):
            self._enqueue_dma(slots[i], bounce, 0, count)
            if bounce.dma_done is not None:
                bounce.dma_done.record(self.dma_stream)
                bounce.dma_in_flight = True

        def _enq_group_full(slot_idx: int, g_idx: int):
            slot_obj = slots[slot_idx]
            s0 = g_idx * G
            c0 = min(G, n_eff - s0)
            if dyn_cold_list is None:
                self._enqueue_dma(slot_obj, bank, s0, c0)
            else:
                eids_arr = (ctypes.c_int32 * c0)(*dyn_cold_list[s0 : s0 + c0])
                with torch.cuda.stream(self.dma_stream):
                    if slot_obj.compute_used:
                        self.dma_stream.wait_event(slot_obj.compute_done)
                    rc_dma = _get_dequant_lib().launch_mxfp4_ng_gather_dma(
                        slot_obj.w1.data_ptr(), bank.w1.data_ptr(), self.w1_bytes,
                        slot_obj.w1s.data_ptr(), bank.w1s.data_ptr(), self.w1s_bytes,
                        slot_obj.w2.data_ptr(), bank.w2.data_ptr(), self.w2_bytes,
                        slot_obj.w2s.data_ptr(), bank.w2s.data_ptr(), self.w2s_bytes,
                        ctypes.addressof(eids_arr), c0, self.dma_stream.cuda_stream,
                    )
                    if rc_dma != 0:
                        raise RuntimeError(f"launch_mxfp4_ng_gather_dma failed with rc={rc_dma}")
                    slot_obj.dma_done.record(self.dma_stream)

        t_cpu_wait = 0.0
        pref_futs = {}
        if use_bounce:
            # Prime 3-stage pipeline: reuse early group-0 fill if active_groups[0] is group 0
            if early is not None and active_groups[0][0] == 0:
                f0 = early
            else:
                if early is not None:
                    early.result()
                f0 = _submit_cpu_fill(0)
            for i in range(1, min(n_active, 3)):
                pref_futs[i] = _submit_cpu_fill(i)
            tw0 = time.perf_counter() if TIMING else 0.0
            b0, c0 = f0.result()
            if TIMING:
                t_cpu_wait += (time.perf_counter() - tw0) * 1000.0
            _enq_dma_ready(0, b0, c0)
        else:
            _enq_group_full(0, active_groups[0][0])

        for idx_a, (g, tok_start, tok_end) in enumerate(active_groups):
            start = g * G
            cnt = min(G, n_eff - start)
            slot = slots[idx_a & 1]

            next_dma_enqueued = False
            if use_bounce:
                # Keep CPU prefetch 2 groups ahead (4-slot ring avoids wait_ready stalls)
                if idx_a + 3 < n_active:
                    pref_futs[idx_a + 3] = _submit_cpu_fill(idx_a + 3)
                # Pre-submit idx_a + 1 DMA BEFORE idx_a compute if its CPU fill is already ready
                if idx_a + 1 < n_active and pref_futs[idx_a + 1].done():
                    b_next, c_next = pref_futs.pop(idx_a + 1).result()
                    _enq_dma_ready((idx_a + 1) & 1, b_next, c_next)
                    next_dma_enqueued = True
            elif idx_a + 1 < n_active:
                _enq_group_full((idx_a + 1) & 1, active_groups[idx_a + 1][0])

            cur_stream.wait_event(slot.dma_done)

            w1_bf16 = slot.w1_bf16[:cnt]
            w2_bf16 = slot.w2_bf16[:cnt]
            dequant_mxfp4_bf16(slot.w1[:cnt], slot.w1s[:cnt], w1_bf16)
            dequant_mxfp4_bf16(slot.w2[:cnt], slot.w2s[:cnt], w2_bf16)

            grp_offs = cum[start : start + cnt] - tok_start
            gx = sorted_x[tok_start:tok_end]

            h = torch._grouped_mm(gx, w1_bf16.transpose(1, 2), offs=grp_offs)
            rc_act = _get_dequant_lib().launch_relu2_softcap_inplace_bf16(
                h.data_ptr(), h.numel(), float(clamp_val) if clamp_val is not None else 0.0, cur_stream.cuda_stream
            )
            if rc_act != 0:
                raise RuntimeError(f"launch_relu2_softcap_inplace_bf16 failed with rc={rc_act}")

            y_bf16 = torch._grouped_mm(h, w2_bf16.transpose(1, 2), offs=grp_offs)
            _dlib = _get_dequant_lib()
            if hasattr(_dlib, "launch_weighted_add_routes_bf16_to_fp32"):
                t_slice = sorted_tok[tok_start:tok_end]
                w_slice = sorted_w[tok_start:tok_end]
                tok_sorted, orig_idx = torch.sort(t_slice, stable=True)
                rc_add = _dlib.launch_weighted_add_routes_bf16_to_fp32(
                    out_fp32.data_ptr(),
                    y_bf16.data_ptr(),
                    tok_sorted.data_ptr(),
                    orig_idx.data_ptr(),
                    w_slice.data_ptr(),
                    int(tok_end - tok_start),
                    H,
                    cur_stream.cuda_stream,
                )
                if rc_add != 0:
                    raise RuntimeError(f"launch_weighted_add_routes_bf16_to_fp32 failed with rc={rc_add}")
            else:
                y = y_bf16.float()
                y.mul_(sorted_w[tok_start:tok_end].unsqueeze(-1))
                add_routes(out_fp32, sorted_tok[tok_start:tok_end], y, bounds, start, cnt, tok_start, tok_end)

            engine.complete(slot, cur_stream)

            # Fallback if idx_a + 1 CPU fill was still running when compute launched
            if use_bounce and not next_dma_enqueued and idx_a + 1 < n_active:
                tw0 = time.perf_counter() if TIMING else 0.0
                b_next, c_next = pref_futs.pop(idx_a + 1).result()
                if TIMING:
                    t_cpu_wait += (time.perf_counter() - tw0) * 1000.0
                _enq_dma_ready((idx_a + 1) & 1, b_next, c_next)

        if TIMING:
            torch.cuda.synchronize(self.device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"[kt-stream-mxfp4-ng] rank {self.rank} layer {lid} T={T} n_eff={n_eff} G={G} cw={COPY_WORKERS}: "
                f"total={dt_ms:.2f}ms setup={t_setup:.2f}ms cpu_wait={t_cpu_wait:.2f}ms",
                flush=True,
            )

        return out_fp32.to(x.dtype)


_holder = engine.StreamHolder(
    MXFP4NonGatedStreamPrefill,
    lambda msg: print(f"[kt-stream-mxfp4-ng] {msg}", flush=True),
    threshold_mod=kt_stream_threshold,
)


def get_or_init(method, layer) -> MXFP4NonGatedStreamPrefill:
    if _holder.instance is None:
        _holder.instance = MXFP4NonGatedStreamPrefill(method, layer)
    return _holder.instance


def stream_prefill_for(method, layer, num_tokens: int) -> Optional[MXFP4NonGatedStreamPrefill]:
    return _holder.get(method, layer, num_tokens)
