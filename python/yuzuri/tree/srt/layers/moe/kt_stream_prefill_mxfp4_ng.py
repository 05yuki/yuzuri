"""GPU-streamed prefill for non-gated (relu2) MXFP4 MoE layers (e.g. Mistral Large 5 / NemoChonk).

Streams non-resident experts from NUMA-local pinned host memory to GPU in groups of G experts
over a dedicated DMA stream, double-buffered against branchless CUDA MXFP4->BF16 dequantization
+ PyTorch Tensor Core torch._grouped_mm + fused in-place CUDA relu(c * tanh(x/c))^2.

When KT_HOT_DYNAMIC=1, stores all E logical experts in pinned host memory so kt_hot_cache can
swap promoted experts directly from the same pinned bank with zero static placement file.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import glob
import json
import os
import re
import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from sglang.srt.runtime_context import get_parallel
from sglang.srt.layers.moe import kt_stream_threshold

GROUP_SIZE = int(os.environ.get("KT_GPU_STREAM_GROUP", "16") or 16)
TIMING = os.environ.get("KT_GPU_STREAM_TIMING") == "1"

_LIB = None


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


class _HostLayerBank:
    __slots__ = ("w1", "w1s", "w2", "w2s")

    def __init__(self, num_experts: int, N: int, H: int):
        self.w1 = torch.empty((num_experts, N, H // 2), dtype=torch.uint8, pin_memory=True)
        self.w1s = torch.empty((num_experts, N, H // 32), dtype=torch.uint8, pin_memory=True)
        self.w2 = torch.empty((num_experts, H, N // 2), dtype=torch.uint8, pin_memory=True)
        self.w2s = torch.empty((num_experts, H, N // 32), dtype=torch.uint8, pin_memory=True)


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
                from sglang.srt.configs.nemotron_shortcut import (
                    MOE_LAYER_TYPES,
                    parse_hybrid_layer_pattern_to_shortcut,
                )
                ltypes, _ = parse_hybrid_layer_pattern_to_shortcut(hp)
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
        self.host_banks: Dict[int, _HostLayerBank] = {}

        w1_row_start = self.rank * self.N
        w2_col_byte_start = self.rank * (self.N // 2)
        w2_col_byte_len = self.N // 2
        w2s_col_start = self.rank * (self.N // 32)
        w2s_col_len = self.N // 32

        def _load_layer(lid: int):
            sub = layer_to_sub[lid]
            if self.dynamic_hot:
                # Indexed by logical expert id 0..E-1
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

        self.dma_stream = torch.cuda.Stream(device=self.device)
        self.slots = None
        dt = time.perf_counter() - t0
        gib = len(self.host_banks) * self.bank_size * self.expert_bytes / (1 << 30)
        mode = "all-logical (KT_HOT_DYNAMIC)" if self.dynamic_hot else "cold-only"
        print(
            f"[kt-stream-mxfp4-ng] rank {self.rank}: loaded {len(self.host_banks)} layers x "
            f"{self.bank_size} experts [{mode}] ({gib:.2f} GiB pinned) in {dt:.2f}s (G={self.G})",
            flush=True,
        )

    def _enqueue_dma(self, slot: _Slot, bank: _HostLayerBank, start: int, cnt: int):
        end = start + cnt
        with torch.cuda.stream(self.dma_stream):
            if slot.compute_used:
                self.dma_stream.wait_event(slot.compute_done)
            slot.w1[:cnt].copy_(bank.w1[start:end], non_blocking=True)
            slot.w1s[:cnt].copy_(bank.w1s[start:end], non_blocking=True)
            slot.w2[:cnt].copy_(bank.w2[start:end], non_blocking=True)
            slot.w2s[:cnt].copy_(bank.w2s[start:end], non_blocking=True)
            slot.dma_done.record(self.dma_stream)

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
            # Compact only the ~339 non-resident logical experts so we NEVER DMA resident hot experts!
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
                # host_banks holds all logical experts 0..E-1 (even when num_gpu_experts > 0)
                p2l = self.p2l_gpu.get(lid)
                cold_eids = p2l[cold_phys] if p2l is not None else cold_phys
            else:
                cold_eids = cold_phys - self.num_gpu_experts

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

        def _enq_group(slot_obj, g_idx):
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

        _enq_group(slots[0], active_groups[0][0])

        for idx_a, (g, tok_start, tok_end) in enumerate(active_groups):
            start = g * G
            cnt = min(G, n_eff - start)
            slot = slots[idx_a & 1]

            if idx_a + 1 < len(active_groups):
                _enq_group(slots[(idx_a + 1) & 1], active_groups[idx_a + 1][0])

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

            y = torch._grouped_mm(h, w2_bf16.transpose(1, 2), offs=grp_offs).float()
            y.mul_(sorted_w[tok_start:tok_end].unsqueeze(-1))
            from sglang.srt.layers.moe.kt_stream_prefill import add_routes
            add_routes(out_fp32, sorted_tok[tok_start:tok_end], y, bounds, start, cnt, tok_start, tok_end)

            slot.compute_done.record(cur_stream)
            slot.compute_used = True

        if TIMING:
            torch.cuda.synchronize(self.device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[kt-stream-mxfp4-ng] rank {self.rank} layer {lid} T={T}: {dt_ms:.2f} ms", flush=True)

        return out_fp32.to(x.dtype)


_instance: Optional[MXFP4NonGatedStreamPrefill] = None
_failed = False


def get_or_init(method, layer) -> MXFP4NonGatedStreamPrefill:
    global _instance
    if _instance is None:
        _instance = MXFP4NonGatedStreamPrefill(method, layer)
    return _instance


def stream_prefill_for(method, layer, num_tokens: int) -> Optional[MXFP4NonGatedStreamPrefill]:
    global _instance, _failed
    if _failed or kt_stream_threshold.START <= 0:
        return None
    if num_tokens < kt_stream_threshold.get():
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if _instance is None:
        try:
            _instance = MXFP4NonGatedStreamPrefill(method, layer)
        except Exception:
            _failed = True
            import traceback
            print("[kt-stream-mxfp4-ng] init failed:\n" + traceback.format_exc(), flush=True)
            raise
    return _instance
