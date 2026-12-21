"""Direct safetensors NVMe pread reader for Qwen4Exp PLE (N-gram) embedding tables.

When KT_PLE_NVME_DIRECT=1, Qwen4ExpPinnedHostEmbedding skips allocating a 28-95 GiB pinned
host buffer (or rewriting a 95 GiB duplicate .bin file via --ple-offload-backend file) and
instead reads requested rows directly from the checkpoint safetensors shards via os.pread(),
fronted by a bounded host LRU cache. Compatible with SGLang breakable CUDA graphs via
@eager_on_graph(True).
"""
from __future__ import annotations

import bisect
import json
import os
import re
import struct

import ctypes

class _PleShardDesc(ctypes.Structure):
    _fields_ = [
        ("s0", ctypes.c_int64),
        ("s1", ctypes.c_int64),
        ("fd", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("data_off", ctypes.c_int64),
    ]

class _PlePreadJob(ctypes.Structure):
    _fields_ = [
        ("shards", ctypes.POINTER(_PleShardDesc)),
        ("num_shards", ctypes.c_int32),
        ("row_bytes", ctypes.c_int32),
        ("vocab_start", ctypes.c_int64),
        ("vocab_end", ctypes.c_int64),
        ("ids_pin", ctypes.c_void_p),
        ("out_pin", ctypes.c_void_p),
        ("count", ctypes.c_int32),
    ]

_PLE_LIB = None
_CUDART_LIB = None

def _load_ple_c_helpers():
    global _PLE_LIB, _CUDART_LIB
    if _PLE_LIB is None:
        so = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libyuzuri_ple_pread.so")
        _PLE_LIB = ctypes.CDLL(so)
    if _CUDART_LIB is None:
        for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.13"):
            try:
                _CUDART_LIB = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if _CUDART_LIB is None:
            _CUDART_LIB = ctypes.CDLL(None)
        _CUDART_LIB.cudaLaunchHostFunc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _CUDART_LIB.cudaLaunchHostFunc.restype = ctypes.c_int
    cb_ptr = ctypes.cast(_PLE_LIB.yuzuri_ple_pread_host_cb, ctypes.c_void_p).value
    return _CUDART_LIB, cb_ptr
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from yuzuri._finder import after_import
from yuzuri.hooks._seam import wrap

REPLACES: Tuple[str, ...] = ()
_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.weight$")


class _PleNvmeDirectReader:
    """Reads rows directly from safetensors .ngram_embedding.shard_*.weight tensors via os.pread."""

    def __init__(self, model_dir: str, dtype: torch.dtype, embedding_dim: int, cache_mb: int = 512):
        self.model_dir = model_dir
        self.dtype = dtype
        self.embedding_dim = int(embedding_dim)
        self.elem_bytes = 1 if dtype == torch.float8_e4m3fn else 2
        self.row_bytes = self.embedding_dim * self.elem_bytes
        self._fds: Dict[str, int] = {}
        # Sorted list of (shard_start, shard_end, fd, data_offset, rows_in_shard)
        self._shards: List[Tuple[int, int, int, int, int]] = []
        self._starts: List[int] = []
        self._build_index(model_dir)
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ple-nvme")
        max_rows = max(4096, (cache_mb * 1024 * 1024) // max(1, self.row_bytes))
        self._cache_cap = max_rows
        self._cache: OrderedDict[int, bytes] = OrderedDict()

    def _open_fd(self, path: str) -> int:
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self._fds[path] = fd
        return fd

    def _build_index(self, model_dir: str) -> None:
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if not os.path.isfile(idx_path):
            raise FileNotFoundError(f"ple_nvme_direct: missing {idx_path}")
        wmap = json.load(open(idx_path, "r")).get("weight_map") or {}
        by_file: Dict[str, List[Tuple[int, str]]] = {}
        for k, fname in wmap.items():
            m = _SHARD_RE.search(k)
            if m:
                by_file.setdefault(fname, []).append((int(m.group(1)), k))
        if not by_file:
            raise FileNotFoundError(f"ple_nvme_direct: no .ngram_embedding.shard_*.weight in {idx_path}")

        raw_shards: List[Tuple[int, int, int, int]] = []  # (shard_idx, fd, data_offset, rows)
        for fname, items in by_file.items():
            fpath = os.path.join(model_dir, fname)
            fd = self._open_fd(fpath)
            hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hdr_len, 8))
            base_off = 8 + hdr_len
            for sidx, key in items:
                meta = hdr[key]
                shape = meta["shape"]
                off0, off1 = meta["data_offsets"]
                rows = int(shape[0])
                expected_bytes = rows * self.row_bytes
                if (off1 - off0) != expected_bytes:
                    raise ValueError(
                        f"ple_nvme_direct: {key} byte size {off1 - off0} != {expected_bytes}"
                    )
                raw_shards.append((sidx, fd, base_off + off0, rows))

        raw_shards.sort(key=lambda x: x[0])
        shard_size = raw_shards[0][3]
        for sidx, fd, data_off, rows in raw_shards:
            start = sidx * shard_size
            self._shards.append((start, start + rows, fd, data_off, rows))
            self._starts.append(start)

    def _pread_one(self, row_id: int) -> bytes:
        pos = bisect.bisect_right(self._starts, row_id) - 1
        if pos < 0:
            return b"\x00" * self.row_bytes
        s0, s1, fd, data_off, _ = self._shards[pos]
        if row_id >= s1:
            return b"\x00" * self.row_bytes
        return os.pread(fd, self.row_bytes, data_off + (row_id - s0) * self.row_bytes)

    def read_rows_into_bf16(self, flat_ids_cpu: np.ndarray, vocab_start: int, vocab_end: int) -> torch.Tensor:
        """Read rows for flat_ids_cpu (1D int64) and return a pinned [N, D] bfloat16 CPU tensor."""
        n = int(flat_ids_cpu.size)
        out_u8 = torch.zeros((n, self.row_bytes), dtype=torch.uint8, pin_memory=True)
        if n == 0:
            return out_u8.view(self.dtype).to(torch.bfloat16)

        mask = (flat_ids_cpu >= vocab_start) & (flat_ids_cpu < vocab_end)
        valid_pos = np.nonzero(mask)[0]
        if valid_pos.size == 0:
            return out_u8.view(self.dtype).to(torch.bfloat16)

        valid_ids = flat_ids_cpu[valid_pos]
        uniq, inv = np.unique(valid_ids, return_inverse=True)
        uniq_list = uniq.tolist()

        # Check bounded LRU cache
        fetched: Dict[int, bytes] = {}
        misses: List[int] = []
        cache = self._cache
        for rid in uniq_list:
            hit = cache.get(rid)
            if hit is not None:
                cache.move_to_end(rid)
                fetched[rid] = hit
            else:
                misses.append(rid)

        if misses:
            if len(misses) >= 64:
                raws = list(self._pool.map(self._pread_one, misses))
            else:
                raws = [self._pread_one(r) for r in misses]
            cap = self._cache_cap
            for rid, buf in zip(misses, raws):
                fetched[rid] = buf
                cache[rid] = buf
                if len(cache) > cap:
                    cache.popitem(last=False)

        # Assemble unique rows then scatter to output
        uniq_buf = bytearray(len(uniq_list) * self.row_bytes)
        rb = self.row_bytes
        for i, rid in enumerate(uniq_list):
            uniq_buf[i * rb : (i + 1) * rb] = fetched[rid]
        uniq_np = np.frombuffer(uniq_buf, dtype=np.uint8).reshape(len(uniq_list), rb)
        out_np = out_u8.numpy()
        out_np[valid_pos] = uniq_np[inv]

        t = out_u8.view(self.dtype)
        if self.dtype != torch.bfloat16:
            return t.to(torch.bfloat16).pin_memory()
        return t


def _enabled() -> bool:
    return os.environ.get("KT_PLE_NVME_DIRECT", "0") == "1"


def _install(mod):
    if not _enabled():
        return
    cls = getattr(mod, "Qwen4ExpPinnedHostEmbedding", None)
    if cls is None or getattr(cls, "_yuzuri_ple_nvme_patched", False):
        return
    cls._yuzuri_ple_nvme_patched = True

    eager_on_graph = getattr(mod, "eager_on_graph", None)
    if eager_on_graph is None:
        try:
            from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
                eager_on_graph,
            )
        except Exception:
            eager_on_graph = None
    orig_init = cls.__init__
    orig_gather = cls.gather
    orig_copy = getattr(mod, "copy_ple_rows_to_tp_embedding", None)

    def _get_model_dir() -> Optional[str]:
        try:
            from sglang.srt.runtime_context import get_server_args
            return get_server_args().model_path
        except Exception:
            return None

    def _patched_init(self, embedding, *, backend="pinned", table_dir=None):
        mdir = _get_model_dir()
        if not mdir or not os.path.isfile(os.path.join(mdir, "model.safetensors.index.json")):
            return orig_init(self, embedding, backend=backend, table_dir=table_dir)
        try:
            reader = _PleNvmeDirectReader(
                mdir,
                embedding.weight.dtype,
                embedding.embedding_dim,
                cache_mb=int(os.environ.get("KT_PLE_NVME_CACHE_MB", "512") or 512),
            )
        except Exception:
            return orig_init(self, embedding, backend=backend, table_dir=table_dir)

        nn.Module.__init__(self)
        for name in cls._COPIED_ATTRIBUTES:
            setattr(self, name, getattr(embedding, name))
        self.quant_method = None
        self._stages_on_host = False
        self._table_fd = None
        self._npu_uva_table = None
        self._file_prefetcher = None
        self._file_rss_trimmer = None
        self._yuzuri_ple_nvme = reader
        # Tiny 1-row dummy parameter preserves dtype/weight_loader metadata with 320 B RAM
        dummy = torch.zeros((1, self.embedding_dim), dtype=embedding.weight.dtype, device="cpu")
        cpu_weight = nn.Parameter(dummy, requires_grad=False)
        for name, value in vars(embedding.weight).items():
            setattr(cpu_weight, name, value)
        cpu_weight.weight_loader = self.weight_loader
        self.register_parameter("weight", cpu_weight)
        self.register_buffer("weight_scale", embedding.weight_scale, persistent=True)
        del embedding.weight
        self._block_d = 1

    def _gather_direct_impl(emb, input_ids: torch.Tensor, output: torch.Tensor) -> None:
        flat_ids = input_ids.reshape(-1)
        if flat_ids.numel() == 0:
            return
        ids_cpu = flat_ids.detach().to("cpu", dtype=torch.int64).numpy()
        vocab_start = emb.shard_indices.org_vocab_start_index
        vocab_end = emb.shard_indices.org_vocab_end_index
        staged = emb._yuzuri_ple_nvme.read_rows_into_bf16(ids_cpu, vocab_start, vocab_end)
        output.view(-1, emb.embedding_dim).copy_(staged, non_blocking=True)

    _gather_direct_eager = eager_on_graph(True)(_gather_direct_impl) if eager_on_graph is not None else _gather_direct_impl

    def _ensure_graph_state(emb):
        if getattr(emb, "_yuzuri_ple_c_shards", None) is not None:
            return
        reader = emb._yuzuri_ple_nvme
        arr = (_PleShardDesc * len(reader._shards))()
        for idx, (s0, s1, fd, data_off, _fn) in enumerate(reader._shards):
            arr[idx] = _PleShardDesc(s0=s0, s1=s1, fd=fd, _pad=0, data_off=data_off)
        emb._yuzuri_ple_c_shards = arr
        emb._yuzuri_ple_graph_jobs = []
        emb._yuzuri_ple_ids_pin = torch.empty((4096,), dtype=torch.int64, pin_memory=True)
        emb._yuzuri_ple_out_pin = torch.empty((4096, emb.embedding_dim), dtype=torch.bfloat16, pin_memory=True)

    def _patched_gather(self, input_ids: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if getattr(self, "_yuzuri_ple_nvme", None) is None:
            return orig_gather(self, input_ids, out=out)
        expected_shape = (*input_ids.shape, self.embedding_dim)
        output = self.allocate_output(expected_shape, input_ids.device) if out is None else out
        flat_ids = input_ids.reshape(-1)
        n = int(flat_ids.numel())
        if n == 0:
            return output
        if torch.cuda.is_current_stream_capturing() and self._yuzuri_ple_nvme.dtype == torch.bfloat16:
            _ensure_graph_state(self)
            if n > self._yuzuri_ple_ids_pin.numel():
                self._yuzuri_ple_ids_pin = torch.empty((n,), dtype=torch.int64, pin_memory=True)
                self._yuzuri_ple_out_pin = torch.empty((n, self.embedding_dim), dtype=torch.bfloat16, pin_memory=True)
            ids_slice = self._yuzuri_ple_ids_pin[:n]
            out_slice = self._yuzuri_ple_out_pin[:n]
            ids_slice.copy_(flat_ids.to(torch.int64), non_blocking=True)
            cudart, cb_ptr = _load_ple_c_helpers()
            job = _PlePreadJob(
                shards=self._yuzuri_ple_c_shards,
                num_shards=len(self._yuzuri_ple_c_shards),
                row_bytes=self._yuzuri_ple_nvme.row_bytes,
                vocab_start=self.shard_indices.org_vocab_start_index,
                vocab_end=self.shard_indices.org_vocab_end_index,
                ids_pin=ids_slice.data_ptr(),
                out_pin=out_slice.data_ptr(),
                count=n,
            )
            self._yuzuri_ple_graph_jobs.append(job)
            stream_ptr = torch.cuda.current_stream().cuda_stream
            rc = cudart.cudaLaunchHostFunc(ctypes.c_void_p(stream_ptr), ctypes.c_void_p(cb_ptr), ctypes.byref(job))
            if rc != 0:
                raise RuntimeError(f"cudaLaunchHostFunc failed with rc={rc}")
            output.view(-1, self.embedding_dim).copy_(out_slice, non_blocking=True)
            return output
        _gather_direct_eager(self, input_ids, output)
        return output

    cls.__init__ = _patched_init
    cls.gather = _patched_gather

    if orig_copy is not None:
        def _patched_copy(emb, loaded_weight, shard_start, shard_end):
            if getattr(emb, "_yuzuri_ple_nvme", None) is not None:
                return
            return orig_copy(emb, loaded_weight, shard_start, shard_end)
        mod.copy_ple_rows_to_tp_embedding = _patched_copy


after_import("sglang.srt.models.qwen4_exp", _install)
