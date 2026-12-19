"""GPU-streamed prefill for KT CPU experts, BF16 edition (--kt-method BF16: Qwen3.5-35B-A3B,
Qwen3.8-Flash-Next bf16). kt_stream_prefill.stream_prefill_for hands BF16 layers here.

Above KT_GPU_STREAM_PREFILL tokens a MoE layer's CPU experts are not computed
on the CPU: each rank DMAs its TP part of the experts, G at a time, straight
out of kt-kernel's memfd arenas (KT_EXPERT_SHM=1) into a device slot,
repacks them into the FlashInfer CUTLASS NVFP4 layout on the device, and
runs the same cutlass_fused_moe the resident GPU experts use. Two slots
double-buffer DMA against compute; each (token count, group) is one CUDA
graph so the per-launch host cost under a saturated PCIe link stays off the
critical path (the DSV4.1 lesson, 09-13).

Per-layer fixed cost is the PCIe transfer of the whole expert bank:
256 experts x 3 x 2048 x 512 x 2 B = 1.6 GB per layer, split over two
cards, ~30 ms at 26 GB/s each.

kt-kernel's BF16 BufferB is the plain row-major weight ([N, K] for gate/up,
[K, N] for down), which is also FlashInfer's bf16 MoE layout, so the
"repack" is three copies into the [up; gate] / down slot tensors and the
MoE runs bf16 x bf16, the same arithmetic class as the CPU path.

Env:
  KT_GPU_STREAM_PREFILL=<tokens>   threshold (0 = off)
  KT_GPU_STREAM_GROUP=<G>          experts per slot (default 8)
  KT_EXPERT_SHM=1                  required (kt-kernel arenas)
  KT_GPU_STREAM_TIMING=1           per-layer timing lines
  KT_GPU_STREAM_SELFTEST=1         rank 0 checks arena bytes against the checkpoint
  KT_GPU_STREAM_DEBUG=<s>          periodic main-thread stack dump
"""
import json
import os
import struct
import time
import traceback

# KT_STREAM_GRAPH_KEEP: CUDA graphs kept for row counts other than the
# largest (a prompt's last chunk has its own)
GRAPH_KEEP = int(os.environ.get("KT_STREAM_GRAPH_KEEP", "8"))
from typing import Dict, List, Optional

import torch

from sglang.srt.runtime_context import get_parallel

from sglang.srt.layers.moe import kt_stream_threshold  # noqa: E402

# on or off, and the length before one is measured; the length in force is kt_stream_threshold.get()
STREAM_THRESHOLD = kt_stream_threshold.START
GROUP_SIZE = int(os.environ.get("KT_GPU_STREAM_GROUP", "8") or 8)
TIMING = os.environ.get("KT_GPU_STREAM_TIMING") == "1"
USE_GRAPH = os.environ.get("KT_GPU_STREAM_GRAPH", "1") == "1"
# KT_GPU_STREAM_ROW_BLOCK=<rows>: a chunk longer than this runs each staged group over blocks of this
# many rows, so the CUTLASS workspace and the output buffer are sized for the block, not the chunk,
# and the experts still cross PCIe once a chunk (at 32,768 rows the chunk-sized workspace did not fit
# a 16 GB card, 11-03)
ROW_BLOCK = int(os.environ.get("KT_GPU_STREAM_ROW_BLOCK", "0") or 0)



def _peer_gone(t0: float) -> bool:
    from sglang.srt.layers.moe import kt_stream_prefill

    return kt_stream_prefill.peer_gone(t0)

def _rows(T: int) -> int:
    """Rows a kernel call takes for a chunk of T rows."""
    return min(T, ROW_BLOCK) if ROW_BLOCK > 0 else T


def _log(msg: str):
    print(f"[kt-stream] {msg}", flush=True)


class _DeviceSlot:
    def __init__(self, G: int, N: int, K: int, device):
        bf = torch.bfloat16
        self.w13_weight = torch.empty((G, 2 * N, K), dtype=bf, device=device)
        self.w2_weight = torch.empty((G, K, N), dtype=bf, device=device)
        self.dma_done = torch.cuda.Event()
        self.compute_done = torch.cuda.Event()
        self.compute_used = False
        # The group's gate/up/down blocks exactly as kt-kernel stores them,
        # G consecutive experts per arena, 64-aligned stride: one [3, G, stride] for
        # each kt-kernel part this rank reads.
        self.raw = None


class KTStreamPrefill:
    """Process-wide (per rank) streaming state, shared by every MoE layer."""

    supports_compact_hybrid = True

    def __init__(self, method, layer):
        from flashinfer.fused_moe import cutlass_fused_moe
        from flashinfer.fused_moe.core import ActivationType
        from sglang.srt.environ import envs

        self.rank = get_parallel().tp_rank
        self.world = get_parallel().tp_size
        self.device = layer.w13_weight.device
        self.N = layer.intermediate_size_per_partition
        self.K = layer.hidden_size
        self.G = GROUP_SIZE
        E_res, twoN, Kw = layer.w13_weight.shape
        if layer.w13_weight.dtype != torch.bfloat16 or twoN != 2 * self.N or Kw != self.K:
            raise RuntimeError(
                f"KT_GPU_STREAM_PREFILL (bf16): w13 {tuple(layer.w13_weight.shape)} {layer.w13_weight.dtype} "
                f"vs N={self.N} K={self.K}")
        # prefill-only buffers in
        # the lend scratch (plain allocations when lending is off)
        from sglang.srt.layers.moe import kt_lend

        with kt_lend.scratch_region():
            self.slots = [_DeviceSlot(self.G, self.N, self.K, self.device) for _ in range(2)]
        self._tp_size, self._tp_rank = layer.moe_tp_size, layer.moe_tp_rank
        self._ep_size, self._ep_rank = layer.moe_ep_size, layer.moe_ep_rank
        self.transfer_stream = torch.cuda.Stream(device=self.device)
        self._cutlass_fused_moe = cutlass_fused_moe
        # SGLang's own CUTLASS mapping of the layer's activation
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import _activation_type as _sgl_activation

        self._activation_type = _sgl_activation(layer.moe_runner_config)
        self._use_fused_finalize = envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get()
        self._workspace = None
        self._workspace_tokens = 0
        self._graphs = {}
        self._graph_use = {}  # row count -> None, least recently used first
        self._gin = {}
        self._capture_stream = torch.cuda.Stream(device=self.device)
        self._graph_pool = torch.cuda.graph_pool_handle()
        self._arenas = {}  # layer_idx -> the first part's arenas
        self._arena_parts = {}  # layer_idx -> the arenas of every part this rank reads
        # (part index, first row in it, rows, first row in this rank's slice, the part's rows)
        self._segs = [(0, 0, self.N, 0, self.N)]
        self._seg_whole = True
        self._registered = set()
        self._arena_is_p12 = False
        self._p12_rt = None
        self._map_expert_arenas(method)
        if self._arena_is_p12:
            from yuzuri.tree.srt.layers.quantization import p12_runtime

            if not p12_runtime.arena_p12_available():
                raise RuntimeError("KT_BF16_P12_ARENA=1 arenas detected, but p12_unpack_arena_mat_bf16 is unavailable")
            self._p12_rt = p12_runtime
            self._build_extra_esc_patches()
        else:
            self._extra_esc = {}
        self.calls = 0
        _log(
            f"rank {self.rank}: streamed prefill above {STREAM_THRESHOLD} tokens, G={self.G}, "
            f"N={self.N} K={self.K}, zero-copy from kt-kernel's "
            + ("P12B expert arenas (unified 0.76x, 0 extra host RAM), " if self._arena_is_p12 else "expert arenas, ")
            + f"2 device slots x {(self.slots[0].w13_weight.numel() + self.slots[0].w2_weight.numel())/1e6:.0f} MB")
        if self.rank == 0 and os.environ.get("KT_GPU_STREAM_SELFTEST") == "1":
            self._selftest_layer = layer
            self._selftest(method)

    def _num_experts(self, layer_idx: int) -> int:
        t, stride, _ = self._arenas[layer_idx][0]
        return t.numel() // stride

    # -- zero-copy: map kt-kernel's expert arenas -----------------------------

    def _map_expert_arenas(self, method):
        """Rank 0 reads every KT layer's (fd, size, stride) for the parts that
        hold each rank's rows and passes the other ranks their fds over a unix
        socket; every rank mmaps its parts."""
        import mmap
        import socket

        from sglang.srt.layers.moe.kt_ep_methods import KT_LAYERS
        from sglang.srt.layers.moe.kt_stream_prefill import _rank_segments

        sock_path = f"/tmp/kt_stream_{os.getppid()}_r{self.rank}.sock"
        def _recv_exact(sock, nbytes: int) -> bytes:
            out = bytearray(nbytes)
            mv = memoryview(out)
            got = 0
            while got < nbytes:
                r = sock.recv_into(mv[got:])
                if r <= 0:
                    raise EOFError("peer closed socket while receiving P12B extra-escape payload")
                got += r
            return bytes(out)

        infos = {}
        self._extra_esc_raw = {}
        if self.rank == 0:
            per_rank = {r: {} for r in range(self.world)}
            overflow_per_rank = {r: set() for r in range(self.world)}
            seg_of = {}
            for layer_idx, m in sorted(KT_LAYERS.items()):
                parts = m.wrapper.moe.expert_arena_infos()
                if not parts or len(parts[0]) != 3:
                    raise RuntimeError(
                        "KT_GPU_STREAM_PREFILL needs kt-kernel built with expert arenas and KT_EXPERT_SHM=1 "
                        f"(got {0 if not parts else len(parts[0])} arenas per part, want 3)")
                cpu_tp = len(parts)
                # Detect rare P12B HAS_EXTRA_ESC overflow experts per cpu_tp part
                part_overflow = [set() for _ in range(cpu_tp)]
                for q, part in enumerate(parts):
                    for (fd, size, stride) in part:
                        if stride < 64 or size < stride:
                            continue
                        magic, ver = struct.unpack("<II", os.pread(fd, 8, 0))
                        if magic != 0x42323150 or ver != 1:
                            continue
                        n_exp = size // stride
                        for e in range(n_exp):
                            flags = struct.unpack("<I", os.pread(fd, 4, e * stride + 8))[0]
                            if flags & 1:
                                part_overflow[q].add(e)
                for r in range(self.world):
                    # kt-kernel splits the intermediate size evenly over its NUMA parts, and this
                    # rank's experts are rows r*N..(r+1)*N of it: the parts that hold them (one GPU
                    # and two parts: both halves; two GPUs and one part: a half of it each)
                    seg_of[r] = _rank_segments(r, self.world, cpu_tp, self.N * self.world)
                    per_rank[r][layer_idx] = [parts[q] for q, _, _, _, _ in seg_of[r]]
                    for q, _, _, _, _ in seg_of[r]:
                        for e in part_overflow[q]:
                            overflow_per_rank[r].add((layer_idx, e))
            extra_by_rank = {r: {} for r in range(self.world)}
            all_overflow = sorted(set().union(*overflow_per_rank.values()))
            if all_overflow:
                w13_bufs = [torch.empty((2, self.N, self.K), dtype=torch.bfloat16) for _ in range(self.world)]
                w2_bufs = [torch.empty((self.K, self.N), dtype=torch.bfloat16) for _ in range(self.world)]
                dummy = [0] * self.world
                w13_ptrs = [t.data_ptr() for t in w13_bufs]
                w2_ptrs = [t.data_ptr() for t in w2_bufs]
                for (layer_idx, e) in all_overflow:
                    m = KT_LAYERS[layer_idx]
                    m.wrapper.submit_write_weight_scale_to_buffer(
                        self.world, e, w13_ptrs, dummy, w2_ptrs, dummy)
                    m.wrapper.sync_write_weight_scale_to_buffer()
                    for r in range(self.world):
                        if (layer_idx, e) in overflow_per_rank[r]:
                            extra_by_rank[r][(layer_idx, e)] = (
                                bytes(memoryview(w13_bufs[r].view(torch.uint8).numpy())),
                                bytes(memoryview(w2_bufs[r].view(torch.uint8).numpy())),
                            )
            self._extra_esc_raw = extra_by_rank[0]
            infos = per_rank[0]
            segs = seg_of[0]
            for r in range(1, self.world):
                path = f"/tmp/kt_stream_{os.getppid()}_r{r}.sock"
                t0 = time.time()
                while True:
                    try:
                        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        c.connect(path)
                        break
                    except (FileNotFoundError, ConnectionRefusedError):
                        c.close()
                        if _peer_gone(t0):
                            raise
                        time.sleep(0.05)
                layers = sorted(per_rank[r])
                fds = [fd for l in layers for part in per_rank[r][l] for (fd, _, _) in part]
                meta = repr((seg_of[r], [(l, [[(sz, st) for (_, sz, st) in part] for part in per_rank[r][l]])
                                         for l in layers])).encode()
                c.sendall(len(meta).to_bytes(8, "little"))
                c.sendall(meta)
                for i in range(0, len(fds), 200):
                    socket.send_fds(c, [b"x"], fds[i:i + 200])
                items = sorted(extra_by_rank[r].items())
                c.sendall(len(items).to_bytes(8, "little"))
                for (l_idx, e_idx), (b13, b2) in items:
                    c.sendall(struct.pack("<QQQQ", l_idx, e_idx, len(b13), len(b2)))
                    c.sendall(b13)
                    c.sendall(b2)
                c.recv(1)
                c.close()
        else:
            try:
                os.unlink(sock_path)
            except FileNotFoundError:
                pass
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sock_path)
            srv.listen(1)
            c, _ = srv.accept()
            n = int.from_bytes(_recv_exact(c, 8), "little")
            buf = _recv_exact(c, n)
            segs, meta = eval(buf.decode())  # our own repr of ints
            nfds = sum(len(part) for _, v in meta for part in v)
            fds = []
            while len(fds) < nfds:
                _, got, _, _ = socket.recv_fds(c, 1, 200)
                fds.extend(got)
            n_extra = int.from_bytes(_recv_exact(c, 8), "little")
            for _ in range(n_extra):
                l_idx, e_idx, l13, l2 = struct.unpack("<QQQQ", _recv_exact(c, 32))
                b13 = _recv_exact(c, l13)
                b2 = _recv_exact(c, l2)
                self._extra_esc_raw[(int(l_idx), int(e_idx))] = (b13, b2)
            c.sendall(b"k")
            c.close()
            srv.close()
            os.unlink(sock_path)
            i = 0
            for layer_idx, parts in meta:
                infos[layer_idx] = []
                for sizes in parts:
                    infos[layer_idx].append([(fds[i + j], sizes[j][0], sizes[j][1]) for j in range(3)])
                    i += 3
        self._segs = segs
        self._seg_whole = (len(segs) == 1 and segs[0][1] == 0 and segs[0][2] == self.N and segs[0][4] == self.N)
        for layer_idx, parts in sorted(infos.items()):
            per_part = []
            for arenas in parts:
                tensors = []
                for (fd, size, stride) in arenas:
                    mm = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
                    t = torch.frombuffer(mm, dtype=torch.uint8)
                    tensors.append((t, stride, mm))
                per_part.append(tensors)
            self._arena_parts[layer_idx] = per_part
            self._arenas[layer_idx] = per_part[0]
        p12_seen = None
        for layer_idx, per_part in self._arena_parts.items():
            for arenas in per_part:
                for (t, stride, mm) in arenas:
                    if stride < 64 or t.numel() < stride:
                        is_p12 = False
                    else:
                        magic, ver = struct.unpack_from("<II", mm, 0)
                        is_p12 = (magic == 0x42323150 and ver == 1)
                    if p12_seen is None:
                        p12_seen = is_p12
                    elif p12_seen != is_p12:
                        raise RuntimeError(f"Mixed raw/P12B BF16 arenas detected at layer {layer_idx}")
        self._arena_is_p12 = bool(p12_seen)
        _log(f"rank {self.rank}: mapped {len(infos)} layers of expert arenas"
             + ("" if self._seg_whole else f", this rank's rows in kt-kernel parts {segs}"))

    def _register_arenas(self, layer_idx: int):
        """cudaHostRegister on a layer's first streamed group, so only layers
        that stream get pinned (0.2 s/layer with shmem THP)."""
        if layer_idx in self._registered:
            return
        t0 = time.time()
        total = 0
        for (t, _, _) in [a for part in self._arena_parts[layer_idx] for a in part]:
            rc = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel(), 0)
            if int(rc) != 0:
                raise RuntimeError(f"cudaHostRegister(expert arena, layer {layer_idx}) failed: {int(rc)}")
            total += t.numel()
        self._registered.add(layer_idx)
        if TIMING:
            _log(f"rank {self.rank}: registered layer {layer_idx} arenas, {total/1e9:.1f} GB in {time.time()-t0:.1f} s")

    def _unpack_p12_expert_gpu_w31(self, layer_idx: int, e: int):
        """Unpack P12B arena expert (layer_idx, e) on GPU into (w13_w31 [2N,K], w2 [K,N]) without extra_esc."""
        N, K = self.N, self.K
        w13 = torch.empty((2 * N, K), dtype=torch.bfloat16, device=self.device)
        w2 = torch.empty((K, N), dtype=torch.bfloat16, device=self.device)
        for (_, lo, c, d, m), ar in zip(self._segs, self._arena_parts[layer_idx]):
            s0, s1, s2 = ar[0][1], ar[1][1], ar[2][1]
            rg = ar[0][0][e * s0:(e + 1) * s0].to(self.device)
            ru = ar[1][0][e * s1:(e + 1) * s1].to(self.device)
            rd = ar[2][0][e * s2:(e + 1) * s2].to(self.device)
            self._p12_rt.unpack_arena_mat_bf16(ru, w13, 1, s1, 2 * N * K, K, lo, d, c, 0, 0, K, K)
            self._p12_rt.unpack_arena_mat_bf16(rg, w13, 1, s0, 2 * N * K, K, lo, N + d, c, 0, 0, K, K)
            self._p12_rt.unpack_arena_mat_bf16(rd, w2, 1, s2, K * N, N, 0, 0, K, lo, d, c, m)
        return w13, w2

    def _build_extra_esc_patches(self):
        """Build sparse GPU (idx, val) differential patches for rare P12B HAS_EXTRA_ESC experts."""
        self._extra_esc = {}
        raw = getattr(self, "_extra_esc_raw", None)
        if not raw:
            self._extra_esc_raw = None
            return
        N, K = self.N, self.K
        total_elems = 0
        for (layer_idx, e), (b13, b2) in sorted(raw.items()):
            u13, u2 = self._unpack_p12_expert_gpu_w31(layer_idx, e)
            ex_gu = torch.frombuffer(bytearray(b13), dtype=torch.bfloat16).view(2, N, K)
            ex_w13 = torch.cat([ex_gu[1], ex_gu[0]], dim=0).to(self.device)  # [up; gate] = w31
            ex_w2 = torch.frombuffer(bytearray(b2), dtype=torch.bfloat16).view(K, N).to(self.device)
            m13 = u13.reshape(-1) != ex_w13.reshape(-1)
            m2 = u2.reshape(-1) != ex_w2.reshape(-1)
            i13 = torch.nonzero(m13, as_tuple=False).reshape(-1).to(torch.int64)
            v13 = ex_w13.reshape(-1)[i13].contiguous()
            i2 = torch.nonzero(m2, as_tuple=False).reshape(-1).to(torch.int64)
            v2 = ex_w2.reshape(-1)[i2].contiguous()
            if i13.numel() or i2.numel():
                self._extra_esc[(layer_idx, e)] = (i13, v13, i2, v2)
                total_elems += int(i13.numel() + i2.numel())
        torch.cuda.current_stream(self.device).synchronize()
        self._extra_esc_raw = None
        if self._extra_esc:
            vram_kb = total_elems * (8 + 2) / 1024.0
            _log(
                f"rank {self.rank}: P12B extra-escape GPU diff patch for {len(self._extra_esc)} expert(s), "
                f"{total_elems} elems ({vram_kb:.1f} KB VRAM)"
            )

    def _unpack_arena_expert_bf16(self, layer_idx: int, e: int):
        N, K = self.N, self.K
        ar = self._arenas[layer_idx]
        if not self._arena_is_p12:
            wst = ar[0][1]
            g = ar[0][0][e * wst:e * wst + N * K * 2].view(torch.bfloat16).view(N, K)
            u = ar[1][0][e * wst:e * wst + N * K * 2].view(torch.bfloat16).view(N, K)
            d = ar[2][0][e * wst:e * wst + K * N * 2].view(torch.bfloat16).view(K, N)
            return g, u, d
        w13, w2 = self._unpack_p12_expert_gpu_w31(layer_idx, e)
        patch = self._extra_esc.get((layer_idx, e))
        if patch is not None:
            i13, v13, i2, v2 = patch
            if i13.numel():
                w13.reshape(-1).index_copy_(0, i13, v13)
            if i2.numel():
                w2.reshape(-1).index_copy_(0, i2, v2)
        torch.cuda.current_stream(self.device).synchronize()
        return w13[N:].cpu(), w13[:N].cpu(), w2.cpu()

    def _selftest(self, method):
        """Rank 0, layer min: this rank's part of a few experts' arena bytes
        against the checkpoint. Qwen3.5-MoE stores the experts fused:
        experts.gate_up_proj [E, 2I, H] ([gate; up] rows) and
        experts.down_proj [E, H, I]; the MTP layer keeps per-expert keys."""
        from safetensors import safe_open

        if not self._seg_whole:
            raise RuntimeError(f"KT_GPU_STREAM_SELFTEST reads one whole kt-kernel part a rank; this rank reads {self._segs}")
        layer_idx = min(self._arenas)
        m = method
        path = method.kt_config.weight_path
        idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        key_gu = next(k for k in idx if f".layers.{layer_idx}.mlp.experts.gate_up_proj" in k and not k.startswith("mtp"))
        key_d = key_gu.replace("gate_up_proj", "down_proj")
        N, K, r = self.N, self.K, self.rank
        I = N * self.world  # full intermediate size
        arenas = self._arenas[layer_idx]
        wst = arenas[0][1]
        p2l = self._physical_to_logical(layer_idx)
        with safe_open(os.path.join(path, idx[key_gu]), "pt") as f:
            gu = f.get_slice(key_gu)
        with safe_open(os.path.join(path, idx[key_d]), "pt") as f:
            dn = f.get_slice(key_d)
        for e in (m.num_gpu_experts, m.num_gpu_experts + 93, self._num_experts(layer_idx) - 1):
            le = int(p2l[e]) if p2l is not None else e
            ck_gate = gu[le, r * N:(r + 1) * N]
            ck_up = gu[le, I + r * N:I + (r + 1) * N]
            ck_down = dn[le, :, r * N:(r + 1) * N].contiguous()
            a_gate, a_up, a_down = self._unpack_arena_expert_bf16(layer_idx, e)

            def mism(a, b):
                return int((a != b).sum())

            _log(f"selftest layer {layer_idx} slot {e} (logical {le}) part {r}: mismatches gate={mism(a_gate, ck_gate)}/{a_gate.numel()} "
                 f"up={mism(a_up, ck_up)} down={mism(a_down, ck_down)}/{a_down.numel()}; "
                 f"gate[0,:4] arena={a_gate[0, :4].tolist()} ckpt={ck_gate[0, :4].tolist()}")
        # And the GPU-resident slots: does slot s hold logical p2l[s]?
        layer = self._selftest_layer
        for sl in ((0, 1, m.num_gpu_experts - 1) if m.num_gpu_experts > 0 else ()):
            le = int(p2l[sl]) if p2l is not None else sl
            g_gate = layer.w13_weight[sl, :N].cpu()
            g_up = layer.w13_weight[sl, N:].cpu()
            g_down = layer.w2_weight[sl].cpu()
            _log(f"selftest GPU slot {sl} vs logical {le}: mismatches gate={int((g_gate != gu[le, r * N:(r + 1) * N]).sum())} "
                 f"up={int((g_up != gu[le, I + r * N:I + (r + 1) * N]).sum())} down={int((g_down != dn[le, :, r * N:(r + 1) * N]).sum())}"
                 + (f"; vs logical {sl}: gate={int((g_gate != gu[sl, r * N:(r + 1) * N]).sum())}" if le != sl else ""))

    @staticmethod
    def _physical_to_logical(layer_idx: int):
        from sglang.srt.eplb.expert_location_dispatch import (
            get_global_expert_location_metadata,
        )

        meta = get_global_expert_location_metadata()
        if meta is None:
            return None
        m = meta.physical_to_logical_map_cpu[layer_idx].to(torch.int64)
        return None if torch.equal(m, torch.arange(m.numel())) else m

    # -- staging ---------------------------------------------------------------

    def _stage(self, layer_idx: int, gi: int, experts, stats):
        """Six contiguous H2D copies: the group's consecutive expert blocks of
        the gate, up and down weight and scale arenas into the slot's raw
        landing, on the transfer stream."""
        self._register_arenas(layer_idx)
        slot = self.slots[gi % 2]
        n = len(experts)
        base = experts[0]
        parts = self._arena_parts[layer_idx]
        if slot.raw is None:
            from sglang.srt.layers.moe import kt_lend

            raws = []
            for arenas in parts:
                strides = [a[1] for a in arenas]
                total_b = sum(self.G * st for st in strides)
                with kt_lend.scratch_region():
                    base_t = torch.zeros(total_b, dtype=torch.uint8, device=self.device)
                views = []
                off = 0
                for st in strides:
                    sz = self.G * st
                    views.append(base_t[off:off + sz].view(self.G, st))
                    off += sz
                raws.append(views)
            slot.raw = raws
        t0 = time.perf_counter()
        with torch.cuda.stream(self.transfer_stream):
            if slot.compute_used:
                self.transfer_stream.wait_event(slot.compute_done)
            # Coalesce consecutive expert ids into contiguous H2D DMA runs
            runs = []
            if n > 0:
                r_dst = 0
                r_src = experts[0]
                r_len = 1
                for j in range(1, n):
                    if experts[j] == r_src + r_len:
                        r_len += 1
                    else:
                        runs.append((r_dst, r_src, r_len))
                        r_dst = j
                        r_src = experts[j]
                        r_len = 1
                runs.append((r_dst, r_src, r_len))
            for raw_part, arenas in zip(slot.raw, parts):
                for pi in range(3):
                    wstride = arenas[pi][1]
                    src_arena = arenas[pi][0]
                    dst_buf = raw_part[pi]
                    for r_dst, r_src, r_len in runs:
                        dst_buf[r_dst:r_dst + r_len].view(-1).copy_(
                            src_arena[r_src * wstride:(r_src + r_len) * wstride], non_blocking=True)
            slot.dma_done.record(self.transfer_stream)
        stats["dma_enq"] += time.perf_counter() - t0

    # -- one group ---------------------------------------------------------------

    def _group_body(self, layer, gi: int, base: int, n: int, g, extra_layer_idx: int | None = None, extra_experts=None):
        """Copy the group into the [gate; up] / down slot tensors, run the
        bf16 MoE, accumulate; captured into a graph per (token count, group)."""
        slot = self.slots[gi % 2]
        N, K = self.N, self.K
        x, topk_weights, ids32, acc, out = g["x"], g["w"], g["ids"], g["acc"], g["out"]
        # FlashInfer's CUTLASS MoE takes fc1 as [up; gate] rows (w31), the
        # order SGLang's swap_w13_to_w31 produces for it; [gate; up] gave
        # outputs with an error larger than the signal (09-14 refcheck).
        # A part holds m of the intermediate rows: gate and up [m, K], down [K, m]; this rank's
        # rows d..d+c are the part's rows lo..lo+c.
        if self._arena_is_p12:
            for raw_part, (_, lo, c, d, m) in zip(slot.raw, self._segs):
                # FlashInfer CUTLASS MoE expects fc1 as [up; gate] (w31)
                self._p12_rt.unpack_arena_mat_bf16(
                    raw_part[1], slot.w13_weight, n,
                    raw_part[1].shape[1], 2 * N * K, K,
                    lo, d, c, 0, 0, K, K,
                )
                self._p12_rt.unpack_arena_mat_bf16(
                    raw_part[0], slot.w13_weight, n,
                    raw_part[0].shape[1], 2 * N * K, K,
                    lo, N + d, c, 0, 0, K, K,
                )
                self._p12_rt.unpack_arena_mat_bf16(
                    raw_part[2], slot.w2_weight, n,
                    raw_part[2].shape[1], K * N, N,
                    0, 0, K, lo, d, c, m,
                )
            if extra_layer_idx is not None and self._extra_esc:
                e_list = extra_experts if extra_experts is not None else range(base, base + n)
                for idx_in_g, phys_e in enumerate(e_list):
                    patch = self._extra_esc.get((extra_layer_idx, phys_e))
                    if patch is not None:
                        i13, v13, i2, v2 = patch
                        if i13.numel():
                            slot.w13_weight[idx_in_g].reshape(-1).index_copy_(0, i13, v13)
                        if i2.numel():
                            slot.w2_weight[idx_in_g].reshape(-1).index_copy_(0, i2, v2)
        else:
            for raw_part, (_, lo, c, d, m) in zip(slot.raw, self._segs):
                w_bytes = m * K * 2
                slot.w13_weight[:n, d:d + c].copy_(
                    raw_part[1][:n, :w_bytes].view(torch.bfloat16).view(n, m, K)[:, lo:lo + c])
                slot.w13_weight[:n, N + d:N + d + c].copy_(
                    raw_part[0][:n, :w_bytes].view(torch.bfloat16).view(n, m, K)[:, lo:lo + c])
                slot.w2_weight[:n, :, d:d + c].copy_(
                    raw_part[2][:n, :w_bytes].view(torch.bfloat16).view(n, K, m)[:, :, lo:lo + c])
        local = torch.where((ids32 >= base) & (ids32 < base + n), ids32 - base, torch.full_like(ids32, -1))
        T, R = x.shape[0], out.shape[0]
        for r0 in range(0, T, R):
            r1 = min(T, r0 + R)
            self._moe_rows(slot, n, x[r0:r1], local[r0:r1], topk_weights[r0:r1], acc[r0:r1], out[: r1 - r0])

    def _moe_rows(self, slot, n: int, x, local, topk_weights, acc, out):
        """The staged group over these rows, added into acc."""
        # Rows whose experts are all outside this group are not written by
        # the kernel; they must read as zero for the accumulate below.
        out.zero_()
        self._cutlass_fused_moe(
            input=x,
            token_selected_experts=local,
            token_final_scales=topk_weights,
            fc1_expert_weights=slot.w13_weight[:n],
            fc2_expert_weights=slot.w2_weight[:n],
            output_dtype=torch.bfloat16,
            quant_scales=None,
            input_sf=None,
            tp_size=self._tp_size,
            tp_rank=self._tp_rank,
            ep_size=self._ep_size,
            ep_rank=self._ep_rank,
            activation_type=self._activation_type,
            tune_max_num_tokens=self._tune_tokens,
            output=out,
            use_fused_finalize=self._use_fused_finalize,
            workspace_buffer=self._workspace,
        )
        acc.add_(out)

    def _graph_inputs(self, T: int, x, physical_ids, topk_weights):
        """Persistent graph inputs for this token count."""
        g = self._gin.get(T)
        if g is None:
            # views of one base per buffer
            k = physical_ids.shape[1]
            g = {
                "x": self._gin_view("x", T, (T, self.K), torch.bfloat16, x.device),
                "ids": self._gin_view("ids", T, (T, k), torch.int32, x.device),
                "w": self._gin_view("w", T, (T, k), torch.float32, x.device),
                "acc": self._gin_view("acc", T, (T, self.K), torch.bfloat16, x.device),
                "out": self._gin_view("out", _rows(T), (_rows(T), self.K), torch.bfloat16, x.device),
            }
            self._gin[T] = g
        g["x"].copy_(x)
        g["ids"].copy_(physical_ids)
        g["w"].copy_(topk_weights)
        g["acc"].zero_()
        return g

    def _gin_view(self, name, T, shape, dtype, device):
        """The head of the base for `name`, made for max(T, 2048) rows (the
        whole chunk under the KT prefill lend, in its scratch) or grown when T
        does not fit; views of an older base keep it and its graphs alive."""
        from sglang.srt.layers.moe import kt_lend

        bases = self.__dict__.setdefault("_gin_base", {})
        esize = torch.empty((), dtype=dtype).element_size()
        need = esize
        for d in shape:
            need *= int(d)
        base = bases.get(name)
        if base is None or base.numel() < need:
            rows = max(T, 2048)
            if kt_lend.ENABLED:
                # in whole steps of KT_STREAM_GIN_STEP rows, as kt_stream_prefill's: the launch chunk is the card's
                # ceiling, far above most chunks, and these buffers sit in every window's scratch
                step = int(os.environ.get("KT_STREAM_GIN_STEP", "4096") or 0)
                rows = -(-rows // step) * step if step > 0 else max(rows, kt_lend._chunk())
            nbytes = -(-(need * rows // T) // 256) * 256
            with kt_lend.scratch_region():
                base = torch.zeros(max(nbytes, need), dtype=torch.uint8, device=device)
            bases[name] = base
        return base[:need].view(dtype).view(shape)

    def _trim_graphs(self):
        """Drop the graphs of the least recently used row counts beyond
        GRAPH_KEEP, never those of the largest (the full chunk)."""
        top = max(self._graph_use)
        old = [t for t in self._graph_use if t != top]
        if len(old) <= GRAPH_KEEP:
            return
        drop = set(old[: len(old) - GRAPH_KEEP])
        torch.cuda.synchronize(self.device)
        for k in [k for k in self._graphs if k[0] in drop]:
            del self._graphs[k]
        for t in drop:
            del self._graph_use[t]

    def _graph_for(self, layer, T: int, gi: int, base: int, n: int, g):
        key = (T, gi)
        graph = self._graphs.get(key)
        self._graph_use.pop(T, None)
        self._graph_use[T] = None
        if graph is None:
            t0 = time.perf_counter()
            cs = self._capture_stream
            cs.wait_stream(torch.cuda.current_stream(self.device))
            # The eager warm-up (lazy inits, kernel selection) must not touch
            # the real accumulator: it ran acc.add_ once more than the replay
            # and the first request per chunk size carried the streamed
            # experts twice (09-14 refcheck).
            gw = dict(g)
            gw["acc"] = torch.zeros_like(g["acc"])
            with torch.cuda.stream(cs):
                self._group_body(layer, gi, base, n, gw)
            cs.synchronize()
            del gw
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._graph_pool, stream=cs):
                self._group_body(layer, gi, base, n, g)
            torch.cuda.current_stream(self.device).wait_stream(cs)
            self._graphs[key] = graph
            self._trim_graphs()
            if TIMING and gi == 0:
                _log(f"rank{self.rank} captured group graph T={T} gi={gi} n={n} in {(time.perf_counter()-t0)*1e3:.0f} ms")
        return graph

    # -- one layer ----------------------------------------------------------

    def run(self, method, layer, dispatch_output, physical_ids: torch.Tensor, gpu_experts=None) -> torch.Tensor:
        """Sum of the streamed experts' outputs for this layer, [tokens, hidden]."""
        def next_power_of_2(n: int) -> int:
            return 1 << (n - 1).bit_length() if n > 0 else 1

        x = dispatch_output.hidden_states
        T = x.shape[0]
        layer_idx = method.kt_config.layer_idx
        if os.environ.get("KT_GPU_STREAM_SELFTEST") == "2" and layer_idx == min(self._arenas):
            # Per-call integrity probe: checksums of a CPU arena slot, a GPU
            # expert slot, the input and the ids.
            ar = self._arenas[layer_idx]
            wst = ar[0][1]
            a48 = ar[0][0][method.num_gpu_experts * wst:(method.num_gpu_experts + 1) * wst].view(torch.int32).sum().item()
            g0 = layer.w13_weight[0].view(torch.int32).sum().item() if layer.w13_weight.shape[0] else None
            _log(f"rank{self.rank} probe layer{layer_idx} T={T} arena_slot{method.num_gpu_experts}={a48} gpu_slot0={g0} "
                 f"x={x.float().abs().sum().item():.3f} ids[:8]={physical_ids.reshape(-1)[:8].tolist()} "
                 f"idmax={int(physical_ids.max())} w={dispatch_output.topk_output.topk_weights.float().sum().item():.2f}")
        # One value for every chunk size: the bf16 kernel's own buffers follow
        # it, and per-T values produced garbage for T != 2048 (09-14).
        self._tune_tokens = max(next_power_of_2(_rows(T)), int(os.environ.get("KT_GPU_STREAM_TUNE_TOKENS", "2048")))
        if self._workspace is None:
            # Sized once for the prefill chunk and never replaced: the group
            # graphs bake its address in.
            from flashinfer.fused_moe import cutlass_fused_moe_workspace_size
            from sglang.srt.runtime_context import get_schedule

            Tmax = _rows(max(T, get_schedule().chunked_prefill_size or 0))
            nbytes = cutlass_fused_moe_workspace_size(
                Tmax, self.K, self.N, self.G * layer.moe_ep_size, physical_ids.shape[1],
                x_dtype=torch.bfloat16, weight_dtype=torch.bfloat16, output_dtype=torch.bfloat16,
                activation_type=self._activation_type, tp_size=layer.moe_tp_size, tp_rank=layer.moe_tp_rank,
                ep_size=layer.moe_ep_size, ep_rank=layer.moe_ep_rank,
                use_fused_finalize=self._use_fused_finalize, device=x.device)
            from sglang.srt.layers.moe import kt_lend

            with kt_lend.scratch_region():
                self._workspace = torch.empty(nbytes, dtype=torch.uint8, device=x.device)
            _log(f"rank{self.rank} cutlass workspace {nbytes/1e6:.0f} MB for {Tmax} tokens x {self.G} experts")
        topk_weights = dispatch_output.topk_output.topk_weights
        first = method.num_gpu_experts
        last = self._num_experts(layer_idx)
        compact_mode = (gpu_experts is not None)
        if compact_mode:
            if not gpu_experts:
                return torch.zeros_like(x)
            groups = [gpu_experts[b:b + self.G] for b in range(0, len(gpu_experts), self.G)]
            remap_cpu = torch.full((last,), -1, dtype=torch.int32)
            for idx_v, phys_e in enumerate(gpu_experts):
                remap_cpu[phys_e] = idx_v
            remap_dev = remap_cpu.to(self.device, non_blocking=True)
            stream_ids = remap_dev[physical_ids.to(torch.int64)]
        else:
            groups = [list(range(b, min(b + self.G, last))) for b in range(first, last, self.G)]
            stream_ids = physical_ids
        stats = {"dma_enq": 0.0, "graph_enq": 0.0}
        t0 = time.perf_counter()
        g = self._graph_inputs(T, x, stream_ids, topk_weights)
        cur = torch.cuda.current_stream(self.device)
        self._stage(layer_idx, 0, groups[0], stats)
        for gi, experts in enumerate(groups):
            slot = self.slots[gi % 2]
            t1 = time.perf_counter()
            cur.wait_event(slot.dma_done)
            has_extra = bool(self._extra_esc) and any((layer_idx, e) in self._extra_esc for e in experts)
            vbase = (gi * self.G) if compact_mode else experts[0]
            # In compact mode always use n=self.G for CUDA graph reuse; padding slots len(experts)..G-1
            # have zero routed tokens (stream_ids < len(gpu_experts)) and valid P12B headers.
            gn = self.G if (compact_mode and USE_GRAPH and not has_extra) else len(experts)
            if USE_GRAPH and not has_extra:
                graph = self._graph_for(layer, T, gi, vbase, gn, g)
                graph.replay()
            else:
                self._group_body(
                    layer, gi, vbase, len(experts), g,
                    extra_layer_idx=layer_idx if has_extra else None,
                    extra_experts=experts if has_extra else None,
                )
            slot.compute_done.record(cur)
            slot.compute_used = True
            stats["graph_enq"] += time.perf_counter() - t1
            if gi + 1 < len(groups):
                self._stage(layer_idx, gi + 1, groups[gi + 1], stats)
        self.calls += 1
        if TIMING:
            cur.synchronize()
            _log(f"rank{self.rank} layer{layer_idx} tokens={T} groups={len(groups)} "
                 f"dma_enq={stats['dma_enq']*1e3:.0f}ms graph_enq={stats['graph_enq']*1e3:.0f}ms "
                 f"total={(time.perf_counter()-t0)*1e3:.0f}ms")
        if os.environ.get("KT_GPU_STREAM_SELFTEST") == "2" and layer_idx == min(self._arenas):
            self._reference_check(method, layer_idx, x, physical_ids, topk_weights, g["acc"])
        # The caller adds this before the next layer zeroes it (same stream).
        return g["acc"]

    def _reference_check(self, method, layer_idx, x, ids, w, acc):
        """This rank's partial MoE output for the streamed experts, computed
        from the arenas with plain torch matmuls, against acc."""
        torch.cuda.current_stream(self.device).synchronize()
        if not self._seg_whole:
            raise RuntimeError(f"KT_GPU_STREAM_SELFTEST reads one whole kt-kernel part a rank; this rank reads {self._segs}")
        N, K = self.N, self.K
        ar = self._arenas[layer_idx]
        wst = ar[0][1]
        first = method.num_gpu_experts
        ref = torch.zeros_like(acc, dtype=torch.float32)
        ids64 = ids.to(torch.int64)
        xf = x.float()
        used = 0
        for e in range(first, self._num_experts(layer_idx)):
            rows, cols = torch.where(ids64 == e)
            if rows.numel() == 0:
                continue
            used += 1
            g_e, u_e, d_e = self._unpack_arena_expert_bf16(layer_idx, e)
            gate = g_e.to(self.device).float()
            up = u_e.to(self.device).float()
            down = d_e.to(self.device).float()
            h = xf[rows]
            a = torch.nn.functional.silu(h @ gate.t()) * (h @ up.t())
            o = (a @ down.t()) * w[rows, cols].float().unsqueeze(1)
            ref.index_add_(0, rows, o)
        d = (acc.float() - ref).abs()
        _log(f"rank{self.rank} refcheck layer{layer_idx} T={x.shape[0]} experts_used={used}: max|acc-ref|={d.max().item():.4f} "
             f"mean={d.mean().item():.5f} ref_mean|.|={ref.abs().mean().item():.5f} acc_mean|.|={acc.float().abs().mean().item():.5f} "
             f"rows_bad={int((d.max(1).values > 0.05 * (ref.abs().max(1).values + 1e-3)).sum())}/{x.shape[0]}")


_instance: Optional[KTStreamPrefill] = None
_failed = False


def _start_stack_dumper():
    period = float(os.environ.get("KT_GPU_STREAM_DEBUG", "0") or 0)
    if period <= 0:
        return
    import sys
    import threading

    main_id = threading.main_thread().ident
    rank = get_parallel().tp_rank

    def loop():
        while True:
            time.sleep(period)
            fr = sys._current_frames().get(main_id)
            if fr is not None:
                _log(f"rank{rank} main thread stack:" + chr(10) + "".join(traceback.format_stack(fr)[-12:]))

    threading.Thread(target=loop, daemon=True, name="kt-stream-stackdump").start()


def stream_prefill_for(method, layer, num_tokens: int) -> Optional[KTStreamPrefill]:
    """The per-rank streamer when this call qualifies, else None."""
    global _instance, _failed
    if STREAM_THRESHOLD <= 0 or _failed:
        return None
    if num_tokens < kt_stream_threshold.get() or torch.cuda.is_current_stream_capturing():
        return None
    if _instance is None:
        _log(f"rank {get_parallel().tp_rank}: first qualifying call, layer {method.kt_config.layer_idx}, tokens={num_tokens}")
        try:
            _instance = KTStreamPrefill(method, layer)
            _start_stack_dumper()
        except Exception:
            _failed = True
            _log("init failed:\n" + traceback.format_exc())
            raise
    return _instance
