"""Decode-sized all-reduce for two GPUs without peer access, through pinned
host memory in NCCL's LL form."""
import ctypes
import logging
import mmap
import os
import time

import numpy as np
import torch

logger = logging.getLogger(__name__)

_HEADER = 4096

_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>

// asm volatile: a plain load in the spin below was hoisted out of the loop
// as pure, and the loop then assumed to exit at once.
__device__ __forceinline__ unsigned long long ld_sys(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_sys(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ ulonglong2 ld_sys128(const ulonglong2* p) {
  ulonglong2 v;
  asm volatile("ld.relaxed.sys.global.v2.u64 {%0, %1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_sys128(ulonglong2* p, ulonglong2 v) {
  asm volatile("st.relaxed.sys.global.v2.u64 [%0], {%1, %2};" :: "l"(p), "l"(v.x), "l"(v.y) : "memory");
}

// LL128: every 16-byte aligned word carries 3x u32 (6 bf16 = 12 bytes) + 4-byte seq in high 32b of y.
// 1.5x less PCIe traffic and 3x fewer spin iterations than 8-byte LL64.
__global__ void ll_ar_kernel(const unsigned* in, unsigned* out, int nw, char* base, int rank,
                             long long slot_bytes, unsigned* counter) {
  __shared__ unsigned seq;
  if (threadIdx.x == 0) seq = *counter + 1;
  __syncthreads();
  const unsigned s = seq;
  const int n3 = (nw + 2) / 3;
  ulonglong2* mine = (ulonglong2*)(base + 4096 + (rank * 2 + (s & 1)) * slot_bytes);
  const ulonglong2* theirs =
      (const ulonglong2*)(base + 4096 + ((1 - rank) * 2 + (s & 1)) * slot_bytes);
  for (int i = threadIdx.x; i < n3; i += blockDim.x) {
    const int j = i * 3;
    const unsigned w0 = in[j];
    const unsigned w1 = (j + 1 < nw) ? in[j + 1] : 0u;
    const unsigned w2 = (j + 2 < nw) ? in[j + 2] : 0u;
    ulonglong2 pkt;
    pkt.x = ((unsigned long long)w1 << 32) | w0;
    pkt.y = ((unsigned long long)s << 32) | w2;
    st_sys128(&mine[i], pkt);
  }
  for (int i = threadIdx.x; i < n3; i += blockDim.x) {
    ulonglong2 v;
    do { v = ld_sys128(&theirs[i]); } while ((int)((unsigned)(v.y >> 32) - s) < 0);
    const int j = i * 3;
    const unsigned a0 = in[j], b0 = (unsigned)v.x;
    __nv_bfloat162 r0 = __hadd2(*(__nv_bfloat162*)&a0, *(__nv_bfloat162*)&b0);
    out[j] = *(unsigned*)&r0;
    if (j + 1 < nw) {
      const unsigned a1 = in[j + 1], b1 = (unsigned)(v.x >> 32);
      __nv_bfloat162 r1 = __hadd2(*(__nv_bfloat162*)&a1, *(__nv_bfloat162*)&b1);
      out[j + 1] = *(unsigned*)&r1;
    }
    if (j + 2 < nw) {
      const unsigned a2 = in[j + 2], b2 = (unsigned)v.y;
      __nv_bfloat162 r2 = __hadd2(*(__nv_bfloat162*)&a2, *(__nv_bfloat162*)&b2);
      out[j + 2] = *(unsigned*)&r2;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) *counter = s;
}

void ll_ar(torch::Tensor t, int64_t base, int64_t rank, int64_t slot_bytes, torch::Tensor counter) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  ll_ar_kernel<<<1, 512, 0, stream>>>((const unsigned*)t.data_ptr(), (unsigned*)t.data_ptr(),
                                      (int)(t.numel() / 2), (char*)base, (int)rank, slot_bytes,
                                      (unsigned*)counter.data_ptr());
}
"""
_CPP = "void ll_ar(torch::Tensor t, int64_t base, int64_t rank, int64_t slot_bytes, torch::Tensor counter);"


class LLAllReduce:
    def __init__(self, group, rank_in_group: int, world_size: int, device: torch.device):
        assert world_size == 2, "LL all-reduce is written for two ranks"
        self.rank = rank_in_group
        self.max_bytes = int(os.environ.get("SGLANG_LL_ALLREDUCE_MAX_BYTES", str(64 << 10)))
        # an LL word carries 4 data bytes in 8
        self.slot_bytes = 2 * self.max_bytes
        total = _HEADER + 4 * self.slot_bytes

        from torch.utils.cpp_extension import load_inline

        def build():
            return load_inline("sgl_ll_allreduce", _CPP, cuda_sources=_SRC, functions=["ll_ar"],
                               extra_cuda_cflags=["-O3"], verbose=False)

        # one builder, the other loads the cached module
        self.ext = build() if rank_in_group == 0 else None
        torch.distributed.barrier(group=group)
        if self.ext is None:
            self.ext = build()

        name = [f"/dev/shm/sgl_ll_ar_{os.getpid()}_{time.time_ns()}" if rank_in_group == 0 else None]
        src = torch.distributed.get_process_group_ranks(group)[0]
        torch.distributed.broadcast_object_list(name, src=src, group=group)
        self.path = name[0]
        if rank_in_group == 0:
            with open(self.path, "wb") as f:
                f.truncate(total)
        torch.distributed.barrier(group=group)
        fd = os.open(self.path, os.O_RDWR)
        self.mm = mmap.mmap(fd, total)
        os.close(fd)
        buf = np.frombuffer(self.mm, dtype=np.uint8)
        # the reader first-touches the peer's slots
        peer = 1 - rank_in_group
        buf[_HEADER + peer * 2 * self.slot_bytes: _HEADER + (peer + 1) * 2 * self.slot_bytes] = 0
        torch.distributed.barrier(group=group)
        # one rank at a time: both registering the same pages at once failed
        # now and then with cudaErrorInvalidValue
        for r in range(world_size):
            if r == rank_in_group:
                with torch.cuda.device(device):
                    err = torch.cuda.cudart().cudaHostRegister(buf.ctypes.data, total, 3)  # Portable | Mapped
                    if int(err) != 0:
                        raise RuntimeError(f"cudaHostRegister failed: {int(err)}")
            torch.distributed.barrier(group=group)
        dptr = ctypes.c_uint64()
        cuda = ctypes.CDLL("libcuda.so.1")
        cuda.cuMemHostGetDevicePointer_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
        with torch.cuda.device(device):
            rc = cuda.cuMemHostGetDevicePointer_v2(ctypes.byref(dptr), buf.ctypes.data, 0)
        if rc != 0:
            raise RuntimeError(f"cuMemHostGetDevicePointer failed: {rc}")
        self.base = dptr.value
        self.counter = torch.zeros(1, dtype=torch.int32, device=device)
        self._buf = buf
        torch.distributed.barrier(group=group)
        if rank_in_group == 0:
            os.unlink(self.path)  # both ranks hold the mapping
        logger.info("[AR] LL all-reduce through host memory for bf16 up to %d KiB", self.max_bytes >> 10)

    def should_use(self, t: torch.Tensor) -> bool:
        n = t.numel() * t.element_size()
        return (t.dtype == torch.bfloat16 and t.is_contiguous() and 0 < n <= self.max_bytes
                and t.numel() % 2 == 0)

    def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
        self.ext.ll_ar(t, self.base, self.rank, self.slot_bytes, self.counter)
        return t
