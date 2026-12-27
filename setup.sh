#!/usr/bin/env bash
# Yuzuri as a package on a server already built, its SGLang untouched. Idempotent.
#
#   ./setup.sh --package <the server's venv> [--fetched-from <SGLang tree with llama.cpp's MMQ sources>]
#
# - checks that kt-kernel and the venv's SGLang import with the package attached, without a GPU;
# - installs the tileiras wheel of the venv's own nvcc version;
# - makes, once, the edited copies of six kt-kernel and FlashInfer Python files a launch loads
#   (python/yuzuri/_patched.py; the installed files are not written to), so an edit that does not fit stops here;
# - builds libkv_vmm.so (python/yuzuri/csrc/kv_vmm.c) next to the package's kt_kv_vmm.py;
# - writes yuzuri.pth into the venv (tools/install-pth.py), which does nothing unless serve.py --package starts it.
# - reports what the venv's kt-kernel extension lacks (tools/check-kt-kernel.py): it is not rebuilt here.
set -Eeuo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--package" ]]; then
  venv="$(cd "${2:?usage: setup.sh --package <venv>}" && pwd)"
  py="$venv/bin/python"
  [[ -x "$py" ]] || { echo "no python at $py" >&2; exit 2; }
  # the import, as a launch makes it, on the CPU
  # kt-kernel's own libraries as serve.py gives them: a venv inside a recipe checkout has them in its prebuilt/lib
  libs="$(dirname "$venv")/prebuilt/lib"
  [[ -d "$libs" ]] && export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  if ! CUDA_VISIBLE_DEVICES="" PYTHONPATH="$here/python${PYTHONPATH:+:$PYTHONPATH}" YUZURI_PACKAGE=1 "$py" -c \
       'import kt_kernel, yuzuri._boot, sglang.srt.layers.moe.kt_lend' 2>/tmp/yuzuri-setup-check.$$; then
    tail -50 /tmp/yuzuri-setup-check.$$ >&2; rm -f /tmp/yuzuri-setup-check.$$
    echo "kt-kernel or this venv's SGLang did not import under Yuzuri's package (above); nothing was changed" >&2
    exit 2
  fi
  rm -f /tmp/yuzuri-setup-check.$$
  site="$(ls -d "$venv"/lib/python3.*/site-packages | head -1)"
  loader="$(LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" "$py" -c 'import importlib.util; s=importlib.util.find_spec("kt_kernel.utils.loader"); print(s.origin if s and s.origin else "")' 2>/dev/null || true)"
  [[ -f "$loader" ]] || { echo "kt-kernel not installed in $venv" >&2; exit 2; }
  nvcc_ver="$("$py" -c 'import importlib.metadata as m; print(m.version("nvidia-cuda-nvcc"))' 2>/dev/null || true)"
  have="$("$py" -c 'import importlib.metadata as m; print(m.version("nvidia-cuda-tileiras"))' 2>/dev/null || true)"
  if [[ -n "$nvcc_ver" && "$have" != "$nvcc_ver" ]]; then
    # tileiras compiles FlashInfer's cuTile kernels, which only an NVFP4 checkpoint loads: a venv whose nvcc has no
    # tileiras of its version (13.0 has none) still serves every other format
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "$py" --no-deps "nvidia-cuda-tileiras==$nvcc_ver" || tileiras_missing=1
    else
      "$py" -m pip install --no-deps "nvidia-cuda-tileiras==$nvcc_ver" || tileiras_missing=1
    fi
    [[ -z "${tileiras_missing:-}" ]] || echo "no nvidia-cuda-tileiras $nvcc_ver to install (above): an NVFP4 checkpoint's cuTile kernels will not compile in this venv until nvcc and tileiras have one version; other formats are not affected" >&2
  fi
  # kt-kernel's and FlashInfer's Python files are not written to: a launch makes its copies of six of them with
  # Yuzuri's edits (python/yuzuri/_patched.py). Made here once, so an edit that does not fit this venv stops now
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="$here/python${PYTHONPATH:+:$PYTHONPATH}" YUZURI_PACKAGE=1 "$py" -c '
import importlib.util, yuzuri._boot
from yuzuri import _patched
for name in sorted(_patched.MODULES):
    spec = importlib.util.find_spec(name)
    print(f"{name}: {spec.origin}")'
  # libkv_vmm.so beside the package's kt_kv_vmm.py, where it looks first; built aside and renamed into place, so a
  # running server that has the old library mapped keeps its copy
  src="$here/python/yuzuri/csrc/kv_vmm.c"
  lib="$here/python/yuzuri/tree/srt/layers/moe/libkv_vmm.so"
  if [[ ! -f "$lib" || "$src" -nt "$lib" ]]; then
    inc=""
    # cuda.h: CUDA_HOME, the system toolkit, else the venv's toolkit wheels (nvidia/cu13 for CUDA 13,
    # nvidia/cuda_runtime for CUDA 12); kv_vmm.c uses the driver API only, so either header serves
    for d in ${CUDA_HOME:+"$CUDA_HOME/include"} /usr/local/cuda/include "$site"/nvidia/*/include; do
      [[ -f "$d/cuda.h" ]] && { inc="$d"; break; }
    done
    [[ -n "$inc" ]] || { echo "cuda.h not found. Looked in: ${CUDA_HOME:+$CUDA_HOME/include, }/usr/local/cuda/include, $site/nvidia/*/include." >&2
                         echo "Set CUDA_HOME to a CUDA toolkit, or install the toolkit wheel the venv's torch was built for (nvidia-cuda-runtime)." >&2; exit 2; }
    gcc -O2 -Wall -shared -fPIC "$src" -I"$inc" -l:libcuda.so.1 -o "$lib.new"
    mv "$lib.new" "$lib"
    echo "built $lib"
  fi
  # libyuzuri_ple_pread.so: CUDA-graph-safe host pread helper for NVMe BF16 PLE
  ple_src="$here/python/yuzuri/csrc/ple_nvme_pread.c"
  ple_lib="$here/python/yuzuri/hooks/libyuzuri_ple_pread.so"
  if [[ -f "$ple_src" && ( ! -f "$ple_lib" || "$ple_src" -nt "$ple_lib" ) ]]; then
    gcc -O3 -Wall -shared -fPIC "$ple_src" -o "$ple_lib.new"
    mv "$ple_lib.new" "$ple_lib"
    echo "built $ple_lib"
  fi
  # libyuzuri_mxfp4_bounce.so: OpenMP + AVX2 bounce-buffer copier for streamed MXFP4 prefill
  bounce_src="$here/python/yuzuri/csrc/mxfp4_bounce_copy.c"
  bounce_lib="$here/python/yuzuri/hooks/libyuzuri_mxfp4_bounce.so"
  if [[ -f "$bounce_src" && ( ! -f "$bounce_lib" || "$bounce_src" -nt "$bounce_lib" ) ]]; then
    gcc -O3 -march=native -fopenmp -Wall -shared -fPIC "$bounce_src" -o "$bounce_lib.new"
    mv "$bounce_lib.new" "$bounce_lib"
    echo "built $bounce_lib"
  fi
  # libyuzuri_p11b.so: pinned Koyori core (p11b_v2.cu, p11b_moe.cu, p11b_lora.cu) + Yuzuri KT hot/arena kernels (p12_hot_arena.cu)
  KOYORI_REPO="${KOYORI_REPO:-https://github.com/05yuki/koyori.git}"
  KOYORI_COMMIT="${KOYORI_COMMIT:-d0892d6c140bf3d9ddb3996566412e64f1636f90}"
  p12_core_dir="${KOYORI_DIR:-}"
  if [[ -z "$p12_core_dir" ]]; then
    p12_cache="${YUZURI_CACHE:-$HOME/.cache/yuzuri}/koyori"
    if [[ ! -d "$p12_cache/.git" ]]; then
      mkdir -p "$(dirname "$p12_cache")"
      if ! git clone --quiet --filter=blob:none "$KOYORI_REPO" "$p12_cache"; then
        echo "ERROR: failed to clone Koyori from $KOYORI_REPO (set KOYORI_DIR for offline setup)" >&2
        exit 2
      fi
    fi
    if [[ "$(git -C "$p12_cache" rev-parse HEAD)" != "$KOYORI_COMMIT" ]]; then
      git -C "$p12_cache" fetch --quiet origin "$KOYORI_COMMIT"
      git -C "$p12_cache" checkout --quiet --force "$KOYORI_COMMIT"
    fi
    p12_core_dir="$p12_cache"
  fi
  p12_src1="${p12_core_dir:+$p12_core_dir/csrc/p11b_v2.cu}"
  p12_src2="${p12_core_dir:+$p12_core_dir/csrc/p11b_moe.cu}"
  p12_src3="$here/python/yuzuri/csrc/p12_hot_arena.cu"
  p12_src4="${p12_core_dir:+$p12_core_dir/csrc/p11b_lora.cu}"
  native_src="$p12_core_dir/csrc/p11b.cu"
  pack_src="$here/python/yuzuri/csrc/p11b_pack.cu"
  p12_lib="$here/python/yuzuri/tree/srt/layers/quantization/libyuzuri_p11b.so"
  rebuild=0
  for src in "$p12_src1" "$p12_src2" "$p12_src3" "$p12_src4" "$native_src" "$pack_src" "$p12_core_dir"/csrc/{runtime,split_planes,p11b_common}.cuh; do
    [[ -f "$src" ]] || { echo "Missing Koyori P11B source: $src" >&2; exit 1; }
    if [[ ! -f "$p12_lib" || "$src" -nt "$p12_lib" ]]; then rebuild=1; fi
  done
  if (( rebuild )); then
    nvcc_bin=""
    for c in ${CUDA_HOME:+"$CUDA_HOME/bin/nvcc"} /usr/local/cuda/bin/nvcc "$site"/nvidia/*/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
      [[ -n "$c" && -x "$c" ]] && { nvcc_bin="$c"; break; }
    done
    if [[ -n "$nvcc_bin" ]]; then
      sm_arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ".[:space:]" || true)"
      gencode="${sm_arch:+-arch=sm_${sm_arch}}"
      "$nvcc_bin" -O3 --shared -Xcompiler -fPIC ${gencode:-} -I"$p12_core_dir/csrc" "$p12_src1" "$p12_src2" "$p12_src3" "$p12_src4" "$native_src" "$pack_src" -o "$p12_lib.new"
      mv "$p12_lib.new" "$p12_lib"
      echo "built $p12_lib (${gencode:-default arch}; Koyori @ ${KOYORI_COMMIT:0:7})"
    else
      echo "nvcc not found: skipping $p12_lib (Koyori YUZURI_P12=1 requires nvcc)" >&2
    fi
  fi
  # libyuzuri_sm120_decode.so: CUDA GDP decode/prefill/verify, MXFP8 GEMV, non-gated MXFP4 MoE, fused doorbell
  sm120_src="$here/python/yuzuri/csrc/sm120_decode.cu"
  sm120_lib="$here/python/yuzuri/hooks/libyuzuri_sm120_decode.so"
  if [[ -f "$sm120_src" ]] && [[ ! -f "$sm120_lib" || "$sm120_src" -nt "$sm120_lib" ]]; then
    nvcc_bin=""
    for c in ${CUDA_HOME:+"$CUDA_HOME/bin/nvcc"} /usr/local/cuda/bin/nvcc "$site"/nvidia/*/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
      [[ -n "$c" && -x "$c" ]] && { nvcc_bin="$c"; break; }
    done
    if [[ -n "$nvcc_bin" ]]; then
      sm_arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ".[:space:]" || true)"
      gencode="${sm_arch:+-arch=sm_${sm_arch}}"
      "$nvcc_bin" -O3 --use_fast_math --shared -Xcompiler -fPIC ${gencode:-} "$sm120_src" -o "$sm120_lib.new"
      mv "$sm120_lib.new" "$sm120_lib"
      echo "built $sm120_lib (${gencode:-default arch})"
    fi
  fi
  # libyuzuri_pcie_fp4.so: pure-CUDA PCIe Hybrid FP4 (MXFP4/NVFP4) decode runner
  fp4_src="$here/python/yuzuri/csrc/pcie_fp4_hybrid.cu"
  fp4_lib="$here/python/yuzuri/tree/srt/layers/moe/libyuzuri_pcie_fp4.so"
  if [[ -f "$fp4_src" && ( ! -f "$fp4_lib" || "$fp4_src" -nt "$fp4_lib" ) ]]; then
    nvcc_bin=""
    for c in ${CUDA_HOME:+"$CUDA_HOME/bin/nvcc"} /usr/local/cuda/bin/nvcc "$site"/nvidia/*/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
      [[ -n "$c" && -x "$c" ]] && { nvcc_bin="$c"; break; }
    done
    if [[ -n "$nvcc_bin" ]]; then
      sm_arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ".[:space:]" || true)"
      gencode="${sm_arch:+-arch=sm_${sm_arch}}"
      "$nvcc_bin" -O3 -std=c++17 --shared -Xcompiler -fPIC ${gencode:-} "$fp4_src" -o "$fp4_lib.new"
      mv "$fp4_lib.new" "$fp4_lib"
      echo "built $fp4_lib (${gencode:-default arch})"
    fi
  fi
  # libyuzuri_hc_mix_p11b.so: fused p12 mHC mix CUDA kernel
  hc_src="$here/python/yuzuri/csrc/hc_mix_p12.cu"
  hc_lib="$here/python/yuzuri/hooks/libyuzuri_hc_mix_p11b.so"
  if [[ -f "$hc_src" && ( ! -f "$hc_lib" || "$hc_src" -nt "$hc_lib" || "$p12_core_dir/csrc/split_planes.cuh" -nt "$hc_lib" || "$p12_core_dir/csrc/p11b_common.cuh" -nt "$hc_lib" ) ]]; then
    nvcc_bin=""
    for c in ${CUDA_HOME:+"$CUDA_HOME/bin/nvcc"} /usr/local/cuda/bin/nvcc "$site"/nvidia/*/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
      [[ -n "$c" && -x "$c" ]] && { nvcc_bin="$c"; break; }
    done
    if [[ -n "$nvcc_bin" ]]; then
      sm_arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ".[:space:]" || true)"
      gencode="${sm_arch:+-arch=sm_${sm_arch}}"
      "$nvcc_bin" -O3 --shared -Xcompiler -fPIC ${gencode:-} -I"$p12_core_dir/csrc" "$hc_src" -o "$hc_lib.new"
      mv "$hc_lib.new" "$hc_lib"
      echo "built $hc_lib (${gencode:-default arch})"
    fi
  fi
  "$py" "$here/tools/install-pth.py" "$venv" "${@:3}"
  # the C++ side of kt-kernel is the server's own build: say what it lacks, and what that turns off
  CUDA_VISIBLE_DEVICES="" "$py" "$here/tools/check-kt-kernel.py" || true
  echo "yuzuri ready on $venv: tools/serve.py --package --venv $venv --config-dir <model dir>"
  exit 0
fi
echo "usage: setup.sh --package <the server's venv> [--fetched-from <SGLang tree with llama.cpp's MMQ sources>]" >&2
exit 2
