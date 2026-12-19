#!/usr/bin/env python3
"""What the venv's kt-kernel extension (the C++ side, which setup.sh --package does not rebuild) can do for Yuzuri.

Run with the server venv's python, after `import kt_kernel` works:

    <venv>/bin/python tools/check-kt-kernel.py

Prints one line per capability and, for each one the extension lacks, what Yuzuri turns off and what to build.
Exit 0 either way (a lacking capability costs speed or an expert format, not the server); 2 when kt-kernel does
not import.
"""
import mmap
import sys


def main() -> int:
    try:
        import kt_kernel  # noqa: F401
        from kt_kernel.utils.amx import MOEConfig
    except Exception as e:  # noqa: BLE001
        print(f"kt-kernel: does not import in this python ({type(e).__name__}: {e})", file=sys.stderr)
        return 2
    ext = next((getattr(m, "__file__", None) for k, m in sys.modules.items()
                if k.endswith("kt_kernel_ext") and getattr(m, "__file__", None)), None)
    print(f"kt-kernel extension: {ext or 'loaded, file unknown'}")

    # 1. NVFP4 block scales as the checkpoint's e4m3 bytes (GeneralMOEConfig.scale_codes)
    if hasattr(MOEConfig, "scale_codes"):
        print("  NVFP4 scale codes: yes")
    else:
        print("  NVFP4 scale codes: no")
        print("    effect: on an NVFP4 checkpoint the CPU arenas hold the block scales folded with scale_2 into fp32.")
        print("            The CPU experts read those, or one-byte codes the extension makes from them where it reads")
        print("            KT_MXFP4_SCALE_CODES. The hot lend's cuTile slots recover the checkpoint's bytes from the fp32")
        print("            scales, checked against the checkpoint at launch ('block scales recovered' in the log).")
        print("    build:  kt-kernel with GeneralMOEConfig.scale_codes (kvcache-ai/ktransformers#2268),")
        print("            then run setup.sh --package again.")

    # 2. GGUF (LLAMAFILE) experts: a load-time check that every weight type has a CPU kernel
    guard = None
    e8m0_arena = None
    if ext:
        try:
            with open(ext, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                guard = m.find(b"this build has no CPU kernel for the") >= 0
                e8m0_arena = m.find(b"KT_MXFP4_SCALE_ARENA_E8M0") >= 0
        except OSError:
            guard = None
            e8m0_arena = None
    if guard:
        print("  GGUF kernel check at load: yes (a weight type without a CPU kernel stops the load with its name)")
    else:
        print("  GGUF kernel check at load: " + ("no" if guard is False else "unknown (extension file not read)"))
        print("    effect: only GGUF expert checkpoints. A weight type this build has no CPU kernel for (IQ2_S,")
        print("            IQ3_XXS, IQ3_S, IQ4_NL and Q2_0 are missing from builds made for V4.1's types alone) is")
        print("            not caught at load: the server aborts at CUDA graph capture with")
        print("            'terminate called after throwing std::runtime_error'.")
        print("    build:  kt-kernel with those types' kernels in third_party/llamafile and the load check;")
        print("            safetensors checkpoints (bf16, FP8, MXFP4, NVFP4) are not affected.")

    # 3. MXFP4 1-byte E8M0 scale arenas (KT_MXFP4_SCALE_ARENA_E8M0=1)
    if e8m0_arena:
        print("  MXFP4 1-byte E8M0 scale arenas: yes (saves ~68 GB host RAM on 1017-class MXFP4 models)")
    else:
        print("  MXFP4 1-byte E8M0 scale arenas: " + ("no" if e8m0_arena is False else "unknown (extension file not read)"))
        print("    effect: MXFP4 experts keep 4-byte fp32 scale arenas; 2/4-bit packed scale DMA (KT_GPU_STREAM_SCALE_PACK=1)")
        print("            still runs automatically and cuts scale H2D 13.3x, but host RAM is ~68 GB higher on 1017-class models.")
        print("    build:  kt-kernel with patches/kt-kernel-mxfp4-e8m0-arena.patch, then run setup.sh --package again.")

    # 4. GGUF Hybrid CPU+GPU PCIe MoE decode (register_pcie_hybrid)
    import ctypes
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    ext_mod = next((m for k, m in sys.modules.items() if k.endswith("kt_kernel_ext")), None)
    has_gguf_hybrid = ext_mod is not None and hasattr(ext_mod, "register_pcie_hybrid")
    has_fp4_hybrid = ext_mod is not None and hasattr(ext_mod, "register_pcie_fp4_hybrid")
    has_stats = ext_mod is not None and hasattr(ext_mod, "pcie_hybrid_stats")
    if has_gguf_hybrid:
        stats_note = " + pcie_hybrid_stats" if has_stats else ""
        print(f"  GGUF PCIe Hybrid (kt-kernel): yes (register_pcie_hybrid{stats_note})")
    else:
        print("  GGUF PCIe Hybrid (kt-kernel): no")
        print("    effect: single-GPU GGUF CPU experts run on CPU only; GGUF pcie-hybrid is skipped safely.")
        print("    build:  kt-kernel with patches/kt-pcie-hybrid.patch, then run setup.sh --package again.")

    # 5. FP4 Hybrid CPU+GPU PCIe MoE decode (register_pcie_fp4_hybrid + libyuzuri_pcie_fp4.so)
    fp4_so = os.path.normpath(os.path.join(here, "..", "python", "yuzuri", "tree", "srt", "layers", "moe", "libyuzuri_pcie_fp4.so"))
    fp4_so_ok = False
    if os.path.isfile(fp4_so):
        try:
            fp4_lib = ctypes.CDLL(fp4_so)
            fp4_so_ok = hasattr(fp4_lib, "kt_pcie_fp4_hybrid_run")
        except OSError:
            fp4_so_ok = False
    if has_fp4_hybrid:
        print("  FP4 PCIe Hybrid (kt-kernel): yes (register_pcie_fp4_hybrid)")
    else:
        print("  FP4 PCIe Hybrid (kt-kernel): no")
        print("    effect: single-GPU MXFP4/NVFP4 CPU experts run on CPU only even when libyuzuri_pcie_fp4.so is built.")
    print(f"  FP4 PCIe Hybrid CUDA (libyuzuri_pcie_fp4.so): {'yes' if fp4_so_ok else 'no'} ({fp4_so})")
    if not fp4_so_ok:
        print("    build:  run ./setup.sh --package <venv> with nvcc available to compile python/yuzuri/csrc/pcie_fp4_hybrid.cu.")

    # 6. SM120 decode/prefill CUDA kernels (libyuzuri_sm120_decode.so + GPU capability + YUZURI_SM120_DECODE)
    sm120_so = os.path.normpath(os.path.join(here, "..", "python", "yuzuri", "hooks", "libyuzuri_sm120_decode.so"))
    sm120_so_ok = False
    if os.path.isfile(sm120_so):
        try:
            sm120_lib = ctypes.CDLL(sm120_so)
            sm120_so_ok = hasattr(sm120_lib, "launch_mxfp4_ng_lutfree")
        except OSError:
            sm120_so_ok = False
    sm120_env = os.environ.get("YUZURI_SM120_DECODE", "1")
    gpu_cap = "unknown"
    try:
        import torch
        if torch.cuda.is_available():
            c0, c1 = torch.cuda.get_device_capability()
            gpu_cap = f"sm_{c0}{c1}"
    except Exception:
        pass
    print(f"  SM120 CUDA kernels (libyuzuri_sm120_decode.so): {'yes' if sm120_so_ok else 'no'} (gpu={gpu_cap}, YUZURI_SM120_DECODE={sm120_env})")

    # 7. Runtime telemetry verification summary
    if has_stats:
        try:
            st = ext_mod.pcie_hybrid_stats()
            print(f"  PCIe Hybrid runtime stats API: yes (pcie_hybrid_stats() -> {st})")
        except Exception:
            print("  PCIe Hybrid runtime stats API: yes (pcie_hybrid_stats callable inside worker)")
    else:
        print("  PCIe Hybrid runtime stats API: no (check server log for '[kt-pcie-fp4] activated' / '[kt-gguf-hot]')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
