# Yuzuri: details

What the [README](../README.md) leaves out: how the package sits in SGLang, `p12` lossless BF16 packing, each
mechanism, multi-model parking, benchmark methodology, tested SGLang commits, and diagnostics.

## The package

`python/yuzuri/` is loaded by `yuzuri.pth` in the venv, in every Python process there (SGLang's spawned schedulers
too).
It does nothing unless `YUZURI_PACKAGE=1`, which `serve.py --package` sets.

- `tree/` holds Yuzuri's own modules, by the path they take inside the `sglang` package; `manifest.json` lists them.
- No SGLang module is replaced. `hooks/` wraps SGLang's functions once their module has loaded.
- Each hook checks what it attaches to: the function's parameters, and the calls inside it the hook relies on.
- A function that gained or moved parameters still takes the hook.
  The hook is bound to the names it works with and the others pass through.
- A function that is gone, or lost a name the hook works with, is handled by what the hook is for
  (`python/yuzuri/_features.py`).
  A hook that only makes the server faster or lighter stays off: it takes back what it had put in and the launch goes on.
  A hook the output depends on stops the launch with the function's name.
- A function that already uses what the hook brings keeps its own: that SGLang carries the same mechanism as a
  patch (the DeepSeek-V4.1 recipe's tree does).
  The hook stays off there and the log names it once.
  The same holds for a module the tree already has under one of Yuzuri's names.
- Your own patches elsewhere in SGLang are left as they are.
- Once the model has loaded, the server log lists every hook under `[yuzuri-features]`.
  `on` is Yuzuri's hook, `tree` is the tree's own mechanism, `off` names the reason, `gone` is a needed hook whose
  SGLang module is not in the tree, `idle` attaches to a module this model never loaded.
  The same table is written to `hooks-<pid>.json` beside `manifest.json` in the run directory.
  Each line carries the legacy patch name from the earlier standalone DeepSeek-V4.1 tree so the two can be read side by side.
  `PYTHONPATH=python python3 -m yuzuri._features` prints the whole table.
- `manifest.json` records the SGLang commit the hooks were checked on (`sglang_checked`). Nothing compares it.
- `csrc/kv_vmm.c` is the KV library (`libkv_vmm.so`), built by `setup.sh --package` next to `kt_kv_vmm.py`.
- `csrc/p12_hot_arena.cu` holds Yuzuri's KT hot-lend and `P12B` arena CUDA kernels, compiled together with the pinned
  [LLM-Fold12](https://github.com/05yuki/LLM-Fold12) core (`csrc/p12_v2.cu`, `csrc/p12_moe.cu`) into `libyuzuri_p12.so`
  by `setup.sh --package` next to `p12_runtime.py` whenever `nvcc` is available.

### Install mechanics and undo

- **No in-place edits.** Six kt-kernel and FlashInfer Python files need Yuzuri's edits (`patches/`). A launch makes
  edited copies under `~/.cache/yuzuri` (`YUZURI_CACHE`) and loads those. An edit that does not fit stops `setup.sh`
  and any launch, naming the line it looked for.
- **kt-kernel C++ extension.** Not rebuilt by `setup.sh`. `tools/check-kt-kernel.py` reports what the installed build
  lacks (such as NVFP4 one-byte scale codes for CPU decode or GGUF weight types) and what Yuzuri turns off for it.
- **Reusing an older standalone venv.** If you reuse a venv from the standalone tree
  [deepseek-v4.1-flash-1017-ktransformers](https://github.com/05yuki/deepseek-v4.1-flash-1017-ktransformers)
  (tag `2026-11-05-0936`), its SGLang already carries mechanisms Yuzuri brings itself; put an unpatched SGLang checkout
  ahead of it (`PYTHONPATH=<sglang checkout>/python`) for `setup.sh` and for the launch.
- **Undo.** `yuzuri.pth` is the only file written into the venv and is inert unless started through
  `tools/serve.py --package`. Run `tools/install-pth.py <venv> --remove` to remove it, optionally
  `pip uninstall nvidia-cuda-tileiras`, and delete `~/.cache/yuzuri`. If the Yuzuri checkout is moved or deleted, the
  venv starts cleanly without Yuzuri.

## What is sized, and when

| | from | when |
|---|---|---|
| context and KV pool | the model's config (`max_position_embeddings`) | the launch, never cut |
| the pool's rows on the card | the memory free after the weights | after the first decode, and before each prompt |
| resident hot experts | the minimum, one a layer | the launch |
| lent hot experts | the pool's free pages and free driver VRAM | every lend, following the routing |
| prefill chunk | the memory free at that moment | every request |
| the chunk ceiling SGLang sizes its buffers by | what a window on these cards held in an earlier launch | the launch |
| CPU threads | the cores of each rank's NUMA node | the launch |
| memory fraction | 1.0, pages mapped as used | fixed |

`tools/plan-launch.py` prints the arithmetic: VRAM, CUDA graphs, weights, KV a token, the hot slot size.
It decides the resident hot count and the threads, and nothing else.

## The mechanisms

**Prefill lend** (`kt_lend.py`).
During a streamed prefill the decoder layers' dense weights give their memory to the prefill's scratch.
That scratch is the streamer's slots and inputs and the kernel workspace.
Outside prefill the scratch holds no memory: its addresses stay and its pages are released.
They come back layer by layer, at the same addresses, just before each layer runs.
The addresses stay, so the decode CUDA graphs stay valid
([torch_memory_saver](https://github.com/fzyzcjy/torch_memory_saver)).
Each layer streams back from a pinned host copy.
Both phase changes wait for the GPU work still reading the weights.
The prefill's output is bit-identical to a plain server's at the same chunk.

**KV pool on remappable memory** (`kt_kv_vmm.py`, `libkv_vmm.so`).
The pool's physical pages can be unmapped and mapped again while the addresses stay.
Pages are mapped as they are used, so a pool made at the model's context costs only what is used.

**KV loan and plan** (`kt_kv_prefill_lend.py`, `kt_prefill_plan.py`).
A prefill window lends the pool's free pages to the prefill.
Pages in use are never lent, and the pool never shrinks.
Each request's chunk is planned from the free memory a window would start with (`kt_ledger.py`).
The plan's cost a row is measured from the first window after a launch, so that window runs at a small chunk.
After it, a chunk may grow to twice the largest window run so far, this launch's or an earlier one's of the same
setup (the lend's records in the cache directory).
The chunk ceiling SGLang sizes some buffers by at startup (the sliding-window and linear-attention pools, DeepSeek V4's
hyper-connection buffers) is the most rows a window on these cards had room for in an earlier launch.
A launch with no record yet takes 36,864.
Every streamed kernel call runs over blocks of 8,192 rows, so the CUTLASS workspaces do not grow with the ceiling.
A long prompt takes fewer, larger chunks, and each chunk streams the experts to the GPU once.
A hybrid model's sliding-window pool is sized for the largest planned chunk and lent outside prefill too.

**Hot lend** (`kt_kv_hot_lend.py`).
Outside prefill, free KV pool pages and free card VRAM hold more experts a layer on the GPU, and their routes go to the GPU.
Every expert has a slot in address space; how many hold memory follows the free memory at each lend.
Every 32 decode steps, outside the CUDA graph, each layer swaps up to 16 of its slots for experts routed more often.
The copies come straight from kt-kernel's expert memory, on a side stream.
Every slot is given back when a prefill starts or the pool needs its pages.
A lent expert runs in the GPU kernel instead of kt-kernel's, so decode differs from the CPU's by rounding.
The slot formats: bf16 (`p12` by default when `libyuzuri_p12.so` is built), NVFP4 on cuTile (ModelOpt and
compressed-tensors names), MXFP4 on Marlin, non-gated MXFP4 (`ReLU²` / softcap), and GGUF rows.
When `KT_KV_HOT_LEND=1` and the checkpoint uses a capable backend (`BF16`, `FP8`, `MXFP4`, `NVFP4`, `LLAMAFILE`),
`tools/serve.py` defaults to `--kt-num-gpu-experts 0` (zero fixed resident experts) so every GPU expert slot is managed
dynamically from free KV pages and VRAM without permanently pinning resident weights. Profiles marked `no_hot` always
keep `hot = 0`, and an explicit `--hot N` flag overrides the default.

**Host KV** (`kt_kv_vmm.py`).
The pool is made at the model's context in host memory, mapped into the GPU's address space.
Its first rows move to the card as the free memory allows:

- after the first decode, every row the room holds;
- when a prompt is planned, the rows its prefill will write, in what the plan's chunks leave (inside a window too:
  prompts back to back are planned before the last one's window closes);
- after each prompt, the rows the requests hold plus 8,192 tokens.

The room keeps the smallest prefill window free.
A row past the card's share is read and written in host memory, over PCIe.
The allocator hands out the lowest pages first, so requests fill the card's part before host memory.
The loans and the hot lend take card pages only.

**Streamed prefill** (`kt_stream_prefill*.py`).
A prompt above 512 tokens runs every expert on the GPU, in groups copied from kt-kernel's pinned arenas.
The groups are the checkpoint's bytes: bf16, NVFP4 with its e4m3 block scales, MXFP4 (gated and non-gated), GGUF rows.
NVFP4 groups run on FlashInfer's cuTile MoE at the checkpoint's precision.
For non-gated MXFP4 checkpoints (`kt_stream_prefill_mxfp4_ng.py`), `host_banks` indexes logical expert IDs directly
under `KT_KV_HOT_LEND=1` (matching both `--hot 0` and `--hot N`) and accumulates routed outputs deterministically via
`add_routes`.

## Lossless 12-bit BF16 (`p12`)

`p12` (`p12_runtime.py`, `hooks/p12_linear.py`, `hooks/p12_moe.py`, `hooks/lora_kt.py`, `kt_kv_hot_lend.py`) builds
`libyuzuri_p12.so` from pinned [LLM-Fold12](https://github.com/05yuki/LLM-Fold12) (`csrc/p12_v2.cu`, `csrc/p12_moe.cu`,
`csrc/p12_lora.cu`) together with Yuzuri's KT hot-lend and CPU-arena kernels (`python/yuzuri/csrc/p12_hot_arena.cu`).
All variants perform bit-exact zero-normalized BF16 packing (`-0.0` maps to `+0.0`). **Format note:** `p12_lora` and
dynamic `hot-lend` slots use `LLM-Fold12`'s per-tensor Top-15 non-contiguous exponent LUT (`p12-lut`), while static dense
weights (`hooks/p12_linear.py`) use a contiguous `base..base+14` 15-exponent window + CSR escapes, and CPU arenas use the
64-byte-header `P12B` layout — these wire layouts are documented side by side in [LLM-Fold12 `FORMAT.md`](https://github.com/05yuki/LLM-Fold12/blob/main/FORMAT.md) and are not byte-interchangeable with one another.

### Format

A BF16 value has 1 sign bit, 8 exponent bits, and 7 mantissa bits (16 bits). Because nearly all non-zero weights in a
neural-network matrix concentrate in 15 exponent values, `p12` splits each matrix into:

- **`sm`** (`uint8 [rows, cols]`): sign bit (bit 7) + 7-bit mantissa (bits 0..6) — 8 bits per element.
- **`ex`** (`uint8 [rows, cols // 2]`): two packed 4-bit exponent codes per byte — 4 bits per element (`0..14` map to
  an exponent, `15` marks zero or an escaped value).
- **Sparse escapes** (~0.01%–0.03% of elements): exact BF16 values for any non-zero weight whose exponent falls outside
  the 15 encoded exponents.
  - Static weights (`hooks/p12_linear.py`, `hooks/p12_moe.py`) pick the densest contiguous 15-exponent window
    `base..base+14` and store escapes in CSR (`rowptr`, `ecol`, `ev`).
  - Dynamic BF16 `hot-lend` slots (`kt_kv_hot_lend.py`) pick each matrix's **top-15 most frequent exponents** into a
    16-byte LUT (`luts`), handling bimodal exponent distributions cleanly, and pack each expert asynchronously on GPU
    with zero host sync into a self-contained VMM slot blob plus a per-layer escape ring buffer (`esc_ring`) that
    compacts atomically when stale entries accumulate.

Total storage is ~12 bits/weight (~25% smaller than BF16) with bit-exact reconstruction (`-0.0` normalizes to `+0.0`).

### Paths and interactions

- **Dense linears and `lm_head`** (`hooks/p12_linear.py`): hooks `UnquantizedLinearMethod` and
  `LogitsProcessor._compute_lm_head`. Packs 2D CUDA BF16 weights on GPU in memory-bounded row chunks after loading,
  frees the original BF16 tensor, and registers `p12_sm`/`p12_ex` as `nn.Parameter` so `prefill-lend` lends and
  restores them automatically. Automatically skips small matrices (`< SGLANG_P12_MIN_ELEMS`, default 131,072), tied
  embeddings, `enable_fp32_lm_head`, and any child weight read directly as `.weight` by a custom runtime method.
- **BF16 hot-lend expert slots** (`kt_kv_hot_lend.py`): when `KT_KV_HOT_P12` is active (default when `libyuzuri_p12.so`
  is built), BF16 experts copied from kt-kernel's arenas are staged and packed into `p12` VMM slots on GPU on the side
  stream, allowing ~1/3 more BF16 experts to fit in the same lent VRAM. Decode runs the CUDA-graph-safe fused 2-kernel
  MoE GEMV (`p12_moe_hot_fwd_bf16`: `w13` + SwiGLU/GeGLU then `w2` + top-k weighted reduction).
- **Unified `P12B` CPU expert arenas & streamed prefill** (`kt_stream_prefill_bf16.py`, `kt_kv_hot_lend.py`, `csrc/p12_moe.cu`): when `KT_BF16_P12_ARENA=1` (set in `FORMAT_ENV["BF16"]` by `tools/auto_profile.py`), kt-kernel packs each CPU expert matrix into a 64-byte `P12B` header (`sm`, 32-elem SIMD `ex`, inline escapes) inside its `memfd` arenas (~0.76× host RAM, zero duplicate host cache). Both AVX2 CPU decode and zero-copy GPU DMA (`p12_unpack_arena_mat_bf16`, CUDA-Graph-safe) read the same arena directly; rare experts exceeding the inline escape cap (`HAS_EXTRA_ESC`) are patched bit-exact on GPU via sparse `(idx, val)` diffs (~156–380 KB VRAM).
- **Standalone GPU BF16 MoE** (`hooks/p12_moe.py`): packs 3D GPU BF16 MoE weights when not managed by `hot-lend`.
- **GDN fused `in_proj` & `hc_mix` Split-K** (`hooks/p12_linear.py`, `hooks/hc_mix_m1.py`): packs GDN fused input projections (`in_proj_qkvz`) losslessly under `p12_linear`, and runs Split-K `hc_mix` kernels for `M=1..4` decode batches.
- **Decode vs prefill**:
  - `M <= SGLANG_P12_GEMV_MAX_M` (default `16`): fused CUDA GEMV / MoE GEMV decodes exact BF16 in registers and
    accumulates in FP32, transferring 25% fewer bytes from VRAM.
  - `M > 16`: unpacks into a bounded scratch buffer (allocated inside `kt_lend.scratch_region()` during prefill so it
    holds 0 physical VRAM during decode, and chunked for large matrices such as `lm_head`) and calls cuBLAS BF16 GEMM.

### Measured memory savings

P12B reduced host RAM use by 14.2 GiB on Qwen3.5-35B-A3B and 48.6 GiB on Flash-Next (241 GB).
On the latter, 131K prefill throughput increased by 34.0%.

### Build and switches

- Built automatically by `setup.sh --package` into `python/yuzuri/tree/srt/layers/quantization/libyuzuri_p12.so` when
  `nvcc` is present (override library path with `YUZURI_P12_LIB`).
- Active by default on BF16 checkpoints whenever `libyuzuri_p12.so` is present.
- Global off: `YUZURI_P12=0` or `serve.py ... --without p12-bf16`.
- **Bit-exact `p12 LoRA` decode fast path** (`hooks/lora_kt.py`, `csrc/p12_lora.cu`): when `KT_P12_LORA=1`, BF16 LoRA `A` and `B` pools are packed in place into static `p12-lut` buffers (`B^T` coalesced layout, fixed `max_esc` CSR escape budget) for `M <= 8` decode steps. Works inside captured `bs=1..4` CUDA graphs and under `YUZURI_PARK=1`.
- **Per-path overrides**: `SGLANG_P12_LINEAR=0|1`, `SGLANG_P12_MOE=0|1`, `KT_KV_HOT_P12=0|1`, `KT_BF16_P12_ARENA=0|1`, `KT_P12_LORA=0|1`.
- Tuning: `SGLANG_P12_GEMV_MAX_M` (`16`), `SGLANG_P12_MIN_ELEMS` (`131072`), `SGLANG_P12_SKIP_LM_HEAD` (`0`),
  `KT_KV_HOT_P12_RING_CAP` (`524288`).

## Single-GPU PCIe Hybrid decode (`pcie-hybrid`)

On single-GPU (`TP=1`) launches, `KT_PCIE_HYBRID=1` (on by default; `--without pcie-hybrid` or `KT_PCIE_HYBRID=0`
disables it) overlaps CPU expert decode with asynchronous H2D PCIe transfers and GPU execution so the GPU helps finish
routed CPU experts instead of waiting idle:

- **GGUF (`LLAMAFILE`)** (`kt_gguf_hot.py`, `kt_gguf_moe_multi.cu`): registers `kt_kernel_ext.register_pcie_hybrid` on
  layer 0 even when `--kt-num-gpu-experts 0`, activating after CUDA graph capture with an online bandit selecting the
  GPU expert count per decode step.
- **MXFP4 / NVFP4** (`kt_ep_methods.py`, `csrc/pcie_fp4_hybrid.cu`, `libyuzuri_pcie_fp4.so`): built automatically by
  `setup.sh --package` when `nvcc` is available and registered via `kt_kernel_ext.register_pcie_fp4_hybrid` for gated
  SiLU/GELU FP4 MoE layers (non-gated activations are skipped). Uses double-buffered staging synchronized by per-buffer
  `ev_compute_done` events so multi-expert jobs never overwrite an in-flight buffer.
- **Diagnostics** (`tools/check-kt-kernel.py`): independently reports GGUF PCIe Hybrid (`register_pcie_hybrid`),
  FP4 PCIe Hybrid (`register_pcie_fp4_hybrid`), `libyuzuri_pcie_fp4.so`, `libyuzuri_sm120_decode.so`, and
  `pcie_hybrid_stats()` runtime counters.

## SM120 decode kernels (`sm120_decode`)

`hooks/sm120_decode.py` (`libyuzuri_sm120_decode.so`, built by `setup.sh --package` on SM120+) provides native SM120
FP8 GEMV and non-gated MXFP4 decode/grouped-MM kernels:

- Selected automatically from checkpoint layout and GPU compute capability (`>= sm_120`), without model-name branches
  in `tools/auto_profile.py`.
- `YUZURI_SM120_DECODE=0` disables the hook independently; non-SM120 GPUs skip loading cleanly.

## NVFP4 on cuTile

`kt_cutile_nvfp4.py` runs a layer's NVFP4 GPU experts on FlashInfer's cuTile MoE from the checkpoint's bytes.

- W4A4 when the checkpoint stores activation scales, W4A16 when it does not.
- Stored activation scales that are all exactly 1.0 are read as none: W4A16.
- `setup.sh` patches FlashInfer's cuTile FP4 MoE: row-major block scales, negative expert ids skipped, split-K for
  few-row GEMMs, and the K tile that pads K least.
  The scale and expert-id parts are [flashinfer-ai/flashinfer#9129](https://github.com/flashinfer-ai/flashinfer/pull/9129).
- cuTile compiles with the `tileiras` wheel of the venv's own `nvcc` version, which `setup.sh` installs. The first
  launch of an NVFP4 model compiles the cuTile kernels.
- `KT_CUTILE_NVFP4=0` gives the layers back to SGLang's own NVFP4 method.
- `KT_EXPERT_SHM_HUGEPAGE=1` (opt-in) applies `MADV_HUGEPAGE` / `MADV_COLLAPSE` to NVFP4 shared-memory expert arenas (`kt_stream_prefill_nvfp4.py`) to reduce host TLB misses during streamed prefill.

## Persistent sparse-KV memory (`YUZURI_MEMT`)

Opt-in (`YUZURI_MEMT=1`, off by default). Stores snapshots under `YUZURI_MEMORY_STORE_ROOT` (default `/srv/memt_store`).

- **Structure-driven backend auto-detection** (`python/yuzuri/memt/backends.py`, `resolve_memt_backend`): inspects the live `token_to_kv_pool`, `req_to_token_pool`, and `model_config` rather than hardcoding model names, deriving `arch_signature`, `block_size`, `eos_token_id`, quantization mode, and layer geometry from the loaded model. Additional backends can be registered via `register_memt_backend`:
  - `Dsv4CompressedMLABackend`: activates when the pool owns compressed MLA source layers and indexer pools (`kv_pools` + `index_pools`, e.g. DeepSeek-V4.1-Flash). Captures pre-RoPE BF16 latents for `sources_by_ratio` layers, quantizes to per-slot symmetric int8 (~1.4 MB per `M=1,040`-token snapshot on 4 source layers), re-rotates with the model's own `freqs_cis` on mount, regenerates FP4 indexer keys via `indexer.index_keys()`, and zero-initializes the trailing SWA window via `set_key_buffer_fused` (+ `swa_valid_from`).
  - `QsaGdnBackend`: activates when a `mamba_pool` or QSA compressed-K pool is present (e.g. Qwen4Exp / Flash-Next). Saves 36-layer GDN int8 recurrent state + PLE short-conv/ngram state + 12-layer pre-RoPE sparse QSA KV (`block_size=4`).
  - `StandardMHABackend`: activates for any standard MHA/GQA model exposing `k_buffer`/`v_buffer`. Captures and inverse-rotates K/V across all layers using the model's own rotary cache, gathers/slices TP shards automatically, and stores `mha_sparse_kv.safetensors`.
- **Eviction and integrity** (`format.py`, `store.py`): 4-lane eviction (`sink` / `recent` / non-decaying `pinned_terms` capped at <=25% with permanent/event tiers and same-term refresh / `salient` top-k) preserving ascending original block order, atomic directory swap with `fsync`, and fail-closed SHA-256 self-hash verification on manifest and tensor files.
- **HTTP wire contract and isolation** (`hooks/memt.py`, `wire.py`): `POST /v1/memory/commit` streams chunked prefills into a snapshot (optionally chained on `parent_snapshot_path`); `/v1/chat/completions` mounts read-only snapshots via `extra_body.memory` / `memory` or `X-Yuzuri-Memory-*` headers and sets `req.skip_radix_cache_insert = True` so mounted prefixes never pollute the shared RadixCache or HiCache.

## Dynamic dense LoRA under kt-kernel (`lora_kt`)

`hooks/lora_kt.py` enables SGLang's dynamic LoRA path (`--enable-lora --lora-paths`) alongside `--kt-weight-path` and `p12_linear`:

- Works transparently over `p12_linear`-packed BF16 base weights (LoRA deltas add onto the `p12` linear output without unpacking base weights).
- Supports **DeepSeek-V4.1 Dense-LoRA**: hooks `DeepseekV4AttnBackend.enter_late_layer_tail` / `exit_late_layer_tail` so LoRA `batch_info` rebinds cleanly to the pruned `LateLayerTail` row count (`SWA_WINDOW` rows from `late_layer_start=20` onward) on long prefills (`>128` tokens), suppressing `return_logprob` pruning mismatches and restoring full-batch metadata on exit.
- **Bit-exact `p12 LoRA` decode fast path (`KT_P12_LORA=1`)**: pre-allocates static CUDA-graph-safe `p12-lut` buffers on `set_lora_info` and packs BF16 LoRA `A`/`B` weights in place on `load_lora_weight_to_buffer`, cutting 40-layer SM120 LoRA decode overhead by ~1.60× (`0.00000` max error vs BF16) for `M <= 8` while falling back to SGLang's native `csgmv` / `sgmm` for `M > 8` or prefill. Fully compatible with `YUZURI_PARK=1` and mixed LoRA ON/OFF multi-stream decode.
- Automatically normalizes HuggingFace 2-way split GDN adapters (`in_proj_qkv` + `in_proj_z`, or either alone) into SGLang's fused 4-slice `in_proj_qkvz` layout, and honors PEFT `use_rslora=true` (`lora_alpha / sqrt(r)`).
- Omit `--lora-target-modules` when using `in_proj_qkvz` or `out_proj` so `lora_kt` infers all target modules from the adapter safetensors.
- Fail-closed guard: rejects adapters containing `mlp.experts.*` under `--kt-weight-path`, since routed experts reside in kt-kernel CPU arenas and GPU hot slots rather than SGLang dense linear layers.

## Streaming tool-call termination (`qwen3_coder_tool_end`)

`hooks/qwen3_coder_tool_end.py` patches SGLang's Qwen3-Coder streaming tool-call parser so a tool call that closes directly with `</tool_call>` (omitting an intermediate `</parameter>` or `</function>` tag) flushes and completes cleanly instead of dropping the call.

## Serving a model

`tools/serve.py` builds the launch from the host and the checkpoint and starts SGLang:

```sh
tools/serve.py --package --venv <the server's venv> --config-dir <model dir> \
               [--experts DIR | --gguf DIR] [--tp 1|2] [--context T] [--features A,B | --without C] \
               [--dry-run] [--background]
```

- The SGLang served is the one installed in the venv; `--sglang <checkout>` serves another tree instead.
- `--recipe <checkout>` adds the recipe's `prebuilt/lib`, its toolkit wheels and its cache directory.
- `--list-features` prints the features, what each needs and what is always on.
- A feature off has its switches set to their off values over the profile's; `--env` still overrides both.
- `--profile auto`, the default, builds the profile from the checkpoint (`auto_profile.py`): the experts' format
  from one expert's tensor dtypes and scale names, the GPU MoE runner for it, the linear-attention slots when the
  model has linear layers, and the streamed group size. A GGUF pack's dense weights are the exception: their tensor
  names follow the converter, and two layouts are known (`kt_gguf_dense_*.py`).
- The repository keeps no profile of a named model.
- `tools/profile-from-launch.py --pid <launch_server pid>` writes a JSON from a launch running on your own machine,
  with every path and sized value as a placeholder; `--profile FILE.json` launches from it.
- `--hot`, `--chunk` and `--threads` override the plan for an experiment.
- The server log and a manifest (command, environment, plan, package versions) go to `--log-dir/<timestamp>/`.

A hot-expert placement file (`--placement`) chooses the resident experts.
Without one the loader's trivial placement serves.
Expert placement can shift NLL by about 0.01 nats/token. Hold placement and hot count fixed when testing numerical parity.

## Concurrent requests

`--max-running-requests N` limits the number of active requests for one model. The default is `auto`. When host KV (`kv-vmm` + `host-kv`) and multi-graph / Mamba slot offload are active, `auto` selects 4 concurrent requests by default (stepping down only if the card's total dynamic room cannot hold the active restore footprint of one `bs=N` decode graph plus active linear-attention states), since idle graphs and extra state slots are offloaded to host RAM and `kt_prefill_plan` dynamically sizes prefill chunks to live VRAM. When host KV or graph offload is disabled, it falls back to the static VRAM headroom budget (full-context KV fit, extra states and decode CUDA graphs within 15% of spare VRAM with at least 2 GiB left). Pass an explicit integer to override.
For example, with a limit of four, a new prompt can join three decoding streams if there is enough capacity.
The scheduler can pause the three streams, prefill the fourth prompt, then decode all four together.
If all slots are occupied, another prompt normally waits for a slot to open.

### Why prefill takes priority

The goal is to finish a group of requests quickly while keeping aggregate generation throughput high.
Prefill needs scratch space for streamed experts and kernel workspaces.
Decode benefits from keeping frequently selected experts in VRAM.
Switching between these layouts can require remapping pages and copying weights.

SGLang normally selects an eligible prefill batch before a decode batch.
Completed prefills join the running batch. Decode can proceed whenever no prefill can be scheduled,
even if requests remain queued. Admission depends on request slots, token budgets and available memory.
This description assumes separate prefill and decode batches. Mixed chunks or a nonzero prefill/decode interval
can change the order on engines that support those options.

Yuzuri sizes prefill chunks and manages the memory shared between phases.
Consecutive streamed forwards can keep the same prefill window open across requests.
A short non-streamed extend can close that window even during a sequence of prefills.
Hot slots can shrink as requests claim KV pages. Refilling them can be deferred to avoid paying for a refill
immediately before the next prompt. The scheduler does not wait for every hot slot to return before decoding.

### Choosing the request limit

Increasing the limit can affect a single request too.
Unless overridden, `serve.py` requests decode CUDA graph sizes from 1 through `N` when `N > 1`
to avoid computing padded expert rows. Capturing more graphs can cost startup time and memory.
When `KT_MULTI_GRAPH_OFFLOAD=1` (default) and `torch_memory_saver` is active, Yuzuri isolates `bs >= 2`
decode graphs in a separate pauseable pool and offloads them to CPU while traffic is single-request,
resuming on demand when concurrent decode arrives.
For linear-attention models, the launcher scales the profile's state slots with `N` unless `--mamba-slots` is set;
with `KT_MAMBA_SLOT_OFFLOAD=1` (default) under `kt_kv_vmm`, unused tail slots above `KT_MAMBA_BASE_SLOTS` (8)
are offloaded to pinned NUMA host RAM (RadixCache checkpoints on tail slots stay in host RAM), only the 2 MiB
chunks touched by currently active tail slots are promoted on demand, and idle tail chunks are automatically
demoted back to host RAM when requests finish, keeping single-request hot expert slots and prefill room intact.
The KV pool is shared across active sequences. A full-context pool does not promise `N` simultaneous full-length sequences.

## Several models on the same cards

Servers take turns on the GPUs: the requested model runs on all cards and sockets while the others wait in host memory
with their sessions and prefix caches intact.

```sh
yuzuri/tools/front.py --port 8000 --serve-arg "--package --venv <the server's venv> --tp 2" \
    --model <checkpoint dir A> --model <checkpoint dir B>
```

- The front starts one server at a time and parks each before starting the next.
- Incoming OpenAI-compatible requests name their model. When the target model is parked, the front lets in-flight
  requests finish, parks the active server, and resumes the target while preserving request order.
- A parked server keeps its prefix cache: previously seen prompts are not recomputed after resume.
- Switching between Flash-Next NVFP4 and Gemma 4 26B on two 16 GB cards adds ~2 s to TTFT (park 0.8–1.1 s, resume
  0.4 s). The first park of a server takes longer while it allocates pinned host buffers once.
- A parked server leaves 1.0–1.9 GiB on a card (CUDA context, kernels, library workspaces).
- Host RAM determines which models coexist, as every server keeps its experts in RAM while parked; launching beside
  other servers that exceed host RAM stops with the numbers.
- `--model` also accepts per-model `serve.py` arguments after the directory, or a custom launcher such as `serve.sh` (preserving launcher arguments via `YUZURI_SERVE_ARGS`; see `tools/front.py --help`).
  `--backend <url>` puts the front in front of manually launched servers started with `YUZURI_PARK=1`.
- **LoRA & MEMT routing and pool parking:** `front.py` discovers each backend's loaded LoRA adapter names for `/v1/models` and routes `/v1/chat/completions` and `/v1/memory/commit` requests to the owning backend. `hooks/park.py` parks and resumes LoRA weight pools (including `KT_P12_LORA=1` static buffers) alongside model weights and wraps `Scheduler.handle_rpc_request` so `yuzuri_park` / `yuzuri_resume` work on SGLang versions that enforce `RPC_METHODS` allowlists.
- A server started with `YUZURI_PARK=1` parks and resumes via `POST /yuzuri/park` and `/yuzuri/resume`, returning HTTP
  503 while parked.

## Variables the tools set

A user sets none of these: `serve.py` fills them from the profile and the plan.
[env.md](env.md) lists variables read directly by Python. Its defaults are code fallbacks.
The BF16 profile in `tools/auto_profile.py` sets `KT_BF16_P12_ARENA=1` for kt-kernel and
`KT_BF16_HYBRID_PREFILL=1` for hybrid prefill.

- `KT_PREFILL_LEND=1`, `KT_PREFILL_LEND_HINT` (the measured chunk's file).
- `KT_KV_VMM=1`, `KT_KV_VMM_LIB` (the built `libkv_vmm.so`).
- `KT_KV_HOT_LEND=1`, `KT_KV_HOT_EXTRA=auto`, `KT_KV_HOT_DYNAMIC_SLOTS=1`, `KT_KV_HOT_DYNAMIC_RESIDENT=1`,
  `KT_KV_HOT_SPARE_FLOOR_MB` (1,024). No free pages are kept aside for new requests: an allocation that needs
  pages the hot slots took gets back those pages and no more (`KT_KV_HOT_PARTIAL=0` gives the whole lend back
  instead, and `KT_KV_HOT_RESERVE` then sets the tokens kept free; a GGUF pack, whose slots are per rank,
  runs that way).
- `KT_GPU_STREAM_PREFILL=auto`: the prompt length the streamed prefill starts from is measured (where a window's
  fixed cost, timed at the first launch, meets the resident path's cost a token, read from the prompts the server is
  given) and carried to the next launch; a number sets it, `0` turns streaming off.
- `KT_GPU_STREAM_DROP_CACHE` (the model directory: its page cache dropped before the host KV is made).
- `SGLANG_UNBALANCED_LOAD_TIMEOUT_S` (1,800: a rank pinning its experts can take minutes longer than the other).
- Diagnosis only: `KT_PREFILL_LEND_DEBUG=1`, `KT_HOST_KV_DEBUG=1`, `KT_PREFILL_PLAN_DEBUG=1`,
  `KT_KV_HOT_CHECK=<n>` (a lent layer's output against the CPU's every n eager calls).

## Benchmark methodology

Details for the [README Results](../README.md#results) table:

- **Decode:** 1,024 tokens after a 384-token prompt, timed first token to last, over 5 Japanese prose prompts
  (`tools/nll-text/`, temperature 1.0, top-p 0.95, ignore EOS); the first is discarded and the median of the remaining
  four is reported.
- **35K prefill:** second of two distinct 35,000-token prompts (tok/s).
- **131K prefill & long decode:** 131,072-token prompt followed by 1,024 greedy decode tokens in one request.
- **NLL:** mean over 24 public-domain pieces (`tools/nll.py`, nats/token). Gemma expects a chat template, so its bare
  text NLL compares `on` against `off` only.
- **Hot slots:** total GPU-resident expert slots across all layers and cards at first decode (`on` borrows free KV
  pages and free card VRAM; `off` uses a fixed `--hot` count per layer).

### Launch settings

Two RTX 5070 Ti 16 GB, two EPYC 7452, 512 GB DDR4, one request at a time (`TP=2`: both cards and sockets; `TP=1`: one card and its socket).

- **On.** We measured all 15 configurations on December 12–13, 2026 with the full prefill plan.
  DeepSeek-V4.1-Flash (1017) used the recipe's `serve.sh` defaults with p12 on 65 BF16 dense layers.
  The other 14 used `serve.py` defaults.
  BF16 experts used `KT_BF16_P12_ARENA=1` and `KT_BF16_HYBRID_PREFILL=1`.
  BF16 dense layers used `YUZURI_P12=1`.
  We ran `tools/nll.py` and `tools/check.py --prompt 35000 --long 131072`.
- **Off.** We used `serve.py --features base --free-min-gb 2.5` with 4,096-token chunks and the largest fixed `--hot` count that fit.
  Qwen4 and Flash-Next BF16 used `--hot 1` and `YUZURI_P12=0` on December 5, 2026.
  For the remaining baselines, pool size, hot slots, prefill and long decode come from November 16, 2026.
  Decode and NLL come from November 17 except for MiMo, which uses November 16 throughout.
- **Qwen4.** Both settings used SGLang PR #55182 (`b69214f35e`).

### TP=2 comparison

MiMo uses BF16 KV with Yuzuri on and FP8 KV with `--swa-full-tokens-ratio 0.0657` off.
The comparison includes the effect of changing KV precision.
DeepSeek has no baseline row.

| model | experts | setting | pool | hot slots | decode | 35K prefill | 131K prefill | long decode | NLL |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | bf16 (p12+P12B) | on | 1,048,576 | 4,259 (106–107 a layer) | 125.0 tok/s | 7,264 tok/s | 7,783 tok/s | 79.7 tok/s | 1.6527 |
| | bf16 | off | 760,448 | 1 a layer | 40.3 tok/s | 351 tok/s | 357 tok/s | 40.4 tok/s | 1.6484 |
| Qwen3.8-Flash-Next | NVFP4 (ModelOpt, W4A4) | on | 262,144 | 5,627 (117–118 a layer) | 74.4 tok/s | 4,628 tok/s | 4,096 tok/s | 60.9 tok/s | 1.5946 |
| | | off | 262,144 | 27 a layer | 46.6 tok/s | 287 tok/s | 283 tok/s | 46.0 tok/s | 1.5882 |
| Qwen3.8-Flash-Next | GGUF IQ3_S | on | 262,144 | 3,488 (72–73 a layer) | 85.1 tok/s | 4,748 tok/s | 4,162 tok/s | 59.6 tok/s | 1.5997 |
| | | off | 262,144 | 28 a layer | 54.0 tok/s | 437 tok/s | 438 tok/s | 53.7 tok/s | 1.5973 |
| Qwen3.8-Flash-Next | bf16 (p12+P12B) | on | 262,144 | 2,059 (42–43 a layer) | 46.9 tok/s | 2,965 tok/s | 2,700 tok/s | 36.7 tok/s | 1.5788 |
| | bf16 | off | 262,144 | 1 a layer | 22.2 tok/s | 144 tok/s | 144 tok/s | 22.0 tok/s | 1.5794 |
| Qwen3.5-35B-A3B | bf16 (p12+P12B) | on | 262,144 | 4,659 (116–117 a layer) | 136.5 tok/s | 10,063 tok/s | 6,703 tok/s | 86.1 tok/s | 1.7754 |
| | bf16 | off | 262,144 | 54 a layer | 55.0 tok/s | 440 tok/s | 435 tok/s | 49.6 tok/s | 1.7766 |
| Gemma 4 26B-A4B | bf16 (p12+P12B) | on | 262,144 | 1,732 (57–58 a layer) | 115.6 tok/s | 5,693 tok/s | 2,530 tok/s | 42.5 tok/s | 10.1941 |
| | bf16 | off | 88,859 | 1 a layer | 36.2 tok/s | 223 tok/s | does not fit the pool | | 10.1520 |
| MiMo-V2.6-Flash | MXFP4 | on | 1,048,576 | 1,387 (29–30 a layer) | 53.6 tok/s | 2,693 tok/s | 1,460 tok/s | 39.8 tok/s | 1.2348 |
| | | off | 637,143 | 1 a layer | 27.3 tok/s | 95 tok/s | 94 tok/s | 22.0 tok/s | 1.2334 |
| GLM-5.3-Flash | NVFP4, FP8 dense | on | 1,048,576 | none | 25.2 tok/s | 2,090 tok/s | 2,259 tok/s | 25.3 tok/s | 1.0752 |
| | | off | 610,560 | none | 24.5 tok/s | 94 tok/s | 94 tok/s | 23.7 tok/s | 1.0752 |
| DeepSeek-V4.1-Flash (1214) | MXFP4, bf16 dense (p12) | on | 1,048,576 | 919 (22–23 a layer) | 60.0 tok/s | 3,497 tok/s | 3,841 tok/s | 42.7 tok/s | 0.6972 |
| DeepSeek-V4.1-Flash (1214) | GGUF IQ2_XXS-Engram-Q3_K | on | 1,048,576 | 1,025 (25–26 a layer) | 74.6 tok/s | 2,536 tok/s | 2,132 tok/s | 51.2 tok/s | 0.9329 |
| NemoChonk-Nano-95B-A7B-Preview | MXFP4 (non-gated), MXFP8/bf16 dense (p12) | on | 1,048,576 | dynamic (`hot=0`) | 115.0 tok/s | 4,126 tok/s | 4,102 tok/s | 85.5 tok/s | 1.5279 |

### TP=1 comparison

Two baseline prompts fell short of 35,000 tokens because of pool limits.
Flash-Next NVFP4 used 17,240 tokens and Gemma used 30,762.
Their rates cover different prompt lengths from the corresponding on rows.

| model | experts | setting | pool | hot slots | decode | 35K prefill | 131K prefill | long decode | NLL |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | bf16 (p12+P12B) | on | 1,048,576 | 1,744 (43–44 a layer) | 80.0 tok/s | 5,810 tok/s | 5,583 tok/s | 51.7 tok/s | 1.6475 |
| | bf16 | off | 242,560 | 1 a layer | 33.1 tok/s | 219 tok/s | 220 tok/s | 32.8 tok/s | 1.6488 |
| Qwen3.8-Flash-Next | NVFP4 (ModelOpt, W4A4, PCIe Hybrid) | on | 262,144 | 1,812 (37–38 a layer) | 48.0 tok/s | 4,040 tok/s | 3,898 tok/s | 35.9 tok/s | 1.5907 |
| | | off | 18,240 | 1 a layer | 33.2 tok/s | 166 tok/s (17,240 tokens) | does not fit the pool | | 1.5902 |
| Qwen3.8-Flash-Next | GGUF IQ3_S (PCIe Hybrid) | on | 262,144 | 1,954 (40–41 a layer) | 47.4 tok/s | 2,927 tok/s | 2,867 tok/s | 35.0 tok/s | 1.6015 |
| | | off | 196,416 | 1 a layer | 39.5 tok/s | 267 tok/s | 269 tok/s | 39.2 tok/s | 1.5947 |
| Qwen3.8-Flash-Next | bf16 (p12+P12B) | on | 262,144 | 641 (13–14 a layer) | 37.0 tok/s | 1,446 tok/s | 1,671 tok/s | 29.5 tok/s | 1.5820 |
| | bf16 | off | 6,784 | 1 a layer | 21.1 tok/s | does not fit the pool | does not fit the pool | | 1.5775 |
| Qwen3.5-35B-A3B | bf16 (p12+P12B) | on | 262,144 | 1,928 (48–49 a layer) | 78.7 tok/s | 7,503 tok/s | 4,427 tok/s | 46.9 tok/s | 1.7753 |
| | bf16 | off | 262,144 | 3 a layer | 36.2 tok/s | 227 tok/s | 223 tok/s | 32.2 tok/s | 1.7755 |
| Gemma 4 26B-A4B | bf16 (p12+P12B) | on | 262,144 | 747 (24–25 a layer) | 74.9 tok/s | 3,395 tok/s | 1,508 tok/s | 31.0 tok/s | 10.1504 |
| | bf16 | off | 31,762 | 1 a layer | 28.5 tok/s | 132 tok/s (30,762 tokens) | does not fit the pool | | 10.1983 |
| DeepSeek-V4.1-Flash (1214) | GGUF IQ2_XXS-Engram-Q3_K (PCIe Hybrid, 512 GB) | on | 1,048,576 | 976 (24–25 a layer) | 50.1 tok/s | 1,522 tok/s | 1,722 tok/s | 32.2 tok/s | 0.9284 |
| DeepSeek-V4.1-Flash (1214) | GGUF IQ2_XXS-Engram-Q3_K (1-socket 256 GB) | on | 1,048,576 | 984 (24–25 a layer) | 50.6 tok/s | 1,569 tok/s | 1,825 tok/s | 32.3 tok/s | 0.9284 |
| DeepSeek-V4.1-Flash (1214) | GGUF IQ2_XXS-Engram-Q3_K (1-socket 64 GB cgroup) | on | 1,048,576 | 984 (24–25 a layer) | 26.7 tok/s | 1,473 tok/s | 1,696 tok/s | 14.8 tok/s | 0.9288 |
| DeepSeek-V4.1-Flash (1214) | MXFP4, bf16 dense (p12, 1-socket 256 GB) | on | 1,048,576 | 280 (7–7 a layer) | 27.6 tok/s | 1,088 tok/s | 1,302 tok/s | 18.7 tok/s | 0.6947 |
| NemoChonk-Nano-95B-A7B-Preview | MXFP4 (non-gated), MXFP8/bf16 dense (p12) | on | 1,048,576 | dynamic (`hot=0`) | 78.4 tok/s | 3,179 tok/s | 2,773 tok/s | 61.4 tok/s | 1.5338 |

Long prompts reclaim GPU memory from hot slots.
The slots become available again when KV entries are freed.
GLM has no hot slots because its config directory contains no expert tensors.

### Additional measurements

- **Short/medium cold prose prefill (`cached_tokens == 0`, 2026-12-08):**
  - Qwen3.5-35B-A3B TP=2: `T=512` 1185.6 tok/s (431.9 ms), `T=1024` 1714.7 tok/s, `T=2048` 2873.4 tok/s, `T=4096` 4596.4 tok/s
  - Qwen4-35B-A3B TP=2: `T=512` 1067.6 tok/s (479.6 ms), `T=1024` 1758.4 tok/s, `T=2048` 3053.1 tok/s, `T=4096` 4685.0 tok/s
  - Gemma 4 26B-A4B TP=2: `T=512` 1436.9 tok/s (356.3 ms), `T=1024` 1919.7 tok/s, `T=2048` 3294.4 tok/s, `T=4096` 4712.5 tok/s
  - Qwen3.8-Flash-Next BF16 TP=2: `T=512` 338.7 tok/s (1511.6 ms), `T=1024` 806.5 tok/s, `T=2048` 1295.4 tok/s, `T=4096` 1943.8 tok/s
  - MiMo-V2.6-Flash MXFP4 TP=2: `T=512` 215.3 tok/s (2378.3 ms), `T=1024` 320.4 tok/s, `T=2048` 600.6 tok/s, `T=4096` 1059.7 tok/s
  - Qwen3.5-35B-A3B TP=1: `T=512` 517.0 tok/s (990.4 ms), `T=1024` 1243.0 tok/s, `T=2048` 2015.3 tok/s, `T=4096` 3148.6 tok/s
  - Qwen4-35B-A3B TP=1: `T=512` 524.2 tok/s (976.7 ms), `T=1024` 1433.6 tok/s, `T=2048` 2189.1 tok/s, `T=4096` 3336.5 tok/s
  - Gemma 4 26B-A4B TP=1: `T=512` 529.6 tok/s (966.7 ms), `T=1024` 1469.6 tok/s, `T=2048` 2344.8 tok/s, `T=4096` 3510.5 tok/s
  - Qwen3.8-Flash-Next BF16 TP=1: `T=512` 303.6 tok/s (1686.2 ms), `T=1024` 509.7 tok/s, `T=2048` 770.3 tok/s, `T=4096` 1162.2 tok/s
- **Comparing on another machine:**
  1. `tools/check.py --json after.json` against the default server.
  2. `tools/check.py --json before.json` against `serve.py --features base`.
  3. `tools/check.py --compare before.json after.json`.
### Concurrent request measurements

Four Japanese prose requests generated 512 tokens each on Qwen3.5-35B-A3B BF16 with `serve.py --max-running-requests 4`.
Rates are total generated tokens divided by elapsed wall time.

| Configuration | Sent sequentially | Sent together |
|---|---:|---:|
| TP=2 | 93.9 tok/s | 198.2 tok/s |
| TP=1 | 53.1 tok/s | 85.2 tok/s |

Both columns used the same request limit. The comparison varies arrival patterns.
It does not isolate the effect of changing the limit or compare prefill-first scheduling with mixed batches.

In a separate check, a 52,000-token prompt arrived while three streams were decoding.
All four requests completed. No KV rows remained in host memory during that prefill.

## Checked against

Yuzuri pins no SGLang version. Tested SGLang commits on two RTX 5070 Ti (SM120):

| SGLang commit | Tree | Date |
|---|---|---|
| `58484246d2` | DeepSeek-V4.1 recipe's patched tree | 2026-11-04 |
| `d193c34ae4` | upstream main, no patches | 2026-11-13 |
| `8c7ec05287` | upstream main with recipe tier 0 patches | 2026-11-15 |
| `8c7ec05287` | upstream main with demo recipe's five model patches | 2026-11-18 |
| `401d0c7929` | upstream main with demo recipe's six model patches | 2026-11-20 |
| `a9a27e9255` | upstream main with demo recipe's six model patches | 2026-11-27 |
| `b69214f35e` | upstream PR #55182 (Qwen4 day-0 support) | 2026-12-05 |
| `ab8a045629` | upstream main with demo recipe's six model patches | 2026-12-06 |

Because hooks inspect the target function's signature rather than source line numbers, unrelated upstream edits to the
same file do not break them (for example, SGLang `5e5e0d7904`, 456 commits past `401d0c7929`, changed 25 of 39 hooked
files and all 40 hooks attached unchanged). Check any SGLang commit on CPU before launch:

```sh
<server venv>/bin/python tools/check-hooks.py
```

It imports every hooked SGLang module, prints the startup report, and exits 1 if any hook is `off` or `gone`.

## Requirements and limits

- **NVIDIA CUDA only.** AMD and Intel GPUs are not supported: the KV pool, lends, and hot slots rely on CUDA VMM
  (`cuMemAddressReserve`, `cuMemMap`), and GPU experts run on FlashInfer/p12 CUDA kernels.
- **GPU generation.** Yuzuri imposes no compute-capability minimum beyond the base server (and widens DSV4-family
  sparse attention to SM89 and pre-SM80). Only SM120 16 GB has been measured so far.
- **Concurrency.** The default is `auto` (1 to 4 active requests from VRAM headroom; falls back to 1 when headroom is tight). See [concurrent requests](#concurrent-requests) for batching, latency and memory costs.
- **Host memory and launch time.** Host KV at 1M context requires host RAM for the full pool. Launch takes minutes
  while kt-kernel pins experts in host RAM.
- **First launch on new cards.** Measures prefill memory cost before reporting ready (sizing SGLang's initial buffers
  for a 36,864-row chunk) and caches the record for subsequent launches.
- **Allocator.** `expandable_segments` is refused by `torch_memory_saver`.
- **GGUF experts.** Require a kt-kernel build with CPU kernels for the checkpoint's weight types (`setup.sh --package`
  reports what is missing).
- **Not tested:** EP, DP attention, PP, or card counts beyond TP=1 and TP=2.

## Tests

- **Unit tests.** Run with Python 3.10 or newer in an environment with PyTorch and SGLang.
  `python -m unittest discover -s tests` tests hook seams against stand-in
  modules, feature/manifest/license/doc-file tables, `docs/env.md` parity, prefill planning, hot-lend rank logic, and
  `p12` linear safety checks.
- **Reference NLL:** `tools/ref-nll-hf.py` scores the same 24 pieces as `tools/nll.py` directly in `transformers`
  (sharing no code with the server) so `tools/nll.py compare ref.json served.json` checks numerical parity. ModelOpt
  NVFP4 experts use `--modelopt <dir>`.
- **GPU tests:** `tests/gpu/test_kv_vmm.py` and `tools/test_gpu_parts.py` verify the VMM library and Yuzuri's GPU
  primitives against plain PyTorch.
- **Hook check against a new SGLang:** `setup.sh --package` imports the venv's SGLang with hooks active before changing
  anything; `tools/check-hooks.py` checks every hooked module.

## Reporting your hardware

`tools/diag.py` prints what Yuzuri reads from a machine: CPU, ISA flags, caches, NUMA nodes, GPUs with their
compute capability, VRAM, PCIe link and NUMA node, driver, OS, glibc and the recipe's package versions.

```sh
python tools/diag.py --recipe <recipe checkout> --model-dir <model directory>
```

- `--bench` adds about 30 seconds of copy-rate measurements. Run it with no server up.
- `--json` prints the report as JSON.
- The report holds no hostname, GPU UUID, user name or home path.
