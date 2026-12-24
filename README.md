![Yuzuri — Dynamic VRAM Lending for SGLang & KTransformers](docs/yuzuri-cover.jpg)

# Yuzuri

Yuzuri speeds up long prompts and decoding for MoE models served with KTransformers and SGLang.
It keeps experts in host RAM and moves frequently used experts to the GPU.
SGLang loads Yuzuri at startup without replacing files in SGLang or kt-kernel.

## Results

Two RTX 5070 Ti 16 GB, two EPYC 7452, 512 GB DDR4, one request at a time (`TP=2`: both cards and sockets; `TP=1`: one card and its socket).

Throughput is in tokens/s. Pool size is in tokens.
Long decode measures generation after a 131,072-token prompt.
We measured Qwen4 on a separate build (SGLang PR #55182, `b69214f35e`).
We measured NemoChonk-Nano-95B-A7B-Preview (95.2B-A7B) with dynamic KV-lent hot experts (`KT_KV_HOT_LEND=1`, no static placement file, vision-on-demand).

[Install and serve](#install-and-serve) · [Benchmark settings and comparisons](docs/details.md#benchmark-methodology)

### TP=2

| Model | Expert format | Pool | Decode | 35K prefill | 131K prefill | Long decode |
|---|---|---:|---:|---:|---:|---:|
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | bf16 (p12+P12B) | 1,048,576 | 125.0 | 7,264 | 7,783 | 79.7 |
| [Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) | NVFP4 (local ModelOpt W4A4) | 262,144 | 74.4 | 4,628 | 4,096 | 60.9 |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | [GGUF IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 262,144 | 85.1 | 4,748 | 4,162 | 59.6 |
| [Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) | bf16 (p12+P12B) | 262,144 | 46.9 | 2,965 | 2,700 | 36.7 |
| [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) | bf16 (p12+P12B) | 262,144 | 115.6 | 5,693 | 2,530 | 42.5 |
| [GLM-5.3-Flash-Uncensored-NVFP4](https://huggingface.co/orcarouter/GLM-5.3-Flash-Uncensored-NVFP4) | NVFP4, FP8 dense | 1,048,576 | 24.6 | 2,106 | 1,612 | 24.8 |
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | MXFP4 (non-gated), MXFP8/bf16 dense (p12) | 1,048,576 | 115.0 | 4,126 | 4,102 | 85.5 |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | [GGUF IQ1_S](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (Q1_0 + IQ1_S, Engram IQ4_NL) | 1,048,576 | 93.7 | 3,460 | 3,636 | 60.4 |
| [NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) | MXFP4 (non-gated), bf16 dense (p12, bounce) | 1,048,576 | 23.6 | 912 | — | 23.4 |

### TP=1

| Model | Expert format | Pool | Decode | 35K prefill | 131K prefill | Long decode |
|---|---|---:|---:|---:|---:|---:|
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | bf16 (p12+P12B) | 1,048,576 | 80.0 | 5,810 | 5,583 | 51.7 |
| [Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) | NVFP4 (local ModelOpt W4A4, PCIe Hybrid) | 262,144 | 48.0 | 4,040 | 3,898 | 35.9 |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | [GGUF IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (PCIe Hybrid) | 262,144 | 47.4 | 2,927 | 2,867 | 35.0 |
| [Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) | bf16 (p12+P12B) | 262,144 | 37.0 | 1,446 | 1,671 | 29.5 |
| [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) | bf16 (p12+P12B) | 262,144 | 74.9 | 3,395 | 1,508 | 31.0 |
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | MXFP4 (non-gated), MXFP8/bf16 dense (p12) | 1,048,576 | 78.4 | 3,179 | 2,773 | 61.4 |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | [GGUF IQ1_S](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (Q1_0 + IQ1_S, Engram IQ4_NL) | 1,048,576 | 57.7 | 2,737 | 2,894 | 38.6 |

### Checkpoints (Hugging Face)

- **Qwen4-35B-A3B:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Qwen3.8-Flash-Next-Uncensored (BF16 & base for local NVFP4 quant):** [orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) (base: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next))
- **Qwen3.8-Flash-Next (`IQ3_S` GGUF):** [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
- **Gemma 4 26B-A4B:** [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
- **GLM-5.3-Flash-Uncensored-NVFP4:** [orcarouter/GLM-5.3-Flash-Uncensored-NVFP4](https://huggingface.co/orcarouter/GLM-5.3-Flash-Uncensored-NVFP4) (base: [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash))
- **NemoChonk-Nano-95B-A7B-Preview:** [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
- **NemoChonk-Flash-422B-A24B-Preview:** [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
- **DeepSeek-V4.1-Flash-1214 (base):** [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
- **DeepSeek-V4.1-Flash-1214 (`IQ1_S` GGUF):** [ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)

## Install and serve

### Requirements

- Linux with one or more NVIDIA GPUs (CUDA) and host RAM for the experts plus host KV. AMD/Intel GPUs are not supported.
- An existing KTransformers + SGLang Python venv (`SGLang` + `kt-kernel`), upstream or with your own patches.
- An MoE checkpoint (dense-only models have no CPU experts and are rejected at launch).

For a turnkey installation of SGLang, kt-kernel and Yuzuri together, see the demo recipe [yuzuri-deepseek-v4.1-flash-1017](https://github.com/05yuki/yuzuri-deepseek-v4.1-flash-1017).

### Install

Set `VENV` and `MODEL` to your local paths before running the examples in the same shell.

```sh
git clone https://github.com/05yuki/yuzuri.git
VENV=/path/to/server/venv
MODEL=/path/to/checkpoint
yuzuri/setup.sh --package "$VENV"
```

`setup.sh --package` checks the hooks on CPU and builds the CUDA libraries when `nvcc` is available.
It installs a matching `nvidia-cuda-tileiras` if the venv contains `nvidia-cuda-nvcc`.
It writes `yuzuri.pth` and reports missing kt-kernel build features.
Yuzuri loads patched Python files from a cache.
See [installation and removal](docs/details.md#install-mechanics-and-undo).

### Serve

```sh
yuzuri/tools/serve.py --package --venv "$VENV" --config-dir "$MODEL" --tp 1
```

- `--tp 1` uses one card and its CPU socket; `--tp 2` uses two cards (one rank per socket).
- The profile is derived from the checkpoint's safetensors headers and config (no hardcoded model list); `--dry-run` prints the sizing arithmetic and exits.
- Listens on `127.0.0.1:8080` (OpenAI-compatible API). Use `--host 0.0.0.0` to expose on the network and `--server-arg="--api-key <key>"` to require a key.

### Several models on the same cards

`tools/front.py` parks idle servers in host memory (keeping their prefix caches) and resumes the requested model on demand (~2 s switch on two 16 GB cards):

```sh
yuzuri/tools/front.py --port 8000 --serve-arg "--package --venv $VENV --tp 2" \
    --model <checkpoint dir A> --model <checkpoint dir B>
```

See [docs/details.md](docs/details.md#several-models-on-the-same-cards) for park/resume timings, residual VRAM, `--backend`, and `YUZURI_PARK=1`.

## What it does

Serving 100B–600B MoE models on consumer-sized GPUs (e.g. 16 GB cards) hits five distinct hardware bottlenecks. Each Yuzuri mechanism directly targets one of them:

| Bottleneck | What breaks without Yuzuri | Yuzuri mechanism |
|---|---|---|
| **Trapped VRAM & long-context OOM** | Static pools trap gigabytes between prefill scratch, KV, and dense weights—capping chunks at ~4K and OOMing long before 1M context. | **Dynamic VRAM Lending** (`kv-vmm`, `prefill-lend`, `stream-prefill`, `host-kv`) |
| **Domain shift misses / pruning loss** | Static hot-expert lists drop in hit rate when topics shift (prose → code), while expert pruning permanently discards model knowledge. | **Dynamic Hot Expert Slots** (`hot-lend`, lossless live swapping) |
| **Idle GPU waiting on CPU experts** | During CPU-bound GGUF decode, the GPU finishes hot experts early and stalls while the CPU runs the remaining routed experts serially. | **PCIe Hybrid Parallel Decode** (`pcie-hybrid`, online bandit) |
| **BF16 memory-bandwidth ceiling** | BF16 weights waste 4 exponent bits on 99.98% of values and force separate CPU/GPU weight layouts. | **Lossless 12-bit BF16** (`p12` / `P12B`, 75% size, bit-exact) |
| **Fragile manual tuning per machine** | Hand-tuned chunk/hot/cache settings break or OOM across 64 GB / 256 GB / 512 GB RAM and 1–2 GPU hosts. | **Zero-Config Auto-Planning** (`--profile auto` & `front.py`) |

---

### 1. Dynamic VRAM Lending (Prefill & Host KV)

**Bottleneck:** Static VRAM partitioning locks GBs in dense weights and pre-allocated KV pools, leaving only ~1.2 GB of activation scratch—which physically caps prefill chunks at ~4K tokens (larger chunks OOM). Because every chunk must re-stream all offloaded MoE weights over PCIe, a 36K prompt repeats the full weight transfer 9× and still risks OOM well below 1M context.  
**Solution:** Yuzuri sizes each prompt chunk to live VRAM, borrowing free KV pages and temporarily parking idle dense weights to host RAM during prefill so a 36K prompt runs in 1× weight pass instead of 9×, then yields VRAM back to KV (and spills overflow to pinned host RAM up to 1,048,576 tokens) with zero OOM.

![Dynamic VRAM Lending](docs/media/vram-lending.webp)

### 2. Dynamic Hot Expert Slots (No Pruning)

**Bottleneck:** MoE routing shifts abruptly when a conversation moves from prose to code or math. Any routed expert missing from GPU VRAM falls back to slower CPU execution (`kt-kernel`) in host RAM, so static hot-expert profiles lose speed on the new domain, while pruning experts permanently degrades model capability.  
**Solution:** All experts remain 100% lossless in host RAM while spare GPU VRAM caches the hottest experts and overwrites cold GPU slots one-way from host RAM (`up to 2 promotions/layer/forward`, no GPU→RAM copy needed).

![Dynamic Hot Expert Slots](docs/media/dynamic-hot.webp)

### 3. PCIe Hybrid CPU+GPU Parallel Decode (`pcie-hybrid`)

**Bottleneck:** During single-GPU GGUF decode (`IQ2_XXS` / `IQ3_S`), the GPU finishes its hot experts quickly and sits idle waiting on `cuStreamWaitValue32` while the CPU computes the remaining 6–8 routed experts serially.  
**Solution:** Yuzuri offloads a dynamic subset (`g`) of CPU-routed experts over PCIe to the idle GPU in parallel via 16 MiB double-buffered staging, guided by an online bandit that automatically retreats to `g=0` whenever CPU execution is already faster.

![PCIe Hybrid CPU+GPU Parallel Decode](docs/media/pcie-hybrid.webp)

### 4. [Lossless 12-bit BF16 packing](docs/details.md#lossless-12-bit-bf16-p12) (`p12` / `P12B`)

**Bottleneck:** BF16 decode and streamed prefill are strictly memory-bandwidth bound, yet 99.98% of trained BF16 weights use only 15 of 256 possible exponents—wasting 25% of RAM, VRAM, and bandwidth.  
**Solution:** `p12` folds the 8-bit exponent into a 4-bit Top-15 LUT index with inline escapes (~0.02%) for 100% bit-exact restoration, and `P12B` shares one packed arena directly across CPU AVX2 decode, GPU streamed prefill, and fused `p12` GEMV.

![Lossless 12-bit BF16 Packing](docs/media/p12-bf16.webp)

### 5. Zero-Config Hardware Auto-Planning (`--profile auto` & `front.py`)

**Bottleneck:** Real hosts vary widely in per-GPU VRAM (12–80 GB/card), GPU count (1–2+ GPUs), and host RAM (64 GB cgroup + NVMe, 256 GB 1-socket, 512 GB dual-socket TP=2), so hardcoded model profiles or manual chunk/hot/cache flags break or OOM as soon as the hardware or checkpoint changes.  
**Solution:** One `--profile auto` command probes each GPU's live free VRAM, GPU count, RAM/cgroup limits, NUMA topology, and checkpoint headers to derive prefill chunks, hot-expert slots, cache size, and TP plan automatically—and `front.py` parks idle models in host RAM with warm prefix caches for ~2 s live switching.

![Zero-Config Hardware Auto-Planning](docs/media/auto-hardware.webp)

## Features

The switches in the table are enabled by default.
Which paths run depends on the model, hardware and installed libraries.
If a dependency is missing from your selection, startup stops and lists what to enable.

```sh
yuzuri/tools/serve.py --list-features
yuzuri/tools/serve.py ... --without hot-lend,host-kv
yuzuri/tools/serve.py ... --features stream-prefill,prefill-lend
```

| feature | bottleneck it removes | what it does | needs |
|---|---|---|---|
| `kv-vmm` | Pre-allocating a 1M-token KV pool locks GBs of VRAM at startup even on short prompts | Maps KV pages on demand | |
| `stream-prefill` | Prefilling MoE layers on CPU is 10–30× slower than GPU compute | Streams experts from kt-kernel to the GPU during prefill | |
| `prefill-lend` | Dense weights occupy GBs of VRAM during prefill, starving scratch workspace and capping chunk size | Temporarily parks dense weights to reuse their VRAM for prefill scratch | `stream-prefill` |
| `kv-lend-plan` | Fixed prefill chunks either OOM on large context or waste VRAM when KV is mostly empty | Plans each chunk to live VRAM and borrows free KV pages for prefill | `kv-vmm`, `prefill-lend` |
| `swa-lend` | Sliding-window attention needs a large pool during prefill chunks that sits idle during decode | Sizes the sliding-window pool for peak chunks and lends unused space outside prefill | `kv-lend-plan` |
| `hot-lend` | Routing every MoE expert to CPU stalls decode; static hot lists miss when topics shift | Caches frequently selected experts in spare GPU memory and swaps dynamically | `kv-vmm`, `prefill-lend`, `stream-prefill`, `kv-lend-plan` |
| `host-kv` | 1M-token KV exceeds 16 GB VRAM and causes OOM on long prompts | Stores KV entries beyond GPU capacity in pinned host RAM | `kv-vmm`, `kv-lend-plan` |
| `p12-bf16` | BF16 weights waste 4 exponent bits on 99.98% of values, capping bandwidth and VRAM capacity | Packs BF16 linear weights, `lm_head`, and GPU experts into bit-exact 12-bit `p12`/`P12B` | |
| `cutile-nvfp4` | Dequantizing NVFP4 weights to BF16 wastes VRAM and bandwidth on SM120 | Runs NVFP4 experts directly from native bytes with FlashInfer cuTile | |
| `cpu-gpu-overlap` | Running shared GPU experts and routed CPU experts serially leaves one side idle | Starts CPU routed experts before running the GPU shared expert | |
| `host-allreduce` | PCIe-only multi-GPU cards without NVLink/P2P stall on NCCL all-reduce | Uses pinned host memory for low-latency all-reduce without peer access | |
| `live-topk` | Materializing full sparse-attention score tensors consumes VRAM and bandwidth on long context | Selects the top-k entries on the fly as the sparse indexer computes scores | |
| `rope-tables` | Pre-allocating 1M-token RoPE tables wastes GPU VRAM on short contexts | Maps RoPE tables incrementally as context grows | `kv-vmm` |
| `embed-on-host` | Large vocab embedding tables occupy ~1–2 GB of scarce GPU VRAM for one lookup per token | Reads token embeddings from pinned host memory | |
| `mm-on-demand` | Multimodal encoders sit permanently in VRAM even during text-only requests | Moves the multimodal encoder to the GPU only when media is present | |
| `pcie-hybrid` | On single-GPU GGUF decode, the GPU sits idle waiting for CPU-bound dequant/GEMM | Offloads a dynamic subset of CPU-routed GGUF experts over PCIe to the GPU in parallel | |

### Optional features

- **[Persistent memory](docs/details.md#persistent-sparse-kv-memory-yuzuri_memt).** Set `YUZURI_MEMT=1` to save selected KV entries and recurrent state for later requests.
- **[Dynamic LoRA](docs/details.md#dynamic-dense-lora-under-kt-kernel-lora_kt).** Use SGLang's `--enable-lora` and `--lora-paths` to load dense adapters (including DeepSeek-V4.1 Dense-LoRA across `LateLayerTail` pruning).
  Set `KT_P12_LORA=1` to pack BF16 LoRA weights into bit-exact `p12` decode kernels (`M <= 8`, CUDA-graph and `YUZURI_PARK=1` safe).
  Adapters targeting routed experts are unsupported.
- **Huge pages.** Set `KT_EXPERT_SHM_HUGEPAGE=1` to request huge pages for NVFP4 shared-memory expert arenas.

## Expert formats

| format | CPU experts | GPU hot slots / MoE | streamed prefill |
|---|---|---|---|
| bf16 | kt-kernel BF16 (`P12B` arena with `KT_BF16_P12_ARENA=1`) | `p12` fused GEMV (FlashInfer CUTLASS with `YUZURI_P12=0`) | `P12B` DMA + FlashInfer CUTLASS |
| ModelOpt / compressed-tensors NVFP4 | kt-kernel NVFP4 | FlashInfer cuTile (W4A4 or W4A16) | FlashInfer cuTile |
| MXFP4 | kt-kernel MXFP4 | Marlin | W16 streamed groups |
| GGUF | kt-kernel LLAMAFILE | GGUF rows | MMQ streamed groups |

Weights and scales stay in the checkpoint's native precision (NVFP4 runs W4A4 when activation scales are stored, W4A16 otherwise). The GPU kernels above are those measured on SM120.

## Concurrent requests

By default, `serve.py` uses `--max-running-requests auto`. With host KV (`kv-vmm` + `host-kv`) and multi-graph / Mamba slot offload active, it defaults to 4 concurrent requests (stepping down only when the card's dynamic room cannot fit the active restore footprint) because idle `bs>=2` graphs and extra state slots live in host RAM while `kt_prefill_plan` sizes prefill chunks to live VRAM. When host KV or graph offload is disabled, it falls back to the static VRAM headroom budget (full-context KV fit, extra states and graphs within 15% of spare VRAM, and at least 2 GiB left). Pass an explicit integer such as `--max-running-requests 1` or `--max-running-requests 4` to override it.
The server starts work as requests arrive, without waiting for a full batch.

Yuzuri uses SGLang's prefill-first scheduling to favor aggregate throughput and shorten the time to finish a group of requests.
When the scheduler admits a new prompt, ongoing streams can pause while it prefills.
Consecutive streamed prefills can reuse the same GPU workspace.
When decode resumes, the ready requests generate tokens together in a batch.

This trade-off can increase the gap between tokens in an existing stream.
See [scheduling and memory use](docs/details.md#concurrent-requests) and [four-request measurements](docs/details.md#concurrent-request-measurements).

## Limits and SGLang compatibility

- **Hardware scope.** NVIDIA CUDA only (relies on CUDA VMM `cuMemAddressReserve`/`cuMemMap` and FlashInfer/p12 CUDA kernels). Measured on SM120 16 GB at TP=1 and TP=2; EP, DP attention and PP are not tested.
- **Host RAM and startup.** Host KV at 1M context requires host RAM for the full pool; launch takes minutes while kt-kernel pins experts. First launch on new cards calibrates prefill memory cost and caches it.
- **SGLang versions.** Yuzuri pins no SGLang version; hooks inspect function signatures rather than source lines and print their status (`on`, `tree`, `off`, `gone`, `idle`) under `[yuzuri-features]`. Check a new SGLang commit on CPU before launch with `<server venv>/bin/python tools/check-hooks.py`. See [docs/details.md](docs/details.md#checked-against) for tested SGLang commits.
- **Environment variables.** No variables are needed on a first run; see [docs/env.md](docs/env.md) for variables read directly by Python (`python3 tools/list-env.py --check`).

## Tests

From the repository root, run the documentation and manifest checks with Python 3.10 or newer:

```sh
python -m unittest discover -s tests -p test_tables.py
```

The full suite includes tests that import PyTorch and SGLang.
See [test commands and GPU checks](docs/details.md#tests).

## Related work

- [LLM-Fold12](https://github.com/05yuki/LLM-Fold12) — exact 12-bit lossless BF16 weight packing (`p12`), pinned by `setup.sh` for Yuzuri's BF16 linear, MoE, hot-lend and `p12 LoRA` paths.
- [Strata](https://github.com/Niko1221/Strata) — lends GPU expert-cache slots to the prompt path inside its own engine; Yuzuri lends dense weights and KV pool pages as well, inside SGLang.

## License

Apache-2.0, like KTransformers and SGLang. No SGLang file is carried (`python/yuzuri/tree/` holds Yuzuri's own modules; see `python/yuzuri/NOTICE`). GGUF matmul kernels under `kt_gguf_moe_mmq/llama_mmq/` are derived from llama.cpp (MIT, `LICENSES/MIT-llama.cpp.txt`).
