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

[Install and serve](#install-and-serve) · [Benchmark settings and comparisons](docs/details.md#benchmark-methodology)

### TP=2

| Model | Expert format | Pool | Decode | 35K prefill | 131K prefill | Long decode |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | bf16 (p12+P12B) | 1,048,576 | 115.5 | 7,093 | 7,675 | 80.8 |
| Qwen3.8-Flash-Next | NVFP4 (ModelOpt, W4A4) | 262,144 | 71.1 | 4,563 | 3,983 | 53.8 |
| Qwen3.8-Flash-Next | GGUF IQ3_S | 262,144 | 80.2 | 4,362 | 3,894 | 58.9 |
| Qwen3.8-Flash-Next | bf16 (p12+P12B) | 262,144 | 50.1 | 2,285 | 2,754 | 37.7 |
| Qwen3.5-35B-A3B | bf16 (p12+P12B) | 262,144 | 126.7 | 9,699 | 6,512 | 82.9 |
| Gemma 4 26B-A4B | bf16 (p12+P12B) | 262,144 | 109.3 | 5,442 | 2,435 | 42.7 |
| MiMo-V2.6-Flash | MXFP4 | 1,048,576 | 54.2 | 1,987 | 1,231 | 41.5 |
| GLM-5.3-Flash | NVFP4, FP8 dense | 1,048,576 | 24.6 | 2,106 | 1,612 | 24.8 |
| DeepSeek-V4.1-Flash (1017 / 1214) | MXFP4, bf16 dense (p12) | 1,048,576 | 56.6 | 3,530 | 3,911 | 44.1 |

### TP=1

| Model | Expert format | Pool | Decode | 35K prefill | 131K prefill | Long decode |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | bf16 (p12+P12B) | 1,048,576 | 74.9 | 5,805 | 5,531 | 51.5 |
| Qwen3.8-Flash-Next | NVFP4 (ModelOpt, W4A4) | 262,144 | 41.7 | 3,202 | 3,545 | 33.2 |
| Qwen3.8-Flash-Next | GGUF IQ3_S (PCIe Hybrid) | 262,144 | 58.4 | 2,920 | 2,798 | 38.8 |
| Qwen3.8-Flash-Next | bf16 (p12+P12B) | 262,144 | 33.2 | 1,415 | 1,649 | 30.3 |
| Qwen3.5-35B-A3B | bf16 (p12+P12B) | 262,144 | 77.6 | 7,281 | 4,206 | 46.9 |
| Gemma 4 26B-A4B | bf16 (p12+P12B) | 262,144 | 74.4 | 3,270 | 1,476 | 31.4 |
| DeepSeek-V4.1-Flash (1214) | GGUF IQ2_XXS-Engram-Q3_K (PCIe Hybrid) | 1,048,576 | 50.2 | 1,573 | 1,827 | 32.9 |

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

- **Prefill.** Yuzuri sizes each prompt chunk using the memory available when the request arrives.
  It borrows free KV pages and temporarily reuses dense weight memory for scratch buffers.
  It streams the dense weights back one layer at a time.
- **Decode.** Yuzuri uses spare VRAM and free KV pages to cache frequently selected experts.
  New prompts reclaim the pages they need.
- **Host KV.** Yuzuri sizes the KV pool for the model's full context.
  Entries that exceed GPU capacity stay in pinned host RAM until needed.
- **[Lossless BF16 packing](docs/details.md#lossless-12-bit-bf16-p12).** Packed weights typically occupy about 75% of their original space.
  Unpacking restores every bit.
  With P12B support in kt-kernel, CPU decode and GPU prefill share the same packed expert weights.

## Features

The switches in the table are enabled by default.
Which paths run depends on the model, hardware and installed libraries.
If a dependency is missing from your selection, startup stops and lists what to enable.

```sh
yuzuri/tools/serve.py --list-features
yuzuri/tools/serve.py ... --without hot-lend,host-kv
yuzuri/tools/serve.py ... --features stream-prefill,prefill-lend
```

| feature | what it does | needs |
|---|---|---|
| `kv-vmm` | Maps KV pages as needed | |
| `stream-prefill` | Streams experts from kt-kernel to the GPU during prefill | |
| `prefill-lend` | Reuses GPU weight memory for prefill scratch buffers | `stream-prefill` |
| `kv-lend-plan` | Plans each chunk and borrows free KV pages for prefill | `kv-vmm`, `prefill-lend` |
| `swa-lend` | Sizes the sliding-window pool and lends unused space outside prefill | `kv-lend-plan` |
| `hot-lend` | Caches frequently selected experts in spare GPU memory | `kv-vmm`, `prefill-lend`, `stream-prefill`, `kv-lend-plan` |
| `host-kv` | Stores KV entries beyond GPU capacity in host RAM | `kv-vmm`, `kv-lend-plan` |
| `p12-bf16` | Packs BF16 linear weights, `lm_head` and GPU experts when `libyuzuri_p12.so` is available | |
| `cutile-nvfp4` | Runs NVFP4 experts with FlashInfer cuTile | |
| `cpu-gpu-overlap` | Starts CPU work before running the shared expert | |
| `host-allreduce` | Uses host memory for all-reduce on GPUs without peer access | |
| `live-topk` | Selects the top k entries as the sparse attention indexer computes scores | |
| `rope-tables` | Maps RoPE tables as context grows | `kv-vmm` |
| `embed-on-host` | Reads token embeddings from pinned host memory | |
| `mm-on-demand` | Moves the multimodal encoder to the GPU only when needed | |
| `pcie-hybrid` | Offloads a dynamic subset of CPU-routed GGUF experts over PCIe to the GPU in parallel with CPU decode (single-GPU) | |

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
