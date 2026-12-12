# Yuzuri

Yuzuri is a speed mod for KTransformers + SGLang.
KTransformers + SGLang serves large mixture-of-experts models on small GPUs, with the experts in host memory.

Yuzuri adds four things to that server:

- faster long prompts
- faster decode
- the model's full context, up to 1,048,576 tokens
- lossless 12-bit packing (`p12`) for BF16 CPU arenas, GPU weights, hot expert slots, and streamed prefill

It is a Python package that an unchanged SGLang loads at startup — no SGLang or kt-kernel file is replaced.
It serves models from 26B to over 300B parameters; card count, VRAM and CPU sockets are read at launch.

## What it does

- **Prefill lend.** During a long prompt, dense weights give their VRAM to the prefill's scratch buffers and stream back layer by layer at the same addresses. During decode, the prefill scratch releases its VRAM for hot experts.
- **KV loan and plan.** Free KV pool pages are lent to prefill, and each request's chunk is sized from the memory free at that moment.
- **Hot lend.** Between prompts, free KV pages and free card VRAM hold more experts on the GPU, following the routing. A prompt reclaims only the pages its chunk needs.
- **Host KV.** The KV pool is sized to the model's full context; rows past card VRAM sit in pinned host memory and move to the card before prefill reads them.
- **Streamed prefill.** Long prompts stream every expert to the GPU from kt-kernel's CPU arenas in the checkpoint's native format.
- **Lossless 12-bit BF16 (`p12`).** GPU-resident BF16 linear weights, `lm_head`, and hot-lend/MoE experts are packed into bit-exact 12-bit planes with a sparse escape table ([LLM-Fold12](https://github.com/05yuki/LLM-Fold12)), cutting weight VRAM and decode traffic by ~25% with identical NLL. With `KT_BF16_P12_ARENA=1` (default in the BF16 auto profile when kt-kernel is built with `P12B` arenas), CPU expert `memfd` arenas are also stored directly in unified 12-bit `P12B` format (~0.76× host RAM, zero extra host copy), shared zero-copy by AVX2 CPU decode, GPU streamed prefill (`p12_unpack_arena_mat_bf16`), and hot-lend (`-14.2 GiB` host RAM on Qwen3.5-35B-A3B, `-48.6 GiB` and `+34.0%` 131K prefill on Flash-Next 241 GB). Built into `libyuzuri_p12.so` by `setup.sh` when `nvcc` is present and active by default (`YUZURI_P12=0` or `--without p12-bf16` disables it; [details](docs/details.md#lossless-12-bit-bf16-p12)).
- **Persistent sparse-KV / state memory (`YUZURI_MEMT=1`, opt-in).** Introspects the loaded KV pool and model config to auto-select a backend (`Dsv4CompressedMLABackend`, `QsaGdnBackend`, or `StandardMHABackend`), commits pre-RoPE sparse KV (and GDN/Mamba state when present) into TP-agnostic, SHA-256-verified `memt-v2` snapshots (`POST /v1/memory/commit`) with 4-lane eviction (`sink` / `recent` / `pinned_terms` / `salient`), and mounts them read-only with compact `0..M-1` RoPE re-rotation and `skip_radix_cache_insert` isolation ([details](docs/details.md#persistent-sparse-kv-memory-yuzuri_memt)).
- **Dynamic dense LoRA under kt-kernel (`lora_kt`).** Enables SGLang `--enable-lora --lora-paths` alongside `--kt-weight-path` and `p12_linear`, with automatic HF 2-way GDN (`in_proj_qkv` + `in_proj_z`) to SGLang `in_proj_qkvz` normalization, PEFT `use_rslora` scaling, and explicit fail-closed rejection of CPU-resident routed-expert LoRA (`mlp.experts.*`) ([details](docs/details.md#dynamic-dense-lora-under-kt-kernel-lora_kt)).

One command starts the server. Nothing is sized by hand: no memory fraction, no context cap, no fixed hot-expert count.

## Features

Every feature is on by default, and each can be turned off on its own.

```sh
yuzuri/tools/serve.py --list-features
yuzuri/tools/serve.py ... --without hot-lend,host-kv
yuzuri/tools/serve.py ... --features stream-prefill,prefill-lend
```

| feature | what it does | needs |
|---|---|---|
| `kv-vmm` | the KV pool on remappable memory, pages mapped as used | |
| `stream-prefill` | a prompt's experts streamed to the GPU from kt-kernel's arenas | |
| `prefill-lend` | the GPU-resident weights' VRAM lent to a streamed prefill | `stream-prefill` |
| `kv-lend-plan` | the KV pool's free pages lent to the prefill, each request's chunk planned | `kv-vmm`, `prefill-lend` |
| `swa-lend` | a hybrid sliding-window pool sized for the plan and lent outside prefill | `kv-lend-plan` |
| `hot-lend` | the pool's free pages hold more experts on the GPU, following the routing | `kv-vmm`, `prefill-lend`, `stream-prefill`, `kv-lend-plan` |
| `host-kv` | the pool at the model's context, the rows past the card in host memory | `kv-vmm`, `kv-lend-plan` |
| `p12-bf16` | exact lossless 12-bit BF16 packing for GPU linear weights, `lm_head`, and BF16 MoE/hot-lend slots (`YUZURI_P12=0` turns it off) | |
| `cutile-nvfp4` | NVFP4 GPU experts on FlashInfer's cuTile MoE from the checkpoint's bytes | |
| `cpu-gpu-overlap` | the CPU hand-off packed by one kernel, the shared expert after the CPU request | |
| `host-allreduce` | all-reduce through host memory, for cards without peer access | |
| `live-topk` | the sparse-attention indexer's top-k selected while the scores are made | |
| `rope-tables` | the RoPE tables mapped as the context grows | `kv-vmm` |
| `embed-on-host` | the token embedding read from pinned host memory | |
| `mm-on-demand` | a multimodal model's encoder in host memory, on the card while it runs | |

- A feature turned on without what it needs stops the launch with what to add.
- The correctness fixes (thinking default, no shared-expert fusion under KT, load timeout, the V4.1 indexer's prefill picks in index order, the streamed MMQ's expert rows added in a fixed order, streaming `</tool_call>` parameter/function termination in `qwen3_coder_tool_end`, and `lora_kt` dense LoRA wiring) have no switch.
- Opt-in additions off by default: `YUZURI_MEMT=1` (persistent sparse-KV/state memory) and `KT_EXPERT_SHM_HUGEPAGE=1` (`MADV_HUGEPAGE`/`MADV_COLLAPSE` on NVFP4 shared-memory expert arenas).

## Expert formats

| format | CPU experts | GPU hot slots / MoE | streamed prefill |
|---|---|---|---|
| bf16 | kt-kernel BF16 (`P12B` arena with `KT_BF16_P12_ARENA=1`) | `p12` fused GEMV (FlashInfer CUTLASS with `YUZURI_P12=0`) | `P12B` DMA + FlashInfer CUTLASS |
| ModelOpt / compressed-tensors NVFP4 | kt-kernel NVFP4 | FlashInfer cuTile (W4A4 or W4A16) | FlashInfer cuTile |
| MXFP4 | kt-kernel MXFP4 | Marlin | W16 streamed groups |
| GGUF | kt-kernel LLAMAFILE | GGUF rows | MMQ streamed groups |

Weights and scales stay in the checkpoint's native precision (NVFP4 runs W4A4 when activation scales are stored, W4A16 otherwise). The GPU kernels above are those measured on SM120.

## Results

Two RTX 5070 Ti 16 GB, two EPYC 7452, 512 GB DDR4, one request at a time (`TP=2`: both cards and sockets; `TP=1`: one card and its socket).

- **on:** `serve.py` defaults (`p12` active on BF16 checkpoints where `libyuzuri_p12.so` is built; every pool at full model context; `tools/check.py --prompt 35000 --long 131072`).
- **off:** `serve.py --features base --free-min-gb 2.5` (same SGLang, kt-kernel and checkpoint; no lend, streaming or host KV; 4,096-token chunk; largest fixed `--hot` count that fits; `YUZURI_P12=0` on Qwen4 and Flash-Next BF16).
- **Qwen4 rows** run on SGLang PR #55182 (`b69214f35e`).
- **Metrics:** *decode* = median of 4 × 1,024-token runs after a 384-token prompt; *35K / 131K prefill* = prompt throughput; *long decode* = 1,024 greedy tokens after the 131K prompt; *NLL* = mean over 24 public-domain pieces (`tools/nll.py`, nats/token). See [docs/details.md](docs/details.md#benchmark-methodology) for full dates, settings and `--compare` usage.

TP=2:

| model | experts | | pool | hot slots | decode | 35K prefill | 131K prefill | long decode | NLL |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | bf16 (p12+P12B) | on | 1,048,576 | 4,123 (103–104 a layer) | 115.5 tok/s | 7,093 tok/s | 7,675 tok/s | 80.8 tok/s | 1.6508 |
| | bf16 | off | 760,448 | 1 a layer | 40.3 tok/s | 351 tok/s | 357 tok/s | 40.4 tok/s | 1.6484 |
| Qwen3.8-Flash-Next | NVFP4 (ModelOpt, W4A4) | on | 262,144 | 5,538 (115–116 a layer) | 68.9 tok/s | 4,665 tok/s | 4,329 tok/s | 59.4 tok/s | 1.5912 |
| | | off | 262,144 | 27 a layer | 46.6 tok/s | 287 tok/s | 283 tok/s | 46.0 tok/s | 1.5882 |
| Qwen3.8-Flash-Next | GGUF IQ3_S | on | 262,144 | 3,414 (71–72 a layer) | 80.0 tok/s | 4,822 tok/s | 4,532 tok/s | 62.0 tok/s | 1.6000 |
| | | off | 262,144 | 28 a layer | 54.0 tok/s | 437 tok/s | 438 tok/s | 53.7 tok/s | 1.5973 |
| Qwen3.8-Flash-Next | bf16 (p12+P12B) | on | 262,144 | 2,004 (41–42 a layer) | 48.2 tok/s | 3,002 tok/s | 3,014 tok/s | 36.8 tok/s | 1.5775 |
| | bf16 | off | 262,144 | 1 a layer | 22.2 tok/s | 144 tok/s | 144 tok/s | 22.0 tok/s | 1.5794 |
| Qwen3.5-35B-A3B | bf16 (p12+P12B) | on | 262,144 | 4,830 (120–121 a layer) | 128.9 tok/s | 9,789 tok/s | 6,644 tok/s | 82.1 tok/s | 1.7754 |
| | bf16 | off | 262,144 | 54 a layer | 55.0 tok/s | 440 tok/s | 435 tok/s | 49.6 tok/s | 1.7766 |
| Gemma 4 26B-A4B | bf16 (p12+P12B) | on | 262,144 | 1,706 (56–57 a layer) | 112.1 tok/s | 5,448 tok/s | 2,508 tok/s | 42.9 tok/s | 10.1846 |
| | bf16 | off | 88,859 | 1 a layer | 36.2 tok/s | 223 tok/s | does not fit the pool | | 10.1520 |
| MiMo-V2.6-Flash | MXFP4 | on | 1,048,576 | 1,346 (28–29 a layer) | 55.6 tok/s | 1,955 tok/s | 1,219 tok/s | 41.8 tok/s | 1.2355 |
| | | off | 637,143 | 1 a layer | 27.3 tok/s | 95 tok/s | 94 tok/s | 22.0 tok/s | 1.2334 |
| GLM-5.3-Flash | NVFP4, FP8 dense | on | 1,048,576 | none | 25.2 tok/s | 2,090 tok/s | 2,259 tok/s | 25.3 tok/s | 1.0752 |
| | | off | 610,560 | none | 24.5 tok/s | 94 tok/s | 94 tok/s | 23.7 tok/s | 1.0752 |
| DeepSeek-V4.1-Flash (1017) | MXFP4, bf16 dense (p12) | on | 1,048,576 | 906 (22–23 a layer) | 56.6 tok/s | 3,530 tok/s | 3,911 tok/s | 44.1 tok/s | 0.7174 |

TP=1:

| model | experts | | pool | hot slots | decode | 35K prefill | 131K prefill | long decode | NLL |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | bf16 (p12+P12B) | on | 1,048,576 | 1,608 (40–41 a layer) | 74.9 tok/s | 5,805 tok/s | 5,531 tok/s | 51.5 tok/s | 1.6484 |
| | bf16 | off | 242,560 | 1 a layer | 33.1 tok/s | 219 tok/s | 220 tok/s | 32.8 tok/s | 1.6488 |
| Qwen3.8-Flash-Next | NVFP4 (ModelOpt, W4A4) | on | 262,144 | 1,135 (23–24 a layer) | 40.4 tok/s | 4,019 tok/s | 3,784 tok/s | 32.0 tok/s | 1.5949 |
| | | off | 18,240 | 1 a layer | 33.2 tok/s | 166 tok/s (17,240 tokens) | does not fit the pool | | 1.5902 |
| Qwen3.8-Flash-Next | GGUF IQ3_S | on | 262,144 | 1,430 (29–30 a layer) | 44.6 tok/s | 3,067 tok/s | 3,240 tok/s | 35.7 tok/s | 1.5987 |
| | | off | 196,416 | 1 a layer | 39.5 tok/s | 267 tok/s | 269 tok/s | 39.2 tok/s | 1.5947 |
| Qwen3.8-Flash-Next | bf16 (p12+P12B) | on | 262,144 | 354 (7–8 a layer) | 35.4 tok/s | 1,448 tok/s | 1,679 tok/s | 29.5 tok/s | 1.5784 |
| | bf16 | off | 6,784 | 1 a layer | 21.1 tok/s | does not fit the pool | does not fit the pool | | 1.5775 |
| Qwen3.5-35B-A3B | bf16 (p12+P12B) | on | 262,144 | 1,982 (49–50 a layer) | 79.3 tok/s | 7,462 tok/s | 4,314 tok/s | 47.6 tok/s | 1.7758 |
| | bf16 | off | 262,144 | 3 a layer | 36.2 tok/s | 227 tok/s | 223 tok/s | 32.2 tok/s | 1.7755 |
| Gemma 4 26B-A4B | bf16 (p12+P12B) | on | 262,144 | 721 (24–25 a layer) | 75.7 tok/s | 3,270 tok/s | 1,487 tok/s | 31.9 tok/s | 10.1329 |
| | bf16 | off | 31,762 | 1 a layer | 28.5 tok/s | 132 tok/s (30,762 tokens) | does not fit the pool | | 10.1983 |

- Long decode reads 131K tokens of KV each step, and on `on` rows a 131K prompt reclaims card VRAM borrowed by hot slots (from free KV pages or free driver memory); those slots return once KV rows are freed.
- GLM runs without hot slots in both because its config directory holds no expert tensors.

## Install and serve

### Requirements

- Linux with one or more NVIDIA GPUs (CUDA) and host RAM for the experts plus host KV. AMD/Intel GPUs are not supported.
- An existing KTransformers + SGLang Python venv (`SGLang` + `kt-kernel`), upstream or with your own patches.
- An MoE checkpoint (dense-only models have no CPU experts and are rejected at launch).

For a turnkey installation of SGLang, kt-kernel and Yuzuri together, see the demo recipe [yuzuri-deepseek-v4.1-flash-1017](https://github.com/05yuki/yuzuri-deepseek-v4.1-flash-1017).

### Install

```sh
git clone https://github.com/05yuki/yuzuri.git
yuzuri/setup.sh --package <the server's venv>
```

`setup.sh --package` verifies hook imports on CPU first, builds `libkv_vmm.so` and `libyuzuri_p12.so` (when `nvcc` is present), installs matching `nvidia-cuda-tileiras` when `nvidia-cuda-nvcc` is in the venv, writes `yuzuri.pth`, and reports any kt-kernel C++ build gaps (`tools/check-kt-kernel.py`). SGLang, kt-kernel and FlashInfer are never modified in place; the six Python edits in `patches/` are loaded as cached copies under `~/.cache/yuzuri` (`YUZURI_CACHE`). Run `tools/install-pth.py <venv> --remove` to undo.

### Serve

```sh
yuzuri/tools/serve.py --package --venv <the server's venv> --config-dir <checkpoint dir> --tp 1
```

- `--tp 1` uses one card and its CPU socket; `--tp 2` uses two cards (one rank per socket).
- The profile is derived from the checkpoint's safetensors headers and config (no hardcoded model list); `--dry-run` prints the sizing arithmetic and exits.
- Listens on `127.0.0.1:8080` (OpenAI-compatible API). Use `--host 0.0.0.0` to expose on the network and `--server-arg="--api-key <key>"` to require a key.

### Several models on the same cards

`tools/front.py` parks idle servers in host memory (keeping their prefix caches) and resumes the requested model on demand (~2 s switch on two 16 GB cards):

```sh
yuzuri/tools/front.py --port 8000 --serve-arg "--package --venv <the server's venv> --tp 2" \
    --model <checkpoint dir A> --model <checkpoint dir B>
```

See [docs/details.md](docs/details.md#several-models-on-the-same-cards) for park/resume timings, residual VRAM, `--backend`, and `YUZURI_PARK=1`.

## Limits and SGLang compatibility

- **Concurrency.** One request runs at a time by default; `serve.py --max-running-requests 4` enables batched decode (long prompts pause other streams while prefilling). See [docs/details.md](docs/details.md#benchmark-methodology) for 4-request measurements.
- **Hardware scope.** NVIDIA CUDA only (relies on CUDA VMM `cuMemAddressReserve`/`cuMemMap` and FlashInfer/p12 CUDA kernels). Measured on SM120 16 GB at TP=1 and TP=2; EP, DP attention and PP are not tested.
- **Host RAM and startup.** Host KV at 1M context requires host RAM for the full pool; launch takes minutes while kt-kernel pins experts. First launch on new cards calibrates prefill memory cost and caches it.
- **SGLang versions.** Yuzuri pins no SGLang version; hooks inspect function signatures rather than source lines and print their status (`on`, `tree`, `off`, `gone`, `idle`) under `[yuzuri-features]`. Check a new SGLang commit on CPU before launch with `<server venv>/bin/python tools/check-hooks.py`. See [docs/details.md](docs/details.md#checked-against) for tested SGLang commits.
- **Environment variables.** No variables are needed on a first run; see [docs/env.md](docs/env.md) for the complete code-generated list (`python3 tools/list-env.py --check`).

## Tests

```sh
python -m unittest discover -s tests
```

Runs without SGLang or a GPU (hook seams, feature/manifest/doc tables, env-list parity, planner and `p12` linear checks). See [docs/details.md](docs/details.md#tests) for `tools/ref-nll-hf.py` and GPU checks (`tests/gpu/test_kv_vmm.py`, `tools/test_gpu_parts.py`).

## Related work

- [LLM-Fold12](https://github.com/05yuki/LLM-Fold12) — exact 12-bit lossless BF16 weight packing (`p12`), integrated into Yuzuri's BF16 linear, MoE and hot-lend paths.
- [Strata](https://github.com/Niko1221/Strata) — lends GPU expert-cache slots to the prompt path inside its own engine; Yuzuri lends dense weights and KV pool pages as well, inside SGLang.

## License

Apache-2.0, like KTransformers and SGLang. No SGLang file is carried (`python/yuzuri/tree/` holds Yuzuri's own modules; see `python/yuzuri/NOTICE`). GGUF matmul kernels under `kt_gguf_moe_mmq/llama_mmq/` are derived from llama.cpp (MIT, `LICENSES/MIT-llama.cpp.txt`).
