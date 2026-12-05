# Perplexity-1.3-86

Standalone C++20 / CUDA inference engine for [`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3), written specifically for NVIDIA Ampere (`sm_86`) GPUs.

The entire runtime compiles to a single ~1.4 MB binary with no Python, PyTorch, or vLLM dependencies. It loads the unmodified BF16 HuggingFace SafeTensors checkpoint directly, quantizes linear weights on GPU at startup, and serves the full Perplexity v4 decision, vision, and span-location API in **4.5 GiB VRAM** with a **7-second cold boot**.

---

## Why a Custom Engine?

`perplexity-ai/pplx-decider-flash-v1.3` uses a noncausal Qwen3.5-4B hybrid backbone (24 causal Gated DeltaNet layers + 8 noncausal full-attention layers), an external 255-way `readout.safetensors` head evaluated at `<|fim_suffix|>` markers, a 24-block ViT, and a LoRA + FP32 SpanHead v3 Locate adapter. Existing inference stacks leave major gaps on `sm_86` Ampere GPUs (RTX 3060 / 3070 / 3080 / 3090, A10, A4000, A5000, A6000):

| Runtime | Support for `pplx-decider-flash-v1.3` | Notes |
|---|---|---|
| **vLLM** (`v0.30.0` & `main`) | **Unsupported** | `Qwen3_5Model` noncausal backbone and external `readout.safetensors` are not implemented |
| **SGLang** (`v1.0.0`) | **Unsupported** | Fails at startup: `decision_config.json format_version 2 is not supported, only version 1 is` |
| **Official `pplx_decider` (PyTorch / Transformers)** | Supported (Python library) | `8.46 GiB` BF16 weights alone, no HTTP server, single-lock serialized execution; PyTorch + `fla` + `bitsandbytes` INT8/NF4 runs **1.4x–5.5x slower** on the same `sm_86` GPU |
| **`Perplexity-1.3-86` (Custom `sm_86` W8A8)** | **Supported (standalone server)** | Single 1.4 MB C++20/CUDA binary, **`4.5 GiB` VRAM**, **`5.7–7.0 s` startup**, full `sm_86` INT8 IMMA Tensor Core throughput, dynamic batching, and 3-tier LRU caching |

In addition, GA102/GA104 `sm_86` GPUs throttle BF16/FP16 Tensor Cores with FP32 accumulation to half rate, while INT8 IMMA (`m16n8k32`, INT32 accumulate) executes at full 4x throughput and halves linear weight memory bandwidth. `Perplexity-1.3-86` targets that hardware characteristic directly in CUDA.

---

## Benchmarks

All measurements evaluate the **exact same checkpoint (`perplexity-ai/pplx-decider-flash-v1.3`)** on the **exact same `sm_86` test machine**: **Intel Core i9-12900H** (14C/20T, 31 GiB RAM) + **NVIDIA GeForce RTX 3070 Ti Laptop GPU** (`sm_86`, 80W TDP, Driver 590.48, CUDA 13.0). Higher-power desktop/workstation `sm_86` cards (RTX 3080 / 3090, A10, A4000–A6000) scale proportionally with SM count, clock speed, and memory bandwidth.

Every engine-vs-engine chart compares identical prompts, identical images, and the **same evaluation mode** (`separate` vs `separate`, and `isolated` vs `isolated`), with all server caches disabled (`DECIDER_CACHE_SIZE=0`, `DECIDER_VISION_CACHE_SIZE=0`). PyTorch CUDA baselines use `torch 2.13`, `transformers 5.17.0`, `bitsandbytes 0.50.2`, and `flash-linear-attention 0.6.1` (`fla`) Triton Gated DeltaNet kernels (the 8 GiB test card cannot hold 8.46 GiB BF16 weights + activations, so GPU baselines use 8-bit INT8 and 4-bit NF4).

### Same-Model GPU Latency — `mode="separate"`

![Same-Model GPU Inference Latency (separate mode)](docs/assets/latency_separate.png)

| Workload (`mode="separate"`, uncached) | Tokens | `Perplexity-1.3-86` (W8A8 INT8) | PyTorch + FLA + `bnb` INT8 | PyTorch + FLA + `bnb` NF4 (4-bit) | Speedup vs PyTorch INT8 |
|---|---:|---:|---:|---:|---:|
| **1Q Short** (`noul`) | 97 | **29.1 ms** | 160.9 ms | 81.4 ms | **5.5x** |
| **3Q Mixed** (`choice`/`noul`/`score`) | 297 | **70.0 ms** | 185.4 ms | 191.7 ms | **2.6x** |
| **2Q Receipt Image** (ViT + Dec) | 767 | **203.0 ms** | 625.4 ms | 655.1 ms | **3.1x** |
| **1Q Long Doc** (`noul`) | 7,056 | **1,886.4 ms** | 4,421.9 ms | 4,761.2 ms | **2.3x** |
| **5Q Medium Doc** (5×~2K seq) | 10,216 | **2,125.4 ms** | 4,163.8 ms | 5,594.0 ms | **2.0x** |

### Same-Model GPU Latency — `mode="isolated"`

In `isolated` mode, multi-question requests share a single state pass across all questions instead of re-encoding the state once per question.

![Same-Model GPU Inference Latency (isolated mode)](docs/assets/latency_isolated.png)

| Workload (`mode="isolated"`, uncached) | Tokens | `Perplexity-1.3-86` (W8A8 INT8) | PyTorch + FLA + `bnb` INT8 | PyTorch + FLA + `bnb` NF4 (4-bit) | Speedup vs PyTorch INT8 |
|---|---:|---:|---:|---:|---:|
| **1Q Short** (`noul`) | 97 | **30.8 ms** | 126.0 ms | 79.7 ms | **4.1x** |
| **3Q Mixed** (`choice`/`noul`/`score`) | 157 | **61.4 ms** | 213.9 ms | 175.3 ms | **3.5x** |
| **2Q Receipt Image** (ViT + Dec) | 411 | **165.4 ms** | 380.4 ms | 381.6 ms | **2.3x** |
| **5Q Medium Doc** (shared state) | 2,148 | **529.5 ms** | 2,041.5 ms | 2,207.1 ms | **3.9x** |
| **1Q Long Doc** (`noul`) | 7,056 | **2,101.6 ms** | 2,964.0 ms | 3,743.6 ms | **1.4x** |

### Memory Footprint & Speedup Summary

![Memory Efficiency and GPU Speedup Summary](docs/assets/memory_and_speedup.png)

| Runtime (`pplx-decider-flash-v1.3`) | Loaded VRAM | Peak VRAM (10K tok) | Startup / Model Load |
|---|---:|---:|---:|
| Official `pplx_decider` (PyTorch BF16) | 8,658 MiB (weights only) | — | — |
| PyTorch + FLA + `bnb` INT8 (CUDA) | 5,213 MiB | 7,231 MiB | 8.8 s (Python load) |
| PyTorch + FLA + `bnb` NF4 (4-bit CUDA) | 3,379 MiB | 5,003 MiB | 3.2 s (Python load) |
| **`Perplexity-1.3-86` (`sm_86` W8A8 INT8)** | **4,609 MiB** | **Shrinks to 4,591 MiB** | **5.7 s warm / 7.0 s cold (HTTP ready)** |

Keeping steady-state VRAM at `4.5 GiB` (47% below BF16 weights alone) allows `Perplexity-1.3-86` to run 32K contexts cleanly on 8 GiB cards or co-host alongside larger generative and embedding models on 12–24 GiB `sm_86` GPUs such as the RTX 3080, RTX 3090, A10, or A4000.

### Concurrency Scaling (Dynamic Micro-Batching)

![Concurrency Scaling](docs/assets/concurrency_scaling.png)

Uncached throughput across unique ~95-token requests (`DECIDER_BATCH_WAIT_US=0`, 32 HTTP workers, `DECIDER_MAX_PACK=8192`):

| Concurrent Clients | Throughput | Input Tok/s | p50 Latency | p95 Latency | Avg Jobs / GPU Batch |
|---:|---:|---:|---:|---:|---:|
| 1 | 31.9 req/s | 3,018 | 31.0 ms | 40.9 ms | 1.00 |
| 2 | 35.0 req/s | 3,356 | 57.1 ms | 57.4 ms | 1.00 |
| 4 | 42.2 req/s | 4,048 | 96.5 ms | 96.9 ms | 2.00 |
| 8 | 46.4 req/s | 4,454 | 172.4 ms | 175.0 ms | 4.00 |
| **16** | **51.6 req/s** | **4,956** | **307.9 ms** | **311.8 ms** | **8.00** |
| 32 | 50.5 req/s | 4,882 | 609.0 ms | 617.4 ms | 10.67 |

### Long-Context Scaling & 3-Tier Caching

![Context Scaling and Cache Speedups](docs/assets/context_and_cache.png)

---

## Numerical Parity

Verified against the official PyTorch BF16 `pplx_decider` reference implementation across all 4 question types and multimodal inputs:

| Test Case | Metric | PyTorch BF16 Reference | `Perplexity-1.3-86` (Hadamard-256 W8A8) | Delta |
|---|---|---:|---:|---:|
| Choice (`team`, `outcome`, `category`) | Max probability diff | 100% match | 100% match | `max \|Δp\| = 0.0000` |
| Score (`frustration`, 0–3) | Expected score | `1.4337` | `1.4360` | `\|Δs\| = 0.0024` |
| Noul (`urgent`, borderline) | Probability | `0.4670` | `0.4556` | `\|Δp\| = 0.0114` |
| Noul (`refund_needed`, borderline) | Probability | `0.4643` | `0.4500` | `\|Δp\| = 0.0143` |
| Vision Noul (`is_receipt`) | Probability | `0.9618` | `0.9594` | `\|Δp\| = 0.0024` |
| Locate (`401`, `Pune`, `Jane Doe`, `Acme Corp`, `$1,250.00`) | Character offsets | 5/5 exact | 5/5 exact | Exact match |

Unrotated per-token W8A8 exhibited a `0.23` probability drift on `refund_needed` due to Qwen3.5 activation outlier channels; fusing a deterministic 256-point randomized Walsh-Hadamard transform into load-time weight quantization and online warp-register activation quantization reduced that drift to `0.0143` at zero runtime memory overhead.

---

## Architecture

### Model Coverage
- **Backbone (32 layers)**: 24 causal Gated DeltaNet layers (`in_proj_qkv/z/a/b`, depthwise causal Conv1D `k=4`, SiLU, L2-normalized Q/K, FP32 state recurrence, gated RMSNorm) + 8 noncausal/isolated full-attention layers (`D=256`, GQA 16:4, zero-centered QK-RMSNorm, partial interleaved M-RoPE `[11, 11, 10]`, sigmoid output gate) + SwiGLU MLPs (`2560 -> 9216 -> 2560`).
- **Vision Encoder**: 24-block ViT (`D=1024`, 16 heads, axial 2D RoPE, bilinearly interpolated `48x48` positional embeddings, `2x2` spatial PatchMerger) with native `libjpeg-turbo`, `libpng`, `libwebp`, and Pillow-compatible Catmull-Rom bicubic preprocessing.
- **Readout & Locate**: Native 255-way calibrated readout (`readout.safetensors`) with pruned last-layer execution (computing Q, attention, O-proj, and MLP only on marker tokens), plus Locate LoRA (`rank=64`, exact BF16 overlay) and FP32 SpanHead v3.

### `sm_86` Optimizations
- **Online Randomized Hadamard W8A8 (`kernels/linear.cuh`)**: Single-pass 256-point Walsh-Hadamard transform with per-column Rademacher signs executed inside warp registers (`__shfl_xor_sync`), feeding `cublasGemmEx(CUBLAS_COMPUTE_32I)` INT8 IMMA Tensor Cores. Weights are rotated and quantized on GPU at load time (~25 ms across all 3.5B linear parameters).
- **Chunked WY Tensor Core Gated DeltaNet (`kernels/deltanet.cuh`)**: `chunk_size=64` WY representation with batched cuBLAS GEMMs, 64x64 unit-lower-triangular inversion, and an `mma.sync.aligned.m16n8k16` Tensor Core chunk scan (7.4x faster than sequential token recurrence), super-chunked at 2,048 tokens to cap scratch memory; segments `<= 48` tokens use a register-resident fused kernel.
- **Native FlashAttention-2 (`kernels/attention.cuh`)**: Custom `sm_86` `mma.sync.m16n8k16` FlashAttention-2 supporting `D=64` (ViT) and `D=256` (decoder) with 2-range block-sparse KV masks for `isolated` mode.
- **Memory Layout (`engine.cuh`)**: Keeps the 1.27 GB token embedding table in pinned host RAM, aliases decoder activation buffers (~42 KB/token), chunks W8A8 INT32 outputs and MLP activations at 2,048 tokens, and shrinks transient allocations after sequences `> 4,096` tokens.
- **Concurrency & Caching (`engine.cuh`, `cache.hpp`)**: Dedicated GPU worker thread with zero-idle-wait cross-request micro-batching (packing concurrent same-mode requests up to 8,192 tokens per pass), Locate fairness, HTTP `503` backpressure, and 3 host-RAM LRU caches (per-unit decision logits with partial-request hit merging, Locate spans, and post-ViT vision embeddings).

---

## Repository Layout

```text
.
├── CMakeLists.txt
├── LICENSE
├── Makefile
├── docker/
│   ├── Dockerfile
│   └── compose.yaml
├── docs/
│   └── assets/
├── include/
│   └── pplx86/
│       ├── cache.hpp
│       ├── cuda_utils.cuh
│       ├── engine.cuh
│       ├── http_server.hpp
│       ├── image_preprocess.hpp
│       ├── safetensors.hpp
│       ├── tokenizer.hpp
│       └── kernels/
│           ├── attention.cuh
│           ├── common.cuh
│           ├── deltanet.cuh
│           ├── linear.cuh
│           └── vision.cuh
├── scripts/
│   ├── benchmark.py
│   └── smoke_test.py
└── src/
    └── main.cu
```

---

## Quickstart

### Prerequisites
- NVIDIA GPU with Compute Capability `sm_86` (RTX 3060 / 3070 / 3070 Ti / 3080 / 3090 / A10 / A4000) — other Ampere/Ada/Hopper GPUs work by setting `SM=80|89|90`
- Local copy of [`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) (stock BF16 SafeTensors + `readout.safetensors` + `tokenizer.json` + optional `locate-span/`)
- Docker with NVIDIA Container Toolkit (or local CUDA Toolkit 12.x/13.x + `g++`)

Download the stock HuggingFace weights:

```bash
huggingface-cli download perplexity-ai/pplx-decider-flash-v1.3 --local-dir ./models/pplx-decider-flash-v1.3
```

### Option 1: Docker Compose

```bash
MODEL_DIR=$(pwd)/models/pplx-decider-flash-v1.3 docker compose -f docker/compose.yaml up --build -d
```

To build against a specific CUDA devel image or target architecture:

```bash
docker build -f docker/Dockerfile \
  --build-arg CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04 \
  --build-arg SM=86 \
  -t pplx-decider-sm86:latest .
```

### Option 2: Native Build (`Makefile` or CMake)

Install system dependencies on Ubuntu/Debian:

```bash
sudo apt-get install -y g++ make libpcre2-dev libutf8proc-dev nlohmann-json3-dev \
  libjpeg-turbo8-dev libpng-dev libwebp-dev
```

Build and run:

```bash
make SM=86 CXX_ARCH=native
./build/pplx-decider-server --model ./models/pplx-decider-flash-v1.3 --host 127.0.0.1 --port 8741
```

Or with CMake:

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j
./build/pplx-decider-server --model ./models/pplx-decider-flash-v1.3
```

---

## HTTP API

Implements the Perplexity Decider / System One v4 HTTP protocol:

| Endpoint | Method | Description |
|---|---|---|
| `/v1/decisions` | `POST` | Decision (`choice`, `noul`, `score`) and `locate` inference (JSON, JSON array, or `multipart/form-data`) |
| `/v1/systemone` | `POST` | Alias for `/v1/decisions` |
| `/api/alpha/decisions` | `POST` | Alias for `/v1/decisions` |
| `/v1/logits` | `POST` | Raw pre-temperature readout logits |
| `/v1/models` | `GET` | Model metadata in OpenAI list format |
| `/health` | `GET` | Health status, capabilities, cache stats, and batching telemetry |

### Example Request

```bash
curl -s http://127.0.0.1:8741/v1/decisions \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "isolated",
    "state": "Invoice #INV-2026-441 from Acme Corp was approved by Jane Doe for $1,250.00.",
    "questions": {
      "category": {
        "type": "choice",
        "criteria": {
          "invoice": "Billing invoice or payment record",
          "support": "Technical support request"
        }
      },
      "approved": {
        "type": "noul",
        "instructions": "Has this document been approved?"
      },
      "approver": {
        "type": "locate",
        "instructions": "Person who approved the invoice"
      }
    }
  }' | jq .
```

### Verification & Benchmarking

```bash
python3 scripts/smoke_test.py http://127.0.0.1:8741
python3 scripts/benchmark.py http://127.0.0.1:8741 --iters 5
```

---

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `/models/pplx-decider-flash-v1.3` | Path to local model directory |
| `HOST` | `0.0.0.0` | Listen address |
| `PORT` | `8741` | Listen port |
| `DECIDER_MODE` | `separate` | Default evaluation mode (`separate` or `isolated`) |
| `MAX_LENGTH` | `32768` | Maximum sequence length in tokens |
| `MAX_IMAGES` | `8` | Maximum images per request |
| `HTTP_WORKERS` | `32` | POSIX HTTP worker thread count |
| `DECIDER_W8A8` | `1` | Enable W8A8 INT8 IMMA Tensor Cores (`0` forces W8A16) |
| `DECIDER_HADAMARD` | `1` | Enable randomized 256-pt Walsh-Hadamard rotation |
| `DECIDER_CACHE_SIZE` | `4096` | Per-unit decision LRU cache entries (`0` disables) |
| `DECIDER_VISION_CACHE_SIZE` | `64` | Post-ViT vision embedding LRU cache entries (`0` disables) |
| `DECIDER_MAX_PACK` | `8192` | Maximum tokens packed into one coalesced GPU batch |
| `DECIDER_MAX_QUEUE` | `128` | Maximum queued requests before returning HTTP `503` |
| `DECIDER_BATCH_WAIT_US` | `0` | Optional idle micro-batching delay in microseconds |

---

## Limitations

- Single-GPU only (targets one CUDA device via `CUDA_VISIBLE_DEVICES`).
- Single-pass inference (`effort: fast`); multi-pass ensemble tiers are not implemented.
- Images must be supplied as `data:image/...;base64,...` URIs, `multipart/form-data` uploads, or local paths; remote HTTP image URLs are not fetched by the server.
- Plain HTTP/1.1 with no built-in TLS or authentication; deploy behind a reverse proxy if exposing outside a trusted network.

---

## License

MIT License — see [LICENSE](LICENSE).
