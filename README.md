# Orbiq Engine

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)]()
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%2B_(Header--Free_AOT_PTX)-76B900.svg)]()
[![C11 ABI](https://img.shields.io/badge/ABI-Strict_C11_v1-orange.svg)](./include/orbiq/engine.h)

**Standalone, zero-PyTorch C++20 + open-CUDA inference runtime for `.omoe` v1 quantized Sparse-MoE models.**

`OrbiqLabs/orbiq-engine` runs full **256-expert, 35.9B-parameter Fish Audio Drama-3** speech synthesis and zero-shot voice cloning natively on consumer NVIDIA GPUs (`sm_75+`) — starting from a **6 GB RTX 2060** (`<= 4.23 GiB` measured peak VRAM) up to 24 GB+ cards — with **zero PyTorch**, **zero CUDA Toolkit at runtime**, and **zero register spills (`87/87` CUDA kernels `loc = 0 B`)**.

---

## Highlights (Measured on RTX 2060 6 GB, `sm_75`, `Tier H`)

| Metric | `OrbiqProject/drama-3-Orbiq-Q2-Fast` (`Q2_KWT_V4_W3`) | `OrbiqProject/drama-3-Orbiq-Q2-Pro` (`Q2_KWT_ALU_F12`, **0 B LUT**) |
|---|---:|---:|
| **Model Footprint (`.omoe` v1)** | `9.678 GiB` (`31,525` tensors) | `9.678 GiB` (`31,525` tensors) |
| **Peak VRAM (6 GB WDDM `Tier H`)** | **`4,185.6 MiB`** (`<= 4,900 MiB` cap) | **`4,219.5 MiB`** (`<= 4,900 MiB` cap) |
| **Warm-LRU Decode Speed (64 frames)** | **`18.23 tok/s`** (`0.846×` RT) | **`29.01 tok/s`** (**`1.347×` faster than real-time**) |
| **L2-Cold Expert GEMV (`512×2048`, `N=1`)** | **`13.12 µs`** | **`14.34 µs`** |
| **L2-Cold Prefill GEMM (`512×2048`, `N=32`)** | **`46.82 µs`** (`8.97×` / tok) | **`53.25 µs`** (`8.62×` / tok) |
| **Causal 44.1 kHz Modded-DAC** | `404.38 MiB` FP16 (`33.4×` RT, `0.00` streaming err) | `404.38 MiB` FP16 (`33.4×` RT, `0.00` streaming err) |
| **AOT-PTX Spill Audit** | **`87 / 87` kernels `loc = 0 B`**, `fast_math = false` | **`87 / 87` kernels `loc = 0 B`**, `fast_math = false` |

> `audio_rtf = audio_duration_s / (decode_ms / 1000)` where `>= 1.0×` is faster than real-time. See [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) for complete verbatim `ADR-001` cold/warm telemetry, NVML clocks/temperatures, and acoustic verification tables.

---

## Key Capabilities

- **Zero-PyTorch Native Runtime:** Directly mmaps `.omoe` v1 weights (`OmoeReader` with CRC32 + SHA-256 verification) and Fish Audio's `codec.pth` (`TorchZipReader` zero-copy `ZIP_STORED` + hardened Pickle VM) in pure C++20.
- **Zero-Toolkit Header-Free CUDA (`sm_75..sm_120+`):** All 9 `.cu` modules under `cuda/` are 100% header-free and AOT-compiled into `orbiq_engine.dll` / `liborbiq_engine.so` across `compute_75..compute_90` (`fast_math = false`). End users need only a standard NVIDIA display driver.
- **Automatic VRAM Tiering (`MemoryPlanner`):**
  - **`Tier H` (6–10 GB VRAM):** Pins all non-MoE weights + decoder-only FP16 DAC (`404.38 MiB`) in VRAM, caches `~2,911` hot experts in a zero-fragmentation GPU LRU slab with async pinned DMA overlap (or `--uva-zero-copy`), and borrows temporary tail slots via `DacTransientAllocator` for zero-leak voice cloning.
  - **`Tier M` (12–16 GB VRAM):** Keeps 100% of `q2-fast` / `q2-pro` experts resident in VRAM with full-step CUDA Graph capture (`B <= 4`).
  - **`Tier S` (24 GB+ VRAM):** Keeps 100% of models (including `Q4_KWT_L16` studio bundles) resident with full-step CUDA Graphs (`B <= 8`).
- **Strictly Causal Async Audio Streaming:** Overlaps 40-layer hybrid Gated DeltaNet + Full Attention + MoE + 13-layer Codebook-MTP generation with dedicated `dac_stream` 44.1 kHz decoding, `RefPrefixCache` (`15.8×–16.7×` warm voice-clone prefill speedup), and clean mid-stream cancellation (`ORBIQ_ERR_CANCELLED`, `0 B` leak).
- **Four First-Class Surfaces:**
  1. **Zero-PyTorch Python SDK** (`python/orbiq_engine`) with `from_pretrained("OrbiqProject/...")`
  2. **Standalone CLI** (`orbiq-cli`) for `--inspect`, `--verify`, and `--tts`
  3. **OpenAI-Compatible HTTP/1.1 Server** (`orbiq-server`: `/v1/audio/speech`, `/v1/models`, `/health`)
  4. **Stable C11 ABI Shared Library** (`include/orbiq/engine.h` -> `orbiq_engine.dll` / `liborbiq_engine.so`)

---

## Quickstart

### 1. Python SDK (Zero PyTorch + HuggingFace Auto-Download)

```bash
pip install -e ./python
```

```python
from orbiq_engine import OrbiqEngine

# Downloads and caches the .omoe v1 bundle via huggingface_hub, then runs natively in C++/CUDA
# Also supports "OrbiqProject/drama-3-Orbiq-Q2-Pro" (lookup-free 0 B LUT ALU codec)
with OrbiqEngine.from_pretrained("OrbiqProject/drama-3-Orbiq-Q2-Fast") as engine:
    info = engine.inspect()
    print(f"{info.architecture} ({info.release_profile}, {info.tensor_count} tensors)")

    # Text-to-speech -> 44.1 kHz PCM16 WAV
    tel = engine.save_wav(
        "Hello! Welcome to Orbiq Engine running natively on CUDA with zero PyTorch.",
        "out_en.wav",
        temperature=0.5,
        top_k=30,
        top_p=0.8,
        repetition_penalty=1.05,
    )
    print(f"{tel.tok_per_sec:.2f} tok/s | {tel.audio_rtf:.3f}x RT | {tel.peak_vram_bytes / 1048576:.1f} MiB")

    # Zero-shot voice cloning (44.1 kHz, 100% UTF-8 Vietnamese / English / multilingual)
    tel_clone = engine.save_wav(
        "Xin chào mọi người! Đây là giọng nói được tổng hợp trực tiếp bằng Orbiq Engine.",
        "out_vi_clone.wav",
        reference_wav_path="ref_voice.wav",
        reference_text="Transcript of ref_voice.wav",
        temperature=0.5,
        top_k=30,
        top_p=0.8,
        repetition_penalty=1.05,
    )
```

*(You can also open a pre-downloaded local folder directly with `OrbiqEngine.from_local("/path/to/bundle")`.)*

### 2. Standalone CLI (`orbiq-cli`)

```bash
# Inspect and verify a local .omoe bundle (zero GPU allocation)
./zig-out/bin/orbiq-cli --inspect /path/to/release_drama3_q2_fast --json
./zig-out/bin/orbiq-cli --verify  /path/to/release_drama3_q2_fast --full-sha256

# Synthesize English speech
./zig-out/bin/orbiq-cli --tts \
  --model /path/to/release_drama3_q2_fast \
  --prompt "Hello! Welcome to Orbiq Engine running natively on CUDA." \
  --temperature 0.5 --top-k 30 --top-p 0.8 --rep-penalty 1.05 \
  --out out_en.wav --json

# Zero-shot voice cloning (works identically with Q2-Fast and Q2-Pro)
./zig-out/bin/orbiq-cli --tts \
  --model /path/to/release_drama3_q2_pro \
  --prompt "Xin chào mọi người! Đây là giọng nói tiếng Việt tổng hợp bởi Orbiq Engine." \
  --voice-ref ref_voice.wav \
  --ref-text "Exact transcript of ref_voice.wav" \
  --out out_vi_clone.wav --json
```

### 3. OpenAI-Compatible HTTP Server (`orbiq-server`)

```bash
./zig-out/bin/orbiq-server --model /path/to/release_drama3_q2_fast --host 127.0.0.1 --port 8080
```

```bash
curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "drama-3",
    "input": "Hello from Orbiq Engine HTTP server!",
    "response_format": "wav",
    "temperature": 0.5
  }' \
  --output speech.wav
```

Supports `"response_format": "wav"` (full 44.1 kHz mono PCM16 RIFF WAV), `"pcm"` (HTTP/1.1 chunked real-time 16-bit signed LE PCM streaming, `Content-Type: audio/pcm`), and `"pcm_f32"` (HTTP/1.1 chunked real-time 32-bit float PCM streaming, `Content-Type: application/octet-stream`) — all streaming formats support immediate GPU cancellation on client disconnect, plus optional `"voice_ref_base64"` and `"ref_text"`.

### 4. Stable C11 ABI (`include/orbiq/engine.h`)

```c
#include "orbiq/engine.h"
#include <stdio.h>
#include <string.h>

static int on_pcm(const float* pcm, size_t n, uint32_t sr, void* ud) {
    (void)pcm; (void)ud;
    printf("received %zu samples @ %u Hz\n", n, sr);
    return 0; /* return non-zero to cancel cleanly with ORBIQ_ERR_CANCELLED */
}

int main(void) {
    orbiq_open_options_t opts;
    orbiq_open_options_default(&opts);

    orbiq_engine_t* engine = NULL;
    if (orbiq_engine_open("/path/to/release_drama3_q2_fast", &opts, &engine) != ORBIQ_OK) {
        fprintf(stderr, "open error: %s\n", orbiq_last_error());
        return 1;
    }

    orbiq_tts_params_t params;
    orbiq_tts_params_default(&params);
    orbiq_telemetry_t tel = { .struct_size = sizeof(orbiq_telemetry_t) };

    const char* text = "Hello from strict C11 ABI!";
    orbiq_engine_synthesize_tts(engine, text, strlen(text), &params, on_pcm, NULL, &tel);
    orbiq_engine_close(engine);
    return 0;
}
```

---

## Building from Source

### Option A: Single-Command Zig Build (Zero MSVC / Zero CUDA Toolkit Install)

Requires Zig `0.17+` and a build-time `nvrtc` shared library (`nvrtc64_120_0.dll` / `libnvrtc.so`, pointed to via `-Dnvrtc-dir=<path>` or `ORBIQ_NVRTC_DIR`):

```bash
# Build all libraries, orbiq_engine.dll/.so, orbiq-cli, orbiq-server, and orbiq-bench
zig build -Dnvrtc-dir=/path/to/nvrtc/lib

# Run the complete sequential verification suite (C11 ABI, format, 87-kernel CUDA parity, DAC, Tier H/Graphs, Drama-3, HTTP/C API, Dual-Bundle E2E)
zig build test-all --summary all

# Run zero-PyTorch Python SDK tests
pytest python/tests/ -v
```

### Option B: Cross-Platform CMake (Windows MSVC / Linux GCC & Clang)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DORBIQ_NVRTC_DIR=/path/to/nvrtc/lib
cmake --build build -j
ctest --test-dir build --output-on-failure -j1
```

---

## Documentation & Layout

- **[`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md)** — 6-layer acyclic OOP architecture, complete 87-kernel AOT-PTX catalog, `Tier S / M / H` memory planning, `ExpertLruCache` + `DacTransientAllocator`, `CudaGraphCache`, and v1.1 MoE LLM extensibility.
- **[`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md)** — Verbatim `ADR-001` micro-benchmarks, E2E telemetry, causal DAC & `RefPrefixCache` measurements, and verified WAV metrics.
- **[`include/orbiq/engine.h`](./include/orbiq/engine.h)** & **[`include/orbiq/omoe_format.h`](./include/orbiq/omoe_format.h)** — Public C11 runtime ABI and `.omoe` v1 container definitions.
- **[`cuda/`](./cuda/)** — Open-source, header-free `.cu` CUDA kernels (`rht`, `repack`, `codec_v4_w3`, `codec_alu_f12`, `codec_q4_l16`, `ops_norm_rope_sample`, `ops_deltanet`, `ops_attention`, `ops_dac`).

---

## License

Licensed under the [Apache License, Version 2.0](./LICENSE).
