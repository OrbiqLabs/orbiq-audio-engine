<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/orbiq-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./assets/orbiq-logo-light.png">
    <img alt="Orbiq" src="./assets/orbiq-logo.png" width="320">
  </picture>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C.svg" alt="C++20">
  <img src="https://img.shields.io/badge/CUDA-sm__75%2B-76B900.svg" alt="CUDA sm_75+">
  <a href="./include/orbiq/engine.h"><img src="https://img.shields.io/badge/ABI-C11_v1-orange.svg" alt="C11 ABI"></a>
</p>

# Orbiq Engine

Standalone C++20 and CUDA inference runtime for `.omoe` v1 quantized Sparse-MoE models.

`orbiq-engine` runs the full 35.9B-parameter, 256-expert [Fish Audio Drama-3](https://huggingface.co/fishaudio/drama-3) speech synthesis and voice cloning model on consumer NVIDIA GPUs (`sm_75+`) starting from 6 GB VRAM. It does not require PyTorch or a local CUDA Toolkit installation at runtime, only a standard NVIDIA display driver.

## Overview

- **Native `.omoe` + DAC execution:** Memory-maps `.omoe` v1 weights (`OmoeReader` with CRC32 and SHA-256 checks) and loads `codec.pth` directly in C++20 (`TorchZipReader`).
- **Embedded AOT-PTX CUDA kernels:** All 8 `.cu` modules under [`cuda/`](./cuda/) are self-contained and compiled ahead of time for `compute_75` through `compute_90` (`fast_math = false`, 83/83 kernels verified with 0 bytes of local register spill).
- **Adaptive VRAM tiering:**
  - **Tier H (6–10 GB VRAM):** Keeps dense layers, MTP heads, and the FP16 DAC decoder (404 MiB) in VRAM, caches ~2,900 active experts on GPU, and overlaps cache-miss DMA from system RAM with shared-expert compute.
  - **Tier M (12–16 GB VRAM):** Keeps all 9.68 GiB of `Q2-Pro` weights resident in VRAM with CUDA Graph replay (`B <= 4`).
  - **Tier S (24 GB+ VRAM):** Full VRAM residency for larger batch sizes (`B <= 8`) and upcoming 4-bit studio models.
- **Causal audio streaming:** Runs the 40-layer hybrid DeltaNet/Attention/MoE backbone and 13-layer acoustic MTP alongside a dedicated CUDA stream for 44.1 kHz DAC decoding, with prefix caching for repeated voice references (`13.9×–16.7×` faster prefill) and clean mid-stream cancellation.
- **Interfaces:** Python SDK with HuggingFace Hub downloads, CLI (`orbiq-cli`), OpenAI-compatible HTTP server (`orbiq-server`), benchmarking tool (`orbiq-bench`), and a C11 shared library (`orbiq_engine.dll` / `liborbiq_engine.so`).

## Measured Performance (RTX 2060 6 GB, Tier H)

| Metric | [`drama-3-Orbiq-Q2-Pro`](https://huggingface.co/OrbiqProject/drama-3-Orbiq-Q2-Pro) |
|---|---:|
| MoE codec | `Q2_KWT_ALU_F12` (`L16_FSH5`, lookup-free) |
| Dense codec | `Q4_KWT_L16` (`V1_L16_WEYL_EM`) |
| Model size (`model.omoe`) | 9.68 GiB (31,525 tensors) |
| Peak VRAM (6 GB WDDM) | 4,408 MiB |
| Warm decode speed (64 frames, real speech `RMS=0.129`) | 16.58 tok/s (0.77× RT) staging / 16.75 tok/s (0.78× RT) UVA |
| Expert GEMV (`512×2048`, `N=1`, L2-cold) | 14.53 µs |
| Expert GEMM (`512×2048`, `N=32`, L2-cold) | 53.15 µs |
| Dense Q4 GEMV (`2048×4096`, `N=1`, L2-cold) | 79.90 µs |
| Causal FP16 DAC decoder | 404.4 MiB VRAM (33.4× RT) |

*`audio_rtf = audio_duration_s / decode_s` (`>= 1.0×` is faster than real-time). On 6 GB GPUs (`Tier H`), steady-state speed is PCIe expert-cache bound (~68% LRU hit across 2,911 of 10,240 experts); 12 GB+ GPUs (`Tier M`) keep all 9.68 GiB resident in VRAM with CUDA Graphs. Full cold/warm telemetry, clocks, temperatures, and audio checks are in [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md).*

## Quickstart

### Python SDK

```bash
pip install -e ./python
```

```python
from orbiq_engine import OrbiqEngine

# Downloads and caches the bundle via huggingface_hub, then runs in C++/CUDA
with OrbiqEngine.from_pretrained("OrbiqProject/drama-3-Orbiq-Q2-Pro") as engine:
    tel = engine.save_wav(
        "Hello! Welcome to Orbiq Engine.",
        "out_en.wav",
        temperature=0.5,
    )
    print(f"{tel.tok_per_sec:.2f} tok/s | {tel.audio_rtf:.2f}x RT")

    # Voice cloning from a short reference WAV + transcript
    engine.save_wav(
        "Xin chào mọi người! Đây là giọng nói được tổng hợp trực tiếp bằng Orbiq Engine.",
        "out_vi.wav",
        reference_wav_path="ref_voice.wav",
        reference_text="Transcript of ref_voice.wav",
        temperature=0.5,
    )
```

Local directories can be opened directly with `OrbiqEngine.from_local("/path/to/bundle")`.

### CLI (`orbiq-cli`)

```bash
# Inspect and verify a local bundle
./zig-out/bin/orbiq-cli --inspect /path/to/drama-3-Orbiq-Q2-Pro --json
./zig-out/bin/orbiq-cli --verify  /path/to/drama-3-Orbiq-Q2-Pro --full-sha256

# Text-to-speech
./zig-out/bin/orbiq-cli --tts \
  --model /path/to/drama-3-Orbiq-Q2-Pro \
  --prompt "Hello! Welcome to Orbiq Engine." \
  --temperature 0.5 \
  --out out_en.wav

# Voice cloning
./zig-out/bin/orbiq-cli --tts \
  --model /path/to/drama-3-Orbiq-Q2-Pro \
  --prompt "Xin chào mọi người!" \
  --voice-ref ref_voice.wav \
  --ref-text "Transcript of ref_voice.wav" \
  --out out_vi.wav
```

### HTTP Server (`orbiq-server`)

```bash
./zig-out/bin/orbiq-server --model /path/to/drama-3-Orbiq-Q2-Pro --host 127.0.0.1 --port 8080
```

```bash
curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "drama-3",
    "input": "Hello from Orbiq Engine.",
    "response_format": "wav",
    "temperature": 0.5
  }' \
  --output speech.wav
```

Supported `response_format` values:
- `wav`: 44.1 kHz mono 16-bit PCM RIFF WAV
- `pcm`: HTTP/1.1 chunked 16-bit signed little-endian PCM (`audio/pcm`)
- `pcm_f32`: HTTP/1.1 chunked 32-bit float PCM (`application/octet-stream`)

Voice cloning requests accept optional `voice_ref_base64` and `ref_text` fields. Client disconnects cancel active generation cleanly.

### C11 Library (`include/orbiq/engine.h`)

```c
#include "orbiq/engine.h"
#include <stdio.h>
#include <string.h>

static int on_pcm(const float* pcm, size_t n, uint32_t sr, void* ud) {
    (void)pcm; (void)ud;
    printf("received %zu samples @ %u Hz\n", n, sr);
    return 0; /* return non-zero to cancel cleanly */
}

int main(void) {
    orbiq_open_options_t opts;
    orbiq_open_options_default(&opts);

    orbiq_engine_t* engine = NULL;
    if (orbiq_engine_open("/path/to/drama-3-Orbiq-Q2-Pro", &opts, &engine) != ORBIQ_OK) {
        fprintf(stderr, "open error: %s\n", orbiq_last_error());
        return 1;
    }

    orbiq_tts_params_t params;
    orbiq_tts_params_default(&params);
    orbiq_telemetry_t tel = { .struct_size = sizeof(orbiq_telemetry_t) };

    const char* text = "Hello from C11.";
    orbiq_engine_synthesize_tts(engine, text, strlen(text), &params, on_pcm, NULL, &tel);
    orbiq_engine_close(engine);
    return 0;
}
```

## Building from Source

### Zig (single command, no MSVC or full CUDA Toolkit required)

Requires Zig `0.17+` and a build-time `nvrtc` shared library (`nvrtc64_120_0.dll` or `libnvrtc.so`, configured via `-Dnvrtc-dir=<path>` or `ORBIQ_NVRTC_DIR`):

```bash
zig build -Dnvrtc-dir=/path/to/nvrtc/lib
zig build test-all --summary all
pytest python/tests/ -v
```

### CMake (Windows MSVC / Linux GCC & Clang)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DORBIQ_NVRTC_DIR=/path/to/nvrtc/lib
cmake --build build -j
ctest --test-dir build --output-on-failure -j1
```

## Documentation

- [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md): Layered C++20 design, 83-kernel AOT-PTX layout, VRAM tiering, LRU cache, and CUDA Graphs.
- [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md): Verbatim RTX 2060 micro-benchmarks, cold/warm E2E runs, and audio verification metrics.
- [`include/orbiq/engine.h`](./include/orbiq/engine.h) & [`include/orbiq/omoe_format.h`](./include/orbiq/omoe_format.h): Public C11 API and `.omoe` v1 binary definitions.

## License

Licensed under the [Apache License, Version 2.0](./LICENSE).
