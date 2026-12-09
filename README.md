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
</p>

# Orbiq Engine

A C++20/CUDA runtime for `.omoe` quantized Sparse-MoE models. It runs [Fish Audio Drama-3](https://huggingface.co/fishaudio/drama-3), a 35.9B-parameter, 256-expert speech model with zero-shot voice cloning, at up to 3.4× real-time (`73 tok/s`) on a 6 GB RTX 2060.

No PyTorch, and no CUDA Toolkit on the target machine. An NVIDIA display driver is enough.

Listen to samples in five languages (reference voice next to output) on the model page: [`OrbiqProject/drama-3-OMOE`](https://huggingface.co/OrbiqProject/drama-3-OMOE).

## Highlights

- **Full model on 6 GB.** Load-time `U4_b64` zero-LUT DP4A dense slabs, INT8 MTP heads, FP16 DeltaNet state, and INT8 DAC weights fit cleanly in VRAM, leaving `~3,300` GPU Decayed-LFU expert slots (`~90–91.5%` warm hit rate) while cold experts stream over PCIe. Peak usage stays at `4,753 MiB` (`<= 4,900 MiB`).
- **2-bit with all experts kept.** The `OQ2_M` recipe (`Q2_IHT_F12` for experts, `Q4_KWT_L16` for dense) keeps all 256 experts per layer and needs no calibration data. One file, 9.68 GiB — zero disk format changes.
- **Zero-sync streaming & continuous batching.** Single CUDA Graph decode (`0.00 ms` host/WDDM stall), continuous batching (`B > 1` with `{1,2,4,8}` graph buckets), 4-voice LRU `RefPrefixCache`, VI/EN smart long-form chunking with rolling context + anti-loop guards, and async 44.1 kHz PCM decoding.
- **Self-contained kernels.** 180 CUDA kernels across `compute_75` through `compute_90` are compiled ahead of time to PTX with `loc = 0 B` (zero register spill) and `fast_math = false`.
- **Four ways in.** Python SDK, `orbiq-cli`, an OpenAI-compatible HTTP server, and a C11 shared library.

## Performance

`OQ2_M`, single stream, warm runs, `temperature=0.5, top_k=30, top_p=0.8, rep_penalty=1.05, seed=42`. Real-time factor is audio duration divided by decode time.

| GPU | Tier | Decode | Real-time | TTFA (TTS / voice clone) | Peak VRAM |
|---|---|---:|---:|---:|---:|
| RTX 2060 6 GB (`sm_75`) | H | 73.2 tok/s | **3.40×** | 712 ms / 657 ms | 4,753 MiB |
| NVIDIA L4 24 GB (`sm_89`) | S | 60.7 tok/s | **2.82×** | 651 ms / 730 ms | 12,308 MiB |

Cold runs, full-sentence runs, kernel micro-benchmarks and audio checks are in [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md).

### Memory tiers

The engine picks a tier from available VRAM.

| Tier | VRAM | What stays on the GPU |
|---|---|---|
| H | 6–10 GB | Dense layers, MTP heads, DAC decoder and an LFU cache of hot experts. Cold experts stream over PCIe. |
| M | 12–16 GB | All `OQ2_M` weights, full-step CUDA Graph replay, batch ≤ 4. |
| S | 24 GB+ | All weights, batch ≤ 8. Planned target for `OQ4_L`. |

## Quickstart

### Prebuilt binaries

[Releases](https://github.com/OrbiqLabs/orbiq-engine/releases) ship `orbiq-cli`, `orbiq-server`, `orbiq-bench`, the shared library and headers for Windows x64 (`.zip`) and Linux x64 (`.tar.gz`, glibc 2.28+). Unpack and run `bin/orbiq-cli` or `bin/orbiq-server`; the examples below use `./zig-out/bin/` for source builds. Weights are downloaded separately from [Hugging Face](https://huggingface.co/OrbiqProject/drama-3-OMOE).

### Python

```bash
pip install -e ./python
```

```python
from orbiq_engine import OrbiqEngine

# Downloads only drama-3-OQ2_M.omoe and the shared files
with OrbiqEngine.from_pretrained("OrbiqProject/drama-3-OMOE", quant="OQ2_M") as engine:
    tel = engine.save_wav("Hello! Welcome to Orbiq Engine.", "out_en.wav", temperature=0.5)
    print(f"{tel.tok_per_sec:.2f} tok/s | {tel.audio_rtf:.2f}x RT")

    # Voice cloning: a short reference WAV and its transcript
    engine.save_wav(
        "Xin chào mọi người! Đây là giọng nói được tổng hợp trực tiếp bằng Orbiq Engine.",
        "out_vi.wav",
        reference_wav_path="ref_voice.wav",
        reference_text="Transcript of ref_voice.wav",
        temperature=0.5,
    )
```

`"OrbiqProject/drama-3-OMOE:OQ2_M"` works as a shorthand. For a local copy use `OrbiqEngine.from_local("/path/to/drama-3-OMOE", quant="OQ2_M")`.

### CLI

```bash
# Inspect and verify a bundle
./zig-out/bin/orbiq-cli --inspect /path/to/drama-3-OMOE --quant OQ2_M --json
./zig-out/bin/orbiq-cli --verify  /path/to/drama-3-OMOE --quant OQ2_M --full-sha256

# Text to speech
./zig-out/bin/orbiq-cli --tts --model /path/to/drama-3-OMOE --quant OQ2_M \
  --prompt "Hello! Welcome to Orbiq Engine." --temperature 0.5 --out out_en.wav

# Voice cloning
./zig-out/bin/orbiq-cli --tts --model /path/to/drama-3-OMOE:OQ2_M \
  --prompt "Xin chào mọi người!" \
  --voice-ref ref_voice.wav --ref-text "Transcript of ref_voice.wav" \
  --out out_vi.wav
```

### HTTP server

```bash
./zig-out/bin/orbiq-server --model /path/to/drama-3-OMOE --quant OQ2_M --host 127.0.0.1 --port 8080
```

```bash
curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "drama-3", "input": "Hello from Orbiq Engine.", "response_format": "wav", "temperature": 0.5}' \
  --output speech.wav
```

`response_format` can be `wav` (44.1 kHz, 16-bit mono), `pcm` (chunked 16-bit PCM) or `pcm_f32` (chunked 32-bit float). For voice cloning, add `voice_ref_base64` and `ref_text`. If the client disconnects, generation stops.

### C11

```c
#include "orbiq/engine.h"
#include <stdio.h>
#include <string.h>

static int on_pcm(const float* pcm, size_t n, uint32_t sr, void* ud) {
    (void)pcm; (void)ud;
    printf("received %zu samples @ %u Hz\n", n, sr);
    return 0; /* return non-zero to cancel */
}

int main(void) {
    orbiq_open_options_t opts;
    orbiq_open_options_default(&opts);

    orbiq_engine_t* engine = NULL;
    if (orbiq_engine_open("/path/to/drama-3-OMOE:OQ2_M", &opts, &engine) != ORBIQ_OK) {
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

## Building from source

### Zig

Needs Zig 0.17+ and the NVRTC shared library at build time (`nvrtc64_120_0.dll` or `libnvrtc.so`). No MSVC or full CUDA Toolkit required.

```bash
zig build -Dnvrtc-dir=/path/to/nvrtc/lib
zig build test-all --summary all
pytest python/tests/ -v
```

### CMake (MSVC, GCC, Clang)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DORBIQ_NVRTC_DIR=/path/to/nvrtc/lib
cmake --build build -j
ctest --test-dir build --output-on-failure -j1
```

## Documentation

- [`docs/RECIPES.md`](./docs/RECIPES.md): codec IDs, recipes (`OQ2_M` to `OQ4_L`) and the multi-quant bundle layout.
- [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md): runtime layers, kernel layout, memory tiers, expert cache and CUDA Graphs.
- [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md): full benchmark logs and audio checks.
- [`include/orbiq/engine.h`](./include/orbiq/engine.h), [`include/orbiq/omoe_format.h`](./include/orbiq/omoe_format.h): C11 API and `.omoe` v1 format.

## License

The engine source code is licensed under [Apache 2.0](./LICENSE).

Model weights are not part of this repository. Drama-3 and the quantized [`drama-3-OMOE`](https://huggingface.co/OrbiqProject/drama-3-OMOE) files are distributed under the Fish Audio Research License; check its terms before commercial use.
