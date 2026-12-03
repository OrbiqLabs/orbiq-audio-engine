# Orbiq Engine — Benchmarks & Verification Ledger (`ADR-001`)

All metrics in this document are verbatim live hardware measurements collected on a single local consumer GPU, with clocks and temperatures logged directly from NVML and no extrapolations for untested GPUs.

> **Metric Definitions (Explicit):**
> - **`decode_tok_s`:** Audio frames (semantic+acoustic tokens) generated per second of decode wall time (`generated_tokens / (decode_ms / 1000)`).
> - **`audio_rtf` (Real-Time Speed Factor):** `audio_duration_s / (decode_ms / 1000)` where `audio_duration_s = audio_samples / 44100`. **`audio_rtf >= 1.0` means faster than real-time** (e.g., `1.347×` generates `1.347 s` of 44.1 kHz audio per `1.0 s` of decode time).
> - **`peak_vram_mib`:** Peak GPU memory delta measured via `cuMemGetInfo_v2()` against Windows WDDM `<= 4,900 MiB` hard ceiling on `Tier H`.

---

## 1. Test Hardware & Environment

| Field | Measured Value |
|---|---|
| **GPU** | NVIDIA GeForce RTX 2060 6 GB (`sm_75`, Turing, `6,143.56 MiB` physical VRAM) |
| **Display Driver** | NVIDIA `621.24` (Windows 10/11 WDDM, no CUDA Toolkit installed at runtime) |
| **Baseline Idle Telemetry** | `590 MiB` desktop VRAM used, `5,356 MiB` free, SM `300 MHz`, `48.1 °C`, `4%` GPU util |
| **Build Toolchain** | `zig build` (`-std=c++20 -O3 -Wall -Wextra -Werror`, `fast_math = false`) |
| **AOT-PTX Spill Audit** | **`83 / 83`** embedded kernels (`8` `.cu` modules × `5` arches `sm_75..90`) verified `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0 B` |
| **Target Model** | Fish Audio Drama-3-35B (`35.9B` params, `40` layers, `256` experts/layer, `top_k = 8`, `31,525` tensors, `9.678 GiB` `.omoe` v1):<br>`OrbiqProject/drama-3-Orbiq-Q2-Pro` (`Q2_KWT_ALU_F12:L16_FSH5` lookup-free 0 B LUT + `Q4_KWT_L16`) |
| **Execution Tier** | **`Tier H`** (6 GB WDDM budget `<= 4,900 MiB`, pinned non-MoE core + `~2,911`-slot GPU Expert LRU Cache + async pinned DMA) |

---

## 2. L2-Cold Codec Kernel Micro-Benchmarks (`orbiq-bench --mode all --json`)

Each benchmark cycles through **distinct weight pools exceeding the RTX 2060 3 MiB L2 cache** (`32` pools = `8.031 MiB` for Q2 MoE experts; `4` pools = `16.250 MiB` for dense Q4 layers), measuring 80 timed iterations after 10 warmups with live NVML clock/temperature logging:

| Bundle | Kernel / Shape | Codec (`Variant`) | `N` | Pools (`MiB`) | Median (`µs`) | Mean (`µs`) | Eff. BW (`GB/s`) | Per-Token Speedup vs `N=1` | SM Clock (`MHz`) | Temp (`°C`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q2-pro` | MoE Expert `[512 × 2048]` | `Q2_KWT_ALU_F12` (`L16_FSH5`, 0 B LUT) | `1` | `32` (`8.03`) | **`14.528`** | `14.796` | `18.82` | `1.00×` | `1365 -> 1365` | `50 -> 50` |
| `q2-pro` | MoE Expert `[512 × 2048]` | `Q2_KWT_ALU_F12` (`L16_FSH5`, 0 B LUT) | `32` | `32` (`8.03`) | **`53.152`** | `53.236` | `11.12` | **`8.75×`** | `1365 -> 1365` | `50 -> 50` |
| `q2-pro` | Dense `[2048 × 4096]` | `Q4_KWT_L16` (`V1_L16_WEYL_EM`) | `1` | `4` (`16.25`) | **`79.904`** | `80.152` | `53.62` | `1.00×` | `1365 -> 1365` | `50 -> 50` |
| `q2-pro` | Dense `[2048 × 4096]` | `Q4_KWT_L16` (`V1_L16_WEYL_EM`) | `32` | `4` (`16.25`) | **`554.368`** | `612.071` | `9.10` | **`4.61×`** | `1365 -> 1365` | `50 -> 50` |

---

## 3. End-to-End 35.9B Drama-3 TTS on 6 GB RTX 2060 (`Tier H`)

Measured verbatim via `orbiq-bench` with seeded real-speech defaults (`--max-frames 64 --temperature 0.5 --top-k 30 --top-p 0.8 --rep-penalty 1.05 --seed 42`; `39` prompt tokens, `64` audio frames = `131,072` samples = `2.972 s` @ 44.1 kHz, full 40-layer backbone + 13-layer Codebook-MTP + overlapped causal Modded-DAC):

| Bundle / Mode | LRU State | `audio_rms` / Peak | Prefill (`ms`) | TTFA (`ms`) | Decode (`ms`) | Decode (`tok/s`) | `audio_rtf` (`>=1.0` = >RT) | Expert Cache Hit (%) | Peak VRAM (`MiB`) | SM Clock (`MHz`) | Temp (`°C`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`q2-pro`** (Staging DMA) | Cold LRU (`warmup=0`) | `0.12919` / `0.733` | `2,731.37` | `5,520.21` | `5,336.21` | `11.994` | `0.557×` | `65.59%` (`16,392 / 24,993`) | **`4,442.47`** | `1365 -> 1845` | `50 -> 56` |
| **`q2-pro`** (Staging DMA) | Warm LRU (`warmup=1`) | `0.12919` / `0.733` | `1,556.68` | `3,547.17` | `3,859.87` | **`16.581`** | **`0.770×`** | `68.11%` (`17,022 / 24,993`) | **`4,408.48`** | `1845 -> 1845` | `54 -> 58` |
| **`q2-pro`** (`--uva-zero-copy`) | Warm (`warmup=1`) | `0.12919` / `0.733` | `1,324.27` | `3,141.10` | `3,820.58` | **`16.751`** | **`0.778×`** | `1.56%` (`391 / 24,993`, direct PCIe UVA) | **`4,416.92`** | `1845 -> 1845` | `55 -> 59` |

> **Tier H Performance & Sampling Note:** `orbiq-bench` defaults to seeded real-speech sampling (`temperature=0.5, top_k=30, top_p=0.8, rep_penalty=1.05, seed=42`) and logs `audio_rms` directly, avoiding greedy (`temperature=0.0`) silence-token loops that artificially inflate LRU hit rate. On a 6 GB GPU, steady-state decode speed is governed primarily by PCIe expert transfers (`~2,911` cached slots out of `10,240` experts; `~68.1%` hit rate on Staging DMA -> `16.58 tok/s` / `0.770×` RT; direct pre-tiled PCIe UVA -> `16.75 tok/s` / `0.778×` RT with identical `audio_rms = 0.12919`). First runs from cold disk also incur OS page-fault I/O until the `9.68 GiB` `.omoe` file is cached in host RAM.

---

## 4. Causal Modded-DAC Audio Codec & `RefPrefixCache` Metrics

Measured verbatim via `zig build test-dac` and `zig build test-drama3` on RTX 2060 6 GB (`sm_75`):

| Subsystem | Measurement | Parity / Safety Check |
|---|---|---|
| **Causal `DacDecoder` (`codec.pth`, 541 tensors)** | **`404.38 MiB`** resident FP16 VRAM (`351.75 MiB` weights) + **`16.51 MiB`** `DacStreamState`; **`33.4× real-time`** (`88.99 ms` kernel time) | Streaming vs offline: **`0.00e+00`** max abs error; vs PyTorch FP32 golden WAV: `max_abs = 3.72e-04`, `cos = 0.999999` |
| **Transient `DacEncoder` (`DacTransientAllocator`)** | `70.11 MiB` peak transient VRAM borrowed from `ExpertLruCache` tail (`231` frames for `user_vi_ref.wav`) | **`0 B` VRAM leak** (`begin=6 == end=6`, `alloc=5 == free=5`); vs PyTorch FP32: `cb0_exact = 100.0%`, `all_10cb = 99.7%`, `cos = 0.9998` |
| **Voice-Clone `RefPrefixCache` (`user_vi_ref.wav`)** | Cold prefill `11.35–12.23 s` -> Warm prefill `0.72–0.73 s` (**`15.78×–16.74×`** speedup) | Warm vs cold PCM parity: **`0.000000e+00`** max abs error |
| **Kernel Numerical Parity (`G2-KERNELS`)** | DeltaNet Chunk-64 (`T=96`) vs seq: `2.62e-06`; FlashAttn (`T=64`) vs ref: `2.36e-04`; Paged GQA (`page=16`): `7.17e-05` | `83 / 83` kernels `loc = 0 B`, `fast_math = false`; `Q2`/`Q4` codec parity `<= 1e-5` |
| **CUDA Graph Replay (`G3-GRAPH-AND-TIERH`)** | Synthetic 4-layer + `partial_rope(d_positions)` 3-step replay (`B = 1` & `B = 4`) | **`0.000e+00`** max abs error vs eager (`0` host syncs during replay) |

---

## 5. Verified 44.1 kHz End-to-End WAV Samples (`orbiq-cli`)

Generated via `orbiq-cli` (`--temperature 0.5 --top-k 30 --top-p 0.8 --rep-penalty 1.05 --seed 42`) and verified by direct audio inspection + 4096-point Hann FFT spectral check:

| Sample | Bundle | Mode | Duration (`s`) | Frames (EOS) | RMS | Peak | `>6 kHz` Energy | `>10 kHz` Energy | Peak VRAM (`MiB`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q2_pro_vi_clone.wav` | `q2-pro` (`ALU_F12` 0 B LUT) | Vietnamese zero-shot voice clone (`user_vi_ref.wav`) | `6.362` | `137` (EOS) | `0.10903` | `0.67374` | `0.25%` | `0.09%` | `4,229.90` |

---

## 6. Untested Higher-VRAM Tiers (`Tier M` / `Tier S`)

`Tier M` (12–16 GB VRAM, full-resident `q2-pro` with `B <= 4` and CUDA Graph capture ON) and `Tier S` (24 GB+ VRAM, full-resident including `q4-studio` with `B <= 8` and CUDA Graph capture ON) have been verified for planner budgets and synthetic `B=1`/`B=4` CUDA Graph replay on RTX 2060 (`test_tierh_and_graph`), but **live 12 GB / 24 GB full-model E2E throughput has not yet been measured** and is omitted until tested on physical hardware.

---

## 7. Reproducing These Benchmarks

```bash
# Build release binaries + embedded AOT-PTX library
zig build

# L2-cold micro-benchmarks + cold-LRU E2E benchmark (JSON)
./zig-out/bin/orbiq-bench --model /path/to/drama-3-Orbiq-Q2-Pro --mode all --max-frames 64 --json

# Warm-LRU steady-state E2E benchmark (1 warmup + 1 measured)
./zig-out/bin/orbiq-bench --model /path/to/drama-3-Orbiq-Q2-Pro --mode e2e --max-frames 64 --warmup 1 --e2e-iters 1 --json

# Run complete sequential verification suite + Python SDK tests
zig build test-all --summary all
pytest python/tests/ -v
```
