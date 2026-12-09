# Orbiq Engine — Benchmarks & Verification Ledger (`ADR-001`)

All metrics in this document are verbatim live hardware measurements collected on a single local consumer GPU, with clocks and temperatures logged directly from NVML and no extrapolations for untested GPUs.

> **Metric Definitions (Explicit):**
> - **`decode_tok_s`:** Audio frames (semantic+acoustic tokens) generated per second of decode wall time (`generated_tokens / (decode_ms / 1000)`).
> - **`audio_rtf` (Real-Time Speed Factor):** `audio_duration_s / (decode_ms / 1000)` where `audio_duration_s = audio_samples / 44100`. **`audio_rtf >= 1.0` means faster than real-time** (e.g., `2.192×` generates `2.192 s` of 44.1 kHz audio per `1.0 s` of decode time).
> - **`peak_vram_mib`:** Peak GPU memory delta measured via `cuMemGetInfo_v2()` against the Windows WDDM `<= 4,900 MiB` hard ceiling on `Tier H`.

---

## 1. Test Hardware & Environment

| Field | Measured Value |
|---|---|
| **GPU** | NVIDIA GeForce RTX 2060 6 GB (`sm_75`, Turing, `6,143.562 MiB` physical VRAM) |
| **Display Driver** | NVIDIA `621.47` (Windows 10/11 WDDM, no CUDA Toolkit installed at runtime) |
| **Baseline Idle Telemetry** | `876 MiB` desktop VRAM used, `5,070 MiB` free, SM `300 MHz`, `50 °C` |
| **Build Toolchain** | `zig build` (`-std=c++20 -O3 -Wall -Wextra -Werror`, `fast_math = false`) |
| **AOT-PTX Spill Audit** | **`40 / 40`** AOT PTX blobs (`8` `.cu` modules × `5` arches `compute_75..90`, `180` runtime kernels + `34` DAC kernels) verified `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0 B` |
| **Target Model** | Fish Audio Drama-3-35B (`35.9B` params, `40` layers, `256` experts/layer, `top_k = 8`, `31,525` tensors, `9.678 GiB` `.omoe` v1):<br>`OrbiqProject/drama-3-OMOE` → `drama-3-OQ2_M.omoe` (`Q2_IHT_F12:L16_FSH5` lookup-free 0 B LUT + `Q4_KWT_L16`) |
| **Execution Tier** | **`Tier H`** (6 GB WDDM budget `<= 4,900 MiB`, `3,299`-slot GPU Decayed-LFU Expert Slab + Pre-Tiled PCIe UVA Zero-Copy + Zero-Sync Single CUDA Graph (`kRingDepth=3`) + load-time `U4_b64` / selective `U6_b256` DP4A dense + INT8 MTP heads + FP16 DeltaNet `ssm_state` + INT8 `DacDecoder`) |

---

## 2. L2-Cold Codec Kernel Micro-Benchmarks (`orbiq-bench --mode micro --json`)

Each benchmark cycles through **distinct weight pools exceeding the RTX 2060 3 MiB L2 cache** (`32` pools = `8.031 MiB` for 2-bit MoE experts; `4` pools = `16.250 MiB` for 4-bit dense layers), measuring 80 timed iterations after 10 warmups with live NVML clock/temperature logging:

| Recipe | Kernel / Shape | Codec (`Variant`) | `N` | Pools (`MiB`) | Median (`µs`) | Mean (`µs`) | Eff. BW (`GB/s`) | Per-Token Speedup vs `N=1` | SM Clock (`MHz`) | Temp (`°C`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `OQ2_M` | MoE Expert `[512 × 2048]` | `Q2_IHT_F12` (`L16_FSH5`, 0 B LUT) | `1` | `32` (`8.03`) | **`14.336`** | `14.434` | `19.07` | `1.00×` | `1365 -> 1365` | `47 -> 47` |
| `OQ2_M` | MoE Expert `[512 × 2048]` | `Q2_IHT_F12` (`L16_FSH5`, 0 B LUT) | `32` | `32` (`8.03`) | **`53.248`** | `53.246` | `11.10` | **`8.61×`** | `1365 -> 1365` | `47 -> 47` |
| `OQ2_M` | Dense `[2048 × 4096]` | `Q4_KWT_L16` (`V1_L16_WEYL_EM`) | `1` | `4` (`16.25`) | **`76.992`** | `76.965` | `55.65` | `1.00×` | `1365 -> 1365` | `47 -> 47` |
| `OQ2_M` | Dense `[2048 × 4096]` | `Q4_KWT_L16` (`V1_L16_WEYL_EM`) | `32` | `4` (`16.25`) | **`564.288`** | `564.261` | `8.94` | **`4.37×`** | `1365 -> 1365` | `47 -> 47` |

---

## 3. End-to-End 35.9B Drama-3 `OQ2_M` on 6 GB RTX 2060 (`Tier H`, `v0.2.0`)

Measured verbatim via `orbiq-bench --model drama-3-OMOE:OQ2_M --mode e2e` with seeded real-speech defaults (`--temperature 0.5 --top-k 30 --top-p 0.8 --rep-penalty 1.05 --seed 42`), full 40-layer hybrid DeltaNet/Attention/MoE backbone + 13-layer Codebook-MTP + overlapped causal 44.1 kHz Modded-DAC:

| Workload | Cache State | Frames (`Audio s`) | `audio_rms` / Peak | Prefill (`ms`) | TTFA (`ms`) | Decode (`ms`) | Decode (`tok/s`) | `audio_rtf` (`>=1.0` = >RT) | Expert Cache Hit (%) | Peak VRAM (`MiB`) | SM Clock (`MHz`) | Temp (`°C`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EN TTS (`50` tok, 128f)** | Warm (`warmup=2`, med of 3) | `128` (`5.944 s`) | `0.0436` / `0.243` | **`283.97`** | **`711.69`** | `1,792.68` | **`71.40`** | **`3.316×`** | `88.7%` (`36,344 / 40,960`) | **`4,753.2`** | `1365 -> 1830` | `49 -> 63` |
| **EN TTS (`50` tok, 128f)** | Steady Warm (`warmup=5`, med of 5) | `128` (`5.944 s`) | `0.0436` / `0.243` | `337.00` | `748.26` | `1,749.92` | **`73.15`** | **`3.397×`** | **`91.5%`** (`37,492 / 40,960`) | **`4,753.2`** | `1365 -> 1830` | `50 -> 68` |
| **VI Voice-Clone (`369` tok, 102f)** | Warm (`warmup=2`, `RefPrefixCache`) | `102` (`4.737 s`) | `0.1006` / `0.609` | **`202.30`** | **`657.43`** | `1,578.11` | **`64.63`** | **`3.002×`** | `86.0%` (`28,073 / 32,640`) | **`4,753.2`** | `1365 -> 1830` | `55 -> 63` |
| **VI Voice-Clone (`369` tok, 128f)** | Steady Warm (`warmup=5`, `RefPrefixCache`) | `128` (`5.944 s`) | `0.0962` / `0.638` | `309.66` | `746.70` | `1,858.05` | **`68.89`** | **`3.199×`** | **`90.2%`** (`36,948 / 40,960`) | **`4,753.2`** | `1365 -> 1815` | `58 -> 69` |
| **VI Long-Form (`6` sentences / 2 para)** | Cold single-shot (`orbiq-cli`) | `794` (`37.88 s`) | `0.0911` / `0.645` | — | — | `13,253.2` | **`59.91`** | **`2.858×`** | — | **`4,753.2`** | — | — |

> **v0.2.0 Tier H Engineering Note:** Combining load-time `U4_b64` zero-LUT DP4A dense slabs (keeping sensitive `self_attn.*` / `shared_expert.*` / `linear_attn.out_proj.*` in `U6_b256`, 6-prompt 40L `cos >= 0.998055`), load-time INT8 `head_res` MTP heads, FP16 DeltaNet `ssm_state` (`cos = 1.000000`), per-channel INT8 `DacDecoder` (`245.81 MiB` total, PyTorch FP32 golden `cos = 0.999251`), GPU-resident decode embeddings, Zero-Sync Single CUDA Graph (`kRingDepth=3` + WDDM doorbell, `0.00 ms` host stall), and `3,299`-slot O(1) Decayed-LFU expert caching lifts RTX 2060 6 GB decode throughput from `43.00 tok/s` (`v0.1.1`) to **`73.15 tok/s` (`3.40×` RT)** on EN TTS and **`68.89 tok/s` (`3.20×` RT)** on Vietnamese voice cloning (`+63–70%`) while staying strictly below the `4,900 MiB` WDDM ceiling (`4,753.2 MiB` on both `B=1` and `B=2`, `B=2 160/160` bit-exact continuous batching isolation).

---

## 4. Causal Modded-DAC Audio Codec, `RefPrefixCache` & Verification Metrics

Measured verbatim via `zig build test-all --summary all` (`11/11` native suites) and `pytest python/tests/ -v` (`4/4` SDK tests) on RTX 2060 6 GB (`sm_75`):

| Subsystem | Measurement | Parity / Safety Check |
|---|---|---|
| **Causal `DacDecoder` (`codec.pth`, 541 tensors)** | **`404.38 MiB`** resident FP16 VRAM (`351.75 MiB` weights) + **`16.51 MiB`** `DacStreamState`; **`33.4× real-time`** (`88.99 ms` kernel time) | Streaming vs offline: **`0.00e+00`** max abs error; vs PyTorch FP32 golden WAV: `max_abs = 3.72e-04`, `cos = 0.999999` |
| **Transient `DacEncoder` (`DacTransientAllocator`)** | `70.11 MiB` peak transient VRAM borrowed from `ExpertLruCache` tail (`231` frames for `user_vi_ref.wav`) | **`0 B` VRAM leak** (`begin=6 == end=6`, `alloc=5 == free=5`); vs PyTorch FP32: `cb0_exact = 100.0%`, `all_10cb = 99.7%`, `cos = 0.9998` |
| **Voice-Clone `RefPrefixCache` (`user_vi_ref.wav`)** | Cold prefill -> Warm prefill **`19.70×`** speedup in `test_drama3_runner` (`10.43×` in full 156f bench) | Warm vs cold PCM parity: **`0.000000e+00`** max abs error |
| **Kernel Numerical Parity (`G2-KERNELS`)** | `UINT6-b256` GEMV vs GEMM across all 4 Layer-0 shapes & 15 rows: `<= 1.91e-06`; `Drama3Runner` `L0(46)` `1.43e-06`, `40L cos = 0.999189`; DeltaNet Chunk-64 (`T=96`): `2.62e-06`; FlashAttn (`T=64`): `2.36e-04`; Paged GQA (`page=16`): `7.17e-05` | **`86 / 86`** kernels `loc = 0 B`, `fast_math = false`; `Q2_IHT_F12` / `Q4_KWT_L16` parity `<= 1e-5` |
| **CUDA Graph Replay & HTTP Server Soak** | Synthetic `B=1`/`B=4` graph replay `0.000e+00` error; live `/v1/audio/speech` + `/v1/chat/completions` + 5 mid-stream cancels | **`0 B` VRAM leak** across repeated cancels and multi-threaded HTTP requests; Python SDK `"torch" not in sys.modules` |

---

## 5. Verified 44.1 kHz End-to-End WAV Samples (`orbiq-cli`)

Generated via `orbiq-cli --tts --model drama-3-OMOE --quant OQ2_M` (`--temperature 0.5 --top-k 30 --top-p 0.8 --rep-penalty 1.05 --seed 42`, cold single-shot CLI process) and verified by direct audio playback inspection + 4096-point Hann FFT spectral check:

| Sample | Recipe | Mode | Duration (`s`) | Frames (EOS) | RMS | Peak | `>6 kHz` Energy | `>10 kHz` Energy | Cold Decode (`tok/s`) | Peak VRAM (`MiB`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `drama3_oq2m_en.wav` | `OQ2_M` (`Q2_IHT_F12`) | English TTS | `6.873` | `148` (EOS) | `0.09331` | `0.51138` | `0.09%` | `0.01%` | `40.222` (`1.87×` RT) | `4,826.56` |
| `drama3_oq2m_vi_clone.wav` | `OQ2_M` (`Q2_IHT_F12`) | Vietnamese zero-shot voice clone (`user_vi_ref.wav`) | `7.245` | `156` (EOS) | `0.10235` | `0.61627` | `0.28%` | `0.07%` | `41.328` (`1.92×` RT) | `4,853.25` |

---

## 6. Untested Higher-VRAM Tiers (`Tier M` / `Tier S`)

`Tier M` (12–16 GB VRAM, full-resident `OQ2_M` with `B <= 4` and full CUDA Graph capture ON) and `Tier S` (24 GB+ VRAM, full-resident including `OQ4_L` with `B <= 8` and full CUDA Graph capture ON) have been verified for planner budgets and synthetic `B=1`/`B=4` CUDA Graph replay on RTX 2060 (`test_tierh_and_graph`), but **live 12 GB / 24 GB full-model E2E throughput has not yet been measured** and is omitted until tested on physical hardware.

---

## 7. Reproducing These Benchmarks

```bash
# Build release binaries + embedded AOT-PTX library
zig build

# L2-cold codec micro-benchmarks (JSON)
./zig-out/bin/orbiq-bench --model /path/to/drama-3-OMOE --quant OQ2_M --mode micro --json

# Warm steady-state E2E benchmark (1 warmup + 1 measured, real speech)
./zig-out/bin/orbiq-bench --model /path/to/drama-3-OMOE --quant OQ2_M --mode e2e --max-frames 64 --warmup 1 --e2e-iters 1 --json

# Run complete sequential verification suite + Python SDK tests
zig build test-all --summary all
pytest python/tests/ -v
```
