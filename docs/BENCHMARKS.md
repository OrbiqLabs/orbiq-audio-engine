# Orbiq Engine — Benchmarks & Verification Ledger (`ADR-001`)

All metrics in this document are **verbatim live hardware measurements** collected on a single local consumer GPU with zero synthetic extrapolation, zero hidden thermal/clock throttling, and zero unmeasured claims for untested GPUs.

> **Metric Definitions (Explicit):**
> - **`decode_tok_s`:** Audio frames (semantic+acoustic tokens) generated per second of decode wall time (`generated_tokens / (decode_ms / 1000)`).
> - **`audio_rtf` (Real-Time Speed Factor):** `audio_duration_s / (decode_ms / 1000)` where `audio_duration_s = audio_samples / 44100`. **`audio_rtf >= 1.0` means faster than real-time** (e.g., `1.347×` generates `1.347 s` of 44.1 kHz audio per `1.0 s` of decode time).
> - **`peak_vram_mib`:** Peak GPU memory delta measured via `cuMemGetInfo_v2()` against Windows WDDM `<= 4,900 MiB` hard ceiling on `Tier H`.

---

## 1. Test Hardware & Environment

| Field | Measured Value |
|---|---|
| **GPU** | NVIDIA GeForce RTX 2060 6 GB (`sm_75`, Turing, `6,143.56 MiB` physical VRAM) |
| **Display Driver** | NVIDIA `621.24` (Windows 10/11 WDDM, zero CUDA Toolkit installed at runtime) |
| **Baseline Idle Telemetry** | `590 MiB` desktop VRAM used, `5,356 MiB` free, SM `300 MHz`, `48.1 °C`, `4%` GPU util |
| **Build Toolchain** | `zig build` (`-std=c++20 -O3 -Wall -Wextra -Werror`, `fast_math = false`) |
| **AOT-PTX Spill Audit** | **`87 / 87`** embedded kernels (`9` `.cu` modules × `5` arches `sm_75..90`) verified `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0 B` |
| **Target Models** | Fish Audio Drama-3-35B (`35.9B` params, `40` layers, `256` experts/layer, `top_k = 8`, `31,525` tensors, `9.678 GiB` `.omoe` v1):<br>• `OrbiqProject/drama-3-Orbiq-Q2-Fast` (`Q2_KWT_V4_W3:S1024` + `Q4_KWT_L16`)<br>• `OrbiqProject/drama-3-Orbiq-Q2-Pro` (`Q2_KWT_ALU_F12:L16_FSH5` **0 B LUT** + `Q4_KWT_L16`) |
| **Execution Tier** | **`Tier H`** (6 GB WDDM budget `<= 4,900 MiB`, pinned non-MoE core + `~2,911`-slot GPU Expert LRU Cache + async pinned DMA) |

---

## 2. L2-Cold Codec Kernel Micro-Benchmarks (`orbiq-bench --mode all --json`)

Each benchmark cycles through **distinct weight pools exceeding the RTX 2060 3 MiB L2 cache** (`32` pools = `8.031 MiB` for Q2 MoE experts; `4` pools = `16.250 MiB` for dense Q4 layers), measuring 80 timed iterations after 10 warmups with live NVML clock/temperature logging:

| Bundle | Kernel / Shape | Codec (`Variant`) | `N` | Pools (`MiB`) | Median (`µs`) | Mean (`µs`) | Eff. BW (`GB/s`) | Per-Token Speedup vs `N=1` | SM Clock (`MHz`) | Temp (`°C`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q2-fast` | MoE Expert `[512 × 2048]` | `Q2_KWT_V4_W3` (`S1024`) | `1` | `32` (`8.03`) | **`13.120`** | `13.140` | `20.84` | `1.00×` | `1365 -> 1365` | `51 -> 51` |
| `q2-fast` | MoE Expert `[512 × 2048]` | `Q2_KWT_V4_W3` (`S1024`) | `32` | `32` (`8.03`) | **`46.816`** | `46.722` | `12.62` | **`8.97×`** | `1365 -> 1365` | `51 -> 51` |
| `q2-pro` | MoE Expert `[512 × 2048]` | `Q2_KWT_ALU_F12` (`L16_FSH5`, 0 B LUT) | `1` | `32` (`8.03`) | **`14.336`** | `14.338` | `19.07` | `1.00×` | `1365 -> 1365` | `48 -> 48` |
| `q2-pro` | MoE Expert `[512 × 2048]` | `Q2_KWT_ALU_F12` (`L16_FSH5`, 0 B LUT) | `32` | `32` (`8.03`) | **`53.248`** | `53.338` | `11.10` | **`8.62×`** | `1365 -> 1365` | `48 -> 48` |
| `q2-fast` | Dense `[2048 × 4096]` | `Q4_KWT_L16` (`V1_L16_WEYL_EM`) | `1` | `4` (`16.25`) | **`80.448`** | `80.513` | `53.26` | `1.00×` | `1365 -> 1365` | `51 -> 51` |
| `q2-fast` | Dense `[2048 × 4096]` | `Q4_KWT_L16` (`V1_L16_WEYL_EM`) | `32` | `4` (`16.25`) | **`558.976`** | `558.842` | `9.03` | **`4.61×`** | `1365 -> 1365` | `51 -> 51` |
| `q2-pro` | Dense `[2048 × 4096]` | `Q4_KWT_L16` (`V1_L16_WEYL_EM`) | `1` | `4` (`16.25`) | **`79.872`** | `79.824` | `53.64` | `1.00×` | `1365 -> 1365` | `48 -> 48` |
| `q2-pro` | Dense `[2048 × 4096]` | `Q4_KWT_L16` (`V1_L16_WEYL_EM`) | `32` | `4` (`16.25`) | **`552.192`** | `565.707` | `9.14` | **`4.63×`** | `1365 -> 1365` | `48 -> 48` |

---

## 3. End-to-End 35.9B Drama-3 TTS on 6 GB RTX 2060 (`Tier H`)

Measured verbatim via `orbiq-bench` with `--max-frames 64 --temperature 0.0` (`39` prompt tokens, `64` audio frames = `131,072` samples = `2.972 s` @ 44.1 kHz, full 40-layer backbone + 13-layer Codebook-MTP + overlapped causal Modded-DAC):

| Bundle | LRU State | Prefill (`ms`) | TTFA (`ms`) | Decode (`ms`) | Decode (`tok/s`) | `audio_rtf` (`>=1.0` = >RT) | Expert Cache Hit (%) | Peak VRAM (`MiB`) | SM Clock (`MHz`) | Temp (`°C`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`q2-fast`** (`Q2_KWT_V4_W3`) | Cold LRU (`warmup=0`) | `2,601.73` | `5,988.19` | `6,189.11` | `10.341` | `0.480×` | `64.83%` (`16,216 / 25,014`) | **`4,185.57`** | `1365 -> 1860` | `51 -> 55` |
| **`q2-fast`** (`Q2_KWT_V4_W3`) | Warm LRU (`warmup=1`) | `1,479.59` | `3,334.27` | `3,511.38` | **`18.226`** | **`0.846×`** | `67.38%` (`16,854 / 25,014`) | **`4,185.64`** | `1365 -> 1860` | `51 -> 57` |
| **`q2-pro`** (`Q2_KWT_ALU_F12`) | Cold LRU (`warmup=0`) | `2,680.63` | `4,835.86` | `3,372.98` | `18.974` | `0.881×` | `80.71%` (`20,172 / 24,993`) | **`4,222.63`** | `1365 -> 1860` | `48 -> 55` |
| **`q2-pro`** (`Q2_KWT_ALU_F12`) | Warm LRU (`warmup=1`) | `1,338.32` | `2,471.10` | `2,206.11` | **`29.010`** | **`1.347×`** | `83.21%` (`20,796 / 24,993`) | **`4,219.50`** | `1860 -> 1860` | `52 -> 57` |

> **Honest `Tier H` Performance Note:** On a 6 GB GPU, steady-state decode speed is governed primarily by the **PCIe expert-cache miss rate** (`~2,911` cached slots out of `10,240` experts). In the deterministic 64-frame rollout above, `q2-pro`'s trajectory exhibited higher expert locality (`83.21%` hit rate vs `67.38%` on `q2-fast`), yielding `29.010 tok/s` (`1.347×` real-time) vs `18.226 tok/s` (`0.846×` real-time), while the L2-cold micro-benchmarks in §2 isolate raw GPU kernel speed (`V4_W3` `13.12 µs` vs `ALU_F12` `14.34 µs`). Also note that the first run from a cold mechanical HDD (`E:`) incurs OS page-fault I/O until the `9.68 GiB` `.omoe` file is cached in host RAM.

---

## 4. Causal Modded-DAC Audio Codec & `RefPrefixCache` Metrics

Measured verbatim via `zig build test-dac` and `zig build test-drama3` on RTX 2060 6 GB (`sm_75`):

| Subsystem | Measurement | Parity / Safety Check |
|---|---|---|
| **Causal `DacDecoder` (`codec.pth`, 541 tensors)** | **`404.38 MiB`** resident FP16 VRAM (`351.75 MiB` weights) + **`16.51 MiB`** `DacStreamState`; **`33.4× real-time`** (`88.99 ms` kernel time) | Streaming vs offline: **`0.00e+00`** max abs error; vs PyTorch FP32 golden WAV: `max_abs = 3.72e-04`, `cos = 0.999999` |
| **Transient `DacEncoder` (`DacTransientAllocator`)** | `70.11 MiB` peak transient VRAM borrowed from `ExpertLruCache` tail (`231` frames for `user_vi_ref.wav`) | **`0 B` VRAM leak** (`begin=6 == end=6`, `alloc=5 == free=5`); vs PyTorch FP32: `cb0_exact = 100.0%`, `all_10cb = 99.7%`, `cos = 0.9998` |
| **Voice-Clone `RefPrefixCache` (`user_vi_ref.wav`)** | Cold prefill `11.35–12.23 s` -> Warm prefill `0.72–0.73 s` (**`15.78×–16.74×`** speedup) | Warm vs cold PCM parity: **`0.000000e+00`** max abs error |
| **Kernel Numerical Parity (`G2-KERNELS`)** | DeltaNet Chunk-64 (`T=96`) vs seq: `2.62e-06`; FlashAttn (`T=64`) vs ref: `2.36e-04`; Paged GQA (`page=16`): `7.17e-05` | `87 / 87` kernels `loc = 0 B`, `fast_math = false`; `Q2`/`Q4` codec parity `<= 1e-5` |
| **CUDA Graph Replay (`G3-GRAPH-AND-TIERH`)** | Synthetic 4-layer + `partial_rope(d_positions)` 3-step zero-sync replay (`B = 1` & `B = 4`) | **`0.000e+00`** max abs error vs eager (`0` host syncs during replay) |

---

## 5. Verified 44.1 kHz End-to-End WAV Samples (`orbiq-cli`)

Generated via `orbiq-cli.exe` (`--temperature 0.5 --top-k 30 --top-p 0.8 --rep-penalty 1.05 --seed 42`) and verified by direct audio inspection + 4096-point Hann FFT spectral check:

| Sample | Bundle | Mode | Duration (`s`) | Frames (EOS) | RMS | Peak | `>6 kHz` Energy | `>10 kHz` Energy | Peak VRAM (`MiB`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q2_fast_en.wav` | `q2-fast` (`V4_W3`) | English pure-text TTS | `10.403` | `224` (EOS) | `0.09510` | `0.69266` | `0.19%` | `0.00%` | `4,219.50` |
| `q2_fast_vi_clone.wav` | `q2-fast` (`V4_W3`) | Vietnamese zero-shot voice clone (`user_vi_ref.wav`) | `6.455` | `139` (EOS) | `0.11156` | `0.61539` | `0.17%` | `0.06%` | `4,199.77` |
| `q2_pro_vi_clone.wav` | `q2-pro` (`ALU_F12` 0 B LUT) | Vietnamese zero-shot voice clone (`user_vi_ref.wav`) | `6.362` | `137` (EOS) | `0.10903` | `0.67374` | `0.25%` | `0.09%` | `4,229.90` |

---

## 6. Untested Higher-VRAM Tiers (`Tier M` / `Tier S`)

`Tier M` (12–16 GB VRAM, full-resident `q2-fast`/`q2-pro` with `B <= 4` and CUDA Graph capture ON) and `Tier S` (24 GB+ VRAM, full-resident including `q4-studio` with `B <= 8` and CUDA Graph capture ON) have been verified for planner budgets and synthetic `B=1`/`B=4` zero-sync CUDA Graph replay on RTX 2060 (`test_tierh_and_graph`), but **live 12 GB / 24 GB full-model E2E throughput has not yet been measured** and is intentionally omitted until tested on physical hardware.

---

## 7. Reproducing These Benchmarks

```bash
# Build release binaries + embedded AOT-PTX DLL
zig build

# L2-cold micro-benchmarks + cold-LRU E2E benchmark (JSON)
./zig-out/bin/orbiq-bench --model /path/to/release_drama3_q2_fast --mode all --max-frames 64 --json
./zig-out/bin/orbiq-bench --model /path/to/release_drama3_q2_pro  --mode all --max-frames 64 --json

# Warm-LRU steady-state E2E benchmark (1 warmup + 1 measured)
./zig-out/bin/orbiq-bench --model /path/to/release_drama3_q2_fast --mode e2e --max-frames 64 --warmup 1 --e2e-iters 1 --json
./zig-out/bin/orbiq-bench --model /path/to/release_drama3_q2_pro  --mode e2e --max-frames 64 --warmup 1 --e2e-iters 1 --json

# Run complete sequential verification suite + zero-PyTorch Python SDK tests
zig build test-all --summary all
pytest python/tests/ -v
```
