# `OrbiqLabs/orbiq-engine` — v1.0 Architectural Design Specification

- **Local Workspace Path:** `d:\Work\orbiq-engine` *(brand-new repository; never modifies `d:\Work\orbiq`, `d:\Work\orbiq-moe`, `d:\Work\engine`, `d:\Work\speech-engine`, or `d:\Work\aether-engine`)*
- **GitHub Repository:** `https://github.com/OrbiqLabs/orbiq-engine` (**Public, Open-Source**, Apache-2.0)
- **Private Companion Factory:** `https://github.com/hoangnecon/orbiq-moe` (**Private** — owns all Viterbi/FWHT/Weyl-EM packers and `.omoe` v1 container authoring)
- **Initial Target Weights:**
  - `OrbiqProject/drama-3-Orbiq-Q2-Fast` (`drama3` `model.omoe` `9.678 GiB`, `Q2_KWT_V4_W3:S1024` + `Q4_KWT_L16`)
  - `OrbiqProject/drama-3-Orbiq-Q2-Pro` (`drama3` `model.omoe` `9.678 GiB`, `Q2_KWT_ALU_F12:L16_FSH5` `0 B` LUT + `Q4_KWT_L16`)
  - Forward-compatible with upcoming `OrbiqProject/drama-3-Orbiq-Q4-Studio` (`Q4_KWT_L16` routed MoE + FP16 `embed_tokens`/`lm_head`)

---

## 1. Intent & The Why

Users downloading `OrbiqProject` `.omoe` v1 quantized models from HuggingFace need a **fast, standalone, zero-PyTorch runtime** (mirroring the `GGUF + llama.cpp` experience) that runs full `256/256`-expert MoE models natively on consumer GPUs (from 6 GB RTX 2060 up to 24 GB+ RTX 4090/A100).

Our earlier C++ engine (`d:\Work\orbiq`) proved zero-PyTorch inference works, but a thorough performance audit (`d:\Work\orbiq\perf-trace-report.md`) exposed **6 structural orchestration bottlenecks (`P1–P6`)** plus outdated legacy codecs (`KW8_Q2` `10.45 dB / 63.9 µs/L` and broken `KW8_Q4` `20.02 dB`). `orbiq-engine` is a ground-up **clean OOP C++20 + open `.cu` CUDA** runtime designed specifically around the **`.omoe` v1** wire format (`d:\Work\orbiq-moe\docs\OMOE_V1_SPEC.md`) to eliminate `P1–P6` by construction while keeping all compression IP private in `orbiq-moe`.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Drop-In `.omoe` v1 Full-Model Execution:** Native C++20 binaries (`orbiq_engine.dll`, `orbiq-cli`, `orbiq-server`) open local `.omoe` v1 bundle folders (`model.omoe` + `codec.pth` + `config.json` + `tokenizer.json`) directly with **zero PyTorch dependency**, **zero weight conversion**, and **zero C++ TLS/HTTP client bloat**; the thin Python wrapper (`python/orbiq_engine`) resolves and caches HuggingFace repo IDs (`OrbiqEngine.from_pretrained("OrbiqProject/drama-3-Orbiq-Q2-Fast")`) via `huggingface_hub` and hands the resolved local path to `orbiq_engine.dll`.
2. **All 3 Release Codecs Bit-Exact to `orbiq-moe`:** Support `Q2_KWT_V4_W3` (`S64/256/512/1024`), `Q2_KWT_ALU_F12` (`L16_FSH5`, `0 B` SMEM LUT), `Q4_KWT_L16` (`V1_L16_WEYL_EM` dense + fused MoE), `RAW` (`FP16`/`FP32`), exact `RHT-256`/`RHT-Full` (SplitMix64), and lossless `OMOE_FLAG_HAS_ZERO_MASK` active-neuron compaction — matching `orbiq-moe` per-kernel parity contracts (§6) with **`loc = 0 B` register spills** and **`fast_math = False`**.
3. **Eliminate All 6 Legacy Bottlenecks (`P1–P6`):**
   - `P1`: True batched prefill (multi-column `Q2`/`Q4` GEMM, chunked DeltaNet prefill, causal FlashAttention, skip redundant MTP teacher-forcing on pure text prompt rows).
   - `P2`: Zero host round-trip per MoE layer via device-resident expert pointer table (`d_expert_ptrs[L][256]`) -> **full-token CUDA Graph capture** on 12 GB+ GPUs (`Tier S`/`M`).
   - `P3`: Saturated `sm_75+` MoE/Dense kernels ported verbatim from `orbiq-moe` (`44.2–47.7 µs/L` `V4_W3`, `59.0 µs/L` `ALU_F12`, `193 µs` Q4 dense, `219 µs/L` fused Q4 MoE).
   - `P4`: Zero-sync async Drama-3 audio pipeline (GPU semantic sampling with rep-penalty + RAS, dedicated `dac_stream` running strictly causal stateful 44.1 kHz `DacDecoder` overlapped with next backbone frame + pinned async PCM DMA — zero overlap/crossfade needed because `DacStreamState` is sample-exact causal).
   - `P5`: Native **Continuous Batching (`B >= 1`)** with paged KV + per-slot DeltaNet state from Day 1.
   - `P6`: Zero per-token host allocations or full-vocab D2H copies (pre-allocated arenas, GPU `Q4`/`FP16` embedding gather, device-side top-k/sampling).
4. **High-Throughput 6 GB GPU Execution (`Tier H`, RTX 2060):** Pin the entire non-MoE core (`~2.1 GiB`) in VRAM, dedicate remaining `~2.0–2.3 GiB` VRAM to a **GPU Expert LRU Cache** (`~2,600–3,000` hot experts), and transfer only cache-missed active experts (`top_k <= 8`, `0.77 MiB/expert`) via pinned async DMA overlapped with `shared_expert` compute (with optional UVA zero-copy direct read for misses).
5. **Clean Extensible OOP Architecture & Public Ecosystem UX:** Modular C++20 interfaces (`IWeightStore`, `ICodecBackend`, `IMemoryTierManager`, `IModelRunner`, `IScheduler`, `IAudioCodec`), stable **C11 ABI** (`orbiq_engine.dll` / `liborbiq_engine.so`), standalone binaries (`orbiq-cli`, `orbiq-server` with OpenAI `/v1/audio/speech` + `/v1/chat/completions` + SSE, `orbiq-bench`), and a thin Python package (`python/orbiq_engine`) with `from_pretrained("OrbiqProject/...")`.

### Non-Goals (Explicitly Deferred Beyond v1.0)
- **General MoE LLM Runners (`Qwen3-MoE`, `DeepSeek-V3`, `Mixtral`, `OLMoE`):** Interfaces (`IModelRunner`, `IScheduler`, `IKvCache`) are designed for them in v1.0, but concrete LLM runner implementations ship in **v1.1**.
- **High-Performance CPU-Only Multi-ISA (`AVX-VNNI` / `AVX-512`):** v1.0 ships a minimal scalar CPU reference decoder strictly for unit-test parity and header inspection; CUDA (`sm_75+`) is the primary execution backend.
- **Weight Packing / Quantization Code:** Zero packer, Viterbi, or EM training code ever enters this public repo (permanently owned by Private `hoangnecon/orbiq-moe`).
- **Legacy `.orbq` / `KW8` Format Support:** v1.0 supports `.omoe` v1 only (no legacy `.orbq` baggage).

### Anti-Goals (Failure Conditions Even If Code Compiles)
- Shipping any CUDA kernel with `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES > 0` or `--use_fast_math` (`ADR-001` & `orbiq-moe` invariant).
- Having any per-layer host-to-device synchronization inside the `Tier S`/`M` decode loop that blocks CUDA Graph capture.
- Breaking `ADR-001` scientific honesty (fabricating benchmarks, claiming unmeasured tok/s, hiding thermal/clock telemetry, or silently downgrading precision).
- Exposing a monolithic 2,000-line `forward.cpp` that hardcodes Drama-3 tensor names inside core runtime/scheduler code.

---

## 3. Hard Constraints & Normative References

1. **Normative Reference Specifications (Read-Only, Cleared for Apache-2.0):**
   - **`.omoe` v1 & Codec Kernels:** `d:\Work\orbiq-moe\docs\OMOE_V1_SPEC.md` and `d:\Work\orbiq-moe\src\orbiq_moe\cuda\kernels\{rht,infer_common,infer_v4_w3,infer_alu,infer_q4}.cu*` (`OMOE0001` 32B preamble `<8sIIIIQ`, CRC32 JSON header, 64B alignment, universal LUTs, `OMOE_FLAG_HAS_ZERO_MASK`, `make_rht_seed` SHA-256 + SplitMix64 signs, symmetric per-256-block `rht256_quant_i8` quantization, and exact `Q2_KWT_V4_W3`, `Q2_KWT_ALU_F12`, `Q4_KWT_L16` bit layouts).
   - **Drama-3 (`FishOmniModel`) & Causal Modded-DAC (`codec.pth`) Math:** `d:\Work\orbiq` (`OrbiqLabs/orbiq`, Apache-2.0, same owner — strictly read-only normative reference!) defines the exact verified mathematical equations for `FishOmniModel` Gated DeltaNet (`conv1d` k=4, `A_log`/`dt_bias`, 16-K-to-32-V head mapping, `RMSNormGated`), `attn_output_gate`, `ZeroCenteredRMS`, partial RoPE (`0.25`), `codebook_mtp_shared` (4 shared enrichment layers + 9 per-codebook MTP heads), RAS/repetition-penalty sampling, `reference-bracket-v1` prompt framing (`--ref-text` optional alongside `--voice-ref`), `RefPrefixCache` snapshotting (`src/models/speech/drama3_*.cpp`), and 44.1 kHz strictly causal Modded-DAC `DacDecoder`/`DacEncoder` (`src/audio/dac_*.{h,cpp,cuh}`).
2. **Zero-PyTorch `codec.pth` Loading:** Must load Fish Audio's companion `codec.pth` (`1.743 GiB` PyTorch ZIP archive) directly in C++20 via an embedded minimal ZIP + Pickle tensor-table reader (`TorchZipReader`) without requiring Python or PyTorch at runtime.
3. **Toolchain, Header-Free CUDA & Zero-Toolkit Runtime *(Architect Call)*:**
   - Must compile cleanly with `-std=c++20 -O3 -Wall -Wextra -Werror` using **`build.zig`** (`d:\Work\engine\tools\zig\zig.exe` on Windows x64 — zero MSVC/CUDA-Toolkit install required!) **AND** **`CMakeLists.txt`** (MSVC/GCC/Clang on Windows/Linux).
   - All `.cu` files under `cuda/` MUST be **100% header-free** (no `<cuda_fp16.h>` or CUDA Toolkit headers — only inline PTX + `cuda/common.cuh`).
   - **AOT PTX Build + Driver-Native Forward JIT:** Build-time `ptxgen` locates `nvrtc64_120_0.dll` / `libnvrtc.so` via `--nvrtc-dir` / `ORBIQ_NVRTC_DIR` (e.g., Torch lib or CUDA Toolkit on the build host) and embeds **AOT PTX (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`)** inside `orbiq_engine.dll`. At **runtime**, the NVIDIA Display Driver (`nvcuda.dll` / `libcuda.so.1`) natively JIT-compiles embedded PTX forward-compatibly to `sm_75..sm_120+` — so **end users require ZERO CUDA Toolkit and ZERO `nvrtc` DLL**. (Optional dev-mode runtime NVRTC override via `ORBIQ_NVRTC_DEV=1`.)
4. **Hardware Validation Baseline:** All GPU unit tests, Drama-3 voice-cloning E2E audio synthesis, and latency/VRAM measurements must run and pass on local **NVIDIA RTX 2060 6 GB (`sm_75`, Windows WDDM, usable VRAM cap `<= 4.9 GiB`)** without OOM, while also supporting `Tier M` (`12 GB`) and `Tier S` (`24 GB+`) execution modes (verifiable via synthetic small-layer CUDA Graph tests on RTX 2060).
5. **Protected Workspaces:** Never edit, delete, or overwrite files in `d:\Work\orbiq`, `d:\Work\orbiq-moe`, `d:\Work\engine`, `d:\Work\speech-engine`, or `d:\Work\aether-engine`.

---

## 4. Approaches Considered & Selection

| Approach | Summary | Trade-Offs | Decision |
|---|---|---|---|
| **1. CUDA-First Graph-Native OOP Engine — Drama-3 v1.0, LLM-Ready v1.1** | Brand-new C++20 OOP + open `.cu` runtime around `.omoe` v1; eliminates all `P1–P6` bottlenecks; ships C11 ABI, CLI, OpenAI HTTP server, and Python HF SDK; Drama-3 complete in v1.0, MoE LLMs plug into `IModelRunner` in v1.1. | Defers AVX2/AVX-512 CPU & LLM runners to v1.1, keeping v1.0 laser-focused on roofline CUDA speed and immediate Drama-3 `.omoe` release parity. | **SELECTED** *(Open-Source Option B)* |
| **2. All-in-One v1.0 (Drama-3 + General MoE LLMs + Multi-ISA CPU)** | Same OOP core, but implements `Drama3Runner`, `Qwen3/DeepSeek/Mixtral` runners, and AVX2/AVX-512 kernels before v1.0. | `2.5–3×` larger v1 scope; delays shipping a runtime for our already-packed Drama-3 HF repos and splits optimization focus. | Rejected for v1.0 *(phased into v1.1)* |
| **3. Thin CUDA DLL + Python Orchestrator** | C++ only for `.omoe` mmap + CUDA kernels; model loop, DAC, and HTTP server in Python. | Fast prototype, but repeats Python dispatch overhead (`P2/P4/P6`), blocks full-token CUDA Graphs, and fails standalone zero-PyTorch goal. | Rejected |

---

## 5. System Architecture (6-Layer OOP Design)

Strict acyclic layer dependencies (`Layer N` may only depend on `Layer < N`):

```text
Layer 6: Apps & Bindings    orbiq-cli | orbiq-server (HTTP/SSE) | orbiq-bench | python/orbiq_engine (HF)
Layer 5: Public C11 ABI     include/orbiq/engine.h -> src/api/c_api.cpp (opaque handles, versioned structs)
Layer 4: Runtime & Models   ContinuousBatchScheduler | IModelRunner -> Drama3Runner | IAudioCodec -> CausalDacCodec
Layer 3: Memory & Cache     IMemoryTierManager (Tier S/M Full-Resident, Tier H Pinned-Core + ExpertLruCache + AsyncDMA)
Layer 2: Compute Backends   CudaDriver (RAII streams/events/graphs) | PtxKernelRegistry | ICodecBackend (Q2/Q4/RHT/MoE/Attn/GDN)
Layer 1: Container & I/O    OmoeReader (64B mmap + CRC32 + SHA-256) | TorchZipReader (codec.pth) | JsonReader | BpeTokenizer | WavIo
```

### 5.1 Core C++20 OOP Contracts (`include/orbiq/internal/` & `src/`)

1. **`IWeightStore` (`src/format/`):**
   - `OmoeReader`: RAII 64-byte-aligned `mmap` (`CreateFileMapping`/`MapViewOfFile` on Win32, `mmap` on POSIX), header CRC32 verification, lazy/full SHA-256 verification, zero-copy view `Span<const uint8_t>` for `payload`, `scales`, `extra_bytes` (zero-skip bitmask), and universal `OmoeCodecTable` LUT blobs.
   - `TorchZipReader`: Minimal zero-dependency ZIP central-directory parser + PyTorch Pickle `storage` offset extractor (`codec.pth` -> named `TensorView`s in FP16/FP32/BF16, zero Python).
2. **`ICodecBackend` (`src/backend/cuda/`):**
   - Owns warp-tile repacking (`[M, K_words] -> [M_tiles, K_blocks, 8, 32]` `uint4` on GPU at load/DMA time via a tiny repacker kernel so `.omoe` stays row-major while GPU reads 100% coalesced `ld.global.cs.v4.u32`!) and dispatches:
     - `rht_forward` / `rht_quant_i8` (`rht_256` & `rht_full`, deterministic SplitMix64 signs)
     - `dense_gemv` (`B = 1`) and **`dense_gemm` (`B = 2..64`, solving `P1`/`P5`)** for `Q4_KWT_L16`, `Q2_KWT_V4_W3`, `Q2_KWT_ALU_F12`, and `RAW FP16`
     - `embed_gather` (on-GPU row gather for both `Q4_KWT_L16` quantized `embed_tokens` and `RAW FP16` `audio_decoder.codebook_embeddings`, solving `P6`)
     - `moe_gate_up_swiglu` + `moe_down_reduce` taking **device pointers** (`const int32_t* d_topk_ids`, `const float* d_topk_w`, `const ExpertDevicePtrs* d_layer_table`) directly on GPU — **zero host readback** (`P2`)!
     - **Lossless `L0` Exact-Zero Compaction Handling:** For compacted experts (`metadata.zero_skip == true`, `n_active < orig_inter`), `moe_gate_up_swiglu` runs directly over `n_active` rows and `moe_down_reduce` runs directly over `down_padded_k` columns — because zero-columns of `down_proj` contribute `0` identically to the SwiGLU sum, **no runtime expansion to `orig_inter` is ever required**, giving `41.39%` free FLOP & bandwidth reduction on Layer 0!
3. **`IMemoryTierManager` (`src/runtime/`):**
   - Auto-selects tier from free CUDA VRAM (`cudaMemGetInfo`, reserving `700 MiB` WDDM headroom on Windows):
     - **`Tier S` (`>= 24 GB` GPU):** Loads **100% of `model.omoe`** (including `Q4-Studio` `~18.7 GiB`) + `DacDecoder` (`~480 MiB` decoder-only FP16) + multi-slot KV/GDN workspace (`max_batch_size = 4–8`) resident in VRAM. Populates static `d_expert_ptrs[40][256]` once -> **0 PCIe traffic, 100% CUDA Graph capturable**.
     - **`Tier M` (`12–16 GB` GPU, e.g., RTX 3060 12 GB / 4070) *(Architect Call)*:** Priority is **preserving full-token CUDA Graphs**! For `q2-fast`/`q2-pro` (`9.68 GiB`) + `DacDecoder` (`~480 MiB`) + CUDA context (`~300 MiB`) = `~10.46 GiB` (`~0.85 GiB` left on Windows 12 GB): `MemoryPlanner` keeps 100% of MoE experts resident in VRAM and dynamically caps `max_batch_size` (default `2`, or `4` if `embed_tokens` `250 MiB` stays in pinned host RAM) instead of forfeiting CUDA Graphs to `Tier H`. For `Q4-Studio` (`~18.7 GiB`) on 12–16 GB GPUs, `MemoryPlanner` automatically enters `Tier H` LRU caching.
     - **`Tier H` (`6–10 GB` GPU, e.g., local RTX 2060 6 GB, budget `<= 4.9 GiB`):**
       - **Pinned Resident Core (`~2.66 GiB` VRAM):** All non-MoE tensors (`Attention`, `DeltaNet`, `MTP`, `shared_expert`, `router`, `audio_codebooks`, `lm_head`, norms; `embed_tokens` stays in pinned host RAM on `Tier H` to free `+250 MiB` for `+324` more cached experts), decoder-only FP16 `DacDecoder` (`~480 MiB`), and pre-allocated activation/KV/GDN arenas (`~220 MiB`).
       - **GPU Expert LRU Cache (`~2.08 GiB` VRAM):** Fixed-slot slab allocator holding `~2,700` GPU-tiled routed experts (`0.77 MiB` each for Q2; dynamically resized for `1.54 MiB` Q4 experts on `Q4-Studio`), tracked by O(1) clock/LRU eviction + generation-tagged slot table so eviction never races with in-flight kernels, **plus `DacTransientAllocator` borrow/return hooks** (`on_begin_fn` / `on_end_fn`) so on-demand `DacEncoder` voice cloning temporarily borrows `~600 MiB` from LRU slots at frame boundary without OOM or permanently shrinking the steady-state cache!
       - **Pinned Host Expert Store + Async Copy Engine (`copy_stream`):** Keeps routed experts in `cuMemHostRegister` / pinned host memory (falling back to bounded pinned staging rings backed by `mmap` when host RAM `< 16 GB` or for `Q4-Studio` `> 15 GiB` experts). On each layer:
         1. Run `router` GEMV + `softmax_topk` on `compute_stream`; signal lightweight event to read only `8 × uint16` top-k IDs (`16 bytes`!).
         2. Immediately launch `shared_expert` (`Q4_KWT_L16`) + all **cache-hit** routed experts on `compute_stream`.
         3. Simultaneously DMA **only cache-miss experts** (`0.77 MiB` each) on `copy_stream` (overlapped with `shared_expert` + hits!), update `d_expert_ptrs` slot async, wait `copy_event`, and run remaining missed experts!
         4. Optional `--uva-zero-copy` mode: misses read directly from pinned host pointers inside the Q2 kernel without waiting for a staging copy (benchmarked head-to-head against staging DMA during implementation).
4. **`IModelRunner` & `Drama3Runner` (`src/models/drama3/`):**
   - Exact `FishOmniModel` (`config.json`) execution:
     - **40 Backbone Layers:** `30 × linear_attention` (Gated DeltaNet: `16` key heads × `128`, `32` value heads × `128`, causal `conv1d` k=4, `FP32` recurrent state, `ZeroCenteredRMS`) interleaved `3:1` with `10 × full_attention` (`16` Q heads, `2` KV GQA heads, `head_dim=256`, `qk_norm`, `attn_output_gate`, partial RoPE `0.25`, `theta=1e7`) + 40 × `256`-expert SwiGLU MoE (`top_k=8`, `norm_topk_prob=true`, `shared_expert` + `shared_expert_gate`).
     - **Audio Codebook-MTP (`codebook_mtp_shared`):** `4` shared enrichment layers + `9` per-codebook MTP heads (`10` codebooks total: codebook 0 semantic from backbone `lm_head` `[248099..252194]`, codebooks `1..9` predicted causally by MTP `heads.{1..9}` `[4096, 2048]`), all MTP linear layers in `Q4_KWT_L16` and acoustic heads/codebook embeddings in lossless `FP16`.
     - **Batched Prefill (`P1`):** Processes text prompt + reference audio frames in chunks (`chunk_size = 32/64`) using `Q4`/`Q2` batched GEMM (SIMT `dp4a` for Q2; register-tiled FP32-accumulated GEMM for Q4, `loc = 0 B`), **chunked Gated DeltaNet**, and **causal FlashAttention**. Pure text prompt tokens skip MTP execution (only semantic/audio prompt frames invoke MTP embedding summation as required by `FishOmniModel`), delivering `10×+` faster TTFA.
     - **Async Frame Loop (`P4`):** GPU-side semantic sampler (`temperature`, `top_k`, `top_p`, repetition penalty, and RAS history ring buffer on device) -> MTP codebooks `1..9` sampled on device without intermediate host sync -> every `K` frames (`8` or `16`), record `mtp_ready_event` and launch strictly causal stateful `DacDecoder` (`DacStreamState`, zero overlap/crossfade) on dedicated `dac_stream` while `compute_stream` immediately starts backbone frame `t+1`!
     - **Voice Cloning (`DacEncoder`):** Transient mmap loader (zero steady-state VRAM!) borrows temporary workspace via `DacTransientAllocator` on `Tier H`, loads encoder weights from `codec.pth` on demand, encodes reference 44.1 kHz WAV into `[T_ref, 10]` RVQ codes (cached in `RefPrefixCache`), then releases 100% of temporary encoder buffers back to `ExpertLruCache` before generation starts.
5. **`ContinuousBatchScheduler` (`src/runtime/`) *(Architect Call)*:**
   - **Prefill/Decode Interleaving:** Alternates bounded **chunked-prefill steps (`32–64` tokens)** cleanly between **batched-decode steps** (avoiding ragged hybrid prefill+decode kernel complexity while bounding active TTS stream jitter to one short chunk).
   - **CUDA Graph Capture Boundary (`Tier S`/`M`):** Captures 1 full decode graph per batch bucket `B in {1, 2, 4, 8}` covering all 40 backbone layers + `lm_head` + GPU semantic sampler + the 9-step MTP loop, using fixed-grid per-`(batch_slot, top_k)` MoE dispatch so `B > 1` executes with `0` host syncs.
   - Manages paged KV blocks (`16` tokens/page) for the 10 full-attention layers, per-slot FP32 DeltaNet recurrent state + `conv1d` ring buffers for the 30 linear-attention layers, and per-slot `DacStreamState`.
6. **Public Surfaces (`include/orbiq/`, `src/api/`, `src/apps/`, `python/`):**
   - **C11 ABI (`include/orbiq/engine.h`):** Opaque `orbiq_engine_t*`, `orbiq_session_t*`, versioned option/telemetry structs (`struct_size`), streaming PCM callback for real-time TTS, exact telemetry (`prefill_ms`, `decode_ms`, `tok_per_sec`, `audio_rtf`, `peak_vram_bytes`, `expert_cache_hits/misses`, `gpu_clock_mhz`, `gpu_temp_c`).
   - **CLI (`orbiq-cli`):** Opens local bundle folders/files (`--model <local_dir_or_omoe>`) for `--inspect`, `--verify`, `--tts` (prompt + optional `--voice-ref` + `--ref-text` + `--out out.wav`), and `--bench --json` (honest L2-cold + E2E telemetry).
   - **HTTP Server (`orbiq-server`):** Lightweight embedded HTTP/1.1 + SSE server loading a local bundle folder and exposing OpenAI-compatible `/v1/audio/speech` (WAV & chunked PCM streaming, inline `voice_ref_base64`), `/v1/models`, `/health`, and `/v1/chat/completions` (wired for v1.1 LLMs).
   - **Python Wrapper (`python/orbiq_engine/`):** Zero-PyTorch `ctypes` binding to `orbiq_engine.dll`/`.so` + `huggingface_hub` integration (`OrbiqEngine.from_pretrained("OrbiqProject/drama-3-Orbiq-Q2-Fast")`) that downloads & caches `model.omoe`, `codec.pth`, and configs locally and opens the native engine.

### 5.2 Exact RTX 2060 6 GB (`Tier H`) VRAM Budget Breakdown (Critical Check)

On Windows WDDM RTX 2060 6 GB (`6,144 MiB` physical, safe runtime budget **`<= 4,900 MiB`**):

| Resident Component on `Tier H` (6 GB GPU) | Exact Size (`MiB`) | Notes |
|---|---:|---|
| Dense Attention + DeltaNet + MTP linear (`208` Q4 tensors) | `1,082` | From verified `q2-fast` `orbiq-moe inspect` |
| MoE `shared_expert` (`120` Q4) + Routers (`80` FP16) + Norms/SSM (`372` FP32) | `121` | Exact verified sizes |
| Audio Codebooks & Acoustic MTP Heads (`23` FP16 tensors) | `512` | Exact verified sizes |
| Text `lm_head.weight` (`1` Q4 tensor) | `250` | Resident on GPU for fast vocab GEMV |
| Text `embed_tokens.weight` (`1` Q4 tensor, `250 MiB`) | `0` *(Host)* or `250` *(GPU)* | **Tier H policy:** Keep `embed_tokens` in pinned host RAM (1 row = `1 KB` lookup/token!) to free `+250 MiB` for `+324` more cached MoE experts; keep on GPU on `Tier M`/`S`! |
| `DacDecoder` FP16 weights + streaming state (`codec.pth` decoder-only subset) | `~480` | **Decoder-only subset** of `codec.pth` (encoder stays transient on demand; `~460 MiB` FP16 decoder weights + `17 MiB` `DacStreamState`) |
| Activations, KV Pages (10 attn layers, `2` KV heads × `256` × FP16), 30 DeltaNet states, MTP scratch | `~220` | Pre-allocated static arena (zero per-step `cuMemAlloc`) |
| **Subtotal Pinned Core (`Tier H`)** | **`~2,665 MiB`** | Leaves **`~2,150 MiB`** free inside the `4,900 MiB` ceiling! |
| **GPU Expert LRU Cache (`2,700` slots × `0.77 MiB`)** | **`~2,080 MiB`** | Holds **`26.4%`** of all `10,240` experts simultaneously in VRAM! |
| **Total Steady-State Peak VRAM (`Tier H`)** | **`~4,745 MiB`** | Safe `< 4.9 GiB` on 6 GB RTX 2060 Windows WDDM! |

*(Exact `DacDecoder` decoder-only FP16 weight size inside `codec.pth` will be measured verbatim during Task 1 before locking the final LRU slot count; if it differs from `460 MiB`, `MemoryPlanner` computes the exact remaining LRU slot count dynamically at startup from `vram_budget - pinned_core_bytes`!)*

---

## 6. Standalone `.cu` Kernel Catalog & Build Architecture

All `.cu` files live cleanly under `cuda/` (100% open-source, strict `loc = 0 B`, `fast_math = False`):

```text
d:\Work\orbiq-engine\
├── build.zig                     # 1-command zero-MSVC build (zig c++ + ptxgen AOT)
├── CMakeLists.txt                # Standard cross-platform CMake build (Win/Linux)
├── include/orbiq/
│   ├── engine.h                  # Public C11 ABI
│   └── omoe_format.h             # Public .omoe v1 C struct constants
├── cuda/
│   ├── common.cuh                # PTX helpers (dp4a, shfr32, ld.cs, f16, carry-free neg)
│   ├── rht.cu                    # RHT-256 / RHT-Full forward, inverse & fused quant_i8
│   ├── repack.cu                 # GPU row-major -> 32-row uint4 warp-tile repacker
│   ├── codec_v4_w3.cu            # Q2_KWT_V4_W3 GEMV, Batched GEMM (N=16/32/64), Fused MoE
│   ├── codec_alu_f12.cu          # Q2_KWT_ALU_F12 (0 B LUT) GEMV, Batched GEMM, Fused MoE
│   ├── codec_q4_l16.cu           # Q4_KWT_L16 GEMV, Batched GEMM, Fused MoE, Q4 Embed Gather
│   ├── ops_norm_rope_sample.cu   # ZeroCenteredRMS, partial RoPE, router softmax/topk, GPU RAS sampler
│   ├── ops_deltanet.cu           # Gated DeltaNet recurrent step + chunked prefill + causal conv1d
│   ├── ops_attention.cu          # Paged GQA decode + causal FlashAttention prefill (attn_output_gate)
│   └── ops_dac.cu                # 44.1 kHz Causal Modded-DAC decoder & transient encoder kernels
├── src/
│   ├── format/                   # omoe_reader, torch_zip_reader, json_reader, sha256, crc32, wav_io
│   ├── tokenizer/                # bpe_tokenizer (byte-level BPE + Drama-3 special/speaker tags)
│   ├── backend/cuda/             # cuda_driver, ptx_registry, codec_backend, graph_capture
│   ├── runtime/                  # memory_planner, expert_lru_cache, pinned_dma, scheduler
│   ├── audio/                    # dac_decoder, dac_encoder (transient mmap)
│   ├── models/drama3/            # drama3_config, drama3_loader, drama3_runner, drama3_mtp, drama3_prefill
│   ├── api/                      # engine_impl, c_api
│   └── apps/                     # orbiq_cli, orbiq_server, orbiq_bench, ptxgen
├── python/orbiq_engine/          # ctypes wrapper + HF from_pretrained()
├── tests/                        # Unit, CUDA parity (<=1e-5 vs orbiq-moe), Graph, DAC, E2E Drama-3 WAV
└── docs/                         # Architecture, .omoe spec link, benchmarks, ADR-001 honesty rules
```

### Verification Gates (Every Milestone Must Pass Before Advancing)
- **`G0-BUILD`:** `zig build` (and `CMakeLists.txt` CI) cleanly compiles `orbiq_engine.dll`, `orbiq-cli.exe`, `orbiq-server.exe`, `orbiq-bench.exe`, and all test binaries with `-std=c++20 -O3 -Wall -Wextra -Werror`, and `ptxgen` emits header-free AOT PTX (`sm_75..sm_90`, `fast_math = False`) — runnable even on GPU-less CI runners.
- **`G1-FORMAT`:** `OmoeReader` opens and verifies real `E:\orbiq-moe-builds\release_drama3_q2_fast\model.omoe` (`31,525` tensors, `9.678 GiB`) and `q2-pro\model.omoe`, and `TorchZipReader` reads every tensor in `codec.pth` bit-exactly against PyTorch.
- **`G2-KERNELS` *(Live GPU Gate, Architect Call)*:** Loads 100% of embedded PTX kernels via `cuModuleLoadDataEx` and enforces **`cuFuncGetAttribute(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES) == 0` on 100% of kernels**, plus exact per-family numerical parity:
  - `RHT`, `Q4_KWT_L16` GEMV / SIMT-FP32 Batched GEMM / Fused MoE: `max_abs <= 1e-5` vs FP32 reference.
  - `Q2_KWT_V4_W3`, `Q2_KWT_ALU_F12` (`dp4a` GEMV, Batched GEMM `N=16/32/64`, Fused MoE): `max_abs <= 1e-5` vs exact `dequant(W) @ dequant(rht256_quant_i8(x))` reference.
  - Chunked `DeltaNet` prefill vs sequential step: `max_abs <= 1e-4`; Paged `Attention` / causal `FlashAttention` (FP16 KV): `max_abs <= 5e-4`.
  - Strictly causal stateful `DacDecoder` & transient `DacEncoder` (FP16): `max_abs <= 1e-3` vs offline PyTorch FP32 reference (and `0` chunk-boundary clicks/glitches).
- **`G3-GRAPH-AND-TIERH`:** Synthetic multi-layer CUDA Graph capture verifies `0` host syncs on `Tier S/M` (`B = 1..8`), and `Tier H` LRU Cache + `DacTransientAllocator` borrow/return + async DMA stress test verifies bit-exact equivalence to resident execution within `< 4.9 GiB` VRAM on RTX 2060.
- **`G4-E2E-DRAMA3`:** Full end-to-end zero-PyTorch synthesis from real `q2-fast` and `q2-pro` `.omoe` bundles (English + Vietnamese + voice cloning from `user_vi_ref.wav`), audio verified via real WAV listening + honest measured `TTFA`, `tok/s`, `audio_rtf`, `peak_vram`, and `expert_cache_hit_rate`.

---

## 7. Left to the Builder

The following low-level implementation details are intentionally left to the implementation plan / builder (within the hard constraints above):
- Exact internal hash-table / intrusive-list data structure for `ExpertLruCache` (provided O(1) lookup/evict, generation-safe async reclamation, and `DacTransientAllocator` borrow/return hooks).
- Exact HTTP server library choice (minimal embedded POSIX/WinSock HTTP/1.1 server vs vendored single-header `cpp-httplib` — must remain zero external system dependencies).
- Exact tile-scheduling tuning constants (`BLOCK_M`, `BLOCK_N`, `SPLIT_K`) for the new multi-column `N=16/32/64` Q2/Q4 prefill GEMM kernels (provided `loc = 0 B` and `G2-KERNELS` parity).
- Exact streaming chunk frame count (`8` vs `16` frames) for strictly causal `DacDecoder` dispatch (latency vs GPU occupancy trade-off; output is sample-identical regardless of chunk size).
