# Orbiq Engine — System Architecture

`OrbiqLabs/orbiq-engine` is a standalone, Apache-2.0 C++20 and CUDA runtime for `.omoe` v1 quantized Sparse-MoE models (initially targeting **Fish Audio Drama-3-35B** `OQ2_M` and forward-compatible `OQ4_L`, with an abstract model-runner boundary ready for v1.1 MoE LLMs). See [`docs/RECIPES.md`](./RECIPES.md) for the full codec (`Q2_IHT_F12`, `Q2_IHT2`, `Q4_KWT_L16`), declarative recipe (`OQ<bits>_<tier>`), and multi-quant `-OMOE` repository specification.

> **Scope:** This document describes the implemented architecture, data layouts, memory tiering math, and verified kernel/build invariants. Live end-to-end throughput, latency, and VRAM measurements are maintained separately in [`docs/BENCHMARKS.md`](./BENCHMARKS.md) directly from `orbiq-bench --json` and `orbiq-cli` runs.

---

## 1. Design Principles & Hard Invariants

1. **No PyTorch or CUDA Toolkit Required at Runtime:**
   - Native binaries (`orbiq_engine.dll` / `liborbiq_engine.so`, `orbiq-cli`, `orbiq-server`, `orbiq-bench`) open local multi-quant `.omoe` v1 bundle directories (`drama-3-OQ2_M.omoe`, `codec.pth`, `config.json`, `tokenizer.json`) directly in C++20, resolving `<dir>:<QUANT>`, `--quant <RECIPE>`, explicit `.omoe` paths, or auto-discovered single-`.omoe` bundles.
   - All CUDA `.cu` modules under `cuda/` are self-contained and header-free (no `<cuda_fp16.h>` or CUDA Toolkit SDK headers — only inline PTX and `cuda/common.cuh`).
   - Build-time `ptxgen` compiles every `.cu` module ahead of time with `fast_math = false` across 5 virtual architectures (`compute_75`, `compute_80`, `compute_86`, `compute_89`, `compute_90`) and embeds them directly into `orbiq_engine`. At runtime, `CudaDriver` loads `nvcuda.dll` / `libcuda.so.1` dynamically and lets the NVIDIA display driver JIT-compile the highest compatible PTX forward-compatibly to `sm_75..sm_120+`.
2. **Mandatory Zero Register Spills (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`):**
   - `PtxKernelRegistry::load_all()` queries `cuFuncGetAttribute(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)` on every loaded kernel at startup and fails (`ORBIQ_ERR_CUDA`) if any kernel spills even 1 byte to local memory.
3. **Eliminating All Six Legacy Orchestration Bottlenecks (`P1–P6`):**
   - **`P1` (Batched Prefill):** Multi-column `Q2`/`Q4`/`UINT6-b256`/`FP16` batched GEMM (`dense_gemm`), Chunk-64 WY Gated DeltaNet prefill, causal FlashAttention prefill, and batched 13-layer Codebook-MTP KV prefill (`[0, pm.rows - 1)`).
   - **`P2` (Device-Driven MoE & Dual CUDA Graphs):** Device-resident 56-byte `DeviceExpertSlot` table (`d_expert_ptrs[L][256]`) read directly by GPU MoE and intermediate-RHT kernels. Full-step CUDA Graph capture runs on `Tier S` / `Tier M`, and **Tier H Hybrid UVA** captures two persistent CUDA Graphs (40-layer backbone + 13-layer MTP) directly over VRAM-pinned LFU hot experts + pre-tiled PCIe UVA cold experts with zero per-layer host synchronization.
   - **`P3` (Saturated `sm_75+` Codecs, Load-Time Fast Slabs & Lossless Zero-Skip):** Release codecs (`Q2_IHT_F12` / `Q2_IHT2` lookup-free 0 B LUT and `Q4_KWT_L16`) plus `RAW FP16`, deterministic SplitMix64 `RHT-256`/`RHT-Full`, load-time conversion of dense/shared `Q4_KWT_L16` projections into `UINT6-asym-b256` (`dp4a.u32.s32`, ~50% fewer memory reads than FP16 and zero trellis decode ALU) and `W8A8-b256` where profitable, plus direct execution over compacted active rows `n_active` / `down_padded_k` without runtime expansion.
   - **`P4` (Async Audio Pipeline):** GPU-side semantic and codebook sampling with SMEM-cached device-resident repetition-penalty and RAS history ring buffer, feeding a strictly causal stateful 44.1 kHz `DacDecoder` (`DacStreamState`) overlapped on dedicated `dac_stream` with pinned async PCM DMA (no overlap-add or crossfade).
   - **`P5` (Continuous Batching):** `KvGdnPool` (paged FP16 KV blocks `16` tok/page + per-slot FP32 DeltaNet SSM/conv state, read by an 8-warp `uint4`-vectorized Flash-Decode kernel) + `ContinuousBatchScheduler` alternating bounded chunked prefill (`32–64` tok) with batched decode (`B in {1, 2, 4, 8}`).
   - **`P6` (Static Decode Hot Path):** Pre-allocated activation and workspace arenas, GPU-side `Q4_KWT_L16` and `FP16` embedding gather, and a 64-slot pinned step-scalar ring buffer for async graph launches without per-step host allocations.
4. **Clean Open/Private Boundary:**
   - This public repository contains inference and runtime code only — no packer, Viterbi trellis search, FWHT quantization, or Weyl-EM training code.

---

## 2. Six-Layer Acyclic OOP Architecture

Dependencies are strictly acyclic (`Layer N` may only depend on `Layer < N`), enforced by the static/shared library graph in `build.zig` and `CMakeLists.txt`:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 6: Applications & Language Bindings                                    │
│   orbiq-cli  |  orbiq-server (HTTP/1.1 + SSE)  |  orbiq-bench  |  python/   │
├──────────────────────────────────────────────────────────────────────────────┤
│ Layer 5: Stable Public C11 ABI (`orbiq_engine.dll` / `liborbiq_engine.so`)   │
│   include/orbiq/{engine.h,omoe_format.h}  ->  src/api/{engine_impl,c_api}   │
├──────────────────────────────────────────────────────────────────────────────┤
│ Layer 4: Model Runners & Audio Codecs                                        │
│   IModelRunner -> Drama3Runner (src/models/drama3/)                          │
│   IAudioCodec / IAudioStreamState -> CausalDacCodec / DacStreamState         │
├──────────────────────────────────────────────────────────────────────────────┤
│ Layer 3: Memory Planning, Expert Caching, Paged State & Scheduling           │
│   MemoryPlanner (Tier S/M/H) | ExpertLruCache (+ DacTransientAllocator)      │
│   PinnedExpertStore & AsyncExpertDma | KvGdnPool | CudaGraphCache | Scheduler│
├──────────────────────────────────────────────────────────────────────────────┤
│ Layer 2: Compute Backends & Embedded AOT-PTX Kernels (89 Kernels, loc = 0 B) │
│   CudaDriver (nvcuda dynamic loader + RAII) | PtxKernelRegistry              │
│   ICodecBackend -> CudaCodecBackend | CudaOpsDispatcher | cuda/*.cu          │
├──────────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Container Formats, Tokenization & Zero-Dependency Core I/O          │
│   IWeightStore -> OmoeReader (.omoe v1 mmap) & TorchZipReader (codec.pth)    │
│   BpeTokenizer (UAX #15 NFC) | Drama3PromptBuilder | SHA256/CRC32/JSON/WAV   │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Locked Cross-Layer Abstract Interfaces

| Layer | Header | Interface / Contract | Concrete v1.0 Implementation(s) |
|---|---|---|---|
| **Layer 1** | `src/format/weight_store.h` | `orbiq::format::IWeightStore`, `TensorSpan`, canonical codec/dtype/role parsers & `make_rht_seed()` | `OmoeReader`, `TorchZipReader` |
| **Layer 2** | `src/backend/cuda/codec_backend.h` | `orbiq::cuda::ICodecBackend`, 56-byte `DeviceExpertSlot`, `CodecLutDevice` | `CudaCodecBackend` |
| **Layer 2** | `src/backend/cuda/ops_dispatcher.h` | `orbiq::cuda::CudaOpsDispatcher`, `DeltaNetConfig`, `AttentionConfig`, `RasSampleParams` | Direct AOT-PTX dispatcher |
| **Layer 4** | `src/audio/audio_codec.h` | `orbiq::audio::IAudioCodec`, `IAudioStreamState`, `DacTransientAllocator` | `CausalDacCodec` (`DacDecoder` + transient `DacEncoder`), `DacStreamState` |
| **Layer 4** | `src/models/model_runner.h` | `orbiq::models::IModelRunner`, `ModelCapabilities`, `TtsRequest`, `TextGenRequest` | `Drama3Runner` (`create_drama3_runner()`) |
| **Layer 5** | `include/orbiq/engine.h` | Strict C11 ABI (`ORBIQ_ABI_VERSION = 1`, opaque `orbiq_engine_t` / `orbiq_session_t`, versioned `struct_size` structs) | `orbiq::api::EngineImpl`, `SessionImpl` |

---

## 3. Layer 1 — Container Readers, Core I/O & BPE Tokenizer

### 3.1 `OmoeReader` (`src/format/omoe_reader.{h,cpp}`)
- Implements `IWeightStore` over read-only memory-mapped `.omoe` v1 files (`MmapFile`: `CreateFileMappingW`/`MapViewOfFile` on Windows, `mmap` on POSIX).
- Validates the 32-byte `omoe_preamble_t` (`magic == "OMOE0001"`, `version == 1`, `header_len`, `header_crc32`, `data_offset` 64-byte aligned, `file_size`).
- Verifies IEEE 802.3 CRC32 over the JSON header before parsing (`JsonReader`), validates every tensor's `payload`, `scales`, `extra_bytes` (zero-skip bitmask), and universal `codec_tables` byte ranges against `file_size` with overflow-safe arithmetic, and supports on-demand full-file SHA-256 verification (`verify_integrity(full_sha256)`).
- Exposes zero-copy `TensorSpan` slices and deterministic `make_rht_seed(layer_idx, proj)` matching `orbiq_moe.rht.make_rht_seed` bit-for-bit (`(layer_idx + 1) * 0x9E3779B97F4A7C15 + proj_id * 0xBF58476D1CE4E5B9`, `gate=1, up=2, down=3`).

### 3.2 `TorchZipReader` (`src/format/torch_zip_reader.{h,cpp}`)
- Loads PyTorch ZIP checkpoints (`codec.pth`, 541 tensors in Drama-3) with **zero Python and zero PyTorch**.
- Parses ZIP32 and ZIP64 End-of-Central-Directory records, enforces `ZIP_STORED` (`method == 0`, `comp_size == uncomp_size`) for zero-copy tensor views, and runs a hardened bounded Pickle VM over `data.pkl` to extract tensor names, shapes, strides, storage keys, dtypes (`FP32`/`FP16`/`BF16`/`BOOL`), and element offsets with strict negative/overflow rejection.

### 3.3 `BpeTokenizer` & `Drama3PromptBuilder` (`src/tokenizer/`)
- Native C++20 HuggingFace `tokenizer.json` loader supporting embedded UAX #15 Unicode NFC normalization, 7-branch GPT-4/Qwen/Drama-3 pre-tokenization, byte-level BPE rank merges, special/added token longest-match splitting (`<|speaker:0|>`, `<|im_start|>`, `<|im_end|>`, `<|voice|>`, `<|audio_start|>`, `<|audio_end|>`), and `added_ids_` decode bypass.
- `Drama3PromptBuilder` formats Fish Drama-3 `reference-bracket-v1` prompts with optional zero-shot voice-cloning reference codes and optional `--ref-text` transcript framing.

---

## 4. Layer 2 — Header-Free AOT-PTX Build & 89-Kernel Catalog

### 4.1 Build Pipeline (`src/apps/ptxgen.cpp`, `src/backend/cuda/{cuda_driver,ptx_registry}.{h,cpp}`)
1. At build time, `ptxgen` dynamically loads `nvrtc64_120_0.dll` / `libnvrtc.so` (via `--nvrtc-dir` or `ORBIQ_NVRTC_DIR`) and compiles all 8 header-free `.cu` modules under `cuda/` against `cuda/common.cuh` for `compute_75, compute_80, compute_86, compute_89, compute_90` with `--use_fast_math` disabled (`fast_math = false`), emitting `orbiq_aot_ptx.inc` (`40` embedded PTX blobs).
2. At runtime, `CudaDriver` loads `nvcuda.dll` / `libcuda.so.1` dynamically and exposes RAII wrappers (`DeviceBuffer`, `PinnedBuffer`, `CudaStream`, `CudaEvent`, `CudaGraph`, `CudaGraphExec`) plus optional NVML GPU SM clock and temperature queries.
3. `PtxKernelRegistry::load_all()` selects the highest embedded architecture `<= device_cc` (requiring `sm_75+`), loads all 8 modules via `cuModuleLoadDataEx`, resolves all **89** kernel symbols, and enforces `local_bytes == 0` on every kernel.

### 4.2 Complete 89-Kernel AOT-PTX Catalog (All `loc = 0 B`, `fast_math = false`)

| Module (`cuda/*.cu`) | Kernels | Role & Highlights |
|---|---:|---|
| `rht.cu` | **15** | External SplitMix64 `RHT-256` & `RHT-Full` (`K = 512/1024/2048/4096` + general multi-stage FWHT), fused `rht256_quant_i8_sum_kernel` (zero-safe degenerate blocks), and device-indexed `rht_moe_down_prep_{q2,f32}_{512,gen}` reading per-expert `down_padded_k` directly from `DeviceExpertSlot` |
| `repack.cu` | **3** | Row-major `.omoe` payload -> 32-row coalesced `uint4` warp-tile layout (`repack_q2_tiles_u32`: `[mt, n_b256, 4, 32] uint4`; `repack_q4_tiles_u32`: `[mt, n_b256, 8, 32] uint4`; `repack_q4_scales_u16`: `[mt, n_b256, 32] fp16`) |
| `codec_alu_f12.cu` | **11** | Lookup-free `0 B` SMEM LUT `Q2_IHT_F12` (`L16_FSH5`), `Q2_IHT2`, and generic Irwin-Hall ALU dense GEMV, batched prefill GEMM, and device-driven fused MoE |
| `codec_q4_l16.cu` | **14** | `Q4_KWT_L16` (`V1_L16_WEYL_EM` 4 KiB LUT) dense GEMV, batched FP32-accumulated GEMM, device-driven fused MoE, GPU `embed_gather_q4_l16` (+ inverse RHT), load-time `UINT6-asym-b256` & `W8A8-b256` fast `dp4a` dense GEMV/GEMM kernels, plus `RAW FP16` `embed_gather_fp16`, `gemv_dense_fp16`, `gemm_dense_fp16` |
| `ops_norm_rope_sample.cu` | **9** | `ZeroCenteredRMS` & fused `axpy_rmsnorm`, `axpy`, `silu_mul`, `shared_gate_add`, `mtp_unfolded_eh_cat`, `partial_rope` (accepting device `pos_dev` for CUDA Graphs), `router_softmax_topk`, and SMEM-cached GPU semantic/codebook sampler with rep-penalty + RAS ring buffer |
| `ops_deltanet.cu` | **6** | Causal `conv1d` (`k=4`) step & prefill, fused Gated DeltaNet recurrent step (`16 K -> 32 V` heads, FP32 state), Chunk-64 WY batched prefill (`orbiq_gdn_prep_ab_qkv_prefill_f32` + `orbiq_gdn_chunk64_wy_f32`), and batched `RMSNormGated` |
| `ops_attention.cu` | **3** | Fused QK-norm + partial RoPE + paged KV append, 8-warp `uint4`-vectorized paged GQA Flash-Decode (`16 Q / 2 KV`, `head_dim = 256`, `page_size = 16`, `attn_output_gate`), and causal FlashAttention prefill |
| `ops_dac.cu` | **28** | Strictly causal 44.1 kHz Modded-DAC decoder (18 kernels: RVQ lookup, 8-layer sliding-window Transformer post-net with RoPE ring cache, Snake activation, transposed-conv upsampling, ResUnits, final `conv96 + tanh`) and transient voice-clone encoder (10 kernels: `OIK->OKI` repack, causal Conv1d/GEMM blocks, 10-codebook RVQ projection + argmin) |
| **Total** | **89** | **100% verified `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`** |

### 4.3 Warp-Tile & Device-Driven MoE Layout
- Every routed expert slot is described on device by `cuda::DeviceExpertSlot` (`static_assert(sizeof == 56)`):
  - `{ gw, gs, uw, us, dw, ds }` (six 64-bit GPU device or UVA pointers) + `{ n_active, down_padded_k }`.
- **Lossless Layer-0 Compaction:** When `n_active < moe_intermediate_size` (e.g., Layer 0 zero-skip `n_active = 232`, `down_padded_k = 256`), `moe_gu_*_dev` computes only `n_active` rows and zeroes `[n_active .. down_padded_k)`, `rht_moe_down_prep_*` reads each expert's own `down_padded_k` from `d_layer_table[d_topk_ids[slot]]`, and `moe_dn_*_dev` contracts directly over `down_padded_k` columns with **zero runtime expansion** and **zero host sync**.

---

## 5. Layer 3 — Memory Tiering, Expert LRU Cache, Paged State & CUDA Graphs

### 5.1 `MemoryPlanner` (`src/runtime/memory_planner.{h,cpp}`)
`MemoryPlanner::plan()` inspects the `.omoe` file (`ModelMemoryFootprint`), the measured decoder-only FP16 `DacDecoder` footprint (`~404.4 MiB` on real `codec.pth`), and live CUDA free/total VRAM (`cuMemGetInfo_v2`), applying platform safety reserves (`700 MiB` WDDM headroom on Windows, `300 MiB` CUDA context reserve, `kTierHHardCapBytes = 4,900 MiB` on `<= 6.5 GiB` GPUs).

Per-slot runtime state is computed directly from model geometry via `MemoryPlanner::estimate_per_slot_state_bytes()` (for Drama-3 at `max_seq_len = 2048`: `10` KV layers × `128` pages × `2 × 2 × 16 × 256 × 2 B` + `30` DeltaNet layers × (`32 × 128 × 128 × 4 B` SSM + `8192 × 3 × 4 B` conv) + `17 MiB` `DacStreamState` ≈ `~120 MiB/slot`) plus `kBaseActivationArenaBytes = 96 MiB` and `kTierHSafetyMarginBytes = 64 MiB` fragmentation headroom below the `4,900 MiB` Tier H cap:

| Tier | Target Hardware | MoE Residency | `embed_tokens` | `max_batch_size` | CUDA Graphs |
|---|---|---|---|---|---|
| **`Tier S`** | `>= 24 GB` VRAM (e.g. RTX 4090 / A100) | **100% Full Resident** (all `10,240` experts, including `OQ4_L`) | GPU (`Q4`/`FP16` gather) | Up to `8` (`B in {1,2,4,8}`) | **ON** (full-step) |
| **`Tier M`** | `12–16 GB` VRAM (`OQ2_M`) | **100% Full Resident** (prioritizes preserving full CUDA Graphs) | GPU (or pinned host if needed for `B=4`) | Capped dynamically (`1..4`) | **ON** (full-step) |
| **`Tier H`** | `6–10 GB` VRAM (e.g. RTX 2060 6 GB WDDM `<= 4,900 MiB`) or `OQ4_L` on 12–16 GB | **Hybrid GPU-LFU Slab + Pre-Tiled PCIe UVA Zero-Copy** (on 6 GB `OQ2_M`: `~1,757` LFU slots pinned in VRAM + pre-tiled pinned host UVA for cold misses, peak `<= 4,900 MiB`) | Pinned Host RAM (`+250 MiB` freed -> extra GPU hot-expert slots) | `1` | **ON** (Dual Graphs: 40L backbone + 13L MTP over hybrid VRAM/UVA table) |

### 5.2 `ExpertLruCache`, `PinnedExpertStore`, `AsyncExpertDma` & `DacTransientAllocator`
- **`ExpertLruCache` (`src/runtime/expert_lru_cache.{h,cpp}`):**
  - Single contiguous 256-byte-aligned GPU slab (`capacity_slots * slot_bytes`) with an O(1) intrusive doubly-linked list (zero heap allocations in the decode hot path) and device-resident `d_table_` (`DeviceExpertSlot[L * 256]`).
  - **Hybrid GPU-LFU + UVA Zero-Copy (Default on `Tier H`):** Tracks per-expert access frequencies across utterances, promotes the hottest experts directly into GPU VRAM slots (`d_table_` points straight to VRAM for hits and directly to pre-tiled pinned host UVA pointers for misses), and replays captured backbone + MTP CUDA Graphs with **zero per-layer host synchronization** and **zero per-miss staging DMA stalls**.
  - **Generation-Tagged Epoch Protection:** `begin_layer_epoch()` advances `current_epoch_`. `pick_victim_slot()` strictly refuses to evict any slot with `last_epoch >= current_epoch_` (returning `kInvalidSlot` -> `ORBIQ_ERR_OOM` rather than corrupting an expert active in the current layer).
  - **`make_dac_borrow_allocator()` (`DacTransientAllocator`):** Allows transient `DacEncoder` voice-cloning to borrow contiguous VRAM from the tail of the LRU slab at frame boundaries (`on_begin_fn` synchronizes device; `alloc_fn` evicts only tail slots `[new_usable .. usable_slots_)`; `free_fn` recomputes `borrow_tail_end_` from remaining active slab borrows and restores `usable_slots_` so repeated allocations inside one borrow scope reuse the same tail address; `on_end_fn` frees any direct-CUDA fallback allocations and rebuilds `free_list_` cleanly with 0 leaked bytes even on error paths).
- **`PinnedExpertStore` & `AsyncExpertDma` (`src/runtime/pinned_dma.{h,cpp}`):**
  - **Hybrid UVA Zero-Copy Mode (default on `Tier H`):** `PinnedExpertStore::materialize_pinned_uva()` validates tensor bounds, allocates atomically into mapped portable pinned host memory (`cuMemHostAlloc` with `DEVICEMAP`), and **CPU-repacks** Q2/Q4 weights and scales via UB-free `std::memcpy` into the exact 32-row warp-tile layout matching `cuda/repack.cu` bit-for-bit (`ExpertHostDesc::is_tiled = true`). On cache miss, the GPU kernel streams pre-tiled pinned host memory directly over PCIe UVA inside the captured CUDA Graph; hot experts promoted to VRAM are served from GDDR6 with zero PCIe traffic.
  - **Staging DMA Fallback Mode (`--no-uva`):** Bounded pinned host staging ring + GPU `repack_scratch_` on dedicated `copy_stream`, overlapping cache-miss expert H2D + GPU tile repack (`copy_stream`) with `shared_expert` + cache-hit expert execution (`compute_stream`).

### 5.3 `KvGdnPool` & `ContinuousBatchScheduler` (`src/runtime/{kv_gdn_pool,scheduler}.{h,cpp}`)
- **`KvGdnPool`:** Exact byte-level match to `ops_attention.cu` and `ops_deltanet.cu`:
  - `kv_pages[layer]`: `[num_pages, 2 (K=0, V=1), n_kv=2, page_size=16, head_dim=256]` FP16 (`u16`)
  - `gdn_ssm[layer]`: `[max_batch_size, n_v=32, 128, 128]` FP32
  - `gdn_conv[layer]`: `[max_batch_size, conv_dim=8192, hist=3]` FP32
  - Supports host-RAM `SlotStateSnapshot` capture/restore for zero-VRAM-overhead `RefPrefixCache` reuse across repeated voice-cloning requests.
- **`ContinuousBatchScheduler`:** Alternates bounded `ChunkedPrefill` (`32–64` tokens) with `BatchedDecode` across up to `max_batch_size` slots, tracks per-slot KV page lifecycle, and immediately reclaims KV pages upon EOS or mid-flight cancellation.

### 5.4 `CudaGraphCache` (`src/runtime/cuda_graph_cache.{h,cpp}`)
- Caches captured `CUgraphExec` instances keyed by `(GraphKind, batch_bucket in {1, 2, 4, 8}, variant)`.
- Stores per-step dynamic scalars (`GraphStepScalars`: `positions[8]`, `seq_lens[8]`, `active_batch`, `step_index`, `rng_step`) in a fixed device buffer `d_scalars_` fed by a **64-slot pinned host ring buffer** (`kScalarRingSlots = 64`, `scalar_ring_cursor_++ % 64`). Back-to-back async `update_step_scalars_async()` + `launch_graph()` calls never overwrite in-flight host-to-device DMA payloads and require **zero host synchronization** between replay steps.

---

## 6. Layer 4 — `Drama3Runner` & Causal Modded-DAC Audio Pipeline

### 6.1 `Drama3Runner` (`src/models/drama3/`)
Implements `IModelRunner` for Fish Audio Drama-3-35B (`FishOmniModel`):
- **Backbone (40 layers, `hidden_size = 2048`):** `30` Gated DeltaNet layers (`16 K / 32 V × 128`, `conv1d k=4`) interleaved `3:1` with `10` Full Attention layers (`16 Q / 2 KV × 256`, `attn_output_gate`, `ZeroCenteredRMS` QK-norm, partial RoPE `0.25`, `theta = 1e7`) + `40 × 256`-expert SwiGLU MoE (`top_k = 8`, `norm_topk_prob = true`, `moe_intermediate_size = 512`) + `shared_expert` + `shared_expert_gate`.
- **Codebook-MTP (`drama3_mtp.{h,cpp}`):** `4` shared enrichment Transformer layers + `9` per-codebook residual MTP layers predicting acoustic codebooks `1..9` causally from codebook `0` (semantic tokens `[248099..252194]` + EOS `248046`).
- **Batched Prefill & `RefPrefixCache` (`drama3_prefill.{h,cpp}`):** Runs prompts in chunks (`chunk = 32`) via batched GEMM, Chunk-64 WY DeltaNet, causal FlashAttention, and batched 13-layer Codebook-MTP prefill over `[0, pm.rows - 1)` (preserving aligned MTP KV & RoPE across both pure-text and voice-cloned prompts). Caches encoded voice-reference codes + `SlotStateSnapshot` in host RAM keyed by WAV path/mtime/size or SHA-256 + `ref_text` so subsequent calls with the same voice clone skip both `DacEncoder` and reference-prefix prefill.
- **Overlapped Async Frame Loop (`drama3_runner.{h,cpp}`):**
  1. Backbone step + GPU semantic RAS sampling + 9-step MTP run on `compute_stream`.
  2. Every `dac_chunk_frames` frames (default `16`, configurable via `--dac-chunk`), `Drama3Runner` signals `dac_stream` to decode `[chunk, 10]` RVQ codes into `chunk * 2048` 44.1 kHz float32 PCM samples via `CausalDacCodec::decode_chunk_async()` while `compute_stream` immediately starts generating the next backbone frames, streaming PCM chunks to `orbiq_pcm_callback_t` via pinned host buffers (`h_dac_pcm_`) with mid-stream cancellation support (`ORBIQ_ERR_CANCELLED`).

### 6.2 `CausalDacCodec` (`src/audio/{dac_decoder,dac_encoder}.{h,cpp}`)
- **`DacDecoder` + `DacStreamState`:** Loads **only** the decoder subset of `codec.pth` directly into a single FP16 GPU slab (`~404.38 MiB` weights + `~16.51 MiB` persistent `DacStreamState` holding 8-layer sliding-window attention KV rings and exact causal Conv1d/ConvTranspose1d history buffers), with FP64 `weight_norm` folding at load time. Output is sample-exact regardless of chunk size — zero overlap-add or crossfade artifacts.
- **`DacEncoder`:** Zero steady-state VRAM. On voice-cloning requests, borrows temporary GPU workspace via `ExpertLruCache::make_dac_borrow_allocator()`, streams encoder weights from the already-mmapped `TorchZipReader`, emits `[T_ref, 10]` RVQ codes, and guarantees RAII release of 100% of temporary VRAM before generation starts.

---

## 7. Layers 5 & 6 — Public C11 ABI, Native Apps & Python HF SDK

- **Layer 5 (`include/orbiq/engine.h`, `src/api/{engine_impl,c_api}.cpp`):**
  - Exports a strict C11 binary-stable ABI (`ORBIQ_ABI_VERSION = 1`, `struct_size` forward-compatibility checks, thread-local `orbiq_last_error()`, serialized GPU execution across sessions, offline zero-GPU `orbiq_inspect_path` / `orbiq_verify_path`).
- **Layer 6 Native Binaries (`src/apps/`):**
  - `orbiq-cli`: Local `--inspect`, `--verify [--full-sha256]`, and `--tts` (Win32 UTF-8 argv support, multi-quant `--quant <RECIPE>` / `<dir>:<QUANT>`, optional `--voice-ref` + `--ref-text`, `--json` telemetry).
  - `orbiq-server`: Embedded zero-dependency HTTP/1.1 server (`ws2_32` on Windows, POSIX sockets on Linux) exposing `GET /health`, `GET /v1/models`, `POST /v1/audio/speech` (`wav`, chunked 16-bit LE `pcm`, and chunked float32 `pcm_f32`, inline `voice_ref_base64`), and `/v1/chat/completions` (v1.1 LLM hook).
  - `orbiq-bench`: L2-cold codec micro-benchmark + live bundle E2E TTFA / tok/s / RTF / VRAM / cache-hit / NVML clock & temperature JSON reporter.
- **Layer 6 Python SDK (`python/orbiq_engine/`):**
  - Pure `ctypes` binding to `orbiq_engine.dll` / `liborbiq_engine.so` (`_abi.py`) without importing PyTorch (`"torch" not in sys.modules`), paired with `OrbiqEngine.from_pretrained("OrbiqProject/drama-3-OMOE", quant="OQ2_M")` or `"OrbiqProject/drama-3-OMOE:OQ2_M"` (`hub.py`) using selective `huggingface_hub.snapshot_download` (`allow_patterns`) to fetch only the chosen `.omoe` binary plus shared companions before opening the native engine.

---

## 8. v1.1 Extensibility — Plugging In General MoE LLMs

Core runtime modules (`OmoeReader`, `CudaCodecBackend`, `CudaOpsDispatcher`, `MemoryPlanner`, `ExpertLruCache`, `AsyncExpertDma`, `KvGdnPool`, `CudaGraphCache`, `ContinuousBatchScheduler`, `EngineImpl`, `orbiq-server`) contain **zero Drama-3 hardcoded tensor names**. Adding a v1.1 MoE LLM (e.g., `Qwen3-MoE`, `DeepSeek-V3`, `Mixtral`, `OLMoE`) requires only implementing a new concrete `IModelRunner` under `src/models/<arch>/` that overrides `load()` and `generate_text()` and registering its architecture string in `EngineImpl::open()`.
