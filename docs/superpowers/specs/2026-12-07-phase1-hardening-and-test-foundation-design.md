# Orbiq Engine — Phase 1 Design Specification: P0/P1 Hardening & Test/CI Foundation

- **Date:** 2026-12-07
- **Repository:** `i:/projects/orbiq/orbiq-engine` (`OrbiqLabs/orbiq-engine`, Apache-2.0)
- **Scope:** Phase 1 of the multi-phase engine overhaul ("Vá trước") — establishing a hermetic, bypass-free 3-tier test & CI foundation and fixing all P0/P1 correctness, memory/CUDA-Graph lifetime, sampling/audio/prompt, and parser/server security bugs.
- **Follow-on Phases (Explicitly Out of Scope Here):** Phase 2 (Architecture Registry & Multi-Model Abstraction), Phase 3 (Clean CUDA Architecture, Tensor Core Prefill & Large-GPU Scaling), Phase 4 (End-to-End Continuous Batching `B > 1`), Phase 5 (Additional MoE LLM Runners & Competitive Benchmarks).

---

## 1. Intent & The Why

A deep code-level audit of `orbiq-engine` revealed that while the core `.omoe` decompression kernels (`Q2_IHT_F12`, `Q4_KWT_L16`, RHT) are strong, the surrounding runtime, inference pipeline, serving stack, and verification suite contain severe structural defects:
- **Silent model corruption & VRAM leaks:** Voice cloning on Tier S/M (`all_experts_resident == true`) permanently evicts and zeroes tail MoE experts (layers 38–39); `CudaGraphCache` holds dangling scratch pointers and leaks a 13-layer `CUgraphExec` on every distinct `(temperature, top_p, top_k)` tuple; `PinnedBuffer` returns `ORBIQ_OK` with `dev_ptr == 0ULL` on UVA mapping failure.
- **Inference & sample quality bugs:** GPU Nucleus (Top-P) sampling has an off-by-one bug that collapses stochastic decoding to greedy argmax; linear float bisection drops top-scoring tokens under wide logit ranges; RAS breaks greedy `top_k == 1` and permanently freezes the RNG state; WAV ingestion lacks DC removal, loudness/peak handling, high-stopband resampling, and DoS bounds; user text allows special-token prompt injection.
- **Format, tokenizer & server vulnerabilities:** Unbounded thread-per-connection DoS, socket FD-reuse race on `stop()`, blocking `send_all` inside `EngineImpl::exec_mu_`, HTTP smuggling vectors, 1 Hz WAV 1.76 GiB DoS, ZIP64 uint64 wraparound SIGSEGV, cyclic pickle stack overflow, `OmoeReader` / `Drama3Weights` unvalidated tensor byte lengths, and `BpeTokenizer` `max_id` OOM + O(L²) merge DoS.
- **False-green & machine-locked tests:** 9/12 test suites hardcode developer drive letters (`C:\`, `D:\`, `E:\`), multiple tests silently skip or mask broken code (e.g., `ALU_F12` MoE Stage 1 is never checked against CPU weights; VRAM leak tolerance `4 MiB` exceeds the `0.84 MiB` leaked buffer; `test_c11_abi.c` never links `orbiq_engine`), and there is zero CI, sanitizer, or coverage instrumentation.

Fixing these defects **before** introducing Architecture Registry, Tensor Core prefill, or Continuous Batching ensures every subsequent architectural change is protected by fast, truthful, automated regression gates.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Hermetic 3-Tier Test & CI Foundation:** Separate tests into `cpu-unit` (zero GPU, zero 10 GB weights), `gpu-synthetic` (any `sm_75+` GPU, tiny generated fixtures), and `e2e-real-model` (env-configured real `.omoe` bundle). Eliminate every hardcoded drive path, every silent skip, and every false-green assertion. Add sanitizer/coverage build options and a GitHub Actions CI workflow.
2. **Zero P0/P1 Memory, CUDA Graph & Lifetime Defects:** Guarantee zero silent expert destruction on Tier S/M voice cloning, zero dangling pointers or unbounded VRAM leaks in `CudaGraphCache`, accurate `MemoryPlanner` accounting across Tiers S/M/H, safe rollback on `ExpertLruCache`/`AsyncExpertDma`/`KvGdnPool` failures, and refcounted `EngineImpl`/`SessionImpl` lifetimes with non-blocking metadata queries.
3. **Mathematically Exact Sampling & Clean Audio/Prompt Handling:** Fix all GPU sampler bugs (Top-P, Top-K bit-space bisection, RAS/RNG, `top_k > 256`, `eps_cut`), prevent special-token prompt injection, harden WAV ingestion/resampling/normalization, and fix `DacEncoder` scratch overlap and duration bounds.
4. **Hardened Format Readers, Tokenizer & HTTP Server:** Eliminate all crash/DoS/race/smuggling defects across `OmoeReader`, `TorchZipReader`, `BpeTokenizer`, `HttpServer`, CLI, and `orbiq-bench`.

### Non-Goals (Deferred to Phases 2–5)
- Introducing `ModelArchitectureRegistry`, `ModelDescriptor`, or new MoE LLM runners (Phase 2 & 5).
- Rewriting backbone/MTP prefill GEMMs with `mma.sync` Tensor Cores, grouped MoE GEMM, FlashDecoding Split-K, or moving decode 100% GPU-resident with GPU embedding gather (Phase 3).
- Wiring `ContinuousBatchScheduler` end-to-end into `Drama3Runner` / `EngineImpl` for concurrent `B > 1` GPU decode (Phase 4) — *except* fixing the intrinsic bugs in `scheduler.cpp` so its unit tests are truthful and it is ready for Phase 4.
- Adding multi-sentence text chunking / crossfade synthesis pipelines (higher-level feature; Phase 1 fixes defaults, validation, and prompt safety for single-utterance TTS).
- Changing `ORBIQ_ABI_VERSION` (`1`) or breaking binary layout compatibility of public C11 ABI structs in `include/orbiq/engine.h` and `include/orbiq/omoe_format.h`.

### Anti-Goals (Hard Failure Conditions)
- Any CUDA kernel reporting `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES > 0` (`loc > 0 B`) or compiled with `--use_fast_math`.
- Any hardcoded machine-local path (`C:\`, `D:\`, `E:\`, `I:\`) remaining in `build.zig`, `CMakeLists.txt`, `src/`, `tests/`, or `python/`.
- Any silent `if (exists)` test skip or tolerance larger than the defect being tested.
- Adding third-party C++ runtime dependencies (keep zero external C++ deps, zero PyTorch, zero runtime CUDA Toolkit).

---

## 3. Hard Constraints

1. **Toolchains & Warnings-as-Errors:** Both `build.zig` (Zig `0.17.1+`, embedded Clang 22) and `CMakeLists.txt` (MSVC/GCC/Clang on Windows/Linux) must build cleanly with `-std=c++20 -Wall -Wextra -Werror` and `-std=c11 -Wall -Wextra -Werror -Wpedantic`.
2. **AOT-PTX & NVRTC Discovery:** `ptxgen` compiles header-free `cuda/*.cu` for `compute_75..90` with `fast_math = false`. Remove the private `C:\Work\Tools\VieNeu-TTS\...` fallback from `build.zig:112`; require explicit `-Dnvrtc-dir` / `ORBIQ_NVRTC_DIR` / system PATH / `CUDA_PATH` lookup with a clear diagnostic message when missing.
3. **Hardware Validation Baseline:** All `cpu-unit`, `gpu-synthetic`, and `e2e-real-model` suites must pass on the local **NVIDIA RTX 2060 6 GB (`sm_75`, Windows WDDM, `<= 4,900 MiB` peak VRAM)** using the local bundle resolved via environment variables (`ORBIQ_TEST_MODEL_DIR`, `ORBIQ_TEST_SAMPLES_DIR`, `ORBIQ_TEST_GOLDEN_DIR`).
4. **C11 ABI Stability:** Preserve `ORBIQ_ABI_VERSION == 1` and exact byte sizes/offsets of all public structs in `include/orbiq/engine.h` and `include/orbiq/omoe_format.h`, verified by `_Static_assert` in C11 and matching assertions in `python/orbiq_engine/_abi.py`.

---

## 4. Approaches Considered & Selection

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. Test/Fixture/CI Foundation First + TDD P0/P1 Hardening** | Build 3-tier test harness, synthetic fixtures (`.omoe`, `codec.pth`, `tokenizer.json`, WAV), sanitizer/coverage flags, and CI first; fix all false-greens; then patch all 3 clusters of P0/P1 defects (Memory/Graph, Sampling/Audio/Prompt, Format/Tokenizer/HTTP) with regression tests written first for each defect. | Adds upfront fixture-generator work (~1 extra milestone), but guarantees 100% reproducible regression coverage on every machine/CI and provides a safe foundation for Phases 2–4. | **SELECTED** |
| **B. Direct P0/P1 Patches on Existing Test Layout** | Patch the P0/P1 bugs and replace `E:\` paths with env vars in existing test files; defer synthetic fixtures, test tiering, sanitizers, and CI to a later phase. | Faster immediate turnaround, but leaves OOM, corrupt-file, Tier-S-on-6GB, and multi-client HTTP paths untestable on CI and vulnerable to silent regressions during Phase 2–4 refactors. | Rejected |
| **C. Inference-Only Hotfixes** | Fix only GPU sampling, Tier S/M borrow, MTP graph leak, WAV, and prompt bugs; leave server/parser DoS bugs and test bypasses untouched. | Smallest diff, but leaves critical server/parser security defects and false-green test suite unresolved. | Rejected |

---

## 5. Detailed Technical Design (4 Workstreams)

### Workstream 1 — Test Architecture, Synthetic Fixtures, Sanitizers, Coverage & CI

#### 1.1 Shared Test Harness & Environment Resolver (`tests/common/`)
- **`tests/common/test_harness.h`** *(Architect Call)*: Header-only zero-dependency C++20 micro-framework replacing ad-hoc per-file `CHECK` macros:
  - Registers named test cases (`ORBIQ_TEST(suite, name)`), supports `--filter <substr>`, `--list`, and per-test elapsed timing.
  - Distinguishes non-fatal `EXPECT_TRUE`/`EXPECT_EQ`/`EXPECT_NEAR` (continues test to report all failures) from fatal `REQUIRE_TRUE` (aborts only the current test case via exception/return without leaking RAII handles).
  - Explicit `TEST_SKIP(reason)` macro prints `[SKIP]` and increments a skip counter; exits non-zero if `--strict-no-skip` is passed. Silent `if (exists)` skips are banned.
- **`tests/common/test_env.h`**: Resolves `ORBIQ_TEST_MODEL_DIR`, `ORBIQ_TEST_SAMPLES_DIR`, `ORBIQ_TEST_GOLDEN_DIR`, and `ORBIQ_TEST_QUANT` (default `"OQ2_M"`). Zero hardcoded drive letters.

#### 1.2 Deterministic Synthetic Fixture Generator (`tests/common/synthetic_fixtures.{h,cpp}`)
Generates temporary, deterministic, byte-valid (and intentionally malformed) artifacts in a per-test scratch directory:
- **Synthetic `.omoe` v1 writer:** Emits valid 32B `OMOE0001` preamble, CRC32 JSON header, 64B-aligned tensors across `Q2_IHT_F12` (`L16_FSH5`), `Q4_KWT_L16` (`V1_L16_WEYL_EM` + 4 KiB LUT), and `RAW` (`FP16`/`FP32`), including zero-skip `n_active < orig_inter` experts, valid SHA-256 digests, and corrupt-variant mutators (truncated payload, shape/nbytes mismatch, bad CRC32, bad SHA-256, huge `header_len`).
- **Synthetic `codec.pth` writer:** Emits valid `ZIP_STORED` PyTorch ZIP + Pickle v2 `data.pkl` with controllable tensors, plus corrupt mutators (ZIP64 wraparound offset, cyclic pickle `MEMOIZE`/`BINGET` dict, non-contiguous strides, big-endian storage).
- **Synthetic `tokenizer.json` & WAV generators:** Mini BPE tokenizer with special tokens (`<|im_start|>`, `<|im_end|>`, `<|voice|>`, `<|speaker:0|>`), plus corrupt `max_id` / malformed UTF-8 variants; WAV generator supporting 16/24/32-bit PCM, IEEE float32, arbitrary sample rates (including adversarial `1 Hz` and streaming `data_len = 0xFFFFFFFF`).

#### 1.3 Three-Tier Test Layout & Build Integration (`build.zig`, `CMakeLists.txt`)
Split and wire tests into 3 explicit tiers:
1. **`cpu-unit`** (`zig build test-cpu` / `ctest -L cpu`): Runs with **zero GPU and zero external models**:
   - `test_c11_abi` (**linked against `orbiq_engine`** + `_Static_assert` on `sizeof`/`offsetof` of every public C11 ABI struct, cross-checked against `python/orbiq_engine/_abi.py`).
   - `test_core_utils` (SHA-256, CRC32, JSON including mismatched brackets, WAV resampler stopband/DC/peak/DoS/streaming-RIFF, mmap).
   - `test_format_and_tok_unit` (synthetic `.omoe` + `codec.pth` + `BpeTokenizer` including ZIP64 wraparound, cyclic pickle, `max_id` OOM rejection, long-piece BPE performance, UTF-8/Unicode edge cases, prompt injection guard).
   - `test_runtime_cpu` (`MemoryPlanner` across 6/12/16/24 GB + Q2/Q4 + forced tiers + reserve cliff; `ContinuousBatchScheduler` leak/admission/concurrency tests).
   - `test_http_server_unit` (HTTP parser smuggling/bounds/chunked/base64, bounded worker pool saturation `503`, FD-reuse `stop()` stress, error semantics — using a mock/stubbed engine or offline error endpoints).
   - `pytest python/tests/test_python_sdk.py -m "not gpu"` (fully hermetic using `tmp_path` instead of `E:\`).
2. **`gpu-synthetic`** (`zig build test-gpu` / `ctest -L gpu -j1` with `RESOURCE_LOCK GPU`): Runs on **any `sm_75+` GPU without the 10 GB Drama-3 bundle**:
   - `test_cuda_rht` (including full numerical value parity for `rht_moe_down_prep_q2_512` and `gen`).
   - `test_cuda_codecs` (synthetic `Q2_IHT_F12`, `Q4_KWT_L16`, `W8A8-b256`, `UINT6-asym-b256`, `RAW FP16`, **fixing Stage 1+2 end-to-end CPU reference parity for `ALU_F12` MoE**, `x_sum == nullptr` safety, and `eid >= num_experts` bounds).
   - `test_cuda_ops` (fixing `axpy` check, fixing `B=3` DeltaNet to verify **all 3 batch slots & updated states**, comprehensive GPU sampler suite covering Top-P boundary crossing, Top-K over Top-P normalization, wide-range logit bisection, `top_k == 1` greedy + RAS non-interference, `top_k > 256` + `eps_cut`, `vocab_slice > 4097`, and device-scalar `DeviceSampleParams`).
   - `test_tierh_and_graph` (synthetic multi-layer Tier S/M/H tests: leak test using `>= 16 MiB` allocation or exact allocator accounting; Tier S/M voice-clone residency retention test proving zero experts are zeroed; `CudaGraphCache::invalidate_all()` on scratch reallocation; single-graph MTP across 20 distinct `(temp, top_p, top_k)` tuples; `PinnedBuffer` `dev_ptr == 0` rejection; `KvGdnPool` snapshot bounds + async sync; `AsyncExpertDma` multi-slot promotion race & rollback).
3. **`e2e-real-model`** (`zig build test-e2e` / `ctest -L e2e -j1` with `RESOURCE_LOCK GPU`): Requires `ORBIQ_TEST_MODEL_DIR`:
   - Real `.omoe` + `codec.pth` + `tokenizer.json` integrity, `test_dac_gpu` (strict golden parity when `ORBIQ_TEST_GOLDEN_DIR` is set; explicit `TEST_SKIP` otherwise, never masked), `test_drama3_runner` (**two-run bit-exact deterministic `temp=0, seed=42` semantic+RVQ code parity** via an internal `Drama3Runner::synthesize_tts_with_codes()` helper for any `ORBIQ_TEST_QUANT`, non-degenerate semantic-token entropy + `rms > 0.005` + `peak <= 1.0`, plus optional committed `OQ2_M` regression digest once Phase 1 fixes land; `UINT6` vs `Q4` multi-layer drift check; `RefPrefixCache` cold/warm + `reference_wav_bytes` + `mtime`/`ref_text` invalidation; Staging-DMA fallback via `ORBIQ_DISABLE_UVA=1`), `test_c_api_and_server` (live `/v1/audio/speech` `wav`/`pcm`/`pcm_f32` + `voice_ref_base64` + `rms > 0.005` + `peak <= 1.0` + `/v1/chat/completions` honest `501` check + concurrent multi-client + slow-client isolation + 5× cancel `0 B` engine VRAM leak via `orbiq_engine_inspect()`), `test_e2e_drama3`, and full Python SDK `pytest`.

#### 1.4 Build Flags, Sanitizers, Coverage & GitHub Actions CI
- **`build.zig` & `CMakeLists.txt`:**
  - Do not hardcode `-O3`/`/O2` in flag arrays when building Debug/Sanitizer/Coverage modes; drive optimization from Zig `optimize` / CMake `CMAKE_BUILD_TYPE`.
  - Add `-Dsanitize=none|ubsan|asan` (Zig) / `-DORBIQ_SANITIZE=OFF|UBSAN|ASAN` (CMake) and `-Dcoverage=true` / `-DORBIQ_COVERAGE=ON` (`-fprofile-instr-generate -fcoverage-mapping` on Clang/Zig).
  - Add `scripts/check_coverage.py` to generate `llvm-cov` line/branch summaries on Linux CI (target ≥75% line coverage on Layer 1 + CPU Layer 3/5/6).
  - Add `.github/workflows/ci.yml`:
    - Installs `nvidia-cuda-nvrtc-cu12` via `pip` on GPU-less Linux & Windows runners so `ptxgen` compiles and validates all 8 `.cu` modules AOT (`sm_75..90`) on every push/PR!
    - Builds full engine + tests with Zig (Windows + Linux) and CMake (Linux GCC/Clang), runs `test-cpu` (with ASan+UBSan and coverage on Linux) + hermetic `pytest`.

---

### Workstream 2 — Memory, Lifetime, CUDA Graph & Planner Hardening

1. **Tier S/M Voice-Cloning Residency Protection (`drama3_runner.cpp`, `expert_lru_cache.cpp`):**
   - When `plan_.all_experts_resident == true`, `Drama3Runner::encode_reference_pcm()` first attempts direct transient allocation via `driver_.mem_alloc` (`transient_alloc = nullptr`).
   - If direct allocation fails with `ORBIQ_ERR_OOM` (e.g., a tight 12 GB Tier M GPU), it falls back to a **restoring borrow scope**: `ExpertLruCache` records every evicted `(layer_idx, expert_idx)` pair during the borrow, and `Drama3Runner` synchronously re-uploads all evicted experts from `expert_store_` back into their slots and flushes `d_table_` before `encode_reference_pcm()` returns. Result: **zero permanent expert loss on any tier**.
2. **`CudaGraphCache` Lifetime & Single-Graph MTP (`ops_norm_rope_sample.cu`, `ops_dispatcher.{h,cpp}`, `drama3_mtp.cpp`, `drama3_runner.cpp`, `cuda_graph_cache.{h,cpp}`):**
   - Introduce `DeviceSampleParams` (64-byte POD uploaded via async H2D from a pinned ring buffer before each graph replay) and add a device-params kernel entry / pointer parameter in `orbiq_sample_semantic_ras_gpu`.
   - `run_mtp_decode_step()` now captures **at most 1 MTP graph** per batch bucket (`variant_tag = 1`), completely eliminating the unbounded VRAM leak and 32-bit hash collisions.
   - Pre-allocate `CudaOpsDispatcher` and `CudaCodecBackend` scratch buffers to full `max_chunk = 32` worst-case geometry inside `Drama3Runner::load()`; add a reallocation callback/counter that calls `graph_cache_.invalidate_all()` if any scratch buffer or KV slab ever reallocates.
   - In `CudaGraphCache::capture_or_replay()`, only insert `CUgraphExec` into `graphs_` **after** initial launch succeeds. Add per-ring-slot `CudaEvent` synchronization before overwriting `scalar_ring_cursor_ % 64`.
3. **`PinnedBuffer` & `PinnedExpertStore` Atomicity (`cuda_driver.cpp`, `pinned_dma.cpp`, `drama3_runner.cpp`):**
   - `PinnedBuffer::allocate()`: when `(flags & kCuMemHostAllocDevicemap) != 0` and `mem_host_get_device_pointer` fails, immediately `mem_free_host(hp)` and return `ORBIQ_ERR_CUDA` (never `ORBIQ_OK` with `dev_ptr_ == 0ULL`).
   - `PinnedExpertStore::materialize_pinned_uva()`: assert `d_base != 0ULL`, wrap worker threads in an exception-safe RAII joiner, and release `pinned_backing_` cleanly if `install_uva_fallback()` fails in `Drama3Runner::load()`.
4. **Dead `embed_gpu_` Removal, Unified `MemoryPlanner` & Exact VRAM Accounting (`memory_planner.{h,cpp}`, `cuda_driver.{h,cpp}`, `drama3_loader.cpp`, `drama3_runner.cpp`):**
   - *(Architect Call)* In Phase 1, stop uploading unused `embed_gpu_` on Tier S/M (`embed_on_gpu = false` in `MemoryPlanner` until Phase 3 wires GPU embedding gather), immediately reclaiming **250–1,000 MiB** of wasted VRAM.
   - **Move dense-unpack budgeting into `MemoryPlanner` *(Architect Call)*:** Add `dense_unpack_mode` (`None`, `U6_b256`, `I8_b256`) and `dense_unpack_extra_bytes` to `ModelMemoryFootprint` / `TierPlan` so `MemoryPlanner` and `Drama3Runner::load()` share a single source of truth and can never disagree on 12 GB or 24 GB GPUs:
     - Count all KV layers including MTP (`num_kv_layers = backbone_kv + mtp_layers` when MTP tensors exist).
     - Exclude host-mmap-only tensors (`lm_head.weight`, `codebook_embeddings`, host MTP embeddings) from `pinned_core_weights_bytes`.
     - Compute exact `routed_experts_bytes` and `single_expert_slot_bytes` directly from `.omoe` tensor shapes/codecs (eliminating the hardcoded `800 KiB` Q2 constant at `drama3_runner.cpp:397`, fixing the `OQ4_L` 24 GB Tier-S silent demotion).
     - **12 GB Tier-M precedence *(Architect Call)*:** Respect an explicit user `opts.max_batch_size > 0` first (falling back from `I8` → `U6` → `None` as needed to fit that batch size). Under `opts.max_batch_size == 0` (auto), prefer **`U6_b256` at `B = 2`** over slow `Q4` LUT at `B = 4` when `B = 4 + U6_b256` does not fit (since `B > 1` batching is not yet active in Phase 1 and `U6_b256` yields ~2× faster decode).
   - Fix `MemoryPlanner::plan_from_footprint()` edge cases:
     - Fix reserve cliff: `budget = (free_vram_bytes > reserve) ? (free_vram_bytes - reserve) : 0ULL`.
     - **Forced `opts.tier` semantics *(Architect Call)*:** Gate the `ref_total >= 20 GiB` physical-GPU heuristic on `ORBIQ_TIER_AUTO` only. Explicit `opts.tier = ORBIQ_TIER_S` or `ORBIQ_TIER_M` succeeds whenever `all_experts_resident + arena(B)` fits inside `budget` (allowing synthetic Tier S/M residency tests on RTX 2060 6 GB and small models on 16 GB GPUs); if a forced tier cannot fit `budget`, fail `load()` with `ORBIQ_ERR_OOM` rather than silently downgrading.
     - Apply `kTierHAllocCap` (`4,830 MiB`) **only** on `<= 6.5 GiB` Windows WDDM GPUs when `opts.vram_budget_mb == 0`; never clamp explicit `--vram-budget-mb` or 8–16 GB Tier-H GPUs down to `4,830 MiB`.
     - Remove the forced `64`-slot OOM floor at `drama3_runner.cpp:491`; require `>= 8` slots (`top_k`) or return `ORBIQ_ERR_OOM` cleanly. Update `plan_.tier = ORBIQ_TIER_H` if dynamic residency fallback ever occurs.
   - **Public C11 ABI VRAM Semantics *(Architect Call, preserves `ORBIQ_ABI_VERSION == 1`)*:**
     - `CudaDriver` tracks exact atomic `live_alloc_bytes_`, `peak_alloc_bytes_`, `live_alloc_count_`, and `live_graph_exec_count_` across all `mem_alloc`/`mem_free` and `graph_instantiate`/`graph_exec_destroy` calls.
     - `orbiq_model_info_t::vram_used_bytes` reports exact `driver_.live_alloc_bytes()` (WDDM-deterministic, enabling strict black-box C11 `0 B` leak verification via `orbiq_engine_inspect()` without blocking on `exec_mu_`).
     - `orbiq_telemetry_t::peak_vram_bytes` reports `std::max(cuMemGetInfo_delta_peak, driver_.peak_alloc_bytes())` so the `<= 4,900 MiB` WDDM ceiling still honestly accounts for CUDA context, PTX module, and `CUgraphExec` driver overhead. Internal GPU tests additionally assert `live_graph_exec_count_` stays constant (`<= 2`).
5. **`KvGdnPool`, `ExpertLruCache`, `AsyncExpertDma`, `ContinuousBatchScheduler` & `EngineImpl`/`SessionImpl`:**
   - **`KvGdnPool`:** Record `page_size`, `num_kv_heads`, `kv_head_dim` in `SlotStateSnapshot`; validate `snap.num_pages_saved <= slot_pages_[slot_idx].size()`; use `uint64_t` for all page/byte arithmetic; use pinned host buffers for `h_block_tables_` & `h_seq_lens_`; synchronize `stream` before `restore_slot_snapshot` returns; rollback `free_pages_`/`slot_pages_` on H2D error; assert MTP `n_kv_head`/`head_dim` equal backbone KV dims at `Drama3Runner::load()`.
   - **`ExpertLruCache` / `AsyncExpertDma`:** Add a rolling `stage_cursor_` with `copy_stream_` fence before wrapping in `promote_expert_lfu_async` (eliminating `stage_idx = 0` host overwrite); synchronize `copy_stream_` in `Drama3Runner` on any error during `process_step_topk_and_promote`; make `acquire_slot_*` atomic with rollback if `write_device_slot` or `transfer_expert_to_slot_async` fails; validate exact per-field bounds (`gw/gs/uw/us/dw/ds`) against their own sub-slot limits; keep `free_list_` consistent when `free_fn` shrinks borrow range; replace stack `MissCand misses[320]` with pre-allocated `std::vector` sized to `num_layers * top_k`; zero-pad Q2 scale tail bytes in `drama3_loader.cpp`.
   - **`ContinuousBatchScheduler`:** Add internal `std::mutex`, prune finished/cancelled requests from `requests_` (keep bounded completed ring or erase on reap), enforce KV-page capacity admission check before admitting/stepping so OOM never leaves partial mutations, and remove double `reset_slot`.
   - **`EngineImpl` / `SessionImpl`:** Store `std::shared_ptr<EngineImpl>` inside `orbiq_engine` and `SessionImpl` so `orbiq_engine_close` before `orbiq_session_close` cannot UAF; split read-only cached `model_info_`/`capabilities_` under `meta_mu_` so `/health`, `/v1/models`, `inspect()`, `is_open()` never block on `exec_mu_`; close old `runner_` before loading new one in `EngineImpl::open()`; validate `generate_text` floats; make `Drama3Runner::generate_text()` return `ORBIQ_ERR_UNSUPPORTED` honestly (`supports_text_generation = false`) instead of the fake `"[audio synthesized]"` stub.

---

### Workstream 3 — Inference, GPU Sampler, Audio/WAV & Prompt Fixes

1. **GPU Sampler (`cuda/ops_norm_rope_sample.cu` + `ops_dispatcher.{h,cpp}`):**
   - **Exact Nucleus (Top-P) over Top-K:** After sorting the Top-K candidates (`eff_k <= 256`), compute `topk_sum = sum_{j=0..eff_k-1} exp((v_j - gmax) / T)`, normalize `p_j = exp(...) / topk_sum`, and keep token `j` if `j == 0 || (cum_before < top_p && (eps_cut <= 0.0f || p_j >= eps_cut))` before updating `cum_before += p_j`.
   - **Exact IEEE-754 Bit-Space Bisection:** Convert finite floats to order-preserving `u32` (`float_to_ordered_u32(f)`) and bisect `[lo_u, hi_u]` in 32 iterations (`mid_u = lo_u + ((hi_u - lo_u) >> 1)`). Guaranteed exact convergence with zero overflow and guaranteed `count(v > lo) < eff_k`, eliminating `atomicAdd` race drops.
   - **Greedy & RAS/RNG Fix:** Gate RAS on `temperature > 1e-5f && top_k != 1 && tok != eos_index`. Advance `d_rng_state[b]` whenever any stochastic draw executed (`+1` step normal, `+2` steps if RAS drew). When `top_k == 0` (Top-K disabled), do not force `ras_top_k` onto the normal path; in RAS fallback use `ras_top_k` explicitly as intended.
   - **Fix `top_k > 256` Fallback:** Use ordered-int bisection to find exact `k`-th threshold `logit_cut` (admitting strictly `> hi` plus deterministic tie-break on `lo`), normalize Top-P over retained Top-K mass, apply `eps_cut`, and clamp `eff_logit <= gmax`.
   - **Device-Scalar Parameters:** Add optional `const DeviceSampleParams* d_params` (when non-null, overrides scalar `temperature`/`top_k`/`top_p`/`eps_cut`/`rep_penalty` inside the kernel) so MTP CUDA Graphs are sampling-parameter-invariant. Maintain `loc == 0 B`.
   - **Kernel Guard Fixes:** Fix `gemm_dense_alu_f12` / `gemm_dense_alu_generic` to reject `x_sum == nullptr` (or compute block sums in-kernel matching GEMV); add `eid < num_experts` bounds check to `moe_gu_*` / `moe_dn_*`; make `CudaDriver::launch_kernel` return `ORBIQ_ERR_INVALID_ARG` on zero grid/block dims; add C++20 transparent hash lookup in `PtxKernelRegistry::get_func()` to eliminate per-launch `std::string` allocations.
2. **Prompt & TTS Defaults (`drama3_prompt.cpp`, `drama3_runner.cpp`):**
   - **Allowlisted Multi-Speaker Tag Parser (Zero Prompt Injection):** Preserve full multi-speaker Drama-3 support (and existing inline `<|speaker:0|>` test fixtures) while closing all control-token injection:
     - Tokenize structural prompt wrappers (`<|im_start|>`, `<|im_end|>`, `<|voice|>`) with `allow_special = true`.
     - For user text and reference transcript: if no `<|speaker:` tag appears anywhere, prepend `<|speaker:0|> ` (preserving any explicit `<|speaker:N|>` chosen by the caller — never stripping `N`). Segment the string on exact `<|speaker:N|>` substrings (where `N` is digits and the token exists in `tok.token_to_id()`): emit each matched `<|speaker:N|>` token ID directly, and encode every intervening text segment with **`allow_special = false`** so `<|im_start|>`, `<|im_end|>`, `<|voice|>`, `<|audio_start|>`, and `<|semantic:*|>` in user input are always tokenized as plain text.
   - **Consistent Defaults & Reference Transcript:** Align `Drama3Runner` default `max_audio_frames` to `512` (matching `orbiq_tts_params_default`). When `reference_text` is omitted/empty, emit an empty reference text field (`Text: <|speaker:0|>\nSpeech: `) rather than silently injecting English `"Hello."` for non-English voices *(Architect Call — avoids hallucinated English phonemes on Vietnamese/CJK voice clones)*.
3. **Audio / WAV & `DacEncoder` (`wav_io.cpp`, `dac_encoder.cpp`, `drama3_loader.cpp`):**
   - **`WavIo::read_mono_44k1` (raw, deterministic PCM loader):**
     - Reject invalid/DoS sample rates outside `[8000, 192000]` Hz and reject input audio exceeding `60` seconds (`max_frames` safety cap), using `int64_t` indexing throughout.
     - Accept streaming/piped RIFF `data` chunks (`chunk_sz == 0xFFFFFFFFu` or `> remaining` when `data` is the last chunk, clamping to actual remaining bytes) and support 8-bit unsigned PCM & 64-bit IEEE float WAVs.
     - Upgrade `resample_sinc` to a **precomputed polyphase Kaiser-windowed sinc filter** (`beta = 9.0`, `> 80 dB` stopband attenuation, 64 phases × 32 taps — eliminating 15–31M inner-loop `sin/cos` calls).
   - **`WavIo::preprocess_voice_reference(pcm, opts)` *(Architect Call — applied automatically in `Drama3Runner::synthesize_tts()` for both `reference_wav_path` and `reference_wav_bytes`; NOT applied inside `DacEncoder::encode_wav_transient()` so `test_dac_gpu` retains exact PyTorch FP32 golden parity)*:**
     1. **DC-offset removal:** Subtract sample mean in FP64.
     2. **Linear peak limiting:** If `peak > 0.99f`, linearly scale the entire clip so `peak == 0.95f` (zero nonlinear distortion, no double hard-clipping).
     3. **Quiet-clip gain lift with silence floor:** Compute RMS; if `rms >= -50 dBFS` (`0.00316f`, silence gate so dead silence is not amplified to full-scale noise) and `rms < -26 dBFS` (`0.0501f`), apply linear gain toward target `-20 dBFS` (`0.10f`) clamped by `0.95f / peak` so it never clips.
     4. **Hop-boundary anti-click fade-out:** If `pcm.size() % 2048 != 0` and `pcm.size() > 220`, apply a 5 ms (220-sample) half-cosine fade-out on the tail samples prior to zero-padding so reference VQ prompts end cleanly without boundary clicks.
   - **`DacEncoder` & `Drama3Weights`:**
     - Cap voice-clone reference audio at `<= 30` seconds (`<= 650` frames) with a clear `ORBIQ_ERR_INVALID_ARG` message (preventing multi-GiB transient OOM).
     - Allocate a dedicated `d_raw_stage` slice sized to `>= 16 MiB` (or `max_conv_weight_bytes`) separate from `d_work_a`/`b`/`c` so block 3 (`16 MiB`) never overlaps active work buffers.
     - Validate `codebook_embeddings.weight` is `OMOE_CODEC_RAW` + `OMOE_DTYPE_FLOAT16` in `drama3_loader.cpp` instead of blind casting.

---

### Workstream 4 — Format, Tokenizer, CLI & HTTP Server Hardening

1. **`OmoeReader` & `Drama3Weights` (`omoe_reader.cpp`, `drama3_loader.cpp`, `json_reader.cpp`):**
   - Cap `.omoe` JSON `header_len <= 256 MiB`; reject `uint64_t` truncation in `read_u32`; reject empty `sha256` on `codec_tables` during `verify_all_sha256()`.
   - Validate expected minimum `payload_nbytes` and `scales_nbytes` against tensor `shape`, `codec_id`, and `payload_dtype` in `OmoeReader::open()`, and assert exact expected dimensions/dtypes in `Drama3Weights` (`lm_head.shape[1] == hidden_size`, aux vecs strictly FP16/FP32).
   - Fix `JsonCursor::skip_value()` to use an explicit bracket stack (`[` vs `{`) so mismatched JSON like `[1, 2}` is rejected.
2. **`TorchZipReader` (`torch_zip_reader.cpp`):**
   - Fix ZIP64 wraparound: check `z64_off <= fsz && fsz - z64_off >= 56u`.
   - Guard `collect_tensors_from_dict` with max recursion depth (`64`) + visited-node pointer set, and clear memo/dict containers on teardown to break any `shared_ptr` cycles.
   - Validate tensor dimensions via `checked_numel()` *before* `check_contiguous()`.
   - Reject non-contiguous (`!is_contiguous`) or big-endian tensors explicitly with `ORBIQ_ERR_UNSUPPORTED` rather than handing out silently corrupted spans; reject duplicate tensor names cleanly; implement real CRC32 / full-file SHA-256 verification when `verify_integrity(true)` is requested.
3. **`BpeTokenizer` (`bpe_tokenizer.{h,cpp}`):**
   - Cap `max_id <= 4,000,000u` and reject negative / `> INT32_MAX` token IDs.
   - Replace O(L²) `vector::erase` BPE loop with an O(L log L) min-heap + doubly-linked list merge.
   - Use C++20 transparent hash/equal on `token_to_id_` so `token_to_id(std::string_view) const noexcept` performs zero heap allocation (eliminating `std::terminate` risk).
   - Fix `decode_utf8` to validate continuation bytes, overlong encodings, and UTF-16 surrogates (`U+D800..U+DFFF`) without consuming valid following ASCII; fix `is_unicode_letter` / `is_unicode_number` so non-ASCII Unicode digits (Arabic/Devanagari) are classified as numbers, not letters.
4. **`HttpServer`, CLI & Benchmark (`http_server.{h,cpp}`, `orbiq_cli.cpp`, `orbiq_bench.cpp`, `drama3_config.cpp`):**
   - Replace unbounded detached `std::thread` spawning with a **bounded fixed-size worker pool** (`max_workers = 16`, `max_queued_conns = 64` configurable in `HttpServerConfig`), immediately returning `503 Service Unavailable` when overloaded.
   - Fix FD-reuse race: call `unregister_client(ch)` **before** `close_socket(to_native(ch))`.
   - **Decouple slow TCP writes from `EngineImpl::exec_mu_`:** For streaming `pcm`/`pcm_f32` responses, `pcm_cb` pushes chunks into a bounded per-request PCM queue (capacity e.g. 64 chunks, ~3 seconds of audio) drained by a sender loop (or returns cancel if queue stays full past send timeout), ensuring a stalled client never holds `exec_mu_` beyond bounded backpressure.
   - Harden HTTP/1.1 parser: reject duplicate conflicting `Content-Length`, reject simultaneous `Transfer-Encoding` + `Content-Length`, enforce a total wall-clock read deadline (anti-Slowloris), strictly enforce `kMaxHeaderBytes`, compact `decode_chunked_body` buffer and consume trailers, send `HTTP/1.1 100 Continue` when `Expect: 100-continue` is present, replace `select()` with `WSAPoll`/`poll()`, validate Base64 padding strictly, clamp JSON integer fields before `uint32_t` cast (no `2^32 -> 0` wraparound), and report errors via thread-local `orbiq_last_error()`.
   - Fix Windows UTF-8 paths (`std::u8string_view`) in `drama3_config.cpp` & `drama3_runner.cpp`; fix `orbiq-bench` tiled buffer allocation (`M % 32 != 0` OOB write); unify `.omoe` path resolution across CLI/server/bench; reject conflicting `--model dir:Q1 --quant Q2`; fix `orbiq-bench --mode all --iters N`.

---

## 6. Verification Gates & Coverage Criteria

| Gate | Command / Trigger | Pass Criteria |
|---|---|---|
| **`G1-CPU-UNIT`** | `zig build test-cpu` + `pytest -m "not gpu"` (local Win + GitHub Actions Win/Linux) | 100% PASS, `0` skips, ASan+UBSan clean on Linux, `>= 75%` line coverage on Layer 1 + CPU Layer 3/5/6 via `llvm-cov`, AOT-PTX build clean on GPU-less CI. |
| **`G2-GPU-SYNTHETIC`** | `zig build test-gpu` (RTX 2060 6 GB, zero external 10 GB model) | 100% PASS, `0` skips, `86/86` kernels `loc == 0 B`, Stage 1+2 `ALU_F12` MoE CPU parity `<= 1e-5`, all sampler edge cases exact, Tier S/M borrow residency 100% intact, MTP graph count `== 1` across 20 `(temp, top_p, top_k)` combos, `DacEncoder` error/OOM `0 B` leak. |
| **`G3-E2E-REAL-MODEL`** | `ORBIQ_TEST_MODEL_DIR=... zig build test-e2e` + `pytest` (RTX 2060 6 GB) | 100% PASS, `peak_vram <= 4,900 MiB`, two-run bit-exact deterministic `temp=0, seed=42` RVQ-code parity + non-degenerate entropy, `RefPrefixCache` cold/warm + `wav_bytes` + invalidation verified, HTTP concurrent + slow-client + 5× cancel `0 B` engine VRAM leak (via `orbiq_engine_inspect()`), `rms > 0.005` & `peak <= 1.0` on all generated WAVs, `"torch" not in sys.modules`. |

---

## 7. Left to the Builder

Within the contracts above, the implementation plan/builder decides:
- Exact internal API shape of `tests/common/test_harness.h` and temporary directory cleanup helper.
- Exact polyphase Kaiser table size (e.g. 64 vs 128 phases, 16 vs 24 half-lobes) provided stopband attenuation `>= 80 dB` and passband ripple `< 0.05 dB`.
- Exact internal bounded queue & thread-pool synchronization primitives in `HttpServer` (standard C++20 `std::mutex`/`std::condition_variable`/`std::deque`).
- Exact ordering of commits/PR tasks inside the implementation plan (strictly respecting TDD: failing regression test -> minimal fix -> green verification).
