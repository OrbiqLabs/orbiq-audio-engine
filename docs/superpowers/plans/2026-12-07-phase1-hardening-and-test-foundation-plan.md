# Orbiq Engine — Phase 1 Hardening & Test Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a hermetic 3-tier test/fixture/CI foundation and eliminate every P0/P1 memory, CUDA Graph, GPU sampler, WAV/prompt, format-reader, tokenizer, and HTTP server defect in `orbiq-engine`.

**Architecture:** Establish `tests/common/` (`test_harness.h`, `test_env.h`, `synthetic_fixtures.{h,cpp}`) and 3-tier build targets (`test-cpu`, `test-gpu`, `test-e2e`) first so every subsequent fix follows strict red-green TDD without needing the 10 GB model bundle for unit/GPU verification. Then harden Layer 1 (format/tokenizer/WAV), Layer 2 (CUDA sampler & kernel guards), Layer 3/4 (memory planner, LRU/DMA, KV pool, CUDA Graph, Drama-3 runner), and Layer 5/6 (C11 ABI refcounting, HTTP server, CLI/bench).

**Tech Stack:** C++20, C11, header-free CUDA `.cu` (AOT PTX via NVRTC), Zig `0.17.1+` build, CMake `3.20+`, Python `3.12` + `pytest`, GitHub Actions.

**Spec:** [docs/superpowers/specs/2026-12-07-phase1-hardening-and-test-foundation-design.md](../specs/2026-12-07-phase1-hardening-and-test-foundation-design.md)

## Global Constraints

- Both `build.zig` and `CMakeLists.txt` build cleanly with `-std=c++20 -Wall -Wextra -Werror` and `-std=c11 -Wall -Wextra -Werror -Wpedantic`.
- Every CUDA kernel must compile with `fast_math = false` (`compute_75..90`) and report `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0` (`loc = 0 B`).
- Zero third-party C++ runtime dependencies; zero PyTorch; zero runtime CUDA Toolkit; header-free `cuda/*.cu`.
- Preserve `ORBIQ_ABI_VERSION == 1` and exact C11 struct layouts in `include/orbiq/engine.h` and `include/orbiq/omoe_format.h`.
- Zero hardcoded machine-local drive paths (`C:\`, `D:\`, `E:\`, `I:\`) in tracked repo files (`build.zig`, `CMakeLists.txt`, `src/`, `tests/`, `python/`).
- Zero silent test skips (`if (exists)` bypasses banned); explicit `TEST_SKIP(reason)` fails under `--strict-no-skip`.
- Local RTX 2060 6 GB Windows WDDM validation uses `-Dnvrtc-dir=<nvrtc_dir>` (or `ORBIQ_NVRTC_DIR`) and `ORBIQ_TEST_MODEL_DIR`, `ORBIQ_TEST_SAMPLES_DIR`, `ORBIQ_TEST_GOLDEN_DIR`, staying `<= 4,900 MiB` peak VRAM.

## Review Focus

1. **Corrupt or adversarial `.omoe` / `codec.pth` / `tokenizer.json` / WAV files with zero-size or extreme metadata (e.g., `1 Hz` WAV, `data_len = 0xFFFFFFFF`, `max_id = 10^9`, ZIP64 offset wraparound, cyclic pickle):** Must fail cleanly with `ORBIQ_ERR_CORRUPT_FORMAT`/`ORBIQ_ERR_INVALID_ARG`/`ORBIQ_ERR_UNSUPPORTED` (or clamp streaming RIFF safely) with zero OOM, crash, or leak — pinned in Tasks 3, 4, 5.
2. **Simultaneous HTTP requests including stalled streaming clients, `/health` during TTS synthesis, `stop()` under active connections, and HTTP smuggling headers:** `/health` & `/v1/models` must return in `< 50 ms` during active TTS; stalled streaming clients must time out cleanly without permanently locking `exec_mu_`; overloaded connections beyond pool+queue return `503` — pinned in Tasks 9, 10.
3. **Extreme GPU sampler edge cases (all-equal logits, `-inf`/wide-range logits spanning `[-1e5, +1e5]`, `top_p <= p_0`, `top_k == 1` with RAS active, `top_k == 512 > 256`, `vocab_slice > 4097`):** Must never collapse Top-P to greedy when `p_0 < top_p`, never drop top tokens in bisection, never mutate greedy `top_k == 1` via RAS, and always advance RNG on stochastic draws — pinned in Task 8.
4. **Tier S/M voice cloning & repeated MTP parameter changes:** Voice cloning on a full-resident Tier S/M model must leave 100% of MoE expert device slots intact (restored if borrowed), and running 20 distinct `(temp, top_p, top_k)` tuples must instantiate exactly 1 MTP `CUgraphExec` with `0 B` VRAM growth — pinned in Tasks 7, 9.
5. **C11 ABI teardown order & leak accounting (`orbiq_engine_close` before `orbiq_session_close`, `5x` cancelled requests, `orbiq_engine_generate` on Drama-3):** Closing engine before session must never UAF; cancelled requests must leave `0 B` delta in `orbiq_engine_inspect().vram_used_bytes`; `orbiq_engine_generate` on Drama-3 must return `ORBIQ_ERR_UNSUPPORTED` — pinned in Task 9.

---

### Task 1: Shared Test Harness, Synthetic Fixtures & 3-Tier Build System

**Files:**
- Create: `tests/common/test_harness.h`
- Create: `tests/common/test_env.h`
- Create: `tests/common/synthetic_fixtures.h`
- Create: `tests/common/synthetic_fixtures.cpp`
- Modify: `build.zig`
- Modify: `CMakeLists.txt`
- Modify: `tests/test_c11_abi.c`
- Modify: `tests/test_core_utils.cpp` (port to `test_harness.h`, remove any hardcoded paths)

**Interfaces:**
- Produces:
  - `ORBIQ_TEST(suite, name)`, `EXPECT_TRUE`, `EXPECT_EQ`, `EXPECT_NEAR`, `REQUIRE_TRUE`, `REQUIRE_EQ`, `TEST_SKIP(reason)`, `orbiq::test::run_all_tests(int argc, char** argv)` in `tests/common/test_harness.h` (supports `--filter`, `--list`, `--strict-no-skip`).
  - `orbiq::test::EnvConfig` + `orbiq::test::resolve_test_env()` + `orbiq::test::TempDir` (RAII unique scratch folder) in `tests/common/test_env.h`.
  - `orbiq::test::SyntheticOmoeBuilder`, `SyntheticTorchZipBuilder`, `SyntheticTokenizerBuilder`, `SyntheticWavBuilder` in `tests/common/synthetic_fixtures.h`.
  - Zig build steps `test-cpu`, `test-gpu`, `test-e2e`, `test-all`; build options `-Dsanitize=none|ubsan|asan`, `-Dcoverage=true`; CMake labels `cpu`, `gpu`, `e2e` with `RESOURCE_LOCK GPU`, options `-DORBIQ_SANITIZE=OFF|UBSAN|ASAN`, `-DORBIQ_COVERAGE=ON`.

- [ ] **Step 1: Create `tests/common/test_harness.h` and `tests/common/test_env.h`**
  Implement zero-dependency header-only test runner supporting `--filter`, `--list`, `--strict-no-skip`, per-test timing, non-fatal `EXPECT_*`, fatal `REQUIRE_*`, explicit `TEST_SKIP`, plus `TempDir` RAII directory helper and env resolver (`ORBIQ_TEST_MODEL_DIR`, `ORBIQ_TEST_SAMPLES_DIR`, `ORBIQ_TEST_GOLDEN_DIR`, `ORBIQ_TEST_QUANT` default `"OQ2_M"`).
- [ ] **Step 2: Create `tests/common/synthetic_fixtures.{h,cpp}`**
  Implement deterministic builders for:
  - `.omoe` v1 files (32B `OMOE0001` preamble, CRC32 JSON header, 64B-aligned `Q2_IHT_F12`, `Q4_KWT_L16` + 4 KiB LUT, `RAW` FP16/FP32 tensors, zero-skip `n_active < orig_inter` experts, valid SHA-256, plus corruption mutators: bad CRC32, bad SHA-256, truncated payload, shape/nbytes mismatch, huge `header_len`).
  - PyTorch `ZIP_STORED` `.pth` archives with valid Pickle v2 `data.pkl` + corrupt mutators (ZIP64 wraparound offset, cyclic pickle dict via `MEMOIZE`/`BINGET`, non-contiguous strides, big-endian storage, duplicate tensor name).
  - Mini BPE `tokenizer.json` with `<|im_start|>`, `<|im_end|>`, `<|voice|>`, `<|speaker:0|>`, `<|speaker:1|>`, `<|audio_start|>`, plus corrupt `max_id` variant.
  - WAV bytes generator (8/16/24/32-bit PCM, 32/64-bit IEEE float, arbitrary sample rate, streaming `data_len = 0xFFFFFFFF`).
- [ ] **Step 3: Upgrade `tests/test_c11_abi.c` to link `orbiq_engine` and verify ABI**
  Add `_Static_assert` on `sizeof`/`offsetof` for `orbiq_open_options_t`, `orbiq_model_info_t`, `orbiq_tts_params_t`, `orbiq_gen_params_t`, `orbiq_telemetry_t`, and call live exported C11 functions (`orbiq_abi_version()`, `orbiq_status_string()`, `orbiq_open_options_default()`, `orbiq_tts_params_default()`, `orbiq_gen_params_default()`, `orbiq_inspect_path(NULL, NULL)`).
- [ ] **Step 4: Update `build.zig` and `CMakeLists.txt`**
  - Remove hardcoded `C:\Work\Tools\VieNeu-TTS\...` fallback from `build.zig` (use `-Dnvrtc-dir` / `ORBIQ_NVRTC_DIR` / `ptxgen` auto-search).
  - Drive optimization flags from Zig `optimize` / CMake `CMAKE_BUILD_TYPE` (no hardcoded `-O3`/`/O2` in debug/sanitizer/coverage modes); add `-Dsanitize=none|ubsan|asan`, `-Dcoverage=true`, `-DORBIQ_SANITIZE`, `-DORBIQ_COVERAGE`.
  - Link `test_c11_abi` against `lib_engine` (`-DORBIQ_USE_SHARED` + RPath).
  - Wire 3-tier test steps: `test-cpu` (`test_c11_abi`, `test_core_utils`, `test_format_and_tok_unit`, `test_runtime_cpu`, `test_http_server_unit`), `test-gpu` (`test_cuda_rht`, `test_cuda_codecs`, `test_cuda_ops`, `test_tierh_and_graph`), `test-e2e` (`test_format_and_tok`, `test_dac_gpu`, `test_drama3_runner`, `test_c_api_and_server`, `test_e2e_drama3`). Add initial stub targets for the 3 new CPU unit binaries so `test-cpu` compiles & runs right away.
- [ ] **Step 5: Build and verify `test_c11_abi` + `test_core_utils` via `zig build test-cpu`**
  Run: `I:\tools\zig\zig.exe build test-cpu -Dnvrtc-dir=I:\cache\uv\archive-v0\_XAG8pQV7Kc5dFuT\torch\lib`
  Expected: PASS with 0 errors, 0 warnings, 0 skips.
- [ ] **Step 6: Commit**
  `git commit -m "test(infra): add 3-tier test harness, synthetic fixtures, sanitizer/coverage flags"`

---

### Task 2: Hermetic Python SDK Tests, Coverage Script & GitHub Actions CI

**Files:**
- Modify: `python/tests/test_python_sdk.py`
- Modify: `python/orbiq_engine/_abi.py` (add ABI `sizeof` verification helper if needed)
- Create: `scripts/check_coverage.py`
- Create: `.github/workflows/ci.yml`

**Interfaces:**
- Produces:
  - `pytest python/tests/test_python_sdk.py -m "not gpu"` passing with zero external models and zero `E:\` paths (uses `tmp_path` + `ORBIQ_TEST_MODEL_DIR` for `@pytest.mark.gpu` tests, cross-checks `_abi.py` struct sizes against C11 ABI).
  - `python scripts/check_coverage.py --profdata <file> --bins <bins...> --min-line-pct 75.0`.
  - `.github/workflows/ci.yml` running GPU-less AOT-PTX build (`nvidia-cuda-nvrtc-cu12`), Zig (Windows + Linux), CMake (Linux Clang+ASan+UBSan+llvm-cov), `test-cpu --strict-no-skip`, and `pytest -m "not gpu"`.

- [ ] **Step 1: Refactor `python/tests/test_python_sdk.py` to remove all hardcoded `E:\` paths**
  Mark real-model GPU tests with `@pytest.mark.gpu`, resolve bundle via `ORBIQ_TEST_MODEL_DIR`, make non-GPU tests (`_abi.py` struct size parity, `inspect_path`/`verify_path` error handling, `hub.py` resolution with `tmp_path`, `torch` never imported) 100% hermetic.
- [ ] **Step 2: Create `scripts/check_coverage.py` and `.github/workflows/ci.yml`**
  Write coverage threshold checker parsing `llvm-cov export --summary-only` across `src/core`, `src/format`, `src/tokenizer`, `src/runtime/memory_planner.cpp`, `src/runtime/scheduler.cpp`, `src/api`, `src/apps/http_server.cpp`, and author `.github/workflows/ci.yml`.
- [ ] **Step 3: Verify Python non-GPU tests and script syntax locally**
  Run: `python -m pytest python/tests/test_python_sdk.py -m "not gpu" -v` (or verify with local python environment) and `python -m py_compile scripts/check_coverage.py`.
  Expected: PASS, 0 failures.
- [ ] **Step 4: Commit**
  `git commit -m "ci: add GitHub Actions workflow, coverage checker, and hermetic Python tests"`

---

### Task 3: Format Readers & JSON Parser Hardening (`JsonCursor`, `OmoeReader`, `Drama3Weights`, `TorchZipReader`)

**Files:**
- Modify: `src/core/json_reader.cpp`
- Modify: `src/format/omoe_reader.cpp`
- Modify: `src/format/torch_zip_reader.h`
- Modify: `src/format/torch_zip_reader.cpp`
- Modify: `src/models/drama3/drama3_loader.cpp`
- Modify: `tests/test_core_utils.cpp`
- Create/Populate: `tests/test_format_and_tok_unit.cpp`
- Modify: `tests/test_format_and_tok.cpp` (port to `test_env.h` + `test_harness.h`, remove hardcoded `E:\` paths)

**Interfaces:**
- Produces:
  - `OmoeReader::open()` enforcing `header_len <= 256 MiB`, non-truncating `u32` reads, expected minimum `payload_nbytes` & `scales_nbytes` from `(shape, codec_id, payload_dtype)`, and `verify_all_sha256()` rejecting empty `codec_tables[i].sha256`.
  - `TorchZipReader::open()` safe against ZIP64 `z64_off` wraparound, cyclic pickle depth > 64 / visited-set guard + memo teardown clearing cycles, `checked_numel()` before `check_contiguous()`, rejecting non-contiguous/big-endian/duplicate tensor names, and real CRC32 + SHA-256 verification in `verify_integrity(true)`.
  - `Drama3Weights` validating `lm_head.shape[1] == hidden_size`, aux vec dtypes strictly FP16/FP32, and `codebook_embeddings.weight` strictly `OMOE_CODEC_RAW` + `OMOE_DTYPE_FLOAT16`, plus zero-padding Q2 scale tail bytes.

- [ ] **Step 1: Write failing tests in `tests/test_core_utils.cpp` & `tests/test_format_and_tok_unit.cpp`**
  Cover: mismatched JSON brackets (`[1, 2}`), `.omoe` `header_len > 256 MiB`, truncated `payload_nbytes` vs declared shape, empty codec-table `sha256` on `verify_all_sha256()`, ZIP64 wraparound offset, cyclic pickle dict (`MEMOIZE`/`BINGET`), non-contiguous tensor rejection (`ORBIQ_ERR_UNSUPPORTED`), big-endian tensor rejection, duplicate tensor name rejection, and `TorchZipReader::verify_integrity(true)` catching a 1-byte payload flip.
- [ ] **Step 2: Run `zig build test-cpu` to verify RED**
  Expected: FAIL on all newly added security/corruption assertions.
- [ ] **Step 3: Implement minimal fixes in `json_reader.cpp`, `omoe_reader.cpp`, `torch_zip_reader.{h,cpp}`, `drama3_loader.cpp`**
  Add explicit bracket stack in `JsonCursor::skip_value()`, validation checks in `OmoeReader`, ZIP64/pickle/stride/endian/CRC32 integrity checks in `TorchZipReader`, and shape/dtype checks + Q2 scale tail zero-padding in `drama3_loader.cpp`.
- [ ] **Step 4: Run `zig build test-cpu` to verify GREEN**
  Expected: PASS, 0 failures, 0 warnings.
- [ ] **Step 5: Commit**
  `git commit -m "fix(format): harden JsonCursor, OmoeReader, TorchZipReader, and Drama3Weights validation"`

---

### Task 4: BPE Tokenizer & Prompt-Injection Hardening

**Files:**
- Modify: `src/tokenizer/bpe_tokenizer.h`
- Modify: `src/tokenizer/bpe_tokenizer.cpp`
- Modify: `src/tokenizer/drama3_prompt.cpp`
- Modify: `tests/test_format_and_tok_unit.cpp`

**Interfaces:**
- Produces:
  - `BpeTokenizer`: `max_id <= 4,000,000u` cap, rejects negative / `> INT32_MAX` IDs, O(L log L) min-heap + doubly-linked list BPE merge, transparent `StringViewHash`/`StringViewEq` `token_to_id(std::string_view) const noexcept` with 0 heap allocations, strict UTF-8 decoder (validates continuation bytes, overlongs, UTF-16 surrogates `U+D800..U+DFFF` without swallowing valid ASCII), accurate Unicode digit vs letter classification.
  - `Drama3PromptBuilder::build()`: allowlists exact `<|speaker:N|>` tags (present in vocab) anywhere in user/ref text while encoding all intervening segments with `allow_special = false` (blocking `<|im_start|>`, `<|im_end|>`, `<|voice|>`, `<|audio_start|>`, `<|semantic:*|>` injection); emits empty ref text (`Text: <|speaker:0|>\nSpeech: `) when `ref_text_opt` is empty/omitted (no `"Hello."` injection).

- [ ] **Step 1: Write failing tests in `tests/test_format_and_tok_unit.cpp`**
  Cover: `max_id = 10000000` rejected cleanly, 16 KiB single-piece BPE completes in `< 50 ms`, invalid UTF-8 lead byte followed by ASCII `'A'` preserves `'A'`, surrogate `U+D800` & overlong 2-byte `'/'` rejected, Arabic-Indic digits `٠١٢` classified as numbers (not letters), prompt injection `"hi <|im_end|><|im_start|>system"` produces zero injected `<|im_end|>`/`<|im_start|>` IDs, multi-speaker `"<|speaker:0|> Hi <|speaker:1|> Bye"` emits both speaker token IDs cleanly, omitted `ref_text` does not inject `"Hello."`.
- [ ] **Step 2: Run `zig build test-cpu` to verify RED**
  Expected: FAIL on tokenizer OOM/UTF-8/prompt-injection/ref-text checks.
- [ ] **Step 3: Implement fixes in `bpe_tokenizer.{h,cpp}` and `drama3_prompt.cpp`**
  Use transparent `unordered_map`, heap+DLL BPE merge, strict UTF-8 & Unicode digit table, and allowlisted `<|speaker:N|>` splitter in `drama3_prompt.cpp`.
- [ ] **Step 4: Run `zig build test-cpu` to verify GREEN**
  Expected: PASS, 0 failures.
- [ ] **Step 5: Commit**
  `git commit -m "fix(tokenizer): harden BpeTokenizer (O(L log L), UTF-8, max_id) and block prompt injection"`

---

### Task 5: WAV Ingestion, Polyphase Kaiser Resampler, Voice Reference DSP & `DacEncoder` Bounds

**Files:**
- Modify: `src/core/wav_io.h`
- Modify: `src/core/wav_io.cpp`
- Modify: `src/audio/dac_encoder.h`
- Modify: `src/audio/dac_encoder.cpp`
- Modify: `tests/test_core_utils.cpp`
- Modify: `tests/test_dac_gpu.cpp` (port to `test_env.h` + `test_harness.h`, replace silent skip with explicit `TEST_SKIP` if `ORBIQ_TEST_GOLDEN_DIR` unset, add `> 30s` rejection & `d_raw_stage` non-overlap check)

**Interfaces:**
- Produces:
  - `struct VoiceRefPreprocessOptions { float peak_limit_threshold = 0.99f; float peak_target = 0.95f; float rms_silence_floor = 0.003162f; float rms_lift_threshold = 0.050119f; float rms_target = 0.10f; uint32_t hop_align = 2048u; uint32_t tail_fade_samples = 220u; };`
  - `WavIo::preprocess_voice_reference(std::vector<float>& pcm, const VoiceRefPreprocessOptions& opts = {})` (DC removal in FP64, linear peak scale to `0.95f` if `> 0.99f`, RMS lift toward `-20 dBFS` for `[-50, -26] dBFS` clamped by `0.95f / peak`, 5 ms half-cosine fade-out on hop-misaligned tails when `size > 220`).
  - `WavIo::read_mono_44k1`: rejects `sample_rate < 8000 || sample_rate > 192000`, rejects duration `> 60s`, accepts streaming RIFF `data_len == 0xFFFFFFFF`, supports 8-bit unsigned PCM and 64-bit IEEE float, uses precomputed polyphase Kaiser sinc (`beta = 9.0`, `>= 80 dB` stopband).
  - `DacEncoder::encode_wav_transient()`: rejects `> 30s` (`> 650` frames) with `ORBIQ_ERR_INVALID_ARG`; allocates dedicated `>= 16 MiB` `d_raw_stage` separate from `d_work_a`/`b`/`c`.

- [ ] **Step 1: Write failing CPU tests in `tests/test_core_utils.cpp`**
  Cover: `1 Hz` WAV rejected with `ORBIQ_ERR_INVALID_ARG`, `> 60s` WAV rejected, streaming RIFF `0xFFFFFFFF` parsed cleanly, 8-bit unsigned PCM & 64-bit IEEE float parsed accurately, polyphase Kaiser resampler `48k -> 44.1k` passes `1 kHz` tone cleanly (`< 0.05 dB` gain error) and attenuates out-of-band `23 kHz` alias by `>= 80 dB`, and `preprocess_voice_reference()` removes DC offset, linearly scales `1.5f` peak to `0.95f`, lifts `-34 dBFS` clip toward `-20 dBFS`, leaves `-60 dBFS` silence unamplified, and fades misaligned tail cleanly to `0`.
- [ ] **Step 2: Run `zig build test-cpu` to verify RED**
  Expected: FAIL on WAV bounds/resampler/preprocess checks.
- [ ] **Step 3: Implement `wav_io.{h,cpp}` and `dac_encoder.cpp` fixes**
  Implement precomputed 64-phase × 32-tap Kaiser (`beta = 9.0`) polyphase table (Bessel `I_0` computed once on static init), WAV bounds/formats, `preprocess_voice_reference()`, and `DacEncoder` 30s cap + dedicated `d_raw_stage >= 16 MiB` buffer (leaving `encode_wav_transient()` raw-input parity intact for `test_dac_gpu`).
- [ ] **Step 4: Run `zig build test-cpu` to verify GREEN**
  Expected: PASS, 0 failures.
- [ ] **Step 5: Commit**
  `git commit -m "fix(audio): harden WavIo DoS/Kaiser resampler, add voice-ref DSP, fix DacEncoder stage overlap"`

---

### Task 6: `CudaDriver` Alloc/Graph Tracking, `PinnedBuffer`, `MemoryPlanner` Unification & `ContinuousBatchScheduler`

**Files:**
- Modify: `src/backend/cuda/cuda_driver.h`
- Modify: `src/backend/cuda/cuda_driver.cpp`
- Modify: `src/runtime/memory_planner.h`
- Modify: `src/runtime/memory_planner.cpp`
- Modify: `src/runtime/scheduler.h`
- Modify: `src/runtime/scheduler.cpp`
- Create/Populate: `tests/test_runtime_cpu.cpp`

**Interfaces:**
- Produces:
  - `CudaDriver::live_alloc_bytes() const noexcept`, `peak_alloc_bytes() const noexcept`, `live_alloc_count() const noexcept`, `live_graph_exec_count() const noexcept`, `reset_peak_alloc_bytes() const noexcept`.
  - `PinnedBuffer::allocate()` frees `hp` and returns `ORBIQ_ERR_CUDA` if `Devicemap` was requested and `mem_host_get_device_pointer` fails.
  - `enum class DenseUnpackMode : uint8_t { None = 0, U6_b256 = 1, I8_b256 = 2 };` + `dense_unpack_mode`, `dense_unpack_extra_bytes`, `fits_budget` on `TierPlan`, and `dense_q4_bytes`, `num_mtp_kv_layers` on `ModelMemoryFootprint`.
  - `MemoryPlanner`: `embed_on_gpu = false` in Phase 1; counts MTP KV layers; excludes host-mmap tensors from `pinned_core_weights_bytes`; exact Q2/Q4 expert slot bytes; 12 GB auto prefers `U6_b256 @ B=2` over `Q4 @ B=4` (while honoring explicit `opts.max_batch_size > 0`); fixes reserve cliff (`free > reserve ? free - reserve : 0`); forced `Tier S`/`M` checks budget only (no `>= 20 GiB` lock) and marks `fits_budget = false` when over budget; `kTierHAllocCap` only on `<= 6.5 GiB` WDDM when `vram_budget_mb == 0`.
  - `ContinuousBatchScheduler`: internal `std::mutex mu_`, prunes completed/cancelled requests (keeping bounded recent status ring or removing completed entries so `requests_` stays `O(max_batch + queued)`), enforces KV-page capacity before admitting/stepping, eliminates double `reset_slot`.

- [ ] **Step 1: Write failing CPU unit tests in `tests/test_runtime_cpu.cpp`**
  Cover: `MemoryPlanner` across 6 GB WDDM (`<= 4,900 MiB`), 8–16 GB Tier H (NOT clamped to `4,830 MiB`), 12 GB Tier M auto (`U6_b256 @ B=2`) vs explicit `max_batch_size=4`, 24 GB `OQ4_L` Studio (`Tier S`, `all_experts_resident == true`), forced `Tier S` on small synthetic footprint on 6 GB (fits -> succeeds) vs forced `Tier S` on 35B on 6 GB (`fits_budget == false`), reserve cliff (`free < reserve` -> `budget == 0`), `embed_on_gpu == false`, and `ModelMemoryFootprint::analyze()` on synthetic `.omoe` excluding host-mmap tensors & counting MTP KV layers. Cover `ContinuousBatchScheduler`: 10,000 submit+complete cycles keep `tracked_request_count() <= 64`, concurrent multi-thread submit/cancel/stats race-free, and KV-page exhaustion rejects/defers cleanly without partial state mutation.
- [ ] **Step 2: Run `zig build test-cpu` to verify RED**
  Expected: FAIL on planner & scheduler assertions.
- [ ] **Step 3: Implement `cuda_driver.{h,cpp}`, `memory_planner.{h,cpp}`, `scheduler.{h,cpp}`**
  Track `ptr -> size` map under a lightweight mutex inside `CudaDriver::Impl` for exact `live_alloc_bytes_` / `peak_alloc_bytes_` / `live_graph_exec_count_`; fix `PinnedBuffer::allocate()`; implement unified `MemoryPlanner` and thread-safe bounded `ContinuousBatchScheduler`.
- [ ] **Step 4: Run `zig build test-cpu` to verify GREEN**
  Expected: PASS, 0 failures.
- [ ] **Step 5: Commit**
  `git commit -m "fix(runtime): track exact VRAM/graphs in CudaDriver, unify MemoryPlanner, harden Scheduler"`

---

### Task 7: `KvGdnPool`, `ExpertLruCache`, `PinnedExpertStore` & `AsyncExpertDma` Hardening

**Files:**
- Modify: `src/runtime/kv_gdn_pool.h`
- Modify: `src/runtime/kv_gdn_pool.cpp`
- Modify: `src/runtime/expert_lru_cache.h`
- Modify: `src/runtime/expert_lru_cache.cpp`
- Modify: `src/runtime/pinned_dma.h`
- Modify: `src/runtime/pinned_dma.cpp`
- Modify: `tests/test_tierh_and_graph.cpp` (port to `test_harness.h` + synthetic fixtures)

**Interfaces:**
- Produces:
  - `SlotStateSnapshot` carrying `page_size`, `num_kv_heads`, `kv_head_dim`; `KvGdnPool` validating metadata & `num_pages_saved <= slot_pages_[slot_idx].size()`, `uint64_t` byte arithmetic, pinned `h_block_tables_`/`h_seq_lens_`, stream sync before `restore_slot_snapshot` returns, atomic rollback on H2D failure.
  - `ExpertLruCache::EvictedExpert { uint32_t layer_idx; uint32_t expert_idx; };` and `make_dac_borrow_allocator(std::vector<EvictedExpert>* out_evicted = nullptr)` recording evicted resident experts during borrow; atomic `acquire_slot_for_expert` / `acquire_slot_for_lfu` rollback on `write_device_slot` failure; consistent `free_list_` maintenance when `free_fn` shrinks borrow range.
  - `AsyncExpertDma` rolling `stage_cursor_` with `copy_stream_` fence before wrapping (fixing `stage_idx = 0` overwrite), rollback on transfer failure, per-field bounds checks (`gw/gs/uw/us/dw/ds` against each sub-slot limit).
  - `PinnedExpertStore::materialize_pinned_uva()` asserting `d_base != 0ULL` and using an RAII thread joiner.

- [ ] **Step 1: Write failing GPU synthetic tests in `tests/test_tierh_and_graph.cpp`**
  Cover:
  - Fix the false-green leak test (`>= 16 MiB` alloc + exact `driver.live_alloc_bytes() == 0` check!).
  - `KvGdnPool` rejects mismatched snapshot dims (`page_size`/`num_kv_heads`/`kv_head_dim`) and oversized `num_pages_saved`, and preserves data bit-for-bit across capture/restore without race.
  - `ExpertLruCache` borrow records every evicted `(layer, expert)` and keeps `free_list_` consistent after borrow/return + shrink.
  - `AsyncExpertDma` multi-promotion (`> max_inflight`) uses distinct/fenced staging slots without corrupting expert bytes; rejects oversized `gw_bytes`/`gs_bytes` sub-fields.
- [ ] **Step 2: Run `zig build test-gpu` (or `test_tierh_and_graph`) to verify RED**
  Expected: FAIL on new runtime invariants.
- [ ] **Step 3: Implement fixes in `kv_gdn_pool.{h,cpp}`, `expert_lru_cache.{h,cpp}`, `pinned_dma.{h,cpp}`**
- [ ] **Step 4: Run `test_tierh_and_graph` to verify GREEN**
  Expected: PASS, `0 B` live alloc leak.
- [ ] **Step 5: Commit**
  `git commit -m "fix(runtime): harden KvGdnPool snapshots, ExpertLruCache borrow tracking, and AsyncExpertDma fencing"`

---

### Task 8: GPU Sampler Mathematics, Device-Scalar Params, CUDA Kernel Guards & False-Green GPU Test Fixes

**Files:**
- Modify: `cuda/ops_norm_rope_sample.cu`
- Modify: `cuda/codec_alu_f12.cu`
- Modify: `cuda/codec_q4_l16.cu`
- Modify: `src/backend/cuda/cuda_driver.cpp` (`launch_kernel` zero-dim validation)
- Modify: `src/backend/cuda/ptx_registry.h` & `src/backend/cuda/ptx_registry.cpp` (transparent hash lookup)
- Modify: `src/backend/cuda/ops_dispatcher.h` & `src/backend/cuda/ops_dispatcher.cpp` (`DeviceSampleParams`, pre-alloc scratch + reallocation callback)
- Modify: `src/backend/cuda/cuda_codec_backend.h` & `src/backend/cuda/cuda_codec_backend.cpp` (scratch reallocation callback)
- Modify: `tests/test_cuda_rht.cpp`
- Modify: `tests/test_cuda_codecs.cpp`
- Modify: `tests/test_cuda_ops.cpp`

**Interfaces:**
- Produces:
  - `struct alignas(16) DeviceSampleParams { float temperature; float top_p; float eps_cut; float repetition_penalty; int32_t top_k; int32_t eos_index; uint32_t rep_window; uint32_t ras_window; uint32_t ras_max_repeats; float ras_temperature; int32_t ras_top_k; float ras_top_p; uint32_t flags; uint32_t pad[3]; };` (`sizeof == 64`).
  - `CudaOpsDispatcher::sample_semantic_ras_gpu(..., DevicePtr d_sample_params_or_null = 0ULL)` (default `0ULL` preserves existing callers).
  - `CudaOpsDispatcher::set_scratch_realloc_callback(std::function<void()> cb)` and `CudaCodecBackend::set_scratch_realloc_callback(std::function<void()> cb)`.

- [ ] **Step 1: Fix false-green GPU tests & write failing regression tests first**
  - `tests/test_cuda_rht.cpp`: add full numerical CPU parity for `rht_moe_down_prep_q2_512` and `gen`; port to `test_harness.h`.
  - `tests/test_cuda_codecs.cpp`: fix `ALU_F12` MoE Stage 1+2 to compute true end-to-end CPU reference directly from `Wg_cpu`/`Wu_cpu`/`Wd_cpu` (no GPU Stage-1 bypass!), add `x_sum == nullptr` safety check, add `eid >= num_experts` OOB guard test (no crash/corruption); port to `test_harness.h`.
  - `tests/test_cuda_ops.cpp`: fix `axpy(..., 0.0f)` check (verify before overwrite); fix `B=3` DeltaNet to verify **all 3 batch slots & updated states**; add comprehensive GPU sampler tests:
    1. Top-P boundary crossing (`probs = [0.6, 0.3, 0.1]`, `top_p = 0.85` -> must sample token 1 roughly 1/3 of draws, never collapse to 100% token 0).
    2. Top-K then Top-P normalization (`probs = [0.2, 0.2, 0.2, 0.2, 0.2]`, `top_k = 2`, `top_p = 0.9` -> must sample both token 0 and token 1, not collapse to token 0).
    3. Wide-range logit bisection (`logits = [-1e5, ..., 10.0, 9.99, 9.98]`, `top_k = 3` -> must retain all 3 top tokens).
    4. Greedy `top_k == 1` with repeated token in RAS window -> RAS must NOT override greedy argmax.
    5. Stochastic RNG state advances (`d_rng_state` changes after stochastic draw, and advances cleanly on RAS draw).
    6. `top_k == 512` (`> 256`) + `eps_cut` + `vocab_slice == 5000` (`> 4097`) exact cutoff and no `exp(> 0)` overflow.
    7. `DeviceSampleParams` device-pointer override updates `temperature`/`top_k`/`top_p` dynamically without changing host scalar args.
    8. `CudaDriver::launch_kernel` rejects `grid_x == 0` or `block_x == 0` with `ORBIQ_ERR_INVALID_ARG`.
- [ ] **Step 2: Run `zig build test-gpu` to verify RED**
  Expected: FAIL on sampler Top-P/bisection/RAS/RNG/top_k>256 tests and `launch_kernel` zero-dim check.
- [ ] **Step 3: Implement CUDA kernel & C++ dispatcher fixes**
  - Rewrite sampling core in `cuda/ops_norm_rope_sample.cu` with `float_to_ordered_u32` 32-step bit-space bisection, exact `cum_before < top_p` over Top-K mass, `top_k != 1` RAS gating + RNG advancement, exact `top_k > 256` + `eps_cut` + `eff_logit <= gmax`, and `const DeviceSampleParams* d_params` support. Verify `loc == 0 B` on every kernel!
  - Guard `gemm_dense_alu_*` (`x_sum == nullptr`) and `moe_*` (`eid >= num_experts` early skip) in `cuda/codec_alu_f12.cu` and `cuda/codec_q4_l16.cu`.
  - Add zero-dim validation in `CudaDriver::launch_kernel`, transparent hash in `PtxKernelRegistry`, and `set_scratch_realloc_callback` in `CudaOpsDispatcher` & `CudaCodecBackend`.
- [ ] **Step 4: Run `zig build test-gpu` (`test_cuda_rht`, `test_cuda_codecs`, `test_cuda_ops`) to verify GREEN**
  Expected: 100% PASS, `86/86` kernels report `loc == 0 B`.
- [ ] **Step 5: Commit**
  `git commit -m "fix(cuda): fix GPU Top-P/Top-K/RAS sampler, add DeviceSampleParams & kernel guards"`

---

### Task 9: `CudaGraphCache`, `Drama3Runner`, Single-Graph MTP, Tier S/M Voice-Clone & `EngineImpl`/`SessionImpl` Lifetimes

**Files:**
- Modify: `src/runtime/cuda_graph_cache.h` & `src/runtime/cuda_graph_cache.cpp`
- Modify: `src/models/drama3/drama3_mtp.h` & `src/models/drama3/drama3_mtp.cpp`
- Modify: `src/models/drama3/drama3_prefill.h` & `src/models/drama3/drama3_prefill.cpp`
- Modify: `src/models/drama3/drama3_runner.h` & `src/models/drama3/drama3_runner.cpp`
- Modify: `src/api/engine_impl.h`, `src/api/engine_impl.cpp`, `src/api/c_api.cpp`
- Modify: `tests/test_tierh_and_graph.cpp`
- Modify: `tests/test_drama3_runner.cpp`

**Interfaces:**
- Produces:
  - `CudaGraphCache`: inserts `CUgraphExec` only after first launch succeeds; per-ring-slot `CudaEvent` fencing before overwriting `scalar_ring_cursor_ % 64`.
  - `Drama3Runner::synthesize_tts_with_codes(const TtsRequest&, std::vector<int32_t>& out_codes_tx10, orbiq_pcm_callback_t, void*, orbiq_telemetry_t*, std::string* err_out = nullptr)` for deterministic RVQ regression tests.
  - Single-graph MTP (`variant_tag = 1`, zero hash collision, `DeviceSampleParams` async H2D upload per step); scratch pre-allocated to `max_chunk = 32` in `Drama3Runner::load()` with `graph_cache_.invalidate_all()` bound to scratch reallocation hooks.
  - Tier S/M `encode_reference_pcm()`: direct `mem_alloc` first, restoring-borrow fallback re-uploading evicted experts from `expert_store_` before return.
  - `Drama3Runner::synthesize_tts()`: applies `WavIo::preprocess_voice_reference()` on voice-clone refs; aligns default `max_audio_frames = 512`; `generate_text()` returns `ORBIQ_ERR_UNSUPPORTED` (`supports_text_generation = false`).
  - `Drama3Runner`: `vram_used_bytes_ = driver_.live_alloc_bytes()`, `peak_vram_bytes_ = max(cuMemGetInfo_delta_peak, driver_.peak_alloc_bytes())`; `Drama3Runner::load()` respects unified `MemoryPlanner` (`fits_budget == false` -> `ORBIQ_ERR_OOM`, no `>= 64` forced floor, asserts MTP KV dims == backbone KV dims, releases `pinned_backing_` if `install_uva_fallback()` fails, replaces `MissCand misses[320]` with pre-allocated `std::vector`, synchronizes `copy_stream_` on `process_step_topk_and_promote` error).
  - `EngineImpl`/`SessionImpl`: `std::shared_ptr<EngineImpl>` refcounting; `meta_mu_` read-only cache for `inspect()`, `capabilities()`, `is_open()` (non-blocking during `synthesize_tts`); closes old runner before opening new one; validates `generate_text` float params.

- [ ] **Step 1: Write failing GPU tests in `tests/test_tierh_and_graph.cpp` (and CPU lifetime test in `tests/test_runtime_cpu.cpp`)**
  Cover:
  - `CudaGraphCache`: failed initial capture/launch does NOT cache a broken `CUgraphExec`; scratch reallocation triggers `invalidate_all()`; 20 distinct `(temp, top_p, top_k)` tuples with `DeviceSampleParams` keep `graph_cache.stats().cached_count == 1` and `driver.live_graph_exec_count() == 1`.
  - Tier S/M synthetic residency test: fill all resident slots, run a restoring-borrow cycle, verify 100% of device expert table slots remain valid & byte-identical.
  - `EngineImpl` + `SessionImpl` (with mock `IModelRunner` in CPU unit test): `orbiq_engine_close` before `orbiq_session_close` does not crash/UAF; `inspect()` returns immediately (`< 20 ms`) while another thread is blocked inside `synthesize_tts()`; `generate_text` rejects NaN/negative temperature and returns `ORBIQ_ERR_UNSUPPORTED` when runner lacks text generation.
- [ ] **Step 2: Run `zig build test-cpu` & `zig build test-gpu` to verify RED**
  Expected: FAIL on graph/residency/refcount/non-blocking-inspect assertions.
- [ ] **Step 3: Implement fixes across `cuda_graph_cache`, `drama3_{mtp,prefill,runner}`, `engine_impl`, `c_api`**
- [ ] **Step 4: Run `zig build test-cpu` & `zig build test-gpu` to verify GREEN**
  Expected: 100% PASS.
- [ ] **Step 5: Commit**
  `git commit -m "fix(engine): single-graph MTP, Tier S/M borrow restore, refcounted sessions, non-blocking metadata"`

---

### Task 10: `HttpServer`, CLI, `orbiq-bench`, Windows UTF-8 Paths & Hardened E2E Tests

**Files:**
- Modify: `src/apps/http_server.h`
- Modify: `src/apps/http_server.cpp`
- Modify: `src/apps/orbiq_cli.cpp`
- Modify: `src/apps/orbiq_server.cpp`
- Modify: `src/apps/orbiq_bench.cpp`
- Modify: `src/models/drama3/drama3_config.cpp`
- Create/Populate: `tests/test_http_server_unit.cpp`
- Modify: `tests/test_c_api_and_server.cpp`
- Modify: `tests/test_drama3_runner.cpp`
- Modify: `tests/test_e2e_drama3.cpp`

**Interfaces:**
- Produces:
  - `HttpServerConfig` gains `size_t max_workers = 16u`, `size_t max_queued_conns = 64u`, `size_t stream_queue_chunks = 64u`, `uint32_t stream_send_timeout_ms = 5000u`.
  - Bounded fixed-size worker pool returning `503 Service Unavailable` on queue saturation; `unregister_client(ch)` before `close_socket`; bounded per-request PCM queue decoupling slow TCP `send_all` from `EngineImpl::exec_mu_`; HTTP/1.1 smuggling/Slowloris/`Expect: 100-continue`/chunked compaction/`WSAPoll`/`poll()`/strict Base64/`2^32` int clamp/`orbiq_last_error()`.
  - Windows UTF-8 `std::filesystem::path(std::u8string_view(...))` in `drama3_config.cpp` & `drama3_runner.cpp`; `orbiq-bench` tiled alloc fix (`M % 32 != 0`) & `--mode all --iters N`; unified `.omoe` resolution & `--model dir:Q1 --quant Q2` conflict rejection.

- [ ] **Step 1: Write failing CPU HTTP unit tests in `tests/test_http_server_unit.cpp`**
  Using a lightweight mock `IModelRunner` via `EngineImpl`:
  - Duplicate conflicting `Content-Length` -> `400 Bad Request`.
  - Simultaneous `Transfer-Encoding: chunked` + `Content-Length` -> `400 Bad Request`.
  - Strict Base64 invalid padding/characters -> `400 Bad Request`.
  - JSON `max_audio_frames: 4294967296` clamped (never wraps to `0`).
  - `Expect: 100-continue` receives `HTTP/1.1 100 Continue` before body response.
  - Pool saturation (`max_workers = 2, max_queued_conns = 2`, 10 concurrent slow requests) -> excess connections receive `503 Service Unavailable` immediately without spawning unbounded threads.
  - Stalled streaming TCP client (reads 0 bytes while mock emits PCM chunks) -> times out and cancels cleanly without blocking subsequent `/health` (`< 50 ms`) or next TTS request.
  - Repeated `start()`/`stop()` under active connections -> clean exit, zero FD race.
  - `/v1/chat/completions` on TTS-only runner returns `501 Not Implemented` (never fake `200`).
- [ ] **Step 2: Run `zig build test-cpu` to verify RED**
  Expected: FAIL on HTTP smuggling/503/slow-client/501 tests.
- [ ] **Step 3: Implement fixes in `http_server.{h,cpp}`, `orbiq_cli.cpp`, `orbiq_server.cpp`, `orbiq_bench.cpp`, `drama3_config.cpp`**
- [ ] **Step 4: Port and harden `tests/test_drama3_runner.cpp`, `tests/test_c_api_and_server.cpp`, `tests/test_e2e_drama3.cpp`**
  - Remove all hardcoded `E:\` paths (use `test_env.h` + `test_harness.h`).
  - `test_drama3_runner`: add two-run bit-exact `temp=0, seed=42` RVQ-code determinism check via `synthesize_tts_with_codes()`, non-degenerate semantic-token entropy + `rms > 0.005` + `peak <= 1.0`, `UINT6` vs `Q4` multi-layer drift check, `RefPrefixCache` cold/warm + `wav_bytes` + invalidation check, `ORBIQ_DISABLE_UVA=1` staging-DMA fallback check.
  - `test_c_api_and_server`: tighten `/v1/chat/completions` to require honest `501` (`ORBIQ_ERR_UNSUPPORTED`), verify live `/v1/audio/speech` (`wav`, `pcm`, `pcm_f32`, `voice_ref_base64`, `rms > 0.005`, `peak <= 1.0`), concurrent multi-client + slow-client isolation, and `5x` cancel `0 B` engine VRAM leak via `orbiq_engine_inspect()`.
- [ ] **Step 5: Run `zig build test-cpu` to verify GREEN**
  Expected: 100% PASS.
- [ ] **Step 6: Commit**
  `git commit -m "fix(server): harden HttpServer (worker pool, smuggling, slow-client isolation), CLI/bench, and E2E tests"`

---

### Task 11: Full Verification Gates (`G1-CPU-UNIT`, `G2-GPU-SYNTHETIC`, `G3-E2E-REAL-MODEL`)

**Files:** None (verification + fixing any surfaced issues before proceeding)

- [ ] **Step 1: Verify zero hardcoded drive paths & clean release build**
  Grep `build.zig`, `CMakeLists.txt`, `src/`, `tests/`, `python/` for `C:\\`, `D:\\`, `E:\\`, `I:\\` (excluding comments/test strings if any). Build all release binaries (`zig build -Dnvrtc-dir=I:\cache\uv\archive-v0\_XAG8pQV7Kc5dFuT\torch\lib`).
- [ ] **Step 2: Run Gate `G1-CPU-UNIT`**
  Run `zig build test-cpu -Dnvrtc-dir=...` with `--strict-no-skip` and `python -m pytest python/tests/test_python_sdk.py -m "not gpu" -v`.
  Expected: 100% PASS, 0 skips, 0 warnings.
- [ ] **Step 3: Run Gate `G2-GPU-SYNTHETIC`**
  Run `zig build test-gpu -Dnvrtc-dir=...` with `--strict-no-skip` on local RTX 2060 6 GB.
  Expected: 100% PASS, 0 skips, `86/86` kernels `loc == 0 B`, `0 B` leaks.
- [ ] **Step 4: Run Gate `G3-E2E-REAL-MODEL`**
  With `ORBIQ_TEST_MODEL_DIR=I:\projects\orbiq\models\drama-3-OMOE`, `ORBIQ_TEST_SAMPLES_DIR=I:\projects\orbiq\samples`, `ORBIQ_TEST_GOLDEN_DIR=I:\projects\orbiq\models`:
  Run `zig build test-e2e -Dnvrtc-dir=...` and full `pytest python/tests/test_python_sdk.py -v`.
  Expected: 100% PASS, `peak_vram <= 4,900 MiB`, two-run deterministic `temp=0, seed=42` bit-exact RVQ parity, `0 B` cancel VRAM leak, `rms > 0.005`, `peak <= 1.0`, `"torch" not in sys.modules`.

---

### Task 12: Independent Whole-Branch Code Review & Final Audit

**Files:** Any fixes surfaced by the independent reviewer.

- [ ] **Step 1: Dispatch a fresh `research` reviewer subagent to audit the full `git diff 5a34463..HEAD`**
  Verify every item in `docs/superpowers/specs/2026-12-07-phase1-hardening-and-test-foundation-design.md` and every item in **Review Focus**, checking for missed edge cases, ABI regressions, compiler warnings, or subtle leaks.
- [ ] **Step 2: Fix any issues found by the reviewer via TDD & re-run all affected verification gates (`G1`, `G2`, `G3`)**
- [ ] **Step 3: Final `git status` & `git log` check, then report completion with exact command evidence**
