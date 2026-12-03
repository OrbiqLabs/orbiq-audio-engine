# `OrbiqLabs/orbiq-engine` v1.0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `OrbiqLabs/orbiq-engine` (`d:\Work\orbiq-engine`), a public open-source C++20 OOP + header-free CUDA `.omoe` v1 inference engine that runs `Fish Audio Drama-3-35B` (`q2-fast`, `q2-pro`, and forward-compatible `q4-studio`) zero-PyTorch at roofline speed across 6 GB (`Tier H`), 12 GB (`Tier M`), and 24 GB+ (`Tier S`) NVIDIA GPUs.

**Architecture:** Six strict acyclic layers (`Format/I/O` -> `CUDA Driver + AOT-PTX Codecs` -> `MemoryTierManager + ExpertLruCache + AsyncDMA` -> `ContinuousBatchScheduler + Drama3Runner + CausalDacCodec` -> `C11 ABI` -> `CLI / HTTP Server / Python HF SDK`). Eliminates all six legacy bottlenecks (`P1–P6`) via multi-column prefill GEMM, device-driven pointer-table MoE + CUDA Graphs (`B in {1,2,4,8}`), `loc = 0 B` `.omoe` v1 codecs, zero-overlap strictly causal async DAC, and `DacTransientAllocator` LRU VRAM borrowing on 6 GB GPUs.

**Tech Stack:** C++20 (`-std=c++20 -O3 -Wall -Wextra -Werror`), C11 public ABI (`-std=c11 -Wpedantic`), header-free CUDA PTX (`sm_75..sm_90` AOT-PTX via `ptxgen` + NVIDIA Driver forward JIT via dynamic `nvcuda.dll`/`libcuda.so.1`), `build.zig` (`d:\Work\engine\tools\zig\zig.exe`) + `CMakeLists.txt`, Python 3.12 (`ctypes` + `huggingface_hub`).

**Spec:** [`orbiq_engine_design.md`](file:///C:/Users/Admin/.gemini/antigravity/brain/a290be29-a23b-41ee-a6c6-614b1289b257/orbiq_engine_design.md) *(copied into `d:\Work\orbiq-engine\docs\superpowers\specs\2026-12-03-orbiq-engine-design.md` in Task 1)* and normative wire spec [`d:\Work\orbiq-moe\docs\OMOE_V1_SPEC.md`](file:///d:/Work/orbiq-moe/docs/OMOE_V1_SPEC.md).

---

## Global Constraints

- **Protected Repos:** Never modify `d:\Work\orbiq`, `d:\Work\orbiq-moe`, `d:\Work\engine`, `d:\Work\speech-engine`, or `d:\Work\aether-engine`. (`d:\Work\orbiq` and `d:\Work\orbiq-moe` are read-only normative references.)
- **Zero Packer Code:** Never place Viterbi/FWHT/Weyl-EM packing code in `d:\Work\orbiq-engine`.
- **Strict CUDA Invariants:** 100% of `.cu` files are header-free (no `<cuda_fp16.h>` / CUDA Toolkit headers), compiled with `fast_math = false`, and mechanically verified `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0` in `G2`.
- **Zero-PyTorch Runtime & Zero C++ TLS Client:** Native C++ binaries load local bundle directories (`model.omoe`, `codec.pth`, `config.json`, `tokenizer.json`) with zero Python/PyTorch/CUDA-Toolkit/NVRTC runtime dependencies; HF Hub downloading lives strictly in `python/orbiq_engine/`.
- **6 GB RTX 2060 Ceiling:** Steady-state `Tier H` peak VRAM must remain `<= 4,900 MiB` on Windows WDDM RTX 2060 6 GB, including on-demand voice cloning via `DacTransientAllocator`.
- **Compiler Cleanliness:** Every C++20 target compiles with `-std=c++20 -O3 -Wall -Wextra -Werror`; `include/orbiq/engine.h` compiles cleanly under `-std=c11 -Wall -Wextra -Werror -Wpedantic`.
- **ADR-001 Honesty:** Every benchmark, parity figure, and audio metric must be measured verbatim with live clock/temperature/VRAM telemetry; zero skipped tests.

## Review Focus

1. **Corrupt/truncated `.omoe` or missing `codec.pth`:** Bad magic, CRC32 mismatch, out-of-bounds offset, or corrupted payload SHA-256 returns `ORBIQ_ERR_CORRUPT_FORMAT` / `ORBIQ_ERR_IO` without out-of-bounds mmap access *(pinned in Task 2)*.
2. **Degenerate inputs (`0`-norm activation blocks in `rht256_quant_i8`, `n_active == 0` zero-skipped experts):** Zero block produces `scale = 0.0f` without `0/0` NaN; empty compacted expert contributes exact `0.0f` without launching invalid grids *(pinned in Tasks 3 & 4)*.
3. **Non-canonical voice-clone WAV inputs (stereo, 16 kHz / 24 kHz / 48 kHz, 16-bit PCM, >10s duration, or error mid-encode on 6 GB `Tier H`):** Auto-downmixes to mono and resamples to 44.1 kHz, borrows LRU VRAM via `DacTransientAllocator`, and guarantees RAII VRAM return on both success and failure *(pinned in Tasks 6 & 7)*.
4. **Mid-stream cancellation & concurrent HTTP requests:** Non-zero callback return or HTTP client disconnect returns `ORBIQ_ERR_CANCELLED`, drains `dac_stream` without deadlock, and releases KV/DeltaNet/DAC slot with 0 leaked bytes *(pinned in Task 9)*.
5. **UTF-8 Vietnamese diacritics, Drama-3 speaker/control tags (`<|speaker:0|>`), and empty prompts on Win32 CLI & HTTP JSON:** Tokenizes bit-identically to HF `tokenizer.json` without CP1252 corruption, and rejects empty prompts with `ORBIQ_ERR_INVALID_ARG` *(pinned in Tasks 2 & 9)*.

---

## File Structure Map

```text
d:\Work\orbiq-engine\
├── LICENSE, README.md, .gitignore, build.zig, CMakeLists.txt
├── docs/superpowers/{specs,plans}/
├── include/orbiq/{engine.h, omoe_format.h}
├── cuda/
│   ├── common.cuh, rht.cu, repack.cu
│   ├── codec_v4_w3.cu, codec_alu_f12.cu, codec_q4_l16.cu
│   ├── ops_norm_rope_sample.cu, ops_deltanet.cu, ops_attention.cu, ops_dac.cu
├── src/
│   ├── core/{sha256,crc32,json_reader,wav_io,mmap_file}.{h,cpp}
│   ├── format/{omoe_reader,torch_zip_reader}.{h,cpp}
│   ├── tokenizer/{bpe_tokenizer,drama3_prompt}.{h,cpp}
│   ├── backend/cuda/{cuda_driver,ptx_registry,codec_backend,ops_dispatcher}.{h,cpp}
│   ├── audio/{audio_codec.h,dac_decoder,dac_encoder}.{h,cpp}
│   ├── runtime/{memory_planner,expert_lru_cache,pinned_dma,kv_gdn_pool,cuda_graph_cache,scheduler}.{h,cpp}
│   ├── models/{model_runner.h,drama3/{drama3_config,drama3_loader,drama3_prefill,drama3_mtp,drama3_runner}.{h,cpp}}
│   ├── api/{engine_impl,c_api}.{h,cpp}
│   └── apps/{ptxgen,orbiq_cli,orbiq_server,orbiq_bench}.cpp
├── python/orbiq_engine/{__init__.py,_abi.py,hub.py} + pyproject.toml
└── tests/{test_core_utils,test_format_and_tok,test_cuda_rht,test_cuda_codecs,test_cuda_ops,test_dac_gpu,test_tierh_and_graph,test_drama3_runner,test_c_api_and_server,test_e2e_drama3}.cpp
```

---

### Task 1: Repository Bootstrap, Dual Build (`build.zig` + `CMakeLists.txt`), C11 ABI & Core Utilities

**Files:**
- Create: `d:\Work\orbiq-engine\LICENSE`, `.gitignore`, `build.zig`, `CMakeLists.txt`
- Create: `docs/superpowers/specs/2026-12-03-orbiq-engine-design.md`, `docs/superpowers/plans/2026-12-03-orbiq-engine-plan.md`
- Create: `include/orbiq/omoe_format.h`, `include/orbiq/engine.h`
- Create: `src/core/sha256.{h,cpp}`, `src/core/crc32.{h,cpp}`, `src/core/json_reader.{h,cpp}`, `src/core/wav_io.{h,cpp}`, `src/core/mmap_file.{h,cpp}`
- Test: `tests/test_core_utils.cpp`, `tests/test_c11_abi.c`

**Interfaces:**
- Consumes: Standard C++20/C11 & OS mmap (`Win32`/`POSIX`).
- Produces:
  - `include/orbiq/omoe_format.h`: `OMOE_MAGIC`, `OMOE_VERSION = 1u`, `OMOE_ALIGNMENT = 64u`, `OMOE_FLAG_HAS_ZERO_MASK = 1u`, `omoe_preamble_t` (`32 B` packed).
  - `include/orbiq/engine.h`: `orbiq_status_t`, `orbiq_tier_t`, `orbiq_open_options_t`, `orbiq_tts_params_t`, `orbiq_telemetry_t`, `orbiq_pcm_callback_t`, `orbiq_engine_open/close/inspect/verify/synthesize_tts/last_error`.
  - `orbiq::core`: `Sha256::hex(span)`, `crc32_ieee(span)`, `JsonValue::parse(string_view)`, `WavIo::read_mono_44k1(path_or_bytes, out_f32)` (downmix + linear/sinc resample to 44.1 kHz mono), `WavIo::write_pcm16(path, pcm_f32, 44100)`, `MmapFile::open_readonly(path)`.

- [ ] **Step 1: Initialize `d:\Work\orbiq-engine` git repo, copy design/plan docs, create `LICENSE` (Apache-2.0), `.gitignore`, `build.zig`, `CMakeLists.txt`, and public C11 headers (`include/orbiq/{omoe_format.h,engine.h}`)**
- [ ] **Step 2: Write failing tests `tests/test_core_utils.cpp` and `tests/test_c11_abi.c`**
  - Assert `sizeof(omoe_preamble_t) == 32`, `Sha256::hex("abc") == "ba7816bf..."`, `crc32_ieee("123456789") == 0xCBF43926u`, nested JSON parsing with escaped UTF-8 Vietnamese strings, `WavIo` roundtrip (`PCM16` + `F32`, stereo 16 kHz -> mono 44.1 kHz resample), `MmapFile` open + missing-file error, and `-std=c11 -Wpedantic` compile check on `test_c11_abi.c`.
- [ ] **Step 3: Run `d:\Work\engine\tools\zig\zig.exe build test-core` to confirm failure**
  - Expected: FAIL (missing `src/core/*.cpp` implementations).
- [ ] **Step 4: Implement `src/core/{sha256,crc32,json_reader,wav_io,mmap_file}.{h,cpp}`**
- [ ] **Step 5: Run `zig build test-core` and C11 strict compile check**
  - Expected: `test_core_utils` PASS, `test_c11_abi.c` compiles with 0 warnings under `-std=c11 -Wall -Wextra -Werror -Wpedantic`.
- [ ] **Step 6: Commit** (`feat(core): bootstrap repo, dual build, C11 ABI headers, and zero-dep core utilities`)

---

### Task 2: `.omoe` v1 Reader, Zero-Copy `TorchZipReader` (`codec.pth`) & BPE Tokenizer (`G1-FORMAT`)

**Files:**
- Create: `src/format/weight_store.h`, `src/format/omoe_reader.{h,cpp}`, `src/format/torch_zip_reader.{h,cpp}`
- Create: `src/tokenizer/bpe_tokenizer.{h,cpp}`, `src/tokenizer/drama3_prompt.{h,cpp}`
- Test: `tests/test_format_and_tok.cpp`

**Interfaces:**
- Consumes: Task 1 (`MmapFile`, `JsonValue`, `Sha256`, `crc32_ieee`, `omoe_format.h`).
- Produces:
  - `orbiq::format::OmoeTensorView`, `OmoeCodecTableView`, `OmoeReader::open(path)`, `verify_header()`, `verify_all_sha256()`, `find_tensor(name)`, `codec_table(codec_id, variant)`, `slice(offset, nbytes)`.
  - `orbiq::format::TorchTensorView`, `TorchZipReader::open(codec_pth_path)`, `find_tensor(name)` (zero-copy `mmap` view into `ZIP_STORED` `data/<id>` using Pickle `data.pkl` storage-key/shape/stride/dtype table).
  - `orbiq::tokenizer::BpeTokenizer::load(tokenizer_json_path)`, `encode(utf8_text)` / `decode(ids)` (exact byte-level BPE + Drama-3 added/special tokens); `Drama3PromptBuilder::build(text, ref_codes_opt, ref_text_opt)` -> `[rows, 11]` prompt matrix matching `d:\Work\orbiq\src\models\speech\drama3_tts.cpp`.

- [ ] **Step 1: Write failing test `tests/test_format_and_tok.cpp`**
  - Verify `OmoeReader` opens real `E:\orbiq-moe-builds\release_drama3_q2_fast\model.omoe` (`31,525` tensors, `2` LUTs `4096 B` each, `OMOE_FLAG_HAS_ZERO_MASK` set, `layers.0.mlp.experts.0.gate_proj` has `zero_skip=true`) and `release_drama3_q2_pro\model.omoe` (`Q2_KWT_ALU_F12` `0 B` LUT), and passes SHA-256 spot + header CRC32 checks.
  - Review Focus #1 tests: corrupt magic, corrupt CRC32, truncated file, tampered payload byte -> returns `ORBIQ_ERR_CORRUPT_FORMAT` without crash; missing file -> `ORBIQ_ERR_IO`.
  - Verify `TorchZipReader` opens real `E:\orbiq-moe-builds\release_drama3_q2_fast\codec.pth`, resolves all `541` tensors, and matches SHA-256 of 5 sampled tensors against a one-shot Python PyTorch reference dump.
  - Review Focus #5 tests: `BpeTokenizer` encodes Vietnamese UTF-8 diacritics + `<|speaker:0|>` + `<|im_start|>` bit-identically to HuggingFace `tokenizers` on `tokenizer.json`; empty prompt handled safely.
- [ ] **Step 2: Run `zig build test-format` to confirm failure**
- [ ] **Step 3: Implement `OmoeReader`, `TorchZipReader`, `BpeTokenizer`, and `Drama3PromptBuilder`**
- [ ] **Step 4: Run `zig build test-format`**
  - Expected: PASS (`G1-FORMAT` green on both real `q2-fast` and `q2-pro` `.omoe` bundles + `codec.pth`).
- [ ] **Step 5: Commit** (`feat(format): add OmoeReader, zero-copy TorchZipReader, and Drama-3 BPE tokenizer`)

---

### Task 3: CUDA Driver Wrapper, Header-Free `ptxgen` AOT-PTX Compiler & `RHT`/`Repack` Kernels (`G0-BUILD` + `G2-RHT`)

**Files:**
- Create: `src/backend/cuda/cuda_driver.{h,cpp}`, `src/backend/cuda/ptx_registry.{h,cpp}`
- Create: `src/apps/ptxgen.cpp`
- Create: `cuda/common.cuh`, `cuda/rht.cu`, `cuda/repack.cu`
- Modify: `build.zig`, `CMakeLists.txt` (add `ptxgen` step generating `gen/orbiq_aot_ptx.inc` for `sm_75,80,86,89,90`, `fast_math=false`)
- Test: `tests/test_cuda_rht.cpp`

**Interfaces:**
- Consumes: Task 1 (`orbiq_status_t`), `d:\Work\orbiq-moe\src\orbiq_moe\cuda\kernels\rht.cu` (normative bit-exact reference).
- Produces:
  - `orbiq::cuda`: `CudaDriver` (dynamic `nvcuda.dll`/`libcuda.so.1`, `cuDeviceGetAttribute`, `cuMemGetInfo`, NVML optional clock/temp query), `CudaStream`, `CudaEvent`, `DeviceBuffer`, `PinnedBuffer` (`cuMemHostAlloc` / `cuMemHostRegister`), `CudaGraph` / `CudaGraphExec`.
  - `PtxKernelRegistry::load_all(driver, enforce_zero_local=true)` -> loads embedded AOT PTX via `cuModuleLoadDataEx`, audits `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0` on every kernel, exposes `get_func(name)`.
  - Kernels: `rht256_fwd_f32`, `rht256_inv_f32`, `rht256_quant_i8`, `rht_full_fwd_f32`, `repack_q2_tiles_u32`, `repack_q4_tiles_u32`.

- [ ] **Step 1: Write `cuda/common.cuh`, `cuda/rht.cu`, `cuda/repack.cu` (100% header-free, exact SplitMix64 sign math from `OMOE_V1_SPEC.md` §2)**
- [ ] **Step 2: Write failing GPU test `tests/test_cuda_rht.cpp`**
  - Assert `PtxKernelRegistry::load_all` reports `loc == 0 B` for every kernel in `rht.cu` and `repack.cu`.
  - Assert `rht256_inv(rht256_fwd(x, seed))` and `rht_full(rht_full(x, seed))` match `x` within `max_abs <= 1e-5` on `K in {512, 2048, 4096, 6144}` and match Python `orbiq_moe.rht` golden output `<= 1e-5`.
  - Review Focus #2 test: all-zero 256-block into `rht256_quant_i8` yields exact `scale == 0.0f` and `q == 0` (zero NaNs).
  - Assert `repack_q2_tiles_u32` and `repack_q4_tiles_u32` round-trip bit-exactly against CPU tile layout reference.
- [ ] **Step 3: Implement `cuda_driver.{h,cpp}`, `ptxgen.cpp`, `ptx_registry.{h,cpp}` and wire AOT-PTX into `build.zig` & `CMakeLists.txt`**
- [ ] **Step 4: Run `zig build test-cuda-rht`**
  - Expected: PASS (`G0-BUILD` AOT-PTX clean, `loc = 0 B`, parity `<= 1e-5`).
- [ ] **Step 5: Commit** (`feat(cuda): add dynamic CUDA driver, header-free AOT ptxgen, RHT and tile-repack kernels`)

---

### Task 4: 3 Release Codec Kernels (`V4_W3`, `ALU_F12`, `Q4_L16`) — GEMV, Prefill GEMM (`N=16/32/64`), Device-Driven MoE & Q4 Embed Gather (`G2-CODECS`)

**Files:**
- Create: `cuda/codec_v4_w3.cu`, `cuda/codec_alu_f12.cu`, `cuda/codec_q4_l16.cu`
- Create: `src/backend/cuda/codec_backend.h`, `src/backend/cuda/cuda_codec_backend.{h,cpp}`
- Test: `tests/test_cuda_codecs.cpp`

**Interfaces:**
- Consumes: Task 2 (`OmoeReader`), Task 3 (`CudaDriver`, `PtxKernelRegistry`, `rht.cu`, `repack.cu`).
- Produces:
  - `orbiq::cuda::DeviceExpertSlot { uint64_t gw, gs, uw, us, dw, ds; uint32_t n_active, down_padded_k; }`
  - `orbiq::cuda::ICodecBackend` / `CudaCodecBackend`:
    - `dense_gemv(codec, w_tiles, scales, lut, x, y, M, K, rht_seed, rht_mode, gamma, stream)`
    - `dense_gemm(codec, w_tiles, scales, lut, X_batch, Y_batch, N_tokens, M, K, rht_seed, rht_mode, gamma, stream)` *(multi-column `N=1..64`, eliminates `P1`)*
    - `embed_gather_q4(w_tiles, scales, lut, token_ids_dev, out_f32, n_tokens, K, rht_seed, stream)` *(GPU `embed_tokens` lookup, eliminates `P6`)*
    - `embed_gather_fp16(table_fp16, token_ids_dev, out_f32, n_tokens, K, stream)`
    - `moe_gate_up_swiglu_dev(codec, d_layer_table, d_topk_ids, x_rot, h_out, batch_size, top_k, m_orig, k_dim, lut, gamma, stream)` *(reads `d_topk_ids` directly on GPU — zero host round-trip `P2`, handles compacted `n_active` & `n_active == 0` directly without expansion!)*
    - `moe_down_reduce_dev(codec, d_layer_table, d_topk_ids, d_topk_w, h_rot, y_out, batch_size, top_k, m_orig, k_orig, lut, gamma, stream)`

- [ ] **Step 1: Write failing test `tests/test_cuda_codecs.cpp`**
  - Audit `loc == 0 B` across every kernel in `codec_v4_w3.cu`, `codec_alu_f12.cu`, `codec_q4_l16.cu`.
  - Load real packed tensors from `E:\orbiq-moe-builds\release_drama3_q2_fast\model.omoe` (`L0` compacted expert + `shared_expert` + `embed_tokens`) and `release_drama3_q2_pro\model.omoe` (`Q2_KWT_ALU_F12`).
  - Assert `Q2_KWT_V4_W3` & `Q2_KWT_ALU_F12` GEMV, Batched GEMM (`N=1,16,32,64`), and device-driven 8-expert MoE match exact `dequant(W) @ dequant(rht256_quant_i8(x))` within `max_abs <= 1e-5`.
  - Assert `Q4_KWT_L16` GEMV, Batched GEMM (`N=1,16,32,64`), fused 8-expert MoE, and `embed_gather_q4` match FP32 reference within `max_abs <= 1e-5`.
  - Review Focus #2 test: compacted `L0` expert with `n_active = 256` matches full expanded SwiGLU `<= 1e-5`, and `n_active == 0` expert contributes exact `0.0f` without NaN or fault.
- [ ] **Step 2: Run `zig build test-cuda-codecs` to confirm failure**
- [ ] **Step 3: Implement `cuda/codec_{v4_w3,alu_f12,q4_l16}.cu` (porting exact bit math from `d:\Work\orbiq-moe\src\orbiq_moe\cuda\kernels\infer_*.cu` and adding `N=16/32/64` prefill GEMM, `embed_gather_q4`, and device-indexed `d_layer_table` MoE) + `CudaCodecBackend`**
- [ ] **Step 4: Run `zig build test-cuda-codecs`**
  - Expected: PASS (`100% loc = 0 B`, all parity checks `<= 1e-5`).
- [ ] **Step 5: Commit** (`feat(cuda): implement Q2/Q4 GEMV, prefill GEMM, Q4 embed gather, and device-driven MoE`)

---

### Task 5: Backbone Operator Kernels (Norm, RoPE, Router, GPU RAS Sampler, Gated DeltaNet Step + Chunked Prefill, Paged Attention + FlashAttention) (`G2-OPS`)

**Files:**
- Create: `cuda/ops_norm_rope_sample.cu`, `cuda/ops_deltanet.cu`, `cuda/ops_attention.cu`
- Create: `src/backend/cuda/ops_dispatcher.{h,cpp}`
- Test: `tests/test_cuda_ops.cpp`

**Interfaces:**
- Consumes: Task 3 (`CudaDriver`, `PtxKernelRegistry`), `d:\Work\orbiq\src\backend\cuda\kernels\{ops_attn_gdn,ops_norm_sample}.cuh` (normative math reference).
- Produces:
  - `orbiq::cuda::CudaOpsDispatcher`:
    - `zero_centered_rmsnorm(x, w, out, rows, dim, eps, stream)`
    - `router_softmax_topk(logits, d_topk_ids, d_topk_w, batch, num_experts, top_k, norm_topk_prob, stream)`
    - `sample_semantic_ras_gpu(logits, d_history_ring, hist_len, params, rng_state, d_out_token, batch, vocab_slice, stream)` *(GPU-only sampling with temperature, top-k, top-p, rep-penalty, RAS — eliminates `P4` CPU round-trip!)*
    - `deltanet_step(qkv, z, a, b, conv_w, conv_state, A_log, dt_bias, norm_w, ssm_state, out, batch, stream)`
    - `deltanet_prefill_chunked(qkv, z, a, b, conv_w, conv_state, A_log, dt_bias, norm_w, ssm_state, out, seq_len, stream)` *(chunk-64 WY/tiled prefill — eliminates `P1`!)*
    - `paged_gqa_decode(q_and_gate, k, v, q_norm_w, k_norm_w, kv_pages, block_table, seq_lens, out, batch, head_dim=256, n_q=16, n_kv=2, partial_rope=0.25f, rope_theta=1e7f, stream)`
    - `causal_flash_attn_prefill(q_and_gate, k, v, q_norm_w, k_norm_w, kv_pages, block_table, start_pos, seq_len, out, stream)`

- [ ] **Step 1: Write failing test `tests/test_cuda_ops.cpp`**
  - Audit `loc == 0 B` for 100% of kernels in `ops_norm_rope_sample.cu`, `ops_deltanet.cu`, `ops_attention.cu`.
  - Assert `deltanet_prefill_chunked` (`seq_len = 96`) matches 96 sequential `deltanet_step` calls within `max_abs <= 1e-4` (both output and final `ssm_state` + `conv_state`).
  - Assert `causal_flash_attn_prefill` (`seq_len = 64`, `attn_output_gate`, `qk_norm`, partial RoPE `0.25`) matches FP32 naive attention reference within `max_abs <= 5e-4`, and `paged_gqa_decode` across page boundaries (`page_size = 16`) matches within `<= 5e-4`.
  - Assert `sample_semantic_ras_gpu` matches deterministic CPU reference for greedy (`temp=0`), rep-penalty, and RAS repetition suppression.
- [ ] **Step 2: Run `zig build test-cuda-ops` to confirm failure**
- [ ] **Step 3: Implement `cuda/ops_{norm_rope_sample,deltanet,attention}.cu` and `CudaOpsDispatcher`**
- [ ] **Step 4: Run `zig build test-cuda-ops`**
  - Expected: PASS (`loc = 0 B`, all parity tolerances met).
- [ ] **Step 5: Commit** (`feat(cuda): add DeltaNet step+chunked prefill, paged FlashAttention, and GPU RAS sampler`)

---

### Task 6: Strictly Causal 44.1 kHz Modded-DAC (`DacDecoder` + Transient `DacEncoder`) (`G2-DAC`)

**Files:**
- Create: `cuda/ops_dac.cu`
- Create: `src/audio/audio_codec.h`, `src/audio/dac_decoder.{h,cpp}`, `src/audio/dac_encoder.{h,cpp}`
- Test: `tests/test_dac_gpu.cpp`

**Interfaces:**
- Consumes: Task 2 (`TorchZipReader`), Task 3 (`CudaDriver`, `PtxKernelRegistry`), `d:\Work\orbiq\src\audio\dac_*.{h,cpp,cuh}` (normative math reference).
- Produces:
  - `orbiq::audio::DacTransientAllocator { alloc_fn, free_fn, on_begin_fn, on_end_fn }`
  - `orbiq::audio::DacStreamState` (per-slot persistent causal state `~16.5 MiB` VRAM, zero overlap/crossfade).
  - `orbiq::audio::DacDecoder::load_from_zip(zip_reader, cuda_driver)` (loads **decoder-only** FP16 weights `~460 MiB` VRAM), `decode_chunk_async(codes_dev, n_frames, state, pcm_dev_out, dac_stream)` (strictly causal sample-exact streaming).
  - `orbiq::audio::DacEncoder::encode_wav_transient(zip_reader, cuda_driver, transient_alloc, pcm_44k1_mono, out_rvq_codes)` (zero steady-state VRAM; RAII guard ensures `on_end_fn()` + 100% buffer release on every return/error path).

- [ ] **Step 1: Write failing test `tests/test_dac_gpu.cpp`**
  - Audit `loc == 0 B` for 100% of kernels in `ops_dac.cu`.
  - Load real `E:\orbiq-moe-builds\release_drama3_q2_fast\codec.pth` via `TorchZipReader`; verify `DacDecoder` VRAM footprint is `< 550 MiB` (decoder-only FP16).
  - Verify streaming `DacDecoder` in 16-frame chunks matches single-shot offline `DacDecoder` **sample-for-sample within `max_abs <= 1e-4`** (proving strictly causal zero-overlap stitching) and matches PyTorch FP32 reference WAV within `max_abs <= 1e-3`.
  - Review Focus #3 test: `DacEncoder` encodes real `D:\Work\speech-engine\eval_out_v02\user_vi_ref.wav` (plus a synthetic stereo 16 kHz WAV resampled via `WavIo`), verifies `DacTransientAllocator` `alloc_count == free_count` and `vram_after == vram_before` (0 leaked bytes), including on a deliberately rejected empty input error path!
- [ ] **Step 2: Run `zig build test-dac` to confirm failure**
- [ ] **Step 3: Implement `cuda/ops_dac.cu`, `DacDecoder`, and `DacEncoder`**
- [ ] **Step 4: Run `zig build test-dac`**
  - Expected: PASS (`G2-DAC` green, `loc = 0 B`, 0 VRAM leak).
- [ ] **Step 5: Commit** (`feat(audio): add zero-PyTorch causal Modded-DAC decoder and transient voice-clone encoder`)

---

### Task 7: `MemoryPlanner`, `ExpertLruCache`, Pinned Async DMA & `ContinuousBatchScheduler` with CUDA Graphs (`G3-GRAPH-AND-TIERH`)

**Files:**
- Create: `src/runtime/memory_planner.{h,cpp}`, `src/runtime/expert_lru_cache.{h,cpp}`, `src/runtime/pinned_dma.{h,cpp}`
- Create: `src/runtime/kv_gdn_pool.{h,cpp}`, `src/runtime/cuda_graph_cache.{h,cpp}`, `src/runtime/scheduler.{h,cpp}`
- Test: `tests/test_tierh_and_graph.cpp`

**Interfaces:**
- Consumes: Task 2 (`OmoeReader`), Task 3 (`CudaDriver`, `CudaGraph`), Task 4 (`DeviceExpertSlot`, `ICodecBackend`), Task 6 (`DacTransientAllocator`).
- Produces:
  - `orbiq::runtime::MemoryPlanner::plan(omoe_reader, dac_decoder_bytes, free_vram_bytes, user_opts)` -> `TierPlan { tier (S/M/H), max_batch_size, embed_on_gpu, lru_slot_count, vram_budget_bytes }` (preserves full CUDA Graph on `Tier M` 12 GB by capping `max_batch_size` to `2–4`; caps `Tier H` at `<= 4,900 MiB`).
  - `orbiq::runtime::ExpertLruCache`: O(1) lookup/evict fixed-slot GPU expert slab, generation-tagged device pointer table `d_expert_ptrs[L][256]`, and `make_dac_borrow_allocator()` (borrows/reclaims contiguous LRU slots safely at frame boundary for `DacEncoder`).
  - `orbiq::runtime::PinnedExpertStore` + `AsyncExpertDma`: overlaps cache-miss expert H2D + GPU tile repack on `copy_stream` with `shared_expert` + cache-hit execution on `compute_stream` (plus optional `--uva-zero-copy` mode).
  - `orbiq::runtime::KvGdnPool` (paged KV blocks `16` tok/page for 10 full-attn layers + per-slot FP32 DeltaNet states + `conv1d` ring buffers).
  - `orbiq::runtime::CudaGraphCache` (`B in {1, 2, 4, 8}` full-step capture/replay with device-scalar step args).
  - `orbiq::runtime::ContinuousBatchScheduler` (alternates 1 chunked-prefill step `32–64` tok between batched-decode steps).

- [ ] **Step 1: Write failing test `tests/test_tierh_and_graph.cpp`**
  - Unit-test `MemoryPlanner::plan` across simulated VRAM sizes (`6 GB`, `12 GB`, `16 GB`, `24 GB`) for both `q2-fast` (`9.68 GiB`) and `q4-studio` (`18.7 GiB`): verify `12 GB` stays `Tier M` (CUDA Graph preserved, `max_batch_size <= 4`), `6 GB` picks `Tier H` (`<= 4,900 MiB`), `24 GB` picks `Tier S`.
  - Live GPU synthetic 4-layer `Tier S/M` CUDA Graph test (`B = 1` and `B = 4`): capture full backbone step into `CudaGraphCache`, verify **0 host syncs during replay**, and assert bit-exact parity (`max_abs <= 1e-5`) vs eager execution.
  - Live GPU `Tier H` stress test (small 16-slot LRU cache forcing heavy evictions across 64 experts + concurrent `copy_stream` overlap + `make_dac_borrow_allocator()` borrow/return cycle): assert exact bit parity vs resident execution and 0 leaked VRAM.
- [ ] **Step 2: Run `zig build test-runtime` to confirm failure**
- [ ] **Step 3: Implement `MemoryPlanner`, `ExpertLruCache`, `PinnedExpertStore`/`AsyncExpertDma`, `KvGdnPool`, `CudaGraphCache`, and `ContinuousBatchScheduler`**
- [ ] **Step 4: Run `zig build test-runtime`**
  - Expected: PASS (`G3-GRAPH-AND-TIERH` green).
- [ ] **Step 5: Commit** (`feat(runtime): add MemoryPlanner, borrowable ExpertLruCache, async DMA, CUDA Graph cache, and scheduler`)

---

### Task 8: `IModelRunner` & `Drama3Runner` (Loader, Batched Prefill, RefPrefixCache, MTP & Overlapped Async DAC)

**Files:**
- Create: `src/models/model_runner.h`
- Create: `src/models/drama3/drama3_config.{h,cpp}`, `src/models/drama3/drama3_loader.{h,cpp}`, `src/models/drama3/drama3_prefill.{h,cpp}`, `src/models/drama3/drama3_mtp.{h,cpp}`, `src/models/drama3/drama3_runner.{h,cpp}`
- Test: `tests/test_drama3_runner.cpp`

**Interfaces:**
- Consumes: Tasks 2–7 (`OmoeReader`, `TorchZipReader`, `BpeTokenizer`, `Drama3PromptBuilder`, `CudaCodecBackend`, `CudaOpsDispatcher`, `DacDecoder`, `DacEncoder`, `MemoryPlanner`, `ExpertLruCache`, `AsyncExpertDma`, `KvGdnPool`, `CudaGraphCache`, `ContinuousBatchScheduler`).
- Produces:
  - `orbiq::models::IModelRunner` (pure OOP interface ready for v1.1 `MoeLlmRunner` plug-in without touching runtime/scheduler).
  - `orbiq::models::Drama3Runner`:
    - `load(bundle_dir, opts)` (auto-detects `q2-fast`, `q2-pro`, or `q4-studio`, handles both `Q4_KWT_L16` and `FP16` `embed_tokens`/`lm_head` seamlessly).
    - `synthesize_tts(req, pcm_cb, user_data, telemetry)` (batched chunked prefill skipping pure-text MTP, `RefPrefixCache` snapshot reuse for repeated voice refs, zero-sync backbone + GPU RAS + 9-step MTP, overlapped `dac_stream` PCM delivery every `K` frames).

- [ ] **Step 1: Write failing test `tests/test_drama3_runner.cpp`**
  - Load real `E:\orbiq-moe-builds\release_drama3_q2_fast` on RTX 2060 (`Tier H`, peak VRAM `<= 4,900 MiB`).
  - Verify batched prefill (`chunk = 32`) produces logit parity `max_abs <= 5e-4` against token-by-token prefill on a 32-token prompt!
  - Verify 20-frame deterministic (`temp = 0.0`) synthesis completes cleanly, emits valid finite 44.1 kHz PCM samples (`20 * 2048 = 40,960` samples, RMS `> 0.005`), records non-zero `expert_cache_hits`, and stays `<= 4,900 MiB` VRAM.
  - Verify `RefPrefixCache` second call with the same voice ref achieves `prefill_ms < 0.5 * first_prefill_ms` and matches first-call tokens!
- [ ] **Step 2: Run `zig build test-drama3` to confirm failure**
- [ ] **Step 3: Implement `IModelRunner` and `src/models/drama3/*.{h,cpp}`**
- [ ] **Step 4: Run `zig build test-drama3`**
  - Expected: PASS (real 35.9B `q2-fast` end-to-end runner passing on 6 GB RTX 2060!).
- [ ] **Step 5: Commit** (`feat(drama3): implement Drama3Runner with batched prefill, MTP, RefPrefixCache, and async DAC`)

---

### Task 9: Public C11 ABI (`orbiq_engine.dll`), Apps (`orbiq-cli`, `orbiq-server`, `orbiq-bench`) & Python HF SDK

**Files:**
- Create: `src/api/engine_impl.{h,cpp}`, `src/api/c_api.cpp`
- Create: `src/apps/http_server.{h,cpp}`, `src/apps/orbiq_cli.cpp`, `src/apps/orbiq_server.cpp`, `src/apps/orbiq_bench.cpp`
- Create: `python/pyproject.toml`, `python/orbiq_engine/{__init__.py,_abi.py,hub.py}`
- Modify: `build.zig`, `CMakeLists.txt` (export shared library `orbiq_engine.dll`/`.so` + 3 CLI executables)
- Test: `tests/test_c_api_and_server.cpp`, `python/tests/test_python_sdk.py`

**Interfaces:**
- Consumes: Task 1 (`include/orbiq/engine.h`), Task 8 (`Drama3Runner`).
- Produces:
  - `orbiq_engine.dll` exporting every symbol in `include/orbiq/engine.h`.
  - `orbiq-cli`: `--inspect`, `--verify`, `--tts --model <dir> --prompt <utf8> [--voice-ref <wav>] [--ref-text <utf8>] --out <wav> [--json]`.
  - `orbiq-server`: `GET /health`, `GET /v1/models`, `POST /v1/audio/speech` (JSON with `input`, optional `voice_ref_base64`, `ref_text`, `response_format: "wav"|"pcm"`, streaming chunked transfer).
  - `orbiq-bench`: L2-cold micro-bench + real bundle TTFA / tok/s / RTF / VRAM / cache-hit JSON reporter with live GPU clock & temp telemetry.
  - `python/orbiq_engine`: `OrbiqEngine.from_local(dir)` & `OrbiqEngine.from_pretrained("OrbiqProject/drama-3-Orbiq-Q2-Fast")` (uses `huggingface_hub.snapshot_download` -> local path -> `orbiq_engine.dll`).

- [ ] **Step 1: Write failing tests `tests/test_c_api_and_server.cpp` and `python/tests/test_python_sdk.py`**
  - Review Focus #4 tests: cancel via callback returning `1` -> returns `ORBIQ_ERR_CANCELLED`, 0 VRAM leak, subsequent request succeeds cleanly; live `orbiq-server` `/health`, `/v1/models`, and `/v1/audio/speech` returning valid RIFF WAV header (`44100 Hz`).
  - Review Focus #5 tests: empty prompt returns `ORBIQ_ERR_INVALID_ARG` (HTTP `400`); Vietnamese UTF-8 prompt succeeds identically via Win32 UTF-8 CLI argv & HTTP JSON.
  - Python SDK test: `OrbiqEngine.from_local(r"E:\orbiq-moe-builds\release_drama3_q2_fast")` inspects `31,525` tensors and synthesizes WAV bytes cleanly with zero PyTorch imported (`"torch" not in sys.modules`)!
- [ ] **Step 2: Run `zig build test-api` and `pytest python/tests/test_python_sdk.py` to confirm failure**
- [ ] **Step 3: Implement `engine_impl`, `c_api`, `http_server`, `orbiq_cli`, `orbiq_server`, `orbiq_bench`, and `python/orbiq_engine`**
- [ ] **Step 4: Run `zig build` (full release artifacts + all tests) and `pytest python/tests/test_python_sdk.py -v`**
  - Expected: PASS (0 warnings, zero PyTorch imported in Python SDK).
- [ ] **Step 5: Commit** (`feat(api): add C11 ABI DLL, CLI, OpenAI HTTP server, bench, and zero-PyTorch Python HF SDK`)

---

### Task 10: Live `G4-E2E-DRAMA3` Audit (`q2-fast` & `q2-pro` Voice Cloning), Honest Benchmarks, `README.md` & Public GitHub Repo

**Files:**
- Create: `README.md`, `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`
- Create: `tests/test_e2e_drama3.cpp` (automated dual-bundle `q2-fast` + `q2-pro` regression test)

**Interfaces:**
- Consumes: Task 9 (`orbiq-cli.exe`, `orbiq-bench.exe`, `orbiq-server.exe`, `python/orbiq_engine`).
- Produces: Verified end-to-end audio WAV samples, verbatim `ADR-001` benchmark ledger, clean public documentation, and ready-to-push `OrbiqLabs/orbiq-engine` repo.

- [ ] **Step 1: Run `orbiq-cli.exe` on BOTH real bundles (`release_drama3_q2_fast` AND `release_drama3_q2_pro`)**
  - Generate 3 verified 44.1 kHz WAV samples into `E:\orbiq-moe-builds\engine_e2e_samples\`:
    1. `q2_fast_en.wav` (English expressive)
    2. `q2_fast_vi_clone.wav` (Vietnamese voice-cloned from `D:\Work\speech-engine\eval_out_v02\user_vi_ref.wav`)
    3. `q2_pro_vi_clone.wav` (Vietnamese voice-cloned from `user_vi_ref.wav` using `0 B`-LUT `q2-pro`)
  - Inspect all 3 WAVs directly via `read_file` audio verification to confirm natural speech, clean timbre, zero clicks/silence glitches, and zero gibberish.
- [ ] **Step 2: Run `orbiq-bench.exe --json` on both `q2-fast` and `q2-pro` bundles**
  - Record verbatim `ADR-001` metrics: `prefill_ms`, `TTFA`, `decode_tok_s`, `audio_rtf`, `peak_vram_mib`, `expert_cache_hit_pct`, `gpu_sm_mhz_before/after`, `gpu_temp_c_before/after`.
- [ ] **Step 3: Write `README.md`, `docs/ARCHITECTURE.md`, and `docs/BENCHMARKS.md` with verbatim measured numbers and `OrbiqProject/drama-3-Orbiq-Q2-Fast` & `Q2-Pro` quickstart**
- [ ] **Step 4: Run complete test matrix `zig build test-all` + `pytest python/tests/`**
  - Expected: 100% PASS across `G0-BUILD`, `G1-FORMAT`, `G2-KERNELS` (`100% loc = 0 B`), `G3-GRAPH-AND-TIERH`, and `G4-E2E-DRAMA3` (`0` skipped).
- [ ] **Step 5: Commit & create Public GitHub repo `OrbiqLabs/orbiq-engine` (only upon explicit user confirmation to push public)**

---

## Self-Review Checklist (Completed Inline)

1. **Spec coverage:** Every requirement in `orbiq_engine_design.md` maps cleanly to Tasks 1–10 (`OmoeReader` & `TorchZipReader` -> T2, header-free AOT-PTX + `loc=0B` -> T3/T4/T5/T6, `P1` batched GEMM/chunked DeltaNet/FlashAttn -> T4/T5/T8, `P2` device-driven MoE + CUDA Graphs -> T4/T7, `P3` 3 release codecs + L0 zero-skip -> T4, `P4` GPU RAS + causal async DAC + `DacTransientAllocator` -> T5/T6/T7/T8, `P5` continuous batching -> T7, `P6` GPU embed gather + static arenas -> T4/T7, C11 ABI/CLI/HTTP/Python HF SDK -> T9, `G4-E2E` real WAV + `ADR-001` benchmarks -> T10).
2. **Step scan:** Every step specifies exact files, signatures, commands, and pass criteria with zero `TBD` placeholders.
3. **Type consistency:** `OmoeReader`, `TorchZipReader`, `PtxKernelRegistry`, `DeviceExpertSlot`, `ICodecBackend`, `CudaOpsDispatcher`, `DacTransientAllocator`, `DacStreamState`, `MemoryPlanner`, `ExpertLruCache`, `ContinuousBatchScheduler`, `IModelRunner`, and `Drama3Runner` match consistently across all 10 tasks.
4. **Review Focus:** All 5 failure modes are explicitly listed and pinned to owning tasks (T2, T3, T4, T6, T7, T9).
5. **Proportion:** Crisp, architectural plan (~260 lines) — unambiguous without transcribing implementation bodies.
