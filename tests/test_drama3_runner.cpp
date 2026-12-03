#include "models/drama3/drama3_runner.h"
#include "tokenizer/drama3_prompt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace orbiq::models;

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kTierHMaxVramBytes = 4900ULL * kMiB;

const char* kBundleQ2Fast = "E:\\orbiq-moe-builds\\release_drama3_q2_fast";
const char* kBundleQ2Pro  = "E:\\orbiq-moe-builds\\release_drama3_q2_pro";
const char* kRefWavPath   = "D:\\Work\\speech-engine\\eval_out_v02\\user_vi_ref.wav";

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            ++g_fail;                                                                 \
            return false;                                                             \
        }                                                                             \
    } while (0)

struct PcmCollector {
    std::vector<float> samples;
    uint32_t           sample_rate = 0u;
    uint32_t           callbacks   = 0u;
    bool               cancel_after_first = false;
};

int collect_pcm_cb(
    const float* pcm,
    size_t       num_samples,
    uint32_t     sample_rate,
    void*        user_data
) {
    auto* ctx = static_cast<PcmCollector*>(user_data);
    ++ctx->callbacks;
    if (sample_rate != 0u) ctx->sample_rate = sample_rate;
    if (pcm && num_samples > 0u) {
        ctx->samples.insert(ctx->samples.end(), pcm, pcm + num_samples);
    }
    if (ctx->cancel_after_first) return 1;
    return 0;
}

bool compute_pcm_stats(
    const std::vector<float>& pcm,
    double&                   out_rms,
    float&                    out_peak
) {
    out_rms  = 0.0;
    out_peak = 0.0f;
    if (pcm.empty()) return false;
    double sum_sq = 0.0;
    for (float x : pcm) {
        if (!std::isfinite(x)) return false;
        const float ax = std::fabs(x);
        if (ax > out_peak) out_peak = ax;
        sum_sq += static_cast<double>(x) * static_cast<double>(x);
    }
    out_rms = std::sqrt(sum_sq / static_cast<double>(pcm.size()));
    return true;
}

void init_open_opts(orbiq_open_options_t& opts) {
    std::memset(&opts, 0, sizeof(opts));
    opts.struct_size = sizeof(orbiq_open_options_t);
    opts.tier        = ORBIQ_TIER_AUTO;
}

void init_tts_params(orbiq_tts_params_t& p) {
    std::memset(&p, 0, sizeof(p));
    p.struct_size        = sizeof(orbiq_tts_params_t);
    p.sample_rate        = 44100u;
    p.temperature        = 0.0f;
    p.top_p              = 1.0f;
    p.top_k              = 0u;
    p.repetition_penalty = 1.0f;
    p.max_audio_frames   = 20u;
    p.seed               = 42ULL;
}

bool test_q2_fast_end_to_end() {
    std::printf("\n=== [Test 1-4] Drama3Runner q2-fast (Load, Prefill Parity, 20-Frame TTS, Cancel, RefPrefixCache) ===\n");

    CHECK(std::filesystem::exists(kBundleQ2Fast), "release_drama3_q2_fast bundle missing");
    CHECK(std::filesystem::exists(kRefWavPath),   "user_vi_ref.wav missing");

    // Verify locked factory contract (`create_drama3_runner()`)
    std::unique_ptr<IModelRunner> base_runner = create_drama3_runner();
    CHECK(base_runner != nullptr, "create_drama3_runner returned null");
    auto* runner = dynamic_cast<Drama3Runner*>(base_runner.get());
    CHECK(runner != nullptr, "create_drama3_runner did not return Drama3Runner");

    orbiq_open_options_t opts{};
    init_open_opts(opts);
    opts.dac_chunk_frames = 8u; // smaller chunks so cancellation after chunk 1 exercises mid-stream cancel

    std::string err;
    orbiq_status_t st = runner->load(kBundleQ2Fast, opts, &err);
    if (st != ORBIQ_OK) {
        std::fprintf(stderr, "load(q2-fast) error: %s\n", err.c_str());
    }
    CHECK(st == ORBIQ_OK, "Drama3Runner::load(q2-fast) failed");
    CHECK(runner->is_loaded(), "runner->is_loaded() should be true");

    const ModelCapabilities caps = runner->capabilities();
    CHECK(caps.supports_tts, "supports_tts should be true");
    CHECK(caps.supports_text_generation, "supports_text_generation should be true");
    CHECK(caps.supports_voice_cloning, "supports_voice_cloning should be true");
    CHECK(caps.native_sample_rate == 44100u, "native_sample_rate should be 44100");

    const orbiq_model_info_t info = runner->model_info();
    std::printf(
        "[q2-fast] arch=%s profile=%s moe_codec=%s shared_codec=%s tensors=%llu layers=%u tier=%u "
        "lru_slots=%u vram_used=%.2f MiB peak=%.2f MiB budget=%.2f MiB\n",
        info.architecture,
        info.release_profile,
        info.default_moe_codec,
        info.shared_expert_codec,
        static_cast<unsigned long long>(info.tensor_count),
        info.num_layers,
        info.active_tier,
        info.lru_slot_count,
        static_cast<double>(info.vram_used_bytes) / static_cast<double>(kMiB),
        static_cast<double>(runner->peak_vram_bytes()) / static_cast<double>(kMiB),
        static_cast<double>(info.vram_budget_bytes) / static_cast<double>(kMiB)
    );

    CHECK(info.tensor_count == 31525ULL, "q2-fast tensor_count should be 31525");
    CHECK(info.num_layers == 40u, "num_layers should be 40");
    CHECK(info.hidden_size == 2048u, "hidden_size should be 2048");
    CHECK(info.num_experts == 256u, "num_experts should be 256");
    CHECK(info.top_k == 8u, "top_k should be 8");
    CHECK(info.has_audio_codec == 1u, "has_audio_codec should be 1");
    CHECK(std::strcmp(info.release_profile, "q2-fast") == 0, "release_profile should be q2-fast");
    CHECK(std::strcmp(info.default_moe_codec, "Q2_KWT_V4_W3") == 0, "default_moe_codec should be Q2_KWT_V4_W3");
    CHECK(runner->peak_vram_bytes() <= kTierHMaxVramBytes, "q2-fast load peak VRAM exceeded 4,900 MiB");

    st = runner->verify_weights(false, &err);
    CHECK(st == ORBIQ_OK, "verify_weights(false) failed");

    // --- Test 2: Batched (chunk=32) vs Sequential (chunk=1) Prefill Semantic Logit Parity ---
    std::printf("\n--- [Test 2] Batched (chunk=32) vs Sequential (chunk=1) Prefill Parity (q2-fast) ---\n");
    std::vector<int32_t> parity_tokens;
    {
        orbiq::tokenizer::Drama3PromptMatrix pm{};
        st = orbiq::tokenizer::Drama3PromptBuilder::build(
            runner->tokenizer(),
            "Hello world! This is Orbiq Engine verifying exact batched chunk thirty two prefill against token by token sequential prefill.",
            std::span<const orbiq::tokenizer::Drama3Reference>{},
            pm,
            runner->config().semantic_start_id,
            runner->config().mtp.num_codebooks,
            2048u,
            &err
        );
        CHECK(st == ORBIQ_OK, "Drama3PromptBuilder::build failed for q2-fast parity");
        parity_tokens.resize(pm.rows);
        for (uint32_t r = 0u; r < pm.rows; ++r) {
            parity_tokens[r] = static_cast<int32_t>(pm.data[static_cast<size_t>(r) * pm.cols]);
        }
    }
    CHECK(parity_tokens.size() >= 34u, "parity prompt should have >= 34 tokens to test chunk=32 + tail");

    // 2a. Single-layer strict parity (`L=0`: DeltaNet chunk-64 WY + Q4 GEMM + Q2 MoE + lm_head) <= 5e-4
    {
        std::vector<float> lb1, ls1;
        st = runner->eval_next_semantic_logits(parity_tokens, false, lb1, &err, 1u);
        CHECK(st == ORBIQ_OK, "q2-fast L0 eval_next_semantic_logits(batch) failed");
        st = runner->eval_next_semantic_logits(parity_tokens, true,  ls1, &err, 1u);
        CHECK(st == ORBIQ_OK, "q2-fast L0 eval_next_semantic_logits(seq) failed");
        float l0_max = 0.0f;
        for (size_t i = 0u; i < lb1.size(); ++i) {
            CHECK(std::isfinite(lb1[i]) && std::isfinite(ls1[i]), "non-finite L0 logit");
            l0_max = std::max(l0_max, std::fabs(lb1[i] - ls1[i]));
        }
        std::printf("[q2-fast L0 prefill parity] tokens=%zu max_abs=%.6e\n", parity_tokens.size(), l0_max);
        CHECK(l0_max <= 5e-4f, "q2-fast L0 batched vs sequential prefill logit parity exceeded 5e-4");
    }

    // 2b. Full 40-layer end-to-end semantic logit parity (40-layer Sparse MoE INT8+Top-8 routing)
    std::vector<float> logits_batch;
    std::vector<float> logits_seq;
    st = runner->eval_next_semantic_logits(parity_tokens, /*force_sequential=*/false, logits_batch, &err);
    if (st != ORBIQ_OK) std::fprintf(stderr, "eval_next_semantic_logits(batch) err: %s\n", err.c_str());
    CHECK(st == ORBIQ_OK, "eval_next_semantic_logits(batch) failed");

    st = runner->eval_next_semantic_logits(parity_tokens, /*force_sequential=*/true, logits_seq, &err);
    if (st != ORBIQ_OK) std::fprintf(stderr, "eval_next_semantic_logits(seq) err: %s\n", err.c_str());
    CHECK(st == ORBIQ_OK, "eval_next_semantic_logits(seq) failed");

    CHECK(logits_batch.size() == 4097u && logits_seq.size() == 4097u, "semantic logit length must be 4097");
    float max_abs = 0.0f;
    double sum_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    size_t argmax_b = 0u, argmax_s = 0u;
    for (size_t i = 0u; i < logits_batch.size(); ++i) {
        CHECK(std::isfinite(logits_batch[i]) && std::isfinite(logits_seq[i]), "non-finite semantic logit");
        const float d = std::fabs(logits_batch[i] - logits_seq[i]);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
        dot += static_cast<double>(logits_batch[i]) * static_cast<double>(logits_seq[i]);
        na  += static_cast<double>(logits_batch[i]) * static_cast<double>(logits_batch[i]);
        nb  += static_cast<double>(logits_seq[i])   * static_cast<double>(logits_seq[i]);
        if (logits_batch[i] > logits_batch[argmax_b]) argmax_b = i;
        if (logits_seq[i]   > logits_seq[argmax_s])   argmax_s = i;
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    std::printf(
        "[q2-fast 40L prefill parity] tokens=%zu max_abs=%.6e mean_abs=%.6e cos=%.8f argmax_batch=%zu (%.4f) argmax_seq=%zu (%.4f)\n",
        parity_tokens.size(), max_abs, sum_abs / static_cast<double>(logits_batch.size()),
        cos_sim, argmax_b, logits_batch[argmax_b], argmax_s, logits_seq[argmax_s]
    );
    CHECK(argmax_b == argmax_s, "batched vs sequential prefill argmax mismatch");
    CHECK(cos_sim >= 0.998, "batched vs sequential prefill logit cosine < 0.998");
    CHECK(runner->peak_vram_bytes() <= kTierHMaxVramBytes, "peak VRAM exceeded 4,900 MiB after parity");

    // --- Test 3a: Input validation (empty / whitespace text rejected) ---
    {
        TtsRequest bad_req{};
        init_tts_params(bad_req.params);
        bad_req.text_utf8 = "   \t\n  ";
        PcmCollector dummy{};
        orbiq_telemetry_t tel{};
        st = runner->synthesize_tts(bad_req, collect_pcm_cb, &dummy, &tel, &err);
        CHECK(st == ORBIQ_ERR_INVALID_ARG, "blank prompt must return ORBIQ_ERR_INVALID_ARG");
    }

    // --- Test 3b: 20-Frame Deterministic English TTS (temp=0.0) ---
    std::printf("\n--- [Test 3] 20-Frame Deterministic TTS (q2-fast, temp=0.0) ---\n");
    TtsRequest tts_req{};
    tts_req.text_utf8 = "Hello, this is Orbiq Engine speaking natively from Fish Drama Three.";
    init_tts_params(tts_req.params);
    tts_req.params.temperature      = 0.0f;
    tts_req.params.max_audio_frames = 20u;
    tts_req.params.seed             = 42ULL;

    PcmCollector pcm_det{};
    orbiq_telemetry_t tel_det{};
    st = runner->synthesize_tts(tts_req, collect_pcm_cb, &pcm_det, &tel_det, &err);
    if (st != ORBIQ_OK) std::fprintf(stderr, "synthesize_tts(20-frame) err: %s\n", err.c_str());
    CHECK(st == ORBIQ_OK, "20-frame synthesize_tts failed");

    double rms_det = 0.0;
    float  peak_det = 0.0f;
    CHECK(compute_pcm_stats(pcm_det.samples, rms_det, peak_det), "non-finite or empty 20-frame PCM");
    std::printf(
        "[q2-fast 20-frame TTS] frames=%llu samples=%zu sr=%u rms=%.5f peak=%.5f "
        "prefill=%.2fms ttfa=%.2fms decode=%.2fms tok/s=%.2f rtf=%.3f "
        "cache_hits=%llu cache_misses=%llu peak_vram=%.2f MiB\n",
        static_cast<unsigned long long>(tel_det.generated_tokens),
        pcm_det.samples.size(),
        pcm_det.sample_rate,
        rms_det,
        peak_det,
        tel_det.prefill_ms,
        tel_det.ttfa_ms,
        tel_det.decode_ms,
        tel_det.tok_per_sec,
        tel_det.audio_rtf,
        static_cast<unsigned long long>(tel_det.expert_cache_hits),
        static_cast<unsigned long long>(tel_det.expert_cache_misses),
        static_cast<double>(tel_det.peak_vram_bytes) / static_cast<double>(kMiB)
    );
    CHECK(pcm_det.sample_rate == 44100u, "PCM sample_rate must be 44100");
    CHECK(tel_det.generated_tokens == 20ULL, "20-frame English TTS should generate 20 frames");
    CHECK(pcm_det.samples.size() == 20u * 2048u, "20-frame PCM must be exactly 40,960 samples");
    CHECK(rms_det > 0.005, "20-frame PCM RMS must be > 0.005 (non-silent)");
    CHECK(tel_det.expert_cache_hits > 0ULL, "expert_cache_hits must be > 0");
    CHECK(tel_det.peak_vram_bytes <= kTierHMaxVramBytes, "20-frame TTS peak VRAM exceeded 4,900 MiB");

    // --- Test 3c: Mid-stream cancellation (`pcm_cb != 0` -> `ORBIQ_ERR_CANCELLED`, 0 B VRAM leak) ---
    {
        const uint64_t vram_before_cancel = runner->vram_used_bytes();
        PcmCollector pcm_cancel{};
        pcm_cancel.cancel_after_first = true;
        orbiq_telemetry_t tel_cancel{};
        st = runner->synthesize_tts(tts_req, collect_pcm_cb, &pcm_cancel, &tel_cancel, &err);
        CHECK(st == ORBIQ_ERR_CANCELLED, "cancellation callback must return ORBIQ_ERR_CANCELLED");
        CHECK(pcm_cancel.callbacks == 1u, "cancellation should stop after first chunk callback");
        const uint64_t vram_after_cancel = runner->vram_used_bytes();
        std::printf(
            "[q2-fast cancel] callbacks=%u samples=%zu vram_before=%.2f MiB vram_after=%.2f MiB\n",
            pcm_cancel.callbacks, pcm_cancel.samples.size(),
            static_cast<double>(vram_before_cancel) / static_cast<double>(kMiB),
            static_cast<double>(vram_after_cancel) / static_cast<double>(kMiB)
        );
        CHECK(!runner->expert_cache().is_borrow_active(), "borrow should be inactive after cancel");
        CHECK(runner->expert_cache().usable_slots() == runner->expert_cache().capacity_slots(),
              "LRU usable slots must match capacity after cancel");
        CHECK(vram_after_cancel <= vram_before_cancel + (32ULL * kMiB), "unexpected VRAM growth after cancel");
        CHECK(runner->peak_vram_bytes() <= kTierHMaxVramBytes, "peak VRAM exceeded 4,900 MiB after cancel");
    }

    // --- Test 4: RefPrefixCache Speedup & Exact Parity with real user_vi_ref.wav ---
    std::printf("\n--- [Test 4] RefPrefixCache Speedup & Exact Parity (user_vi_ref.wav) ---\n");
    const uint64_t vram_before_ref = runner->vram_used_bytes();

    TtsRequest ref_req{};
    ref_req.text_utf8 = "Xin chào Việt Nam, đây là thử nghiệm giọng nói.";
    init_tts_params(ref_req.params);
    ref_req.params.temperature        = 0.0f;
    ref_req.params.max_audio_frames   = 16u;
    ref_req.params.seed               = 123ULL;
    ref_req.params.reference_wav_path = kRefWavPath;
    ref_req.params.reference_text     = "Xin chào.";

    PcmCollector pcm_ref1{};
    orbiq_telemetry_t tel_ref1{};
    st = runner->synthesize_tts(ref_req, collect_pcm_cb, &pcm_ref1, &tel_ref1, &err);
    if (st != ORBIQ_OK) std::fprintf(stderr, "synthesize_tts(ref cold) err: %s\n", err.c_str());
    CHECK(st == ORBIQ_OK, "cold reference TTS failed");

    const uint64_t vram_after_ref1 = runner->vram_used_bytes();

    PcmCollector pcm_ref2{};
    orbiq_telemetry_t tel_ref2{};
    st = runner->synthesize_tts(ref_req, collect_pcm_cb, &pcm_ref2, &tel_ref2, &err);
    if (st != ORBIQ_OK) std::fprintf(stderr, "synthesize_tts(ref warm) err: %s\n", err.c_str());
    CHECK(st == ORBIQ_OK, "warm RefPrefixCache TTS failed");

    double rms_r1 = 0.0, rms_r2 = 0.0;
    float  peak_r1 = 0.0f, peak_r2 = 0.0f;
    CHECK(compute_pcm_stats(pcm_ref1.samples, rms_r1, peak_r1), "cold ref PCM non-finite or empty");
    CHECK(compute_pcm_stats(pcm_ref2.samples, rms_r2, peak_r2), "warm ref PCM non-finite or empty");
    CHECK(pcm_ref1.samples.size() == pcm_ref2.samples.size(), "RefPrefixCache PCM sample count mismatch");

    float pcm_max_abs = 0.0f;
    for (size_t i = 0u; i < pcm_ref1.samples.size(); ++i) {
        const float d = std::fabs(pcm_ref1.samples[i] - pcm_ref2.samples[i]);
        if (d > pcm_max_abs) pcm_max_abs = d;
    }

    const double speedup = (tel_ref2.prefill_ms > 1e-6) ? (tel_ref1.prefill_ms / tel_ref2.prefill_ms) : 999.0;
    std::printf(
        "[RefPrefixCache] cold_prefill=%.2fms warm_prefill=%.2fms speedup=%.2fx "
        "frames=%llu/%llu samples=%zu rms=%.5f pcm_max_abs=%.6e "
        "vram_before=%.2f MiB vram_after=%.2f MiB peak=%.2f MiB\n",
        tel_ref1.prefill_ms,
        tel_ref2.prefill_ms,
        speedup,
        static_cast<unsigned long long>(tel_ref1.generated_tokens),
        static_cast<unsigned long long>(tel_ref2.generated_tokens),
        pcm_ref1.samples.size(),
        rms_r1,
        pcm_max_abs,
        static_cast<double>(vram_before_ref) / static_cast<double>(kMiB),
        static_cast<double>(vram_after_ref1) / static_cast<double>(kMiB),
        static_cast<double>(tel_ref2.peak_vram_bytes) / static_cast<double>(kMiB)
    );
    CHECK(rms_r1 > 0.005, "ref TTS PCM RMS must be > 0.005");
    CHECK(tel_ref2.prefill_ms < 0.5 * tel_ref1.prefill_ms, "RefPrefixCache warm prefill must be < 0.5x cold prefill");
    CHECK(pcm_max_abs <= 1e-4f, "RefPrefixCache warm vs cold PCM mismatch > 1e-4");
    CHECK(!runner->expert_cache().is_borrow_active(), "transient DacEncoder borrow remained active");
    CHECK(runner->expert_cache().usable_slots() == runner->expert_cache().capacity_slots(),
          "transient DacEncoder did not return all borrowed LRU slots");
    CHECK(vram_after_ref1 <= vram_before_ref + (32ULL * kMiB), "transient DacEncoder leaked VRAM");
    CHECK(tel_ref2.peak_vram_bytes <= kTierHMaxVramBytes, "RefPrefixCache peak VRAM exceeded 4,900 MiB");

    runner->close();
    CHECK(!runner->is_loaded(), "runner->is_loaded() should be false after close()");
    ++g_pass;
    return true;
}

bool test_q2_pro_smoke_and_parity() {
    std::printf("\n=== [Test 5] Drama3Runner q2-pro (Q2_KWT_ALU_F12 0 B LUT Auto-Detect, Parity & 16-Frame TTS) ===\n");

    if (!std::filesystem::exists(kBundleQ2Pro)) {
        std::fprintf(stderr, "[FAIL] release_drama3_q2_pro bundle missing at %s\n", kBundleQ2Pro);
        ++g_fail;
        return false;
    }

    std::unique_ptr<IModelRunner> base_runner = create_drama3_runner();
    auto* runner = dynamic_cast<Drama3Runner*>(base_runner.get());
    CHECK(runner != nullptr, "create_drama3_runner failed for q2-pro");

    orbiq_open_options_t opts{};
    init_open_opts(opts);

    std::string err;
    orbiq_status_t st = runner->load(kBundleQ2Pro, opts, &err);
    if (st != ORBIQ_OK) std::fprintf(stderr, "load(q2-pro) err: %s\n", err.c_str());
    CHECK(st == ORBIQ_OK, "Drama3Runner::load(q2-pro) failed");

    const orbiq_model_info_t info = runner->model_info();
    std::printf(
        "[q2-pro] profile=%s moe_codec=%s tensors=%llu tier=%u lru_slots=%u "
        "vram_used=%.2f MiB peak=%.2f MiB\n",
        info.release_profile,
        info.default_moe_codec,
        static_cast<unsigned long long>(info.tensor_count),
        info.active_tier,
        info.lru_slot_count,
        static_cast<double>(info.vram_used_bytes) / static_cast<double>(kMiB),
        static_cast<double>(runner->peak_vram_bytes()) / static_cast<double>(kMiB)
    );
    CHECK(std::strcmp(info.release_profile, "q2-pro") == 0, "release_profile should be q2-pro");
    CHECK(std::strcmp(info.default_moe_codec, "Q2_KWT_ALU_F12") == 0, "default_moe_codec should be Q2_KWT_ALU_F12");
    CHECK(runner->peak_vram_bytes() <= kTierHMaxVramBytes, "q2-pro load peak VRAM exceeded 4,900 MiB");

    // Batched vs sequential prefill parity on q2-pro ALU codec
    std::vector<int32_t> pro_tokens;
    {
        orbiq::tokenizer::Drama3PromptMatrix pm{};
        st = orbiq::tokenizer::Drama3PromptBuilder::build(
            runner->tokenizer(),
            "Testing Orbiq Engine zero LUT arithmetic quantization mode for exact chunked prefill parity.",
            std::span<const orbiq::tokenizer::Drama3Reference>{},
            pm,
            runner->config().semantic_start_id,
            runner->config().mtp.num_codebooks,
            2048u,
            &err
        );
        CHECK(st == ORBIQ_OK, "Drama3PromptBuilder::build failed for q2-pro parity");
        pro_tokens.resize(pm.rows);
        for (uint32_t r = 0u; r < pm.rows; ++r) {
            pro_tokens[r] = static_cast<int32_t>(pm.data[static_cast<size_t>(r) * pm.cols]);
        }
    }
    // 5a. Single-layer strict parity (`L=0` on Q2_KWT_ALU_F12 0 B LUT) <= 5e-4
    {
        std::vector<float> lb1, ls1;
        st = runner->eval_next_semantic_logits(pro_tokens, false, lb1, &err, 1u);
        CHECK(st == ORBIQ_OK, "q2-pro L0 eval_next_semantic_logits(batch) failed");
        st = runner->eval_next_semantic_logits(pro_tokens, true,  ls1, &err, 1u);
        CHECK(st == ORBIQ_OK, "q2-pro L0 eval_next_semantic_logits(seq) failed");
        float l0_max = 0.0f;
        for (size_t i = 0u; i < lb1.size(); ++i) {
            CHECK(std::isfinite(lb1[i]) && std::isfinite(ls1[i]), "q2-pro non-finite L0 logit");
            l0_max = std::max(l0_max, std::fabs(lb1[i] - ls1[i]));
        }
        std::printf("[q2-pro L0 prefill parity] tokens=%zu max_abs=%.6e\n", pro_tokens.size(), l0_max);
        CHECK(l0_max <= 5e-4f, "q2-pro L0 batched vs sequential prefill logit parity exceeded 5e-4");
    }

    // 5b. Full 40-layer end-to-end semantic logit parity on q2-pro
    std::vector<float> logits_b, logits_s;
    st = runner->eval_next_semantic_logits(pro_tokens, false, logits_b, &err);
    CHECK(st == ORBIQ_OK, "q2-pro eval_next_semantic_logits(batch) failed");
    st = runner->eval_next_semantic_logits(pro_tokens, true, logits_s, &err);
    CHECK(st == ORBIQ_OK, "q2-pro eval_next_semantic_logits(seq) failed");

    float max_abs = 0.0f;
    double sum_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    size_t argmax_b = 0u, argmax_s = 0u;
    for (size_t i = 0u; i < logits_b.size(); ++i) {
        CHECK(std::isfinite(logits_b[i]) && std::isfinite(logits_s[i]), "q2-pro non-finite logit");
        const float d = std::fabs(logits_b[i] - logits_s[i]);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
        dot += static_cast<double>(logits_b[i]) * static_cast<double>(logits_s[i]);
        na  += static_cast<double>(logits_b[i]) * static_cast<double>(logits_b[i]);
        nb  += static_cast<double>(logits_s[i]) * static_cast<double>(logits_s[i]);
        if (logits_b[i] > logits_b[argmax_b]) argmax_b = i;
        if (logits_s[i] > logits_s[argmax_s]) argmax_s = i;
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    std::printf(
        "[q2-pro 40L prefill parity] tokens=%zu max_abs=%.6e mean_abs=%.6e cos=%.8f argmax_batch=%zu (%.4f) argmax_seq=%zu (%.4f)\n",
        pro_tokens.size(), max_abs, sum_abs / static_cast<double>(logits_b.size()),
        cos_sim, argmax_b, logits_b[argmax_b], argmax_s, logits_s[argmax_s]
    );
    CHECK(argmax_b == argmax_s, "q2-pro prefill argmax mismatch");
    CHECK(cos_sim >= 0.998, "q2-pro prefill logit cosine < 0.998");

    // 5c. 20-frame GPU RAS English TTS on q2-pro (temp=0.7, top_k=30, top_p=0.8, rep_pen=1.1)
    {
        TtsRequest req{};
        req.text_utf8 = "Hello, this is Orbiq Engine speaking natively from Fish Drama Three.";
        init_tts_params(req.params);
        req.params.temperature        = 0.7f;
        req.params.top_k              = 30u;
        req.params.top_p              = 0.8f;
        req.params.repetition_penalty = 1.1f;
        req.params.max_audio_frames   = 20u;
        req.params.seed               = 42ULL;

        PcmCollector pcm{};
        orbiq_telemetry_t tel{};
        st = runner->synthesize_tts(req, collect_pcm_cb, &pcm, &tel, &err);
        if (st != ORBIQ_OK) std::fprintf(stderr, "q2-pro RAS synthesize_tts err: %s\n", err.c_str());
        CHECK(st == ORBIQ_OK, "q2-pro 20-frame RAS synthesize_tts failed");

        double rms = 0.0;
        float  peak = 0.0f;
        CHECK(compute_pcm_stats(pcm.samples, rms, peak), "q2-pro RAS PCM non-finite or empty");
        std::printf(
            "[q2-pro 20-frame RAS TTS] frames=%llu samples=%zu rms=%.5f peak=%.5f "
            "prefill=%.2fms decode=%.2fms tok/s=%.2f cache_hits=%llu peak_vram=%.2f MiB\n",
            static_cast<unsigned long long>(tel.generated_tokens),
            pcm.samples.size(),
            rms,
            peak,
            tel.prefill_ms,
            tel.decode_ms,
            tel.tok_per_sec,
            static_cast<unsigned long long>(tel.expert_cache_hits),
            static_cast<double>(tel.peak_vram_bytes) / static_cast<double>(kMiB)
        );
        CHECK(tel.generated_tokens == 20ULL, "q2-pro should generate 20 frames");
        CHECK(pcm.samples.size() == 20u * 2048u, "q2-pro PCM should be 40,960 samples");
        CHECK(rms > 0.005, "q2-pro RAS PCM RMS must be > 0.005");
        CHECK(tel.expert_cache_hits > 0ULL, "q2-pro expert_cache_hits must be > 0");
        CHECK(tel.peak_vram_bytes <= kTierHMaxVramBytes, "q2-pro peak VRAM exceeded 4,900 MiB");
    }

    // 5d. 16-frame deterministic (temp=0.0) voice-cloned Vietnamese TTS on q2-pro (user_vi_ref.wav)
    {
        TtsRequest req{};
        req.text_utf8 = "Xin chào Việt Nam, đây là thử nghiệm giọng nói.";
        init_tts_params(req.params);
        req.params.temperature        = 0.0f;
        req.params.max_audio_frames   = 16u;
        req.params.seed               = 123ULL;
        req.params.reference_wav_path = kRefWavPath;
        req.params.reference_text     = "Xin chào.";

        PcmCollector pcm{};
        orbiq_telemetry_t tel{};
        st = runner->synthesize_tts(req, collect_pcm_cb, &pcm, &tel, &err);
        if (st != ORBIQ_OK) std::fprintf(stderr, "q2-pro voice-clone err: %s\n", err.c_str());
        CHECK(st == ORBIQ_OK, "q2-pro 16-frame voice-clone synthesize_tts failed");

        double rms = 0.0;
        float  peak = 0.0f;
        CHECK(compute_pcm_stats(pcm.samples, rms, peak), "q2-pro voice-clone PCM non-finite or empty");
        std::printf(
            "[q2-pro 16-frame VI clone] frames=%llu samples=%zu rms=%.5f peak=%.5f "
            "prefill=%.2fms decode=%.2fms tok/s=%.2f cache_hits=%llu peak_vram=%.2f MiB\n",
            static_cast<unsigned long long>(tel.generated_tokens),
            pcm.samples.size(),
            rms,
            peak,
            tel.prefill_ms,
            tel.decode_ms,
            tel.tok_per_sec,
            static_cast<unsigned long long>(tel.expert_cache_hits),
            static_cast<double>(tel.peak_vram_bytes) / static_cast<double>(kMiB)
        );
        CHECK(tel.generated_tokens == 16ULL, "q2-pro VI clone should generate 16 frames");
        CHECK(pcm.samples.size() == 16u * 2048u, "q2-pro VI clone PCM should be 32,768 samples");
        CHECK(rms > 0.005, "q2-pro VI clone PCM RMS must be > 0.005");
        CHECK(tel.peak_vram_bytes <= kTierHMaxVramBytes, "q2-pro VI clone peak VRAM exceeded 4,900 MiB");
    }

    runner->close();
    ++g_pass;
    return true;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== Orbiq Engine Task 8 — Drama3Runner End-to-End GPU Test Suite ===\n");
    const bool ok1 = test_q2_fast_end_to_end();
    const bool ok2 = test_q2_pro_smoke_and_parity();

    std::printf("\n=== Summary: %d suite(s) passed, %d failure(s) ===\n", g_pass, g_fail);
    return (ok1 && ok2 && g_fail == 0) ? 0 : 1;
}
