#include "core/wav_io.h"
#include "models/drama3/drama3_runner.h"
#include "tests/common/test_env.h"
#include "tests/common/test_harness.h"
#include "tokenizer/drama3_prompt.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace orbiq::models;

constexpr uint64_t kMiB               = 1024ULL * 1024ULL;
constexpr uint64_t kTierHMaxVramBytes = 4900ULL * kMiB;

struct ScopedEnvVar {
    std::string name;
    bool        had_old = false;
    std::string old_val;

    ScopedEnvVar(const char* var_name, const char* new_val) : name(var_name) {
        if (const char* cur = std::getenv(var_name)) {
            had_old = true;
            old_val = cur;
        }
        set_raw(new_val);
    }
    ~ScopedEnvVar() {
        set_raw(had_old ? old_val.c_str() : nullptr);
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

private:
    void set_raw(const char* v) {
#if defined(_WIN32)
        _putenv_s(name.c_str(), v ? v : "");
#else
        if (v && *v) ::setenv(name.c_str(), v, 1);
        else ::unsetenv(name.c_str());
#endif
    }
};

struct PcmCollector {
    std::vector<float> samples;
    uint32_t           sample_rate        = 0u;
    uint32_t           callbacks          = 0u;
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

bool compute_pcm_stats(const std::vector<float>& pcm, double& out_rms, float& out_peak) {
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

std::string make_bundle_spec(const orbiq::test::EnvConfig& env) {
    if (env.model_dir.empty()) return {};
    if (std::filesystem::is_regular_file(env.model_dir)) return env.model_dir;
    return env.model_dir + ":" + env.quant;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0u; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return {};
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                std::istreambuf_iterator<char>());
}

} // namespace

ORBIQ_TEST(Drama3RunnerE2E, LoadPrefillParityDeterminismCancelRasAndRefPrefixCache) {
    const auto env = orbiq::test::resolve_test_env();
    const std::string omoe_path = orbiq::test::resolve_omoe_path(env);
    if (omoe_path.empty()) {
        TEST_SKIP("ORBIQ_TEST_MODEL_DIR not set or .omoe not found");
    }
    const std::string ref_wav_path = orbiq::test::resolve_sample_file(env, "user_vi_ref.wav");
    if (ref_wav_path.empty()) {
        TEST_SKIP("ORBIQ_TEST_SAMPLES_DIR not set or user_vi_ref.wav missing");
    }
    const std::string bundle_spec = make_bundle_spec(env);

    // 1. Factory contract & load
    std::unique_ptr<IModelRunner> base_runner = create_drama3_runner();
    REQUIRE_TRUE(base_runner != nullptr);
    auto* runner = dynamic_cast<Drama3Runner*>(base_runner.get());
    REQUIRE_TRUE(runner != nullptr);

    orbiq_open_options_t opts{};
    init_open_opts(opts);
    opts.dac_chunk_frames = 8u;

    std::string err;
    REQUIRE_EQ(runner->load(bundle_spec, opts, &err), ORBIQ_OK);
    REQUIRE_TRUE(runner->is_loaded());

    const ModelCapabilities caps = runner->capabilities();
    EXPECT_TRUE(caps.supports_tts);
    EXPECT_FALSE(caps.supports_text_generation); // Honest TTS-only capability
    EXPECT_TRUE(caps.supports_voice_cloning);
    EXPECT_EQ(caps.native_sample_rate, 44100u);

    // Honest ORBIQ_ERR_UNSUPPORTED on generate_text()
    {
        TextGenRequest greq{};
        greq.prompt_utf8 = "Hello";
        greq.params.struct_size = sizeof(orbiq_gen_params_t);
        greq.params.max_new_tokens = 16u;
        greq.params.temperature = 0.7f;
        greq.params.top_p = 0.9f;
        EXPECT_EQ(runner->generate_text(greq, nullptr, nullptr, nullptr, &err),
                  ORBIQ_ERR_UNSUPPORTED);
    }

    const orbiq_model_info_t info = runner->model_info();
    std::printf(
        "[Drama3Runner %s] arch=%s recipe=%s moe_codec=%s tensors=%llu layers=%u tier=%u "
        "lru_slots=%u vram_used=%.2f MiB peak=%.2f MiB\n",
        env.quant.c_str(), info.architecture, info.recipe, info.default_moe_codec,
        static_cast<unsigned long long>(info.tensor_count), info.num_layers,
        info.active_tier, info.lru_slot_count,
        static_cast<double>(info.vram_used_bytes) / static_cast<double>(kMiB),
        static_cast<double>(runner->peak_vram_bytes()) / static_cast<double>(kMiB));

    EXPECT_EQ(info.tensor_count, 31525ULL);
    EXPECT_EQ(info.num_layers, 40u);
    EXPECT_EQ(info.hidden_size, 2048u);
    EXPECT_EQ(info.num_experts, 256u);
    EXPECT_EQ(info.top_k, 8u);
    EXPECT_EQ(info.has_audio_codec, 1u);
    EXPECT_LE(runner->peak_vram_bytes(), kTierHMaxVramBytes);
    REQUIRE_EQ(runner->verify_weights(false, &err), ORBIQ_OK);

    // 2. Batched (chunk=32) vs Sequential (chunk=1) Prefill Parity (L0 + full 40L)
    std::vector<int32_t> parity_tokens;
    {
        orbiq::tokenizer::Drama3PromptMatrix pm{};
        REQUIRE_EQ(orbiq::tokenizer::Drama3PromptBuilder::build(
                       runner->tokenizer(),
                       "Hello world! This is Orbiq Engine verifying exact batched chunk thirty two "
                       "prefill against token by token sequential prefill.",
                       std::span<const orbiq::tokenizer::Drama3Reference>{}, pm,
                       runner->config().semantic_start_id, runner->config().mtp.num_codebooks,
                       2048u, &err),
                   ORBIQ_OK);
        parity_tokens.resize(pm.rows);
        for (uint32_t r = 0u; r < pm.rows; ++r) {
            parity_tokens[r] = static_cast<int32_t>(pm.data[static_cast<size_t>(r) * pm.cols]);
        }
    }
    REQUIRE_GE(parity_tokens.size(), 46u);

    {
        std::vector<int32_t> sub46(parity_tokens.begin(), parity_tokens.begin() + 46u);
        std::vector<float> lb46, ls46;
        REQUIRE_EQ(runner->eval_next_semantic_logits(sub46, false, lb46, &err, 1u), ORBIQ_OK);
        REQUIRE_EQ(runner->eval_next_semantic_logits(sub46, true,  ls46, &err, 1u), ORBIQ_OK);
        float l0_46_max = 0.0f;
        size_t l0_argmax_b = 0u;
        for (size_t i = 0u; i < lb46.size(); ++i) {
            REQUIRE_TRUE(std::isfinite(lb46[i]) && std::isfinite(ls46[i]));
            l0_46_max = std::max(l0_46_max, std::fabs(lb46[i] - ls46[i]));
            if (lb46[i] > lb46[l0_argmax_b]) l0_argmax_b = i;
        }
        size_t l0_rank_in_seq = 0u;
        for (float v : ls46) {
            if (v > ls46[l0_argmax_b]) ++l0_rank_in_seq;
        }
        // DeltaNet ssm_state is stored in FP16: batched WY prefill keeps 32-step chunk updates
        // in FP32 registers and rounds at chunk boundaries, whereas sequential mode rounds to FP16
        // after every step (~0.018 max logit delta after lm_head projection, cos >= 0.9999).
        EXPECT_LE(l0_46_max, 2.5e-2f);
        EXPECT_GE(cosine_similarity(lb46, ls46), 0.9999);
        EXPECT_EQ(l0_rank_in_seq, 0u);
    }

    std::vector<float> logits_batch, logits_seq;
    REQUIRE_EQ(runner->eval_next_semantic_logits(parity_tokens, false, logits_batch, &err), ORBIQ_OK);
    REQUIRE_EQ(runner->eval_next_semantic_logits(parity_tokens, true,  logits_seq,   &err), ORBIQ_OK);
    REQUIRE_EQ(logits_batch.size(), 4097u);
    REQUIRE_EQ(logits_seq.size(), 4097u);

    size_t argmax_b = 0u;
    for (size_t i = 0u; i < logits_batch.size(); ++i) {
        REQUIRE_TRUE(std::isfinite(logits_batch[i]) && std::isfinite(logits_seq[i]));
        if (logits_batch[i] > logits_batch[argmax_b]) argmax_b = i;
    }
    size_t rank_in_seq = 0u;
    for (float v : logits_seq) {
        if (v > logits_seq[argmax_b]) ++rank_in_seq;
    }
    const double cos_40l = cosine_similarity(logits_batch, logits_seq);
    std::printf("[40L prefill parity] cos=%.8f rank_in_seq=%zu\n", cos_40l, rank_in_seq);
    EXPECT_LE(rank_in_seq, 2u);
    EXPECT_GE(cos_40l, 0.999);

    // 3. Input validation
    {
        TtsRequest bad_req{};
        init_tts_params(bad_req.params);
        bad_req.text_utf8 = "   \t\n  ";
        PcmCollector dummy{};
        orbiq_telemetry_t tel{};
        EXPECT_EQ(runner->synthesize_tts(bad_req, collect_pcm_cb, &dummy, &tel, &err),
                  ORBIQ_ERR_INVALID_ARG);
    }

    // 4. Two-run bit-exact determinism at `temp=0, seed=42` + seeded real-speech entropy check!
    {
        TtsRequest greedy_req{};
        greedy_req.text_utf8 = "Hello, this is Orbiq Engine determinism verification.";
        init_tts_params(greedy_req.params);
        greedy_req.params.temperature      = 0.0f;
        greedy_req.params.top_p            = 1.0f;
        greedy_req.params.top_k            = 1u;
        greedy_req.params.max_audio_frames = 16u;
        greedy_req.params.seed             = 42ULL;

        std::vector<int32_t> codes_g1, codes_g2;
        PcmCollector pcm_g1{}, pcm_g2{};
        orbiq_telemetry_t tel_g1{}, tel_g2{};
        REQUIRE_EQ(runner->synthesize_tts_with_codes(greedy_req, codes_g1, collect_pcm_cb, &pcm_g1, &tel_g1, &err),
                   ORBIQ_OK);
        REQUIRE_EQ(runner->synthesize_tts_with_codes(greedy_req, codes_g2, collect_pcm_cb, &pcm_g2, &tel_g2, &err),
                   ORBIQ_OK);
        EXPECT_GT(codes_g1.size(), 0u);
        EXPECT_EQ(codes_g1, codes_g2); // Bit-exact RVQ-code parity across 2 runs at temp=0, seed=42!
    }

    // Seeded real-speech two-run determinism + non-degenerate semantic entropy + RMS/peak bounds
    TtsRequest speech_req{};
    speech_req.text_utf8 = "Hello, this is Orbiq Engine speaking natively from Fish Drama Three.";
    init_tts_params(speech_req.params);
    speech_req.params.temperature        = 0.5f;
    speech_req.params.top_k              = 30u;
    speech_req.params.top_p              = 0.8f;
    speech_req.params.repetition_penalty = 1.05f;
    speech_req.params.max_audio_frames   = 20u;
    speech_req.params.seed               = 42ULL;

    std::vector<int32_t> codes_s1, codes_s2;
    PcmCollector pcm_s1{}, pcm_s2{};
    orbiq_telemetry_t tel_s1{}, tel_s2{};
    REQUIRE_EQ(runner->synthesize_tts_with_codes(speech_req, codes_s1, collect_pcm_cb, &pcm_s1, &tel_s1, &err),
               ORBIQ_OK);
    REQUIRE_EQ(runner->synthesize_tts_with_codes(speech_req, codes_s2, collect_pcm_cb, &pcm_s2, &tel_s2, &err),
               ORBIQ_OK);
    EXPECT_EQ(codes_s1, codes_s2); // Bit-exact seeded determinism!

    const uint32_t n_cb = runner->config().mtp.num_codebooks;
    std::set<int32_t> unique_c0;
    for (size_t i = 0u; i < codes_s1.size(); i += n_cb) {
        unique_c0.insert(codes_s1[i]);
    }
    double rms_s1 = 0.0;
    float  peak_s1 = 0.0f;
    REQUIRE_TRUE(compute_pcm_stats(pcm_s1.samples, rms_s1, peak_s1));
    std::printf("[20-frame seeded TTS] frames=%llu unique_c0=%zu rms=%.5f peak=%.5f peak_vram=%.2f MiB\n",
                static_cast<unsigned long long>(tel_s1.generated_tokens), unique_c0.size(),
                rms_s1, peak_s1, static_cast<double>(tel_s1.peak_vram_bytes) / static_cast<double>(kMiB));
    EXPECT_EQ(pcm_s1.sample_rate, 44100u);
    EXPECT_EQ(tel_s1.generated_tokens, 20ULL);
    EXPECT_GE(unique_c0.size(), 5u); // Non-degenerate semantic token entropy!
    EXPECT_GT(rms_s1, 0.005);
    EXPECT_LE(peak_s1, 1.0f);
    EXPECT_GT(tel_s1.expert_cache_hits, 0ULL);
    EXPECT_LE(tel_s1.peak_vram_bytes, kTierHMaxVramBytes);

    // 5. Mid-stream cancellation with exact 0 B live VRAM leak (both pcm_cb and atomic cancel_flag)
    {
        const uint64_t vram_before_cancel = runner->vram_used_bytes();
        PcmCollector pcm_cancel{};
        pcm_cancel.cancel_after_first = true;
        orbiq_telemetry_t tel_cancel{};
        EXPECT_EQ(runner->synthesize_tts(speech_req, collect_pcm_cb, &pcm_cancel, &tel_cancel, &err),
                  ORBIQ_ERR_CANCELLED);
        EXPECT_EQ(pcm_cancel.callbacks, 1u);
        EXPECT_FALSE(runner->expert_cache().is_borrow_active());
        EXPECT_EQ(runner->expert_cache().usable_slots(), runner->expert_cache().capacity_slots());
        EXPECT_EQ(runner->vram_used_bytes(), vram_before_cancel); // Exact 0 B leak!
        EXPECT_LE(runner->peak_vram_bytes(), kTierHMaxVramBytes);

        // Also test live std::atomic<bool> cancel_flag via synthesize_tts_cancellable() in B == 1
        struct AtomicCancelCtx {
            std::atomic<bool>* flag = nullptr;
            uint32_t           callbacks = 0u;
        };
        std::atomic<bool> cancel_flag{false};
        AtomicCancelCtx cctx{&cancel_flag, 0u};
        auto flip_flag_cb = [](const float*, size_t, uint32_t, void* ud) -> int {
            auto* c = static_cast<AtomicCancelCtx*>(ud);
            ++c->callbacks;
            c->flag->store(true, std::memory_order_release);
            return 0; // Return 0 to prove cancel_flag triggers cancellation cleanly!
        };
        orbiq_telemetry_t tel_cf{};
        EXPECT_EQ(runner->synthesize_tts_cancellable(speech_req, flip_flag_cb, &cctx, &cancel_flag, &tel_cf, &err),
                  ORBIQ_ERR_CANCELLED);
        EXPECT_EQ(cctx.callbacks, 1u);
        EXPECT_EQ(runner->vram_used_bytes(), vram_before_cancel);
        EXPECT_LE(runner->peak_vram_bytes(), kTierHMaxVramBytes);
    }

    // 6. RefPrefixCache: cold/warm via wav_path, wav_bytes, AND cache invalidation!
    {
        const uint64_t vram_before_ref = runner->vram_used_bytes();
        TtsRequest ref_req{};
        ref_req.text_utf8 = "Xin chào Việt Nam, đây là thử nghiệm giọng nói.";
        init_tts_params(ref_req.params);
        ref_req.params.temperature        = 0.5f;
        ref_req.params.top_k              = 30u;
        ref_req.params.top_p              = 0.8f;
        ref_req.params.repetition_penalty = 1.05f;
        ref_req.params.max_audio_frames   = 16u;
        ref_req.params.seed               = 123ULL;
        ref_req.params.reference_wav_path = ref_wav_path.c_str();
        ref_req.params.reference_text     = "Xin chào.";

        PcmCollector pcm_r1{}, pcm_r2{};
        orbiq_telemetry_t tel_r1{}, tel_r2{};
        REQUIRE_EQ(runner->synthesize_tts(ref_req, collect_pcm_cb, &pcm_r1, &tel_r1, &err), ORBIQ_OK);
        EXPECT_EQ(runner->vram_used_bytes(), vram_before_ref); // 0 B leak after transient DacEncoder!
        REQUIRE_EQ(runner->synthesize_tts(ref_req, collect_pcm_cb, &pcm_r2, &tel_r2, &err), ORBIQ_OK);

        double rms_r1 = 0.0;
        float  peak_r1 = 0.0f;
        REQUIRE_TRUE(compute_pcm_stats(pcm_r1.samples, rms_r1, peak_r1));
        REQUIRE_EQ(pcm_r1.samples.size(), pcm_r2.samples.size());
        float max_diff = 0.0f;
        for (size_t i = 0u; i < pcm_r1.samples.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(pcm_r1.samples[i] - pcm_r2.samples[i]));
        }
        std::printf("[RefPrefixCache path] cold=%.2fms warm=%.2fms diff=%.3e rms=%.4f peak=%.4f\n",
                    tel_r1.prefill_ms, tel_r2.prefill_ms, max_diff, rms_r1, peak_r1);
        EXPECT_GT(rms_r1, 0.005);
        EXPECT_LE(peak_r1, 1.0f);
        EXPECT_LT(tel_r2.prefill_ms, 0.5 * tel_r1.prefill_ms);
        EXPECT_LE(max_diff, 1e-4f);

        // 6b. RefPrefixCache via reference_wav_bytes (cold + warm hit)
        const std::vector<uint8_t> wav_bytes = read_file_bytes(ref_wav_path);
        REQUIRE_GT(wav_bytes.size(), 44u);
        TtsRequest bytes_req = ref_req;
        bytes_req.params.reference_wav_path  = nullptr;
        bytes_req.params.reference_wav_bytes = wav_bytes.data();
        bytes_req.params.reference_wav_len   = wav_bytes.size();

        PcmCollector pcm_b1{}, pcm_b2{};
        orbiq_telemetry_t tel_b1{}, tel_b2{};
        REQUIRE_EQ(runner->synthesize_tts(bytes_req, collect_pcm_cb, &pcm_b1, &tel_b1, &err), ORBIQ_OK);
        REQUIRE_EQ(runner->synthesize_tts(bytes_req, collect_pcm_cb, &pcm_b2, &tel_b2, &err), ORBIQ_OK);
        REQUIRE_EQ(pcm_b1.samples.size(), pcm_b2.samples.size());
        float bytes_diff = 0.0f;
        for (size_t i = 0u; i < pcm_b1.samples.size(); ++i) {
            bytes_diff = std::max(bytes_diff, std::fabs(pcm_b1.samples[i] - pcm_b2.samples[i]));
        }
        std::printf("[RefPrefixCache bytes] cold=%.2fms warm=%.2fms diff=%.3e\n",
                    tel_b1.prefill_ms, tel_b2.prefill_ms, bytes_diff);
        EXPECT_LT(tel_b2.prefill_ms, 0.5 * tel_b1.prefill_ms);
        EXPECT_LE(bytes_diff, 1e-4f);

        // 6c. Invalidation when reference_text changes (must re-run full prefix, not silently serve stale cache!)
        TtsRequest inv_req = bytes_req;
        inv_req.params.reference_text = "Khác hoàn toàn với đoạn mẫu trước đó.";
        PcmCollector pcm_inv{};
        orbiq_telemetry_t tel_inv{};
        REQUIRE_EQ(runner->synthesize_tts(inv_req, collect_pcm_cb, &pcm_inv, &tel_inv, &err), ORBIQ_OK);
        EXPECT_GT(tel_inv.prefill_ms, tel_b2.prefill_ms);
        EXPECT_LE(runner->peak_vram_bytes(), kTierHMaxVramBytes);
    }

    runner->close();
    EXPECT_FALSE(runner->is_loaded());
}

ORBIQ_TEST(Drama3RunnerE2E, Uint6VsQ4DriftAndDisableUvaFallback) {
    const auto env = orbiq::test::resolve_test_env();
    const std::string omoe_path = orbiq::test::resolve_omoe_path(env);
    if (omoe_path.empty()) {
        TEST_SKIP("ORBIQ_TEST_MODEL_DIR not set or .omoe not found");
    }
    const std::string bundle_spec = make_bundle_spec(env);

    orbiq_open_options_t opts{};
    init_open_opts(opts);
    std::string err;

    // 1. Capture 40-layer logits under default UINT6 (`U6_b256`) vs lossless `ORBIQ_DENSE_MODE=q4`
    std::vector<int32_t> tokens;
    std::vector<float> logits_u6, logits_q4;
    {
        ScopedEnvVar env_u6("ORBIQ_DENSE_MODE", "u6");
        Drama3Runner r;
        REQUIRE_EQ(r.load(bundle_spec, opts, &err), ORBIQ_OK);
        orbiq::tokenizer::Drama3PromptMatrix pm{};
        REQUIRE_EQ(orbiq::tokenizer::Drama3PromptBuilder::build(
                       r.tokenizer(), "Checking UINT6 versus Q4 multi-layer logit fidelity.",
                       std::span<const orbiq::tokenizer::Drama3Reference>{}, pm,
                       r.config().semantic_start_id, r.config().mtp.num_codebooks, 2048u, &err),
                   ORBIQ_OK);
        tokens.resize(pm.rows);
        for (uint32_t i = 0u; i < pm.rows; ++i) {
            tokens[i] = static_cast<int32_t>(pm.data[static_cast<size_t>(i) * pm.cols]);
        }
        REQUIRE_EQ(r.eval_next_semantic_logits(tokens, false, logits_u6, &err), ORBIQ_OK);
        r.close();
    }
    {
        ScopedEnvVar env_q4("ORBIQ_DENSE_MODE", "q4");
        Drama3Runner r;
        REQUIRE_EQ(r.load(bundle_spec, opts, &err), ORBIQ_OK);
        REQUIRE_EQ(r.eval_next_semantic_logits(tokens, false, logits_q4, &err), ORBIQ_OK);
        r.close();
    }
    const double cos_u6_q4 = cosine_similarity(logits_u6, logits_q4);
    std::printf("[UINT6 vs Q4 40L drift] cos=%.6f\n", cos_u6_q4);
    EXPECT_GE(cos_u6_q4, 0.99);

    // 2. Staging-DMA fallback with `ORBIQ_DISABLE_UVA=1`
    {
        ScopedEnvVar env_nouva("ORBIQ_DISABLE_UVA", "1");
        Drama3Runner r;
        REQUIRE_EQ(r.load(bundle_spec, opts, &err), ORBIQ_OK);
        EXPECT_FALSE(r.tier_plan().enable_uva_zero_copy);
        TtsRequest req{};
        req.text_utf8 = "Hello from staging DMA fallback.";
        init_tts_params(req.params);
        req.params.temperature      = 0.5f;
        req.params.top_k            = 30u;
        req.params.top_p            = 0.8f;
        req.params.max_audio_frames = 8u;
        req.params.seed             = 42ULL;
        PcmCollector pcm{};
        orbiq_telemetry_t tel{};
        REQUIRE_EQ(r.synthesize_tts(req, collect_pcm_cb, &pcm, &tel, &err), ORBIQ_OK);
        double rms = 0.0;
        float  peak = 0.0f;
        REQUIRE_TRUE(compute_pcm_stats(pcm.samples, rms, peak));
        std::printf("[ORBIQ_DISABLE_UVA=1] frames=%llu rms=%.4f peak=%.4f peak_vram=%.2f MiB\n",
                    static_cast<unsigned long long>(tel.generated_tokens), rms, peak,
                    static_cast<double>(tel.peak_vram_bytes) / static_cast<double>(kMiB));
        EXPECT_GT(rms, 0.005);
        EXPECT_LE(peak, 1.0f);
        EXPECT_LE(tel.peak_vram_bytes, kTierHMaxVramBytes);
        r.close();
    }
}

ORBIQ_TEST(Drama3RunnerE2E, ContinuousBatchingB2ParityCancelAndMultiVoiceLru) {
    const auto env = orbiq::test::resolve_test_env();
    const std::string omoe_path = orbiq::test::resolve_omoe_path(env);
    if (omoe_path.empty()) {
        TEST_SKIP("ORBIQ_TEST_MODEL_DIR not set or .omoe not found");
    }
    const std::string ref_wav_path = orbiq::test::resolve_sample_file(env, "user_vi_ref.wav");
    if (ref_wav_path.empty()) {
        TEST_SKIP("ORBIQ_TEST_SAMPLES_DIR not set or user_vi_ref.wav missing");
    }
    const std::string bundle_spec = make_bundle_spec(env);

    orbiq_open_options_t opts{};
    init_open_opts(opts);
    opts.max_batch_size = 2u;

    Drama3Runner r;
    std::string err;
    REQUIRE_EQ(r.load(bundle_spec, opts, &err), ORBIQ_OK);
    REQUIRE_TRUE(r.is_loaded());

    const ModelCapabilities caps = r.capabilities();
    EXPECT_TRUE(caps.supports_tts);
    EXPECT_TRUE(caps.supports_voice_cloning);
    EXPECT_TRUE(caps.supports_concurrent_tts);
    EXPECT_EQ(caps.max_concurrent_requests, 2u);
    EXPECT_EQ(r.tier_plan().max_batch_size, 2u);
    EXPECT_LE(r.peak_vram_bytes(), kTierHMaxVramBytes);

    const uint32_t total_pages = r.kv_pool().total_kv_pages();
    EXPECT_EQ(r.kv_pool().free_kv_pages(), total_pages);

    // 1. Baseline solo reqA (temp=0, seed=42, max_audio_frames=16)
    TtsRequest reqA{};
    reqA.text_utf8 = "Hello from concurrent batching slot A.";
    init_tts_params(reqA.params);
    reqA.params.temperature        = 0.0f;
    reqA.params.top_p              = 1.0f;
    reqA.params.top_k              = 0u;
    reqA.params.repetition_penalty = 1.0f;
    reqA.params.max_audio_frames   = 16u;
    reqA.params.seed               = 42ULL;

    std::vector<int32_t> codes_b1;
    PcmCollector pcm_solo{};
    orbiq_telemetry_t tel_solo{};
    REQUIRE_EQ(r.synthesize_tts_with_codes(reqA, codes_b1, collect_pcm_cb, &pcm_solo, &tel_solo, &err), ORBIQ_OK);
    double rms_solo = 0.0;
    float  peak_solo = 0.0f;
    REQUIRE_TRUE(compute_pcm_stats(pcm_solo.samples, rms_solo, peak_solo));
    EXPECT_GT(rms_solo, 0.005);
    EXPECT_LE(peak_solo, 1.0f);
    EXPECT_EQ(r.kv_pool().free_kv_pages(), total_pages);

    const uint64_t vram_baseline = r.vram_used_bytes();

    // 2. Concurrent B=2 cross-slot isolation proof:
    //    Pair reqA (temp=0, seed=42, 16 frames) with two completely distinct short (<= 32 tok, 1 chunk)
    //    concurrent partners reqB1 and reqB2. Verify batched_decode_steps() advances by >= 16 on each pair
    //    AND reqA produces bit-exact 160/160 codes across both pairs (zero cross-slot leakage!).
    {
        auto run_pair = [&](
            const char*           partner_text,
            float                 partner_temp,
            uint64_t              partner_seed,
            std::vector<int32_t>& out_codes_A,
            std::vector<int32_t>& out_codes_B,
            PcmCollector&         out_pcmA,
            PcmCollector&         out_pcmB,
            orbiq_telemetry_t&    out_telA,
            orbiq_telemetry_t&    out_telB,
            uint64_t&             out_batched_delta
        ) {
            TtsRequest reqB{};
            reqB.text_utf8 = partner_text;
            init_tts_params(reqB.params);
            reqB.params.temperature        = partner_temp;
            reqB.params.top_p              = 0.8f;
            reqB.params.top_k              = 30u;
            reqB.params.repetition_penalty = 1.05f;
            reqB.params.max_audio_frames   = 20u;
            reqB.params.seed               = partner_seed;

            std::string errA, errB;
            orbiq_status_t stA = ORBIQ_ERR_INTERNAL, stB = ORBIQ_ERR_INTERNAL;
            const uint64_t steps_before = r.batched_decode_steps();

            std::atomic<bool> partner_started{false};
            std::thread thB([&]() {
                partner_started.store(true, std::memory_order_release);
                stB = r.synthesize_tts_with_codes(reqB, out_codes_B, collect_pcm_cb, &out_pcmB, &out_telB, &errB);
            });
            std::thread thA([&]() {
                while (!partner_started.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                // Brief stagger ensures reqB begins prefill first so all 16 frames of reqA overlap in B=2.
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
                stA = r.synthesize_tts_with_codes(reqA, out_codes_A, collect_pcm_cb, &out_pcmA, &out_telA, &errA);
            });

            thB.join();
            thA.join();
            out_batched_delta = r.batched_decode_steps() - steps_before;

            REQUIRE_EQ(stA, ORBIQ_OK);
            REQUIRE_EQ(stB, ORBIQ_OK);
            EXPECT_EQ(out_telA.generated_tokens, 16ULL);
            EXPECT_EQ(out_telB.generated_tokens, 20ULL);

            double rmsA = 0.0, rmsB = 0.0;
            float  peakA = 0.0f, peakB = 0.0f;
            REQUIRE_TRUE(compute_pcm_stats(out_pcmA.samples, rmsA, peakA));
            REQUIRE_TRUE(compute_pcm_stats(out_pcmB.samples, rmsB, peakB));
            EXPECT_GT(rmsA, 0.005);
            EXPECT_LE(peakA, 1.0f);
            EXPECT_GT(rmsB, 0.005);
            EXPECT_LE(peakB, 1.0f);
        };

        std::vector<int32_t> codes_A_p1, codes_B_p1, codes_A_p2, codes_B_p2;
        PcmCollector pcmA1{}, pcmB1{}, pcmA2{}, pcmB2{};
        orbiq_telemetry_t telA1{}, telB1{}, telA2{}, telB2{};
        uint64_t delta_p1 = 0ULL, delta_p2 = 0ULL;

        run_pair("Alpha partner concurrent voice test.", 0.7f, 101ULL,
                 codes_A_p1, codes_B_p1, pcmA1, pcmB1, telA1, telB1, delta_p1);
        run_pair("Beta second completely distinct prompt.", 0.9f, 202ULL,
                 codes_A_p2, codes_B_p2, pcmA2, pcmB2, telA2, telB2, delta_p2);

        EXPECT_GE(r.max_observed_batch_size(), 2u);
        EXPECT_GE(delta_p1, 16ULL);
        EXPECT_GE(delta_p2, 16ULL);
        EXPECT_NE(codes_A_p1, codes_B_p1);
        EXPECT_NE(codes_A_p2, codes_B_p2);
        EXPECT_NE(codes_B_p1, codes_B_p2);
        EXPECT_EQ(codes_A_p1.size(), 16u * r.config().mtp.num_codebooks);
        EXPECT_EQ(codes_A_p1, codes_A_p2); // Bit-exact 160/160 codes across distinct B=2 partners!
        EXPECT_EQ(codes_A_p1[0], codes_b1[0]);

        double rmsA1 = 0.0;
        float  peakA1 = 0.0f;
        REQUIRE_TRUE(compute_pcm_stats(pcmA1.samples, rmsA1, peakA1));
        std::printf("[B=2 concurrent isolation] max_b=%u steps_p1=%llu steps_p2=%llu "
                    "codesA=%zu bit_exact=%d rmsA=%.4f peak_vram=%.2f MiB\n",
                    r.max_observed_batch_size(),
                    static_cast<unsigned long long>(delta_p1),
                    static_cast<unsigned long long>(delta_p2),
                    codes_A_p1.size(), (codes_A_p1 == codes_A_p2) ? 1 : 0, rmsA1,
                    static_cast<double>(r.peak_vram_bytes()) / static_cast<double>(kMiB));

        EXPECT_EQ(r.kv_pool().free_kv_pages(), total_pages);
        EXPECT_EQ(r.vram_used_bytes(), vram_baseline);
        EXPECT_LE(r.peak_vram_bytes(), kTierHMaxVramBytes);
    }

    // 3. Mid-batch per-slot cancellation isolation via live std::atomic<bool> cancel_flag
    //    (reqC sets cancel_flag on chunk 1 via synthesize_tts_cancellable, reqD finishes 24 frames cleanly)
    {
        TtsRequest reqC{};
        reqC.text_utf8 = "Cancelled slot produces sixteen frames then flips atomic cancel.";
        init_tts_params(reqC.params);
        reqC.params.temperature      = 0.5f;
        reqC.params.top_k            = 30u;
        reqC.params.top_p            = 0.8f;
        reqC.params.max_audio_frames = 48u;
        reqC.params.seed             = 77ULL;

        TtsRequest reqD{};
        reqD.text_utf8 = "Surviving slot D generates clean speech.";
        init_tts_params(reqD.params);
        reqD.params.temperature      = 0.5f;
        reqD.params.top_k            = 30u;
        reqD.params.top_p            = 0.8f;
        reqD.params.max_audio_frames = 24u;
        reqD.params.seed             = 88ULL;

        struct CancelSlotCtx {
            std::atomic<bool>* flag      = nullptr;
            uint32_t           callbacks = 0u;
        };
        std::atomic<bool> cancelC{false};
        CancelSlotCtx ctxC{&cancelC, 0u};
        auto cb_cancel_C = [](const float*, size_t, uint32_t, void* ud) -> int {
            auto* c = static_cast<CancelSlotCtx*>(ud);
            ++c->callbacks;
            c->flag->store(true, std::memory_order_release);
            return 0; // Return 0 to exercise live cancel_flag check on chunk 1!
        };

        PcmCollector pcmD{};
        orbiq_telemetry_t telC{}, telD{};
        std::string errC, errD;
        orbiq_status_t stC = ORBIQ_OK, stD = ORBIQ_ERR_INTERNAL;
        const uint64_t steps_before_cancel = r.batched_decode_steps();

        std::atomic<bool> d_started{false};
        std::thread thD([&]() {
            d_started.store(true, std::memory_order_release);
            stD = r.synthesize_tts(reqD, collect_pcm_cb, &pcmD, &telD, &errD);
        });
        std::thread thC([&]() {
            while (!d_started.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            stC = r.synthesize_tts_cancellable(reqC, cb_cancel_C, &ctxC, &cancelC, &telC, &errC);
        });

        thD.join();
        thC.join();

        const uint64_t cancel_batched_steps = r.batched_decode_steps() - steps_before_cancel;
        EXPECT_GT(cancel_batched_steps, 0ULL);
        EXPECT_EQ(stC, ORBIQ_ERR_CANCELLED);
        EXPECT_EQ(ctxC.callbacks, 1u);
        REQUIRE_EQ(stD, ORBIQ_OK);
        EXPECT_EQ(telD.generated_tokens, 24ULL);
        double rmsD = 0.0;
        float  peakD = 0.0f;
        REQUIRE_TRUE(compute_pcm_stats(pcmD.samples, rmsD, peakD));
        EXPECT_GT(rmsD, 0.005);
        EXPECT_LE(peakD, 1.0f);

        EXPECT_EQ(r.kv_pool().free_kv_pages(), total_pages);
        EXPECT_EQ(r.vram_used_bytes(), vram_baseline);
        EXPECT_LE(r.peak_vram_bytes(), kTierHMaxVramBytes);
    }

    // 4. Multi-voice LRU RefPrefixCache: Voice A -> Voice B (bytes) -> Voice A (warm hit!)
    {
        TtsRequest reqVA{};
        reqVA.text_utf8 = "Xin chào Việt Nam, thử nghiệm bộ nhớ đệm nhiều giọng.";
        init_tts_params(reqVA.params);
        reqVA.params.temperature        = 0.0f;
        reqVA.params.top_k              = 0u;
        reqVA.params.top_p              = 1.0f;
        reqVA.params.repetition_penalty = 1.0f;
        reqVA.params.max_audio_frames   = 16u;
        reqVA.params.seed               = 301ULL;
        reqVA.params.reference_wav_path = ref_wav_path.c_str();
        reqVA.params.reference_text     = "Xin chào.";

        std::vector<int32_t> codes_vA_cold, codes_vB, codes_vA_warm;
        PcmCollector pcm_vA_cold{}, pcm_vB{}, pcm_vA_warm{};
        orbiq_telemetry_t tel_vA_cold{}, tel_vB{}, tel_vA_warm{};

        REQUIRE_EQ(r.synthesize_tts_with_codes(reqVA, codes_vA_cold, collect_pcm_cb, &pcm_vA_cold, &tel_vA_cold, &err), ORBIQ_OK);
        const uint64_t hits_before = r.ref_prefix_cache().hits();

        // Build synthetic 2-second 44.1 kHz Voice B WAV in memory
        std::vector<float> synth_pcm(44100u * 2u, 0.0f);
        for (size_t i = 0u; i < synth_pcm.size(); ++i) {
            const double t = static_cast<double>(i) / 44100.0;
            synth_pcm[i] = static_cast<float>(
                0.25 * std::sin(2.0 * 3.14159265358979323846 * 220.0 * t) +
                0.12 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * t));
        }
        std::vector<uint8_t> wav_b_bytes;
        REQUIRE_EQ(orbiq::core::WavIo::encode_pcm16_bytes(synth_pcm, 44100u, wav_b_bytes, &err), ORBIQ_OK);

        TtsRequest reqVB{};
        reqVB.text_utf8 = "Testing synthetic second voice reference in LRU cache.";
        init_tts_params(reqVB.params);
        reqVB.params.temperature         = 0.5f;
        reqVB.params.top_k               = 30u;
        reqVB.params.top_p               = 0.8f;
        reqVB.params.max_audio_frames    = 12u;
        reqVB.params.seed                = 302ULL;
        reqVB.params.reference_wav_bytes = wav_b_bytes.data();
        reqVB.params.reference_wav_len   = wav_b_bytes.size();
        reqVB.params.reference_text      = "Synthetic voice B sample.";

        REQUIRE_EQ(r.synthesize_tts_with_codes(reqVB, codes_vB, collect_pcm_cb, &pcm_vB, &tel_vB, &err), ORBIQ_OK);
        double rms_vB = 0.0;
        float  peak_vB = 0.0f;
        REQUIRE_TRUE(compute_pcm_stats(pcm_vB.samples, rms_vB, peak_vB));
        EXPECT_GT(rms_vB, 0.005);

        REQUIRE_EQ(r.synthesize_tts_with_codes(reqVA, codes_vA_warm, collect_pcm_cb, &pcm_vA_warm, &tel_vA_warm, &err), ORBIQ_OK);
        REQUIRE_EQ(pcm_vA_warm.samples.size(), pcm_vA_cold.samples.size());
        float max_diff = 0.0f;
        for (size_t i = 0u; i < pcm_vA_cold.samples.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(pcm_vA_cold.samples[i] - pcm_vA_warm.samples[i]));
        }

        std::printf("[MultiVoice LRU] entries=%zu hits=%llu cold=%.2fms warm=%.2fms pcm_diff=%.3e\n",
                    r.ref_prefix_cache().size(),
                    static_cast<unsigned long long>(r.ref_prefix_cache().hits()),
                    tel_vA_cold.prefill_ms, tel_vA_warm.prefill_ms, max_diff);
        EXPECT_GE(r.ref_prefix_cache().size(), 2u);
        EXPECT_GT(r.ref_prefix_cache().hits(), hits_before);
        EXPECT_LT(tel_vA_warm.prefill_ms, 0.4 * tel_vA_cold.prefill_ms);
        EXPECT_EQ(codes_vA_warm, codes_vA_cold);
        EXPECT_LE(max_diff, 1e-4f);

        EXPECT_EQ(r.kv_pool().free_kv_pages(), total_pages);
        EXPECT_EQ(r.vram_used_bytes(), vram_baseline);
        EXPECT_LE(r.peak_vram_bytes(), kTierHMaxVramBytes);
    }

    r.close();
    EXPECT_FALSE(r.is_loaded());
}

ORBIQ_TEST_MAIN("test_drama3_runner")
