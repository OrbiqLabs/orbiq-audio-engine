#include "core/wav_io.h"
#include "orbiq/engine.h"
#include "tests/common/test_env.h"
#include "tests/common/test_harness.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kMiB               = 1024ULL * 1024ULL;
constexpr uint64_t kTierHMaxVramBytes = 4900ULL * kMiB;

// Verbatim transcript of `user_vi_ref.wav` (`user_vi_ref.txt`).
const char* kRefViText =
    "\xE1\xBB\x9E b\xE1\xBB\x99 l\xE1\xBA\xA1" "c H\xE1\xBB\x91 B\xC4\x83ng c\xC3\xB3 m\xE1\xBB\x99t lu\xE1\xBA\xADt si\xC3\xAAu d\xE1\xBB\x8B! "
    "Mu\xE1\xBB\x91n nh\xC3\xB3m l\xE1\xBB\xAD" "a l\xC3\xA0 ph\xE1\xBA\xA3i \xC4\x91\xE1\xBB\x91t \xC4\x91\xE1\xBB\x93 k\xE1\xBB\xB7 ni\xE1\xBB\x87m r\xE1\xBB\x93i qu\xC3\xAAn s\xE1\xBA\xA1" "ch n\xC3\xB3. "
    "N\xC3\xA9m m\xC3\xB3n \xC4\x91\xE1\xBB\x93 qu\xC3\xBD v\xC3\xB4 than, l\xE1\xBB\xAD" "a xanh v\xC3\xA0ng b\xC3\xB9ng l\xC3\xAAn \xE1\xBA\xA5m s\xE1\xBB\xB1" "c. "
    "C\xC3\xB2n c\xE1\xBB\xA7i r\xE1\xBB\xABng \xC4\x91\xC3\xB3ng b\xC4\x83ng h\xE1\xBA\xA3? "
    "\xC4\x90\xC3\xA1nh \xC4\x91\xC3\xA1 ki\xE1\xBB\x83u g\xC3\xAC c\xC5\xA9ng t\xE1\xBA\xAFt ng\xC3\xBAm!";

const char* kPromptEn =
    "Hello! Welcome to Orbiq Engine running Drama-3 quantized Mixture of Experts natively on CUDA.";

const char* kPromptVi =
    "Xin ch\xC3\xA0o Vi\xE1\xBB\x87t Nam! \xC4\x90\xC3\xA2y l\xC3\xA0 gi\xE1\xBB\x8Dng n\xC3\xB3i \xC4\x91\xC6\xB0\xE1\xBB\xA3" "c t\xE1\xBB\x95ng h\xE1\xBB\xA3p tr\xE1\xBB\xB1" "c ti\xE1\xBA\xBFp b\xE1\xBA\xB1ng Orbiq Engine.";

struct PcmCapture {
    std::vector<float> samples;
    uint32_t           sample_rate = 0u;
    uint32_t           callbacks   = 0u;
};

int on_pcm_cb(
    const float* pcm,
    size_t       num_samples,
    uint32_t     sample_rate,
    void*        user_data
) {
    auto* cap = static_cast<PcmCapture*>(user_data);
    ++cap->callbacks;
    if (sample_rate != 0u) cap->sample_rate = sample_rate;
    if (pcm && num_samples > 0u) {
        cap->samples.insert(cap->samples.end(), pcm, pcm + num_samples);
    }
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

std::string make_bundle_spec(const orbiq::test::EnvConfig& env) {
    if (env.model_dir.empty()) return {};
    if (std::filesystem::is_regular_file(env.model_dir)) return env.model_dir;
    return env.model_dir + ":" + env.quant;
}

void run_tts_case(
    orbiq_engine_t* engine,
    const char*     label,
    const char*     prompt_utf8,
    const char*     ref_wav_or_null,
    const char*     ref_text_or_null,
    uint32_t        max_frames,
    uint64_t        seed
) {
    orbiq_tts_params_t params{};
    orbiq_tts_params_default(&params);
    params.temperature        = 0.5f;
    params.top_p              = 0.8f;
    params.top_k              = 30u;
    params.repetition_penalty = 1.05f;
    params.max_audio_frames   = max_frames;
    params.seed               = seed;
    params.reference_wav_path = ref_wav_or_null;
    params.reference_text     = ref_text_or_null;

    PcmCapture cap{};
    orbiq_telemetry_t tel{};
    tel.struct_size = sizeof(orbiq_telemetry_t);

    const orbiq_status_t st = orbiq_engine_synthesize_tts(
        engine, prompt_utf8, std::strlen(prompt_utf8), &params, on_pcm_cb, &cap, &tel);
    REQUIRE_EQ(st, ORBIQ_OK);
    EXPECT_EQ(cap.sample_rate, 44100u);
    REQUIRE_GT(cap.samples.size(), 0u);
    EXPECT_EQ(cap.samples.size() % 2048u, 0u);

    double rms = 0.0;
    float  peak = 0.0f;
    REQUIRE_TRUE(compute_pcm_stats(cap.samples, rms, peak));

    std::printf(
        "[%s] frames=%llu samples=%zu (%.2fs @ %u Hz) rms=%.5f peak=%.5f "
        "prefill=%.1fms ttfa=%.1fms decode=%.1fms (%.2f tok/s, rtf=%.3f) peak_vram=%.2f MiB\n",
        label, static_cast<unsigned long long>(tel.generated_tokens),
        cap.samples.size(), static_cast<double>(cap.samples.size()) / 44100.0, cap.sample_rate,
        rms, peak, tel.prefill_ms, tel.ttfa_ms, tel.decode_ms, tel.tok_per_sec, tel.audio_rtf,
        static_cast<double>(tel.peak_vram_bytes) / static_cast<double>(kMiB));

    EXPECT_GT(rms, 0.005);
    EXPECT_LE(peak, 1.0f);
    EXPECT_GT(tel.expert_cache_hits, 0ULL);
    EXPECT_LE(tel.peak_vram_bytes, kTierHMaxVramBytes);

    std::vector<uint8_t> wav_bytes;
    std::string wav_err;
    REQUIRE_EQ(orbiq::core::WavIo::encode_pcm16_bytes(cap.samples, cap.sample_rate, wav_bytes, &wav_err),
               ORBIQ_OK);
    EXPECT_EQ(wav_bytes.size(), 44u + cap.samples.size() * 2u);
    EXPECT_EQ(std::memcmp(wav_bytes.data(), "RIFF", 4u), 0);
    EXPECT_EQ(std::memcmp(wav_bytes.data() + 8u, "WAVE", 4u), 0);
}

} // namespace

ORBIQ_TEST(E2EDrama3, EnglishAndVietnameseVoiceCloneViaCApi) {
    const auto env = orbiq::test::resolve_test_env();
    const std::string omoe = orbiq::test::resolve_omoe_path(env);
    if (omoe.empty()) {
        TEST_SKIP("ORBIQ_TEST_MODEL_DIR not set or .omoe not found");
    }
    const std::string ref_wav = orbiq::test::resolve_sample_file(env, "user_vi_ref.wav");
    if (ref_wav.empty()) {
        TEST_SKIP("ORBIQ_TEST_SAMPLES_DIR not set or user_vi_ref.wav missing");
    }
    const std::string bundle_spec = make_bundle_spec(env);

    orbiq_open_options_t opts{};
    orbiq_open_options_default(&opts);
    opts.tier = ORBIQ_TIER_AUTO;

    orbiq_engine_t* engine = nullptr;
    REQUIRE_EQ(orbiq_engine_open(bundle_spec.c_str(), &opts, &engine), ORBIQ_OK);
    REQUIRE_TRUE(engine != nullptr);

    struct EngineGuard {
        orbiq_engine_t* e = nullptr;
        ~EngineGuard() { if (e) orbiq_engine_close(e); }
    } eg{engine};

    orbiq_model_info_t info{};
    info.struct_size = sizeof(orbiq_model_info_t);
    REQUIRE_EQ(orbiq_engine_inspect(engine, &info), ORBIQ_OK);
    EXPECT_EQ(info.tensor_count, 31525ULL);

    run_tts_case(engine, "Drama3 EN", kPromptEn, nullptr, nullptr, 24u, 42ULL);
    run_tts_case(engine, "Drama3 VI clone", kPromptVi, ref_wav.c_str(), kRefViText, 24u, 101ULL);
}

ORBIQ_TEST_MAIN("test_e2e_drama3")
