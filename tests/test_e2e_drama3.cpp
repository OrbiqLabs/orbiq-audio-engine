#include "core/wav_io.h"
#include "orbiq/engine.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kTierHMaxVramBytes = 4900ULL * kMiB;

const char* kBundleQ2Fast = "E:\\orbiq-moe-builds\\release_drama3_q2_fast";
const char* kBundleQ2Pro  = "E:\\orbiq-moe-builds\\release_drama3_q2_pro";
const char* kRefWavPath   = "D:\\Work\\speech-engine\\eval_out_v02\\user_vi_ref.wav";

// Verbatim transcript of `D:\Work\speech-engine\eval_out_v02\user_vi_ref.wav` (`user_vi_ref.txt`).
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

bool run_tts_case(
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
    params.temperature        = 0.0f;
    params.top_p              = 1.0f;
    params.top_k              = 0u;
    params.repetition_penalty = 1.0f;
    params.max_audio_frames   = max_frames;
    params.seed               = seed;
    params.reference_wav_path = ref_wav_or_null;
    params.reference_text     = ref_text_or_null;

    PcmCapture cap{};
    orbiq_telemetry_t tel{};
    tel.struct_size = sizeof(orbiq_telemetry_t);

    const orbiq_status_t st = orbiq_engine_synthesize_tts(
        engine,
        prompt_utf8,
        std::strlen(prompt_utf8),
        &params,
        on_pcm_cb,
        &cap,
        &tel
    );
    if (st != ORBIQ_OK) {
        std::fprintf(stderr, "[%s] synthesize_tts failed (%d): %s\n",
                     label, static_cast<int>(st), orbiq_engine_last_error(engine));
    }
    CHECK(st == ORBIQ_OK, "orbiq_engine_synthesize_tts failed");
    CHECK(cap.sample_rate == 44100u, "sample_rate must be 44100 Hz");
    CHECK(!cap.samples.empty(), "PCM sample buffer must be non-empty");
    CHECK((cap.samples.size() % 2048u) == 0u, "PCM samples must be a multiple of DAC hop (2048)");

    double rms = 0.0;
    float  peak = 0.0f;
    CHECK(compute_pcm_stats(cap.samples, rms, peak), "PCM contains non-finite values");

    const uint64_t total_lookups = tel.expert_cache_hits + tel.expert_cache_misses;
    const double hit_pct = (total_lookups > 0ULL)
        ? (100.0 * static_cast<double>(tel.expert_cache_hits) / static_cast<double>(total_lookups))
        : 0.0;

    std::printf(
        "[%s] frames=%llu samples=%zu (%.2fs @ %u Hz) rms=%.5f peak=%.5f "
        "prefill=%.1fms ttfa=%.1fms decode=%.1fms (%.2f tok/s, rtf=%.3f) "
        "cache_hits=%llu (%.1f%%) peak_vram=%.2f MiB\n",
        label,
        static_cast<unsigned long long>(tel.generated_tokens),
        cap.samples.size(),
        static_cast<double>(cap.samples.size()) / 44100.0,
        cap.sample_rate,
        rms,
        peak,
        tel.prefill_ms,
        tel.ttfa_ms,
        tel.decode_ms,
        tel.tok_per_sec,
        tel.audio_rtf,
        static_cast<unsigned long long>(tel.expert_cache_hits),
        hit_pct,
        static_cast<double>(tel.peak_vram_bytes) / static_cast<double>(kMiB)
    );

    CHECK(rms > 0.005, "PCM RMS must be > 0.005 (non-silent speech)");
    CHECK(tel.expert_cache_hits > 0ULL, "expert_cache_hits must be > 0 on Tier H");
    CHECK(tel.peak_vram_bytes <= kTierHMaxVramBytes, "peak_vram_bytes exceeded 4,900 MiB Tier H cap");

    // Verify PCM16 RIFF WAV serialization round-trip produces valid 44.1 kHz header
    std::vector<uint8_t> wav_bytes;
    std::string wav_err;
    CHECK(orbiq::core::WavIo::encode_pcm16_bytes(
              cap.samples, cap.sample_rate, wav_bytes, &wav_err) == ORBIQ_OK,
          "WavIo::encode_pcm16_bytes failed");
    CHECK(wav_bytes.size() == 44u + cap.samples.size() * 2u, "Unexpected WAV byte size");
    CHECK(std::memcmp(wav_bytes.data(), "RIFF", 4u) == 0 &&
          std::memcmp(wav_bytes.data() + 8u, "WAVE", 4u) == 0,
          "Invalid RIFF/WAVE header");

    return true;
}

bool test_q2_fast_dual_cases() {
    std::printf("\n=== [E2E 1/2] release_drama3_q2_fast (Q2_KWT_V4_W3) via C11 ABI ===\n");
    CHECK(std::filesystem::exists(kBundleQ2Fast), "release_drama3_q2_fast bundle missing");
    CHECK(std::filesystem::exists(kRefWavPath), "user_vi_ref.wav missing");

    orbiq_open_options_t opts{};
    orbiq_open_options_default(&opts);
    opts.tier = ORBIQ_TIER_AUTO;

    orbiq_engine_t* engine = nullptr;
    const orbiq_status_t open_st = orbiq_engine_open(kBundleQ2Fast, &opts, &engine);
    if (open_st != ORBIQ_OK) {
        std::fprintf(stderr, "orbiq_engine_open(q2-fast) failed: %s\n", orbiq_last_error());
    }
    CHECK(open_st == ORBIQ_OK && engine != nullptr, "Failed opening q2-fast engine");

    orbiq_model_info_t info{};
    info.struct_size = sizeof(orbiq_model_info_t);
    CHECK(orbiq_engine_inspect(engine, &info) == ORBIQ_OK, "inspect q2-fast failed");
    CHECK(info.tensor_count == 31525ULL, "q2-fast tensor_count must be 31525");
    CHECK(std::strcmp(info.default_moe_codec, "Q2_KWT_V4_W3") == 0, "expected Q2_KWT_V4_W3");
    CHECK(info.codec_table_count == 2u, "q2-fast must carry 2 universal LUT tables");

    const bool ok_en = run_tts_case(
        engine, "q2-fast EN", kPromptEn, nullptr, nullptr, 24u, 42ULL);
    const bool ok_vi = ok_en && run_tts_case(
        engine, "q2-fast VI clone", kPromptVi, kRefWavPath, kRefViText, 24u, 101ULL);

    orbiq_engine_close(engine);
    if (!ok_en || !ok_vi) return false;
    ++g_pass;
    return true;
}

bool test_q2_pro_vi_clone() {
    std::printf("\n=== [E2E 2/2] release_drama3_q2_pro (Q2_KWT_ALU_F12 0 B LUT) via C11 ABI ===\n");
    CHECK(std::filesystem::exists(kBundleQ2Pro), "release_drama3_q2_pro bundle missing");
    CHECK(std::filesystem::exists(kRefWavPath), "user_vi_ref.wav missing");

    orbiq_open_options_t opts{};
    orbiq_open_options_default(&opts);
    opts.tier = ORBIQ_TIER_AUTO;

    orbiq_engine_t* engine = nullptr;
    const orbiq_status_t open_st = orbiq_engine_open(kBundleQ2Pro, &opts, &engine);
    if (open_st != ORBIQ_OK) {
        std::fprintf(stderr, "orbiq_engine_open(q2-pro) failed: %s\n", orbiq_last_error());
    }
    CHECK(open_st == ORBIQ_OK && engine != nullptr, "Failed opening q2-pro engine");

    orbiq_model_info_t info{};
    info.struct_size = sizeof(orbiq_model_info_t);
    CHECK(orbiq_engine_inspect(engine, &info) == ORBIQ_OK, "inspect q2-pro failed");
    CHECK(info.tensor_count == 31525ULL, "q2-pro tensor_count must be 31525");
    CHECK(std::strcmp(info.default_moe_codec, "Q2_KWT_ALU_F12") == 0, "expected Q2_KWT_ALU_F12");

    const bool ok_vi = run_tts_case(
        engine, "q2-pro VI clone", kPromptVi, kRefWavPath, kRefViText, 24u, 101ULL);

    orbiq_engine_close(engine);
    if (!ok_vi) return false;
    ++g_pass;
    return true;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (!test_q2_fast_dual_cases()) return 1;
    if (!test_q2_pro_vi_clone()) return 1;

    if (g_fail != 0) {
        std::fprintf(stderr, "FAIL: test_e2e_drama3 (%d failures)\n", g_fail);
        return 1;
    }
    std::printf(
        "\nPASS: test_e2e_drama3 (G4-E2E-DRAMA3 green: %d suites — q2-fast EN + q2-fast VI clone + q2-pro 0B-LUT VI clone <= 4900 MiB)\n",
        g_pass
    );
    return 0;
}
