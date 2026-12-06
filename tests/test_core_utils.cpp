#include "audio/audio_codec.h"
#include "backend/cuda/codec_backend.h"
#include "core/crc32.h"
#include "core/json_reader.h"
#include "core/mmap_file.h"
#include "core/sha256.h"
#include "core/wav_io.h"
#include "format/weight_store.h"
#include "models/model_runner.h"
#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"
#include "tests/common/synthetic_fixtures.h"
#include "tests/common/test_env.h"
#include "tests/common/test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__FAST_MATH__)
#  error "C++ compilation must NOT enable -ffast-math"
#endif

ORBIQ_TEST(CoreUtils, OmoePreambleAndInterfaces) {
    static_assert(sizeof(omoe_preamble_t) == 32u);
    static_assert(sizeof(orbiq::cuda::DeviceExpertSlot) == 56u);
    EXPECT_EQ(std::memcmp(OMOE_MAGIC, "OMOE0001", 8u), 0);
    EXPECT_EQ(OMOE_VERSION, 1u);
    EXPECT_EQ(OMOE_ALIGNMENT, 64u);
    EXPECT_EQ(OMOE_FLAG_HAS_ZERO_MASK, 1u);
    EXPECT_EQ(omoe_align_up(32u, 64u), 64u);
    EXPECT_EQ(omoe_align_up(64u, 64u), 64u);
    EXPECT_EQ(omoe_align_up(65u, 64u), 128u);

    EXPECT_EQ(orbiq::format::parse_omoe_codec_id("Q2_IHT_F12"), OMOE_CODEC_Q2_IHT_F12);
    EXPECT_EQ(orbiq::format::parse_omoe_codec_id("Q2_KWT_ALU_F12"), OMOE_CODEC_Q2_IHT_F12);
    EXPECT_EQ(orbiq::format::codec_id_to_string(OMOE_CODEC_Q2_IHT_F12), std::string_view("Q2_IHT_F12"));
    EXPECT_EQ(orbiq::format::parse_omoe_codec_id("Q4_KWT_L16"), OMOE_CODEC_Q4_KWT_L16);
    EXPECT_EQ(orbiq::format::parse_omoe_codec_id("RAW"), OMOE_CODEC_RAW);
    EXPECT_EQ(orbiq::format::parse_omoe_dtype("bfloat16"), OMOE_DTYPE_BFLOAT16);
    EXPECT_EQ(orbiq::format::dtype_element_bytes(OMOE_DTYPE_FLOAT16), 2u);
    EXPECT_EQ(orbiq::format::dtype_element_bytes(OMOE_DTYPE_FLOAT32), 4u);
}

ORBIQ_TEST(CoreUtils, Sha256AndRhtSeed) {
    using orbiq::core::Sha256;
    EXPECT_EQ(Sha256::hex(""),
              std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    EXPECT_EQ(Sha256::hex("abc"),
              std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    EXPECT_EQ(Sha256::hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
              std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));

    Sha256 s;
    s.update("abcdbcdecdefdefg");
    s.update("efghfghighijhijkijkl");
    s.update("jklmklmnlmnomnopnopq");
    EXPECT_EQ(s.finalize_hex(),
              std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));

    EXPECT_EQ(orbiq::format::make_rht_seed(0u, "gate"), 6741819538770190798ULL);
}

ORBIQ_TEST(CoreUtils, Crc32) {
    using orbiq::core::crc32_ieee;
    EXPECT_EQ(crc32_ieee(""), 0x00000000u);
    EXPECT_EQ(crc32_ieee("123456789"), 0xCBF43926u);
    const std::string_view part1 = "1234";
    const std::string_view part2 = "56789";
    uint32_t c = orbiq::core::crc32_ieee_update(
        0u, reinterpret_cast<const uint8_t*>(part1.data()), part1.size());
    c = orbiq::core::crc32_ieee_update(
        c, reinterpret_cast<const uint8_t*>(part2.data()), part2.size());
    EXPECT_EQ(c, 0xCBF43926u);
}

ORBIQ_TEST(CoreUtils, JsonReaderUtf8AndMalformed) {
    using orbiq::core::JsonValue;
    const std::string sample =
        "{"
        "  \"vi_raw\": \"Xin chào thế giới tiếng Việt!\","
        "  \"vi_esc\": \"Ti\\u1ebfng Vi\\u1ec7t \\uD83D\\uDE00\","
        "  \"seed_hi\": 18446744073709551615,"
        "  \"neg\": -42,"
        "  \"eps\": 1e-06,"
        "  \"flag\": true,"
        "  \"none\": null,"
        "  \"nested\": {\"arr\": [1, 2, {\"k\": \"<|speaker:0|>\"}]}"
        "}";

    JsonValue root;
    std::string err;
    REQUIRE_TRUE(JsonValue::parse(sample, root, &err));
    REQUIRE_TRUE(root.is_object());
    EXPECT_EQ(root.find("vi_raw")->as_string(), std::string("Xin chào thế giới tiếng Việt!"));
    EXPECT_EQ(root.find("vi_esc")->as_string(),
              std::string("Ti\xE1\xBA\xBFng Vi\xE1\xBB\x87t \xF0\x9F\x98\x80"));
    EXPECT_EQ(root.find("seed_hi")->as_uint64(), 18446744073709551615ULL);
    EXPECT_EQ(root.find("neg")->as_int(), -42);
    EXPECT_NEAR(root.find("eps")->as_double(), 1e-6, 1e-12);
    EXPECT_TRUE(root.find("flag")->as_bool());
    EXPECT_TRUE(root.find("none")->is_null());

    const JsonValue* nested = root.find("nested");
    REQUIRE_TRUE(nested && nested->is_object());
    const JsonValue* arr = nested->find("arr");
    REQUIRE_TRUE(arr && arr->is_array() && arr->size() == 3u);
    EXPECT_EQ(arr->as_array()[2].find("k")->as_string(), std::string("<|speaker:0|>"));

    JsonValue bad;
    EXPECT_FALSE(JsonValue::parse("{\"unterminated\": [1, 2", bad, &err));
    EXPECT_FALSE(JsonValue::parse("{\"trailing\": 1} extra", bad, &err));

    // JsonCursor::skip_value must use an explicit bracket stack (reject mismatched brackets).
    {
        orbiq::core::JsonCursor c1("[1, 2}");
        EXPECT_FALSE(c1.skip_value(&err));
        orbiq::core::JsonCursor c2("{\"a\": [1, 2}}");
        EXPECT_FALSE(c2.skip_value(&err));
        orbiq::core::JsonCursor c3("{\"a\": 1]");
        EXPECT_FALSE(c3.skip_value(&err));
        orbiq::core::JsonCursor c4("{\"a\": [1, {\"b\": [2, 3]}]}");
        EXPECT_TRUE(c4.skip_value(&err));
        EXPECT_TRUE(c4.eof());
    }
}

ORBIQ_TEST(CoreUtils, WavIoRoundtripAndResample) {
    using orbiq::core::WavInfo;
    using orbiq::core::WavIo;

    orbiq::test::TempDir tmp("core_wav");

    constexpr size_t kN = 4410u;
    std::vector<float> sine(kN);
    for (size_t i = 0u; i < kN; ++i) {
        sine[i] = 0.5f * std::sin(2.0f * 3.14159265358979323846f * 440.0f *
                                  static_cast<float>(i) / 44100.0f);
    }

    const std::string p16 = tmp.file("test_pcm16.wav");
    std::string err;
    REQUIRE_EQ(WavIo::write_pcm16(p16, sine, 44100u, &err), ORBIQ_OK);

    std::vector<float> read_p16;
    WavInfo info16{};
    REQUIRE_EQ(WavIo::read_mono_44k1(p16, read_p16, &info16, &err), ORBIQ_OK);
    EXPECT_EQ(info16.sample_rate, 44100u);
    EXPECT_EQ(info16.channels, 1u);
    EXPECT_EQ(info16.bits_per_sample, 16u);
    REQUIRE_EQ(read_p16.size(), kN);
    float max_diff16 = 0.0f;
    for (size_t i = 0u; i < kN; ++i) {
        max_diff16 = std::max(max_diff16, std::abs(read_p16[i] - sine[i]));
    }
    EXPECT_LT(max_diff16, 1e-4f);

    const std::string pf32 = tmp.file("test_f32.wav");
    REQUIRE_EQ(WavIo::write_float32(pf32, sine, 44100u, &err), ORBIQ_OK);
    std::vector<float> read_f32;
    WavInfo info32{};
    REQUIRE_EQ(WavIo::read_mono_44k1(pf32, read_f32, &info32, &err), ORBIQ_OK);
    EXPECT_EQ(info32.audio_format, 3u);
    EXPECT_EQ(info32.bits_per_sample, 32u);
    REQUIRE_EQ(read_f32.size(), kN);
    float max_diff32 = 0.0f;
    for (size_t i = 0u; i < kN; ++i) {
        max_diff32 = std::max(max_diff32, std::abs(read_f32[i] - sine[i]));
    }
    EXPECT_LT(max_diff32, 1e-6f);

    // Stereo 16 kHz PCM16 -> mono 44.1 kHz resample check.
    constexpr uint32_t kSrcRate = 16000u;
    constexpr size_t kSrcFrames = 1600u;
    std::vector<uint8_t> stereo_wav;
    auto push_u16 = [&](uint16_t v) {
        stereo_wav.push_back(static_cast<uint8_t>(v & 0xFFu));
        stereo_wav.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    };
    auto push_u32 = [&](uint32_t v) {
        stereo_wav.push_back(static_cast<uint8_t>(v & 0xFFu));
        stereo_wav.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        stereo_wav.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        stereo_wav.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    };
    const uint32_t data_bytes = static_cast<uint32_t>(kSrcFrames * 2u * 2u);
    stereo_wav.insert(stereo_wav.end(), {'R', 'I', 'F', 'F'});
    push_u32(36u + data_bytes);
    stereo_wav.insert(stereo_wav.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
    push_u32(16u);
    push_u16(1u);
    push_u16(2u);
    push_u32(kSrcRate);
    push_u32(kSrcRate * 4u);
    push_u16(4u);
    push_u16(16u);
    stereo_wav.insert(stereo_wav.end(), {'d', 'a', 't', 'a'});
    push_u32(data_bytes);
    for (size_t i = 0u; i < kSrcFrames; ++i) {
        const float s = 0.6f * std::sin(2.0f * 3.14159265358979323846f * 440.0f *
                                        static_cast<float>(i) / static_cast<float>(kSrcRate));
        const int16_t l = static_cast<int16_t>(std::lrint(s * 32767.0f));
        const int16_t r = static_cast<int16_t>(std::lrint(0.2f * s * 32767.0f));
        push_u16(static_cast<uint16_t>(l));
        push_u16(static_cast<uint16_t>(r));
    }

    std::vector<float> resampled;
    WavInfo info_st{};
    REQUIRE_EQ(WavIo::read_mono_44k1(stereo_wav, resampled, &info_st, &err), ORBIQ_OK);
    EXPECT_EQ(info_st.sample_rate, 16000u);
    EXPECT_EQ(info_st.channels, 2u);
    REQUIRE_EQ(resampled.size(), 4410u);
    float max_resamp_err = 0.0f;
    for (size_t i = 400u; i + 400u < resampled.size(); ++i) {
        const float expected = 0.36f * std::sin(2.0f * 3.14159265358979323846f * 440.0f *
                                                static_cast<float>(i) / 44100.0f);
        max_resamp_err = std::max(max_resamp_err, std::abs(resampled[i] - expected));
    }
    EXPECT_LT(max_resamp_err, 2e-3f);
}

ORBIQ_TEST(CoreUtils, WavIoHardeningBoundsFormatsAndKaiserStopband) {
    using orbiq::core::WavInfo;
    using orbiq::core::WavIo;
    using orbiq::test::SyntheticWavSpec;
    using orbiq::test::build_synthetic_wav;

    std::string err;
    std::vector<float> pcm;
    WavInfo info{};

    // 1. Sample rate out of bounds (1 Hz and 250000 Hz) must be rejected with ORBIQ_ERR_INVALID_ARG
    {
        std::vector<float> tiny(100u, 0.25f);
        SyntheticWavSpec spec_low{};
        spec_low.sample_rate = 1u;
        const auto wav_low = build_synthetic_wav(tiny, spec_low);
        EXPECT_EQ(WavIo::read_mono_44k1(wav_low, pcm, &info, &err), ORBIQ_ERR_INVALID_ARG);

        SyntheticWavSpec spec_hi{};
        spec_hi.sample_rate = 250000u;
        const auto wav_hi = build_synthetic_wav(tiny, spec_hi);
        EXPECT_EQ(WavIo::read_mono_44k1(wav_hi, pcm, &info, &err), ORBIQ_ERR_INVALID_ARG);
    }

    // 2. Duration > 60s (e.g. 61s @ 8 kHz) must be rejected with ORBIQ_ERR_INVALID_ARG
    {
        std::vector<float> long_audio(61u * 8000u, 0.0f);
        SyntheticWavSpec spec{};
        spec.sample_rate = 8000u;
        spec.bits_per_sample = 8u;
        const auto wav_long = build_synthetic_wav(long_audio, spec);
        EXPECT_EQ(WavIo::read_mono_44k1(wav_long, pcm, &info, &err), ORBIQ_ERR_INVALID_ARG);
    }

    // 3. Streaming RIFF (data_len == 0xFFFFFFFF and oversized chunk_sz > avail) must clamp cleanly to end-of-buffer
    {
        std::vector<float> tone(4410u);
        for (size_t i = 0; i < tone.size(); ++i) {
            tone[i] = 0.5f * std::sin(2.0f * 3.14159265358979323846f * 440.0f *
                                      static_cast<float>(i) / 44100.0f);
        }
        SyntheticWavSpec spec{};
        spec.sample_rate = 44100u;
        spec.streaming_riff = true;
        auto wav_stream = build_synthetic_wav(tone, spec);
        REQUIRE_EQ(WavIo::read_mono_44k1(wav_stream, pcm, &info, &err), ORBIQ_OK);
        EXPECT_EQ(pcm.size(), tone.size());

        // Overwrite the `data` chunk size (last 4 bytes before payload, offset 40) with 0x7FFFF000 > avail
        REQUIRE_GT(wav_stream.size(), 44u);
        wav_stream[40] = 0x00u;
        wav_stream[41] = 0xF0u;
        wav_stream[42] = 0xFFu;
        wav_stream[43] = 0x7Fu;
        REQUIRE_EQ(WavIo::read_mono_44k1(wav_stream, pcm, &info, &err), ORBIQ_OK);
        EXPECT_EQ(pcm.size(), tone.size());
    }

    // 4. 8-bit unsigned PCM and 64-bit IEEE float WAV must parse accurately
    {
        std::vector<float> sig(1024u);
        for (size_t i = 0; i < sig.size(); ++i) {
            sig[i] = 0.75f * std::sin(2.0f * 3.14159265358979323846f * 300.0f *
                                      static_cast<float>(i) / 44100.0f);
        }

        SyntheticWavSpec spec8{};
        spec8.sample_rate = 44100u;
        spec8.audio_format = 1u;
        spec8.bits_per_sample = 8u;
        const auto wav8 = build_synthetic_wav(sig, spec8);
        REQUIRE_EQ(WavIo::read_mono_44k1(wav8, pcm, &info, &err), ORBIQ_OK);
        REQUIRE_EQ(pcm.size(), sig.size());
        float max_e8 = 0.0f;
        for (size_t i = 0; i < sig.size(); ++i) max_e8 = std::max(max_e8, std::abs(pcm[i] - sig[i]));
        EXPECT_LT(max_e8, 0.02f);

        SyntheticWavSpec spec64{};
        spec64.sample_rate = 44100u;
        spec64.audio_format = 3u;
        spec64.bits_per_sample = 64u;
        const auto wav64 = build_synthetic_wav(sig, spec64);
        REQUIRE_EQ(WavIo::read_mono_44k1(wav64, pcm, &info, &err), ORBIQ_OK);
        REQUIRE_EQ(pcm.size(), sig.size());
        float max_e64 = 0.0f;
        for (size_t i = 0; i < sig.size(); ++i) max_e64 = std::max(max_e64, std::abs(pcm[i] - sig[i]));
        EXPECT_LT(max_e64, 1e-6f);
    }

    // 5. Polyphase Kaiser sinc resampler (48 kHz -> 44.1 kHz):
    //    - Passband 1 kHz tone: gain error < 0.05 dB
    //    - Stopband 23 kHz tone (above 22.05 kHz Nyquist): alias attenuated >= 80 dB
    {
        constexpr uint32_t kSrcRate = 48000u;
        constexpr uint32_t kDstRate = 44100u;
        constexpr size_t kN = 9600u; // 0.2s
        constexpr double kTwoPi = 6.28318530717958647692;

        std::vector<float> pass_in(kN), stop_in(kN);
        for (size_t i = 0; i < kN; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(kSrcRate);
            pass_in[i] = static_cast<float>(0.8 * std::sin(kTwoPi * 1000.0 * t));
            stop_in[i] = static_cast<float>(0.8 * std::sin(kTwoPi * 23000.0 * t));
        }

        const auto pass_out = WavIo::resample_sinc(pass_in, kSrcRate, kDstRate);
        const auto stop_out = WavIo::resample_sinc(stop_in, kSrcRate, kDstRate);
        REQUIRE_GT(pass_out.size(), 2000u);
        REQUIRE_EQ(pass_out.size(), stop_out.size());

        // Measure interior RMS (skip 512 edge samples)
        double pass_sq = 0.0, stop_sq = 0.0;
        size_t cnt = 0u;
        for (size_t i = 512u; i + 512u < pass_out.size(); ++i) {
            pass_sq += static_cast<double>(pass_out[i]) * pass_out[i];
            stop_sq += static_cast<double>(stop_out[i]) * stop_out[i];
            ++cnt;
        }
        const double expected_rms = 0.8 / std::sqrt(2.0);
        const double pass_rms = std::sqrt(pass_sq / static_cast<double>(cnt));
        const double stop_rms = std::sqrt(stop_sq / static_cast<double>(cnt));
        const double pass_gain_db = 20.0 * std::log10(std::max(pass_rms, 1e-12) / expected_rms);
        const double stop_atten_db = -20.0 * std::log10(std::max(stop_rms, 1e-12) / expected_rms);
        EXPECT_LT(std::abs(pass_gain_db), 0.05);
        EXPECT_GE(stop_atten_db, 80.0);
    }
}

ORBIQ_TEST(CoreUtils, WavIoVoiceRefPreprocess) {
    using orbiq::core::VoiceRefPreprocessOptions;
    using orbiq::core::WavIo;

    constexpr double kTwoPi = 6.28318530717958647692;

    // 1. DC offset removal + linear peak limit (1.5f -> 0.95f)
    {
        std::vector<float> buf(4096u);
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = 0.35f + 1.5f * static_cast<float>(std::sin(kTwoPi * 10.0 * static_cast<double>(i) / 4096.0));
        }
        WavIo::preprocess_voice_reference(buf);
        double mean = 0.0, peak = 0.0;
        for (float s : buf) {
            mean += static_cast<double>(s);
            peak = std::max(peak, std::abs(static_cast<double>(s)));
        }
        mean /= static_cast<double>(buf.size());
        EXPECT_LT(std::abs(mean), 1e-5);
        EXPECT_NEAR(peak, 0.95, 1e-3);
    }

    // 2. Quiet clip (-34 dBFS, ~0.02 RMS) lifted toward -20 dBFS (0.10 RMS) without clipping
    {
        // Sine amplitude 0.02828 -> RMS = 0.02 (-34 dBFS)
        std::vector<float> quiet(4096u);
        for (size_t i = 0; i < quiet.size(); ++i) {
            quiet[i] = 0.028284f * static_cast<float>(std::sin(kTwoPi * 20.0 * static_cast<double>(i) / 4096.0));
        }
        WavIo::preprocess_voice_reference(quiet);
        double sq = 0.0, peak = 0.0;
        for (float s : quiet) {
            sq += static_cast<double>(s) * s;
            peak = std::max(peak, std::abs(static_cast<double>(s)));
        }
        const double rms = std::sqrt(sq / static_cast<double>(quiet.size()));
        EXPECT_NEAR(rms, 0.10, 5e-3);
        EXPECT_LE(peak, 0.951);
    }

    // 3. Quiet clip with high crest factor: lift clamped by 0.95 / peak
    {
        std::vector<float> spiky(4096u, 0.0f);
        for (size_t i = 0; i < spiky.size(); ++i) {
            spiky[i] = 0.028f * static_cast<float>(std::sin(kTwoPi * 20.0 * static_cast<double>(i) / 4096.0));
        }
        spiky[100] = 0.45f;
        spiky[101] = -0.45f;
        WavIo::preprocess_voice_reference(spiky);
        double peak = 0.0;
        for (float s : spiky) peak = std::max(peak, std::abs(static_cast<double>(s)));
        EXPECT_NEAR(peak, 0.95, 2e-3);
    }

    // 4. Silence (-60 dBFS, ~0.001 RMS) must NOT be amplified
    {
        std::vector<float> sil(4096u);
        for (size_t i = 0; i < sil.size(); ++i) {
            sil[i] = 0.0014f * static_cast<float>(std::sin(kTwoPi * 10.0 * static_cast<double>(i) / 4096.0));
        }
        WavIo::preprocess_voice_reference(sil);
        double peak = 0.0;
        for (float s : sil) peak = std::max(peak, std::abs(static_cast<double>(s)));
        EXPECT_LT(peak, 0.002);
    }

    // 5. Hop-misaligned tail (% 2048 != 0) fades smoothly to 0.0 over last 220 samples,
    //    while hop-aligned (% 2048 == 0) is NOT faded
    {
        std::vector<float> mis(3000u);
        for (size_t i = 0; i < mis.size(); ++i) {
            mis[i] = (i % 2u == 0u) ? 0.4f : -0.4f; // zero DC, steady amplitude
        }
        WavIo::preprocess_voice_reference(mis);
        EXPECT_NEAR(std::abs(mis.back()), 0.0, 1e-5);
        EXPECT_GT(std::abs(mis[2000u]), 0.35);

        std::vector<float> aligned(4096u);
        for (size_t i = 0; i < aligned.size(); ++i) {
            aligned[i] = (i % 2u == 0u) ? 0.4f : -0.4f;
        }
        WavIo::preprocess_voice_reference(aligned);
        EXPECT_NEAR(std::abs(aligned.back()), 0.4, 1e-4);
    }
}

ORBIQ_TEST(CoreUtils, MmapFile) {
    using orbiq::core::MmapFile;

    orbiq::test::TempDir tmp("core_mmap");
    const std::string p = tmp.file("sample.bin");
    const std::string payload = "OMOE0001_hello_mmap_world_123456";
    {
        std::ofstream ofs(p, std::ios::binary);
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }

    MmapFile mf;
    std::string err;
    REQUIRE_EQ(MmapFile::open_readonly(p, mf, &err), ORBIQ_OK);
    EXPECT_TRUE(mf.is_open());
    EXPECT_EQ(mf.size(), payload.size());
    EXPECT_EQ(std::memcmp(mf.data(), payload.data(), payload.size()), 0);

    auto s_ok = mf.slice(9u, 5u);
    EXPECT_EQ(s_ok.size(), 5u);
    EXPECT_EQ(std::memcmp(s_ok.data(), "hello", 5u), 0);

    EXPECT_TRUE(mf.slice(payload.size(), 1u).empty());
    EXPECT_TRUE(mf.slice(10u, payload.size()).empty());
    EXPECT_TRUE(mf.slice(UINT64_MAX - 4u, 16u).empty());

    MmapFile mf2 = std::move(mf);
    EXPECT_FALSE(mf.is_open());
    EXPECT_TRUE(mf2.is_open());
    EXPECT_EQ(mf2.size(), payload.size());
    mf2.close();
    EXPECT_FALSE(mf2.is_open());

    MmapFile missing;
    EXPECT_EQ(MmapFile::open_readonly(tmp.file("does_not_exist.bin"), missing, &err), ORBIQ_ERR_IO);
    EXPECT_FALSE(missing.is_open());
}

ORBIQ_TEST_MAIN("test_core_utils")
