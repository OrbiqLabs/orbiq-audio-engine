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

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(__FAST_MATH__)
#  error "C++ compilation must NOT enable -ffast-math"
#endif

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

void test_omoe_preamble_and_interfaces() {
    static_assert(sizeof(omoe_preamble_t) == 32u);
    static_assert(sizeof(orbiq::cuda::DeviceExpertSlot) == 56u);
    CHECK(std::memcmp(OMOE_MAGIC, "OMOE0001", 8u) == 0);
    CHECK(OMOE_VERSION == 1u);
    CHECK(OMOE_ALIGNMENT == 64u);
    CHECK(OMOE_FLAG_HAS_ZERO_MASK == 1u);
    CHECK(omoe_align_up(32u, 64u) == 64u);
    CHECK(omoe_align_up(64u, 64u) == 64u);
    CHECK(omoe_align_up(65u, 64u) == 128u);

    CHECK(orbiq::format::parse_omoe_codec_id("Q2_IHT_F12") == OMOE_CODEC_Q2_IHT_F12);
    CHECK(orbiq::format::parse_omoe_codec_id("Q2_IHT2") == OMOE_CODEC_Q2_IHT2);
    CHECK(orbiq::format::parse_omoe_codec_id("Q2_KWT_ALU_F12") == OMOE_CODEC_Q2_IHT_F12); // legacy v1 alias
    CHECK(orbiq::format::codec_id_to_string(OMOE_CODEC_Q2_IHT_F12) == "Q2_IHT_F12");
    CHECK(orbiq::format::parse_omoe_codec_id("Q4_KWT_L16") == OMOE_CODEC_Q4_KWT_L16);
    CHECK(orbiq::format::parse_omoe_codec_id("RAW") == OMOE_CODEC_RAW);
    CHECK(orbiq::format::parse_omoe_dtype("bfloat16") == OMOE_DTYPE_BFLOAT16);
    CHECK(orbiq::format::dtype_element_bytes(OMOE_DTYPE_FLOAT16) == 2u);
    CHECK(orbiq::format::dtype_element_bytes(OMOE_DTYPE_FLOAT32) == 4u);
}

void test_sha256() {
    using orbiq::core::Sha256;
    CHECK(Sha256::hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(Sha256::hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(Sha256::hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    // Streaming update equivalence across chunk boundaries.
    Sha256 s;
    s.update("abcdbcdecdefdefg");
    s.update("efghfghighijhijkijkl");
    s.update("jklmklmnlmnomnopnopq");
    CHECK(s.finalize_hex() ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    // Verify exact `.omoe` v1 L0 gate RHT seed against real `model.omoe` (`6741819538770190798`).
    CHECK(orbiq::format::make_rht_seed(0u, "gate") == 6741819538770190798ULL);
}

void test_crc32() {
    using orbiq::core::crc32_ieee;
    CHECK(crc32_ieee("") == 0x00000000u);
    CHECK(crc32_ieee("123456789") == 0xCBF43926u);
    const std::string_view part1 = "1234";
    const std::string_view part2 = "56789";
    uint32_t c = orbiq::core::crc32_ieee_update(
        0u, reinterpret_cast<const uint8_t*>(part1.data()), part1.size());
    c = orbiq::core::crc32_ieee_update(
        c, reinterpret_cast<const uint8_t*>(part2.data()), part2.size());
    CHECK(c == 0xCBF43926u);
}

void test_json_reader() {
    using orbiq::core::JsonValue;

    // Nested JSON with UTF-8 Vietnamese (both raw UTF-8 and \uXXXX escapes),
    // surrogate pairs, negative numbers, floats, and uint64 > INT64_MAX.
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
    CHECK(JsonValue::parse(sample, root, &err));
    CHECK(root.is_object());
    CHECK(root.find("vi_raw") &&
          root.find("vi_raw")->as_string() == "Xin chào thế giới tiếng Việt!");
    // "Tiếng Việt 😀" in UTF-8:
    CHECK(root.find("vi_esc") &&
          root.find("vi_esc")->as_string() == "Ti\xE1\xBA\xBFng Vi\xE1\xBB\x87t \xF0\x9F\x98\x80");
    CHECK(root.find("seed_hi") &&
          root.find("seed_hi")->as_uint64() == 18446744073709551615ULL);
    CHECK(root.find("neg") && root.find("neg")->as_int() == -42);
    CHECK(root.find("eps") && std::abs(root.find("eps")->as_double() - 1e-6) < 1e-12);
    CHECK(root.find("flag") && root.find("flag")->as_bool() == true);
    CHECK(root.find("none") && root.find("none")->is_null());

    const JsonValue* nested = root.find("nested");
    CHECK(nested && nested->is_object());
    const JsonValue* arr = nested ? nested->find("arr") : nullptr;
    CHECK(arr && arr->is_array() && arr->size() == 3u);
    if (arr && arr->size() == 3u) {
        const JsonValue* k = arr->as_array()[2].find("k");
        CHECK(k && k->as_string() == "<|speaker:0|>");
    }

    // Malformed JSON must fail cleanly.
    JsonValue bad;
    CHECK(!JsonValue::parse("{\"unterminated\": [1, 2", bad, &err));
    CHECK(!JsonValue::parse("{\"trailing\": 1} extra", bad, &err));
}

void test_wav_io_roundtrip_and_resample() {
    using orbiq::core::WavInfo;
    using orbiq::core::WavIo;

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "orbiq_engine_test_core";
    std::filesystem::create_directories(tmp_dir);

    // 1. PCM16 44.1 kHz mono roundtrip.
    constexpr size_t kN = 4410u; // 0.1 s
    std::vector<float> sine(kN);
    for (size_t i = 0u; i < kN; ++i) {
        sine[i] = 0.5f * std::sin(2.0f * 3.14159265358979323846f * 440.0f *
                                  static_cast<float>(i) / 44100.0f);
    }

    const std::string p16 = (tmp_dir / "test_pcm16.wav").string();
    std::string err;
    CHECK(WavIo::write_pcm16(p16, sine, 44100u, &err) == ORBIQ_OK);

    std::vector<float> read_p16;
    WavInfo info16{};
    CHECK(WavIo::read_mono_44k1(p16, read_p16, &info16, &err) == ORBIQ_OK);
    CHECK(info16.sample_rate == 44100u && info16.channels == 1u && info16.bits_per_sample == 16u);
    CHECK(read_p16.size() == kN);
    float max_diff16 = 0.0f;
    for (size_t i = 0u; i < std::min(kN, read_p16.size()); ++i) {
        max_diff16 = std::max(max_diff16, std::abs(read_p16[i] - sine[i]));
    }
    CHECK(max_diff16 < 1e-4f);

    // 2. Float32 44.1 kHz mono roundtrip.
    const std::string pf32 = (tmp_dir / "test_f32.wav").string();
    CHECK(WavIo::write_float32(pf32, sine, 44100u, &err) == ORBIQ_OK);
    std::vector<float> read_f32;
    WavInfo info32{};
    CHECK(WavIo::read_mono_44k1(pf32, read_f32, &info32, &err) == ORBIQ_OK);
    CHECK(info32.audio_format == 3u && info32.bits_per_sample == 32u);
    CHECK(read_f32.size() == kN);
    float max_diff32 = 0.0f;
    for (size_t i = 0u; i < std::min(kN, read_f32.size()); ++i) {
        max_diff32 = std::max(max_diff32, std::abs(read_f32[i] - sine[i]));
    }
    CHECK(max_diff32 < 1e-6f);

    // 3. Stereo 16 kHz PCM16 -> mono 44.1 kHz resample check.
    constexpr uint32_t kSrcRate = 16000u;
    constexpr size_t kSrcFrames = 1600u; // 0.1 s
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
    push_u16(1u); // PCM
    push_u16(2u); // Stereo
    push_u32(kSrcRate);
    push_u32(kSrcRate * 4u);
    push_u16(4u);
    push_u16(16u);
    stereo_wav.insert(stereo_wav.end(), {'d', 'a', 't', 'a'});
    push_u32(data_bytes);
    for (size_t i = 0u; i < kSrcFrames; ++i) {
        const float s = 0.6f * std::sin(2.0f * 3.14159265358979323846f * 440.0f *
                                        static_cast<float>(i) / static_cast<float>(kSrcRate));
        // Left = 1.0*s, Right = 0.2*s => mono average = 0.6*s (amplitude 0.36)
        const int16_t l = static_cast<int16_t>(std::lrint(s * 32767.0f));
        const int16_t r = static_cast<int16_t>(std::lrint(0.2f * s * 32767.0f));
        push_u16(static_cast<uint16_t>(l));
        push_u16(static_cast<uint16_t>(r));
    }

    std::vector<float> resampled;
    WavInfo info_st{};
    CHECK(WavIo::read_mono_44k1(stereo_wav, resampled, &info_st, &err) == ORBIQ_OK);
    CHECK(info_st.sample_rate == 16000u && info_st.channels == 2u);
    CHECK(resampled.size() == 4410u);
    // Check interior samples away from edge transient match expected 440 Hz sine (amp 0.36).
    float max_resamp_err = 0.0f;
    for (size_t i = 400u; i + 400u < resampled.size(); ++i) {
        const float expected = 0.36f * std::sin(2.0f * 3.14159265358979323846f * 440.0f *
                                                static_cast<float>(i) / 44100.0f);
        max_resamp_err = std::max(max_resamp_err, std::abs(resampled[i] - expected));
    }
    CHECK(max_resamp_err < 2e-3f);

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

void test_mmap_file() {
    using orbiq::core::MmapFile;

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "orbiq_engine_test_mmap";
    std::filesystem::create_directories(tmp_dir);
    const std::string p = (tmp_dir / "sample.bin").string();
    const std::string payload = "OMOE0001_hello_mmap_world_123456";
    {
        std::ofstream ofs(p, std::ios::binary);
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }

    MmapFile mf;
    std::string err;
    CHECK(MmapFile::open_readonly(p, mf, &err) == ORBIQ_OK);
    CHECK(mf.is_open());
    CHECK(mf.size() == payload.size());
    CHECK(std::memcmp(mf.data(), payload.data(), payload.size()) == 0);

    auto s_ok = mf.slice(9u, 5u);
    CHECK(s_ok.size() == 5u && std::memcmp(s_ok.data(), "hello", 5u) == 0);

    // Out-of-bounds & uint64 overflow checks must return empty span without crashing.
    CHECK(mf.slice(payload.size(), 1u).empty());
    CHECK(mf.slice(10u, payload.size()).empty());
    CHECK(mf.slice(UINT64_MAX - 4u, 16u).empty());

    // Move semantics.
    MmapFile mf2 = std::move(mf);
    CHECK(!mf.is_open());
    CHECK(mf2.is_open() && mf2.size() == payload.size());
    mf2.close();
    CHECK(!mf2.is_open());

    // Missing file returns ORBIQ_ERR_IO.
    MmapFile missing;
    CHECK(MmapFile::open_readonly((tmp_dir / "does_not_exist.bin").string(), missing, &err) ==
          ORBIQ_ERR_IO);
    CHECK(!missing.is_open());

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

} // namespace

int main() {
    test_omoe_preamble_and_interfaces();
    test_sha256();
    test_crc32();
    test_json_reader();
    test_wav_io_roundtrip_and_resample();
    test_mmap_file();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d assertions failed in test_core_utils\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_core_utils (all assertions green)\n");
    return 0;
}
