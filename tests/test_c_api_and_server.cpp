#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <sys/time.h>
#  include <unistd.h>
#endif

#include "apps/http_server.h"
#include "core/wav_io.h"
#include "orbiq/engine.h"
#include "tests/common/test_env.h"
#include "tests/common/test_harness.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

#if defined(_WIN32)
using TestSock = SOCKET;
constexpr TestSock kTestInvalidSock = INVALID_SOCKET;
void close_test_sock(TestSock s) {
    if (s != INVALID_SOCKET) ::closesocket(s);
}
#else
using TestSock = int;
constexpr TestSock kTestInvalidSock = -1;
void close_test_sock(TestSock s) {
    if (s >= 0) ::close(s);
}
#endif

TestSock connect_localhost(uint16_t port) {
    TestSock s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == kTestInvalidSock) return kTestInvalidSock;
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(s, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_test_sock(s);
        return kTestInvalidSock;
    }
    return s;
}

bool send_str(TestSock s, std::string_view data) {
    size_t off = 0u;
    while (off < data.size()) {
#if defined(_WIN32)
        const int n = ::send(s, data.data() + off, static_cast<int>(data.size() - off), 0);
        if (n <= 0) return false;
#else
        const ssize_t n = ::send(s, data.data() + off, data.size() - off, 0);
        if (n <= 0) return false;
#endif
        off += static_cast<size_t>(n);
    }
    return true;
}

struct HttpClientResp {
    int         status_code = 0;
    std::string raw_headers;
    std::string body;
};

bool http_request(
    uint16_t         port,
    std::string_view method,
    std::string_view path,
    std::string_view body,
    HttpClientResp&  out
) {
    out = {};
    TestSock s = connect_localhost(port);
    if (s == kTestInvalidSock) return false;

    std::ostringstream req;
    req << method << ' ' << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Connection: close\r\n";
    if (!body.empty() || method == "POST") {
        req << "Content-Type: application/json; charset=utf-8\r\n"
            << "Content-Length: " << body.size() << "\r\n";
    }
    req << "\r\n" << body;
    if (!send_str(s, req.str())) {
        close_test_sock(s);
        return false;
    }

    std::string resp;
    char buf[4096];
    for (;;) {
#if defined(_WIN32)
        const int n = ::recv(s, buf, static_cast<int>(sizeof(buf)), 0);
        if (n <= 0) break;
#else
        const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
#endif
        resp.append(buf, static_cast<size_t>(n));
    }
    close_test_sock(s);

    const size_t sep = resp.find("\r\n\r\n");
    if (sep == std::string::npos) return false;
    out.raw_headers = resp.substr(0u, sep);
    out.body        = resp.substr(sep + 4u);

    const size_t sp1 = out.raw_headers.find(' ');
    if (sp1 == std::string::npos) return false;
    out.status_code = std::atoi(out.raw_headers.c_str() + sp1 + 1u);
    return true;
}

uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

std::string make_bundle_spec(const orbiq::test::EnvConfig& env) {
    if (env.model_dir.empty()) return {};
    if (std::filesystem::is_regular_file(env.model_dir)) return env.model_dir;
    return env.model_dir + ":" + env.quant;
}

} // namespace

ORBIQ_TEST(CApiAndServerE2E, OfflineInspectAndVerify) {
    const auto env = orbiq::test::resolve_test_env();
    const std::string omoe = orbiq::test::resolve_omoe_path(env);
    if (omoe.empty()) {
        TEST_SKIP("ORBIQ_TEST_MODEL_DIR not set or .omoe not found");
    }
    const std::string bundle_spec = make_bundle_spec(env);

    EXPECT_EQ(orbiq_abi_version(), ORBIQ_ABI_VERSION);
    EXPECT_EQ(std::string(orbiq_status_string(ORBIQ_ERR_CANCELLED)), std::string("ORBIQ_ERR_CANCELLED"));

    orbiq_model_info_t bad_info{};
    bad_info.struct_size = 12u;
    EXPECT_EQ(orbiq_inspect_path(bundle_spec.c_str(), &bad_info), ORBIQ_ERR_INVALID_ARG);

    orbiq_model_info_t info{};
    info.struct_size = sizeof(orbiq_model_info_t);
    EXPECT_EQ(orbiq_inspect_path("https://huggingface.co/OrbiqProject/drama-3-OMOE", &info),
              ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(orbiq_inspect_path("hf://OrbiqProject/drama-3-OMOE", &info),
              ORBIQ_ERR_INVALID_ARG);

    REQUIRE_EQ(orbiq_inspect_path(bundle_spec.c_str(), &info), ORBIQ_OK);
    EXPECT_EQ(info.tensor_count, 31525ULL);
    EXPECT_EQ(info.has_audio_codec, 1u);
    EXPECT_EQ(orbiq_verify_path(bundle_spec.c_str(), 0), ORBIQ_OK);
}

ORBIQ_TEST(CApiAndServerE2E, LiveEngineCancelZeroLeakConcurrentAndHonest501) {
    const auto env = orbiq::test::resolve_test_env();
    const std::string omoe = orbiq::test::resolve_omoe_path(env);
    if (omoe.empty()) {
        TEST_SKIP("ORBIQ_TEST_MODEL_DIR not set or .omoe not found");
    }
    const std::string bundle_spec = make_bundle_spec(env);

    orbiq_open_options_t opts{};
    orbiq_open_options_default(&opts);

    orbiq_engine_t* engine = nullptr;
    const orbiq_status_t open_st = orbiq_engine_open(bundle_spec.c_str(), &opts, &engine);
    if (open_st != ORBIQ_OK) {
        std::fprintf(stderr, "orbiq_engine_open failed (%d): %s\n", static_cast<int>(open_st), orbiq_last_error());
    }
    REQUIRE_EQ(open_st, ORBIQ_OK);
    REQUIRE_TRUE(engine != nullptr);

    struct EngineGuard {
        orbiq_engine_t* e = nullptr;
        ~EngineGuard() { if (e) orbiq_engine_close(e); }
    } eg{engine};

    orbiq_model_info_t live_info{};
    live_info.struct_size = sizeof(orbiq_model_info_t);
    REQUIRE_EQ(orbiq_engine_inspect(engine, &live_info), ORBIQ_OK);
    EXPECT_EQ(live_info.tensor_count, 31525ULL);

    orbiq_tts_params_t params{};
    orbiq_tts_params_default(&params);
    params.temperature      = 0.5f;
    params.top_k            = 30u;
    params.top_p            = 0.8f;
    params.max_audio_frames = 20u;
    params.seed             = 42ULL;

    auto noop_cb = [](const float*, size_t, uint32_t, void*) -> int { return 0; };
    EXPECT_EQ(orbiq_engine_synthesize_tts(engine, "", 0u, &params, noop_cb, nullptr, nullptr),
              ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(orbiq_engine_synthesize_tts(engine, "   \t\r\n ", 7u, &params, noop_cb, nullptr, nullptr),
              ORBIQ_ERR_INVALID_ARG);

    // Warm one short call before establishing exact engine VRAM leak baseline
    {
        orbiq_tts_params_t warm_p = params;
        warm_p.max_audio_frames = 8u;
        size_t warm_samples = 0u;
        auto count_cb = [](const float*, size_t n, uint32_t, void* ud) -> int {
            *static_cast<size_t*>(ud) += n;
            return 0;
        };
        REQUIRE_EQ(orbiq_engine_synthesize_tts(
                       engine, "Hello warm up.", 14u, &warm_p, count_cb, &warm_samples, nullptr),
                   ORBIQ_OK);
        EXPECT_GT(warm_samples, 0u);
    }

    orbiq_model_info_t info_baseline{};
    info_baseline.struct_size = sizeof(orbiq_model_info_t);
    REQUIRE_EQ(orbiq_engine_inspect(engine, &info_baseline), ORBIQ_OK);

    // 3x C11 mid-stream cancels
    const std::string long_prompt =
        "This is a deliberately longer sentence so that multiple audio chunks are generated "
        "and mid-stream cancellation is triggered cleanly on the very first streaming chunk.";
    for (int iter = 0; iter < 3; ++iter) {
        orbiq_tts_params_t cancel_p = params;
        cancel_p.max_audio_frames = 64u;
        int cb_hits = 0;
        auto cancel_cb = [](const float*, size_t, uint32_t, void* ud) -> int {
            ++(*static_cast<int*>(ud));
            return 1;
        };
        EXPECT_EQ(orbiq_engine_synthesize_tts(
                      engine, long_prompt.data(), long_prompt.size(), &cancel_p, cancel_cb, &cb_hits, nullptr),
                  ORBIQ_ERR_CANCELLED);
        EXPECT_EQ(cb_hits, 1);
    }

    orbiq_model_info_t info_after_c11{};
    info_after_c11.struct_size = sizeof(orbiq_model_info_t);
    REQUIRE_EQ(orbiq_engine_inspect(engine, &info_after_c11), ORBIQ_OK);
    // Exact 0 B engine-tracked VRAM leak via `driver_.live_alloc_bytes()`!
    EXPECT_EQ(info_after_c11.vram_used_bytes, info_baseline.vram_used_bytes);

    // Live embedded HTTP/1.1 server on ephemeral port
    orbiq::apps::HttpServerConfig scfg{};
    scfg.host                   = "127.0.0.1";
    scfg.port                   = 0u;
    scfg.stream_send_timeout_ms = 600u;
    orbiq::apps::HttpServer server(engine, scfg);
    std::string srv_err;
    REQUIRE_EQ(server.start(&srv_err), ORBIQ_OK);
    const uint16_t port = server.bound_port();
    REQUIRE_NE(port, 0u);

    // 1. /health & /v1/models & 400 validation
    {
        HttpClientResp resp;
        REQUIRE_TRUE(http_request(port, "GET", "/health", {}, resp));
        EXPECT_EQ(resp.status_code, 200);
        EXPECT_NE(resp.body.find("\"status\":\"ok\""), std::string::npos);

        REQUIRE_TRUE(http_request(port, "GET", "/v1/models", {}, resp));
        EXPECT_EQ(resp.status_code, 200);
        EXPECT_NE(resp.body.find("\"object\":\"list\""), std::string::npos);

        REQUIRE_TRUE(http_request(port, "POST", "/v1/audio/speech", "{\"input\":\"\"}", resp));
        EXPECT_EQ(resp.status_code, 400);
        REQUIRE_TRUE(http_request(port, "POST", "/v1/audio/speech",
                                  "{\"input\":\"hello\",\"voice_ref_base64\":\"SGVs=\"}", resp));
        EXPECT_EQ(resp.status_code, 400);
    }

    // 2. Concurrent HTTP: 2 concurrent WAV requests + non-blocking /health (< 50 ms) during TTS!
    {
        const std::string req_json =
            "{\"input\":\"Xin ch\xC3\xA0o Vi\xE1\xBB\x87t Nam, <|speaker:0|> gi\xE1\xBB\x8Dng n\xC3\xB3i t\xE1\xBB\xB1 nhi\xC3\xAAn.\","
            "\"response_format\":\"wav\",\"temperature\":0.5,\"top_k\":30,\"top_p\":0.8,\"max_audio_frames\":16,\"seed\":42}";
        HttpClientResp r1, r2;
        bool ok1 = false, ok2 = false;
        std::thread t1([&]() { ok1 = http_request(port, "POST", "/v1/audio/speech", req_json, r1); });
        std::thread t2([&]() { ok2 = http_request(port, "POST", "/v1/audio/speech", req_json, r2); });

        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto ht0 = std::chrono::steady_clock::now();
        HttpClientResp hresp;
        const bool hok = http_request(port, "GET", "/health", {}, hresp);
        const double h_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ht0).count();

        t1.join();
        t2.join();

        EXPECT_TRUE(hok);
        EXPECT_EQ(hresp.status_code, 200);
        EXPECT_LT(h_ms, 50.0); // Non-blocking metadata during live GPU synthesis!

        for (const auto& pair : {std::pair{ok1, &r1}, std::pair{ok2, &r2}}) {
            REQUIRE_TRUE(pair.first);
            REQUIRE_EQ(pair.second->status_code, 200);
            REQUIRE_GT(pair.second->body.size(), 44u);
            const auto* b = reinterpret_cast<const uint8_t*>(pair.second->body.data());
            EXPECT_EQ(std::memcmp(b, "RIFF", 4u), 0);
            EXPECT_EQ(std::memcmp(b + 8, "WAVE", 4u), 0);
            EXPECT_EQ(read_u16_le(b + 20), 1u);
            EXPECT_EQ(read_u16_le(b + 22), 1u);
            EXPECT_EQ(read_u32_le(b + 24), 44100u);
            EXPECT_EQ(read_u16_le(b + 34), 16u);
        }
    }

    // 3. 2x HTTP streaming mid-stream client disconnect -> clean recovery & 0 B engine VRAM leak (5 cancels total!)
    {
        for (int disc = 0; disc < 2; ++disc) {
            TestSock s = connect_localhost(port);
            REQUIRE_NE(s, kTestInvalidSock);
            const std::string req_json =
                "{\"input\":\"Testing live streaming chunked audio disconnect recovery across multiple frames.\","
                "\"response_format\":\"pcm\",\"stream\":true,\"temperature\":0.5,\"max_audio_frames\":64}";
            std::ostringstream req;
            req << "POST /v1/audio/speech HTTP/1.1\r\n"
                << "Host: 127.0.0.1:" << port << "\r\n"
                << "Content-Type: application/json\r\n"
                << "Content-Length: " << req_json.size() << "\r\n"
                << "Connection: close\r\n\r\n"
                << req_json;
            REQUIRE_TRUE(send_str(s, req.str()));
            char peek[1024];
#if defined(_WIN32)
            const int n = ::recv(s, peek, static_cast<int>(sizeof(peek)), 0);
#else
            const ssize_t n = ::recv(s, peek, sizeof(peek), 0);
#endif
            REQUIRE_GT(n, 0);
            const std::string first_part(peek, static_cast<size_t>(n));
            EXPECT_NE(first_part.find("200 OK"), std::string::npos);
            close_test_sock(s);
        }

        HttpClientResp follow;
        REQUIRE_TRUE(http_request(
            port, "POST", "/v1/audio/speech",
            "{\"input\":\"Recovery check ok.\",\"response_format\":\"wav\",\"temperature\":0.5,\"max_audio_frames\":16}",
            follow));
        EXPECT_EQ(follow.status_code, 200);
        REQUIRE_GT(follow.body.size(), 44u);
        EXPECT_EQ(std::memcmp(follow.body.data(), "RIFF", 4u), 0);

        orbiq_model_info_t info_after_5x{};
        info_after_5x.struct_size = sizeof(orbiq_model_info_t);
        REQUIRE_EQ(orbiq_engine_inspect(engine, &info_after_5x), ORBIQ_OK);
        EXPECT_EQ(info_after_5x.vram_used_bytes, info_baseline.vram_used_bytes); // Exact 0 B leak across 5x cancels!
    }

    // 4. /v1/chat/completions MUST return honest 501 Not Implemented on Drama-3 TTS model!
    {
        HttpClientResp resp;
        REQUIRE_TRUE(http_request(
            port, "POST", "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":4,\"temperature\":0.0}",
            resp));
        EXPECT_EQ(resp.status_code, 501);
        EXPECT_NE(resp.body.find("ORBIQ_ERR_UNSUPPORTED"), std::string::npos);
    }

    // 5. Unknown route -> 404
    {
        HttpClientResp resp;
        REQUIRE_TRUE(http_request(port, "GET", "/nonexistent", {}, resp));
        EXPECT_EQ(resp.status_code, 404);
    }

    server.stop();
}

ORBIQ_TEST(CApiAndServerE2E, ConcurrentBatchingB2HttpSpeechZeroLeak) {
    const auto env = orbiq::test::resolve_test_env();
    const std::string omoe = orbiq::test::resolve_omoe_path(env);
    if (omoe.empty()) {
        TEST_SKIP("ORBIQ_TEST_MODEL_DIR not set or .omoe not found");
    }
    const std::string bundle_spec = make_bundle_spec(env);

    orbiq_open_options_t opts{};
    orbiq_open_options_default(&opts);
    opts.max_batch_size = 2u;

    orbiq_engine_t* engine = nullptr;
    const orbiq_status_t open_st = orbiq_engine_open(bundle_spec.c_str(), &opts, &engine);
    if (open_st != ORBIQ_OK) {
        std::fprintf(stderr, "orbiq_engine_open(B=2) failed (%d): %s\n", static_cast<int>(open_st), orbiq_last_error());
    }
    REQUIRE_EQ(open_st, ORBIQ_OK);
    REQUIRE_TRUE(engine != nullptr);

    struct EngineGuard {
        orbiq_engine_t* e = nullptr;
        ~EngineGuard() { if (e) orbiq_engine_close(e); }
    } eg{engine};

    orbiq_model_info_t info_open{};
    info_open.struct_size = sizeof(orbiq_model_info_t);
    REQUIRE_EQ(orbiq_engine_inspect(engine, &info_open), ORBIQ_OK);
    EXPECT_EQ(info_open.max_batch_size, 2u);

    // Warm 1 short call to establish stable baseline VRAM usage before measuring concurrent requests.
    {
        orbiq_tts_params_t warm_p{};
        orbiq_tts_params_default(&warm_p);
        warm_p.temperature      = 0.5f;
        warm_p.top_k            = 30u;
        warm_p.top_p            = 0.8f;
        warm_p.max_audio_frames = 8u;
        warm_p.seed             = 42ULL;
        size_t warm_samples = 0u;
        auto count_cb = [](const float*, size_t n, uint32_t, void* ud) -> int {
            *static_cast<size_t*>(ud) += n;
            return 0;
        };
        REQUIRE_EQ(orbiq_engine_synthesize_tts(
                       engine, "Warmup B=2 engine.", 18u, &warm_p, count_cb, &warm_samples, nullptr),
                   ORBIQ_OK);
        EXPECT_GT(warm_samples, 0u);
    }

    orbiq_model_info_t info_baseline{};
    info_baseline.struct_size = sizeof(orbiq_model_info_t);
    REQUIRE_EQ(orbiq_engine_inspect(engine, &info_baseline), ORBIQ_OK);

    orbiq::apps::HttpServerConfig scfg{};
    scfg.host                   = "127.0.0.1";
    scfg.port                   = 0u;
    scfg.stream_send_timeout_ms = 600u;
    orbiq::apps::HttpServer server(engine, scfg);
    std::string srv_err;
    REQUIRE_EQ(server.start(&srv_err), ORBIQ_OK);
    const uint16_t port = server.bound_port();
    REQUIRE_NE(port, 0u);

    const std::string req1_json =
        "{\"input\":\"Xin ch\xC3\xA0o Vi\xE1\xBB\x87t Nam, y\xC3\xAAu c\xE1\xBA\xA7u \xC4\x91\xE1\xBA\xA7u ti\xC3\xAAn.\","
        "\"response_format\":\"wav\",\"temperature\":0.5,\"top_k\":30,\"top_p\":0.8,\"max_audio_frames\":16,\"seed\":11}";
    const std::string req2_json =
        "{\"input\":\"Second concurrent request executing in batch two on HTTP server.\","
        "\"response_format\":\"wav\",\"temperature\":0.6,\"top_k\":30,\"top_p\":0.8,\"max_audio_frames\":16,\"seed\":22}";

    HttpClientResp r1{}, r2{};
    bool ok1 = false, ok2 = false;
    std::thread t1([&]() { ok1 = http_request(port, "POST", "/v1/audio/speech", req1_json, r1); });
    std::thread t2([&]() { ok2 = http_request(port, "POST", "/v1/audio/speech", req2_json, r2); });
    t1.join();
    t2.join();

    for (const auto& pair : {std::pair{ok1, &r1}, std::pair{ok2, &r2}}) {
        REQUIRE_TRUE(pair.first);
        REQUIRE_EQ(pair.second->status_code, 200);
        REQUIRE_GT(pair.second->body.size(), 44u);
        const auto* b = reinterpret_cast<const uint8_t*>(pair.second->body.data());
        EXPECT_EQ(std::memcmp(b, "RIFF", 4u), 0);
        EXPECT_EQ(std::memcmp(b + 8, "WAVE", 4u), 0);

        std::vector<float> pcm;
        orbiq::core::WavInfo wi{};
        std::string werr;
        REQUIRE_EQ(orbiq::core::WavIo::read_mono_44k1(
                       std::span<const uint8_t>(b, pair.second->body.size()), pcm, &wi, &werr),
                   ORBIQ_OK);
        REQUIRE_GT(pcm.size(), 0u);
        double sum_sq = 0.0;
        float  peak   = 0.0f;
        for (float x : pcm) {
            EXPECT_TRUE(std::isfinite(x));
            peak = std::max(peak, std::fabs(x));
            sum_sq += static_cast<double>(x) * static_cast<double>(x);
        }
        const double rms = std::sqrt(sum_sq / static_cast<double>(pcm.size()));
        EXPECT_GT(rms, 0.005);
        EXPECT_LE(peak, 1.0f);
    }
    EXPECT_NE(r1.body, r2.body);

    orbiq_model_info_t info_after{};
    info_after.struct_size = sizeof(orbiq_model_info_t);
    REQUIRE_EQ(orbiq_engine_inspect(engine, &info_after), ORBIQ_OK);
    EXPECT_EQ(info_after.vram_used_bytes, info_baseline.vram_used_bytes);

    server.stop();
}

ORBIQ_TEST_MAIN("test_c_api_and_server")
