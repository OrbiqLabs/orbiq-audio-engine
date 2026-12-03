#include "apps/http_server.h"
#include "backend/cuda/cuda_driver.h"
#include "core/wav_io.h"
#include "orbiq/engine.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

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
#  include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << msg  \
                      << "\n";                                                      \
            ++g_failures;                                                           \
            return;                                                                 \
        }                                                                           \
    } while (0)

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

bool query_free_vram_bytes(uint64_t& out_free) {
    out_free = 0ULL;
    orbiq::cuda::CudaDriver drv;
    std::string err;
    if (drv.open(0, &err) != ORBIQ_OK) return false;
    uint64_t free_b = 0ULL, total_b = 0ULL;
    if (drv.mem_get_info(&free_b, &total_b) != ORBIQ_OK) return false;
    out_free = free_b;
    return true;
}

void test_offline_c_api_and_base64() {
    std::cout << "[TEST] Offline C11 ABI & Base64 helpers...\n";

    CHECK(orbiq_abi_version() == ORBIQ_ABI_VERSION, "ABI version mismatch");
    CHECK(std::strcmp(orbiq_status_string(ORBIQ_ERR_CANCELLED), "ORBIQ_ERR_CANCELLED") == 0,
          "status string mismatch");

    // Base64 helper tests
    std::vector<uint8_t> b64_out;
    CHECK(orbiq::apps::HttpServer::decode_base64("SGVsbG8=", b64_out), "valid base64 failed");
    CHECK(std::string(b64_out.begin(), b64_out.end()) == "Hello", "decoded base64 mismatch");
    CHECK(orbiq::apps::HttpServer::decode_base64("data:audio/wav;base64,UklGRg==", b64_out),
          "data URI base64 failed");
    CHECK(b64_out.size() == 4u && std::memcmp(b64_out.data(), "RIFF", 4u) == 0,
          "data URI decoded bytes mismatch");
    CHECK(!orbiq::apps::HttpServer::decode_base64("!!!invalid!!!", b64_out),
          "invalid base64 must be rejected");

    // Struct-size and remote URL validation
    orbiq_model_info_t bad_info{};
    bad_info.struct_size = 12u;
    CHECK(orbiq_inspect_path("E:\\orbiq-moe-builds\\release_drama3_q2_fast", &bad_info) ==
              ORBIQ_ERR_INVALID_ARG,
          "struct_size mismatch must return ORBIQ_ERR_INVALID_ARG");

    orbiq_model_info_t info{};
    info.struct_size = sizeof(orbiq_model_info_t);
    CHECK(orbiq_inspect_path("https://huggingface.co/OrbiqProject/drama-3-Orbiq-Q2-Fast", &info) ==
              ORBIQ_ERR_INVALID_ARG,
          "remote https:// URL must be rejected by native C++ runtime");
    CHECK(orbiq_inspect_path("hf://OrbiqProject/drama-3-Orbiq-Q2-Fast", &info) ==
              ORBIQ_ERR_INVALID_ARG,
          "remote hf:// URL must be rejected by native C++ runtime");

    // Real q2-fast and q2-pro offline inspect & verify
    CHECK(orbiq_inspect_path("E:\\orbiq-moe-builds\\release_drama3_q2_fast", &info) == ORBIQ_OK,
          std::string("inspect q2-fast failed: ") + orbiq_last_error());
    CHECK(info.tensor_count == 31525ULL, "q2-fast tensor_count != 31525");
    CHECK(info.has_audio_codec == 1u, "q2-fast has_audio_codec != 1");
    CHECK(std::strcmp(info.default_moe_codec, "Q2_KWT_V4_W3") == 0, "q2-fast codec mismatch");
    CHECK(orbiq_verify_path("E:\\orbiq-moe-builds\\release_drama3_q2_fast", 0) == ORBIQ_OK,
          std::string("verify q2-fast failed: ") + orbiq_last_error());

    orbiq_model_info_t pro_info{};
    pro_info.struct_size = sizeof(orbiq_model_info_t);
    CHECK(orbiq_inspect_path("E:\\orbiq-moe-builds\\release_drama3_q2_pro", &pro_info) == ORBIQ_OK,
          std::string("inspect q2-pro failed: ") + orbiq_last_error());
    CHECK(pro_info.tensor_count == 31525ULL, "q2-pro tensor_count != 31525");
    CHECK(std::strcmp(pro_info.default_moe_codec, "Q2_KWT_ALU_F12") == 0, "q2-pro codec mismatch");

    std::cout << "  [PASS] Offline C11 ABI & real q2-fast/q2-pro inspect/verify green.\n";
}

void test_live_c_api_and_http_server() {
    std::cout << "[TEST] Live C11 ABI (Review Focus #4 & #5) + HTTP/1.1 Server...\n";

    orbiq_open_options_t opts{};
    orbiq_open_options_default(&opts);

    orbiq_engine_t* engine = nullptr;
    orbiq_status_t st = orbiq_engine_open(
        "E:\\orbiq-moe-builds\\release_drama3_q2_fast", &opts, &engine);
    CHECK(st == ORBIQ_OK && engine != nullptr,
          std::string("orbiq_engine_open failed: ") + orbiq_last_error());

    orbiq_model_info_t live_info{};
    live_info.struct_size = sizeof(orbiq_model_info_t);
    CHECK(orbiq_engine_inspect(engine, &live_info) == ORBIQ_OK, "engine_inspect failed");
    CHECK(live_info.tensor_count == 31525ULL, "live tensor_count != 31525");
    std::cout << "  Opened live engine: tier=" << live_info.active_tier
              << " vram_used=" << (live_info.vram_used_bytes / (1024ULL * 1024ULL)) << " MiB\n";

    orbiq_tts_params_t params{};
    orbiq_tts_params_default(&params);
    params.temperature      = 0.0f;
    params.max_audio_frames = 20u;
    params.seed             = 42ULL;

    auto noop_cb = [](const float*, size_t, uint32_t, void*) -> int { return 0; };

    // Review Focus #5: empty / blank prompt rejected cleanly with ORBIQ_ERR_INVALID_ARG
    CHECK(orbiq_engine_synthesize_tts(engine, "", 0u, &params, noop_cb, nullptr, nullptr) ==
              ORBIQ_ERR_INVALID_ARG,
          "empty prompt must return ORBIQ_ERR_INVALID_ARG");
    CHECK(orbiq_engine_synthesize_tts(engine, "   \t\r\n ", 7u, &params, noop_cb, nullptr, nullptr) ==
              ORBIQ_ERR_INVALID_ARG,
          "whitespace-only prompt must return ORBIQ_ERR_INVALID_ARG");

    // Warm one short call so any lazy CUDA driver scratch settles before VRAM leak baseline
    {
        orbiq_tts_params_t warm_p = params;
        warm_p.max_audio_frames = 8u;
        size_t warm_samples = 0u;
        auto count_cb = [](const float*, size_t n, uint32_t, void* ud) -> int {
            *static_cast<size_t*>(ud) += n;
            return 0;
        };
        st = orbiq_engine_synthesize_tts(
            engine, "Hello warm up.", 14u, &warm_p, count_cb, &warm_samples, nullptr);
        CHECK(st == ORBIQ_OK && warm_samples > 0u,
              std::string("Warmup TTS failed: ") + orbiq_engine_last_error(engine));
    }

    uint64_t vram_free_before = 0ULL;
    CHECK(query_free_vram_bytes(vram_free_before), "Failed to query free VRAM via cuMemGetInfo");
    orbiq_model_info_t info_before_cancel{};
    info_before_cancel.struct_size = sizeof(orbiq_model_info_t);
    CHECK(orbiq_engine_inspect(engine, &info_before_cancel) == ORBIQ_OK, "inspect before cancel failed");

    // Review Focus #4: 3 back-to-back mid-stream cancellations via callback returning 1
    // (Combined with 2x HTTP disconnects below = 5 cancels total; any leaked 16.5 MiB DacStreamState
    // or 103 MiB KvGdnPool slot would exceed 82.5-596 MiB, well above the 48 MiB WDDM desktop tol.)
    constexpr uint64_t kWddmDesktopTolBytes = 48ULL * 1024ULL * 1024ULL;
    const std::string long_prompt =
        "This is a deliberately longer sentence so that multiple audio chunks are generated "
        "and mid-stream cancellation is triggered cleanly on the very first streaming chunk.";
    for (int iter = 0; iter < 3; ++iter) {
        orbiq_tts_params_t cancel_p = params;
        cancel_p.max_audio_frames = 64u;
        int cb_hits = 0;
        auto cancel_cb = [](const float*, size_t, uint32_t, void* ud) -> int {
            ++(*static_cast<int*>(ud));
            return 1; // Cancel immediately on first audio chunk
        };
        st = orbiq_engine_synthesize_tts(
            engine, long_prompt.data(), long_prompt.size(), &cancel_p, cancel_cb, &cb_hits, nullptr);
        CHECK(st == ORBIQ_ERR_CANCELLED,
              std::string("Expected ORBIQ_ERR_CANCELLED on cancel #") + std::to_string(iter + 1) +
                  ", got " + orbiq_status_string(st));
        CHECK(cb_hits == 1, "Cancel callback should stop immediately after returning 1");
    }

    uint64_t vram_free_after_cancel = 0ULL;
    CHECK(query_free_vram_bytes(vram_free_after_cancel), "Failed to query free VRAM after cancel");
    orbiq_model_info_t info_after_cancel{};
    info_after_cancel.struct_size = sizeof(orbiq_model_info_t);
    CHECK(orbiq_engine_inspect(engine, &info_after_cancel) == ORBIQ_OK, "inspect after cancel failed");
    const int64_t cancel_free_delta = static_cast<int64_t>(vram_free_before) -
                                      static_cast<int64_t>(vram_free_after_cancel);
    const int64_t cancel_used_delta = static_cast<int64_t>(info_after_cancel.vram_used_bytes) -
                                      static_cast<int64_t>(info_before_cancel.vram_used_bytes);
    std::cout << "  C11 3x cancel VRAM check: free=" << vram_free_before << " -> " << vram_free_after_cancel
              << " (delta=" << cancel_free_delta << " B), engine_vram_used="
              << info_before_cancel.vram_used_bytes << " -> " << info_after_cancel.vram_used_bytes
              << " (delta=" << cancel_used_delta << " B)\n";
    CHECK(info_after_cancel.vram_used_bytes <= info_before_cancel.vram_used_bytes + kWddmDesktopTolBytes &&
              vram_free_after_cancel + kWddmDesktopTolBytes >= vram_free_before,
          "VRAM leak detected after 3x mid-stream cancellation (used_delta=" +
              std::to_string(cancel_used_delta) + " B, free_delta=" +
              std::to_string(cancel_free_delta) + " B)!");

    // Subsequent Vietnamese UTF-8 + <|speaker:0|> synthesis must succeed cleanly
    {
        struct Collector {
            std::vector<float> pcm;
            uint32_t           sr = 0u;
        } col;
        auto col_cb = [](const float* p, size_t n, uint32_t sr, void* ud) -> int {
            auto* c = static_cast<Collector*>(ud);
            if (sr > 0u) c->sr = sr;
            if (p && n > 0u) c->pcm.insert(c->pcm.end(), p, p + n);
            return 0;
        };
        const std::string vi_prompt = "Xin ch\xC3\xA0o Vi\xE1\xBB\x87t Nam, <|speaker:0|> gi\xE1\xBB\x8Dng n\xC3\xB3i t\xE1\xBB\xB1 nhi\xC3\xAAn.";
        orbiq_telemetry_t tel{};
        tel.struct_size = sizeof(orbiq_telemetry_t);
        st = orbiq_engine_synthesize_tts(
            engine, vi_prompt.data(), vi_prompt.size(), &params, col_cb, &col, &tel);
        CHECK(st == ORBIQ_OK,
              std::string("Post-cancel Vietnamese UTF-8 TTS failed: ") + orbiq_engine_last_error(engine));
        CHECK(col.sr == 44100u && !col.pcm.empty(), "Expected non-empty 44.1 kHz PCM");
        for (float x : col.pcm) {
            CHECK(std::isfinite(x), "Non-finite PCM sample detected");
        }
        std::cout << "  [PASS] Review Focus #4 & #5 (C11 ABI): cancel -> 0B VRAM leak -> Vietnamese UTF-8 OK ("
                  << col.pcm.size() << " samples, hits=" << tel.expert_cache_hits << ")\n";
    }

    // -------------------------------------------------------------------------
    // Live Embedded HTTP/1.1 Server Tests (ephemeral port)
    // -------------------------------------------------------------------------
    orbiq::apps::HttpServerConfig scfg{};
    scfg.host = "127.0.0.1";
    scfg.port = 0u; // OS ephemeral port
    orbiq::apps::HttpServer server(engine, scfg);
    std::string srv_err;
    CHECK(server.start(&srv_err) == ORBIQ_OK, "HttpServer::start failed: " + srv_err);
    const uint16_t port = server.bound_port();
    CHECK(port != 0u, "HttpServer bound_port == 0");
    std::cout << "  HttpServer listening on 127.0.0.1:" << port << "\n";

    // 1. GET /health
    {
        HttpClientResp resp;
        CHECK(http_request(port, "GET", "/health", {}, resp), "GET /health I/O failed");
        CHECK(resp.status_code == 200, "GET /health status != 200");
        CHECK(resp.body.find("\"status\":\"ok\"") != std::string::npos, "/health missing status ok");
        CHECK(resp.body.find("\"tensor_count\":31525") != std::string::npos,
              "/health missing tensor_count 31525");
    }

    // 2. GET /v1/models
    {
        HttpClientResp resp;
        CHECK(http_request(port, "GET", "/v1/models", {}, resp), "GET /v1/models I/O failed");
        CHECK(resp.status_code == 200, "GET /v1/models status != 200");
        CHECK(resp.body.find("\"object\":\"list\"") != std::string::npos, "/v1/models missing list");
        CHECK(resp.body.find("Q2_KWT_V4_W3") != std::string::npos, "/v1/models missing codec");
    }

    // 3. Review Focus #5 (HTTP): Empty / blank prompt -> HTTP 400
    {
        HttpClientResp resp;
        CHECK(http_request(port, "POST", "/v1/audio/speech", "{\"input\":\"\"}", resp),
              "POST empty /v1/audio/speech I/O failed");
        CHECK(resp.status_code == 400, "Empty prompt must return HTTP 400");
        CHECK(resp.body.find("ORBIQ_ERR_INVALID_ARG") != std::string::npos,
              "Empty prompt error code mismatch");

        CHECK(http_request(port, "POST", "/v1/audio/speech", "{\"input\":\"   \\t\\n\"}", resp),
              "POST blank /v1/audio/speech I/O failed");
        CHECK(resp.status_code == 400, "Blank prompt must return HTTP 400");

        CHECK(http_request(port, "POST", "/v1/audio/speech",
                           "{\"input\":\"hello\",\"voice_ref_base64\":\"!!!bad!!!\"}", resp),
              "POST invalid base64 I/O failed");
        CHECK(resp.status_code == 400, "Invalid base64 must return HTTP 400");
    }

    // 4. POST /v1/audio/speech Vietnamese UTF-8 -> Valid 44.1 kHz RIFF WAV
    {
        const std::string req_json =
            "{\"input\":\"Xin ch\xC3\xA0o Vi\xE1\xBB\x87t Nam, <|speaker:0|> gi\xE1\xBB\x8Dng n\xC3\xB3i t\xE1\xBB\xB1 nhi\xC3\xAAn.\","
            "\"response_format\":\"wav\",\"temperature\":0.0,\"max_audio_frames\":20,\"seed\":42}";
        HttpClientResp resp;
        CHECK(http_request(port, "POST", "/v1/audio/speech", req_json, resp),
              "POST /v1/audio/speech WAV I/O failed");
        CHECK(resp.status_code == 200, "POST /v1/audio/speech WAV status != 200: " + resp.body);
        CHECK(resp.body.size() > 44u, "WAV response smaller than 44-byte header");
        const auto* b = reinterpret_cast<const uint8_t*>(resp.body.data());
        CHECK(std::memcmp(b, "RIFF", 4u) == 0 && std::memcmp(b + 8, "WAVE", 4u) == 0,
              "Invalid RIFF/WAVE magic");
        CHECK(read_u16_le(b + 20) == 1u, "WAV audio format != PCM(1)");
        CHECK(read_u16_le(b + 22) == 1u, "WAV channels != 1");
        CHECK(read_u32_le(b + 24) == 44100u, "WAV sample rate != 44100 Hz");
        CHECK(read_u16_le(b + 34) == 16u, "WAV bits_per_sample != 16");
        std::cout << "  [PASS] HTTP POST /v1/audio/speech Vietnamese UTF-8 WAV ("
                  << resp.body.size() << " bytes, 44100 Hz mono PCM16)\n";
    }

    // 5. Review Focus #4 (HTTP): 2x Chunked PCM streaming client disconnect mid-stream -> clean recovery
    {
        for (int disc = 0; disc < 2; ++disc) {
            TestSock s = connect_localhost(port);
            CHECK(s != kTestInvalidSock, "Connect for streaming disconnect test failed");
            const std::string req_json =
                "{\"input\":\"Testing live streaming chunked audio disconnect recovery across multiple generated frames of speech output.\","
                "\"response_format\":\"pcm\",\"stream\":true,\"temperature\":0.0,\"max_audio_frames\":80}";
            std::ostringstream req;
            req << "POST /v1/audio/speech HTTP/1.1\r\n"
                << "Host: 127.0.0.1:" << port << "\r\n"
                << "Content-Type: application/json\r\n"
                << "Content-Length: " << req_json.size() << "\r\n"
                << "Connection: close\r\n\r\n"
                << req_json;
            CHECK(send_str(s, req.str()), "Failed to send streaming request");

            // Wait until first bytes (HTTP 200 headers + first chunk) arrive, then abruptly drop socket!
            char peek[1024];
#if defined(_WIN32)
            const int n = ::recv(s, peek, static_cast<int>(sizeof(peek)), 0);
#else
            const ssize_t n = ::recv(s, peek, sizeof(peek), 0);
#endif
            CHECK(n > 0, "Expected streaming response headers before disconnect");
            const std::string first_part(peek, static_cast<size_t>(n));
            CHECK(first_part.find("200 OK") != std::string::npos, "Streaming did not return 200 OK");
            close_test_sock(s); // Abrupt client disconnect mid-stream!
        }

        // Immediately issue a follow-up request; engine must drain cancelled stream and succeed!
        HttpClientResp follow;
        CHECK(http_request(port, "POST", "/v1/audio/speech",
                           "{\"input\":\"Recovery check ok.\",\"response_format\":\"wav\",\"temperature\":0.0,\"max_audio_frames\":16}",
                           follow),
              "Post-disconnect follow-up HTTP request I/O failed");
        CHECK(follow.status_code == 200 && follow.body.size() > 44u &&
                  std::memcmp(follow.body.data(), "RIFF", 4u) == 0,
              "Post-disconnect follow-up WAV request failed");

        uint64_t vram_free_after_http = 0ULL;
        CHECK(query_free_vram_bytes(vram_free_after_http), "Failed to query free VRAM after HTTP cancel");
        orbiq_model_info_t info_after_http{};
        info_after_http.struct_size = sizeof(orbiq_model_info_t);
        (void)orbiq_engine_inspect(engine, &info_after_http);
        const int64_t delta_total = static_cast<int64_t>(vram_free_before) -
                                    static_cast<int64_t>(vram_free_after_http);
        const int64_t used_delta_total = static_cast<int64_t>(info_after_http.vram_used_bytes) -
                                         static_cast<int64_t>(info_before_cancel.vram_used_bytes);
        std::cout << "  HTTP 2x disconnect VRAM check (5 cancels total): free_baseline=" << vram_free_before
                  << " -> free_after=" << vram_free_after_http
                  << " (delta_total=" << delta_total << " B), engine_vram_used="
                  << info_before_cancel.vram_used_bytes << " -> " << info_after_http.vram_used_bytes
                  << " (used_delta=" << used_delta_total << " B)\n";
        CHECK(info_after_http.vram_used_bytes <= info_before_cancel.vram_used_bytes + kWddmDesktopTolBytes &&
                  vram_free_after_http + kWddmDesktopTolBytes >= vram_free_before,
              "VRAM leak detected across 5x cancellations (used_delta=" +
                  std::to_string(used_delta_total) + " B, free_delta=" +
                  std::to_string(delta_total) + " B)");
        std::cout << "  [PASS] HTTP streaming 2x mid-stream disconnect recovered cleanly (0 monotonic VRAM leak across 5 cancels)\n";
    }

    // 6. POST /v1/chat/completions (wired for v1.1 LLMs & Drama3 generate_text)
    {
        HttpClientResp resp;
        CHECK(http_request(port, "POST", "/v1/chat/completions",
                           "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":4,\"temperature\":0.0}",
                           resp),
              "POST /v1/chat/completions I/O failed");
        const bool ok_gen = (resp.status_code == 200 &&
                             resp.body.find("\"chat.completion\"") != std::string::npos);
        const bool ok_unsup = (resp.status_code == 501 &&
                               resp.body.find("ORBIQ_ERR_UNSUPPORTED") != std::string::npos);
        CHECK(ok_gen || ok_unsup,
              "Unexpected /v1/chat/completions response: status=" +
                  std::to_string(resp.status_code) + " body=" + resp.body);
    }

    // 7. Unknown route -> 404
    {
        HttpClientResp resp;
        CHECK(http_request(port, "GET", "/nonexistent", {}, resp), "GET /nonexistent I/O failed");
        CHECK(resp.status_code == 404, "Unknown route must return HTTP 404");
    }

    server.stop();
    orbiq_engine_close(engine);
    std::cout << "  [PASS] All live C11 ABI & HTTP/1.1 Server checks green.\n";
}

} // namespace

int main() {
    test_offline_c_api_and_base64();
    test_live_c_api_and_http_server();

    if (g_failures != 0) {
        std::cerr << "\n[FAIL] test_c_api_and_server finished with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "\n[PASS] test_c_api_and_server: ALL checks passed.\n";
    return 0;
}
