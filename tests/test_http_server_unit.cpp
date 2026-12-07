#include "api/engine_impl.h"
#include "apps/http_server.h"
#include "models/model_runner.h"
#include "tests/common/test_harness.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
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
#  include <sys/time.h>
#  include <unistd.h>
#endif

namespace {

#if defined(_WIN32)
using Sock = SOCKET;
constexpr Sock kBadSock = INVALID_SOCKET;
void close_sock(Sock s) { if (s != INVALID_SOCKET) ::closesocket(s); }
void set_sock_timeout(Sock s, uint32_t ms) {
    const DWORD tv = static_cast<DWORD>(ms);
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
}
#else
using Sock = int;
constexpr Sock kBadSock = -1;
void close_sock(Sock s) { if (s >= 0) ::close(s); }
void set_sock_timeout(Sock s, uint32_t ms) {
    struct timeval tv{};
    tv.tv_sec  = static_cast<long>(ms / 1000u);
    tv.tv_usec = static_cast<long>((ms % 1000u) * 1000u);
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}
#endif

Sock connect_local(uint16_t port, uint32_t timeout_ms = 5000u) {
    Sock s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == kBadSock) return kBadSock;
    set_sock_timeout(s, timeout_ms);
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(s, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_sock(s);
        return kBadSock;
    }
    return s;
}

bool send_all_raw(Sock s, std::string_view data) {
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

std::string recv_all_raw(Sock s) {
    std::string out;
    char buf[4096];
    for (;;) {
#if defined(_WIN32)
        const int n = ::recv(s, buf, static_cast<int>(sizeof(buf)), 0);
        if (n <= 0) break;
#else
        const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
#endif
        out.append(buf, static_cast<size_t>(n));
    }
    return out;
}

int parse_http_status(const std::string& raw) {
    const size_t sp = raw.find(' ');
    if (sp == std::string::npos) return 0;
    return std::atoi(raw.c_str() + sp + 1u);
}

std::string raw_exchange(uint16_t port, std::string_view req, uint32_t timeout_ms = 5000u) {
    Sock s = connect_local(port, timeout_ms);
    if (s == kBadSock) return {};
    if (!send_all_raw(s, req)) {
        close_sock(s);
        return {};
    }
    std::string resp = recv_all_raw(s);
    close_sock(s);
    return resp;
}

class MockHttpRunner final : public orbiq::models::IModelRunner {
public:
    std::atomic<uint32_t> last_max_frames{0u};
    std::atomic<uint32_t> delay_ms{0u};
    std::atomic<uint32_t> stream_chunks{4u};
    std::atomic<uint32_t> chunk_samples{1024u};
    std::atomic<uint32_t> cancel_count{0u};
    std::atomic<uint32_t> synth_calls{0u};
    std::atomic<int32_t>  fail_after_chunks{-1}; // >= 0: emit N chunks then return ORBIQ_ERR_INTERNAL
    std::atomic<uint32_t> chunk_delay_ms{0u};
    std::atomic<bool>     concurrent_tts{false};
    std::atomic<uint32_t> max_concurrent{1u};
    std::atomic<uint32_t> inflight{0u};
    std::atomic<uint32_t> peak_inflight{0u};
    std::atomic<uint32_t> completed_count{0u};

    orbiq_status_t load(const std::string&, const orbiq_open_options_t&, std::string*) override { return ORBIQ_OK; }
    void close() noexcept override {}
    bool is_loaded() const noexcept override { return true; }

    orbiq::models::ModelCapabilities capabilities() const noexcept override {
        orbiq::models::ModelCapabilities c{};
        c.supports_tts             = true;
        c.supports_text_generation = false;
        c.supports_voice_cloning   = true;
        c.supports_concurrent_tts  = concurrent_tts.load(std::memory_order_acquire);
        c.native_sample_rate       = 44100u;
        c.max_concurrent_requests  = max_concurrent.load(std::memory_order_acquire);
        return c;
    }

    orbiq_model_info_t model_info() const noexcept override {
        orbiq_model_info_t info{};
        info.struct_size    = sizeof(info);
        info.format_version = 1u;
        info.active_tier    = ORBIQ_TIER_H;
        info.tensor_count   = 123u;
        std::strncpy(info.architecture, "mock-drama3", sizeof(info.architecture) - 1u);
        std::strncpy(info.recipe, "OQ2_M", sizeof(info.recipe) - 1u);
        return info;
    }

    orbiq_telemetry_t last_telemetry() const noexcept override {
        orbiq_telemetry_t t{};
        t.struct_size = sizeof(t);
        return t;
    }

    orbiq_status_t verify_weights(bool, std::string*) const override { return ORBIQ_OK; }

    orbiq_status_t synthesize_tts(
        const orbiq::models::TtsRequest& req,
        orbiq_pcm_callback_t             pcm_cb,
        void*                            user_data,
        orbiq_telemetry_t*               out_telemetry,
        std::string*                     err_out
    ) override {
        return synthesize_tts_cancellable(req, pcm_cb, user_data, nullptr, out_telemetry, err_out);
    }

    orbiq_status_t synthesize_tts_cancellable(
        const orbiq::models::TtsRequest& req,
        orbiq_pcm_callback_t             pcm_cb,
        void*                            user_data,
        std::atomic<bool>*               cancel_flag,
        orbiq_telemetry_t*               out_telemetry,
        std::string*
    ) override {
        const uint32_t cur = inflight.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        uint32_t prev_peak = peak_inflight.load(std::memory_order_relaxed);
        while (cur > prev_peak &&
               !peak_inflight.compare_exchange_weak(prev_peak, cur, std::memory_order_acq_rel)) {}
        struct InflightDec {
            std::atomic<uint32_t>& cnt;
            ~InflightDec() { cnt.fetch_sub(1u, std::memory_order_acq_rel); }
        } dec{inflight};

        synth_calls.fetch_add(1u, std::memory_order_relaxed);
        last_max_frames.store(req.params.max_audio_frames, std::memory_order_relaxed);
        const uint32_t d = delay_ms.load(std::memory_order_relaxed);
        if (d > 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(d));
        }
        const uint32_t n_chunks = stream_chunks.load(std::memory_order_relaxed);
        const uint32_t n_samp   = chunk_samples.load(std::memory_order_relaxed);
        const int32_t  fail_at  = fail_after_chunks.load(std::memory_order_relaxed);
        const uint32_t cdelay   = chunk_delay_ms.load(std::memory_order_relaxed);
        std::vector<float> buf(n_samp, 0.125f);
        size_t total = 0u;
        for (uint32_t i = 0u; i < n_chunks; ++i) {
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                cancel_count.fetch_add(1u, std::memory_order_relaxed);
                return ORBIQ_ERR_CANCELLED;
            }
            if (fail_at >= 0 && static_cast<int32_t>(i) == fail_at) {
                return ORBIQ_ERR_INTERNAL;
            }
            if (pcm_cb && pcm_cb(buf.data(), buf.size(), 44100u, user_data) != 0) {
                cancel_count.fetch_add(1u, std::memory_order_relaxed);
                return ORBIQ_ERR_CANCELLED;
            }
            total += buf.size();
            if (cdelay > 0u) {
                std::this_thread::sleep_for(std::chrono::milliseconds(cdelay));
            }
        }
        if (fail_at >= 0 && static_cast<uint32_t>(fail_at) >= n_chunks) {
            return ORBIQ_ERR_INTERNAL;
        }
        completed_count.fetch_add(1u, std::memory_order_relaxed);
        if (out_telemetry) {
            out_telemetry->struct_size   = sizeof(orbiq_telemetry_t);
            out_telemetry->audio_samples = total;
        }
        return ORBIQ_OK;
    }

    orbiq_status_t generate_text(
        const orbiq::models::TextGenRequest&,
        orbiq_token_callback_t,
        void*,
        orbiq_telemetry_t*,
        std::string* err_out
    ) override {
        if (err_out) *err_out = "Text generation unsupported by TTS-only model";
        return ORBIQ_ERR_UNSUPPORTED;
    }
};

struct TestEngineGuard {
    MockHttpRunner* raw_runner = nullptr;
    orbiq_engine_t* engine     = nullptr;

    TestEngineGuard() {
        auto r = std::make_unique<MockHttpRunner>();
        raw_runner = r.get();
        auto impl = std::make_shared<orbiq::api::EngineImpl>(std::move(r));
        engine = orbiq::api::wrap_engine_impl_for_test(std::move(impl));
    }
    ~TestEngineGuard() {
        if (engine) orbiq_engine_close(engine);
    }
};

} // namespace

ORBIQ_TEST(HttpServerUnit, Base64StrictValidationAndJsonEscape) {
    std::vector<uint8_t> out;
    REQUIRE_TRUE(orbiq::apps::HttpServer::decode_base64("SGVsbG8=", out));
    EXPECT_EQ(std::string(out.begin(), out.end()), std::string("Hello"));
    REQUIRE_TRUE(orbiq::apps::HttpServer::decode_base64("data:audio/wav;base64,UklGRg==", out));
    EXPECT_EQ(std::string(out.begin(), out.end()), std::string("RIFF"));

    // Strict RFC 4648 validation failures:
    EXPECT_FALSE(orbiq::apps::HttpServer::decode_base64("SGVs=", out));     // 5 chars (% 4 != 0)
    EXPECT_FALSE(orbiq::apps::HttpServer::decode_base64("SGVsbG8==", out)); // wrong pad count for 7 data chars
    EXPECT_FALSE(orbiq::apps::HttpServer::decode_base64("SGV=", out));      // 3 data + 1 pad = 4, ok only if trailing 2 bits are 0; 'V'=21 (010101 -> bottom 2 bits = 01 != 0!)
    EXPECT_FALSE(orbiq::apps::HttpServer::decode_base64("A", out));         // trailing single sextet
    EXPECT_FALSE(orbiq::apps::HttpServer::decode_base64("====", out));      // pad only
    EXPECT_FALSE(orbiq::apps::HttpServer::decode_base64("SG=sbG8=", out));  // data after pad

    EXPECT_EQ(orbiq::apps::HttpServer::json_escape("a\"b\\c\nd"),
              std::string("a\\\"b\\\\c\\nd"));
}

ORBIQ_TEST(HttpServerUnit, SmugglingExpectContinueChunkedIntClampAnd501) {
    TestEngineGuard eg;
    REQUIRE_TRUE(eg.engine != nullptr);

    orbiq::apps::HttpServerConfig cfg{};
    cfg.host = "127.0.0.1";
    cfg.port = 0u;
    orbiq::apps::HttpServer srv(eg.engine, cfg);
    std::string err;
    REQUIRE_EQ(srv.start(&err), ORBIQ_OK);
    const uint16_t port = srv.bound_port();
    REQUIRE_NE(port, 0u);

    // 1. Duplicate conflicting Content-Length -> 400 Bad Request
    {
        const std::string req =
            "POST /v1/audio/speech HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Length: 10\r\n"
            "Content-Length: 20\r\n"
            "Connection: close\r\n\r\n"
            "{\"input\":\"a\"}";
        const std::string resp = raw_exchange(port, req);
        EXPECT_EQ(parse_http_status(resp), 400);
    }

    // 2. Simultaneous Transfer-Encoding: chunked + Content-Length -> 400 Bad Request (smuggling defense)
    {
        const std::string req =
            "POST /v1/audio/speech HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Content-Length: 13\r\n"
            "Connection: close\r\n\r\n"
            "d\r\n{\"input\":\"a\"}\r\n0\r\n\r\n";
        const std::string resp = raw_exchange(port, req);
        EXPECT_EQ(parse_http_status(resp), 400);
    }

    // 3. Valid chunked request with trailers -> 200 OK
    {
        const std::string req =
            "POST /v1/audio/speech HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n"
            "9\r\n{\"input\":\r\n"
            "4\r\n\"hi\"}\r\n"
            "0\r\nX-Trailer: ok\r\n\r\n";
        // Wait: "4" is 4 bytes ("\"hi\""), missing '}' -> make second chunk 5 bytes:
        const std::string req_ok =
            "POST /v1/audio/speech HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n"
            "9\r\n{\"input\":\r\n"
            "5\r\n\"hi\"}\r\n"
            "0\r\nX-Trailer: ok\r\n\r\n";
        const std::string resp = raw_exchange(port, req_ok);
        EXPECT_EQ(parse_http_status(resp), 200);
    }

    // 4. Expect: 100-continue -> server emits "HTTP/1.1 100 Continue\r\n\r\n" BEFORE reading body!
    {
        struct SockGuard {
            Sock s = kBadSock;
            ~SockGuard() { close_sock(s); }
        } sg{connect_local(port, 3000u)};
        REQUIRE_NE(sg.s, kBadSock);
        const std::string body = "{\"input\":\"expect test\"}";
        std::ostringstream hdr;
        hdr << "POST /v1/audio/speech HTTP/1.1\r\n"
            << "Host: 127.0.0.1\r\n"
            << "Expect: 100-continue\r\n"
            << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n";
        REQUIRE_TRUE(send_all_raw(sg.s, hdr.str()));
        char cbuf[256]{};
#if defined(_WIN32)
        const int n = ::recv(sg.s, cbuf, static_cast<int>(sizeof(cbuf) - 1u), 0);
#else
        const ssize_t n = ::recv(sg.s, cbuf, sizeof(cbuf) - 1u, 0);
#endif
        REQUIRE_GT(n, 0);
        const std::string interim(cbuf, static_cast<size_t>(n));
        EXPECT_NE(interim.find("100 Continue"), std::string::npos);

        REQUIRE_TRUE(send_all_raw(sg.s, body));
        const std::string final_resp = recv_all_raw(sg.s);
        EXPECT_EQ(parse_http_status(final_resp), 200);
    }

    // 5. max_audio_frames: 4294967296 (2^32) and 18446744073709551615 (UINT64_MAX) clamp to UINT32_MAX!
    {
        for (const char* big_val : {"4294967296", "18446744073709551615"}) {
            const std::string body = std::string("{\"input\":\"clamp test\",\"max_audio_frames\":") + big_val + "}";
            std::ostringstream req;
            req << "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
                << body.size() << "\r\nConnection: close\r\n\r\n" << body;
            const std::string resp = raw_exchange(port, req.str());
            EXPECT_EQ(parse_http_status(resp), 200);
            EXPECT_GT(eg.raw_runner->last_max_frames.load(), 0u);
            EXPECT_EQ(eg.raw_runner->last_max_frames.load(), 0xFFFFFFFFu);
        }
    }

    // 5b. Streaming error BEFORE first chunk -> JSON 500 error; AFTER first chunk -> omits "0\r\n\r\n" EOF!
    {
        eg.raw_runner->stream_chunks.store(4u);
        eg.raw_runner->chunk_samples.store(256u);
        eg.raw_runner->fail_after_chunks.store(0);
        const std::string body = "{\"input\":\"fail early\",\"response_format\":\"pcm\",\"stream\":true}";
        std::ostringstream req;
        req << "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
            << body.size() << "\r\nConnection: close\r\n\r\n" << body;
        const std::string resp0 = raw_exchange(port, req.str());
        EXPECT_EQ(parse_http_status(resp0), 500);
        EXPECT_NE(resp0.find("application/json"), std::string::npos);

        eg.raw_runner->fail_after_chunks.store(1);
        eg.raw_runner->chunk_delay_ms.store(30u);
        const std::string resp1 = raw_exchange(port, req.str());
        EXPECT_EQ(parse_http_status(resp1), 200);
        // Must NOT terminate with valid HTTP chunked EOF "0\r\n\r\n" so client detects truncation!
        EXPECT_EQ(resp1.find("\r\n0\r\n\r\n"), std::string::npos);
        eg.raw_runner->chunk_delay_ms.store(0u);
        eg.raw_runner->fail_after_chunks.store(-1);
    }

    // 6. /v1/chat/completions on TTS-only runner -> honest 501 Not Implemented
    {
        const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
        std::ostringstream req;
        req << "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
            << body.size() << "\r\nConnection: close\r\n\r\n" << body;
        const std::string resp = raw_exchange(port, req.str());
        EXPECT_EQ(parse_http_status(resp), 501);
        EXPECT_NE(resp.find("ORBIQ_ERR_UNSUPPORTED"), std::string::npos);
    }

    srv.stop();
}

ORBIQ_TEST(HttpServerUnit, RestartCyclesUnderTraffic) {
    TestEngineGuard eg;
    REQUIRE_TRUE(eg.engine != nullptr);

    orbiq::apps::HttpServerConfig cfg{};
    cfg.host = "127.0.0.1";
    cfg.port = 0u;
    orbiq::apps::HttpServer srv(eg.engine, cfg);

    for (int cycle = 0; cycle < 3; ++cycle) {
        std::string err;
        REQUIRE_EQ(srv.start(&err), ORBIQ_OK);
        const uint16_t port = srv.bound_port();
        std::atomic<bool> go{true};
        std::vector<std::thread> clients;
        for (int t = 0; t < 4; ++t) {
            clients.emplace_back([&]() {
                while (go.load(std::memory_order_relaxed)) {
                    (void)raw_exchange(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 500u);
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        go.store(false, std::memory_order_relaxed);
        srv.stop();
        for (auto& th : clients) th.join();
    }
    EXPECT_FALSE(srv.is_running());
}

ORBIQ_TEST(HttpServerUnit, WorkerPoolSaturationReturns503) {
    TestEngineGuard eg;
    REQUIRE_TRUE(eg.engine != nullptr);
    eg.raw_runner->delay_ms.store(120u);

    orbiq::apps::HttpServerConfig cfg{};
    cfg.host             = "127.0.0.1";
    cfg.port             = 0u;
    cfg.max_workers      = 2u;
    cfg.max_queued_conns = 2u;
    orbiq::apps::HttpServer srv(eg.engine, cfg);
    std::string err;
    REQUIRE_EQ(srv.start(&err), ORBIQ_OK);
    const uint16_t port = srv.bound_port();

    const std::string body = "{\"input\":\"slow work\"}";
    std::ostringstream req;
    req << "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
        << body.size() << "\r\nConnection: close\r\n\r\n" << body;
    const std::string req_str = req.str();

    std::atomic<int> count_200{0};
    std::atomic<int> count_503{0};
    std::vector<std::thread> clients;
    for (int i = 0; i < 12; ++i) {
        clients.emplace_back([&]() {
            const std::string resp = raw_exchange(port, req_str, 5000u);
            const int sc = parse_http_status(resp);
            if (sc == 200) count_200.fetch_add(1);
            else if (sc == 503) count_503.fetch_add(1);
        });
    }
    for (auto& th : clients) th.join();
    srv.stop();

    EXPECT_GT(count_200.load(), 0);
    EXPECT_GT(count_503.load(), 0);
}

ORBIQ_TEST(HttpServerUnit, StalledStreamingClientCancelsWithoutBlockingHealthOrNextRequest) {
    TestEngineGuard eg;
    REQUIRE_TRUE(eg.engine != nullptr);
    // Emit 256 chunks x 16,384 samples (~8 MB PCM16) so a client that never reads
    // fills both TCP send buffers and the bounded StreamQueue, triggering prompt cancellation!
    eg.raw_runner->stream_chunks.store(256u);
    eg.raw_runner->chunk_samples.store(16384u);

    orbiq::apps::HttpServerConfig cfg{};
    cfg.host                   = "127.0.0.1";
    cfg.port                   = 0u;
    cfg.max_workers            = 4u;
    cfg.stream_queue_chunks    = 2u;
    cfg.stream_send_timeout_ms = 250u;
    orbiq::apps::HttpServer srv(eg.engine, cfg);
    std::string err;
    REQUIRE_EQ(srv.start(&err), ORBIQ_OK);
    const uint16_t port = srv.bound_port();

    // Open a stalled streaming client with a tiny receive buffer that NEVER reads.
    Sock stalled = connect_local(port, 5000u);
    REQUIRE_NE(stalled, kBadSock);
    const int tiny_rcv = 4096;
    ::setsockopt(stalled, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&tiny_rcv), sizeof(tiny_rcv));
    const std::string sbody = "{\"input\":\"stream lots\",\"response_format\":\"pcm\",\"stream\":true}";
    std::ostringstream sreq;
    sreq << "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
         << sbody.size() << "\r\nConnection: close\r\n\r\n" << sbody;
    REQUIRE_TRUE(send_all_raw(stalled, sreq.str()));

    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    // /health MUST respond in < 50 ms even while stalled client is active!
    const auto ht0 = std::chrono::steady_clock::now();
    const std::string hresp = raw_exchange(
        port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 1000u);
    const double h_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - ht0).count();
    EXPECT_EQ(parse_http_status(hresp), 200);
    EXPECT_LT(h_ms, 50.0);

    // Follow-up short WAV request must succeed cleanly after stalled stream times out & cancels!
    eg.raw_runner->stream_chunks.store(2u);
    eg.raw_runner->chunk_samples.store(512u);
    const std::string wbody = "{\"input\":\"after stall\",\"response_format\":\"wav\"}";
    std::ostringstream wreq;
    wreq << "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
         << wbody.size() << "\r\nConnection: close\r\n\r\n" << wbody;
    const std::string wresp = raw_exchange(port, wreq.str(), 5000u);
    EXPECT_EQ(parse_http_status(wresp), 200);
    EXPECT_GE(eg.raw_runner->cancel_count.load(), 1u);

    close_sock(stalled);
    srv.stop();
}

namespace {

bool decode_http_chunked_response(const std::string& raw, int& out_status, std::string& out_body) {
    out_status = parse_http_status(raw);
    const size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return false;
    out_body.clear();
    size_t pos = hdr_end + 4u;
    for (;;) {
        const size_t line_end = raw.find("\r\n", pos);
        if (line_end == std::string::npos) return false;
        const size_t len = static_cast<size_t>(std::strtoull(raw.substr(pos, line_end - pos).c_str(), nullptr, 16));
        pos = line_end + 2u;
        if (len == 0u) {
            return (raw.compare(pos, 2u, "\r\n") == 0);
        }
        if (pos + len + 2u > raw.size()) return false;
        out_body.append(raw, pos, len);
        pos += len + 2u;
    }
}

} // namespace

ORBIQ_TEST(HttpServerUnit, ConcurrentMultiClientStreamingAndIsolatedCancel) {
    auto r = std::make_unique<MockHttpRunner>();
    auto* runner = r.get();
    runner->concurrent_tts.store(true, std::memory_order_release);
    runner->max_concurrent.store(4u, std::memory_order_release);
    runner->stream_chunks.store(128u, std::memory_order_release);
    runner->chunk_samples.store(16384u, std::memory_order_release);
    runner->chunk_delay_ms.store(3u, std::memory_order_release);
    auto impl = std::make_shared<orbiq::api::EngineImpl>(std::move(r));
    orbiq_engine_t* conc_engine = orbiq::api::wrap_engine_impl_for_test(std::move(impl));
    REQUIRE_TRUE(conc_engine != nullptr);
    struct EngGuard {
        orbiq_engine_t* e;
        ~EngGuard() { if (e) orbiq_engine_close(e); }
    } cg{conc_engine};

    orbiq::apps::HttpServerConfig cfg{};
    cfg.host                   = "127.0.0.1";
    cfg.port                   = 0u;
    cfg.max_workers            = 8u;
    cfg.stream_queue_chunks    = 2u;
    cfg.stream_send_timeout_ms = 200u;
    orbiq::apps::HttpServer srv(conc_engine, cfg);
    std::string err;
    REQUIRE_EQ(srv.start(&err), ORBIQ_OK);
    const uint16_t port = srv.bound_port();

    // Connect 1 stalled client (tiny SO_RCVBUF, never reads) + 3 concurrent healthy streaming clients.
    Sock stalled = connect_local(port, 5000u);
    REQUIRE_NE(stalled, kBadSock);
    const int tiny_rcv = 4096;
    ::setsockopt(stalled, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&tiny_rcv), sizeof(tiny_rcv));
    const std::string body_stalled = "{\"input\":\"stalled stream\",\"response_format\":\"pcm\",\"stream\":true}";
    std::ostringstream req_stalled;
    req_stalled << "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
                << body_stalled.size() << "\r\nConnection: close\r\n\r\n" << body_stalled;
    REQUIRE_TRUE(send_all_raw(stalled, req_stalled.str()));

    std::vector<std::thread> clients;
    std::vector<int>         statuses(3, 0);
    std::vector<bool>        chunked_ok(3, false);
    std::vector<size_t>      pcm_bytes(3, 0u);

    for (int i = 0; i < 3; ++i) {
        clients.emplace_back([&, i]() {
            const std::string body =
                "{\"input\":\"concurrent_" + std::to_string(i) + "\",\"response_format\":\"pcm\",\"stream\":true}";
            std::ostringstream req;
            req << "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
                << body.size() << "\r\nConnection: close\r\n\r\n" << body;
            const std::string resp = raw_exchange(port, req.str(), 10000u);
            std::string decoded;
            chunked_ok[i] = decode_http_chunked_response(resp, statuses[i], decoded);
            pcm_bytes[i]  = decoded.size();
        });
    }

    for (auto& c : clients) c.join();

    // Wait for the stalled client to time out and cancel on its own BEFORE srv.stop().
    const auto cancel_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
    while (runner->cancel_count.load(std::memory_order_acquire) < 1u &&
           std::chrono::steady_clock::now() < cancel_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    close_sock(stalled);
    srv.stop();

    EXPECT_GE(runner->peak_inflight.load(), 2u);
    EXPECT_EQ(runner->cancel_count.load(), 1u);
    EXPECT_EQ(runner->completed_count.load(), 3u);

    const size_t expected_pcm_bytes = 128u * 16384u * sizeof(int16_t);
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(statuses[i], 200);
        EXPECT_TRUE(chunked_ok[i]);
        EXPECT_EQ(pcm_bytes[i], expected_pcm_bytes);
    }
}

ORBIQ_TEST_MAIN("test_http_server_unit")
