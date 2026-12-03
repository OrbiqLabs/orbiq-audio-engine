#ifndef ORBIQ_APPS_HTTP_SERVER_H
#define ORBIQ_APPS_HTTP_SERVER_H

#include "orbiq/engine.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace orbiq::apps {

struct HttpServerConfig {
    std::string host            = "127.0.0.1";
    uint16_t    port            = 8080u;                  // 0 = OS ephemeral port
    std::string model_id;                                 // optional display ID override
    size_t      max_body_bytes  = 32u * 1024u * 1024u;    // 32 MiB cap for base64 voice refs
    uint32_t    read_timeout_ms = 30000u;
};

// Lightweight zero-dependency HTTP/1.1 server (WinSock2 / POSIX) exposing:
//   GET  /health
//   GET  /v1/models
//   POST /v1/audio/speech      (WAV, chunked PCM16 / PCMF32 streaming, base64 voice ref)
//   POST /v1/chat/completions  (wired to orbiq_engine_generate for v1.1 LLMs)
class HttpServer {
public:
    HttpServer(orbiq_engine_t* engine, HttpServerConfig cfg = {});
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    orbiq_status_t start(std::string* err_out = nullptr);
    void           stop() noexcept;

    bool        is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    bool        is_stopping() const noexcept { return stop_requested_.load(std::memory_order_acquire); }
    uint16_t    bound_port() const noexcept { return bound_port_.load(std::memory_order_acquire); }
    std::string bound_host() const { return cfg_.host; }

    // Helpers exposed for unit testing and CLI/server formatting.
    static bool        decode_base64(std::string_view b64, std::vector<uint8_t>& out);
    static std::string json_escape(std::string_view s);

private:
    using SocketHandle = intptr_t;
    static constexpr SocketHandle kInvalidSocket = static_cast<SocketHandle>(-1);

    orbiq_engine_t*  engine_ = nullptr;
    HttpServerConfig cfg_;

    std::atomic<bool>     running_{false};
    std::atomic<bool>     stop_requested_{false};
    std::atomic<uint16_t> bound_port_{0u};
    std::atomic<SocketHandle> listen_sock_{kInvalidSocket};

    std::thread accept_thread_;

    mutable std::mutex      clients_mu_;
    std::condition_variable clients_cv_;
    std::vector<SocketHandle> active_client_socks_;
    size_t                    active_workers_ = 0u;

    void accept_loop();
    void handle_client(SocketHandle client_sock);
    void register_client(SocketHandle sock);
    void unregister_client(SocketHandle sock);

    void handle_health(SocketHandle sock);
    void handle_models(SocketHandle sock);
    void handle_audio_speech(SocketHandle sock, std::string_view body);
    void handle_chat_completions(SocketHandle sock, std::string_view body);

    std::string resolve_model_id(const orbiq_model_info_t& info) const;
};

} // namespace orbiq::apps

#endif // ORBIQ_APPS_HTTP_SERVER_H
