#include "apps/http_server.h"

#include "core/json_reader.h"
#include "core/wav_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <utility>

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
#  include <cerrno>
#  include <netdb.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <sys/select.h>
#  include <sys/socket.h>
#  include <sys/time.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

namespace orbiq::apps {

namespace {

#if defined(_WIN32)
using NativeSocket = SOCKET;
constexpr NativeSocket kNativeInvalid = INVALID_SOCKET;

NativeSocket to_native(intptr_t h) noexcept {
    return (h == static_cast<intptr_t>(-1)) ? INVALID_SOCKET : static_cast<NativeSocket>(h);
}
intptr_t from_native(NativeSocket s) noexcept {
    return (s == INVALID_SOCKET) ? static_cast<intptr_t>(-1) : static_cast<intptr_t>(s);
}
void close_socket(NativeSocket s) noexcept {
    if (s != INVALID_SOCKET) {
        ::closesocket(s);
    }
}
void shutdown_socket(NativeSocket s) noexcept {
    if (s != INVALID_SOCKET) {
        ::shutdown(s, SD_BOTH);
    }
}
bool ensure_winsock_initialized(std::string* err_out) {
    struct WsaState {
        bool ok = false;
        int  rc = 0;
        WsaState() {
            WSADATA wsa{};
            rc = ::WSAStartup(MAKEWORD(2, 2), &wsa);
            ok = (rc == 0);
        }
        ~WsaState() {
            if (ok) ::WSACleanup();
        }
    };
    static WsaState state;
    if (!state.ok && err_out) {
        *err_out = "WSAStartup failed with error code " + std::to_string(state.rc);
    }
    return state.ok;
}
void set_socket_timeouts(NativeSocket s, uint32_t timeout_ms) noexcept {
    const DWORD tv = static_cast<DWORD>(timeout_ms);
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
}
constexpr int kSendFlags = 0;
#else
using NativeSocket = int;
constexpr NativeSocket kNativeInvalid = -1;

NativeSocket to_native(intptr_t h) noexcept {
    return static_cast<NativeSocket>(h);
}
intptr_t from_native(NativeSocket s) noexcept {
    return static_cast<intptr_t>(s);
}
void close_socket(NativeSocket s) noexcept {
    if (s >= 0) {
        ::close(s);
    }
}
void shutdown_socket(NativeSocket s) noexcept {
    if (s >= 0) {
        ::shutdown(s, SHUT_RDWR);
    }
}
bool ensure_winsock_initialized(std::string*) {
    return true;
}
void set_socket_timeouts(NativeSocket s, uint32_t timeout_ms) noexcept {
    struct timeval tv{};
    tv.tv_sec  = static_cast<long>(timeout_ms / 1000u);
    tv.tv_usec = static_cast<long>((timeout_ms % 1000u) * 1000u);
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}
#  if defined(MSG_NOSIGNAL)
constexpr int kSendFlags = MSG_NOSIGNAL;
#  else
constexpr int kSendFlags = 0;
#  endif
#endif

bool send_all(NativeSocket sock, const void* data, size_t len) noexcept {
    const auto* ptr = static_cast<const char*>(data);
    size_t sent_total = 0u;
    while (sent_total < len) {
        const size_t remain = len - sent_total;
        const int chunk = static_cast<int>(
            remain > static_cast<size_t>(std::numeric_limits<int>::max())
                ? static_cast<size_t>(std::numeric_limits<int>::max())
                : remain
        );
#if defined(_WIN32)
        const int n = ::send(sock, ptr + sent_total, chunk, kSendFlags);
        if (n <= 0) return false;
#else
        const ssize_t n = ::send(sock, ptr + sent_total, static_cast<size_t>(chunk), kSendFlags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
#endif
        sent_total += static_cast<size_t>(n);
    }
    return true;
}

bool send_all(NativeSocket sock, std::string_view sv) noexcept {
    return send_all(sock, sv.data(), sv.size());
}

bool send_http_chunk(NativeSocket sock, const void* data, size_t len) noexcept {
    if (len == 0u) return true;
    char hdr[32];
    const int hdr_len = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", len);
    if (hdr_len <= 0) return false;
    if (!send_all(sock, hdr, static_cast<size_t>(hdr_len))) return false;
    if (!send_all(sock, data, len)) return false;
    return send_all(sock, "\r\n", 2u);
}

// Non-blocking peer disconnect probe for buffered responses (Review Focus #4).
bool is_peer_disconnected(NativeSocket sock) noexcept {
#if !defined(_WIN32)
    if (sock < 0 || sock >= FD_SETSIZE) return false;
#endif
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(sock, &rfds);
    struct timeval tv{};
    tv.tv_sec  = 0;
    tv.tv_usec = 0;
#if defined(_WIN32)
    const int ready = ::select(0, &rfds, nullptr, nullptr, &tv);
#else
    const int ready = ::select(sock + 1, &rfds, nullptr, nullptr, &tv);
#endif
    if (ready < 0) return true;
    if (ready == 0) return false;
    char peek_buf = 0;
#if defined(_WIN32)
    const int n = ::recv(sock, &peek_buf, 1, MSG_PEEK);
    if (n == 0) return true;
    if (n < 0) {
        const int err = ::WSAGetLastError();
        return (err != WSAEWOULDBLOCK);
    }
#else
    const ssize_t n = ::recv(sock, &peek_buf, 1u, MSG_PEEK);
    if (n == 0) return true;
    if (n < 0) {
        return (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
    }
#endif
    return false;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1u);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1u);
    }
    return s;
}

bool is_blank_utf8(std::string_view s) noexcept {
    for (unsigned char c : s) {
        if (c > 0x20u) return false;
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\v' && c != '\f') {
            return false;
        }
    }
    return true;
}

const char* http_reason_phrase(int status_code) noexcept {
    switch (status_code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

void send_response(
    NativeSocket     sock,
    int              status_code,
    std::string_view content_type,
    const void*      body,
    size_t           body_len,
    std::string_view extra_headers = {}
) noexcept {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << ' ' << http_reason_phrase(status_code) << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body_len << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Connection: close\r\n";
    if (!extra_headers.empty()) {
        oss << extra_headers;
    }
    oss << "\r\n";
    const std::string hdr = oss.str();
    if (!send_all(sock, hdr)) return;
    if (body && body_len > 0u) {
        (void)send_all(sock, body, body_len);
    }
}

void send_json_response(
    NativeSocket     sock,
    int              status_code,
    std::string_view json_body
) noexcept {
    send_response(sock, status_code, "application/json; charset=utf-8",
                  json_body.data(), json_body.size());
}

void send_json_error(
    NativeSocket     sock,
    int              status_code,
    std::string_view err_type,
    std::string_view code,
    std::string_view message
) noexcept {
    std::ostringstream oss;
    oss << "{\"error\":{\"message\":\"" << HttpServer::json_escape(message)
        << "\",\"type\":\"" << HttpServer::json_escape(err_type)
        << "\",\"code\":\"" << HttpServer::json_escape(code) << "\"}}";
    send_json_response(sock, status_code, oss.str());
}

int status_to_http_code(orbiq_status_t st) noexcept {
    switch (st) {
        case ORBIQ_OK:                 return 200;
        case ORBIQ_ERR_INVALID_ARG:    return 400;
        case ORBIQ_ERR_NOT_FOUND:      return 404;
        case ORBIQ_ERR_UNSUPPORTED:    return 501;
        case ORBIQ_ERR_OOM:            return 503;
        default:                       return 500;
    }
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    std::vector<std::pair<std::string, std::string>> headers;

    std::string_view header(std::string_view lower_name) const noexcept {
        for (const auto& kv : headers) {
            if (kv.first == lower_name) return kv.second;
        }
        return {};
    }
};

enum class ReadReqResult {
    Ok,
    BadRequest,
    HeaderTooLarge,
    BodyTooLarge,
    IoError
};

bool decode_chunked_body(
    NativeSocket       sock,
    std::string&       buf,
    size_t             body_start,
    size_t             max_body_bytes,
    std::string&       out_body,
    ReadReqResult&     out_err
) {
    out_body.clear();
    size_t pos = body_start;
    auto ensure_bytes = [&](size_t needed_end) -> bool {
        char tmp[4096];
        while (buf.size() < needed_end) {
#if defined(_WIN32)
            const int n = ::recv(sock, tmp, static_cast<int>(sizeof(tmp)), 0);
            if (n <= 0) {
                out_err = ReadReqResult::IoError;
                return false;
            }
#else
            const ssize_t n = ::recv(sock, tmp, sizeof(tmp), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                out_err = ReadReqResult::IoError;
                return false;
            }
            if (n == 0) {
                out_err = ReadReqResult::IoError;
                return false;
            }
#endif
            buf.append(tmp, static_cast<size_t>(n));
            if (buf.size() > max_body_bytes + 128u * 1024u) {
                out_err = ReadReqResult::BodyTooLarge;
                return false;
            }
        }
        return true;
    };

    for (;;) {
        size_t line_end = std::string::npos;
        for (;;) {
            line_end = buf.find("\r\n", pos);
            if (line_end != std::string::npos) break;
            if (!ensure_bytes(buf.size() + 1u)) return false;
        }
        std::string_view size_line = trim_ascii(std::string_view(buf).substr(pos, line_end - pos));
        const size_t semi = size_line.find(';');
        if (semi != std::string_view::npos) size_line = trim_ascii(size_line.substr(0u, semi));
        if (size_line.empty()) {
            out_err = ReadReqResult::BadRequest;
            return false;
        }
        size_t chunk_len = 0u;
        for (char c : size_line) {
            uint8_t d = 0u;
            if (c >= '0' && c <= '9') d = static_cast<uint8_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint8_t>(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') d = static_cast<uint8_t>(10 + (c - 'A'));
            else {
                out_err = ReadReqResult::BadRequest;
                return false;
            }
            if (chunk_len > (max_body_bytes >> 4u) + 1u) {
                out_err = ReadReqResult::BodyTooLarge;
                return false;
            }
            chunk_len = (chunk_len << 4u) | d;
        }
        pos = line_end + 2u;
        if (chunk_len == 0u) {
            return true;
        }
        if (out_body.size() + chunk_len > max_body_bytes) {
            out_err = ReadReqResult::BodyTooLarge;
            return false;
        }
        if (!ensure_bytes(pos + chunk_len + 2u)) return false;
        out_body.append(buf, pos, chunk_len);
        if (buf[pos + chunk_len] != '\r' || buf[pos + chunk_len + 1u] != '\n') {
            out_err = ReadReqResult::BadRequest;
            return false;
        }
        pos += chunk_len + 2u;
    }
}

ReadReqResult read_http_request(
    NativeSocket sock,
    size_t       max_body_bytes,
    HttpRequest& out_req
) {
    constexpr size_t kMaxHeaderBytes = 64u * 1024u;
    std::string raw;
    raw.reserve(4096u);
    char tmp[4096];

    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
#if defined(_WIN32)
        const int n = ::recv(sock, tmp, static_cast<int>(sizeof(tmp)), 0);
        if (n <= 0) return ReadReqResult::IoError;
#else
        const ssize_t n = ::recv(sock, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return ReadReqResult::IoError;
        }
        if (n == 0) return ReadReqResult::IoError;
#endif
        raw.append(tmp, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (header_end == std::string::npos && raw.size() > kMaxHeaderBytes) {
            return ReadReqResult::HeaderTooLarge;
        }
    }

    const std::string_view hdr_block(raw.data(), header_end);
    const size_t first_crlf = hdr_block.find("\r\n");
    const std::string_view req_line =
        (first_crlf == std::string_view::npos) ? hdr_block : hdr_block.substr(0u, first_crlf);

    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) return ReadReqResult::BadRequest;
    const size_t sp2 = req_line.find(' ', sp1 + 1u);
    if (sp2 == std::string_view::npos) return ReadReqResult::BadRequest;

    out_req.method.assign(req_line.substr(0u, sp1));
    std::string_view target = req_line.substr(sp1 + 1u, sp2 - (sp1 + 1u));
    const size_t qpos = target.find('?');
    if (qpos != std::string_view::npos) target = target.substr(0u, qpos);
    out_req.path.assign(target);

    if (first_crlf != std::string_view::npos) {
        size_t pos = first_crlf + 2u;
        while (pos < hdr_block.size()) {
            size_t next = hdr_block.find("\r\n", pos);
            if (next == std::string_view::npos) next = hdr_block.size();
            const std::string_view line = hdr_block.substr(pos, next - pos);
            const size_t colon = line.find(':');
            if (colon != std::string_view::npos) {
                std::string k = to_lower_ascii(trim_ascii(line.substr(0u, colon)));
                std::string v(trim_ascii(line.substr(colon + 1u)));
                out_req.headers.emplace_back(std::move(k), std::move(v));
            }
            pos = next + 2u;
        }
    }

    const size_t body_start = header_end + 4u;
    const std::string te = to_lower_ascii(out_req.header("transfer-encoding"));
    if (te.find("chunked") != std::string::npos) {
        ReadReqResult err = ReadReqResult::Ok;
        if (!decode_chunked_body(sock, raw, body_start, max_body_bytes, out_req.body, err)) {
            return err;
        }
        return ReadReqResult::Ok;
    }

    const std::string_view cl_sv = out_req.header("content-length");
    if (!cl_sv.empty()) {
        size_t content_length = 0u;
        for (char c : cl_sv) {
            if (c < '0' || c > '9') return ReadReqResult::BadRequest;
            const size_t d = static_cast<size_t>(c - '0');
            if (d > max_body_bytes || content_length > (max_body_bytes - d) / 10u) {
                return ReadReqResult::BodyTooLarge;
            }
            content_length = content_length * 10u + d;
        }
        if (content_length > max_body_bytes) {
            return ReadReqResult::BodyTooLarge;
        }
        out_req.body.reserve(content_length);
        const size_t avail = raw.size() - body_start;
        if (avail > 0u) {
            out_req.body.append(raw, body_start, std::min(avail, content_length));
        }
        while (out_req.body.size() < content_length) {
            const size_t want = std::min(sizeof(tmp), content_length - out_req.body.size());
#if defined(_WIN32)
            const int n = ::recv(sock, tmp, static_cast<int>(want), 0);
            if (n <= 0) return ReadReqResult::IoError;
#else
            const ssize_t n = ::recv(sock, tmp, want, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                return ReadReqResult::IoError;
            }
            if (n == 0) return ReadReqResult::IoError;
#endif
            out_req.body.append(tmp, static_cast<size_t>(n));
        }
    }
    return ReadReqResult::Ok;
}

struct ScopedSession {
    orbiq_session_t* handle = nullptr;
    ~ScopedSession() {
        if (handle) orbiq_session_close(handle);
    }
};

void float_to_pcm16_le(const float* src, size_t n, std::vector<uint8_t>& dst) {
    dst.resize(n * 2u);
    for (size_t i = 0u; i < n; ++i) {
        float x = src[i];
        if (!std::isfinite(x)) x = 0.0f;
        x = std::clamp(x, -1.0f, 1.0f);
        const long q = std::lround(static_cast<double>(x) * 32767.0);
        const int16_t s = static_cast<int16_t>(std::clamp<long>(q, -32768L, 32767L));
        dst[2u * i]      = static_cast<uint8_t>(static_cast<uint16_t>(s) & 0xFFu);
        dst[2u * i + 1u] = static_cast<uint8_t>((static_cast<uint16_t>(s) >> 8u) & 0xFFu);
    }
}

} // namespace

// =============================================================================
// Static utilities
// =============================================================================

std::string HttpServer::json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool HttpServer::decode_base64(std::string_view b64, std::vector<uint8_t>& out) {
    out.clear();
    // Optional data URI prefix (`data:audio/wav;base64,...`)
    if (b64.rfind("data:", 0) == 0) {
        const size_t comma = b64.find(',');
        if (comma == std::string_view::npos) return false;
        b64 = b64.substr(comma + 1u);
    }

    auto decode_char = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return 26 + (c - 'a');
        if (c >= '0' && c <= '9') return 52 + (c - '0');
        if (c == '+' || c == '-') return 62;
        if (c == '/' || c == '_') return 63;
        return -1;
    };

    out.reserve((b64.size() * 3u) / 4u + 4u);
    uint32_t accum = 0u;
    int bits = 0;
    bool seen_pad = false;
    int pad_count = 0;

    for (unsigned char c : b64) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') {
            seen_pad = true;
            ++pad_count;
            if (pad_count > 2) return false;
            continue;
        }
        if (seen_pad) return false;
        const int v = decode_char(c);
        if (v < 0) return false;
        accum = (accum << 6u) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((accum >> bits) & 0xFFu));
        }
    }
    if (bits == 6) return false; // Invalid trailing single sextet
    return true;
}

// =============================================================================
// HttpServer lifecycle
// =============================================================================

HttpServer::HttpServer(orbiq_engine_t* engine, HttpServerConfig cfg)
    : engine_(engine), cfg_(std::move(cfg)) {}

HttpServer::~HttpServer() {
    stop();
}

orbiq_status_t HttpServer::start(std::string* err_out) {
    if (!engine_) {
        if (err_out) *err_out = "HttpServer requires a non-null orbiq_engine_t";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (running_.load(std::memory_order_acquire)) {
        if (err_out) *err_out = "HttpServer is already running";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (!ensure_winsock_initialized(err_out)) {
        return ORBIQ_ERR_IO;
    }

    struct addrinfo hints{};
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags    = AI_PASSIVE;

    const std::string port_str = std::to_string(cfg_.port);
    struct addrinfo* res = nullptr;
    const char* host_cstr = cfg_.host.empty() ? nullptr : cfg_.host.c_str();
    const int gai_rc = ::getaddrinfo(host_cstr, port_str.c_str(), &hints, &res);
    if (gai_rc != 0 || !res) {
        if (err_out) *err_out = "Failed to resolve HTTP bind address: " + cfg_.host;
        return ORBIQ_ERR_IO;
    }

    NativeSocket sock = kNativeInvalid;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        sock = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (sock == kNativeInvalid) continue;

        const int reuse = 1;
        ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR,
                     reinterpret_cast<const char*>(&reuse), sizeof(reuse));

        if (::bind(sock, ai->ai_addr, static_cast<int>(ai->ai_addrlen)) == 0) {
            break;
        }
        close_socket(sock);
        sock = kNativeInvalid;
    }
    ::freeaddrinfo(res);

    if (sock == kNativeInvalid) {
        if (err_out) *err_out = "Failed to bind HTTP socket on " + cfg_.host + ":" + port_str;
        return ORBIQ_ERR_IO;
    }

    if (::listen(sock, 64) != 0) {
        close_socket(sock);
        if (err_out) *err_out = "Failed to listen on HTTP socket";
        return ORBIQ_ERR_IO;
    }

    struct sockaddr_in bound_addr{};
    socklen_t addr_len = sizeof(bound_addr);
    if (::getsockname(sock, reinterpret_cast<struct sockaddr*>(&bound_addr), &addr_len) == 0) {
        bound_port_.store(ntohs(bound_addr.sin_port), std::memory_order_release);
    } else {
        bound_port_.store(cfg_.port, std::memory_order_release);
    }

    stop_requested_.store(false, std::memory_order_release);
    listen_sock_.store(from_native(sock), std::memory_order_release);
    running_.store(true, std::memory_order_release);

    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    return ORBIQ_OK;
}

void HttpServer::stop() noexcept {
    stop_requested_.store(true, std::memory_order_release);

    const SocketHandle ls = listen_sock_.exchange(kInvalidSocket, std::memory_order_acq_rel);
    if (ls != kInvalidSocket) {
        shutdown_socket(to_native(ls));
        close_socket(to_native(ls));
    }

    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }

    // Wake any blocked active client sockets so their handlers exit cleanly.
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        for (SocketHandle cs : active_client_socks_) {
            shutdown_socket(to_native(cs));
        }
    }

    // Wait for every active request worker to finish before returning (zero dangling engine_).
    {
        std::unique_lock<std::mutex> lk(clients_mu_);
        clients_cv_.wait(lk, [&]() { return active_workers_ == 0u; });
    }

    running_.store(false, std::memory_order_release);
    bound_port_.store(0u, std::memory_order_release);
}

void HttpServer::register_client(SocketHandle sock) {
    std::lock_guard<std::mutex> lk(clients_mu_);
    active_client_socks_.push_back(sock);
    ++active_workers_;
}

void HttpServer::unregister_client(SocketHandle sock) {
    std::lock_guard<std::mutex> lk(clients_mu_);
    auto it = std::find(active_client_socks_.begin(), active_client_socks_.end(), sock);
    if (it != active_client_socks_.end()) {
        active_client_socks_.erase(it);
    }
    if (active_workers_ > 0u) --active_workers_;
    if (active_workers_ == 0u) clients_cv_.notify_all();
}

void HttpServer::accept_loop() {
    while (!stop_requested_.load(std::memory_order_acquire)) {
        const SocketHandle ls = listen_sock_.load(std::memory_order_acquire);
        if (ls == kInvalidSocket) break;

        struct sockaddr_storage peer{};
        socklen_t peer_len = sizeof(peer);
        NativeSocket client = ::accept(to_native(ls),
                                       reinterpret_cast<struct sockaddr*>(&peer), &peer_len);
        if (client == kNativeInvalid) {
            if (stop_requested_.load(std::memory_order_acquire)) break;
            continue;
        }

        const int nodelay = 1;
        ::setsockopt(client, IPPROTO_TCP, TCP_NODELAY,
                     reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
        set_socket_timeouts(client, cfg_.read_timeout_ms);

        const SocketHandle ch = from_native(client);
        register_client(ch);
        try {
            std::thread([this, ch]() {
                this->handle_client(ch);
                close_socket(to_native(ch));
                this->unregister_client(ch);
            }).detach();
        } catch (...) {
            close_socket(client);
            unregister_client(ch);
        }
    }
}

void HttpServer::handle_client(SocketHandle client_sock) {
    const NativeSocket sock = to_native(client_sock);
    HttpRequest req;
    const ReadReqResult rres = read_http_request(sock, cfg_.max_body_bytes, req);
    if (rres != ReadReqResult::Ok) {
        switch (rres) {
            case ReadReqResult::HeaderTooLarge:
                send_json_error(sock, 431, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                                "HTTP request headers exceed limit");
                break;
            case ReadReqResult::BodyTooLarge:
                send_json_error(sock, 413, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                                "HTTP request body exceeds max_body_bytes");
                break;
            case ReadReqResult::BadRequest:
                send_json_error(sock, 400, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                                "Malformed HTTP request");
                break;
            case ReadReqResult::IoError:
            case ReadReqResult::Ok:
                break;
        }
        return;
    }

    if (req.method == "OPTIONS") {
        send_response(sock, 204, "text/plain", nullptr, 0u,
                      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                      "Access-Control-Allow-Headers: Content-Type, Authorization\r\n");
        return;
    }

    if (req.path == "/health") {
        if (req.method != "GET") {
            send_json_error(sock, 405, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                            "Use GET for /health");
            return;
        }
        handle_health(client_sock);
        return;
    }

    if (req.path == "/v1/models") {
        if (req.method != "GET") {
            send_json_error(sock, 405, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                            "Use GET for /v1/models");
            return;
        }
        handle_models(client_sock);
        return;
    }

    if (req.path == "/v1/audio/speech") {
        if (req.method != "POST") {
            send_json_error(sock, 405, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                            "Use POST for /v1/audio/speech");
            return;
        }
        handle_audio_speech(client_sock, req.body);
        return;
    }

    if (req.path == "/v1/chat/completions") {
        if (req.method != "POST") {
            send_json_error(sock, 405, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                            "Use POST for /v1/chat/completions");
            return;
        }
        handle_chat_completions(client_sock, req.body);
        return;
    }

    send_json_error(sock, 404, "not_found", "ORBIQ_ERR_NOT_FOUND",
                    "Unknown route: " + req.path);
}

std::string HttpServer::resolve_model_id(const orbiq_model_info_t& info) const {
    if (!cfg_.model_id.empty()) return cfg_.model_id;
    if (info.release_profile[0] != '\0') return std::string(info.release_profile);
    if (info.architecture[0] != '\0') return std::string(info.architecture);
    return "orbiq-model";
}

// =============================================================================
// Route Handlers
// =============================================================================

void HttpServer::handle_health(SocketHandle client_sock) {
    const NativeSocket sock = to_native(client_sock);
    orbiq_model_info_t info{};
    info.struct_size = sizeof(orbiq_model_info_t);
    const orbiq_status_t st = orbiq_engine_inspect(engine_, &info);
    if (st != ORBIQ_OK) {
        send_json_error(sock, 503, "server_error", orbiq_status_string(st),
                        orbiq_last_error());
        return;
    }

    std::ostringstream oss;
    oss << "{\"status\":\"ok\""
        << ",\"abi_version\":" << orbiq_abi_version()
        << ",\"model\":\"" << json_escape(resolve_model_id(info)) << "\""
        << ",\"architecture\":\"" << json_escape(info.architecture) << "\""
        << ",\"active_tier\":" << info.active_tier
        << ",\"tensor_count\":" << info.tensor_count
        << ",\"vram_used_bytes\":" << info.vram_used_bytes
        << ",\"vram_budget_bytes\":" << info.vram_budget_bytes
        << "}";
    send_json_response(sock, 200, oss.str());
}

void HttpServer::handle_models(SocketHandle client_sock) {
    const NativeSocket sock = to_native(client_sock);
    orbiq_model_info_t info{};
    info.struct_size = sizeof(orbiq_model_info_t);
    const orbiq_status_t st = orbiq_engine_inspect(engine_, &info);
    if (st != ORBIQ_OK) {
        send_json_error(sock, 500, "server_error", orbiq_status_string(st),
                        orbiq_last_error());
        return;
    }

    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[{"
        << "\"id\":\"" << json_escape(resolve_model_id(info)) << "\""
        << ",\"object\":\"model\""
        << ",\"owned_by\":\"orbiq\""
        << ",\"architecture\":\"" << json_escape(info.architecture) << "\""
        << ",\"release_profile\":\"" << json_escape(info.release_profile) << "\""
        << ",\"default_moe_codec\":\"" << json_escape(info.default_moe_codec) << "\""
        << ",\"shared_expert_codec\":\"" << json_escape(info.shared_expert_codec) << "\""
        << ",\"tensor_count\":" << info.tensor_count
        << ",\"has_audio_codec\":" << (info.has_audio_codec ? "true" : "false")
        << "}]}";
    send_json_response(sock, 200, oss.str());
}

void HttpServer::handle_audio_speech(SocketHandle client_sock, std::string_view body) {
    const NativeSocket sock = to_native(client_sock);

    core::JsonValue root;
    std::string parse_err;
    if (!core::JsonValue::parse(body, root, &parse_err) || !root.is_object()) {
        send_json_error(sock, 400, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                        parse_err.empty() ? "Request body must be a JSON object" : parse_err);
        return;
    }

    const core::JsonValue* input_v = root.find("input");
    if (!input_v || !input_v->is_string()) {
        send_json_error(sock, 400, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                        "Missing required string field 'input'");
        return;
    }
    const std::string input_text(input_v->as_string());
    if (input_text.empty() || is_blank_utf8(input_text)) {
        send_json_error(sock, 400, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                        "Field 'input' must not be empty or blank");
        return;
    }

    std::string response_format = "wav";
    if (const auto* fmt_v = root.find("response_format")) {
        if (!fmt_v->is_string()) {
            send_json_error(sock, 400, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                            "Field 'response_format' must be a string");
            return;
        }
        response_format = to_lower_ascii(fmt_v->as_string());
    }
    if (response_format != "wav" && response_format != "pcm" && response_format != "pcm_f32") {
        send_json_error(sock, 400, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                        "Unsupported response_format (supported: wav, pcm, pcm_f32)");
        return;
    }

    bool stream_chunks = (response_format != "wav");
    if (const auto* st_v = root.find("stream")) {
        if (st_v->is_bool()) stream_chunks = st_v->as_bool();
    }
    if (response_format == "wav") {
        // Standard RIFF WAV carries exact chunk length in the 44-byte header.
        stream_chunks = false;
    }

    orbiq_tts_params_t params{};
    orbiq_tts_params_default(&params);

    if (const auto* v = root.find("temperature"); v && v->is_number()) {
        params.temperature = static_cast<float>(v->as_double());
    }
    if (const auto* v = root.find("top_p"); v && v->is_number()) {
        params.top_p = static_cast<float>(v->as_double());
    }
    if (const auto* v = root.find("top_k"); v && v->is_int()) {
        params.top_k = static_cast<uint32_t>(std::max<int64_t>(0, v->as_int()));
    }
    if (const auto* v = root.find("repetition_penalty"); v && v->is_number()) {
        params.repetition_penalty = static_cast<float>(v->as_double());
    }
    if (const auto* v = root.find("max_audio_frames"); v && v->is_int()) {
        params.max_audio_frames = static_cast<uint32_t>(std::max<int64_t>(1, v->as_int()));
    } else if (const auto* v2 = root.find("max_frames"); v2 && v2->is_int()) {
        params.max_audio_frames = static_cast<uint32_t>(std::max<int64_t>(1, v2->as_int()));
    }
    if (const auto* v = root.find("seed"); v && v->is_int()) {
        params.seed = v->as_uint64();
    }

    std::vector<uint8_t> voice_ref_bytes;
    const core::JsonValue* ref_b64 = root.find("voice_ref_base64");
    if (!ref_b64) ref_b64 = root.find("reference_audio_base64");
    if (ref_b64 && !ref_b64->is_null()) {
        if (!ref_b64->is_string()) {
            send_json_error(sock, 400, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                            "Field 'voice_ref_base64' must be a base64 string");
            return;
        }
        if (!decode_base64(ref_b64->as_string(), voice_ref_bytes) || voice_ref_bytes.empty()) {
            send_json_error(sock, 400, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                            "Invalid base64 payload in 'voice_ref_base64'");
            return;
        }
        params.reference_wav_bytes = voice_ref_bytes.data();
        params.reference_wav_len   = voice_ref_bytes.size();
    }

    std::string ref_text;
    const core::JsonValue* ref_txt_v = root.find("ref_text");
    if (!ref_txt_v) ref_txt_v = root.find("reference_text");
    if (ref_txt_v && ref_txt_v->is_string()) {
        ref_text.assign(ref_txt_v->as_string());
        params.reference_text = ref_text.c_str();
    }

    ScopedSession session;
    orbiq_status_t st = orbiq_session_create(engine_, &session.handle);
    if (st != ORBIQ_OK) {
        send_json_error(sock, status_to_http_code(st), "server_error",
                        orbiq_status_string(st), orbiq_last_error());
        return;
    }

    orbiq_telemetry_t tel{};
    tel.struct_size = sizeof(orbiq_telemetry_t);

    if (stream_chunks) {
        struct StreamCtx {
            HttpServer*          server = nullptr;
            NativeSocket         sock   = kNativeInvalid;
            bool                 as_f32 = false;
            bool                 headers_sent = false;
            bool                 cancelled = false;
            std::vector<uint8_t> scratch;
        };
        StreamCtx ctx;
        ctx.server = this;
        ctx.sock   = sock;
        ctx.as_f32 = (response_format == "pcm_f32");

        auto cb = [](const float* samples, size_t n, uint32_t sample_rate, void* ud) -> int {
            auto* c = static_cast<StreamCtx*>(ud);
            if (c->server->is_stopping()) {
                c->cancelled = true;
                return 1;
            }
            if (!c->headers_sent) {
                std::ostringstream hdr;
                hdr << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: " << (c->as_f32 ? "application/octet-stream" : "audio/pcm") << "\r\n"
                    << "Transfer-Encoding: chunked\r\n"
                    << "X-Orbiq-Sample-Rate: " << (sample_rate > 0u ? sample_rate : 44100u) << "\r\n"
                    << "Access-Control-Allow-Origin: *\r\n"
                    << "Connection: close\r\n\r\n";
                if (!send_all(c->sock, hdr.str())) {
                    c->cancelled = true;
                    return 1;
                }
                c->headers_sent = true;
            }
            if (n == 0u || !samples) return 0;

            bool ok = false;
            if (c->as_f32) {
                ok = send_http_chunk(c->sock, samples, n * sizeof(float));
            } else {
                float_to_pcm16_le(samples, n, c->scratch);
                ok = send_http_chunk(c->sock, c->scratch.data(), c->scratch.size());
            }
            if (!ok) {
                c->cancelled = true;
                return 1; // Review Focus #4: immediately trigger ORBIQ_ERR_CANCELLED
            }
            return 0;
        };

        st = orbiq_session_synthesize_tts(
            session.handle, input_text.data(), input_text.size(), &params, cb, &ctx, &tel);
        if (st == ORBIQ_OK) {
            if (!ctx.headers_sent) {
                std::ostringstream hdr;
                hdr << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: " << (ctx.as_f32 ? "application/octet-stream" : "audio/pcm") << "\r\n"
                    << "Transfer-Encoding: chunked\r\n"
                    << "X-Orbiq-Sample-Rate: 44100\r\n"
                    << "Access-Control-Allow-Origin: *\r\n"
                    << "Connection: close\r\n\r\n";
                (void)send_all(sock, hdr.str());
            }
            (void)send_all(sock, "0\r\n\r\n", 5u);
        } else if (!ctx.headers_sent && !ctx.cancelled) {
            send_json_error(sock, status_to_http_code(st), "inference_error",
                            orbiq_status_string(st), orbiq_engine_last_error(engine_));
        }
        return;
    }

    // Buffered WAV / PCM response with non-blocking client disconnect detection.
    struct BufferCtx {
        HttpServer*        server      = nullptr;
        NativeSocket       sock        = kNativeInvalid;
        uint32_t           sample_rate = 44100u;
        bool               cancelled   = false;
        std::vector<float> pcm;
    };
    BufferCtx bctx;
    bctx.server = this;
    bctx.sock   = sock;

    auto buf_cb = [](const float* samples, size_t n, uint32_t sample_rate, void* ud) -> int {
        auto* c = static_cast<BufferCtx*>(ud);
        if (c->server->is_stopping() || is_peer_disconnected(c->sock)) {
            c->cancelled = true;
            return 1;
        }
        if (sample_rate > 0u) c->sample_rate = sample_rate;
        if (samples && n > 0u) {
            c->pcm.insert(c->pcm.end(), samples, samples + n);
        }
        return 0;
    };

    st = orbiq_session_synthesize_tts(
        session.handle, input_text.data(), input_text.size(), &params, buf_cb, &bctx, &tel);
    if (st == ORBIQ_ERR_CANCELLED || bctx.cancelled) {
        return;
    }
    if (st != ORBIQ_OK) {
        send_json_error(sock, status_to_http_code(st), "inference_error",
                        orbiq_status_string(st), orbiq_engine_last_error(engine_));
        return;
    }

    std::ostringstream extra;
    extra << "X-Orbiq-Sample-Rate: " << bctx.sample_rate << "\r\n"
          << "X-Orbiq-Samples: " << bctx.pcm.size() << "\r\n"
          << "X-Orbiq-TTFA-Ms: " << tel.ttfa_ms << "\r\n"
          << "X-Orbiq-Prefill-Ms: " << tel.prefill_ms << "\r\n"
          << "X-Orbiq-Decode-Ms: " << tel.decode_ms << "\r\n"
          << "X-Orbiq-RTF: " << tel.audio_rtf << "\r\n";

    if (response_format == "wav") {
        std::vector<uint8_t> wav_bytes;
        std::string wav_err;
        st = core::WavIo::encode_pcm16_bytes(bctx.pcm, bctx.sample_rate, wav_bytes, &wav_err);
        if (st != ORBIQ_OK) {
            send_json_error(sock, 500, "server_error", orbiq_status_string(st), wav_err);
            return;
        }
        send_response(sock, 200, "audio/wav", wav_bytes.data(), wav_bytes.size(), extra.str());
    } else if (response_format == "pcm") {
        std::vector<uint8_t> pcm16;
        float_to_pcm16_le(bctx.pcm.data(), bctx.pcm.size(), pcm16);
        send_response(sock, 200, "audio/pcm", pcm16.data(), pcm16.size(), extra.str());
    } else {
        send_response(sock, 200, "application/octet-stream",
                      bctx.pcm.data(), bctx.pcm.size() * sizeof(float), extra.str());
    }
}

void HttpServer::handle_chat_completions(SocketHandle client_sock, std::string_view body) {
    const NativeSocket sock = to_native(client_sock);

    core::JsonValue root;
    std::string parse_err;
    if (!core::JsonValue::parse(body, root, &parse_err) || !root.is_object()) {
        send_json_error(sock, 400, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                        parse_err.empty() ? "Request body must be a JSON object" : parse_err);
        return;
    }

    std::string prompt;
    if (const auto* msgs = root.find("messages"); msgs && msgs->is_array()) {
        for (const auto& m : msgs->as_array()) {
            if (!m.is_object()) continue;
            const auto* role = m.find("role");
            const auto* content = m.find("content");
            if (content && content->is_string() && !content->as_string().empty()) {
                if (!prompt.empty()) prompt.push_back('\n');
                if (role && role->is_string()) {
                    prompt.append(role->as_string());
                    prompt += ": ";
                }
                prompt.append(content->as_string());
            }
        }
    } else if (const auto* p = root.find("prompt"); p && p->is_string()) {
        prompt.assign(p->as_string());
    }

    if (prompt.empty() || is_blank_utf8(prompt)) {
        send_json_error(sock, 400, "invalid_request_error", "ORBIQ_ERR_INVALID_ARG",
                        "Missing non-empty 'messages' or 'prompt'");
        return;
    }

    orbiq_gen_params_t params{};
    orbiq_gen_params_default(&params);
    if (const auto* v = root.find("max_tokens"); v && v->is_int()) {
        params.max_new_tokens = static_cast<uint32_t>(std::max<int64_t>(1, v->as_int()));
    }
    if (const auto* v = root.find("temperature"); v && v->is_number()) {
        params.temperature = static_cast<float>(v->as_double());
    }
    if (const auto* v = root.find("top_p"); v && v->is_number()) {
        params.top_p = static_cast<float>(v->as_double());
    }
    if (const auto* v = root.find("top_k"); v && v->is_int()) {
        params.top_k = static_cast<uint32_t>(std::max<int64_t>(0, v->as_int()));
    }
    if (const auto* v = root.find("seed"); v && v->is_int()) {
        params.seed = v->as_uint64();
    }

    struct GenCtx {
        HttpServer*  server = nullptr;
        NativeSocket sock   = kNativeInvalid;
        std::string  text;
    };
    GenCtx gctx{this, sock, {}};

    auto tok_cb = [](int32_t, const char* text_utf8, size_t text_len, void* ud) -> int {
        auto* c = static_cast<GenCtx*>(ud);
        if (c->server->is_stopping() || is_peer_disconnected(c->sock)) return 1;
        if (text_utf8 && text_len > 0u) c->text.append(text_utf8, text_len);
        return 0;
    };

    orbiq_telemetry_t tel{};
    tel.struct_size = sizeof(orbiq_telemetry_t);
    const orbiq_status_t st = orbiq_engine_generate(
        engine_, prompt.data(), prompt.size(), &params, tok_cb, &gctx, &tel);
    if (st != ORBIQ_OK) {
        send_json_error(sock, status_to_http_code(st), "inference_error",
                        orbiq_status_string(st), orbiq_engine_last_error(engine_));
        return;
    }

    orbiq_model_info_t info{};
    info.struct_size = sizeof(orbiq_model_info_t);
    (void)orbiq_engine_inspect(engine_, &info);

    std::ostringstream oss;
    oss << "{\"id\":\"chatcmpl-orbiq\",\"object\":\"chat.completion\""
        << ",\"model\":\"" << json_escape(resolve_model_id(info)) << "\""
        << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
        << json_escape(gctx.text) << "\"},\"finish_reason\":\"stop\"}]"
        << ",\"usage\":{\"prompt_tokens\":" << tel.prompt_tokens
        << ",\"completion_tokens\":" << tel.generated_tokens
        << ",\"total_tokens\":" << (tel.prompt_tokens + tel.generated_tokens) << "}}";
    send_json_response(sock, 200, oss.str());
}

} // namespace orbiq::apps
