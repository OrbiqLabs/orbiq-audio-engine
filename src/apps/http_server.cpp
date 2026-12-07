#include "apps/http_server.h"

#include "core/json_reader.h"
#include "core/wav_io.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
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
#  include <poll.h>
#  include <sys/socket.h>
#  include <sys/time.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

namespace orbiq::apps {

namespace {

using SteadyClock = std::chrono::steady_clock;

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
void set_socket_timeouts(NativeSocket s, uint32_t rcv_ms, uint32_t snd_ms) noexcept {
    const DWORD rtv = static_cast<DWORD>(rcv_ms);
    const DWORD stv = static_cast<DWORD>(snd_ms);
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rtv), sizeof(rtv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&stv), sizeof(stv));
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
void set_socket_timeouts(NativeSocket s, uint32_t rcv_ms, uint32_t snd_ms) noexcept {
    struct timeval rtv{};
    rtv.tv_sec  = static_cast<long>(rcv_ms / 1000u);
    rtv.tv_usec = static_cast<long>((rcv_ms % 1000u) * 1000u);
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
    struct timeval stv{};
    stv.tv_sec  = static_cast<long>(snd_ms / 1000u);
    stv.tv_usec = static_cast<long>((snd_ms % 1000u) * 1000u);
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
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

// Wall-clock deadline-aware recv (Slowloris protection using WSAPoll/poll).
int recv_with_deadline(
    NativeSocket           sock,
    char*                  buf,
    size_t                 cap,
    SteadyClock::time_point deadline
) noexcept {
    for (;;) {
        const auto now = SteadyClock::now();
        if (now >= deadline) return -1;
        const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        const int wait_ms = static_cast<int>(std::clamp<long long>(rem_ms, 1LL, 250LL));
#if defined(_WIN32)
        WSAPOLLFD pfd{};
        pfd.fd     = sock;
        pfd.events = POLLRDNORM;
        const int pr = ::WSAPoll(&pfd, 1u, wait_ms);
        if (pr < 0) return -1;
        if (pr == 0) continue;
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) return -1;
        const int n = ::recv(sock, buf, static_cast<int>(cap), 0);
        return n;
#else
        struct pollfd pfd{};
        pfd.fd     = sock;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1u, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) continue;
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) return -1;
        const ssize_t n = ::recv(sock, buf, cap, 0);
        if (n < 0 && errno == EINTR) continue;
        return static_cast<int>(n);
#endif
    }
}

// Non-blocking peer disconnect probe without FD_SETSIZE limit (WSAPoll / poll).
bool is_peer_disconnected(NativeSocket sock) noexcept {
#if defined(_WIN32)
    if (sock == INVALID_SOCKET) return true;
    WSAPOLLFD pfd{};
    pfd.fd     = sock;
    pfd.events = POLLRDNORM;
    const int ready = ::WSAPoll(&pfd, 1u, 0);
    if (ready < 0) return true;
    if (ready == 0) return false;
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return true;
    if ((pfd.revents & POLLRDNORM) == 0) return false;
    char peek_buf = 0;
    const int n = ::recv(sock, &peek_buf, 1, MSG_PEEK);
    if (n == 0) return true;
    if (n < 0) {
        const int err = ::WSAGetLastError();
        return (err != WSAEWOULDBLOCK);
    }
    return false;
#else
    if (sock < 0) return true;
    struct pollfd pfd{};
    pfd.fd     = sock;
    pfd.events = POLLIN;
    const int ready = ::poll(&pfd, 1u, 0);
    if (ready < 0) return (errno != EINTR);
    if (ready == 0) return false;
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return true;
    if ((pfd.revents & POLLIN) == 0) return false;
    char peek_buf = 0;
    const ssize_t n = ::recv(sock, &peek_buf, 1u, MSG_PEEK);
    if (n == 0) return true;
    if (n < 0) {
        return (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
    }
    return false;
#endif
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

uint32_t clamp_u32_from_json(const core::JsonValue& v, uint32_t lo, uint32_t hi) noexcept {
    if (v.type() == core::JsonValue::Type::UInt) {
        const uint64_t u = v.as_uint64();
        if (u < static_cast<uint64_t>(lo)) return lo;
        if (u > static_cast<uint64_t>(hi)) return hi;
        return static_cast<uint32_t>(u);
    }
    const int64_t s = v.as_int();
    if (s < static_cast<int64_t>(lo)) return lo;
    if (s > static_cast<int64_t>(hi)) return hi;
    return static_cast<uint32_t>(s);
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
    NativeSocket            sock,
    std::string&            buf,
    size_t                  body_start,
    size_t                  max_body_bytes,
    SteadyClock::time_point deadline,
    std::string&            out_body,
    ReadReqResult&          out_err
) {
    out_body.clear();
    if (body_start > 0u) {
        buf.erase(0u, body_start);
    }
    size_t pos = 0u;

    auto ensure_bytes = [&](size_t needed_end) -> bool {
        char tmp[4096];
        while (buf.size() < needed_end) {
            const int n = recv_with_deadline(sock, tmp, sizeof(tmp), deadline);
            if (n <= 0) {
                out_err = ReadReqResult::IoError;
                return false;
            }
            buf.append(tmp, static_cast<size_t>(n));
            if (buf.size() > max_body_bytes + 128u * 1024u) {
                out_err = ReadReqResult::BodyTooLarge;
                return false;
            }
        }
        return true;
    };

    for (;;) {
        // Compact consumed prefix so `buf` stays bounded across many small chunks.
        if (pos > 0u) {
            buf.erase(0u, pos);
            pos = 0u;
        }
        size_t line_end = std::string::npos;
        for (;;) {
            line_end = buf.find("\r\n", pos);
            if (line_end != std::string::npos) break;
            if (buf.size() > 8192u) {
                out_err = ReadReqResult::BadRequest;
                return false;
            }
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
            // Consume optional chunked trailer headers up to terminating empty line `\r\n`.
            buf.erase(0u, pos);
            constexpr size_t kMaxTrailerBytes = 64u * 1024u;
            for (;;) {
                if (buf.size() >= 2u && buf[0] == '\r' && buf[1] == '\n') {
                    return true;
                }
                const size_t t_end = buf.find("\r\n\r\n");
                if (t_end != std::string::npos) {
                    return true;
                }
                if (buf.size() > kMaxTrailerBytes) {
                    out_err = ReadReqResult::HeaderTooLarge;
                    return false;
                }
                if (!ensure_bytes(buf.size() + 1u)) return false;
            }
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
    uint32_t     read_timeout_ms,
    HttpRequest& out_req
) {
    constexpr size_t kMaxHeaderBytes = 64u * 1024u;
    const auto deadline = SteadyClock::now() + std::chrono::milliseconds(
        std::max<uint32_t>(100u, read_timeout_ms));

    std::string raw;
    raw.reserve(4096u);
    char tmp[4096];

    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const int n = recv_with_deadline(sock, tmp, sizeof(tmp), deadline);
        if (n <= 0) return ReadReqResult::IoError;
        raw.append(tmp, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (header_end == std::string::npos && raw.size() > kMaxHeaderBytes) {
            return ReadReqResult::HeaderTooLarge;
        }
    }
    if (header_end > kMaxHeaderBytes) {
        return ReadReqResult::HeaderTooLarge;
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

    bool   has_te             = false;
    bool   te_chunked         = false;
    bool   has_cl             = false;
    size_t content_length     = 0u;
    bool   expect_continue    = false;

    if (first_crlf != std::string_view::npos) {
        size_t pos = first_crlf + 2u;
        while (pos < hdr_block.size()) {
            size_t next = hdr_block.find("\r\n", pos);
            if (next == std::string_view::npos) next = hdr_block.size();
            const std::string_view line = hdr_block.substr(pos, next - pos);
            const size_t colon = line.find(':');
            if (colon == std::string_view::npos) {
                return ReadReqResult::BadRequest;
            }
            std::string k = to_lower_ascii(trim_ascii(line.substr(0u, colon)));
            std::string v(trim_ascii(line.substr(colon + 1u)));

            if (k == "transfer-encoding") {
                has_te = true;
                const std::string v_low = to_lower_ascii(v);
                // RFC 9112: only `chunked` is supported and must be the final coding.
                if (v_low == "chunked") {
                    te_chunked = true;
                } else {
                    return ReadReqResult::BadRequest;
                }
            } else if (k == "content-length") {
                if (v.empty()) return ReadReqResult::BadRequest;
                size_t parsed_cl = 0u;
                for (char c : v) {
                    if (c < '0' || c > '9') return ReadReqResult::BadRequest;
                    const size_t d = static_cast<size_t>(c - '0');
                    if (d > max_body_bytes || parsed_cl > (max_body_bytes - d) / 10u) {
                        return ReadReqResult::BodyTooLarge;
                    }
                    parsed_cl = parsed_cl * 10u + d;
                }
                if (has_cl && parsed_cl != content_length) {
                    // Reject duplicate conflicting Content-Length (HTTP request smuggling).
                    return ReadReqResult::BadRequest;
                }
                has_cl = true;
                content_length = parsed_cl;
            } else if (k == "expect") {
                if (to_lower_ascii(v) == "100-continue") {
                    expect_continue = true;
                }
            }

            out_req.headers.emplace_back(std::move(k), std::move(v));
            pos = next + 2u;
        }
    }

    // RFC 9112 §6.3: reject simultaneous Transfer-Encoding and Content-Length.
    if (has_te && has_cl) {
        return ReadReqResult::BadRequest;
    }

    const size_t body_start = header_end + 4u;
    if (has_te && te_chunked) {
        if (expect_continue && raw.size() == body_start) {
            if (!send_all(sock, "HTTP/1.1 100 Continue\r\n\r\n")) {
                return ReadReqResult::IoError;
            }
        }
        ReadReqResult err = ReadReqResult::Ok;
        if (!decode_chunked_body(sock, raw, body_start, max_body_bytes, deadline, out_req.body, err)) {
            return err;
        }
        return ReadReqResult::Ok;
    }

    if (has_cl) {
        if (content_length > max_body_bytes) {
            return ReadReqResult::BodyTooLarge;
        }
        const size_t avail = raw.size() - body_start;
        if (expect_continue && avail < content_length) {
            if (!send_all(sock, "HTTP/1.1 100 Continue\r\n\r\n")) {
                return ReadReqResult::IoError;
            }
        }
        out_req.body.reserve(content_length);
        if (avail > 0u) {
            out_req.body.append(raw, body_start, std::min(avail, content_length));
        }
        while (out_req.body.size() < content_length) {
            const size_t want = std::min(sizeof(tmp), content_length - out_req.body.size());
            const int n = recv_with_deadline(sock, tmp, want, deadline);
            if (n <= 0) return ReadReqResult::IoError;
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
    uint32_t accum      = 0u;
    int      bits       = 0;
    size_t   data_chars = 0u;
    size_t   pad_chars  = 0u;
    bool     seen_pad   = false;
    int      last_val   = 0;

    for (unsigned char c : b64) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') {
            seen_pad = true;
            ++pad_chars;
            if (pad_chars > 2u) {
                out.clear();
                return false;
            }
            continue;
        }
        if (seen_pad) {
            out.clear();
            return false;
        }
        const int v = decode_char(c);
        if (v < 0) {
            out.clear();
            return false;
        }
        ++data_chars;
        last_val = v;
        accum = (accum << 6u) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((accum >> bits) & 0xFFu));
        }
    }

    if (data_chars == 0u) {
        out.clear();
        return false;
    }
    const size_t rem = data_chars % 4u;
    if (rem == 1u) {
        out.clear();
        return false;
    }
    if (pad_chars > 0u) {
        // Strict RFC 4648 padding: total length must be a multiple of 4.
        if (((data_chars + pad_chars) % 4u) != 0u) {
            out.clear();
            return false;
        }
    }
    // Enforce zero unused canonical trailing bits (RFC 4648 §3.5).
    if (rem == 2u && (last_val & 0x0F) != 0) {
        out.clear();
        return false;
    }
    if (rem == 3u && (last_val & 0x03) != 0) {
        out.clear();
        return false;
    }
    return true;
}

// =============================================================================
// HttpServer lifecycle (bounded worker pool + safe FD lifecycle)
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

    const int backlog = static_cast<int>(std::max<uint32_t>(64u, cfg_.max_queued_conns));
    if (::listen(sock, backlog) != 0) {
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

    const uint32_t n_workers = std::max<uint32_t>(1u, cfg_.max_workers);
    workers_.reserve(n_workers);
    for (uint32_t i = 0u; i < n_workers; ++i) {
        workers_.emplace_back(&HttpServer::worker_loop, this);
    }
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    return ORBIQ_OK;
}

void HttpServer::stop() noexcept {
    stop_requested_.store(true, std::memory_order_release);

    const SocketHandle ls = listen_sock_.exchange(kInvalidSocket, std::memory_order_acq_rel);
    if (ls != kInvalidSocket) {
        shutdown_socket(to_native(ls));
#if defined(_WIN32)
        // Windows WinSock requires closesocket() to wake a blocking accept().
        close_socket(to_native(ls));
#endif
    }

    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
#if !defined(_WIN32)
    if (ls != kInvalidSocket) {
        close_socket(to_native(ls));
    }
#endif

    // Wake every queued or active client socket safely while holding `clients_mu_`
    // (workers always call `unregister_client(ch)` BEFORE `close_socket`, preventing FD races).
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        for (SocketHandle cs : active_client_socks_) {
            shutdown_socket(to_native(cs));
        }
    }
    queue_cv_.notify_all();

    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();

    // Close any sockets that were never popped before shutdown.
    std::vector<SocketHandle> leftover;
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        while (!conn_queue_.empty()) {
            conn_queue_.pop_front();
        }
        leftover.swap(active_client_socks_);
    }
    for (SocketHandle cs : leftover) {
        close_socket(to_native(cs));
    }

    running_.store(false, std::memory_order_release);
    bound_port_.store(0u, std::memory_order_release);
}

void HttpServer::unregister_client(SocketHandle sock) {
    std::lock_guard<std::mutex> lk(clients_mu_);
    auto it = std::find(active_client_socks_.begin(), active_client_socks_.end(), sock);
    if (it != active_client_socks_.end()) {
        active_client_socks_.erase(it);
    }
}

void HttpServer::accept_loop() {
    const size_t max_q = std::max<uint32_t>(1u, cfg_.max_queued_conns);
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
        set_socket_timeouts(client, cfg_.read_timeout_ms, cfg_.read_timeout_ms);

        const SocketHandle ch = from_native(client);
        bool saturated = false;
        bool stopping  = false;
        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            if (stop_requested_.load(std::memory_order_acquire)) {
                stopping = true;
            } else if (conn_queue_.size() >= max_q) {
                saturated = true;
            } else {
                active_client_socks_.push_back(ch);
                conn_queue_.push_back(ch);
            }
        }
        if (stopping) {
            close_socket(client);
            break;
        }
        if (saturated) {
            set_socket_timeouts(client, 250u, 250u);
            send_json_error(client, 503, "server_error", "ORBIQ_ERR_OOM",
                            "Server busy: connection queue saturated");
            shutdown_socket(client);
            close_socket(client);
            continue;
        }
        queue_cv_.notify_one();
    }
}

void HttpServer::worker_loop() {
    for (;;) {
        SocketHandle ch = kInvalidSocket;
        {
            std::unique_lock<std::mutex> lk(clients_mu_);
            queue_cv_.wait(lk, [&]() {
                return !conn_queue_.empty() || stop_requested_.load(std::memory_order_acquire);
            });
            if (conn_queue_.empty() && stop_requested_.load(std::memory_order_acquire)) {
                return;
            }
            if (conn_queue_.empty()) continue;
            ch = conn_queue_.front();
            conn_queue_.pop_front();
        }
        if (!stop_requested_.load(std::memory_order_acquire)) {
            handle_client(ch);
        }
        // Always unregister BEFORE closing FD so `stop()` can never call `shutdown()` on a closed/reused FD.
        unregister_client(ch);
        close_socket(to_native(ch));
    }
}

void HttpServer::handle_client(SocketHandle client_sock) {
    const NativeSocket sock = to_native(client_sock);
    HttpRequest req;
    const ReadReqResult rres = read_http_request(
        sock, cfg_.max_body_bytes, cfg_.read_timeout_ms, req);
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
    if (info.recipe[0] != '\0') return std::string(info.recipe);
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
        << ",\"recipe\":\"" << json_escape(info.recipe) << "\""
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
        params.top_k = clamp_u32_from_json(*v, 0u, std::numeric_limits<uint32_t>::max());
    }
    if (const auto* v = root.find("repetition_penalty"); v && v->is_number()) {
        params.repetition_penalty = static_cast<float>(v->as_double());
    }
    if (const auto* v = root.find("max_audio_frames"); v && v->is_int()) {
        params.max_audio_frames = clamp_u32_from_json(*v, 1u, std::numeric_limits<uint32_t>::max());
    } else if (const auto* v2 = root.find("max_frames"); v2 && v2->is_int()) {
        params.max_audio_frames = clamp_u32_from_json(*v2, 1u, std::numeric_limits<uint32_t>::max());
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
        // Bounded per-request streaming queue decouples slow TCP socket writes from the synthesis
        // callback (supporting concurrent B > 1 sessions), guaranteeing bounded backpressure and
        // prompt cancellation on stalled or disconnected clients without affecting sibling streams.
        struct StreamQueue {
            HttpServer*                      server          = nullptr;
            NativeSocket                     sock            = kNativeInvalid;
            bool                             as_f32          = false;
            size_t                           max_chunks      = 64u;
            uint32_t                         send_timeout_ms = 5000u;

            std::mutex                       mu;
            std::condition_variable          cv_not_empty;
            std::condition_variable          cv_not_full;
            std::deque<std::vector<uint8_t>> queue;
            uint32_t                         sample_rate         = 44100u;
            bool                             producer_done       = false;
            bool                             producer_error      = false;
            bool                             abort_no_headers    = false;
            bool                             headers_sent        = false;
            bool                             writer_failed       = false;
            bool                             cancelled           = false;
        };

        StreamQueue sq;
        sq.server          = this;
        sq.sock            = sock;
        sq.as_f32          = (response_format == "pcm_f32");
        sq.max_chunks      = std::max<uint32_t>(1u, cfg_.stream_queue_chunks);
        sq.send_timeout_ms = std::max<uint32_t>(100u, cfg_.stream_send_timeout_ms);

        set_socket_timeouts(sock, cfg_.read_timeout_ms, sq.send_timeout_ms);

        std::thread writer_thr([&sq]() {
            auto emit_headers = [&](uint32_t sr) -> bool {
                std::ostringstream hdr;
                hdr << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: " << (sq.as_f32 ? "application/octet-stream" : "audio/pcm") << "\r\n"
                    << "Transfer-Encoding: chunked\r\n"
                    << "X-Orbiq-Sample-Rate: " << (sr > 0u ? sr : 44100u) << "\r\n"
                    << "Access-Control-Allow-Origin: *\r\n"
                    << "Connection: close\r\n\r\n";
                return send_all(sq.sock, hdr.str());
            };

            bool sent_hdr = false;
            for (;;) {
                std::vector<uint8_t> chunk;
                uint32_t sr = 44100u;
                bool done = false;
                bool abort_hdr = false;
                bool had_err = false;
                {
                    std::unique_lock<std::mutex> lk(sq.mu);
                    sq.cv_not_empty.wait(lk, [&]() {
                        return !sq.queue.empty() || sq.producer_done || sq.writer_failed;
                    });
                    if (sq.writer_failed) return;
                    sr = sq.sample_rate;
                    if (!sq.queue.empty()) {
                        chunk = std::move(sq.queue.front());
                        sq.queue.pop_front();
                        sq.cv_not_full.notify_one();
                    } else if (sq.producer_done) {
                        done      = true;
                        abort_hdr = sq.abort_no_headers;
                        had_err   = sq.producer_error;
                    }
                }
                if (done) {
                    if (!abort_hdr && !had_err) {
                        if (!sent_hdr) {
                            if (emit_headers(sr)) {
                                sent_hdr = true;
                                std::lock_guard<std::mutex> lk(sq.mu);
                                sq.headers_sent = true;
                            }
                        }
                        if (sent_hdr) {
                            (void)send_all(sq.sock, "0\r\n\r\n", 5u);
                        }
                    }
                    // When `had_err` is true and headers were already sent, intentionally omit
                    // the `0\r\n\r\n` terminator per RFC 9112 to signal premature truncation.
                    return;
                }
                if (!sent_hdr) {
                    if (!emit_headers(sr)) {
                        std::lock_guard<std::mutex> lk(sq.mu);
                        sq.writer_failed = true;
                        sq.cv_not_full.notify_all();
                        return;
                    }
                    sent_hdr = true;
                    {
                        std::lock_guard<std::mutex> lk(sq.mu);
                        sq.headers_sent = true;
                    }
                }
                if (!chunk.empty() && !send_http_chunk(sq.sock, chunk.data(), chunk.size())) {
                    std::lock_guard<std::mutex> lk(sq.mu);
                    sq.writer_failed = true;
                    sq.cv_not_full.notify_all();
                    return;
                }
            }
        });

        auto cb = [](const float* samples, size_t n, uint32_t sample_rate, void* ud) -> int {
            auto* q = static_cast<StreamQueue*>(ud);
            if (q->server->is_stopping()) {
                std::lock_guard<std::mutex> lk(q->mu);
                q->cancelled = true;
                return 1;
            }
            std::vector<uint8_t> encoded;
            if (samples && n > 0u) {
                if (q->as_f32) {
                    encoded.resize(n * sizeof(float));
                    std::memcpy(encoded.data(), samples, encoded.size());
                } else {
                    float_to_pcm16_le(samples, n, encoded);
                }
            }

            std::unique_lock<std::mutex> lk(q->mu);
            if (sample_rate > 0u) q->sample_rate = sample_rate;
            if (q->writer_failed) {
                q->cancelled = true;
                return 1;
            }
            const bool space_ok = q->cv_not_full.wait_for(
                lk, std::chrono::milliseconds(q->send_timeout_ms), [&]() {
                    return q->queue.size() < q->max_chunks ||
                           q->writer_failed ||
                           q->server->is_stopping();
                });
            if (!space_ok || q->writer_failed || q->server->is_stopping()) {
                q->cancelled     = true;
                q->writer_failed = true;
                lk.unlock();
                shutdown_socket(q->sock);
                q->cv_not_empty.notify_all();
                return 1;
            }
            q->queue.push_back(std::move(encoded));
            lk.unlock();
            q->cv_not_empty.notify_one();
            return 0;
        };

        st = orbiq_session_synthesize_tts(
            session.handle, input_text.data(), input_text.size(), &params, cb, &sq, &tel);
        const std::string synth_err = orbiq_last_error();

        {
            std::lock_guard<std::mutex> lk(sq.mu);
            sq.producer_done = true;
            if (st != ORBIQ_OK) {
                sq.producer_error = true;
                if (!sq.headers_sent) {
                    sq.queue.clear();
                    sq.abort_no_headers = true;
                }
            }
        }
        sq.cv_not_empty.notify_all();
        if (writer_thr.joinable()) writer_thr.join();

        if (st != ORBIQ_OK && !sq.headers_sent && !sq.cancelled) {
            send_json_error(sock, status_to_http_code(st), "inference_error",
                            orbiq_status_string(st), synth_err);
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
                        orbiq_status_string(st), orbiq_last_error());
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
        params.max_new_tokens = clamp_u32_from_json(*v, 1u, std::numeric_limits<uint32_t>::max());
    }
    if (const auto* v = root.find("temperature"); v && v->is_number()) {
        params.temperature = static_cast<float>(v->as_double());
    }
    if (const auto* v = root.find("top_p"); v && v->is_number()) {
        params.top_p = static_cast<float>(v->as_double());
    }
    if (const auto* v = root.find("top_k"); v && v->is_int()) {
        params.top_k = clamp_u32_from_json(*v, 0u, std::numeric_limits<uint32_t>::max());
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
                        orbiq_status_string(st), orbiq_last_error());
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
        << ",\"total_tokens\":" << (tel.prompt_tokens + tel.generated_tokens)
        << "}}";
    send_json_response(sock, 200, oss.str());
}

} // namespace orbiq::apps
