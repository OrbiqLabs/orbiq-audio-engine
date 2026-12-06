#include "core/json_reader.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace orbiq::core {
namespace {

constexpr int kMaxJsonDepth = 256;

void append_utf8_cp(std::string& dst, uint32_t cp) {
    if (cp <= 0x7Fu) {
        dst.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool parse_hex4(std::string_view s, size_t pos, uint32_t& out) noexcept {
    if (pos + 4u > s.size()) return false;
    uint32_t v = 0u;
    for (size_t i = 0u; i < 4u; ++i) {
        const char h = s[pos + i];
        v <<= 4;
        if (h >= '0' && h <= '9')      v |= static_cast<uint32_t>(h - '0');
        else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(h - 'a' + 10);
        else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(h - 'A' + 10);
        else return false;
    }
    out = v;
    return true;
}

bool parse_value_impl(JsonCursor& cur, JsonValue& out, int depth, std::string* err_out) {
    if (depth > kMaxJsonDepth) {
        if (err_out) *err_out = "JSON nesting exceeds maximum depth";
        return false;
    }
    const char c = cur.peek();
    if (c == '\0') {
        if (err_out) *err_out = "Unexpected end of JSON input";
        return false;
    }
    if (c == '"') {
        std::string str;
        if (!cur.parse_string(str, err_out)) return false;
        out = JsonValue::make_string(std::move(str));
        return true;
    }
    if (c == '{') {
        cur.consume('{');
        JsonValue::Object obj;
        if (cur.consume('}')) {
            out = JsonValue::make_object(std::move(obj));
            return true;
        }
        while (true) {
            std::string key;
            if (!cur.parse_string(key, err_out)) return false;
            if (!cur.consume(':')) {
                if (err_out) *err_out = "Expected ':' after JSON object key";
                return false;
            }
            JsonValue val;
            if (!parse_value_impl(cur, val, depth + 1, err_out)) return false;
            obj.emplace_back(std::move(key), std::move(val));
            if (cur.consume(',')) continue;
            if (cur.consume('}')) break;
            if (err_out) *err_out = "Expected ',' or '}' in JSON object";
            return false;
        }
        out = JsonValue::make_object(std::move(obj));
        return true;
    }
    if (c == '[') {
        cur.consume('[');
        JsonValue::Array arr;
        if (cur.consume(']')) {
            out = JsonValue::make_array(std::move(arr));
            return true;
        }
        while (true) {
            JsonValue elem;
            if (!parse_value_impl(cur, elem, depth + 1, err_out)) return false;
            arr.push_back(std::move(elem));
            if (cur.consume(',')) continue;
            if (cur.consume(']')) break;
            if (err_out) *err_out = "Expected ',' or ']' in JSON array";
            return false;
        }
        out = JsonValue::make_array(std::move(arr));
        return true;
    }
    if (c == 't' || c == 'f') {
        bool bv = false;
        if (!cur.parse_bool(bv, err_out)) return false;
        out = JsonValue::make_bool(bv);
        return true;
    }
    if (c == 'n') {
        if (!cur.parse_null(err_out)) return false;
        out = JsonValue::make_null();
        return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        const size_t start = cur.pos();
        // Probe whether number token contains '.' or 'e'/'E'.
        size_t scan = start;
        bool is_neg = false;
        bool is_float = false;
        if (scan < cur.size() && cur.slice(scan, 1u)[0] == '-') {
            is_neg = true;
            ++scan;
        }
        while (scan < cur.size()) {
            const char ch = cur.slice(scan, 1u)[0];
            if (ch >= '0' && ch <= '9') {
                ++scan;
            } else if (ch == '.' || ch == 'e' || ch == 'E') {
                is_float = true;
                break;
            } else {
                break;
            }
        }
        if (is_float) {
            double dv = 0.0;
            if (!cur.parse_double(dv, err_out)) return false;
            out = JsonValue::make_double(dv);
            return true;
        }
        if (is_neg) {
            int64_t iv = 0;
            if (!cur.parse_int64(iv, err_out)) return false;
            out = JsonValue::make_int(iv);
            return true;
        }
        uint64_t uv = 0ULL;
        if (!cur.parse_uint64(uv, err_out)) return false;
        if (uv <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            out = JsonValue::make_int(static_cast<int64_t>(uv));
        } else {
            out = JsonValue::make_uint(uv);
        }
        return true;
    }
    if (err_out) *err_out = "Unexpected token in JSON value";
    return false;
}

} // namespace

void JsonCursor::skip_ws() noexcept {
    while (p_ < s_.size()) {
        const char c = s_[p_];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            ++p_;
        } else {
            break;
        }
    }
}

char JsonCursor::peek() noexcept {
    skip_ws();
    return (p_ < s_.size()) ? s_[p_] : '\0';
}

bool JsonCursor::eof() noexcept {
    skip_ws();
    return p_ >= s_.size();
}

bool JsonCursor::consume(char expected) noexcept {
    skip_ws();
    if (p_ < s_.size() && s_[p_] == expected) {
        ++p_;
        return true;
    }
    return false;
}

bool JsonCursor::parse_string(std::string& out, std::string* err_out) {
    out.clear();
    if (!consume('"')) {
        if (err_out) *err_out = "Expected '\"' at start of JSON string";
        return false;
    }
    while (p_ < s_.size()) {
        const char c = s_[p_++];
        if (c == '"') return true;
        if (static_cast<unsigned char>(c) < 0x20u) {
            if (err_out) *err_out = "Unescaped control character in JSON string";
            return false;
        }
        if (c == '\\') {
            if (p_ >= s_.size()) {
                if (err_out) *err_out = "Unterminated escape sequence in JSON string";
                return false;
            }
            const char esc = s_[p_++];
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!parse_hex4(s_, p_, cp)) {
                        if (err_out) *err_out = "Invalid \\uXXXX escape in JSON string";
                        return false;
                    }
                    p_ += 4u;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (p_ + 6u <= s_.size() && s_[p_] == '\\' && s_[p_ + 1u] == 'u') {
                            uint32_t lo = 0u;
                            if (parse_hex4(s_, p_ + 2u, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                p_ += 6u;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                    }
                    append_utf8_cp(out, cp);
                    break;
                }
                default:
                    if (err_out) *err_out = "Unknown escape sequence in JSON string";
                    return false;
            }
        } else {
            out.push_back(c);
        }
    }
    if (err_out) *err_out = "Unterminated JSON string";
    return false;
}

bool JsonCursor::parse_bool(bool& out, std::string* err_out) {
    skip_ws();
    if (s_.substr(p_, 4u) == "true") {
        p_ += 4u;
        out = true;
        return true;
    }
    if (s_.substr(p_, 5u) == "false") {
        p_ += 5u;
        out = false;
        return true;
    }
    if (err_out) *err_out = "Expected JSON boolean literal";
    return false;
}

bool JsonCursor::parse_null(std::string* err_out) {
    skip_ws();
    if (s_.substr(p_, 4u) == "null") {
        p_ += 4u;
        return true;
    }
    if (err_out) *err_out = "Expected JSON null literal";
    return false;
}

bool JsonCursor::parse_int64(int64_t& out, std::string* err_out) {
    skip_ws();
    if (p_ >= s_.size()) {
        if (err_out) *err_out = "Expected JSON integer";
        return false;
    }
    const size_t start = p_;
    bool neg = false;
    if (s_[p_] == '-') {
        neg = true;
        ++p_;
    }
    if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') {
        p_ = start;
        if (err_out) *err_out = "Malformed JSON integer";
        return false;
    }
    uint64_t acc = 0ULL;
    const uint64_t limit = neg
        ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
        : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') {
        const uint64_t d = static_cast<uint64_t>(s_[p_] - '0');
        if (acc > (limit - d) / 10ULL) {
            p_ = start;
            if (err_out) *err_out = "JSON int64 overflow";
            return false;
        }
        acc = acc * 10ULL + d;
        ++p_;
    }
    if (neg) {
        out = (acc == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
            ? std::numeric_limits<int64_t>::min()
            : -static_cast<int64_t>(acc);
    } else {
        out = static_cast<int64_t>(acc);
    }
    return true;
}

bool JsonCursor::parse_uint64(uint64_t& out, std::string* err_out) {
    skip_ws();
    if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') {
        if (err_out) *err_out = "Expected unsigned JSON integer";
        return false;
    }
    const size_t start = p_;
    uint64_t acc = 0ULL;
    while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') {
        const uint64_t d = static_cast<uint64_t>(s_[p_] - '0');
        if (acc > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) {
            p_ = start;
            if (err_out) *err_out = "JSON uint64 overflow";
            return false;
        }
        acc = acc * 10ULL + d;
        ++p_;
    }
    out = acc;
    return true;
}

bool JsonCursor::parse_double(double& out, std::string* err_out) {
    skip_ws();
    const size_t start = p_;
    if (p_ < s_.size() && s_[p_] == '-') ++p_;
    if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') {
        p_ = start;
        if (err_out) *err_out = "Malformed JSON number";
        return false;
    }
    while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
    if (p_ < s_.size() && s_[p_] == '.') {
        ++p_;
        if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') {
            p_ = start;
            if (err_out) *err_out = "Malformed JSON fraction";
            return false;
        }
        while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
    }
    if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
        ++p_;
        if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
        if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') {
            p_ = start;
            if (err_out) *err_out = "Malformed JSON exponent";
            return false;
        }
        while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
    }
    std::string tmp(s_.substr(start, p_ - start));
    char* end_ptr = nullptr;
    errno = 0;
    const double v = std::strtod(tmp.c_str(), &end_ptr);
    if (end_ptr != tmp.c_str() + tmp.size() || !std::isfinite(v)) {
        p_ = start;
        if (err_out) *err_out = "Invalid floating-point JSON number";
        return false;
    }
    out = v;
    return true;
}

bool JsonCursor::skip_value(std::string* err_out) {
    const char c = peek();
    if (c == '\0') {
        if (err_out) *err_out = "Unexpected end of JSON while skipping value";
        return false;
    }
    if (c == '"') {
        std::string dummy;
        return parse_string(dummy, err_out);
    }
    if (c == '{' || c == '[') {
        char expected_close[kMaxJsonDepth];
        int depth = 0;
        bool in_str = false;
        while (p_ < s_.size()) {
            const char ch = s_[p_++];
            if (in_str) {
                if (ch == '\\') {
                    if (p_ >= s_.size()) {
                        if (err_out) *err_out = "Unterminated escape in skipped JSON string";
                        return false;
                    }
                    ++p_;
                } else if (ch == '"') {
                    in_str = false;
                }
                continue;
            }
            if (ch == '"') {
                in_str = true;
            } else if (ch == '{' || ch == '[') {
                if (depth >= kMaxJsonDepth) {
                    if (err_out) *err_out = "JSON nesting exceeds maximum depth";
                    return false;
                }
                expected_close[depth++] = (ch == '{') ? '}' : ']';
            } else if (ch == '}' || ch == ']') {
                if (depth <= 0 || expected_close[depth - 1] != ch) {
                    if (err_out) *err_out = "Mismatched JSON container bracket";
                    return false;
                }
                if (--depth == 0) return true;
            }
        }
        if (err_out) *err_out = "Unterminated JSON container";
        return false;
    }
    if (c == 't' || c == 'f') {
        bool bv = false;
        return parse_bool(bv, err_out);
    }
    if (c == 'n') {
        return parse_null(err_out);
    }
    double dv = 0.0;
    return parse_double(dv, err_out);
}

JsonValue JsonValue::make_bool(bool v) noexcept {
    JsonValue j;
    j.type_ = Type::Bool;
    j.b_ = v;
    return j;
}

JsonValue JsonValue::make_int(int64_t v) noexcept {
    JsonValue j;
    j.type_ = Type::Int;
    j.i_ = v;
    j.u_ = (v >= 0) ? static_cast<uint64_t>(v) : 0ULL;
    j.d_ = static_cast<double>(v);
    return j;
}

JsonValue JsonValue::make_uint(uint64_t v) noexcept {
    JsonValue j;
    j.type_ = Type::UInt;
    j.u_ = v;
    j.i_ = static_cast<int64_t>(v);
    j.d_ = static_cast<double>(v);
    return j;
}

JsonValue JsonValue::make_double(double v) noexcept {
    JsonValue j;
    j.type_ = Type::Double;
    j.d_ = v;
    return j;
}

JsonValue JsonValue::make_string(std::string v) noexcept {
    JsonValue j;
    j.type_ = Type::String;
    j.s_ = std::move(v);
    return j;
}

JsonValue JsonValue::make_array(Array v) noexcept {
    JsonValue j;
    j.type_ = Type::Array;
    j.arr_ = std::move(v);
    return j;
}

JsonValue JsonValue::make_object(Object v) noexcept {
    JsonValue j;
    j.type_ = Type::Object;
    j.obj_ = std::move(v);
    return j;
}

bool JsonValue::parse(std::string_view json_utf8, JsonValue& out, std::string* err_out) {
    JsonCursor cur(json_utf8);
    if (!parse_from_cursor(cur, out, err_out)) return false;
    if (!cur.eof()) {
        if (err_out) *err_out = "Unexpected trailing characters after JSON value";
        return false;
    }
    return true;
}

bool JsonValue::parse_from_cursor(JsonCursor& cur, JsonValue& out, std::string* err_out) {
    return parse_value_impl(cur, out, 0, err_out);
}

bool JsonValue::as_bool(bool def) const noexcept {
    return (type_ == Type::Bool) ? b_ : def;
}

int64_t JsonValue::as_int(int64_t def) const noexcept {
    if (type_ == Type::Int)    return i_;
    if (type_ == Type::UInt)   return static_cast<int64_t>(u_);
    if (type_ == Type::Double) return static_cast<int64_t>(d_);
    return def;
}

uint64_t JsonValue::as_uint64(uint64_t def) const noexcept {
    if (type_ == Type::UInt)   return u_;
    if (type_ == Type::Int)    return (i_ >= 0) ? static_cast<uint64_t>(i_) : def;
    if (type_ == Type::Double) return (d_ >= 0.0) ? static_cast<uint64_t>(d_) : def;
    return def;
}

double JsonValue::as_double(double def) const noexcept {
    if (type_ == Type::Double) return d_;
    if (type_ == Type::Int)    return static_cast<double>(i_);
    if (type_ == Type::UInt)   return static_cast<double>(u_);
    return def;
}

std::string_view JsonValue::as_string(std::string_view def) const noexcept {
    return (type_ == Type::String) ? std::string_view(s_) : def;
}

size_t JsonValue::size() const noexcept {
    if (type_ == Type::Array)  return arr_.size();
    if (type_ == Type::Object) return obj_.size();
    if (type_ == Type::String) return s_.size();
    return 0u;
}

const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    if (type_ != Type::Object) return nullptr;
    for (const auto& kv : obj_) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

} // namespace orbiq::core
