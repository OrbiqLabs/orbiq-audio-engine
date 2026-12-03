#ifndef ORBIQ_CORE_JSON_READER_H
#define ORBIQ_CORE_JSON_READER_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace orbiq::core {

// Streaming zero-allocation UTF-8 JSON cursor (handles RFC 8259 strings, UTF-16
// surrogate pairs, full signed int64 and unsigned uint64 ranges, doubles, and skipping).
class JsonCursor {
public:
    explicit JsonCursor(std::string_view input) noexcept : s_(input) {}

    void   skip_ws() noexcept;
    char   peek() noexcept;
    bool   eof() noexcept;
    size_t pos() const noexcept { return p_; }
    size_t size() const noexcept { return s_.size(); }
    bool   consume(char expected) noexcept;

    bool parse_string(std::string& out, std::string* err_out = nullptr);
    bool parse_bool(bool& out, std::string* err_out = nullptr);
    bool parse_null(std::string* err_out = nullptr);
    bool parse_int64(int64_t& out, std::string* err_out = nullptr);
    bool parse_uint64(uint64_t& out, std::string* err_out = nullptr);
    bool parse_double(double& out, std::string* err_out = nullptr);
    bool skip_value(std::string* err_out = nullptr);

    std::string_view slice(size_t start, size_t len) const noexcept {
        return s_.substr(start, len);
    }

private:
    std::string_view s_;
    size_t           p_ = 0u;
};

// Lightweight owning JSON DOM value built on `JsonCursor`.
class JsonValue {
public:
    enum class Type {
        Null,
        Bool,
        Int,
        UInt,
        Double,
        String,
        Array,
        Object
    };

    using Array  = std::vector<JsonValue>;
    using Object = std::vector<std::pair<std::string, JsonValue>>;

    JsonValue() noexcept = default;

    static JsonValue make_null() noexcept { return JsonValue{}; }
    static JsonValue make_bool(bool v) noexcept;
    static JsonValue make_int(int64_t v) noexcept;
    static JsonValue make_uint(uint64_t v) noexcept;
    static JsonValue make_double(double v) noexcept;
    static JsonValue make_string(std::string v) noexcept;
    static JsonValue make_array(Array v) noexcept;
    static JsonValue make_object(Object v) noexcept;

    static bool parse(std::string_view json_utf8, JsonValue& out, std::string* err_out = nullptr);
    static bool parse_from_cursor(JsonCursor& cur, JsonValue& out, std::string* err_out = nullptr);

    Type type() const noexcept { return type_; }
    bool is_null() const noexcept { return type_ == Type::Null; }
    bool is_bool() const noexcept { return type_ == Type::Bool; }
    bool is_int() const noexcept { return type_ == Type::Int || type_ == Type::UInt; }
    bool is_double() const noexcept { return type_ == Type::Double; }
    bool is_number() const noexcept {
        return type_ == Type::Int || type_ == Type::UInt || type_ == Type::Double;
    }
    bool is_string() const noexcept { return type_ == Type::String; }
    bool is_array() const noexcept { return type_ == Type::Array; }
    bool is_object() const noexcept { return type_ == Type::Object; }

    bool             as_bool(bool def = false) const noexcept;
    int64_t          as_int(int64_t def = 0) const noexcept;
    uint64_t         as_uint64(uint64_t def = 0ULL) const noexcept;
    double           as_double(double def = 0.0) const noexcept;
    std::string_view as_string(std::string_view def = {}) const noexcept;
    const Array&     as_array() const noexcept { return arr_; }
    const Object&    as_object() const noexcept { return obj_; }

    size_t           size() const noexcept;
    const JsonValue* find(std::string_view key) const noexcept;
    bool             contains(std::string_view key) const noexcept { return find(key) != nullptr; }

private:
    Type        type_ = Type::Null;
    bool        b_    = false;
    int64_t     i_    = 0;
    uint64_t    u_    = 0ULL;
    double      d_    = 0.0;
    std::string s_;
    Array       arr_;
    Object      obj_;
};

} // namespace orbiq::core

#endif // ORBIQ_CORE_JSON_READER_H
