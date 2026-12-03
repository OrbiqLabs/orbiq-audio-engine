#ifndef ORBIQ_CORE_SHA256_H
#define ORBIQ_CORE_SHA256_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace orbiq::core {

class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept;
    void update(const uint8_t* data, size_t len) noexcept;
    void update(std::span<const uint8_t> data) noexcept { update(data.data(), data.size()); }
    void update(std::string_view text) noexcept {
        update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    }

    std::array<uint8_t, 32> finalize() noexcept;
    std::string             finalize_hex();

    static std::array<uint8_t, 32> digest(std::span<const uint8_t> data) noexcept;
    static std::string             hex(std::span<const uint8_t> data);
    static std::string             hex(std::string_view text);
    static std::string             to_hex(const std::array<uint8_t, 32>& digest_bytes);

private:
    void transform(const uint8_t block[64]) noexcept;

    uint32_t state_[8]{};
    uint64_t bit_count_ = 0ULL;
    uint8_t  buffer_[64]{};
    size_t   buffer_len_ = 0u;
};

} // namespace orbiq::core

#endif // ORBIQ_CORE_SHA256_H
