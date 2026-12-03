#include "core/crc32.h"

#include <array>

namespace orbiq::core {
namespace {

constexpr std::array<uint32_t, 256> make_crc32_table() noexcept {
    std::array<uint32_t, 256> tbl{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        tbl[i] = c;
    }
    return tbl;
}

constexpr auto kCrc32Table = make_crc32_table();

} // namespace

uint32_t crc32_ieee_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return crc;
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        c = kCrc32Table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

uint32_t crc32_ieee(std::span<const uint8_t> data) noexcept {
    return crc32_ieee_update(0u, data.data(), data.size());
}

uint32_t crc32_ieee(std::string_view text) noexcept {
    return crc32_ieee_update(
        0u, reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

} // namespace orbiq::core
