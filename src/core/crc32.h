#ifndef ORBIQ_CORE_CRC32_H
#define ORBIQ_CORE_CRC32_H

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace orbiq::core {

// IEEE 802.3 CRC32 (matches Python `zlib.crc32` / `OMOE_V1_SPEC.md`).
uint32_t crc32_ieee_update(uint32_t crc, const uint8_t* data, size_t len) noexcept;
uint32_t crc32_ieee(std::span<const uint8_t> data) noexcept;
uint32_t crc32_ieee(std::string_view text) noexcept;

} // namespace orbiq::core

#endif // ORBIQ_CORE_CRC32_H
