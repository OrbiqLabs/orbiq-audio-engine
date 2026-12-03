#include "core/sha256.h"

#include <cstring>

namespace orbiq::core {
namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, unsigned int n) noexcept {
    return (x >> n) | (x << (32u - n));
}

} // namespace

void Sha256::reset() noexcept {
    state_[0]   = 0x6a09e667u;
    state_[1]   = 0xbb67ae85u;
    state_[2]   = 0x3c6ef372u;
    state_[3]   = 0xa54ff53au;
    state_[4]   = 0x510e527fu;
    state_[5]   = 0x9b05688cu;
    state_[6]   = 0x1f83d9abu;
    state_[7]   = 0x5be0cd19u;
    bit_count_  = 0ULL;
    buffer_len_ = 0u;
}

void Sha256::transform(const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8)  |
               (static_cast<uint32_t>(block[i * 4 + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t s1    = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch    = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0    = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return;
    bit_count_ += static_cast<uint64_t>(len) * 8ULL;

    size_t offset = 0u;
    if (buffer_len_ > 0u) {
        const size_t need = 64u - buffer_len_;
        const size_t take = (len < need) ? len : need;
        std::memcpy(buffer_ + buffer_len_, data, take);
        buffer_len_ += take;
        offset += take;
        if (buffer_len_ == 64u) {
            transform(buffer_);
            buffer_len_ = 0u;
        }
    }

    while (offset + 64u <= len) {
        transform(data + offset);
        offset += 64u;
    }

    if (offset < len) {
        buffer_len_ = len - offset;
        std::memcpy(buffer_, data + offset, buffer_len_);
    }
}

std::array<uint8_t, 32> Sha256::finalize() noexcept {
    uint8_t pad[64];
    std::memcpy(pad, buffer_, buffer_len_);
    size_t idx = buffer_len_;
    pad[idx++] = 0x80u;
    if (idx > 56u) {
        std::memset(pad + idx, 0, 64u - idx);
        transform(pad);
        idx = 0u;
    }
    std::memset(pad + idx, 0, 56u - idx);

    for (int i = 0; i < 8; ++i) {
        pad[56 + i] = static_cast<uint8_t>((bit_count_ >> (56 - 8 * i)) & 0xFFu);
    }
    transform(pad);

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
        out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
        out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
        out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(state_[i] & 0xFFu);
    }
    reset();
    return out;
}

std::string Sha256::to_hex(const std::array<uint8_t, 32>& digest_bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0u; i < 32u; ++i) {
        out[i * 2u + 0u] = kHex[digest_bytes[i] >> 4];
        out[i * 2u + 1u] = kHex[digest_bytes[i] & 0x0Fu];
    }
    return out;
}

std::string Sha256::finalize_hex() {
    return to_hex(finalize());
}

std::array<uint8_t, 32> Sha256::digest(std::span<const uint8_t> data) noexcept {
    Sha256 ctx;
    ctx.update(data);
    return ctx.finalize();
}

std::string Sha256::hex(std::span<const uint8_t> data) {
    return to_hex(digest(data));
}

std::string Sha256::hex(std::string_view text) {
    return hex(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(text.data()), text.size()));
}

} // namespace orbiq::core
