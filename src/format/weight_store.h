#ifndef ORBIQ_FORMAT_WEIGHT_STORE_H
#define ORBIQ_FORMAT_WEIGHT_STORE_H

#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace orbiq::format {

// Non-owning zero-copy byte view backed by a read-only memory mapping.
struct TensorSpan {
    const uint8_t* data = nullptr;
    size_t         size = 0u;

    bool empty() const noexcept { return data == nullptr || size == 0u; }

    std::span<const uint8_t> as_span() const noexcept {
        return {data, size};
    }
};

// Abstract Layer-1 weight container interface (`OmoeReader`, `TorchZipReader`).
class IWeightStore {
public:
    virtual ~IWeightStore() = default;

    virtual bool           is_open() const noexcept = 0;
    virtual size_t         tensor_count() const noexcept = 0;
    virtual bool           has_tensor(std::string_view name) const noexcept = 0;
    virtual uint64_t       file_size_bytes() const noexcept = 0;
    virtual TensorSpan     raw_slice(uint64_t offset, uint64_t nbytes) const noexcept = 0;
    virtual orbiq_status_t verify_integrity(bool full_sha256,
                                            std::string* err_out = nullptr) const = 0;
};

// Shared canonical string <-> enum helpers for `.omoe` v1 and `codec.pth`.
inline omoe_codec_id_t parse_omoe_codec_id(std::string_view s) noexcept {
    if (s == "RAW")             return OMOE_CODEC_RAW;
    if (s == "Q2_KWT_V4_W3")    return OMOE_CODEC_Q2_KWT_V4_W3;
    if (s == "Q2_KWT_ALU_F12")  return OMOE_CODEC_Q2_KWT_ALU_F12;
    if (s == "Q4_KWT_L16")      return OMOE_CODEC_Q4_KWT_L16;
    if (s == "Q2_KWT_ALU_IH2")  return OMOE_CODEC_Q2_KWT_ALU_IH2;
    return OMOE_CODEC_UNKNOWN;
}

inline std::string_view codec_id_to_string(omoe_codec_id_t id) noexcept {
    switch (id) {
        case OMOE_CODEC_RAW:            return "RAW";
        case OMOE_CODEC_Q2_KWT_V4_W3:   return "Q2_KWT_V4_W3";
        case OMOE_CODEC_Q2_KWT_ALU_F12: return "Q2_KWT_ALU_F12";
        case OMOE_CODEC_Q4_KWT_L16:     return "Q4_KWT_L16";
        case OMOE_CODEC_Q2_KWT_ALU_IH2: return "Q2_KWT_ALU_IH2";
        case OMOE_CODEC_UNKNOWN:
        default:                        return "UNKNOWN";
    }
}

inline omoe_rht_mode_t parse_omoe_rht_mode(std::string_view s) noexcept {
    if (s == "rht_256")  return OMOE_RHT_256;
    if (s == "rht_full") return OMOE_RHT_FULL;
    return OMOE_RHT_NONE;
}

inline omoe_dtype_t parse_omoe_dtype(std::string_view s) noexcept {
    if (s == "float32" || s == "FloatStorage")   return OMOE_DTYPE_FLOAT32;
    if (s == "float16" || s == "HalfStorage")    return OMOE_DTYPE_FLOAT16;
    if (s == "bfloat16" || s == "BFloat16Storage") return OMOE_DTYPE_BFLOAT16;
    if (s == "float64" || s == "DoubleStorage")  return OMOE_DTYPE_FLOAT64;
    if (s == "int8" || s == "CharStorage")       return OMOE_DTYPE_INT8;
    if (s == "uint8" || s == "ByteStorage")      return OMOE_DTYPE_UINT8;
    if (s == "int16" || s == "ShortStorage")     return OMOE_DTYPE_INT16;
    if (s == "int32" || s == "IntStorage")       return OMOE_DTYPE_INT32;
    if (s == "int64" || s == "LongStorage")      return OMOE_DTYPE_INT64;
    if (s == "bool" || s == "BoolStorage")       return OMOE_DTYPE_BOOL;
    return OMOE_DTYPE_NONE;
}

inline size_t dtype_element_bytes(omoe_dtype_t dt) noexcept {
    switch (dt) {
        case OMOE_DTYPE_FLOAT32:
        case OMOE_DTYPE_INT32:    return 4u;
        case OMOE_DTYPE_FLOAT16:
        case OMOE_DTYPE_BFLOAT16:
        case OMOE_DTYPE_INT16:    return 2u;
        case OMOE_DTYPE_FLOAT64:
        case OMOE_DTYPE_INT64:    return 8u;
        case OMOE_DTYPE_INT8:
        case OMOE_DTYPE_UINT8:
        case OMOE_DTYPE_BOOL:     return 1u;
        case OMOE_DTYPE_NONE:
        default:                  return 0u;
    }
}

inline omoe_tensor_role_t parse_omoe_role(std::string_view s) noexcept {
    if (s == "routed_expert_gate") return OMOE_ROLE_ROUTED_EXPERT_GATE;
    if (s == "routed_expert_up")   return OMOE_ROLE_ROUTED_EXPERT_UP;
    if (s == "routed_expert_down") return OMOE_ROLE_ROUTED_EXPERT_DOWN;
    if (s == "shared_expert")      return OMOE_ROLE_SHARED_EXPERT;
    if (s == "shared_expert_gate") return OMOE_ROLE_SHARED_EXPERT_GATE;
    if (s == "shared_expert_up")   return OMOE_ROLE_SHARED_EXPERT_UP;
    if (s == "shared_expert_down") return OMOE_ROLE_SHARED_EXPERT_DOWN;
    if (s == "dense")              return OMOE_ROLE_DENSE;
    if (s == "embedding")          return OMOE_ROLE_EMBEDDING;
    if (s == "lm_head")            return OMOE_ROLE_LM_HEAD;
    if (s == "norm")               return OMOE_ROLE_NORM;
    if (s == "router")             return OMOE_ROLE_ROUTER;
    if (s == "zero_mask")          return OMOE_ROLE_ZERO_MASK;
    if (s == "raw")                return OMOE_ROLE_RAW;
    return OMOE_ROLE_UNKNOWN;
}

// Deterministic non-zero 64-bit RHT seed matching `orbiq_moe.rht.make_rht_seed` bit-for-bit.
inline uint64_t make_rht_seed(uint32_t layer_idx, std::string_view proj) noexcept {
    uint64_t proj_id = 0ULL;
    if (proj == "gate")      proj_id = 1ULL;
    else if (proj == "up")   proj_id = 2ULL;
    else if (proj == "down") proj_id = 3ULL;
    else {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (unsigned char b : proj) {
            h ^= static_cast<uint64_t>(b);
            h *= 0x100000001B3ULL;
        }
        proj_id = (h != 0ULL) ? h : 1ULL;
    }
    const uint64_t seed =
        (static_cast<uint64_t>(layer_idx) + 1ULL) * 0x9E3779B97F4A7C15ULL +
        proj_id * 0xBF58476D1CE4E5B9ULL;
    return (seed != 0ULL) ? seed : 1ULL;
}

} // namespace orbiq::format

#endif // ORBIQ_FORMAT_WEIGHT_STORE_H
