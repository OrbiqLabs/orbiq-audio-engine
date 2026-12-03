/*
 * Orbiq Engine — Public `.omoe` v1 Binary Container Format Constants & Preamble
 *
 * Normative wire contract: OMOE_V1_SPEC.md (`OMOE0001`, 64-byte alignment).
 * Compatibility: Strict C11 (`-std=c11 -Wall -Wextra -Werror -Wpedantic`)
 *                and C++20 (`-std=c++20 -Wall -Wextra -Werror`).
 */

#ifndef ORBIQ_OMOE_FORMAT_H
#define ORBIQ_OMOE_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OMOE_MAGIC              "OMOE0001"
#define OMOE_MAGIC_LEN          8u
#define OMOE_VERSION            1u
#define OMOE_ALIGNMENT          64u
#define OMOE_PREAMBLE_SIZE      32u
#define OMOE_FLAG_HAS_ZERO_MASK (1u << 0)

/*
 * Fixed 32-byte little-endian file preamble (`struct.Struct("<8sIIIIQ")`).
 * Natural alignment of all fields yields zero padding (32 bytes exact).
 */
typedef struct omoe_preamble {
    char     magic[8];        /* "OMOE0001"                                 */
    uint32_t version;         /* Must equal OMOE_VERSION (1u)               */
    uint32_t flags;           /* Bitmask (bit 0 = OMOE_FLAG_HAS_ZERO_MASK)  */
    uint32_t header_len;      /* UTF-8 JSON header byte length              */
    uint32_t header_crc32;    /* IEEE CRC32 (zlib.crc32) of JSON header     */
    uint64_t payload_offset;  /* align_up(32 + header_len, OMOE_ALIGNMENT)  */
} omoe_preamble_t;

#if defined(__cplusplus)
static_assert(sizeof(omoe_preamble_t) == OMOE_PREAMBLE_SIZE,
              "omoe_preamble_t must be exactly 32 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(omoe_preamble_t) == OMOE_PREAMBLE_SIZE,
               "omoe_preamble_t must be exactly 32 bytes");
#endif

/* Canonical `.omoe` v1 codec identifiers. */
typedef enum omoe_codec_id {
    OMOE_CODEC_UNKNOWN       = 0,
    OMOE_CODEC_RAW           = 1, /* Uncompressed FP16 / FP32 / BF16 / etc.    */
    OMOE_CODEC_Q2_KWT_V4_W3  = 2, /* q2-fast: +-H4 x V=4 trellis (4 KB LUT)    */
    OMOE_CODEC_Q2_KWT_ALU_F12= 3, /* q2-pro:  0 B LUT coprime XOR-fold IH4 ALU */
    OMOE_CODEC_Q4_KWT_L16    = 4, /* q4-studio / dense / shared (4 KB Weyl-EM) */
    OMOE_CODEC_Q2_KWT_ALU_IH2= 5  /* 0 B LUT IH2-Tri SWAR ALU                  */
} omoe_codec_id_t;

/* Orthogonal Randomized Hadamard Transform (RHT) modes. */
typedef enum omoe_rht_mode {
    OMOE_RHT_NONE = 0,
    OMOE_RHT_256  = 1, /* Block-diagonal 256-wide normalized FWHT */
    OMOE_RHT_FULL = 2  /* Full-row K-wide normalized FWHT         */
} omoe_rht_mode_t;

/* Canonical tensor element dtypes shared across `.omoe` v1 and `codec.pth`. */
typedef enum omoe_dtype {
    OMOE_DTYPE_NONE    = 0,
    OMOE_DTYPE_FLOAT32 = 1,
    OMOE_DTYPE_FLOAT16 = 2,
    OMOE_DTYPE_BFLOAT16= 3,
    OMOE_DTYPE_FLOAT64 = 4,
    OMOE_DTYPE_INT8    = 5,
    OMOE_DTYPE_UINT8   = 6,
    OMOE_DTYPE_INT16   = 7,
    OMOE_DTYPE_INT32   = 8,
    OMOE_DTYPE_INT64   = 9,
    OMOE_DTYPE_BOOL    = 10
} omoe_dtype_t;

/* Canonical `.omoe` v1 tensor roles. */
typedef enum omoe_tensor_role {
    OMOE_ROLE_UNKNOWN            = 0,
    OMOE_ROLE_ROUTED_EXPERT_GATE = 1,
    OMOE_ROLE_ROUTED_EXPERT_UP   = 2,
    OMOE_ROLE_ROUTED_EXPERT_DOWN = 3,
    OMOE_ROLE_SHARED_EXPERT      = 4,
    OMOE_ROLE_SHARED_EXPERT_GATE = 5,
    OMOE_ROLE_SHARED_EXPERT_UP   = 6,
    OMOE_ROLE_SHARED_EXPERT_DOWN = 7,
    OMOE_ROLE_DENSE              = 8,
    OMOE_ROLE_EMBEDDING          = 9,
    OMOE_ROLE_LM_HEAD            = 10,
    OMOE_ROLE_NORM               = 11,
    OMOE_ROLE_ROUTER             = 12,
    OMOE_ROLE_ZERO_MASK          = 13,
    OMOE_ROLE_RAW                = 14
} omoe_tensor_role_t;

static inline uint64_t omoe_align_up(uint64_t value, uint64_t alignment) {
    if (alignment <= 1u) {
        return value;
    }
    return ((value + alignment - 1u) / alignment) * alignment;
}

#ifdef __cplusplus
}
#endif

#endif /* ORBIQ_OMOE_FORMAT_H */
