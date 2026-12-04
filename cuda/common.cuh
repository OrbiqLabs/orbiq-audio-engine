// Orbiq Engine — Header-Free CUDA Device Primitives (`cuda/common.cuh`)
//
// Strict invariants:
//   - Zero CUDA Toolkit headers (no <cuda_fp16.h>, <stdint.h>, etc.)
//   - Strict IEEE-754 precision (`fast_math = false`)
//   - All kernels verified `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0` (`loc = 0 B`)

#ifndef ORBIQ_CUDA_COMMON_CUH
#define ORBIQ_CUDA_COMMON_CUH

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef signed char        i8;
typedef short              i16;
typedef int                i32;
typedef long long          i64;

// Must match `orbiq::cuda::DeviceExpertSlot` byte-for-byte (56 bytes, 8-byte aligned).
struct DeviceExpertSlotDev {
    u64 gw;
    u64 gs;
    u64 uw;
    u64 us;
    u64 dw;
    u64 ds;
    u32 n_active;
    u32 down_padded_k;
};

__device__ __forceinline__ float fp16_to_f32(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ u16 f32_to_fp16(float f) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ i32 dp4a_s8s8(i32 a, i32 b, i32 c) {
    i32 d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ i32 dp4a_u8s8(u32 a, i32 b, i32 c) {
    i32 d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ u32 prmt_b32(u32 a, u32 b, u32 sel) {
    u32 d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ u32 shfr32(u32 lo, u32 hi, u32 shift) {
    return __funnelshift_r(lo, hi, shift);
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 d;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w) : "l"(p));
    return d;
}

__device__ __forceinline__ uint2 ld_cs_u2(const uint2* p) {
    uint2 d;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];"
        : "=r"(d.x), "=r"(d.y) : "l"(p));
    return d;
}

__device__ __forceinline__ u16 ld_cs_u16(const u16* p) {
    u16 d;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(d) : "l"(p));
    return d;
}

__device__ __forceinline__ u32 ld_cs_u32(const u32* p) {
    u32 d;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(d) : "l"(p));
    return d;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_min_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ i32 warp_reduce_sum_i32_down(i32 v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ i32 warp_reduce_sum_i32_xor(i32 v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// 2-op zero-carry two's-complement negation for strictly-nonzero packed int8x4
__device__ __forceinline__ i32 negate_i8x4_fast(u32 w, u32 m) {
    const u32 add_m = (m * 0x00204081u) & 0x01010101u;
    const u32 xor_m = add_m * 255u;
    return (i32)((w ^ xor_m) + add_m);
}

// 2-op zero-carry negation for packed strictly-nonzero int8x2 pair in u32
__device__ __forceinline__ i32 negate_kwt_pair(u32 w01, u32 s0, u32 s1) {
    const u32 add_m = (s0 ? 0x00000101u : 0u) | (s1 ? 0x01010000u : 0u);
    const u32 xor_m = (s0 ? 0x0000FFFFu : 0u) | (s1 ? 0xFFFF0000u : 0u);
    return (i32)((w01 ^ xor_m) + add_m);
}

__device__ __forceinline__ u32 ext16(u32 lo, u32 hi, u32 bi) {
    if (bi == 0u)  return lo & 0xFFFFu;
    if (bi == 16u) return lo >> 16u;
    if (bi < 16u)  return (lo >> bi) & 0xFFFFu;
    return ((lo >> bi) | (hi << (32u - bi))) & 0xFFFFu;
}

// Deterministic SplitMix64 mixing matching `orbiq_moe.rht.splitmix64` bit-for-bit
__device__ __forceinline__ u64 splitmix64_dev(u64 x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ void apply_splitmix_signs8(float v[8], u32 b, u32 lane, u64 seed) {
    const u64 mask = splitmix64_dev(seed ^ (((u64)b << 2u) | (u64)(lane >> 3u)));
    const u32 bit0 = (lane & 7u) << 3u;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        if ((mask >> (bit0 + i)) & 1ULL) v[i] = -v[i];
    }
}

__device__ __forceinline__ void fwht256_warp_unscaled(float v[8], u32 lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    const float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
    const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
    v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            const float p = __shfl_xor_sync(0xFFFFFFFFu, v[i], d);
            v[i] = (lane & (u32)d) ? (p - v[i]) : (v[i] + p);
        }
    }
}

__device__ __forceinline__ void fwht2_reg(float& a, float& b) {
    const float u = a + b, v = a - b;
    a = u; b = v;
}

__device__ __forceinline__ void fwht4_reg(float& x0, float& x1, float& x2, float& x3) {
    const float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
    x0 = a0 + a2; x1 = a1 + a3; x2 = a0 - a2; x3 = a1 - a3;
}

__device__ __forceinline__ void fwht8_reg(
    float& x0, float& x1, float& x2, float& x3,
    float& x4, float& x5, float& x6, float& x7
) {
    fwht4_reg(x0, x1, x2, x3);
    fwht4_reg(x4, x5, x6, x7);
    fwht2_reg(x0, x4); fwht2_reg(x1, x5); fwht2_reg(x2, x6); fwht2_reg(x3, x7);
}

__device__ __forceinline__ i32 pack_i8x4(i32 a, i32 b, i32 c, i32 d) {
    return (i32)(
        ((u32)(a & 0xFF))
        | (((u32)(b & 0xFF)) << 8u)
        | (((u32)(c & 0xFF)) << 16u)
        | (((u32)(d & 0xFF)) << 24u)
    );
}

__device__ __forceinline__ i32 quant_i8_127(float v, float inv_sc) {
    i32 q = __float2int_rn(v * inv_sc);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

// Symmetric per-256-block INT8 quantization + exact int32 block sum.
// Degenerate zero/non-finite block emits exact scale = 0.0f, q = 0, sum = 0 (zero NaN).
__device__ __forceinline__ void quant_warp_i8_sum(
    const float v[8],
    float scale_mult,
    i32* __restrict__ dst_i8x4,
    float* __restrict__ dst_sc,
    i32* __restrict__ dst_sum,
    u32 lane
) {
    float m = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) m = fmaxf(m, fabsf(v[i]));
    m = warp_reduce_max_f32(m);
    const bool valid = (m > 0.0f) && isfinite(m);
    const float inv_sc = valid ? (127.0f / m) : 0.0f;
    const float x_sc = valid ? ((m / 127.0f) * scale_mult) : 0.0f;

    const i32 d0 = pack_i8x4(
        valid ? quant_i8_127(v[0], inv_sc) : 0,
        valid ? quant_i8_127(v[1], inv_sc) : 0,
        valid ? quant_i8_127(v[2], inv_sc) : 0,
        valid ? quant_i8_127(v[3], inv_sc) : 0
    );
    const i32 d1 = pack_i8x4(
        valid ? quant_i8_127(v[4], inv_sc) : 0,
        valid ? quant_i8_127(v[5], inv_sc) : 0,
        valid ? quant_i8_127(v[6], inv_sc) : 0,
        valid ? quant_i8_127(v[7], inv_sc) : 0
    );
    dst_i8x4[lane * 2u + 0u] = d0;
    dst_i8x4[lane * 2u + 1u] = d1;

    if (dst_sum != nullptr) {
        i32 lsum = dp4a_u8s8(0x01010101u, d0, dp4a_u8s8(0x01010101u, d1, 0));
        lsum = warp_reduce_sum_i32_down(lsum);
        if (lane == 0u) {
            *dst_sc = x_sc;
            *dst_sum = lsum;
        }
    } else if (lane == 0u) {
        *dst_sc = x_sc;
    }
}

#endif // ORBIQ_CUDA_COMMON_CUH
