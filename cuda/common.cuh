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

__device__ __forceinline__ u32 bfe_u16_12(u32 v) { u32 r; asm("bfe.u32 %0, %1, 12, 16;" : "=r"(r) : "r"(v)); return r; }
__device__ __forceinline__ u32 bfe_u16_8 (u32 v) { u32 r; asm("bfe.u32 %0, %1,  8, 16;" : "=r"(r) : "r"(v)); return r; }
__device__ __forceinline__ u32 bfe_u16_4 (u32 v) { u32 r; asm("bfe.u32 %0, %1,  4, 16;" : "=r"(r) : "r"(v)); return r; }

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

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* p) {
    uint4 d;
    asm("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w) : "l"(p));
    return d;
}

__device__ __forceinline__ uint2 ld_ca_u2(const uint2* p) {
    uint2 d;
    asm("ld.global.ca.v2.u32 {%0, %1}, [%2];"
        : "=r"(d.x), "=r"(d.y) : "l"(p));
    return d;
}

__device__ __forceinline__ u16 ld_ca_u16(const u16* p) {
    u16 d;
    asm("ld.global.ca.u16 %0, [%1];" : "=h"(d) : "l"(p));
    return d;
}

__device__ __forceinline__ u32 ld_ca_u32(const u32* p) {
    u32 d;
    asm("ld.global.ca.u32 %0, [%1];" : "=r"(d) : "l"(p));
    return d;
}

__device__ __forceinline__ void st_release_sys_u32(u32* p, u32 v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ u32 ld_acquire_sys_u32(const u32* p) {
    u32 d;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(d) : "l"(p) : "memory");
    return d;
}

__device__ __forceinline__ float4 ld_cv_f4(const float4* p) {
    float4 d;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w) : "l"(p) : "memory");
    return d;
}

__device__ __forceinline__ void h2_to_f2(u32 h2, float& f0, float& f1) {
    const u16 lo = (u16)(h2 & 0xFFFFu);
    const u16 hi = (u16)(h2 >> 16u);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
}

__device__ __forceinline__ u32 f2_to_h2(float f0, float f1) {
    u16 lo, hi;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(lo) : "f"(f0));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hi) : "f"(f1));
    return (u32)lo | ((u32)hi << 16u);
}

__device__ __forceinline__ void split_f32_dual_f16(float x, u16& hi, u16& lo) {
    if (!(x >= -65504.0f && x <= 65504.0f)) {
        const float xc = (x > 65504.0f) ? 65504.0f : ((x < -65504.0f) ? -65504.0f : 0.0f);
        hi = f32_to_fp16(xc);
        lo = (u16)0u;
        return;
    }
    hi = f32_to_fp16(x);
    lo = f32_to_fp16(x - fp16_to_f32(hi));
}

__device__ __forceinline__ void split_f4_dual_h2(float4 fv, uint2& o_hi, uint2& o_lo) {
    u16 h0, l0, h1, l1, h2, l2, h3, l3;
    split_f32_dual_f16(fv.x, h0, l0);
    split_f32_dual_f16(fv.y, h1, l1);
    split_f32_dual_f16(fv.z, h2, l2);
    split_f32_dual_f16(fv.w, h3, l3);
    o_hi.x = (u32)h0 | ((u32)h1 << 16u);
    o_hi.y = (u32)h2 | ((u32)h3 << 16u);
    o_lo.x = (u32)l0 | ((u32)l1 << 16u);
    o_lo.y = (u32)l2 | ((u32)l3 << 16u);
}

__device__ __forceinline__ float read_weight_f32(const void* ptr, u32 idx, i32 is_f32) {
    return (is_f32 != 0)
        ? reinterpret_cast<const float*>(ptr)[idx]
        : fp16_to_f32(reinterpret_cast<const u16*>(ptr)[idx]);
}

__device__ __forceinline__ float read_weight_f32_or_one(const void* ptr, u32 idx, i32 is_f32) {
    return (ptr != nullptr) ? read_weight_f32(ptr, idx, is_f32) : 1.0f;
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

__device__ __forceinline__ i32 compute_block_sum_warp(i32 v0, i32 v1) {
    i32 lsum = dp4a_u8s8(0x01010101u, v0, dp4a_u8s8(0x01010101u, v1, 0));
    return warp_reduce_sum_i32_xor(lsum);
}

__device__ __forceinline__ void warp_reduce_argmax_f32(float& val, i32& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        const i32   oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ float block_reduce_sum_f32(float val, float* smem) {
    const int lane = (int)(threadIdx.x & 31u);
    const int wid  = (int)(threadIdx.x >> 5u);
    const int nw   = ((int)blockDim.x + 31) >> 5;
    val = warp_reduce_sum_f32(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    float tot = ((int)threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) {
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ void rope_rotate_pair(float& x0, float& x1, float c, float s) {
    const float y0 = fmaf(x0, c, -x1 * s);
    const float y1 = fmaf(x1, c,  x0 * s);
    x0 = y0;
    x1 = y1;
}

__device__ __forceinline__ void sincos_f64_to_f32(double x, float& sn_out, float& cs_out) {
    double dn;
    asm("cvt.rni.f64.f64 %0, %1;" : "=d"(dn) : "d"(x * 0.6366197723675813430755350534900574));
    const u32 q = (u32)((unsigned long long)(long long)dn) & 3u;
    double r = fma(-dn, 1.57079632679489655799898173427209258, x);
    r        = fma(-dn, 6.12323399573676588613032966137500146e-17, r);
    const float rf = (float)r;
    const float r2 = rf * rf;
    float s = fmaf(r2, -2.5052108385441718e-8f, 2.7557319223985893e-6f);
    s = fmaf(r2, s, -1.9841269841269841e-4f);
    s = fmaf(r2, s,  8.3333333333333332e-3f);
    s = fmaf(r2, s, -1.6666666666666666e-1f);
    s = fmaf(rf * r2, s, rf);
    float c = fmaf(r2, -2.7557319223985893e-7f, 2.4801587301587302e-5f);
    c = fmaf(r2, c, -1.3888888888888889e-3f);
    c = fmaf(r2, c,  4.1666666666666664e-2f);
    c = fmaf(r2, c, -5.0000000000000000e-1f);
    c = fmaf(r2, c,  1.0f);
    float sn = (q & 1u) ? c : s;
    float cs = (q & 1u) ? -s : c;
    if (q & 2u) { sn = -sn; cs = -cs; }
    sn_out = sn;
    cs_out = cs;
}

__device__ __forceinline__ float sin_sq_f32(float x) {
    const double xd = (double)x;
    double dn;
    asm("cvt.rni.f64.f64 %0, %1;" : "=d"(dn) : "d"(xd * 0.6366197723675813430755350534900574));
    const u32 q = (u32)((unsigned long long)(long long)dn) & 1u;
    double r = fma(-dn, 1.57079632679489655799898173427209258, xd);
    r        = fma(-dn, 6.12323399573676588613032966137500146e-17, r);
    const float rf = (float)r;
    const float r2 = rf * rf;
    float v;
    if (q == 0u) {
        float s = fmaf(r2, -2.5052108385441718e-8f, 2.7557319223985893e-6f);
        s = fmaf(r2, s, -1.9841269841269841e-4f);
        s = fmaf(r2, s,  8.3333333333333332e-3f);
        s = fmaf(r2, s, -1.6666666666666666e-1f);
        v = fmaf(rf * r2, s, rf);
    } else {
        float c = fmaf(r2, -2.7557319223985893e-7f, 2.4801587301587302e-5f);
        c = fmaf(r2, c, -1.3888888888888889e-3f);
        c = fmaf(r2, c,  4.1666666666666664e-2f);
        c = fmaf(r2, c, -5.0000000000000000e-1f);
        v = fmaf(r2, c,  1.0f);
    }
    return v * v;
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
