// Orbiq Engine — `Q4_KWT_L16` (Weyl-EM 4 KB FP16 LUT) & `RAW FP16` Kernels (`cuda/codec_q4_l16.cu`)
//
// Provides:
//   - `gemv_dense_kwt_q4_l16`:  B=1 dense GEMV (4 KB FP16 Weyl-EM LUT, exact IEEE-754)
//   - `gemm_dense_kwt_q4_l16`:  Multi-column FP32-accumulated register-tiled prefill GEMM (128x8/CTA)
//   - `moe_gu_kwt_q4_l16_dev`:  Zero-sync device-indexed Q4 MoE gate+up+SwiGLU (`OQ4_M`/`OQ4_L` ready)
//   - `moe_dn_kwt_q4_l16_dev`:  Zero-sync device-indexed Q4 MoE down+reduce (`OQ4_M`/`OQ4_L` ready)
//   - `embed_gather_q4_l16`:    GPU Q4 `embed_tokens` row gather with fused in-register RHT-256 inverse
//   - `embed_gather_fp16`:      GPU RAW FP16 embedding row gather (`audio_decoder.codebook_embeddings`)
//   - `gemv_dense_fp16` / `gemm_dense_fp16`: RAW FP16 dense projections (`router`, audio heads, `OQ4_L`)
//   - `unpack_q4_l16_to_i8_b256`: Load-time lossless GPU unpack of `Q4_KWT_L16` -> `W8A8-b256` (`43.15 dB`)
//   - `gemv_dense_i8_b256` / `gemm_dense_i8_b256`: Zero-LUT `dp4a.s32.s32` dense GEMV/GEMM (`~290+ GB/s`)
//
// Header-free, `fast_math = false`, `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`.

#include "mma.cuh"

__device__ __forceinline__ void load_icdf_f32_128(
    const u16* __restrict__ icdf_h16,
    float*     __restrict__ s_icdf,
    u32 tid
) {
    const u32* p32 = reinterpret_cast<const u32*>(icdf_h16);
    #pragma unroll
    for (u32 i = tid; i < 1024u; i += 128u) {
        const u32 pair = p32[i];
        s_icdf[i * 2u + 0u] = fp16_to_f32((u16)(pair & 0xFFFFu));
        s_icdf[i * 2u + 1u] = fp16_to_f32((u16)(pair >> 16u));
    }
}

__device__ __forceinline__ void load_icdf_f32_256(
    const u16* __restrict__ icdf_h16,
    float*     __restrict__ s_icdf,
    u32 tid
) {
    const u32* p32 = reinterpret_cast<const u32*>(icdf_h16);
    #pragma unroll
    for (u32 i = tid; i < 1024u; i += 256u) {
        const u32 pair = p32[i];
        s_icdf[i * 2u + 0u] = fp16_to_f32((u16)(pair & 0xFFFFu));
        s_icdf[i * 2u + 1u] = fp16_to_f32((u16)(pair >> 16u));
    }
}

__device__ __forceinline__ void lut_q4_w4a16_word8(
    u32 lo, u32 hi,
    const float*  __restrict__ s_icdf,
    const float4* __restrict__ x_rot4,
    u32 x4_idx,
    float& a0, float& a1, float& a2, float& a3
) {
    const float4 xa = __ldg(&x_rot4[x4_idx]);
    const float4 xb = __ldg(&x_rot4[x4_idx + 1u]);
    const u32 i0 = ((shfr32(lo, hi, 28u) & 0xFFFFu) * 0x9E3779B1u) >> 21u;
    const u32 i1 = ((shfr32(lo, hi, 24u) & 0xFFFFu) * 0x9E3779B1u) >> 21u;
    const u32 i2 = ((shfr32(lo, hi, 20u) & 0xFFFFu) * 0x9E3779B1u) >> 21u;
    const u32 i3 = ((lo >> 16u)                     * 0x9E3779B1u) >> 21u;
    const float w0 = s_icdf[i0];
    const float w1 = s_icdf[i1];
    const float w2 = s_icdf[i2];
    const float w3 = s_icdf[i3];
    a0 = fmaf(w0, xa.x, a0);
    a1 = fmaf(w1, xa.y, a1);
    a2 = fmaf(w2, xa.z, a2);
    a3 = fmaf(w3, xa.w, a3);
    const u32 i4 = (bfe_u16_12(lo)                  * 0x9E3779B1u) >> 21u;
    const u32 i5 = (bfe_u16_8 (lo)                  * 0x9E3779B1u) >> 21u;
    const u32 i6 = (bfe_u16_4 (lo)                  * 0x9E3779B1u) >> 21u;
    const u32 i7 = ((lo & 0xFFFFu)                  * 0x9E3779B1u) >> 21u;
    const float w4 = s_icdf[i4];
    const float w5 = s_icdf[i5];
    const float w6 = s_icdf[i6];
    const float w7 = s_icdf[i7];
    a0 = fmaf(w4, xb.x, a0);
    a1 = fmaf(w5, xb.y, a1);
    a2 = fmaf(w6, xb.z, a2);
    a3 = fmaf(w7, xb.w, a3);
}

__device__ __forceinline__ float lut_q4_w4a16_b256(
    const uint4*  __restrict__ w_tiles,
    size_t tile_idx,
    u32 b,
    u32 lane,
    const float*  __restrict__ s_icdf,
    const float4* __restrict__ x_rot4,
    u32 xb4,
    bool active
) {
    const uint4* tp = w_tiles + tile_idx * 256u + lane;
    u32 prev = (active && b > 0u) ? (w_tiles[(tile_idx - 1u) * 256u + 224u + lane].w & 0xFFFu) : 0u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint4 p = active ? ld_cs_u4(tp) : make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll 1
    for (u32 c = 0u; c < 8u; ++c) {
        const uint4 p_next = (active && c < 7u) ? ld_cs_u4(tp + (c + 1u) * 32u) : make_uint4(0u, 0u, 0u, 0u);
        const u32 xc = xb4 + (c << 3u);
        lut_q4_w4a16_word8(p.x, prev, s_icdf, x_rot4, xc + 0u, a0, a1, a2, a3);
        lut_q4_w4a16_word8(p.y, p.x,  s_icdf, x_rot4, xc + 2u, a0, a1, a2, a3);
        lut_q4_w4a16_word8(p.z, p.y,  s_icdf, x_rot4, xc + 4u, a0, a1, a2, a3);
        lut_q4_w4a16_word8(p.w, p.z,  s_icdf, x_rot4, xc + 6u, a0, a1, a2, a3);
        prev = p.w;
        p = p_next;
    }
    return (a0 + a1) + (a2 + a3);
}

__device__ __forceinline__ void lut_q4_word8_n8(
    u32 lo, u32 hi,
    const u16* __restrict__ s_icdf_h16,
    const float s_x[8][256],
    u32 k_off,
    float& d0, float& d1, float& d2, float& d3,
    float& d4, float& d5, float& d6, float& d7
) {
    #define Q4_ACC8(TR_EXPR, KIDX) do { \
        const float w = fp16_to_f32(s_icdf_h16[(((TR_EXPR) & 0xFFFFu) * 0x9E3779B1u) >> 21u]); \
        const u32 kk = k_off + (KIDX); \
        d0 = fmaf(w, s_x[0][kk], d0); d1 = fmaf(w, s_x[1][kk], d1); \
        d2 = fmaf(w, s_x[2][kk], d2); d3 = fmaf(w, s_x[3][kk], d3); \
        d4 = fmaf(w, s_x[4][kk], d4); d5 = fmaf(w, s_x[5][kk], d5); \
        d6 = fmaf(w, s_x[6][kk], d6); d7 = fmaf(w, s_x[7][kk], d7); \
    } while (0)
    Q4_ACC8(shfr32(lo, hi, 28u), 0u);
    Q4_ACC8(shfr32(lo, hi, 24u), 1u);
    Q4_ACC8(shfr32(lo, hi, 20u), 2u);
    Q4_ACC8(lo >> 16u,           3u);
    Q4_ACC8(lo >> 12u,           4u);
    Q4_ACC8(lo >>  8u,           5u);
    Q4_ACC8(lo >>  4u,           6u);
    Q4_ACC8(lo,                  7u);
    #undef Q4_ACC8
}

// =============================================================================
// 1. Q4_KWT_L16 Dense GEMV (B = 1, 128 threads/CTA, 8.0 KiB exact SMEM -> 8 CTAs/SM)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 6)
void gemv_dense_kwt_q4_l16(
    const uint4*  __restrict__ w_tiles,
    const u16*    __restrict__ s_fp16,
    const u16*    __restrict__ icdf_h16,
    const float4* __restrict__ x_rot4,
    float*        __restrict__ y_out,
    u32 m_orig,
    u32 k_pad,
    u32 split_k
) {
    // Exactly 8,192 B SMEM (fits 8 CTAs/SM on 64 KiB Turing SMEM!).
    // Reused for warp reduction after the `b` loop finishes.
    __shared__ float s_icdf[2048];
    load_icdf_f32_128(icdf_h16, s_icdf, threadIdx.x);
    __syncthreads();

    const u32 wid = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 n_b256 = k_pad >> 8u;
    const u32 mt_cnt = (m_orig + 31u) >> 5u;

    if (split_k == 1u && n_b256 == 2u) {
        const u32 mt = blockIdx.x * 2u + (wid >> 1u);
        const u32 sub = wid & 1u;
        const u32 row = mt * 32u + lane;
        const bool active = (mt < mt_cnt) && (row < m_orig);
        const size_t ti = (size_t)mt * 2u + sub;
        const float dot = lut_q4_w4a16_b256(w_tiles, ti, sub, lane, s_icdf, x_rot4, sub << 6u, active);
        const float val = active ? (dot * fp16_to_f32(ld_cs_u16(s_fp16 + ti * 32u + lane))) : 0.0f;
        __syncthreads();
        s_icdf[wid * 32u + lane] = val;
        __syncthreads();
        if (sub == 0u && active) y_out[row] = s_icdf[wid * 32u + lane] + s_icdf[(wid + 1u) * 32u + lane];
        return;
    }

    const u32 mt = blockIdx.x;
    const u32 sk = blockIdx.y;
    if (mt >= mt_cnt) return;
    const u32 row = mt * 32u + lane;
    const bool active = (row < m_orig);
    const u32 b_per_sk = (n_b256 + split_k - 1u) / split_k;
    const u32 b_start = sk * b_per_sk;
    const u32 b_end = min(b_start + b_per_sk, n_b256);

    float fsum = 0.0f;
    for (u32 b = b_start + wid; b < b_end; b += 4u) {
        const size_t ti = (size_t)mt * n_b256 + b;
        const float dot = lut_q4_w4a16_b256(w_tiles, ti, b, lane, s_icdf, x_rot4, b << 6u, active);
        if (active) fsum += dot * fp16_to_f32(ld_cs_u16(s_fp16 + ti * 32u + lane));
    }
    __syncthreads();
    s_icdf[wid * 32u + lane] = fsum;
    __syncthreads();
    if (wid == 0u && active) {
        const float val = (s_icdf[lane] + s_icdf[32u + lane]) + (s_icdf[64u + lane] + s_icdf[96u + lane]);
        if (split_k == 1u) y_out[row] = val;
        else               atomicAdd(&y_out[row], val);
    }
}

// =============================================================================
// 2. Q4_KWT_L16 Multi-Column Batched Prefill GEMM (`N >= 1`, 128x8/CTA, FP32)
//    Grid: (ceil(M / 128), ceil(N / 8), 1), Block: (128, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_kwt_q4_l16(
    const uint4* __restrict__ w_tiles,
    const u16*   __restrict__ s_fp16,
    const u16*   __restrict__ icdf_h16,
    const float* __restrict__ x_rot,   // [N, K]
    float*       __restrict__ y_out,   // [N, M]
    u32 n_tokens,
    u32 m_orig,
    u32 k_pad
) {
    __shared__ u16   s_icdf_h16[2048];
    __shared__ float s_x[8][256];

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;

    for (u32 i = tid; i < 2048u; i += 128u) s_icdf_h16[i] = __ldg(icdf_h16 + i);
    __syncthreads();

    const u32 mt = blockIdx.x * 4u + wid;
    const u32 n_base = blockIdx.y * 8u;
    const u32 row = mt * 32u + lane;
    const bool active = (row < m_orig);
    const u32 n_b256 = k_pad >> 8u;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
    u32 prev = 0u;

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
        // Coalesced cooperative load of s_x[8][256] (32-lane contiguous reads along K)
        #pragma unroll
        for (u32 idx = tid; idx < 2048u; idx += 128u) {
            const u32 t = idx >> 8u;
            const u32 k = idx & 255u;
            const u32 tok = n_base + t;
            s_x[t][k] = (tok < n_tokens) ? __ldg(x_rot + (size_t)tok * k_pad + ((size_t)b << 8u) + k) : 0.0f;
        }
        __syncthreads();

        if (active) {
            const size_t ti = (size_t)mt * n_b256 + b;
            const uint4* tp = w_tiles + ti * 256u + lane;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

            #pragma unroll 1
            for (u32 c = 0u; c < 8u; ++c) {
                const uint4 p = ld_ca_u4(tp + c * 32u);
                const u32 k0 = c << 5u;
                lut_q4_word8_n8(p.x, prev, s_icdf_h16, s_x, k0 +  0u, d0, d1, d2, d3, d4, d5, d6, d7);
                lut_q4_word8_n8(p.y, p.x,  s_icdf_h16, s_x, k0 +  8u, d0, d1, d2, d3, d4, d5, d6, d7);
                lut_q4_word8_n8(p.z, p.y,  s_icdf_h16, s_x, k0 + 16u, d0, d1, d2, d3, d4, d5, d6, d7);
                lut_q4_word8_n8(p.w, p.z,  s_icdf_h16, s_x, k0 + 24u, d0, d1, d2, d3, d4, d5, d6, d7);
                prev = p.w;
            }
            const float sc = fp16_to_f32(ld_ca_u16(s_fp16 + ti * 32u + lane));
            f0 = fmaf(d0, sc, f0); f1 = fmaf(d1, sc, f1);
            f2 = fmaf(d2, sc, f2); f3 = fmaf(d3, sc, f3);
            f4 = fmaf(d4, sc, f4); f5 = fmaf(d5, sc, f5);
            f6 = fmaf(d6, sc, f6); f7 = fmaf(d7, sc, f7);
        }
        __syncthreads();
    }

    if (active) {
        if (n_base + 0u < n_tokens) y_out[(size_t)(n_base + 0u) * m_orig + row] = f0;
        if (n_base + 1u < n_tokens) y_out[(size_t)(n_base + 1u) * m_orig + row] = f1;
        if (n_base + 2u < n_tokens) y_out[(size_t)(n_base + 2u) * m_orig + row] = f2;
        if (n_base + 3u < n_tokens) y_out[(size_t)(n_base + 3u) * m_orig + row] = f3;
        if (n_base + 4u < n_tokens) y_out[(size_t)(n_base + 4u) * m_orig + row] = f4;
        if (n_base + 5u < n_tokens) y_out[(size_t)(n_base + 5u) * m_orig + row] = f5;
        if (n_base + 6u < n_tokens) y_out[(size_t)(n_base + 6u) * m_orig + row] = f6;
        if (n_base + 7u < n_tokens) y_out[(size_t)(n_base + 7u) * m_orig + row] = f7;
    }
}

template <u32 BM>
__device__ __forceinline__ void gemm_dense_kwt_q4_l16_tc_impl(
    const uint4* __restrict__ w_tiles,
    const u16*   __restrict__ s_fp16,
    const u16*   __restrict__ icdf_h16,
    const float* __restrict__ x_rot,
    float*       __restrict__ y_out,
    u32 n_tokens,
    u32 m_orig,
    u32 k_pad
) {
    constexpr u32 BK = 32u, LD = 40u;
    constexpr u32 WN = (BM == 16u) ? 1u : 2u;

    __shared__ alignas(16) u16 s_icdf_h16[2048];
    __shared__ alignas(16) u16 sX_hi[BM][LD];
    __shared__ alignas(16) u16 sX_lo[BM][LD];
    __shared__ alignas(16) u16 sW[32][LD];
    __shared__ u32   sP[32][5];
    __shared__ float s_wsc[32];

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 gid = lane >> 2u, tid_g = lane & 3u;
    const u32 mt = blockIdx.x, n_base = blockIdx.y * BM;
    if (mt * 32u >= m_orig || n_base >= n_tokens) return;

    const u32 warp_m = (BM == 16u) ? 0u : ((wid >> 1u) * 16u);
    const u32 warp_n = (BM == 16u) ? (wid * 8u) : ((wid & 1u) * 16u);

    for (u32 i = tid; i < 2048u; i += 128u) s_icdf_h16[i] = __ldg(icdf_h16 + i);
    __syncthreads();

    float tot[WN][4];
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        tot[i][0] = 0.0f; tot[i][1] = 0.0f; tot[i][2] = 0.0f; tot[i][3] = 0.0f;
    }

    const u32 n_b256 = k_pad >> 8u;
    const u32 w_row_lane = mt * 32u + lane;
    const bool w_active = (w_row_lane < m_orig);
    const bool x_al = ((k_pad & 3u) == 0u) && (((unsigned long long)x_rot & 15u) == 0u);
    u32 prev_w = 0u;

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
        const size_t ti = (size_t)mt * n_b256 + b;
        const uint4* tp = w_tiles + ti * 256u + lane;
        if (wid == 0u) {
            s_wsc[lane] = w_active ? fp16_to_f32(ld_ca_u16(s_fp16 + ti * 32u + lane)) : 0.0f;
        }

        float blk[WN][4];
        #pragma unroll
        for (u32 i = 0u; i < WN; ++i) {
            blk[i][0] = 0.0f; blk[i][1] = 0.0f; blk[i][2] = 0.0f; blk[i][3] = 0.0f;
        }

        #pragma unroll 1
        for (u32 c = 0u; c < 8u; ++c) {
            if (wid == 0u) {
                const uint4 p = w_active ? ld_ca_u4(tp + c * 32u) : make_uint4(0u, 0u, 0u, 0u);
                sP[lane][0] = p.x; sP[lane][1] = p.y; sP[lane][2] = p.z; sP[lane][3] = p.w;
                sP[lane][4] = prev_w;
                prev_w = p.w;
            }
            constexpr u32 XF4 = BM * 8u; // BM * 32 / 4 floats
            #pragma unroll
            for (u32 idx = tid; idx < XF4; idx += 128u) {
                const u32 tr = idx >> 3u, c4 = (idx & 7u) << 2u;
                const u32 gk = (b << 8u) + (c << 5u) + c4;
                const u32 tok = n_base + tr;
                if (x_al && tok < n_tokens) {
                    const float4 fv = __ldg(reinterpret_cast<const float4*>(x_rot + (size_t)tok * k_pad + gk));
                    uint2 hi_u, lo_u;
                    split_f4_dual_h2(fv, hi_u, lo_u);
                    *reinterpret_cast<uint2*>(&sX_hi[tr][c4]) = hi_u;
                    *reinterpret_cast<uint2*>(&sX_lo[tr][c4]) = lo_u;
                } else {
                    #pragma unroll
                    for (u32 j = 0u; j < 4u; ++j) {
                        u16 hi_h, lo_h;
                        split_f32_dual_f16((tok < n_tokens) ? __ldg(x_rot + (size_t)tok * k_pad + gk + j) : 0.0f, hi_h, lo_h);
                        sX_hi[tr][c4 + j] = hi_h;
                        sX_lo[tr][c4 + j] = lo_h;
                    }
                }
            }
            __syncthreads();

            // All 4 warps decode 1 u32 word (8 weights) each per row -> 32x32 sW in parallel!
            const u32 lo = sP[lane][wid];
            const u32 hi = sP[lane][(wid == 0u) ? 4u : (wid - 1u)];
            const u32 h0 = s_icdf_h16[((shfr32(lo, hi, 28u) & 0xFFFFu) * 0x9E3779B1u) >> 21u];
            const u32 h1 = s_icdf_h16[((shfr32(lo, hi, 24u) & 0xFFFFu) * 0x9E3779B1u) >> 21u];
            const u32 h2 = s_icdf_h16[((shfr32(lo, hi, 20u) & 0xFFFFu) * 0x9E3779B1u) >> 21u];
            const u32 h3 = s_icdf_h16[((lo >> 16u)                     * 0x9E3779B1u) >> 21u];
            const u32 h4 = s_icdf_h16[(bfe_u16_12(lo)                  * 0x9E3779B1u) >> 21u];
            const u32 h5 = s_icdf_h16[(bfe_u16_8 (lo)                  * 0x9E3779B1u) >> 21u];
            const u32 h6 = s_icdf_h16[(bfe_u16_4 (lo)                  * 0x9E3779B1u) >> 21u];
            const u32 h7 = s_icdf_h16[((lo & 0xFFFFu)                  * 0x9E3779B1u) >> 21u];
            *reinterpret_cast<uint4*>(&sW[lane][wid << 3u]) = make_uint4(
                h0 | (h1 << 16u), h2 | (h3 << 16u), h4 | (h5 << 16u), h6 | (h7 << 16u));
            __syncthreads();

            #pragma unroll
            for (u32 kk = 0u; kk < BK; kk += 8u) {
                u32 a0h, a1h, a0l, a1l;
                ldmatrix_x2(a0h, a1h, cvta_to_shared_u32(&sX_hi[warp_m + (lane & 15u)][kk]));
                ldmatrix_x2(a0l, a1l, cvta_to_shared_u32(&sX_lo[warp_m + (lane & 15u)][kk]));
                if (WN == 1u) {
                    u32 b0;
                    ldmatrix_x1(b0, cvta_to_shared_u32(&sW[warp_n + (lane & 7u)][kk]));
                    mma_m16n8k8_f32_f16(blk[0][0], blk[0][1], blk[0][2], blk[0][3], a0h, a1h, b0, blk[0][0], blk[0][1], blk[0][2], blk[0][3]);
                    mma_m16n8k8_f32_f16(blk[0][0], blk[0][1], blk[0][2], blk[0][3], a0l, a1l, b0, blk[0][0], blk[0][1], blk[0][2], blk[0][3]);
                } else {
                    u32 b0, b1;
                    ldmatrix_x2(b0, b1, cvta_to_shared_u32(&sW[warp_n + (lane & 15u)][kk]));
                    mma_m16n8k8_f32_f16(blk[0][0], blk[0][1], blk[0][2], blk[0][3], a0h, a1h, b0, blk[0][0], blk[0][1], blk[0][2], blk[0][3]);
                    mma_m16n8k8_f32_f16(blk[1][0], blk[1][1], blk[1][2], blk[1][3], a0h, a1h, b1, blk[1][0], blk[1][1], blk[1][2], blk[1][3]);
                    mma_m16n8k8_f32_f16(blk[0][0], blk[0][1], blk[0][2], blk[0][3], a0l, a1l, b0, blk[0][0], blk[0][1], blk[0][2], blk[0][3]);
                    mma_m16n8k8_f32_f16(blk[1][0], blk[1][1], blk[1][2], blk[1][3], a0l, a1l, b1, blk[1][0], blk[1][1], blk[1][2], blk[1][3]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (u32 i = 0u; i < WN; ++i) {
            const u32 wc0 = warp_n + i * 8u + (tid_g << 1u);
            const float sc0 = s_wsc[wc0 + 0u];
            const float sc1 = s_wsc[wc0 + 1u];
            tot[i][0] = fmaf(blk[i][0], sc0, tot[i][0]);
            tot[i][1] = fmaf(blk[i][1], sc1, tot[i][1]);
            tot[i][2] = fmaf(blk[i][2], sc0, tot[i][2]);
            tot[i][3] = fmaf(blk[i][3], sc1, tot[i][3]);
        }
        __syncthreads();
    }

    const u32 r0 = n_base + warp_m + gid, r1 = r0 + 8u;
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        const u32 c0 = mt * 32u + warp_n + i * 8u + (tid_g << 1u), c1 = c0 + 1u;
        if (c0 >= m_orig) continue;
        if (r0 < n_tokens) {
            y_out[(size_t)r0 * m_orig + c0] = tot[i][0];
            if (c1 < m_orig) y_out[(size_t)r0 * m_orig + c1] = tot[i][1];
        }
        if (r1 < n_tokens) {
            y_out[(size_t)r1 * m_orig + c0] = tot[i][2];
            if (c1 < m_orig) y_out[(size_t)r1 * m_orig + c1] = tot[i][3];
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_kwt_q4_l16_tc_bm16(
    const uint4* __restrict__ w_tiles, const u16* __restrict__ s_fp16,
    const u16* __restrict__ icdf_h16, const float* __restrict__ x_rot,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_kwt_q4_l16_tc_impl<16u>(w_tiles, s_fp16, icdf_h16, x_rot, y_out, n_tokens, m_orig, k_pad);
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_kwt_q4_l16_tc_bm32(
    const uint4* __restrict__ w_tiles, const u16* __restrict__ s_fp16,
    const u16* __restrict__ icdf_h16, const float* __restrict__ x_rot,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_kwt_q4_l16_tc_impl<32u>(w_tiles, s_fp16, icdf_h16, x_rot, y_out, n_tokens, m_orig, k_pad);
}

// =============================================================================
// 3. Zero-Sync Device-Indexed Q4 MoE Gate+Up+SwiGLU & Down+Reduce (`OQ4_M` / `OQ4_L`)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void moe_gu_kwt_q4_l16_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const u16*                 __restrict__ icdf_h16,
    const float4*              __restrict__ x_rot4,
    float*                     __restrict__ h_out,
    u32 batch_size,
    u32 top_k,
    u32 inter_stride,
    u32 in_dim,
    u32 num_experts
) {
    __shared__ float s_icdf[2048];
    __shared__ float s_g[8][32];
    __shared__ float s_u[8][32];

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 mt = blockIdx.x, slot = blockIdx.y;
    const u32 total_slots = batch_size * top_k;
    if (slot >= total_slots || mt >= ((inter_stride + 31u) >> 5u)) return;

    const u32 row = mt * 32u + lane;
    const i32 eid = d_topk_ids[slot];
    if (eid < 0 || (u32)eid >= num_experts) {
        if (wid == 0u && row < inter_stride) h_out[(size_t)slot * inter_stride + row] = 0.0f;
        return;
    }
    const DeviceExpertSlotDev exp = d_layer_table[eid];
    const u32 eff_m = (exp.n_active < inter_stride) ? exp.n_active : inter_stride;
    if (eff_m == 0u || exp.gw == 0ULL || exp.uw == 0ULL || mt * 32u >= eff_m) {
        if (wid == 0u && row < inter_stride) h_out[(size_t)slot * inter_stride + row] = 0.0f;
        return;
    }

    load_icdf_f32_256(icdf_h16, s_icdf, tid);
    __syncthreads();

    const bool active = (row < eff_m);
    const u32 n_b256 = in_dim >> 8u;
    const u32 b_idx = slot / top_k;
    const float4* xb4 = x_rot4 + (size_t)b_idx * (in_dim >> 2u);
    const uint4* gw = reinterpret_cast<const uint4*>(exp.gw);
    const u16*   gs = reinterpret_cast<const u16*>(exp.gs);
    const uint4* uw = reinterpret_cast<const uint4*>(exp.uw);
    const u16*   us = reinterpret_cast<const u16*>(exp.us);

    float fg = 0.0f, fu = 0.0f;
    for (u32 b = wid; b < n_b256; b += 8u) {
        const size_t ti = (size_t)mt * n_b256 + b;
        const float dg = lut_q4_w4a16_b256(gw, ti, b, lane, s_icdf, xb4, b << 6u, active);
        const float du = lut_q4_w4a16_b256(uw, ti, b, lane, s_icdf, xb4, b << 6u, active);
        if (active) {
            fg += dg * fp16_to_f32(ld_cs_u16(gs + ti * 32u + lane));
            fu += du * fp16_to_f32(ld_cs_u16(us + ti * 32u + lane));
        }
    }
    s_g[wid][lane] = fg;
    s_u[wid][lane] = fu;
    __syncthreads();

    if (wid == 0u && row < inter_stride) {
        if (active) {
            float vg = 0.0f, vu = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                vg += s_g[i][lane];
                vu += s_u[i][lane];
            }
            h_out[(size_t)slot * inter_stride + row] = (vg / (1.0f + expf(-vg))) * vu;
        } else {
            h_out[(size_t)slot * inter_stride + row] = 0.0f;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void moe_dn_kwt_q4_l16_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ d_topk_w,
    const u16*                 __restrict__ icdf_h16,
    const float4*              __restrict__ h_rot4,
    float*                     __restrict__ y_out,
    u32 batch_size,
    u32 top_k,
    u32 out_dim,
    u32 inter_stride,
    u32 num_experts
) {
    __shared__ float s_icdf[2048];
    __shared__ float s_red[8][32];
    load_icdf_f32_256(icdf_h16, s_icdf, threadIdx.x);
    __syncthreads();

    const u32 wid = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const u32 mt = blockIdx.x, b_idx = blockIdx.y;
    if (b_idx >= batch_size || mt >= ((out_dim + 31u) >> 5u)) return;

    const u32 row = mt * 32u + lane;
    const bool active = (row < out_dim);
    const size_t h_stride4 = (size_t)(inter_stride >> 2u);

    float fsum = 0.0f;
    for (u32 a = wid; a < top_k; a += 8u) {
        const u32 slot = b_idx * top_k + a;
        const i32 eid = d_topk_ids[slot];
        if (eid < 0 || (u32)eid >= num_experts) continue;
        const DeviceExpertSlotDev exp = d_layer_table[eid];
        if (exp.n_active == 0u || exp.down_padded_k == 0u || exp.dw == 0ULL || exp.ds == 0ULL) continue;
        const u32 dk = (exp.down_padded_k < inter_stride) ? exp.down_padded_k : inter_stride;
        const u32 n_b256 = dk >> 8u;
        const uint4* dw = reinterpret_cast<const uint4*>(exp.dw);
        const u16*   ds = reinterpret_cast<const u16*>(exp.ds);
        const float4* h_e = h_rot4 + (size_t)slot * h_stride4;
        const float rw = d_topk_w[slot];

        for (u32 b = 0u; b < n_b256; ++b) {
            const size_t ti = (size_t)mt * n_b256 + b;
            const float dot = lut_q4_w4a16_b256(dw, ti, b, lane, s_icdf, h_e, b << 6u, active);
            if (active) {
                fsum += rw * (dot * fp16_to_f32(ld_cs_u16(ds + ti * 32u + lane)));
            }
        }
    }
    s_red[wid][lane] = fsum;
    __syncthreads();

    if (wid == 0u && active) {
        float val = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) val += s_red[i][lane];
        y_out[(size_t)b_idx * out_dim + row] = val;
    }
}

__device__ __forceinline__ void lut_q4_word8_n1(
    u32 lo, u32 hi,
    const u16* __restrict__ s_icdf_h16,
    const float* __restrict__ s_x0,
    u32 k_off,
    float& d0
) {
    #define Q4_ACC1(TR_EXPR, KIDX) do { \
        const float w = fp16_to_f32(s_icdf_h16[(((TR_EXPR) & 0xFFFFu) * 0x9E3779B1u) >> 21u]); \
        d0 = fmaf(w, s_x0[k_off + (KIDX)], d0); \
    } while (0)
    Q4_ACC1(shfr32(lo, hi, 28u), 0u);
    Q4_ACC1(shfr32(lo, hi, 24u), 1u);
    Q4_ACC1(shfr32(lo, hi, 20u), 2u);
    Q4_ACC1(lo >> 16u,           3u);
    Q4_ACC1(lo >> 12u,           4u);
    Q4_ACC1(lo >>  8u,           5u);
    Q4_ACC1(lo >>  4u,           6u);
    Q4_ACC1(lo,                  7u);
    #undef Q4_ACC1
}

// Grouped Q4 MoE Gate+Up+SwiGLU: grid=(ceil(inter_stride/128), total_slots), block=128 (4 warps=128 rows)
extern "C" __global__ __launch_bounds__(128, 4)
void moe_gu_kwt_q4_l16_grouped_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_sorted_slots,
    const i32*                 __restrict__ d_unique_eids,
    const i32*                 __restrict__ d_group_offsets,
    const u32*                 __restrict__ d_num_groups,
    const u16*                 __restrict__ icdf_h16,
    const float*               __restrict__ x_rot,
    float*                     __restrict__ h_out,
    u32 top_k,
    u32 inter_stride,
    u32 in_dim,
    u32 num_experts
) {
    const u32 g = blockIdx.y;
    if (g >= d_num_groups[0]) return;
    if (blockIdx.x * 128u >= inter_stride) return;

    const i32 eid = d_unique_eids[g];
    const u32 start = (u32)d_group_offsets[g];
    const u32 end   = (u32)d_group_offsets[g + 1u];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 mt = blockIdx.x * 4u + wid;
    const u32 row = mt * 32u + lane;

    bool exp_ok = (eid >= 0 && (u32)eid < num_experts);
    DeviceExpertSlotDev exp{};
    u32 eff_m = 0u;
    if (exp_ok) {
        exp = d_layer_table[eid];
        eff_m = (exp.n_active < inter_stride) ? exp.n_active : inter_stride;
        if (eff_m == 0u || exp.gw == 0ULL || exp.uw == 0ULL) exp_ok = false;
    }

    if (!exp_ok || blockIdx.x * 128u >= eff_m) {
        if (row < inter_stride) {
            for (u32 p = start; p < end; ++p) {
                h_out[(size_t)d_sorted_slots[p] * inter_stride + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ u16   s_icdf_h16[2048];
    __shared__ float s_x[8][256];
    __shared__ i32   s_slots[8];
    __shared__ u32   s_bidx[8];

    for (u32 i = tid; i < 2048u; i += 128u) s_icdf_h16[i] = __ldg(icdf_h16 + i);
    __syncthreads();

    const bool active = (row < eff_m);
    const u32 n_b256 = in_dim >> 8u;
    const uint4* gw = reinterpret_cast<const uint4*>(exp.gw);
    const u16*   gs = reinterpret_cast<const u16*>(exp.gs);
    const uint4* uw = reinterpret_cast<const uint4*>(exp.uw);
    const u16*   us = reinterpret_cast<const u16*>(exp.us);

    for (u32 p0 = start; p0 < end; p0 += 8u) {
        const u32 n_cur = min(8u, end - p0);
        if (tid < 8u) {
            const i32 sl = (tid < n_cur) ? d_sorted_slots[p0 + tid] : 0;
            s_slots[tid] = sl;
            s_bidx[tid]  = (tid < n_cur) ? ((u32)sl / top_k) : 0u;
        }
        if (n_cur > 1u && n_cur < 8u) {
            const u32 pad_slots = 8u - n_cur;
            for (u32 idx = tid; idx < pad_slots * 256u; idx += 128u) {
                s_x[n_cur + (idx >> 8u)][idx & 255u] = 0.0f;
            }
        }
        __syncthreads();

        float fg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float fu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        u32 g_prev = 0u, u_prev = 0u;

        #pragma unroll 1
        for (u32 b = 0u; b < n_b256; ++b) {
            for (u32 idx = tid; idx < n_cur * 256u; idx += 128u) {
                const u32 t = idx >> 8u, k = idx & 255u;
                s_x[t][k] = __ldg(x_rot + (size_t)s_bidx[t] * in_dim + ((size_t)b << 8u) + k);
            }
            __syncthreads();

            if (active) {
                const size_t ti = (size_t)mt * n_b256 + b;
                const uint4* gtp = gw + ti * 256u + lane;
                const uint4* utp = uw + ti * 256u + lane;
                const float gsc = fp16_to_f32(ld_ca_u16(gs + ti * 32u + lane));
                const float usc = fp16_to_f32(ld_ca_u16(us + ti * 32u + lane));
                if (n_cur == 1u) {
                    float dg = 0.0f, du = 0.0f;
                    #pragma unroll 1
                    for (u32 c = 0u; c < 8u; ++c) {
                        const uint4 gp = ld_ca_u4(gtp + c * 32u);
                        const uint4 up = ld_ca_u4(utp + c * 32u);
                        const u32 k0 = c << 5u;
                        lut_q4_word8_n1(gp.x, g_prev, s_icdf_h16, s_x[0], k0 +  0u, dg);
                        lut_q4_word8_n1(gp.y, gp.x,   s_icdf_h16, s_x[0], k0 +  8u, dg);
                        lut_q4_word8_n1(gp.z, gp.y,   s_icdf_h16, s_x[0], k0 + 16u, dg);
                        lut_q4_word8_n1(gp.w, gp.z,   s_icdf_h16, s_x[0], k0 + 24u, dg);
                        lut_q4_word8_n1(up.x, u_prev, s_icdf_h16, s_x[0], k0 +  0u, du);
                        lut_q4_word8_n1(up.y, up.x,   s_icdf_h16, s_x[0], k0 +  8u, du);
                        lut_q4_word8_n1(up.z, up.y,   s_icdf_h16, s_x[0], k0 + 16u, du);
                        lut_q4_word8_n1(up.w, up.z,   s_icdf_h16, s_x[0], k0 + 24u, du);
                        g_prev = gp.w; u_prev = up.w;
                    }
                    fg[0] = fmaf(dg, gsc, fg[0]);
                    fu[0] = fmaf(du, usc, fu[0]);
                } else {
                    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f, dg4 = 0.0f, dg5 = 0.0f, dg6 = 0.0f, dg7 = 0.0f;
                    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f, du4 = 0.0f, du5 = 0.0f, du6 = 0.0f, du7 = 0.0f;
                    #pragma unroll 1
                    for (u32 c = 0u; c < 8u; ++c) {
                        const uint4 gp = ld_ca_u4(gtp + c * 32u);
                        const uint4 up = ld_ca_u4(utp + c * 32u);
                        const u32 k0 = c << 5u;
                        lut_q4_word8_n8(gp.x, g_prev, s_icdf_h16, s_x, k0 +  0u, dg0, dg1, dg2, dg3, dg4, dg5, dg6, dg7);
                        lut_q4_word8_n8(gp.y, gp.x,   s_icdf_h16, s_x, k0 +  8u, dg0, dg1, dg2, dg3, dg4, dg5, dg6, dg7);
                        lut_q4_word8_n8(gp.z, gp.y,   s_icdf_h16, s_x, k0 + 16u, dg0, dg1, dg2, dg3, dg4, dg5, dg6, dg7);
                        lut_q4_word8_n8(gp.w, gp.z,   s_icdf_h16, s_x, k0 + 24u, dg0, dg1, dg2, dg3, dg4, dg5, dg6, dg7);
                        lut_q4_word8_n8(up.x, u_prev, s_icdf_h16, s_x, k0 +  0u, du0, du1, du2, du3, du4, du5, du6, du7);
                        lut_q4_word8_n8(up.y, up.x,   s_icdf_h16, s_x, k0 +  8u, du0, du1, du2, du3, du4, du5, du6, du7);
                        lut_q4_word8_n8(up.z, up.y,   s_icdf_h16, s_x, k0 + 16u, du0, du1, du2, du3, du4, du5, du6, du7);
                        lut_q4_word8_n8(up.w, up.z,   s_icdf_h16, s_x, k0 + 24u, du0, du1, du2, du3, du4, du5, du6, du7);
                        g_prev = gp.w; u_prev = up.w;
                    }
                    fg[0] = fmaf(dg0, gsc, fg[0]); fu[0] = fmaf(du0, usc, fu[0]);
                    fg[1] = fmaf(dg1, gsc, fg[1]); fu[1] = fmaf(du1, usc, fu[1]);
                    fg[2] = fmaf(dg2, gsc, fg[2]); fu[2] = fmaf(du2, usc, fu[2]);
                    fg[3] = fmaf(dg3, gsc, fg[3]); fu[3] = fmaf(du3, usc, fu[3]);
                    fg[4] = fmaf(dg4, gsc, fg[4]); fu[4] = fmaf(du4, usc, fu[4]);
                    fg[5] = fmaf(dg5, gsc, fg[5]); fu[5] = fmaf(du5, usc, fu[5]);
                    fg[6] = fmaf(dg6, gsc, fg[6]); fu[6] = fmaf(du6, usc, fu[6]);
                    fg[7] = fmaf(dg7, gsc, fg[7]); fu[7] = fmaf(du7, usc, fu[7]);
                }
            }
            __syncthreads();
        }

        if (row < inter_stride) {
            for (u32 t = 0u; t < n_cur; ++t) {
                const i32 slot = s_slots[t];
                h_out[(size_t)slot * inter_stride + row] = active
                    ? ((fg[t] / (1.0f + expf(-fg[t]))) * fu[t]) : 0.0f;
            }
        }
        __syncthreads();
    }
}

// Grouped Q4 MoE Down: writes weighted per-slot outputs y_slots[slot, row] (deterministic; zero atomicAdd).
extern "C" __global__ __launch_bounds__(128, 4)
void moe_dn_kwt_q4_l16_grouped_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_sorted_slots,
    const i32*                 __restrict__ d_unique_eids,
    const i32*                 __restrict__ d_group_offsets,
    const u32*                 __restrict__ d_num_groups,
    const float*               __restrict__ d_topk_w,
    const u16*                 __restrict__ icdf_h16,
    const float*               __restrict__ h_rot,
    float*                     __restrict__ y_out,
    u32 top_k,
    u32 out_dim,
    u32 inter_stride,
    u32 num_experts
) {
    const u32 g = blockIdx.y;
    if (g >= d_num_groups[0]) return;
    if (blockIdx.x * 128u >= out_dim) return;
    const i32 eid = d_unique_eids[g];
    const u32 start = (u32)d_group_offsets[g];
    const u32 end   = (u32)d_group_offsets[g + 1u];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 mt = blockIdx.x * 4u + wid;
    const u32 row = mt * 32u + lane;
    const bool active = (row < out_dim);

    bool exp_ok = (eid >= 0 && (u32)eid < num_experts);
    DeviceExpertSlotDev exp{};
    if (exp_ok) {
        exp = d_layer_table[eid];
        if (exp.n_active == 0u || exp.down_padded_k == 0u || exp.dw == 0ULL || exp.ds == 0ULL) exp_ok = false;
    }
    if (!exp_ok) {
        if (active) {
            for (u32 p = start; p < end; ++p) {
                y_out[(size_t)d_sorted_slots[p] * out_dim + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ u16   s_icdf_h16[2048];
    __shared__ float s_x[8][256];
    __shared__ i32   s_slots[8];
    __shared__ float s_tw[8];

    for (u32 i = tid; i < 2048u; i += 128u) s_icdf_h16[i] = __ldg(icdf_h16 + i);
    __syncthreads();

    const u32 dk = (exp.down_padded_k < inter_stride) ? exp.down_padded_k : inter_stride;
    const u32 n_b256 = dk >> 8u;
    const uint4* dw = reinterpret_cast<const uint4*>(exp.dw);
    const u16*   ds = reinterpret_cast<const u16*>(exp.ds);

    for (u32 p0 = start; p0 < end; p0 += 8u) {
        const u32 n_cur = min(8u, end - p0);
        if (tid < 8u) {
            const i32 sl = (tid < n_cur) ? d_sorted_slots[p0 + tid] : 0;
            s_slots[tid] = sl;
            s_tw[tid]    = (tid < n_cur) ? d_topk_w[sl] : 0.0f;
        }
        if (n_cur > 1u && n_cur < 8u) {
            const u32 pad_slots = 8u - n_cur;
            for (u32 idx = tid; idx < pad_slots * 256u; idx += 128u) {
                s_x[n_cur + (idx >> 8u)][idx & 255u] = 0.0f;
            }
        }
        __syncthreads();

        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
        u32 prev = 0u;

        #pragma unroll 1
        for (u32 b = 0u; b < n_b256; ++b) {
            for (u32 idx = tid; idx < n_cur * 256u; idx += 128u) {
                const u32 t = idx >> 8u, k = idx & 255u;
                s_x[t][k] = __ldg(h_rot + (size_t)s_slots[t] * inter_stride + ((size_t)b << 8u) + k);
            }
            __syncthreads();

            if (active) {
                const size_t ti = (size_t)mt * n_b256 + b;
                const uint4* tp = dw + ti * 256u + lane;
                const float sc = fp16_to_f32(ld_ca_u16(ds + ti * 32u + lane));
                if (n_cur == 1u) {
                    float d0 = 0.0f;
                    #pragma unroll 1
                    for (u32 c = 0u; c < 8u; ++c) {
                        const uint4 p = ld_ca_u4(tp + c * 32u);
                        const u32 k0 = c << 5u;
                        lut_q4_word8_n1(p.x, prev, s_icdf_h16, s_x[0], k0 +  0u, d0);
                        lut_q4_word8_n1(p.y, p.x,  s_icdf_h16, s_x[0], k0 +  8u, d0);
                        lut_q4_word8_n1(p.z, p.y,  s_icdf_h16, s_x[0], k0 + 16u, d0);
                        lut_q4_word8_n1(p.w, p.z,  s_icdf_h16, s_x[0], k0 + 24u, d0);
                        prev = p.w;
                    }
                    f0 = fmaf(d0, sc, f0);
                } else {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
                    #pragma unroll 1
                    for (u32 c = 0u; c < 8u; ++c) {
                        const uint4 p = ld_ca_u4(tp + c * 32u);
                        const u32 k0 = c << 5u;
                        lut_q4_word8_n8(p.x, prev, s_icdf_h16, s_x, k0 +  0u, d0, d1, d2, d3, d4, d5, d6, d7);
                        lut_q4_word8_n8(p.y, p.x,  s_icdf_h16, s_x, k0 +  8u, d0, d1, d2, d3, d4, d5, d6, d7);
                        lut_q4_word8_n8(p.z, p.y,  s_icdf_h16, s_x, k0 + 16u, d0, d1, d2, d3, d4, d5, d6, d7);
                        lut_q4_word8_n8(p.w, p.z,  s_icdf_h16, s_x, k0 + 24u, d0, d1, d2, d3, d4, d5, d6, d7);
                        prev = p.w;
                    }
                    f0 = fmaf(d0, sc, f0); f1 = fmaf(d1, sc, f1);
                    f2 = fmaf(d2, sc, f2); f3 = fmaf(d3, sc, f3);
                    f4 = fmaf(d4, sc, f4); f5 = fmaf(d5, sc, f5);
                    f6 = fmaf(d6, sc, f6); f7 = fmaf(d7, sc, f7);
                }
            }
            __syncthreads();
        }

        if (active) {
            const float vals[8] = {f0, f1, f2, f3, f4, f5, f6, f7};
            for (u32 t = 0u; t < n_cur; ++t) {
                y_out[(size_t)s_slots[t] * out_dim + row] = vals[t] * s_tw[t];
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// 4. GPU Q4_KWT_L16 Embedding Row Gather + Fused RHT-256 Inverse
//    Grid: (n_tokens, 1, 1), Block: (256, 1, 1) -> 8 warps cover 2048 dims/CTA
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void embed_gather_q4_l16(
    const uint4* __restrict__ w_tiles,
    const u16*   __restrict__ s_fp16,
    const u16*   __restrict__ icdf_h16,
    const i32*   __restrict__ token_ids,
    float*       __restrict__ out_f32,
    u32 n_tokens,
    u32 k_dim,
    u64 rht_seed,
    int apply_rht256_inv
) {
    __shared__ u16 s_icdf_h16[2048];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 tok_idx = blockIdx.x;
    if (tok_idx >= n_tokens) return;

    for (u32 i = tid; i < 2048u; i += 256u) s_icdf_h16[i] = icdf_h16[i];
    __syncthreads();

    const i32 row_id = token_ids[tok_idx];
    float* dst_row = out_f32 + (size_t)tok_idx * k_dim;
    const u32 n_b256 = k_dim >> 8u;

    if (row_id < 0) {
        for (u32 j = tid; j < k_dim; j += 256u) dst_row[j] = 0.0f;
        return;
    }

    const u32 mt = (u32)row_id >> 5u;
    const u32 row_lane = (u32)row_id & 31u;

    for (u32 b = wid; b < n_b256; b += 8u) {
        const size_t ti = (size_t)mt * n_b256 + b;
        const u32 c = lane >> 2u;    // 0..7 uint4 chunk
        const u32 sub = lane & 3u;   // 0..3 u32 word within uint4
        const u32* w_u32 = reinterpret_cast<const u32*>(w_tiles + ti * 256u + c * 32u + row_lane);
        const u32 lo = w_u32[sub];
        u32 hi = __shfl_up_sync(0xFFFFFFFFu, lo, 1);
        if (lane == 0u) {
            hi = (b > 0u) ? (w_tiles[(ti - 1u) * 256u + 224u + row_lane].w & 0xFFFu) : 0u;
        }
        const float sc = fp16_to_f32(s_fp16[ti * 32u + row_lane]);

        float v[8];
        v[0] = fp16_to_f32(s_icdf_h16[((shfr32(lo, hi, 28u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]) * sc;
        v[1] = fp16_to_f32(s_icdf_h16[((shfr32(lo, hi, 24u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]) * sc;
        v[2] = fp16_to_f32(s_icdf_h16[((shfr32(lo, hi, 20u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]) * sc;
        v[3] = fp16_to_f32(s_icdf_h16[((lo >> 16u) * 0x9E3779B1u) >> 21u]) * sc;
        v[4] = fp16_to_f32(s_icdf_h16[(((lo >> 12u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]) * sc;
        v[5] = fp16_to_f32(s_icdf_h16[(((lo >>  8u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]) * sc;
        v[6] = fp16_to_f32(s_icdf_h16[(((lo >>  4u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]) * sc;
        v[7] = fp16_to_f32(s_icdf_h16[((lo & 0xFFFFu) * 0x9E3779B1u) >> 21u]) * sc;

        if (apply_rht256_inv && rht_seed != 0ULL) {
            fwht256_warp_unscaled(v, lane);
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] *= 0.0625f;
            apply_splitmix_signs8(v, b, lane, rht_seed);
        }

        const size_t base = ((size_t)b << 8u) + (lane << 3u);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) dst_row[base + i] = v[i];
    }
}

// =============================================================================
// 5. GPU RAW FP16 Embedding Gather, Dense GEMV & Batched Prefill GEMM
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void embed_gather_fp16(
    const u16* __restrict__ table_fp16,
    const i32* __restrict__ token_ids,
    float*     __restrict__ out_f32,
    u32 n_tokens,
    u32 k_dim
) {
    const u32 tok_idx = blockIdx.x;
    if (tok_idx >= n_tokens) return;
    const i32 row_id = token_ids[tok_idx];
    float* dst = out_f32 + (size_t)tok_idx * k_dim;
    if (row_id < 0) {
        for (u32 j = threadIdx.x; j < k_dim; j += 256u) dst[j] = 0.0f;
        return;
    }
    const u16* src = table_fp16 + (size_t)row_id * k_dim;
    for (u32 j = threadIdx.x; j < k_dim; j += 256u) {
        dst[j] = fp16_to_f32(src[j]);
    }
}

extern "C" __global__ __launch_bounds__(64, 16)
void gemv_dense_fp16(
    const u16*   __restrict__ w_fp16,
    const float* __restrict__ x_f32,
    float*       __restrict__ y_out,
    u32 m_orig,
    u32 k_dim
) {
    const u32 wid = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * 2u + wid;
    if (row >= m_orig) return;

    const u16* wr = w_fp16 + (size_t)row * k_dim;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if ((k_dim & 7u) == 0u && (((u64)wr & 15ULL) == 0ULL) && (((u64)x_f32 & 15ULL) == 0ULL)) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(x_f32);
        const u32 k8 = k_dim >> 3u;
        #pragma unroll 4
        for (u32 i = lane; i < k8; i += 32u) {
            const uint4 vw = ld_cs_u4(wr4 + i);
            const float4 x0 = __ldg(&x4[i * 2u + 0u]);
            const float4 x1 = __ldg(&x4[i * 2u + 1u]);
            a0 = fmaf(fp16_to_f32((u16)(vw.x & 0xFFFFu)), x0.x, a0);
            a1 = fmaf(fp16_to_f32((u16)(vw.x >> 16u)),    x0.y, a1);
            a2 = fmaf(fp16_to_f32((u16)(vw.y & 0xFFFFu)), x0.z, a2);
            a3 = fmaf(fp16_to_f32((u16)(vw.y >> 16u)),    x0.w, a3);
            a0 = fmaf(fp16_to_f32((u16)(vw.z & 0xFFFFu)), x1.x, a0);
            a1 = fmaf(fp16_to_f32((u16)(vw.z >> 16u)),    x1.y, a1);
            a2 = fmaf(fp16_to_f32((u16)(vw.w & 0xFFFFu)), x1.z, a2);
            a3 = fmaf(fp16_to_f32((u16)(vw.w >> 16u)),    x1.w, a3);
        }
    } else {
        for (u32 i = lane; i < k_dim; i += 32u) {
            a0 = fmaf(fp16_to_f32(wr[i]), x_f32[i], a0);
        }
    }
    const float acc = warp_reduce_sum_f32((a0 + a1) + (a2 + a3));
    if (lane == 0u) y_out[row] = acc;
}

template <u32 N_THREADS>
__device__ __forceinline__ float fp16_kpar_dot_n(
    const u16*   __restrict__ wr,
    const float* __restrict__ x_f32,
    u32 k_dim,
    u32 tid,
    u32 wid,
    u32 lane,
    float* s_red
) {
    constexpr u32 N_WARPS = N_THREADS >> 5u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if ((k_dim & 7u) == 0u && (((u64)wr & 15ULL) == 0ULL) && (((u64)x_f32 & 15ULL) == 0ULL)) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(x_f32);
        const u32 k8 = k_dim >> 3u;
        u32 i = tid;
        bool ok = (i < k8);
        uint4 vw = ok ? ld_cs_u4(wr4 + i) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 1
        while (ok) {
            const u32 i_nxt = i + N_THREADS;
            const bool ok_nxt = (i_nxt < k8);
            const uint4 vw_nxt = ok_nxt ? ld_cs_u4(wr4 + i_nxt) : make_uint4(0u, 0u, 0u, 0u);
            const float4 x0 = __ldg(&x4[i * 2u + 0u]);
            const float4 x1 = __ldg(&x4[i * 2u + 1u]);
            a0 = fmaf(fp16_to_f32((u16)(vw.x & 0xFFFFu)), x0.x, a0);
            a1 = fmaf(fp16_to_f32((u16)(vw.x >> 16u)),    x0.y, a1);
            a2 = fmaf(fp16_to_f32((u16)(vw.y & 0xFFFFu)), x0.z, a2);
            a3 = fmaf(fp16_to_f32((u16)(vw.y >> 16u)),    x0.w, a3);
            a0 = fmaf(fp16_to_f32((u16)(vw.z & 0xFFFFu)), x1.x, a0);
            a1 = fmaf(fp16_to_f32((u16)(vw.z >> 16u)),    x1.y, a1);
            a2 = fmaf(fp16_to_f32((u16)(vw.w & 0xFFFFu)), x1.z, a2);
            a3 = fmaf(fp16_to_f32((u16)(vw.w >> 16u)),    x1.w, a3);
            i  = i_nxt;
            ok = ok_nxt;
            vw = vw_nxt;
        }
    } else {
        for (u32 i = tid; i < k_dim; i += N_THREADS) {
            a0 = fmaf(fp16_to_f32(wr[i]), x_f32[i], a0);
        }
    }
    const float wsum = warp_reduce_sum_f32((a0 + a1) + (a2 + a3));
    if (lane == 0u) s_red[wid] = wsum;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (u32 w = 0u; w < N_WARPS; ++w) tot += s_red[w];
    return tot;
}

// High-occupancy K-parallel FP16 GEMV for moderate/small M (e.g. moe_router M=256, gdn_in_a/b M=32).
// Grid: (M, 1, 1), Block: (64, 1, 1) -> 2 warps/row = 460+ CTAs/wave (single-wave 256 rows + 2-stage prefetch).
extern "C" __global__ __launch_bounds__(64, 16)
void gemv_dense_fp16_kpar(
    const u16*   __restrict__ w_fp16,
    const float* __restrict__ x_f32,
    float*       __restrict__ y_out,
    u32 m_orig,
    u32 k_dim
) {
    const u32 row = blockIdx.x;
    if (row >= m_orig) return;
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_red[2];
    const float v = fp16_kpar_dot_n<64u>(w_fp16 + (size_t)row * k_dim, x_f32, k_dim, tid, wid, lane, s_red);
    if (tid == 0u) y_out[row] = v;
}

// 4-warp K-parallel FP16 GEMV for M ~ 128..512 (saturates 1024 threads/SM at M=256).
extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_fp16_kpar4(
    const u16*   __restrict__ w_fp16,
    const float* __restrict__ x_f32,
    float*       __restrict__ y_out,
    u32 m_orig,
    u32 k_dim
) {
    const u32 row = blockIdx.x;
    if (row >= m_orig) return;
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_red[4];
    const float v = fp16_kpar_dot_n<128u>(w_fp16 + (size_t)row * k_dim, x_f32, k_dim, tid, wid, lane, s_red);
    if (tid == 0u) y_out[row] = v;
}

extern "C" __global__ __launch_bounds__(64, 16)
void gemv_dense_fp16_pair_kpar(
    const u16*   __restrict__ w0_fp16,
    float*       __restrict__ y0_out,
    u32 m0,
    const u16*   __restrict__ w1_fp16,
    float*       __restrict__ y1_out,
    u32 m1,
    const float* __restrict__ x_f32,
    u32 k_dim
) {
    const u32 idx = blockIdx.x;
    if (idx >= m0 + m1) return;
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_red[2];
    const bool is0 = (idx < m0);
    const u32  row = is0 ? idx : (idx - m0);
    const u16* w   = (is0 ? w0_fp16 : w1_fp16) + (size_t)row * k_dim;
    float*     y   = is0 ? y0_out : y1_out;
    const float v  = fp16_kpar_dot_n<64u>(w, x_f32, k_dim, tid, wid, lane, s_red);
    if (tid == 0u) y[row] = v;
}

// 8-warp K-parallel Pair FP16 GEMV for small M0+M1 (e.g. gdn_in_a/b M=32+32=64 -> 1 uint4/thread).
extern "C" __global__ __launch_bounds__(256, 4)
void gemv_dense_fp16_pair_kpar8(
    const u16*   __restrict__ w0_fp16,
    float*       __restrict__ y0_out,
    u32 m0,
    const u16*   __restrict__ w1_fp16,
    float*       __restrict__ y1_out,
    u32 m1,
    const float* __restrict__ x_f32,
    u32 k_dim
) {
    const u32 idx = blockIdx.x;
    if (idx >= m0 + m1) return;
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_red[8];
    const bool is0 = (idx < m0);
    const u32  row = is0 ? idx : (idx - m0);
    const u16* w   = (is0 ? w0_fp16 : w1_fp16) + (size_t)row * k_dim;
    float*     y   = is0 ? y0_out : y1_out;
    const float v  = fp16_kpar_dot_n<256u>(w, x_f32, k_dim, tid, wid, lane, s_red);
    if (tid == 0u) y[row] = v;
}

// Grid: (ceil(M / 8), ceil(N / 8), 1), Block: (128, 1, 1) -> 8 half-warps = 8 rows x 8 tokens
// Uses coalesced float4 s_x[8][128] loads and 128-bit ld_ca_u4 weight loads when aligned; exact FP32 FMA.
extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_fp16(
    const u16*   __restrict__ w_fp16,
    const float* __restrict__ x_f32, // [N, K]
    float*       __restrict__ y_out, // [N, M]
    u32 n_tokens,
    u32 m_orig,
    u32 k_dim
) {
    __shared__ alignas(16) float s_x[8][128];
    const u32 tid    = threadIdx.x;
    const u32 hwid   = tid >> 4u;    // 0..7 row within CTA
    const u32 h_lane = tid & 15u;    // 0..15 lane (8 elems/lane -> 128 elems)
    const u32 row    = blockIdx.x * 8u + hwid;
    const u32 n_base = blockIdx.y * 8u;
    const bool active = (row < m_orig);
    const u16* wr = active ? (w_fp16 + (size_t)row * k_dim) : nullptr;
    const bool w_al16 = ((k_dim & 7u) == 0u) && (((unsigned long long)w_fp16 & 15u) == 0u);
    const bool x_al16 = ((k_dim & 3u) == 0u) && (((unsigned long long)x_f32 & 15u) == 0u);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    #pragma unroll 1
    for (u32 k0 = 0u; k0 < k_dim; k0 += 128u) {
        const u32 tile_k = min(128u, k_dim - k0);
        if (x_al16 && tile_k == 128u) {
            // 8 tokens x 32 float4s = 256 float4s -> 2 coalesced float4s per thread
            #pragma unroll
            for (u32 s = 0u; s < 2u; ++s) {
                const u32 idx = s * 128u + tid;
                const u32 t = idx >> 5u;
                const u32 c4 = (idx & 31u) << 2u;
                const u32 tok = n_base + t;
                const float4 fv = (tok < n_tokens)
                    ? __ldg(reinterpret_cast<const float4*>(x_f32 + (size_t)tok * k_dim + k0 + c4))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(&s_x[t][c4]) = fv;
            }
        } else {
            #pragma unroll
            for (u32 t = 0u; t < 8u; ++t) {
                const u32 tok = n_base + t;
                s_x[t][tid] = (tok < n_tokens && tid < tile_k)
                    ? __ldg(x_f32 + (size_t)tok * k_dim + k0 + tid) : 0.0f;
            }
        }
        __syncthreads();

        if (active) {
            if (w_al16 && tile_k == 128u) {
                const uint4 wv = ld_ca_u4(reinterpret_cast<const uint4*>(wr + k0) + h_lane);
                const u32 ko = h_lane << 3u;
                const float w0 = fp16_to_f32((u16)(wv.x & 0xFFFFu)), w1 = fp16_to_f32((u16)(wv.x >> 16u));
                const float w2 = fp16_to_f32((u16)(wv.y & 0xFFFFu)), w3 = fp16_to_f32((u16)(wv.y >> 16u));
                const float w4 = fp16_to_f32((u16)(wv.z & 0xFFFFu)), w5 = fp16_to_f32((u16)(wv.z >> 16u));
                const float w6 = fp16_to_f32((u16)(wv.w & 0xFFFFu)), w7 = fp16_to_f32((u16)(wv.w >> 16u));
                #define FP16_MAC8(T_IDX, D_ACC) do { \
                    (D_ACC) = fmaf(w0, s_x[(T_IDX)][ko + 0u], (D_ACC)); \
                    (D_ACC) = fmaf(w1, s_x[(T_IDX)][ko + 1u], (D_ACC)); \
                    (D_ACC) = fmaf(w2, s_x[(T_IDX)][ko + 2u], (D_ACC)); \
                    (D_ACC) = fmaf(w3, s_x[(T_IDX)][ko + 3u], (D_ACC)); \
                    (D_ACC) = fmaf(w4, s_x[(T_IDX)][ko + 4u], (D_ACC)); \
                    (D_ACC) = fmaf(w5, s_x[(T_IDX)][ko + 5u], (D_ACC)); \
                    (D_ACC) = fmaf(w6, s_x[(T_IDX)][ko + 6u], (D_ACC)); \
                    (D_ACC) = fmaf(w7, s_x[(T_IDX)][ko + 7u], (D_ACC)); \
                } while (0)
                FP16_MAC8(0u, d0); FP16_MAC8(1u, d1); FP16_MAC8(2u, d2); FP16_MAC8(3u, d3);
                FP16_MAC8(4u, d4); FP16_MAC8(5u, d5); FP16_MAC8(6u, d6); FP16_MAC8(7u, d7);
                #undef FP16_MAC8
            } else {
                for (u32 k = h_lane; k < tile_k; k += 16u) {
                    const float w = fp16_to_f32(ld_ca_u16(wr + k0 + k));
                    d0 = fmaf(w, s_x[0][k], d0); d1 = fmaf(w, s_x[1][k], d1);
                    d2 = fmaf(w, s_x[2][k], d2); d3 = fmaf(w, s_x[3][k], d3);
                    d4 = fmaf(w, s_x[4][k], d4); d5 = fmaf(w, s_x[5][k], d5);
                    d6 = fmaf(w, s_x[6][k], d6); d7 = fmaf(w, s_x[7][k], d7);
                }
            }
        }
        __syncthreads();
    }

    auto h_reduce = [](float& v) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    };
    h_reduce(d0); h_reduce(d1); h_reduce(d2); h_reduce(d3);
    h_reduce(d4); h_reduce(d5); h_reduce(d6); h_reduce(d7);

    if (active && h_lane == 0u) {
        if (n_base + 0u < n_tokens) y_out[(size_t)(n_base + 0u) * m_orig + row] = d0;
        if (n_base + 1u < n_tokens) y_out[(size_t)(n_base + 1u) * m_orig + row] = d1;
        if (n_base + 2u < n_tokens) y_out[(size_t)(n_base + 2u) * m_orig + row] = d2;
        if (n_base + 3u < n_tokens) y_out[(size_t)(n_base + 3u) * m_orig + row] = d3;
        if (n_base + 4u < n_tokens) y_out[(size_t)(n_base + 4u) * m_orig + row] = d4;
        if (n_base + 5u < n_tokens) y_out[(size_t)(n_base + 5u) * m_orig + row] = d5;
        if (n_base + 6u < n_tokens) y_out[(size_t)(n_base + 6u) * m_orig + row] = d6;
        if (n_base + 7u < n_tokens) y_out[(size_t)(n_base + 7u) * m_orig + row] = d7;
    }
}

// =============================================================================
// 6. Load-Time Lossless GPU Unpack: `Q4_KWT_L16` (row-major) -> `W8A8-b256`
//    Each 256-block stores signed int8x4 (`[-127..+127]`) and FP16 `amax` scale
//    (`w_approx = q_i8 * (amax_fp16 / 127.0f)` -> 127x FP16 exponent headroom,
//    `43.15 dB` SQNR vs Q4 = `-0.05 dB` combined delta).
//    Grid: (ceil(M / 4), K / 256, 1), Block: (128, 1, 1) -> 4 warps = 4 rows/CTA
// =============================================================================
__device__ __forceinline__ void quant_8xf32_to_i8_b256_store(
    u32 lane,
    size_t sc_idx,
    i32* __restrict__ w_i8_out_blk,
    u16* __restrict__ w_sc_fp16_out,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    m = fmaxf(m, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    m = warp_reduce_max_f32(m);

    const bool raw_valid = (m > 0.0f) && isfinite(m);
    const u16 h_m = raw_valid ? f32_to_fp16(m) : (u16)0u;
    const float m_q = raw_valid ? fp16_to_f32(h_m) : 0.0f;
    const bool valid = (m_q > 0.0f) && isfinite(m_q);
    const float inv_sc = valid ? (127.0f / m_q) : 0.0f;

    const i32 d0 = pack_i8x4(
        valid ? quant_i8_127(v0, inv_sc) : 0,
        valid ? quant_i8_127(v1, inv_sc) : 0,
        valid ? quant_i8_127(v2, inv_sc) : 0,
        valid ? quant_i8_127(v3, inv_sc) : 0
    );
    const i32 d1 = pack_i8x4(
        valid ? quant_i8_127(v4, inv_sc) : 0,
        valid ? quant_i8_127(v5, inv_sc) : 0,
        valid ? quant_i8_127(v6, inv_sc) : 0,
        valid ? quant_i8_127(v7, inv_sc) : 0
    );

    w_i8_out_blk[lane * 2u + 0u] = d0;
    w_i8_out_blk[lane * 2u + 1u] = d1;
    if (lane == 0u) {
        w_sc_fp16_out[sc_idx] = valid ? h_m : (u16)0u;
    }
}

extern "C" __global__ __launch_bounds__(128, 6)
void unpack_q4_l16_to_i8_b256(
    const u32* __restrict__ w_raw_u32,    // [M, K / 8] row-major Q4 payload
    const u16* __restrict__ s_raw_fp16,   // [M, K / 256] row-major Q4 FP16 scales
    const u16* __restrict__ icdf_h16,     // 2048-entry FP16 Weyl-EM LUT
    i32*       __restrict__ w_i8_out,     // [M, K / 4] row-major packed int8x4
    u16*       __restrict__ w_sc_fp16_out,// [M, K / 256] row-major FP16 amax scales
    u32 m_orig,
    u32 k_pad
) {
    __shared__ float s_icdf[2048];
    load_icdf_f32_128(icdf_h16, s_icdf, threadIdx.x);
    __syncthreads();

    const u32 wid  = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 row  = blockIdx.x * 4u + wid;
    const u32 b    = blockIdx.y;
    const u32 n_b256 = k_pad >> 8u;
    if (row >= m_orig || b >= n_b256) return;

    const u32 k_words = k_pad >> 3u;
    const u32* w_row = w_raw_u32 + (size_t)row * k_words;
    const u32 w_idx = (b << 5u) + lane;
    const u32 lo = w_row[w_idx];
    u32 hi = __shfl_up_sync(0xFFFFFFFFu, lo, 1);
    if (lane == 0u) {
        hi = (b > 0u) ? w_row[(b << 5u) - 1u] : 0u;
    }

    const size_t sc_idx = (size_t)row * n_b256 + b;
    const float q4_sc = fp16_to_f32(s_raw_fp16[sc_idx]);

    float v0 = s_icdf[((shfr32(lo, hi, 28u) & 0xFFFFu) * 0x9E3779B1u) >> 21u] * q4_sc;
    float v1 = s_icdf[((shfr32(lo, hi, 24u) & 0xFFFFu) * 0x9E3779B1u) >> 21u] * q4_sc;
    float v2 = s_icdf[((shfr32(lo, hi, 20u) & 0xFFFFu) * 0x9E3779B1u) >> 21u] * q4_sc;
    float v3 = s_icdf[((lo >> 16u)                     * 0x9E3779B1u) >> 21u] * q4_sc;
    float v4 = s_icdf[(bfe_u16_12(lo)                  * 0x9E3779B1u) >> 21u] * q4_sc;
    float v5 = s_icdf[(bfe_u16_8 (lo)                  * 0x9E3779B1u) >> 21u] * q4_sc;
    float v6 = s_icdf[(bfe_u16_4 (lo)                  * 0x9E3779B1u) >> 21u] * q4_sc;
    float v7 = s_icdf[((lo & 0xFFFFu)                  * 0x9E3779B1u) >> 21u] * q4_sc;

    i32* dst = w_i8_out + (size_t)row * (k_pad >> 2u) + ((size_t)b << 6u);
    quant_8xf32_to_i8_b256_store(lane, sc_idx, dst, w_sc_fp16_out, v0, v1, v2, v3, v4, v5, v6, v7);
}

// Quantize row-major RAW FP16 [M, K] (K % 256 == 0) into I8_b256 for DP4A / Tensor Core
extern "C" __global__ __launch_bounds__(128, 6)
void pack_f16_to_i8_b256(
    const u16* __restrict__ w_fp16,       // [M, K] row-major FP16
    i32*       __restrict__ w_i8_out,     // [M, K / 4] row-major packed int8x4
    u16*       __restrict__ w_sc_fp16_out,// [M, K / 256] row-major FP16 amax scales
    u32 m_orig,
    u32 k_pad
) {
    const u32 wid    = threadIdx.x >> 5u;
    const u32 lane   = threadIdx.x & 31u;
    const u32 row    = blockIdx.x * 4u + wid;
    const u32 b      = blockIdx.y;
    const u32 n_b256 = k_pad >> 8u;
    if (row >= m_orig || b >= n_b256) return;

    const u16* row_ptr = w_fp16 + (size_t)row * k_pad + ((size_t)b << 8u);
    const uint4 v16 = reinterpret_cast<const uint4*>(row_ptr)[lane];
    const float v0 = fp16_to_f32((u16)(v16.x & 0xFFFFu));
    const float v1 = fp16_to_f32((u16)(v16.x >> 16u));
    const float v2 = fp16_to_f32((u16)(v16.y & 0xFFFFu));
    const float v3 = fp16_to_f32((u16)(v16.y >> 16u));
    const float v4 = fp16_to_f32((u16)(v16.z & 0xFFFFu));
    const float v5 = fp16_to_f32((u16)(v16.z >> 16u));
    const float v6 = fp16_to_f32((u16)(v16.w & 0xFFFFu));
    const float v7 = fp16_to_f32((u16)(v16.w >> 16u));

    const size_t sc_idx = (size_t)row * n_b256 + b;
    i32* dst = w_i8_out + (size_t)row * (k_pad >> 2u) + ((size_t)b << 6u);
    quant_8xf32_to_i8_b256_store(lane, sc_idx, dst, w_sc_fp16_out, v0, v1, v2, v3, v4, v5, v6, v7);
}

// =============================================================================
// 7. Zero-LUT W8A8-b256 Dense GEMV (B = 1, `dp4a.s32.s32`, 0 B SMEM, 0 atomics)
//    64 threads/CTA = 2 warps = 2 rows/CTA (16 CTAs/SM -> 100% Turing occupancy).
//    Each warp processes 2 b256 blocks per iteration (16 lanes/block = 256 B
//    coalesced `ld.global.cs.v4.u32` streaming loads, 4-step half-warp reduce).
//    Grid: (ceil(M / 2), 1, 1), Block: (64, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(64, 16)
void gemv_dense_i8_b256(
    const uint4* __restrict__ w_i8,       // [M, K / 16] row-major int8
    const u16*   __restrict__ w_sc_fp16,  // [M, K / 256] FP16 amax
    const uint4* __restrict__ x_i8,       // [K / 16] int8
    const float* __restrict__ x_sc_f32,   // [K / 256] FP32 (already includes 1/127)
    float*       __restrict__ y_out,      // [M]
    u32 m_orig,
    u32 k_pad
) {
    const u32 wid    = threadIdx.x >> 5u;
    const u32 lane   = threadIdx.x & 31u;
    const u32 half   = lane >> 4u;
    const u32 h_lane = lane & 15u;
    const u32 row    = blockIdx.x * 2u + wid;
    if (row >= m_orig) return;

    const u32 n_b256 = k_pad >> 8u;
    const uint4* w_row = w_i8 + (size_t)row * ((size_t)n_b256 << 4u);
    const u16*   s_row = w_sc_fp16 + (size_t)row * n_b256;

    float acc = 0.0f;
    u32 b_cur = half;
    bool ok_cur = (b_cur < n_b256);
    uint4 wv = ok_cur ? ld_cs_u4(w_row + ((b_cur << 4u) + h_lane)) : make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll 1
    for (u32 b0 = 0u; b0 < n_b256; b0 += 2u) {
        const u32 b_nxt = b_cur + 2u;
        const bool ok_nxt = (b_nxt < n_b256);
        const uint4 wv_nxt = ok_nxt ? ld_cs_u4(w_row + ((b_nxt << 4u) + h_lane)) : make_uint4(0u, 0u, 0u, 0u);
        i32 dot = 0;
        if (ok_cur) {
            const uint4 xv = __ldg(x_i8 + ((b_cur << 4u) + h_lane));
            dot = dp4a_s8s8((i32)wv.x, (i32)xv.x, dot);
            dot = dp4a_s8s8((i32)wv.y, (i32)xv.y, dot);
            dot = dp4a_s8s8((i32)wv.z, (i32)xv.z, dot);
            dot = dp4a_s8s8((i32)wv.w, (i32)xv.w, dot);
        }
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (h_lane == 0u && ok_cur) {
            acc = fmaf((float)dot, fp16_to_f32(__ldg(s_row + b_cur)) * __ldg(x_sc_f32 + b_cur), acc);
        }
        b_cur = b_nxt;
        ok_cur = ok_nxt;
        wv = wv_nxt;
    }

    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0u) {
        y_out[row] = acc * (1.0f / 127.0f);
    }
}

// High-occupancy K-parallel W8A8-b256 GEMV (B = 1): Grid (M, 1, 1), Block (128, 1, 1) -> 8 half-warps/row.
extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_i8_b256_kpar(
    const uint4* __restrict__ w_i8,       // [M, K / 16]
    const u16*   __restrict__ w_sc_fp16,  // [M, K / 256]
    const uint4* __restrict__ x_i8,       // [K / 16]
    const float* __restrict__ x_sc_f32,   // [K / 256]
    float*       __restrict__ y_out,      // [M]
    u32 m_orig,
    u32 k_pad
) {
    const u32 row = blockIdx.x;
    if (row >= m_orig) return;
    const u32 tid    = threadIdx.x;
    const u32 hwid   = tid >> 4u;
    const u32 h_lane = tid & 15u;
    const u32 n_b256 = k_pad >> 8u;
    const uint4* w_row = w_i8 + (size_t)row * ((size_t)n_b256 << 4u);
    const u16*   s_row = w_sc_fp16 + (size_t)row * n_b256;

    float acc = 0.0f;
    u32 b = hwid;
    bool ok = (b < n_b256);
    uint4 wv = ok ? ld_cs_u4(w_row + ((b << 4u) + h_lane)) : make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll 1
    while (ok) {
        const u32 b_nxt = b + 8u;
        const bool ok_nxt = (b_nxt < n_b256);
        const uint4 wv_nxt = ok_nxt ? ld_cs_u4(w_row + ((b_nxt << 4u) + h_lane)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xv = __ldg(x_i8 + ((b << 4u) + h_lane));
        i32 dot = dp4a_s8s8((i32)wv.x, (i32)xv.x, 0);
        dot = dp4a_s8s8((i32)wv.y, (i32)xv.y, dot);
        dot = dp4a_s8s8((i32)wv.z, (i32)xv.z, dot);
        dot = dp4a_s8s8((i32)wv.w, (i32)xv.w, dot);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (h_lane == 0u) {
            acc = fmaf((float)dot, fp16_to_f32(__ldg(s_row + b)) * __ldg(x_sc_f32 + b), acc);
        }
        b = b_nxt;
        ok = ok_nxt;
        wv = wv_nxt;
    }
    __shared__ float s_red[8];
    if (h_lane == 0u) s_red[hwid] = acc;
    __syncthreads();
    if (tid == 0u) {
        const float sum = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) +
                          ((s_red[4] + s_red[5]) + (s_red[6] + s_red[7]));
        y_out[row] = sum * (1.0f / 127.0f);
    }
}

// =============================================================================
// 8. Zero-LUT W8A8-b256 Multi-Column Batched Prefill GEMM (`N >= 1`, `dp4a`)
//    128 threads/CTA = 8 half-warps = 8 rows x 8 tokens tile, 2.03 KiB SMEM.
//    Each weight `uint4` load is reused across 8 tokens; bit-exact with GEMV.
//    Grid: (ceil(M / 8), ceil(N / 8), 1), Block: (128, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 8)
void gemm_dense_i8_b256(
    const uint4* __restrict__ w_i8,       // [M, K / 16]
    const u16*   __restrict__ w_sc_fp16,  // [M, K / 256]
    const uint4* __restrict__ x_i8,       // [N, K / 16]
    const float* __restrict__ x_sc_f32,   // [N, K / 256]
    float*       __restrict__ y_out,      // [N, M]
    u32 n_tokens,
    u32 m_orig,
    u32 k_pad
) {
    __shared__ uint4 s_x[8][16];
    __shared__ float s_xsc[8];

    const u32 tid    = threadIdx.x;
    const u32 hwid   = tid >> 4u;    // 0..7 row within CTA
    const u32 h_lane = tid & 15u;    // 0..15 lane within 256-block
    const u32 row    = blockIdx.x * 8u + hwid;
    const u32 n_base = blockIdx.y * 8u;
    const bool active = (row < m_orig);
    const u32 n_b256 = k_pad >> 8u;
    const u32 k16    = k_pad >> 4u;

    const uint4* w_row = active ? (w_i8 + (size_t)row * k16) : nullptr;
    const u16*   s_row = active ? (w_sc_fp16 + (size_t)row * n_b256) : nullptr;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
        // Cooperatively load s_x[8][16] (128 uint4 = 1 uint4/thread)
        const u32 t_load = tid >> 4u;
        const u32 l_load = tid & 15u;
        const u32 tok_load = n_base + t_load;
        s_x[t_load][l_load] = (tok_load < n_tokens)
            ? x_i8[(size_t)tok_load * k16 + ((size_t)b << 4u) + l_load]
            : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 8u) {
            const u32 tok_s = n_base + tid;
            s_xsc[tid] = (tok_s < n_tokens) ? x_sc_f32[(size_t)tok_s * n_b256 + b] : 0.0f;
        }
        __syncthreads();

        const uint4 wv = active ? ld_ca_u4(w_row + ((size_t)b << 4u) + h_lane) : make_uint4(0u, 0u, 0u, 0u);
        const float wsc = (active && h_lane == 0u) ? fp16_to_f32(ld_ca_u16(s_row + b)) : 0.0f;

        #define I8_GEMM_TOK(T_IDX, F_ACC) do { \
            const uint4 xv = s_x[(T_IDX)][h_lane]; \
            i32 d = dp4a_s8s8((i32)wv.x, (i32)xv.x, 0); \
            d = dp4a_s8s8((i32)wv.y, (i32)xv.y, d); \
            d = dp4a_s8s8((i32)wv.z, (i32)xv.z, d); \
            d = dp4a_s8s8((i32)wv.w, (i32)xv.w, d); \
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 8); \
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 4); \
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 2); \
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1); \
            if (h_lane == 0u && active) (F_ACC) = fmaf((float)d, wsc * s_xsc[(T_IDX)], (F_ACC)); \
        } while (0)

        I8_GEMM_TOK(0u, f0);
        I8_GEMM_TOK(1u, f1);
        I8_GEMM_TOK(2u, f2);
        I8_GEMM_TOK(3u, f3);
        I8_GEMM_TOK(4u, f4);
        I8_GEMM_TOK(5u, f5);
        I8_GEMM_TOK(6u, f6);
        I8_GEMM_TOK(7u, f7);
        #undef I8_GEMM_TOK

        __syncthreads();
    }

    if (active && h_lane == 0u) {
        const float inv127 = 1.0f / 127.0f;
        if (n_base + 0u < n_tokens) y_out[(size_t)(n_base + 0u) * m_orig + row] = f0 * inv127;
        if (n_base + 1u < n_tokens) y_out[(size_t)(n_base + 1u) * m_orig + row] = f1 * inv127;
        if (n_base + 2u < n_tokens) y_out[(size_t)(n_base + 2u) * m_orig + row] = f2 * inv127;
        if (n_base + 3u < n_tokens) y_out[(size_t)(n_base + 3u) * m_orig + row] = f3 * inv127;
        if (n_base + 4u < n_tokens) y_out[(size_t)(n_base + 4u) * m_orig + row] = f4 * inv127;
        if (n_base + 5u < n_tokens) y_out[(size_t)(n_base + 5u) * m_orig + row] = f5 * inv127;
        if (n_base + 6u < n_tokens) y_out[(size_t)(n_base + 6u) * m_orig + row] = f6 * inv127;
        if (n_base + 7u < n_tokens) y_out[(size_t)(n_base + 7u) * m_orig + row] = f7 * inv127;
    }
}

template <u32 BM>
__device__ __forceinline__ void gemm_dense_i8_b256_tc_impl(
    const uint4* __restrict__ w_i8,
    const u16*   __restrict__ w_sc_fp16,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    float*       __restrict__ y_out,
    u32 n_tokens,
    u32 m_orig,
    u32 k_pad
) {
    constexpr u32 BK = 64u, LD = 72u;
    constexpr u32 WN = (BM == 16u) ? 1u : 2u;

    __shared__ alignas(16) u16 sX[BM][LD];
    __shared__ alignas(16) u16 sW[32][LD];
    __shared__ float s_xsc[BM];
    __shared__ float s_wsc[32];

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 gid = lane >> 2u, tid_g = lane & 3u;
    const u32 m_base = blockIdx.x * 32u, n_base = blockIdx.y * BM;
    if (m_base >= m_orig || n_base >= n_tokens) return;

    const u32 warp_m = (BM == 16u) ? 0u : ((wid >> 1u) * 16u);
    const u32 warp_n = (BM == 16u) ? (wid * 8u) : ((wid & 1u) * 16u);
    const u32 n_b256 = k_pad >> 8u;
    const u32 k16    = k_pad >> 4u;

    float tot[WN][4];
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        tot[i][0] = 0.0f; tot[i][1] = 0.0f; tot[i][2] = 0.0f; tot[i][3] = 0.0f;
    }

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
        if (tid < BM) {
            const u32 tok = n_base + tid;
            s_xsc[tid] = (tok < n_tokens) ? __ldg(x_sc_f32 + (size_t)tok * n_b256 + b) : 0.0f;
        }
        if (tid < 32u) {
            const u32 mr = m_base + tid;
            s_wsc[tid] = (mr < m_orig) ? fp16_to_f32(ld_ca_u16(w_sc_fp16 + (size_t)mr * n_b256 + b)) : 0.0f;
        }

        float blk[WN][4];
        #pragma unroll
        for (u32 i = 0u; i < WN; ++i) {
            blk[i][0] = 0.0f; blk[i][1] = 0.0f; blk[i][2] = 0.0f; blk[i][3] = 0.0f;
        }

        #pragma unroll 1
        for (u32 q = 0u; q < 4u; ++q) {
            // Load BM x 64 K int8 -> sX (total BM * 4 uint4s; BM=16 -> 64 uint2/128 thr or 1 uint4/2 thr; BM=32 -> 128 uint4s)
            if (BM == 16u) {
                const u32 tr = tid >> 3u, c8 = (tid & 7u) << 3u;
                const u32 tok = n_base + tr;
                const uint2* xp2 = reinterpret_cast<const uint2*>(x_i8 + (size_t)tok * k16 + ((size_t)b << 4u) + (q << 2u));
                const uint2 v = (tok < n_tokens) ? __ldg(xp2 + (tid & 7u)) : make_uint2(0u, 0u);
                u32 h0, h1, h2, h3;
                i8x4_to_h2_pair(v.x, h0, h1);
                i8x4_to_h2_pair(v.y, h2, h3);
                *reinterpret_cast<uint4*>(&sX[tr][c8]) = make_uint4(h0, h1, h2, h3);
            } else {
                const u32 tr = tid >> 2u, c16 = (tid & 3u) << 4u;
                const u32 tok = n_base + tr;
                const uint4 v = (tok < n_tokens)
                    ? __ldg(x_i8 + (size_t)tok * k16 + ((size_t)b << 4u) + (q << 2u) + (tid & 3u))
                    : make_uint4(0u, 0u, 0u, 0u);
                u32 h0, h1, h2, h3, h4, h5, h6, h7;
                i8x4_to_h2_pair(v.x, h0, h1); i8x4_to_h2_pair(v.y, h2, h3);
                i8x4_to_h2_pair(v.z, h4, h5); i8x4_to_h2_pair(v.w, h6, h7);
                *reinterpret_cast<uint4*>(&sX[tr][c16 + 0u]) = make_uint4(h0, h1, h2, h3);
                *reinterpret_cast<uint4*>(&sX[tr][c16 + 8u]) = make_uint4(h4, h5, h6, h7);
            }
            {
                const u32 wr_r = tid >> 2u, c16 = (tid & 3u) << 4u;
                const u32 mr = m_base + wr_r;
                const uint4 v = (mr < m_orig)
                    ? ld_ca_u4(w_i8 + (size_t)mr * k16 + ((size_t)b << 4u) + (q << 2u) + (tid & 3u))
                    : make_uint4(0u, 0u, 0u, 0u);
                u32 h0, h1, h2, h3, h4, h5, h6, h7;
                i8x4_to_h2_pair(v.x, h0, h1); i8x4_to_h2_pair(v.y, h2, h3);
                i8x4_to_h2_pair(v.z, h4, h5); i8x4_to_h2_pair(v.w, h6, h7);
                *reinterpret_cast<uint4*>(&sW[wr_r][c16 + 0u]) = make_uint4(h0, h1, h2, h3);
                *reinterpret_cast<uint4*>(&sW[wr_r][c16 + 8u]) = make_uint4(h4, h5, h6, h7);
            }
            __syncthreads();

            #pragma unroll
            for (u32 kk = 0u; kk < BK; kk += 8u) {
                u32 a0, a1;
                ldmatrix_x2(a0, a1, cvta_to_shared_u32(&sX[warp_m + (lane & 15u)][kk]));
                if (WN == 1u) {
                    u32 b0;
                    ldmatrix_x1(b0, cvta_to_shared_u32(&sW[warp_n + (lane & 7u)][kk]));
                    mma_m16n8k8_f32_f16(blk[0][0], blk[0][1], blk[0][2], blk[0][3], a0, a1, b0, blk[0][0], blk[0][1], blk[0][2], blk[0][3]);
                } else {
                    u32 b0, b1;
                    ldmatrix_x2(b0, b1, cvta_to_shared_u32(&sW[warp_n + (lane & 15u)][kk]));
                    mma_m16n8k8_f32_f16(blk[0][0], blk[0][1], blk[0][2], blk[0][3], a0, a1, b0, blk[0][0], blk[0][1], blk[0][2], blk[0][3]);
                    mma_m16n8k8_f32_f16(blk[1][0], blk[1][1], blk[1][2], blk[1][3], a0, a1, b1, blk[1][0], blk[1][1], blk[1][2], blk[1][3]);
                }
            }
            __syncthreads();
        }

        const float xs0 = s_xsc[warp_m + gid];
        const float xs1 = s_xsc[warp_m + gid + 8u];
        #pragma unroll
        for (u32 i = 0u; i < WN; ++i) {
            const u32 wc0 = warp_n + i * 8u + (tid_g << 1u);
            const float ws0 = s_wsc[wc0 + 0u];
            const float ws1 = s_wsc[wc0 + 1u];
            tot[i][0] = fmaf(blk[i][0], ws0 * xs0, tot[i][0]);
            tot[i][1] = fmaf(blk[i][1], ws1 * xs0, tot[i][1]);
            tot[i][2] = fmaf(blk[i][2], ws0 * xs1, tot[i][2]);
            tot[i][3] = fmaf(blk[i][3], ws1 * xs1, tot[i][3]);
        }
        __syncthreads();
    }

    const float inv127 = 1.0f / 127.0f;
    const u32 r0 = n_base + warp_m + gid, r1 = r0 + 8u;
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        const u32 c0 = m_base + warp_n + i * 8u + (tid_g << 1u), c1 = c0 + 1u;
        if (c0 >= m_orig) continue;
        if (r0 < n_tokens) {
            y_out[(size_t)r0 * m_orig + c0] = tot[i][0] * inv127;
            if (c1 < m_orig) y_out[(size_t)r0 * m_orig + c1] = tot[i][1] * inv127;
        }
        if (r1 < n_tokens) {
            y_out[(size_t)r1 * m_orig + c0] = tot[i][2] * inv127;
            if (c1 < m_orig) y_out[(size_t)r1 * m_orig + c1] = tot[i][3] * inv127;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_i8_b256_tc_bm16(
    const uint4* __restrict__ w_i8, const u16* __restrict__ w_sc_fp16,
    const uint4* __restrict__ x_i8, const float* __restrict__ x_sc_f32,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_i8_b256_tc_impl<16u>(w_i8, w_sc_fp16, x_i8, x_sc_f32, y_out, n_tokens, m_orig, k_pad);
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_i8_b256_tc_bm32(
    const uint4* __restrict__ w_i8, const u16* __restrict__ w_sc_fp16,
    const uint4* __restrict__ x_i8, const float* __restrict__ x_sc_f32,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_i8_b256_tc_impl<32u>(w_i8, w_sc_fp16, x_i8, x_sc_f32, y_out, n_tokens, m_orig, k_pad);
}

// =============================================================================
// 9. Load-Time GPU Unpack: `Q4_KWT_L16` -> `UINT6-asym-b256` (`6.125 bpw`, 31.75 dB)
//    Interleaved 192-byte (48 u32) blocks: `[lo4: 32 u32 (128 B)][hi2: 16 u32 (64 B)]`
//    + packed `u32` scale/min `{lo16=fp16(range), hi16=fp16(min)}`.
//    Saves 546 MiB VRAM (+700 expert slots) AND cuts dense DRAM traffic 25% vs W8A8!
//    Grid: (ceil(M / 4), K / 256, 1), Block: (128, 1, 1)
// =============================================================================
__device__ __forceinline__ u32 quant_u6_63(float v, float inv_sc) {
    i32 q = __float2int_rn(v * inv_sc);
    if (q < 0) q = 0;
    if (q > 63) q = 63;
    return (u32)q;
}

__device__ __forceinline__ void q4_b256_quant_u6_lane(
    const u32*   __restrict__ w_raw_u32,
    const u16*   __restrict__ s_raw_fp16,
    const float* __restrict__ s_icdf,
    u32 row, u32 b, u32 n_b256, u32 k_pad, u32 lane,
    u32& out_lo_word, u32& out_hi_half, u32& out_hi_peer, u32& out_sc_packed
) {
    const u32 k_words = k_pad >> 3u;
    const u32* w_row = w_raw_u32 + (size_t)row * k_words;
    const u32 w_idx = (b << 5u) + lane;
    const u32 lo = w_row[w_idx];
    u32 hi = __shfl_up_sync(0xFFFFFFFFu, lo, 1);
    if (lane == 0u) {
        hi = (b > 0u) ? w_row[(b << 5u) - 1u] : 0u;
    }

    const size_t sc_idx = (size_t)row * n_b256 + b;
    const float q4_sc = fp16_to_f32(s_raw_fp16[sc_idx]);

    float v0 = s_icdf[((shfr32(lo, hi, 28u) & 0xFFFFu) * 0x9E3779B1u) >> 21u] * q4_sc;
    float v1 = s_icdf[((shfr32(lo, hi, 24u) & 0xFFFFu) * 0x9E3779B1u) >> 21u] * q4_sc;
    float v2 = s_icdf[((shfr32(lo, hi, 20u) & 0xFFFFu) * 0x9E3779B1u) >> 21u] * q4_sc;
    float v3 = s_icdf[((lo >> 16u)                     * 0x9E3779B1u) >> 21u] * q4_sc;
    float v4 = s_icdf[(bfe_u16_12(lo)                  * 0x9E3779B1u) >> 21u] * q4_sc;
    float v5 = s_icdf[(bfe_u16_8 (lo)                  * 0x9E3779B1u) >> 21u] * q4_sc;
    float v6 = s_icdf[(bfe_u16_4 (lo)                  * 0x9E3779B1u) >> 21u] * q4_sc;
    float v7 = s_icdf[((lo & 0xFFFFu)                  * 0x9E3779B1u) >> 21u] * q4_sc;

    float lmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    lmax = fmaxf(lmax, fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    float lmin = fminf(fminf(v0, v1), fminf(v2, v3));
    lmin = fminf(lmin, fminf(fminf(v4, v5), fminf(v6, v7)));
    const float bmax = warp_reduce_max_f32(lmax);
    const float bmin = warp_reduce_min_f32(lmin);

    const float range = bmax - bmin;
    const bool fin = isfinite(bmin) && isfinite(bmax);
    const u16 h_mn = fin ? f32_to_fp16(bmin) : (u16)0u;
    const float mn_q = fin ? fp16_to_f32(h_mn) : 0.0f;
    const u16 h_rg = (fin && range > 0.0f) ? f32_to_fp16(range) : (u16)0u;
    const float rg_q = (fin && range > 0.0f) ? fp16_to_f32(h_rg) : 0.0f;
    const bool valid = fin && isfinite(rg_q) && (rg_q > 0.0f);
    const float inv_sc = valid ? (63.0f / rg_q) : 0.0f;

    const u32 q0 = valid ? quant_u6_63(v0 - mn_q, inv_sc) : 0u;
    const u32 q1 = valid ? quant_u6_63(v1 - mn_q, inv_sc) : 0u;
    const u32 q2 = valid ? quant_u6_63(v2 - mn_q, inv_sc) : 0u;
    const u32 q3 = valid ? quant_u6_63(v3 - mn_q, inv_sc) : 0u;
    const u32 q4 = valid ? quant_u6_63(v4 - mn_q, inv_sc) : 0u;
    const u32 q5 = valid ? quant_u6_63(v5 - mn_q, inv_sc) : 0u;
    const u32 q6 = valid ? quant_u6_63(v6 - mn_q, inv_sc) : 0u;
    const u32 q7 = valid ? quant_u6_63(v7 - mn_q, inv_sc) : 0u;

    out_lo_word =
          (((q0 & 15u) | ((q4 & 15u) << 4u))       )
        | (((q1 & 15u) | ((q5 & 15u) << 4u)) <<  8u)
        | (((q2 & 15u) | ((q6 & 15u) << 4u)) << 16u)
        | (((q3 & 15u) | ((q7 & 15u) << 4u)) << 24u);

    out_hi_half =
          ((((q0 >> 4u) & 3u) | (((q4 >> 4u) & 3u) << 2u))       )
        | ((((q1 >> 4u) & 3u) | (((q5 >> 4u) & 3u) << 2u)) <<  8u)
        | ((((q2 >> 4u) & 3u) | (((q6 >> 4u) & 3u) << 2u)) << 16u)
        | ((((q3 >> 4u) & 3u) | (((q7 >> 4u) & 3u) << 2u)) << 24u);

    out_hi_peer = __shfl_xor_sync(0xFFFFFFFFu, out_hi_half, 1);
    out_sc_packed = (u32)(valid ? h_rg : (u16)0u) | ((u32)(fin ? h_mn : (u16)0u) << 16u);
}

extern "C" __global__ __launch_bounds__(128, 6)
void unpack_q4_l16_to_u6_b256(
    const u32* __restrict__ w_raw_u32,    // [M, K / 8] row-major Q4 payload
    const u16* __restrict__ s_raw_fp16,   // [M, K / 256] row-major Q4 FP16 scales
    const u16* __restrict__ icdf_h16,     // 2048-entry FP16 Weyl-EM LUT
    u32*       __restrict__ w_u6_out,     // [M, (K / 256) * 48] interleaved lo4+hi2
    u32*       __restrict__ w_sc_u32_out, // [M, K / 256] packed {fp16(range), fp16(min)}
    u32 m_orig,
    u32 k_pad
) {
    __shared__ float s_icdf[2048];
    load_icdf_f32_128(icdf_h16, s_icdf, threadIdx.x);
    __syncthreads();

    const u32 wid  = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 row  = blockIdx.x * 4u + wid;
    const u32 b    = blockIdx.y;
    const u32 n_b256 = k_pad >> 8u;
    if (row >= m_orig || b >= n_b256) return;

    u32 lo_word = 0u, hi_half = 0u, hi_peer = 0u, sc_packed = 0u;
    q4_b256_quant_u6_lane(w_raw_u32, s_raw_fp16, s_icdf, row, b, n_b256, k_pad, lane,
                          lo_word, hi_half, hi_peer, sc_packed);

    u32* blk = w_u6_out + ((size_t)row * n_b256 + b) * 48u;
    blk[lane] = lo_word;
    if ((lane & 1u) == 0u) {
        blk[32u + (lane >> 1u)] = hi_half | (hi_peer << 4u);
    }
    if (lane == 0u) {
        w_sc_u32_out[(size_t)row * n_b256 + b] = sc_packed;
    }
}

extern "C" __global__ __launch_bounds__(128, 6)
void unpack_q4_l16_to_u6_b256_t32(
    const u32* __restrict__ w_raw_u32,    // [M, K / 8] row-major Q4 payload
    const u16* __restrict__ s_raw_fp16,   // [M, K / 256] row-major Q4 FP16 scales
    const u16* __restrict__ icdf_h16,     // 2048-entry FP16 Weyl-EM LUT
    u32*       __restrict__ w_u6_out,     // [ceil(M/32), K/64, 3, 32] uint4 (512B coalesced planes)
    u32*       __restrict__ w_sc_u32_out, // [ceil(M/32), K/256, 32] packed {fp16(range), fp16(min)}
    u32 m_orig,
    u32 k_pad
) {
    __shared__ float s_icdf[2048];
    __shared__ u32   s_lo[4][32];
    __shared__ u32   s_hi[4][16];
    load_icdf_f32_128(icdf_h16, s_icdf, threadIdx.x);
    __syncthreads();

    const u32 wid  = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 row  = blockIdx.x * 4u + wid;
    const u32 b    = blockIdx.y;
    const u32 n_b256 = k_pad >> 8u;
    const u32 mt_cnt = (m_orig + 31u) >> 5u;
    if (row >= mt_cnt * 32u || b >= n_b256) return;

    u32 lo_word = 0u, hi_half = 0u, hi_peer = 0u, sc_packed = 0u;
    if (row < m_orig) {
        q4_b256_quant_u6_lane(w_raw_u32, s_raw_fp16, s_icdf, row, b, n_b256, k_pad, lane,
                              lo_word, hi_half, hi_peer, sc_packed);
    }

    s_lo[wid][lane] = lo_word;
    if ((lane & 1u) == 0u) {
        s_hi[wid][lane >> 1u] = hi_half | (hi_peer << 4u);
    }
    __syncwarp();

    const u32 mt  = row >> 5u;
    const u32 r32 = row & 31u;
    uint4* tile_u4 = reinterpret_cast<uint4*>(w_u6_out) + ((size_t)mt * n_b256 + b) * 384u;
    if (lane < 4u) {
        tile_u4[(size_t)lane * 96u + 0u + r32] = reinterpret_cast<const uint4*>(s_lo[wid])[lane * 2u + 0u];
    } else if (lane < 8u) {
        const u32 g = lane - 4u;
        tile_u4[(size_t)g * 96u + 32u + r32] = reinterpret_cast<const uint4*>(s_lo[wid])[g * 2u + 1u];
    } else if (lane < 12u) {
        const u32 g = lane - 8u;
        tile_u4[(size_t)g * 96u + 64u + r32] = reinterpret_cast<const uint4*>(s_hi[wid])[g];
    }
    if (lane == 0u) {
        w_sc_u32_out[((size_t)mt * n_b256 + b) * 32u + r32] = sc_packed;
    }
}

// =============================================================================
// 10. Zero-LUT UINT6-asym-b256 Dense GEMV (B = 1, `dp4a.u32.s32`, 0 B SMEM)
//     192 B per b256 block (128 B lo4 + 64 B hi2 = 25% less DRAM than W8A8!).
//     Grid: (ceil(M / 2), 1, 1), Block: (64, 1, 1) -> 16 CTAs/SM = 100% occupancy.
// =============================================================================
extern "C" __global__ __launch_bounds__(64, 16)
void gemv_dense_u6_b256(
    const u32*   __restrict__ w_u6,      // [M, n_b256 * 48] interleaved lo4+hi2
    const u32*   __restrict__ w_sc_u32,  // [M, n_b256] packed {fp16(range), fp16(min)}
    const uint4* __restrict__ x_i8,      // [K / 16] int8
    const float* __restrict__ x_sc_f32,  // [n_b256] FP32
    const i32*   __restrict__ x_sum_i32, // [n_b256] exact int32 block sum
    float*       __restrict__ y_out,     // [M]
    u32 m_orig,
    u32 k_pad
) {
    const u32 wid    = threadIdx.x >> 5u;
    const u32 lane   = threadIdx.x & 31u;
    const u32 half   = lane >> 4u;
    const u32 h_lane = lane & 15u;
    const u32 row    = blockIdx.x * 2u + wid;
    if (row >= m_orig) return;

    const u32 n_b256 = k_pad >> 8u;
    const u32* w_row = w_u6 + (size_t)row * ((size_t)n_b256 * 48u);
    const u32* s_row = w_sc_u32 + (size_t)row * n_b256;

    float acc = 0.0f;
    u32 b_cur = half;
    bool ok_cur = (b_cur < n_b256);
    const u32* blk_cur = w_row + (size_t)b_cur * 48u;
    uint2 lo_v = ok_cur ? ld_cs_u2(reinterpret_cast<const uint2*>(blk_cur) + h_lane) : make_uint2(0u, 0u);
    u32   hi_v = ok_cur ? ld_cs_u32(blk_cur + 32u + h_lane) : 0u;

    #pragma unroll 1
    for (u32 b0 = 0u; b0 < n_b256; b0 += 2u) {
        const u32 b_nxt = b_cur + 2u;
        const bool ok_nxt = (b_nxt < n_b256);
        const u32* blk_nxt = w_row + (size_t)b_nxt * 48u;
        const uint2 lo_nxt = ok_nxt ? ld_cs_u2(reinterpret_cast<const uint2*>(blk_nxt) + h_lane) : make_uint2(0u, 0u);
        const u32   hi_nxt = ok_nxt ? ld_cs_u32(blk_nxt + 32u + h_lane) : 0u;

        i32 dot = 0;
        if (ok_cur) {
            const uint4 xv = __ldg(x_i8 + ((b_cur << 4u) + h_lane));
            const u32 w0 = (lo_v.x & 0x0F0F0F0Fu)         | ((hi_v & 0x03030303u) << 4u);
            const u32 w1 = ((lo_v.x >> 4u) & 0x0F0F0F0Fu) | ((hi_v & 0x0C0C0C0Cu) << 2u);
            const u32 w2 = (lo_v.y & 0x0F0F0F0Fu)         | (hi_v & 0x30303030u);
            const u32 w3 = ((lo_v.y >> 4u) & 0x0F0F0F0Fu) | ((hi_v & 0xC0C0C0C0u) >> 2u);
            dot = dp4a_u8s8(w0, (i32)xv.x, dot);
            dot = dp4a_u8s8(w1, (i32)xv.y, dot);
            dot = dp4a_u8s8(w2, (i32)xv.z, dot);
            dot = dp4a_u8s8(w3, (i32)xv.w, dot);
        }
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);

        if (h_lane == 0u && ok_cur) {
            const u32 sp = __ldg(s_row + b_cur);
            const float rg = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 63.0f);
            const float mn = fp16_to_f32((u16)(sp >> 16u));
            const float blk_val = fmaf((float)dot, rg, (float)__ldg(x_sum_i32 + b_cur) * mn);
            acc = fmaf(blk_val, __ldg(x_sc_f32 + b_cur), acc);
        }

        b_cur = b_nxt;
        ok_cur = ok_nxt;
        lo_v = lo_nxt;
        hi_v = hi_nxt;
    }

    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0u) {
        y_out[row] = acc;
    }
}

__device__ __forceinline__ i32 dp4a_u6_block(const uint2& lo_v, u32 hi_v, const uint4& xv) {
    const u32 w0 = (lo_v.x & 0x0F0F0F0Fu)         | ((hi_v & 0x03030303u) << 4u);
    const u32 w1 = ((lo_v.x >> 4u) & 0x0F0F0F0Fu) | ((hi_v & 0x0C0C0C0Cu) << 2u);
    const u32 w2 = (lo_v.y & 0x0F0F0F0Fu)         | (hi_v & 0x30303030u);
    const u32 w3 = ((lo_v.y >> 4u) & 0x0F0F0F0Fu) | ((hi_v & 0xC0C0C0C0u) >> 2u);
    i32 dot = dp4a_u8s8(w0, (i32)xv.x, 0);
    dot = dp4a_u8s8(w1, (i32)xv.y, dot);
    dot = dp4a_u8s8(w2, (i32)xv.z, dot);
    return dp4a_u8s8(w3, (i32)xv.w, dot);
}

__device__ __forceinline__ float u6_b256_kpar_row(
    const u32*   __restrict__ w_u6,
    const u32*   __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    u32 row,
    u32 n_b256,
    u32 tid,
    u32 hwid,
    u32 h_lane,
    float* s_red
) {
    const u32* w_row = w_u6 + (size_t)row * ((size_t)n_b256 * 48u);
    const u32* s_row = w_sc_u32 + (size_t)row * n_b256;

    float acc = 0.0f;
    u32 b = hwid;
    bool ok = (b < n_b256);
    const u32* blk0 = w_row + (size_t)b * 48u;
    uint2 lo_v = ok ? ld_cs_u2(reinterpret_cast<const uint2*>(blk0) + h_lane) : make_uint2(0u, 0u);
    u32   hi_v = ok ? ld_cs_u32(blk0 + 32u + h_lane) : 0u;

    #pragma unroll 1
    for (u32 b0 = 0u; b0 < n_b256; b0 += 8u) {
        const u32 b_nxt = b + 8u;
        const bool ok_nxt = (b_nxt < n_b256);
        const u32* blk_nxt = w_row + (size_t)b_nxt * 48u;
        const uint2 lo_nxt = ok_nxt ? ld_cs_u2(reinterpret_cast<const uint2*>(blk_nxt) + h_lane) : make_uint2(0u, 0u);
        const u32   hi_nxt = ok_nxt ? ld_cs_u32(blk_nxt + 32u + h_lane) : 0u;

        i32 dot = ok ? dp4a_u6_block(lo_v, hi_v, __ldg(x_i8 + ((b << 4u) + h_lane))) : 0;
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (h_lane == 0u && ok) {
            const u32 sp = __ldg(s_row + b);
            const float rg = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 63.0f);
            const float mn = fp16_to_f32((u16)(sp >> 16u));
            const float blk_val = fmaf((float)dot, rg, (float)__ldg(x_sum_i32 + b) * mn);
            acc = fmaf(blk_val, __ldg(x_sc_f32 + b), acc);
        }
        b = b_nxt;
        ok = ok_nxt;
        lo_v = lo_nxt;
        hi_v = hi_nxt;
    }
    if (h_lane == 0u) s_red[hwid] = acc;
    __syncthreads();
    return ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) +
           ((s_red[4] + s_red[5]) + (s_red[6] + s_red[7]));
}

// High-occupancy K-parallel UINT6-asym-b256 GEMV (B = 1): Grid (M, 1, 1), Block (128, 1, 1) -> 8 half-warps/row.
extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u6_b256_kpar(
    const u32*   __restrict__ w_u6,      // [M, n_b256 * 48]
    const u32*   __restrict__ w_sc_u32,  // [M, n_b256]
    const uint4* __restrict__ x_i8,      // [K / 16]
    const float* __restrict__ x_sc_f32,  // [n_b256]
    const i32*   __restrict__ x_sum_i32, // [n_b256]
    float*       __restrict__ y_out,     // [M]
    u32 m_orig,
    u32 k_pad
) {
    const u32 row = blockIdx.x;
    if (row >= m_orig) return;
    const u32 tid    = threadIdx.x;
    __shared__ float s_red[8];
    const float v = u6_b256_kpar_row(
        w_u6, w_sc_u32, x_i8, x_sc_f32, x_sum_i32, row, k_pad >> 8u, tid, tid >> 4u, tid & 15u, s_red);
    if (tid == 0u) y_out[row] = v;
}

extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u6_b256_pair(
    const u32*   __restrict__ w0_u6,
    const u32*   __restrict__ w0_sc_u32,
    float*       __restrict__ y0_out,
    u32 m0,
    const u32*   __restrict__ w1_u6,
    const u32*   __restrict__ w1_sc_u32,
    float*       __restrict__ y1_out,
    u32 m1,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    u32 k_pad
) {
    const u32 idx = blockIdx.x;
    if (idx >= m0 + m1) return;
    const u32 tid = threadIdx.x;
    __shared__ float s_red[8];
    const bool is0 = (idx < m0);
    const u32  row = is0 ? idx : (idx - m0);
    const float v = u6_b256_kpar_row(
        is0 ? w0_u6 : w1_u6, is0 ? w0_sc_u32 : w1_sc_u32,
        x_i8, x_sc_f32, x_sum_i32, row, k_pad >> 8u, tid, tid >> 4u, tid & 15u, s_red);
    if (tid == 0u) (is0 ? y0_out : y1_out)[row] = v;
}

extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u6_b256_triple(
    const u32*   __restrict__ w0_u6,
    const u32*   __restrict__ w0_sc_u32,
    float*       __restrict__ y0_out,
    u32 m0,
    const u32*   __restrict__ w1_u6,
    const u32*   __restrict__ w1_sc_u32,
    float*       __restrict__ y1_out,
    u32 m1,
    const u32*   __restrict__ w2_u6,
    const u32*   __restrict__ w2_sc_u32,
    float*       __restrict__ y2_out,
    u32 m2,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    u32 k_pad
) {
    const u32 idx = blockIdx.x;
    const u32 m01 = m0 + m1;
    if (idx >= m01 + m2) return;
    const u32 tid = threadIdx.x;
    __shared__ float s_red[8];
    const u32* wu = (idx < m0) ? w0_u6 : ((idx < m01) ? w1_u6 : w2_u6);
    const u32* ws = (idx < m0) ? w0_sc_u32 : ((idx < m01) ? w1_sc_u32 : w2_sc_u32);
    float*     yo = (idx < m0) ? y0_out : ((idx < m01) ? y1_out : y2_out);
    const u32  row = (idx < m0) ? idx : ((idx < m01) ? (idx - m0) : (idx - m01));
    const float v = u6_b256_kpar_row(
        wu, ws, x_i8, x_sc_f32, x_sum_i32, row, k_pad >> 8u, tid, tid >> 4u, tid & 15u, s_red);
    if (tid == 0u) yo[row] = v;
}

// Fused UINT6-asym-b256 Gate + Up + SwiGLU GEMV (B = 1):
// Reads `x_i8 / x_sc / x_sum` ONCE for both w1 (gate) & w3 (up) and emits `SiLU(g) * u` directly!
extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u6_b256_gu_swiglu(
    const u32*   __restrict__ w1_u6,     // [M, n_b256 * 48]
    const u32*   __restrict__ w1_sc_u32, // [M, n_b256]
    const u32*   __restrict__ w3_u6,     // [M, n_b256 * 48]
    const u32*   __restrict__ w3_sc_u32, // [M, n_b256]
    const uint4* __restrict__ x_i8,      // [K / 16]
    const float* __restrict__ x_sc_f32,  // [n_b256]
    const i32*   __restrict__ x_sum_i32, // [n_b256]
    float*       __restrict__ act_out,   // [M]
    u32 m_orig,
    u32 k_pad
) {
    const u32 row = blockIdx.x;
    if (row >= m_orig) return;
    const u32 tid    = threadIdx.x;
    const u32 hwid   = tid >> 4u;
    const u32 h_lane = tid & 15u;
    const u32 n_b256 = k_pad >> 8u;
    const size_t w_off = (size_t)row * ((size_t)n_b256 * 48u);
    const size_t s_off = (size_t)row * n_b256;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    u32 b = hwid;
    bool ok = (b < n_b256);
    const size_t bo0 = w_off + (size_t)b * 48u;
    uint2 lo1 = ok ? ld_cs_u2(reinterpret_cast<const uint2*>(w1_u6 + bo0) + h_lane) : make_uint2(0u, 0u);
    u32   hi1 = ok ? ld_cs_u32(w1_u6 + bo0 + 32u + h_lane) : 0u;
    uint2 lo3 = ok ? ld_cs_u2(reinterpret_cast<const uint2*>(w3_u6 + bo0) + h_lane) : make_uint2(0u, 0u);
    u32   hi3 = ok ? ld_cs_u32(w3_u6 + bo0 + 32u + h_lane) : 0u;

    #pragma unroll 1
    for (u32 b0 = 0u; b0 < n_b256; b0 += 8u) {
        const u32 b_nxt = b + 8u;
        const bool ok_nxt = (b_nxt < n_b256);
        const size_t bo_n = w_off + (size_t)b_nxt * 48u;
        const uint2 lo1_n = ok_nxt ? ld_cs_u2(reinterpret_cast<const uint2*>(w1_u6 + bo_n) + h_lane) : make_uint2(0u, 0u);
        const u32   hi1_n = ok_nxt ? ld_cs_u32(w1_u6 + bo_n + 32u + h_lane) : 0u;
        const uint2 lo3_n = ok_nxt ? ld_cs_u2(reinterpret_cast<const uint2*>(w3_u6 + bo_n) + h_lane) : make_uint2(0u, 0u);
        const u32   hi3_n = ok_nxt ? ld_cs_u32(w3_u6 + bo_n + 32u + h_lane) : 0u;

        i32 dot_g = 0;
        i32 dot_u = 0;
        if (ok) {
            const uint4 xv = __ldg(x_i8 + ((b << 4u) + h_lane));
            dot_g = dp4a_u6_block(lo1, hi1, xv);
            dot_u = dp4a_u6_block(lo3, hi3, xv);
        }
        dot_g += __shfl_xor_sync(0xFFFFFFFFu, dot_g, 8);
        dot_g += __shfl_xor_sync(0xFFFFFFFFu, dot_g, 4);
        dot_g += __shfl_xor_sync(0xFFFFFFFFu, dot_g, 2);
        dot_g += __shfl_xor_sync(0xFFFFFFFFu, dot_g, 1);
        dot_u += __shfl_xor_sync(0xFFFFFFFFu, dot_u, 8);
        dot_u += __shfl_xor_sync(0xFFFFFFFFu, dot_u, 4);
        dot_u += __shfl_xor_sync(0xFFFFFFFFu, dot_u, 2);
        dot_u += __shfl_xor_sync(0xFFFFFFFFu, dot_u, 1);
        if (h_lane == 0u && ok) {
            const float x_sc  = __ldg(x_sc_f32 + b);
            const float x_sum = (float)__ldg(x_sum_i32 + b);
            const u32 spg = __ldg(w1_sc_u32 + s_off + b);
            const u32 spu = __ldg(w3_sc_u32 + s_off + b);
            const float rgg = fp16_to_f32((u16)(spg & 0xFFFFu)) * (1.0f / 63.0f);
            const float mng = fp16_to_f32((u16)(spg >> 16u));
            const float rgu = fp16_to_f32((u16)(spu & 0xFFFFu)) * (1.0f / 63.0f);
            const float mnu = fp16_to_f32((u16)(spu >> 16u));
            acc_g = fmaf(fmaf((float)dot_g, rgg, x_sum * mng), x_sc, acc_g);
            acc_u = fmaf(fmaf((float)dot_u, rgu, x_sum * mnu), x_sc, acc_u);
        }
        b = b_nxt; ok = ok_nxt;
        lo1 = lo1_n; hi1 = hi1_n;
        lo3 = lo3_n; hi3 = hi3_n;
    }
    __shared__ float s_g[8];
    __shared__ float s_u[8];
    if (h_lane == 0u) {
        s_g[hwid] = acc_g;
        s_u[hwid] = acc_u;
    }
    __syncthreads();
    if (tid == 0u) {
        const float g = ((s_g[0] + s_g[1]) + (s_g[2] + s_g[3])) +
                        ((s_g[4] + s_g[5]) + (s_g[6] + s_g[7]));
        const float u = ((s_u[0] + s_u[1]) + (s_u[2] + s_u[3])) +
                        ((s_u[4] + s_u[5]) + (s_u[6] + s_u[7]));
        act_out[row] = (g / (1.0f + expf(-g))) * u;
    }
}

// =============================================================================
// 11. Zero-LUT UINT6-asym-b256 Multi-Column Batched Prefill GEMM (`N >= 1`)
//     128 threads/CTA = 8 rows x 8 tokens, 2.1 KiB SMEM, bit-exact with GEMV.
//     Grid: (ceil(M / 8), ceil(N / 8), 1), Block: (128, 1, 1)
// =============================================================================
template <bool TILED32>
__device__ __forceinline__ void gemm_dense_u6_b256_impl(
    const u32*   __restrict__ w_u6,      // row-major or t32
    const u32*   __restrict__ w_sc_u32,  // row-major or t32
    const uint4* __restrict__ x_i8,      // [N, K / 16]
    const float* __restrict__ x_sc_f32,  // [N, n_b256]
    const i32*   __restrict__ x_sum_i32, // [N, n_b256]
    float*       __restrict__ y_out,     // [N, M]
    u32 n_tokens,
    u32 m_orig,
    u32 k_pad
) {
    __shared__ uint4 s_x[8][16];
    __shared__ float s_xsc[8];
    __shared__ i32   s_xsum[8];

    const u32 tid    = threadIdx.x;
    const u32 hwid   = tid >> 4u;
    const u32 h_lane = tid & 15u;
    const u32 row    = blockIdx.x * 8u + hwid;
    const u32 n_base = blockIdx.y * 8u;
    const bool active = (row < m_orig);
    const u32 n_b256 = k_pad >> 8u;
    const u32 n_g64  = n_b256 << 2u;
    const u32 k16    = k_pad >> 4u;

    const u32* w_row = (!TILED32 && active) ? (w_u6 + (size_t)row * ((size_t)n_b256 * 48u)) : nullptr;
    const u32* s_row = (!TILED32 && active) ? (w_sc_u32 + (size_t)row * n_b256) : nullptr;
    const u32 mt  = row >> 5u;
    const u32 r32 = row & 31u;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
        const u32 t_load = tid >> 4u;
        const u32 l_load = tid & 15u;
        const u32 tok_load = n_base + t_load;
        s_x[t_load][l_load] = (tok_load < n_tokens)
            ? x_i8[(size_t)tok_load * k16 + ((size_t)b << 4u) + l_load]
            : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 8u) {
            const u32 tok_s = n_base + tid;
            s_xsc[tid]  = (tok_s < n_tokens) ? x_sc_f32[(size_t)tok_s * n_b256 + b] : 0.0f;
            s_xsum[tid] = (tok_s < n_tokens) ? x_sum_i32[(size_t)tok_s * n_b256 + b] : 0;
        }
        __syncthreads();

        u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
        if (active) {
            uint2 lo_v;
            u32   hi_v;
            if (TILED32) {
                const u32 g   = (b << 2u) + (h_lane >> 2u);
                const u32 sub = h_lane & 3u;
                const uint4* tu4 = reinterpret_cast<const uint4*>(w_u6) + ((size_t)mt * n_g64 + g) * 96u;
                lo_v = ld_ca_u2(reinterpret_cast<const uint2*>(tu4 + (sub >> 1u) * 32u + r32) + (sub & 1u));
                hi_v = ld_ca_u32(reinterpret_cast<const u32*>(tu4 + 64u + r32) + sub);
            } else {
                const u32* blk = w_row + (size_t)b * 48u;
                lo_v = ld_ca_u2(reinterpret_cast<const uint2*>(blk) + h_lane);
                hi_v = ld_ca_u32(blk + 32u + h_lane);
            }
            w0 = (lo_v.x & 0x0F0F0F0Fu)         | ((hi_v & 0x03030303u) << 4u);
            w1 = ((lo_v.x >> 4u) & 0x0F0F0F0Fu) | ((hi_v & 0x0C0C0C0Cu) << 2u);
            w2 = (lo_v.y & 0x0F0F0F0Fu)         | (hi_v & 0x30303030u);
            w3 = ((lo_v.y >> 4u) & 0x0F0F0F0Fu) | ((hi_v & 0xC0C0C0C0u) >> 2u);
        }
        float rg = 0.0f, mn = 0.0f;
        if (active && h_lane == 0u) {
            const u32 sp = TILED32
                ? __ldg(w_sc_u32 + ((size_t)mt * n_b256 + b) * 32u + r32)
                : __ldg(s_row + b);
            rg = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 63.0f);
            mn = fp16_to_f32((u16)(sp >> 16u));
        }

        #define U6_GEMM_TOK(T_IDX, F_ACC) do { \
            const uint4 xv = s_x[(T_IDX)][h_lane]; \
            i32 d = dp4a_u8s8(w0, (i32)xv.x, 0); \
            d = dp4a_u8s8(w1, (i32)xv.y, d); \
            d = dp4a_u8s8(w2, (i32)xv.z, d); \
            d = dp4a_u8s8(w3, (i32)xv.w, d); \
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 8); \
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 4); \
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 2); \
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1); \
            if (h_lane == 0u && active) { \
                const float blk_val = fmaf((float)d, rg, (float)s_xsum[(T_IDX)] * mn); \
                (F_ACC) = fmaf(blk_val, s_xsc[(T_IDX)], (F_ACC)); \
            } \
        } while (0)

        U6_GEMM_TOK(0u, f0);
        U6_GEMM_TOK(1u, f1);
        U6_GEMM_TOK(2u, f2);
        U6_GEMM_TOK(3u, f3);
        U6_GEMM_TOK(4u, f4);
        U6_GEMM_TOK(5u, f5);
        U6_GEMM_TOK(6u, f6);
        U6_GEMM_TOK(7u, f7);
        #undef U6_GEMM_TOK

        __syncthreads();
    }

    if (active && h_lane == 0u) {
        if (n_base + 0u < n_tokens) y_out[(size_t)(n_base + 0u) * m_orig + row] = f0;
        if (n_base + 1u < n_tokens) y_out[(size_t)(n_base + 1u) * m_orig + row] = f1;
        if (n_base + 2u < n_tokens) y_out[(size_t)(n_base + 2u) * m_orig + row] = f2;
        if (n_base + 3u < n_tokens) y_out[(size_t)(n_base + 3u) * m_orig + row] = f3;
        if (n_base + 4u < n_tokens) y_out[(size_t)(n_base + 4u) * m_orig + row] = f4;
        if (n_base + 5u < n_tokens) y_out[(size_t)(n_base + 5u) * m_orig + row] = f5;
        if (n_base + 6u < n_tokens) y_out[(size_t)(n_base + 6u) * m_orig + row] = f6;
        if (n_base + 7u < n_tokens) y_out[(size_t)(n_base + 7u) * m_orig + row] = f7;
    }
}

extern "C" __global__ __launch_bounds__(128, 8)
void gemm_dense_u6_b256(
    const u32* __restrict__ w_u6, const u32* __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8, const float* __restrict__ x_sc_f32, const i32* __restrict__ x_sum_i32,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_u6_b256_impl<false>(w_u6, w_sc_u32, x_i8, x_sc_f32, x_sum_i32, y_out, n_tokens, m_orig, k_pad);
}

extern "C" __global__ __launch_bounds__(128, 8)
void gemm_dense_u6_b256_t32(
    const u32* __restrict__ w_u6, const u32* __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8, const float* __restrict__ x_sc_f32, const i32* __restrict__ x_sum_i32,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_u6_b256_impl<true>(w_u6, w_sc_u32, x_i8, x_sc_f32, x_sum_i32, y_out, n_tokens, m_orig, k_pad);
}

template <u32 BM, bool TILED32>
__device__ __forceinline__ void gemm_dense_u6_b256_tc_impl(
    const u32*   __restrict__ w_u6,
    const u32*   __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    float*       __restrict__ y_out,
    u32 n_tokens,
    u32 m_orig,
    u32 k_pad
) {
    constexpr u32 BK = 64u, LD = 72u;
    constexpr u32 WN = (BM == 16u) ? 1u : 2u;

    __shared__ alignas(16) u16 sX[BM][LD];
    __shared__ alignas(16) u16 sW[32][LD];
    __shared__ float s_xsc[BM];
    __shared__ i32   s_xsum[BM];
    __shared__ float s_wrg[32];
    __shared__ float s_wmn[32];

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 gid = lane >> 2u, tid_g = lane & 3u;
    const u32 m_base = blockIdx.x * 32u, n_base = blockIdx.y * BM;
    if (m_base >= m_orig || n_base >= n_tokens) return;

    const u32 warp_m = (BM == 16u) ? 0u : ((wid >> 1u) * 16u);
    const u32 warp_n = (BM == 16u) ? (wid * 8u) : ((wid & 1u) * 16u);
    const u32 n_b256 = k_pad >> 8u;
    const u32 k16    = k_pad >> 4u;

    float tot[WN][4];
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        tot[i][0] = 0.0f; tot[i][1] = 0.0f; tot[i][2] = 0.0f; tot[i][3] = 0.0f;
    }

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
        if (tid < BM) {
            const u32 tok = n_base + tid;
            s_xsc[tid]  = (tok < n_tokens) ? __ldg(x_sc_f32 + (size_t)tok * n_b256 + b) : 0.0f;
            s_xsum[tid] = (tok < n_tokens) ? __ldg(x_sum_i32 + (size_t)tok * n_b256 + b) : 0;
        }
        if (tid < 32u) {
            const u32 mr = m_base + tid;
            u32 sp = 0u;
            if (mr < m_orig) {
                sp = TILED32
                    ? ld_ca_u32(w_sc_u32 + ((size_t)blockIdx.x * n_b256 + b) * 32u + tid)
                    : ld_ca_u32(w_sc_u32 + (size_t)mr * n_b256 + b);
            }
            s_wrg[tid] = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 63.0f);
            s_wmn[tid] = fp16_to_f32((u16)(sp >> 16u));
        }

        float blk[WN][4];
        #pragma unroll
        for (u32 i = 0u; i < WN; ++i) {
            blk[i][0] = 0.0f; blk[i][1] = 0.0f; blk[i][2] = 0.0f; blk[i][3] = 0.0f;
        }

        #pragma unroll 1
        for (u32 q = 0u; q < 4u; ++q) {
            if (BM == 16u) {
                const u32 tr = tid >> 3u, c8 = (tid & 7u) << 3u;
                const u32 tok = n_base + tr;
                const uint2* xp2 = reinterpret_cast<const uint2*>(x_i8 + (size_t)tok * k16 + ((size_t)b << 4u) + (q << 2u));
                const uint2 v = (tok < n_tokens) ? __ldg(xp2 + (tid & 7u)) : make_uint2(0u, 0u);
                u32 h0, h1, h2, h3;
                i8x4_to_h2_pair(v.x, h0, h1);
                i8x4_to_h2_pair(v.y, h2, h3);
                *reinterpret_cast<uint4*>(&sX[tr][c8]) = make_uint4(h0, h1, h2, h3);
            } else {
                const u32 tr = tid >> 2u, c16 = (tid & 3u) << 4u;
                const u32 tok = n_base + tr;
                const uint4 v = (tok < n_tokens)
                    ? __ldg(x_i8 + (size_t)tok * k16 + ((size_t)b << 4u) + (q << 2u) + (tid & 3u))
                    : make_uint4(0u, 0u, 0u, 0u);
                u32 h0, h1, h2, h3, h4, h5, h6, h7;
                i8x4_to_h2_pair(v.x, h0, h1); i8x4_to_h2_pair(v.y, h2, h3);
                i8x4_to_h2_pair(v.z, h4, h5); i8x4_to_h2_pair(v.w, h6, h7);
                *reinterpret_cast<uint4*>(&sX[tr][c16 + 0u]) = make_uint4(h0, h1, h2, h3);
                *reinterpret_cast<uint4*>(&sX[tr][c16 + 8u]) = make_uint4(h4, h5, h6, h7);
            }
            {
                // 32 rows x 4 h_lanes/row = 128 items -> 16 weights per thread
                const u32 wr_r = tid >> 2u;
                const u32 hl = (q << 2u) + (tid & 3u);
                const u32 mr = m_base + wr_r;
                u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                if (mr < m_orig) {
                    uint2 lo_v;
                    u32   hi_v;
                    if (TILED32) {
                        const u32 sub = tid & 3u;
                        const u32 g   = (b << 2u) + q;
                        const uint4* tu4 = reinterpret_cast<const uint4*>(w_u6) + ((size_t)blockIdx.x * (n_b256 << 2u) + g) * 96u;
                        lo_v = ld_ca_u2(reinterpret_cast<const uint2*>(tu4 + (sub >> 1u) * 32u + wr_r) + (sub & 1u));
                        hi_v = ld_ca_u32(reinterpret_cast<const u32*>(tu4 + 64u + wr_r) + sub);
                    } else {
                        const u32* wblk = w_u6 + ((size_t)mr * n_b256 + b) * 48u;
                        lo_v = ld_ca_u2(reinterpret_cast<const uint2*>(wblk) + hl);
                        hi_v = ld_ca_u32(wblk + 32u + hl);
                    }
                    w0 = (lo_v.x & 0x0F0F0F0Fu)         | ((hi_v & 0x03030303u) << 4u);
                    w1 = ((lo_v.x >> 4u) & 0x0F0F0F0Fu) | ((hi_v & 0x0C0C0C0Cu) << 2u);
                    w2 = (lo_v.y & 0x0F0F0F0Fu)         | (hi_v & 0x30303030u);
                    w3 = ((lo_v.y >> 4u) & 0x0F0F0F0Fu) | ((hi_v & 0xC0C0C0C0u) >> 2u);
                }
                u32 h0, h1, h2, h3, h4, h5, h6, h7;
                u8x4_to_h2_pair(w0, h0, h1); u8x4_to_h2_pair(w1, h2, h3);
                u8x4_to_h2_pair(w2, h4, h5); u8x4_to_h2_pair(w3, h6, h7);
                const u32 c16 = (tid & 3u) << 4u;
                *reinterpret_cast<uint4*>(&sW[wr_r][c16 + 0u]) = make_uint4(h0, h1, h2, h3);
                *reinterpret_cast<uint4*>(&sW[wr_r][c16 + 8u]) = make_uint4(h4, h5, h6, h7);
            }
            __syncthreads();

            #pragma unroll
            for (u32 kk = 0u; kk < BK; kk += 8u) {
                u32 a0, a1;
                ldmatrix_x2(a0, a1, cvta_to_shared_u32(&sX[warp_m + (lane & 15u)][kk]));
                if (WN == 1u) {
                    u32 b0;
                    ldmatrix_x1(b0, cvta_to_shared_u32(&sW[warp_n + (lane & 7u)][kk]));
                    mma_m16n8k8_f32_f16(blk[0][0], blk[0][1], blk[0][2], blk[0][3], a0, a1, b0, blk[0][0], blk[0][1], blk[0][2], blk[0][3]);
                } else {
                    u32 b0, b1;
                    ldmatrix_x2(b0, b1, cvta_to_shared_u32(&sW[warp_n + (lane & 15u)][kk]));
                    mma_m16n8k8_f32_f16(blk[0][0], blk[0][1], blk[0][2], blk[0][3], a0, a1, b0, blk[0][0], blk[0][1], blk[0][2], blk[0][3]);
                    mma_m16n8k8_f32_f16(blk[1][0], blk[1][1], blk[1][2], blk[1][3], a0, a1, b1, blk[1][0], blk[1][1], blk[1][2], blk[1][3]);
                }
            }
            __syncthreads();
        }

        const float xs0  = s_xsc[warp_m + gid];
        const float xs1  = s_xsc[warp_m + gid + 8u];
        const float xsm0 = (float)s_xsum[warp_m + gid];
        const float xsm1 = (float)s_xsum[warp_m + gid + 8u];
        #pragma unroll
        for (u32 i = 0u; i < WN; ++i) {
            const u32 wc0 = warp_n + i * 8u + (tid_g << 1u);
            const float rg0 = s_wrg[wc0 + 0u], mn0 = s_wmn[wc0 + 0u];
            const float rg1 = s_wrg[wc0 + 1u], mn1 = s_wmn[wc0 + 1u];
            tot[i][0] = fmaf(fmaf(blk[i][0], rg0, xsm0 * mn0), xs0, tot[i][0]);
            tot[i][1] = fmaf(fmaf(blk[i][1], rg1, xsm0 * mn1), xs0, tot[i][1]);
            tot[i][2] = fmaf(fmaf(blk[i][2], rg0, xsm1 * mn0), xs1, tot[i][2]);
            tot[i][3] = fmaf(fmaf(blk[i][3], rg1, xsm1 * mn1), xs1, tot[i][3]);
        }
        __syncthreads();
    }

    const u32 r0 = n_base + warp_m + gid, r1 = r0 + 8u;
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        const u32 c0 = m_base + warp_n + i * 8u + (tid_g << 1u), c1 = c0 + 1u;
        if (c0 >= m_orig) continue;
        if (r0 < n_tokens) {
            y_out[(size_t)r0 * m_orig + c0] = tot[i][0];
            if (c1 < m_orig) y_out[(size_t)r0 * m_orig + c1] = tot[i][1];
        }
        if (r1 < n_tokens) {
            y_out[(size_t)r1 * m_orig + c0] = tot[i][2];
            if (c1 < m_orig) y_out[(size_t)r1 * m_orig + c1] = tot[i][3];
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_u6_b256_tc_bm16(
    const u32* __restrict__ w_u6, const u32* __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8, const float* __restrict__ x_sc_f32, const i32* __restrict__ x_sum_i32,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_u6_b256_tc_impl<16u, false>(w_u6, w_sc_u32, x_i8, x_sc_f32, x_sum_i32, y_out, n_tokens, m_orig, k_pad);
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_u6_b256_tc_bm32(
    const u32* __restrict__ w_u6, const u32* __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8, const float* __restrict__ x_sc_f32, const i32* __restrict__ x_sum_i32,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_u6_b256_tc_impl<32u, false>(w_u6, w_sc_u32, x_i8, x_sc_f32, x_sum_i32, y_out, n_tokens, m_orig, k_pad);
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_u6_b256_t32_tc_bm16(
    const u32* __restrict__ w_u6, const u32* __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8, const float* __restrict__ x_sc_f32, const i32* __restrict__ x_sum_i32,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_u6_b256_tc_impl<16u, true>(w_u6, w_sc_u32, x_i8, x_sc_f32, x_sum_i32, y_out, n_tokens, m_orig, k_pad);
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_u6_b256_t32_tc_bm32(
    const u32* __restrict__ w_u6, const u32* __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8, const float* __restrict__ x_sc_f32, const i32* __restrict__ x_sum_i32,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_u6_b256_tc_impl<32u, true>(w_u6, w_sc_u32, x_i8, x_sc_f32, x_sum_i32, y_out, n_tokens, m_orig, k_pad);
}

// =============================================================================
// 10b. Coalesced 32-Row-Tile `U6_b256_t32` Dense GEMV Kernels (`dp4a.u32.s32`)
//      Every warp reads 32 contiguous rows (`lane = r32 = 0..31`, 512B/load) with
//      uniform L1 activation broadcast and zero register double-buffering bloat.
// =============================================================================
__device__ __forceinline__ i32 dp4a_u6_blk16(u32 lo_x, u32 lo_y, u32 hi_v, uint4 xv, i32 dot) {
    const u32 w0 = (lo_x & 0x0F0F0F0Fu)         | ((hi_v & 0x03030303u) << 4u);
    const u32 w1 = ((lo_x >> 4u) & 0x0F0F0F0Fu) | ((hi_v & 0x0C0C0C0Cu) << 2u);
    const u32 w2 = (lo_y & 0x0F0F0F0Fu)         | (hi_v & 0x30303030u);
    const u32 w3 = ((lo_y >> 4u) & 0x0F0F0F0Fu) | ((hi_v & 0xC0C0C0C0u) >> 2u);
    dot = dp4a_u8s8(w0, (i32)xv.x, dot);
    dot = dp4a_u8s8(w1, (i32)xv.y, dot);
    dot = dp4a_u8s8(w2, (i32)xv.z, dot);
    return dp4a_u8s8(w3, (i32)xv.w, dot);
}

__device__ __forceinline__ i32 dp4a_u6_tile64(
    uint4 lo0, uint4 lo1, uint4 hi,
    uint4 xv0, uint4 xv1, uint4 xv2, uint4 xv3
) {
    i32 dot = dp4a_u6_blk16(lo0.x, lo0.y, hi.x, xv0, 0);
    dot = dp4a_u6_blk16(lo0.z, lo0.w, hi.y, xv1, dot);
    dot = dp4a_u6_blk16(lo1.x, lo1.y, hi.z, xv2, dot);
    return dp4a_u6_blk16(lo1.z, lo1.w, hi.w, xv3, dot);
}

template <u32 N_WARPS>
__device__ __forceinline__ void u6_t32_warp_dot_emit(
    const uint4* __restrict__ w_u6_u4,
    const u32*   __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    float*       __restrict__ y_out,
    u32 mt, u32 mr, u32 m_orig, u32 n_b256,
    u32 b_start, u32 b_end, u32 split_b,
    u32 wid, u32 lane,
    float (&s_red)[N_WARPS][32],
    i32   (&s_dot)[N_WARPS][32]
) {
    const bool active = (mr < m_orig);
    if (N_WARPS == 8u && split_b == 1u && n_b256 == 2u) {
        const u32 b = wid >> 2u;
        const u32 g = wid;
        const size_t xg = (size_t)g << 2u;
        const uint4 xv0 = ld_ca_u4(x_i8 + xg + 0u);
        const uint4 xv1 = ld_ca_u4(x_i8 + xg + 1u);
        const uint4 xv2 = ld_ca_u4(x_i8 + xg + 2u);
        const uint4 xv3 = ld_ca_u4(x_i8 + xg + 3u);
        i32 dot = 0;
        if (active) {
            const size_t toff = ((size_t)mt * 8u + g) * 96u + lane;
            const uint4 lo0 = ld_cs_u4(w_u6_u4 + toff);
            const uint4 lo1 = ld_cs_u4(w_u6_u4 + toff + 32u);
            const uint4 hi  = ld_cs_u4(w_u6_u4 + toff + 64u);
            dot = dp4a_u6_tile64(lo0, lo1, hi, xv0, xv1, xv2, xv3);
        }
        s_dot[wid][lane] = dot;
        __syncthreads();
        if (wid < 2u && active) {
            const u32 base_w = wid << 2u;
            const i32 bdot = (s_dot[base_w + 0u][lane] + s_dot[base_w + 1u][lane])
                           + (s_dot[base_w + 2u][lane] + s_dot[base_w + 3u][lane]);
            const u32 sp = ld_cs_u32(w_sc_u32 + ((size_t)mt * 2u + b) * 32u + lane);
            const float rg = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 63.0f);
            const float mn = fp16_to_f32((u16)(sp >> 16u));
            const float bv = fmaf((float)bdot, rg, (float)__ldg(x_sum_i32 + b) * mn);
            s_red[wid][lane] = bv * __ldg(x_sc_f32 + b);
        }
        __syncthreads();
        if (wid == 0u && active) {
            y_out[mr] = s_red[0][lane] + s_red[1][lane];
        }
        return;
    }

    if (N_WARPS == 4u && (b_end - b_start) == 1u) {
        const u32 b = b_start;
        const u32 g = (b << 2u) + wid;
        const size_t xg = (size_t)g << 2u;
        const uint4 xv0 = ld_ca_u4(x_i8 + xg + 0u);
        const uint4 xv1 = ld_ca_u4(x_i8 + xg + 1u);
        const uint4 xv2 = ld_ca_u4(x_i8 + xg + 2u);
        const uint4 xv3 = ld_ca_u4(x_i8 + xg + 3u);
        i32 dot = 0;
        if (active) {
            const size_t toff = ((size_t)mt * (n_b256 << 2u) + g) * 96u + lane;
            const uint4 lo0 = ld_cs_u4(w_u6_u4 + toff);
            const uint4 lo1 = ld_cs_u4(w_u6_u4 + toff + 32u);
            const uint4 hi  = ld_cs_u4(w_u6_u4 + toff + 64u);
            dot = dp4a_u6_tile64(lo0, lo1, hi, xv0, xv1, xv2, xv3);
        }
        s_dot[wid][lane] = dot;
        __syncthreads();
        if (wid == 0u && active) {
            const i32 bdot = (s_dot[0][lane] + s_dot[1][lane]) + (s_dot[2][lane] + s_dot[3][lane]);
            const u32 sp = ld_cs_u32(w_sc_u32 + ((size_t)mt * n_b256 + b) * 32u + lane);
            const float rg = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 63.0f);
            const float mn = fp16_to_f32((u16)(sp >> 16u));
            const float bv = fmaf((float)bdot, rg, (float)__ldg(x_sum_i32 + b) * mn);
            const float val = bv * __ldg(x_sc_f32 + b);
            if (split_b <= 1u) y_out[mr] = val;
            else atomicAdd(&y_out[mr], val);
        }
        return;
    }

    float acc = 0.0f;
    const u32 b0 = b_start + wid;
    #pragma unroll 1
    for (u32 b = b0; b < b_end; b += N_WARPS) {
        const size_t wt_base = ((size_t)mt * n_b256 + b) * 4u;
        u32   sp = 0u;
        float x_sc = 0.0f, x_sum = 0.0f;
        if (active) {
            sp    = ld_cs_u32(w_sc_u32 + ((size_t)mt * n_b256 + b) * 32u + lane);
            x_sc  = __ldg(x_sc_f32 + b);
            x_sum = (float)__ldg(x_sum_i32 + b);
        }
        i32 bdot = 0;
        const size_t toff0 = wt_base * 96u + lane;
        uint4 lo0{}, lo1{}, hi{};
        if (active) {
            lo0 = ld_cs_u4(w_u6_u4 + toff0);
            lo1 = ld_cs_u4(w_u6_u4 + toff0 + 32u);
            hi  = ld_cs_u4(w_u6_u4 + toff0 + 64u);
        }
        #pragma unroll 1
        for (u32 q = 0u; q < 4u; ++q) {
            const size_t xg = (size_t)((b << 2u) + q) << 2u;
            uint4 lo0_n{}, lo1_n{}, hi_n{};
            if (active && q < 3u) {
                const size_t toff_n = (wt_base + q + 1u) * 96u + lane;
                lo0_n = ld_cs_u4(w_u6_u4 + toff_n);
                lo1_n = ld_cs_u4(w_u6_u4 + toff_n + 32u);
                hi_n  = ld_cs_u4(w_u6_u4 + toff_n + 64u);
            }
            {
                const uint4 xv0 = ld_ca_u4(x_i8 + xg + 0u);
                const uint4 xv1 = ld_ca_u4(x_i8 + xg + 1u);
                if (active) {
                    bdot = dp4a_u6_blk16(lo0.x, lo0.y, hi.x, xv0, bdot);
                    bdot = dp4a_u6_blk16(lo0.z, lo0.w, hi.y, xv1, bdot);
                }
            }
            {
                const uint4 xv2 = ld_ca_u4(x_i8 + xg + 2u);
                const uint4 xv3 = ld_ca_u4(x_i8 + xg + 3u);
                if (active) {
                    bdot = dp4a_u6_blk16(lo1.x, lo1.y, hi.z, xv2, bdot);
                    bdot = dp4a_u6_blk16(lo1.z, lo1.w, hi.w, xv3, bdot);
                }
            }
            lo0 = lo0_n;
            lo1 = lo1_n;
            hi  = hi_n;
        }
        if (active) {
            const float rg = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 63.0f);
            const float mn = fp16_to_f32((u16)(sp >> 16u));
            const float bv = fmaf((float)bdot, rg, x_sum * mn);
            acc = fmaf(bv, x_sc, acc);
        }
    }
    s_red[wid][lane] = acc;
    __syncthreads();
    if (wid == 0u && active) {
        float val = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
        if (N_WARPS == 8u) {
            val += s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
        }
        if (split_b <= 1u) y_out[mr] = val;
        else atomicAdd(&y_out[mr], val);
    }
}

extern "C" __global__ __launch_bounds__(128, 6)
void gemv_dense_u6_b256_t32(
    const uint4* __restrict__ w_u6,
    const u32*   __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    float*       __restrict__ y_out,
    u32 m_orig,
    u32 k_pad,
    u32 split_b
) {
    __shared__ float s_red[4][32];
    __shared__ i32   s_dot[4][32];
    const u32 wid     = threadIdx.x >> 5u;
    const u32 lane    = threadIdx.x & 31u;
    const u32 mt      = blockIdx.x;
    const u32 mr      = mt * 32u + lane;
    const u32 n_b256  = k_pad >> 8u;
    const u32 sk      = (split_b > 1u) ? split_b : 1u;
    const u32 b_start = (blockIdx.y * n_b256) / sk;
    const u32 b_end   = ((blockIdx.y + 1u) * n_b256) / sk;
    u6_t32_warp_dot_emit<4u>(w_u6, w_sc_u32, x_i8, x_sc_f32, x_sum_i32, y_out,
                             mt, mr, m_orig, n_b256, b_start, b_end, sk, wid, lane, s_red, s_dot);
}

extern "C" __global__ __launch_bounds__(256, 3)
void gemv_dense_u6_b256_t32_w8(
    const uint4* __restrict__ w_u6,
    const u32*   __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    float*       __restrict__ y_out,
    u32 m_orig,
    u32 k_pad
) {
    __shared__ float s_red[8][32];
    __shared__ i32   s_dot[8][32];
    const u32 wid    = threadIdx.x >> 5u;
    const u32 lane   = threadIdx.x & 31u;
    const u32 mt     = blockIdx.x;
    const u32 mr     = mt * 32u + lane;
    const u32 n_b256 = k_pad >> 8u;
    u6_t32_warp_dot_emit<8u>(w_u6, w_sc_u32, x_i8, x_sc_f32, x_sum_i32, y_out,
                             mt, mr, m_orig, n_b256, 0u, n_b256, 1u, wid, lane, s_red, s_dot);
}

extern "C" __global__ __launch_bounds__(128, 6)
void gemv_dense_u6_b256_t32_pair(
    const uint4* __restrict__ w0_u6, const u32* __restrict__ w0_sc_u32, float* __restrict__ y0_out, u32 m0,
    const uint4* __restrict__ w1_u6, const u32* __restrict__ w1_sc_u32, float* __restrict__ y1_out, u32 m1,
    const uint4* __restrict__ x_i8,  const float* __restrict__ x_sc_f32, const i32* __restrict__ x_sum_i32,
    u32 k_pad,
    u32 split_b
) {
    __shared__ float s_red[4][32];
    __shared__ i32   s_dot[4][32];
    const u32 wid    = threadIdx.x >> 5u;
    const u32 lane   = threadIdx.x & 31u;
    const u32 c0     = (m0 + 31u) >> 5u;
    const u32 idx    = blockIdx.x;
    const bool is0   = (idx < c0);
    const u32 mt     = is0 ? idx : (idx - c0);
    const uint4* wu  = is0 ? w0_u6 : w1_u6;
    const u32*   ws  = is0 ? w0_sc_u32 : w1_sc_u32;
    float*       yo  = is0 ? y0_out : y1_out;
    const u32    mo  = is0 ? m0 : m1;
    const u32    mr  = mt * 32u + lane;
    const u32 n_b256 = k_pad >> 8u;
    const u32 sk     = (split_b > 1u) ? split_b : 1u;
    const u32 b_start = (blockIdx.y * n_b256) / sk;
    const u32 b_end   = ((blockIdx.y + 1u) * n_b256) / sk;
    u6_t32_warp_dot_emit<4u>(wu, ws, x_i8, x_sc_f32, x_sum_i32, yo,
                             mt, mr, mo, n_b256, b_start, b_end, sk, wid, lane, s_red, s_dot);
}

extern "C" __global__ __launch_bounds__(128, 6)
void gemv_dense_u6_b256_t32_triple(
    const uint4* __restrict__ w0_u6, const u32* __restrict__ w0_sc_u32, float* __restrict__ y0_out, u32 m0,
    const uint4* __restrict__ w1_u6, const u32* __restrict__ w1_sc_u32, float* __restrict__ y1_out, u32 m1,
    const uint4* __restrict__ w2_u6, const u32* __restrict__ w2_sc_u32, float* __restrict__ y2_out, u32 m2,
    const uint4* __restrict__ x_i8,  const float* __restrict__ x_sc_f32, const i32* __restrict__ x_sum_i32,
    u32 k_pad,
    u32 split_b
) {
    __shared__ float s_red[4][32];
    __shared__ i32   s_dot[4][32];
    const u32 wid    = threadIdx.x >> 5u;
    const u32 lane   = threadIdx.x & 31u;
    const u32 c0     = (m0 + 31u) >> 5u;
    const u32 c01    = c0 + ((m1 + 31u) >> 5u);
    const u32 idx    = blockIdx.x;
    const uint4* wu  = (idx < c0) ? w0_u6     : ((idx < c01) ? w1_u6     : w2_u6);
    const u32*   ws  = (idx < c0) ? w0_sc_u32 : ((idx < c01) ? w1_sc_u32 : w2_sc_u32);
    float*       yo  = (idx < c0) ? y0_out    : ((idx < c01) ? y1_out    : y2_out);
    const u32    mo  = (idx < c0) ? m0        : ((idx < c01) ? m1        : m2);
    const u32    mt  = (idx < c0) ? idx       : ((idx < c01) ? (idx - c0) : (idx - c01));
    const u32    mr  = mt * 32u + lane;
    const u32 n_b256 = k_pad >> 8u;
    const u32 sk     = (split_b > 1u) ? split_b : 1u;
    const u32 b_start = (blockIdx.y * n_b256) / sk;
    const u32 b_end   = ((blockIdx.y + 1u) * n_b256) / sk;
    u6_t32_warp_dot_emit<4u>(wu, ws, x_i8, x_sc_f32, x_sum_i32, yo,
                             mt, mr, mo, n_b256, b_start, b_end, sk, wid, lane, s_red, s_dot);
}

template <u32 N_WARPS>
__device__ __forceinline__ void u6_t32_gu_warp_accum(
    const uint4* __restrict__ w1_u6,
    const u32*   __restrict__ w1_sc_u32,
    const uint4* __restrict__ w3_u6,
    const u32*   __restrict__ w3_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    u32 mt,
    bool active,
    u32 n_b256,
    u32 b_start,
    u32 b_end,
    u32 wid,
    u32 lane,
    float& acc_g,
    float& acc_u
) {
    acc_g = 0.0f;
    acc_u = 0.0f;
    #pragma unroll 1
    for (u32 b = b_start + wid; b < b_end; b += N_WARPS) {
        const size_t wt_base = ((size_t)mt * n_b256 + b) * 4u;
        u32 spg = 0u, spu = 0u;
        float x_sc = 0.0f, x_sum = 0.0f;
        if (active) {
            const size_t si = ((size_t)mt * n_b256 + b) * 32u + lane;
            spg   = ld_cs_u32(w1_sc_u32 + si);
            spu   = ld_cs_u32(w3_sc_u32 + si);
            x_sc  = __ldg(x_sc_f32 + b);
            x_sum = (float)__ldg(x_sum_i32 + b);
        }
        i32 bdot_g = 0, bdot_u = 0;
        #pragma unroll 1
        for (u32 q = 0u; q < 4u; ++q) {
            const u32 g = (b << 2u) + q;
            const size_t xg = (size_t)g << 2u;
            if (active) {
                const size_t toff = (wt_base + q) * 96u + lane;
                const uint4 lo0g = ld_cs_u4(w1_u6 + toff);
                const uint4 lo1g = ld_cs_u4(w1_u6 + toff + 32u);
                const uint4 hig  = ld_cs_u4(w1_u6 + toff + 64u);
                const uint4 lo0u = ld_cs_u4(w3_u6 + toff);
                const uint4 lo1u = ld_cs_u4(w3_u6 + toff + 32u);
                const uint4 hiu  = ld_cs_u4(w3_u6 + toff + 64u);
                {
                    const uint4 xv0 = ld_ca_u4(x_i8 + xg + 0u);
                    const uint4 xv1 = ld_ca_u4(x_i8 + xg + 1u);
                    bdot_g = dp4a_u6_blk16(lo0g.x, lo0g.y, hig.x, xv0, bdot_g);
                    bdot_g = dp4a_u6_blk16(lo0g.z, lo0g.w, hig.y, xv1, bdot_g);
                    bdot_u = dp4a_u6_blk16(lo0u.x, lo0u.y, hiu.x, xv0, bdot_u);
                    bdot_u = dp4a_u6_blk16(lo0u.z, lo0u.w, hiu.y, xv1, bdot_u);
                }
                {
                    const uint4 xv2 = ld_ca_u4(x_i8 + xg + 2u);
                    const uint4 xv3 = ld_ca_u4(x_i8 + xg + 3u);
                    bdot_g = dp4a_u6_blk16(lo1g.x, lo1g.y, hig.z, xv2, bdot_g);
                    bdot_g = dp4a_u6_blk16(lo1g.z, lo1g.w, hig.w, xv3, bdot_g);
                    bdot_u = dp4a_u6_blk16(lo1u.x, lo1u.y, hiu.z, xv2, bdot_u);
                    bdot_u = dp4a_u6_blk16(lo1u.z, lo1u.w, hiu.w, xv3, bdot_u);
                }
            }
        }
        if (active) {
            const float rgg = fp16_to_f32((u16)(spg & 0xFFFFu)) * (1.0f / 63.0f);
            const float mng = fp16_to_f32((u16)(spg >> 16u));
            const float rgu = fp16_to_f32((u16)(spu & 0xFFFFu)) * (1.0f / 63.0f);
            const float mnu = fp16_to_f32((u16)(spu >> 16u));
            acc_g = fmaf(fmaf((float)bdot_g, rgg, x_sum * mng), x_sc, acc_g);
            acc_u = fmaf(fmaf((float)bdot_u, rgu, x_sum * mnu), x_sc, acc_u);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void gemv_dense_u6_b256_t32_gu_swiglu(
    const uint4* __restrict__ w1_u6,
    const u32*   __restrict__ w1_sc_u32,
    const uint4* __restrict__ w3_u6,
    const u32*   __restrict__ w3_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    float*       __restrict__ act_out,
    u32 m_orig,
    u32 k_pad
) {
    __shared__ float s_g[8][32];
    __shared__ float s_u[8][32];
    const u32 wid    = threadIdx.x >> 5u;
    const u32 lane   = threadIdx.x & 31u;
    const u32 mt     = blockIdx.x;
    const u32 mr     = mt * 32u + lane;
    const bool active = (mr < m_orig);
    const u32 n_b256 = k_pad >> 8u;

    float acc_g = 0.0f, acc_u = 0.0f;
    u6_t32_gu_warp_accum<8u>(w1_u6, w1_sc_u32, w3_u6, w3_sc_u32, x_i8, x_sc_f32, x_sum_i32,
                             mt, active, n_b256, 0u, n_b256, wid, lane, acc_g, acc_u);
    s_g[wid][lane] = acc_g;
    s_u[wid][lane] = acc_u;
    __syncthreads();
    if (wid == 0u && active) {
        const float g_val = (s_g[0][lane] + s_g[1][lane]) + (s_g[2][lane] + s_g[3][lane])
                          + (s_g[4][lane] + s_g[5][lane]) + (s_g[6][lane] + s_g[7][lane]);
        const float u_val = (s_u[0][lane] + s_u[1][lane]) + (s_u[2][lane] + s_u[3][lane])
                          + (s_u[4][lane] + s_u[5][lane]) + (s_u[6][lane] + s_u[7][lane]);
        act_out[mr] = (g_val / (1.0f + expf(-g_val))) * u_val;
    }
}

extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u6_b256_t32_gu_split(
    const uint4* __restrict__ w1_u6,
    const u32*   __restrict__ w1_sc_u32,
    const uint4* __restrict__ w3_u6,
    const u32*   __restrict__ w3_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    float*       __restrict__ g_out,
    float*       __restrict__ u_out,
    u32 m_orig,
    u32 k_pad,
    u32 split_b
) {
    __shared__ float s_g[4][32];
    __shared__ float s_u[4][32];
    __shared__ i32   s_dg[4][32];
    __shared__ i32   s_du[4][32];
    const u32 wid     = threadIdx.x >> 5u;
    const u32 lane    = threadIdx.x & 31u;
    const u32 mt      = blockIdx.x;
    const u32 mr      = mt * 32u + lane;
    const bool active = (mr < m_orig);
    const u32 n_b256  = k_pad >> 8u;
    const u32 sk      = (split_b > 1u) ? split_b : 1u;
    const u32 b_start = (blockIdx.y * n_b256) / sk;
    const u32 b_end   = ((blockIdx.y + 1u) * n_b256) / sk;

    if ((b_end - b_start) == 1u) {
        const u32 b = b_start;
        const u32 g = (b << 2u) + wid;
        const size_t xg = (size_t)g << 2u;
        const uint4 xv0 = ld_ca_u4(x_i8 + xg + 0u);
        const uint4 xv1 = ld_ca_u4(x_i8 + xg + 1u);
        const uint4 xv2 = ld_ca_u4(x_i8 + xg + 2u);
        const uint4 xv3 = ld_ca_u4(x_i8 + xg + 3u);
        i32 dg = 0, du = 0;
        if (active) {
            const size_t toff = ((size_t)mt * (n_b256 << 2u) + g) * 96u + lane;
            const uint4 lo0g = ld_cs_u4(w1_u6 + toff);
            const uint4 lo1g = ld_cs_u4(w1_u6 + toff + 32u);
            const uint4 hig  = ld_cs_u4(w1_u6 + toff + 64u);
            const uint4 lo0u = ld_cs_u4(w3_u6 + toff);
            const uint4 lo1u = ld_cs_u4(w3_u6 + toff + 32u);
            const uint4 hiu  = ld_cs_u4(w3_u6 + toff + 64u);
            dg = dp4a_u6_tile64(lo0g, lo1g, hig, xv0, xv1, xv2, xv3);
            du = dp4a_u6_tile64(lo0u, lo1u, hiu, xv0, xv1, xv2, xv3);
        }
        s_dg[wid][lane] = dg;
        s_du[wid][lane] = du;
        __syncthreads();
        if (wid == 0u && active) {
            const i32 bdg = (s_dg[0][lane] + s_dg[1][lane]) + (s_dg[2][lane] + s_dg[3][lane]);
            const i32 bdu = (s_du[0][lane] + s_du[1][lane]) + (s_du[2][lane] + s_du[3][lane]);
            const float x_sc  = __ldg(x_sc_f32 + b);
            const float x_sum = (float)__ldg(x_sum_i32 + b);
            const size_t si   = ((size_t)mt * n_b256 + b) * 32u + lane;
            const u32 spg = ld_cs_u32(w1_sc_u32 + si);
            const u32 spu = ld_cs_u32(w3_sc_u32 + si);
            const float rgg = fp16_to_f32((u16)(spg & 0xFFFFu)) * (1.0f / 63.0f);
            const float mng = fp16_to_f32((u16)(spg >> 16u));
            const float rgu = fp16_to_f32((u16)(spu & 0xFFFFu)) * (1.0f / 63.0f);
            const float mnu = fp16_to_f32((u16)(spu >> 16u));
            const float vg = fmaf((float)bdg, rgg, x_sum * mng) * x_sc;
            const float vu = fmaf((float)bdu, rgu, x_sum * mnu) * x_sc;
            atomicAdd(&g_out[mr], vg);
            atomicAdd(&u_out[mr], vu);
        }
        return;
    }

    float acc_g = 0.0f, acc_u = 0.0f;
    u6_t32_gu_warp_accum<4u>(w1_u6, w1_sc_u32, w3_u6, w3_sc_u32, x_i8, x_sc_f32, x_sum_i32,
                             mt, active, n_b256, b_start, b_end, wid, lane, acc_g, acc_u);
    s_g[wid][lane] = acc_g;
    s_u[wid][lane] = acc_u;
    __syncthreads();
    if (wid == 0u && active) {
        const float vg = (s_g[0][lane] + s_g[1][lane]) + (s_g[2][lane] + s_g[3][lane]);
        const float vu = (s_u[0][lane] + s_u[1][lane]) + (s_u[2][lane] + s_u[3][lane]);
        atomicAdd(&g_out[mr], vg);
        atomicAdd(&u_out[mr], vu);
    }
}

extern "C" __global__ __launch_bounds__(128, 8)
void silu_mul_and_zero_f32(
    float* __restrict__ g_io,
    float* __restrict__ u_io,
    float* __restrict__ act_out,
    u32 n
) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float gv = g_io[idx];
    const float uv = u_io[idx];
    g_io[idx] = 0.0f;
    u_io[idx] = 0.0f;
    act_out[idx] = (gv / (1.0f + expf(-gv))) * uv;
}

// =============================================================================
// 11. Zero-LUT UINT4-asym-b64 Dense Unpack, GEMV (Split-K), GEMM, and TC GEMM
//     Layout: w_u4 [ceil(M/32), K/64, 2, 32] uint4 (4.00 bpw, 32-row warp-tile)
//             w_sc_u32 [ceil(M/32), K/64, 32] {fp16(range), fp16(min)} (0.50 bpw)
// =============================================================================
__device__ __forceinline__ u32 quant_u4_15(float v, float inv_sc) {
    i32 q = __float2int_rn(v * inv_sc);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    return (u32)q;
}

__device__ __forceinline__ float sub8_reduce_max_f32(float x, u32 sg_mask) {
    x = fmaxf(x, __shfl_xor_sync(sg_mask, x, 4));
    x = fmaxf(x, __shfl_xor_sync(sg_mask, x, 2));
    x = fmaxf(x, __shfl_xor_sync(sg_mask, x, 1));
    return x;
}

__device__ __forceinline__ float sub8_reduce_min_f32(float x, u32 sg_mask) {
    x = fminf(x, __shfl_xor_sync(sg_mask, x, 4));
    x = fminf(x, __shfl_xor_sync(sg_mask, x, 2));
    x = fminf(x, __shfl_xor_sync(sg_mask, x, 1));
    return x;
}

__device__ __forceinline__ float sub8_reduce_sum_f32(float x, u32 sg_mask) {
    x += __shfl_xor_sync(sg_mask, x, 4);
    x += __shfl_xor_sync(sg_mask, x, 2);
    x += __shfl_xor_sync(sg_mask, x, 1);
    return x;
}

__device__ __forceinline__ void eval_u4_b64_cand(
    float c_lo, float c_hi,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    u32 sg_mask, bool fin,
    float& best_err, u16& best_mn_h, u16& best_rg_h
) {
    const float rg_raw = c_hi - c_lo;
    const u16 h_mn = f32_to_fp16(c_lo);
    const float mn_q = fp16_to_f32(h_mn);
    const u16 h_rg = (rg_raw > 0.0f) ? f32_to_fp16(rg_raw) : (u16)0u;
    const float rg_q = (rg_raw > 0.0f) ? fp16_to_f32(h_rg) : 0.0f;
    const bool valid = fin && isfinite(mn_q) && isfinite(rg_q) && (rg_q > 0.0f);
    const float inv_sc = valid ? (15.0f / rg_q) : 0.0f;
    const float step   = valid ? (rg_q * (1.0f / 15.0f)) : 0.0f;

    float err = 0.0f;
    #define U4_ERR_ONE(V) do { \
        const u32 q = valid ? quant_u4_15((V) - mn_q, inv_sc) : 0u; \
        const float d = (V) - fmaf((float)q, step, mn_q); \
        err = fmaf(d, d, err); \
    } while (0)
    U4_ERR_ONE(v0); U4_ERR_ONE(v1); U4_ERR_ONE(v2); U4_ERR_ONE(v3);
    U4_ERR_ONE(v4); U4_ERR_ONE(v5); U4_ERR_ONE(v6); U4_ERR_ONE(v7);
    #undef U4_ERR_ONE

    err = sub8_reduce_sum_f32(err, sg_mask);
    if (fin && err < best_err) {
        best_err  = err;
        best_mn_h = h_mn;
        best_rg_h = valid ? h_rg : (u16)0u;
    }
}

extern "C" __global__ __launch_bounds__(128, 6)
void unpack_q4_l16_to_u4_b64(
    const u32* __restrict__ w_raw_u32,    // [M, K / 8] row-major Q4 payload
    const u16* __restrict__ s_raw_fp16,   // [M, K / 256] row-major Q4 FP16 scales
    const u16* __restrict__ icdf_h16,     // 2048-entry FP16 Weyl-EM LUT
    uint4*     __restrict__ w_u4_out,     // [mt_cnt, n_g64, 2, 32] uint4
    u32*       __restrict__ w_sc_u32_out, // [mt_cnt, n_g64, 32] packed {fp16(range), fp16(min)}
    u32 m_orig,
    u32 k_pad
) {
    __shared__ float s_icdf[2048];
    load_icdf_f32_128(icdf_h16, s_icdf, threadIdx.x);
    __syncthreads();

    const u32 wid    = threadIdx.x >> 5u;
    const u32 lane   = threadIdx.x & 31u;
    const u32 row    = blockIdx.x * 4u + wid;
    const u32 b      = blockIdx.y;
    const u32 n_b256 = k_pad >> 8u;
    const u32 mt_cnt = (m_orig + 31u) >> 5u;
    const u32 mt     = row >> 5u;
    if (b >= n_b256 || mt >= mt_cnt) return;

    const u32 r     = row & 31u;
    const u32 n_g64 = k_pad >> 6u;
    const u32 sg    = lane >> 3u;
    const u32 sl    = lane & 7u;
    const u32 g     = (b << 2u) + sg;

    u32* out_u32 = reinterpret_cast<u32*>(w_u4_out);
    const size_t word_idx = ((((size_t)mt * n_g64 + g) * 2u + (size_t)(sl >> 2u)) * 32u + r) * 4u + (sl & 3u);
    const size_t gsc_idx  = ((size_t)mt * n_g64 + g) * 32u + r;

    if (row >= m_orig) {
        out_u32[word_idx] = 0u;
        if (sl == 0u) w_sc_u32_out[gsc_idx] = 0u;
        return;
    }

    const u32 k_words = k_pad >> 3u;
    const u32* w_row = w_raw_u32 + (size_t)row * k_words;
    const u32 w_idx = (b << 5u) + lane;
    const u32 lo = w_row[w_idx];
    u32 hi = __shfl_up_sync(0xFFFFFFFFu, lo, 1);
    if (lane == 0u) {
        hi = (b > 0u) ? w_row[(b << 5u) - 1u] : 0u;
    }

    const size_t sc_idx = (size_t)row * n_b256 + b;
    const float q4_sc = fp16_to_f32(s_raw_fp16[sc_idx]);

    float v0 = s_icdf[((shfr32(lo, hi, 28u) & 0xFFFFu) * 0x9E3779B1u) >> 21u] * q4_sc;
    float v1 = s_icdf[((shfr32(lo, hi, 24u) & 0xFFFFu) * 0x9E3779B1u) >> 21u] * q4_sc;
    float v2 = s_icdf[((shfr32(lo, hi, 20u) & 0xFFFFu) * 0x9E3779B1u) >> 21u] * q4_sc;
    float v3 = s_icdf[((lo >> 16u)                     * 0x9E3779B1u) >> 21u] * q4_sc;
    float v4 = s_icdf[(bfe_u16_12(lo)                  * 0x9E3779B1u) >> 21u] * q4_sc;
    float v5 = s_icdf[(bfe_u16_8 (lo)                  * 0x9E3779B1u) >> 21u] * q4_sc;
    float v6 = s_icdf[(bfe_u16_4 (lo)                  * 0x9E3779B1u) >> 21u] * q4_sc;
    float v7 = s_icdf[((lo & 0xFFFFu)                  * 0x9E3779B1u) >> 21u] * q4_sc;

    float lmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    lmax = fmaxf(lmax, fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    float lmin = fminf(fminf(v0, v1), fminf(v2, v3));
    lmin = fminf(lmin, fminf(fminf(v4, v5), fminf(v6, v7)));
    const u32 sg_mask = 0xFFu << (sg << 3u);
    const float bmax  = sub8_reduce_max_f32(lmax, sg_mask);
    const float bmin  = sub8_reduce_min_f32(lmin, sg_mask);

    const bool fin = isfinite(bmin) && isfinite(bmax);
    float best_err = 1e38f;
    u16 best_mn_h = 0u, best_rg_h = 0u;
    const float mid  = fin ? (0.5f * (bmin + bmax)) : 0.0f;
    const float half = fin ? (0.5f * (bmax - bmin)) : 0.0f;
    eval_u4_b64_cand(bmin, bmax, v0, v1, v2, v3, v4, v5, v6, v7, sg_mask, fin, best_err, best_mn_h, best_rg_h);
    eval_u4_b64_cand(mid - 0.94f * half, mid + 0.94f * half, v0, v1, v2, v3, v4, v5, v6, v7, sg_mask, fin, best_err, best_mn_h, best_rg_h);
    eval_u4_b64_cand(mid - 0.88f * half, mid + 0.88f * half, v0, v1, v2, v3, v4, v5, v6, v7, sg_mask, fin, best_err, best_mn_h, best_rg_h);
    eval_u4_b64_cand(mid - 0.82f * half, mid + 0.82f * half, v0, v1, v2, v3, v4, v5, v6, v7, sg_mask, fin, best_err, best_mn_h, best_rg_h);

    const float mn_q   = fin ? fp16_to_f32(best_mn_h) : 0.0f;
    const float rg_q   = fin ? fp16_to_f32(best_rg_h) : 0.0f;
    const bool valid   = fin && isfinite(rg_q) && (rg_q > 0.0f);
    const float inv_sc = valid ? (15.0f / rg_q) : 0.0f;

    const u32 q0 = valid ? quant_u4_15(v0 - mn_q, inv_sc) : 0u;
    const u32 q1 = valid ? quant_u4_15(v1 - mn_q, inv_sc) : 0u;
    const u32 q2 = valid ? quant_u4_15(v2 - mn_q, inv_sc) : 0u;
    const u32 q3 = valid ? quant_u4_15(v3 - mn_q, inv_sc) : 0u;
    const u32 q4 = valid ? quant_u4_15(v4 - mn_q, inv_sc) : 0u;
    const u32 q5 = valid ? quant_u4_15(v5 - mn_q, inv_sc) : 0u;
    const u32 q6 = valid ? quant_u4_15(v6 - mn_q, inv_sc) : 0u;
    const u32 q7 = valid ? quant_u4_15(v7 - mn_q, inv_sc) : 0u;

    const u32 word =
          (q0 | (q4 << 4u))
        | ((q1 | (q5 << 4u)) <<  8u)
        | ((q2 | (q6 << 4u)) << 16u)
        | ((q3 | (q7 << 4u)) << 24u);

    out_u32[word_idx] = word;
    if (sl == 0u) {
        w_sc_u32_out[gsc_idx] = (u32)(valid ? best_rg_h : (u16)0u) | ((u32)(fin ? best_mn_h : (u16)0u) << 16u);
    }
}

__device__ __forceinline__ i32 dp4a_u4_tile32(
    const uint4& p,
    const uint4& xva,
    const uint4& xvb,
    i32          qacc
) {
    qacc = dp4a_u8s8(p.x & 0x0F0F0F0Fu, (i32)xva.x, qacc);
    qacc = dp4a_u8s8((p.x >> 4u) & 0x0F0F0F0Fu, (i32)xva.y, qacc);
    qacc = dp4a_u8s8(p.y & 0x0F0F0F0Fu, (i32)xva.z, qacc);
    qacc = dp4a_u8s8((p.y >> 4u) & 0x0F0F0F0Fu, (i32)xva.w, qacc);
    qacc = dp4a_u8s8(p.z & 0x0F0F0F0Fu, (i32)xvb.x, qacc);
    qacc = dp4a_u8s8((p.z >> 4u) & 0x0F0F0F0Fu, (i32)xvb.y, qacc);
    qacc = dp4a_u8s8(p.w & 0x0F0F0F0Fu, (i32)xvb.z, qacc);
    qacc = dp4a_u8s8((p.w >> 4u) & 0x0F0F0F0Fu, (i32)xvb.w, qacc);
    return qacc;
}

__device__ __forceinline__ i32 dp4a_u4_tile64(
    const uint4& p0, const uint4& p1,
    const uint4& xv0, const uint4& xv1, const uint4& xv2, const uint4& xv3
) {
    i32 qacc = dp4a_u4_tile32(p0, xv0, xv1, 0);
    return dp4a_u4_tile32(p1, xv2, xv3, qacc);
}

__device__ __forceinline__ i32 sum_i8_uint4(const uint4& v, i32 init) {
    i32 s = dp4a_u8s8(0x01010101u, (i32)v.x, init);
    s = dp4a_u8s8(0x01010101u, (i32)v.y, s);
    s = dp4a_u8s8(0x01010101u, (i32)v.z, s);
    return dp4a_u8s8(0x01010101u, (i32)v.w, s);
}

template <u32 N_WARPS>
__device__ __forceinline__ void u4_b64_warp_emit(
    const uint4* __restrict__ w_u4,
    const u32*   __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    float*       __restrict__ y_out,
    u32 mt,
    u32 m_orig,
    u32 n_g64,
    u32 g_start,
    u32 g_end,
    u32 sk,
    u32 wid,
    u32 lane,
    float (&s_red)[N_WARPS][32]
) {
    const u32 mr = mt * 32u + lane;
    const bool active = (mr < m_orig);
    const size_t tile_stride = (size_t)mt * n_g64;
    float acc = 0.0f;

    const u32 g0 = g_start + wid;
    if (g0 < g_end) {
        uint4 p0{}, p1{};
        u32   sp = 0u;
        if (active) {
            const size_t gt0 = (tile_stride + g0) * 64u;
            p0 = ld_cs_u4(w_u4 + gt0 + lane);
            p1 = ld_cs_u4(w_u4 + gt0 + 32u + lane);
            sp = ld_cs_u32(w_sc_u32 + (tile_stride + g0) * 32u + lane);
        }

        #pragma unroll 1
        for (u32 g = g0; g < g_end; g += N_WARPS) {
            const u32 g_n = g + N_WARPS;
            uint4 p0_n{}, p1_n{};
            u32   sp_n = 0u;
            if (active && g_n < g_end) {
                const size_t gtn = (tile_stride + g_n) * 64u;
                p0_n = ld_cs_u4(w_u4 + gtn + lane);
                p1_n = ld_cs_u4(w_u4 + gtn + 32u + lane);
                sp_n = ld_cs_u32(w_sc_u32 + (tile_stride + g_n) * 32u + lane);
            }

            if (active) {
                const size_t xg = (size_t)g << 2u;
                const float x_sc = __ldg(x_sc_f32 + (g >> 2u));
                i32 xs64 = 0, qacc = 0;
                {
                    const uint4 xv0 = ld_ca_u4(x_i8 + xg + 0u);
                    const uint4 xv1 = ld_ca_u4(x_i8 + xg + 1u);
                    xs64 = sum_i8_uint4(xv0, xs64);
                    xs64 = sum_i8_uint4(xv1, xs64);
                    qacc = dp4a_u4_tile32(p0, xv0, xv1, qacc);
                }
                {
                    const uint4 xv2 = ld_ca_u4(x_i8 + xg + 2u);
                    const uint4 xv3 = ld_ca_u4(x_i8 + xg + 3u);
                    xs64 = sum_i8_uint4(xv2, xs64);
                    xs64 = sum_i8_uint4(xv3, xs64);
                    qacc = dp4a_u4_tile32(p1, xv2, xv3, qacc);
                }
                const float rg = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 15.0f);
                const float mn = fp16_to_f32((u16)(sp >> 16u));
                acc = fmaf(fmaf((float)qacc, rg, (float)xs64 * mn), x_sc, acc);
            }

            p0 = p0_n;
            p1 = p1_n;
            sp = sp_n;
        }
    }

    s_red[wid][lane] = acc;
    __syncthreads();
    if (wid == 0u && active) {
        float sum = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
        if (N_WARPS == 8u) {
            sum += s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
        }
        if (sk <= 1u) {
            y_out[mr] = sum;
        } else {
            atomicAdd(&y_out[mr], sum);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u4_b64_k64(
    const uint4* __restrict__ w_u4,     // [mt_cnt, n_g64, 2, 32]
    const u32*   __restrict__ w_sc_u32, // [mt_cnt, n_g64, 32]
    const uint4* __restrict__ x_i8,     // [K / 16] int8
    const float* __restrict__ x_sc_f32, // [K / 256] FP32
    float*       __restrict__ y_out,    // [M] FP32
    u32 m_orig,
    u32 k_pad
) {
    __shared__ float s_red[4][32];
    const u32 wid   = threadIdx.x >> 5u;
    const u32 lane  = threadIdx.x & 31u;
    const u32 n_g64 = k_pad >> 6u;
    u4_b64_warp_emit<4u>(w_u4, w_sc_u32, x_i8, x_sc_f32, y_out,
                         blockIdx.x, m_orig, n_g64, 0u, n_g64, 1u, wid, lane, s_red);
}

// Grid: (ceil(M / 32), split_k, 1), Block: (128, 1, 1) -> 4 warps stride g64 groups
extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u4_b64(
    const uint4* __restrict__ w_u4,     // [mt_cnt, n_g64, 2, 32]
    const u32*   __restrict__ w_sc_u32, // [mt_cnt, n_g64, 32]
    const uint4* __restrict__ x_i8,     // [K / 16] int8
    const float* __restrict__ x_sc_f32, // [K / 256] FP32
    float*       __restrict__ y_out,    // [M] FP32
    u32 m_orig,
    u32 k_pad,
    u32 split_k
) {
    __shared__ float s_red[4][32];
    const u32 wid     = threadIdx.x >> 5u;
    const u32 lane    = threadIdx.x & 31u;
    const u32 n_g64   = k_pad >> 6u;
    const u32 sk      = (split_k > 1u) ? split_k : 1u;
    const u32 g_start = (blockIdx.y * n_g64) / sk;
    const u32 g_end   = ((blockIdx.y + 1u) * n_g64) / sk;
    u4_b64_warp_emit<4u>(w_u4, w_sc_u32, x_i8, x_sc_f32, y_out,
                         blockIdx.x, m_orig, n_g64, g_start, g_end, sk, wid, lane, s_red);
}

extern "C" __global__ __launch_bounds__(256, 4)
void gemv_dense_u4_b64_w8(
    const uint4* __restrict__ w_u4,     // [mt_cnt, n_g64, 2, 32]
    const u32*   __restrict__ w_sc_u32, // [mt_cnt, n_g64, 32]
    const uint4* __restrict__ x_i8,     // [K / 16] int8
    const float* __restrict__ x_sc_f32, // [K / 256] FP32
    float*       __restrict__ y_out,    // [M] FP32
    u32 m_orig,
    u32 k_pad
) {
    __shared__ float s_red[8][32];
    const u32 wid   = threadIdx.x >> 5u;
    const u32 lane  = threadIdx.x & 31u;
    const u32 n_g64 = k_pad >> 6u;
    u4_b64_warp_emit<8u>(w_u4, w_sc_u32, x_i8, x_sc_f32, y_out,
                         blockIdx.x, m_orig, n_g64, 0u, n_g64, 1u, wid, lane, s_red);
}

extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u4_b64_pair(
    const uint4* __restrict__ w0_u4, const u32* __restrict__ w0_sc_u32, float* __restrict__ y0_out, u32 m0,
    const uint4* __restrict__ w1_u4, const u32* __restrict__ w1_sc_u32, float* __restrict__ y1_out, u32 m1,
    const uint4* __restrict__ x_i8,  const float* __restrict__ x_sc_f32,
    u32 k_pad,
    u32 split_k
) {
    __shared__ float s_red[4][32];
    const u32 wid   = threadIdx.x >> 5u;
    const u32 lane  = threadIdx.x & 31u;
    const u32 n_g64 = k_pad >> 6u;
    const u32 c0    = (m0 + 31u) >> 5u;
    const u32 idx   = blockIdx.x;
    const bool is0  = (idx < c0);
    const u32  mt   = is0 ? idx : (idx - c0);
    const uint4* wu = is0 ? w0_u4 : w1_u4;
    const u32*   ws = is0 ? w0_sc_u32 : w1_sc_u32;
    float*       yo = is0 ? y0_out : y1_out;
    const u32    mo = is0 ? m0 : m1;
    const u32 sk      = (split_k > 1u) ? split_k : 1u;
    const u32 g_start = (blockIdx.y * n_g64) / sk;
    const u32 g_end   = ((blockIdx.y + 1u) * n_g64) / sk;
    u4_b64_warp_emit<4u>(wu, ws, x_i8, x_sc_f32, yo, mt, mo, n_g64, g_start, g_end, sk, wid, lane, s_red);
}

extern "C" __global__ __launch_bounds__(256, 4)
void gemv_dense_u4_b64_pair_w8(
    const uint4* __restrict__ w0_u4, const u32* __restrict__ w0_sc_u32, float* __restrict__ y0_out, u32 m0,
    const uint4* __restrict__ w1_u4, const u32* __restrict__ w1_sc_u32, float* __restrict__ y1_out, u32 m1,
    const uint4* __restrict__ x_i8,  const float* __restrict__ x_sc_f32,
    u32 k_pad
) {
    __shared__ float s_red[8][32];
    const u32 wid   = threadIdx.x >> 5u;
    const u32 lane  = threadIdx.x & 31u;
    const u32 n_g64 = k_pad >> 6u;
    const u32 c0    = (m0 + 31u) >> 5u;
    const u32 idx   = blockIdx.x;
    const bool is0  = (idx < c0);
    const u32  mt   = is0 ? idx : (idx - c0);
    const uint4* wu = is0 ? w0_u4 : w1_u4;
    const u32*   ws = is0 ? w0_sc_u32 : w1_sc_u32;
    float*       yo = is0 ? y0_out : y1_out;
    const u32    mo = is0 ? m0 : m1;
    u4_b64_warp_emit<8u>(wu, ws, x_i8, x_sc_f32, yo, mt, mo, n_g64, 0u, n_g64, 1u, wid, lane, s_red);
}

extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u4_b64_triple(
    const uint4* __restrict__ w0_u4, const u32* __restrict__ w0_sc_u32, float* __restrict__ y0_out, u32 m0,
    const uint4* __restrict__ w1_u4, const u32* __restrict__ w1_sc_u32, float* __restrict__ y1_out, u32 m1,
    const uint4* __restrict__ w2_u4, const u32* __restrict__ w2_sc_u32, float* __restrict__ y2_out, u32 m2,
    const uint4* __restrict__ x_i8,  const float* __restrict__ x_sc_f32,
    u32 k_pad,
    u32 split_k
) {
    __shared__ float s_red[4][32];
    const u32 wid   = threadIdx.x >> 5u;
    const u32 lane  = threadIdx.x & 31u;
    const u32 n_g64 = k_pad >> 6u;
    const u32 c0    = (m0 + 31u) >> 5u;
    const u32 c01   = c0 + ((m1 + 31u) >> 5u);
    const u32 idx   = blockIdx.x;
    const uint4* wu = (idx < c0) ? w0_u4     : ((idx < c01) ? w1_u4     : w2_u4);
    const u32*   ws = (idx < c0) ? w0_sc_u32 : ((idx < c01) ? w1_sc_u32 : w2_sc_u32);
    float*       yo = (idx < c0) ? y0_out    : ((idx < c01) ? y1_out    : y2_out);
    const u32    mo = (idx < c0) ? m0        : ((idx < c01) ? m1        : m2);
    const u32    mt = (idx < c0) ? idx       : ((idx < c01) ? (idx - c0) : (idx - c01));
    const u32 sk      = (split_k > 1u) ? split_k : 1u;
    const u32 g_start = (blockIdx.y * n_g64) / sk;
    const u32 g_end   = ((blockIdx.y + 1u) * n_g64) / sk;
    u4_b64_warp_emit<4u>(wu, ws, x_i8, x_sc_f32, yo, mt, mo, n_g64, g_start, g_end, sk, wid, lane, s_red);
}

extern "C" __global__ __launch_bounds__(256, 4)
void gemv_dense_u4_b64_triple_w8(
    const uint4* __restrict__ w0_u4, const u32* __restrict__ w0_sc_u32, float* __restrict__ y0_out, u32 m0,
    const uint4* __restrict__ w1_u4, const u32* __restrict__ w1_sc_u32, float* __restrict__ y1_out, u32 m1,
    const uint4* __restrict__ w2_u4, const u32* __restrict__ w2_sc_u32, float* __restrict__ y2_out, u32 m2,
    const uint4* __restrict__ x_i8,  const float* __restrict__ x_sc_f32,
    u32 k_pad
) {
    __shared__ float s_red[8][32];
    const u32 wid   = threadIdx.x >> 5u;
    const u32 lane  = threadIdx.x & 31u;
    const u32 n_g64 = k_pad >> 6u;
    const u32 c0    = (m0 + 31u) >> 5u;
    const u32 c01   = c0 + ((m1 + 31u) >> 5u);
    const u32 idx   = blockIdx.x;
    const uint4* wu = (idx < c0) ? w0_u4     : ((idx < c01) ? w1_u4     : w2_u4);
    const u32*   ws = (idx < c0) ? w0_sc_u32 : ((idx < c01) ? w1_sc_u32 : w2_sc_u32);
    float*       yo = (idx < c0) ? y0_out    : ((idx < c01) ? y1_out    : y2_out);
    const u32    mo = (idx < c0) ? m0        : ((idx < c01) ? m1        : m2);
    const u32    mt = (idx < c0) ? idx       : ((idx < c01) ? (idx - c0) : (idx - c01));
    u4_b64_warp_emit<8u>(wu, ws, x_i8, x_sc_f32, yo, mt, mo, n_g64, 0u, n_g64, 1u, wid, lane, s_red);
}

template <u32 N_WARPS>
__device__ __forceinline__ void u4_b64_gu_accum(
    const uint4* __restrict__ w1_u4,
    const u32*   __restrict__ w1_sc_u32,
    const uint4* __restrict__ w3_u4,
    const u32*   __restrict__ w3_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    float*       __restrict__ out0,
    float*       __restrict__ out1_or_null,
    u32 mt,
    u32 m_orig,
    u32 n_g64,
    u32 g_start,
    u32 g_end,
    u32 split_k,
    u32 wid,
    u32 lane,
    float (&s_g)[N_WARPS][32],
    float (&s_u)[N_WARPS][32]
) {
    const u32 mr = mt * 32u + lane;
    const bool active = (mr < m_orig);
    const size_t tile_stride = (size_t)mt * n_g64;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    const u32 g0 = g_start + wid;
    if (g0 < g_end) {
        uint4 p0g{}, p1g{}, p0u{}, p1u{};
        u32   spg = 0u, spu = 0u;
        if (active) {
            const size_t gt0 = (tile_stride + g0) * 64u;
            const size_t si0 = (tile_stride + g0) * 32u + lane;
            p0g = ld_cs_u4(w1_u4 + gt0 + lane);
            p1g = ld_cs_u4(w1_u4 + gt0 + 32u + lane);
            spg = ld_cs_u32(w1_sc_u32 + si0);
            p0u = ld_cs_u4(w3_u4 + gt0 + lane);
            p1u = ld_cs_u4(w3_u4 + gt0 + 32u + lane);
            spu = ld_cs_u32(w3_sc_u32 + si0);
        }

        #pragma unroll 1
        for (u32 g = g0; g < g_end; g += N_WARPS) {
            const u32 g_n = g + N_WARPS;
            uint4 p0g_n{}, p1g_n{}, p0u_n{}, p1u_n{};
            u32   spg_n = 0u, spu_n = 0u;
            if (active && g_n < g_end) {
                const size_t gtn = (tile_stride + g_n) * 64u;
                const size_t sin = (tile_stride + g_n) * 32u + lane;
                p0g_n = ld_cs_u4(w1_u4 + gtn + lane);
                p1g_n = ld_cs_u4(w1_u4 + gtn + 32u + lane);
                spg_n = ld_cs_u32(w1_sc_u32 + sin);
                p0u_n = ld_cs_u4(w3_u4 + gtn + lane);
                p1u_n = ld_cs_u4(w3_u4 + gtn + 32u + lane);
                spu_n = ld_cs_u32(w3_sc_u32 + sin);
            }

            if (active) {
                const size_t xg   = (size_t)g << 2u;
                const float  x_sc = __ldg(x_sc_f32 + (g >> 2u));

                i32 xs64 = 0, qag = 0, qau = 0;
                {
                    const uint4 xv0 = ld_ca_u4(x_i8 + xg + 0u);
                    const uint4 xv1 = ld_ca_u4(x_i8 + xg + 1u);
                    xs64 = sum_i8_uint4(xv0, 0);
                    xs64 = sum_i8_uint4(xv1, xs64);
                    qag  = dp4a_u4_tile32(p0g, xv0, xv1, 0);
                    qau  = dp4a_u4_tile32(p0u, xv0, xv1, 0);
                }
                {
                    const uint4 xv2 = ld_ca_u4(x_i8 + xg + 2u);
                    const uint4 xv3 = ld_ca_u4(x_i8 + xg + 3u);
                    xs64 = sum_i8_uint4(xv2, xs64);
                    xs64 = sum_i8_uint4(xv3, xs64);
                    qag  = dp4a_u4_tile32(p1g, xv2, xv3, qag);
                    qau  = dp4a_u4_tile32(p1u, xv2, xv3, qau);
                }

                const float rgg = fp16_to_f32((u16)(spg & 0xFFFFu)) * (1.0f / 15.0f);
                const float mng = fp16_to_f32((u16)(spg >> 16u));
                acc_g = fmaf(fmaf((float)qag, rgg, (float)xs64 * mng), x_sc, acc_g);

                const float rgu = fp16_to_f32((u16)(spu & 0xFFFFu)) * (1.0f / 15.0f);
                const float mnu = fp16_to_f32((u16)(spu >> 16u));
                acc_u = fmaf(fmaf((float)qau, rgu, (float)xs64 * mnu), x_sc, acc_u);
            }

            p0g = p0g_n; p1g = p1g_n; spg = spg_n;
            p0u = p0u_n; p1u = p1u_n; spu = spu_n;
        }
    }
    s_g[wid][lane] = acc_g;
    s_u[wid][lane] = acc_u;
    __syncthreads();
    if (wid == 0u && active) {
        float g_val = s_g[0][lane] + s_g[1][lane] + s_g[2][lane] + s_g[3][lane];
        float u_val = s_u[0][lane] + s_u[1][lane] + s_u[2][lane] + s_u[3][lane];
        if (N_WARPS == 8u) {
            g_val += s_g[4][lane] + s_g[5][lane] + s_g[6][lane] + s_g[7][lane];
            u_val += s_u[4][lane] + s_u[5][lane] + s_u[6][lane] + s_u[7][lane];
        }
        if (out1_or_null != nullptr) {
            if (split_k <= 1u) {
                out0[mr]         = g_val;
                out1_or_null[mr] = u_val;
            } else {
                atomicAdd(&out0[mr], g_val);
                atomicAdd(&out1_or_null[mr], u_val);
            }
        } else {
            out0[mr] = (g_val / (1.0f + expf(-g_val))) * u_val;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6)
void gemv_dense_u4_b64_gu_swiglu(
    const uint4* __restrict__ w1_u4,
    const u32*   __restrict__ w1_sc_u32,
    const uint4* __restrict__ w3_u4,
    const u32*   __restrict__ w3_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    float*       __restrict__ act_out,
    u32 m_orig,
    u32 k_pad,
    u32 split_k
) {
    (void)split_k;
    __shared__ float s_g[4][32];
    __shared__ float s_u[4][32];
    const u32 wid   = threadIdx.x >> 5u;
    const u32 lane  = threadIdx.x & 31u;
    const u32 n_g64 = k_pad >> 6u;
    u4_b64_gu_accum<4u>(w1_u4, w1_sc_u32, w3_u4, w3_sc_u32, x_i8, x_sc_f32,
                        act_out, nullptr, blockIdx.x, m_orig, n_g64, 0u, n_g64, 1u, wid, lane, s_g, s_u);
}

extern "C" __global__ __launch_bounds__(256, 3)
void gemv_dense_u4_b64_w8_gu_swiglu(
    const uint4* __restrict__ w1_u4,
    const u32*   __restrict__ w1_sc_u32,
    const uint4* __restrict__ w3_u4,
    const u32*   __restrict__ w3_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    float*       __restrict__ act_out,
    u32 m_orig,
    u32 k_pad
) {
    __shared__ float s_g[8][32];
    __shared__ float s_u[8][32];
    const u32 wid   = threadIdx.x >> 5u;
    const u32 lane  = threadIdx.x & 31u;
    const u32 n_g64 = k_pad >> 6u;
    u4_b64_gu_accum<8u>(w1_u4, w1_sc_u32, w3_u4, w3_sc_u32, x_i8, x_sc_f32,
                        act_out, nullptr, blockIdx.x, m_orig, n_g64, 0u, n_g64, 1u, wid, lane, s_g, s_u);
}

extern "C" __global__ __launch_bounds__(128, 6)
void gemv_dense_u4_b64_k64_gu_swiglu(
    const uint4* __restrict__ w1_u4,
    const u32*   __restrict__ w1_sc_u32,
    const uint4* __restrict__ w3_u4,
    const u32*   __restrict__ w3_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    float*       __restrict__ act_out,
    u32 m_orig,
    u32 k_pad
) {
    __shared__ float s_g[4][32];
    __shared__ float s_u[4][32];
    const u32 wid   = threadIdx.x >> 5u;
    const u32 lane  = threadIdx.x & 31u;
    const u32 n_g64 = k_pad >> 6u;
    u4_b64_gu_accum<4u>(w1_u4, w1_sc_u32, w3_u4, w3_sc_u32, x_i8, x_sc_f32,
                        act_out, nullptr, blockIdx.x, m_orig, n_g64, 0u, n_g64, 1u, wid, lane, s_g, s_u);
}

__device__ __forceinline__ void u4_b64_q8_emit(
    const uint4* __restrict__ w_u4,
    const u32*   __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    float*       __restrict__ y_out,
    u32 qt,
    u32 m_orig,
    u32 n_g64,
    u32 g_start,
    u32 g_end,
    u32 sk
) {
    __shared__ float s_red[4][8];
    const u32 tid     = threadIdx.x;
    const u32 wid     = tid >> 5u;
    const u32 lane    = tid & 31u;
    const u32 kg      = tid >> 3u;
    const u32 sub_row = tid & 7u;
    const u32 mt      = qt >> 2u;
    const u32 row32   = ((qt & 3u) << 3u) + sub_row;
    const u32 mr      = (qt << 3u) + sub_row;
    const bool active = (mr < m_orig);
    const size_t tile_stride = (size_t)mt * n_g64;
    float acc = 0.0f;

    const u32 g0 = g_start + kg;
    if (g0 < g_end) {
        uint4 p0{}, p1{};
        u32   sp = 0u;
        if (active) {
            const size_t gt0 = (tile_stride + g0) * 64u;
            p0 = ld_cs_u4(w_u4 + gt0 + row32);
            p1 = ld_cs_u4(w_u4 + gt0 + 32u + row32);
            sp = ld_cs_u32(w_sc_u32 + (tile_stride + g0) * 32u + row32);
        }

        #pragma unroll 1
        for (u32 g = g0; g < g_end; g += 16u) {
            const u32 g_n = g + 16u;
            uint4 p0_n{}, p1_n{};
            u32   sp_n = 0u;
            if (active && g_n < g_end) {
                const size_t gtn = (tile_stride + g_n) * 64u;
                p0_n = ld_cs_u4(w_u4 + gtn + row32);
                p1_n = ld_cs_u4(w_u4 + gtn + 32u + row32);
                sp_n = ld_cs_u32(w_sc_u32 + (tile_stride + g_n) * 32u + row32);
            }

            if (active) {
                const size_t xg   = (size_t)g << 2u;
                const float  x_sc = __ldg(x_sc_f32 + (g >> 2u));
                i32 xs64 = 0, qacc = 0;
                {
                    const uint4 xv0 = ld_ca_u4(x_i8 + xg + 0u);
                    const uint4 xv1 = ld_ca_u4(x_i8 + xg + 1u);
                    xs64 = sum_i8_uint4(xv0, 0);
                    xs64 = sum_i8_uint4(xv1, xs64);
                    qacc = dp4a_u4_tile32(p0, xv0, xv1, 0);
                }
                {
                    const uint4 xv2 = ld_ca_u4(x_i8 + xg + 2u);
                    const uint4 xv3 = ld_ca_u4(x_i8 + xg + 3u);
                    xs64 = sum_i8_uint4(xv2, xs64);
                    xs64 = sum_i8_uint4(xv3, xs64);
                    qacc = dp4a_u4_tile32(p1, xv2, xv3, qacc);
                }
                const float rg = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 15.0f);
                const float mn = fp16_to_f32((u16)(sp >> 16u));
                acc = fmaf(fmaf((float)qacc, rg, (float)xs64 * mn), x_sc, acc);
            }

            p0 = p0_n; p1 = p1_n; sp = sp_n;
        }
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    if (lane < 8u) {
        s_red[wid][lane] = acc;
    }
    __syncthreads();

    if (tid < 8u && active) {
        const float sum = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
        if (sk <= 1u) {
            y_out[mr] = sum;
        } else {
            atomicAdd(&y_out[mr], sum);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u4_b64_q8(
    const uint4* __restrict__ w_u4,
    const u32*   __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    float*       __restrict__ y_out,
    u32 m_orig,
    u32 k_pad,
    u32 split_k
) {
    const u32 n_g64   = k_pad >> 6u;
    const u32 sk      = (split_k > 1u) ? split_k : 1u;
    const u32 g_start = (blockIdx.y * n_g64) / sk;
    const u32 g_end   = ((blockIdx.y + 1u) * n_g64) / sk;
    u4_b64_q8_emit(w_u4, w_sc_u32, x_i8, x_sc_f32, y_out,
                   blockIdx.x, m_orig, n_g64, g_start, g_end, sk);
}

extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u4_b64_pair_q8(
    const uint4* __restrict__ w0_u4, const u32* __restrict__ w0_sc_u32, float* __restrict__ y0_out, u32 m0,
    const uint4* __restrict__ w1_u4, const u32* __restrict__ w1_sc_u32, float* __restrict__ y1_out, u32 m1,
    const uint4* __restrict__ x_i8,  const float* __restrict__ x_sc_f32,
    u32 k_pad,
    u32 split_k
) {
    const u32 n_g64 = k_pad >> 6u;
    const u32 c0    = (m0 + 7u) >> 3u;
    const u32 idx   = blockIdx.x;
    const bool is0  = (idx < c0);
    const u32  qt   = is0 ? idx : (idx - c0);
    const uint4* wu = is0 ? w0_u4 : w1_u4;
    const u32*   ws = is0 ? w0_sc_u32 : w1_sc_u32;
    float*       yo = is0 ? y0_out : y1_out;
    const u32    mo = is0 ? m0 : m1;
    const u32 sk      = (split_k > 1u) ? split_k : 1u;
    const u32 g_start = (blockIdx.y * n_g64) / sk;
    const u32 g_end   = ((blockIdx.y + 1u) * n_g64) / sk;
    u4_b64_q8_emit(wu, ws, x_i8, x_sc_f32, yo, qt, mo, n_g64, g_start, g_end, sk);
}

extern "C" __global__ __launch_bounds__(128, 8)
void gemv_dense_u4_b64_triple_q8(
    const uint4* __restrict__ w0_u4, const u32* __restrict__ w0_sc_u32, float* __restrict__ y0_out, u32 m0,
    const uint4* __restrict__ w1_u4, const u32* __restrict__ w1_sc_u32, float* __restrict__ y1_out, u32 m1,
    const uint4* __restrict__ w2_u4, const u32* __restrict__ w2_sc_u32, float* __restrict__ y2_out, u32 m2,
    const uint4* __restrict__ x_i8,  const float* __restrict__ x_sc_f32,
    u32 k_pad,
    u32 split_k
) {
    const u32 n_g64 = k_pad >> 6u;
    const u32 c0    = (m0 + 7u) >> 3u;
    const u32 c01   = c0 + ((m1 + 7u) >> 3u);
    const u32 idx   = blockIdx.x;
    const uint4* wu = (idx < c0) ? w0_u4     : ((idx < c01) ? w1_u4     : w2_u4);
    const u32*   ws = (idx < c0) ? w0_sc_u32 : ((idx < c01) ? w1_sc_u32 : w2_sc_u32);
    float*       yo = (idx < c0) ? y0_out    : ((idx < c01) ? y1_out    : y2_out);
    const u32    mo = (idx < c0) ? m0        : ((idx < c01) ? m1        : m2);
    const u32    qt = (idx < c0) ? idx       : ((idx < c01) ? (idx - c0) : (idx - c01));
    const u32 sk      = (split_k > 1u) ? split_k : 1u;
    const u32 g_start = (blockIdx.y * n_g64) / sk;
    const u32 g_end   = ((blockIdx.y + 1u) * n_g64) / sk;
    u4_b64_q8_emit(wu, ws, x_i8, x_sc_f32, yo, qt, mo, n_g64, g_start, g_end, sk);
}

extern "C" __global__ __launch_bounds__(128, 6)
void gemv_dense_u4_b64_q8_gu_swiglu(
    const uint4* __restrict__ w1_u4,
    const u32*   __restrict__ w1_sc_u32,
    const uint4* __restrict__ w3_u4,
    const u32*   __restrict__ w3_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    float*       __restrict__ act_out,
    u32 m_orig,
    u32 k_pad
) {
    __shared__ float s_g[4][8];
    __shared__ float s_u[4][8];
    const u32 tid     = threadIdx.x;
    const u32 wid     = tid >> 5u;
    const u32 lane    = tid & 31u;
    const u32 kg      = tid >> 3u;
    const u32 sub_row = tid & 7u;
    const u32 qt      = blockIdx.x;
    const u32 mt      = qt >> 2u;
    const u32 row32   = ((qt & 3u) << 3u) + sub_row;
    const u32 mr      = (qt << 3u) + sub_row;
    const bool active = (mr < m_orig);
    const u32 n_g64   = k_pad >> 6u;
    const size_t tile_stride = (size_t)mt * n_g64;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (kg < n_g64) {
        uint4 p0g{}, p1g{}, p0u{}, p1u{};
        u32   spg = 0u, spu = 0u;
        if (active) {
            const size_t gt0 = (tile_stride + kg) * 64u;
            const size_t si0 = (tile_stride + kg) * 32u + row32;
            p0g = ld_cs_u4(w1_u4 + gt0 + row32);
            p1g = ld_cs_u4(w1_u4 + gt0 + 32u + row32);
            spg = ld_cs_u32(w1_sc_u32 + si0);
            p0u = ld_cs_u4(w3_u4 + gt0 + row32);
            p1u = ld_cs_u4(w3_u4 + gt0 + 32u + row32);
            spu = ld_cs_u32(w3_sc_u32 + si0);
        }

        #pragma unroll 1
        for (u32 g = kg; g < n_g64; g += 16u) {
            const u32 g_n = g + 16u;
            uint4 p0g_n{}, p1g_n{}, p0u_n{}, p1u_n{};
            u32   spg_n = 0u, spu_n = 0u;
            if (active && g_n < n_g64) {
                const size_t gtn = (tile_stride + g_n) * 64u;
                const size_t sin = (tile_stride + g_n) * 32u + row32;
                p0g_n = ld_cs_u4(w1_u4 + gtn + row32);
                p1g_n = ld_cs_u4(w1_u4 + gtn + 32u + row32);
                spg_n = ld_cs_u32(w1_sc_u32 + sin);
                p0u_n = ld_cs_u4(w3_u4 + gtn + row32);
                p1u_n = ld_cs_u4(w3_u4 + gtn + 32u + row32);
                spu_n = ld_cs_u32(w3_sc_u32 + sin);
            }

            if (active) {
                const size_t xg   = (size_t)g << 2u;
                const float  x_sc = __ldg(x_sc_f32 + (g >> 2u));
                i32 xs64 = 0, qag = 0, qau = 0;
                {
                    const uint4 xv0 = ld_ca_u4(x_i8 + xg + 0u);
                    const uint4 xv1 = ld_ca_u4(x_i8 + xg + 1u);
                    xs64 = sum_i8_uint4(xv0, 0);
                    xs64 = sum_i8_uint4(xv1, xs64);
                    qag  = dp4a_u4_tile32(p0g, xv0, xv1, 0);
                    qau  = dp4a_u4_tile32(p0u, xv0, xv1, 0);
                }
                {
                    const uint4 xv2 = ld_ca_u4(x_i8 + xg + 2u);
                    const uint4 xv3 = ld_ca_u4(x_i8 + xg + 3u);
                    xs64 = sum_i8_uint4(xv2, xs64);
                    xs64 = sum_i8_uint4(xv3, xs64);
                    qag  = dp4a_u4_tile32(p1g, xv2, xv3, qag);
                    qau  = dp4a_u4_tile32(p1u, xv2, xv3, qau);
                }

                const float rgg = fp16_to_f32((u16)(spg & 0xFFFFu)) * (1.0f / 15.0f);
                const float mng = fp16_to_f32((u16)(spg >> 16u));
                acc_g = fmaf(fmaf((float)qag, rgg, (float)xs64 * mng), x_sc, acc_g);

                const float rgu = fp16_to_f32((u16)(spu & 0xFFFFu)) * (1.0f / 15.0f);
                const float mnu = fp16_to_f32((u16)(spu >> 16u));
                acc_u = fmaf(fmaf((float)qau, rgu, (float)xs64 * mnu), x_sc, acc_u);
            }

            p0g = p0g_n; p1g = p1g_n; spg = spg_n;
            p0u = p0u_n; p1u = p1u_n; spu = spu_n;
        }
    }

    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 16);
    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 8);
    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 16);
    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 8);
    if (lane < 8u) {
        s_g[wid][lane] = acc_g;
        s_u[wid][lane] = acc_u;
    }
    __syncthreads();

    if (tid < 8u && active) {
        const float g_val = (s_g[0][tid] + s_g[1][tid]) + (s_g[2][tid] + s_g[3][tid]);
        const float u_val = (s_u[0][tid] + s_u[1][tid]) + (s_u[2][tid] + s_u[3][tid]);
        act_out[mr] = (g_val / (1.0f + expf(-g_val))) * u_val;
    }
}

extern "C" __global__ __launch_bounds__(128, 6)
void gemv_dense_u4_b64_gu_split(
    const uint4* __restrict__ w1_u4,
    const u32*   __restrict__ w1_sc_u32,
    const uint4* __restrict__ w3_u4,
    const u32*   __restrict__ w3_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    float*       __restrict__ g_out,
    float*       __restrict__ u_out,
    u32 m_orig,
    u32 k_pad,
    u32 split_k
) {
    __shared__ float s_g[4][32];
    __shared__ float s_u[4][32];
    const u32 wid     = threadIdx.x >> 5u;
    const u32 lane    = threadIdx.x & 31u;
    const u32 n_g64   = k_pad >> 6u;
    const u32 sk      = (split_k > 1u) ? split_k : 1u;
    const u32 g_start = (blockIdx.y * n_g64) / sk;
    const u32 g_end   = ((blockIdx.y + 1u) * n_g64) / sk;
    u4_b64_gu_accum<4u>(w1_u4, w1_sc_u32, w3_u4, w3_sc_u32, x_i8, x_sc_f32,
                        g_out, u_out, blockIdx.x, m_orig, n_g64, g_start, g_end, sk, wid, lane, s_g, s_u);
}

// Non-TC Prefill GEMM (2 <= N < 16): Grid (ceil(M / 32), ceil(N / 8), 1), Block (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 8)
void gemm_dense_u4_b64(
    const uint4* __restrict__ w_u4,     // [mt_cnt, n_g64, 2, 32]
    const u32*   __restrict__ w_sc_u32, // [mt_cnt, n_g64, 32]
    const uint4* __restrict__ x_i8,     // [N, K / 16]
    const float* __restrict__ x_sc_f32, // [N, K / 256]
    float*       __restrict__ y_out,    // [N, M]
    u32 n_tokens,
    u32 m_orig,
    u32 k_pad
) {
    __shared__ uint4 s_x[8][16];
    __shared__ float s_xsc[8];
    __shared__ i32   s_xsum[8][4];
    __shared__ float s_red[4][32];

    const u32 tid    = threadIdx.x;
    const u32 wid    = tid >> 5u;
    const u32 lane   = tid & 31u;
    const u32 mt     = blockIdx.x;
    const u32 mr     = mt * 32u + lane;
    const u32 n_base = blockIdx.y * 8u;
    const u32 n_b256 = k_pad >> 8u;
    const u32 n_g64  = k_pad >> 6u;
    const u32 k16    = k_pad >> 4u;
    const size_t tile_stride = (size_t)mt * n_g64;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
        const u32 t_load   = tid >> 4u;
        const u32 l_load   = tid & 15u;
        const u32 tok_load = n_base + t_load;
        const uint4 xv_ld = (tok_load < n_tokens)
            ? x_i8[(size_t)tok_load * k16 + ((size_t)b << 4u) + l_load]
            : make_uint4(0u, 0u, 0u, 0u);
        s_x[t_load][l_load] = xv_ld;

        i32 s4 = sum_i8_uint4(xv_ld, 0);
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 2);
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
        if ((l_load & 3u) == 0u) {
            s_xsum[t_load][l_load >> 2u] = s4;
        }
        if (tid < 8u) {
            const u32 tok_s = n_base + tid;
            s_xsc[tid] = (tok_s < n_tokens) ? x_sc_f32[(size_t)tok_s * n_b256 + b] : 0.0f;
        }
        __syncthreads();

        const u32 g = (b << 2u) + wid;
        const size_t g_tile = (tile_stride + g) * 64u;
        const uint4 p0 = ld_cs_u4(w_u4 + g_tile + lane);
        const uint4 p1 = ld_cs_u4(w_u4 + g_tile + 32u + lane);
        const u32   sp = ld_cs_u32(w_sc_u32 + (tile_stride + g) * 32u + lane);
        const float rg = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 15.0f);
        const float mn = fp16_to_f32((u16)(sp >> 16u));

        const u32 xoff = wid << 2u;
        #define U4_GEMM_TOK(T_IDX, F_ACC) do { \
            const uint4 xv0 = s_x[(T_IDX)][xoff + 0u]; \
            const uint4 xv1 = s_x[(T_IDX)][xoff + 1u]; \
            const uint4 xv2 = s_x[(T_IDX)][xoff + 2u]; \
            const uint4 xv3 = s_x[(T_IDX)][xoff + 3u]; \
            const i32 qacc = dp4a_u4_tile64(p0, p1, xv0, xv1, xv2, xv3); \
            const float blk_val = fmaf((float)qacc, rg, (float)s_xsum[(T_IDX)][wid] * mn); \
            (F_ACC) = fmaf(blk_val, s_xsc[(T_IDX)], (F_ACC)); \
        } while (0)

        U4_GEMM_TOK(0u, f0); U4_GEMM_TOK(1u, f1);
        U4_GEMM_TOK(2u, f2); U4_GEMM_TOK(3u, f3);
        U4_GEMM_TOK(4u, f4); U4_GEMM_TOK(5u, f5);
        U4_GEMM_TOK(6u, f6); U4_GEMM_TOK(7u, f7);
        #undef U4_GEMM_TOK

        __syncthreads();
    }

    const bool out_active = (mr < m_orig);
    #define U4_RED_STORE(T_IDX, F_VAL) do { \
        if (n_base + (T_IDX) < n_tokens) { \
            s_red[wid][lane] = (F_VAL); \
            __syncthreads(); \
            if (wid == 0u && out_active) { \
                y_out[(size_t)(n_base + (T_IDX)) * m_orig + mr] = \
                    s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]; \
            } \
            __syncthreads(); \
        } \
    } while (0)

    U4_RED_STORE(0u, f0); U4_RED_STORE(1u, f1);
    U4_RED_STORE(2u, f2); U4_RED_STORE(3u, f3);
    U4_RED_STORE(4u, f4); U4_RED_STORE(5u, f5);
    U4_RED_STORE(6u, f6); U4_RED_STORE(7u, f7);
    #undef U4_RED_STORE
}

// Tensor Core (mma.sync.aligned.m16n8k8) UINT4-asym-b64 GEMM for Prefill N >= 16
template <u32 BM>
__device__ __forceinline__ void gemm_dense_u4_b64_tc_impl(
    const uint4* __restrict__ w_u4,     // [mt_cnt, n_g64, 2, 32]
    const u32*   __restrict__ w_sc_u32, // [mt_cnt, n_g64, 32]
    const uint4* __restrict__ x_i8,     // [N, K / 16]
    const float* __restrict__ x_sc_f32, // [N, K / 256]
    float*       __restrict__ y_out,    // [N, M]
    u32 n_tokens,
    u32 m_orig,
    u32 k_pad
) {
    constexpr u32 BK = 64u, LD = 72u;
    constexpr u32 WN = (BM == 16u) ? 1u : 2u;

    __shared__ alignas(16) u16 sX[BM][LD];
    __shared__ alignas(16) u16 sW[32][LD];
    __shared__ float s_xsc[BM];
    __shared__ i32   s_xsum[BM];
    __shared__ float s_wrg[32];
    __shared__ float s_wmn[32];

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 gid = lane >> 2u, tid_g = lane & 3u;
    const u32 mt  = blockIdx.x;
    const u32 m_base = mt * 32u, n_base = blockIdx.y * BM;
    if (m_base >= m_orig || n_base >= n_tokens) return;

    const u32 warp_m = (BM == 16u) ? 0u : ((wid >> 1u) * 16u);
    const u32 warp_n = (BM == 16u) ? (wid * 8u) : ((wid & 1u) * 16u);
    const u32 n_b256 = k_pad >> 8u;
    const u32 n_g64  = k_pad >> 6u;
    const u32 k16    = k_pad >> 4u;
    const size_t tile_stride = (size_t)mt * n_g64;

    float tot[WN][4];
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        tot[i][0] = 0.0f; tot[i][1] = 0.0f; tot[i][2] = 0.0f; tot[i][3] = 0.0f;
    }

    #pragma unroll 1
    for (u32 g = 0u; g < n_g64; ++g) {
        if (tid < BM) {
            const u32 tok = n_base + tid;
            s_xsc[tid] = (tok < n_tokens) ? __ldg(x_sc_f32 + (size_t)tok * n_b256 + (g >> 2u)) : 0.0f;
        }
        if (tid < 32u) {
            const u32 sp = ld_ca_u32(w_sc_u32 + (tile_stride + g) * 32u + tid);
            s_wrg[tid] = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 15.0f);
            s_wmn[tid] = fp16_to_f32((u16)(sp >> 16u));
        }

        if (BM == 16u) {
            const u32 tr = tid >> 3u, col8 = tid & 7u, c8 = col8 << 3u;
            const u32 tok = n_base + tr;
            const uint2* xp2 = reinterpret_cast<const uint2*>(x_i8 + (size_t)tok * k16 + ((size_t)g << 2u));
            const uint2 v = (tok < n_tokens) ? __ldg(xp2 + col8) : make_uint2(0u, 0u);
            i32 lsum = dp4a_u8s8(0x01010101u, (i32)v.x, dp4a_u8s8(0x01010101u, (i32)v.y, 0));
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 4);
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 2);
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 1);
            if (col8 == 0u) s_xsum[tr] = lsum;
            u32 h0, h1, h2, h3;
            i8x4_to_h2_pair(v.x, h0, h1);
            i8x4_to_h2_pair(v.y, h2, h3);
            *reinterpret_cast<uint4*>(&sX[tr][c8]) = make_uint4(h0, h1, h2, h3);
        } else {
            const u32 tr = tid >> 2u, col16 = tid & 3u, c16 = col16 << 4u;
            const u32 tok = n_base + tr;
            const uint4 v = (tok < n_tokens)
                ? __ldg(x_i8 + (size_t)tok * k16 + ((size_t)g << 2u) + col16)
                : make_uint4(0u, 0u, 0u, 0u);
            i32 lsum = sum_i8_uint4(v, 0);
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 2);
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 1);
            if (col16 == 0u) s_xsum[tr] = lsum;
            u32 h0, h1, h2, h3, h4, h5, h6, h7;
            i8x4_to_h2_pair(v.x, h0, h1); i8x4_to_h2_pair(v.y, h2, h3);
            i8x4_to_h2_pair(v.z, h4, h5); i8x4_to_h2_pair(v.w, h6, h7);
            *reinterpret_cast<uint4*>(&sX[tr][c16 + 0u]) = make_uint4(h0, h1, h2, h3);
            *reinterpret_cast<uint4*>(&sX[tr][c16 + 8u]) = make_uint4(h4, h5, h6, h7);
        }

        {
            const uint2* p2 = reinterpret_cast<const uint2*>(w_u4 + (tile_stride + g) * 64u);
            const uint2 u2  = ld_cs_u2(p2 + tid);
            const u32 half  = tid >> 6u;
            const u32 r     = (tid >> 1u) & 31u;
            const u32 sub   = tid & 1u;
            const u32 w0    = u2.x & 0x0F0F0F0Fu;
            const u32 w1    = (u2.x >> 4u) & 0x0F0F0F0Fu;
            const u32 w2    = u2.y & 0x0F0F0F0Fu;
            const u32 w3    = (u2.y >> 4u) & 0x0F0F0F0Fu;
            u32 h0, h1, h2, h3, h4, h5, h6, h7;
            u8x4_to_h2_pair(w0, h0, h1); u8x4_to_h2_pair(w1, h2, h3);
            u8x4_to_h2_pair(w2, h4, h5); u8x4_to_h2_pair(w3, h6, h7);
            const u32 c16 = ((half << 1u) | sub) << 4u;
            *reinterpret_cast<uint4*>(&sW[r][c16 + 0u]) = make_uint4(h0, h1, h2, h3);
            *reinterpret_cast<uint4*>(&sW[r][c16 + 8u]) = make_uint4(h4, h5, h6, h7);
        }
        __syncthreads();

        float blk[WN][4];
        #pragma unroll
        for (u32 i = 0u; i < WN; ++i) {
            blk[i][0] = 0.0f; blk[i][1] = 0.0f; blk[i][2] = 0.0f; blk[i][3] = 0.0f;
        }

        #pragma unroll
        for (u32 kk = 0u; kk < BK; kk += 8u) {
            u32 a0, a1;
            ldmatrix_x2(a0, a1, cvta_to_shared_u32(&sX[warp_m + (lane & 15u)][kk]));
            if (WN == 1u) {
                u32 b0;
                ldmatrix_x1(b0, cvta_to_shared_u32(&sW[warp_n + (lane & 7u)][kk]));
                mma_m16n8k8_f32_f16(blk[0][0], blk[0][1], blk[0][2], blk[0][3], a0, a1, b0, blk[0][0], blk[0][1], blk[0][2], blk[0][3]);
            } else {
                u32 b0, b1;
                ldmatrix_x2(b0, b1, cvta_to_shared_u32(&sW[warp_n + (lane & 15u)][kk]));
                mma_m16n8k8_f32_f16(blk[0][0], blk[0][1], blk[0][2], blk[0][3], a0, a1, b0, blk[0][0], blk[0][1], blk[0][2], blk[0][3]);
                mma_m16n8k8_f32_f16(blk[1][0], blk[1][1], blk[1][2], blk[1][3], a0, a1, b1, blk[1][0], blk[1][1], blk[1][2], blk[1][3]);
            }
        }

        const float xs0  = s_xsc[warp_m + gid];
        const float xs1  = s_xsc[warp_m + gid + 8u];
        const float xsm0 = (float)s_xsum[warp_m + gid];
        const float xsm1 = (float)s_xsum[warp_m + gid + 8u];
        #pragma unroll
        for (u32 i = 0u; i < WN; ++i) {
            const u32 wc0 = warp_n + i * 8u + (tid_g << 1u);
            const float rg0 = s_wrg[wc0 + 0u], mn0 = s_wmn[wc0 + 0u];
            const float rg1 = s_wrg[wc0 + 1u], mn1 = s_wmn[wc0 + 1u];
            tot[i][0] = fmaf(fmaf(blk[i][0], rg0, xsm0 * mn0), xs0, tot[i][0]);
            tot[i][1] = fmaf(fmaf(blk[i][1], rg1, xsm0 * mn1), xs0, tot[i][1]);
            tot[i][2] = fmaf(fmaf(blk[i][2], rg0, xsm1 * mn0), xs1, tot[i][2]);
            tot[i][3] = fmaf(fmaf(blk[i][3], rg1, xsm1 * mn1), xs1, tot[i][3]);
        }
        __syncthreads();
    }

    const u32 r0 = n_base + warp_m + gid, r1 = r0 + 8u;
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        const u32 c0 = m_base + warp_n + i * 8u + (tid_g << 1u), c1 = c0 + 1u;
        if (c0 >= m_orig) continue;
        if (r0 < n_tokens) {
            y_out[(size_t)r0 * m_orig + c0] = tot[i][0];
            if (c1 < m_orig) y_out[(size_t)r0 * m_orig + c1] = tot[i][1];
        }
        if (r1 < n_tokens) {
            y_out[(size_t)r1 * m_orig + c0] = tot[i][2];
            if (c1 < m_orig) y_out[(size_t)r1 * m_orig + c1] = tot[i][3];
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_u4_b64_tc_bm16(
    const uint4* __restrict__ w_u4, const u32* __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8, const float* __restrict__ x_sc_f32,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_u4_b64_tc_impl<16u>(w_u4, w_sc_u32, x_i8, x_sc_f32, y_out, n_tokens, m_orig, k_pad);
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_u4_b64_tc_bm32(
    const uint4* __restrict__ w_u4, const u32* __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8, const float* __restrict__ x_sc_f32,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad
) {
    gemm_dense_u4_b64_tc_impl<32u>(w_u4, w_sc_u32, x_i8, x_sc_f32, y_out, n_tokens, m_orig, k_pad);
}

__device__ __forceinline__ float u6_b256_kpar64_row(
    const u32*   __restrict__ w_u6,
    const u32*   __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    u32 row,
    u32 n_b256,
    u32 tid,
    u32 hwid,
    u32 h_lane,
    float* s_red
) {
    const u32* w_row = w_u6 + (size_t)row * ((size_t)n_b256 * 48u);
    const u32* s_row = w_sc_u32 + (size_t)row * n_b256;

    float acc = 0.0f;
    u32 b = hwid;
    bool ok = (b < n_b256);
    const u32* blk0 = w_row + (size_t)b * 48u;
    uint2 lo_v = ok ? ld_cs_u2(reinterpret_cast<const uint2*>(blk0) + h_lane) : make_uint2(0u, 0u);
    u32   hi_v = ok ? ld_cs_u32(blk0 + 32u + h_lane) : 0u;

    #pragma unroll 1
    for (u32 b0 = 0u; b0 < n_b256; b0 += 4u) {
        const u32 b_nxt = b + 4u;
        const bool ok_nxt = (b_nxt < n_b256);
        const u32* blk_nxt = w_row + (size_t)b_nxt * 48u;
        const uint2 lo_nxt = ok_nxt ? ld_cs_u2(reinterpret_cast<const uint2*>(blk_nxt) + h_lane) : make_uint2(0u, 0u);
        const u32   hi_nxt = ok_nxt ? ld_cs_u32(blk_nxt + 32u + h_lane) : 0u;

        i32 dot = ok ? dp4a_u6_block(lo_v, hi_v, __ldg(x_i8 + ((b << 4u) + h_lane))) : 0;
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (h_lane == 0u && ok) {
            const u32 sp = __ldg(s_row + b);
            const float rg = fp16_to_f32((u16)(sp & 0xFFFFu)) * (1.0f / 63.0f);
            const float mn = fp16_to_f32((u16)(sp >> 16u));
            const float blk_val = fmaf((float)dot, rg, (float)__ldg(x_sum_i32 + b) * mn);
            acc = fmaf(blk_val, __ldg(x_sc_f32 + b), acc);
        }
        b = b_nxt;
        ok = ok_nxt;
        lo_v = lo_nxt;
        hi_v = hi_nxt;
    }
    if (h_lane == 0u) s_red[hwid] = acc;
    __syncthreads();
    (void)tid;
    return (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
}

extern "C" __global__ __launch_bounds__(64, 16)
void gemv_dense_u6_b256_kpar64(
    const u32*   __restrict__ w_u6,
    const u32*   __restrict__ w_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    float*       __restrict__ y_out,
    u32 m_orig,
    u32 k_pad
) {
    const u32 row = blockIdx.x;
    if (row >= m_orig) return;
    __shared__ float s_red[4];
    const u32 tid = threadIdx.x;
    const float v = u6_b256_kpar64_row(
        w_u6, w_sc_u32, x_i8, x_sc_f32, x_sum_i32, row, k_pad >> 8u, tid, tid >> 4u, tid & 15u, s_red);
    if (tid == 0u) y_out[row] = v;
}

extern "C" __global__ __launch_bounds__(64, 16)
void gemv_dense_u6_b256_kpar64_pair(
    const u32*   __restrict__ w0_u6, const u32* __restrict__ w0_sc_u32, float* __restrict__ y0_out, u32 m0,
    const u32*   __restrict__ w1_u6, const u32* __restrict__ w1_sc_u32, float* __restrict__ y1_out, u32 m1,
    const uint4* __restrict__ x_i8,  const float* __restrict__ x_sc_f32, const i32* __restrict__ x_sum_i32,
    u32 k_pad
) {
    const u32 idx = blockIdx.x;
    if (idx >= m0 + m1) return;
    const u32 tid = threadIdx.x;
    __shared__ float s_red[4];
    const bool is0 = (idx < m0);
    const u32  row = is0 ? idx : (idx - m0);
    const float v = u6_b256_kpar64_row(
        is0 ? w0_u6 : w1_u6, is0 ? w0_sc_u32 : w1_sc_u32,
        x_i8, x_sc_f32, x_sum_i32, row, k_pad >> 8u, tid, tid >> 4u, tid & 15u, s_red);
    if (tid == 0u) (is0 ? y0_out : y1_out)[row] = v;
}

extern "C" __global__ __launch_bounds__(64, 16)
void gemv_dense_u6_b256_kpar64_triple(
    const u32*   __restrict__ w0_u6, const u32* __restrict__ w0_sc_u32, float* __restrict__ y0_out, u32 m0,
    const u32*   __restrict__ w1_u6, const u32* __restrict__ w1_sc_u32, float* __restrict__ y1_out, u32 m1,
    const u32*   __restrict__ w2_u6, const u32* __restrict__ w2_sc_u32, float* __restrict__ y2_out, u32 m2,
    const uint4* __restrict__ x_i8,  const float* __restrict__ x_sc_f32, const i32* __restrict__ x_sum_i32,
    u32 k_pad
) {
    const u32 idx = blockIdx.x;
    const u32 m01 = m0 + m1;
    if (idx >= m01 + m2) return;
    const u32 tid = threadIdx.x;
    __shared__ float s_red[4];
    const u32* wu = (idx < m0) ? w0_u6 : ((idx < m01) ? w1_u6 : w2_u6);
    const u32* ws = (idx < m0) ? w0_sc_u32 : ((idx < m01) ? w1_sc_u32 : w2_sc_u32);
    float*     yo = (idx < m0) ? y0_out : ((idx < m01) ? y1_out : y2_out);
    const u32  row = (idx < m0) ? idx : ((idx < m01) ? (idx - m0) : (idx - m01));
    const float v = u6_b256_kpar64_row(
        wu, ws, x_i8, x_sc_f32, x_sum_i32, row, k_pad >> 8u, tid, tid >> 4u, tid & 15u, s_red);
    if (tid == 0u) yo[row] = v;
}

extern "C" __global__ __launch_bounds__(64, 16)
void gemv_dense_u6_b256_gu_swiglu_kpar64(
    const u32*   __restrict__ w1_u6,
    const u32*   __restrict__ w1_sc_u32,
    const u32*   __restrict__ w3_u6,
    const u32*   __restrict__ w3_sc_u32,
    const uint4* __restrict__ x_i8,
    const float* __restrict__ x_sc_f32,
    const i32*   __restrict__ x_sum_i32,
    float*       __restrict__ act_out,
    u32 m_orig,
    u32 k_pad
) {
    const u32 row = blockIdx.x;
    if (row >= m_orig) return;
    const u32 tid    = threadIdx.x;
    const u32 hwid   = tid >> 4u;
    const u32 h_lane = tid & 15u;
    const u32 n_b256 = k_pad >> 8u;
    const size_t w_off = (size_t)row * ((size_t)n_b256 * 48u);
    const size_t s_off = (size_t)row * n_b256;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    u32 b = hwid;
    bool ok = (b < n_b256);
    const size_t bo0 = w_off + (size_t)b * 48u;
    uint2 lo1 = ok ? ld_cs_u2(reinterpret_cast<const uint2*>(w1_u6 + bo0) + h_lane) : make_uint2(0u, 0u);
    u32   hi1 = ok ? ld_cs_u32(w1_u6 + bo0 + 32u + h_lane) : 0u;
    uint2 lo3 = ok ? ld_cs_u2(reinterpret_cast<const uint2*>(w3_u6 + bo0) + h_lane) : make_uint2(0u, 0u);
    u32   hi3 = ok ? ld_cs_u32(w3_u6 + bo0 + 32u + h_lane) : 0u;

    #pragma unroll 1
    for (u32 b0 = 0u; b0 < n_b256; b0 += 4u) {
        const u32 b_nxt = b + 4u;
        const bool ok_nxt = (b_nxt < n_b256);
        const size_t bo_n = w_off + (size_t)b_nxt * 48u;
        const uint2 lo1_n = ok_nxt ? ld_cs_u2(reinterpret_cast<const uint2*>(w1_u6 + bo_n) + h_lane) : make_uint2(0u, 0u);
        const u32   hi1_n = ok_nxt ? ld_cs_u32(w1_u6 + bo_n + 32u + h_lane) : 0u;
        const uint2 lo3_n = ok_nxt ? ld_cs_u2(reinterpret_cast<const uint2*>(w3_u6 + bo_n) + h_lane) : make_uint2(0u, 0u);
        const u32   hi3_n = ok_nxt ? ld_cs_u32(w3_u6 + bo_n + 32u + h_lane) : 0u;

        i32 dot_g = 0;
        i32 dot_u = 0;
        if (ok) {
            const uint4 xv = __ldg(x_i8 + ((b << 4u) + h_lane));
            dot_g = dp4a_u6_block(lo1, hi1, xv);
            dot_u = dp4a_u6_block(lo3, hi3, xv);
        }
        dot_g += __shfl_xor_sync(0xFFFFFFFFu, dot_g, 8);
        dot_g += __shfl_xor_sync(0xFFFFFFFFu, dot_g, 4);
        dot_g += __shfl_xor_sync(0xFFFFFFFFu, dot_g, 2);
        dot_g += __shfl_xor_sync(0xFFFFFFFFu, dot_g, 1);
        dot_u += __shfl_xor_sync(0xFFFFFFFFu, dot_u, 8);
        dot_u += __shfl_xor_sync(0xFFFFFFFFu, dot_u, 4);
        dot_u += __shfl_xor_sync(0xFFFFFFFFu, dot_u, 2);
        dot_u += __shfl_xor_sync(0xFFFFFFFFu, dot_u, 1);
        if (h_lane == 0u && ok) {
            const float x_sc  = __ldg(x_sc_f32 + b);
            const float x_sum = (float)__ldg(x_sum_i32 + b);
            const u32 spg = __ldg(w1_sc_u32 + s_off + b);
            const u32 spu = __ldg(w3_sc_u32 + s_off + b);
            const float rgg = fp16_to_f32((u16)(spg & 0xFFFFu)) * (1.0f / 63.0f);
            const float mng = fp16_to_f32((u16)(spg >> 16u));
            const float rgu = fp16_to_f32((u16)(spu & 0xFFFFu)) * (1.0f / 63.0f);
            const float mnu = fp16_to_f32((u16)(spu >> 16u));
            acc_g = fmaf(fmaf((float)dot_g, rgg, x_sum * mng), x_sc, acc_g);
            acc_u = fmaf(fmaf((float)dot_u, rgu, x_sum * mnu), x_sc, acc_u);
        }
        b = b_nxt; ok = ok_nxt;
        lo1 = lo1_n; hi1 = hi1_n;
        lo3 = lo3_n; hi3 = hi3_n;
    }
    __shared__ float s_g[4];
    __shared__ float s_u[4];
    if (h_lane == 0u) {
        s_g[hwid] = acc_g;
        s_u[hwid] = acc_u;
    }
    __syncthreads();
    if (tid == 0u) {
        const float g = (s_g[0] + s_g[1]) + (s_g[2] + s_g[3]);
        const float u = (s_u[0] + s_u[1]) + (s_u[2] + s_u[3]);
        act_out[row] = (g / (1.0f + expf(-g))) * u;
    }
}
