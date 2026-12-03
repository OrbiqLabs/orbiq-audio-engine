// Orbiq Engine — `Q4_KWT_L16` (Weyl-EM 4 KB FP16 LUT) & `RAW FP16` Kernels (`cuda/codec_q4_l16.cu`)
//
// Provides:
//   - `gemv_dense_kwt_q4_l16`:  B=1 dense GEMV (4 KB FP16 Weyl-EM LUT, exact IEEE-754)
//   - `gemm_dense_kwt_q4_l16`:  Multi-column FP32-accumulated register-tiled prefill GEMM (128x8/CTA)
//   - `moe_gu_kwt_q4_l16_dev`:  Zero-sync device-indexed Q4 MoE gate+up+SwiGLU (`q4-studio` ready)
//   - `moe_dn_kwt_q4_l16_dev`:  Zero-sync device-indexed Q4 MoE down+reduce (`q4-studio` ready)
//   - `embed_gather_q4_l16`:    GPU Q4 `embed_tokens` row gather with fused in-register RHT-256 inverse
//   - `embed_gather_fp16`:      GPU RAW FP16 embedding row gather (`audio_decoder.codebook_embeddings`)
//   - `gemv_dense_fp16` / `gemm_dense_fp16`: RAW FP16 dense projections (`router`, audio heads, `q4-studio`)
//
// Header-free, `fast_math = false`, `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`.

#include "common.cuh"

__device__ __forceinline__ void lut_q4_w4a16_word8(
    u32 lo, u32 hi,
    const u16*    __restrict__ s_icdf_h16,
    const float4* __restrict__ x_rot4,
    u32 x4_idx,
    float& a0,
    float& a1
) {
    const float4 xa = __ldg(&x_rot4[x4_idx]);
    const float4 xb = __ldg(&x_rot4[x4_idx + 1u]);
    a0 = fmaf(fp16_to_f32(s_icdf_h16[((shfr32(lo, hi, 28u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]), xa.x, a0);
    a1 = fmaf(fp16_to_f32(s_icdf_h16[((shfr32(lo, hi, 24u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]), xa.y, a1);
    a0 = fmaf(fp16_to_f32(s_icdf_h16[((shfr32(lo, hi, 20u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]), xa.z, a0);
    a1 = fmaf(fp16_to_f32(s_icdf_h16[((lo >> 16u) * 0x9E3779B1u) >> 21u]),                     xa.w, a1);
    a0 = fmaf(fp16_to_f32(s_icdf_h16[(((lo >> 12u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]),         xb.x, a0);
    a1 = fmaf(fp16_to_f32(s_icdf_h16[(((lo >>  8u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]),         xb.y, a1);
    a0 = fmaf(fp16_to_f32(s_icdf_h16[(((lo >>  4u) & 0xFFFFu) * 0x9E3779B1u) >> 21u]),         xb.z, a0);
    a1 = fmaf(fp16_to_f32(s_icdf_h16[((lo & 0xFFFFu) * 0x9E3779B1u) >> 21u]),                  xb.w, a1);
}

__device__ __forceinline__ float lut_q4_w4a16_b256(
    const uint4*  __restrict__ w_tiles,
    size_t tile_idx,
    u32 b,
    u32 lane,
    const u16*    __restrict__ s_icdf_h16,
    const float4* __restrict__ x_rot4,
    u32 xb4,
    bool active
) {
    const uint4* tp = w_tiles + tile_idx * 256u + lane;
    u32 prev = (active && b > 0u) ? (w_tiles[(tile_idx - 1u) * 256u + 224u + lane].w & 0xFFFu) : 0u;
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 1
    for (u32 c = 0u; c < 8u; ++c) {
        const uint4 p = active ? ld_cs_u4(tp + c * 32u) : make_uint4(0u, 0u, 0u, 0u);
        const u32 xc = xb4 + (c << 3u);
        lut_q4_w4a16_word8(p.x, prev, s_icdf_h16, x_rot4, xc + 0u, a0, a1);
        lut_q4_w4a16_word8(p.y, p.x,  s_icdf_h16, x_rot4, xc + 2u, a0, a1);
        lut_q4_w4a16_word8(p.z, p.y,  s_icdf_h16, x_rot4, xc + 4u, a0, a1);
        lut_q4_w4a16_word8(p.w, p.z,  s_icdf_h16, x_rot4, xc + 6u, a0, a1);
        prev = p.w;
    }
    return a0 + a1;
}

__device__ __forceinline__ void lut_q4_word8_n8(
    u32 lo, u32 hi,
    const u16* __restrict__ s_icdf_h16,
    const float s_x[][8],
    u32 k_off,
    float& d0, float& d1, float& d2, float& d3,
    float& d4, float& d5, float& d6, float& d7
) {
    #define Q4_ACC8(TR_EXPR, KIDX) do { \
        const float w = fp16_to_f32(s_icdf_h16[(((TR_EXPR) & 0xFFFFu) * 0x9E3779B1u) >> 21u]); \
        const float* xk = s_x[k_off + (KIDX)]; \
        d0 = fmaf(w, xk[0], d0); d1 = fmaf(w, xk[1], d1); \
        d2 = fmaf(w, xk[2], d2); d3 = fmaf(w, xk[3], d3); \
        d4 = fmaf(w, xk[4], d4); d5 = fmaf(w, xk[5], d5); \
        d6 = fmaf(w, xk[6], d6); d7 = fmaf(w, xk[7], d7); \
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
// 1. Q4_KWT_L16 Dense GEMV (B = 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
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
    __shared__ u16 s_icdf_h16[2048];
    __shared__ float s_red[8][32];
    for (u32 i = threadIdx.x; i < 2048u; i += 256u) s_icdf_h16[i] = icdf_h16[i];
    __syncthreads();

    const u32 wid = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 n_b256 = k_pad >> 8u;
    const u32 mt_cnt = (m_orig + 31u) >> 5u;

    if (split_k == 1u && n_b256 == 2u) {
        const u32 mt = blockIdx.x * 4u + (wid >> 1u);
        const u32 sub = wid & 1u;
        const u32 row = mt * 32u + lane;
        const bool active = (mt < mt_cnt) && (row < m_orig);
        const size_t ti = (size_t)mt * 2u + sub;
        const float dot = lut_q4_w4a16_b256(w_tiles, ti, sub, lane, s_icdf_h16, x_rot4, sub << 6u, active);
        s_red[wid][lane] = active ? (dot * fp16_to_f32(ld_cs_u16(s_fp16 + ti * 32u + lane))) : 0.0f;
        __syncthreads();
        if (sub == 0u && active) y_out[row] = s_red[wid][lane] + s_red[wid + 1u][lane];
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
    for (u32 b = b_start + wid; b < b_end; b += 8u) {
        const size_t ti = (size_t)mt * n_b256 + b;
        const float dot = lut_q4_w4a16_b256(w_tiles, ti, b, lane, s_icdf_h16, x_rot4, b << 6u, active);
        if (active) fsum += dot * fp16_to_f32(ld_cs_u16(s_fp16 + ti * 32u + lane));
    }
    s_red[wid][lane] = fsum;
    __syncthreads();
    if (wid == 0u && active) {
        float val = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) val += s_red[i][lane];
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
    __shared__ float s_x[256][8];

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;

    for (u32 i = tid; i < 2048u; i += 128u) s_icdf_h16[i] = icdf_h16[i];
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
        // Cooperatively load s_x[256][8] (2048 floats = 16 floats/thread)
        #pragma unroll
        for (u32 idx = tid; idx < 2048u; idx += 128u) {
            const u32 t = idx & 7u;
            const u32 k = idx >> 3u;
            const u32 tok = n_base + t;
            s_x[k][t] = (tok < n_tokens) ? x_rot[(size_t)tok * k_pad + ((size_t)b << 8u) + k] : 0.0f;
        }
        __syncthreads();

        if (active) {
            const size_t ti = (size_t)mt * n_b256 + b;
            const uint4* tp = w_tiles + ti * 256u + lane;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

            #pragma unroll 1
            for (u32 c = 0u; c < 8u; ++c) {
                const uint4 p = ld_cs_u4(tp + c * 32u);
                const u32 k0 = c << 5u;
                lut_q4_word8_n8(p.x, prev, s_icdf_h16, s_x, k0 +  0u, d0, d1, d2, d3, d4, d5, d6, d7);
                lut_q4_word8_n8(p.y, p.x,  s_icdf_h16, s_x, k0 +  8u, d0, d1, d2, d3, d4, d5, d6, d7);
                lut_q4_word8_n8(p.z, p.y,  s_icdf_h16, s_x, k0 + 16u, d0, d1, d2, d3, d4, d5, d6, d7);
                lut_q4_word8_n8(p.w, p.z,  s_icdf_h16, s_x, k0 + 24u, d0, d1, d2, d3, d4, d5, d6, d7);
                prev = p.w;
            }
            const float sc = fp16_to_f32(ld_cs_u16(s_fp16 + ti * 32u + lane));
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

// =============================================================================
// 3. Zero-Sync Device-Indexed Q4 MoE Gate+Up+SwiGLU & Down+Reduce (`q4-studio`)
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
    u32 in_dim
) {
    __shared__ u16 s_icdf_h16[2048];
    __shared__ float s_g[8][32];
    __shared__ float s_u[8][32];

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 mt = blockIdx.x, slot = blockIdx.y;
    const u32 total_slots = batch_size * top_k;
    if (slot >= total_slots || mt >= ((inter_stride + 31u) >> 5u)) return;

    const u32 row = mt * 32u + lane;
    const i32 eid = d_topk_ids[slot];
    if (eid < 0) {
        if (wid == 0u && row < inter_stride) h_out[(size_t)slot * inter_stride + row] = 0.0f;
        return;
    }
    const DeviceExpertSlotDev exp = d_layer_table[eid];
    const u32 eff_m = (exp.n_active < inter_stride) ? exp.n_active : inter_stride;
    if (eff_m == 0u || exp.gw == 0ULL || exp.uw == 0ULL || mt * 32u >= eff_m) {
        if (wid == 0u && row < inter_stride) h_out[(size_t)slot * inter_stride + row] = 0.0f;
        return;
    }

    for (u32 i = tid; i < 2048u; i += 256u) s_icdf_h16[i] = icdf_h16[i];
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
        const float dg = lut_q4_w4a16_b256(gw, ti, b, lane, s_icdf_h16, xb4, b << 6u, active);
        const float du = lut_q4_w4a16_b256(uw, ti, b, lane, s_icdf_h16, xb4, b << 6u, active);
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
    u32 inter_stride
) {
    __shared__ u16 s_icdf_h16[2048];
    __shared__ float s_red[8][32];
    for (u32 i = threadIdx.x; i < 2048u; i += 256u) s_icdf_h16[i] = icdf_h16[i];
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
        if (eid < 0) continue;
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
            const float dot = lut_q4_w4a16_b256(dw, ti, b, lane, s_icdf_h16, h_e, b << 6u, active);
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

extern "C" __global__ __launch_bounds__(128, 4)
void gemv_dense_fp16(
    const u16*   __restrict__ w_fp16,
    const float* __restrict__ x_f32,
    float*       __restrict__ y_out,
    u32 m_orig,
    u32 k_dim
) {
    const u32 wid = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * 4u + wid;
    if (row >= m_orig) return;

    const u16* wr = w_fp16 + (size_t)row * k_dim;
    float acc = 0.0f;
    if ((k_dim & 7u) == 0u) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(x_f32);
        const u32 k8 = k_dim >> 3u;
        for (u32 i = lane; i < k8; i += 32u) {
            const uint4 vw = ld_cs_u4(wr4 + i);
            const float4 x0 = x4[i * 2u + 0u];
            const float4 x1 = x4[i * 2u + 1u];
            acc = fmaf(fp16_to_f32((u16)(vw.x & 0xFFFFu)), x0.x, acc);
            acc = fmaf(fp16_to_f32((u16)(vw.x >> 16u)),    x0.y, acc);
            acc = fmaf(fp16_to_f32((u16)(vw.y & 0xFFFFu)), x0.z, acc);
            acc = fmaf(fp16_to_f32((u16)(vw.y >> 16u)),    x0.w, acc);
            acc = fmaf(fp16_to_f32((u16)(vw.z & 0xFFFFu)), x1.x, acc);
            acc = fmaf(fp16_to_f32((u16)(vw.z >> 16u)),    x1.y, acc);
            acc = fmaf(fp16_to_f32((u16)(vw.w & 0xFFFFu)), x1.z, acc);
            acc = fmaf(fp16_to_f32((u16)(vw.w >> 16u)),    x1.w, acc);
        }
    } else {
        for (u32 i = lane; i < k_dim; i += 32u) {
            acc = fmaf(fp16_to_f32(wr[i]), x_f32[i], acc);
        }
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0u) y_out[row] = acc;
}

// Grid: (ceil(M / 32), ceil(N / 8), 1), Block: (128, 1, 1) -> 4 warps = 32 rows x 8 tokens
extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_fp16(
    const u16*   __restrict__ w_fp16,
    const float* __restrict__ x_f32, // [N, K]
    float*       __restrict__ y_out, // [N, M]
    u32 n_tokens,
    u32 m_orig,
    u32 k_dim
) {
    __shared__ float s_x[64][8];
    const u32 tid = threadIdx.x;
    const u32 row = blockIdx.x * 128u + tid;
    const u32 n_base = blockIdx.y * 8u;
    const bool active = (row < m_orig);
    const u16* wr = active ? (w_fp16 + (size_t)row * k_dim) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    for (u32 k0 = 0u; k0 < k_dim; k0 += 64u) {
        const u32 tile_k = min(64u, k_dim - k0);
        for (u32 idx = tid; idx < 512u; idx += 128u) {
            const u32 t = idx & 7u;
            const u32 k = idx >> 3u;
            const u32 tok = n_base + t;
            s_x[k][t] = (tok < n_tokens && k < tile_k) ? x_f32[(size_t)tok * k_dim + k0 + k] : 0.0f;
        }
        __syncthreads();

        if (active) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
            for (u32 k = 0u; k < tile_k; ++k) {
                const float w = fp16_to_f32(wr[k0 + k]);
                t0 = fmaf(w, s_x[k][0], t0); t1 = fmaf(w, s_x[k][1], t1);
                t2 = fmaf(w, s_x[k][2], t2); t3 = fmaf(w, s_x[k][3], t3);
                t4 = fmaf(w, s_x[k][4], t4); t5 = fmaf(w, s_x[k][5], t5);
                t6 = fmaf(w, s_x[k][6], t6); t7 = fmaf(w, s_x[k][7], t7);
            }
            d0 += t0; d1 += t1; d2 += t2; d3 += t3;
            d4 += t4; d5 += t5; d6 += t6; d7 += t7;
        }
        __syncthreads();
    }

    if (active) {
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
