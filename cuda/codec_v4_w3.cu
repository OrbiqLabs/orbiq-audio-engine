// Orbiq Engine — `Q2_KWT_V4_W3` Release Codec Kernels (`cuda/codec_v4_w3.cu`)
//
// Supports all `S in {64, 256, 512, 1024}` (`q2-fast` uses `S1024`: `tr_mask=32767`, `w_shift=5`):
//   - `gemv_dense_v4_w3`:     B=1 dense GEMV (4 KB NZ u32 LUT, 2-op carry-free negation, dp4a)
//   - `gemm_dense_v4_w3`:     Multi-column batched prefill GEMM (128 rows x 8 tokens/CTA, 8x weight reuse)
//   - `moe_gu_v4_w3_dev`:     Zero-sync device-indexed MoE gate+up+SwiGLU (compacted `n_active`, safe `n_active==0`)
//   - `moe_dn_v4_w3_dev`:     Zero-sync device-indexed MoE down+reduce (per-expert `down_padded_k`, safe `n_active==0`)
//
// Header-free, `fast_math = false`, `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`.

#include "common.cuh"

__device__ __forceinline__ i32 eval_v4_w3_step(
    u32 tr, u32 h3, const u32* s_lut, i32 x_reg, i32 acc, u32 w_shift
) {
    const u32 li = ((tr * 20251u) >> w_shift) & 1023u;
    const u32 m4 = (0x935F6CA0u >> (h3 << 2u)) & 15u;
    return dp4a_s8s8(negate_i8x4_fast(s_lut[li], m4), x_reg, acc);
}

__device__ __forceinline__ i32 decode_v4_w3_w4(
    u32 tr, u32 h3, const u32* s_lut, u32 w_shift
) {
    const u32 li = ((tr * 20251u) >> w_shift) & 1023u;
    const u32 m4 = (0x935F6CA0u >> (h3 << 2u)) & 15u;
    return negate_i8x4_fast(s_lut[li], m4);
}

__device__ __forceinline__ i32 kwt_v4_w3_chunk32(
    u32 t0, u32 t1, u32 t2, u32 t3, u32 t4, u32 t_prev,
    u32 s0, u32 s1, u32 s2,
    const u32* s_lut, const i32* x32, i32 acc, u32 tr_mask, u32 w_shift
) {
    #define V4C(J, LO, HI, SH, SLO, SHI, SSH) \
        acc = eval_v4_w3_step(shfr32((LO), (HI), (SH)) & tr_mask, shfr32((SLO), (SHI), (SSH)) & 7u, s_lut, x32[(J)], acc, w_shift);
    V4C( 0, t4, t_prev, 27u, s0, s1,  0u);
    V4C( 1, t4, t_prev, 22u, s0, s1,  3u);
    V4C( 2, t4, t_prev, 17u, s0, s1,  6u);
    V4C( 3, t4, t_prev, 12u, s0, s1,  9u);
    V4C( 4, t4, t_prev,  7u, s0, s1, 12u);
    V4C( 5, t4, t_prev,  2u, s0, s1, 15u);
    V4C( 6, t3, t4,     29u, s0, s1, 18u);
    V4C( 7, t3, t4,     24u, s0, s1, 21u);
    V4C( 8, t3, t4,     19u, s0, s1, 24u);
    V4C( 9, t3, t4,     14u, s0, s1, 27u);
    V4C(10, t3, t4,      9u, s0, s1, 30u);
    V4C(11, t3, t4,      4u, s1, s2,  1u);
    V4C(12, t2, t3,     31u, s1, s2,  4u);
    V4C(13, t2, t3,     26u, s1, s2,  7u);
    V4C(14, t2, t3,     21u, s1, s2, 10u);
    V4C(15, t2, t3,     16u, s1, s2, 13u);
    V4C(16, t2, t3,     11u, s1, s2, 16u);
    V4C(17, t2, t3,      6u, s1, s2, 19u);
    V4C(18, t2, t3,      1u, s1, s2, 22u);
    V4C(19, t1, t2,     28u, s1, s2, 25u);
    V4C(20, t1, t2,     23u, s1, s2, 28u);
    V4C(21, t1, t2,     18u, s1, s2, 31u);
    V4C(22, t1, t2,     13u, s2, 0u,  2u);
    V4C(23, t1, t2,      8u, s2, 0u,  5u);
    V4C(24, t1, t2,      3u, s2, 0u,  8u);
    V4C(25, t0, t1,     30u, s2, 0u, 11u);
    V4C(26, t0, t1,     25u, s2, 0u, 14u);
    V4C(27, t0, t1,     20u, s2, 0u, 17u);
    V4C(28, t0, t1,     15u, s2, 0u, 20u);
    V4C(29, t0, t1,     10u, s2, 0u, 23u);
    V4C(30, t0, t1,      5u, s2, 0u, 26u);
    acc = eval_v4_w3_step(t0 & tr_mask, (s2 >> 29u) & 7u, s_lut, x32[31], acc, w_shift);
    #undef V4C
    return acc;
}

// Multi-column 8-token decode-once helper for batched prefill GEMM
__device__ __forceinline__ void kwt_v4_w3_chunk32_n8(
    u32 t0, u32 t1, u32 t2, u32 t3, u32 t4, u32 t_prev,
    u32 s0, u32 s1, u32 s2,
    const u32* s_lut,
    const i32 s_x[][8],
    u32 j_off,
    u32 tr_mask, u32 w_shift,
    i32& a0, i32& a1, i32& a2, i32& a3,
    i32& a4, i32& a5, i32& a6, i32& a7
) {
    #define V4C8(J, LO, HI, SH, SLO, SHI, SSH) do { \
        const i32 w = decode_v4_w3_w4(shfr32((LO), (HI), (SH)) & tr_mask, shfr32((SLO), (SHI), (SSH)) & 7u, s_lut, w_shift); \
        const i32* xj = s_x[j_off + (J)]; \
        a0 = dp4a_s8s8(w, xj[0], a0); a1 = dp4a_s8s8(w, xj[1], a1); \
        a2 = dp4a_s8s8(w, xj[2], a2); a3 = dp4a_s8s8(w, xj[3], a3); \
        a4 = dp4a_s8s8(w, xj[4], a4); a5 = dp4a_s8s8(w, xj[5], a5); \
        a6 = dp4a_s8s8(w, xj[6], a6); a7 = dp4a_s8s8(w, xj[7], a7); \
    } while (0)
    V4C8( 0, t4, t_prev, 27u, s0, s1,  0u);
    V4C8( 1, t4, t_prev, 22u, s0, s1,  3u);
    V4C8( 2, t4, t_prev, 17u, s0, s1,  6u);
    V4C8( 3, t4, t_prev, 12u, s0, s1,  9u);
    V4C8( 4, t4, t_prev,  7u, s0, s1, 12u);
    V4C8( 5, t4, t_prev,  2u, s0, s1, 15u);
    V4C8( 6, t3, t4,     29u, s0, s1, 18u);
    V4C8( 7, t3, t4,     24u, s0, s1, 21u);
    V4C8( 8, t3, t4,     19u, s0, s1, 24u);
    V4C8( 9, t3, t4,     14u, s0, s1, 27u);
    V4C8(10, t3, t4,      9u, s0, s1, 30u);
    V4C8(11, t3, t4,      4u, s1, s2,  1u);
    V4C8(12, t2, t3,     31u, s1, s2,  4u);
    V4C8(13, t2, t3,     26u, s1, s2,  7u);
    V4C8(14, t2, t3,     21u, s1, s2, 10u);
    V4C8(15, t2, t3,     16u, s1, s2, 13u);
    V4C8(16, t2, t3,     11u, s1, s2, 16u);
    V4C8(17, t2, t3,      6u, s1, s2, 19u);
    V4C8(18, t2, t3,      1u, s1, s2, 22u);
    V4C8(19, t1, t2,     28u, s1, s2, 25u);
    V4C8(20, t1, t2,     23u, s1, s2, 28u);
    V4C8(21, t1, t2,     18u, s1, s2, 31u);
    V4C8(22, t1, t2,     13u, s2, 0u,  2u);
    V4C8(23, t1, t2,      8u, s2, 0u,  5u);
    V4C8(24, t1, t2,      3u, s2, 0u,  8u);
    V4C8(25, t0, t1,     30u, s2, 0u, 11u);
    V4C8(26, t0, t1,     25u, s2, 0u, 14u);
    V4C8(27, t0, t1,     20u, s2, 0u, 17u);
    V4C8(28, t0, t1,     15u, s2, 0u, 20u);
    V4C8(29, t0, t1,     10u, s2, 0u, 23u);
    V4C8(30, t0, t1,      5u, s2, 0u, 26u);
    {
        const i32 w = decode_v4_w3_w4(t0 & tr_mask, (s2 >> 29u) & 7u, s_lut, w_shift);
        const i32* xj = s_x[j_off + 31u];
        a0 = dp4a_s8s8(w, xj[0], a0); a1 = dp4a_s8s8(w, xj[1], a1);
        a2 = dp4a_s8s8(w, xj[2], a2); a3 = dp4a_s8s8(w, xj[3], a3);
        a4 = dp4a_s8s8(w, xj[4], a4); a5 = dp4a_s8s8(w, xj[5], a5);
        a6 = dp4a_s8s8(w, xj[6], a6); a7 = dp4a_s8s8(w, xj[7], a7);
    }
    #undef V4C8
}

// =============================================================================
// 1. Dense GEMV (B = 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void gemv_dense_v4_w3(
    const uint4* __restrict__ w_in,
    const u16*   __restrict__ sc_in,
    const u32*   __restrict__ lut_u32,
    const i32*   __restrict__ x_i8,
    const float* __restrict__ x_sc,
    float*       __restrict__ y_out,
    u32 m_orig,
    u32 k_pad,
    float gamma,
    u32 tr_mask,
    u32 w_shift
) {
    __shared__ u32 s_lut[1024];
    __shared__ i32 s_x[8][64];
    __shared__ float s_red[8][32];

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    for (u32 i = tid; i < 1024u; i += 256u) s_lut[i] = lut_u32[i];
    __syncthreads();

    const u32 mt = blockIdx.x, n_b256 = k_pad >> 8u;
    if (mt >= ((m_orig + 31u) >> 5u)) return;
    const u32 row = mt * 32u + lane;
    const bool active = (row < m_orig);

    float acc = 0.0f;
    for (u32 b = wid; b < n_b256; b += 8u) {
        s_x[wid][lane]       = x_i8[(b << 6u) + lane];
        s_x[wid][32u + lane] = x_i8[(b << 6u) + 32u + lane];
        __syncwarp();
        const size_t tile_idx = (size_t)mt * n_b256 + b;
        const i32* xb = s_x[wid];
        const u32 pv = (active && b > 0u) ? w_in[(tile_idx - 1u) * 128u + 64u + lane].x : 0u;
        const uint4 p0 = active ? ld_cs_u4(w_in + tile_idx * 128u +  0u + lane) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 p1 = active ? ld_cs_u4(w_in + tile_idx * 128u + 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
        i32 vi = kwt_v4_w3_chunk32(p0.x, p0.y, p0.z, p0.w, p1.x, pv, p1.y, p1.z, p1.w, s_lut, xb, 0, tr_mask, w_shift);
        const uint4 p2 = active ? ld_cs_u4(w_in + tile_idx * 128u + 64u + lane) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 p3 = active ? ld_cs_u4(w_in + tile_idx * 128u + 96u + lane) : make_uint4(0u, 0u, 0u, 0u);
        vi = kwt_v4_w3_chunk32(p2.x, p2.y, p2.z, p2.w, p3.x, p0.x, p3.y, p3.z, p3.w, s_lut, xb + 32, vi, tr_mask, w_shift);
        if (active) acc += (float)vi * x_sc[b];
    }

    s_red[wid][lane] = acc;
    __syncthreads();
    if (wid == 0u && active) {
        y_out[row] = ((s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane])
                    + (s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane]))
                   * (gamma * fp16_to_f32(ld_cs_u16(sc_in + row)));
    }
}

// =============================================================================
// 2. Multi-Column Batched Prefill GEMM (`N >= 1`, 128 rows x 8 tokens/CTA)
//    Grid: (ceil(M / 128), ceil(N / 8), 1), Block: (128, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_v4_w3(
    const uint4* __restrict__ w_in,
    const u16*   __restrict__ sc_in,
    const u32*   __restrict__ lut_u32,
    const i32*   __restrict__ x_i8,  // [N, K/4]
    const float* __restrict__ x_sc,  // [N, K/256]
    float*       __restrict__ y_out, // [N, M]
    u32 n_tokens,
    u32 m_orig,
    u32 k_pad,
    float gamma,
    u32 tr_mask,
    u32 w_shift
) {
    __shared__ u32   s_lut[1024];
    __shared__ i32   s_x[64][8];
    __shared__ float s_xsc[8];

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;

    for (u32 i = tid; i < 1024u; i += 128u) s_lut[i] = lut_u32[i];
    __syncthreads();

    const u32 mt = blockIdx.x * 4u + wid;
    const u32 n_base = blockIdx.y * 8u;
    const u32 row = mt * 32u + lane;
    const bool active = (row < m_orig);
    const u32 n_b256 = k_pad >> 8u;
    const size_t x_row_stride = (size_t)(k_pad >> 2u);

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
    u32 prev_w = 0u;

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
        // Cooperatively load s_x[64][8] (512 i32s = 4 loads/thread) and s_xsc[8]
        #pragma unroll
        for (u32 idx = tid; idx < 512u; idx += 128u) {
            const u32 t = idx & 7u;
            const u32 j = idx >> 3u;
            const u32 tok = n_base + t;
            s_x[j][t] = (tok < n_tokens) ? x_i8[(size_t)tok * x_row_stride + ((size_t)b << 6u) + j] : 0;
        }
        if (tid < 8u) {
            const u32 tok = n_base + tid;
            s_xsc[tid] = (tok < n_tokens) ? x_sc[(size_t)tok * n_b256 + b] : 0.0f;
        }
        __syncthreads();

        if (active) {
            const size_t tile_idx = (size_t)mt * n_b256 + b;
            i32 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
            const uint4 p0 = ld_cs_u4(w_in + tile_idx * 128u +  0u + lane);
            const uint4 p1 = ld_cs_u4(w_in + tile_idx * 128u + 32u + lane);
            kwt_v4_w3_chunk32_n8(
                p0.x, p0.y, p0.z, p0.w, p1.x, prev_w, p1.y, p1.z, p1.w,
                s_lut, s_x, 0u, tr_mask, w_shift, a0, a1, a2, a3, a4, a5, a6, a7
            );
            const uint4 p2 = ld_cs_u4(w_in + tile_idx * 128u + 64u + lane);
            const uint4 p3 = ld_cs_u4(w_in + tile_idx * 128u + 96u + lane);
            kwt_v4_w3_chunk32_n8(
                p2.x, p2.y, p2.z, p2.w, p3.x, p0.x, p3.y, p3.z, p3.w,
                s_lut, s_x, 32u, tr_mask, w_shift, a0, a1, a2, a3, a4, a5, a6, a7
            );
            prev_w = p2.x;

            f0 += (float)a0 * s_xsc[0]; f1 += (float)a1 * s_xsc[1];
            f2 += (float)a2 * s_xsc[2]; f3 += (float)a3 * s_xsc[3];
            f4 += (float)a4 * s_xsc[4]; f5 += (float)a5 * s_xsc[5];
            f6 += (float)a6 * s_xsc[6]; f7 += (float)a7 * s_xsc[7];
        }
        __syncthreads();
    }

    if (active) {
        const float sc_r = gamma * fp16_to_f32(ld_cs_u16(sc_in + row));
        if (n_base + 0u < n_tokens) y_out[(size_t)(n_base + 0u) * m_orig + row] = f0 * sc_r;
        if (n_base + 1u < n_tokens) y_out[(size_t)(n_base + 1u) * m_orig + row] = f1 * sc_r;
        if (n_base + 2u < n_tokens) y_out[(size_t)(n_base + 2u) * m_orig + row] = f2 * sc_r;
        if (n_base + 3u < n_tokens) y_out[(size_t)(n_base + 3u) * m_orig + row] = f3 * sc_r;
        if (n_base + 4u < n_tokens) y_out[(size_t)(n_base + 4u) * m_orig + row] = f4 * sc_r;
        if (n_base + 5u < n_tokens) y_out[(size_t)(n_base + 5u) * m_orig + row] = f5 * sc_r;
        if (n_base + 6u < n_tokens) y_out[(size_t)(n_base + 6u) * m_orig + row] = f6 * sc_r;
        if (n_base + 7u < n_tokens) y_out[(size_t)(n_base + 7u) * m_orig + row] = f7 * sc_r;
    }
}

// =============================================================================
// 3. Zero-Sync Device-Indexed MoE Gate+Up+SwiGLU (Compacted L0 & `n_active==0`)
//    Grid: (ceil(inter_stride / 32), batch_size * top_k, 1), Block: (256, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void moe_gu_v4_w3_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const u32*                 __restrict__ lut_u32,
    const i32*                 __restrict__ x_i8,
    const float*               __restrict__ x_sc,
    float*                     __restrict__ h_out,
    u32 batch_size,
    u32 top_k,
    u32 inter_stride,
    u32 in_dim,
    float gamma,
    u32 tr_mask,
    u32 w_shift
) {
    __shared__ u32 s_lut[1024];
    __shared__ i32 s_x[8][64];
    __shared__ float s_rg[8][32], s_ru[8][32];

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

    for (u32 i = tid; i < 1024u; i += 256u) s_lut[i] = lut_u32[i];
    __syncthreads();

    const bool active = (row < eff_m);
    const u32 n_b256 = in_dim >> 8u;
    const u32 b_idx = slot / top_k;
    const i32*   xb_i8 = x_i8 + (size_t)b_idx * (in_dim >> 2u);
    const float* xb_sc = x_sc + (size_t)b_idx * n_b256;

    float gsum = 0.0f, usum = 0.0f;
    #pragma unroll 1
    for (u32 b = wid; b < n_b256; b += 8u) {
        s_x[wid][lane]       = xb_i8[(b << 6u) + lane];
        s_x[wid][32u + lane] = xb_i8[(b << 6u) + 32u + lane];
        __syncwarp();

        const size_t tile_idx = (size_t)mt * n_b256 + b;
        const i32* xb = s_x[wid];
        i32 gi = 0, ui = 0;
        #pragma unroll 1
        for (u32 mat = 0u; mat < 2u; ++mat) {
            const uint4* wp = reinterpret_cast<const uint4*>(mat == 0u ? exp.gw : exp.uw);
            const u32 pv = (active && b > 0u) ? wp[(tile_idx - 1u) * 128u + 64u + lane].x : 0u;
            const uint4 p0 = active ? ld_cs_u4(wp + tile_idx * 128u +  0u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 p1 = active ? ld_cs_u4(wp + tile_idx * 128u + 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            i32 acc = kwt_v4_w3_chunk32(p0.x, p0.y, p0.z, p0.w, p1.x, pv, p1.y, p1.z, p1.w, s_lut, xb, 0, tr_mask, w_shift);
            const uint4 p2 = active ? ld_cs_u4(wp + tile_idx * 128u + 64u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 p3 = active ? ld_cs_u4(wp + tile_idx * 128u + 96u + lane) : make_uint4(0u, 0u, 0u, 0u);
            acc = kwt_v4_w3_chunk32(p2.x, p2.y, p2.z, p2.w, p3.x, p0.x, p3.y, p3.z, p3.w, s_lut, xb + 32, acc, tr_mask, w_shift);
            if (mat == 0u) gi = acc;
            else           ui = acc;
        }
        if (active) {
            const float xscb = xb_sc[b];
            gsum += (float)gi * xscb;
            usum += (float)ui * xscb;
        }
    }

    s_rg[wid][lane] = gsum;
    s_ru[wid][lane] = usum;
    __syncthreads();
    if (wid == 0u && row < inter_stride) {
        if (active) {
            const u16* gs = reinterpret_cast<const u16*>(exp.gs);
            const u16* us = reinterpret_cast<const u16*>(exp.us);
            const float gs_r = fp16_to_f32(ld_cs_u16(gs + row));
            const float us_r = fp16_to_f32(ld_cs_u16(us + row));
            const float gf = ((s_rg[0][lane] + s_rg[1][lane]) + (s_rg[2][lane] + s_rg[3][lane])
                            + (s_rg[4][lane] + s_rg[5][lane]) + (s_rg[6][lane] + s_rg[7][lane])) * (gamma * gs_r);
            const float uf = ((s_ru[0][lane] + s_ru[1][lane]) + (s_ru[2][lane] + s_ru[3][lane])
                            + (s_ru[4][lane] + s_ru[5][lane]) + (s_ru[6][lane] + s_ru[7][lane])) * (gamma * us_r);
            h_out[(size_t)slot * inter_stride + row] = (gf / (1.0f + expf(-gf))) * uf;
        } else {
            h_out[(size_t)slot * inter_stride + row] = 0.0f;
        }
    }
}

// =============================================================================
// 4. Zero-Sync Device-Indexed MoE Down-Proj + Weighted Top-K Reduction
//    Grid: (ceil(out_dim / 32), batch_size, 1), Block: (256, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void moe_dn_v4_w3_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ d_topk_w,
    const u32*                 __restrict__ lut_u32,
    const i32*                 __restrict__ h_i8,
    const float*               __restrict__ h_sc,
    float*                     __restrict__ y_out,
    u32 batch_size,
    u32 top_k,
    u32 out_dim,
    u32 inter_stride,
    float gamma,
    u32 tr_mask,
    u32 w_shift
) {
    __shared__ u32 s_lut[1024];
    __shared__ i32 s_h[8][64];
    __shared__ float s_red[8][32];

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    for (u32 i = tid; i < 1024u; i += 256u) s_lut[i] = lut_u32[i];
    __syncthreads();

    const u32 mt = blockIdx.x, b_idx = blockIdx.y;
    if (b_idx >= batch_size || mt >= ((out_dim + 31u) >> 5u)) return;
    const u32 row = mt * 32u + lane;
    const bool active = (row < out_dim);
    const u32 n_b_stride = inter_stride >> 8u;

    float y_acc = 0.0f;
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
        const float w_exp = d_topk_w[slot] * gamma * (active ? fp16_to_f32(ld_cs_u16(ds + row)) : 0.0f);
        const i32*   ha_i8 = h_i8 + (size_t)slot * (inter_stride >> 2u);
        const float* ha_sc = h_sc + (size_t)slot * n_b_stride;

        u32 prev_w = 0u;
        for (u32 b = 0u; b < n_b256; ++b) {
            s_h[wid][lane]       = ha_i8[(b << 6u) + lane];
            s_h[wid][32u + lane] = ha_i8[(b << 6u) + 32u + lane];
            __syncwarp();
            const size_t tile_idx = (size_t)mt * n_b256 + b;
            const i32* xb = s_h[wid];
            const uint4 p0 = active ? ld_cs_u4(dw + tile_idx * 128u +  0u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 p1 = active ? ld_cs_u4(dw + tile_idx * 128u + 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            i32 vi = kwt_v4_w3_chunk32(p0.x, p0.y, p0.z, p0.w, p1.x, prev_w, p1.y, p1.z, p1.w, s_lut, xb, 0, tr_mask, w_shift);
            const uint4 p2 = active ? ld_cs_u4(dw + tile_idx * 128u + 64u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 p3 = active ? ld_cs_u4(dw + tile_idx * 128u + 96u + lane) : make_uint4(0u, 0u, 0u, 0u);
            vi = kwt_v4_w3_chunk32(p2.x, p2.y, p2.z, p2.w, p3.x, p0.x, p3.y, p3.z, p3.w, s_lut, xb + 32, vi, tr_mask, w_shift);
            prev_w = p2.x;
            if (active) y_acc += ((float)vi * ha_sc[b]) * w_exp;
        }
    }

    s_red[wid][lane] = y_acc;
    __syncthreads();
    if (wid == 0u && active) {
        y_out[(size_t)b_idx * out_dim + row] =
            (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane])
          + (s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane]);
    }
}
