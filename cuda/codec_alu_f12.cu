// Orbiq Engine — `Q2_IHT_F12` 0-SMEM Irwin-Hall Trellis Codec (`cuda/codec_alu_f12.cu`)
//
// Zero shared-memory LUT, coprime XOR-fold F12 + 1-MAD-shr13 SWAR ALU (`dp4a.u32.s32`
// with exact per-block `sum_x` delayed-bias cancellation):
//   - Fast specialized `Q2_IHT_F12:L16_FSH5` (`OQ2_M`, bias=30)
//   - Parameterized generic `Q2_IHT_F12` kernels for L=14/15 or alternate coprime fold shifts
//   - Multi-column batched prefill GEMM (128 rows x 8 tokens/CTA, 8x weight reuse)
//   - Zero-sync device-indexed MoE (`d_layer_table`, compacted L0 `n_active`, safe `n_active==0`)
//
// Header-free, `fast_math = false`, `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`.

#include "common.cuh"

__device__ __forceinline__ i32 compute_block_sum_warp(i32 v0, i32 v1) {
    i32 lsum = dp4a_u8s8(0x01010101u, v0, dp4a_u8s8(0x01010101u, v1, 0));
    return warp_reduce_sum_i32_xor(lsum);
}

__device__ __forceinline__ u32 decode_alu_f12_w4(u32 lo, u32 hi, u32 bi0, u32 bi1) {
    const u32 u0 = (bi0 > 16u) ? shfr32(lo, hi, bi0) : (lo >> bi0);
    const u32 u1 = (bi1 > 16u) ? shfr32(lo, hi, bi1) : (lo >> bi1);
    const u32 f0 = (u0 ^ ((u0 >> 5u) & 0x7F8u)) & 4095u;
    const u32 f1 = (u1 ^ ((u1 >> 5u) & 0x7F8u)) & 4095u;
    u32 h0 = f0 * 0x27D4EB2Du; h0 ^= (h0 >> 13u);
    u32 h1 = f1 * 0x27D4EB2Du; h1 ^= (h1 >> 13u);
    const u32 plo = prmt_b32(h0, h1, 0x5410u), phi = prmt_b32(h0, h1, 0x7632u);
    return ((plo & 0x0F0F0F0Fu) + (phi & 0x0F0F0F0Fu))
         + (((plo >> 4u) & 0x0F0F0F0Fu) + ((phi >> 4u) & 0x0F0F0F0Fu));
}

__device__ __forceinline__ u32 decode_alu_generic_w4(
    u32 lo, u32 hi, u32 bi0, u32 bi1,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4
) {
    u32 t0 = ext16(lo, hi, bi0) & tr_mask;
    u32 t1 = ext16(lo, hi, bi1) & tr_mask;
    if (use_f12) {
        t0 = (t0 ^ ((t0 >> fold_sh) & 0xFF8u)) & 4095u;
        t1 = (t1 ^ ((t1 >> fold_sh) & 0xFF8u)) & 4095u;
    }
    u32 h0 = t0 * 0x27D4EB2Du; h0 ^= (h0 >> 13u);
    u32 h1 = t1 * 0x27D4EB2Du; h1 ^= (h1 >> 13u);
    const u32 plo = prmt_b32(h0, h1, 0x5410u), phi = prmt_b32(h0, h1, 0x7632u);
    return is_ih4
        ? (((plo & 0x0F0F0F0Fu) + (phi & 0x0F0F0F0Fu)) + (((plo >> 4u) & 0x0F0F0F0Fu) + ((phi >> 4u) & 0x0F0F0F0Fu)))
        : ((plo & 0x3F3F3F3Fu) + (phi & 0x3F3F3F3Fu));
}

__device__ __forceinline__ i32 alu_1mad_f12_ih4_w4(
    u32 lo, u32 hi, i32 x0, i32 x1, i32 x2, i32 x3, i32 acc
) {
    const i32 xs[4] = {x0, x1, x2, x3};
    #pragma unroll
    for (u32 p = 0u; p < 4u; ++p) {
        const u32 bi0 = (7u - (p << 1u)) << 2u, bi1 = bi0 - 4u;
        acc = dp4a_u8s8(decode_alu_f12_w4(lo, hi, bi0, bi1), xs[p], acc);
    }
    return acc;
}

__device__ __forceinline__ i32 alu_generic_w4(
    u32 lo, u32 hi, i32 x0, i32 x1, i32 x2, i32 x3, i32 acc,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4
) {
    const i32 xs[4] = {x0, x1, x2, x3};
    #pragma unroll
    for (u32 p = 0u; p < 4u; ++p) {
        const u32 bi0 = (7u - (p << 1u)) << 2u, bi1 = bi0 - 4u;
        acc = dp4a_u8s8(decode_alu_generic_w4(lo, hi, bi0, bi1, tr_mask, fold_sh, use_f12, is_ih4), xs[p], acc);
    }
    return acc;
}

__device__ __forceinline__ void alu_f12_word_n8(
    u32 lo, u32 hi, const i32 s_x[][8], u32 j_off,
    i32& a0, i32& a1, i32& a2, i32& a3,
    i32& a4, i32& a5, i32& a6, i32& a7
) {
    #pragma unroll
    for (u32 p = 0u; p < 4u; ++p) {
        const u32 bi0 = (7u - (p << 1u)) << 2u, bi1 = bi0 - 4u;
        const u32 s = decode_alu_f12_w4(lo, hi, bi0, bi1);
        const i32* xj = s_x[j_off + p];
        a0 = dp4a_u8s8(s, xj[0], a0); a1 = dp4a_u8s8(s, xj[1], a1);
        a2 = dp4a_u8s8(s, xj[2], a2); a3 = dp4a_u8s8(s, xj[3], a3);
        a4 = dp4a_u8s8(s, xj[4], a4); a5 = dp4a_u8s8(s, xj[5], a5);
        a6 = dp4a_u8s8(s, xj[6], a6); a7 = dp4a_u8s8(s, xj[7], a7);
    }
}

__device__ __forceinline__ void alu_generic_word_n8(
    u32 lo, u32 hi, const i32 s_x[][8], u32 j_off,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4,
    i32& a0, i32& a1, i32& a2, i32& a3,
    i32& a4, i32& a5, i32& a6, i32& a7
) {
    #pragma unroll
    for (u32 p = 0u; p < 4u; ++p) {
        const u32 bi0 = (7u - (p << 1u)) << 2u, bi1 = bi0 - 4u;
        const u32 s = decode_alu_generic_w4(lo, hi, bi0, bi1, tr_mask, fold_sh, use_f12, is_ih4);
        const i32* xj = s_x[j_off + p];
        a0 = dp4a_u8s8(s, xj[0], a0); a1 = dp4a_u8s8(s, xj[1], a1);
        a2 = dp4a_u8s8(s, xj[2], a2); a3 = dp4a_u8s8(s, xj[3], a3);
        a4 = dp4a_u8s8(s, xj[4], a4); a5 = dp4a_u8s8(s, xj[5], a5);
        a6 = dp4a_u8s8(s, xj[6], a6); a7 = dp4a_u8s8(s, xj[7], a7);
    }
}

// =============================================================================
// 1. Fast Specialized `Q2_IHT_F12:L16_FSH5` Kernels
// =============================================================================
#define DEF_ALU_SPEC_DEV(SUFFIX, WFN, BIAS_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) \
void gemv_dense_##SUFFIX( \
    const uint4* __restrict__ w_in, \
    const u16*   __restrict__ sc_in, \
    const i32*   __restrict__ x_i8, \
    const float* __restrict__ x_sc, \
    const i32*   __restrict__ x_sum, \
    float*       __restrict__ y_out, \
    u32 m_orig, \
    u32 k_pad, \
    float gamma \
) { \
    __shared__ i32 s_x[8][64]; \
    __shared__ float s_red[8][32]; \
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u; \
    const u32 mt = blockIdx.x, n_b256 = k_pad >> 8u; \
    if (mt >= ((m_orig + 31u) >> 5u)) return; \
    const u32 row = mt * 32u + lane; \
    const bool active = (row < m_orig); \
    float acc = 0.0f; \
    for (u32 b = wid; b < n_b256; b += 8u) { \
        const i32 v0 = x_i8[(b << 6u) + lane]; \
        const i32 v1 = x_i8[(b << 6u) + 32u + lane]; \
        s_x[wid][lane]       = v0; \
        s_x[wid][32u + lane] = v1; \
        __syncwarp(); \
        const i32 b_bias = (x_sum != nullptr ? x_sum[b] : compute_block_sum_warp(v0, v1)) * (BIAS_VAL); \
        const size_t tile_idx = (size_t)mt * n_b256 + b; \
        const i32* xb = s_x[wid]; \
        u32 hi = (active && b > 0u) ? (w_in[(tile_idx - 1u) * 128u + 96u + lane].w & 0xFFFu) : 0u; \
        i32 vi = -b_bias; \
        for (u32 q = 0u; q < 4u; ++q) { \
            const uint4 p = active ? ld_cs_u4(w_in + tile_idx * 128u + q * 32u + lane) : make_uint4(0u, 0u, 0u, 0u); \
            const i32* xq = xb + (q << 4u); \
            vi = WFN(p.x, hi,  xq[ 0], xq[ 1], xq[ 2], xq[ 3], vi); \
            vi = WFN(p.y, p.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], vi); \
            vi = WFN(p.z, p.y, xq[ 8], xq[ 9], xq[10], xq[11], vi); \
            vi = WFN(p.w, p.z, xq[12], xq[13], xq[14], xq[15], vi); \
            hi = p.w; \
        } \
        if (active) acc += (float)vi * x_sc[b]; \
    } \
    s_red[wid][lane] = acc; \
    __syncthreads(); \
    if (wid == 0u && active) { \
        y_out[row] = ((s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]) \
                    + (s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane])) \
                   * (gamma * fp16_to_f32(ld_cs_u16(sc_in + row))); \
    } \
} \
extern "C" __global__ __launch_bounds__(128, 8) \
void moe_gu_##SUFFIX##_dev( \
    const DeviceExpertSlotDev* __restrict__ d_layer_table, \
    const i32*                 __restrict__ d_topk_ids, \
    const i32*                 __restrict__ x_i8, \
    const float*               __restrict__ x_sc, \
    const i32*                 __restrict__ x_sum, \
    float*                     __restrict__ h_out, \
    u32 batch_size, \
    u32 top_k, \
    u32 inter_stride, \
    u32 in_dim, \
    float gamma, \
    u32 num_experts \
) { \
    __shared__ i32 s_x[4][64]; \
    __shared__ float s_rg[4][32], s_ru[4][32]; \
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u; \
    const u32 mt = blockIdx.x, slot = blockIdx.y; \
    const u32 total_slots = batch_size * top_k; \
    if (slot >= total_slots || mt >= ((inter_stride + 31u) >> 5u)) return; \
    const u32 row = mt * 32u + lane; \
    const i32 eid = d_topk_ids[slot]; \
    if (eid < 0 || (u32)eid >= num_experts) { \
        if (wid == 0u && row < inter_stride) h_out[(size_t)slot * inter_stride + row] = 0.0f; \
        return; \
    } \
    const DeviceExpertSlotDev exp = d_layer_table[eid]; \
    const u32 eff_m = (exp.n_active < inter_stride) ? exp.n_active : inter_stride; \
    if (eff_m == 0u || exp.gw == 0ULL || exp.uw == 0ULL || mt * 32u >= eff_m) { \
        if (wid == 0u && row < inter_stride) h_out[(size_t)slot * inter_stride + row] = 0.0f; \
        return; \
    } \
    const bool active = (row < eff_m); \
    const u32 n_b256 = in_dim >> 8u; \
    const u32 b_idx = slot / top_k; \
    const i32*   xb_i8  = x_i8  + (size_t)b_idx * (in_dim >> 2u); \
    const float* xb_sc  = x_sc  + (size_t)b_idx * n_b256; \
    const i32*   xb_sum = x_sum ? (x_sum + (size_t)b_idx * n_b256) : nullptr; \
    const uint4* gw = reinterpret_cast<const uint4*>(exp.gw); \
    const u16*   gs = reinterpret_cast<const u16*>(exp.gs); \
    const uint4* uw = reinterpret_cast<const uint4*>(exp.uw); \
    const u16*   us = reinterpret_cast<const u16*>(exp.us); \
    float gsum = 0.0f, usum = 0.0f; \
    for (u32 b = wid; b < n_b256; b += 4u) { \
        const i32 v0 = xb_i8[(b << 6u) + lane]; \
        const i32 v1 = xb_i8[(b << 6u) + 32u + lane]; \
        s_x[wid][lane]       = v0; \
        s_x[wid][32u + lane] = v1; \
        __syncwarp(); \
        const i32 b_bias = (xb_sum != nullptr ? xb_sum[b] : compute_block_sum_warp(v0, v1)) * (BIAS_VAL); \
        const size_t tile_idx = (size_t)mt * n_b256 + b; \
        const i32* xb = s_x[wid]; \
        u32 g_hi = (active && b > 0u) ? (gw[(tile_idx - 1u) * 128u + 96u + lane].w & 0xFFFu) : 0u; \
        u32 u_hi = (active && b > 0u) ? (uw[(tile_idx - 1u) * 128u + 96u + lane].w & 0xFFFu) : 0u; \
        i32 gi = -b_bias, ui = -b_bias; \
        uint4 gp = active ? ld_cs_u4(gw + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u); \
        uint4 up = active ? ld_cs_u4(uw + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u); \
        _Pragma("unroll 1") \
        for (u32 q = 0u; q < 4u; ++q) { \
            const uint4 gp_nxt = (active && q < 3u) ? ld_cs_u4(gw + tile_idx * 128u + (q + 1u) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u); \
            const uint4 up_nxt = (active && q < 3u) ? ld_cs_u4(uw + tile_idx * 128u + (q + 1u) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u); \
            const i32* xq = xb + (q << 4u); \
            gi = WFN(gp.x, g_hi, xq[ 0], xq[ 1], xq[ 2], xq[ 3], gi); \
            ui = WFN(up.x, u_hi, xq[ 0], xq[ 1], xq[ 2], xq[ 3], ui); \
            gi = WFN(gp.y, gp.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], gi); \
            ui = WFN(up.y, up.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], ui); \
            gi = WFN(gp.z, gp.y, xq[ 8], xq[ 9], xq[10], xq[11], gi); \
            ui = WFN(up.z, up.y, xq[ 8], xq[ 9], xq[10], xq[11], ui); \
            gi = WFN(gp.w, gp.z, xq[12], xq[13], xq[14], xq[15], gi); \
            ui = WFN(up.w, up.z, xq[12], xq[13], xq[14], xq[15], ui); \
            g_hi = gp.w; \
            u_hi = up.w; \
            gp = gp_nxt; \
            up = up_nxt; \
        } \
        if (active) { \
            const float xscb = xb_sc[b]; \
            gsum += (float)gi * xscb; \
            usum += (float)ui * xscb; \
        } \
    } \
    s_rg[wid][lane] = gsum; \
    s_ru[wid][lane] = usum; \
    __syncthreads(); \
    if (wid == 0u && row < inter_stride) { \
        if (active) { \
            const float gs_r = fp16_to_f32(__ldg(gs + row)); \
            const float us_r = fp16_to_f32(__ldg(us + row)); \
            const float gf = ((s_rg[0][lane] + s_rg[1][lane]) + (s_rg[2][lane] + s_rg[3][lane])) * (gamma * gs_r); \
            const float uf = ((s_ru[0][lane] + s_ru[1][lane]) + (s_ru[2][lane] + s_ru[3][lane])) * (gamma * us_r); \
            h_out[(size_t)slot * inter_stride + row] = (gf / (1.0f + expf(-gf))) * uf; \
        } else { \
            h_out[(size_t)slot * inter_stride + row] = 0.0f; \
        } \
    } \
} \
extern "C" __global__ __launch_bounds__(256, 4) \
void moe_dn_##SUFFIX##_dev( \
    const DeviceExpertSlotDev* __restrict__ d_layer_table, \
    const i32*                 __restrict__ d_topk_ids, \
    const float*               __restrict__ d_topk_w, \
    const i32*                 __restrict__ h_i8, \
    const float*               __restrict__ h_sc, \
    const i32*                 __restrict__ h_sum, \
    float*                     __restrict__ y_out, \
    u32 batch_size, \
    u32 top_k, \
    u32 out_dim, \
    u32 inter_stride, \
    float gamma, \
    u32 num_experts \
) { \
    __shared__ i32 s_h[8][64]; \
    __shared__ float s_red[8][32]; \
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u; \
    const u32 mt = blockIdx.x, b_idx = blockIdx.y; \
    if (b_idx >= batch_size || mt >= ((out_dim + 31u) >> 5u)) return; \
    const u32 row = mt * 32u + lane; \
    const bool active = (row < out_dim); \
    const u32 n_b_stride = inter_stride >> 8u; \
    float y_acc = 0.0f; \
    for (u32 a = wid; a < top_k; a += 8u) { \
        const u32 slot = b_idx * top_k + a; \
        const i32 eid = d_topk_ids[slot]; \
        if (eid < 0 || (u32)eid >= num_experts) continue; \
        const DeviceExpertSlotDev exp = d_layer_table[eid]; \
        if (exp.n_active == 0u || exp.down_padded_k == 0u || exp.dw == 0ULL || exp.ds == 0ULL) continue; \
        const u32 dk = (exp.down_padded_k < inter_stride) ? exp.down_padded_k : inter_stride; \
        const u32 n_b256 = dk >> 8u; \
        const uint4* dw = reinterpret_cast<const uint4*>(exp.dw); \
        const u16*   ds = reinterpret_cast<const u16*>(exp.ds); \
        const float w_exp = d_topk_w[slot] * gamma * (active ? fp16_to_f32(__ldg(ds + row)) : 0.0f); \
        const i32*   ha_i8  = h_i8  + (size_t)slot * (inter_stride >> 2u); \
        const float* ha_sc  = h_sc  + (size_t)slot * n_b_stride; \
        const i32*   ha_sum = h_sum ? (h_sum + (size_t)slot * n_b_stride) : nullptr; \
        u32 hi = 0u; \
        for (u32 b = 0u; b < n_b256; ++b) { \
            const i32 v0 = ha_i8[(b << 6u) + lane]; \
            const i32 v1 = ha_i8[(b << 6u) + 32u + lane]; \
            s_h[wid][lane]       = v0; \
            s_h[wid][32u + lane] = v1; \
            __syncwarp(); \
            const i32 b_bias = (ha_sum != nullptr ? ha_sum[b] : compute_block_sum_warp(v0, v1)) * (BIAS_VAL); \
            const size_t tile_idx = (size_t)mt * n_b256 + b; \
            const i32* xb = s_h[wid]; \
            i32 vi = -b_bias; \
            uint4 dp = active ? ld_cs_u4(dw + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u); \
            _Pragma("unroll 1") \
            for (u32 q = 0u; q < 4u; ++q) { \
                const uint4 dp_nxt = (active && q < 3u) ? ld_cs_u4(dw + tile_idx * 128u + (q + 1u) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u); \
                const i32* xq = xb + (q << 4u); \
                vi = WFN(dp.x, hi,   xq[ 0], xq[ 1], xq[ 2], xq[ 3], vi); \
                vi = WFN(dp.y, dp.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], vi); \
                vi = WFN(dp.z, dp.y, xq[ 8], xq[ 9], xq[10], xq[11], vi); \
                vi = WFN(dp.w, dp.z, xq[12], xq[13], xq[14], xq[15], vi); \
                hi = dp.w; \
                dp = dp_nxt; \
            } \
            if (active) y_acc += ((float)vi * ha_sc[b]) * w_exp; \
        } \
    } \
    s_red[wid][lane] = y_acc; \
    __syncthreads(); \
    if (wid == 0u && active) { \
        y_out[(size_t)b_idx * out_dim + row] = \
            (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]) \
          + (s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane]); \
    } \
}

DEF_ALU_SPEC_DEV(alu_f12, alu_1mad_f12_ih4_w4, 30)

// =============================================================================
// 2. Multi-Column Batched Prefill GEMM for `Q2_IHT_F12` (0 B LUT, 128x8/CTA)
//    Grid: (ceil(M / 128), ceil(N / 8), 1), Block: (128, 1, 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_alu_f12(
    const uint4* __restrict__ w_in,
    const u16*   __restrict__ sc_in,
    const i32*   __restrict__ x_i8,  // [N, K/4]
    const float* __restrict__ x_sc,  // [N, K/256]
    const i32*   __restrict__ x_sum, // [N, K/256]
    float*       __restrict__ y_out, // [N, M]
    u32 n_tokens,
    u32 m_orig,
    u32 k_pad,
    float gamma
) {
    __shared__ i32   s_x[64][8];
    __shared__ float s_xsc[8];
    __shared__ i32   s_xsum[8];

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 mt = blockIdx.x * 4u + wid;
    const u32 n_base = blockIdx.y * 8u;
    const u32 row = mt * 32u + lane;
    const bool active = (row < m_orig);
    const u32 n_b256 = k_pad >> 8u;
    const size_t x_row_stride = (size_t)(k_pad >> 2u);

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
    u32 hi = 0u;

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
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
            if (x_sum != nullptr) {
                s_xsum[tid] = (tok < n_tokens) ? x_sum[(size_t)tok * n_b256 + b] : 0;
            }
        }
        __syncthreads();
        if (x_sum == nullptr) {
            const u32 t0 = wid * 2u;
            const u32 t1 = t0 + 1u;
            const i32 sum0 = compute_block_sum_warp(s_x[lane][t0], s_x[32u + lane][t0]);
            const i32 sum1 = compute_block_sum_warp(s_x[lane][t1], s_x[32u + lane][t1]);
            if (lane == 0u) {
                s_xsum[t0] = (n_base + t0 < n_tokens) ? sum0 : 0;
                s_xsum[t1] = (n_base + t1 < n_tokens) ? sum1 : 0;
            }
            __syncthreads();
        }

        if (active) {
            const size_t tile_idx = (size_t)mt * n_b256 + b;
            i32 a0 = -30 * s_xsum[0], a1 = -30 * s_xsum[1];
            i32 a2 = -30 * s_xsum[2], a3 = -30 * s_xsum[3];
            i32 a4 = -30 * s_xsum[4], a5 = -30 * s_xsum[5];
            i32 a6 = -30 * s_xsum[6], a7 = -30 * s_xsum[7];
            #pragma unroll 1
            for (u32 q = 0u; q < 4u; ++q) {
                const uint4 p = ld_cs_u4(w_in + tile_idx * 128u + q * 32u + lane);
                const u32 j0 = q << 4u;
                alu_f12_word_n8(p.x, hi,  s_x, j0 +  0u, a0, a1, a2, a3, a4, a5, a6, a7);
                alu_f12_word_n8(p.y, p.x, s_x, j0 +  4u, a0, a1, a2, a3, a4, a5, a6, a7);
                alu_f12_word_n8(p.z, p.y, s_x, j0 +  8u, a0, a1, a2, a3, a4, a5, a6, a7);
                alu_f12_word_n8(p.w, p.z, s_x, j0 + 12u, a0, a1, a2, a3, a4, a5, a6, a7);
                hi = p.w;
            }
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
// 3. Parameterized Generic `Q2_IHT_F12` Kernels (L=14/15 or alternate fold shifts)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void gemv_dense_alu_generic(
    const uint4* __restrict__ w_in,
    const u16*   __restrict__ sc_in,
    const i32*   __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const i32*   __restrict__ x_sum,
    float*       __restrict__ y_out,
    u32 m_orig,
    u32 k_pad,
    float gamma,
    u32 tr_mask,
    u32 fold_sh,
    u32 use_f12,
    u32 is_ih4
) {
    __shared__ i32 s_x[8][64];
    __shared__ float s_red[8][32];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 mt = blockIdx.x, n_b256 = k_pad >> 8u;
    if (mt >= ((m_orig + 31u) >> 5u)) return;
    const u32 row = mt * 32u + lane;
    const bool active = (row < m_orig);
    const i32 bias_v = is_ih4 ? 30 : 63;

    float acc = 0.0f;
    for (u32 b = wid; b < n_b256; b += 8u) {
        const i32 v0 = x_i8[(b << 6u) + lane];
        const i32 v1 = x_i8[(b << 6u) + 32u + lane];
        s_x[wid][lane]       = v0;
        s_x[wid][32u + lane] = v1;
        __syncwarp();
        const i32 b_bias = (x_sum != nullptr ? x_sum[b] : compute_block_sum_warp(v0, v1)) * bias_v;
        const size_t tile_idx = (size_t)mt * n_b256 + b;
        const i32* xb = s_x[wid];
        u32 hi = (active && b > 0u) ? (w_in[(tile_idx - 1u) * 128u + 96u + lane].w & 0xFFFu) : 0u;
        i32 vi = -b_bias;
        for (u32 q = 0u; q < 4u; ++q) {
            const uint4 p = active ? ld_cs_u4(w_in + tile_idx * 128u + q * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const i32* xq = xb + (q << 4u);
            vi = alu_generic_w4(p.x, hi,  xq[ 0], xq[ 1], xq[ 2], xq[ 3], vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_generic_w4(p.y, p.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_generic_w4(p.z, p.y, xq[ 8], xq[ 9], xq[10], xq[11], vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_generic_w4(p.w, p.z, xq[12], xq[13], xq[14], xq[15], vi, tr_mask, fold_sh, use_f12, is_ih4);
            hi = p.w;
        }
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

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_alu_generic(
    const uint4* __restrict__ w_in,
    const u16*   __restrict__ sc_in,
    const i32*   __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const i32*   __restrict__ x_sum,
    float*       __restrict__ y_out,
    u32 n_tokens,
    u32 m_orig,
    u32 k_pad,
    float gamma,
    u32 tr_mask,
    u32 fold_sh,
    u32 use_f12,
    u32 is_ih4
) {
    __shared__ i32   s_x[64][8];
    __shared__ float s_xsc[8];
    __shared__ i32   s_xsum[8];

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 mt = blockIdx.x * 4u + wid;
    const u32 n_base = blockIdx.y * 8u;
    const u32 row = mt * 32u + lane;
    const bool active = (row < m_orig);
    const u32 n_b256 = k_pad >> 8u;
    const size_t x_row_stride = (size_t)(k_pad >> 2u);
    const i32 bias_v = is_ih4 ? 30 : 63;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
    u32 hi = 0u;

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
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
            if (x_sum != nullptr) {
                s_xsum[tid] = (tok < n_tokens) ? x_sum[(size_t)tok * n_b256 + b] : 0;
            }
        }
        __syncthreads();
        if (x_sum == nullptr) {
            const u32 t0 = wid * 2u;
            const u32 t1 = t0 + 1u;
            const i32 sum0 = compute_block_sum_warp(s_x[lane][t0], s_x[32u + lane][t0]);
            const i32 sum1 = compute_block_sum_warp(s_x[lane][t1], s_x[32u + lane][t1]);
            if (lane == 0u) {
                s_xsum[t0] = (n_base + t0 < n_tokens) ? sum0 : 0;
                s_xsum[t1] = (n_base + t1 < n_tokens) ? sum1 : 0;
            }
            __syncthreads();
        }

        if (active) {
            const size_t tile_idx = (size_t)mt * n_b256 + b;
            i32 a0 = -bias_v * s_xsum[0], a1 = -bias_v * s_xsum[1];
            i32 a2 = -bias_v * s_xsum[2], a3 = -bias_v * s_xsum[3];
            i32 a4 = -bias_v * s_xsum[4], a5 = -bias_v * s_xsum[5];
            i32 a6 = -bias_v * s_xsum[6], a7 = -bias_v * s_xsum[7];
            #pragma unroll 1
            for (u32 q = 0u; q < 4u; ++q) {
                const uint4 p = ld_cs_u4(w_in + tile_idx * 128u + q * 32u + lane);
                const u32 j0 = q << 4u;
                alu_generic_word_n8(p.x, hi,  s_x, j0 +  0u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
                alu_generic_word_n8(p.y, p.x, s_x, j0 +  4u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
                alu_generic_word_n8(p.z, p.y, s_x, j0 +  8u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
                alu_generic_word_n8(p.w, p.z, s_x, j0 + 12u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
                hi = p.w;
            }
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

extern "C" __global__ __launch_bounds__(256, 4)
void moe_gu_alu_generic_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const i32*                 __restrict__ x_i8,
    const float*               __restrict__ x_sc,
    const i32*                 __restrict__ x_sum,
    float*                     __restrict__ h_out,
    u32 batch_size,
    u32 top_k,
    u32 inter_stride,
    u32 in_dim,
    float gamma,
    u32 tr_mask,
    u32 fold_sh,
    u32 use_f12,
    u32 is_ih4,
    u32 num_experts
) {
    __shared__ i32 s_x[8][64];
    __shared__ float s_rg[8][32], s_ru[8][32];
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
    const bool active = (row < eff_m);
    const u32 n_b256 = in_dim >> 8u;
    const i32 bias_v = is_ih4 ? 30 : 63;
    const u32 b_idx = slot / top_k;
    const i32*   xb_i8  = x_i8  + (size_t)b_idx * (in_dim >> 2u);
    const float* xb_sc  = x_sc  + (size_t)b_idx * n_b256;
    const i32*   xb_sum = x_sum ? (x_sum + (size_t)b_idx * n_b256) : nullptr;
    const uint4* gw = reinterpret_cast<const uint4*>(exp.gw);
    const u16*   gs = reinterpret_cast<const u16*>(exp.gs);
    const uint4* uw = reinterpret_cast<const uint4*>(exp.uw);
    const u16*   us = reinterpret_cast<const u16*>(exp.us);

    float gsum = 0.0f, usum = 0.0f;
    for (u32 b = wid; b < n_b256; b += 8u) {
        const i32 v0 = xb_i8[(b << 6u) + lane];
        const i32 v1 = xb_i8[(b << 6u) + 32u + lane];
        s_x[wid][lane]       = v0;
        s_x[wid][32u + lane] = v1;
        __syncwarp();
        const i32 b_bias = (xb_sum != nullptr ? xb_sum[b] : compute_block_sum_warp(v0, v1)) * bias_v;
        const size_t tile_idx = (size_t)mt * n_b256 + b;
        const i32* xb = s_x[wid];
        u32 g_hi = (active && b > 0u) ? (gw[(tile_idx - 1u) * 128u + 96u + lane].w & 0xFFFu) : 0u;
        u32 u_hi = (active && b > 0u) ? (uw[(tile_idx - 1u) * 128u + 96u + lane].w & 0xFFFu) : 0u;
        i32 gi = -b_bias, ui = -b_bias;
        for (u32 q = 0u; q < 4u; ++q) {
            const uint4 gp = active ? ld_cs_u4(gw + tile_idx * 128u + q * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 up = active ? ld_cs_u4(uw + tile_idx * 128u + q * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const i32* xq = xb + (q << 4u);
            gi = alu_generic_w4(gp.x, g_hi, xq[ 0], xq[ 1], xq[ 2], xq[ 3], gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_generic_w4(up.x, u_hi, xq[ 0], xq[ 1], xq[ 2], xq[ 3], ui, tr_mask, fold_sh, use_f12, is_ih4);
            gi = alu_generic_w4(gp.y, gp.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_generic_w4(up.y, up.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], ui, tr_mask, fold_sh, use_f12, is_ih4);
            gi = alu_generic_w4(gp.z, gp.y, xq[ 8], xq[ 9], xq[10], xq[11], gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_generic_w4(up.z, up.y, xq[ 8], xq[ 9], xq[10], xq[11], ui, tr_mask, fold_sh, use_f12, is_ih4);
            gi = alu_generic_w4(gp.w, gp.z, xq[12], xq[13], xq[14], xq[15], gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_generic_w4(up.w, up.z, xq[12], xq[13], xq[14], xq[15], ui, tr_mask, fold_sh, use_f12, is_ih4);
            g_hi = gp.w;
            u_hi = up.w;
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

extern "C" __global__ __launch_bounds__(256, 4)
void moe_dn_alu_generic_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ d_topk_w,
    const i32*                 __restrict__ h_i8,
    const float*               __restrict__ h_sc,
    const i32*                 __restrict__ h_sum,
    float*                     __restrict__ y_out,
    u32 batch_size,
    u32 top_k,
    u32 out_dim,
    u32 inter_stride,
    float gamma,
    u32 tr_mask,
    u32 fold_sh,
    u32 use_f12,
    u32 is_ih4,
    u32 num_experts
) {
    __shared__ i32 s_h[8][64];
    __shared__ float s_red[8][32];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 mt = blockIdx.x, b_idx = blockIdx.y;
    if (b_idx >= batch_size || mt >= ((out_dim + 31u) >> 5u)) return;
    const u32 row = mt * 32u + lane;
    const bool active = (row < out_dim);
    const u32 n_b_stride = inter_stride >> 8u;
    const i32 bias_v = is_ih4 ? 30 : 63;

    float y_acc = 0.0f;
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
        const float w_exp = d_topk_w[slot] * gamma * (active ? fp16_to_f32(ld_cs_u16(ds + row)) : 0.0f);
        const i32*   ha_i8  = h_i8  + (size_t)slot * (inter_stride >> 2u);
        const float* ha_sc  = h_sc  + (size_t)slot * n_b_stride;
        const i32*   ha_sum = h_sum ? (h_sum + (size_t)slot * n_b_stride) : nullptr;
        u32 hi = 0u;
        for (u32 b = 0u; b < n_b256; ++b) {
            const i32 v0 = ha_i8[(b << 6u) + lane];
            const i32 v1 = ha_i8[(b << 6u) + 32u + lane];
            s_h[wid][lane]       = v0;
            s_h[wid][32u + lane] = v1;
            __syncwarp();
            const i32 b_bias = (ha_sum != nullptr ? ha_sum[b] : compute_block_sum_warp(v0, v1)) * bias_v;
            const size_t tile_idx = (size_t)mt * n_b256 + b;
            const i32* xb = s_h[wid];
            i32 vi = -b_bias;
            for (u32 q = 0u; q < 4u; ++q) {
                const uint4 dp = active ? ld_cs_u4(dw + tile_idx * 128u + q * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
                const i32* xq = xb + (q << 4u);
                vi = alu_generic_w4(dp.x, hi,   xq[ 0], xq[ 1], xq[ 2], xq[ 3], vi, tr_mask, fold_sh, use_f12, is_ih4);
                vi = alu_generic_w4(dp.y, dp.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], vi, tr_mask, fold_sh, use_f12, is_ih4);
                vi = alu_generic_w4(dp.z, dp.y, xq[ 8], xq[ 9], xq[10], xq[11], vi, tr_mask, fold_sh, use_f12, is_ih4);
                vi = alu_generic_w4(dp.w, dp.z, xq[12], xq[13], xq[14], xq[15], vi, tr_mask, fold_sh, use_f12, is_ih4);
                hi = dp.w;
            }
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
