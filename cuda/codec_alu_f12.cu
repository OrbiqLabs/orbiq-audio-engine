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

#include "mma.cuh"

template <bool FAST_F12>
__device__ __forceinline__ u32 decode_alu_w4_t(
    u32 lo, u32 hi, u32 bi0, u32 bi1,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4
) {
    if (FAST_F12) {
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

template <bool FAST_F12>
__device__ __forceinline__ i32 alu_word_w4_t(
    u32 lo, u32 hi, i32 x0, i32 x1, i32 x2, i32 x3, i32 acc,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4
) {
    const i32 xs[4] = {x0, x1, x2, x3};
    #pragma unroll
    for (u32 p = 0u; p < 4u; ++p) {
        const u32 bi0 = (7u - (p << 1u)) << 2u, bi1 = bi0 - 4u;
        const u32 w4 = decode_alu_w4_t<FAST_F12>(lo, hi, bi0, bi1, tr_mask, fold_sh, use_f12, is_ih4);
        acc = dp4a_u8s8(w4, xs[p], acc);
    }
    return acc;
}

template <bool FAST_F12>
__device__ __forceinline__ void alu_word_n8_t(
    u32 lo, u32 hi, const i32 s_x[8][64], u32 j_off,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4,
    i32& a0, i32& a1, i32& a2, i32& a3,
    i32& a4, i32& a5, i32& a6, i32& a7
) {
    #pragma unroll
    for (u32 p = 0u; p < 4u; ++p) {
        const u32 bi0 = (7u - (p << 1u)) << 2u, bi1 = bi0 - 4u;
        const u32 s = decode_alu_w4_t<FAST_F12>(lo, hi, bi0, bi1, tr_mask, fold_sh, use_f12, is_ih4);
        const u32 j = j_off + p;
        a0 = dp4a_u8s8(s, s_x[0][j], a0); a1 = dp4a_u8s8(s, s_x[1][j], a1);
        a2 = dp4a_u8s8(s, s_x[2][j], a2); a3 = dp4a_u8s8(s, s_x[3][j], a3);
        a4 = dp4a_u8s8(s, s_x[4][j], a4); a5 = dp4a_u8s8(s, s_x[5][j], a5);
        a6 = dp4a_u8s8(s, s_x[6][j], a6); a7 = dp4a_u8s8(s, s_x[7][j], a7);
    }
}

template <bool FAST_F12>
__device__ __forceinline__ void gemv_dense_alu_impl(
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
    const i32 bias_v = FAST_F12 ? 30 : (is_ih4 ? 30 : 63);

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
            vi = alu_word_w4_t<FAST_F12>(p.x, hi,  xq[ 0], xq[ 1], xq[ 2], xq[ 3], vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(p.y, p.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(p.z, p.y, xq[ 8], xq[ 9], xq[10], xq[11], vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(p.w, p.z, xq[12], xq[13], xq[14], xq[15], vi, tr_mask, fold_sh, use_f12, is_ih4);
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

template <bool FAST_F12, u32 N_THREADS>
__device__ __forceinline__ void moe_gu_alu_impl(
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
    constexpr u32 N_WARPS = N_THREADS >> 5u;
    __shared__ i32 s_x[N_WARPS][64];
    __shared__ float s_rg[N_WARPS][32], s_ru[N_WARPS][32];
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
    const i32 bias_v = FAST_F12 ? 30 : (is_ih4 ? 30 : 63);
    const u32 b_idx = slot / top_k;
    const i32*   xb_i8  = x_i8  + (size_t)b_idx * (in_dim >> 2u);
    const float* xb_sc  = x_sc  + (size_t)b_idx * n_b256;
    const i32*   xb_sum = x_sum ? (x_sum + (size_t)b_idx * n_b256) : nullptr;
    const uint4* gw = reinterpret_cast<const uint4*>(exp.gw);
    const u16*   gs = reinterpret_cast<const u16*>(exp.gs);
    const uint4* uw = reinterpret_cast<const uint4*>(exp.uw);
    const u16*   us = reinterpret_cast<const u16*>(exp.us);

    float gsum = 0.0f, usum = 0.0f;
    for (u32 b = wid; b < n_b256; b += N_WARPS) {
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
        uint4 gp = active ? ld_cs_u4(gw + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u);
        uint4 up = active ? ld_cs_u4(uw + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 1
        for (u32 q = 0u; q < 4u; ++q) {
            const uint4 gp_nxt = (active && q < 3u) ? ld_cs_u4(gw + tile_idx * 128u + (q + 1u) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 up_nxt = (active && q < 3u) ? ld_cs_u4(uw + tile_idx * 128u + (q + 1u) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const i32* xq = xb + (q << 4u);
            gi = alu_word_w4_t<FAST_F12>(gp.x, g_hi, xq[ 0], xq[ 1], xq[ 2], xq[ 3], gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_word_w4_t<FAST_F12>(up.x, u_hi, xq[ 0], xq[ 1], xq[ 2], xq[ 3], ui, tr_mask, fold_sh, use_f12, is_ih4);
            gi = alu_word_w4_t<FAST_F12>(gp.y, gp.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_word_w4_t<FAST_F12>(up.y, up.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], ui, tr_mask, fold_sh, use_f12, is_ih4);
            gi = alu_word_w4_t<FAST_F12>(gp.z, gp.y, xq[ 8], xq[ 9], xq[10], xq[11], gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_word_w4_t<FAST_F12>(up.z, up.y, xq[ 8], xq[ 9], xq[10], xq[11], ui, tr_mask, fold_sh, use_f12, is_ih4);
            gi = alu_word_w4_t<FAST_F12>(gp.w, gp.z, xq[12], xq[13], xq[14], xq[15], gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_word_w4_t<FAST_F12>(up.w, up.z, xq[12], xq[13], xq[14], xq[15], ui, tr_mask, fold_sh, use_f12, is_ih4);
            g_hi = gp.w;
            u_hi = up.w;
            gp = gp_nxt;
            up = up_nxt;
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
            const float gs_r = fp16_to_f32(__ldg(gs + row));
            const float us_r = fp16_to_f32(__ldg(us + row));
            float gf_sum = 0.0f, uf_sum = 0.0f;
            #pragma unroll
            for (u32 w = 0u; w < N_WARPS; ++w) {
                gf_sum += s_rg[w][lane];
                uf_sum += s_ru[w][lane];
            }
            const float gf = gf_sum * (gamma * gs_r);
            const float uf = uf_sum * (gamma * us_r);
            h_out[(size_t)slot * inter_stride + row] = (gf / (1.0f + expf(-gf))) * uf;
        } else {
            h_out[(size_t)slot * inter_stride + row] = 0.0f;
        }
    }
}

template <bool FAST_F12>
__device__ __forceinline__ void moe_dn_alu_impl(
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
    const i32 bias_v = FAST_F12 ? 30 : (is_ih4 ? 30 : 63);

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
        const float w_exp = d_topk_w[slot] * gamma * (active ? fp16_to_f32(__ldg(ds + row)) : 0.0f);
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
            uint4 dp = active ? ld_cs_u4(dw + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll 1
            for (u32 q = 0u; q < 4u; ++q) {
                const uint4 dp_nxt = (active && q < 3u) ? ld_cs_u4(dw + tile_idx * 128u + (q + 1u) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
                const i32* xq = xb + (q << 4u);
                vi = alu_word_w4_t<FAST_F12>(dp.x, hi,   xq[ 0], xq[ 1], xq[ 2], xq[ 3], vi, tr_mask, fold_sh, use_f12, is_ih4);
                vi = alu_word_w4_t<FAST_F12>(dp.y, dp.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], vi, tr_mask, fold_sh, use_f12, is_ih4);
                vi = alu_word_w4_t<FAST_F12>(dp.z, dp.y, xq[ 8], xq[ 9], xq[10], xq[11], vi, tr_mask, fold_sh, use_f12, is_ih4);
                vi = alu_word_w4_t<FAST_F12>(dp.w, dp.z, xq[12], xq[13], xq[14], xq[15], vi, tr_mask, fold_sh, use_f12, is_ih4);
                hi = dp.w;
                dp = dp_nxt;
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

template <bool FAST_F12>
__device__ __forceinline__ void gemm_dense_alu_impl(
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
    // Coalesced [8 tokens][64 int32x4] layout: zero bank conflict on load, sum & compute!
    __shared__ i32   s_x[8][64];
    __shared__ float s_xsc[8];
    __shared__ i32   s_xsum[8];

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 mt = blockIdx.x * 4u + wid;
    const u32 n_base = blockIdx.y * 8u;
    const u32 row = mt * 32u + lane;
    const bool active = (row < m_orig);
    const u32 n_b256 = k_pad >> 8u;
    const size_t x_row_stride = (size_t)(k_pad >> 2u);
    const i32 bias_v = FAST_F12 ? 30 : (is_ih4 ? 30 : 63);

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
    u32 hi = 0u;

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
        // Coalesced global load: threads within warp load consecutive K elements of same token
        #pragma unroll
        for (u32 idx = tid; idx < 512u; idx += 128u) {
            const u32 t = idx >> 6u;
            const u32 j = idx & 63u;
            const u32 tok = n_base + t;
            s_x[t][j] = (tok < n_tokens) ? __ldg(x_i8 + (size_t)tok * x_row_stride + ((size_t)b << 6u) + j) : 0;
        }
        if (tid < 8u) {
            const u32 tok = n_base + tid;
            s_xsc[tid] = (tok < n_tokens) ? __ldg(x_sc + (size_t)tok * n_b256 + b) : 0.0f;
            if (x_sum != nullptr) {
                s_xsum[tid] = (tok < n_tokens) ? __ldg(x_sum + (size_t)tok * n_b256 + b) : 0;
            }
        }
        __syncthreads();
        if (x_sum == nullptr) {
            const u32 t0 = wid * 2u;
            const u32 t1 = t0 + 1u;
            const i32 sum0 = compute_block_sum_warp(s_x[t0][lane], s_x[t0][32u + lane]);
            const i32 sum1 = compute_block_sum_warp(s_x[t1][lane], s_x[t1][32u + lane]);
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
                const uint4 p = ld_ca_u4(w_in + tile_idx * 128u + q * 32u + lane);
                const u32 j0 = q << 4u;
                alu_word_n8_t<FAST_F12>(p.x, hi,  s_x, j0 +  0u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
                alu_word_n8_t<FAST_F12>(p.y, p.x, s_x, j0 +  4u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
                alu_word_n8_t<FAST_F12>(p.z, p.y, s_x, j0 +  8u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
                alu_word_n8_t<FAST_F12>(p.w, p.z, s_x, j0 + 12u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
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
        const float sc_r = gamma * fp16_to_f32(ld_ca_u16(sc_in + row));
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
// 1. Fast Specialized `Q2_IHT_F12:L16_FSH5` Kernels
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void gemv_dense_alu_f12(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ y_out, u32 m_orig, u32 k_pad, float gamma
) {
    gemv_dense_alu_impl<true>(w_in, sc_in, x_i8, x_sc, x_sum, y_out, m_orig, k_pad, gamma, 0xFFFFu, 5u, 1u, 1u);
}

extern "C" __global__ __launch_bounds__(128, 8)
void moe_gu_alu_f12_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table, const i32* __restrict__ d_topk_ids,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ h_out, u32 batch_size, u32 top_k, u32 inter_stride, u32 in_dim,
    float gamma, u32 num_experts
) {
    moe_gu_alu_impl<true, 128u>(
        d_layer_table, d_topk_ids, x_i8, x_sc, x_sum, h_out,
        batch_size, top_k, inter_stride, in_dim, gamma, 0xFFFFu, 5u, 1u, 1u, num_experts);
}

extern "C" __global__ __launch_bounds__(256, 4)
void moe_dn_alu_f12_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table, const i32* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_w, const i32* __restrict__ h_i8, const float* __restrict__ h_sc,
    const i32* __restrict__ h_sum, float* __restrict__ y_out,
    u32 batch_size, u32 top_k, u32 out_dim, u32 inter_stride, float gamma, u32 num_experts
) {
    moe_dn_alu_impl<true>(
        d_layer_table, d_topk_ids, d_topk_w, h_i8, h_sc, h_sum, y_out,
        batch_size, top_k, out_dim, inter_stride, gamma, 0xFFFFu, 5u, 1u, 1u, num_experts);
}

// =============================================================================
// 2. Multi-Column Batched Prefill GEMM for `Q2_IHT_F12` (0 B LUT, 128x8/CTA)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_alu_f12(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad, float gamma
) {
    gemm_dense_alu_impl<true>(w_in, sc_in, x_i8, x_sc, x_sum, y_out, n_tokens, m_orig, k_pad, gamma, 0xFFFFu, 5u, 1u, 1u);
}

// =============================================================================
// 3. Parameterized Generic `Q2_IHT_F12` Kernels (L=14/15 or alternate fold shifts)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void gemv_dense_alu_generic(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ y_out, u32 m_orig, u32 k_pad, float gamma,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4
) {
    gemv_dense_alu_impl<false>(w_in, sc_in, x_i8, x_sc, x_sum, y_out, m_orig, k_pad, gamma, tr_mask, fold_sh, use_f12, is_ih4);
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_alu_generic(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad, float gamma,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4
) {
    gemm_dense_alu_impl<false>(w_in, sc_in, x_i8, x_sc, x_sum, y_out, n_tokens, m_orig, k_pad, gamma, tr_mask, fold_sh, use_f12, is_ih4);
}

extern "C" __global__ __launch_bounds__(256, 4)
void moe_gu_alu_generic_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table, const i32* __restrict__ d_topk_ids,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ h_out, u32 batch_size, u32 top_k, u32 inter_stride, u32 in_dim, float gamma,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4, u32 num_experts
) {
    moe_gu_alu_impl<false, 256u>(
        d_layer_table, d_topk_ids, x_i8, x_sc, x_sum, h_out,
        batch_size, top_k, inter_stride, in_dim, gamma, tr_mask, fold_sh, use_f12, is_ih4, num_experts);
}

extern "C" __global__ __launch_bounds__(256, 4)
void moe_dn_alu_generic_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table, const i32* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_w, const i32* __restrict__ h_i8, const float* __restrict__ h_sc,
    const i32* __restrict__ h_sum, float* __restrict__ y_out,
    u32 batch_size, u32 top_k, u32 out_dim, u32 inter_stride, float gamma,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4, u32 num_experts
) {
    moe_dn_alu_impl<false>(
        d_layer_table, d_topk_ids, d_topk_w, h_i8, h_sc, h_sum, y_out,
        batch_size, top_k, out_dim, inter_stride, gamma, tr_mask, fold_sh, use_f12, is_ih4, num_experts);
}

// =============================================================================
// 4. Tensor Core `mma.sync.aligned.m16n8k8` Prefill GEMM for `Q2_IHT_F12` (`N >= 16`)
// =============================================================================
template <bool FAST_F12, u32 BM>
__device__ __forceinline__ void gemm_dense_alu_tc_impl(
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
    constexpr u32 BK = 64u, LD = 72u;
    constexpr u32 WN = (BM == 16u) ? 1u : 2u;

    __shared__ alignas(16) u16 sX[BM][LD];
    __shared__ alignas(16) u16 sW[32][LD];
    __shared__ u32   sP[32][5];
    __shared__ float s_xsc[BM];
    __shared__ i32   s_xsum[BM];
    __shared__ float s_wsc[32];

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 gid = lane >> 2u, tid_g = lane & 3u;
    const u32 mt = blockIdx.x, n_base = blockIdx.y * BM;
    if (mt * 32u >= m_orig || n_base >= n_tokens) return;

    const u32 warp_m = (BM == 16u) ? 0u : ((wid >> 1u) * 16u);
    const u32 warp_n = (BM == 16u) ? (wid * 8u) : ((wid & 1u) * 16u);
    const u32 n_b256 = k_pad >> 8u;
    const u32 x_row_u32 = k_pad >> 2u;
    const u32 x_row_u16 = k_pad >> 4u;
    const i32 bias_v = FAST_F12 ? 30 : (is_ih4 ? 30 : 63);
    const u32 w_row_lane = mt * 32u + lane;
    const bool w_active = (w_row_lane < m_orig);

    if (tid < 32u) {
        s_wsc[tid] = w_active ? (gamma * fp16_to_f32(ld_ca_u16(sc_in + w_row_lane))) : 0.0f;
    }

    float tot[WN][4];
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        tot[i][0] = 0.0f; tot[i][1] = 0.0f; tot[i][2] = 0.0f; tot[i][3] = 0.0f;
    }

    const uint4* x_i8_u4 = reinterpret_cast<const uint4*>(x_i8);
    u32 prev_w = 0u;

    #pragma unroll 1
    for (u32 b = 0u; b < n_b256; ++b) {
        if (tid < BM) {
            const u32 tok = n_base + tid;
            s_xsc[tid] = (tok < n_tokens) ? __ldg(x_sc + (size_t)tok * n_b256 + b) : 0.0f;
            if (x_sum != nullptr) {
                s_xsum[tid] = (tok < n_tokens) ? __ldg(x_sum + (size_t)tok * n_b256 + b) : 0;
            }
        }
        if (x_sum == nullptr) {
            for (u32 tr = wid; tr < BM; tr += 4u) {
                const u32 tok = n_base + tr;
                i32 bsum = 0;
                if (tok < n_tokens) {
                    const i32 v0 = __ldg(x_i8 + (size_t)tok * x_row_u32 + ((size_t)b << 6u) + lane);
                    const i32 v1 = __ldg(x_i8 + (size_t)tok * x_row_u32 + ((size_t)b << 6u) + 32u + lane);
                    bsum = compute_block_sum_warp(v0, v1);
                }
                if (lane == 0u) s_xsum[tr] = bsum;
            }
        }

        float blk[WN][4];
        #pragma unroll
        for (u32 i = 0u; i < WN; ++i) {
            blk[i][0] = 0.0f; blk[i][1] = 0.0f; blk[i][2] = 0.0f; blk[i][3] = 0.0f;
        }
        const size_t tile_idx = (size_t)mt * n_b256 + b;

        #pragma unroll 1
        for (u32 q = 0u; q < 4u; ++q) {
            if (wid == 0u) {
                const uint4 p = w_active ? ld_ca_u4(w_in + tile_idx * 128u + q * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
                sP[lane][0] = p.x; sP[lane][1] = p.y; sP[lane][2] = p.z; sP[lane][3] = p.w;
                sP[lane][4] = prev_w;
                prev_w = p.w;
            }
            if (BM == 16u) {
                const u32 tr = tid >> 3u, c8 = (tid & 7u) << 3u;
                const u32 tok = n_base + tr;
                const uint2* xp2 = reinterpret_cast<const uint2*>(x_i8_u4 + (size_t)tok * x_row_u16 + ((size_t)b << 4u) + (q << 2u));
                const uint2 v = (tok < n_tokens) ? __ldg(xp2 + (tid & 7u)) : make_uint2(0u, 0u);
                u32 h0, h1, h2, h3;
                i8x4_to_h2_pair(v.x, h0, h1);
                i8x4_to_h2_pair(v.y, h2, h3);
                *reinterpret_cast<uint4*>(&sX[tr][c8]) = make_uint4(h0, h1, h2, h3);
            } else {
                const u32 tr = tid >> 2u, c16 = (tid & 3u) << 4u;
                const u32 tok = n_base + tr;
                const uint4 v = (tok < n_tokens)
                    ? __ldg(x_i8_u4 + (size_t)tok * x_row_u16 + ((size_t)b << 4u) + (q << 2u) + (tid & 3u))
                    : make_uint4(0u, 0u, 0u, 0u);
                u32 h0, h1, h2, h3, h4, h5, h6, h7;
                i8x4_to_h2_pair(v.x, h0, h1); i8x4_to_h2_pair(v.y, h2, h3);
                i8x4_to_h2_pair(v.z, h4, h5); i8x4_to_h2_pair(v.w, h6, h7);
                *reinterpret_cast<uint4*>(&sX[tr][c16 + 0u]) = make_uint4(h0, h1, h2, h3);
                *reinterpret_cast<uint4*>(&sX[tr][c16 + 8u]) = make_uint4(h4, h5, h6, h7);
            }
            __syncthreads();

            const u32 lo = sP[lane][wid];
            const u32 hi = sP[lane][(wid == 0u) ? 4u : (wid - 1u)];
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                const u32 bi0 = (7u - (p << 1u)) << 2u, bi1 = bi0 - 4u;
                const u32 w4 = decode_alu_w4_t<FAST_F12>(lo, hi, bi0, bi1, tr_mask, fold_sh, use_f12, is_ih4);
                u32 h0, h1;
                u8x4_to_h2_pair(w4, h0, h1);
                *reinterpret_cast<uint2*>(&sW[lane][(wid << 4u) + (p << 2u)]) = make_uint2(h0, h1);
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
        const float xb0 = (float)(bias_v * s_xsum[warp_m + gid]);
        const float xb1 = (float)(bias_v * s_xsum[warp_m + gid + 8u]);
        #pragma unroll
        for (u32 i = 0u; i < WN; ++i) {
            tot[i][0] = fmaf(blk[i][0] - xb0, xs0, tot[i][0]);
            tot[i][1] = fmaf(blk[i][1] - xb0, xs0, tot[i][1]);
            tot[i][2] = fmaf(blk[i][2] - xb1, xs1, tot[i][2]);
            tot[i][3] = fmaf(blk[i][3] - xb1, xs1, tot[i][3]);
        }
        __syncthreads();
    }

    const u32 r0 = n_base + warp_m + gid, r1 = r0 + 8u;
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        const u32 wc0 = warp_n + i * 8u + (tid_g << 1u);
        const u32 c0 = mt * 32u + wc0, c1 = c0 + 1u;
        if (c0 >= m_orig) continue;
        const float sc0 = s_wsc[wc0 + 0u];
        const float sc1 = s_wsc[wc0 + 1u];
        if (r0 < n_tokens) {
            y_out[(size_t)r0 * m_orig + c0] = tot[i][0] * sc0;
            if (c1 < m_orig) y_out[(size_t)r0 * m_orig + c1] = tot[i][1] * sc1;
        }
        if (r1 < n_tokens) {
            y_out[(size_t)r1 * m_orig + c0] = tot[i][2] * sc0;
            if (c1 < m_orig) y_out[(size_t)r1 * m_orig + c1] = tot[i][3] * sc1;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_alu_f12_tc_bm16(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad, float gamma
) {
    gemm_dense_alu_tc_impl<true, 16u>(w_in, sc_in, x_i8, x_sc, x_sum, y_out, n_tokens, m_orig, k_pad, gamma, 0xFFFFu, 5u, 1u, 1u);
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_alu_f12_tc_bm32(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad, float gamma
) {
    gemm_dense_alu_tc_impl<true, 32u>(w_in, sc_in, x_i8, x_sc, x_sum, y_out, n_tokens, m_orig, k_pad, gamma, 0xFFFFu, 5u, 1u, 1u);
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_alu_generic_tc_bm16(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad, float gamma,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4
) {
    gemm_dense_alu_tc_impl<false, 16u>(w_in, sc_in, x_i8, x_sc, x_sum, y_out, n_tokens, m_orig, k_pad, gamma, tr_mask, fold_sh, use_f12, is_ih4);
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_dense_alu_generic_tc_bm32(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ y_out, u32 n_tokens, u32 m_orig, u32 k_pad, float gamma,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4
) {
    gemm_dense_alu_tc_impl<false, 32u>(w_in, sc_in, x_i8, x_sc, x_sum, y_out, n_tokens, m_orig, k_pad, gamma, tr_mask, fold_sh, use_f12, is_ih4);
}

// =============================================================================
// 5. Grouped MoE Prefill Kernels for `Q2_IHT_F12` (L2-cached weight reuse)
//    Grid: (ceil(M / 128), total_slots, 1), Block: (128, 1, 1) -> 4 warps = 128 rows/CTA
// =============================================================================
template <bool FAST_F12>
__device__ __forceinline__ void alu_word_n_pair_gu(
    u32 p_gw, u32 g_hi, u32 p_uw, u32 u_hi,
    const i32 s_x[8][64], u32 j_off, u32 n_cur,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4,
    i32 g_acc[8], i32 u_acc[8]
) {
    #pragma unroll
    for (u32 p = 0u; p < 4u; ++p) {
        const u32 bi0 = (7u - (p << 1u)) << 2u, bi1 = bi0 - 4u;
        const u32 sg = decode_alu_w4_t<FAST_F12>(p_gw, g_hi, bi0, bi1, tr_mask, fold_sh, use_f12, is_ih4);
        const u32 su = decode_alu_w4_t<FAST_F12>(p_uw, u_hi, bi0, bi1, tr_mask, fold_sh, use_f12, is_ih4);
        const u32 j = j_off + p;
        if (n_cur == 1u) {
            const i32 x0 = s_x[0][j];
            g_acc[0] = dp4a_u8s8(sg, x0, g_acc[0]);
            u_acc[0] = dp4a_u8s8(su, x0, u_acc[0]);
        } else {
            #pragma unroll
            for (u32 t = 0u; t < 8u; ++t) {
                const i32 xt = s_x[t][j];
                g_acc[t] = dp4a_u8s8(sg, xt, g_acc[t]);
                u_acc[t] = dp4a_u8s8(su, xt, u_acc[t]);
            }
        }
    }
}

template <bool FAST_F12>
__device__ __forceinline__ void moe_gu_alu_grouped_impl(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_sorted_slots,
    const i32*                 __restrict__ d_unique_eids,
    const i32*                 __restrict__ d_group_offsets,
    const u32*                 __restrict__ d_num_groups,
    const i32*                 __restrict__ x_i8,
    const float*               __restrict__ x_sc,
    const i32*                 __restrict__ x_sum,
    float*                     __restrict__ h_out,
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
                const i32 slot = d_sorted_slots[p];
                h_out[(size_t)slot * inter_stride + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ i32   s_x[8][64];
    __shared__ float s_xsc[8];
    __shared__ i32   s_xsum[8];
    __shared__ i32   s_slots[8];
    __shared__ u32   s_bidx[8];

    const bool active = (row < eff_m);
    const u32 n_b256 = in_dim >> 8u;
    const size_t x_row_stride = (size_t)(in_dim >> 2u);
    const i32 bias_v = FAST_F12 ? 30 : (is_ih4 ? 30 : 63);
    const uint4* gw = reinterpret_cast<const uint4*>(exp.gw);
    const u16*   gs = reinterpret_cast<const u16*>(exp.gs);
    const uint4* uw = reinterpret_cast<const uint4*>(exp.uw);
    const u16*   us = reinterpret_cast<const u16*>(exp.us);
    const float gsc_r = active ? (gamma * fp16_to_f32(__ldg(gs + row))) : 0.0f;
    const float usc_r = active ? (gamma * fp16_to_f32(__ldg(us + row))) : 0.0f;

    for (u32 p0 = start; p0 < end; p0 += 8u) {
        const u32 n_cur = min(8u, end - p0);
        if (tid < 8u) {
            const i32 sl = (tid < n_cur) ? d_sorted_slots[p0 + tid] : 0;
            s_slots[tid] = sl;
            s_bidx[tid]  = (tid < n_cur) ? ((u32)sl / top_k) : 0u;
            if (tid >= n_cur) {
                s_xsc[tid]  = 0.0f;
                s_xsum[tid] = 0;
            }
        }
        if (n_cur > 1u && n_cur < 8u) {
            const u32 pad_slots = 8u - n_cur;
            for (u32 idx = tid; idx < pad_slots * 64u; idx += 128u) {
                s_x[n_cur + (idx >> 6u)][idx & 63u] = 0;
            }
        }
        __syncthreads();

        float fg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float fu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        u32 g_hi = 0u, u_hi = 0u;

        #pragma unroll 1
        for (u32 b = 0u; b < n_b256; ++b) {
            for (u32 idx = tid; idx < n_cur * 64u; idx += 128u) {
                const u32 t = idx >> 6u, j = idx & 63u;
                s_x[t][j] = __ldg(x_i8 + (size_t)s_bidx[t] * x_row_stride + ((size_t)b << 6u) + j);
            }
            if (tid < n_cur) {
                s_xsc[tid] = __ldg(x_sc + (size_t)s_bidx[tid] * n_b256 + b);
                if (x_sum != nullptr) s_xsum[tid] = __ldg(x_sum + (size_t)s_bidx[tid] * n_b256 + b);
            }
            __syncthreads();
            if (x_sum == nullptr) {
                for (u32 t = wid; t < n_cur; t += 4u) {
                    const i32 bsum = compute_block_sum_warp(s_x[t][lane], s_x[t][32u + lane]);
                    if (lane == 0u) s_xsum[t] = bsum;
                }
                __syncthreads();
            }

            if (active) {
                const size_t tile_idx = (size_t)mt * n_b256 + b;
                i32 ga[8], ua[8];
                #pragma unroll
                for (u32 t = 0u; t < 8u; ++t) {
                    const i32 b_bias = -bias_v * s_xsum[t];
                    ga[t] = b_bias;
                    ua[t] = b_bias;
                }
                #pragma unroll 1
                for (u32 q = 0u; q < 4u; ++q) {
                    const uint4 gp = ld_ca_u4(gw + tile_idx * 128u + q * 32u + lane);
                    const uint4 up = ld_ca_u4(uw + tile_idx * 128u + q * 32u + lane);
                    const u32 j0 = q << 4u;
                    alu_word_n_pair_gu<FAST_F12>(gp.x, g_hi, up.x, u_hi, s_x, j0 +  0u, n_cur, tr_mask, fold_sh, use_f12, is_ih4, ga, ua);
                    alu_word_n_pair_gu<FAST_F12>(gp.y, gp.x, up.y, up.x, s_x, j0 +  4u, n_cur, tr_mask, fold_sh, use_f12, is_ih4, ga, ua);
                    alu_word_n_pair_gu<FAST_F12>(gp.z, gp.y, up.z, up.y, s_x, j0 +  8u, n_cur, tr_mask, fold_sh, use_f12, is_ih4, ga, ua);
                    alu_word_n_pair_gu<FAST_F12>(gp.w, gp.z, up.w, up.z, s_x, j0 + 12u, n_cur, tr_mask, fold_sh, use_f12, is_ih4, ga, ua);
                    g_hi = gp.w;
                    u_hi = up.w;
                }
                if (n_cur == 1u) {
                    const float xsc0 = s_xsc[0];
                    fg[0] += (float)ga[0] * xsc0;
                    fu[0] += (float)ua[0] * xsc0;
                } else {
                    #pragma unroll
                    for (u32 t = 0u; t < 8u; ++t) {
                        if (t < n_cur) {
                            const float xsct = s_xsc[t];
                            fg[t] += (float)ga[t] * xsct;
                            fu[t] += (float)ua[t] * xsct;
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (row < inter_stride) {
            for (u32 t = 0u; t < n_cur; ++t) {
                const i32 slot = s_slots[t];
                if (active) {
                    const float gf = fg[t] * gsc_r;
                    const float uf = fu[t] * usc_r;
                    h_out[(size_t)slot * inter_stride + row] = (gf / (1.0f + expf(-gf))) * uf;
                } else {
                    h_out[(size_t)slot * inter_stride + row] = 0.0f;
                }
            }
        }
        __syncthreads();
    }
}

template <bool FAST_F12>
__device__ __forceinline__ void moe_dn_alu_grouped_impl(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_sorted_slots,
    const i32*                 __restrict__ d_unique_eids,
    const i32*                 __restrict__ d_group_offsets,
    const u32*                 __restrict__ d_num_groups,
    const float*               __restrict__ d_topk_w,
    const i32*                 __restrict__ h_i8,
    const float*               __restrict__ h_sc,
    const i32*                 __restrict__ h_sum,
    float*                     __restrict__ y_out,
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

    __shared__ i32   s_h[8][64];
    __shared__ float s_xsc[8];
    __shared__ i32   s_xsum[8];
    __shared__ i32   s_slots[8];
    __shared__ float s_tw[8];

    const u32 dk = (exp.down_padded_k < inter_stride) ? exp.down_padded_k : inter_stride;
    const u32 n_b256 = dk >> 8u;
    const u32 n_b_stride = inter_stride >> 8u;
    const size_t h_row_stride = (size_t)(inter_stride >> 2u);
    const i32 bias_v = FAST_F12 ? 30 : (is_ih4 ? 30 : 63);
    const uint4* dw = reinterpret_cast<const uint4*>(exp.dw);
    const u16*   ds = reinterpret_cast<const u16*>(exp.ds);
    const float ds_row = active ? (gamma * fp16_to_f32(__ldg(ds + row))) : 0.0f;

    for (u32 p0 = start; p0 < end; p0 += 8u) {
        const u32 n_cur = min(8u, end - p0);
        if (tid < 8u) {
            const i32 sl = (tid < n_cur) ? d_sorted_slots[p0 + tid] : 0;
            s_slots[tid] = sl;
            s_tw[tid]    = (tid < n_cur) ? d_topk_w[sl] : 0.0f;
            if (tid >= n_cur) {
                s_xsc[tid]  = 0.0f;
                s_xsum[tid] = 0;
            }
        }
        if (n_cur > 1u && n_cur < 8u) {
            const u32 pad_slots = 8u - n_cur;
            for (u32 idx = tid; idx < pad_slots * 64u; idx += 128u) {
                s_h[n_cur + (idx >> 6u)][idx & 63u] = 0;
            }
        }
        __syncthreads();

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        u32 hi = 0u;

        #pragma unroll 1
        for (u32 b = 0u; b < n_b256; ++b) {
            for (u32 idx = tid; idx < n_cur * 64u; idx += 128u) {
                const u32 t = idx >> 6u, j = idx & 63u;
                s_h[t][j] = __ldg(h_i8 + (size_t)s_slots[t] * h_row_stride + ((size_t)b << 6u) + j);
            }
            if (tid < n_cur) {
                const i32 sl = s_slots[tid];
                s_xsc[tid] = __ldg(h_sc + (size_t)sl * n_b_stride + b);
                if (h_sum != nullptr) s_xsum[tid] = __ldg(h_sum + (size_t)sl * n_b_stride + b);
            }
            __syncthreads();
            if (h_sum == nullptr) {
                for (u32 t = wid; t < n_cur; t += 4u) {
                    const i32 bsum = compute_block_sum_warp(s_h[t][lane], s_h[t][32u + lane]);
                    if (lane == 0u) s_xsum[t] = bsum;
                }
                __syncthreads();
            }

            if (active) {
                const size_t tile_idx = (size_t)mt * n_b256 + b;
                if (n_cur == 1u) {
                    i32 vi = -bias_v * s_xsum[0];
                    #pragma unroll 1
                    for (u32 q = 0u; q < 4u; ++q) {
                        const uint4 dp = ld_ca_u4(dw + tile_idx * 128u + q * 32u + lane);
                        const i32* xq = s_h[0] + (q << 4u);
                        vi = alu_word_w4_t<FAST_F12>(dp.x, hi,   xq[ 0], xq[ 1], xq[ 2], xq[ 3], vi, tr_mask, fold_sh, use_f12, is_ih4);
                        vi = alu_word_w4_t<FAST_F12>(dp.y, dp.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], vi, tr_mask, fold_sh, use_f12, is_ih4);
                        vi = alu_word_w4_t<FAST_F12>(dp.z, dp.y, xq[ 8], xq[ 9], xq[10], xq[11], vi, tr_mask, fold_sh, use_f12, is_ih4);
                        vi = alu_word_w4_t<FAST_F12>(dp.w, dp.z, xq[12], xq[13], xq[14], xq[15], vi, tr_mask, fold_sh, use_f12, is_ih4);
                        hi = dp.w;
                    }
                    acc[0] += (float)vi * s_xsc[0];
                } else {
                    i32 a0 = -bias_v * s_xsum[0], a1 = -bias_v * s_xsum[1];
                    i32 a2 = -bias_v * s_xsum[2], a3 = -bias_v * s_xsum[3];
                    i32 a4 = -bias_v * s_xsum[4], a5 = -bias_v * s_xsum[5];
                    i32 a6 = -bias_v * s_xsum[6], a7 = -bias_v * s_xsum[7];
                    #pragma unroll 1
                    for (u32 q = 0u; q < 4u; ++q) {
                        const uint4 dp = ld_ca_u4(dw + tile_idx * 128u + q * 32u + lane);
                        const u32 j0 = q << 4u;
                        alu_word_n8_t<FAST_F12>(dp.x, hi,   s_h, j0 +  0u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
                        alu_word_n8_t<FAST_F12>(dp.y, dp.x, s_h, j0 +  4u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
                        alu_word_n8_t<FAST_F12>(dp.z, dp.y, s_h, j0 +  8u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
                        alu_word_n8_t<FAST_F12>(dp.w, dp.z, s_h, j0 + 12u, tr_mask, fold_sh, use_f12, is_ih4, a0, a1, a2, a3, a4, a5, a6, a7);
                        hi = dp.w;
                    }
                    acc[0] += (float)a0 * s_xsc[0]; acc[1] += (float)a1 * s_xsc[1];
                    acc[2] += (float)a2 * s_xsc[2]; acc[3] += (float)a3 * s_xsc[3];
                    acc[4] += (float)a4 * s_xsc[4]; acc[5] += (float)a5 * s_xsc[5];
                    acc[6] += (float)a6 * s_xsc[6]; acc[7] += (float)a7 * s_xsc[7];
                }
            }
            __syncthreads();
        }

        if (active) {
            for (u32 t = 0u; t < n_cur; ++t) {
                y_out[(size_t)s_slots[t] * out_dim + row] = acc[t] * (s_tw[t] * ds_row);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void moe_gu_alu_f12_grouped_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32* __restrict__ d_sorted_slots, const i32* __restrict__ d_unique_eids,
    const i32* __restrict__ d_group_offsets, const u32* __restrict__ d_num_groups,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ h_out, u32 top_k, u32 inter_stride, u32 in_dim, float gamma, u32 num_experts
) {
    moe_gu_alu_grouped_impl<true>(
        d_layer_table, d_sorted_slots, d_unique_eids, d_group_offsets, d_num_groups,
        x_i8, x_sc, x_sum, h_out, top_k, inter_stride, in_dim, gamma, 0xFFFFu, 5u, 1u, 1u, num_experts);
}

extern "C" __global__ __launch_bounds__(128, 4)
void moe_gu_alu_generic_grouped_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32* __restrict__ d_sorted_slots, const i32* __restrict__ d_unique_eids,
    const i32* __restrict__ d_group_offsets, const u32* __restrict__ d_num_groups,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ h_out, u32 top_k, u32 inter_stride, u32 in_dim, float gamma,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4, u32 num_experts
) {
    moe_gu_alu_grouped_impl<false>(
        d_layer_table, d_sorted_slots, d_unique_eids, d_group_offsets, d_num_groups,
        x_i8, x_sc, x_sum, h_out, top_k, inter_stride, in_dim, gamma, tr_mask, fold_sh, use_f12, is_ih4, num_experts);
}

extern "C" __global__ __launch_bounds__(128, 4)
void moe_dn_alu_f12_grouped_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32* __restrict__ d_sorted_slots, const i32* __restrict__ d_unique_eids,
    const i32* __restrict__ d_group_offsets, const u32* __restrict__ d_num_groups,
    const float* __restrict__ d_topk_w,
    const i32* __restrict__ h_i8, const float* __restrict__ h_sc, const i32* __restrict__ h_sum,
    float* __restrict__ y_out, u32 top_k, u32 out_dim, u32 inter_stride, float gamma, u32 num_experts
) {
    moe_dn_alu_grouped_impl<true>(
        d_layer_table, d_sorted_slots, d_unique_eids, d_group_offsets, d_num_groups, d_topk_w,
        h_i8, h_sc, h_sum, y_out, top_k, out_dim, inter_stride, gamma, 0xFFFFu, 5u, 1u, 1u, num_experts);
}

extern "C" __global__ __launch_bounds__(128, 4)
void moe_dn_alu_generic_grouped_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32* __restrict__ d_sorted_slots, const i32* __restrict__ d_unique_eids,
    const i32* __restrict__ d_group_offsets, const u32* __restrict__ d_num_groups,
    const float* __restrict__ d_topk_w,
    const i32* __restrict__ h_i8, const float* __restrict__ h_sc, const i32* __restrict__ h_sum,
    float* __restrict__ y_out, u32 top_k, u32 out_dim, u32 inter_stride, float gamma,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4, u32 num_experts
) {
    moe_dn_alu_grouped_impl<false>(
        d_layer_table, d_sorted_slots, d_unique_eids, d_group_offsets, d_num_groups, d_topk_w,
        h_i8, h_sc, h_sum, y_out, top_k, out_dim, inter_stride, gamma, tr_mask, fold_sh, use_f12, is_ih4, num_experts);
}
