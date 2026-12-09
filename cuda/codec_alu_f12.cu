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

template <u32 POS>
__device__ __forceinline__ u32 f12_extract_win(u32 lo, u32 hi) {
    if constexpr (POS == 28u) {
        const u32 a = shfr32(lo, hi, 28u) & 4095u;
        const u32 b = hi >> 1u;
        u32 d; asm("lop3.b32 %0, %1, %2, 2040, 0x78;" : "=r"(d) : "r"(a), "r"(b));
        return d;
    } else if constexpr (POS == 24u) {
        const u32 a = shfr32(lo, hi, 24u) & 4095u;
        const u32 b = shfr32(lo, hi, 29u);
        u32 d; asm("lop3.b32 %0, %1, %2, 2040, 0x78;" : "=r"(d) : "r"(a), "r"(b));
        return d;
    } else if constexpr (POS == 20u) {
        const u32 a = lo >> 20u;
        const u32 b = shfr32(lo, hi, 25u);
        u32 d; asm("lop3.b32 %0, %1, %2, 2040, 0x78;" : "=r"(d) : "r"(a), "r"(b));
        return d;
    } else if constexpr (POS == 16u) {
        u32 a; asm("bfe.u32 %0, %1, 16, 12;" : "=r"(a) : "r"(lo));
        const u32 b = shfr32(lo, hi, 21u);
        u32 d; asm("lop3.b32 %0, %1, %2, 2040, 0x78;" : "=r"(d) : "r"(a), "r"(b));
        return d;
    } else if constexpr (POS == 0u) {
        const u32 a = lo & 4095u;
        const u32 b = lo >> 5u;
        u32 d; asm("lop3.b32 %0, %1, %2, 2040, 0x78;" : "=r"(d) : "r"(a), "r"(b));
        return d;
    } else {
        u32 a; asm("bfe.u32 %0, %1, %2, 12;" : "=r"(a) : "r"(lo), "n"(POS));
        const u32 b = lo >> (POS + 5u);
        u32 d; asm("lop3.b32 %0, %1, %2, 2040, 0x78;" : "=r"(d) : "r"(a), "r"(b));
        return d;
    }
}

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
    if (FAST_F12) {
        auto eval_pair = [&](u32 f0, u32 f1, i32 xv, i32 a) __attribute__((always_inline)) {
            u32 h0 = f0 * 0x27D4EB2Du; h0 ^= (h0 >> 13u);
            u32 h1 = f1 * 0x27D4EB2Du; h1 ^= (h1 >> 13u);
            const u32 plo = prmt_b32(h0, h1, 0x5410u), phi = prmt_b32(h0, h1, 0x7632u);
            const u32 w4 = ((plo & 0x0F0F0F0Fu) + (phi & 0x0F0F0F0Fu))
                         + (((plo >> 4u) & 0x0F0F0F0Fu) + ((phi >> 4u) & 0x0F0F0F0Fu));
            return dp4a_u8s8(w4, xv, a);
        };
        acc = eval_pair(f12_extract_win<28u>(lo, hi), f12_extract_win<24u>(lo, hi), x0, acc);
        acc = eval_pair(f12_extract_win<20u>(lo, hi), f12_extract_win<16u>(lo, hi), x1, acc);
        acc = eval_pair(f12_extract_win<12u>(lo, hi), f12_extract_win< 8u>(lo, hi), x2, acc);
        acc = eval_pair(f12_extract_win< 4u>(lo, hi), f12_extract_win< 0u>(lo, hi), x3, acc);
        return acc;
    }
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
    if (FAST_F12) {
        __shared__ float s_red8[8][8];
        const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
        const u32 mt  = blockIdx.x >> 2u, sub_m = blockIdx.x & 3u, n_b256 = k_pad >> 8u;
        if (mt >= ((m_orig + 31u) >> 5u)) return;
        const u32 r8  = lane & 7u, q = lane >> 3u;
        const u32 r32 = sub_m * 8u + r8;
        const u32 row = mt * 32u + r32;
        const bool active = (row < m_orig);
        const u32 sk = (gridDim.y > 1u) ? gridDim.y : 1u;
        const u32 kb_start = (blockIdx.y * n_b256) / sk;
        const u32 kb_end   = ((blockIdx.y + 1u) * n_b256) / sk;
        float acc = 0.0f;
        for (u32 b = kb_start + wid; b < kb_end; b += 8u) {
            const i32* xb = x_i8 + ((size_t)b << 6u);
            const i32 b_sum = (x_sum != nullptr)
                ? __ldg(x_sum + b)
                : compute_block_sum_warp(__ldg(xb + lane), __ldg(xb + 32u + lane));
            const size_t tile_idx = (size_t)mt * n_b256 + b;
            const uint4 p = active ? ld_cs_u4(w_in + tile_idx * 128u + q * 32u + r32) : make_uint4(0u, 0u, 0u, 0u);
            const u32 hi_prev_b = (active && q == 0u && b > 0u)
                ? (ld_cs_u32(reinterpret_cast<const u32*>(w_in + ((size_t)mt * n_b256 + b - 1u) * 128u + 96u + r32) + 3u) & 0xFFFu)
                : 0u;
            const u32 pw_prev = __shfl_up_sync(0xFFFFFFFFu, p.w, 8u);
            const u32 hi0 = (q == 0u) ? hi_prev_b : pw_prev;
            const int4* xq4 = reinterpret_cast<const int4*>(xb + (q << 4u));
            const int4 x0 = __ldg(xq4 + 0), x1 = __ldg(xq4 + 1), x2 = __ldg(xq4 + 2), x3 = __ldg(xq4 + 3);
            i32 vi = (q == 0u) ? (-b_sum * 30) : 0;
            vi = alu_word_w4_t<true>(p.x, hi0, x0.x, x0.y, x0.z, x0.w, vi, 0xFFFFu, 5u, 1u, 1u);
            vi = alu_word_w4_t<true>(p.y, p.x, x1.x, x1.y, x1.z, x1.w, vi, 0xFFFFu, 5u, 1u, 1u);
            vi = alu_word_w4_t<true>(p.z, p.y, x2.x, x2.y, x2.z, x2.w, vi, 0xFFFFu, 5u, 1u, 1u);
            vi = alu_word_w4_t<true>(p.w, p.z, x3.x, x3.y, x3.z, x3.w, vi, 0xFFFFu, 5u, 1u, 1u);
            if (active) acc += (float)vi * __ldg(x_sc + b);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16u);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8u);
        if (q == 0u) s_red8[wid][r8] = acc;
        __syncthreads();
        if (wid == 0u && q == 0u && active) {
            const float val = ((s_red8[0][r8] + s_red8[1][r8]) + (s_red8[2][r8] + s_red8[3][r8])
                             + (s_red8[4][r8] + s_red8[5][r8]) + (s_red8[6][r8] + s_red8[7][r8]))
                            * (gamma * fp16_to_f32(ld_cs_u16(sc_in + row)));
            if (sk == 1u) y_out[row] = val;
            else atomicAdd(&y_out[row], val);
        }
        return;
    }
    __shared__ float s_red[8][32];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 mt = blockIdx.x, n_b256 = k_pad >> 8u;
    if (mt >= ((m_orig + 31u) >> 5u)) return;
    const u32 row = mt * 32u + lane;
    const bool active = (row < m_orig);
    const i32 bias_v = FAST_F12 ? 30 : (is_ih4 ? 30 : 63);

    const u32 sk = (gridDim.y > 1u) ? gridDim.y : 1u;
    const u32 kb_start = (blockIdx.y * n_b256) / sk;
    const u32 kb_end   = ((blockIdx.y + 1u) * n_b256) / sk;
    const u32 kb_cnt   = kb_end - kb_start;
    const u32 b_start  = kb_start + ((wid * kb_cnt) >> 3u);
    const u32 b_end    = kb_start + (((wid + 1u) * kb_cnt) >> 3u);

    float acc = 0.0f;
    u32 hi = (active && b_start < b_end && b_start > 0u)
        ? (ld_cs_u32(reinterpret_cast<const u32*>(w_in + ((size_t)mt * n_b256 + b_start - 1u) * 128u + 96u + lane) + 3u) & 0xFFFu)
        : 0u;
    for (u32 b = b_start; b < b_end; ++b) {
        const i32* xb = x_i8 + ((size_t)b << 6u);
        const i32 b_sum = (x_sum != nullptr)
            ? __ldg(x_sum + b)
            : compute_block_sum_warp(__ldg(xb + lane), __ldg(xb + 32u + lane));
        const i32 b_bias = b_sum * bias_v;
        const size_t tile_idx = (size_t)mt * n_b256 + b;
        i32 vi = -b_bias;
        uint4 p = active ? ld_cs_u4(w_in + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 1
        for (u32 q = 0u; q < 4u; ++q) {
            const uint4 p_nxt = (active && q < 3u)
                ? ld_cs_u4(w_in + tile_idx * 128u + (q + 1u) * 32u + lane)
                : make_uint4(0u, 0u, 0u, 0u);
            const i32* xq = xb + (q << 4u);
            vi = alu_word_w4_t<FAST_F12>(p.x, hi,  __ldg(xq +  0), __ldg(xq +  1), __ldg(xq +  2), __ldg(xq +  3), vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(p.y, p.x, __ldg(xq +  4), __ldg(xq +  5), __ldg(xq +  6), __ldg(xq +  7), vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(p.z, p.y, __ldg(xq +  8), __ldg(xq +  9), __ldg(xq + 10), __ldg(xq + 11), vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(p.w, p.z, __ldg(xq + 12), __ldg(xq + 13), __ldg(xq + 14), __ldg(xq + 15), vi, tr_mask, fold_sh, use_f12, is_ih4);
            hi = p.w;
            p  = p_nxt;
        }
        if (active) acc += (float)vi * __ldg(x_sc + b);
    }
    s_red[wid][lane] = acc;
    __syncthreads();
    if (wid == 0u && active) {
        const float val = ((s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane])
                         + (s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane]))
                        * (gamma * fp16_to_f32(ld_cs_u16(sc_in + row)));
        if (sk == 1u) {
            y_out[row] = val;
        } else {
            atomicAdd(&y_out[row], val);
        }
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

// =============================================================================
// 6. High-BW B = 1 Specializations (Fused RHT+GEMV, Zero-SMEM x_i8 MoE GU/DN)
// =============================================================================
__device__ __forceinline__ float alu_rht_norm_from_nblk(u32 n_b) {
    if (n_b == 2u) return 0.04419417382415922f;
    if (n_b == 4u) return 0.03125f;
    if (n_b == 8u) return 0.02209708691207961f;
    return 0.015625f;
}

template <u32 MAX_NB>
__device__ __forceinline__ void alu_fwht_axis_pass_smem(
    float s_buf[][256],
    u32 tid,
    u32 n_b,
    float norm
) {
    if (n_b == 2u) {
        float a = s_buf[0u][tid], b = s_buf[1u][tid];
        fwht2_reg(a, b);
        s_buf[0u][tid] = a * norm;
        s_buf[1u][tid] = b * norm;
    } else if (n_b == 4u) {
        float t0 = s_buf[0u][tid], t1 = s_buf[1u][tid], t2 = s_buf[2u][tid], t3 = s_buf[3u][tid];
        fwht4_reg(t0, t1, t2, t3);
        s_buf[0u][tid] = t0 * norm; s_buf[1u][tid] = t1 * norm;
        s_buf[2u][tid] = t2 * norm; s_buf[3u][tid] = t3 * norm;
    } else if (n_b == 8u) {
        float t0 = s_buf[0u][tid], t1 = s_buf[1u][tid], t2 = s_buf[2u][tid], t3 = s_buf[3u][tid];
        float t4 = s_buf[4u][tid], t5 = s_buf[5u][tid], t6 = s_buf[6u][tid], t7 = s_buf[7u][tid];
        fwht8_reg(t0, t1, t2, t3, t4, t5, t6, t7);
        s_buf[0u][tid] = t0 * norm; s_buf[1u][tid] = t1 * norm;
        s_buf[2u][tid] = t2 * norm; s_buf[3u][tid] = t3 * norm;
        s_buf[4u][tid] = t4 * norm; s_buf[5u][tid] = t5 * norm;
        s_buf[6u][tid] = t6 * norm; s_buf[7u][tid] = t7 * norm;
    } else if (MAX_NB >= 16u && n_b == 16u) {
        float a0 = s_buf[ 0u][tid], a1 = s_buf[ 1u][tid], a2 = s_buf[ 2u][tid], a3 = s_buf[ 3u][tid];
        float a4 = s_buf[ 4u][tid], a5 = s_buf[ 5u][tid], a6 = s_buf[ 6u][tid], a7 = s_buf[ 7u][tid];
        float b0 = s_buf[ 8u][tid], b1 = s_buf[ 9u][tid], b2 = s_buf[10u][tid], b3 = s_buf[11u][tid];
        float b4 = s_buf[12u][tid], b5 = s_buf[13u][tid], b6 = s_buf[14u][tid], b7 = s_buf[15u][tid];
        fwht8_reg(a0, a1, a2, a3, a4, a5, a6, a7);
        fwht8_reg(b0, b1, b2, b3, b4, b5, b6, b7);
        fwht2_reg(a0, b0); fwht2_reg(a1, b1); fwht2_reg(a2, b2); fwht2_reg(a3, b3);
        fwht2_reg(a4, b4); fwht2_reg(a5, b5); fwht2_reg(a6, b6); fwht2_reg(a7, b7);
        s_buf[ 0u][tid] = a0 * norm; s_buf[ 1u][tid] = a1 * norm;
        s_buf[ 2u][tid] = a2 * norm; s_buf[ 3u][tid] = a3 * norm;
        s_buf[ 4u][tid] = a4 * norm; s_buf[ 5u][tid] = a5 * norm;
        s_buf[ 6u][tid] = a6 * norm; s_buf[ 7u][tid] = a7 * norm;
        s_buf[ 8u][tid] = b0 * norm; s_buf[ 9u][tid] = b1 * norm;
        s_buf[10u][tid] = b2 * norm; s_buf[11u][tid] = b3 * norm;
        s_buf[12u][tid] = b4 * norm; s_buf[13u][tid] = b5 * norm;
        s_buf[14u][tid] = b6 * norm; s_buf[15u][tid] = b7 * norm;
    }
}

__device__ __forceinline__ void alu_quant_warp_to_smem(
    const float v[8],
    float scale_mult,
    i32 bias_v,
    i32* dst_x,
    float* dst_sc,
    i32* dst_bias,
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
    dst_x[lane * 2u + 0u] = d0;
    dst_x[lane * 2u + 1u] = d1;
    const i32 lsum = warp_reduce_sum_i32_xor(dp4a_u8s8(0x01010101u, d0, dp4a_u8s8(0x01010101u, d1, 0)));
    if (lane == 0u) {
        *dst_sc   = x_sc;
        *dst_bias = lsum * bias_v;
    }
}

template <bool FAST_F12, u32 MAX_NB>
__device__ __forceinline__ void gemv_dense_alu_b1_fused_impl(
    const uint4* __restrict__ w_in,
    const u16*   __restrict__ sc_in,
    const float* __restrict__ x_f32,
    float*       __restrict__ y_out,
    u32 m_orig,
    u32 k_pad,
    float gamma,
    u64 rht_seed,
    u32 rht_mode,
    u32 tr_mask,
    u32 fold_sh,
    u32 use_f12,
    u32 is_ih4
) {
    if (FAST_F12) {
        __shared__ union {
            float rht[MAX_NB][256];
            float red[8][16];
        } smem_u;
        __shared__ alignas(16) i32   s_x[MAX_NB][64];
        __shared__ float s_xsc[MAX_NB];
        __shared__ i32   s_xbias[MAX_NB];

        const u32 mt    = blockIdx.x >> 1u;
        const u32 sub_m = blockIdx.x & 1u;
        if (mt * 32u + sub_m * 16u >= m_orig) return;

        const u32 tid    = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
        const u32 n_b256 = k_pad >> 8u;
        const i32 bias_v = 30;
        const u64 eff_seed = (rht_mode == 0u) ? 0ULL : rht_seed;
        const bool do_full = (rht_mode == 2u) && (eff_seed != 0ULL) && (n_b256 > 1u);

        if (do_full) {
            const float norm = alu_rht_norm_from_nblk(n_b256);
            for (u32 b = wid; b < n_b256; b += 8u) {
                const float* xp = x_f32 + ((size_t)b << 8u) + (lane << 3u);
                float v[8] = {
                    __ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3),
                    __ldg(xp + 4), __ldg(xp + 5), __ldg(xp + 6), __ldg(xp + 7)
                };
                apply_splitmix_signs8(v, b, lane, eff_seed);
                fwht256_warp_unscaled(v, lane);
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) smem_u.rht[b][(lane << 3u) + i] = v[i];
            }
            __syncthreads();
            alu_fwht_axis_pass_smem<MAX_NB>(smem_u.rht, tid, n_b256, norm);
            __syncthreads();
            for (u32 b = wid; b < n_b256; b += 8u) {
                float v[8];
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) v[i] = smem_u.rht[b][(lane << 3u) + i];
                alu_quant_warp_to_smem(v, 1.0f, bias_v, s_x[b], &s_xsc[b], &s_xbias[b], lane);
            }
        } else {
            const float scale_mult = (eff_seed != 0ULL) ? 0.0625f : 1.0f;
            for (u32 b = wid; b < n_b256; b += 8u) {
                const float* xp = x_f32 + ((size_t)b << 8u) + (lane << 3u);
                float v[8] = {
                    __ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3),
                    __ldg(xp + 4), __ldg(xp + 5), __ldg(xp + 6), __ldg(xp + 7)
                };
                if (eff_seed != 0ULL) {
                    apply_splitmix_signs8(v, b, lane, eff_seed);
                    fwht256_warp_unscaled(v, lane);
                }
                alu_quant_warp_to_smem(v, scale_mult, bias_v, s_x[b], &s_xsc[b], &s_xbias[b], lane);
            }
        }
        __syncthreads();

        const u32 r16    = lane & 15u, q_half = lane >> 4u;
        const u32 r32    = sub_m * 16u + r16;
        const u32 row    = mt * 32u + r32;
        const bool active = (row < m_orig);

        float acc = 0.0f;
        for (u32 b = wid; b < n_b256; b += 8u) {
            const size_t tile_idx = (size_t)mt * n_b256 + b;
            const u32 q = q_half << 1u;
            const uint4 p0 = active ? ld_cs_u4(w_in + tile_idx * 128u + q * 32u + r32) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 p1 = active ? ld_cs_u4(w_in + tile_idx * 128u + (q + 1u) * 32u + r32) : make_uint4(0u, 0u, 0u, 0u);
            const u32 hi_prev_b = (active && q_half == 0u && b > 0u)
                ? (ld_cs_u32(reinterpret_cast<const u32*>(w_in + ((size_t)mt * n_b256 + b - 1u) * 128u + 96u + r32) + 3u) & 0xFFFu)
                : 0u;
            const u32 p1w_q0 = __shfl_sync(0xFFFFFFFFu, p1.w, r16);
            const u32 hi0 = (q_half == 0u) ? hi_prev_b : p1w_q0;
            const int4* xq4 = reinterpret_cast<const int4*>(s_x[b] + (q << 4u));
            const int4 x0 = xq4[0], x1 = xq4[1], x2 = xq4[2], x3 = xq4[3];
            const int4 x4 = xq4[4], x5 = xq4[5], x6 = xq4[6], x7 = xq4[7];
            i32 vi = (q_half == 0u) ? (-s_xbias[b]) : 0;
            vi = alu_word_w4_t<true>(p0.x, hi0,  x0.x, x0.y, x0.z, x0.w, vi, 0xFFFFu, 5u, 1u, 1u);
            vi = alu_word_w4_t<true>(p0.y, p0.x, x1.x, x1.y, x1.z, x1.w, vi, 0xFFFFu, 5u, 1u, 1u);
            vi = alu_word_w4_t<true>(p0.z, p0.y, x2.x, x2.y, x2.z, x2.w, vi, 0xFFFFu, 5u, 1u, 1u);
            vi = alu_word_w4_t<true>(p0.w, p0.z, x3.x, x3.y, x3.z, x3.w, vi, 0xFFFFu, 5u, 1u, 1u);
            vi = alu_word_w4_t<true>(p1.x, p0.w, x4.x, x4.y, x4.z, x4.w, vi, 0xFFFFu, 5u, 1u, 1u);
            vi = alu_word_w4_t<true>(p1.y, p1.x, x5.x, x5.y, x5.z, x5.w, vi, 0xFFFFu, 5u, 1u, 1u);
            vi = alu_word_w4_t<true>(p1.z, p1.y, x6.x, x6.y, x6.z, x6.w, vi, 0xFFFFu, 5u, 1u, 1u);
            vi = alu_word_w4_t<true>(p1.w, p1.z, x7.x, x7.y, x7.z, x7.w, vi, 0xFFFFu, 5u, 1u, 1u);
            if (active) acc += (float)vi * s_xsc[b];
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16u);
        if (q_half == 0u) smem_u.red[wid][r16] = acc;
        __syncthreads();
        if (wid == 0u && q_half == 0u && active) {
            const float tot = (smem_u.red[0u][r16] + smem_u.red[1u][r16])
                            + (smem_u.red[2u][r16] + smem_u.red[3u][r16])
                            + (smem_u.red[4u][r16] + smem_u.red[5u][r16])
                            + (smem_u.red[6u][r16] + smem_u.red[7u][r16]);
            y_out[row] = tot * (gamma * fp16_to_f32(ld_cs_u16(sc_in + row)));
        }
        return;
    }
    __shared__ union {
        float rht[MAX_NB][256];
        struct {
            u32   hi[32][8];
            float red[32][8];
        } work;
    } smem_u;
    __shared__ alignas(16) i32   s_x[MAX_NB][64];
    __shared__ float s_xsc[MAX_NB];
    __shared__ i32   s_xbias[MAX_NB];

    const u32 mt    = blockIdx.x >> 2u;
    const u32 sub_m = blockIdx.x & 3u;
    if (mt * 32u + sub_m * 8u >= m_orig) return;

    const u32 tid    = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 n_b256 = k_pad >> 8u;
    const i32 bias_v = FAST_F12 ? 30 : (is_ih4 ? 30 : 63);
    const u64 eff_seed = (rht_mode == 0u) ? 0ULL : rht_seed;
    const bool do_full = (rht_mode == 2u) && (eff_seed != 0ULL) && (n_b256 > 1u);

    if (do_full) {
        const float norm = alu_rht_norm_from_nblk(n_b256);
        for (u32 b = wid; b < n_b256; b += 8u) {
            const float* xp = x_f32 + ((size_t)b << 8u) + (lane << 3u);
            float v[8] = {
                __ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3),
                __ldg(xp + 4), __ldg(xp + 5), __ldg(xp + 6), __ldg(xp + 7)
            };
            apply_splitmix_signs8(v, b, lane, eff_seed);
            fwht256_warp_unscaled(v, lane);
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) smem_u.rht[b][(lane << 3u) + i] = v[i];
        }
        __syncthreads();
        alu_fwht_axis_pass_smem<MAX_NB>(smem_u.rht, tid, n_b256, norm);
        __syncthreads();
        for (u32 b = wid; b < n_b256; b += 8u) {
            float v[8];
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = smem_u.rht[b][(lane << 3u) + i];
            alu_quant_warp_to_smem(v, 1.0f, bias_v, s_x[b], &s_xsc[b], &s_xbias[b], lane);
        }
    } else {
        const float scale_mult = (eff_seed != 0ULL) ? 0.0625f : 1.0f;
        for (u32 b = wid; b < n_b256; b += 8u) {
            const float* xp = x_f32 + ((size_t)b << 8u) + (lane << 3u);
            float v[8] = {
                __ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3),
                __ldg(xp + 4), __ldg(xp + 5), __ldg(xp + 6), __ldg(xp + 7)
            };
            if (eff_seed != 0ULL) {
                apply_splitmix_signs8(v, b, lane, eff_seed);
                fwht256_warp_unscaled(v, lane);
            }
            alu_quant_warp_to_smem(v, scale_mult, bias_v, s_x[b], &s_xsc[b], &s_xbias[b], lane);
        }
    }
    __syncthreads();

    const u32 qwid   = tid >> 3u;
    const u32 r8     = tid & 7u;
    const u32 r32    = sub_m * 8u + r8;
    const u32 row    = mt * 32u + r32;
    const bool active = (row < m_orig);
    const u32 steps  = n_b256 << 2u;

    float acc = 0.0f;
    u32 carry_hi = 0u;
    #pragma unroll 1
    for (u32 base_step = 0u; base_step < steps; base_step += 32u) {
        const u32 step = base_step + qwid;
        const bool s_act = (step < steps);
        uint4 p = make_uint4(0u, 0u, 0u, 0u);
        if (s_act && active) {
            const u32 b = step >> 2u;
            const u32 q = step & 3u;
            const size_t tile_idx = (size_t)mt * n_b256 + b;
            p = ld_cs_u4(w_in + tile_idx * 128u + q * 32u + r32);
        }
        smem_u.work.hi[qwid][r8] = p.w;
        __syncthreads();

        const u32 prev_carry = carry_hi;
        if (base_step + 32u < steps) {
            carry_hi = smem_u.work.hi[31u][r8];
        }
        if (s_act && active) {
            const u32 b = step >> 2u;
            const u32 q = step & 3u;
            const u32 hi = (qwid > 0u) ? smem_u.work.hi[qwid - 1u][r8] : prev_carry;
            const i32* xq = s_x[b] + (q << 4u);
            i32 vi = (q == 0u) ? -s_xbias[b] : 0;
            vi = alu_word_w4_t<FAST_F12>(p.x, hi,  xq[ 0], xq[ 1], xq[ 2], xq[ 3], vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(p.y, p.x, xq[ 4], xq[ 5], xq[ 6], xq[ 7], vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(p.z, p.y, xq[ 8], xq[ 9], xq[10], xq[11], vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(p.w, p.z, xq[12], xq[13], xq[14], xq[15], vi, tr_mask, fold_sh, use_f12, is_ih4);
            acc += (float)vi * s_xsc[b];
        }
        __syncthreads();
    }

    smem_u.work.red[qwid][r8] = acc;
    __syncthreads();
    if (qwid < 4u && active) {
        float sum = 0.0f;
        #pragma unroll
        for (u32 k = 0u; k < 8u; ++k) sum += smem_u.work.red[qwid * 8u + k][r8];
        smem_u.work.red[qwid][r8] = sum;
    }
    __syncthreads();
    if (qwid == 0u && active) {
        const float tot = (smem_u.work.red[0u][r8] + smem_u.work.red[1u][r8])
                        + (smem_u.work.red[2u][r8] + smem_u.work.red[3u][r8]);
        y_out[row] = tot * (gamma * fp16_to_f32(ld_cs_u16(sc_in + row)));
    }
}

template <bool FAST_F12>
__device__ __forceinline__ void moe_gu_alu_b1_impl(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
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
    if (FAST_F12) {
        __shared__ float s_rg[8][32], s_ru[8][32];
        const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
        const u32 mt = blockIdx.x, slot = blockIdx.y;
        if (slot >= top_k || mt >= ((inter_stride + 31u) >> 5u)) return;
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

        const bool active  = (row < eff_m);
        const u32  n_b256  = in_dim >> 8u;
        const uint4* gw    = reinterpret_cast<const uint4*>(exp.gw);
        const u16*   gs    = reinterpret_cast<const u16*>(exp.gs);
        const uint4* uw    = reinterpret_cast<const uint4*>(exp.uw);
        const u16*   us    = reinterpret_cast<const u16*>(exp.us);

        float gsum = 0.0f, usum = 0.0f;
        for (u32 b = wid; b < n_b256; b += 8u) {
            const i32* xb = x_i8 + ((size_t)b << 6u);
            const i32 b_sum = (x_sum != nullptr)
                ? __ldg(x_sum + b)
                : compute_block_sum_warp(__ldg(xb + lane), __ldg(xb + 32u + lane));
            const i32 b_bias = b_sum * 30;
            const size_t tile_idx = (size_t)mt * n_b256 + b;
            i32 gi = -b_bias, ui = -b_bias;
            u32 g_hi = (active && b > 0u)
                ? (ld_cs_u32(reinterpret_cast<const u32*>(gw + ((size_t)mt * n_b256 + b - 1u) * 128u + 96u + lane) + 3u) & 0xFFFu)
                : 0u;
            u32 u_hi = (active && b > 0u)
                ? (ld_cs_u32(reinterpret_cast<const u32*>(uw + ((size_t)mt * n_b256 + b - 1u) * 128u + 96u + lane) + 3u) & 0xFFFu)
                : 0u;
            uint4 gp = active ? ld_cs_u4(gw + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u);
            uint4 up = active ? ld_cs_u4(uw + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                const uint4 gp_nxt = (active && q < 3u) ? ld_cs_u4(gw + tile_idx * 128u + (q + 1u) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 up_nxt = (active && q < 3u) ? ld_cs_u4(uw + tile_idx * 128u + (q + 1u) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
                const int4* xq4 = reinterpret_cast<const int4*>(xb + (q << 4u));
                const int4 xv0 = __ldg(xq4 + 0), xv1 = __ldg(xq4 + 1), xv2 = __ldg(xq4 + 2), xv3 = __ldg(xq4 + 3);
                gi = alu_word_w4_t<true>(gp.x, g_hi, xv0.x, xv0.y, xv0.z, xv0.w, gi, 0xFFFFu, 5u, 1u, 1u);
                ui = alu_word_w4_t<true>(up.x, u_hi, xv0.x, xv0.y, xv0.z, xv0.w, ui, 0xFFFFu, 5u, 1u, 1u);
                gi = alu_word_w4_t<true>(gp.y, gp.x, xv1.x, xv1.y, xv1.z, xv1.w, gi, 0xFFFFu, 5u, 1u, 1u);
                ui = alu_word_w4_t<true>(up.y, up.x, xv1.x, xv1.y, xv1.z, xv1.w, ui, 0xFFFFu, 5u, 1u, 1u);
                gi = alu_word_w4_t<true>(gp.z, gp.y, xv2.x, xv2.y, xv2.z, xv2.w, gi, 0xFFFFu, 5u, 1u, 1u);
                ui = alu_word_w4_t<true>(up.z, up.y, xv2.x, xv2.y, xv2.z, xv2.w, ui, 0xFFFFu, 5u, 1u, 1u);
                gi = alu_word_w4_t<true>(gp.w, gp.z, xv3.x, xv3.y, xv3.z, xv3.w, gi, 0xFFFFu, 5u, 1u, 1u);
                ui = alu_word_w4_t<true>(up.w, up.z, xv3.x, xv3.y, xv3.z, xv3.w, ui, 0xFFFFu, 5u, 1u, 1u);
                g_hi = gp.w; u_hi = up.w;
                gp = gp_nxt; up = up_nxt;
            }
            if (active) {
                const float xscb = __ldg(x_sc + b);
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
                const float gf = ((s_rg[0][lane] + s_rg[1][lane]) + (s_rg[2][lane] + s_rg[3][lane])
                                + (s_rg[4][lane] + s_rg[5][lane]) + (s_rg[6][lane] + s_rg[7][lane])) * (gamma * gs_r);
                const float uf = ((s_ru[0][lane] + s_ru[1][lane]) + (s_ru[2][lane] + s_ru[3][lane])
                                + (s_ru[4][lane] + s_ru[5][lane]) + (s_ru[6][lane] + s_ru[7][lane])) * (gamma * us_r);
                h_out[(size_t)slot * inter_stride + row] = (gf / (1.0f + expf(-gf))) * uf;
            } else {
                h_out[(size_t)slot * inter_stride + row] = 0.0f;
            }
        }
        return;
    }
    __shared__ float s_rg[4][32], s_ru[4][32];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 mt = blockIdx.x, slot = blockIdx.y;
    if (slot >= top_k || mt >= ((inter_stride + 31u) >> 5u)) return;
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
    const bool active  = (row < eff_m);
    const u32  n_b256  = in_dim >> 8u;
    const i32  bias_v  = FAST_F12 ? 30 : (is_ih4 ? 30 : 63);
    const uint4* gw    = reinterpret_cast<const uint4*>(exp.gw);
    const u16*   gs    = reinterpret_cast<const u16*>(exp.gs);
    const uint4* uw    = reinterpret_cast<const uint4*>(exp.uw);
    const u16*   us    = reinterpret_cast<const u16*>(exp.us);

    const u32 b_start = (wid * n_b256) >> 2u;
    const u32 b_end   = ((wid + 1u) * n_b256) >> 2u;

    float gsum = 0.0f, usum = 0.0f;
    u32 g_hi = 0u, u_hi = 0u;
    if (active && b_start < b_end && b_start > 0u) {
        const size_t prev_off = ((size_t)mt * n_b256 + b_start - 1u) * 128u + 96u + lane;
        g_hi = ld_cs_u32(reinterpret_cast<const u32*>(gw + prev_off) + 3u) & 0xFFFu;
        u_hi = ld_cs_u32(reinterpret_cast<const u32*>(uw + prev_off) + 3u) & 0xFFFu;
    }

    for (u32 b = b_start; b < b_end; ++b) {
        const i32* xb = x_i8 + ((size_t)b << 6u);
        const i32 b_sum = (x_sum != nullptr)
            ? __ldg(x_sum + b)
            : compute_block_sum_warp(__ldg(xb + lane), __ldg(xb + 32u + lane));
        const i32 b_bias = b_sum * bias_v;
        const size_t tile_idx = (size_t)mt * n_b256 + b;
        i32 gi = -b_bias, ui = -b_bias;
        uint4 gp = active ? ld_cs_u4(gw + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u);
        uint4 up = active ? ld_cs_u4(uw + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 1
        for (u32 q = 0u; q < 4u; ++q) {
            const uint4 gp_nxt = (active && q < 3u) ? ld_cs_u4(gw + tile_idx * 128u + (q + 1u) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 up_nxt = (active && q < 3u) ? ld_cs_u4(uw + tile_idx * 128u + (q + 1u) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const i32* xq = xb + (q << 4u);
            const i32 xv0 = __ldg(xq +  0), xv1 = __ldg(xq +  1), xv2 = __ldg(xq +  2), xv3 = __ldg(xq +  3);
            const i32 xv4 = __ldg(xq +  4), xv5 = __ldg(xq +  5), xv6 = __ldg(xq +  6), xv7 = __ldg(xq +  7);
            const i32 xv8 = __ldg(xq +  8), xv9 = __ldg(xq +  9), xvA = __ldg(xq + 10), xvB = __ldg(xq + 11);
            const i32 xvC = __ldg(xq + 12), xvD = __ldg(xq + 13), xvE = __ldg(xq + 14), xvF = __ldg(xq + 15);
            gi = alu_word_w4_t<FAST_F12>(gp.x, g_hi, xv0, xv1, xv2, xv3, gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_word_w4_t<FAST_F12>(up.x, u_hi, xv0, xv1, xv2, xv3, ui, tr_mask, fold_sh, use_f12, is_ih4);
            gi = alu_word_w4_t<FAST_F12>(gp.y, gp.x, xv4, xv5, xv6, xv7, gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_word_w4_t<FAST_F12>(up.y, up.x, xv4, xv5, xv6, xv7, ui, tr_mask, fold_sh, use_f12, is_ih4);
            gi = alu_word_w4_t<FAST_F12>(gp.z, gp.y, xv8, xv9, xvA, xvB, gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_word_w4_t<FAST_F12>(up.z, up.y, xv8, xv9, xvA, xvB, ui, tr_mask, fold_sh, use_f12, is_ih4);
            gi = alu_word_w4_t<FAST_F12>(gp.w, gp.z, xvC, xvD, xvE, xvF, gi, tr_mask, fold_sh, use_f12, is_ih4);
            ui = alu_word_w4_t<FAST_F12>(up.w, up.z, xvC, xvD, xvE, xvF, ui, tr_mask, fold_sh, use_f12, is_ih4);
            g_hi = gp.w;
            u_hi = up.w;
            gp = gp_nxt;
            up = up_nxt;
        }
        if (active) {
            const float xscb = __ldg(x_sc + b);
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
            const float gf = ((s_rg[0][lane] + s_rg[1][lane]) + (s_rg[2][lane] + s_rg[3][lane])) * (gamma * gs_r);
            const float uf = ((s_ru[0][lane] + s_ru[1][lane]) + (s_ru[2][lane] + s_ru[3][lane])) * (gamma * us_r);
            h_out[(size_t)slot * inter_stride + row] = (gf / (1.0f + expf(-gf))) * uf;
        } else {
            h_out[(size_t)slot * inter_stride + row] = 0.0f;
        }
    }
}

template <bool FAST_F12>
__device__ __forceinline__ void moe_dn_alu_b1_impl(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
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
    __shared__ float s_red[2][32];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 mt = blockIdx.x, slot = blockIdx.y;
    if (slot >= top_k || mt >= ((out_dim + 31u) >> 5u)) return;
    const u32 row = mt * 32u + lane;
    const bool active = (row < out_dim);
    const i32 eid = d_topk_ids[slot];
    if (eid < 0 || (u32)eid >= num_experts) {
        if (wid == 0u && active) y_out[(size_t)slot * out_dim + row] = 0.0f;
        return;
    }
    const DeviceExpertSlotDev exp = d_layer_table[eid];
    if (exp.n_active == 0u || exp.down_padded_k == 0u || exp.dw == 0ULL || exp.ds == 0ULL) {
        if (wid == 0u && active) y_out[(size_t)slot * out_dim + row] = 0.0f;
        return;
    }

    const u32 dk         = (exp.down_padded_k < inter_stride) ? exp.down_padded_k : inter_stride;
    const u32 n_b256     = dk >> 8u;
    const u32 n_b_stride = inter_stride >> 8u;
    const i32 bias_v     = FAST_F12 ? 30 : (is_ih4 ? 30 : 63);
    const uint4* dw      = reinterpret_cast<const uint4*>(exp.dw);
    const u16*   ds      = reinterpret_cast<const u16*>(exp.ds);
    const float  w_exp   = __ldg(d_topk_w + slot) * gamma * (active ? fp16_to_f32(__ldg(ds + row)) : 0.0f);
    const i32*   ha_i8   = h_i8  + (size_t)slot * (inter_stride >> 2u);
    const float* ha_sc   = h_sc  + (size_t)slot * n_b_stride;
    const i32*   ha_sum  = h_sum ? (h_sum + (size_t)slot * n_b_stride) : nullptr;

    const u32 b_start = (n_b256 == 1u) ? wid : ((wid * n_b256) >> 1u);
    const u32 b_end   = (n_b256 == 1u) ? (wid + 1u) : (((wid + 1u) * n_b256) >> 1u);

    float y_acc = 0.0f;
    if (n_b256 == 1u) {
        const i32* hb = ha_i8;
        const i32 b_sum = (ha_sum != nullptr)
            ? __ldg(ha_sum)
            : compute_block_sum_warp(__ldg(hb + lane), __ldg(hb + 32u + lane));
        const size_t tile_idx = (size_t)mt * n_b256;
        const u32 q_beg = wid << 1u;
        const u32 q_end = q_beg + 2u;
        u32 hi = (active && wid == 1u)
            ? (ld_cs_u32(reinterpret_cast<const u32*>(dw + tile_idx * 128u + 32u + lane) + 3u) & 0xFFFu)
            : 0u;
        i32 vi = (wid == 0u) ? -(b_sum * bias_v) : 0;
        uint4 dp = active ? ld_cs_u4(dw + tile_idx * 128u + q_beg * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (u32 q = 0u; q < 2u; ++q) {
            const uint4 dp_nxt = (active && q == 0u)
                ? ld_cs_u4(dw + tile_idx * 128u + (q_beg + 1u) * 32u + lane)
                : make_uint4(0u, 0u, 0u, 0u);
            const int4* xq4 = reinterpret_cast<const int4*>(hb + ((q_beg + q) << 4u));
            const int4 x0 = __ldg(xq4 + 0), x1 = __ldg(xq4 + 1), x2 = __ldg(xq4 + 2), x3 = __ldg(xq4 + 3);
            vi = alu_word_w4_t<FAST_F12>(dp.x, hi,   x0.x, x0.y, x0.z, x0.w, vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(dp.y, dp.x, x1.x, x1.y, x1.z, x1.w, vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(dp.z, dp.y, x2.x, x2.y, x2.z, x2.w, vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(dp.w, dp.z, x3.x, x3.y, x3.z, x3.w, vi, tr_mask, fold_sh, use_f12, is_ih4);
            hi = dp.w;
            dp = dp_nxt;
        }
        (void)q_end;
        if (active) y_acc = ((float)vi * __ldg(ha_sc)) * w_exp;
    } else {
    u32 hi = (active && b_start < b_end && b_start > 0u)
        ? (ld_cs_u32(reinterpret_cast<const u32*>(dw + ((size_t)mt * n_b256 + b_start - 1u) * 128u + 96u + lane) + 3u) & 0xFFFu)
        : 0u;
    for (u32 b = b_start; b < b_end; ++b) {
        const i32* hb = ha_i8 + ((size_t)b << 6u);
        const i32 b_sum = (ha_sum != nullptr)
            ? __ldg(ha_sum + b)
            : compute_block_sum_warp(__ldg(hb + lane), __ldg(hb + 32u + lane));
        const i32 b_bias = b_sum * bias_v;
        const size_t tile_idx = (size_t)mt * n_b256 + b;
        i32 vi = -b_bias;
        uint4 dp = active ? ld_cs_u4(dw + tile_idx * 128u + lane) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            const uint4 dp_nxt = (active && q < 3u) ? ld_cs_u4(dw + tile_idx * 128u + (q + 1u) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            const int4* xq4 = reinterpret_cast<const int4*>(hb + (q << 4u));
            const int4 x0 = __ldg(xq4 + 0), x1 = __ldg(xq4 + 1), x2 = __ldg(xq4 + 2), x3 = __ldg(xq4 + 3);
            vi = alu_word_w4_t<FAST_F12>(dp.x, hi,   x0.x, x0.y, x0.z, x0.w, vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(dp.y, dp.x, x1.x, x1.y, x1.z, x1.w, vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(dp.z, dp.y, x2.x, x2.y, x2.z, x2.w, vi, tr_mask, fold_sh, use_f12, is_ih4);
            vi = alu_word_w4_t<FAST_F12>(dp.w, dp.z, x3.x, x3.y, x3.z, x3.w, vi, tr_mask, fold_sh, use_f12, is_ih4);
            hi = dp.w;
            dp = dp_nxt;
        }
        if (active) y_acc += ((float)vi * __ldg(ha_sc + b)) * w_exp;
    }
    }
    s_red[wid][lane] = y_acc;
    __syncthreads();
    if (wid == 0u && active) {
        y_out[(size_t)slot * out_dim + row] = s_red[0][lane] + s_red[1][lane];
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void gemv_dense_alu_f12_b1_fused_k2048(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const float* __restrict__ x_f32, float* __restrict__ y_out,
    u32 m_orig, u32 k_pad, float gamma, u64 rht_seed, u32 rht_mode
) {
    gemv_dense_alu_b1_fused_impl<true, 8u>(
        w_in, sc_in, x_f32, y_out, m_orig, k_pad, gamma, rht_seed, rht_mode, 0xFFFFu, 5u, 1u, 1u);
}

extern "C" __global__ __launch_bounds__(256, 2)
void gemv_dense_alu_f12_b1_fused_k4096(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const float* __restrict__ x_f32, float* __restrict__ y_out,
    u32 m_orig, u32 k_pad, float gamma, u64 rht_seed, u32 rht_mode
) {
    gemv_dense_alu_b1_fused_impl<true, 16u>(
        w_in, sc_in, x_f32, y_out, m_orig, k_pad, gamma, rht_seed, rht_mode, 0xFFFFu, 5u, 1u, 1u);
}

extern "C" __global__ __launch_bounds__(256, 4)
void gemv_dense_alu_generic_b1_fused_k2048(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const float* __restrict__ x_f32, float* __restrict__ y_out,
    u32 m_orig, u32 k_pad, float gamma, u64 rht_seed, u32 rht_mode,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4
) {
    gemv_dense_alu_b1_fused_impl<false, 8u>(
        w_in, sc_in, x_f32, y_out, m_orig, k_pad, gamma, rht_seed, rht_mode, tr_mask, fold_sh, use_f12, is_ih4);
}

extern "C" __global__ __launch_bounds__(256, 2)
void gemv_dense_alu_generic_b1_fused_k4096(
    const uint4* __restrict__ w_in, const u16* __restrict__ sc_in,
    const float* __restrict__ x_f32, float* __restrict__ y_out,
    u32 m_orig, u32 k_pad, float gamma, u64 rht_seed, u32 rht_mode,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4
) {
    gemv_dense_alu_b1_fused_impl<false, 16u>(
        w_in, sc_in, x_f32, y_out, m_orig, k_pad, gamma, rht_seed, rht_mode, tr_mask, fold_sh, use_f12, is_ih4);
}

extern "C" __global__ __launch_bounds__(256, 4)
void moe_gu_alu_f12_b1_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table, const i32* __restrict__ d_topk_ids,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ h_out, u32 top_k, u32 inter_stride, u32 in_dim,
    float gamma, u32 num_experts
) {
    moe_gu_alu_b1_impl<true>(
        d_layer_table, d_topk_ids, x_i8, x_sc, x_sum, h_out,
        top_k, inter_stride, in_dim, gamma, 0xFFFFu, 5u, 1u, 1u, num_experts);
}

extern "C" __global__ __launch_bounds__(128, 8)
void moe_gu_alu_generic_b1_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table, const i32* __restrict__ d_topk_ids,
    const i32* __restrict__ x_i8, const float* __restrict__ x_sc, const i32* __restrict__ x_sum,
    float* __restrict__ h_out, u32 top_k, u32 inter_stride, u32 in_dim, float gamma,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4, u32 num_experts
) {
    moe_gu_alu_b1_impl<false>(
        d_layer_table, d_topk_ids, x_i8, x_sc, x_sum, h_out,
        top_k, inter_stride, in_dim, gamma, tr_mask, fold_sh, use_f12, is_ih4, num_experts);
}

extern "C" __global__ __launch_bounds__(64, 16)
void moe_dn_alu_f12_b1_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table, const i32* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_w, const i32* __restrict__ h_i8, const float* __restrict__ h_sc,
    const i32* __restrict__ h_sum, float* __restrict__ y_out,
    u32 top_k, u32 out_dim, u32 inter_stride, float gamma, u32 num_experts
) {
    moe_dn_alu_b1_impl<true>(
        d_layer_table, d_topk_ids, d_topk_w, h_i8, h_sc, h_sum, y_out,
        top_k, out_dim, inter_stride, gamma, 0xFFFFu, 5u, 1u, 1u, num_experts);
}

extern "C" __global__ __launch_bounds__(64, 16)
void moe_dn_alu_generic_b1_dev(
    const DeviceExpertSlotDev* __restrict__ d_layer_table, const i32* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_w, const i32* __restrict__ h_i8, const float* __restrict__ h_sc,
    const i32* __restrict__ h_sum, float* __restrict__ y_out,
    u32 top_k, u32 out_dim, u32 inter_stride, float gamma,
    u32 tr_mask, u32 fold_sh, u32 use_f12, u32 is_ih4, u32 num_experts
) {
    moe_dn_alu_b1_impl<false>(
        d_layer_table, d_topk_ids, d_topk_w, h_i8, h_sc, h_sum, y_out,
        top_k, out_dim, inter_stride, gamma, tr_mask, fold_sh, use_f12, is_ih4, num_experts);
}
