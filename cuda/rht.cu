// Orbiq Engine — Orthogonal Randomized Hadamard Transform (RHT-256 / RHT-Full)
//                & Device-Indexed MoE Down-Prep Kernels (`cuda/rht.cu`)
//
// Bit-exact SplitMix64 sign math matching `OMOE_V1_SPEC.md` §2 and `orbiq-moe/rht.cu`.
// Header-free, `fast_math = false`, `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`.

#include "common.cuh"

// =============================================================================
// 1. Dedicated External RHT-256 + Symmetric INT8 Quant + Exact int32 Block Sum
// =============================================================================
extern "C" __global__ __launch_bounds__(32, 8)
void rht256_quant_i8_sum_kernel(
    const float* __restrict__ x_in,
    i32*         __restrict__ out_xi8,
    float*       __restrict__ out_sc,
    i32*         __restrict__ out_sum,
    u32 n_batch,
    u32 k_dim,
    u64 rht_seed
) {
    const u32 batch = blockIdx.x;
    const u32 b = blockIdx.y;
    const u32 n_b256 = k_dim >> 8u;
    if (batch >= n_batch || b >= n_b256) return;

    const u32 lane = threadIdx.x & 31u;
    const float4* xr4 = reinterpret_cast<const float4*>(
        x_in + (size_t)batch * k_dim + ((size_t)b << 8u) + (lane << 3u));
    const float4 f0 = xr4[0];
    const float4 f1 = xr4[1];
    float v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};

    float rht_norm = 1.0f;
    if (rht_seed != 0ULL) {
        apply_splitmix_signs8(v, b, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        rht_norm = 0.0625f;
    }

    i32* dst_w = out_xi8 + (size_t)batch * (k_dim >> 2u) + ((size_t)b << 6u);
    const size_t blk_idx = (size_t)batch * n_b256 + b;
    quant_warp_i8_sum(v, rht_norm, dst_w, out_sc + blk_idx, out_sum ? (out_sum + blk_idx) : nullptr, lane);
}

// =============================================================================
// 2. Batched RHT-256 Forward / Inverse (FP32)
// =============================================================================
extern "C" __global__ __launch_bounds__(32, 8)
void rht256_f32_kernel(
    const float* __restrict__ x_in,
    float*       __restrict__ y_out,
    u32 n_rows,
    u32 k_dim,
    u64 rht_seed,
    int inverse
) {
    const u32 row = blockIdx.x;
    const u32 b = blockIdx.y;
    const u32 n_b256 = k_dim >> 8u;
    if (row >= n_rows || b >= n_b256) return;

    const u32 lane = threadIdx.x & 31u;
    const size_t base = (size_t)row * k_dim + ((size_t)b << 8u) + (lane << 3u);
    float v[8];
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) v[i] = x_in[base + i];

    if (rht_seed != 0ULL) {
        if (!inverse) {
            apply_splitmix_signs8(v, b, lane, rht_seed);
            fwht256_warp_unscaled(v, lane);
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] *= 0.0625f;
        } else {
            fwht256_warp_unscaled(v, lane);
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] *= 0.0625f;
            apply_splitmix_signs8(v, b, lane, rht_seed);
        }
    }

    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) y_out[base + i] = v[i];
}

// =============================================================================
// 3. Single-Launch CTA RHT-Full Forward/Inverse & Fused RHT-Full->INT8 Quant
//    Template-parameterized for K = 512, 1024, 2048, 4096 (loc=0B)
// =============================================================================

__device__ __forceinline__ float rht_norm_from_nblk(u32 n_b) {
    if (n_b == 2u) return 0.04419417382415922f; // 1 / sqrt(512)
    if (n_b == 4u) return 0.03125f;             // 1 / sqrt(1024)
    if (n_b == 8u) return 0.02209708691207961f; // 1 / sqrt(2048)
    return 0.015625f;                           // 1 / sqrt(4096)
}

template <bool SRC_GLOBAL, bool DST_GLOBAL, u32 N_THREADS, u32 MAX_NB = 16u>
__device__ __forceinline__ void fwht_axis_pass(
    const float* src,
    float s_buf[][256],
    float* dst,
    u32 tid,
    u32 n_b,
    float norm
) {
    auto rd = [&](u32 b, u32 idx) -> float {
        return SRC_GLOBAL ? src[((size_t)b << 8u) + idx] : s_buf[b][idx];
    };
    auto wr = [&](u32 b, u32 idx, float v) {
        if (DST_GLOBAL) dst[((size_t)b << 8u) + idx] = v;
        else            s_buf[b][idx] = v;
    };

    if (MAX_NB == 2u || n_b == 2u) {
        for (u32 idx = tid; idx < 256u; idx += N_THREADS) {
            float a = rd(0u, idx), b = rd(1u, idx);
            fwht2_reg(a, b);
            wr(0u, idx, a * norm); wr(1u, idx, b * norm);
        }
    } else if (MAX_NB >= 4u && n_b == 4u) {
        for (u32 idx = tid; idx < 256u; idx += N_THREADS) {
            float t0 = rd(0u, idx), t1 = rd(1u, idx), t2 = rd(2u, idx), t3 = rd(3u, idx);
            fwht4_reg(t0, t1, t2, t3);
            wr(0u, idx, t0 * norm); wr(1u, idx, t1 * norm);
            wr(2u, idx, t2 * norm); wr(3u, idx, t3 * norm);
        }
    } else if (MAX_NB >= 8u && n_b == 8u) {
        for (u32 idx = tid; idx < 256u; idx += N_THREADS) {
            float t0 = rd(0u, idx), t1 = rd(1u, idx), t2 = rd(2u, idx), t3 = rd(3u, idx);
            float t4 = rd(4u, idx), t5 = rd(5u, idx), t6 = rd(6u, idx), t7 = rd(7u, idx);
            fwht8_reg(t0, t1, t2, t3, t4, t5, t6, t7);
            wr(0u, idx, t0 * norm); wr(1u, idx, t1 * norm);
            wr(2u, idx, t2 * norm); wr(3u, idx, t3 * norm);
            wr(4u, idx, t4 * norm); wr(5u, idx, t5 * norm);
            wr(6u, idx, t6 * norm); wr(7u, idx, t7 * norm);
        }
    } else if (MAX_NB >= 16u) {
        for (u32 idx = tid; idx < 256u; idx += N_THREADS) {
            float a0 = rd( 0u, idx), a1 = rd( 1u, idx), a2 = rd( 2u, idx), a3 = rd( 3u, idx);
            float a4 = rd( 4u, idx), a5 = rd( 5u, idx), a6 = rd( 6u, idx), a7 = rd( 7u, idx);
            float b0 = rd( 8u, idx), b1 = rd( 9u, idx), b2 = rd(10u, idx), b3 = rd(11u, idx);
            float b4 = rd(12u, idx), b5 = rd(13u, idx), b6 = rd(14u, idx), b7 = rd(15u, idx);
            fwht8_reg(a0, a1, a2, a3, a4, a5, a6, a7);
            fwht8_reg(b0, b1, b2, b3, b4, b5, b6, b7);
            fwht2_reg(a0, b0); fwht2_reg(a1, b1); fwht2_reg(a2, b2); fwht2_reg(a3, b3);
            fwht2_reg(a4, b4); fwht2_reg(a5, b5); fwht2_reg(a6, b6); fwht2_reg(a7, b7);
            wr( 0u, idx, a0 * norm); wr( 1u, idx, a1 * norm);
            wr( 2u, idx, a2 * norm); wr( 3u, idx, a3 * norm);
            wr( 4u, idx, a4 * norm); wr( 5u, idx, a5 * norm);
            wr( 6u, idx, a6 * norm); wr( 7u, idx, a7 * norm);
            wr( 8u, idx, b0 * norm); wr( 9u, idx, b1 * norm);
            wr(10u, idx, b2 * norm); wr(11u, idx, b3 * norm);
            wr(12u, idx, b4 * norm); wr(13u, idx, b5 * norm);
            wr(14u, idx, b6 * norm); wr(15u, idx, b7 * norm);
        }
    }
}

template <u32 N_BLK, u32 N_THREADS>
__device__ __forceinline__ void rht_full_f32_impl(
    const float* __restrict__ x_in,
    float*       __restrict__ y_out,
    u32 n_rows,
    u64 rht_seed,
    int inverse
) {
    const u32 row = blockIdx.x;
    if (row >= n_rows) return;
    __shared__ float s_buf[N_BLK][256];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    constexpr u32 N_WARPS = N_THREADS >> 5u;
    const size_t k_dim = (size_t)N_BLK << 8u;
    const float* xr = x_in + (size_t)row * k_dim;
    float*       yr = y_out + (size_t)row * k_dim;
    const float  norm = rht_norm_from_nblk(N_BLK);

    if (!inverse) {
        #pragma unroll
        for (u32 b = wid; b < N_BLK; b += N_WARPS) {
            float v[8];
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(b << 8u) + (lane << 3u) + i];
            apply_splitmix_signs8(v, b, lane, rht_seed);
            fwht256_warp_unscaled(v, lane);
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) s_buf[b][(lane << 3u) + i] = v[i];
        }
        __syncthreads();
        fwht_axis_pass<false, true, N_THREADS>(nullptr, s_buf, yr, tid, N_BLK, norm);
    } else {
        fwht_axis_pass<true, false, N_THREADS>(xr, s_buf, nullptr, tid, N_BLK, 1.0f);
        __syncthreads();
        #pragma unroll
        for (u32 b = wid; b < N_BLK; b += N_WARPS) {
            float v[8];
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[b][(lane << 3u) + i];
            fwht256_warp_unscaled(v, lane);
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] *= norm;
            apply_splitmix_signs8(v, b, lane, rht_seed);
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) yr[(b << 8u) + (lane << 3u) + i] = v[i];
        }
    }
}

template <u32 N_BLK, u32 N_THREADS>
__device__ __forceinline__ void rht_full_quant_i8_impl(
    const float* __restrict__ x_in,
    i32*         __restrict__ out_xi8,
    float*       __restrict__ out_sc,
    i32*         __restrict__ out_sum,
    u32 n_batch,
    u64 rht_seed
) {
    const u32 batch = blockIdx.x;
    if (batch >= n_batch) return;
    __shared__ float s_buf[N_BLK][256];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    constexpr u32 N_WARPS = N_THREADS >> 5u;
    const float* xr = x_in + (size_t)batch * ((size_t)N_BLK << 8u);
    const float  norm = rht_norm_from_nblk(N_BLK);

    #pragma unroll
    for (u32 b = wid; b < N_BLK; b += N_WARPS) {
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(b << 8u) + (lane << 3u) + i];
        apply_splitmix_signs8(v, b, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[b][(lane << 3u) + i] = v[i];
    }
    __syncthreads();
    fwht_axis_pass<false, false, N_THREADS>(nullptr, s_buf, nullptr, tid, N_BLK, norm);
    __syncthreads();
    #pragma unroll
    for (u32 b = wid; b < N_BLK; b += N_WARPS) {
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[b][(lane << 3u) + i];
        i32* dst_w = out_xi8 + (size_t)batch * ((size_t)N_BLK << 6u) + ((size_t)b << 6u);
        const size_t blk_idx = (size_t)batch * N_BLK + b;
        quant_warp_i8_sum(v, 1.0f, dst_w, out_sc + blk_idx, out_sum ? (out_sum + blk_idx) : nullptr, lane);
    }
}

extern "C" __global__ __launch_bounds__(64, 8)
void rht_full_f32_k512(const float* __restrict__ x_in, float* __restrict__ y_out, u32 n_rows, u64 rht_seed, int inverse) {
    rht_full_f32_impl<2u, 64u>(x_in, y_out, n_rows, rht_seed, inverse);
}

extern "C" __global__ __launch_bounds__(64, 8)
void rht_full_quant_i8_k512(
    const float* __restrict__ x_in, i32* __restrict__ out_xi8, float* __restrict__ out_sc,
    i32* __restrict__ out_sum, u32 n_batch, u64 rht_seed
) {
    rht_full_quant_i8_impl<2u, 64u>(x_in, out_xi8, out_sc, out_sum, n_batch, rht_seed);
}

extern "C" __global__ __launch_bounds__(128, 6)
void rht_full_f32_k1024(const float* __restrict__ x_in, float* __restrict__ y_out, u32 n_rows, u64 rht_seed, int inverse) {
    rht_full_f32_impl<4u, 128u>(x_in, y_out, n_rows, rht_seed, inverse);
}

extern "C" __global__ __launch_bounds__(128, 6)
void rht_full_quant_i8_k1024(
    const float* __restrict__ x_in, i32* __restrict__ out_xi8, float* __restrict__ out_sc,
    i32* __restrict__ out_sum, u32 n_batch, u64 rht_seed
) {
    rht_full_quant_i8_impl<4u, 128u>(x_in, out_xi8, out_sc, out_sum, n_batch, rht_seed);
}

extern "C" __global__ __launch_bounds__(256, 4)
void rht_full_f32_k2048(const float* __restrict__ x_in, float* __restrict__ y_out, u32 n_rows, u64 rht_seed, int inverse) {
    rht_full_f32_impl<8u, 256u>(x_in, y_out, n_rows, rht_seed, inverse);
}

extern "C" __global__ __launch_bounds__(256, 4)
void rht_full_quant_i8_k2048(
    const float* __restrict__ x_in, i32* __restrict__ out_xi8, float* __restrict__ out_sc,
    i32* __restrict__ out_sum, u32 n_batch, u64 rht_seed
) {
    rht_full_quant_i8_impl<8u, 256u>(x_in, out_xi8, out_sc, out_sum, n_batch, rht_seed);
}

// Fused Zero-Centered/Standard RMSNorm + Full RHT + int8 Quantization for K == 2048.
// Reads x_in & norm_w ONCE, optionally emits normalized FP32 `out_norm_or_null` for shared FP16 consumers.
extern "C" __global__ __launch_bounds__(256, 4)
void rht_full_rmsnorm_quant_i8_k2048(
    const float* __restrict__ x_in,
    const void*  __restrict__ norm_w,
    float eps,
    i32 zero_centered,
    i32 w_is_f32,
    float*       __restrict__ out_norm_or_null,
    i32*         __restrict__ out_xi8,
    float*       __restrict__ out_sc,
    i32*         __restrict__ out_sum,
    u32 n_batch,
    u64 rht_seed
) {
    const u32 batch = blockIdx.x;
    if (batch >= n_batch) return;
    __shared__ float s_buf[8][256];
    __shared__ float s_sq[8];

    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;
    const float* xr = x_in + (size_t)batch * 2048u;
    float*       nr = (out_norm_or_null != nullptr) ? (out_norm_or_null + (size_t)batch * 2048u) : nullptr;

    float v[8];
    float lsq = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        const float x = xr[(wid << 8u) + (lane << 3u) + i];
        v[i] = x;
        lsq = fmaf(x, x, lsq);
    }
    lsq = warp_reduce_sum_f32(lsq);
    if (lane == 0u) s_sq[wid] = lsq;
    __syncthreads();

    const float tot_sq = ((s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3])) +
                         ((s_sq[4] + s_sq[5]) + (s_sq[6] + s_sq[7]));
    const float inv_rms = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);

    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        const u32 col = (wid << 8u) + (lane << 3u) + i;
        float w = 1.0f;
        if (norm_w != nullptr) {
            w = read_weight_f32_or_one(norm_w, col, w_is_f32);
            if (zero_centered != 0) w += 1.0f;
        }
        const float nv = v[i] * inv_rms * w;
        v[i] = nv;
        if (nr != nullptr) nr[col] = nv;
    }

    apply_splitmix_signs8(v, wid, lane, rht_seed);
    fwht256_warp_unscaled(v, lane);
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
    __syncthreads();

    const float norm = rht_norm_from_nblk(8u);
    fwht_axis_pass<false, false, 256u>(nullptr, s_buf, nullptr, tid, 8u, norm);
    __syncthreads();

    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[wid][(lane << 3u) + i];
    i32* dst_w = out_xi8 + (size_t)batch * 512u + ((size_t)wid << 6u);
    const size_t blk_idx = (size_t)batch * 8u + wid;
    quant_warp_i8_sum(v, 1.0f, dst_w, out_sc + blk_idx, out_sum ? (out_sum + blk_idx) : nullptr, lane);
}

// Fused Drama-3 MTP [RMSNorm(E + optional_unseen), RMSNorm(H)] + (NONE / RHT-256 / RHT-Full) + int8 Quant (H == 2048, K == 4096).
// Eliminates intermediate `d_mtp_eh_cat` global write/read and merges two kernel launches into one.
extern "C" __global__ __launch_bounds__(512, 2)
void mtp_eh_cat_rht256_quant_i8_k2048(
    const float* __restrict__ h_f32,
    const i32*   __restrict__ code_ptr_or_null,
    i32 direct_code,
    i32 is_sem,
    const u16*   __restrict__ emb_table_f16,
    i32 vocab_size,
    const float* __restrict__ unseen_f32_or_null,
    const void*  __restrict__ enorm_w,
    const void*  __restrict__ hnorm_w,
    i32 w_is_f32,
    float eps,
    i32 zero_centered,
    const i32*   __restrict__ sem_slot_ids_or_null,
    i32*         __restrict__ out_xi8,
    float*       __restrict__ out_sc,
    i32*         __restrict__ out_sum,
    u32 n_batch,
    u64 rht_seed,
    u32 rht_mode
) {
    const u32 batch = blockIdx.x;
    if (batch >= n_batch) return;
    __shared__ float s_buf[16][256];
    __shared__ float s_sq_e[8];
    __shared__ float s_sq_h[8];

    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;
    const bool is_h = (wid >= 8u);
    const u32 hwid = wid & 7u;
    const u32 blk_col = (hwid << 8u) + (lane << 3u);
    const u32 c8_idx  = (hwid << 5u) + lane;
    const u32 c4_idx  = c8_idx << 1u;

    float v[8];
    if (!is_h) {
        const bool sem_enabled = (is_sem != 0) &&
            (sem_slot_ids_or_null == nullptr || sem_slot_ids_or_null[batch] >= 0);
        const i32 code = sem_enabled ? (code_ptr_or_null != nullptr ? code_ptr_or_null[batch] : direct_code) : -1;
        const bool valid_code = (sem_enabled && emb_table_f16 != nullptr && code >= 0 && code < vocab_size);
        const u16* erow = valid_code ? (emb_table_f16 + (size_t)(u32)code * 2048u) : nullptr;
        const float* urow = (unseen_f32_or_null != nullptr) ? (unseen_f32_or_null + (size_t)batch * 2048u) : nullptr;

        if (erow != nullptr) {
            if (((u64)erow & 15ULL) == 0ULL) {
                const uint4 ev = reinterpret_cast<const uint4*>(erow)[c8_idx];
                v[0] = fp16_to_f32((u16)(ev.x & 0xFFFFu));
                v[1] = fp16_to_f32((u16)(ev.x >> 16u));
                v[2] = fp16_to_f32((u16)(ev.y & 0xFFFFu));
                v[3] = fp16_to_f32((u16)(ev.y >> 16u));
                v[4] = fp16_to_f32((u16)(ev.z & 0xFFFFu));
                v[5] = fp16_to_f32((u16)(ev.z >> 16u));
                v[6] = fp16_to_f32((u16)(ev.w & 0xFFFFu));
                v[7] = fp16_to_f32((u16)(ev.w >> 16u));
            } else {
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) v[i] = fp16_to_f32(erow[blk_col + i]);
            }
        } else {
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = 0.0f;
        }
        if (urow != nullptr) {
            if (((u64)urow & 15ULL) == 0ULL) {
                const float4* ur4 = reinterpret_cast<const float4*>(urow);
                const float4 u0 = ur4[c4_idx + 0u];
                const float4 u1 = ur4[c4_idx + 1u];
                v[0] += u0.x; v[1] += u0.y; v[2] += u0.z; v[3] += u0.w;
                v[4] += u1.x; v[5] += u1.y; v[6] += u1.z; v[7] += u1.w;
            } else {
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) v[i] += urow[blk_col + i];
            }
        }
    } else {
        const float* hrow = h_f32 + (size_t)batch * 2048u;
        if (((u64)hrow & 15ULL) == 0ULL) {
            const float4* hr4 = reinterpret_cast<const float4*>(hrow);
            const float4 h0 = hr4[c4_idx + 0u];
            const float4 h1 = hr4[c4_idx + 1u];
            v[0] = h0.x; v[1] = h0.y; v[2] = h0.z; v[3] = h0.w;
            v[4] = h1.x; v[5] = h1.y; v[6] = h1.z; v[7] = h1.w;
        } else {
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = hrow[blk_col + i];
        }
    }

    float lsq = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) lsq = fmaf(v[i], v[i], lsq);
    lsq = warp_reduce_sum_f32(lsq);
    if (lane == 0u) {
        if (is_h) s_sq_h[hwid] = lsq;
        else      s_sq_e[hwid] = lsq;
    }
    __syncthreads();

    const float tot_sq = is_h
        ? (((s_sq_h[0] + s_sq_h[1]) + (s_sq_h[2] + s_sq_h[3])) +
           ((s_sq_h[4] + s_sq_h[5]) + (s_sq_h[6] + s_sq_h[7])))
        : (((s_sq_e[0] + s_sq_e[1]) + (s_sq_e[2] + s_sq_e[3])) +
           ((s_sq_e[4] + s_sq_e[5]) + (s_sq_e[6] + s_sq_e[7])));
    const float inv_rms = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);
    const void* nw = is_h ? hnorm_w : enorm_w;

    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        float w = read_weight_f32_or_one(nw, blk_col + i, w_is_f32);
        if (nw != nullptr && zero_centered != 0) w += 1.0f;
        v[i] = v[i] * inv_rms * w;
    }

    float q_scale = 1.0f;
    if (rht_mode == 2u && rht_seed != 0ULL) {
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
        __syncthreads();
        const float norm = rht_norm_from_nblk(16u);
        fwht_axis_pass<false, false, 512u>(nullptr, s_buf, nullptr, tid, 16u, norm);
        __syncthreads();
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[wid][(lane << 3u) + i];
    } else if (rht_mode == 1u && rht_seed != 0ULL) {
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        q_scale = 0.0625f;
    }

    i32* dst_w = out_xi8 + (size_t)batch * 1024u + ((size_t)wid << 6u);
    const size_t blk_idx = (size_t)batch * 16u + wid;
    quant_warp_i8_sum(v, q_scale, dst_w, out_sc + blk_idx, out_sum ? (out_sum + blk_idx) : nullptr, lane);
}

// Fused Optional Residual-Add + Zero-Centered/Standard RMSNorm + (NONE / RHT-256 / RHT-Full) + int8 Quant (K == 2048).
// Handles both `res_add_or_null == nullptr` (pure RMSNorm) and residual add:
//   `x_val = h_in + res_add`; optionally writes `x_val` to `out_h_or_null` and normalized FP32 to `out_norm_or_null`.
// When `rht_mode == 0` (NONE) or `rht_mode == 1` (RHT_256), quantizes straight out of warp registers (zero `s_buf` / extra barrier).
extern "C" __global__ __launch_bounds__(256, 4)
void rht_axpy_rmsnorm_quant_i8_k2048(
    const float* __restrict__ h_in,
    const float* __restrict__ res_add_or_null,
    float*       __restrict__ out_h_or_null,
    const void*  __restrict__ norm_w,
    float eps,
    i32 zero_centered,
    i32 w_is_f32,
    float*       __restrict__ out_norm_or_null,
    i32*         __restrict__ out_xi8,
    float*       __restrict__ out_sc,
    i32*         __restrict__ out_sum,
    u32 n_batch,
    u64 rht_seed,
    u32 rht_mode
) {
    const u32 batch = blockIdx.x;
    if (batch >= n_batch) return;
    __shared__ float s_buf[8][256];
    __shared__ float s_sq[8];

    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;
    const size_t row_off = (size_t)batch * 2048u;
    const size_t blk_off = (wid << 8u) + (lane << 3u);
    const float* hr = h_in + row_off + blk_off;

    float v[8];
    {
        const float4 h0 = *reinterpret_cast<const float4*>(hr);
        const float4 h1 = *reinterpret_cast<const float4*>(hr + 4u);
        v[0] = h0.x; v[1] = h0.y; v[2] = h0.z; v[3] = h0.w;
        v[4] = h1.x; v[5] = h1.y; v[6] = h1.z; v[7] = h1.w;
    }
    if (res_add_or_null != nullptr) {
        const float* rr = res_add_or_null + row_off + blk_off;
        const float4 r0 = *reinterpret_cast<const float4*>(rr);
        const float4 r1 = *reinterpret_cast<const float4*>(rr + 4u);
        v[0] += r0.x; v[1] += r0.y; v[2] += r0.z; v[3] += r0.w;
        v[4] += r1.x; v[5] += r1.y; v[6] += r1.z; v[7] += r1.w;
        if (out_h_or_null != nullptr) {
            float* oh = out_h_or_null + row_off + blk_off;
            *reinterpret_cast<float4*>(oh)      = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(oh + 4u) = make_float4(v[4], v[5], v[6], v[7]);
        }
    }

    float lsq = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) lsq = fmaf(v[i], v[i], lsq);
    lsq = warp_reduce_sum_f32(lsq);
    if (lane == 0u) s_sq[wid] = lsq;
    __syncthreads();

    const float tot_sq = ((s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3])) +
                         ((s_sq[4] + s_sq[5]) + (s_sq[6] + s_sq[7]));
    const float inv_rms = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);

    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        const u32 col = (u32)blk_off + i;
        float w = 1.0f;
        if (norm_w != nullptr) {
            w = read_weight_f32_or_one(norm_w, col, w_is_f32);
            if (zero_centered != 0) w += 1.0f;
        }
        v[i] = v[i] * inv_rms * w;
    }
    if (out_norm_or_null != nullptr) {
        float* nr = out_norm_or_null + row_off + blk_off;
        *reinterpret_cast<float4*>(nr)      = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(nr + 4u) = make_float4(v[4], v[5], v[6], v[7]);
    }

    float q_scale = 1.0f;
    if (rht_mode == 2u && rht_seed != 0ULL) {
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
        __syncthreads();
        const float norm = rht_norm_from_nblk(8u);
        fwht_axis_pass<false, false, 256u>(nullptr, s_buf, nullptr, tid, 8u, norm);
        __syncthreads();
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[wid][(lane << 3u) + i];
    } else if (rht_mode == 1u && rht_seed != 0ULL) {
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        q_scale = 0.0625f;
    }

    i32* dst_w = out_xi8 + (size_t)batch * 512u + ((size_t)wid << 6u);
    const size_t blk_idx = (size_t)batch * 8u + wid;
    quant_warp_i8_sum(v, q_scale, dst_w, out_sc + blk_idx, out_sum ? (out_sum + blk_idx) : nullptr, lane);
}

extern "C" __global__ __launch_bounds__(256, 2)
void rht_full_f32_k4096(const float* __restrict__ x_in, float* __restrict__ y_out, u32 n_rows, u64 rht_seed, int inverse) {
    rht_full_f32_impl<16u, 256u>(x_in, y_out, n_rows, rht_seed, inverse);
}

extern "C" __global__ __launch_bounds__(256, 2)
void rht_full_quant_i8_k4096(
    const float* __restrict__ x_in, i32* __restrict__ out_xi8, float* __restrict__ out_sc,
    i32* __restrict__ out_sum, u32 n_batch, u64 rht_seed
) {
    rht_full_quant_i8_impl<16u, 256u>(x_in, out_xi8, out_sc, out_sum, n_batch, rht_seed);
}

// Fused DeltaNet Gated RMSNorm helper for one 16-lane sub-warp pair (`2` heads x `128` dim = `256` dims).
__device__ __forceinline__ void gdn_gnorm_load_silu_k128(
    const float* __restrict__ y_in,
    const float* __restrict__ z_in,
    const void*  __restrict__ norm_w_ptr,
    i32 norm_w_is_f32,
    float eps,
    u32 batch,
    u32 hv,
    u32 hl,
    float (&v)[8]
) {
    const u32 d0 = hl << 3u;
    const size_t off = ((size_t)batch * 32u + hv) * 128u + d0;

    float z[8];
    if ((((u64)(y_in + off) & 15ULL) == 0ULL) && (((u64)(z_in + off) & 15ULL) == 0ULL)) {
        const float4 y0 = *reinterpret_cast<const float4*>(y_in + off);
        const float4 y1 = *reinterpret_cast<const float4*>(y_in + off + 4u);
        const float4 z0 = *reinterpret_cast<const float4*>(z_in + off);
        const float4 z1 = *reinterpret_cast<const float4*>(z_in + off + 4u);
        v[0] = y0.x; v[1] = y0.y; v[2] = y0.z; v[3] = y0.w;
        v[4] = y1.x; v[5] = y1.y; v[6] = y1.z; v[7] = y1.w;
        z[0] = z0.x; z[1] = z0.y; z[2] = z0.z; z[3] = z0.w;
        z[4] = z1.x; z[5] = z1.y; z[6] = z1.z; z[7] = z1.w;
    } else {
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            v[i] = y_in[off + i];
            z[i] = z_in[off + i];
        }
    }

    float sq = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) sq = fmaf(v[i], v[i], sq);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        const float w = (norm_w_ptr != nullptr) ? read_weight_f32_or_one(norm_w_ptr, d0 + i, norm_w_is_f32) : 1.0f;
        const float zv = z[i];
        v[i] = (v[i] * inv_rms * w) * (zv / (1.0f + expf(-zv)));
    }
}

// Fused DeltaNet Gated RMSNorm (32 heads x 128 dim = 4096) + RHT (none / 256 / full) + INT8 Quant.
// Eliminates global write/read of normalized d_attn_out[4096] and saves 30 kernel launches per token.
extern "C" __global__ __launch_bounds__(512, 2)
void orbiq_gdn_gnorm_rht_quant_i8_k4096(
    const float* __restrict__ y_in,
    const float* __restrict__ z_in,
    const void*  __restrict__ norm_w_ptr,
    i32 norm_w_is_f32,
    float eps,
    i32*         __restrict__ out_xi8,
    float*       __restrict__ out_sc,
    i32*         __restrict__ out_sum,
    u32 n_batch,
    u64 rht_seed,
    u32 rht_mode
) {
    const u32 batch = blockIdx.x;
    if (batch >= n_batch) return;
    __shared__ float s_buf[16][256];

    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 hv   = tid >> 4u;
    const u32 hl   = tid & 15u;

    float v[8];
    gdn_gnorm_load_silu_k128(y_in, z_in, norm_w_ptr, norm_w_is_f32, eps, batch, hv, hl, v);

    float q_scale = 1.0f;
    if (rht_mode == 2u && rht_seed != 0ULL) {
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
        __syncthreads();
        const float norm = rht_norm_from_nblk(16u);
        fwht_axis_pass<false, false, 512u, 16u>(nullptr, s_buf, nullptr, tid, 16u, norm);
        __syncthreads();
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[wid][(lane << 3u) + i];
    } else if (rht_mode == 1u && rht_seed != 0ULL) {
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        q_scale = 0.0625f;
    }

    i32* dst_w = out_xi8 + (size_t)batch * 1024u + ((size_t)wid << 6u);
    const size_t blk_idx = (size_t)batch * 16u + wid;
    quant_warp_i8_sum(v, q_scale, dst_w, out_sc + blk_idx, out_sum ? (out_sum + blk_idx) : nullptr, lane);
}

// 16-CTA parallel variant for RHT-256 / NONE (zero shared memory, zero barriers across 16 blocks).
extern "C" __global__ __launch_bounds__(32, 8)
void orbiq_gdn_gnorm_rht256_quant_i8_k4096(
    const float* __restrict__ y_in,
    const float* __restrict__ z_in,
    const void*  __restrict__ norm_w_ptr,
    i32 norm_w_is_f32,
    float eps,
    i32*         __restrict__ out_xi8,
    float*       __restrict__ out_sc,
    i32*         __restrict__ out_sum,
    u32 n_batch,
    u64 rht_seed,
    u32 rht_mode
) {
    const u32 batch = blockIdx.x;
    const u32 wid   = blockIdx.y;
    if (batch >= n_batch || wid >= 16u) return;

    const u32 lane = threadIdx.x & 31u;
    const u32 hv   = (wid << 1u) + (lane >> 4u);
    const u32 hl   = lane & 15u;

    float v[8];
    gdn_gnorm_load_silu_k128(y_in, z_in, norm_w_ptr, norm_w_is_f32, eps, batch, hv, hl, v);

    float q_scale = 1.0f;
    if (rht_mode == 1u && rht_seed != 0ULL) {
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        q_scale = 0.0625f;
    }

    i32* dst_w = out_xi8 + (size_t)batch * 1024u + ((size_t)wid << 6u);
    const size_t blk_idx = (size_t)batch * 16u + wid;
    quant_warp_i8_sum(v, q_scale, dst_w, out_sc + blk_idx, out_sum ? (out_sum + blk_idx) : nullptr, lane);
}

// =============================================================================
// 4. Generic Radix-2 Block-Axis FWHT Stage (supports arbitrary power-of-2 K > 4096)
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void fwht_blk_stage_f32(
    float* __restrict__ data,
    u32 n_rows,
    u32 n_blk,
    u32 step,
    float scale
) {
    const u32 row = blockIdx.x;
    const u32 pair = blockIdx.y;
    const u32 half_blk = n_blk >> 1u;
    if (row >= n_rows || pair >= half_blk) return;

    const u32 group = pair / step;
    const u32 offset = pair - group * step;
    const u32 b0 = group * (step << 1u) + offset;
    const u32 b1 = b0 + step;
    const u32 idx = threadIdx.x;
    const size_t row_off = (size_t)row * ((size_t)n_blk << 8u);
    float* p0 = data + row_off + ((size_t)b0 << 8u) + idx;
    float* p1 = data + row_off + ((size_t)b1 << 8u) + idx;
    const float a = *p0;
    const float b = *p1;
    *p0 = (a + b) * scale;
    *p1 = (a - b) * scale;
}

// =============================================================================
// 5. Device-Indexed MoE Down-Prep Kernels (Zero-Sync Compacted Layer 0 Support)
//    Reads `d_layer_table[d_topk_ids[slot]].down_padded_k` directly on GPU so
//    mixed compacted lengths (e.g., 0, 256, 512) transform with each expert's
//    exact RHT block width.
// =============================================================================

template <bool QUANT_I8, u32 MAX_NB, u32 N_THREADS>
__device__ __forceinline__ void rht_moe_down_prep_impl(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ h_in,
    i32*                       __restrict__ h_out_i8,
    float*                     __restrict__ h_out_sc_or_f32,
    i32*                       __restrict__ h_out_sum,
    u32 n_slots,
    u32 inter_stride,
    u64 rht_seed,
    u32 rht_mode,
    u32 num_experts
) {
    const u32 slot = blockIdx.x;
    if (slot >= n_slots) return;

    __shared__ float s_buf[MAX_NB][256];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;
    constexpr u32 N_WARPS = N_THREADS >> 5u;
    const u32 n_b_stride = inter_stride >> 8u;

    const i32 eid = d_topk_ids[slot];
    u32 dk = 0u;
    if (eid >= 0 && (u32)eid < num_experts) {
        const DeviceExpertSlotDev info = d_layer_table[eid];
        if (info.n_active > 0u) dk = info.down_padded_k;
    }
    if (dk > inter_stride) dk = inter_stride;
    const u32 n_b = dk >> 8u;

    const float* xr           = h_in + (size_t)slot * inter_stride;
    i32*         dst_i8_base  = QUANT_I8 ? (h_out_i8 + (size_t)slot * (inter_stride >> 2u)) : nullptr;
    float*       dst_sc_base  = QUANT_I8 ? (h_out_sc_or_f32 + (size_t)slot * n_b_stride) : nullptr;
    i32*         dst_sum_base = (QUANT_I8 && h_out_sum != nullptr) ? (h_out_sum + (size_t)slot * n_b_stride) : nullptr;
    float*       yr           = QUANT_I8 ? nullptr : (h_out_sc_or_f32 + (size_t)slot * inter_stride);

    if (n_b == 0u) {
        if (QUANT_I8) {
            for (u32 b = tid; b < n_b_stride; b += N_THREADS) {
                dst_sc_base[b] = 0.0f;
                if (dst_sum_base != nullptr) dst_sum_base[b] = 0;
            }
        } else {
            for (u32 idx = tid; idx < inter_stride; idx += N_THREADS) yr[idx] = 0.0f;
        }
        return;
    }

    const bool full_pow2 = (rht_mode == 2u) && (rht_seed != 0ULL) &&
                           (n_b == 2u || n_b == 4u || n_b == 8u || n_b == 16u);
    if (!full_pow2) {
        for (u32 b = wid; b < n_b; b += N_WARPS) {
            float v[8];
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(b << 8u) + (lane << 3u) + i];
            float rht_norm = 1.0f;
            if (rht_mode != 0u && rht_seed != 0ULL) {
                apply_splitmix_signs8(v, b, lane, rht_seed);
                fwht256_warp_unscaled(v, lane);
                rht_norm = 0.0625f;
            }
            if (QUANT_I8) {
                quant_warp_i8_sum(
                    v, rht_norm,
                    dst_i8_base + ((size_t)b << 6u),
                    dst_sc_base + b,
                    dst_sum_base ? (dst_sum_base + b) : nullptr,
                    lane
                );
            } else {
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) yr[(b << 8u) + (lane << 3u) + i] = v[i] * rht_norm;
            }
        }
        if (MAX_NB == 2u && n_b == 1u) {
            if (QUANT_I8) {
                if (wid == 1u && lane == 0u && n_b_stride > 1u) {
                    dst_sc_base[1] = 0.0f;
                    if (dst_sum_base != nullptr) dst_sum_base[1] = 0;
                }
            } else if (inter_stride > 256u && wid == 1u) {
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) yr[256u + (lane << 3u) + i] = 0.0f;
            }
        }
        return;
    }

    for (u32 b = wid; b < n_b; b += N_WARPS) {
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(b << 8u) + (lane << 3u) + i];
        apply_splitmix_signs8(v, b, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[b][(lane << 3u) + i] = v[i];
    }
    __syncthreads();

    fwht_axis_pass<false, !QUANT_I8, N_THREADS, MAX_NB>(
        nullptr, s_buf, yr, tid, n_b, rht_norm_from_nblk(n_b));

    if (QUANT_I8) {
        __syncthreads();
        for (u32 b = wid; b < n_b; b += N_WARPS) {
            float v[8];
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[b][(lane << 3u) + i];
            quant_warp_i8_sum(
                v, 1.0f,
                dst_i8_base + ((size_t)b << 6u),
                dst_sc_base + b,
                dst_sum_base ? (dst_sum_base + b) : nullptr,
                lane
            );
        }
    }
}

extern "C" __global__ __launch_bounds__(64, 8)
void rht_moe_down_prep_q2_512(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ h_in,
    i32*                       __restrict__ h_out_i8,
    float*                     __restrict__ h_out_sc,
    i32*                       __restrict__ h_out_sum,
    u32 n_slots, u32 inter_stride, u64 rht_seed, u32 rht_mode, u32 num_experts
) {
    rht_moe_down_prep_impl<true, 2u, 64u>(
        d_layer_table, d_topk_ids, h_in, h_out_i8, h_out_sc, h_out_sum,
        n_slots, inter_stride, rht_seed, rht_mode, num_experts);
}

extern "C" __global__ __launch_bounds__(64, 8)
void rht_moe_down_prep_f32_512(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ h_in,
    float*                     __restrict__ h_out,
    u32 n_slots, u32 inter_stride, u64 rht_seed, u32 rht_mode, u32 num_experts
) {
    rht_moe_down_prep_impl<false, 2u, 64u>(
        d_layer_table, d_topk_ids, h_in, nullptr, h_out, nullptr,
        n_slots, inter_stride, rht_seed, rht_mode, num_experts);
}

extern "C" __global__ __launch_bounds__(256, 2)
void rht_moe_down_prep_q2_gen(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ h_in,
    i32*                       __restrict__ h_out_i8,
    float*                     __restrict__ h_out_sc,
    i32*                       __restrict__ h_out_sum,
    u32 n_slots, u32 inter_stride, u64 rht_seed, u32 rht_mode, u32 num_experts
) {
    rht_moe_down_prep_impl<true, 16u, 256u>(
        d_layer_table, d_topk_ids, h_in, h_out_i8, h_out_sc, h_out_sum,
        n_slots, inter_stride, rht_seed, rht_mode, num_experts);
}

extern "C" __global__ __launch_bounds__(256, 2)
void rht_moe_down_prep_f32_gen(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ h_in,
    float*                     __restrict__ h_out,
    u32 n_slots, u32 inter_stride, u64 rht_seed, u32 rht_mode, u32 num_experts
) {
    rht_moe_down_prep_impl<false, 16u, 256u>(
        d_layer_table, d_topk_ids, h_in, nullptr, h_out, nullptr,
        n_slots, inter_stride, rht_seed, rht_mode, num_experts);
}

// =============================================================================
// 6. GPU Expert-Slot Grouping Kernel for Grouped MoE Prefill (num_experts <= 511)
//    Zero host sync, zero runtime alloc, arbitrary `total_slots`.
//    Buckets invalid eids (< 0 or >= num_experts) at index `num_experts` (-1 in unique_eids).
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 2)
void moe_group_slots_u32(
    const i32* __restrict__ d_topk_ids,
    i32*       __restrict__ d_sorted_slots,
    i32*       __restrict__ d_unique_eids,
    i32*       __restrict__ d_group_offsets,
    u32*       __restrict__ d_num_groups,
    u32 total_slots,
    u32 num_experts
) {
    if (num_experts > 511u) return;
    __shared__ u32 s_cnt[512];
    __shared__ u32 s_off[512];

    const u32 tid = threadIdx.x;
    for (u32 e = tid; e <= num_experts; e += 256u) {
        s_cnt[e] = 0u;
    }
    __syncthreads();

    for (u32 s = tid; s < total_slots; s += 256u) {
        const i32 eid = d_topk_ids[s];
        const u32 bkt = (eid >= 0 && (u32)eid < num_experts) ? (u32)eid : num_experts;
        atomicAdd(&s_cnt[bkt], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        u32 g = 0u;
        u32 off = 0u;
        for (u32 e = 0u; e <= num_experts; ++e) {
            const u32 c = s_cnt[e];
            if (c > 0u) {
                s_off[e] = off;
                d_unique_eids[g] = (e < num_experts) ? (i32)e : -1;
                d_group_offsets[g] = (i32)off;
                off += c;
                ++g;
            }
        }
        d_group_offsets[g] = (i32)off;
        d_num_groups[0] = g;
    }
    __syncthreads();

    for (u32 s = tid; s < total_slots; s += 256u) {
        const i32 eid = d_topk_ids[s];
        const u32 bkt = (eid >= 0 && (u32)eid < num_experts) ? (u32)eid : num_experts;
        const u32 pos = atomicAdd(&s_off[bkt], 1u);
        d_sorted_slots[pos] = (i32)s;
    }
}

// =============================================================================
// Deterministic Canonical Slot Reduction for Grouped MoE Down+Reduce:
// Sums k = 0..top_k-1 in fixed index order into y_out[b, col] (zero atomicAdd).
// Grid: (ceil(out_dim / 128), batch_size, 1), Block: (128, 1, 1).
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void moe_reduce_slots_f32(
    const float* __restrict__ y_slots,
    float*       __restrict__ y_out,
    u32 batch_size,
    u32 top_k,
    u32 out_dim
) {
    const u32 b   = blockIdx.y;
    const u32 col = blockIdx.x * 128u + threadIdx.x;
    if (b >= batch_size || col >= out_dim) return;
    const float* base = y_slots + (size_t)b * top_k * out_dim + col;
    float acc = 0.0f;
    for (u32 k = 0u; k < top_k; ++k) {
        acc += base[(size_t)k * out_dim];
    }
    y_out[(size_t)b * out_dim + col] = acc;
}
