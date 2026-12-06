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
//    Static unrolled register butterflies for K = 512, 1024, 2048, 4096 (loc=0B)
// =============================================================================

// K = 512 (n_blk = 2, 64 threads, 2 KB SMEM)
extern "C" __global__ __launch_bounds__(64, 8)
void rht_full_f32_k512(
    const float* __restrict__ x_in,
    float*       __restrict__ y_out,
    u32 n_rows,
    u64 rht_seed,
    int inverse
) {
    const u32 row = blockIdx.x;
    if (row >= n_rows) return;
    __shared__ float s_buf[2][256];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const float* xr = x_in + (size_t)row * 512ULL;
    float* yr = y_out + (size_t)row * 512ULL;
    const float norm = 0.04419417382415922f; // 1 / sqrt(512)

    if (!inverse) {
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(wid << 8u) + (lane << 3u) + i];
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
        __syncthreads();
        for (u32 idx = tid; idx < 256u; idx += 64u) {
            float a = s_buf[0][idx], b = s_buf[1][idx];
            fwht2_reg(a, b);
            yr[idx] = a * norm;
            yr[256u + idx] = b * norm;
        }
    } else {
        for (u32 idx = tid; idx < 256u; idx += 64u) {
            float a = xr[idx], b = xr[256u + idx];
            fwht2_reg(a, b);
            s_buf[0][idx] = a;
            s_buf[1][idx] = b;
        }
        __syncthreads();
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[wid][(lane << 3u) + i];
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] *= norm;
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) yr[(wid << 8u) + (lane << 3u) + i] = v[i];
    }
}

extern "C" __global__ __launch_bounds__(64, 8)
void rht_full_quant_i8_k512(
    const float* __restrict__ x_in,
    i32*         __restrict__ out_xi8,
    float*       __restrict__ out_sc,
    i32*         __restrict__ out_sum,
    u32 n_batch,
    u64 rht_seed
) {
    const u32 batch = blockIdx.x;
    if (batch >= n_batch) return;
    __shared__ float s_buf[2][256];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const float* xr = x_in + (size_t)batch * 512ULL;
    const float norm = 0.04419417382415922f;

    float v[8];
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(wid << 8u) + (lane << 3u) + i];
    apply_splitmix_signs8(v, wid, lane, rht_seed);
    fwht256_warp_unscaled(v, lane);
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
    __syncthreads();
    for (u32 idx = tid; idx < 256u; idx += 64u) {
        float a = s_buf[0][idx], b = s_buf[1][idx];
        fwht2_reg(a, b);
        s_buf[0][idx] = a * norm;
        s_buf[1][idx] = b * norm;
    }
    __syncthreads();
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[wid][(lane << 3u) + i];
    i32* dst_w = out_xi8 + (size_t)batch * 128ULL + ((size_t)wid << 6u);
    const size_t blk_idx = (size_t)batch * 2ULL + wid;
    quant_warp_i8_sum(v, 1.0f, dst_w, out_sc + blk_idx, out_sum ? (out_sum + blk_idx) : nullptr, lane);
}

// K = 1024 (n_blk = 4, 128 threads, 4 KB SMEM)
extern "C" __global__ __launch_bounds__(128, 6)
void rht_full_f32_k1024(
    const float* __restrict__ x_in,
    float*       __restrict__ y_out,
    u32 n_rows,
    u64 rht_seed,
    int inverse
) {
    const u32 row = blockIdx.x;
    if (row >= n_rows) return;
    __shared__ float s_buf[4][256];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const float* xr = x_in + (size_t)row * 1024ULL;
    float* yr = y_out + (size_t)row * 1024ULL;
    const float norm = 0.03125f; // 1 / 32

    if (!inverse) {
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(wid << 8u) + (lane << 3u) + i];
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
        __syncthreads();
        for (u32 idx = tid; idx < 256u; idx += 128u) {
            float t0 = s_buf[0][idx], t1 = s_buf[1][idx], t2 = s_buf[2][idx], t3 = s_buf[3][idx];
            fwht4_reg(t0, t1, t2, t3);
            yr[0u + idx] = t0 * norm; yr[256u + idx] = t1 * norm;
            yr[512u + idx] = t2 * norm; yr[768u + idx] = t3 * norm;
        }
    } else {
        for (u32 idx = tid; idx < 256u; idx += 128u) {
            float t0 = xr[0u + idx], t1 = xr[256u + idx], t2 = xr[512u + idx], t3 = xr[768u + idx];
            fwht4_reg(t0, t1, t2, t3);
            s_buf[0][idx] = t0; s_buf[1][idx] = t1; s_buf[2][idx] = t2; s_buf[3][idx] = t3;
        }
        __syncthreads();
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[wid][(lane << 3u) + i];
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] *= norm;
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) yr[(wid << 8u) + (lane << 3u) + i] = v[i];
    }
}

extern "C" __global__ __launch_bounds__(128, 6)
void rht_full_quant_i8_k1024(
    const float* __restrict__ x_in,
    i32*         __restrict__ out_xi8,
    float*       __restrict__ out_sc,
    i32*         __restrict__ out_sum,
    u32 n_batch,
    u64 rht_seed
) {
    const u32 batch = blockIdx.x;
    if (batch >= n_batch) return;
    __shared__ float s_buf[4][256];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const float* xr = x_in + (size_t)batch * 1024ULL;
    const float norm = 0.03125f;

    float v[8];
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(wid << 8u) + (lane << 3u) + i];
    apply_splitmix_signs8(v, wid, lane, rht_seed);
    fwht256_warp_unscaled(v, lane);
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
    __syncthreads();
    for (u32 idx = tid; idx < 256u; idx += 128u) {
        float t0 = s_buf[0][idx], t1 = s_buf[1][idx], t2 = s_buf[2][idx], t3 = s_buf[3][idx];
        fwht4_reg(t0, t1, t2, t3);
        s_buf[0][idx] = t0 * norm; s_buf[1][idx] = t1 * norm;
        s_buf[2][idx] = t2 * norm; s_buf[3][idx] = t3 * norm;
    }
    __syncthreads();
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[wid][(lane << 3u) + i];
    i32* dst_w = out_xi8 + (size_t)batch * 256ULL + ((size_t)wid << 6u);
    const size_t blk_idx = (size_t)batch * 4ULL + wid;
    quant_warp_i8_sum(v, 1.0f, dst_w, out_sc + blk_idx, out_sum ? (out_sum + blk_idx) : nullptr, lane);
}

// K = 2048 (n_blk = 8, 256 threads, 8 KB SMEM)
extern "C" __global__ __launch_bounds__(256, 4)
void rht_full_f32_k2048(
    const float* __restrict__ x_in,
    float*       __restrict__ y_out,
    u32 n_rows,
    u64 rht_seed,
    int inverse
) {
    const u32 row = blockIdx.x;
    if (row >= n_rows) return;
    __shared__ float s_buf[8][256];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const float* xr = x_in + (size_t)row * 2048ULL;
    float* yr = y_out + (size_t)row * 2048ULL;
    const float norm = 0.02209708691207961f; // 1 / sqrt(2048)

    if (!inverse) {
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(wid << 8u) + (lane << 3u) + i];
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
        __syncthreads();
        float t0 = s_buf[0][tid], t1 = s_buf[1][tid], t2 = s_buf[2][tid], t3 = s_buf[3][tid];
        float t4 = s_buf[4][tid], t5 = s_buf[5][tid], t6 = s_buf[6][tid], t7 = s_buf[7][tid];
        fwht8_reg(t0, t1, t2, t3, t4, t5, t6, t7);
        yr[   0u + tid] = t0 * norm; yr[ 256u + tid] = t1 * norm;
        yr[ 512u + tid] = t2 * norm; yr[ 768u + tid] = t3 * norm;
        yr[1024u + tid] = t4 * norm; yr[1280u + tid] = t5 * norm;
        yr[1536u + tid] = t6 * norm; yr[1792u + tid] = t7 * norm;
    } else {
        float t0 = xr[   0u + tid], t1 = xr[ 256u + tid], t2 = xr[ 512u + tid], t3 = xr[ 768u + tid];
        float t4 = xr[1024u + tid], t5 = xr[1280u + tid], t6 = xr[1536u + tid], t7 = xr[1792u + tid];
        fwht8_reg(t0, t1, t2, t3, t4, t5, t6, t7);
        s_buf[0][tid] = t0; s_buf[1][tid] = t1; s_buf[2][tid] = t2; s_buf[3][tid] = t3;
        s_buf[4][tid] = t4; s_buf[5][tid] = t5; s_buf[6][tid] = t6; s_buf[7][tid] = t7;
        __syncthreads();
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[wid][(lane << 3u) + i];
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] *= norm;
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) yr[(wid << 8u) + (lane << 3u) + i] = v[i];
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void rht_full_quant_i8_k2048(
    const float* __restrict__ x_in,
    i32*         __restrict__ out_xi8,
    float*       __restrict__ out_sc,
    i32*         __restrict__ out_sum,
    u32 n_batch,
    u64 rht_seed
) {
    const u32 batch = blockIdx.x;
    if (batch >= n_batch) return;
    __shared__ float s_buf[8][256];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const float* xr = x_in + (size_t)batch * 2048ULL;
    const float norm = 0.02209708691207961f;

    float v[8];
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(wid << 8u) + (lane << 3u) + i];
    apply_splitmix_signs8(v, wid, lane, rht_seed);
    fwht256_warp_unscaled(v, lane);
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
    __syncthreads();
    float t0 = s_buf[0][tid], t1 = s_buf[1][tid], t2 = s_buf[2][tid], t3 = s_buf[3][tid];
    float t4 = s_buf[4][tid], t5 = s_buf[5][tid], t6 = s_buf[6][tid], t7 = s_buf[7][tid];
    fwht8_reg(t0, t1, t2, t3, t4, t5, t6, t7);
    s_buf[0][tid] = t0 * norm; s_buf[1][tid] = t1 * norm;
    s_buf[2][tid] = t2 * norm; s_buf[3][tid] = t3 * norm;
    s_buf[4][tid] = t4 * norm; s_buf[5][tid] = t5 * norm;
    s_buf[6][tid] = t6 * norm; s_buf[7][tid] = t7 * norm;
    __syncthreads();
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[wid][(lane << 3u) + i];
    i32* dst_w = out_xi8 + (size_t)batch * 512ULL + ((size_t)wid << 6u);
    const size_t blk_idx = (size_t)batch * 8ULL + wid;
    quant_warp_i8_sum(v, 1.0f, dst_w, out_sc + blk_idx, out_sum ? (out_sum + blk_idx) : nullptr, lane);
}

// K = 4096 (n_blk = 16, 256 threads, 16 KB SMEM)
extern "C" __global__ __launch_bounds__(256, 2)
void rht_full_f32_k4096(
    const float* __restrict__ x_in,
    float*       __restrict__ y_out,
    u32 n_rows,
    u64 rht_seed,
    int inverse
) {
    const u32 row = blockIdx.x;
    if (row >= n_rows) return;
    __shared__ float s_buf[16][256];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const float* xr = x_in + (size_t)row * 4096ULL;
    float* yr = y_out + (size_t)row * 4096ULL;
    const float norm = 0.015625f; // 1 / 64

    if (!inverse) {
        #pragma unroll
        for (u32 p = 0u; p < 2u; ++p) {
            const u32 b = wid + p * 8u;
            float v[8];
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(b << 8u) + (lane << 3u) + i];
            apply_splitmix_signs8(v, b, lane, rht_seed);
            fwht256_warp_unscaled(v, lane);
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) s_buf[b][(lane << 3u) + i] = v[i];
        }
        __syncthreads();
        float a0 = s_buf[ 0][tid], a1 = s_buf[ 1][tid], a2 = s_buf[ 2][tid], a3 = s_buf[ 3][tid];
        float a4 = s_buf[ 4][tid], a5 = s_buf[ 5][tid], a6 = s_buf[ 6][tid], a7 = s_buf[ 7][tid];
        float b0 = s_buf[ 8][tid], b1 = s_buf[ 9][tid], b2 = s_buf[10][tid], b3 = s_buf[11][tid];
        float b4 = s_buf[12][tid], b5 = s_buf[13][tid], b6 = s_buf[14][tid], b7 = s_buf[15][tid];
        fwht8_reg(a0, a1, a2, a3, a4, a5, a6, a7);
        fwht8_reg(b0, b1, b2, b3, b4, b5, b6, b7);
        fwht2_reg(a0, b0); fwht2_reg(a1, b1); fwht2_reg(a2, b2); fwht2_reg(a3, b3);
        fwht2_reg(a4, b4); fwht2_reg(a5, b5); fwht2_reg(a6, b6); fwht2_reg(a7, b7);
        yr[   0u + tid] = a0 * norm; yr[ 256u + tid] = a1 * norm;
        yr[ 512u + tid] = a2 * norm; yr[ 768u + tid] = a3 * norm;
        yr[1024u + tid] = a4 * norm; yr[1280u + tid] = a5 * norm;
        yr[1536u + tid] = a6 * norm; yr[1792u + tid] = a7 * norm;
        yr[2048u + tid] = b0 * norm; yr[2304u + tid] = b1 * norm;
        yr[2560u + tid] = b2 * norm; yr[2816u + tid] = b3 * norm;
        yr[3072u + tid] = b4 * norm; yr[3328u + tid] = b5 * norm;
        yr[3584u + tid] = b6 * norm; yr[3840u + tid] = b7 * norm;
    } else {
        float a0 = xr[   0u + tid], a1 = xr[ 256u + tid], a2 = xr[ 512u + tid], a3 = xr[ 768u + tid];
        float a4 = xr[1024u + tid], a5 = xr[1280u + tid], a6 = xr[1536u + tid], a7 = xr[1792u + tid];
        float b0 = xr[2048u + tid], b1 = xr[2304u + tid], b2 = xr[2560u + tid], b3 = xr[2816u + tid];
        float b4 = xr[3072u + tid], b5 = xr[3328u + tid], b6 = xr[3584u + tid], b7 = xr[3840u + tid];
        fwht8_reg(a0, a1, a2, a3, a4, a5, a6, a7);
        fwht8_reg(b0, b1, b2, b3, b4, b5, b6, b7);
        fwht2_reg(a0, b0); fwht2_reg(a1, b1); fwht2_reg(a2, b2); fwht2_reg(a3, b3);
        fwht2_reg(a4, b4); fwht2_reg(a5, b5); fwht2_reg(a6, b6); fwht2_reg(a7, b7);
        s_buf[ 0][tid] = a0; s_buf[ 1][tid] = a1; s_buf[ 2][tid] = a2; s_buf[ 3][tid] = a3;
        s_buf[ 4][tid] = a4; s_buf[ 5][tid] = a5; s_buf[ 6][tid] = a6; s_buf[ 7][tid] = a7;
        s_buf[ 8][tid] = b0; s_buf[ 9][tid] = b1; s_buf[10][tid] = b2; s_buf[11][tid] = b3;
        s_buf[12][tid] = b4; s_buf[13][tid] = b5; s_buf[14][tid] = b6; s_buf[15][tid] = b7;
        __syncthreads();
        #pragma unroll
        for (u32 p = 0u; p < 2u; ++p) {
            const u32 b = wid + p * 8u;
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

extern "C" __global__ __launch_bounds__(256, 2)
void rht_full_quant_i8_k4096(
    const float* __restrict__ x_in,
    i32*         __restrict__ out_xi8,
    float*       __restrict__ out_sc,
    i32*         __restrict__ out_sum,
    u32 n_batch,
    u64 rht_seed
) {
    const u32 batch = blockIdx.x;
    if (batch >= n_batch) return;
    __shared__ float s_buf[16][256];
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const float* xr = x_in + (size_t)batch * 4096ULL;
    const float norm = 0.015625f;

    #pragma unroll
    for (u32 p = 0u; p < 2u; ++p) {
        const u32 b = wid + p * 8u;
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(b << 8u) + (lane << 3u) + i];
        apply_splitmix_signs8(v, b, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[b][(lane << 3u) + i] = v[i];
    }
    __syncthreads();
    float a0 = s_buf[ 0][tid], a1 = s_buf[ 1][tid], a2 = s_buf[ 2][tid], a3 = s_buf[ 3][tid];
    float a4 = s_buf[ 4][tid], a5 = s_buf[ 5][tid], a6 = s_buf[ 6][tid], a7 = s_buf[ 7][tid];
    float b0 = s_buf[ 8][tid], b1 = s_buf[ 9][tid], b2 = s_buf[10][tid], b3 = s_buf[11][tid];
    float b4 = s_buf[12][tid], b5 = s_buf[13][tid], b6 = s_buf[14][tid], b7 = s_buf[15][tid];
    fwht8_reg(a0, a1, a2, a3, a4, a5, a6, a7);
    fwht8_reg(b0, b1, b2, b3, b4, b5, b6, b7);
    fwht2_reg(a0, b0); fwht2_reg(a1, b1); fwht2_reg(a2, b2); fwht2_reg(a3, b3);
    fwht2_reg(a4, b4); fwht2_reg(a5, b5); fwht2_reg(a6, b6); fwht2_reg(a7, b7);
    s_buf[ 0][tid] = a0 * norm; s_buf[ 1][tid] = a1 * norm;
    s_buf[ 2][tid] = a2 * norm; s_buf[ 3][tid] = a3 * norm;
    s_buf[ 4][tid] = a4 * norm; s_buf[ 5][tid] = a5 * norm;
    s_buf[ 6][tid] = a6 * norm; s_buf[ 7][tid] = a7 * norm;
    s_buf[ 8][tid] = b0 * norm; s_buf[ 9][tid] = b1 * norm;
    s_buf[10][tid] = b2 * norm; s_buf[11][tid] = b3 * norm;
    s_buf[12][tid] = b4 * norm; s_buf[13][tid] = b5 * norm;
    s_buf[14][tid] = b6 * norm; s_buf[15][tid] = b7 * norm;
    __syncthreads();

    #pragma unroll
    for (u32 p = 0u; p < 2u; ++p) {
        const u32 b = wid + p * 8u;
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[b][(lane << 3u) + i];
        i32* dst_w = out_xi8 + (size_t)batch * 1024ULL + ((size_t)b << 6u);
        const size_t blk_idx = (size_t)batch * 16ULL + b;
        quant_warp_i8_sum(v, 1.0f, dst_w, out_sc + blk_idx, out_sum ? (out_sum + blk_idx) : nullptr, lane);
    }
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

// Fast small-inter kernel (64 threads, 2 KB SMEM): handles inter_stride <= 512 (Drama-3!)
extern "C" __global__ __launch_bounds__(64, 8)
void rht_moe_down_prep_q2_512(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ h_in,
    i32*                       __restrict__ h_out_i8,
    float*                     __restrict__ h_out_sc,
    i32*                       __restrict__ h_out_sum,
    u32 n_slots,
    u32 inter_stride,
    u64 rht_seed,
    u32 rht_mode, // 0=none, 1=rht_256, 2=rht_full
    u32 num_experts
) {
    const u32 slot = blockIdx.x;
    if (slot >= n_slots) return;

    __shared__ float s_buf[2][256];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 n_b_stride = inter_stride >> 8u;

    const i32 eid = d_topk_ids[slot];
    u32 dk = 0u;
    if (eid >= 0 && (u32)eid < num_experts) {
        const DeviceExpertSlotDev info = d_layer_table[eid];
        if (info.n_active > 0u) {
            dk = info.down_padded_k;
        }
    }
    if (dk > inter_stride) dk = inter_stride;
    const u32 n_b = dk >> 8u;

    i32*   dst_i8_base  = h_out_i8  + (size_t)slot * (inter_stride >> 2u);
    float* dst_sc_base  = h_out_sc  + (size_t)slot * n_b_stride;
    i32*   dst_sum_base = h_out_sum ? (h_out_sum + (size_t)slot * n_b_stride) : nullptr;

    if (n_b == 0u) {
        if (tid < n_b_stride) {
            dst_sc_base[tid] = 0.0f;
            if (dst_sum_base != nullptr) dst_sum_base[tid] = 0;
        }
        return;
    }

    const float* xr = h_in + (size_t)slot * inter_stride;
    if (n_b == 1u) {
        if (wid == 0u) {
            float v[8];
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(lane << 3u) + i];
            float rht_norm = 1.0f;
            if (rht_mode != 0u && rht_seed != 0ULL) {
                apply_splitmix_signs8(v, 0u, lane, rht_seed);
                fwht256_warp_unscaled(v, lane);
                rht_norm = 0.0625f;
            }
            quant_warp_i8_sum(v, rht_norm, dst_i8_base, dst_sc_base, dst_sum_base, lane);
        } else if (lane == 0u && n_b_stride > 1u) {
            dst_sc_base[1] = 0.0f;
            if (dst_sum_base != nullptr) dst_sum_base[1] = 0;
        }
        return;
    }

    // n_b == 2 (dk == 512)
    float v[8];
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(wid << 8u) + (lane << 3u) + i];

    if (rht_mode == 2u && rht_seed != 0ULL) {
        const float norm = 0.04419417382415922f; // 1 / sqrt(512)
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
        __syncthreads();
        for (u32 idx = tid; idx < 256u; idx += 64u) {
            float a = s_buf[0][idx], b = s_buf[1][idx];
            fwht2_reg(a, b);
            s_buf[0][idx] = a * norm;
            s_buf[1][idx] = b * norm;
        }
        __syncthreads();
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = s_buf[wid][(lane << 3u) + i];
        quant_warp_i8_sum(
            v, 1.0f,
            dst_i8_base + ((size_t)wid << 6u),
            dst_sc_base + wid,
            dst_sum_base ? (dst_sum_base + wid) : nullptr,
            lane
        );
    } else {
        float rht_norm = 1.0f;
        if (rht_mode != 0u && rht_seed != 0ULL) {
            apply_splitmix_signs8(v, wid, lane, rht_seed);
            fwht256_warp_unscaled(v, lane);
            rht_norm = 0.0625f;
        }
        quant_warp_i8_sum(
            v, rht_norm,
            dst_i8_base + ((size_t)wid << 6u),
            dst_sc_base + wid,
            dst_sum_base ? (dst_sum_base + wid) : nullptr,
            lane
        );
    }
}

extern "C" __global__ __launch_bounds__(64, 8)
void rht_moe_down_prep_f32_512(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ h_in,
    float*                     __restrict__ h_out,
    u32 n_slots,
    u32 inter_stride,
    u64 rht_seed,
    u32 rht_mode, // 0=none, 1=rht_256, 2=rht_full
    u32 num_experts
) {
    const u32 slot = blockIdx.x;
    if (slot >= n_slots) return;

    __shared__ float s_buf[2][256];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;

    const i32 eid = d_topk_ids[slot];
    u32 dk = 0u;
    if (eid >= 0 && (u32)eid < num_experts) {
        const DeviceExpertSlotDev info = d_layer_table[eid];
        if (info.n_active > 0u) {
            dk = info.down_padded_k;
        }
    }
    if (dk > inter_stride) dk = inter_stride;
    const u32 n_b = dk >> 8u;

    const float* xr = h_in  + (size_t)slot * inter_stride;
    float*       yr = h_out + (size_t)slot * inter_stride;

    if (n_b == 0u) {
        for (u32 idx = tid; idx < inter_stride; idx += 64u) yr[idx] = 0.0f;
        return;
    }

    if (n_b == 1u) {
        if (wid == 0u) {
            float v[8];
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(lane << 3u) + i];
            if (rht_mode != 0u && rht_seed != 0ULL) {
                apply_splitmix_signs8(v, 0u, lane, rht_seed);
                fwht256_warp_unscaled(v, lane);
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) v[i] *= 0.0625f;
            }
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) yr[(lane << 3u) + i] = v[i];
        } else if (inter_stride > 256u) {
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) yr[256u + (lane << 3u) + i] = 0.0f;
        }
        return;
    }

    // n_b == 2 (dk == 512)
    float v[8];
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(wid << 8u) + (lane << 3u) + i];

    if (rht_mode == 2u && rht_seed != 0ULL) {
        const float norm = 0.04419417382415922f;
        apply_splitmix_signs8(v, wid, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[wid][(lane << 3u) + i] = v[i];
        __syncthreads();
        for (u32 idx = tid; idx < 256u; idx += 64u) {
            float a = s_buf[0][idx], b = s_buf[1][idx];
            fwht2_reg(a, b);
            yr[idx]        = a * norm;
            yr[256u + idx] = b * norm;
        }
    } else {
        if (rht_mode != 0u && rht_seed != 0ULL) {
            apply_splitmix_signs8(v, wid, lane, rht_seed);
            fwht256_warp_unscaled(v, lane);
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] *= 0.0625f;
        }
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) yr[(wid << 8u) + (lane << 3u) + i] = v[i];
    }
}

// General MoE down-prep kernel (256 threads, 16 KB SMEM) supporting inter_stride up to 4096
extern "C" __global__ __launch_bounds__(256, 2)
void rht_moe_down_prep_q2_gen(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ h_in,
    i32*                       __restrict__ h_out_i8,
    float*                     __restrict__ h_out_sc,
    i32*                       __restrict__ h_out_sum,
    u32 n_slots,
    u32 inter_stride,
    u64 rht_seed,
    u32 rht_mode,
    u32 num_experts
) {
    const u32 slot = blockIdx.x;
    if (slot >= n_slots) return;

    __shared__ float s_buf[16][256];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 n_b_stride = inter_stride >> 8u;

    const i32 eid = d_topk_ids[slot];
    u32 dk = 0u;
    if (eid >= 0 && (u32)eid < num_experts) {
        const DeviceExpertSlotDev info = d_layer_table[eid];
        if (info.n_active > 0u) dk = info.down_padded_k;
    }
    if (dk > inter_stride) dk = inter_stride;
    const u32 n_b = dk >> 8u;

    const float* xr           = h_in      + (size_t)slot * inter_stride;
    i32*         dst_i8_base  = h_out_i8  + (size_t)slot * (inter_stride >> 2u);
    float*       dst_sc_base  = h_out_sc  + (size_t)slot * n_b_stride;
    i32*         dst_sum_base = h_out_sum ? (h_out_sum + (size_t)slot * n_b_stride) : nullptr;

    if (n_b == 0u) {
        for (u32 b = tid; b < n_b_stride; b += 256u) {
            dst_sc_base[b] = 0.0f;
            if (dst_sum_base != nullptr) dst_sum_base[b] = 0;
        }
        return;
    }

    const bool full_pow2 = (rht_mode == 2u) && (rht_seed != 0ULL) &&
                           (n_b == 2u || n_b == 4u || n_b == 8u || n_b == 16u);
    if (!full_pow2) {
        for (u32 b = wid; b < n_b; b += 8u) {
            float v[8];
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(b << 8u) + (lane << 3u) + i];
            float rht_norm = 1.0f;
            if (rht_mode != 0u && rht_seed != 0ULL) {
                apply_splitmix_signs8(v, b, lane, rht_seed);
                fwht256_warp_unscaled(v, lane);
                rht_norm = 0.0625f;
            }
            quant_warp_i8_sum(
                v, rht_norm,
                dst_i8_base + ((size_t)b << 6u),
                dst_sc_base + b,
                dst_sum_base ? (dst_sum_base + b) : nullptr,
                lane
            );
        }
        return;
    }

    for (u32 b = wid; b < n_b; b += 8u) {
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(b << 8u) + (lane << 3u) + i];
        apply_splitmix_signs8(v, b, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[b][(lane << 3u) + i] = v[i];
    }
    __syncthreads();

    if (n_b == 2u) {
        const float norm = 0.04419417382415922f;
        float a = s_buf[0][tid], b = s_buf[1][tid];
        fwht2_reg(a, b);
        s_buf[0][tid] = a * norm; s_buf[1][tid] = b * norm;
    } else if (n_b == 4u) {
        const float norm = 0.03125f;
        float t0 = s_buf[0][tid], t1 = s_buf[1][tid], t2 = s_buf[2][tid], t3 = s_buf[3][tid];
        fwht4_reg(t0, t1, t2, t3);
        s_buf[0][tid] = t0 * norm; s_buf[1][tid] = t1 * norm;
        s_buf[2][tid] = t2 * norm; s_buf[3][tid] = t3 * norm;
    } else if (n_b == 8u) {
        const float norm = 0.02209708691207961f;
        float t0 = s_buf[0][tid], t1 = s_buf[1][tid], t2 = s_buf[2][tid], t3 = s_buf[3][tid];
        float t4 = s_buf[4][tid], t5 = s_buf[5][tid], t6 = s_buf[6][tid], t7 = s_buf[7][tid];
        fwht8_reg(t0, t1, t2, t3, t4, t5, t6, t7);
        s_buf[0][tid] = t0 * norm; s_buf[1][tid] = t1 * norm;
        s_buf[2][tid] = t2 * norm; s_buf[3][tid] = t3 * norm;
        s_buf[4][tid] = t4 * norm; s_buf[5][tid] = t5 * norm;
        s_buf[6][tid] = t6 * norm; s_buf[7][tid] = t7 * norm;
    } else {
        const float norm = 0.015625f;
        float a0 = s_buf[ 0][tid], a1 = s_buf[ 1][tid], a2 = s_buf[ 2][tid], a3 = s_buf[ 3][tid];
        float a4 = s_buf[ 4][tid], a5 = s_buf[ 5][tid], a6 = s_buf[ 6][tid], a7 = s_buf[ 7][tid];
        float b0 = s_buf[ 8][tid], b1 = s_buf[ 9][tid], b2 = s_buf[10][tid], b3 = s_buf[11][tid];
        float b4 = s_buf[12][tid], b5 = s_buf[13][tid], b6 = s_buf[14][tid], b7 = s_buf[15][tid];
        fwht8_reg(a0, a1, a2, a3, a4, a5, a6, a7);
        fwht8_reg(b0, b1, b2, b3, b4, b5, b6, b7);
        fwht2_reg(a0, b0); fwht2_reg(a1, b1); fwht2_reg(a2, b2); fwht2_reg(a3, b3);
        fwht2_reg(a4, b4); fwht2_reg(a5, b5); fwht2_reg(a6, b6); fwht2_reg(a7, b7);
        s_buf[ 0][tid] = a0 * norm; s_buf[ 1][tid] = a1 * norm;
        s_buf[ 2][tid] = a2 * norm; s_buf[ 3][tid] = a3 * norm;
        s_buf[ 4][tid] = a4 * norm; s_buf[ 5][tid] = a5 * norm;
        s_buf[ 6][tid] = a6 * norm; s_buf[ 7][tid] = a7 * norm;
        s_buf[ 8][tid] = b0 * norm; s_buf[ 9][tid] = b1 * norm;
        s_buf[10][tid] = b2 * norm; s_buf[11][tid] = b3 * norm;
        s_buf[12][tid] = b4 * norm; s_buf[13][tid] = b5 * norm;
        s_buf[14][tid] = b6 * norm; s_buf[15][tid] = b7 * norm;
    }
    __syncthreads();

    for (u32 b = wid; b < n_b; b += 8u) {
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

extern "C" __global__ __launch_bounds__(256, 2)
void rht_moe_down_prep_f32_gen(
    const DeviceExpertSlotDev* __restrict__ d_layer_table,
    const i32*                 __restrict__ d_topk_ids,
    const float*               __restrict__ h_in,
    float*                     __restrict__ h_out,
    u32 n_slots,
    u32 inter_stride,
    u64 rht_seed,
    u32 rht_mode,
    u32 num_experts
) {
    const u32 slot = blockIdx.x;
    if (slot >= n_slots) return;

    __shared__ float s_buf[16][256];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;

    const i32 eid = d_topk_ids[slot];
    u32 dk = 0u;
    if (eid >= 0 && (u32)eid < num_experts) {
        const DeviceExpertSlotDev info = d_layer_table[eid];
        if (info.n_active > 0u) dk = info.down_padded_k;
    }
    if (dk > inter_stride) dk = inter_stride;
    const u32 n_b = dk >> 8u;

    const float* xr = h_in  + (size_t)slot * inter_stride;
    float*       yr = h_out + (size_t)slot * inter_stride;

    if (n_b == 0u) {
        for (u32 idx = tid; idx < inter_stride; idx += 256u) yr[idx] = 0.0f;
        return;
    }

    const bool full_pow2 = (rht_mode == 2u) && (rht_seed != 0ULL) &&
                           (n_b == 2u || n_b == 4u || n_b == 8u || n_b == 16u);
    if (!full_pow2) {
        for (u32 b = wid; b < n_b; b += 8u) {
            float v[8];
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(b << 8u) + (lane << 3u) + i];
            if (rht_mode != 0u && rht_seed != 0ULL) {
                apply_splitmix_signs8(v, b, lane, rht_seed);
                fwht256_warp_unscaled(v, lane);
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) v[i] *= 0.0625f;
            }
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) yr[(b << 8u) + (lane << 3u) + i] = v[i];
        }
        return;
    }

    for (u32 b = wid; b < n_b; b += 8u) {
        float v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) v[i] = xr[(b << 8u) + (lane << 3u) + i];
        apply_splitmix_signs8(v, b, lane, rht_seed);
        fwht256_warp_unscaled(v, lane);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s_buf[b][(lane << 3u) + i] = v[i];
    }
    __syncthreads();

    if (n_b == 2u) {
        const float norm = 0.04419417382415922f;
        float a = s_buf[0][tid], b = s_buf[1][tid];
        fwht2_reg(a, b);
        yr[tid] = a * norm; yr[256u + tid] = b * norm;
    } else if (n_b == 4u) {
        const float norm = 0.03125f;
        float t0 = s_buf[0][tid], t1 = s_buf[1][tid], t2 = s_buf[2][tid], t3 = s_buf[3][tid];
        fwht4_reg(t0, t1, t2, t3);
        yr[0u + tid] = t0 * norm; yr[256u + tid] = t1 * norm;
        yr[512u + tid] = t2 * norm; yr[768u + tid] = t3 * norm;
    } else if (n_b == 8u) {
        const float norm = 0.02209708691207961f;
        float t0 = s_buf[0][tid], t1 = s_buf[1][tid], t2 = s_buf[2][tid], t3 = s_buf[3][tid];
        float t4 = s_buf[4][tid], t5 = s_buf[5][tid], t6 = s_buf[6][tid], t7 = s_buf[7][tid];
        fwht8_reg(t0, t1, t2, t3, t4, t5, t6, t7);
        yr[   0u + tid] = t0 * norm; yr[ 256u + tid] = t1 * norm;
        yr[ 512u + tid] = t2 * norm; yr[ 768u + tid] = t3 * norm;
        yr[1024u + tid] = t4 * norm; yr[1280u + tid] = t5 * norm;
        yr[1536u + tid] = t6 * norm; yr[1792u + tid] = t7 * norm;
    } else {
        const float norm = 0.015625f;
        float a0 = s_buf[ 0][tid], a1 = s_buf[ 1][tid], a2 = s_buf[ 2][tid], a3 = s_buf[ 3][tid];
        float a4 = s_buf[ 4][tid], a5 = s_buf[ 5][tid], a6 = s_buf[ 6][tid], a7 = s_buf[ 7][tid];
        float b0 = s_buf[ 8][tid], b1 = s_buf[ 9][tid], b2 = s_buf[10][tid], b3 = s_buf[11][tid];
        float b4 = s_buf[12][tid], b5 = s_buf[13][tid], b6 = s_buf[14][tid], b7 = s_buf[15][tid];
        fwht8_reg(a0, a1, a2, a3, a4, a5, a6, a7);
        fwht8_reg(b0, b1, b2, b3, b4, b5, b6, b7);
        fwht2_reg(a0, b0); fwht2_reg(a1, b1); fwht2_reg(a2, b2); fwht2_reg(a3, b3);
        fwht2_reg(a4, b4); fwht2_reg(a5, b5); fwht2_reg(a6, b6); fwht2_reg(a7, b7);
        yr[   0u + tid] = a0 * norm; yr[ 256u + tid] = a1 * norm;
        yr[ 512u + tid] = a2 * norm; yr[ 768u + tid] = a3 * norm;
        yr[1024u + tid] = a4 * norm; yr[1280u + tid] = a5 * norm;
        yr[1536u + tid] = a6 * norm; yr[1792u + tid] = a7 * norm;
        yr[2048u + tid] = b0 * norm; yr[2304u + tid] = b1 * norm;
        yr[2560u + tid] = b2 * norm; yr[2816u + tid] = b3 * norm;
        yr[3072u + tid] = b4 * norm; yr[3328u + tid] = b5 * norm;
        yr[3584u + tid] = b6 * norm; yr[3840u + tid] = b7 * norm;
    }
}
