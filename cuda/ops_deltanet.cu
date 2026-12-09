// Orbiq Engine — Layer 2 Gated DeltaNet Kernels (Recurrent Step + Chunk-64 WY Prefill)
// 100% header-free CUDA (only `common.cuh` + inline PTX), fast_math = false, loc = 0 B.

#include "common.cuh"

// Finite FP16 conversion clamped to [-65504, 65504] with NaN -> 0.0f guard.
__device__ __forceinline__ u16 f32_to_fp16_finite(float f) {
    if (!(f >= -65504.0f && f <= 65504.0f)) {
        f = (f > 65504.0f) ? 65504.0f : ((f < -65504.0f) ? -65504.0f : 0.0f);
    }
    return f32_to_fp16(f);
}

// =============================================================================
// 1. Causal Depthwise Conv1d (k = 4) Step (Batched Decode, Optional Slot Table)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_gdn_conv1d_step_f32(
    const float* __restrict__ qkv_in,
    float* __restrict__ conv_state_io,
    const i32* __restrict__ slot_ids_or_null,
    const void* __restrict__ conv_w,
    i32 conv_w_is_f32,
    float* __restrict__ qkv_conv_out,
    u32 batch,
    u32 conv_dim,
    i32 apply_silu
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 b = blockIdx.y;
    if (b >= batch || c >= conv_dim) return;

    const i32 slot_i = (slot_ids_or_null != nullptr) ? slot_ids_or_null[b] : (i32)b;
    if (slot_i < 0) {
        qkv_conv_out[(unsigned long long)b * conv_dim + c] = 0.0f;
        return;
    }
    const u32 slot = (u32)slot_i;
    float* st = conv_state_io + ((unsigned long long)slot * conv_dim + c) * 3u;
    const u32 w_base = c * 4u;
    const float w0 = read_weight_f32(conv_w, w_base + 0u, conv_w_is_f32);
    const float w1 = read_weight_f32(conv_w, w_base + 1u, conv_w_is_f32);
    const float w2 = read_weight_f32(conv_w, w_base + 2u, conv_w_is_f32);
    const float w3 = read_weight_f32(conv_w, w_base + 3u, conv_w_is_f32);

    const float s0 = st[0];
    const float s1 = st[1];
    const float s2 = st[2];
    const float s3 = qkv_in[(unsigned long long)b * conv_dim + c];
    st[0] = s1;
    st[1] = s2;
    st[2] = s3;

    float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, s3 * w3)));
    if (apply_silu != 0) y = y / (1.0f + expf(-y));
    qkv_conv_out[(unsigned long long)b * conv_dim + c] = y;
}

// =============================================================================
// 2. Causal Depthwise Conv1d (k = 4) Prefill (Single Sequence of Length seq_len)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_gdn_conv1d_prefill_f32(
    const float* __restrict__ qkv_in,
    float* __restrict__ conv_state_io,
    const void* __restrict__ conv_w,
    i32 conv_w_is_f32,
    float* __restrict__ qkv_conv_out,
    u32 seq_len,
    u32 conv_dim,
    i32 apply_silu
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    float* st = conv_state_io + (unsigned long long)c * 3u;
    const u32 w_base = c * 4u;
    const float w0 = read_weight_f32(conv_w, w_base + 0u, conv_w_is_f32);
    const float w1 = read_weight_f32(conv_w, w_base + 1u, conv_w_is_f32);
    const float w2 = read_weight_f32(conv_w, w_base + 2u, conv_w_is_f32);
    const float w3 = read_weight_f32(conv_w, w_base + 3u, conv_w_is_f32);

    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];
    for (u32 t = 0u; t < seq_len; ++t) {
        const float s3 = qkv_in[(unsigned long long)t * conv_dim + c];
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, s3 * w3)));
        if (apply_silu != 0) y = y / (1.0f + expf(-y));
        qkv_conv_out[(unsigned long long)t * conv_dim + c] = y;
        s0 = s1;
        s1 = s2;
        s2 = s3;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// =============================================================================
// 3. 1-Pass Fused Recurrent Gated DeltaNet Step
//    (alpha/beta + prep QKV + 1-pass reg-resident FP32 SSM + Gated RMSNorm)
//    Grid: (n_v, batch), Block: 512 (4 sub-rows x 128 cols; d_h <= 128).
// =============================================================================
extern "C" __global__ __launch_bounds__(512, 1)
void orbiq_gdn_step_fused_f32(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z_in,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const void* __restrict__ a_log_ptr,
    const void* __restrict__ dt_bias_ptr,
    i32 aux_is_f32,
    const void* __restrict__ norm_w_ptr,
    i32 norm_w_is_f32,
    u16* __restrict__ ssm_state_io,
    const i32* __restrict__ slot_ids_or_null,
    float* __restrict__ out_f32,
    u32 batch,
    u32 n_k,
    u32 n_v,
    u32 d_h,
    float eps
) {
    const u32 hv = blockIdx.x;
    const u32 bi = blockIdx.y;
    if (bi >= batch || hv >= n_v || d_h == 0u || d_h > 128u) return;

    const u32 tid  = threadIdx.x;
    const u32 sub  = tid >> 7u;      // 0..3: partition of d_h rows
    const u32 j    = tid & 127u;     // 0..127: coalesced column index
    const i32 slot_i = (slot_ids_or_null != nullptr) ? slot_ids_or_null[bi] : (i32)bi;
    if (slot_i < 0) {
        if (sub == 0u && j < d_h) {
            const unsigned long long out_off = ((unsigned long long)bi * n_v + hv) * d_h + j;
            out_f32[out_off] = 0.0f;
        }
        return;
    }
    const u32 slot = (u32)slot_i;
    const u32 wid  = tid >> 5u;      // 0..15 (sub==0 uses warps 0..3)
    const u32 lane = tid & 31u;
    const u32 hk   = hv / (n_v / n_k);
    const u32 conv_dim = (2u * n_k + n_v) * d_h;
    const float* conv_row = qkv_conv + (unsigned long long)bi * conv_dim;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_part[4][128];

    if (sub == 0u) {
        const float qv = (j < d_h) ? conv_row[(unsigned long long)hk * d_h + j] : 0.0f;
        const float kv = (j < d_h) ? conv_row[((unsigned long long)n_k + hk) * d_h + j] : 0.0f;
        const float vj = (j < d_h) ? conv_row[((unsigned long long)2u * n_k + hv) * d_h + j] : 0.0f;

        const float wq = warp_reduce_sum_f32(qv * qv);
        const float wk = warp_reduce_sum_f32(kv * kv);
        if (lane == 0u) {
            s_red_q[wid] = wq;
            s_red_k[wid] = wk;
        }
        if (j < d_h) {
            s_q[j] = qv;
            s_k[j] = kv;
            s_v[j] = vj;
        }
    }
    __syncthreads();

    const float sq_q  = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
    const float sq_k  = (s_red_k[0] + s_red_k[1]) + (s_red_k[2] + s_red_k[3]);
    const float inv_q = rsqrtf(sq_q + 1e-6f) * rsqrtf((float)d_h);
    const float inv_k = rsqrtf(sq_k + 1e-6f);

    if (sub == 0u && j < d_h) {
        s_q[j] *= inv_q;
        s_k[j] *= inv_k;
    }
    __syncthreads();

    const float a_log = read_weight_f32(a_log_ptr, hv, aux_is_f32);
    const float dt_b  = read_weight_f32(dt_bias_ptr, hv, aux_is_f32);
    const float av    = a_in[(unsigned long long)bi * n_v + hv] + dt_b;
    const float sp    = (av > 20.0f) ? av : log1pf(expf(av));
    const float alpha = expf(-expf(a_log) * sp);
    const float beta  = 1.0f / (1.0f + expf(-b_in[(unsigned long long)bi * n_v + hv]));

    u16* sh = ssm_state_io + (((unsigned long long)slot * n_v + hv) * d_h) * d_h;

    // 1-pass DRAM read of FP16 SSM state: cache 32 elements/thread in FP32 registers,
    // reduce pred across the 4 row partitions in SMEM, update + emit y_part, store FP16.
    float st[32];
    float pred_part = 0.0f;
    if (j < d_h) {
        #pragma unroll
        for (u32 r = 0u; r < 32u; ++r) {
            const u32 c = sub + (r << 2u);
            if (c < d_h) {
                const float val = fp16_to_f32(sh[(unsigned long long)c * d_h + j]);
                st[r] = val;
                pred_part = fmaf(val, s_k[c], pred_part);
            } else {
                st[r] = 0.0f;
            }
        }
        s_part[sub][j] = pred_part;
    }
    __syncthreads();

    float yj_part = 0.0f;
    if (j < d_h) {
        const float pred  = (s_part[0][j] + s_part[1][j]) + (s_part[2][j] + s_part[3][j]);
        const float delta = beta * (s_v[j] - alpha * pred);
        #pragma unroll
        for (u32 r = 0u; r < 32u; ++r) {
            const u32 c = sub + (r << 2u);
            if (c < d_h) {
                const float val = fmaf(alpha, st[r], delta * s_k[c]);
                sh[(unsigned long long)c * d_h + j] = f32_to_fp16_finite(val);
                yj_part = fmaf(val, s_q[c], yj_part);
            }
        }
    }
    __syncthreads();
    if (j < d_h) {
        s_part[sub][j] = yj_part;
    }
    __syncthreads();

    // Fused Gated RMSNorm (standard non-zero-centered norm_w * SiLU(z)) on sub == 0
    const float yj = (sub == 0u && j < d_h)
        ? ((s_part[0][j] + s_part[1][j]) + (s_part[2][j] + s_part[3][j]))
        : 0.0f;
    if (sub == 0u) {
        const float wy = warp_reduce_sum_f32(yj * yj);
        if (lane == 0u) s_red_q[wid] = wy;
    }
    __syncthreads();

    if (sub == 0u && j < d_h) {
        const float sq_y = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
        const float inv_rms = rsqrtf(sq_y / (float)d_h + eps);
        const unsigned long long out_off = ((unsigned long long)bi * n_v + hv) * d_h + j;
        const float w = (norm_w_ptr != nullptr) ? read_weight_f32(norm_w_ptr, j, norm_w_is_f32) : 1.0f;
        const float zv = z_in[out_off];
        const float silu_z = zv / (1.0f + expf(-zv));
        out_f32[out_off] = (yj * inv_rms * w) * silu_z;
    }
}

// Single-wave column-split GDN recurrent step for d_h == 128 (raw out_f32; pair with gated_rmsnorm_batch).
// Grid: (n_v * 8, batch, 1), Block: (64, 1, 1) -> all 256 CTAs resident concurrently, 64-bit uint2 state I/O.
extern "C" __global__ __launch_bounds__(64, 16)
void orbiq_gdn_step_colsplit_f32(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const void* __restrict__ a_log_ptr,
    const void* __restrict__ dt_bias_ptr,
    i32 aux_is_f32,
    u16* __restrict__ ssm_state_io,
    const i32* __restrict__ slot_ids_or_null,
    float* __restrict__ out_f32,
    u32 batch,
    u32 n_k,
    u32 n_v,
    u32 d_h
) {
    const u32 n_jtiles = d_h >> 4u;
    const u32 hv = (n_jtiles > 0u) ? (blockIdx.x / n_jtiles) : 0u;
    const u32 jt = (n_jtiles > 0u) ? (blockIdx.x - hv * n_jtiles) : 0u;
    const u32 bi = blockIdx.y;
    if (bi >= batch || hv >= n_v || d_h != 128u) return;

    const u32 tid    = threadIdx.x;
    const u32 j_base = jt << 4u;
    const i32 slot_i = (slot_ids_or_null != nullptr) ? slot_ids_or_null[bi] : (i32)bi;
    if (slot_i < 0) {
        if (tid < 16u) {
            out_f32[((unsigned long long)bi * n_v + hv) * 128u + j_base + tid] = 0.0f;
        }
        return;
    }
    const u32 slot = (u32)slot_i;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 hk   = hv / (n_v / n_k);
    const u32 conv_dim = (2u * n_k + n_v) * 128u;
    const float* conv_row = qkv_conv + (unsigned long long)bi * conv_dim;

    __shared__ float s_rq[2];
    __shared__ float s_rk[2];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[16];
    __shared__ float s_part[16][16];
    __shared__ float s_delta[16];

    const float q0 = conv_row[(unsigned long long)hk * 128u + tid];
    const float q1 = conv_row[(unsigned long long)hk * 128u + tid + 64u];
    const float k0 = conv_row[((unsigned long long)n_k + hk) * 128u + tid];
    const float k1 = conv_row[((unsigned long long)n_k + hk) * 128u + tid + 64u];
    const float wq = warp_reduce_sum_f32(q0 * q0 + q1 * q1);
    const float wk = warp_reduce_sum_f32(k0 * k0 + k1 * k1);
    if (lane == 0u) {
        s_rq[wid] = wq;
        s_rk[wid] = wk;
    }
    if (tid < 16u) {
        s_v[tid] = conv_row[((unsigned long long)2u * n_k + hv) * 128u + j_base + tid];
    }
    __syncthreads();

    const float inv_q = rsqrtf((s_rq[0] + s_rq[1]) + 1e-6f) * rsqrtf(128.0f);
    const float inv_k = rsqrtf((s_rk[0] + s_rk[1]) + 1e-6f);
    s_q[tid]       = q0 * inv_q;
    s_q[tid + 64u] = q1 * inv_q;
    s_k[tid]       = k0 * inv_k;
    s_k[tid + 64u] = k1 * inv_k;
    __syncthreads();

    const float a_log = read_weight_f32(a_log_ptr, hv, aux_is_f32);
    const float dt_b  = read_weight_f32(dt_bias_ptr, hv, aux_is_f32);
    const float av    = a_in[(unsigned long long)bi * n_v + hv] + dt_b;
    const float sp    = (av > 20.0f) ? av : log1pf(expf(av));
    const float alpha = expf(-expf(a_log) * sp);
    const float beta  = 1.0f / (1.0f + expf(-b_in[(unsigned long long)bi * n_v + hv]));

    u16* sh = ssm_state_io + (((unsigned long long)slot * n_v + hv) * 128ULL) * 128ULL;
    const u32 r_grp = tid >> 2u;
    const u32 jg    = tid & 3u;
    const u32 jc0   = jg << 2u;
    const u32 j_sub = j_base + jc0;

    float st0[8], st1[8], st2[8], st3[8];
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    #pragma unroll
    for (u32 r = 0u; r < 8u; ++r) {
        const u32 c = (r << 4u) + r_grp;
        const uint2 raw = *reinterpret_cast<const uint2*>(sh + (unsigned long long)c * 128u + j_sub);
        const float v0 = fp16_to_f32((u16)(raw.x & 0xFFFFu));
        const float v1 = fp16_to_f32((u16)(raw.x >> 16u));
        const float v2 = fp16_to_f32((u16)(raw.y & 0xFFFFu));
        const float v3 = fp16_to_f32((u16)(raw.y >> 16u));
        st0[r] = v0; st1[r] = v1; st2[r] = v2; st3[r] = v3;
        const float sk = s_k[c];
        p0 = fmaf(v0, sk, p0);
        p1 = fmaf(v1, sk, p1);
        p2 = fmaf(v2, sk, p2);
        p3 = fmaf(v3, sk, p3);
    }
    s_part[r_grp][jc0 + 0u] = p0;
    s_part[r_grp][jc0 + 1u] = p1;
    s_part[r_grp][jc0 + 2u] = p2;
    s_part[r_grp][jc0 + 3u] = p3;
    __syncthreads();

    if (tid < 16u) {
        float pred = 0.0f;
        #pragma unroll
        for (u32 rg = 0u; rg < 16u; ++rg) pred += s_part[rg][tid];
        s_delta[tid] = beta * (s_v[tid] - alpha * pred);
    }
    __syncthreads();

    const float d0 = s_delta[jc0 + 0u];
    const float d1 = s_delta[jc0 + 1u];
    const float d2 = s_delta[jc0 + 2u];
    const float d3 = s_delta[jc0 + 3u];

    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    #pragma unroll
    for (u32 r = 0u; r < 8u; ++r) {
        const u32 c = (r << 4u) + r_grp;
        const float sk = s_k[c];
        const float sq = s_q[c];
        const float nv0 = fmaf(alpha, st0[r], d0 * sk);
        const float nv1 = fmaf(alpha, st1[r], d1 * sk);
        const float nv2 = fmaf(alpha, st2[r], d2 * sk);
        const float nv3 = fmaf(alpha, st3[r], d3 * sk);
        uint2 out_p;
        out_p.x = (u32)f32_to_fp16_finite(nv0) | ((u32)f32_to_fp16_finite(nv1) << 16u);
        out_p.y = (u32)f32_to_fp16_finite(nv2) | ((u32)f32_to_fp16_finite(nv3) << 16u);
        *reinterpret_cast<uint2*>(sh + (unsigned long long)c * 128u + j_sub) = out_p;
        y0 = fmaf(nv0, sq, y0);
        y1 = fmaf(nv1, sq, y1);
        y2 = fmaf(nv2, sq, y2);
        y3 = fmaf(nv3, sq, y3);
    }
    s_part[r_grp][jc0 + 0u] = y0;
    s_part[r_grp][jc0 + 1u] = y1;
    s_part[r_grp][jc0 + 2u] = y2;
    s_part[r_grp][jc0 + 3u] = y3;
    __syncthreads();

    if (tid < 16u) {
        float yv = 0.0f;
        #pragma unroll
        for (u32 rg = 0u; rg < 16u; ++rg) yv += s_part[rg][tid];
        out_f32[((unsigned long long)bi * n_v + hv) * 128u + j_base + tid] = yv;
    }
}

// =============================================================================
// 4. Prefill Prep: (qkv_conv, a, b) -> (q_hat, k_hat, v, g_log, beta)
//    Grid: (n_v, seq_len), Block: 32 (1 warp per head-token).
// =============================================================================
extern "C" __global__ __launch_bounds__(32, 8)
void orbiq_gdn_prep_ab_qkv_prefill_f32(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const void* __restrict__ a_log_ptr,
    const void* __restrict__ dt_bias_ptr,
    i32 aux_is_f32,
    float* __restrict__ q_hat_out,
    float* __restrict__ k_hat_out,
    float* __restrict__ v_out,
    float* __restrict__ g_log_out,
    float* __restrict__ beta_out,
    u32 seq_len,
    u32 n_k,
    u32 n_v,
    u32 d_h
) {
    const u32 hv = blockIdx.x;
    const u32 t  = blockIdx.y;
    if (t >= seq_len || hv >= n_v || d_h == 0u || d_h > 256u) return;

    const u32 lane = threadIdx.x & 31u;
    const u32 hk   = hv / (n_v / n_k);
    const u32 conv_dim = (2u * n_k + n_v) * d_h;
    const float* row = qkv_conv + (unsigned long long)t * conv_dim;
    const float* q_src = row + (unsigned long long)hk * d_h;
    const float* k_src = row + ((unsigned long long)n_k + hk) * d_h;
    const float* v_src = row + ((unsigned long long)2u * n_k + hv) * d_h;

    float sq_q = 0.0f;
    float sq_k = 0.0f;
    for (u32 d = lane; d < d_h; d += 32u) {
        const float qv = q_src[d];
        const float kv = k_src[d];
        sq_q = fmaf(qv, qv, sq_q);
        sq_k = fmaf(kv, kv, sq_k);
    }
    sq_q = warp_reduce_sum_f32(sq_q);
    sq_k = warp_reduce_sum_f32(sq_k);
    const float inv_q = rsqrtf(sq_q + 1e-6f) * rsqrtf((float)d_h);
    const float inv_k = rsqrtf(sq_k + 1e-6f);

    const unsigned long long dst = ((unsigned long long)t * n_v + hv) * d_h;
    for (u32 d = lane; d < d_h; d += 32u) {
        q_hat_out[dst + d] = q_src[d] * inv_q;
        k_hat_out[dst + d] = k_src[d] * inv_k;
        v_out[dst + d]     = v_src[d];
    }

    if (lane == 0u) {
        const unsigned long long ab_idx = (unsigned long long)t * n_v + hv;
        const float a_log = read_weight_f32(a_log_ptr, hv, aux_is_f32);
        const float dt_b  = read_weight_f32(dt_bias_ptr, hv, aux_is_f32);
        const float av    = a_in[ab_idx] + dt_b;
        const float sp    = (av > 20.0f) ? av : log1pf(expf(av));
        g_log_out[ab_idx] = -expf(a_log) * sp;
        beta_out[ab_idx]  = 1.0f / (1.0f + expf(-b_in[ab_idx]));
    }
}

// =============================================================================
// 5. Chunk-64 WY-Representation Gated DeltaNet Prefill (Zero Global Scratch, loc = 0 B)
//    Grid: (n_v, d_h / 32), Block: 128. Supports d_h in {32, 64, 96, 128} (Drama-3 = 128).
//    Algebraically identical to sequential recurrence; <= 1e-4 max_abs parity.
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 1)
void orbiq_gdn_chunk64_wy_f32(
    u16* __restrict__ ssm_state_io,
    const float* __restrict__ q_hat,
    const float* __restrict__ k_hat,
    const float* __restrict__ v_in,
    const float* __restrict__ g_log,
    const float* __restrict__ beta_in,
    float* __restrict__ y_out,
    u32 seq_len,
    u32 n_v,
    u32 d_h
) {
    const u32 h  = blockIdx.x;
    const u32 vb = blockIdx.y;
    const u32 n_tiles = d_h >> 5u;
    if (h >= n_v || vb >= n_tiles || seq_len == 0u || (d_h & 31u) != 0u || d_h > 128u) return;

    const u32 tid = threadIdx.x;
    const u32 v0  = vb << 5u;
    u16* sh = ssm_state_io + ((unsigned long long)h * d_h) * d_h;

    // 42,752 B static shared memory (< 48 KB on sm_75..sm_120; +1 padded against bank conflicts).
    __shared__ float s_TM[64][65];
    __shared__ float s_U[64][33];
    __shared__ float s_buf[64][33];
    __shared__ float s_buf2[64][33];
    __shared__ float s_G[64];
    __shared__ float s_beta[64];
    __shared__ float s_row[64];

    for (u32 t0 = 0u; t0 < seq_len; t0 += 64u) {
        const u32 L = ((seq_len - t0) < 64u) ? (seq_len - t0) : 64u;

        // Step 1: Prefix sum of log-decays g_t <= 0 within chunk.
        if (tid < L) {
            s_row[tid]  = g_log[(unsigned long long)(t0 + tid) * n_v + h];
            s_beta[tid] = beta_in[(unsigned long long)(t0 + tid) * n_v + h];
        }
        __syncthreads();
        if (tid == 0u) {
            float acc = 0.0f;
            for (u32 t = 0u; t < L; ++t) {
                acc += s_row[t];
                s_G[t] = acc;
            }
        }
        __syncthreads();

        // Step 2: Build I + A in s_TM, where A[t][i] = beta[t] * exp(G[t] - G[i]) * (k_t . k_i) for i < t.
        for (u32 idx = tid; idx < 4096u; idx += 128u) {
            const u32 t = idx >> 6u;
            const u32 i = idx & 63u;
            s_TM[t][i] = (t == i && t < L) ? 1.0f : 0.0f;
        }
        __syncthreads();

        for (u32 kb = 0u; kb < n_tiles; ++kb) {
            const u32 k0 = kb << 5u;
            for (u32 idx = tid; idx < L * 32u; idx += 128u) {
                const u32 t = idx >> 5u;
                const u32 c = idx & 31u;
                s_buf[t][c] = k_hat[((unsigned long long)(t0 + t) * n_v + h) * d_h + k0 + c];
            }
            __syncthreads();
            for (u32 idx = tid; idx < L * L; idx += 128u) {
                const u32 t = idx / L;
                const u32 i = idx - t * L;
                if (i < t) {
                    float dot = 0.0f;
                    #pragma unroll 8
                    for (u32 c = 0u; c < 32u; ++c) {
                        dot = fmaf(s_buf[t][c], s_buf[i][c], dot);
                    }
                    s_TM[t][i] += dot;
                }
            }
            __syncthreads();
        }

        for (u32 idx = tid; idx < L * L; idx += 128u) {
            const u32 t = idx / L;
            const u32 i = idx - t * L;
            if (i < t) {
                s_TM[t][i] *= s_beta[t] * expf(s_G[t] - s_G[i]);
            }
        }
        __syncthreads();

        // Step 3: Invert unit lower-triangular (I + A) -> T in-place in s_TM.
        for (u32 t = 1u; t < L; ++t) {
            if (tid < t) s_row[tid] = s_TM[t][tid];
            __syncthreads();
            if (tid < t) {
                float sum = -s_row[tid];
                for (u32 m = tid + 1u; m < t; ++m) {
                    sum = fmaf(-s_row[m], s_TM[m][tid], sum);
                }
                s_TM[t][tid] = sum;
            }
            __syncthreads();
        }

        // Step 4: U_tilde_tile = T * (diag(beta) * V_tile) -> s_U[L][32].
        for (u32 idx = tid; idx < L * 32u; idx += 128u) {
            const u32 t = idx >> 5u;
            const u32 v = idx & 31u;
            s_buf[t][v] = s_beta[t] * v_in[((unsigned long long)(t0 + t) * n_v + h) * d_h + v0 + v];
        }
        __syncthreads();
        for (u32 idx = tid; idx < L * 32u; idx += 128u) {
            const u32 t = idx >> 5u;
            const u32 v = idx & 31u;
            float acc = 0.0f;
            for (u32 i = 0u; i <= t; ++i) {
                acc = fmaf(s_TM[t][i], s_buf[i][v], acc);
            }
            s_U[t][v] = acc;
        }
        __syncthreads();

        // Step 5: U_tile = U_tilde_tile - W * S_tile across K-tiles of 32.
        for (u32 kb = 0u; kb < n_tiles; ++kb) {
            const u32 k0 = kb << 5u;
            for (u32 idx = tid; idx < L * 32u; idx += 128u) {
                const u32 t = idx >> 5u;
                const u32 c = idx & 31u;
                const float sc = s_beta[t] * expf(s_G[t]);
                s_buf[t][c] = sc * k_hat[((unsigned long long)(t0 + t) * n_v + h) * d_h + k0 + c];
            }
            __syncthreads();
            for (u32 idx = tid; idx < L * 32u; idx += 128u) {
                const u32 t = idx >> 5u;
                const u32 c = idx & 31u;
                float acc = 0.0f;
                for (u32 i = 0u; i <= t; ++i) {
                    acc = fmaf(s_TM[t][i], s_buf[i][c], acc);
                }
                s_buf2[t][c] = acc;
            }
            __syncthreads();
            for (u32 idx = tid; idx < 1024u; idx += 128u) {
                const u32 c = idx >> 5u;
                const u32 v = idx & 31u;
                s_buf[c][v] = fp16_to_f32(sh[(unsigned long long)(k0 + c) * d_h + v0 + v]);
            }
            __syncthreads();
            for (u32 idx = tid; idx < L * 32u; idx += 128u) {
                const u32 t = idx >> 5u;
                const u32 v = idx & 31u;
                float acc = s_U[t][v];
                #pragma unroll 8
                for (u32 c = 0u; c < 32u; ++c) {
                    acc = fmaf(-s_buf2[t][c], s_buf[c][v], acc);
                }
                s_U[t][v] = acc;
            }
            __syncthreads();
        }

        // Step 6a: Build causal attention-like matrix M[t][i] = exp(G[t] - G[i]) * (q_t . k_i) for i <= t.
        for (u32 idx = tid; idx < 4096u; idx += 128u) {
            s_TM[idx >> 6u][idx & 63u] = 0.0f;
        }
        __syncthreads();
        for (u32 kb = 0u; kb < n_tiles; ++kb) {
            const u32 k0 = kb << 5u;
            for (u32 idx = tid; idx < L * 32u; idx += 128u) {
                const u32 t = idx >> 5u;
                const u32 c = idx & 31u;
                const unsigned long long base = ((unsigned long long)(t0 + t) * n_v + h) * d_h + k0 + c;
                s_buf[t][c]  = q_hat[base];
                s_buf2[t][c] = k_hat[base];
            }
            __syncthreads();
            for (u32 idx = tid; idx < L * L; idx += 128u) {
                const u32 t = idx / L;
                const u32 i = idx - t * L;
                if (i <= t) {
                    float dot = 0.0f;
                    #pragma unroll 8
                    for (u32 c = 0u; c < 32u; ++c) {
                        dot = fmaf(s_buf[t][c], s_buf2[i][c], dot);
                    }
                    s_TM[t][i] += dot;
                }
            }
            __syncthreads();
        }
        for (u32 idx = tid; idx < L * L; idx += 128u) {
            const u32 t = idx / L;
            const u32 i = idx - t * L;
            if (i <= t) {
                s_TM[t][i] *= expf(s_G[t] - s_G[i]);
            }
        }
        __syncthreads();

        // Step 6b: Intra-chunk Y = M_tril * U_tile into s_buf2, then add inter-chunk Q*S and update S.
        for (u32 idx = tid; idx < L * 32u; idx += 128u) {
            const u32 t = idx >> 5u;
            const u32 v = idx & 31u;
            float acc = 0.0f;
            for (u32 i = 0u; i <= t; ++i) {
                acc = fmaf(s_TM[t][i], s_U[i][v], acc);
            }
            s_buf2[t][v] = acc;
        }
        __syncthreads();

        const float g_last = s_G[L - 1u];
        const float decay_chunk = expf(g_last);
        for (u32 kb = 0u; kb < n_tiles; ++kb) {
            const u32 k0 = kb << 5u;
            for (u32 idx = tid; idx < 1024u; idx += 128u) {
                const u32 c = idx >> 5u;
                const u32 v = idx & 31u;
                s_TM[c][v] = fp16_to_f32(sh[(unsigned long long)(k0 + c) * d_h + v0 + v]);
            }
            for (u32 idx = tid; idx < L * 32u; idx += 128u) {
                const u32 t = idx >> 5u;
                const u32 c = idx & 31u;
                s_buf[t][c] = expf(s_G[t]) * q_hat[((unsigned long long)(t0 + t) * n_v + h) * d_h + k0 + c];
            }
            __syncthreads();
            for (u32 idx = tid; idx < L * 32u; idx += 128u) {
                const u32 t = idx >> 5u;
                const u32 v = idx & 31u;
                float acc = s_buf2[t][v];
                #pragma unroll 8
                for (u32 c = 0u; c < 32u; ++c) {
                    acc = fmaf(s_buf[t][c], s_TM[c][v], acc);
                }
                s_buf2[t][v] = acc;
            }
            __syncthreads();
            for (u32 idx = tid; idx < L * 32u; idx += 128u) {
                const u32 i = idx >> 5u;
                const u32 c = idx & 31u;
                s_buf[i][c] = expf(g_last - s_G[i]) * k_hat[((unsigned long long)(t0 + i) * n_v + h) * d_h + k0 + c];
            }
            __syncthreads();
            for (u32 idx = tid; idx < 1024u; idx += 128u) {
                const u32 c = idx >> 5u;
                const u32 v = idx & 31u;
                float acc = decay_chunk * s_TM[c][v];
                for (u32 i = 0u; i < L; ++i) {
                    acc = fmaf(s_buf[i][c], s_U[i][v], acc);
                }
                sh[(unsigned long long)(k0 + c) * d_h + v0 + v] = f32_to_fp16_finite(acc);
            }
            __syncthreads();
        }

        // Step 6c: Store chunk output Y_tile.
        for (u32 idx = tid; idx < L * 32u; idx += 128u) {
            const u32 t = idx >> 5u;
            const u32 v = idx & 31u;
            y_out[((unsigned long long)(t0 + t) * n_v + h) * d_h + v0 + v] = s_buf2[t][v];
        }
        __syncthreads();
    }
}

// =============================================================================
// 5b. Split Chunk-64 WY Prefill: Prep Kernel (ONCE per head per chunk)
//     Computes G[L], T[L][L], W[L][d_h], M[L][L] for chunk [t0, t0+L).
//     Grid: (n_v, 1, 1), Block: 128, SMEM: 26,112 B (2+ CTAs/SM).
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 2)
void orbiq_gdn_chunk64_wy_prep_f32(
    const float* __restrict__ q_hat,
    const float* __restrict__ k_hat,
    const float* __restrict__ g_log,
    const float* __restrict__ beta_in,
    float* __restrict__ wy_G,
    float* __restrict__ wy_T,
    float* __restrict__ wy_M,
    float* __restrict__ wy_W,
    u32 t0,
    u32 seq_len,
    u32 n_v,
    u32 d_h
) {
    const u32 h = blockIdx.x;
    if (h >= n_v || t0 >= seq_len || (d_h & 15u) != 0u || d_h > 128u) return;

    const u32 tid = threadIdx.x;
    const u32 L   = ((seq_len - t0) < 64u) ? (seq_len - t0) : 64u;
    const u32 n_tiles16 = d_h >> 4u;

    // 26,112 B SMEM (< 32 KB -> >= 2 CTAs/SM), +1 bank-conflict padding.
    __shared__ float s_TM[64][65];
    __shared__ float s_buf[64][17];
    __shared__ float s_buf2[64][17];
    __shared__ float s_G[64];
    __shared__ float s_beta[64];
    __shared__ float s_row[64];

    if (tid < L) {
        s_row[tid]  = g_log[(unsigned long long)(t0 + tid) * n_v + h];
        s_beta[tid] = beta_in[(unsigned long long)(t0 + tid) * n_v + h];
    }
    __syncthreads();
    if (tid == 0u) {
        float acc = 0.0f;
        for (u32 t = 0u; t < L; ++t) {
            acc += s_row[t];
            s_G[t] = acc;
        }
    }
    __syncthreads();
    if (tid < L) {
        wy_G[(unsigned long long)h * 64u + tid] = s_G[tid];
    }

    // Build I + A in s_TM
    for (u32 idx = tid; idx < 4096u; idx += 128u) {
        const u32 t = idx >> 6u;
        const u32 i = idx & 63u;
        s_TM[t][i] = (t == i && t < L) ? 1.0f : 0.0f;
    }
    __syncthreads();

    for (u32 kb = 0u; kb < n_tiles16; ++kb) {
        const u32 k0 = kb << 4u;
        for (u32 idx = tid; idx < L * 16u; idx += 128u) {
            const u32 t = idx >> 4u;
            const u32 c = idx & 15u;
            s_buf[t][c] = k_hat[((unsigned long long)(t0 + t) * n_v + h) * d_h + k0 + c];
        }
        __syncthreads();
        for (u32 idx = tid; idx < L * L; idx += 128u) {
            const u32 t = idx / L;
            const u32 i = idx - t * L;
            if (i < t) {
                float dot = 0.0f;
                #pragma unroll 8
                for (u32 c = 0u; c < 16u; ++c) {
                    dot = fmaf(s_buf[t][c], s_buf[i][c], dot);
                }
                s_TM[t][i] += dot;
            }
        }
        __syncthreads();
    }

    for (u32 idx = tid; idx < L * L; idx += 128u) {
        const u32 t = idx / L;
        const u32 i = idx - t * L;
        if (i < t) {
            s_TM[t][i] *= s_beta[t] * expf(s_G[t] - s_G[i]);
        }
    }
    __syncthreads();

    // Invert unit lower-triangular (I + A) -> T in-place in s_TM.
    for (u32 t = 1u; t < L; ++t) {
        if (tid < t) s_row[tid] = s_TM[t][tid];
        __syncthreads();
        if (tid < t) {
            float sum = -s_row[tid];
            for (u32 m = tid + 1u; m < t; ++m) {
                sum = fmaf(-s_row[m], s_TM[m][tid], sum);
            }
            s_TM[t][tid] = sum;
        }
        __syncthreads();
    }

    // Store T -> wy_T[h][t][i] and compute W = T * (diag(beta*exp(G)) * K) -> wy_W[h][t][d]
    float* T_out = wy_T + (unsigned long long)h * 4096u;
    for (u32 idx = tid; idx < L * L; idx += 128u) {
        const u32 t = idx / L;
        const u32 i = idx - t * L;
        if (i <= t) {
            T_out[(unsigned long long)t * 64u + i] = s_TM[t][i];
        }
    }

    for (u32 kb = 0u; kb < n_tiles16; ++kb) {
        const u32 k0 = kb << 4u;
        for (u32 idx = tid; idx < L * 16u; idx += 128u) {
            const u32 t = idx >> 4u;
            const u32 c = idx & 15u;
            const float sc = s_beta[t] * expf(s_G[t]);
            s_buf[t][c] = sc * k_hat[((unsigned long long)(t0 + t) * n_v + h) * d_h + k0 + c];
        }
        __syncthreads();
        for (u32 idx = tid; idx < L * 16u; idx += 128u) {
            const u32 t = idx >> 4u;
            const u32 c = idx & 15u;
            float acc = 0.0f;
            for (u32 i = 0u; i <= t; ++i) {
                acc = fmaf(s_TM[t][i], s_buf[i][c], acc);
            }
            wy_W[((unsigned long long)h * 64u + t) * d_h + k0 + c] = acc;
        }
        __syncthreads();
    }

    // Build M[t][i] = exp(G[t] - G[i]) * (q_t . k_i) for i <= t -> wy_M
    for (u32 idx = tid; idx < 4096u; idx += 128u) {
        s_TM[idx >> 6u][idx & 63u] = 0.0f;
    }
    __syncthreads();

    for (u32 kb = 0u; kb < n_tiles16; ++kb) {
        const u32 k0 = kb << 4u;
        for (u32 idx = tid; idx < L * 16u; idx += 128u) {
            const u32 t = idx >> 4u;
            const u32 c = idx & 15u;
            const unsigned long long base = ((unsigned long long)(t0 + t) * n_v + h) * d_h + k0 + c;
            s_buf[t][c]  = q_hat[base];
            s_buf2[t][c] = k_hat[base];
        }
        __syncthreads();
        for (u32 idx = tid; idx < L * L; idx += 128u) {
            const u32 t = idx / L;
            const u32 i = idx - t * L;
            if (i <= t) {
                float dot = 0.0f;
                #pragma unroll 8
                for (u32 c = 0u; c < 16u; ++c) {
                    dot = fmaf(s_buf[t][c], s_buf2[i][c], dot);
                }
                s_TM[t][i] += dot;
            }
        }
        __syncthreads();
    }

    float* M_out = wy_M + (unsigned long long)h * 4096u;
    for (u32 idx = tid; idx < L * L; idx += 128u) {
        const u32 t = idx / L;
        const u32 i = idx - t * L;
        if (i <= t) {
            M_out[(unsigned long long)t * 64u + i] = s_TM[t][i] * expf(s_G[t] - s_G[i]);
        }
    }
}

// =============================================================================
// 5c. Split Chunk-64 WY Prefill: Apply Kernel (per V-tile of 32)
//     Consumes precomputed G/T/M/W from prep kernel; ZERO redundant work.
//     Grid: (n_v, d_h / 32, 1), Block: 128, SMEM: 30,080 B (< 32 KB, 2+ CTAs/SM).
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 2)
void orbiq_gdn_chunk64_wy_apply_f32(
    u16* __restrict__ ssm_state_io,
    const float* __restrict__ q_hat,
    const float* __restrict__ k_hat,
    const float* __restrict__ v_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ wy_G,
    const float* __restrict__ wy_T,
    const float* __restrict__ wy_M,
    const float* __restrict__ wy_W,
    float* __restrict__ y_out,
    u32 t0,
    u32 seq_len,
    u32 n_v,
    u32 d_h
) {
    const u32 h  = blockIdx.x;
    const u32 vb = blockIdx.y;
    const u32 n_tiles = d_h >> 5u;
    if (h >= n_v || vb >= n_tiles || t0 >= seq_len || (d_h & 31u) != 0u || d_h > 128u) return;

    const u32 tid = threadIdx.x;
    const u32 v0  = vb << 5u;
    const u32 L   = ((seq_len - t0) < 64u) ? (seq_len - t0) : 64u;
    u16* sh = ssm_state_io + ((unsigned long long)h * d_h) * d_h;
    const float* T_in = wy_T + (unsigned long long)h * 4096u;
    const float* M_in = wy_M + (unsigned long long)h * 4096u;

    // 30,080 B static shared memory (< 32 KB on sm_75..sm_120 -> 2+ CTAs/SM), +1 bank padding.
    __shared__ float s_U[64][33];
    __shared__ float s_buf[64][33];
    __shared__ float s_buf2[64][33];
    __shared__ float s_S[32][33];
    __shared__ float s_G[64];
    __shared__ float s_beta[64];

    if (tid < L) {
        s_G[tid]    = __ldg(wy_G + (unsigned long long)h * 64u + tid);
        s_beta[tid] = __ldg(beta_in + (unsigned long long)(t0 + tid) * n_v + h);
    }
    __syncthreads();

    // U_tilde_tile = T * (diag(beta) * V_tile) -> s_U
    for (u32 idx = tid; idx < L * 32u; idx += 128u) {
        const u32 t = idx >> 5u;
        const u32 v = idx & 31u;
        s_buf[t][v] = s_beta[t] * v_in[((unsigned long long)(t0 + t) * n_v + h) * d_h + v0 + v];
    }
    __syncthreads();
    for (u32 idx = tid; idx < L * 32u; idx += 128u) {
        const u32 t = idx >> 5u;
        const u32 v = idx & 31u;
        float acc = 0.0f;
        const float* t_row = T_in + (unsigned long long)t * 64u;
        for (u32 i = 0u; i <= t; ++i) {
            acc = fmaf(__ldg(t_row + i), s_buf[i][v], acc);
        }
        s_U[t][v] = acc;
    }
    __syncthreads();

    // U_tile -= W * S_tile across K-tiles of 32 (using precomputed wy_W)
    for (u32 kb = 0u; kb < n_tiles; ++kb) {
        const u32 k0 = kb << 5u;
        for (u32 idx = tid; idx < L * 32u; idx += 128u) {
            const u32 t = idx >> 5u;
            const u32 c = idx & 31u;
            s_buf2[t][c] = __ldg(wy_W + ((unsigned long long)h * 64u + t) * d_h + k0 + c);
        }
        for (u32 idx = tid; idx < 1024u; idx += 128u) {
            const u32 c = idx >> 5u;
            const u32 v = idx & 31u;
            s_buf[c][v] = fp16_to_f32(sh[(unsigned long long)(k0 + c) * d_h + v0 + v]);
        }
        __syncthreads();
        for (u32 idx = tid; idx < L * 32u; idx += 128u) {
            const u32 t = idx >> 5u;
            const u32 v = idx & 31u;
            float acc = s_U[t][v];
            #pragma unroll 8
            for (u32 c = 0u; c < 32u; ++c) {
                acc = fmaf(-s_buf2[t][c], s_buf[c][v], acc);
            }
            s_U[t][v] = acc;
        }
        __syncthreads();
    }

    // Intra-chunk Y = M_tril * U_tile into s_buf2
    for (u32 idx = tid; idx < L * 32u; idx += 128u) {
        const u32 t = idx >> 5u;
        const u32 v = idx & 31u;
        float acc = 0.0f;
        const float* m_row = M_in + (unsigned long long)t * 64u;
        for (u32 i = 0u; i <= t; ++i) {
            acc = fmaf(__ldg(m_row + i), s_U[i][v], acc);
        }
        s_buf2[t][v] = acc;
    }
    __syncthreads();

    // Inter-chunk Q * S + update S
    const float g_last = s_G[L - 1u];
    const float decay_chunk = expf(g_last);
    for (u32 kb = 0u; kb < n_tiles; ++kb) {
        const u32 k0 = kb << 5u;
        for (u32 idx = tid; idx < 1024u; idx += 128u) {
            const u32 c = idx >> 5u;
            const u32 v = idx & 31u;
            s_S[c][v] = fp16_to_f32(sh[(unsigned long long)(k0 + c) * d_h + v0 + v]);
        }
        for (u32 idx = tid; idx < L * 32u; idx += 128u) {
            const u32 t = idx >> 5u;
            const u32 c = idx & 31u;
            s_buf[t][c] = expf(s_G[t]) * q_hat[((unsigned long long)(t0 + t) * n_v + h) * d_h + k0 + c];
        }
        __syncthreads();
        for (u32 idx = tid; idx < L * 32u; idx += 128u) {
            const u32 t = idx >> 5u;
            const u32 v = idx & 31u;
            float acc = s_buf2[t][v];
            #pragma unroll 8
            for (u32 c = 0u; c < 32u; ++c) {
                acc = fmaf(s_buf[t][c], s_S[c][v], acc);
            }
            s_buf2[t][v] = acc;
        }
        __syncthreads();
        for (u32 idx = tid; idx < L * 32u; idx += 128u) {
            const u32 i = idx >> 5u;
            const u32 c = idx & 31u;
            s_buf[i][c] = expf(g_last - s_G[i]) * k_hat[((unsigned long long)(t0 + i) * n_v + h) * d_h + k0 + c];
        }
        __syncthreads();
        for (u32 idx = tid; idx < 1024u; idx += 128u) {
            const u32 c = idx >> 5u;
            const u32 v = idx & 31u;
            float acc = decay_chunk * s_S[c][v];
            for (u32 i = 0u; i < L; ++i) {
                acc = fmaf(s_buf[i][c], s_U[i][v], acc);
            }
            sh[(unsigned long long)(k0 + c) * d_h + v0 + v] = f32_to_fp16_finite(acc);
        }
        __syncthreads();
    }

    // Store chunk output Y_tile
    for (u32 idx = tid; idx < L * 32u; idx += 128u) {
        const u32 t = idx >> 5u;
        const u32 v = idx & 31u;
        y_out[((unsigned long long)(t0 + t) * n_v + h) * d_h + v0 + v] = s_buf2[t][v];
    }
}

// =============================================================================
// 6. Batched Gated RMSNorm (supports in-place y_out == y_in)
//    Grid: (n_v, n_tokens), Block: 32.
// =============================================================================
extern "C" __global__ __launch_bounds__(32, 8)
void orbiq_gdn_gated_rmsnorm_batch_f32(
    const float* y_in,
    const float* __restrict__ z_in,
    const void* __restrict__ norm_w_ptr,
    i32 norm_w_is_f32,
    float* y_out,
    u32 n_tokens,
    u32 n_v,
    u32 d_h,
    float eps
) {
    const u32 hv = blockIdx.x;
    const u32 t  = blockIdx.y;
    if (t >= n_tokens || hv >= n_v || d_h == 0u) return;

    const u32 lane = threadIdx.x & 31u;
    const unsigned long long off = ((unsigned long long)t * n_v + hv) * d_h;

    if (d_h == 128u && (((u64)(y_in + off) & 15ULL) == 0ULL) &&
        (((u64)(z_in + off) & 15ULL) == 0ULL) && (((u64)(y_out + off) & 15ULL) == 0ULL)) {
        const float4 yv4 = reinterpret_cast<const float4*>(y_in + off)[lane];
        const float4 zv4 = reinterpret_cast<const float4*>(z_in + off)[lane];
        float sq = yv4.x * yv4.x;
        sq = fmaf(yv4.y, yv4.y, sq);
        sq = fmaf(yv4.z, yv4.z, sq);
        sq = fmaf(yv4.w, yv4.w, sq);
        sq = warp_reduce_sum_f32(sq);
        const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
        const u32 d0 = lane << 2u;
        const float w0 = (norm_w_ptr != nullptr) ? read_weight_f32(norm_w_ptr, d0 + 0u, norm_w_is_f32) : 1.0f;
        const float w1 = (norm_w_ptr != nullptr) ? read_weight_f32(norm_w_ptr, d0 + 1u, norm_w_is_f32) : 1.0f;
        const float w2 = (norm_w_ptr != nullptr) ? read_weight_f32(norm_w_ptr, d0 + 2u, norm_w_is_f32) : 1.0f;
        const float w3 = (norm_w_ptr != nullptr) ? read_weight_f32(norm_w_ptr, d0 + 3u, norm_w_is_f32) : 1.0f;
        float4 out4;
        out4.x = (yv4.x * inv_rms * w0) * (zv4.x / (1.0f + expf(-zv4.x)));
        out4.y = (yv4.y * inv_rms * w1) * (zv4.y / (1.0f + expf(-zv4.y)));
        out4.z = (yv4.z * inv_rms * w2) * (zv4.z / (1.0f + expf(-zv4.z)));
        out4.w = (yv4.w * inv_rms * w3) * (zv4.w / (1.0f + expf(-zv4.w)));
        reinterpret_cast<float4*>(y_out + off)[lane] = out4;
        return;
    }

    float sq = 0.0f;
    for (u32 d = lane; d < d_h; d += 32u) {
        const float v = y_in[off + d];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum_f32(sq);
    const float inv_rms = rsqrtf(sq / (float)d_h + eps);

    for (u32 d = lane; d < d_h; d += 32u) {
        const float w = (norm_w_ptr != nullptr) ? read_weight_f32(norm_w_ptr, d, norm_w_is_f32) : 1.0f;
        const float zv = z_in[off + d];
        const float silu_z = zv / (1.0f + expf(-zv));
        y_out[off + d] = (y_in[off + d] * inv_rms * w) * silu_z;
    }
}
