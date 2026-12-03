// Orbiq Engine — Layer 2 Gated DeltaNet Kernels (Recurrent Step + Chunk-64 WY Prefill)
// 100% header-free CUDA (only `common.cuh` + inline PTX), fast_math = false, loc = 0 B.

#include "common.cuh"

static __device__ __forceinline__ float gdn_fp16_to_f32(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

static __device__ __forceinline__ float gdn_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float gdn_read_w(const void* ptr, u32 idx, i32 is_f32) {
    return (is_f32 != 0)
        ? reinterpret_cast<const float*>(ptr)[idx]
        : gdn_fp16_to_f32(reinterpret_cast<const u16*>(ptr)[idx]);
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

    const u32 slot = (slot_ids_or_null != nullptr) ? (u32)slot_ids_or_null[b] : b;
    float* st = conv_state_io + ((unsigned long long)slot * conv_dim + c) * 3u;
    const u32 w_base = c * 4u;
    const float w0 = gdn_read_w(conv_w, w_base + 0u, conv_w_is_f32);
    const float w1 = gdn_read_w(conv_w, w_base + 1u, conv_w_is_f32);
    const float w2 = gdn_read_w(conv_w, w_base + 2u, conv_w_is_f32);
    const float w3 = gdn_read_w(conv_w, w_base + 3u, conv_w_is_f32);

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
    const float w0 = gdn_read_w(conv_w, w_base + 0u, conv_w_is_f32);
    const float w1 = gdn_read_w(conv_w, w_base + 1u, conv_w_is_f32);
    const float w2 = gdn_read_w(conv_w, w_base + 2u, conv_w_is_f32);
    const float w3 = gdn_read_w(conv_w, w_base + 3u, conv_w_is_f32);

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
// 3. Fused Recurrent Gated DeltaNet Step (alpha/beta + prep QKV + FP32 SSM + Gated RMSNorm)
//    Grid: (n_v, batch), Block: 128 (d_h <= 128, Drama-3 d_h = 128).
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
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
    float* __restrict__ ssm_state_io,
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
    const u32 j  = threadIdx.x;
    if (bi >= batch || hv >= n_v || d_h == 0u || d_h > 128u) return;

    const u32 wid  = j >> 5u;
    const u32 lane = j & 31u;
    const u32 hk   = hv / (n_v / n_k);
    const u32 conv_dim = (2u * n_k + n_v) * d_h;
    const float* conv_row = qkv_conv + (unsigned long long)bi * conv_dim;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];

    const float qv = (j < d_h) ? conv_row[(unsigned long long)hk * d_h + j] : 0.0f;
    const float kv = (j < d_h) ? conv_row[((unsigned long long)n_k + hk) * d_h + j] : 0.0f;
    const float vj = (j < d_h) ? conv_row[((unsigned long long)2u * n_k + hv) * d_h + j] : 0.0f;

    const float wq = gdn_warp_reduce_sum(qv * qv);
    const float wk = gdn_warp_reduce_sum(kv * kv);
    if (lane == 0u) {
        s_red_q[wid] = wq;
        s_red_k[wid] = wk;
    }
    __syncthreads();

    const float sq_q  = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
    const float sq_k  = (s_red_k[0] + s_red_k[1]) + (s_red_k[2] + s_red_k[3]);
    const float inv_q = rsqrtf(sq_q + 1e-6f) * rsqrtf((float)d_h);
    const float inv_k = rsqrtf(sq_k + 1e-6f);

    if (j < d_h) {
        s_q[j] = qv * inv_q;
        s_k[j] = kv * inv_k;
    }
    __syncthreads();

    const float a_log = gdn_read_w(a_log_ptr, hv, aux_is_f32);
    const float dt_b  = gdn_read_w(dt_bias_ptr, hv, aux_is_f32);
    const float av    = a_in[(unsigned long long)bi * n_v + hv] + dt_b;
    const float sp    = (av > 20.0f) ? av : log1pf(expf(av));
    const float alpha = expf(-expf(a_log) * sp);
    const float beta  = 1.0f / (1.0f + expf(-b_in[(unsigned long long)bi * n_v + hv]));

    const u32 slot = (slot_ids_or_null != nullptr) ? (u32)slot_ids_or_null[bi] : bi;
    float* sh = ssm_state_io + (((unsigned long long)slot * n_v + hv) * d_h) * d_h;

    float yj = 0.0f;
    if (j < d_h) {
        float pred = 0.0f;
        for (u32 c = 0u; c < d_h; ++c) {
            pred = fmaf(sh[(unsigned long long)c * d_h + j], s_k[c], pred);
        }
        const float delta = beta * (vj - alpha * pred);
        for (u32 c = 0u; c < d_h; ++c) {
            const float val = fmaf(alpha, sh[(unsigned long long)c * d_h + j], delta * s_k[c]);
            sh[(unsigned long long)c * d_h + j] = val;
            yj = fmaf(val, s_q[c], yj);
        }
    }

    // Fused Gated RMSNorm (standard non-zero-centered norm_w * SiLU(z))
    const float wy = gdn_warp_reduce_sum(yj * yj);
    if (lane == 0u) s_red_q[wid] = wy;
    __syncthreads();
    const float sq_y = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
    const float inv_rms = rsqrtf(sq_y / (float)d_h + eps);

    if (j < d_h) {
        const unsigned long long out_off = ((unsigned long long)bi * n_v + hv) * d_h + j;
        const float w = (norm_w_ptr != nullptr) ? gdn_read_w(norm_w_ptr, j, norm_w_is_f32) : 1.0f;
        const float zv = z_in[out_off];
        const float silu_z = zv / (1.0f + expf(-zv));
        out_f32[out_off] = (yj * inv_rms * w) * silu_z;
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
    sq_q = gdn_warp_reduce_sum(sq_q);
    sq_k = gdn_warp_reduce_sum(sq_k);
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
        const float a_log = gdn_read_w(a_log_ptr, hv, aux_is_f32);
        const float dt_b  = gdn_read_w(dt_bias_ptr, hv, aux_is_f32);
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
    float* __restrict__ ssm_state_io,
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
    float* sh = ssm_state_io + ((unsigned long long)h * d_h) * d_h;

    // 41,728 B static shared memory (< 48 KB on sm_75..sm_120).
    __shared__ float s_TM[64][64];
    __shared__ float s_U[64][32];
    __shared__ float s_buf[64][32];
    __shared__ float s_buf2[64][32];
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
                s_buf[c][v] = sh[(unsigned long long)(k0 + c) * d_h + v0 + v];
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
                s_TM[c][v] = sh[(unsigned long long)(k0 + c) * d_h + v0 + v];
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
                sh[(unsigned long long)(k0 + c) * d_h + v0 + v] = acc;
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

    float sq = 0.0f;
    for (u32 d = lane; d < d_h; d += 32u) {
        const float v = y_in[off + d];
        sq = fmaf(v, v, sq);
    }
    sq = gdn_warp_reduce_sum(sq);
    const float inv_rms = rsqrtf(sq / (float)d_h + eps);

    for (u32 d = lane; d < d_h; d += 32u) {
        const float w = (norm_w_ptr != nullptr) ? gdn_read_w(norm_w_ptr, d, norm_w_is_f32) : 1.0f;
        const float zv = z_in[off + d];
        const float silu_z = zv / (1.0f + expf(-zv));
        y_out[off + d] = (y_in[off + d] * inv_rms * w) * silu_z;
    }
}
