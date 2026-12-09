// Orbiq Engine — Layer 2 Backbone Operator Kernels (Norm, Partial RoPE, Router, GPU RAS Sampler)
// 100% header-free CUDA (only `common.cuh` + inline PTX), fast_math = false, loc = 0 B.

#include "common.cuh"

// =============================================================================
// 1. Zero-Centered (or standard) RMSNorm — supports in-place (out == x)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_zero_centered_rmsnorm_f32(
    const float* x,
    const void* __restrict__ w_ptr,
    float* out,
    u32 rows,
    u32 dim,
    float eps,
    i32 zero_centered,
    i32 w_is_f32
) {
    const u32 row = blockIdx.x;
    if (row >= rows || dim == 0u) return;
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;

    const float* xr = x + (unsigned long long)row * dim;
    float*       yr = out + (unsigned long long)row * dim;

    if (dim == 2048u && (((u64)xr | (u64)yr) & 15ULL) == 0ULL) {
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        float4*       yr4 = reinterpret_cast<float4*>(yr);
        const float4 v0 = xr4[tid];
        const float4 v1 = xr4[tid + 128u];
        const float4 v2 = xr4[tid + 256u];
        const float4 v3 = xr4[tid + 384u];
        float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                 + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w
                 + v2.x * v2.x + v2.y * v2.y + v2.z * v2.z + v2.w * v2.w
                 + v3.x * v3.x + v3.y * v3.y + v3.z * v3.z + v3.w * v3.w;
        sq = warp_reduce_sum_f32(sq);
        __shared__ float s_w[4];
        if (lane == 0u) s_w[wid] = sq;
        __syncthreads();
        const float inv_rms = rsqrtf(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) * (1.0f / 2048.0f) + eps);
        auto norm4 = [&](const float4& v, u32 c0) -> float4 {
            float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
            if (w_ptr != nullptr) {
                w0 = read_weight_f32_or_one(w_ptr, c0 + 0u, w_is_f32);
                w1 = read_weight_f32_or_one(w_ptr, c0 + 1u, w_is_f32);
                w2 = read_weight_f32_or_one(w_ptr, c0 + 2u, w_is_f32);
                w3 = read_weight_f32_or_one(w_ptr, c0 + 3u, w_is_f32);
                if (zero_centered != 0) { w0 += 1.0f; w1 += 1.0f; w2 += 1.0f; w3 += 1.0f; }
            }
            return make_float4(v.x * inv_rms * w0, v.y * inv_rms * w1, v.z * inv_rms * w2, v.w * inv_rms * w3);
        };
        yr4[tid]        = norm4(v0, tid << 2u);
        yr4[tid + 128u] = norm4(v1, (tid + 128u) << 2u);
        yr4[tid + 256u] = norm4(v2, (tid + 256u) << 2u);
        yr4[tid + 384u] = norm4(v3, (tid + 384u) << 2u);
        return;
    }

    float sq = 0.0f;
    for (u32 i = tid; i < dim; i += 128u) {
        const float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum_f32(sq);

    __shared__ float s_w[4];
    if (lane == 0u) s_w[wid] = sq;
    __syncthreads();
    const float tot_sq  = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
    const float inv_rms = rsqrtf(tot_sq / (float)dim + eps);

    for (u32 i = tid; i < dim; i += 128u) {
        float w = 1.0f;
        if (w_ptr != nullptr) {
            w = read_weight_f32_or_one(w_ptr, i, w_is_f32);
            if (zero_centered != 0) w += 1.0f;
        }
        yr[i] = xr[i] * inv_rms * w;
    }
}

// =============================================================================
// 2. Residual AXPY + Fused AXPY-RMSNorm + SiLU-Mul + Shared-Expert Gate Add
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_axpy_f32(
    float* dst,
    const float* src,
    float alpha,
    u32 n
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fmaf(alpha, src[i], dst[i]);
}

extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_axpy_rmsnorm_f32(
    float* dst_io,
    const float* src_or_null,
    float alpha,
    const void* __restrict__ norm_w,
    float* norm_out,
    u32 rows,
    u32 dim,
    float eps,
    i32 zero_centered,
    i32 w_is_f32
) {
    const u32 row = blockIdx.x;
    if (row >= rows || dim == 0u) return;
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;

    const unsigned long long off = (unsigned long long)row * dim;
    float* dr = dst_io + off;
    const float* sr = (src_or_null != nullptr) ? (src_or_null + off) : nullptr;
    float* nr = norm_out + off;

    if (dim == 2048u && (((u64)dr | (u64)nr | (sr != nullptr ? (u64)sr : 0ULL)) & 15ULL) == 0ULL) {
        float4*       dr4 = reinterpret_cast<float4*>(dr);
        const float4* sr4 = reinterpret_cast<const float4*>(sr);
        float4*       nr4 = reinterpret_cast<float4*>(nr);
        auto load_add = [&](u32 idx) -> float4 {
            float4 dv = dr4[idx];
            if (sr4 != nullptr) {
                const float4 sv = sr4[idx];
                dv.x = fmaf(alpha, sv.x, dv.x);
                dv.y = fmaf(alpha, sv.y, dv.y);
                dv.z = fmaf(alpha, sv.z, dv.z);
                dv.w = fmaf(alpha, sv.w, dv.w);
                dr4[idx] = dv;
            }
            return dv;
        };
        const float4 v0 = load_add(tid);
        const float4 v1 = load_add(tid + 128u);
        const float4 v2 = load_add(tid + 256u);
        const float4 v3 = load_add(tid + 384u);
        float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                 + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w
                 + v2.x * v2.x + v2.y * v2.y + v2.z * v2.z + v2.w * v2.w
                 + v3.x * v3.x + v3.y * v3.y + v3.z * v3.z + v3.w * v3.w;
        sq = warp_reduce_sum_f32(sq);
        __shared__ float s_w[4];
        if (lane == 0u) s_w[wid] = sq;
        __syncthreads();
        const float inv_rms = rsqrtf(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) * (1.0f / 2048.0f) + eps);
        auto norm4 = [&](const float4& v, u32 c0) -> float4 {
            float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
            if (norm_w != nullptr) {
                w0 = read_weight_f32_or_one(norm_w, c0 + 0u, w_is_f32);
                w1 = read_weight_f32_or_one(norm_w, c0 + 1u, w_is_f32);
                w2 = read_weight_f32_or_one(norm_w, c0 + 2u, w_is_f32);
                w3 = read_weight_f32_or_one(norm_w, c0 + 3u, w_is_f32);
                if (zero_centered != 0) { w0 += 1.0f; w1 += 1.0f; w2 += 1.0f; w3 += 1.0f; }
            }
            return make_float4(v.x * inv_rms * w0, v.y * inv_rms * w1, v.z * inv_rms * w2, v.w * inv_rms * w3);
        };
        nr4[tid]        = norm4(v0, tid << 2u);
        nr4[tid + 128u] = norm4(v1, (tid + 128u) << 2u);
        nr4[tid + 256u] = norm4(v2, (tid + 256u) << 2u);
        nr4[tid + 384u] = norm4(v3, (tid + 384u) << 2u);
        return;
    }

    float sq = 0.0f;
    for (u32 i = tid; i < dim; i += 128u) {
        const float v = (sr != nullptr) ? fmaf(alpha, sr[i], dr[i]) : dr[i];
        dr[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum_f32(sq);

    __shared__ float s_w[4];
    if (lane == 0u) s_w[wid] = sq;
    __syncthreads();
    const float inv_rms = rsqrtf(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) / (float)dim + eps);

    for (u32 i = tid; i < dim; i += 128u) {
        float w = 1.0f;
        if (norm_w != nullptr) {
            w = read_weight_f32_or_one(norm_w, i, w_is_f32);
            if (zero_centered != 0) w += 1.0f;
        }
        nr[i] = dr[i] * inv_rms * w;
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_silu_mul_f32(
    const float* g,
    const float* u,
    float* out,
    u32 n
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = g[i];
        out[i] = (gv / (1.0f + expf(-gv))) * u[i];
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_shared_gate_add_f32(
    float* dst_io,
    const float* __restrict__ src_f32,
    const void* __restrict__ gate_w,
    i32 w_is_f32,
    const float* __restrict__ x_norm_f32,
    u32 rows,
    u32 dim
) {
    const u32 row = blockIdx.x;
    if (row >= rows || dim == 0u) return;
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;

    const unsigned long long off = (unsigned long long)row * dim;
    const float* xr = x_norm_f32 + off;
    const float* sr = src_f32 + off;
    float* dr       = dst_io + off;

    float dot = 0.0f;
    for (u32 i = tid; i < dim; i += 128u) {
        dot = fmaf(read_weight_f32_or_one(gate_w, i, w_is_f32), xr[i], dot);
    }
    dot = warp_reduce_sum_f32(dot);

    __shared__ float s_w[4];
    if (lane == 0u) s_w[wid] = dot;
    __syncthreads();
    const float logit = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
    const float g = 1.0f / (1.0f + expf(-logit));

    for (u32 i = tid; i < dim; i += 128u) {
        dr[i] = fmaf(g, sr[i], dr[i]);
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_shared_gate_scalar_f32(
    const void* __restrict__ gate_w,
    i32 w_is_f32,
    const float* __restrict__ x_norm_f32,
    float* __restrict__ out_g_f32,
    u32 dim
) {
    if (dim == 0u) return;
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;

    float dot = 0.0f;
    if ((dim & 3u) == 0u && (((u64)x_norm_f32 & 15ULL) == 0ULL)) {
        const u32 n4 = dim >> 2u;
        const float4* xr4 = reinterpret_cast<const float4*>(x_norm_f32);
        for (u32 i = tid; i < n4; i += 128u) {
            const float4 xv = xr4[i];
            const u32 c0 = i << 2u;
            dot = fmaf(read_weight_f32_or_one(gate_w, c0 + 0u, w_is_f32), xv.x, dot);
            dot = fmaf(read_weight_f32_or_one(gate_w, c0 + 1u, w_is_f32), xv.y, dot);
            dot = fmaf(read_weight_f32_or_one(gate_w, c0 + 2u, w_is_f32), xv.z, dot);
            dot = fmaf(read_weight_f32_or_one(gate_w, c0 + 3u, w_is_f32), xv.w, dot);
        }
    } else {
        for (u32 i = tid; i < dim; i += 128u) {
            dot = fmaf(read_weight_f32_or_one(gate_w, i, w_is_f32), x_norm_f32[i], dot);
        }
    }
    dot = warp_reduce_sum_f32(dot);

    __shared__ float s_w[4];
    if (lane == 0u) s_w[wid] = dot;
    __syncthreads();
    if (tid == 0u) {
        const float logit = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
        out_g_f32[0] = 1.0f / (1.0f + expf(-logit));
    }
}

// =============================================================================
// 3. Drama-3 MTP Unfolded [RMSNorm(E), RMSNorm(H)] Concat (batched rows >= 1)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_mtp_unfolded_eh_cat_f32(
    const float* __restrict__ h_f32,
    const i32* __restrict__ code_ptr_or_null,
    i32 direct_code,
    i32 is_sem,
    const u16* __restrict__ emb_table_f16,
    i32 vocab_size,
    const float* __restrict__ unseen_f32_or_null,
    const void* __restrict__ enorm_w,
    const void* __restrict__ hnorm_w,
    i32 w_is_f32,
    float* __restrict__ out_2d_f32,
    u32 rows,
    u32 d,
    float eps,
    i32 zero_centered,
    const i32* __restrict__ sem_slot_ids_or_null
) {
    const u32 row = blockIdx.x;
    if (row >= rows || d == 0u) return;
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;

    const bool sem_enabled = (is_sem != 0) &&
        (sem_slot_ids_or_null == nullptr || sem_slot_ids_or_null[row] >= 0);
    const i32 code = sem_enabled ? (code_ptr_or_null != nullptr ? code_ptr_or_null[row] : direct_code) : -1;
    const bool valid_code = (sem_enabled && emb_table_f16 != nullptr && code >= 0 && code < vocab_size);
    const u16* erow = valid_code ? (emb_table_f16 + (unsigned long long)(u32)code * d) : nullptr;
    const float* hrow = h_f32 + (unsigned long long)row * d;
    const float* urow = (unseen_f32_or_null != nullptr) ? (unseen_f32_or_null + (unsigned long long)row * d) : nullptr;
    float* out_row = out_2d_f32 + (unsigned long long)row * (2u * d);

    __shared__ float s_ev[2048];
    const bool can_vec8 = (d <= 2048u) && ((d & 7u) == 0u)
        && (((u64)erow & 15ULL) == 0ULL)
        && (((u64)urow & 15ULL) == 0ULL)
        && (((u64)hrow & 15ULL) == 0ULL);

    float sq_e = 0.0f;
    float sq_h = 0.0f;
    if (can_vec8) {
        const u32 n8 = d >> 3u;
        const uint4* er16 = (const uint4*)erow;
        const float4* ur4 = (const float4*)urow;
        const float4* hr4 = (const float4*)hrow;
        for (u32 c = tid; c < n8; c += 128u) {
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            float e4 = 0.0f, e5 = 0.0f, e6 = 0.0f, e7 = 0.0f;
            if (er16 != nullptr) {
                const uint4 ev = er16[c];
                e0 = fp16_to_f32((u16)(ev.x & 0xFFFFu));
                e1 = fp16_to_f32((u16)(ev.x >> 16u));
                e2 = fp16_to_f32((u16)(ev.y & 0xFFFFu));
                e3 = fp16_to_f32((u16)(ev.y >> 16u));
                e4 = fp16_to_f32((u16)(ev.z & 0xFFFFu));
                e5 = fp16_to_f32((u16)(ev.z >> 16u));
                e6 = fp16_to_f32((u16)(ev.w & 0xFFFFu));
                e7 = fp16_to_f32((u16)(ev.w >> 16u));
            }
            if (ur4 != nullptr) {
                const float4 u0 = ur4[c * 2u + 0u];
                const float4 u1 = ur4[c * 2u + 1u];
                e0 += u0.x; e1 += u0.y; e2 += u0.z; e3 += u0.w;
                e4 += u1.x; e5 += u1.y; e6 += u1.z; e7 += u1.w;
            }
            const u32 base = c * 8u;
            s_ev[base + 0u] = e0; s_ev[base + 1u] = e1;
            s_ev[base + 2u] = e2; s_ev[base + 3u] = e3;
            s_ev[base + 4u] = e4; s_ev[base + 5u] = e5;
            s_ev[base + 6u] = e6; s_ev[base + 7u] = e7;
            sq_e = fmaf(e0, e0, sq_e); sq_e = fmaf(e1, e1, sq_e);
            sq_e = fmaf(e2, e2, sq_e); sq_e = fmaf(e3, e3, sq_e);
            sq_e = fmaf(e4, e4, sq_e); sq_e = fmaf(e5, e5, sq_e);
            sq_e = fmaf(e6, e6, sq_e); sq_e = fmaf(e7, e7, sq_e);

            const float4 h0 = hr4[c * 2u + 0u];
            const float4 h1 = hr4[c * 2u + 1u];
            sq_h = fmaf(h0.x, h0.x, sq_h); sq_h = fmaf(h0.y, h0.y, sq_h);
            sq_h = fmaf(h0.z, h0.z, sq_h); sq_h = fmaf(h0.w, h0.w, sq_h);
            sq_h = fmaf(h1.x, h1.x, sq_h); sq_h = fmaf(h1.y, h1.y, sq_h);
            sq_h = fmaf(h1.z, h1.z, sq_h); sq_h = fmaf(h1.w, h1.w, sq_h);
        }
    } else {
        for (u32 i = tid; i < d; i += 128u) {
            float ev = (erow != nullptr) ? fp16_to_f32(erow[i]) : 0.0f;
            if (urow != nullptr) ev += urow[i];
            const float hv = hrow[i];
            sq_e = fmaf(ev, ev, sq_e);
            sq_h = fmaf(hv, hv, sq_h);
        }
    }
    sq_e = warp_reduce_sum_f32(sq_e);
    sq_h = warp_reduce_sum_f32(sq_h);

    __shared__ float s_e[4];
    __shared__ float s_h[4];
    if (lane == 0u) {
        s_e[wid] = sq_e;
        s_h[wid] = sq_h;
    }
    __syncthreads();
    const float inv_e = rsqrtf(((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) / (float)d + eps);
    const float inv_h = rsqrtf(((s_h[0] + s_h[1]) + (s_h[2] + s_h[3])) / (float)d + eps);

    for (u32 i = tid; i < d; i += 128u) {
        const float ev = can_vec8
            ? s_ev[i]
            : (((erow != nullptr) ? fp16_to_f32(erow[i]) : 0.0f) + ((urow != nullptr) ? urow[i] : 0.0f));
        float ew = read_weight_f32_or_one(enorm_w, i, w_is_f32);
        float hw = read_weight_f32_or_one(hnorm_w, i, w_is_f32);
        if (zero_centered != 0) {
            if (enorm_w != nullptr) ew += 1.0f;
            if (hnorm_w != nullptr) hw += 1.0f;
        }
        out_row[i]     = ev * inv_e * ew;
        out_row[d + i] = hrow[i] * inv_h * hw;
    }
}

// =============================================================================
// 4. Standalone Partial RoPE (supports interleaved and half-split, batched/prefill)
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_partial_rope_f32(
    float* __restrict__ x_f32,
    const i32* __restrict__ pos_dev_or_null,
    i32 pos_scalar,
    u32 n_tokens,
    u32 n_heads,
    u32 head_dim,
    u32 rot_dim,
    float theta,
    i32 interleaved
) {
    const u32 half_r = rot_dim >> 1u;
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 tok = blockIdx.y;
    if (tok >= n_tokens || idx >= n_heads * half_r || half_r == 0u) return;

    const u32 h = idx / half_r;
    const u32 i = idx - h * half_r;
    const i32 pos = (pos_dev_or_null != nullptr) ? pos_dev_or_null[tok] : (pos_scalar + (i32)tok);

    const float inv_freq = expf(-((float)(2u * i) / (float)rot_dim) * logf(theta));
    float sn = 0.0f, cs = 1.0f;
    sincos_f64_to_f32((double)pos * (double)inv_freq, sn, cs);

    float* xh = x_f32 + ((unsigned long long)tok * n_heads + h) * head_dim;
    const u32 i0 = (interleaved != 0) ? (2u * i) : i;
    const u32 i1 = (interleaved != 0) ? (2u * i + 1u) : (i + half_r);
    const float a = xh[i0];
    const float b = xh[i1];
    xh[i0] = fmaf(a, cs, -b * sn);
    xh[i1] = fmaf(a, sn,  b * cs);
}

// =============================================================================
// 5. Router Softmax + Top-K (norm_topk_prob exact match)
// =============================================================================
extern "C" __global__ __launch_bounds__(32, 8)
void orbiq_router_softmax_topk_f32(
    const float* __restrict__ logits,
    i32* __restrict__ d_topk_ids,
    float* __restrict__ d_topk_w,
    u32 batch,
    u32 num_experts,
    u32 top_k,
    i32 norm_topk_prob,
    const i32* __restrict__ slot_ids_or_null,
    i32* __restrict__ d_opt_log_ids_or_null
) {
    const u32 tok = blockIdx.x;
    if (tok >= batch || num_experts == 0u || top_k == 0u) return;
    const u32 lane = threadIdx.x & 31u;
    const u32 eff_k = (top_k <= num_experts) ? top_k : num_experts;
    const float* row = logits + (unsigned long long)tok * num_experts;
    i32*   out_ids = d_topk_ids + (unsigned long long)tok * top_k;
    float* out_w   = d_topk_w   + (unsigned long long)tok * top_k;
    i32*   log_ids = (d_opt_log_ids_or_null != nullptr)
        ? (d_opt_log_ids_or_null + (unsigned long long)tok * top_k) : nullptr;
    if (slot_ids_or_null != nullptr && slot_ids_or_null[tok] < 0) {
        if (lane == 0u) {
            for (u32 k = 0u; k < top_k; ++k) {
                out_ids[k] = -1;
                out_w[k]   = 0.0f;
                if (log_ids != nullptr) log_ids[k] = -1;
            }
        }
        return;
    }

    if (num_experts == 256u) {
        // Pure-register 8-element/lane fast path for Drama-3 (256 experts): zero SMEM!
        float p0 = row[lane +   0u], p1 = row[lane +  32u], p2 = row[lane +  64u], p3 = row[lane +  96u];
        float p4 = row[lane + 128u], p5 = row[lane + 160u], p6 = row[lane + 192u], p7 = row[lane + 224u];
        float lmax = fmaxf(fmaxf(fmaxf(p0, p1), fmaxf(p2, p3)), fmaxf(fmaxf(p4, p5), fmaxf(p6, p7)));
        lmax = warp_reduce_max_f32(lmax);

        p0 = expf(p0 - lmax); p1 = expf(p1 - lmax); p2 = expf(p2 - lmax); p3 = expf(p3 - lmax);
        p4 = expf(p4 - lmax); p5 = expf(p5 - lmax); p6 = expf(p6 - lmax); p7 = expf(p7 - lmax);
        const float lsum = warp_reduce_sum_f32(((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)));
        const float inv_s = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        p0 *= inv_s; p1 *= inv_s; p2 *= inv_s; p3 *= inv_s;
        p4 *= inv_s; p5 *= inv_s; p6 *= inv_s; p7 *= inv_s;

        float w_sum = 0.0f;
        for (u32 k = 0u; k < eff_k; ++k) {
            float bv = p0; i32 bi = (i32)(lane +   0u);
            if (p1 > bv) { bv = p1; bi = (i32)(lane +  32u); }
            if (p2 > bv) { bv = p2; bi = (i32)(lane +  64u); }
            if (p3 > bv) { bv = p3; bi = (i32)(lane +  96u); }
            if (p4 > bv) { bv = p4; bi = (i32)(lane + 128u); }
            if (p5 > bv) { bv = p5; bi = (i32)(lane + 160u); }
            if (p6 > bv) { bv = p6; bi = (i32)(lane + 192u); }
            if (p7 > bv) { bv = p7; bi = (i32)(lane + 224u); }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const i32   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if ((u32)(bi & 31) == lane) {
                const u32 slot8 = (u32)bi >> 5u;
                if (slot8 == 0u) p0 = -2.0f;
                else if (slot8 == 1u) p1 = -2.0f;
                else if (slot8 == 2u) p2 = -2.0f;
                else if (slot8 == 3u) p3 = -2.0f;
                else if (slot8 == 4u) p4 = -2.0f;
                else if (slot8 == 5u) p5 = -2.0f;
                else if (slot8 == 6u) p6 = -2.0f;
                else                  p7 = -2.0f;
            }
            if (lane == 0u) {
                out_ids[k] = bi;
                out_w[k]   = bv;
                if (log_ids != nullptr) log_ids[k] = bi;
                w_sum += bv;
            }
        }
        if (lane == 0u) {
            for (u32 k = eff_k; k < top_k; ++k) {
                out_ids[k] = 0;
                out_w[k]   = 0.0f;
                if (log_ids != nullptr) log_ids[k] = 0;
            }
            if (norm_topk_prob != 0 && w_sum > 0.0f) {
                const float inv_w = 1.0f / w_sum;
                for (u32 k = 0u; k < eff_k; ++k) out_w[k] *= inv_w;
            }
        }
        return;
    }

    if (num_experts <= 512u) {
        __shared__ float s_p[512];
        float lmax = -1e38f;
        for (u32 e = lane; e < num_experts; e += 32u) {
            const float v = row[e];
            s_p[e] = v;
            lmax = fmaxf(lmax, v);
        }
        lmax = warp_reduce_max_f32(lmax);

        float lsum = 0.0f;
        for (u32 e = lane; e < num_experts; e += 32u) {
            const float pv = expf(s_p[e] - lmax);
            s_p[e] = pv;
            lsum += pv;
        }
        lsum = warp_reduce_sum_f32(lsum);
        const float inv_s = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        for (u32 e = lane; e < num_experts; e += 32u) s_p[e] *= inv_s;
        __syncwarp();

        float w_sum = 0.0f;
        for (u32 k = 0u; k < eff_k; ++k) {
            float bv = -1.0f;
            i32   bi = 0;
            for (u32 e = lane; e < num_experts; e += 32u) {
                const float pv = s_p[e];
                if (pv > bv || (pv == bv && (i32)e < bi)) {
                    bv = pv;
                    bi = (i32)e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const i32   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0u) {
                out_ids[k] = bi;
                out_w[k]   = bv;
                if (log_ids != nullptr) log_ids[k] = bi;
                s_p[bi]    = -2.0f;
                w_sum += bv;
            }
            __syncwarp();
        }
        if (lane == 0u) {
            for (u32 k = eff_k; k < top_k; ++k) {
                out_ids[k] = 0;
                out_w[k]   = 0.0f;
                if (log_ids != nullptr) log_ids[k] = 0;
            }
            if (norm_topk_prob != 0 && w_sum > 0.0f) {
                const float inv_w = 1.0f / w_sum;
                for (u32 k = 0u; k < eff_k; ++k) out_w[k] *= inv_w;
            }
        }
        return;
    }

    // Fallback for > 512 experts (zero local memory).
    float lmax = -1e38f;
    for (u32 e = lane; e < num_experts; e += 32u) lmax = fmaxf(lmax, row[e]);
    lmax = warp_reduce_max_f32(lmax);
    float lsum = 0.0f;
    for (u32 e = lane; e < num_experts; e += 32u) lsum += expf(row[e] - lmax);
    lsum = warp_reduce_sum_f32(lsum);
    const float inv_s = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;

    float cap = 1e38f;
    float w_sum = 0.0f;
    for (u32 k = 0u; k < eff_k; ++k) {
        float bv = -1e38f;
        i32   bi = 0;
        for (u32 e = lane; e < num_experts; e += 32u) {
            const float v = row[e];
            bool used = false;
            for (u32 p = 0u; p < k; ++p) {
                if (out_ids[p] == (i32)e) { used = true; break; }
            }
            if (!used && v <= cap && (v > bv || (v == bv && (i32)e < bi))) {
                bv = v;
                bi = (i32)e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const i32   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            const float pw = expf(bv - lmax) * inv_s;
            out_ids[k] = bi;
            out_w[k]   = pw;
            if (log_ids != nullptr) log_ids[k] = bi;
            w_sum += pw;
        }
        cap = bv;
        __threadfence_block();
        __syncwarp();
    }
    if (lane == 0u) {
        for (u32 k = eff_k; k < top_k; ++k) {
            out_ids[k] = 0;
            out_w[k]   = 0.0f;
            if (log_ids != nullptr) log_ids[k] = 0;
        }
        if (norm_topk_prob != 0 && w_sum > 0.0f) {
            const float inv_w = 1.0f / w_sum;
            for (u32 k = 0u; k < eff_k; ++k) out_w[k] *= inv_w;
        }
    }
}

// =============================================================================
// 6. GPU-Side Semantic Sampler (Temperature, Top-K, Top-P, Rep-Penalty, RAS)
//    Zero host round-trip, deterministic exact Top-K/Top-P for K <= 256, loc = 0 B.
// =============================================================================
static __device__ __forceinline__ float ops_penalized_logit(
    const float* __restrict__ row,
    i32 idx,
    const i32* s_rp,
    u32 n_rp,
    float rep_penalty
) {
    float v = row[idx];
    if (n_rp > 0u) {
        for (u32 r = 0u; r < n_rp; ++r) {
            if (s_rp[r] == idx) {
                v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
                break;
            }
        }
    }
    return v;
}

static __device__ __forceinline__ bool ops_pair_better(float va, i32 ia, float vb, i32 ib) {
    return (va > vb) || (va == vb && ia < ib);
}

static __device__ __forceinline__ void ops_bitonic_sort_256(float* s_v, i32* s_i) {
    const u32 tid = threadIdx.x;
    for (u32 size = 2u; size <= 256u; size <<= 1u) {
        const bool desc = ((tid & size) == 0u);
        for (u32 stride = size >> 1u; stride > 0u; stride >>= 1u) {
            const u32 ixj = tid ^ stride;
            if (ixj > tid) {
                const float va = s_v[tid];
                const i32   ia = s_i[tid];
                const float vb = s_v[ixj];
                const i32   ib = s_i[ixj];
                const bool a_better = ops_pair_better(va, ia, vb, ib);
                const bool do_swap = desc ? (!a_better) : a_better;
                if (do_swap) {
                    s_v[tid] = vb; s_i[tid] = ib;
                    s_v[ixj] = va; s_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

static __device__ __forceinline__ void ops_bitonic_sort_64(float* s_v, i32* s_i) {
    const u32 tid = threadIdx.x;
    for (u32 size = 2u; size <= 64u; size <<= 1u) {
        const bool desc = ((tid & size) == 0u);
        for (u32 stride = size >> 1u; stride > 0u; stride >>= 1u) {
            if (tid < 64u) {
                const u32 ixj = tid ^ stride;
                if (ixj > tid) {
                    const float va = s_v[tid];
                    const i32   ia = s_i[tid];
                    const float vb = s_v[ixj];
                    const i32   ib = s_i[ixj];
                    const bool a_better = ops_pair_better(va, ia, vb, ib);
                    if (desc ? (!a_better) : a_better) {
                        s_v[tid] = vb; s_i[tid] = ib;
                        s_v[ixj] = va; s_i[ixj] = ia;
                    }
                }
            }
            if (stride >= 32u) {
                __syncthreads();
            } else if (tid < 64u) {
                __syncwarp(0xFFFFFFFFu);
            }
        }
    }
    __syncthreads();
}

struct alignas(16) DeviceSampleParamsDev {
    float temperature;
    float top_p;
    float eps_cut;
    float repetition_penalty;
    i32   top_k;
    i32   eos_index;
    u32   rep_window;
    u32   ras_window;
    u32   ras_max_repeats;
    float ras_temperature;
    i32   ras_top_k;
    float ras_top_p;
    u32   flags;
    u32   pad[3];
};

static_assert(sizeof(DeviceSampleParamsDev) == 64u, "DeviceSampleParamsDev must be 64 bytes");

static __device__ __forceinline__ u32 ops_float_to_ordered_u32(float f) {
    u32 u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u; // canonicalize -0.0f -> +0.0f
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static __device__ __forceinline__ float ops_ordered_u32_to_float(u32 o) {
    const u32 u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(u);
}

static __device__ __forceinline__ u32 ops_cta_reduce_sum_u32(u32 v, u32 lane, u32 wid, u32* s_red_u) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (lane == 0u) s_red_u[wid] = v;
    __syncthreads();
    const u32 tot = (s_red_u[0] + s_red_u[1]) + (s_red_u[2] + s_red_u[3])
                  + (s_red_u[4] + s_red_u[5]) + (s_red_u[6] + s_red_u[7]);
    __syncthreads();
    return tot;
}

static __device__ __forceinline__ float ops_cta_reduce_sum_f32(float v, u32 lane, u32 wid, float* s_red_v) {
    v = warp_reduce_sum_f32(v);
    if (lane == 0u) s_red_v[wid] = v;
    __syncthreads();
    const float tot = ((s_red_v[0] + s_red_v[1]) + (s_red_v[2] + s_red_v[3]))
                    + ((s_red_v[4] + s_red_v[5]) + (s_red_v[6] + s_red_v[7]));
    __syncthreads();
    return tot;
}

static __device__ __forceinline__ i32 ops_draw_cta256(
    const float* __restrict__ row,
    i32 vocab_slice,
    const i32* s_rp,
    u32 n_rp,
    float rep_penalty,
    float temperature,
    i32 top_k,
    float top_p,
    float eps_cut,
    u64 draw_seed,
    float* s_v,
    i32* s_i,
    float* s_red_v,
    i32* s_red_i,
    u32* s_red_u,
    u32* s_cnt,
    i32* s_chosen
) {
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;

    float lmax = -3.4028234e38f;
    i32   lidx = 0;
    float lmin =  3.4028234e38f;
    u32   lfin = 0u;
    for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
        const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
        if (isfinite(v)) {
            if (lfin == 0u || v > lmax || (v == lmax && i < lidx)) { lmax = v; lidx = i; }
            if (lfin == 0u || v < lmin) lmin = v;
            ++lfin;
        }
    }
    const u32 total_fin = ops_cta_reduce_sum_u32(lfin, lane, wid, s_red_u);
    if (total_fin == 0u) return 0;

    if (lfin == 0u) {
        lmax = -3.4028234e38f;
        lidx = vocab_slice;
        lmin =  3.4028234e38f;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        const i32   oi = __shfl_xor_sync(0xFFFFFFFFu, lidx, off);
        if (oi < vocab_slice && (lidx >= vocab_slice || ov > lmax || (ov == lmax && oi < lidx))) {
            lmax = ov;
            lidx = oi;
        }
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
    }
    if (lane == 0u) {
        s_red_v[wid] = lmax;
        s_red_i[wid] = lidx;
    }
    __syncthreads();

    float gmax = -3.4028234e38f;
    i32   gidx = vocab_slice;
    for (u32 w = 0u; w < 8u; ++w) {
        if (s_red_i[w] < vocab_slice && (gidx >= vocab_slice || s_red_v[w] > gmax || (s_red_v[w] == gmax && s_red_i[w] < gidx))) {
            gmax = s_red_v[w];
            gidx = s_red_i[w];
        }
    }
    __syncthreads();
    if (lane == 0u) s_red_v[wid] = lmin;
    __syncthreads();
    float gmin = s_red_v[0];
    for (u32 w = 1u; w < 8u; ++w) gmin = fminf(gmin, s_red_v[w]);
    __syncthreads();

    if (gidx >= vocab_slice) return 0;
    if (temperature <= 1e-5f || top_k == 1 || vocab_slice <= 1 || total_fin <= 1u) {
        return gidx;
    }

    const float inv_t = 1.0f / temperature;
    i32 eff_k = (top_k > 0 && top_k < vocab_slice) ? top_k : vocab_slice;
    if ((u32)eff_k > total_fin) eff_k = (i32)total_fin;

    const u32 gmin_u = ops_float_to_ordered_u32(gmin);
    const u32 gmax_u = ops_float_to_ordered_u32(gmax);

    // Exact sorted Top-K + Top-P path (eff_k <= 256): matches CPU FP32 sorted sampling bit-for-bit!
    if (eff_k <= 256) {
        s_v[tid] = -3.4028234e38f;
        s_i[tid] = vocab_slice;
        __syncthreads();

        if (vocab_slice <= 256) {
            if ((i32)tid < vocab_slice) {
                const float v = ops_penalized_logit(row, (i32)tid, s_rp, n_rp, rep_penalty);
                if (isfinite(v)) {
                    s_v[tid] = v;
                    s_i[tid] = (i32)tid;
                }
            }
            __syncthreads();
        } else {
            // Exact IEEE-754 order-preserving 32-step bit-space bisection:
            // Invariants: count(v >= lo) >= eff_k; if hi_u > lo_u then count(v >= hi) < eff_k.
            u32 lo_u = gmin_u;
            u32 hi_u = gmax_u;

            u32 cnt_hi = 0u;
            for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
                const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
                if (isfinite(v) && v >= gmax) ++cnt_hi;
            }
            const u32 tot_hi = ops_cta_reduce_sum_u32(cnt_hi, lane, wid, s_red_u);
            if ((i32)tot_hi >= eff_k) {
                lo_u = gmax_u;
                hi_u = gmax_u;
            } else {
                for (int it = 0; it < 32; ++it) {
                    if (hi_u - lo_u <= 1u) break;
                    const u32 mid_u = lo_u + ((hi_u - lo_u) >> 1u);
                    const float mid = ops_ordered_u32_to_float(mid_u);
                    u32 cnt = 0u;
                    for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
                        const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
                        if (isfinite(v) && v >= mid) ++cnt;
                    }
                    const u32 tot = ops_cta_reduce_sum_u32(cnt, lane, wid, s_red_u);
                    if ((i32)tot >= eff_k) lo_u = mid_u;
                    else                   hi_u = mid_u;
                }
            }
            const float lo = ops_ordered_u32_to_float(lo_u);

            if (tid == 0u) *s_cnt = 0u;
            __syncthreads();

            // Pass 1: gather all elements strictly > lo (guaranteed count < eff_k <= 256!)
            for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
                const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
                if (isfinite(v) && v > lo) {
                    const u32 pos = atomicAdd(s_cnt, 1u);
                    if (pos < 256u) {
                        s_v[pos] = v;
                        s_i[pos] = i;
                    }
                }
            }
            __syncthreads();

            // Pass 2: deterministically fill ties with v == lo in ascending index order.
            for (i32 base = 0; base < vocab_slice; base += 256) {
                const u32 cur_n = *s_cnt;
                if (cur_n >= (u32)eff_k) break;
                const i32 idx = base + (i32)tid;
                bool match = false;
                if (idx < vocab_slice) {
                    const float v = ops_penalized_logit(row, idx, s_rp, n_rp, rep_penalty);
                    if (isfinite(v) && v == lo) match = true;
                }
                const u32 wmask = __ballot_sync(0xFFFFFFFFu, match);
                const u32 wcnt  = (u32)__popc(wmask);
                const u32 wrank = (u32)__popc(wmask & ((1u << lane) - 1u));
                if (lane == 0u) s_red_u[wid] = wcnt;
                __syncthreads();
                u32 warp_off = 0u;
                for (u32 w = 0u; w < wid; ++w) warp_off += s_red_u[w];
                if (match) {
                    const u32 dst = cur_n + warp_off + wrank;
                    if (dst < (u32)eff_k) {
                        s_v[dst] = lo;
                        s_i[dst] = idx;
                    }
                }
                __syncthreads();
                if (tid == 0u) {
                    const u32 add_tot = (s_red_u[0] + s_red_u[1]) + (s_red_u[2] + s_red_u[3])
                                      + (s_red_u[4] + s_red_u[5]) + (s_red_u[6] + s_red_u[7]);
                    const u32 nxt = cur_n + add_tot;
                    *s_cnt = (nxt < (u32)eff_k) ? nxt : (u32)eff_k;
                }
                __syncthreads();
            }
        }

        ops_bitonic_sort_256(s_v, s_i);

        if (tid == 0u) {
            float topk_sum = 0.0f;
            i32 n_valid = 0;
            for (i32 j = 0; j < eff_k; ++j) {
                if (s_i[j] >= vocab_slice || !isfinite(s_v[j])) break;
                const float w = expf((s_v[j] - gmax) * inv_t);
                s_v[j] = w;
                topk_sum += w;
                ++n_valid;
            }
            if (n_valid <= 1 || !(topk_sum > 0.0f)) {
                *s_chosen = (n_valid >= 1) ? s_i[0] : gidx;
            } else {
                const float inv_topk = 1.0f / topk_sum;
                float cum_before = 0.0f;
                float kept_sum   = 0.0f;
                i32   kept       = 0;
                for (i32 j = 0; j < n_valid; ++j) {
                    const float p = s_v[j] * inv_topk;
                    const bool pass_tp = (top_p >= 1.0f || top_p <= 0.0f) || (cum_before < top_p);
                    const bool pass_ep = (eps_cut <= 0.0f) || (p >= eps_cut);
                    if (j == 0 || (pass_tp && pass_ep)) {
                        s_v[j] = p;
                        kept_sum += p;
                        ++kept;
                    } else {
                        break;
                    }
                    cum_before += p;
                }
                if (kept <= 1 || !(kept_sum > 0.0f)) {
                    *s_chosen = s_i[0];
                } else {
                    const u64 h = splitmix64_dev(draw_seed);
                    const float u = (float)(((double)(h >> 11u) + 0.5) * (1.0 / 9007199254740992.0)) * kept_sum;
                    float acc = 0.0f;
                    i32 pick = s_i[kept - 1];
                    for (i32 j = 0; j < kept; ++j) {
                        acc += s_v[j];
                        if (u <= acc) { pick = s_i[j]; break; }
                    }
                    *s_chosen = pick;
                }
            }
        }
        __syncthreads();
        return *s_chosen;
    }

    // Large-K / full-vocab path (eff_k > 256):
    // 1. Exact IEEE-754 bit-space Top-K cutoff + deterministic index tie-breaking.
    u32   k_lo_u        = gmin_u;
    float k_lo          = gmin;
    i32   k_tie_max_idx = vocab_slice - 1;
    if (eff_k < (i32)total_fin) {
        u32 lo_u = gmin_u;
        u32 hi_u = gmax_u;
        u32 cnt_hi = 0u;
        for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
            const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
            if (isfinite(v) && v >= gmax) ++cnt_hi;
        }
        if ((i32)ops_cta_reduce_sum_u32(cnt_hi, lane, wid, s_red_u) >= eff_k) {
            lo_u = gmax_u;
            hi_u = gmax_u;
        } else {
            for (int it = 0; it < 32; ++it) {
                if (hi_u - lo_u <= 1u) break;
                const u32 mid_u = lo_u + ((hi_u - lo_u) >> 1u);
                const float mid = ops_ordered_u32_to_float(mid_u);
                u32 cnt = 0u;
                for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
                    const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
                    if (isfinite(v) && v >= mid) ++cnt;
                }
                const u32 tot = ops_cta_reduce_sum_u32(cnt, lane, wid, s_red_u);
                if ((i32)tot >= eff_k) lo_u = mid_u;
                else                   hi_u = mid_u;
            }
        }
        k_lo_u = lo_u;
        k_lo   = ops_ordered_u32_to_float(k_lo_u);

        u32 l_gt = 0u, l_eq = 0u;
        for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
            const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
            if (isfinite(v)) {
                if (v > k_lo) ++l_gt;
                else if (v == k_lo) ++l_eq;
            }
        }
        const u32 n_gt = ops_cta_reduce_sum_u32(l_gt, lane, wid, s_red_u);
        const u32 n_eq = ops_cta_reduce_sum_u32(l_eq, lane, wid, s_red_u);
        if ((i32)(n_gt + n_eq) > eff_k) {
            const i32 need_ties = eff_k - (i32)n_gt;
            i32 ilo = 0, ihi = vocab_slice - 1;
            for (int it = 0; it < 24; ++it) {
                if (ilo >= ihi) break;
                const i32 imid = ilo + ((ihi - ilo) >> 1);
                u32 c = 0u;
                for (i32 i = (i32)tid; i <= imid; i += 256) {
                    const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
                    if (isfinite(v) && v == k_lo) ++c;
                }
                if ((i32)ops_cta_reduce_sum_u32(c, lane, wid, s_red_u) >= need_ties) ihi = imid;
                else ilo = imid + 1;
            }
            k_tie_max_idx = ilo;
        }
    }

    // 2. Compute exact Top-K probability sum (normalized over retained Top-K mass!)
    float l_topk_sum = 0.0f;
    for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
        const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
        if (isfinite(v) && (v > k_lo || (v == k_lo && i <= k_tie_max_idx))) {
            l_topk_sum += expf((v - gmax) * inv_t);
        }
    }
    const float topk_sum = ops_cta_reduce_sum_f32(l_topk_sum, lane, wid, s_red_v);
    if (!(topk_sum > 0.0f)) return gidx;
    const float inv_topk = 1.0f / topk_sum;

    // 3. Exact Top-P cutoff in bit-space over Top-K mass (`cum_before < top_p`, including boundary token!)
    float p_cut         = k_lo;
    i32   p_tie_max_idx = k_tie_max_idx;
    if (top_p > 0.0f && top_p < 1.0f) {
        u32 plo_u = k_lo_u;
        u32 phi_u = gmax_u;
        float lm_hi = 0.0f;
        for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
            const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
            if (isfinite(v) && (v > k_lo || (v == k_lo && i <= k_tie_max_idx)) && v >= gmax) {
                lm_hi += expf((v - gmax) * inv_t) * inv_topk;
            }
        }
        if (ops_cta_reduce_sum_f32(lm_hi, lane, wid, s_red_v) >= top_p) {
            plo_u = gmax_u;
            phi_u = gmax_u;
        } else {
            for (int it = 0; it < 32; ++it) {
                if (phi_u - plo_u <= 1u) break;
                const u32 mid_u = plo_u + ((phi_u - plo_u) >> 1u);
                const float mid = ops_ordered_u32_to_float(mid_u);
                float lm = 0.0f;
                for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
                    const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
                    if (isfinite(v) && (v > k_lo || (v == k_lo && i <= k_tie_max_idx)) && v >= mid) {
                        lm += expf((v - gmax) * inv_t) * inv_topk;
                    }
                }
                if (ops_cta_reduce_sum_f32(lm, lane, wid, s_red_v) >= top_p) plo_u = mid_u;
                else                                                         phi_u = mid_u;
            }
        }
        p_cut = ops_ordered_u32_to_float(plo_u);
        if (p_cut > gmax) p_cut = gmax;

        float l_mass_gt = 0.0f;
        u32   l_eq_p    = 0u;
        for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
            const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
            if (isfinite(v) && (v > k_lo || (v == k_lo && i <= k_tie_max_idx))) {
                if (v > p_cut)       l_mass_gt += expf((v - gmax) * inv_t) * inv_topk;
                else if (v == p_cut) ++l_eq_p;
            }
        }
        const float mass_gt = ops_cta_reduce_sum_f32(l_mass_gt, lane, wid, s_red_v);
        const u32   n_eq_p  = ops_cta_reduce_sum_u32(l_eq_p, lane, wid, s_red_u);
        if (n_eq_p > 1u) {
            const float p_each = expf((p_cut - gmax) * inv_t) * inv_topk;
            const float rem = top_p - mass_gt;
            i32 need_p = (p_each > 0.0f && rem > 0.0f) ? (i32)ceilf(rem / p_each) : 1;
            if (need_p < 1) need_p = 1;
            if ((u32)need_p < n_eq_p) {
                i32 ilo = 0, ihi = vocab_slice - 1;
                for (int it = 0; it < 24; ++it) {
                    if (ilo >= ihi) break;
                    const i32 imid = ilo + ((ihi - ilo) >> 1);
                    u32 c = 0u;
                    for (i32 i = (i32)tid; i <= imid; i += 256) {
                        const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
                        if (isfinite(v) && (v > k_lo || (v == k_lo && i <= k_tie_max_idx)) && v == p_cut) ++c;
                    }
                    if ((i32)ops_cta_reduce_sum_u32(c, lane, wid, s_red_u) >= need_p) ihi = imid;
                    else ilo = imid + 1;
                }
                p_tie_max_idx = ilo;
            } else {
                p_tie_max_idx = (p_cut == k_lo) ? k_tie_max_idx : (vocab_slice - 1);
            }
        } else {
            p_tie_max_idx = (p_cut == k_lo) ? k_tie_max_idx : (vocab_slice - 1);
        }
    }

    // 4. Exact Gumbel-max over eligible tokens (always includes argmax `gidx`, applies `eps_cut`, never `exp(> 0)`)
    float best_g = -3.4028234e38f;
    i32   best_t = gidx;
    bool  has_any = false;
    for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
        const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
        if (!isfinite(v)) continue;
        bool eligible = (i == gidx);
        if (!eligible) {
            const bool in_k = (v > k_lo) || (v == k_lo && i <= k_tie_max_idx);
            const bool in_p = (v > p_cut) || (v == p_cut && i <= p_tie_max_idx);
            if (in_k && in_p) {
                const float pr = expf((v - gmax) * inv_t) * inv_topk;
                eligible = (eps_cut <= 0.0f) || (pr >= eps_cut);
            }
        }
        if (eligible) {
            const u64 h = splitmix64_dev(draw_seed ^ (u64)(u32)i);
            const float uf = fminf(fmaxf((float)(((double)((h >> 11u) | 1ULL)) * (1.0 / 9007199254740992.0)), 1e-7f), 0.99999994f);
            const float sc = (v - gmax) * inv_t - logf(-logf(uf));
            if (!has_any || sc > best_g || (sc == best_g && i < best_t)) {
                best_g = sc;
                best_t = i;
                has_any = true;
            }
        }
    }
    if (!has_any) {
        best_g = -3.4028234e38f;
        best_t = vocab_slice;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_g, off);
        const i32   oi = __shfl_xor_sync(0xFFFFFFFFu, best_t, off);
        if (oi < vocab_slice && (best_t >= vocab_slice || ov > best_g || (ov == best_g && oi < best_t))) {
            best_g = ov;
            best_t = oi;
        }
    }
    if (lane == 0u) {
        s_red_v[wid] = best_g;
        s_red_i[wid] = best_t;
    }
    __syncthreads();
    if (tid == 0u) {
        float bg = -3.4028234e38f;
        i32   bt = vocab_slice;
        for (u32 w = 0u; w < 8u; ++w) {
            if (s_red_i[w] < vocab_slice && (bt >= vocab_slice || s_red_v[w] > bg || (s_red_v[w] == bg && s_red_i[w] < bt))) {
                bg = s_red_v[w];
                bt = s_red_i[w];
            }
        }
        *s_chosen = (bt < vocab_slice) ? bt : gidx;
    }
    __syncthreads();
    return *s_chosen;
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_sample_semantic_ras_gpu(
    const float* __restrict__ logits,
    i32* __restrict__ d_history_ring,
    i32* __restrict__ d_hist_len_io,
    i32 hist_len_scalar,
    u32 ring_cap,
    u32 batch,
    i32 vocab_slice,
    float temperature,
    i32 top_k,
    float top_p,
    float eps_cut,
    float rep_penalty,
    u32 rep_window,
    u32 ras_window,
    u32 ras_max_repeats,
    float ras_temp,
    i32 ras_top_k,
    float ras_top_p,
    i32 eos_index,
    i32 update_ring,
    u64* __restrict__ d_rng_state,
    i32* __restrict__ d_out_token,
    const DeviceSampleParamsDev* __restrict__ d_params,
    i32 params_per_batch,
    const i32* __restrict__ slot_ids_or_null
) {
    const u32 b = blockIdx.x;
    if (b >= batch || vocab_slice <= 0) return;
    const u32 tid = threadIdx.x;

    const i32 slot_i = (slot_ids_or_null != nullptr) ? slot_ids_or_null[b] : (i32)b;
    if (slot_i < 0) {
        if (tid == 0u) d_out_token[b] = 0;
        return;
    }
    const u32 slot = (u32)slot_i;

    // Optional device-scalar parameter override (enables sampling-parameter-invariant CUDA Graphs).
    if (d_params != nullptr) {
        const DeviceSampleParamsDev dp = (params_per_batch != 0) ? d_params[b] : d_params[0];
        temperature     = dp.temperature;
        top_p           = dp.top_p;
        eps_cut         = dp.eps_cut;
        rep_penalty     = dp.repetition_penalty;
        top_k           = dp.top_k;
        eos_index       = dp.eos_index;
        rep_window      = dp.rep_window;
        ras_window      = dp.ras_window;
        ras_max_repeats = dp.ras_max_repeats;
        ras_temp        = dp.ras_temperature;
        ras_top_k       = dp.ras_top_k;
        ras_top_p       = dp.ras_top_p;
        update_ring     = ((dp.flags & 1u) != 0u) ? 1 : 0;
    }

    __shared__ float s_work[4097];
    __shared__ float s_v[256];
    __shared__ i32   s_i[256];
    __shared__ float s_red_v[8];
    __shared__ i32   s_red_i[8];
    __shared__ u32   s_red_u[8];
    __shared__ i32   s_rp[64];
    __shared__ i32   s_ras[64];
    __shared__ u32   s_n_rp;
    __shared__ u32   s_n_ras;
    __shared__ u32   s_cnt;
    __shared__ i32   s_chosen;
    __shared__ u64   s_seed0;
    __shared__ u64   s_seed1;
    __shared__ i32   s_hlen;

    if (tid == 0u) {
        const i32 hlen = (d_hist_len_io != nullptr) ? d_hist_len_io[slot] : hist_len_scalar;
        s_hlen = (hlen > 0) ? hlen : 0;

        u32 nrp = 0u;
        u32 nras = 0u;
        if (d_history_ring != nullptr && ring_cap > 0u && s_hlen > 0) {
            const i32* hring = d_history_ring + (unsigned long long)slot * ring_cap;
            if (rep_penalty > 1.0001f && rep_window > 0u) {
                u32 w_rp = ((u32)s_hlen < rep_window) ? (u32)s_hlen : rep_window;
                if (w_rp > ring_cap) w_rp = ring_cap;
                if (w_rp > 64u) w_rp = 64u;
                for (u32 k = 0u; k < w_rp; ++k) {
                    const u32 pos = ((u32)s_hlen - 1u - k) % ring_cap;
                    const i32 tok = hring[pos];
                    if (tok < 0 || tok >= vocab_slice || tok == eos_index) continue;
                    bool dup = false;
                    for (u32 j = 0u; j < nrp; ++j) {
                        if (s_rp[j] == tok) { dup = true; break; }
                    }
                    if (!dup && nrp < 64u) s_rp[nrp++] = tok;
                }
            }
            if (ras_window > 0u && ras_max_repeats > 0u) {
                u32 w_ras = ((u32)s_hlen < ras_window) ? (u32)s_hlen : ras_window;
                if (w_ras > ring_cap) w_ras = ring_cap;
                if (w_ras > 64u) w_ras = 64u;
                for (u32 k = 0u; k < w_ras; ++k) {
                    const u32 pos = ((u32)s_hlen - 1u - k) % ring_cap;
                    s_ras[nras++] = hring[pos];
                }
            }
        }
        s_n_rp  = nrp;
        s_n_ras = nras;

        u64 rng = (d_rng_state != nullptr) ? d_rng_state[slot] : (0x123456789ABCDEF0ULL ^ (u64)slot);
        s_seed0 = rng;
        s_seed1 = rng + 0x9E3779B97F4A7C15ULL;
    }
    __syncthreads();

    const float* row = logits + (unsigned long long)b * (u32)vocab_slice;
    const u32 n_rp = s_n_rp;
    const u32 n_ras = s_n_ras;

    // Cache logits + apply deduplicated rep_penalty in O(1) in SMEM when vocab_slice <= 4097
    const float* row_eff = row;
    u32 n_rp_eff = n_rp;
    if (vocab_slice <= 4097) {
        for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
            s_work[i] = row[i];
        }
        __syncthreads();
        if (tid < n_rp) {
            const i32 idx = s_rp[tid];
            const float v = s_work[idx];
            s_work[idx] = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
        }
        __syncthreads();
        row_eff  = s_work;
        n_rp_eff = 0u;
    }

    i32 tok = ops_draw_cta256(
        row_eff, vocab_slice, s_rp, n_rp_eff, rep_penalty,
        temperature, top_k, top_p, eps_cut, s_seed0,
        s_v, s_i, s_red_v, s_red_i, s_red_u, &s_cnt, &s_chosen);

    bool triggered_ras = false;
    if (temperature > 1e-5f && top_k != 1 && vocab_slice > 1 &&
        tok != eos_index && n_ras > 0u && ras_max_repeats > 0u) {
        u32 hits = 0u;
        for (u32 k = 0u; k < n_ras; ++k) {
            if (s_ras[k] == tok) ++hits;
        }
        if (hits >= ras_max_repeats) {
            triggered_ras = true;
            const float fb_temp = fmaxf(temperature, ras_temp);
            const i32   fb_topk = ras_top_k;
            tok = ops_draw_cta256(
                row_eff, vocab_slice, s_rp, n_rp_eff, rep_penalty,
                fb_temp, fb_topk, ras_top_p, 0.0f, s_seed1,
                s_v, s_i, s_red_v, s_red_i, s_red_u, &s_cnt, &s_chosen);
        }
    }

    if (tid == 0u) {
        d_out_token[b] = tok;
        if (d_rng_state != nullptr) {
            u64 next_s = s_seed0;
            if (temperature > 1e-5f && top_k != 1 && vocab_slice > 1) {
                next_s += 0x9E3779B97F4A7C15ULL;
                if (triggered_ras) next_s += 0x9E3779B97F4A7C15ULL;
            }
            d_rng_state[slot] = next_s;
        }
        if (update_ring != 0 && d_history_ring != nullptr && ring_cap > 0u) {
            const u32 pos = (u32)s_hlen % ring_cap;
            d_history_ring[(unsigned long long)slot * ring_cap + pos] = tok;
            if (d_hist_len_io != nullptr) d_hist_len_io[slot] = s_hlen + 1;
        }
    }
}

// Fast register-cached sampler for no-history-ring & vocab_slice <= 2048 (e.g. MTP acoustic codebooks).
// Eliminates 16.4 KB `s_work[4097]` copy, uses 4-pass 8-bit MSB->LSB radix select over registers `vr[8]`
// (`16` CTA barriers vs `66+`, 0 global re-reads), and parallelizes Top-K `expf`. Bit-exact to `ops_draw_cta256`.
extern "C" __global__ __launch_bounds__(256, 4)
void orbiq_sample_topk_noras_gpu(
    const float* __restrict__ logits,
    u32 batch,
    i32 vocab_slice,
    float temperature,
    i32 top_k,
    float top_p,
    float eps_cut,
    u64* __restrict__ d_rng_state,
    i32* __restrict__ d_out_token,
    const DeviceSampleParamsDev* __restrict__ d_params,
    i32 params_per_batch,
    const i32* __restrict__ slot_ids_or_null
) {
    const u32 b = blockIdx.x;
    if (b >= batch || vocab_slice <= 0 || vocab_slice > 2048) return;
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;

    const i32 slot_i = (slot_ids_or_null != nullptr) ? slot_ids_or_null[b] : (i32)b;
    if (slot_i < 0) {
        if (tid == 0u) d_out_token[b] = 0;
        return;
    }
    const u32 slot = (u32)slot_i;

    if (d_params != nullptr) {
        const DeviceSampleParamsDev dp = (params_per_batch != 0) ? d_params[b] : d_params[0];
        temperature = dp.temperature;
        top_p       = dp.top_p;
        eps_cut     = dp.eps_cut;
        top_k       = dp.top_k;
    }

    __shared__ u32   s_hist[256];
    __shared__ float s_v[256];
    __shared__ i32   s_i[256];
    __shared__ float s_red_v[8];
    __shared__ i32   s_red_i[8];
    __shared__ u32   s_red_u[8];
    __shared__ u32   s_cnt;
    __shared__ i32   s_chosen;
    __shared__ u64   s_seed0;
    __shared__ u32   s_prefix;
    __shared__ u32   s_rem_k;

    if (tid == 0u) {
        s_seed0 = (d_rng_state != nullptr) ? d_rng_state[slot] : (0x123456789ABCDEF0ULL ^ (u64)slot);
    }

    const float* row = logits + (unsigned long long)b * (u32)vocab_slice;
    const u32 n_chunks = ((u32)vocab_slice + 255u) >> 8u;
    float vr[8];
    u32   fin_mask = 0u;
    float lmax = -3.4028234e38f;
    i32   lidx = vocab_slice;
    float lmin =  3.4028234e38f;
    u32   lfin = 0u;
    #pragma unroll
    for (u32 k = 0u; k < 8u; ++k) {
        const i32 idx = (i32)tid + (i32)(k * 256u);
        if (idx < vocab_slice) {
            const float v = row[idx];
            if (isfinite(v)) {
                vr[k] = v;
                fin_mask |= (1u << k);
                if (lfin == 0u || v > lmax || (v == lmax && idx < lidx)) { lmax = v; lidx = idx; }
                if (lfin == 0u || v < lmin) lmin = v;
                ++lfin;
            }
        }
    }

    const u32 total_fin = ops_cta_reduce_sum_u32(lfin, lane, wid, s_red_u);
    i32 tok = 0;

    if (total_fin > 0u) {
        if (lfin == 0u) {
            lmax = -3.4028234e38f;
            lidx = vocab_slice;
            lmin =  3.4028234e38f;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
            const i32   oi = __shfl_xor_sync(0xFFFFFFFFu, lidx, off);
            if (oi < vocab_slice && (lidx >= vocab_slice || ov > lmax || (ov == lmax && oi < lidx))) {
                lmax = ov;
                lidx = oi;
            }
            lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
        }
        if (lane == 0u) {
            s_red_v[wid] = lmax;
            s_red_i[wid] = lidx;
        }
        __syncthreads();
        float gmax = -3.4028234e38f;
        i32   gidx = vocab_slice;
        for (u32 w = 0u; w < 8u; ++w) {
            if (s_red_i[w] < vocab_slice && (gidx >= vocab_slice || s_red_v[w] > gmax || (s_red_v[w] == gmax && s_red_i[w] < gidx))) {
                gmax = s_red_v[w];
                gidx = s_red_i[w];
            }
        }
        __syncthreads();
        if (lane == 0u) s_red_v[wid] = lmin;
        __syncthreads();
        float gmin = s_red_v[0];
        for (u32 w = 1u; w < 8u; ++w) gmin = fminf(gmin, s_red_v[w]);
        __syncthreads();

        if (gidx < vocab_slice) {
            if (temperature <= 1e-5f || top_k == 1 || vocab_slice <= 1 || total_fin <= 1u) {
                tok = gidx;
            } else {
                const float inv_t = 1.0f / temperature;
                i32 eff_k = (top_k > 0 && top_k < vocab_slice) ? top_k : vocab_slice;
                if ((u32)eff_k > total_fin) eff_k = (i32)total_fin;

                const u32 gmin_u = ops_float_to_ordered_u32(gmin);
                const u32 gmax_u = ops_float_to_ordered_u32(gmax);

                auto radix_select_k_from_regs = [&](u32 target_k) -> u32 {
                    u32 prefix = 0u;
                    u32 mask   = 0u;
                    u32 rem_k  = target_k;
                    #pragma unroll
                    for (u32 p = 0u; p < 4u; ++p) {
                        const u32 shift = 24u - 8u * p;
                        s_hist[tid] = 0u;
                        __syncthreads();
                        #pragma unroll
                        for (u32 k = 0u; k < 8u; ++k) {
                            if ((fin_mask & (1u << k)) != 0u) {
                                const u32 vu = ops_float_to_ordered_u32(vr[k]);
                                if ((vu & mask) == prefix) {
                                    atomicAdd(&s_hist[(vu >> shift) & 0xFFu], 1u);
                                }
                            }
                        }
                        __syncthreads();
                        const u32 c = s_hist[tid];
                        u32 psum = c;
                        #pragma unroll
                        for (u32 off = 1u; off <= 16u; off <<= 1u) {
                            const u32 o = __shfl_up_sync(0xFFFFFFFFu, psum, off);
                            if (lane >= off) psum += o;
                        }
                        const u32 w_tot = __shfl_sync(0xFFFFFFFFu, psum, 31u);
                        if (lane == 0u) s_red_u[wid] = w_tot;
                        __syncthreads();
                        u32 higher_warps = 0u;
                        #pragma unroll
                        for (u32 w = 0u; w < 8u; ++w) {
                            if (w > wid) higher_warps += s_red_u[w];
                        }
                        const u32 ge_b = higher_warps + (w_tot - psum + c);
                        if (c > 0u && ge_b >= rem_k && (ge_b - c) < rem_k) {
                            s_prefix = prefix | (tid << shift);
                            s_rem_k  = rem_k - (ge_b - c);
                        }
                        __syncthreads();
                        prefix = s_prefix;
                        rem_k  = s_rem_k;
                        mask  |= (0xFFu << shift);
                    }
                    return prefix;
                };

                if (eff_k <= 256) {
                    if (vocab_slice <= 256) {
                        const bool ok0 = ((fin_mask & 1u) != 0u);
                        s_v[tid] = ok0 ? vr[0] : -3.4028234e38f;
                        s_i[tid] = ok0 ? (i32)tid : vocab_slice;
                        __syncthreads();
                    } else {
                        const u32 lo_u = radix_select_k_from_regs((u32)eff_k);
                        const float lo = ops_ordered_u32_to_float(lo_u);
                        s_v[tid] = -3.4028234e38f;
                        s_i[tid] = vocab_slice;
                        if (tid == 0u) s_cnt = 0u;
                        __syncthreads();

                        #pragma unroll
                        for (u32 k = 0u; k < 8u; ++k) {
                            if ((fin_mask & (1u << k)) != 0u && vr[k] > lo) {
                                const u32 pos = atomicAdd(&s_cnt, 1u);
                                if (pos < 256u) {
                                    s_v[pos] = vr[k];
                                    s_i[pos] = (i32)tid + (i32)(k * 256u);
                                }
                            }
                        }
                        __syncthreads();

                        #pragma unroll
                        for (u32 k = 0u; k < 8u; ++k) {
                            if (k >= n_chunks) break;
                            const u32 cur_n = s_cnt;
                            if (cur_n >= (u32)eff_k) break;
                            const i32  idx   = (i32)tid + (i32)(k * 256u);
                            const bool match = ((fin_mask & (1u << k)) != 0u) && (vr[k] == lo);
                            const u32  wmask = __ballot_sync(0xFFFFFFFFu, match);
                            const u32  wcnt  = (u32)__popc(wmask);
                            const u32  wrank = (u32)__popc(wmask & ((1u << lane) - 1u));
                            if (lane == 0u) s_red_u[wid] = wcnt;
                            __syncthreads();
                            u32 warp_off = 0u;
                            for (u32 w = 0u; w < wid; ++w) warp_off += s_red_u[w];
                            if (match) {
                                const u32 dst = cur_n + warp_off + wrank;
                                if (dst < (u32)eff_k) {
                                    s_v[dst] = lo;
                                    s_i[dst] = idx;
                                }
                            }
                            __syncthreads();
                            if (tid == 0u) {
                                const u32 add_tot = (s_red_u[0] + s_red_u[1]) + (s_red_u[2] + s_red_u[3])
                                                  + (s_red_u[4] + s_red_u[5]) + (s_red_u[6] + s_red_u[7]);
                                const u32 nxt = cur_n + add_tot;
                                s_cnt = (nxt < (u32)eff_k) ? nxt : (u32)eff_k;
                            }
                            __syncthreads();
                        }
                    }

                    if (eff_k <= 64 && (vocab_slice <= 64 || vocab_slice > 256)) {
                        ops_bitonic_sort_64(s_v, s_i);
                    } else {
                        ops_bitonic_sort_256(s_v, s_i);
                    }

                    if ((i32)tid < eff_k && s_i[tid] < vocab_slice && isfinite(s_v[tid])) {
                        s_v[tid] = expf((s_v[tid] - gmax) * inv_t);
                    }
                    __syncthreads();

                    if (tid == 0u) {
                        float topk_sum = 0.0f;
                        i32   n_valid  = 0;
                        for (i32 j = 0; j < eff_k; ++j) {
                            if (s_i[j] >= vocab_slice || !isfinite(s_v[j])) break;
                            topk_sum += s_v[j];
                            ++n_valid;
                        }
                        if (n_valid <= 1 || !(topk_sum > 0.0f)) {
                            s_chosen = (n_valid >= 1) ? s_i[0] : gidx;
                        } else {
                            const float inv_topk = 1.0f / topk_sum;
                            float cum_before = 0.0f;
                            float kept_sum   = 0.0f;
                            i32   kept       = 0;
                            for (i32 j = 0; j < n_valid; ++j) {
                                const float p = s_v[j] * inv_topk;
                                const bool pass_tp = (top_p >= 1.0f || top_p <= 0.0f) || (cum_before < top_p);
                                const bool pass_ep = (eps_cut <= 0.0f) || (p >= eps_cut);
                                if (j == 0 || (pass_tp && pass_ep)) {
                                    s_v[j] = p;
                                    kept_sum += p;
                                    ++kept;
                                } else {
                                    break;
                                }
                                cum_before += p;
                            }
                            if (kept <= 1 || !(kept_sum > 0.0f)) {
                                s_chosen = s_i[0];
                            } else {
                                const u64   h   = splitmix64_dev(s_seed0);
                                const float u   = (float)(((double)(h >> 11u) + 0.5) * (1.0 / 9007199254740992.0)) * kept_sum;
                                float acc       = 0.0f;
                                i32   pick      = s_i[kept - 1];
                                for (i32 j = 0; j < kept; ++j) {
                                    acc += s_v[j];
                                    if (u <= acc) { pick = s_i[j]; break; }
                                }
                                s_chosen = pick;
                            }
                        }
                    }
                    __syncthreads();
                    tok = s_chosen;
                } else {
                    u32   k_lo_u        = gmin_u;
                    float k_lo          = gmin;
                    i32   k_tie_max_idx = vocab_slice - 1;
                    if (eff_k < (i32)total_fin) {
                        k_lo_u = radix_select_k_from_regs((u32)eff_k);
                        k_lo   = ops_ordered_u32_to_float(k_lo_u);
                        u32 l_gt = 0u, l_eq = 0u;
                        #pragma unroll
                        for (u32 k = 0u; k < 8u; ++k) {
                            if ((fin_mask & (1u << k)) != 0u) {
                                if (vr[k] > k_lo) ++l_gt;
                                else if (vr[k] == k_lo) ++l_eq;
                            }
                        }
                        const u32 n_gt = ops_cta_reduce_sum_u32(l_gt, lane, wid, s_red_u);
                        const u32 n_eq = ops_cta_reduce_sum_u32(l_eq, lane, wid, s_red_u);
                        if ((i32)(n_gt + n_eq) > eff_k) {
                            const i32 need_ties = eff_k - (i32)n_gt;
                            i32 ilo = 0, ihi = vocab_slice - 1;
                            for (int it = 0; it < 24; ++it) {
                                if (ilo >= ihi) break;
                                const i32 imid = ilo + ((ihi - ilo) >> 1);
                                u32 c = 0u;
                                #pragma unroll
                                for (u32 k = 0u; k < 8u; ++k) {
                                    const i32 idx = (i32)tid + (i32)(k * 256u);
                                    if ((fin_mask & (1u << k)) != 0u && idx <= imid && vr[k] == k_lo) ++c;
                                }
                                if ((i32)ops_cta_reduce_sum_u32(c, lane, wid, s_red_u) >= need_ties) ihi = imid;
                                else ilo = imid + 1;
                            }
                            k_tie_max_idx = ilo;
                        }
                    }

                    float l_topk_sum = 0.0f;
                    #pragma unroll
                    for (u32 k = 0u; k < 8u; ++k) {
                        const i32 idx = (i32)tid + (i32)(k * 256u);
                        if ((fin_mask & (1u << k)) != 0u && (vr[k] > k_lo || (vr[k] == k_lo && idx <= k_tie_max_idx))) {
                            l_topk_sum += expf((vr[k] - gmax) * inv_t);
                        }
                    }
                    const float topk_sum = ops_cta_reduce_sum_f32(l_topk_sum, lane, wid, s_red_v);
                    if (!(topk_sum > 0.0f)) {
                        tok = gidx;
                    } else {
                        const float inv_topk = 1.0f / topk_sum;
                        float p_cut         = k_lo;
                        i32   p_tie_max_idx = k_tie_max_idx;
                        if (top_p > 0.0f && top_p < 1.0f) {
                            u32   plo_u = k_lo_u;
                            u32   phi_u = gmax_u;
                            float lm_hi = 0.0f;
                            #pragma unroll
                            for (u32 k = 0u; k < 8u; ++k) {
                                const i32 idx = (i32)tid + (i32)(k * 256u);
                                if ((fin_mask & (1u << k)) != 0u &&
                                    (vr[k] > k_lo || (vr[k] == k_lo && idx <= k_tie_max_idx)) && vr[k] >= gmax) {
                                    lm_hi += expf((vr[k] - gmax) * inv_t) * inv_topk;
                                }
                            }
                            if (ops_cta_reduce_sum_f32(lm_hi, lane, wid, s_red_v) >= top_p) {
                                plo_u = gmax_u;
                                phi_u = gmax_u;
                            } else {
                                for (int it = 0; it < 32; ++it) {
                                    if (phi_u - plo_u <= 1u) break;
                                    const u32   mid_u = plo_u + ((phi_u - plo_u) >> 1u);
                                    const float mid   = ops_ordered_u32_to_float(mid_u);
                                    float lm = 0.0f;
                                    #pragma unroll
                                    for (u32 k = 0u; k < 8u; ++k) {
                                        const i32 idx = (i32)tid + (i32)(k * 256u);
                                        if ((fin_mask & (1u << k)) != 0u &&
                                            (vr[k] > k_lo || (vr[k] == k_lo && idx <= k_tie_max_idx)) && vr[k] >= mid) {
                                            lm += expf((vr[k] - gmax) * inv_t) * inv_topk;
                                        }
                                    }
                                    if (ops_cta_reduce_sum_f32(lm, lane, wid, s_red_v) >= top_p) plo_u = mid_u;
                                    else                                                         phi_u = mid_u;
                                }
                            }
                            p_cut = ops_ordered_u32_to_float(plo_u);
                            if (p_cut > gmax) p_cut = gmax;

                            float l_mass_gt = 0.0f;
                            u32   l_eq_p    = 0u;
                            #pragma unroll
                            for (u32 k = 0u; k < 8u; ++k) {
                                const i32 idx = (i32)tid + (i32)(k * 256u);
                                if ((fin_mask & (1u << k)) != 0u &&
                                    (vr[k] > k_lo || (vr[k] == k_lo && idx <= k_tie_max_idx))) {
                                    if (vr[k] > p_cut)       l_mass_gt += expf((vr[k] - gmax) * inv_t) * inv_topk;
                                    else if (vr[k] == p_cut) ++l_eq_p;
                                }
                            }
                            const float mass_gt = ops_cta_reduce_sum_f32(l_mass_gt, lane, wid, s_red_v);
                            const u32   n_eq_p  = ops_cta_reduce_sum_u32(l_eq_p, lane, wid, s_red_u);
                            if (n_eq_p > 1u) {
                                const float p_each = expf((p_cut - gmax) * inv_t) * inv_topk;
                                const float rem    = top_p - mass_gt;
                                i32 need_p = (p_each > 0.0f && rem > 0.0f) ? (i32)ceilf(rem / p_each) : 1;
                                if (need_p < 1) need_p = 1;
                                if ((u32)need_p < n_eq_p) {
                                    i32 ilo = 0, ihi = vocab_slice - 1;
                                    for (int it = 0; it < 24; ++it) {
                                        if (ilo >= ihi) break;
                                        const i32 imid = ilo + ((ihi - ilo) >> 1);
                                        u32 c = 0u;
                                        #pragma unroll
                                        for (u32 k = 0u; k < 8u; ++k) {
                                            const i32 idx = (i32)tid + (i32)(k * 256u);
                                            if ((fin_mask & (1u << k)) != 0u && idx <= imid &&
                                                (vr[k] > k_lo || (vr[k] == k_lo && idx <= k_tie_max_idx)) &&
                                                vr[k] == p_cut) {
                                                ++c;
                                            }
                                        }
                                        if ((i32)ops_cta_reduce_sum_u32(c, lane, wid, s_red_u) >= need_p) ihi = imid;
                                        else ilo = imid + 1;
                                    }
                                    p_tie_max_idx = ilo;
                                } else {
                                    p_tie_max_idx = (p_cut == k_lo) ? k_tie_max_idx : (vocab_slice - 1);
                                }
                            } else {
                                p_tie_max_idx = (p_cut == k_lo) ? k_tie_max_idx : (vocab_slice - 1);
                            }
                        }

                        float best_g  = -3.4028234e38f;
                        i32   best_t  = vocab_slice;
                        bool  has_any = false;
                        #pragma unroll
                        for (u32 k = 0u; k < 8u; ++k) {
                            const i32 idx = (i32)tid + (i32)(k * 256u);
                            if ((fin_mask & (1u << k)) == 0u) continue;
                            const float v = vr[k];
                            bool eligible = (idx == gidx);
                            if (!eligible) {
                                const bool in_k = (v > k_lo) || (v == k_lo && idx <= k_tie_max_idx);
                                const bool in_p = (v > p_cut) || (v == p_cut && idx <= p_tie_max_idx);
                                if (in_k && in_p) {
                                    const float pr = expf((v - gmax) * inv_t) * inv_topk;
                                    eligible = (eps_cut <= 0.0f) || (pr >= eps_cut);
                                }
                            }
                            if (eligible) {
                                const u64   h  = splitmix64_dev(s_seed0 ^ (u64)(u32)idx);
                                const float uf = fminf(fmaxf((float)(((double)((h >> 11u) | 1ULL)) * (1.0 / 9007199254740992.0)), 1e-7f), 0.99999994f);
                                const float sc = (v - gmax) * inv_t - logf(-logf(uf));
                                if (!has_any || sc > best_g || (sc == best_g && idx < best_t)) {
                                    best_g  = sc;
                                    best_t  = idx;
                                    has_any = true;
                                }
                            }
                        }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_g, off);
                            const i32   oi = __shfl_xor_sync(0xFFFFFFFFu, best_t, off);
                            if (oi < vocab_slice && (best_t >= vocab_slice || ov > best_g || (ov == best_g && oi < best_t))) {
                                best_g = ov;
                                best_t = oi;
                            }
                        }
                        if (lane == 0u) {
                            s_red_v[wid] = best_g;
                            s_red_i[wid] = best_t;
                        }
                        __syncthreads();
                        if (tid == 0u) {
                            float bg = -3.4028234e38f;
                            i32   bt = vocab_slice;
                            for (u32 w = 0u; w < 8u; ++w) {
                                if (s_red_i[w] < vocab_slice && (bt >= vocab_slice || s_red_v[w] > bg || (s_red_v[w] == bg && s_red_i[w] < bt))) {
                                    bg = s_red_v[w];
                                    bt = s_red_i[w];
                                }
                            }
                            s_chosen = (bt < vocab_slice) ? bt : gidx;
                        }
                        __syncthreads();
                        tok = s_chosen;
                    }
                }
            }
        }
    }

    if (tid == 0u) {
        d_out_token[b] = tok;
        if (d_rng_state != nullptr) {
            u64 next_s = s_seed0;
            if (temperature > 1e-5f && top_k != 1 && vocab_slice > 1) {
                next_s += 0x9E3779B97F4A7C15ULL;
            }
            d_rng_state[slot] = next_s;
        }
    }
}

// =============================================================================
// 10. Zero-Sync Single-Graph Decode Input / Codebook Prep & Table Patch Kernels
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_mtp_prep_from_prev_f32(
    const i32* __restrict__ d_prev_sem_token,
    const i32* __restrict__ d_prev_codes,
    const u16* __restrict__ cb_emb_uva_f16,
    u32 cb_start,
    u32 first_unseen,
    u32 end_unseen,
    u32 cb_stride,
    u32 cb_row_count,
    float* __restrict__ out_unseen_f32,
    u32 dim
) {
    const bool vec8 = ((dim & 7u) == 0u) && (((u64)out_unseen_f32 & 15ULL) == 0ULL) &&
                      (((u64)cb_emb_uva_f16 & 15ULL) == 0ULL);
    if (vec8) {
        const u32 c  = blockIdx.x * blockDim.x + threadIdx.x;
        const u32 n8 = dim >> 3u;
        if (c >= n8) return;
        float4* out4 = (float4*)out_unseen_f32;
        const i32 prev_sem = (d_prev_sem_token != nullptr) ? d_prev_sem_token[0] : 0;
        if (prev_sem <= 0 || cb_emb_uva_f16 == nullptr || d_prev_codes == nullptr) {
            const float4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
            out4[c * 2u + 0u] = z4;
            out4[c * 2u + 1u] = z4;
            return;
        }
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (u32 cb = first_unseen; cb < end_unseen; ++cb) {
            if (cb < cb_start) continue;
            const i32 code = d_prev_codes[cb];
            if (code < 0 || (u32)code >= cb_stride) continue;
            const u32 ridx = (cb - cb_start) * cb_stride + (u32)code;
            if (ridx < cb_row_count) {
                const uint4* er16 = (const uint4*)(cb_emb_uva_f16 + (unsigned long long)ridx * dim);
                const uint4 v = er16[c];
                s0 += fp16_to_f32((u16)(v.x & 0xFFFFu));
                s1 += fp16_to_f32((u16)(v.x >> 16u));
                s2 += fp16_to_f32((u16)(v.y & 0xFFFFu));
                s3 += fp16_to_f32((u16)(v.y >> 16u));
                s4 += fp16_to_f32((u16)(v.z & 0xFFFFu));
                s5 += fp16_to_f32((u16)(v.z >> 16u));
                s6 += fp16_to_f32((u16)(v.w & 0xFFFFu));
                s7 += fp16_to_f32((u16)(v.w >> 16u));
            }
        }
        const float4 f0 = {s0, s1, s2, s3};
        const float4 f1 = {s4, s5, s6, s7};
        out4[c * 2u + 0u] = f0;
        out4[c * 2u + 1u] = f1;
        return;
    }

    const u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const i32 prev_sem = (d_prev_sem_token != nullptr) ? d_prev_sem_token[0] : 0;
    if (prev_sem <= 0 || cb_emb_uva_f16 == nullptr || d_prev_codes == nullptr) {
        out_unseen_f32[d] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (u32 cb = first_unseen; cb < end_unseen; ++cb) {
        if (cb < cb_start) continue;
        const i32 code = d_prev_codes[cb];
        if (code < 0 || (u32)code >= cb_stride) continue;
        const u32 ridx = (cb - cb_start) * cb_stride + (u32)code;
        if (ridx < cb_row_count) {
            sum += fp16_to_f32(cb_emb_uva_f16[(unsigned long long)ridx * dim + d]);
        }
    }
    out_unseen_f32[d] = sum;
}

extern "C" __global__ __launch_bounds__(32, 1)
void orbiq_sem_tok_to_c0(
    const i32* __restrict__ d_sem_token,
    i32* __restrict__ d_out_code0,
    i32 max_code
) {
    if (threadIdx.x == 0u && blockIdx.x == 0u && d_sem_token != nullptr && d_out_code0 != nullptr) {
        i32 c0 = d_sem_token[0] - 1;
        if (c0 < 0) c0 = 0;
        if (c0 > max_code) c0 = max_code;
        d_out_code0[0] = c0;
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_build_bb_input_and_advance_f32(
    const i32* __restrict__ d_sem_token,
    const i32* __restrict__ d_mtp_codes,
    const u16* __restrict__ sem_emb_f16,
    u32 sem_emb_rows,
    u32 eos_row,
    const u16* __restrict__ cb_emb_uva_f16,
    u32 cb_start,
    u32 vq_bb,
    u32 cb_stride,
    u32 cb_row_count,
    float inv_bb_scale,
    float* __restrict__ out_bb_h_f32,
    i32* __restrict__ d_seq_len_io,
    u32 dim
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u && d_seq_len_io != nullptr) {
        d_seq_len_io[0] += 1;
    }
    const i32 sem_idx = (d_sem_token != nullptr) ? d_sem_token[0] : 0;
    const bool is_sem = (sem_idx > 0);
    u32 sem_row = eos_row;
    if (is_sem) {
        i32 c0 = sem_idx - 1;
        if (c0 < 0) c0 = 0;
        if ((u32)c0 >= cb_stride) c0 = (i32)cb_stride - 1;
        sem_row = (u32)c0;
    }

    const bool vec8 = ((dim & 7u) == 0u) && (((u64)out_bb_h_f32 & 15ULL) == 0ULL) &&
                      (((u64)sem_emb_f16 & 15ULL) == 0ULL) && (((u64)cb_emb_uva_f16 & 15ULL) == 0ULL);
    if (vec8) {
        const u32 c  = blockIdx.x * blockDim.x + threadIdx.x;
        const u32 n8 = dim >> 3u;
        if (c >= n8) return;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        if (sem_emb_f16 != nullptr && sem_row < sem_emb_rows) {
            const uint4* sr16 = (const uint4*)(sem_emb_f16 + (unsigned long long)sem_row * dim);
            const uint4 sv = sr16[c];
            v0 = fp16_to_f32((u16)(sv.x & 0xFFFFu));
            v1 = fp16_to_f32((u16)(sv.x >> 16u));
            v2 = fp16_to_f32((u16)(sv.y & 0xFFFFu));
            v3 = fp16_to_f32((u16)(sv.y >> 16u));
            v4 = fp16_to_f32((u16)(sv.z & 0xFFFFu));
            v5 = fp16_to_f32((u16)(sv.z >> 16u));
            v6 = fp16_to_f32((u16)(sv.w & 0xFFFFu));
            v7 = fp16_to_f32((u16)(sv.w >> 16u));
        }
        if (is_sem && vq_bb > 0u && cb_emb_uva_f16 != nullptr && d_mtp_codes != nullptr) {
            for (u32 k = 1u; k <= vq_bb; ++k) {
                if (k < cb_start) continue;
                const i32 code = d_mtp_codes[k];
                if (code < 0 || (u32)code >= cb_stride) continue;
                const u32 ridx = (k - cb_start) * cb_stride + (u32)code;
                if (ridx < cb_row_count) {
                    const uint4* cr16 = (const uint4*)(cb_emb_uva_f16 + (unsigned long long)ridx * dim);
                    const uint4 cv = cr16[c];
                    v0 += fp16_to_f32((u16)(cv.x & 0xFFFFu));
                    v1 += fp16_to_f32((u16)(cv.x >> 16u));
                    v2 += fp16_to_f32((u16)(cv.y & 0xFFFFu));
                    v3 += fp16_to_f32((u16)(cv.y >> 16u));
                    v4 += fp16_to_f32((u16)(cv.z & 0xFFFFu));
                    v5 += fp16_to_f32((u16)(cv.z >> 16u));
                    v6 += fp16_to_f32((u16)(cv.w & 0xFFFFu));
                    v7 += fp16_to_f32((u16)(cv.w >> 16u));
                }
            }
            v0 *= inv_bb_scale; v1 *= inv_bb_scale;
            v2 *= inv_bb_scale; v3 *= inv_bb_scale;
            v4 *= inv_bb_scale; v5 *= inv_bb_scale;
            v6 *= inv_bb_scale; v7 *= inv_bb_scale;
        }
        float4* out4 = (float4*)out_bb_h_f32;
        const float4 f0 = {v0, v1, v2, v3};
        const float4 f1 = {v4, v5, v6, v7};
        out4[c * 2u + 0u] = f0;
        out4[c * 2u + 1u] = f1;
        return;
    }

    const u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;

    float val = (sem_emb_f16 != nullptr && sem_row < sem_emb_rows)
        ? fp16_to_f32(sem_emb_f16[(unsigned long long)sem_row * dim + d])
        : 0.0f;
    if (is_sem && vq_bb > 0u && cb_emb_uva_f16 != nullptr && d_mtp_codes != nullptr) {
        for (u32 k = 1u; k <= vq_bb; ++k) {
            if (k < cb_start) continue;
            const i32 code = d_mtp_codes[k];
            if (code < 0 || (u32)code >= cb_stride) continue;
            const u32 ridx = (k - cb_start) * cb_stride + (u32)code;
            if (ridx < cb_row_count) {
                val += fp16_to_f32(cb_emb_uva_f16[(unsigned long long)ridx * dim + d]);
            }
        }
        val *= inv_bb_scale;
    }
    out_bb_h_f32[d] = val;
}

// Batched asynchronous device expert-slot patcher (16 u32s/entry: flat_idx, pad, 14x u32 DeviceExpertSlot)
extern "C" __global__ __launch_bounds__(64, 1)
void orbiq_patch_expert_table_slots(
    u32* __restrict__ d_table_u32,
    const u32* __restrict__ d_patches_u32,
    u32 count
) {
    const u32 idx = blockIdx.x;
    const u32 tid = threadIdx.x;
    if (idx >= count || tid >= 14u) return;
    const u32* entry = d_patches_u32 + (unsigned long long)idx * 16u;
    const u32  fi    = entry[0];
    d_table_u32[(unsigned long long)fi * 14u + tid] = entry[2u + tid];
}

extern "C" __global__ __launch_bounds__(32, 1)
void orbiq_pack_sg_header(
    const i32* __restrict__ d_sem_token,
    const i32* __restrict__ d_mtp_codes,
    i32* __restrict__ d_sg_hdr_out,
    u32 n_res
) {
    const u32 tid = threadIdx.x;
    if (d_sg_hdr_out == nullptr) return;
    if (tid == 0u) {
        d_sg_hdr_out[0] = (d_sem_token != nullptr) ? d_sem_token[0] : 0;
    }
    if (tid > 0u && tid <= n_res && tid < 16u && d_mtp_codes != nullptr) {
        d_sg_hdr_out[tid] = d_mtp_codes[tid];
    }
}

// =============================================================================
// 11. Fused Routed MoE Slot Reduce + Shared Expert Residual Add
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 8)
void orbiq_moe_reduce_shared_res_f32(
    float*       __restrict__ d_h,
    const float* __restrict__ y_slots,
    const float* __restrict__ d_shared_tmp_or_null,
    const float* __restrict__ d_shared_g_or_null,
    u32 top_k,
    u32 out_dim
) {
    const u32 col4 = blockIdx.x * 128u + threadIdx.x;
    const u32 n4   = out_dim >> 2u;
    if (col4 >= n4) return;
    const float4* ys4 = reinterpret_cast<const float4*>(y_slots);
    float4*       dh4 = reinterpret_cast<float4*>(d_h);
    float4 acc = dh4[col4];
    for (u32 k = 0u; k < top_k; ++k) {
        const float4 sv = ys4[(size_t)k * n4 + col4];
        acc.x += sv.x; acc.y += sv.y; acc.z += sv.z; acc.w += sv.w;
    }
    if (d_shared_tmp_or_null != nullptr) {
        const float g = (d_shared_g_or_null != nullptr) ? __ldg(d_shared_g_or_null) : 1.0f;
        const float4 shv = reinterpret_cast<const float4*>(d_shared_tmp_or_null)[col4];
        acc.x = fmaf(g, shv.x, acc.x);
        acc.y = fmaf(g, shv.y, acc.y);
        acc.z = fmaf(g, shv.z, acc.z);
        acc.w = fmaf(g, shv.w, acc.w);
    }
    dh4[col4] = acc;
}
