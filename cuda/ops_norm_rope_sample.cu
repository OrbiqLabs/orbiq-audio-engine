// Orbiq Engine — Layer 2 Backbone Operator Kernels (Norm, Partial RoPE, Router, GPU RAS Sampler)
// 100% header-free CUDA (only `common.cuh` + inline PTX), fast_math = false, loc = 0 B.

#include "common.cuh"

static __device__ __forceinline__ float ops_fp16_to_f32(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

static __device__ __forceinline__ float ops_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float ops_warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

static __device__ __forceinline__ u64 ops_splitmix64(u64 x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static __device__ __forceinline__ float ops_read_weight(const void* w_ptr, u32 idx, i32 w_is_f32) {
    if (w_ptr == nullptr) return 1.0f;
    return (w_is_f32 != 0)
        ? reinterpret_cast<const float*>(w_ptr)[idx]
        : ops_fp16_to_f32(reinterpret_cast<const u16*>(w_ptr)[idx]);
}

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

    float sq = 0.0f;
    for (u32 i = tid; i < dim; i += 128u) {
        const float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    sq = ops_warp_reduce_sum(sq);

    __shared__ float s_w[4];
    if (lane == 0u) s_w[wid] = sq;
    __syncthreads();
    const float tot_sq  = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
    const float inv_rms = rsqrtf(tot_sq / (float)dim + eps);

    for (u32 i = tid; i < dim; i += 128u) {
        float w = 1.0f;
        if (w_ptr != nullptr) {
            w = ops_read_weight(w_ptr, i, w_is_f32);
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

    float sq = 0.0f;
    for (u32 i = tid; i < dim; i += 128u) {
        const float v = (sr != nullptr) ? fmaf(alpha, sr[i], dr[i]) : dr[i];
        dr[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = ops_warp_reduce_sum(sq);

    __shared__ float s_w[4];
    if (lane == 0u) s_w[wid] = sq;
    __syncthreads();
    const float inv_rms = rsqrtf(((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) / (float)dim + eps);

    for (u32 i = tid; i < dim; i += 128u) {
        float w = 1.0f;
        if (norm_w != nullptr) {
            w = ops_read_weight(norm_w, i, w_is_f32);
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
        dot = fmaf(ops_read_weight(gate_w, i, w_is_f32), xr[i], dot);
    }
    dot = ops_warp_reduce_sum(dot);

    __shared__ float s_w[4];
    if (lane == 0u) s_w[wid] = dot;
    __syncthreads();
    const float logit = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
    const float g = 1.0f / (1.0f + expf(-logit));

    for (u32 i = tid; i < dim; i += 128u) {
        dr[i] = fmaf(g, sr[i], dr[i]);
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
    i32 zero_centered
) {
    const u32 row = blockIdx.x;
    if (row >= rows || d == 0u) return;
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;

    const i32 code = (is_sem != 0) ? (code_ptr_or_null != nullptr ? code_ptr_or_null[row] : direct_code) : -1;
    const bool valid_code = (is_sem != 0 && emb_table_f16 != nullptr && code >= 0 && code < vocab_size);
    const u16* erow = valid_code ? (emb_table_f16 + (unsigned long long)(u32)code * d) : nullptr;
    const float* hrow = h_f32 + (unsigned long long)row * d;
    const float* urow = (unseen_f32_or_null != nullptr) ? (unseen_f32_or_null + (unsigned long long)row * d) : nullptr;
    float* out_row = out_2d_f32 + (unsigned long long)row * (2u * d);

    float sq_e = 0.0f;
    float sq_h = 0.0f;
    for (u32 i = tid; i < d; i += 128u) {
        float ev = (erow != nullptr) ? ops_fp16_to_f32(erow[i]) : 0.0f;
        if (urow != nullptr) ev += urow[i];
        const float hv = hrow[i];
        sq_e = fmaf(ev, ev, sq_e);
        sq_h = fmaf(hv, hv, sq_h);
    }
    sq_e = ops_warp_reduce_sum(sq_e);
    sq_h = ops_warp_reduce_sum(sq_h);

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
        float ev = (erow != nullptr) ? ops_fp16_to_f32(erow[i]) : 0.0f;
        if (urow != nullptr) ev += urow[i];
        float ew = ops_read_weight(enorm_w, i, w_is_f32);
        float hw = ops_read_weight(hnorm_w, i, w_is_f32);
        if (zero_centered != 0) {
            if (enorm_w != nullptr) ew += 1.0f;
            if (hnorm_w != nullptr) hw += 1.0f;
        }
        out_row[i]     = ev * inv_e * ew;
        out_row[d + i] = hrow[i] * inv_h * hw;
    }
}

static __device__ __forceinline__ void ops_sincos_f64_to_f32(double x, float& sn_out, float& cs_out) {
    double dn;
    asm("cvt.rni.f64.f64 %0, %1;" : "=d"(dn) : "d"(x * 0.6366197723675813430755350534900574));
    const u32 q = (u32)((unsigned long long)(long long)dn) & 3u;
    double r = fma(-dn, 1.57079632679489655799898173427209258, x);
    r        = fma(-dn, 6.12323399573676588613032966137500146e-17, r);
    const float rf = (float)r;
    const float r2 = rf * rf;
    float s = fmaf(r2, -2.5052108385441718e-8f, 2.7557319223985893e-6f);
    s = fmaf(r2, s, -1.9841269841269841e-4f);
    s = fmaf(r2, s,  8.3333333333333332e-3f);
    s = fmaf(r2, s, -1.6666666666666666e-1f);
    s = fmaf(rf * r2, s, rf);
    float c = fmaf(r2, -2.7557319223985893e-7f, 2.4801587301587302e-5f);
    c = fmaf(r2, c, -1.3888888888888889e-3f);
    c = fmaf(r2, c,  4.1666666666666664e-2f);
    c = fmaf(r2, c, -5.0000000000000000e-1f);
    c = fmaf(r2, c,  1.0f);
    float sn = (q & 1u) ? c : s;
    float cs = (q & 1u) ? -s : c;
    if (q & 2u) { sn = -sn; cs = -cs; }
    sn_out = sn;
    cs_out = cs;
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
    ops_sincos_f64_to_f32((double)pos * (double)inv_freq, sn, cs);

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
    i32 norm_topk_prob
) {
    const u32 tok = blockIdx.x;
    if (tok >= batch || num_experts == 0u || top_k == 0u) return;
    const u32 lane = threadIdx.x & 31u;
    const u32 eff_k = (top_k <= num_experts) ? top_k : num_experts;
    const float* row = logits + (unsigned long long)tok * num_experts;
    i32*   out_ids = d_topk_ids + (unsigned long long)tok * top_k;
    float* out_w   = d_topk_w   + (unsigned long long)tok * top_k;

    if (num_experts == 256u) {
        // Pure-register 8-element/lane fast path for Drama-3 (256 experts): zero SMEM!
        float p0 = row[lane +   0u], p1 = row[lane +  32u], p2 = row[lane +  64u], p3 = row[lane +  96u];
        float p4 = row[lane + 128u], p5 = row[lane + 160u], p6 = row[lane + 192u], p7 = row[lane + 224u];
        float lmax = fmaxf(fmaxf(fmaxf(p0, p1), fmaxf(p2, p3)), fmaxf(fmaxf(p4, p5), fmaxf(p6, p7)));
        lmax = ops_warp_reduce_max(lmax);

        p0 = expf(p0 - lmax); p1 = expf(p1 - lmax); p2 = expf(p2 - lmax); p3 = expf(p3 - lmax);
        p4 = expf(p4 - lmax); p5 = expf(p5 - lmax); p6 = expf(p6 - lmax); p7 = expf(p7 - lmax);
        const float lsum = ops_warp_reduce_sum(((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)));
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
                w_sum += bv;
            }
        }
        if (lane == 0u) {
            for (u32 k = eff_k; k < top_k; ++k) {
                out_ids[k] = 0;
                out_w[k]   = 0.0f;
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
        lmax = ops_warp_reduce_max(lmax);

        float lsum = 0.0f;
        for (u32 e = lane; e < num_experts; e += 32u) {
            const float pv = expf(s_p[e] - lmax);
            s_p[e] = pv;
            lsum += pv;
        }
        lsum = ops_warp_reduce_sum(lsum);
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
                s_p[bi]    = -2.0f;
                w_sum += bv;
            }
            __syncwarp();
        }
        if (lane == 0u) {
            for (u32 k = eff_k; k < top_k; ++k) {
                out_ids[k] = 0;
                out_w[k]   = 0.0f;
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
    lmax = ops_warp_reduce_max(lmax);
    float lsum = 0.0f;
    for (u32 e = lane; e < num_experts; e += 32u) lsum += expf(row[e] - lmax);
    lsum = ops_warp_reduce_sum(lsum);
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

    float lmax = -1e38f;
    i32   lidx = 0;
    float lmin = 1e38f;
    for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
        const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
        if (isfinite(v)) {
            if (v > lmax || (v == lmax && i < lidx)) { lmax = v; lidx = i; }
            if (v < lmin) lmin = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        const i32   oi = __shfl_xor_sync(0xFFFFFFFFu, lidx, off);
        if (ov > lmax || (ov == lmax && oi < lidx)) { lmax = ov; lidx = oi; }
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
    }
    if (lane == 0u) {
        s_red_v[wid] = lmax;
        s_red_i[wid] = lidx;
    }
    __syncthreads();

    float gmax = s_red_v[0];
    i32   gidx = s_red_i[0];
    for (u32 w = 1u; w < 8u; ++w) {
        if (s_red_v[w] > gmax || (s_red_v[w] == gmax && s_red_i[w] < gidx)) {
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

    if (temperature <= 1e-5f || top_k == 1 || vocab_slice <= 1 || !(gmax > -1e37f)) {
        return gidx;
    }

    const float inv_t = 1.0f / temperature;
    float lsum = 0.0f;
    for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
        const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
        if (isfinite(v)) lsum += expf((v - gmax) * inv_t);
    }
    lsum = ops_warp_reduce_sum(lsum);
    if (lane == 0u) s_red_v[wid] = lsum;
    __syncthreads();
    const float full_sum = ((s_red_v[0] + s_red_v[1]) + (s_red_v[2] + s_red_v[3]))
                         + ((s_red_v[4] + s_red_v[5]) + (s_red_v[6] + s_red_v[7]));
    __syncthreads();
    if (!(full_sum > 0.0f)) return gidx;

    const i32 eff_k = (top_k > 0 && top_k < vocab_slice) ? top_k : vocab_slice;

    // Exact sorted Top-K + Top-P path (eff_k <= 256): matches CPU FP32 sorted sampling bit-for-bit!
    if (eff_k <= 256) {
        s_v[tid] = -1e38f;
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
            // Exact binary search until lo and hi are adjacent IEEE-754 floats:
            // Invariants: count(v >= lo) >= eff_k; if hi > lo then count(v >= hi) < eff_k.
            float lo = gmin;
            float hi = gmax;
            for (int it = 0; it < 32; ++it) {
                const float mid = 0.5f * (lo + hi);
                if (mid == lo || mid == hi) break;
                u32 cnt = 0u;
                for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
                    const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
                    if (isfinite(v) && v >= mid) ++cnt;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, off);
                if (lane == 0u) s_red_u[wid] = cnt;
                __syncthreads();
                const u32 tot = (s_red_u[0] + s_red_u[1]) + (s_red_u[2] + s_red_u[3])
                              + (s_red_u[4] + s_red_u[5]) + (s_red_u[6] + s_red_u[7]);
                if ((i32)tot == eff_k) {
                    lo = mid;
                    hi = mid;
                    __syncthreads();
                    break;
                }
                if ((i32)tot > eff_k) lo = mid; else hi = mid;
                __syncthreads();
            }

            // Handle the boundary case where count(v >= gmax) >= eff_k so lo == hi == gmax.
            {
                u32 cnt_hi = 0u;
                for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
                    const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
                    if (isfinite(v) && v >= hi) ++cnt_hi;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) cnt_hi += __shfl_xor_sync(0xFFFFFFFFu, cnt_hi, off);
                if (lane == 0u) s_red_u[wid] = cnt_hi;
                __syncthreads();
                const u32 tot_hi = (s_red_u[0] + s_red_u[1]) + (s_red_u[2] + s_red_u[3])
                                 + (s_red_u[4] + s_red_u[5]) + (s_red_u[6] + s_red_u[7]);
                if ((i32)tot_hi >= eff_k) lo = hi;
                __syncthreads();
            }

            if (tid == 0u) *s_cnt = 0u;
            __syncthreads();

            // Pass 1: gather all elements strictly > lo (guaranteed < eff_k because no float lies in (lo, hi)).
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
                const u32 total_chunk = warp_off + wcnt; // only used by last warp below
                (void)total_chunk;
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
            float cum = 0.0f;
            float kept_sum = 0.0f;
            i32 kept = 0;
            const float inv_full = 1.0f / full_sum;
            for (i32 j = 0; j < eff_k; ++j) {
                if (s_i[j] >= vocab_slice || !(s_v[j] > -1e37f)) break;
                const float p = expf((s_v[j] - gmax) * inv_t) * inv_full;
                cum += p;
                const bool pass_tp = (top_p >= 1.0f || top_p <= 0.0f) || (cum <= top_p);
                const bool pass_ep = (eps_cut <= 0.0f) || (p >= eps_cut);
                if (j == 0 || (pass_tp && pass_ep)) {
                    s_v[j] = p;
                    kept_sum += p;
                    ++kept;
                } else if (!pass_tp) {
                    break;
                }
            }
            if (kept <= 1 || !(kept_sum > 0.0f)) {
                *s_chosen = (kept >= 1) ? s_i[0] : gidx;
            } else {
                const u64 h = ops_splitmix64(draw_seed);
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
        __syncthreads();
        return *s_chosen;
    }

    // Large-K / full-vocab fallback (eff_k > 256): binary-search cutoff + exact Gumbel-max draw.
    float logit_cut = gmin - 1.0f;
    if (top_k > 0 && top_k < vocab_slice) {
        float lo = gmin, hi = gmax;
        for (int it = 0; it < 28; ++it) {
            const float mid = 0.5f * (lo + hi);
            if (mid == lo || mid == hi) break;
            u32 cnt = 0u;
            for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
                const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
                if (isfinite(v) && v >= mid) ++cnt;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, off);
            if (lane == 0u) s_red_u[wid] = cnt;
            __syncthreads();
            const u32 tot = (s_red_u[0] + s_red_u[1]) + (s_red_u[2] + s_red_u[3])
                          + (s_red_u[4] + s_red_u[5]) + (s_red_u[6] + s_red_u[7]);
            if ((i32)tot > top_k) lo = mid; else hi = mid;
            __syncthreads();
        }
        logit_cut = lo;
    }

    if (top_p > 0.0f && top_p < 1.0f) {
        const float inv_full = 1.0f / full_sum;
        float p_lo = 0.0f, p_hi = 1.0f;
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (p_lo + p_hi);
            float p_mass = 0.0f;
            for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
                const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
                if (isfinite(v) && v >= logit_cut) {
                    const float pr = expf((v - gmax) * inv_t) * inv_full;
                    if (pr >= mid) p_mass += pr;
                }
            }
            p_mass = ops_warp_reduce_sum(p_mass);
            if (lane == 0u) s_red_v[wid] = p_mass;
            __syncthreads();
            const float tot_m = ((s_red_v[0] + s_red_v[1]) + (s_red_v[2] + s_red_v[3]))
                              + ((s_red_v[4] + s_red_v[5]) + (s_red_v[6] + s_red_v[7]));
            if (tot_m > top_p) p_lo = mid; else p_hi = mid;
            __syncthreads();
        }
        const float eff_logit = gmax + logf(fmaxf(p_lo * full_sum, 1e-30f)) / inv_t;
        if (eff_logit > logit_cut) logit_cut = eff_logit;
    }

    float best_g = -1e38f;
    i32   best_t = gidx;
    for (i32 i = (i32)tid; i < vocab_slice; i += 256) {
        const float v = ops_penalized_logit(row, i, s_rp, n_rp, rep_penalty);
        if (isfinite(v) && v >= logit_cut) {
            const u64 h = ops_splitmix64(draw_seed ^ (u64)(u32)i);
            const float uf = fminf(fmaxf((float)(((double)((h >> 11u) | 1ULL)) * (1.0 / 9007199254740992.0)), 1e-7f), 0.99999994f);
            const float sc = (v - gmax) * inv_t - logf(-logf(uf));
            if (sc > best_g || (sc == best_g && i < best_t)) { best_g = sc; best_t = i; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_g, off);
        const i32   oi = __shfl_xor_sync(0xFFFFFFFFu, best_t, off);
        if (ov > best_g || (ov == best_g && oi < best_t)) { best_g = ov; best_t = oi; }
    }
    if (lane == 0u) {
        s_red_v[wid] = best_g;
        s_red_i[wid] = best_t;
    }
    __syncthreads();
    if (tid == 0u) {
        float bg = s_red_v[0];
        i32   bt = s_red_i[0];
        for (u32 w = 1u; w < 8u; ++w) {
            if (s_red_v[w] > bg || (s_red_v[w] == bg && s_red_i[w] < bt)) {
                bg = s_red_v[w];
                bt = s_red_i[w];
            }
        }
        *s_chosen = bt;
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
    i32* __restrict__ d_out_token
) {
    const u32 b = blockIdx.x;
    if (b >= batch || vocab_slice <= 0) return;
    const u32 tid = threadIdx.x;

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
        const i32 hlen = (d_hist_len_io != nullptr) ? d_hist_len_io[b] : hist_len_scalar;
        s_hlen = (hlen > 0) ? hlen : 0;

        u32 nrp = 0u;
        u32 nras = 0u;
        if (d_history_ring != nullptr && ring_cap > 0u && s_hlen > 0) {
            const i32* hring = d_history_ring + (unsigned long long)b * ring_cap;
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

        u64 rng = (d_rng_state != nullptr) ? d_rng_state[b] : (0x123456789ABCDEF0ULL ^ (u64)b);
        s_seed0 = rng;
        s_seed1 = rng + 0x9E3779B97F4A7C15ULL;
    }
    __syncthreads();

    const float* row = logits + (unsigned long long)b * (u32)vocab_slice;
    const u32 n_rp = s_n_rp;
    const u32 n_ras = s_n_ras;

    // Cache logits + apply deduplicated rep_penalty in O(1) in SMEM when vocab_slice <= 4097
    // (eliminates 32x repeat global reads and 64-entry linear scans on every binary-search pass!).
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
    if (temperature > 1e-5f && tok != eos_index && n_ras > 0u && ras_max_repeats > 0u) {
        u32 hits = 0u;
        for (u32 k = 0u; k < n_ras; ++k) {
            if (s_ras[k] == tok) ++hits;
        }
        if (hits >= ras_max_repeats) {
            triggered_ras = true;
            const float fb_temp = fmaxf(temperature, ras_temp);
            const i32   fb_topk = (top_k > ras_top_k) ? top_k : ras_top_k;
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
            d_rng_state[b] = next_s;
        }
        if (update_ring != 0 && d_history_ring != nullptr && ring_cap > 0u) {
            const u32 pos = (u32)s_hlen % ring_cap;
            d_history_ring[(unsigned long long)b * ring_cap + pos] = tok;
            if (d_hist_len_io != nullptr) d_hist_len_io[b] = s_hlen + 1;
        }
    }
}
