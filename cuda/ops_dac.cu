// Orbiq Engine — Layer 2 Strictly Causal 44.1 kHz Modded-DAC CUDA Kernels
//   - Decoder (18 kernels): RVQ lookup, 8L Window-128 Transformer, 2x Upsample ConvNeXt,
//     4x CausalTransConv/Snake/Dilated-ResUnit, Final Conv96 + Tanh
//   - Encoder (10 kernels): GPU OIK->OKI repack, 1ch Conv1d, Dual-FP16 Tensor Core GEMM &
//     Conv1d_k7, L2-Normalized 10-stage RVQ (in_proj, argmin, out_proj_sub)
// Pure inline PTX mma.sync.aligned.m16n8k8 + ldmatrix (sm_75..sm_90+, zero cuBLAS).
// 100% header-free CUDA (only `common.cuh` + inline PTX), fast_math = false, loc = 0 B.

#include "common.cuh"

typedef u16 dac_half_t;
typedef u32 dac_half2_t;

static __device__ __forceinline__ float dac_h2f(dac_half_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

static __device__ __forceinline__ dac_half_t dac_f2h(float f) {
    dac_half_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

static __device__ __forceinline__ void dac_h2_to_f2(dac_half2_t h2, float& f0, float& f1) {
    const dac_half_t lo = (dac_half_t)(h2 & 0xFFFFu);
    const dac_half_t hi = (dac_half_t)(h2 >> 16u);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(hi));
}

static __device__ __forceinline__ dac_half2_t dac_f2_to_h2(float f0, float f1) {
    dac_half_t lo, hi;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(lo) : "f"(f0));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hi) : "f"(f1));
    return (dac_half2_t)lo | ((dac_half2_t)hi << 16u);
}

static __device__ __forceinline__ float dac_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ void dac_warp_reduce_argmax(float& val, i32& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        const i32   oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

static __device__ __forceinline__ float dac_block_reduce_sum(float val, float* smem) {
    const int lane = (int)(threadIdx.x & 31u);
    const int wid  = (int)(threadIdx.x >> 5u);
    const int nw   = ((int)blockDim.x + 31) >> 5;
    val = dac_warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    float tot = ((int)threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) {
        tot = dac_warp_reduce_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

static __device__ __forceinline__ void dac_rope_rotate_pair(float& x0, float& x1, float c, float s) {
    const float y0 = fmaf(x0, c, -x1 * s);
    const float y1 = fmaf(x1, c,  x0 * s);
    x0 = y0;
    x1 = y1;
}

static __device__ __forceinline__ u32 dac_cvta_to_shared_u32(const void* ptr) {
    u32 addr;
    asm("{ .reg .u64 u64a; cvta.to.shared.u64 u64a, %1; cvt.u32.u64 %0, u64a; }"
        : "=r"(addr) : "l"(ptr));
    return addr;
}

static __device__ __forceinline__ void dac_ldmatrix_x2(u32& r0, u32& r1, u32 smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

static __device__ __forceinline__ void dac_ldmatrix_x4(
    u32& r0, u32& r1, u32& r2, u32& r3, u32 smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

static __device__ __forceinline__ void dac_mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    u32 a0, u32 a1, u32 b0,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

static __device__ __forceinline__ void dac_split_f32_dual_f16(float x, dac_half_t& hi, dac_half_t& lo) {
    if (!(x >= -65504.0f && x <= 65504.0f)) {
        const float xc = (x > 65504.0f) ? 65504.0f : ((x < -65504.0f) ? -65504.0f : 0.0f);
        hi = dac_f2h(xc);
        lo = (dac_half_t)0;
        return;
    }
    hi = dac_f2h(x);
    lo = dac_f2h(x - dac_h2f(hi));
}

static __device__ __forceinline__ void dac_split_f4_dual_h2(float4 fv, uint2& o_hi, uint2& o_lo) {
    dac_half_t h0, l0, h1, l1, h2, l2, h3, l3;
    dac_split_f32_dual_f16(fv.x, h0, l0);
    dac_split_f32_dual_f16(fv.y, h1, l1);
    dac_split_f32_dual_f16(fv.z, h2, l2);
    dac_split_f32_dual_f16(fv.w, h3, l3);
    o_hi.x = (u32)h0 | ((u32)h1 << 16u);
    o_hi.y = (u32)h2 | ((u32)h3 << 16u);
    o_lo.x = (u32)l0 | ((u32)l1 << 16u);
    o_lo.y = (u32)l2 | ((u32)l3 << 16u);
}

static __device__ __forceinline__ void dac_sincos_f64_to_f32(double x, float& sn_out, float& cs_out) {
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

static __device__ __forceinline__ float dac_sin_sq_f32(float x) {
    const double xd = (double)x;
    double dn;
    asm("cvt.rni.f64.f64 %0, %1;" : "=d"(dn) : "d"(xd * 0.6366197723675813430755350534900574));
    const u32 q = (u32)((unsigned long long)(long long)dn) & 1u;
    double r = fma(-dn, 1.57079632679489655799898173427209258, xd);
    r        = fma(-dn, 6.12323399573676588613032966137500146e-17, r);
    const float rf = (float)r;
    const float r2 = rf * rf;
    float v;
    if (q == 0u) {
        float s = fmaf(r2, -2.5052108385441718e-8f, 2.7557319223985893e-6f);
        s = fmaf(r2, s, -1.9841269841269841e-4f);
        s = fmaf(r2, s,  8.3333333333333332e-3f);
        s = fmaf(r2, s, -1.6666666666666666e-1f);
        v = fmaf(rf * r2, s, rf);
    } else {
        float c = fmaf(r2, -2.7557319223985893e-7f, 2.4801587301587302e-5f);
        c = fmaf(r2, c, -1.3888888888888889e-3f);
        c = fmaf(r2, c,  4.1666666666666664e-2f);
        c = fmaf(r2, c, -5.0000000000000000e-1f);
        v = fmaf(r2, c,  1.0f);
    }
    return v * v;
}

// =============================================================================
// PART 1: Decoder Elementwise / Attention / ConvNeXt Kernels
// =============================================================================

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_dac_rvq_lookup_f32(
    const i32* __restrict__ codes_Tx10,
    const dac_half_t* __restrict__ codebooks,
    const dac_half_t* __restrict__ out_projs,
    const float* __restrict__ bias_sum,
    float* __restrict__ out_z,
    u32 T_frames,
    u32 sem_vocab,
    u32 res_vocab
) {
    __shared__ float s_emb[10][8];
    const u32 t = blockIdx.y;
    if (t >= T_frames) return;
    const u32 tid = threadIdx.x;
    if (tid < 80u) {
        const u32 q = tid >> 3u;
        const u32 d = tid & 7u;
        i32 code = codes_Tx10[(unsigned long long)t * 10u + q];
        const i32 vmax = (i32)((q == 0u) ? sem_vocab : res_vocab) - 1;
        if (code < 0) code = 0;
        if (code > vmax) code = vmax;
        const u32 cb_off = (q == 0u) ? 0u : (sem_vocab + (q - 1u) * res_vocab);
        s_emb[q][d] = dac_h2f(codebooks[((unsigned long long)cb_off + (u32)code) * 8u + d]);
    }
    __syncthreads();

    const u32 c = blockIdx.x * blockDim.x + tid;
    if (c >= 1024u) return;
    float acc = bias_sum[c];
    #pragma unroll
    for (u32 q = 0u; q < 10u; ++q) {
        const unsigned long long w_base = ((unsigned long long)q * 1024u + c) * 8u;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(out_projs + w_base));
        float wf[8];
        dac_h2_to_f2(wv.x, wf[0], wf[1]);
        dac_h2_to_f2(wv.y, wf[2], wf[3]);
        dac_h2_to_f2(wv.z, wf[4], wf[5]);
        dac_h2_to_f2(wv.w, wf[6], wf[7]);
        #pragma unroll
        for (u32 d = 0u; d < 8u; ++d) {
            acc = fmaf(s_emb[q][d], wf[d], acc);
        }
    }
    out_z[(unsigned long long)t * 1024u + c] = acc;
}

// Note: x and out may alias in-place (no __restrict__).
extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_dac_rmsnorm_f32(
    const float* x,
    const dac_half_t* __restrict__ weight,
    float* out,
    u32 num_rows,
    u32 dim,
    float eps
) {
    __shared__ float smem[32];
    const u32 row = blockIdx.x;
    if (row >= num_rows) return;
    const float* xr   = x + (unsigned long long)row * dim;
    float*       orow = out + (unsigned long long)row * dim;
    float sum_sq = 0.0f;
    for (u32 d = threadIdx.x * 4u; d < dim; d += blockDim.x * 4u) {
        const float4 xv = *reinterpret_cast<const float4*>(xr + d);
        sum_sq = fmaf(xv.x, xv.x, sum_sq);
        sum_sq = fmaf(xv.y, xv.y, sum_sq);
        sum_sq = fmaf(xv.z, xv.z, sum_sq);
        sum_sq = fmaf(xv.w, xv.w, sum_sq);
    }
    const float inv_rms = rsqrtf(dac_block_reduce_sum(sum_sq, smem) / (float)dim + eps);
    for (u32 d = threadIdx.x * 4u; d < dim; d += blockDim.x * 4u) {
        const float4 xv = *reinterpret_cast<const float4*>(xr + d);
        const uint2  wv = __ldg(reinterpret_cast<const uint2*>(weight + d));
        float w0, w1, w2, w3;
        dac_h2_to_f2(wv.x, w0, w1);
        dac_h2_to_f2(wv.y, w2, w3);
        *reinterpret_cast<float4*>(orow + d) = make_float4(
            xv.x * inv_rms * w0, xv.y * inv_rms * w1,
            xv.z * inv_rms * w2, xv.w * inv_rms * w3);
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void orbiq_dac_rope_kv_cache_f32(
    const float* __restrict__ qkv,
    const double* __restrict__ inv_freq_d,
    float* __restrict__ q_out,
    float* __restrict__ k_cache_layer,
    float* __restrict__ v_cache_layer,
    u32 T,
    u32 start_pos,
    u32 ring_cap
) {
    const u32 wid  = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 t    = blockIdx.x * (blockDim.x >> 5u) + wid;
    const u32 h    = blockIdx.y;
    if (t >= T || h >= 16u) return;

    const u32 abs_pos = start_pos + t;
    const u32 slot    = abs_pos % ring_cap;
    const double angle = (double)abs_pos * __ldg(inv_freq_d + lane);
    float s = 0.0f, c = 1.0f;
    dac_sincos_f64_to_f32(angle, s, c);

    const float* row = qkv + (unsigned long long)t * 3072u;
    const u32 d_pair = lane * 2u;
    const unsigned long long h_off = (unsigned long long)h * 64u + d_pair;
    const float2 q2 = *reinterpret_cast<const float2*>(row + h_off);
    const float2 k2 = *reinterpret_cast<const float2*>(row + 1024u + h_off);
    const float2 v2 = *reinterpret_cast<const float2*>(row + 2048u + h_off);
    float q0 = q2.x, q1 = q2.y, k0 = k2.x, k1 = k2.y;
    dac_rope_rotate_pair(q0, q1, c, s);
    dac_rope_rotate_pair(k0, k1, c, s);

    *reinterpret_cast<float2*>(q_out + ((unsigned long long)t * 16u + h) * 64u + d_pair) = make_float2(q0, q1);
    const unsigned long long coff = ((unsigned long long)slot * 16u + h) * 64u + d_pair;
    *reinterpret_cast<float2*>(k_cache_layer + coff) = make_float2(k0, k1);
    *reinterpret_cast<float2*>(v_cache_layer + coff) = v2;
}

extern "C" __global__ __launch_bounds__(32, 8)
void orbiq_dac_window_attn_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ k_cache_layer,
    const float* __restrict__ v_cache_layer,
    float* __restrict__ attn_out,
    u32 T,
    u32 start_pos,
    u32 window_size,
    u32 ring_cap
) {
    const u32 t    = blockIdx.x;
    const u32 h    = blockIdx.y;
    const u32 lane = threadIdx.x & 31u;
    if (t >= T || h >= 16u) return;

    const u32 d_pair = lane * 2u;
    const float2 q2  = *reinterpret_cast<const float2*>(q_in + ((unsigned long long)t * 16u + h) * 64u + d_pair);
    const u32 q_pos  = start_pos + t;
    const u32 k_start = (q_pos >= (window_size - 1u)) ? (q_pos - (window_size - 1u)) : 0u;
    const float scale = 0.125f;

    float m_i = -1e38f, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (u32 kp = k_start; kp <= q_pos; ++kp) {
        const unsigned long long coff = ((unsigned long long)(kp % ring_cap) * 16u + h) * 64u + d_pair;
        const float2 k2 = *reinterpret_cast<const float2*>(k_cache_layer + coff);
        const float score = dac_warp_reduce_sum(fmaf(q2.x, k2.x, q2.y * k2.y)) * scale;
        const float m_new = fmaxf(m_i, score);
        const float exp_old = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_i = fmaf(l_i, exp_old, p);
        const float2 v2 = *reinterpret_cast<const float2*>(v_cache_layer + coff);
        o0 = fmaf(o0, exp_old, p * v2.x);
        o1 = fmaf(o1, exp_old, p * v2.y);
        m_i = m_new;
    }
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    *reinterpret_cast<float2*>(attn_out + ((unsigned long long)t * 16u + h) * 64u + d_pair) =
        make_float2(o0 * inv_l, o1 * inv_l);
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_dac_swiglu_f32(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    u32 T,
    u32 inter
) {
    const u32 t = blockIdx.y;
    const u32 d = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (t >= T || d >= inter) return;
    const float* row = gate_up + (unsigned long long)t * (2u * inter);
    const float4 g = *reinterpret_cast<const float4*>(row + d);
    const float4 u = *reinterpret_cast<const float4*>(row + inter + d);
    *reinterpret_cast<float4*>(out + (unsigned long long)t * inter + d) = make_float4(
        (g.x / (1.0f + expf(-g.x))) * u.x,
        (g.y / (1.0f + expf(-g.y))) * u.y,
        (g.z / (1.0f + expf(-g.z))) * u.z,
        (g.w / (1.0f + expf(-g.w))) * u.w);
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_dac_pad_copy_f32(
    const float* __restrict__ hist,
    const float* __restrict__ x,
    float* __restrict__ dst,
    u32 T,
    u32 P,
    u32 C
) {
    const u32 t = blockIdx.y;
    const u32 c = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (t >= P + T || c >= C) return;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < P) {
        if (hist != nullptr) v = *reinterpret_cast<const float4*>(hist + (unsigned long long)t * C + c);
    } else {
        v = *reinterpret_cast<const float4*>(x + (unsigned long long)(t - P) * C + c);
    }
    *reinterpret_cast<float4*>(dst + (unsigned long long)t * C + c) = v;
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_dac_snake_pad_f32(
    const float* __restrict__ hist,
    const float* __restrict__ x,
    const float* __restrict__ alpha,
    float* __restrict__ dst,
    u32 T,
    u32 P,
    u32 C
) {
    const u32 t = blockIdx.y;
    const u32 c = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (t >= P + T || c >= C) return;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < P) {
        if (hist != nullptr) v = *reinterpret_cast<const float4*>(hist + (unsigned long long)t * C + c);
    } else {
        const float4 xv = *reinterpret_cast<const float4*>(x + (unsigned long long)(t - P) * C + c);
        const float4 av = __ldg(reinterpret_cast<const float4*>(alpha + c));
        v = make_float4(
            xv.x + dac_sin_sq_f32(av.x * xv.x) / (av.x + 1e-9f),
            xv.y + dac_sin_sq_f32(av.y * xv.y) / (av.y + 1e-9f),
            xv.z + dac_sin_sq_f32(av.z * xv.z) / (av.z + 1e-9f),
            xv.w + dac_sin_sq_f32(av.w * xv.w) / (av.w + 1e-9f));
    }
    *reinterpret_cast<float4*>(dst + (unsigned long long)t * C + c) = v;
}

// Note: x and out may alias in-place (no __restrict__).
extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_dac_snake_f32(
    const float* x,
    const float* __restrict__ alpha,
    float* out,
    u32 T,
    u32 C
) {
    const u32 t = blockIdx.y;
    const u32 c = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (t >= T || c >= C) return;
    const unsigned long long off = (unsigned long long)t * C + c;
    const float4 xv = *reinterpret_cast<const float4*>(x + off);
    const float4 av = __ldg(reinterpret_cast<const float4*>(alpha + c));
    *reinterpret_cast<float4*>(out + off) = make_float4(
        xv.x + dac_sin_sq_f32(av.x * xv.x) / (av.x + 1e-9f),
        xv.y + dac_sin_sq_f32(av.y * xv.y) / (av.y + 1e-9f),
        xv.z + dac_sin_sq_f32(av.z * xv.z) / (av.z + 1e-9f),
        xv.w + dac_sin_sq_f32(av.w * xv.w) / (av.w + 1e-9f));
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_dac_dwconv_k7_f32(
    const float* __restrict__ x_padded,
    const dac_half_t* __restrict__ w_kxc,
    const float* __restrict__ bias,
    float* __restrict__ out,
    u32 T,
    u32 C
) {
    const u32 t = blockIdx.y;
    const u32 c = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (t >= T || c >= C) return;
    const float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + c));
    float a0 = b4.x, a1 = b4.y, a2 = b4.z, a3 = b4.w;
    #pragma unroll
    for (u32 j = 0u; j < 7u; ++j) {
        const float4 xv = *reinterpret_cast<const float4*>(x_padded + (unsigned long long)(t + j) * C + c);
        const uint2  wv = __ldg(reinterpret_cast<const uint2*>(w_kxc + (unsigned long long)j * C + c));
        float w0, w1, w2, w3;
        dac_h2_to_f2(wv.x, w0, w1);
        dac_h2_to_f2(wv.y, w2, w3);
        a0 = fmaf(xv.x, w0, a0);
        a1 = fmaf(xv.y, w1, a1);
        a2 = fmaf(xv.z, w2, a2);
        a3 = fmaf(xv.w, w3, a3);
    }
    *reinterpret_cast<float4*>(out + (unsigned long long)t * C + c) = make_float4(a0, a1, a2, a3);
}

// Note: x and out may alias in-place (no __restrict__).
extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_dac_layernorm_f32(
    const float* x,
    const dac_half_t* __restrict__ weight,
    const float* __restrict__ bias,
    float* out,
    u32 T,
    u32 C,
    float eps
) {
    __shared__ float smem[32];
    const u32 t = blockIdx.x;
    if (t >= T) return;
    const float* xr   = x + (unsigned long long)t * C;
    float*       orow = out + (unsigned long long)t * C;
    float sum = 0.0f;
    for (u32 d = threadIdx.x * 4u; d < C; d += blockDim.x * 4u) {
        const float4 xv = *reinterpret_cast<const float4*>(xr + d);
        sum += (xv.x + xv.y) + (xv.z + xv.w);
    }
    const float mean = dac_block_reduce_sum(sum, smem) / (float)C;
    float vs = 0.0f;
    for (u32 d = threadIdx.x * 4u; d < C; d += blockDim.x * 4u) {
        const float4 xv = *reinterpret_cast<const float4*>(xr + d);
        const float d0 = xv.x - mean, d1 = xv.y - mean;
        const float d2 = xv.z - mean, d3 = xv.w - mean;
        vs = fmaf(d0, d0, vs);
        vs = fmaf(d1, d1, vs);
        vs = fmaf(d2, d2, vs);
        vs = fmaf(d3, d3, vs);
    }
    const float inv_std = rsqrtf(dac_block_reduce_sum(vs, smem) / (float)C + eps);
    for (u32 d = threadIdx.x * 4u; d < C; d += blockDim.x * 4u) {
        const float4 xv = *reinterpret_cast<const float4*>(xr + d);
        const uint2  wv = __ldg(reinterpret_cast<const uint2*>(weight + d));
        const float4 bv = __ldg(reinterpret_cast<const float4*>(bias + d));
        float w0, w1, w2, w3;
        dac_h2_to_f2(wv.x, w0, w1);
        dac_h2_to_f2(wv.y, w2, w3);
        *reinterpret_cast<float4*>(orow + d) = make_float4(
            (xv.x - mean) * inv_std * w0 + bv.x,
            (xv.y - mean) * inv_std * w1 + bv.y,
            (xv.z - mean) * inv_std * w2 + bv.z,
            (xv.w - mean) * inv_std * w3 + bv.w);
    }
}

// Note: x and out may alias in-place (no __restrict__).
extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_dac_gelu_f32(
    const float* x,
    float* out,
    u32 total_elems
) {
    const u32 idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (idx >= total_elems) return;
    const float4 xv = *reinterpret_cast<const float4*>(x + idx);
    const float kInvSqrt2 = 0.7071067811865475244f;
    *reinterpret_cast<float4*>(out + idx) = make_float4(
        0.5f * xv.x * (1.0f + erff(xv.x * kInvSqrt2)),
        0.5f * xv.y * (1.0f + erff(xv.y * kInvSqrt2)),
        0.5f * xv.z * (1.0f + erff(xv.z * kInvSqrt2)),
        0.5f * xv.w * (1.0f + erff(xv.w * kInvSqrt2)));
}

// =============================================================================
// PART 2: Decoder Tensor Core GEMM + Implicit-GEMM Conv1d_k7 + Final Conv96 + Tanh
// =============================================================================

// Note: residual and C may alias in-place (no __restrict__).
template <int BM, int BN>
static __device__ __forceinline__ void dac_gemm_impl(
    const float* __restrict__ A,
    const dac_half_t* __restrict__ B,
    const float* __restrict__ bias,
    const dac_half_t* __restrict__ gamma,
    const float* residual,
    float* C,
    u32 M, u32 N, u32 K, u32 lda, u32 bias_mod
) {
    constexpr u32 BK = 32u, LD = 40u;
    constexpr u32 NT = (BM == 64 && BN == 64) ? 256u : 128u;
    constexpr u32 WN = (BM == 16) ? 2u : 4u;

    __shared__ alignas(16) dac_half_t sA[2][BM][LD];
    __shared__ alignas(16) dac_half_t sB[2][BN][LD];

    const u32 bm = blockIdx.y * (u32)BM;
    const u32 bn = blockIdx.x * (u32)BN;
    if (bm >= M || bn >= N) return;

    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 gid = lane >> 2u, tid_g = lane & 3u;
    u32 warp_m = 0u, warp_n = 0u;
    if (BM == 64 && BN == 64) { warp_m = (wid >> 1u) * 16u; warp_n = (wid & 1u) * 32u; }
    else if (BM == 64 && BN == 32) { warp_m = wid * 16u; warp_n = 0u; }
    else { warp_m = 0u; warp_n = wid * 16u; }

    float acc[4][4];
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f;
    }

    const bool a_al = ((lda & 3u) == 0u) && (((unsigned long long)A & 15u) == 0u);
    const bool b_al = ((K & 7u) == 0u) && (((unsigned long long)B & 15u) == 0u);

    auto load_tile = [&](u32 st, u32 koff) {
        constexpr u32 AF4 = (u32)BM * 8u;
        #pragma unroll
        for (u32 idx = tid; idx < AF4; idx += NT) {
            const u32 r = idx >> 3u, c4 = (idx & 7u) << 2u, gm = bm + r, gk = koff + c4;
            if (a_al && gm < M && gk + 4u <= K) {
                const float4 fv = *reinterpret_cast<const float4*>(A + (unsigned long long)gm * lda + gk);
                uint2 hv;
                hv.x = dac_f2_to_h2(fv.x, fv.y);
                hv.y = dac_f2_to_h2(fv.z, fv.w);
                *reinterpret_cast<uint2*>(&sA[st][r][c4]) = hv;
            } else {
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    sA[st][r][c4 + c] = dac_f2h((gm < M && gk + c < K) ? A[(unsigned long long)gm * lda + gk + c] : 0.0f);
                }
            }
        }
        constexpr u32 BU4 = (u32)BN * 4u;
        #pragma unroll
        for (u32 idx = tid; idx < BU4; idx += NT) {
            const u32 r = idx >> 2u, c8 = (idx & 3u) << 3u, gn = bn + r, gk = koff + c8;
            if (b_al && gn < N && gk + 8u <= K) {
                *reinterpret_cast<uint4*>(&sB[st][r][c8]) =
                    __ldg(reinterpret_cast<const uint4*>(B + (unsigned long long)gn * K + gk));
            } else {
                #pragma unroll
                for (u32 c = 0u; c < 8u; ++c) {
                    sB[st][r][c8 + c] = (gn < N && gk + c < K) ? B[(unsigned long long)gn * K + gk + c] : (dac_half_t)0;
                }
            }
        }
    };

    const u32 nkt = (K + BK - 1u) / BK;
    if (nkt == 0u) return;
    load_tile(0u, 0u);
    __syncthreads();

    for (u32 kt = 0u; kt < nkt; ++kt) {
        const u32 cur = kt & 1u, nxt = cur ^ 1u;
        if (kt + 1u < nkt) load_tile(nxt, (kt + 1u) * BK);
        #pragma unroll
        for (u32 kk = 0u; kk < BK; kk += 8u) {
            u32 a0, a1;
            dac_ldmatrix_x2(a0, a1, dac_cvta_to_shared_u32(&sA[cur][warp_m + (lane & 15u)][kk]));
            if (WN == 2u) {
                u32 b0, b1;
                dac_ldmatrix_x2(b0, b1, dac_cvta_to_shared_u32(&sB[cur][warp_n + (lane & 15u)][kk]));
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
            } else {
                u32 b0, b1, b2, b3;
                dac_ldmatrix_x4(b0, b1, b2, b3, dac_cvta_to_shared_u32(&sB[cur][warp_n + lane][kk]));
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                dac_mma_m16n8k8_f32_f16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, b2, acc[2][0], acc[2][1], acc[2][2], acc[2][3]);
                dac_mma_m16n8k8_f32_f16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, b3, acc[3][0], acc[3][1], acc[3][2], acc[3][3]);
            }
        }
        __syncthreads();
    }

    const u32 r0 = bm + warp_m + gid, r1 = r0 + 8u;
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        const u32 c0 = bn + warp_n + i * 8u + (tid_g << 1u), c1 = c0 + 1u;
        if (c0 >= N) continue;
        float b0 = 0.0f, b1 = 0.0f;
        if (bias != nullptr) {
            const u32 bc0 = c0 % bias_mod;
            b0 = __ldg(bias + bc0);
            if (c1 < N) b1 = __ldg(bias + ((bc0 + 1u < bias_mod) ? (bc0 + 1u) : (c1 % bias_mod)));
        }
        const float g0 = (gamma != nullptr) ? dac_h2f(__ldg(gamma + c0)) : 1.0f;
        const float g1 = (gamma != nullptr && c1 < N) ? dac_h2f(__ldg(gamma + c1)) : 1.0f;
        if (r0 < M) {
            float v0 = (acc[i][0] + b0) * g0, v1 = (acc[i][1] + b1) * g1;
            if (residual != nullptr) {
                v0 += residual[(unsigned long long)r0 * N + c0];
                if (c1 < N) v1 += residual[(unsigned long long)r0 * N + c1];
            }
            C[(unsigned long long)r0 * N + c0] = v0;
            if (c1 < N) C[(unsigned long long)r0 * N + c1] = v1;
        }
        if (r1 < M) {
            float v2 = (acc[i][2] + b0) * g0, v3 = (acc[i][3] + b1) * g1;
            if (residual != nullptr) {
                v2 += residual[(unsigned long long)r1 * N + c0];
                if (c1 < N) v3 += residual[(unsigned long long)r1 * N + c1];
            }
            C[(unsigned long long)r1 * N + c0] = v2;
            if (c1 < N) C[(unsigned long long)r1 * N + c1] = v3;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2)
void orbiq_dac_gemm_bm16_bn64(
    const float* A, const dac_half_t* B, const float* bias, const dac_half_t* gamma,
    const float* res, float* C, u32 M, u32 N, u32 K, u32 lda, u32 bias_mod
) {
    dac_gemm_impl<16, 64>(A, B, bias, gamma, res, C, M, N, K, lda, bias_mod);
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_dac_gemm_bm64_bn64(
    const float* A, const dac_half_t* B, const float* bias, const dac_half_t* gamma,
    const float* res, float* C, u32 M, u32 N, u32 K, u32 lda, u32 bias_mod
) {
    dac_gemm_impl<64, 64>(A, B, bias, gamma, res, C, M, N, K, lda, bias_mod);
}

extern "C" __global__ __launch_bounds__(128, 2)
void orbiq_dac_gemm_bm64_bn32(
    const float* A, const dac_half_t* B, const float* bias, const dac_half_t* gamma,
    const float* res, float* C, u32 M, u32 N, u32 K, u32 lda, u32 bias_mod
) {
    dac_gemm_impl<64, 32>(A, B, bias, gamma, res, C, M, N, K, lda, bias_mod);
}

template <int BM, int BN>
static __device__ __forceinline__ void dac_conv1d_k7_impl(
    const float* __restrict__ A_padded,
    const dac_half_t* __restrict__ W_ckc,
    const float* __restrict__ bias,
    float* __restrict__ C_out_buf,
    u32 T, u32 C_in, u32 C_out, u32 dilation
) {
    constexpr u32 BK = 32u, LD = 40u;
    constexpr u32 NT = (BM == 64 && BN == 64) ? 256u : 128u;
    constexpr u32 WN = (BM == 16) ? 2u : 4u;

    __shared__ alignas(16) dac_half_t sA[2][BM][LD];
    __shared__ alignas(16) dac_half_t sB[2][BN][LD];

    const u32 bm = blockIdx.y * (u32)BM, bn = blockIdx.x * (u32)BN;
    if (bm >= T || bn >= C_out) return;
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 gid = lane >> 2u, tid_g = lane & 3u;
    u32 warp_m = 0u, warp_n = 0u;
    if (BM == 64 && BN == 64) { warp_m = (wid >> 1u) * 16u; warp_n = (wid & 1u) * 32u; }
    else if (BM == 64 && BN == 32) { warp_m = wid * 16u; warp_n = 0u; }
    else { warp_m = 0u; warp_n = wid * 16u; }

    float acc[4][4];
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f;
    }

    const u32 kc_tiles = C_in / BK, total_tiles = 7u * kc_tiles, W_stride = 7u * C_in;
    const bool a_al = ((C_in & 3u) == 0u) && (((unsigned long long)A_padded & 15u) == 0u);
    const bool b_al = ((C_in & 7u) == 0u) && (((unsigned long long)W_ckc & 15u) == 0u);

    auto load_ct = [&](u32 st, u32 ti) {
        const u32 j = ti / kc_tiles, kc = (ti % kc_tiles) * BK, tap = j * dilation;
        constexpr u32 AF4 = (u32)BM * 8u;
        #pragma unroll
        for (u32 idx = tid; idx < AF4; idx += NT) {
            const u32 r = idx >> 3u, c4 = (idx & 7u) << 2u, gm = bm + r, gk = kc + c4;
            if (a_al && gm < T) {
                const float4 fv = *reinterpret_cast<const float4*>(A_padded + (unsigned long long)(gm + tap) * C_in + gk);
                uint2 hv;
                hv.x = dac_f2_to_h2(fv.x, fv.y);
                hv.y = dac_f2_to_h2(fv.z, fv.w);
                *reinterpret_cast<uint2*>(&sA[st][r][c4]) = hv;
            } else {
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    sA[st][r][c4 + c] = dac_f2h((gm < T) ? A_padded[(unsigned long long)(gm + tap) * C_in + gk + c] : 0.0f);
                }
            }
        }
        constexpr u32 BU4 = (u32)BN * 4u;
        #pragma unroll
        for (u32 idx = tid; idx < BU4; idx += NT) {
            const u32 r = idx >> 2u, c8 = (idx & 3u) << 3u, gn = bn + r, gk = kc + c8;
            if (b_al && gn < C_out) {
                *reinterpret_cast<uint4*>(&sB[st][r][c8]) = __ldg(reinterpret_cast<const uint4*>(
                    W_ckc + (unsigned long long)gn * W_stride + (unsigned long long)j * C_in + gk));
            } else {
                #pragma unroll
                for (u32 c = 0u; c < 8u; ++c) {
                    sB[st][r][c8 + c] = (gn < C_out)
                        ? W_ckc[(unsigned long long)gn * W_stride + (unsigned long long)j * C_in + gk + c]
                        : (dac_half_t)0;
                }
            }
        }
    };

    if (total_tiles == 0u) return;
    load_ct(0u, 0u);
    __syncthreads();
    for (u32 kt = 0u; kt < total_tiles; ++kt) {
        const u32 cur = kt & 1u, nxt = cur ^ 1u;
        if (kt + 1u < total_tiles) load_ct(nxt, kt + 1u);
        #pragma unroll
        for (u32 kk = 0u; kk < BK; kk += 8u) {
            u32 a0, a1;
            dac_ldmatrix_x2(a0, a1, dac_cvta_to_shared_u32(&sA[cur][warp_m + (lane & 15u)][kk]));
            if (WN == 2u) {
                u32 b0, b1;
                dac_ldmatrix_x2(b0, b1, dac_cvta_to_shared_u32(&sB[cur][warp_n + (lane & 15u)][kk]));
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
            } else {
                u32 b0, b1, b2, b3;
                dac_ldmatrix_x4(b0, b1, b2, b3, dac_cvta_to_shared_u32(&sB[cur][warp_n + lane][kk]));
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                dac_mma_m16n8k8_f32_f16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, b2, acc[2][0], acc[2][1], acc[2][2], acc[2][3]);
                dac_mma_m16n8k8_f32_f16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, b3, acc[3][0], acc[3][1], acc[3][2], acc[3][3]);
            }
        }
        __syncthreads();
    }

    const u32 r0 = bm + warp_m + gid, r1 = r0 + 8u;
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        const u32 c0 = bn + warp_n + i * 8u + (tid_g << 1u), c1 = c0 + 1u;
        if (c0 >= C_out) continue;
        const float b0 = (bias != nullptr) ? __ldg(bias + c0) : 0.0f;
        const float b1 = (bias != nullptr && c1 < C_out) ? __ldg(bias + c1) : 0.0f;
        if (r0 < T) {
            C_out_buf[(unsigned long long)r0 * C_out + c0] = acc[i][0] + b0;
            if (c1 < C_out) C_out_buf[(unsigned long long)r0 * C_out + c1] = acc[i][1] + b1;
        }
        if (r1 < T) {
            C_out_buf[(unsigned long long)r1 * C_out + c0] = acc[i][2] + b0;
            if (c1 < C_out) C_out_buf[(unsigned long long)r1 * C_out + c1] = acc[i][3] + b1;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2)
void orbiq_dac_conv1d_k7_bm16_bn64(
    const float* A, const dac_half_t* W, const float* b, float* C, u32 T, u32 Ci, u32 Co, u32 d
) {
    dac_conv1d_k7_impl<16, 64>(A, W, b, C, T, Ci, Co, d);
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_dac_conv1d_k7_bm64_bn64(
    const float* A, const dac_half_t* W, const float* b, float* C, u32 T, u32 Ci, u32 Co, u32 d
) {
    dac_conv1d_k7_impl<64, 64>(A, W, b, C, T, Ci, Co, d);
}

extern "C" __global__ __launch_bounds__(128, 2)
void orbiq_dac_conv1d_k7_bm64_bn32(
    const float* A, const dac_half_t* W, const float* b, float* C, u32 T, u32 Ci, u32 Co, u32 d
) {
    dac_conv1d_k7_impl<64, 32>(A, W, b, C, T, Ci, Co, d);
}

extern "C" __global__ __launch_bounds__(128, 2)
void orbiq_dac_final_conv96_tanh_f32(
    const float* __restrict__ x_padded,
    const dac_half_t* __restrict__ w_kxc,
    const float* __restrict__ bias,
    float* __restrict__ out_pcm,
    u32 T_samples
) {
    __shared__ float sx[38][96];
    __shared__ float sw[7][96];
    const u32 tid = threadIdx.x;
    const u32 t0  = blockIdx.x * 32u;
    const u32 vt  = (t0 < T_samples) ? ((T_samples - t0 < 32u) ? (T_samples - t0) : 32u) : 0u;
    for (u32 i = tid; i < 672u; i += 128u) {
        sw[i / 96u][i % 96u] = dac_h2f(__ldg(w_kxc + i));
    }
    const u32 tf4 = (vt + 6u) * 24u;
    for (u32 i = tid; i < tf4; i += 128u) {
        const u32 r = i / 24u, c4 = (i % 24u) * 4u;
        const float4 fv = *reinterpret_cast<const float4*>(x_padded + (unsigned long long)(t0 + r) * 96u + c4);
        sx[r][c4 + 0u] = fv.x;
        sx[r][c4 + 1u] = fv.y;
        sx[r][c4 + 2u] = fv.z;
        sx[r][c4 + 3u] = fv.w;
    }
    __syncthreads();
    const u32 lt = tid >> 2u, sub = tid & 3u, cb = sub * 24u;
    float acc = 0.0f;
    if (lt < vt) {
        #pragma unroll
        for (u32 j = 0u; j < 7u; ++j) {
            #pragma unroll
            for (u32 c = 0u; c < 24u; ++c) {
                acc = fmaf(sx[lt + j][cb + c], sw[j][cb + c], acc);
            }
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    if (lt < vt && sub == 0u) {
        out_pcm[t0 + lt] = tanhf(acc + __ldg(bias));
    }
}

// =============================================================================
// PART 3: Encoder-Only Kernels (Repack, 1ch Pad/Conv, Dual-FP16 GEMM/Conv1d, RVQ)
// =============================================================================

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_enc_repack_oik_to_oki_f16(
    const dac_half_t* __restrict__ src,
    dac_half_t* __restrict__ dst,
    u32 C_out, u32 C_in, u32 K
) {
    const unsigned long long total = (unsigned long long)C_out * C_in * K;
    const unsigned long long idx   = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const u32 ci = (u32)(idx % C_in);
    const unsigned long long t = idx / C_in;
    const u32 j  = (u32)(t % K);
    const u32 co = (u32)(t / K);
    dst[idx] = src[((unsigned long long)co * C_in + ci) * K + j];
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_enc_pad_copy_1ch_f32(
    const float* __restrict__ hist,
    const float* __restrict__ x,
    float* __restrict__ dst,
    u32 T, u32 P
) {
    const u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= P + T) return;
    dst[t] = (t < P) ? ((hist != nullptr) ? hist[t] : 0.0f) : x[t - P];
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_enc_conv1_to_64_k7_f32(
    const float* __restrict__ x_padded,
    const dac_half_t* __restrict__ w_64x7,
    const float* __restrict__ bias_64,
    float* __restrict__ out_Tx64,
    u32 T
) {
    __shared__ float sx[70];
    __shared__ float sw[64][7];
    __shared__ float sb[64];
    const u32 tid = threadIdx.x;
    const u32 t0  = blockIdx.x * 64u;
    const u32 vt  = (t0 < T) ? ((T - t0 < 64u) ? (T - t0) : 64u) : 0u;
    for (u32 i = tid; i < 448u; i += 256u) {
        sw[i / 7u][i % 7u] = dac_h2f(__ldg(w_64x7 + i));
    }
    if (tid < 64u) sb[tid] = __ldg(bias_64 + tid);
    if (tid < vt + 6u) sx[tid] = x_padded[t0 + tid];
    __syncthreads();
    const u32 co = tid & 63u, t_sub = tid >> 6u;
    const float bv = sb[co];
    const float w0 = sw[co][0], w1 = sw[co][1], w2 = sw[co][2], w3 = sw[co][3];
    const float w4 = sw[co][4], w5 = sw[co][5], w6 = sw[co][6];
    for (u32 lt = t_sub; lt < vt; lt += 4u) {
        float acc = bv;
        acc = fmaf(sx[lt + 0u], w0, acc);
        acc = fmaf(sx[lt + 1u], w1, acc);
        acc = fmaf(sx[lt + 2u], w2, acc);
        acc = fmaf(sx[lt + 3u], w3, acc);
        acc = fmaf(sx[lt + 4u], w4, acc);
        acc = fmaf(sx[lt + 5u], w5, acc);
        acc = fmaf(sx[lt + 6u], w6, acc);
        out_Tx64[(unsigned long long)(t0 + lt) * 64u + co] = acc;
    }
}

// Note: residual and C may alias in-place (no __restrict__).
template <int BM, int BN>
static __device__ __forceinline__ void enc_gemm_dual_impl(
    const float* __restrict__ A,
    const dac_half_t* __restrict__ B,
    const float* __restrict__ bias,
    const dac_half_t* __restrict__ gamma,
    const float* residual,
    float* C,
    u32 M, u32 N, u32 K, u32 lda
) {
    constexpr u32 BK = 32u, LD = 40u;
    constexpr u32 NT = (BM == 64 && BN == 64) ? 256u : 128u;
    constexpr u32 WN = (BM == 16) ? 2u : 4u;

    __shared__ alignas(16) dac_half_t sA_hi[2][BM][LD];
    __shared__ alignas(16) dac_half_t sA_lo[2][BM][LD];
    __shared__ alignas(16) dac_half_t sB[2][BN][LD];

    const u32 bm = blockIdx.y * (u32)BM, bn = blockIdx.x * (u32)BN;
    if (bm >= M || bn >= N) return;
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 gid = lane >> 2u, tid_g = lane & 3u;
    const u32 warp_m = (BM == 64) ? ((wid >> 1u) * 16u) : 0u;
    const u32 warp_n = (BM == 64) ? ((wid & 1u) * 32u) : (wid * 16u);

    float acc[4][4];
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f;
    }

    const bool a_al = ((lda & 3u) == 0u) && (((unsigned long long)A & 15u) == 0u);
    const bool b_al = ((K & 7u) == 0u) && (((unsigned long long)B & 15u) == 0u);

    auto load_tile = [&](u32 st, u32 koff) {
        constexpr u32 AF4 = (u32)BM * 8u;
        #pragma unroll
        for (u32 idx = tid; idx < AF4; idx += NT) {
            const u32 r = idx >> 3u, c4 = (idx & 7u) << 2u, gm = bm + r, gk = koff + c4;
            if (a_al && gm < M && gk + 4u <= K) {
                const float4 fv = *reinterpret_cast<const float4*>(A + (unsigned long long)gm * lda + gk);
                uint2 hi_u, lo_u;
                dac_split_f4_dual_h2(fv, hi_u, lo_u);
                *reinterpret_cast<uint2*>(&sA_hi[st][r][c4]) = hi_u;
                *reinterpret_cast<uint2*>(&sA_lo[st][r][c4]) = lo_u;
            } else {
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    dac_half_t hi, lo;
                    dac_split_f32_dual_f16((gm < M && gk + c < K) ? A[(unsigned long long)gm * lda + gk + c] : 0.0f, hi, lo);
                    sA_hi[st][r][c4 + c] = hi;
                    sA_lo[st][r][c4 + c] = lo;
                }
            }
        }
        constexpr u32 BU4 = (u32)BN * 4u;
        #pragma unroll
        for (u32 idx = tid; idx < BU4; idx += NT) {
            const u32 r = idx >> 2u, c8 = (idx & 3u) << 3u, gn = bn + r, gk = koff + c8;
            if (b_al && gn < N && gk + 8u <= K) {
                *reinterpret_cast<uint4*>(&sB[st][r][c8]) =
                    __ldg(reinterpret_cast<const uint4*>(B + (unsigned long long)gn * K + gk));
            } else {
                #pragma unroll
                for (u32 c = 0u; c < 8u; ++c) {
                    sB[st][r][c8 + c] = (gn < N && gk + c < K) ? B[(unsigned long long)gn * K + gk + c] : (dac_half_t)0;
                }
            }
        }
    };

    const u32 nkt = (K + BK - 1u) / BK;
    if (nkt == 0u) return;
    load_tile(0u, 0u);
    __syncthreads();
    for (u32 kt = 0u; kt < nkt; ++kt) {
        const u32 cur = kt & 1u, nxt = cur ^ 1u;
        if (kt + 1u < nkt) load_tile(nxt, (kt + 1u) * BK);
        #pragma unroll
        for (u32 kk = 0u; kk < BK; kk += 8u) {
            u32 a0h, a1h, a0l, a1l;
            dac_ldmatrix_x2(a0h, a1h, dac_cvta_to_shared_u32(&sA_hi[cur][warp_m + (lane & 15u)][kk]));
            dac_ldmatrix_x2(a0l, a1l, dac_cvta_to_shared_u32(&sA_lo[cur][warp_m + (lane & 15u)][kk]));
            if (WN == 2u) {
                u32 b0, b1;
                dac_ldmatrix_x2(b0, b1, dac_cvta_to_shared_u32(&sB[cur][warp_n + (lane & 15u)][kk]));
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0h, a1h, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0h, a1h, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0l, a1l, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0l, a1l, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
            } else {
                u32 b0, b1, b2, b3;
                dac_ldmatrix_x4(b0, b1, b2, b3, dac_cvta_to_shared_u32(&sB[cur][warp_n + lane][kk]));
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0h, a1h, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0h, a1h, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                dac_mma_m16n8k8_f32_f16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0h, a1h, b2, acc[2][0], acc[2][1], acc[2][2], acc[2][3]);
                dac_mma_m16n8k8_f32_f16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0h, a1h, b3, acc[3][0], acc[3][1], acc[3][2], acc[3][3]);
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0l, a1l, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0l, a1l, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                dac_mma_m16n8k8_f32_f16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0l, a1l, b2, acc[2][0], acc[2][1], acc[2][2], acc[2][3]);
                dac_mma_m16n8k8_f32_f16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0l, a1l, b3, acc[3][0], acc[3][1], acc[3][2], acc[3][3]);
            }
        }
        __syncthreads();
    }

    const u32 r0 = bm + warp_m + gid, r1 = r0 + 8u;
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        const u32 c0 = bn + warp_n + i * 8u + (tid_g << 1u), c1 = c0 + 1u;
        if (c0 >= N) continue;
        const float b0 = (bias != nullptr) ? __ldg(bias + c0) : 0.0f;
        const float b1 = (bias != nullptr && c1 < N) ? __ldg(bias + c1) : 0.0f;
        const float g0 = (gamma != nullptr) ? dac_h2f(__ldg(gamma + c0)) : 1.0f;
        const float g1 = (gamma != nullptr && c1 < N) ? dac_h2f(__ldg(gamma + c1)) : 1.0f;
        if (r0 < M) {
            float v0 = (acc[i][0] + b0) * g0, v1 = (acc[i][1] + b1) * g1;
            if (residual != nullptr) {
                v0 += residual[(unsigned long long)r0 * N + c0];
                if (c1 < N) v1 += residual[(unsigned long long)r0 * N + c1];
            }
            C[(unsigned long long)r0 * N + c0] = v0;
            if (c1 < N) C[(unsigned long long)r0 * N + c1] = v1;
        }
        if (r1 < M) {
            float v2 = (acc[i][2] + b0) * g0, v3 = (acc[i][3] + b1) * g1;
            if (residual != nullptr) {
                v2 += residual[(unsigned long long)r1 * N + c0];
                if (c1 < N) v3 += residual[(unsigned long long)r1 * N + c1];
            }
            C[(unsigned long long)r1 * N + c0] = v2;
            if (c1 < N) C[(unsigned long long)r1 * N + c1] = v3;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2)
void orbiq_enc_gemm_bm16_bn64(
    const float* A, const dac_half_t* B, const float* b, const dac_half_t* g,
    const float* r, float* C, u32 M, u32 N, u32 K, u32 lda
) {
    enc_gemm_dual_impl<16, 64>(A, B, b, g, r, C, M, N, K, lda);
}

extern "C" __global__ __launch_bounds__(256, 1)
void orbiq_enc_gemm_bm64_bn64(
    const float* A, const dac_half_t* B, const float* b, const dac_half_t* g,
    const float* r, float* C, u32 M, u32 N, u32 K, u32 lda
) {
    enc_gemm_dual_impl<64, 64>(A, B, b, g, r, C, M, N, K, lda);
}

template <int BM, int BN>
static __device__ __forceinline__ void enc_conv1d_k7_dual_impl(
    const float* __restrict__ A_padded,
    const dac_half_t* __restrict__ W_ckc,
    const float* __restrict__ bias,
    float* __restrict__ C_out_buf,
    u32 T, u32 C_in, u32 C_out, u32 dilation
) {
    constexpr u32 BK = 32u, LD = 40u;
    constexpr u32 NT = (BM == 64 && BN == 64) ? 256u : 128u;
    constexpr u32 WN = (BM == 16) ? 2u : 4u;

    __shared__ alignas(16) dac_half_t sA_hi[2][BM][LD];
    __shared__ alignas(16) dac_half_t sA_lo[2][BM][LD];
    __shared__ alignas(16) dac_half_t sB[2][BN][LD];

    const u32 bm = blockIdx.y * (u32)BM, bn = blockIdx.x * (u32)BN;
    if (bm >= T || bn >= C_out) return;
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    const u32 gid = lane >> 2u, tid_g = lane & 3u;
    const u32 warp_m = (BM == 64) ? ((wid >> 1u) * 16u) : 0u;
    const u32 warp_n = (BM == 64) ? ((wid & 1u) * 32u) : (wid * 16u);

    float acc[4][4];
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f;
    }

    const u32 kc_tiles = C_in / BK, total_tiles = 7u * kc_tiles, W_stride = 7u * C_in;
    const bool a_al = ((C_in & 3u) == 0u) && (((unsigned long long)A_padded & 15u) == 0u);
    const bool b_al = ((C_in & 7u) == 0u) && (((unsigned long long)W_ckc & 15u) == 0u);

    auto load_ct = [&](u32 st, u32 ti) {
        const u32 j = ti / kc_tiles, kc = (ti % kc_tiles) * BK, tap = j * dilation;
        constexpr u32 AF4 = (u32)BM * 8u;
        #pragma unroll
        for (u32 idx = tid; idx < AF4; idx += NT) {
            const u32 r = idx >> 3u, c4 = (idx & 7u) << 2u, gm = bm + r, gk = kc + c4;
            if (a_al && gm < T) {
                const float4 fv = *reinterpret_cast<const float4*>(A_padded + (unsigned long long)(gm + tap) * C_in + gk);
                uint2 hi_u, lo_u;
                dac_split_f4_dual_h2(fv, hi_u, lo_u);
                *reinterpret_cast<uint2*>(&sA_hi[st][r][c4]) = hi_u;
                *reinterpret_cast<uint2*>(&sA_lo[st][r][c4]) = lo_u;
            } else {
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    dac_half_t hi, lo;
                    dac_split_f32_dual_f16((gm < T) ? A_padded[(unsigned long long)(gm + tap) * C_in + gk + c] : 0.0f, hi, lo);
                    sA_hi[st][r][c4 + c] = hi;
                    sA_lo[st][r][c4 + c] = lo;
                }
            }
        }
        constexpr u32 BU4 = (u32)BN * 4u;
        #pragma unroll
        for (u32 idx = tid; idx < BU4; idx += NT) {
            const u32 r = idx >> 2u, c8 = (idx & 3u) << 3u, gn = bn + r, gk = kc + c8;
            if (b_al && gn < C_out) {
                *reinterpret_cast<uint4*>(&sB[st][r][c8]) = __ldg(reinterpret_cast<const uint4*>(
                    W_ckc + (unsigned long long)gn * W_stride + (unsigned long long)j * C_in + gk));
            } else {
                #pragma unroll
                for (u32 c = 0u; c < 8u; ++c) {
                    sB[st][r][c8 + c] = (gn < C_out)
                        ? W_ckc[(unsigned long long)gn * W_stride + (unsigned long long)j * C_in + gk + c]
                        : (dac_half_t)0;
                }
            }
        }
    };

    if (total_tiles == 0u) return;
    load_ct(0u, 0u);
    __syncthreads();
    for (u32 kt = 0u; kt < total_tiles; ++kt) {
        const u32 cur = kt & 1u, nxt = cur ^ 1u;
        if (kt + 1u < total_tiles) load_ct(nxt, kt + 1u);
        #pragma unroll
        for (u32 kk = 0u; kk < BK; kk += 8u) {
            u32 a0h, a1h, a0l, a1l;
            dac_ldmatrix_x2(a0h, a1h, dac_cvta_to_shared_u32(&sA_hi[cur][warp_m + (lane & 15u)][kk]));
            dac_ldmatrix_x2(a0l, a1l, dac_cvta_to_shared_u32(&sA_lo[cur][warp_m + (lane & 15u)][kk]));
            if (WN == 2u) {
                u32 b0, b1;
                dac_ldmatrix_x2(b0, b1, dac_cvta_to_shared_u32(&sB[cur][warp_n + (lane & 15u)][kk]));
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0h, a1h, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0h, a1h, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0l, a1l, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0l, a1l, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
            } else {
                u32 b0, b1, b2, b3;
                dac_ldmatrix_x4(b0, b1, b2, b3, dac_cvta_to_shared_u32(&sB[cur][warp_n + lane][kk]));
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0h, a1h, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0h, a1h, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                dac_mma_m16n8k8_f32_f16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0h, a1h, b2, acc[2][0], acc[2][1], acc[2][2], acc[2][3]);
                dac_mma_m16n8k8_f32_f16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0h, a1h, b3, acc[3][0], acc[3][1], acc[3][2], acc[3][3]);
                dac_mma_m16n8k8_f32_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0l, a1l, b0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                dac_mma_m16n8k8_f32_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0l, a1l, b1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                dac_mma_m16n8k8_f32_f16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0l, a1l, b2, acc[2][0], acc[2][1], acc[2][2], acc[2][3]);
                dac_mma_m16n8k8_f32_f16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0l, a1l, b3, acc[3][0], acc[3][1], acc[3][2], acc[3][3]);
            }
        }
        __syncthreads();
    }

    const u32 r0 = bm + warp_m + gid, r1 = r0 + 8u;
    #pragma unroll
    for (u32 i = 0u; i < WN; ++i) {
        const u32 c0 = bn + warp_n + i * 8u + (tid_g << 1u), c1 = c0 + 1u;
        if (c0 >= C_out) continue;
        const float b0 = (bias != nullptr) ? __ldg(bias + c0) : 0.0f;
        const float b1 = (bias != nullptr && c1 < C_out) ? __ldg(bias + c1) : 0.0f;
        if (r0 < T) {
            C_out_buf[(unsigned long long)r0 * C_out + c0] = acc[i][0] + b0;
            if (c1 < C_out) C_out_buf[(unsigned long long)r0 * C_out + c1] = acc[i][1] + b1;
        }
        if (r1 < T) {
            C_out_buf[(unsigned long long)r1 * C_out + c0] = acc[i][2] + b0;
            if (c1 < C_out) C_out_buf[(unsigned long long)r1 * C_out + c1] = acc[i][3] + b1;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2)
void orbiq_enc_conv1d_k7_bm16_bn64(
    const float* A, const dac_half_t* W, const float* b, float* C, u32 T, u32 Ci, u32 Co, u32 d
) {
    enc_conv1d_k7_dual_impl<16, 64>(A, W, b, C, T, Ci, Co, d);
}

extern "C" __global__ __launch_bounds__(256, 1)
void orbiq_enc_conv1d_k7_bm64_bn64(
    const float* A, const dac_half_t* W, const float* b, float* C, u32 T, u32 Ci, u32 Co, u32 d
) {
    enc_conv1d_k7_dual_impl<64, 64>(A, W, b, C, T, Ci, Co, d);
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_enc_rvq_in_proj_f32(
    const float* __restrict__ res_Tx1024,
    const dac_half_t* __restrict__ in_w_8x1024,
    const float* __restrict__ in_b_8,
    float* __restrict__ ze_Tx8,
    u32 T_frames
) {
    const u32 t = blockIdx.x;
    if (t >= T_frames) return;
    const u32 d = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    if (d >= 8u) return;
    const float*      rr = res_Tx1024 + (unsigned long long)t * 1024u;
    const dac_half_t* wr = in_w_8x1024 + (unsigned long long)d * 1024u;
    float acc = 0.0f;
    for (u32 k = lane * 8u; k < 1024u; k += 256u) {
        const float4 r0 = *reinterpret_cast<const float4*>(rr + k);
        const float4 r1 = *reinterpret_cast<const float4*>(rr + k + 4u);
        const uint4  wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
        float wf[8];
        dac_h2_to_f2(wv.x, wf[0], wf[1]);
        dac_h2_to_f2(wv.y, wf[2], wf[3]);
        dac_h2_to_f2(wv.z, wf[4], wf[5]);
        dac_h2_to_f2(wv.w, wf[6], wf[7]);
        acc = fmaf(r0.x, wf[0], acc); acc = fmaf(r0.y, wf[1], acc);
        acc = fmaf(r0.z, wf[2], acc); acc = fmaf(r0.w, wf[3], acc);
        acc = fmaf(r1.x, wf[4], acc); acc = fmaf(r1.y, wf[5], acc);
        acc = fmaf(r1.z, wf[6], acc); acc = fmaf(r1.w, wf[7], acc);
    }
    acc = dac_warp_reduce_sum(acc);
    if (lane == 0u) ze_Tx8[(unsigned long long)t * 8u + d] = acc + __ldg(in_b_8 + d);
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_enc_rvq_argmin_f32(
    const float* __restrict__ ze_Tx8,
    const dac_half_t* __restrict__ cb_Vx8,
    i32* __restrict__ out_codes_Tx10,
    u32 T_frames, u32 q_idx, u32 V
) {
    __shared__ float s_e[8];
    __shared__ float s_esq;
    __shared__ float s_wd[8];
    __shared__ i32   s_wi[8];
    const u32 t = blockIdx.x;
    if (t >= T_frames) return;
    const u32 tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        const float* ze = ze_Tx8 + (unsigned long long)t * 8u;
        float sq = 0.0f;
        for (u32 d = 0u; d < 8u; ++d) sq = fmaf(ze[d], ze[d], sq);
        const float inv_n = 1.0f / fmaxf(sqrtf(sq), 1e-12f);
        float esq = 0.0f;
        for (u32 d = 0u; d < 8u; ++d) {
            const float en = ze[d] * inv_n;
            s_e[d] = en;
            esq = fmaf(en, en, esq);
        }
        s_esq = esq;
    }
    __syncthreads();
    const float e0 = s_e[0], e1 = s_e[1], e2 = s_e[2], e3 = s_e[3];
    const float e4 = s_e[4], e5 = s_e[5], e6 = s_e[6], e7 = s_e[7], esq = s_esq;
    float best_dist = 1e38f;
    i32   best_k    = 0;
    for (u32 k = tid; k < V; k += 256u) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(cb_Vx8 + (unsigned long long)k * 8u));
        float c0, c1, c2, c3, c4, c5, c6, c7;
        dac_h2_to_f2(wv.x, c0, c1);
        dac_h2_to_f2(wv.y, c2, c3);
        dac_h2_to_f2(wv.z, c4, c5);
        dac_h2_to_f2(wv.w, c6, c7);
        const float csq = c0*c0 + c1*c1 + c2*c2 + c3*c3 + c4*c4 + c5*c5 + c6*c6 + c7*c7;
        const float inv_cn = 1.0f / fmaxf(sqrtf(csq), 1e-12f);
        const float n0 = c0*inv_cn, n1 = c1*inv_cn, n2 = c2*inv_cn, n3 = c3*inv_cn;
        const float n4 = c4*inv_cn, n5 = c5*inv_cn, n6 = c6*inv_cn, n7 = c7*inv_cn;
        const float cn_sq = n0*n0 + n1*n1 + n2*n2 + n3*n3 + n4*n4 + n5*n5 + n6*n6 + n7*n7;
        const float dot = e0*n0 + e1*n1 + e2*n2 + e3*n3 + e4*n4 + e5*n5 + e6*n6 + e7*n7;
        const float dist = (esq - 2.0f * dot) + cn_sq;
        const i32 ki = (i32)k;
        if (dist < best_dist || (dist == best_dist && ki < best_k)) {
            best_dist = dist;
            best_k = ki;
        }
    }
    float neg_d = -best_dist;
    dac_warp_reduce_argmax(neg_d, best_k);
    if (lane == 0u) {
        s_wd[wid] = -neg_d;
        s_wi[wid] = best_k;
    }
    __syncthreads();
    if (wid == 0u) {
        float wd = (lane < 8u) ? -s_wd[lane] : -1e38f;
        i32   wi = (lane < 8u) ? s_wi[lane] : 0;
        dac_warp_reduce_argmax(wd, wi);
        if (lane == 0u) out_codes_Tx10[(unsigned long long)t * 10u + q_idx] = wi;
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void orbiq_enc_rvq_out_proj_sub_f32(
    const i32* __restrict__ out_codes_Tx10,
    const dac_half_t* __restrict__ cb_Vx8,
    const dac_half_t* __restrict__ out_w_1024x8,
    const float* __restrict__ out_b_1024,
    float* __restrict__ residual_Tx1024,
    u32 T_frames, u32 q_idx
) {
    __shared__ float s_zq[8];
    const u32 t = blockIdx.y;
    if (t >= T_frames) return;
    const u32 tid = threadIdx.x;
    if (tid < 8u) {
        const i32 code = out_codes_Tx10[(unsigned long long)t * 10u + q_idx];
        s_zq[tid] = dac_h2f(__ldg(cb_Vx8 + (unsigned long long)code * 8u + tid));
    }
    __syncthreads();
    const u32 c = blockIdx.x * blockDim.x + tid;
    if (c >= 1024u) return;
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(out_w_1024x8 + (unsigned long long)c * 8u));
    float wf[8];
    dac_h2_to_f2(wv.x, wf[0], wf[1]);
    dac_h2_to_f2(wv.y, wf[2], wf[3]);
    dac_h2_to_f2(wv.z, wf[4], wf[5]);
    dac_h2_to_f2(wv.w, wf[6], wf[7]);
    float zq = __ldg(out_b_1024 + c);
    #pragma unroll
    for (u32 d = 0u; d < 8u; ++d) {
        zq = fmaf(s_zq[d], wf[d], zq);
    }
    residual_Tx1024[(unsigned long long)t * 1024u + c] -= zq;
}
