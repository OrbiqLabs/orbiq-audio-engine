// Orbiq Engine — Layer 2 Paged GQA Decode + Causal FlashAttention Prefill Kernels
// Supports head_dim <= 256 (Drama-3: 256), n_q=16, n_kv=2, qk_norm, attn_output_gate,
// partial RoPE (0.25, theta=1e7), and paged FP16 KV cache (page_size=16).
// 100% header-free CUDA (only `common.cuh` + inline PTX), fast_math = false, loc = 0 B.

#include "common.cuh"

static __device__ __forceinline__ float attn_read_gate(
    const float* __restrict__ q_and_gate,
    u32 tok,
    u32 hq,
    u32 d,
    u32 n_q,
    u32 head_dim,
    u32 q_row_stride,
    i32 gate_mode
) {
    const unsigned long long row_off = (unsigned long long)tok * q_row_stride;
    if (gate_mode == 1) {
        // Backbone interleaved per-head: [n_q, 2, head_dim]
        return q_and_gate[row_off + (unsigned long long)hq * (2u * head_dim) + head_dim + d];
    }
    // Planar [Q (n_q*head_dim), Gate (n_q*head_dim), ...]
    return q_and_gate[row_off + ((unsigned long long)n_q + hq) * head_dim + d];
}

// =============================================================================
// 1. Fused QK-Norm + Partial RoPE + Paged FP16 KV Append
//    Grid: (n_q + n_kv, n_tokens), Block: 32 (1 warp per head-token).
//    kv_pages layout: [num_pages, 2 (K=0, V=1), n_kv, page_size, head_dim] u16.
// =============================================================================
extern "C" __global__ __launch_bounds__(32, 8)
void orbiq_attn_qknorm_rope_paged_append_f32(
    const float* __restrict__ q_and_gate,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const void* __restrict__ q_norm_w,
    const void* __restrict__ k_norm_w,
    u16* __restrict__ kv_pages,
    const i32* __restrict__ block_table,
    const i32* __restrict__ seq_lens_or_null,
    float* __restrict__ q_rot_out,
    u32 n_tokens,
    u32 start_pos,
    u32 max_pages_per_seq,
    u32 page_size,
    u32 n_q,
    u32 n_kv,
    u32 head_dim,
    u32 rot_dim,
    u32 q_row_stride,
    u32 kv_row_stride,
    float rope_theta,
    float eps,
    i32 gate_mode,
    i32 interleaved,
    i32 zero_centered,
    i32 norm_w_is_f32,
    i32 is_batched_decode,
    const i32* __restrict__ slot_ids_or_null
) {
    const u32 g   = blockIdx.x;
    const u32 tok = blockIdx.y;
    if (tok >= n_tokens || g >= (n_q + n_kv) || head_dim == 0u || head_dim > 256u) return;

    const u32 lane = threadIdx.x & 31u;
    const bool is_k = (g >= n_q);

    i32 slot = (i32)tok;
    if (is_batched_decode != 0 && slot_ids_or_null != nullptr) {
        slot = slot_ids_or_null[tok];
        if (slot < 0) {
            if (!is_k && q_rot_out != nullptr) {
                float* q_dst = q_rot_out + ((unsigned long long)tok * n_q + g) * head_dim;
                for (u32 d = lane; d < head_dim; d += 32u) q_dst[d] = 0.0f;
            }
            return;
        }
    }

    const i32 pos = (is_batched_decode != 0)
        ? (seq_lens_or_null[tok] - 1)
        : ((i32)start_pos + (i32)tok);
    if (pos < 0) {
        if (!is_k && q_rot_out != nullptr) {
            float* q_dst = q_rot_out + ((unsigned long long)tok * n_q + g) * head_dim;
            for (u32 d = lane; d < head_dim; d += 32u) q_dst[d] = 0.0f;
        }
        return;
    }

    __shared__ float s[256];

    if (!is_k) {
        const u32 hq = g;
        const unsigned long long row_off = (unsigned long long)tok * q_row_stride;
        const unsigned long long q_off = (gate_mode == 1)
            ? (row_off + (unsigned long long)hq * (2u * head_dim))
            : (row_off + (unsigned long long)hq * head_dim);
        for (u32 d = lane; d < head_dim; d += 32u) s[d] = q_and_gate[q_off + d];
    } else {
        const u32 hk = g - n_q;
        const unsigned long long k_off = (unsigned long long)tok * kv_row_stride + (unsigned long long)hk * head_dim;
        for (u32 d = lane; d < head_dim; d += 32u) s[d] = k_in[k_off + d];
    }
    __syncwarp();

    const void* nw = is_k ? k_norm_w : q_norm_w;
    if (nw != nullptr) {
        float sq = 0.0f;
        for (u32 d = lane; d < head_dim; d += 32u) {
            const float v = s[d];
            sq = fmaf(v, v, sq);
        }
        sq = warp_reduce_sum_f32(sq);
        const float inv_rms = rsqrtf(sq / (float)head_dim + eps);
        for (u32 d = lane; d < head_dim; d += 32u) {
            float w = read_weight_f32(nw, d, norm_w_is_f32);
            if (zero_centered != 0) w += 1.0f;
            s[d] = s[d] * inv_rms * w;
        }
        __syncwarp();
    }

    const u32 half_r = rot_dim >> 1u;
    if (half_r > 0u) {
        const float log_theta = logf(rope_theta);
        for (u32 i = lane; i < half_r; i += 32u) {
            const float inv_freq = expf(-((float)(2u * i) / (float)rot_dim) * log_theta);
            float sn = 0.0f, cs = 1.0f;
            sincos_f64_to_f32((double)pos * (double)inv_freq, sn, cs);
            const u32 i0 = (interleaved != 0) ? (2u * i) : i;
            const u32 i1 = (interleaved != 0) ? (2u * i + 1u) : (i + half_r);
            const float a = s[i0];
            const float b = s[i1];
            s[i0] = fmaf(a, cs, -b * sn);
            s[i1] = fmaf(a, sn,  b * cs);
        }
        __syncwarp();
    }

    if (!is_k) {
        const u32 hq = g;
        float* q_dst = q_rot_out + ((unsigned long long)tok * n_q + hq) * head_dim;
        for (u32 d = lane; d < head_dim; d += 32u) q_dst[d] = s[d];
    } else {
        const u32 hk = g - n_q;
        const i32* bt_row = (is_batched_decode != 0)
            ? (block_table + (unsigned long long)(u32)slot * max_pages_per_seq)
            : block_table;
        const u32 logical_page = (u32)pos / page_size;
        const u32 slot_in_page = (u32)pos - logical_page * page_size;
        const u32 phys_page    = (u32)bt_row[logical_page];

        const unsigned long long k_page_off =
            ((((unsigned long long)phys_page * 2u + 0u) * n_kv + hk) * page_size + slot_in_page) * head_dim;
        const unsigned long long v_page_off =
            ((((unsigned long long)phys_page * 2u + 1u) * n_kv + hk) * page_size + slot_in_page) * head_dim;
        const unsigned long long v_src_off =
            (unsigned long long)tok * kv_row_stride + (unsigned long long)hk * head_dim;

        for (u32 d = lane; d < head_dim; d += 32u) {
            kv_pages[k_page_off + d] = f32_to_fp16(s[d]);
            kv_pages[v_page_off + d] = f32_to_fp16(v_in[v_src_off + d]);
        }
    }
}

// Shared worker for Paged GQA attention over KV range [t_start, t_end).
// Stores unnormalized warp-merged numerator out_o_val (for tid < head_dim), out_m_all, out_l_all.
static __device__ __forceinline__ void attn_paged_gqa_range_reduce(
    const float* __restrict__ q_rot,
    const u16* __restrict__ kv_pages,
    const i32* __restrict__ bt_row,
    unsigned long long qo_off,
    u32 hk,
    u32 t_start,
    u32 t_end,
    u32 page_size,
    u32 n_kv,
    u32 head_dim,
    float attn_scale,
    float s_warp_o[8][256],
    float s_m[8],
    float s_l[8],
    float& out_m_all,
    float& out_l_all,
    float& out_o_val
) {
    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;

    float m_w = -1e38f;
    float l_w = 0.0f;

    if (head_dim == 256u) {
        // Pure register Q (8 floats/lane) + O (8 floats/lane) + coalesced uint4 KV loads!
        const float4* q4 = reinterpret_cast<const float4*>(q_rot + qo_off);
        const float4 qa = __ldg(q4 + lane * 2u + 0u);
        const float4 qb = __ldg(q4 + lane * 2u + 1u);
        const float q0 = qa.x, q1 = qa.y, q2 = qa.z, q3 = qa.w;
        const float q4v = qb.x, q5 = qb.y, q6 = qb.z, q7 = qb.w;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

        const u32 kv_page_stride_u4 = (u32)((unsigned long long)n_kv * page_size * 32u);
        const u32 kv_head_off_u4    = hk * page_size * 32u;
        const uint4* kv_u4 = reinterpret_cast<const uint4*>(kv_pages);

        for (u32 t = t_start + wid; t < t_end; t += 8u) {
            const u32 lp = t / page_size;
            const u32 sp = t - lp * page_size;
            const u32 pp = (u32)bt_row[lp];

            const unsigned long long k_u4_off =
                ((unsigned long long)pp * 2u + 0u) * kv_page_stride_u4 + kv_head_off_u4 + sp * 32u + lane;
            const unsigned long long v_u4_off =
                ((unsigned long long)pp * 2u + 1u) * kv_page_stride_u4 + kv_head_off_u4 + sp * 32u + lane;

            const uint4 kv = __ldg(kv_u4 + k_u4_off);
            float dot = fmaf(q0, fp16_to_f32((u16)(kv.x & 0xFFFFu)), 0.0f);
            dot = fmaf(q1, fp16_to_f32((u16)(kv.x >> 16u)),    dot);
            dot = fmaf(q2, fp16_to_f32((u16)(kv.y & 0xFFFFu)), dot);
            dot = fmaf(q3, fp16_to_f32((u16)(kv.y >> 16u)),    dot);
            dot = fmaf(q4v,fp16_to_f32((u16)(kv.z & 0xFFFFu)), dot);
            dot = fmaf(q5, fp16_to_f32((u16)(kv.z >> 16u)),    dot);
            dot = fmaf(q6, fp16_to_f32((u16)(kv.w & 0xFFFFu)), dot);
            dot = fmaf(q7, fp16_to_f32((u16)(kv.w >> 16u)),    dot);
            dot = warp_reduce_sum_f32(dot) * attn_scale;

            const uint4 vv = __ldg(kv_u4 + v_u4_off);
            const float m_new   = fmaxf(m_w, dot);
            const float exp_old = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p       = expf(dot - m_new);
            o0 = fmaf(o0, exp_old, p * fp16_to_f32((u16)(vv.x & 0xFFFFu)));
            o1 = fmaf(o1, exp_old, p * fp16_to_f32((u16)(vv.x >> 16u)));
            o2 = fmaf(o2, exp_old, p * fp16_to_f32((u16)(vv.y & 0xFFFFu)));
            o3 = fmaf(o3, exp_old, p * fp16_to_f32((u16)(vv.y >> 16u)));
            o4 = fmaf(o4, exp_old, p * fp16_to_f32((u16)(vv.z & 0xFFFFu)));
            o5 = fmaf(o5, exp_old, p * fp16_to_f32((u16)(vv.z >> 16u)));
            o6 = fmaf(o6, exp_old, p * fp16_to_f32((u16)(vv.w & 0xFFFFu)));
            o7 = fmaf(o7, exp_old, p * fp16_to_f32((u16)(vv.w >> 16u)));
            m_w = m_new;
            l_w = fmaf(l_w, exp_old, p);
        }

        const u32 d0 = lane << 3u;
        s_warp_o[wid][d0 + 0u] = o0; s_warp_o[wid][d0 + 1u] = o1;
        s_warp_o[wid][d0 + 2u] = o2; s_warp_o[wid][d0 + 3u] = o3;
        s_warp_o[wid][d0 + 4u] = o4; s_warp_o[wid][d0 + 5u] = o5;
        s_warp_o[wid][d0 + 6u] = o6; s_warp_o[wid][d0 + 7u] = o7;
    } else {
        for (u32 w = 0u; w < 8u; ++w) {
            if (tid < head_dim) s_warp_o[w][tid] = 0.0f;
        }
        __syncthreads();
        for (u32 t = t_start + wid; t < t_end; t += 8u) {
            const u32 lp = t / page_size;
            const u32 sp = t - lp * page_size;
            const u32 pp = (u32)bt_row[lp];

            const unsigned long long k_off =
                ((((unsigned long long)pp * 2u + 0u) * n_kv + hk) * page_size + sp) * head_dim;
            const unsigned long long v_off =
                ((((unsigned long long)pp * 2u + 1u) * n_kv + hk) * page_size + sp) * head_dim;

            float dot = 0.0f;
            for (u32 d = lane; d < head_dim; d += 32u) {
                dot = fmaf(__ldg(q_rot + qo_off + d), fp16_to_f32(__ldg(kv_pages + k_off + d)), dot);
            }
            dot = warp_reduce_sum_f32(dot) * attn_scale;

            const float m_new   = fmaxf(m_w, dot);
            const float exp_old = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p       = expf(dot - m_new);
            for (u32 d = lane; d < head_dim; d += 32u) {
                s_warp_o[wid][d] = fmaf(s_warp_o[wid][d], exp_old, p * fp16_to_f32(__ldg(kv_pages + v_off + d)));
            }
            m_w = m_new;
            l_w = fmaf(l_w, exp_old, p);
        }
    }

    if (lane == 0u) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    __syncthreads();

    float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    m_all = fmaxf(m_all, fmaxf(fmaxf(s_m[4], s_m[5]), fmaxf(s_m[6], s_m[7])));
    const float a0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_all) : 0.0f;
    const float a1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_all) : 0.0f;
    const float a2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_all) : 0.0f;
    const float a3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_all) : 0.0f;
    const float a4 = (s_l[4] > 0.0f) ? expf(s_m[4] - m_all) : 0.0f;
    const float a5 = (s_l[5] > 0.0f) ? expf(s_m[5] - m_all) : 0.0f;
    const float a6 = (s_l[6] > 0.0f) ? expf(s_m[6] - m_all) : 0.0f;
    const float a7 = (s_l[7] > 0.0f) ? expf(s_m[7] - m_all) : 0.0f;
    const float l_all = ((s_l[0] * a0 + s_l[1] * a1) + (s_l[2] * a2 + s_l[3] * a3))
                      + ((s_l[4] * a4 + s_l[5] * a5) + (s_l[6] * a6 + s_l[7] * a7));
    out_m_all = m_all;
    out_l_all = l_all;
    if (tid < head_dim) {
        const float sum_lo = (s_warp_o[0][tid] * a0 + s_warp_o[1][tid] * a1)
                           + (s_warp_o[2][tid] * a2 + s_warp_o[3][tid] * a3);
        const float sum_hi = (s_warp_o[4][tid] * a4 + s_warp_o[5][tid] * a5)
                           + (s_warp_o[6][tid] * a6 + s_warp_o[7][tid] * a7);
        out_o_val = sum_lo + sum_hi;
    } else {
        out_o_val = 0.0f;
    }
}

// =============================================================================
// 2. Paged GQA Decode + Fused Sigmoid Output Gate
//    Grid: (n_q, batch), Block: 256 (8 warps). Device-scalar seq_lens -> CUDA Graph safe!
//    Fast head_dim==256 path keeps Q/O 100% in registers + vectorized `__ldg(uint4)` KV loads
//    (zero SMEM inside token loop, 87.5% L2 cache reuse across 8:1 GQA heads).
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void orbiq_paged_gqa_decode_f32(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_and_gate,
    const u16* __restrict__ kv_pages,
    const i32* __restrict__ block_table,
    const i32* __restrict__ seq_lens,
    float* __restrict__ out_f32,
    u32 batch,
    u32 max_pages_per_seq,
    u32 page_size,
    u32 n_q,
    u32 n_kv,
    u32 head_dim,
    u32 q_row_stride,
    float attn_scale,
    i32 gate_mode,
    const i32* __restrict__ slot_ids_or_null
) {
    const u32 hq = blockIdx.x;
    const u32 b  = blockIdx.y;
    if (b >= batch || hq >= n_q || head_dim == 0u || head_dim > 256u) return;

    const u32 tid = threadIdx.x;
    const u32 hk  = hq / (n_q / n_kv);
    const unsigned long long qo_off = ((unsigned long long)b * n_q + hq) * head_dim;
    const i32 slot = (slot_ids_or_null != nullptr) ? slot_ids_or_null[b] : (i32)b;
    if (slot < 0) {
        if (tid < head_dim) out_f32[qo_off + tid] = 0.0f;
        return;
    }

    const i32 total_len = seq_lens[b];
    if (total_len <= 0) {
        if (tid < head_dim) out_f32[qo_off + tid] = 0.0f;
        return;
    }

    __shared__ float s_warp_o[8][256];
    __shared__ float s_m[8];
    __shared__ float s_l[8];

    const i32* bt_row = block_table + (unsigned long long)(u32)slot * max_pages_per_seq;
    float m_all = -1e38f, l_all = 0.0f, o_val = 0.0f;
    attn_paged_gqa_range_reduce(
        q_rot, kv_pages, bt_row, qo_off, hk, 0u, (u32)total_len,
        page_size, n_kv, head_dim, attn_scale,
        s_warp_o, s_m, s_l, m_all, l_all, o_val);

    if (tid < head_dim) {
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float val = o_val * inv_l;
        if (gate_mode != 0) {
            const float g_in = attn_read_gate(q_and_gate, b, hq, tid, n_q, head_dim, q_row_stride, gate_mode);
            val *= 1.0f / (1.0f + expf(-g_in));
        }
        out_f32[qo_off + tid] = val;
    }
}

// =============================================================================
// 2b. FlashDecoding Split-K Paged GQA Decode (scales across all SMs at batch==1)
//     Split kernel: Grid: (n_q, n_splits, batch), Block: 256.
//     Reduce kernel: Grid: (n_q, batch, 1), Block: 256.
// =============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void orbiq_paged_gqa_decode_splitk_f32(
    const float* __restrict__ q_rot,
    const u16* __restrict__ kv_pages,
    const i32* __restrict__ block_table,
    const i32* __restrict__ seq_lens,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    u32 batch,
    u32 n_splits,
    u32 max_pages_per_seq,
    u32 page_size,
    u32 n_q,
    u32 n_kv,
    u32 head_dim,
    float attn_scale,
    const i32* __restrict__ slot_ids_or_null
) {
    const u32 hq = blockIdx.x;
    const u32 s  = blockIdx.y;
    const u32 b  = blockIdx.z;
    if (b >= batch || hq >= n_q || s >= n_splits || head_dim == 0u || head_dim > 256u) return;

    const u32 tid = threadIdx.x;
    const u32 hk  = hq / (n_q / n_kv);
    const unsigned long long qo_off = ((unsigned long long)b * n_q + hq) * head_dim;
    const unsigned long long sp_idx = ((unsigned long long)b * n_q + hq) * n_splits + s;
    const unsigned long long sp_o_off = sp_idx * head_dim;

    const i32 slot = (slot_ids_or_null != nullptr) ? slot_ids_or_null[b] : (i32)b;
    if (slot < 0) {
        if (tid < head_dim) part_o[sp_o_off + tid] = 0.0f;
        if (tid == 0u) {
            part_ml[sp_idx * 2u + 0u] = -1e38f;
            part_ml[sp_idx * 2u + 1u] = 0.0f;
        }
        return;
    }

    const i32 total_len = seq_lens[b];
    if (total_len <= 0) {
        if (tid < head_dim) part_o[sp_o_off + tid] = 0.0f;
        if (tid == 0u) {
            part_ml[sp_idx * 2u + 0u] = -1e38f;
            part_ml[sp_idx * 2u + 1u] = 0.0f;
        }
        return;
    }

    const u32 ulen = (u32)total_len;
    const u32 split_len = (ulen + n_splits - 1u) / n_splits;
    const u32 t_start = s * split_len;
    const u32 t_end   = ((t_start + split_len) < ulen) ? (t_start + split_len) : ulen;

    if (t_start >= ulen) {
        if (tid < head_dim) part_o[sp_o_off + tid] = 0.0f;
        if (tid == 0u) {
            part_ml[sp_idx * 2u + 0u] = -1e38f;
            part_ml[sp_idx * 2u + 1u] = 0.0f;
        }
        return;
    }

    __shared__ float s_warp_o[8][256];
    __shared__ float s_m[8];
    __shared__ float s_l[8];

    const i32* bt_row = block_table + (unsigned long long)(u32)slot * max_pages_per_seq;
    float m_all = -1e38f, l_all = 0.0f, o_val = 0.0f;
    attn_paged_gqa_range_reduce(
        q_rot, kv_pages, bt_row, qo_off, hk, t_start, t_end,
        page_size, n_kv, head_dim, attn_scale,
        s_warp_o, s_m, s_l, m_all, l_all, o_val);

    if (tid < head_dim) {
        part_o[sp_o_off + tid] = (l_all > 0.0f) ? o_val : 0.0f;
    }
    if (tid == 0u) {
        part_ml[sp_idx * 2u + 0u] = m_all;
        part_ml[sp_idx * 2u + 1u] = l_all;
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void orbiq_paged_gqa_splitk_reduce_f32(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ q_and_gate,
    float* __restrict__ out_f32,
    u32 batch,
    u32 n_splits,
    u32 n_q,
    u32 head_dim,
    u32 q_row_stride,
    i32 gate_mode,
    const i32* __restrict__ slot_ids_or_null
) {
    const u32 hq = blockIdx.x;
    const u32 b  = blockIdx.y;
    if (b >= batch || hq >= n_q || n_splits == 0u || n_splits > 32u || head_dim == 0u || head_dim > 256u) return;

    const u32 tid = threadIdx.x;
    const i32 slot = (slot_ids_or_null != nullptr) ? slot_ids_or_null[b] : (i32)b;
    if (slot < 0) {
        if (tid < head_dim) {
            const unsigned long long qo_off = ((unsigned long long)b * n_q + hq) * head_dim;
            out_f32[qo_off + tid] = 0.0f;
        }
        return;
    }
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_a[32];
    __shared__ float s_inv_l;

    const unsigned long long head_sp_base = ((unsigned long long)b * n_q + hq) * n_splits;
    if (tid < n_splits) {
        s_m[tid] = part_ml[(head_sp_base + tid) * 2u + 0u];
        s_l[tid] = part_ml[(head_sp_base + tid) * 2u + 1u];
    }
    __syncthreads();

    if (tid == 0u) {
        float m_all = -1e38f;
        for (u32 s = 0u; s < n_splits; ++s) {
            if (s_l[s] > 0.0f) m_all = fmaxf(m_all, s_m[s]);
        }
        float l_all = 0.0f;
        for (u32 s = 0u; s < n_splits; ++s) {
            const float a = (s_l[s] > 0.0f) ? expf(s_m[s] - m_all) : 0.0f;
            s_a[s] = a;
            l_all = fmaf(s_l[s], a, l_all);
        }
        s_inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    }
    __syncthreads();

    if (tid < head_dim) {
        const float inv_l = s_inv_l;
        float acc = 0.0f;
        if (inv_l > 0.0f) {
            for (u32 s = 0u; s < n_splits; ++s) {
                const float a = s_a[s];
                if (a > 0.0f) {
                    acc = fmaf(part_o[(head_sp_base + s) * head_dim + tid], a, acc);
                }
            }
        }
        float val = acc * inv_l;
        if (gate_mode != 0) {
            const float g_in = attn_read_gate(q_and_gate, b, hq, tid, n_q, head_dim, q_row_stride, gate_mode);
            val *= 1.0f / (1.0f + expf(-g_in));
        }
        const unsigned long long qo_off = ((unsigned long long)b * n_q + hq) * head_dim;
        out_f32[qo_off + tid] = val;
    }
}

// =============================================================================
// 3. Tiled Causal FlashAttention Prefill over Paged FP16 KV Cache
//    Br = 8 query rows/block (4 warps x 2 rows/warp), Bc = 16 KV rows/tile.
//    24 KB SMEM, pure scalar register accumulators (o0_0..o0_7, o1_0..o1_7) -> loc = 0 B.
//    Grid: (n_q, ceil(seq_len / 8)), Block: 128.
// =============================================================================
static __device__ __forceinline__ void flash_row_step(
    const float* s_q_row,
    const u16* s_k_row,
    const u16* s_v_row,
    u32 lane,
    u32 head_dim,
    float attn_scale,
    float& m_i,
    float& l_i,
    float& o0, float& o1, float& o2, float& o3,
    float& o4, float& o5, float& o6, float& o7
) {
    float dot = 0.0f;
    if (lane +   0u < head_dim) dot = fmaf(s_q_row[lane +   0u], fp16_to_f32(s_k_row[lane +   0u]), dot);
    if (lane +  32u < head_dim) dot = fmaf(s_q_row[lane +  32u], fp16_to_f32(s_k_row[lane +  32u]), dot);
    if (lane +  64u < head_dim) dot = fmaf(s_q_row[lane +  64u], fp16_to_f32(s_k_row[lane +  64u]), dot);
    if (lane +  96u < head_dim) dot = fmaf(s_q_row[lane +  96u], fp16_to_f32(s_k_row[lane +  96u]), dot);
    if (lane + 128u < head_dim) dot = fmaf(s_q_row[lane + 128u], fp16_to_f32(s_k_row[lane + 128u]), dot);
    if (lane + 160u < head_dim) dot = fmaf(s_q_row[lane + 160u], fp16_to_f32(s_k_row[lane + 160u]), dot);
    if (lane + 192u < head_dim) dot = fmaf(s_q_row[lane + 192u], fp16_to_f32(s_k_row[lane + 192u]), dot);
    if (lane + 224u < head_dim) dot = fmaf(s_q_row[lane + 224u], fp16_to_f32(s_k_row[lane + 224u]), dot);
    dot = warp_reduce_sum_f32(dot) * attn_scale;

    const float m_new   = fmaxf(m_i, dot);
    const float exp_old = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
    const float p       = expf(dot - m_new);
    if (lane +   0u < head_dim) o0 = fmaf(o0, exp_old, p * fp16_to_f32(s_v_row[lane +   0u]));
    if (lane +  32u < head_dim) o1 = fmaf(o1, exp_old, p * fp16_to_f32(s_v_row[lane +  32u]));
    if (lane +  64u < head_dim) o2 = fmaf(o2, exp_old, p * fp16_to_f32(s_v_row[lane +  64u]));
    if (lane +  96u < head_dim) o3 = fmaf(o3, exp_old, p * fp16_to_f32(s_v_row[lane +  96u]));
    if (lane + 128u < head_dim) o4 = fmaf(o4, exp_old, p * fp16_to_f32(s_v_row[lane + 128u]));
    if (lane + 160u < head_dim) o5 = fmaf(o5, exp_old, p * fp16_to_f32(s_v_row[lane + 160u]));
    if (lane + 192u < head_dim) o6 = fmaf(o6, exp_old, p * fp16_to_f32(s_v_row[lane + 192u]));
    if (lane + 224u < head_dim) o7 = fmaf(o7, exp_old, p * fp16_to_f32(s_v_row[lane + 224u]));
    m_i = m_new;
    l_i = fmaf(l_i, exp_old, p);
}

static __device__ __forceinline__ void flash_row_store(
    float* __restrict__ out_f32,
    const float* __restrict__ q_and_gate,
    u32 q_idx,
    u32 hq,
    u32 n_q,
    u32 head_dim,
    u32 q_row_stride,
    i32 gate_mode,
    u32 lane,
    float inv_l,
    float o0, float o1, float o2, float o3,
    float o4, float o5, float o6, float o7
) {
    const unsigned long long base = ((unsigned long long)q_idx * n_q + hq) * head_dim;
    auto write_elem = [&](u32 d, float o_val) {
        if (d < head_dim) {
            float v = o_val * inv_l;
            if (gate_mode != 0) {
                const float g_in = attn_read_gate(q_and_gate, q_idx, hq, d, n_q, head_dim, q_row_stride, gate_mode);
                v *= 1.0f / (1.0f + expf(-g_in));
            }
            out_f32[base + d] = v;
        }
    };
    write_elem(lane +   0u, o0);
    write_elem(lane +  32u, o1);
    write_elem(lane +  64u, o2);
    write_elem(lane +  96u, o3);
    write_elem(lane + 128u, o4);
    write_elem(lane + 160u, o5);
    write_elem(lane + 192u, o6);
    write_elem(lane + 224u, o7);
}

extern "C" __global__ __launch_bounds__(128, 2)
void orbiq_causal_flash_attn_prefill_f32(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_and_gate,
    const u16* __restrict__ kv_pages,
    const i32* __restrict__ block_table,
    float* __restrict__ out_f32,
    u32 start_pos,
    u32 seq_len,
    u32 page_size,
    u32 n_q,
    u32 n_kv,
    u32 head_dim,
    u32 q_row_stride,
    float attn_scale,
    i32 gate_mode
) {
    const u32 hq = blockIdx.x;
    const u32 q0 = blockIdx.y * 8u;
    if (hq >= n_q || q0 >= seq_len || head_dim == 0u || head_dim > 256u) return;

    const u32 tid  = threadIdx.x;
    const u32 wid  = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 hk   = hq / (n_q / n_kv);

    alignas(16) __shared__ float s_q[8][256];
    alignas(16) __shared__ u16   s_k[16][264];
    alignas(16) __shared__ u16   s_v[16][264];

    // Cooperative load of up to 8 query rows into SMEM (vectorized float4 when aligned).
    if ((head_dim & 3u) == 0u && (((unsigned long long)q_rot) & 15ULL) == 0ULL) {
        const u32 d4_stride = head_dim >> 2u;
        const float4* q4 = reinterpret_cast<const float4*>(q_rot);
        for (u32 idx = tid; idx < 8u * d4_stride; idx += 128u) {
            const u32 r  = idx / d4_stride;
            const u32 d4 = idx - r * d4_stride;
            const u32 qi = q0 + r;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < seq_len) {
                v = __ldg(q4 + ((unsigned long long)qi * n_q + hq) * d4_stride + d4);
            }
            reinterpret_cast<float4*>(s_q[r])[d4] = v;
        }
    } else {
        for (u32 idx = tid; idx < 8u * head_dim; idx += 128u) {
            const u32 r = idx / head_dim;
            const u32 d = idx - r * head_dim;
            const u32 qi = q0 + r;
            s_q[r][d] = (qi < seq_len) ? q_rot[((unsigned long long)qi * n_q + hq) * head_dim + d] : 0.0f;
        }
    }
    __syncthreads();

    const u32 r0 = wid * 2u;
    const u32 r1 = r0 + 1u;
    const u32 qi0 = q0 + r0;
    const u32 qi1 = q0 + r1;
    const bool valid0 = (qi0 < seq_len);
    const bool valid1 = (qi1 < seq_len);
    const u32 qpos0 = start_pos + qi0;
    const u32 qpos1 = start_pos + qi1;

    const u32 last_q = (q0 + 7u < seq_len) ? (q0 + 7u) : (seq_len - 1u);
    const u32 max_kv_len = start_pos + last_q + 1u;

    float m0 = -1e38f, l0 = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m1 = -1e38f, l1 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

    const bool vec_kv = ((head_dim & 7u) == 0u) && ((((unsigned long long)kv_pages) & 15ULL) == 0ULL);

    for (u32 kv0 = 0u; kv0 < max_kv_len; kv0 += 16u) {
        const u32 tile_len = ((max_kv_len - kv0) < 16u) ? (max_kv_len - kv0) : 16u;

        // Cooperative load of 16 KV rows from paged FP16 cache into SMEM.
        if (vec_kv) {
            const u32 d8_stride = head_dim >> 3u;
            const uint4* kv_u4 = reinterpret_cast<const uint4*>(kv_pages);
            const unsigned long long page_u4 = ((unsigned long long)n_kv * page_size) * d8_stride;
            for (u32 idx = tid; idx < tile_len * d8_stride; idx += 128u) {
                const u32 j  = idx / d8_stride;
                const u32 d8 = idx - j * d8_stride;
                const u32 kv_pos = kv0 + j;
                const u32 lp = kv_pos / page_size;
                const u32 sp = kv_pos - lp * page_size;
                const u32 pp = (u32)block_table[lp];
                const unsigned long long row_u4 =
                    ((((unsigned long long)pp * 2u) * n_kv + hk) * page_size + sp) * d8_stride + d8;
                reinterpret_cast<uint4*>(s_k[j])[d8] = __ldg(kv_u4 + row_u4);
                reinterpret_cast<uint4*>(s_v[j])[d8] = __ldg(kv_u4 + row_u4 + page_u4);
            }
        } else {
            for (u32 idx = tid; idx < tile_len * head_dim; idx += 128u) {
                const u32 j = idx / head_dim;
                const u32 d = idx - j * head_dim;
                const u32 kv_pos = kv0 + j;
                const u32 lp = kv_pos / page_size;
                const u32 sp = kv_pos - lp * page_size;
                const u32 pp = (u32)block_table[lp];
                const unsigned long long k_off =
                    ((((unsigned long long)pp * 2u + 0u) * n_kv + hk) * page_size + sp) * head_dim + d;
                const unsigned long long v_off =
                    ((((unsigned long long)pp * 2u + 1u) * n_kv + hk) * page_size + sp) * head_dim + d;
                s_k[j][d] = kv_pages[k_off];
                s_v[j][d] = kv_pages[v_off];
            }
        }
        __syncthreads();

        for (u32 j = 0u; j < tile_len; ++j) {
            const u32 kv_pos = kv0 + j;
            if (valid0 && kv_pos <= qpos0) {
                flash_row_step(s_q[r0], s_k[j], s_v[j], lane, head_dim, attn_scale,
                               m0, l0, a0, a1, a2, a3, a4, a5, a6, a7);
            }
            if (valid1 && kv_pos <= qpos1) {
                flash_row_step(s_q[r1], s_k[j], s_v[j], lane, head_dim, attn_scale,
                               m1, l1, b0, b1, b2, b3, b4, b5, b6, b7);
            }
        }
        __syncthreads();
    }

    if (valid0) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        flash_row_store(out_f32, q_and_gate, qi0, hq, n_q, head_dim, q_row_stride, gate_mode,
                        lane, inv_l0, a0, a1, a2, a3, a4, a5, a6, a7);
    }
    if (valid1) {
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        flash_row_store(out_f32, q_and_gate, qi1, hq, n_q, head_dim, q_row_stride, gate_mode,
                        lane, inv_l1, b0, b1, b2, b3, b4, b5, b6, b7);
    }
}
