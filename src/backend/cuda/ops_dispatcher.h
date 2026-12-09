#ifndef ORBIQ_BACKEND_CUDA_OPS_DISPATCHER_H
#define ORBIQ_BACKEND_CUDA_OPS_DISPATCHER_H

#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ptx_registry.h"
#include "orbiq/engine.h"

#include <cstdint>
#include <functional>
#include <string>

namespace orbiq::cuda {

// Parameters for GPU-side semantic & codebook sampling (zero host sync).
struct RasSampleParams {
    float    temperature        = 0.7f;
    int32_t  top_k              = 30;
    float    top_p              = 0.8f;
    float    eps_cut            = 1e-3f;
    float    repetition_penalty = 1.1f;
    uint32_t rep_window         = 32u;
    uint32_t ras_window         = 16u;
    uint32_t ras_max_repeats    = 1u;
    float    ras_temperature    = 0.9f;
    int32_t  ras_top_k          = 30;
    float    ras_top_p          = 0.9f;
    int32_t  eos_index          = 0;     // < 0 disables EOS exemption from rep-penalty & RAS
    bool     update_ring        = false; // true: append sampled token into d_history_ring on GPU
};

// Device-resident sampling parameters uploaded per step so captured CUDA Graphs stay
// sampling-parameter-invariant across arbitrary (temperature, top_p, top_k, ...) changes.
struct alignas(16) DeviceSampleParams {
    float    temperature        = 0.7f;
    float    top_p              = 0.8f;
    float    eps_cut            = 1e-3f;
    float    repetition_penalty = 1.1f;
    int32_t  top_k              = 30;
    int32_t  eos_index          = 0;
    uint32_t rep_window         = 32u;
    uint32_t ras_window         = 16u;
    uint32_t ras_max_repeats    = 1u;
    float    ras_temperature    = 0.9f;
    int32_t  ras_top_k          = 30;
    float    ras_top_p          = 0.9f;
    uint32_t flags              = 0u; // bit 0: update_ring
    uint32_t pad[3]             = {0u, 0u, 0u};

    static DeviceSampleParams from_ras_params(const RasSampleParams& p) noexcept {
        DeviceSampleParams d{};
        d.temperature        = p.temperature;
        d.top_p              = p.top_p;
        d.eps_cut            = p.eps_cut;
        d.repetition_penalty = p.repetition_penalty;
        d.top_k              = p.top_k;
        d.eos_index          = p.eos_index;
        d.rep_window         = p.rep_window;
        d.ras_window         = p.ras_window;
        d.ras_max_repeats    = p.ras_max_repeats;
        d.ras_temperature    = p.ras_temperature;
        d.ras_top_k          = p.ras_top_k;
        d.ras_top_p          = p.ras_top_p;
        d.flags              = p.update_ring ? 1u : 0u;
        return d;
    }
};

static_assert(sizeof(DeviceSampleParams) == 64u, "DeviceSampleParams must be 64 bytes");
static_assert(alignof(DeviceSampleParams) == 16u, "DeviceSampleParams must be 16-byte aligned");

// Gated DeltaNet layer hyperparameters (defaults match Fish Drama-3-35B).
struct DeltaNetConfig {
    uint32_t n_k           = 16u;
    uint32_t n_v           = 32u;
    uint32_t head_dim      = 128u;
    float    eps           = 1e-6f;
    bool     conv_w_is_f32 = true;
    bool     aux_is_f32    = true; // A_log and dt_bias
    bool     norm_w_is_f32 = true; // RMSNormGated weight (non-zero-centered)
    bool     apply_silu    = true;
};

// Output gate layout for full attention.
enum class AttnGateMode : int32_t {
    None               = 0, // q_and_gate is [T, n_q, head_dim]
    InterleavedPerHead = 1, // Drama-3 backbone: [T, n_q, 2, head_dim] ([Q_h, Gate_h])
    Planar             = 2  // Drama-3 MTP wqkv: [T, (Q, Gate, ...)] with q_row_stride
};

// Full-attention hyperparameters (defaults match Fish Drama-3-35B).
// Paged KV cache layout (`kv_pages` FP16):
//   [num_pages, 2 (K=0, V=1), n_kv, page_size, head_dim]
struct AttentionConfig {
    uint32_t     head_dim             = 256u;
    uint32_t     n_q                  = 16u;
    uint32_t     n_kv                 = 2u;
    uint32_t     page_size            = 16u;
    float        partial_rope         = 0.25f;
    float        rope_theta           = 1e7f;
    float        eps                  = 1e-6f;
    AttnGateMode gate_mode            = AttnGateMode::InterleavedPerHead;
    bool         rotary_interleaved   = false; // false: Drama-3 backbone, true: Drama-3 MTP
    bool         zero_centered_qknorm = true;
    bool         qknorm_w_is_f32      = true;
    uint32_t     q_row_stride         = 0u; // 0 => auto from gate_mode/n_q/head_dim
    uint32_t     kv_row_stride        = 0u; // 0 => auto n_kv * head_dim
    bool         allow_splitk         = true;
};

// Layer-2 Backbone Operator Dispatcher (Norm, RoPE, Router, GPU RAS Sampler,
// Gated DeltaNet Step + Chunk-64 WY Prefill, Paged GQA Decode + Causal FlashAttention).
// Pre-allocates a bounded ~7 MiB scratch arena so decode & CUDA Graph capture allocate 0 bytes.
class CudaOpsDispatcher {
public:
    CudaOpsDispatcher() = default;
    ~CudaOpsDispatcher() { reset(); }

    CudaOpsDispatcher(const CudaOpsDispatcher&) = delete;
    CudaOpsDispatcher& operator=(const CudaOpsDispatcher&) = delete;
    CudaOpsDispatcher(CudaOpsDispatcher&& other) noexcept;
    CudaOpsDispatcher& operator=(CudaOpsDispatcher&& other) noexcept;

    orbiq_status_t init(
        const CudaDriver&        driver,
        const PtxKernelRegistry& registry,
        std::string*             err_out = nullptr
    );
    void reset() noexcept;

    bool   is_ready() const noexcept { return ready_; }
    size_t workspace_bytes() const noexcept { return workspace_.size(); }

    orbiq_status_t reserve_workspace(uint32_t max_tokens, std::string* err_out = nullptr);

    void set_scratch_realloc_callback(std::function<void()> cb) {
        on_scratch_realloc_ = std::move(cb);
    }

    // 1. Norms & elementwise ops
    orbiq_status_t zero_centered_rmsnorm(
        DevicePtr    x,
        DevicePtr    w,
        DevicePtr    out,
        uint32_t     rows,
        uint32_t     dim,
        float        eps,
        StreamHandle stream,
        bool         zero_centered = true,
        bool         w_is_f32      = true
    ) const;

    orbiq_status_t axpy(
        DevicePtr    dst,
        DevicePtr    src,
        float        alpha,
        uint32_t     n,
        StreamHandle stream
    ) const;

    orbiq_status_t axpy_rmsnorm(
        DevicePtr    dst_io,
        DevicePtr    src_or_null,
        float        alpha,
        DevicePtr    norm_w,
        DevicePtr    norm_out,
        uint32_t     rows,
        uint32_t     dim,
        float        eps,
        StreamHandle stream,
        bool         zero_centered = true,
        bool         w_is_f32      = true
    ) const;

    orbiq_status_t silu_mul(
        DevicePtr    g,
        DevicePtr    u,
        DevicePtr    out,
        uint32_t     n,
        StreamHandle stream
    ) const;

    orbiq_status_t shared_gate_add(
        DevicePtr    dst_io,
        DevicePtr    src_f32,
        DevicePtr    gate_w,
        DevicePtr    x_norm_f32,
        uint32_t     rows,
        uint32_t     dim,
        StreamHandle stream,
        bool         w_is_f32 = false
    ) const;

    orbiq_status_t shared_gate_scalar(
        DevicePtr    gate_w,
        DevicePtr    x_norm_f32,
        DevicePtr    out_g_f32,
        uint32_t     dim,
        StreamHandle stream,
        bool         w_is_f32 = false
    ) const;

    orbiq_status_t moe_reduce_shared_residual(
        DevicePtr    d_h,
        DevicePtr    y_slots,
        DevicePtr    d_shared_tmp_or_null,
        DevicePtr    d_shared_g_or_null,
        uint32_t     top_k,
        uint32_t     out_dim,
        StreamHandle stream
    ) const;

    orbiq_status_t mtp_unfolded_eh_cat(
        DevicePtr    h_f32,
        DevicePtr    code_ptr_or_null,
        int32_t      direct_code,
        bool         is_sem,
        DevicePtr    emb_table_f16,
        int32_t      vocab_size,
        DevicePtr    unseen_f32_or_null,
        DevicePtr    enorm_w,
        DevicePtr    hnorm_w,
        DevicePtr    out_2d_f32,
        uint32_t     rows,
        uint32_t     dim,
        float        eps,
        StreamHandle stream,
        bool         zero_centered        = true,
        bool         w_is_f32             = false,
        DevicePtr    sem_slot_ids_or_null = 0ULL
    ) const;

    orbiq_status_t partial_rope(
        DevicePtr    x_f32,
        DevicePtr    pos_dev_or_null,
        int32_t      pos_scalar,
        uint32_t     n_tokens,
        uint32_t     n_heads,
        uint32_t     head_dim,
        uint32_t     rot_dim,
        float        theta,
        bool         interleaved,
        StreamHandle stream
    ) const;

    // 2. MoE Router Softmax + Top-K
    orbiq_status_t router_softmax_topk(
        DevicePtr    logits,
        DevicePtr    d_topk_ids,
        DevicePtr    d_topk_w,
        uint32_t     batch,
        uint32_t     num_experts,
        uint32_t     top_k,
        bool         norm_topk_prob,
        StreamHandle stream,
        DevicePtr    slot_ids_or_null      = 0ULL,
        DevicePtr    d_opt_log_ids_or_null = 0ULL
    ) const;

    // 3. GPU-Side Semantic / Codebook Sampler with Rep-Penalty + RAS Ring Buffer
    orbiq_status_t sample_semantic_ras_gpu(
        DevicePtr              logits,
        DevicePtr              d_history_ring,
        DevicePtr              d_hist_len_io,
        int32_t                hist_len_scalar,
        uint32_t               ring_cap,
        const RasSampleParams& params,
        DevicePtr              d_rng_state,
        DevicePtr              d_out_token,
        uint32_t               batch,
        uint32_t               vocab_slice,
        StreamHandle           stream,
        DevicePtr              d_sample_params_or_null = 0ULL,
        bool                   params_per_batch        = false,
        DevicePtr              slot_ids_or_null        = 0ULL
    ) const;

    // 3B. Zero-Sync Single-Graph Decode Prep & Table Patch Helpers
    orbiq_status_t mtp_prep_from_prev(
        DevicePtr    d_prev_sem_token,
        DevicePtr    d_prev_codes,
        DevicePtr    cb_emb_uva_f16,
        uint32_t     cb_start,
        uint32_t     first_unseen,
        uint32_t     end_unseen,
        uint32_t     cb_stride,
        uint32_t     cb_row_count,
        DevicePtr    out_unseen_f32,
        uint32_t     dim,
        StreamHandle stream
    ) const;

    orbiq_status_t sem_tok_to_c0(
        DevicePtr    d_sem_token,
        DevicePtr    d_out_code0,
        int32_t      max_code,
        StreamHandle stream
    ) const;

    orbiq_status_t build_bb_input_and_advance(
        DevicePtr    d_sem_token,
        DevicePtr    d_mtp_codes,
        DevicePtr    sem_emb_f16,
        uint32_t     sem_emb_rows,
        uint32_t     eos_row,
        DevicePtr    cb_emb_uva_f16,
        uint32_t     cb_start,
        uint32_t     vq_bb,
        uint32_t     cb_stride,
        uint32_t     cb_row_count,
        float        inv_bb_scale,
        DevicePtr    out_bb_h_f32,
        DevicePtr    d_seq_len_io,
        uint32_t     dim,
        StreamHandle stream
    ) const;

    orbiq_status_t patch_expert_table_slots(
        DevicePtr    d_table_u32,
        DevicePtr    d_patches_u32,
        uint32_t     count,
        StreamHandle stream
    ) const;

    orbiq_status_t pack_sg_header(
        DevicePtr    d_sem_token,
        DevicePtr    d_mtp_codes,
        DevicePtr    d_sg_hdr_out,
        uint32_t     n_res,
        StreamHandle stream
    ) const;

    // 4. Gated DeltaNet (Recurrent Decode Step + Chunk-64 WY Prefill)
    // `ssm_state` is stored as FP16 (uint16_t) `[slots, n_v, head_dim, head_dim]`
    // with all recurrence math executed in FP32 registers.
    orbiq_status_t deltanet_step(
        DevicePtr             qkv,
        DevicePtr             z,
        DevicePtr             a,
        DevicePtr             b,
        DevicePtr             conv_w,
        DevicePtr             conv_state,
        DevicePtr             a_log,
        DevicePtr             dt_bias,
        DevicePtr             norm_w,
        DevicePtr             ssm_state,
        DevicePtr             out,
        uint32_t              batch,
        StreamHandle          stream,
        const DeltaNetConfig& cfg              = {},
        DevicePtr             slot_ids_or_null = 0ULL,
        bool                  skip_gnorm       = false
    );

    orbiq_status_t deltanet_prefill_chunked(
        DevicePtr             qkv,
        DevicePtr             z,
        DevicePtr             a,
        DevicePtr             b,
        DevicePtr             conv_w,
        DevicePtr             conv_state,
        DevicePtr             a_log,
        DevicePtr             dt_bias,
        DevicePtr             norm_w,
        DevicePtr             ssm_state,
        DevicePtr             out,
        uint32_t              seq_len,
        StreamHandle          stream,
        const DeltaNetConfig& cfg = {}
    );

    // 5. Paged GQA Decode & Causal FlashAttention Prefill
    // Fused QK-Norm + Partial RoPE + Paged FP16 KV Append.
    // When `is_batched_decode == true`, `seq_lens_or_null` (`int32[n_tokens]`) determines
    // `pos = seq_lens_or_null[b] - 1` and optional `slot_ids_or_null` maps batch lane `b` -> `slot`.
    orbiq_status_t qknorm_rope_paged_append(
        DevicePtr              q_and_gate,
        DevicePtr              k,
        DevicePtr              v,
        DevicePtr              q_norm_w,
        DevicePtr              k_norm_w,
        DevicePtr              kv_pages,
        DevicePtr              block_table,
        uint32_t               max_pages_per_seq,
        DevicePtr              seq_lens_or_null,
        uint32_t               start_pos,
        DevicePtr              q_rot_out,
        uint32_t               n_tokens,
        bool                   is_batched_decode,
        StreamHandle           stream,
        const AttentionConfig& cfg              = {},
        DevicePtr              slot_ids_or_null = 0ULL
    ) const;

    // Note: `seq_lens` (device int32[batch]) holds TOTAL length including the new token (>= 1),
    // so the new token is written to `pos = seq_lens[b] - 1` and attends over `[0, seq_lens[b])`.
    orbiq_status_t paged_gqa_decode(
        DevicePtr              q_and_gate,
        DevicePtr              k,
        DevicePtr              v,
        DevicePtr              q_norm_w,
        DevicePtr              k_norm_w,
        DevicePtr              kv_pages,
        DevicePtr              block_table,
        uint32_t               max_pages_per_seq,
        DevicePtr              seq_lens,
        DevicePtr              out,
        uint32_t               batch,
        StreamHandle           stream,
        const AttentionConfig& cfg              = {},
        DevicePtr              slot_ids_or_null = 0ULL
    );

    // Single-sequence chunked prefill: writes K/V into `[start_pos, start_pos + seq_len)`
    // via `block_table` (device int32[max_pages]) and computes causal attention over `[0, start_pos + t]`.
    orbiq_status_t causal_flash_attn_prefill(
        DevicePtr              q_and_gate,
        DevicePtr              k,
        DevicePtr              v,
        DevicePtr              q_norm_w,
        DevicePtr              k_norm_w,
        DevicePtr              kv_pages,
        DevicePtr              block_table,
        uint32_t               start_pos,
        uint32_t               seq_len,
        DevicePtr              out,
        StreamHandle           stream,
        const AttentionConfig& cfg = {}
    );

private:
    static constexpr uint32_t kChunkCap         = 64u;
    static constexpr uint32_t kAttnDecodeSplits = 8u;

    orbiq_status_t ensure_scratch(uint32_t tokens, uint32_t conv_dim, uint32_t v_dim,
                                  uint32_t n_v, uint32_t q_dim);

    const CudaDriver* driver_ = nullptr;
    bool              ready_  = false;

    // Norm / RoPE / Router / Sampler kernels
    FunctionHandle fn_rmsnorm_          = nullptr;
    FunctionHandle fn_axpy_             = nullptr;
    FunctionHandle fn_axpy_rmsnorm_     = nullptr;
    FunctionHandle fn_silu_mul_         = nullptr;
    FunctionHandle fn_shared_gate_add_  = nullptr;
    FunctionHandle fn_mtp_eh_cat_       = nullptr;
    FunctionHandle fn_partial_rope_     = nullptr;
    FunctionHandle fn_router_topk_      = nullptr;
    FunctionHandle fn_sample_ras_       = nullptr;
    FunctionHandle fn_sample_noras_     = nullptr;
    FunctionHandle fn_mtp_prep_prev_    = nullptr;
    FunctionHandle fn_sem_tok_to_c0_    = nullptr;
    FunctionHandle fn_build_bb_input_   = nullptr;
    FunctionHandle fn_patch_exp_table_  = nullptr;
    FunctionHandle fn_pack_sg_header_        = nullptr;
    FunctionHandle fn_shared_gate_scalar_    = nullptr;
    FunctionHandle fn_moe_reduce_shared_res_ = nullptr;

    // DeltaNet kernels
    FunctionHandle fn_gdn_conv_step_       = nullptr;
    FunctionHandle fn_gdn_conv_prefill_    = nullptr;
    FunctionHandle fn_gdn_step_fused_      = nullptr;
    FunctionHandle fn_gdn_step_colsplit_   = nullptr;
    FunctionHandle fn_gdn_prep_prefill_    = nullptr;
    FunctionHandle fn_gdn_chunk64_wy_      = nullptr;
    FunctionHandle fn_gdn_chunk64_wy_prep_ = nullptr;
    FunctionHandle fn_gdn_chunk64_wy_apply_= nullptr;
    FunctionHandle fn_gdn_gnorm_batch_     = nullptr;

    // Attention kernels
    FunctionHandle fn_attn_prep_append_      = nullptr;
    FunctionHandle fn_attn_paged_dec_        = nullptr;
    FunctionHandle fn_attn_paged_dec_splitk_ = nullptr;
    FunctionHandle fn_attn_paged_dec_reduce_ = nullptr;
    FunctionHandle fn_attn_flash_pf_         = nullptr;

    // Reusable bounded scratch slab (zero allocations during steady-state decode/prefill)
    DeviceBuffer workspace_;
    uint32_t     ws_tokens_   = 0u;
    uint32_t     ws_conv_dim_ = 0u;
    uint32_t     ws_v_dim_    = 0u;
    uint32_t     ws_n_v_      = 0u;
    uint32_t     ws_q_dim_    = 0u;

    DevicePtr d_qkv_conv_  = 0ULL;
    DevicePtr d_q_hat_     = 0ULL;
    DevicePtr d_k_hat_     = 0ULL;
    DevicePtr d_v_hat_     = 0ULL;
    DevicePtr d_y_tmp_     = 0ULL;
    DevicePtr d_g_log_     = 0ULL;
    DevicePtr d_beta_      = 0ULL;
    DevicePtr d_q_rot_     = 0ULL;
    DevicePtr d_wy_G_      = 0ULL;
    DevicePtr d_wy_T_      = 0ULL;
    DevicePtr d_wy_M_      = 0ULL;
    DevicePtr d_wy_W_      = 0ULL;
    DevicePtr d_splitk_o_  = 0ULL;
    DevicePtr d_splitk_ml_ = 0ULL;

    std::function<void()> on_scratch_realloc_;
};

} // namespace orbiq::cuda

#endif // ORBIQ_BACKEND_CUDA_OPS_DISPATCHER_H
