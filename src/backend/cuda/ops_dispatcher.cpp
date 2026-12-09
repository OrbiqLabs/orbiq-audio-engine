#include "backend/cuda/ops_dispatcher.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace orbiq::cuda {

namespace {

size_t align_up_256(size_t v) noexcept {
    return (v + 255u) & ~size_t{255u};
}

void set_err(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
}

uint32_t resolve_q_row_stride(const AttentionConfig& cfg) noexcept {
    if (cfg.q_row_stride > 0u) return cfg.q_row_stride;
    const uint32_t mul = (cfg.gate_mode == AttnGateMode::None) ? 1u : 2u;
    return cfg.n_q * cfg.head_dim * mul;
}

uint32_t resolve_kv_row_stride(const AttentionConfig& cfg) noexcept {
    if (cfg.kv_row_stride > 0u) return cfg.kv_row_stride;
    return cfg.n_kv * cfg.head_dim;
}

uint32_t resolve_rot_dim(const AttentionConfig& cfg) noexcept {
    if (cfg.partial_rope <= 0.0f) return 0u;
    uint32_t rd = static_cast<uint32_t>(std::lround(static_cast<double>(cfg.head_dim) * cfg.partial_rope));
    if (rd > cfg.head_dim) rd = cfg.head_dim;
    rd &= ~uint32_t{1u};
    return rd;
}

} // namespace

CudaOpsDispatcher::CudaOpsDispatcher(CudaOpsDispatcher&& other) noexcept
    : driver_(other.driver_),
      ready_(other.ready_),
      fn_rmsnorm_(other.fn_rmsnorm_),
      fn_axpy_(other.fn_axpy_),
      fn_axpy_rmsnorm_(other.fn_axpy_rmsnorm_),
      fn_silu_mul_(other.fn_silu_mul_),
      fn_shared_gate_add_(other.fn_shared_gate_add_),
      fn_mtp_eh_cat_(other.fn_mtp_eh_cat_),
      fn_partial_rope_(other.fn_partial_rope_),
      fn_router_topk_(other.fn_router_topk_),
      fn_sample_ras_(other.fn_sample_ras_),
      fn_sample_noras_(other.fn_sample_noras_),
      fn_mtp_prep_prev_(other.fn_mtp_prep_prev_),
      fn_sem_tok_to_c0_(other.fn_sem_tok_to_c0_),
      fn_build_bb_input_(other.fn_build_bb_input_),
      fn_patch_exp_table_(other.fn_patch_exp_table_),
      fn_pack_sg_header_(other.fn_pack_sg_header_),
      fn_shared_gate_scalar_(other.fn_shared_gate_scalar_),
      fn_moe_reduce_shared_res_(other.fn_moe_reduce_shared_res_),
      fn_gdn_conv_step_(other.fn_gdn_conv_step_),
      fn_gdn_conv_prefill_(other.fn_gdn_conv_prefill_),
      fn_gdn_step_fused_(other.fn_gdn_step_fused_),
      fn_gdn_step_colsplit_(other.fn_gdn_step_colsplit_),
      fn_gdn_prep_prefill_(other.fn_gdn_prep_prefill_),
      fn_gdn_chunk64_wy_(other.fn_gdn_chunk64_wy_),
      fn_gdn_chunk64_wy_prep_(other.fn_gdn_chunk64_wy_prep_),
      fn_gdn_chunk64_wy_apply_(other.fn_gdn_chunk64_wy_apply_),
      fn_gdn_gnorm_batch_(other.fn_gdn_gnorm_batch_),
      fn_attn_prep_append_(other.fn_attn_prep_append_),
      fn_attn_paged_dec_(other.fn_attn_paged_dec_),
      fn_attn_paged_dec_splitk_(other.fn_attn_paged_dec_splitk_),
      fn_attn_paged_dec_reduce_(other.fn_attn_paged_dec_reduce_),
      fn_attn_flash_pf_(other.fn_attn_flash_pf_),
      workspace_(std::move(other.workspace_)),
      ws_tokens_(other.ws_tokens_),
      ws_conv_dim_(other.ws_conv_dim_),
      ws_v_dim_(other.ws_v_dim_),
      ws_n_v_(other.ws_n_v_),
      ws_q_dim_(other.ws_q_dim_),
      d_qkv_conv_(other.d_qkv_conv_),
      d_q_hat_(other.d_q_hat_),
      d_k_hat_(other.d_k_hat_),
      d_v_hat_(other.d_v_hat_),
      d_y_tmp_(other.d_y_tmp_),
      d_g_log_(other.d_g_log_),
      d_beta_(other.d_beta_),
      d_q_rot_(other.d_q_rot_),
      d_wy_G_(other.d_wy_G_),
      d_wy_T_(other.d_wy_T_),
      d_wy_M_(other.d_wy_M_),
      d_wy_W_(other.d_wy_W_),
      d_splitk_o_(other.d_splitk_o_),
      d_splitk_ml_(other.d_splitk_ml_),
      on_scratch_realloc_(std::move(other.on_scratch_realloc_)) {
    other.reset();
}

CudaOpsDispatcher& CudaOpsDispatcher::operator=(CudaOpsDispatcher&& other) noexcept {
    if (this != &other) {
        reset();
        driver_              = other.driver_;
        ready_               = other.ready_;
        fn_rmsnorm_          = other.fn_rmsnorm_;
        fn_axpy_             = other.fn_axpy_;
        fn_axpy_rmsnorm_     = other.fn_axpy_rmsnorm_;
        fn_silu_mul_         = other.fn_silu_mul_;
        fn_shared_gate_add_  = other.fn_shared_gate_add_;
        fn_mtp_eh_cat_       = other.fn_mtp_eh_cat_;
        fn_partial_rope_     = other.fn_partial_rope_;
        fn_router_topk_      = other.fn_router_topk_;
        fn_sample_ras_       = other.fn_sample_ras_;
        fn_sample_noras_     = other.fn_sample_noras_;
        fn_mtp_prep_prev_    = other.fn_mtp_prep_prev_;
        fn_sem_tok_to_c0_    = other.fn_sem_tok_to_c0_;
        fn_build_bb_input_   = other.fn_build_bb_input_;
        fn_patch_exp_table_  = other.fn_patch_exp_table_;
        fn_pack_sg_header_        = other.fn_pack_sg_header_;
        fn_shared_gate_scalar_    = other.fn_shared_gate_scalar_;
        fn_moe_reduce_shared_res_ = other.fn_moe_reduce_shared_res_;
        fn_gdn_conv_step_       = other.fn_gdn_conv_step_;
        fn_gdn_conv_prefill_    = other.fn_gdn_conv_prefill_;
        fn_gdn_step_fused_      = other.fn_gdn_step_fused_;
        fn_gdn_step_colsplit_   = other.fn_gdn_step_colsplit_;
        fn_gdn_prep_prefill_    = other.fn_gdn_prep_prefill_;
        fn_gdn_chunk64_wy_      = other.fn_gdn_chunk64_wy_;
        fn_gdn_chunk64_wy_prep_ = other.fn_gdn_chunk64_wy_prep_;
        fn_gdn_chunk64_wy_apply_= other.fn_gdn_chunk64_wy_apply_;
        fn_gdn_gnorm_batch_     = other.fn_gdn_gnorm_batch_;
        fn_attn_prep_append_      = other.fn_attn_prep_append_;
        fn_attn_paged_dec_        = other.fn_attn_paged_dec_;
        fn_attn_paged_dec_splitk_ = other.fn_attn_paged_dec_splitk_;
        fn_attn_paged_dec_reduce_ = other.fn_attn_paged_dec_reduce_;
        fn_attn_flash_pf_         = other.fn_attn_flash_pf_;
        workspace_           = std::move(other.workspace_);
        ws_tokens_           = other.ws_tokens_;
        ws_conv_dim_         = other.ws_conv_dim_;
        ws_v_dim_            = other.ws_v_dim_;
        ws_n_v_              = other.ws_n_v_;
        ws_q_dim_            = other.ws_q_dim_;
        d_qkv_conv_          = other.d_qkv_conv_;
        d_q_hat_             = other.d_q_hat_;
        d_k_hat_             = other.d_k_hat_;
        d_v_hat_             = other.d_v_hat_;
        d_y_tmp_             = other.d_y_tmp_;
        d_g_log_             = other.d_g_log_;
        d_beta_              = other.d_beta_;
        d_q_rot_             = other.d_q_rot_;
        d_wy_G_              = other.d_wy_G_;
        d_wy_T_              = other.d_wy_T_;
        d_wy_M_              = other.d_wy_M_;
        d_wy_W_              = other.d_wy_W_;
        d_splitk_o_          = other.d_splitk_o_;
        d_splitk_ml_         = other.d_splitk_ml_;
        on_scratch_realloc_  = std::move(other.on_scratch_realloc_);
        other.reset();
    }
    return *this;
}

void CudaOpsDispatcher::reset() noexcept {
    workspace_.free();
    driver_ = nullptr;
    ready_  = false;
    on_scratch_realloc_ = nullptr;

    fn_rmsnorm_          = nullptr;
    fn_axpy_             = nullptr;
    fn_axpy_rmsnorm_     = nullptr;
    fn_silu_mul_         = nullptr;
    fn_shared_gate_add_  = nullptr;
    fn_mtp_eh_cat_       = nullptr;
    fn_partial_rope_     = nullptr;
    fn_router_topk_      = nullptr;
    fn_sample_ras_       = nullptr;
    fn_sample_noras_     = nullptr;
    fn_mtp_prep_prev_    = nullptr;
    fn_sem_tok_to_c0_    = nullptr;
    fn_build_bb_input_   = nullptr;
    fn_patch_exp_table_  = nullptr;
    fn_pack_sg_header_        = nullptr;
    fn_shared_gate_scalar_    = nullptr;
    fn_moe_reduce_shared_res_ = nullptr;
    fn_gdn_conv_step_       = nullptr;
    fn_gdn_conv_prefill_    = nullptr;
    fn_gdn_step_fused_      = nullptr;
    fn_gdn_step_colsplit_   = nullptr;
    fn_gdn_prep_prefill_    = nullptr;
    fn_gdn_chunk64_wy_      = nullptr;
    fn_gdn_chunk64_wy_prep_ = nullptr;
    fn_gdn_chunk64_wy_apply_= nullptr;
    fn_gdn_gnorm_batch_     = nullptr;
    fn_attn_prep_append_      = nullptr;
    fn_attn_paged_dec_        = nullptr;
    fn_attn_paged_dec_splitk_ = nullptr;
    fn_attn_paged_dec_reduce_ = nullptr;
    fn_attn_flash_pf_         = nullptr;

    ws_tokens_   = 0u;
    ws_conv_dim_ = 0u;
    ws_v_dim_    = 0u;
    ws_n_v_      = 0u;
    ws_q_dim_    = 0u;
    d_qkv_conv_  = 0ULL;
    d_q_hat_     = 0ULL;
    d_k_hat_     = 0ULL;
    d_v_hat_     = 0ULL;
    d_y_tmp_     = 0ULL;
    d_g_log_     = 0ULL;
    d_beta_      = 0ULL;
    d_q_rot_     = 0ULL;
    d_wy_G_      = 0ULL;
    d_wy_T_      = 0ULL;
    d_wy_M_      = 0ULL;
    d_wy_W_      = 0ULL;
    d_splitk_o_  = 0ULL;
    d_splitk_ml_ = 0ULL;
}

orbiq_status_t CudaOpsDispatcher::init(
    const CudaDriver& driver,
    const PtxKernelRegistry& registry,
    std::string* err_out
) {
    reset();
    if (!driver.is_open()) {
        set_err(err_out, "CudaOpsDispatcher::init: CudaDriver is not open");
        return ORBIQ_ERR_INVALID_ARG;
    }

    auto bind = [&](const char* name, FunctionHandle& dst) -> bool {
        dst = registry.get_func(name);
        if (!dst) {
            set_err(err_out, std::string("CudaOpsDispatcher::init: missing kernel '") + name + "'");
            return false;
        }
        return true;
    };

    if (!bind("orbiq_zero_centered_rmsnorm_f32",         fn_rmsnorm_) ||
        !bind("orbiq_axpy_f32",                          fn_axpy_) ||
        !bind("orbiq_axpy_rmsnorm_f32",                  fn_axpy_rmsnorm_) ||
        !bind("orbiq_silu_mul_f32",                      fn_silu_mul_) ||
        !bind("orbiq_shared_gate_add_f32",               fn_shared_gate_add_) ||
        !bind("orbiq_mtp_unfolded_eh_cat_f32",           fn_mtp_eh_cat_) ||
        !bind("orbiq_partial_rope_f32",                  fn_partial_rope_) ||
        !bind("orbiq_router_softmax_topk_f32",           fn_router_topk_) ||
        !bind("orbiq_sample_semantic_ras_gpu",           fn_sample_ras_) ||
        !bind("orbiq_sample_topk_noras_gpu",             fn_sample_noras_) ||
        !bind("orbiq_mtp_prep_from_prev_f32",            fn_mtp_prep_prev_) ||
        !bind("orbiq_sem_tok_to_c0",                     fn_sem_tok_to_c0_) ||
        !bind("orbiq_build_bb_input_and_advance_f32",    fn_build_bb_input_) ||
        !bind("orbiq_patch_expert_table_slots",          fn_patch_exp_table_) ||
        !bind("orbiq_pack_sg_header",                    fn_pack_sg_header_) ||
        !bind("orbiq_shared_gate_scalar_f32",            fn_shared_gate_scalar_) ||
        !bind("orbiq_moe_reduce_shared_res_f32",         fn_moe_reduce_shared_res_) ||
        !bind("orbiq_gdn_conv1d_step_f32",               fn_gdn_conv_step_) ||
        !bind("orbiq_gdn_conv1d_prefill_f32",            fn_gdn_conv_prefill_) ||
        !bind("orbiq_gdn_step_fused_f32",                fn_gdn_step_fused_) ||
        !bind("orbiq_gdn_step_colsplit_f32",             fn_gdn_step_colsplit_) ||
        !bind("orbiq_gdn_prep_ab_qkv_prefill_f32",       fn_gdn_prep_prefill_) ||
        !bind("orbiq_gdn_chunk64_wy_f32",                fn_gdn_chunk64_wy_) ||
        !bind("orbiq_gdn_chunk64_wy_prep_f32",           fn_gdn_chunk64_wy_prep_) ||
        !bind("orbiq_gdn_chunk64_wy_apply_f32",          fn_gdn_chunk64_wy_apply_) ||
        !bind("orbiq_gdn_gated_rmsnorm_batch_f32",       fn_gdn_gnorm_batch_) ||
        !bind("orbiq_attn_qknorm_rope_paged_append_f32", fn_attn_prep_append_) ||
        !bind("orbiq_paged_gqa_decode_f32",              fn_attn_paged_dec_) ||
        !bind("orbiq_paged_gqa_decode_splitk_f32",       fn_attn_paged_dec_splitk_) ||
        !bind("orbiq_paged_gqa_splitk_reduce_f32",       fn_attn_paged_dec_reduce_) ||
        !bind("orbiq_causal_flash_attn_prefill_f32",     fn_attn_flash_pf_)) {
        reset();
        return ORBIQ_ERR_NOT_FOUND;
    }

    driver_ = &driver;

    // Pre-allocate default ~7 MiB scratch for chunk-64 Drama-3 dimensions so
    // steady-state decode (B <= 64), CUDA Graph capture, and prefill perform 0 allocs.
    const orbiq_status_t ws_st = ensure_scratch(kChunkCap, 8192u, 4096u, 32u, 4096u);
    if (ws_st != ORBIQ_OK) {
        set_err(err_out, "CudaOpsDispatcher::init: failed allocating ops scratch workspace");
        reset();
        return ws_st;
    }

    ready_ = true;
    return ORBIQ_OK;
}

orbiq_status_t CudaOpsDispatcher::reserve_workspace(uint32_t max_tokens, std::string* err_out) {
    if (!driver_ || !driver_->is_open()) {
        set_err(err_out, "CudaOpsDispatcher::reserve_workspace: not initialized");
        return ORBIQ_ERR_INVALID_ARG;
    }
    const uint32_t t = std::max<uint32_t>(max_tokens, 1u);
    const orbiq_status_t st = ensure_scratch(
        t,
        std::max<uint32_t>(ws_conv_dim_, 8192u),
        std::max<uint32_t>(ws_v_dim_, 4096u),
        std::max<uint32_t>(ws_n_v_, 32u),
        std::max<uint32_t>(ws_q_dim_, 4096u));
    if (st != ORBIQ_OK) set_err(err_out, "CudaOpsDispatcher::reserve_workspace: allocation failed");
    return st;
}

orbiq_status_t CudaOpsDispatcher::ensure_scratch(
    uint32_t tokens, uint32_t conv_dim, uint32_t v_dim, uint32_t n_v, uint32_t q_dim
) {
    if (tokens <= ws_tokens_ && conv_dim <= ws_conv_dim_ &&
        v_dim <= ws_v_dim_ && n_v <= ws_n_v_ && q_dim <= ws_q_dim_ && !workspace_.empty()) {
        return ORBIQ_OK;
    }

    const uint32_t nt = std::max(tokens, ws_tokens_);
    const uint32_t nc = std::max(conv_dim, ws_conv_dim_);
    const uint32_t nv = std::max(v_dim, ws_v_dim_);
    const uint32_t nh = std::max(n_v, ws_n_v_);
    const uint32_t nq = std::max(q_dim, ws_q_dim_);

    const size_t conv_bytes      = align_up_256(static_cast<size_t>(nt) * nc * sizeof(float));
    const size_t v_bytes         = align_up_256(static_cast<size_t>(nt) * nv * sizeof(float));
    const size_t ab_bytes        = align_up_256(static_cast<size_t>(nt) * nh * sizeof(float));
    const size_t q_bytes         = align_up_256(static_cast<size_t>(nt) * nq * sizeof(float));
    const size_t wy_g_bytes      = align_up_256(static_cast<size_t>(nh) * 64u * sizeof(float));
    const size_t wy_tm_bytes     = align_up_256(static_cast<size_t>(nh) * 64u * 64u * sizeof(float));
    const size_t wy_w_bytes      = align_up_256(static_cast<size_t>(nv) * 64u * sizeof(float));
    const size_t splitk_o_bytes  = align_up_256(static_cast<size_t>(kAttnDecodeSplits) * nq * sizeof(float));
    const size_t splitk_ml_bytes = align_up_256(static_cast<size_t>(kAttnDecodeSplits) * nq * 2u * sizeof(float));
    const size_t total = conv_bytes + 4u * v_bytes + 2u * ab_bytes + q_bytes
                       + wy_g_bytes + 2u * wy_tm_bytes + wy_w_bytes
                       + splitk_o_bytes + splitk_ml_bytes;

    DeviceBuffer fresh;
    const orbiq_status_t st = fresh.allocate(*driver_, total);
    if (st != ORBIQ_OK) return st;

    workspace_   = std::move(fresh);
    ws_tokens_   = nt;
    ws_conv_dim_ = nc;
    ws_v_dim_    = nv;
    ws_n_v_      = nh;
    ws_q_dim_    = nq;

    DevicePtr cur = workspace_.ptr();
    d_qkv_conv_  = cur; cur += conv_bytes;
    d_q_hat_     = cur; cur += v_bytes;
    d_k_hat_     = cur; cur += v_bytes;
    d_v_hat_     = cur; cur += v_bytes;
    d_y_tmp_     = cur; cur += v_bytes;
    d_g_log_     = cur; cur += ab_bytes;
    d_beta_      = cur; cur += ab_bytes;
    d_q_rot_     = cur; cur += q_bytes;
    d_wy_G_      = cur; cur += wy_g_bytes;
    d_wy_T_      = cur; cur += wy_tm_bytes;
    d_wy_M_      = cur; cur += wy_tm_bytes;
    d_wy_W_      = cur; cur += wy_w_bytes;
    d_splitk_o_  = cur; cur += splitk_o_bytes;
    d_splitk_ml_ = cur;
    if (on_scratch_realloc_) on_scratch_realloc_();
    return ORBIQ_OK;
}

// =============================================================================
// 1. Norms & Elementwise Ops
// =============================================================================

orbiq_status_t CudaOpsDispatcher::zero_centered_rmsnorm(
    DevicePtr x, DevicePtr w, DevicePtr out,
    uint32_t rows, uint32_t dim, float eps, StreamHandle stream,
    bool zero_centered, bool w_is_f32
) const {
    if (!ready_ || !x || !out) return ORBIQ_ERR_INVALID_ARG;
    if (rows == 0u || dim == 0u) return ORBIQ_OK;
    int32_t zc = zero_centered ? 1 : 0;
    int32_t f32 = w_is_f32 ? 1 : 0;
    void* args[8] = { &x, &w, &out, &rows, &dim, &eps, &zc, &f32 };
    return driver_->launch_kernel(fn_rmsnorm_, rows, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::axpy(
    DevicePtr dst, DevicePtr src, float alpha, uint32_t n, StreamHandle stream
) const {
    if (!ready_ || !dst || !src) return ORBIQ_ERR_INVALID_ARG;
    if (n == 0u) return ORBIQ_OK;
    void* args[4] = { &dst, &src, &alpha, &n };
    return driver_->launch_kernel(fn_axpy_, (n + 127u) / 128u, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::axpy_rmsnorm(
    DevicePtr dst_io, DevicePtr src_or_null, float alpha, DevicePtr norm_w, DevicePtr norm_out,
    uint32_t rows, uint32_t dim, float eps, StreamHandle stream,
    bool zero_centered, bool w_is_f32
) const {
    if (!ready_ || !dst_io || !norm_out) return ORBIQ_ERR_INVALID_ARG;
    if (rows == 0u || dim == 0u) return ORBIQ_OK;
    int32_t zc = zero_centered ? 1 : 0;
    int32_t f32 = w_is_f32 ? 1 : 0;
    void* args[10] = { &dst_io, &src_or_null, &alpha, &norm_w, &norm_out, &rows, &dim, &eps, &zc, &f32 };
    return driver_->launch_kernel(fn_axpy_rmsnorm_, rows, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::silu_mul(
    DevicePtr g, DevicePtr u, DevicePtr out, uint32_t n, StreamHandle stream
) const {
    if (!ready_ || !g || !u || !out) return ORBIQ_ERR_INVALID_ARG;
    if (n == 0u) return ORBIQ_OK;
    void* args[4] = { &g, &u, &out, &n };
    return driver_->launch_kernel(fn_silu_mul_, (n + 127u) / 128u, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::shared_gate_add(
    DevicePtr dst_io, DevicePtr src_f32, DevicePtr gate_w, DevicePtr x_norm_f32,
    uint32_t rows, uint32_t dim, StreamHandle stream, bool w_is_f32
) const {
    if (!ready_ || !dst_io || !src_f32 || !gate_w || !x_norm_f32) return ORBIQ_ERR_INVALID_ARG;
    if (rows == 0u || dim == 0u) return ORBIQ_OK;
    int32_t f32 = w_is_f32 ? 1 : 0;
    void* args[7] = { &dst_io, &src_f32, &gate_w, &f32, &x_norm_f32, &rows, &dim };
    return driver_->launch_kernel(fn_shared_gate_add_, rows, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::shared_gate_scalar(
    DevicePtr gate_w, DevicePtr x_norm_f32, DevicePtr out_g_f32,
    uint32_t dim, StreamHandle stream, bool w_is_f32
) const {
    if (!ready_ || !gate_w || !x_norm_f32 || !out_g_f32) return ORBIQ_ERR_INVALID_ARG;
    if (dim == 0u) return ORBIQ_OK;
    int32_t f32 = w_is_f32 ? 1 : 0;
    void* args[5] = { &gate_w, &f32, &x_norm_f32, &out_g_f32, &dim };
    return driver_->launch_kernel(fn_shared_gate_scalar_, 1u, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::moe_reduce_shared_residual(
    DevicePtr d_h, DevicePtr y_slots, DevicePtr d_shared_tmp_or_null, DevicePtr d_shared_g_or_null,
    uint32_t top_k, uint32_t out_dim, StreamHandle stream
) const {
    if (!ready_ || !d_h || !y_slots || (out_dim & 3u) != 0u) return ORBIQ_ERR_INVALID_ARG;
    if (out_dim == 0u) return ORBIQ_OK;
    const uint32_t n4 = out_dim >> 2u;
    const uint32_t gx = (n4 + 127u) >> 7u;
    void* args[6] = {
        &d_h, &y_slots, &d_shared_tmp_or_null, &d_shared_g_or_null, &top_k, &out_dim
    };
    return driver_->launch_kernel(fn_moe_reduce_shared_res_, gx, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::mtp_unfolded_eh_cat(
    DevicePtr h_f32, DevicePtr code_ptr_or_null, int32_t direct_code, bool is_sem,
    DevicePtr emb_table_f16, int32_t vocab_size, DevicePtr unseen_f32_or_null,
    DevicePtr enorm_w, DevicePtr hnorm_w, DevicePtr out_2d_f32,
    uint32_t rows, uint32_t dim, float eps, StreamHandle stream,
    bool zero_centered, bool w_is_f32, DevicePtr sem_slot_ids_or_null
) const {
    if (!ready_ || !h_f32 || !out_2d_f32) return ORBIQ_ERR_INVALID_ARG;
    if (rows == 0u || dim == 0u) return ORBIQ_OK;
    int32_t sem = is_sem ? 1 : 0;
    int32_t f32 = w_is_f32 ? 1 : 0;
    int32_t zc  = zero_centered ? 1 : 0;
    void* args[16] = {
        &h_f32, &code_ptr_or_null, &direct_code, &sem,
        &emb_table_f16, &vocab_size, &unseen_f32_or_null,
        &enorm_w, &hnorm_w, &f32, &out_2d_f32, &rows, &dim, &eps, &zc,
        &sem_slot_ids_or_null
    };
    return driver_->launch_kernel(fn_mtp_eh_cat_, rows, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::partial_rope(
    DevicePtr x_f32, DevicePtr pos_dev_or_null, int32_t pos_scalar,
    uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim, uint32_t rot_dim,
    float theta, bool interleaved, StreamHandle stream
) const {
    if (!ready_ || !x_f32) return ORBIQ_ERR_INVALID_ARG;
    const uint32_t half_r = rot_dim >> 1u;
    if (n_tokens == 0u || n_heads == 0u || half_r == 0u) return ORBIQ_OK;
    int32_t il = interleaved ? 1 : 0;
    const uint32_t total = n_heads * half_r;
    void* args[9] = {
        &x_f32, &pos_dev_or_null, &pos_scalar, &n_tokens, &n_heads,
        &head_dim, &rot_dim, &theta, &il
    };
    return driver_->launch_kernel(fn_partial_rope_, (total + 127u) / 128u, n_tokens, 1u,
                                  128u, 1u, 1u, 0u, stream, args);
}

// =============================================================================
// 2. MoE Router Softmax + Top-K
// =============================================================================

orbiq_status_t CudaOpsDispatcher::router_softmax_topk(
    DevicePtr logits, DevicePtr d_topk_ids, DevicePtr d_topk_w,
    uint32_t batch, uint32_t num_experts, uint32_t top_k,
    bool norm_topk_prob, StreamHandle stream, DevicePtr slot_ids_or_null,
    DevicePtr d_opt_log_ids_or_null
) const {
    if (!ready_ || !logits || !d_topk_ids || !d_topk_w || num_experts == 0u || top_k == 0u) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (batch == 0u) return ORBIQ_OK;
    int32_t norm = norm_topk_prob ? 1 : 0;
    void* args[9] = {
        &logits, &d_topk_ids, &d_topk_w, &batch, &num_experts, &top_k, &norm,
        &slot_ids_or_null, &d_opt_log_ids_or_null
    };
    return driver_->launch_kernel(fn_router_topk_, batch, 1u, 1u, 32u, 1u, 1u, 0u, stream, args);
}

// =============================================================================
// 3. GPU-Side Semantic / Codebook Sampler with Rep-Penalty + RAS Ring Buffer
// =============================================================================

orbiq_status_t CudaOpsDispatcher::sample_semantic_ras_gpu(
    DevicePtr logits, DevicePtr d_history_ring, DevicePtr d_hist_len_io,
    int32_t hist_len_scalar, uint32_t ring_cap, const RasSampleParams& params,
    DevicePtr d_rng_state, DevicePtr d_out_token,
    uint32_t batch, uint32_t vocab_slice, StreamHandle stream,
    DevicePtr d_sample_params_or_null, bool params_per_batch, DevicePtr slot_ids_or_null
) const {
    if (!ready_ || !logits || !d_out_token || vocab_slice == 0u) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (batch == 0u) return ORBIQ_OK;

    int32_t vs        = static_cast<int32_t>(vocab_slice);
    float   temp      = params.temperature;
    int32_t top_k     = params.top_k;
    float   top_p     = params.top_p;
    float   eps_cut   = params.eps_cut;
    float   rep_pen   = params.repetition_penalty;
    uint32_t rep_win  = params.rep_window;
    uint32_t ras_win  = params.ras_window;
    uint32_t ras_max  = params.ras_max_repeats;
    float   ras_temp  = params.ras_temperature;
    int32_t ras_topk  = params.ras_top_k;
    float   ras_topp  = params.ras_top_p;
    int32_t eos_idx   = params.eos_index;
    int32_t upd_ring  = params.update_ring ? 1 : 0;
    int32_t per_batch = params_per_batch ? 1 : 0;

    if (d_history_ring == 0ULL && ring_cap == 0u && vocab_slice <= 2048u) {
        void* args_nr[12] = {
            &logits, &batch, &vs, &temp, &top_k, &top_p, &eps_cut,
            &d_rng_state, &d_out_token, &d_sample_params_or_null,
            &per_batch, &slot_ids_or_null
        };
        return driver_->launch_kernel(fn_sample_noras_, batch, 1u, 1u, 256u, 1u, 1u, 0u, stream, args_nr);
    }

    void* args[25] = {
        &logits, &d_history_ring, &d_hist_len_io, &hist_len_scalar, &ring_cap,
        &batch, &vs, &temp, &top_k, &top_p, &eps_cut,
        &rep_pen, &rep_win, &ras_win, &ras_max,
        &ras_temp, &ras_topk, &ras_topp, &eos_idx, &upd_ring,
        &d_rng_state, &d_out_token, &d_sample_params_or_null,
        &per_batch, &slot_ids_or_null
    };
    return driver_->launch_kernel(fn_sample_ras_, batch, 1u, 1u, 256u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::mtp_prep_from_prev(
    DevicePtr d_prev_sem_token, DevicePtr d_prev_codes, DevicePtr cb_emb_uva_f16,
    uint32_t cb_start, uint32_t first_unseen, uint32_t end_unseen,
    uint32_t cb_stride, uint32_t cb_row_count, DevicePtr out_unseen_f32,
    uint32_t dim, StreamHandle stream
) const {
    if (!ready_ || !out_unseen_f32 || dim == 0u) return ORBIQ_ERR_INVALID_ARG;
    void* args[10] = {
        &d_prev_sem_token, &d_prev_codes, &cb_emb_uva_f16,
        &cb_start, &first_unseen, &end_unseen, &cb_stride, &cb_row_count,
        &out_unseen_f32, &dim
    };
    const bool vec8 = ((dim & 7u) == 0u) && ((out_unseen_f32 & 15ULL) == 0ULL) &&
                      ((cb_emb_uva_f16 & 15ULL) == 0ULL);
    const uint32_t gx = vec8 ? (((dim >> 3u) + 127u) / 128u) : ((dim + 127u) / 128u);
    return driver_->launch_kernel(fn_mtp_prep_prev_, gx, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::sem_tok_to_c0(
    DevicePtr d_sem_token, DevicePtr d_out_code0, int32_t max_code, StreamHandle stream
) const {
    if (!ready_ || !d_sem_token || !d_out_code0) return ORBIQ_ERR_INVALID_ARG;
    void* args[3] = { &d_sem_token, &d_out_code0, &max_code };
    return driver_->launch_kernel(fn_sem_tok_to_c0_, 1u, 1u, 1u, 32u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::build_bb_input_and_advance(
    DevicePtr d_sem_token, DevicePtr d_mtp_codes, DevicePtr sem_emb_f16,
    uint32_t sem_emb_rows, uint32_t eos_row, DevicePtr cb_emb_uva_f16,
    uint32_t cb_start, uint32_t vq_bb, uint32_t cb_stride, uint32_t cb_row_count,
    float inv_bb_scale, DevicePtr out_bb_h_f32, DevicePtr d_seq_len_io,
    uint32_t dim, StreamHandle stream
) const {
    if (!ready_ || !d_sem_token || !sem_emb_f16 || !out_bb_h_f32 || dim == 0u) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    void* args[14] = {
        &d_sem_token, &d_mtp_codes, &sem_emb_f16, &sem_emb_rows, &eos_row,
        &cb_emb_uva_f16, &cb_start, &vq_bb, &cb_stride, &cb_row_count,
        &inv_bb_scale, &out_bb_h_f32, &d_seq_len_io, &dim
    };
    const bool vec8 = ((dim & 7u) == 0u) && ((out_bb_h_f32 & 15ULL) == 0ULL) &&
                      ((sem_emb_f16 & 15ULL) == 0ULL) && ((cb_emb_uva_f16 & 15ULL) == 0ULL);
    const uint32_t gx = vec8 ? (((dim >> 3u) + 127u) / 128u) : ((dim + 127u) / 128u);
    return driver_->launch_kernel(fn_build_bb_input_, gx, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::patch_expert_table_slots(
    DevicePtr d_table_u32, DevicePtr d_patches_u32, uint32_t count, StreamHandle stream
) const {
    if (!ready_ || !d_table_u32 || !d_patches_u32) return ORBIQ_ERR_INVALID_ARG;
    if (count == 0u) return ORBIQ_OK;
    void* args[3] = { &d_table_u32, &d_patches_u32, &count };
    return driver_->launch_kernel(fn_patch_exp_table_, count, 1u, 1u, 64u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaOpsDispatcher::pack_sg_header(
    DevicePtr d_sem_token, DevicePtr d_mtp_codes, DevicePtr d_sg_hdr_out,
    uint32_t n_res, StreamHandle stream
) const {
    if (!ready_ || !d_sg_hdr_out) return ORBIQ_ERR_INVALID_ARG;
    void* args[4] = { &d_sem_token, &d_mtp_codes, &d_sg_hdr_out, &n_res };
    return driver_->launch_kernel(fn_pack_sg_header_, 1u, 1u, 1u, 32u, 1u, 1u, 0u, stream, args);
}

// =============================================================================
// 4. Gated DeltaNet (Recurrent Decode Step + Chunk-64 WY Prefill)
// =============================================================================

orbiq_status_t CudaOpsDispatcher::deltanet_step(
    DevicePtr qkv, DevicePtr z, DevicePtr a, DevicePtr b,
    DevicePtr conv_w, DevicePtr conv_state, DevicePtr a_log, DevicePtr dt_bias,
    DevicePtr norm_w, DevicePtr ssm_state, DevicePtr out,
    uint32_t batch, StreamHandle stream, const DeltaNetConfig& cfg,
    DevicePtr slot_ids_or_null, bool skip_gnorm
) {
    if (!ready_ || !qkv || !z || !a || !b || !conv_w || !conv_state ||
        !a_log || !dt_bias || !ssm_state || !out) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (cfg.n_k == 0u || cfg.n_v == 0u || (cfg.n_v % cfg.n_k) != 0u ||
        cfg.head_dim == 0u || cfg.head_dim > 128u) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (batch == 0u) return ORBIQ_OK;

    const uint32_t conv_dim = (2u * cfg.n_k + cfg.n_v) * cfg.head_dim;
    const uint32_t v_dim    = cfg.n_v * cfg.head_dim;
    orbiq_status_t st = ensure_scratch(batch, conv_dim, v_dim, cfg.n_v, ws_q_dim_);
    if (st != ORBIQ_OK) return st;

    uint32_t cdim = conv_dim;
    int32_t  cw32 = cfg.conv_w_is_f32 ? 1 : 0;
    int32_t  silu = cfg.apply_silu ? 1 : 0;
    DevicePtr conv_out = d_qkv_conv_;
    void* a_conv[9] = {
        &qkv, &conv_state, &slot_ids_or_null, &conv_w, &cw32, &conv_out,
        &batch, &cdim, &silu
    };
    st = driver_->launch_kernel(fn_gdn_conv_step_, (conv_dim + 127u) / 128u, batch, 1u,
                                128u, 1u, 1u, 0u, stream, a_conv);
    if (st != ORBIQ_OK) return st;

    int32_t  aux32  = cfg.aux_is_f32 ? 1 : 0;
    int32_t  nw32   = cfg.norm_w_is_f32 ? 1 : 0;
    uint32_t nk     = cfg.n_k;
    uint32_t nv     = cfg.n_v;
    uint32_t dh     = cfg.head_dim;
    float    eps    = cfg.eps;
    if (dh == 128u && batch <= 4u && fn_gdn_step_colsplit_ != nullptr && fn_gdn_gnorm_batch_ != nullptr) {
        void* a_col[13] = {
            &conv_out, &a, &b, &a_log, &dt_bias, &aux32,
            &ssm_state, &slot_ids_or_null, &out,
            &batch, &nk, &nv, &dh
        };
        st = driver_->launch_kernel(fn_gdn_step_colsplit_, nv * 8u, batch, 1u,
                                    64u, 1u, 1u, 0u, stream, a_col);
        if (st != ORBIQ_OK || skip_gnorm) return st;
        void* a_gn[9] = {
            &out, &z, &norm_w, &nw32, &out, &batch, &nv, &dh, &eps
        };
        return driver_->launch_kernel(fn_gdn_gnorm_batch_, nv, batch, 1u,
                                      32u, 1u, 1u, 0u, stream, a_gn);
    }
    void* a_step[17] = {
        &conv_out, &z, &a, &b, &a_log, &dt_bias, &aux32,
        &norm_w, &nw32, &ssm_state, &slot_ids_or_null, &out,
        &batch, &nk, &nv, &dh, &eps
    };
    return driver_->launch_kernel(fn_gdn_step_fused_, cfg.n_v, batch, 1u,
                                  512u, 1u, 1u, 0u, stream, a_step);
}

orbiq_status_t CudaOpsDispatcher::deltanet_prefill_chunked(
    DevicePtr qkv, DevicePtr z, DevicePtr a, DevicePtr b,
    DevicePtr conv_w, DevicePtr conv_state, DevicePtr a_log, DevicePtr dt_bias,
    DevicePtr norm_w, DevicePtr ssm_state, DevicePtr out,
    uint32_t seq_len, StreamHandle stream, const DeltaNetConfig& cfg
) {
    if (!ready_ || !qkv || !z || !a || !b || !conv_w || !conv_state ||
        !a_log || !dt_bias || !ssm_state || !out) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (cfg.n_k == 0u || cfg.n_v == 0u || (cfg.n_v % cfg.n_k) != 0u ||
        cfg.head_dim == 0u || cfg.head_dim > 128u || (cfg.head_dim & 31u) != 0u) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (seq_len == 0u) return ORBIQ_OK;

    const uint32_t conv_dim = (2u * cfg.n_k + cfg.n_v) * cfg.head_dim;
    const uint32_t v_dim    = cfg.n_v * cfg.head_dim;
    const uint32_t cap      = std::min<uint32_t>(seq_len, kChunkCap);
    orbiq_status_t st = ensure_scratch(cap, conv_dim, v_dim, cfg.n_v, ws_q_dim_);
    if (st != ORBIQ_OK) return st;

    const uint32_t n_tiles = cfg.head_dim >> 5u;
    int32_t  cw32  = cfg.conv_w_is_f32 ? 1 : 0;
    int32_t  aux32 = cfg.aux_is_f32 ? 1 : 0;
    int32_t  nw32  = cfg.norm_w_is_f32 ? 1 : 0;
    int32_t  silu  = cfg.apply_silu ? 1 : 0;
    uint32_t cdim  = conv_dim;
    uint32_t nk    = cfg.n_k;
    uint32_t nv    = cfg.n_v;
    uint32_t dh    = cfg.head_dim;
    float    eps   = cfg.eps;

    // Process arbitrary seq_len in <= 64-token WY super-chunks using constant bounded scratch.
    for (uint32_t off = 0u; off < seq_len; off += kChunkCap) {
        uint32_t chunk = std::min<uint32_t>(kChunkCap, seq_len - off);
        DevicePtr qkv_c = qkv + static_cast<size_t>(off) * conv_dim * sizeof(float);
        DevicePtr z_c   = z   + static_cast<size_t>(off) * v_dim * sizeof(float);
        DevicePtr a_c   = a   + static_cast<size_t>(off) * cfg.n_v * sizeof(float);
        DevicePtr b_c   = b   + static_cast<size_t>(off) * cfg.n_v * sizeof(float);
        DevicePtr out_c = out + static_cast<size_t>(off) * v_dim * sizeof(float);

        DevicePtr conv_out = d_qkv_conv_;
        void* a_conv[8] = { &qkv_c, &conv_state, &conv_w, &cw32, &conv_out, &chunk, &cdim, &silu };
        st = driver_->launch_kernel(fn_gdn_conv_prefill_, (conv_dim + 127u) / 128u, 1u, 1u,
                                    128u, 1u, 1u, 0u, stream, a_conv);
        if (st != ORBIQ_OK) return st;

        DevicePtr qh = d_q_hat_, kh = d_k_hat_, vh = d_v_hat_, gl = d_g_log_, bt = d_beta_;
        void* a_prep[15] = {
            &conv_out, &a_c, &b_c, &a_log, &dt_bias, &aux32,
            &qh, &kh, &vh, &gl, &bt, &chunk, &nk, &nv, &dh
        };
        st = driver_->launch_kernel(fn_gdn_prep_prefill_, cfg.n_v, chunk, 1u,
                                    32u, 1u, 1u, 0u, stream, a_prep);
        if (st != ORBIQ_OK) return st;

        DevicePtr yt  = d_y_tmp_;
        DevicePtr wg  = d_wy_G_;
        DevicePtr wt  = d_wy_T_;
        DevicePtr wm  = d_wy_M_;
        DevicePtr ww  = d_wy_W_;
        uint32_t  t0z = 0u;
        void* a_wy_prep[12] = { &qh, &kh, &gl, &bt, &wg, &wt, &wm, &ww, &t0z, &chunk, &nv, &dh };
        st = driver_->launch_kernel(fn_gdn_chunk64_wy_prep_, cfg.n_v, 1u, 1u,
                                    128u, 1u, 1u, 0u, stream, a_wy_prep);
        if (st != ORBIQ_OK) return st;

        void* a_wy_apply[14] = {
            &ssm_state, &qh, &kh, &vh, &bt, &wg, &wt, &wm, &ww, &yt, &t0z, &chunk, &nv, &dh
        };
        st = driver_->launch_kernel(fn_gdn_chunk64_wy_apply_, cfg.n_v, n_tiles, 1u,
                                    128u, 1u, 1u, 0u, stream, a_wy_apply);
        if (st != ORBIQ_OK) return st;

        void* a_gn[9] = { &yt, &z_c, &norm_w, &nw32, &out_c, &chunk, &nv, &dh, &eps };
        st = driver_->launch_kernel(fn_gdn_gnorm_batch_, cfg.n_v, chunk, 1u,
                                    32u, 1u, 1u, 0u, stream, a_gn);
        if (st != ORBIQ_OK) return st;
    }
    return ORBIQ_OK;
}

// =============================================================================
// 5. Paged GQA Decode & Causal FlashAttention Prefill
// =============================================================================

orbiq_status_t CudaOpsDispatcher::qknorm_rope_paged_append(
    DevicePtr q_and_gate, DevicePtr k, DevicePtr v,
    DevicePtr q_norm_w, DevicePtr k_norm_w,
    DevicePtr kv_pages, DevicePtr block_table, uint32_t max_pages_per_seq,
    DevicePtr seq_lens_or_null, uint32_t start_pos, DevicePtr q_rot_out,
    uint32_t n_tokens, bool is_batched_decode, StreamHandle stream,
    const AttentionConfig& cfg, DevicePtr slot_ids_or_null
) const {
    if (!ready_ || !q_and_gate || !k || !v || !kv_pages || !block_table || !q_rot_out) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (cfg.n_q == 0u || cfg.n_kv == 0u || (cfg.n_q % cfg.n_kv) != 0u ||
        cfg.head_dim == 0u || cfg.head_dim > 256u || cfg.page_size == 0u) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (is_batched_decode && (!seq_lens_or_null || max_pages_per_seq == 0u)) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (n_tokens == 0u) return ORBIQ_OK;

    uint32_t page_size  = cfg.page_size;
    uint32_t n_q        = cfg.n_q;
    uint32_t n_kv       = cfg.n_kv;
    uint32_t head_dim   = cfg.head_dim;
    uint32_t rot_dim    = resolve_rot_dim(cfg);
    uint32_t q_stride   = resolve_q_row_stride(cfg);
    uint32_t kv_stride  = resolve_kv_row_stride(cfg);
    float    rope_theta = cfg.rope_theta;
    float    eps        = cfg.eps;
    int32_t  gmode      = static_cast<int32_t>(cfg.gate_mode);
    int32_t  il         = cfg.rotary_interleaved ? 1 : 0;
    int32_t  zc         = cfg.zero_centered_qknorm ? 1 : 0;
    int32_t  nw32       = cfg.qknorm_w_is_f32 ? 1 : 0;
    int32_t  is_dec     = is_batched_decode ? 1 : 0;

    void* a_prep[27] = {
        &q_and_gate, &k, &v, &q_norm_w, &k_norm_w,
        &kv_pages, &block_table, &seq_lens_or_null, &q_rot_out,
        &n_tokens, &start_pos, &max_pages_per_seq, &page_size,
        &n_q, &n_kv, &head_dim, &rot_dim,
        &q_stride, &kv_stride, &rope_theta, &eps,
        &gmode, &il, &zc, &nw32, &is_dec, &slot_ids_or_null
    };
    return driver_->launch_kernel(fn_attn_prep_append_, cfg.n_q + cfg.n_kv, n_tokens, 1u,
                                  32u, 1u, 1u, 0u, stream, a_prep);
}

orbiq_status_t CudaOpsDispatcher::paged_gqa_decode(
    DevicePtr q_and_gate, DevicePtr k, DevicePtr v,
    DevicePtr q_norm_w, DevicePtr k_norm_w,
    DevicePtr kv_pages, DevicePtr block_table, uint32_t max_pages_per_seq,
    DevicePtr seq_lens, DevicePtr out, uint32_t batch,
    StreamHandle stream, const AttentionConfig& cfg, DevicePtr slot_ids_or_null
) {
    if (!ready_ || !q_and_gate || !k || !v || !kv_pages || !block_table || !seq_lens || !out) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (cfg.n_q == 0u || cfg.n_kv == 0u || (cfg.n_q % cfg.n_kv) != 0u ||
        cfg.head_dim == 0u || cfg.head_dim > 256u || cfg.page_size == 0u || max_pages_per_seq == 0u) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (batch == 0u) return ORBIQ_OK;

    const uint32_t q_dim = cfg.n_q * cfg.head_dim;
    orbiq_status_t st = ensure_scratch(batch, ws_conv_dim_, ws_v_dim_, ws_n_v_, q_dim);
    if (st != ORBIQ_OK) return st;

    DevicePtr q_rot = d_q_rot_;
    st = qknorm_rope_paged_append(
        q_and_gate, k, v, q_norm_w, k_norm_w, kv_pages, block_table,
        max_pages_per_seq, seq_lens, 0u, q_rot, batch, true, stream, cfg, slot_ids_or_null);
    if (st != ORBIQ_OK) return st;

    uint32_t page_size  = cfg.page_size;
    uint32_t n_q        = cfg.n_q;
    uint32_t n_kv       = cfg.n_kv;
    uint32_t head_dim   = cfg.head_dim;
    uint32_t q_stride   = resolve_q_row_stride(cfg);
    int32_t  gmode      = static_cast<int32_t>(cfg.gate_mode);
    float    attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    const uint32_t n_splits = !cfg.allow_splitk ? 1u
                            : ((batch == 1u) ? kAttnDecodeSplits
                               : ((batch == 2u) ? 4u : ((batch <= 4u) ? 2u : 1u)));
    if (n_splits > 1u && (batch * n_splits) <= kAttnDecodeSplits) {
        uint32_t  ns  = n_splits;
        DevicePtr po  = d_splitk_o_;
        DevicePtr pml = d_splitk_ml_;
        void* a_sk[15] = {
            &q_rot, &kv_pages, &block_table, &seq_lens, &po, &pml,
            &batch, &ns, &max_pages_per_seq, &page_size, &n_q, &n_kv, &head_dim,
            &attn_scale, &slot_ids_or_null
        };
        st = driver_->launch_kernel(fn_attn_paged_dec_splitk_, cfg.n_q, n_splits, batch,
                                    256u, 1u, 1u, 0u, stream, a_sk);
        if (st != ORBIQ_OK) return st;

        void* a_red[11] = {
            &po, &pml, &q_and_gate, &out,
            &batch, &ns, &n_q, &head_dim, &q_stride, &gmode, &slot_ids_or_null
        };
        return driver_->launch_kernel(fn_attn_paged_dec_reduce_, cfg.n_q, batch, 1u,
                                      256u, 1u, 1u, 0u, stream, a_red);
    }

    void* a_dec[16] = {
        &q_rot, &q_and_gate, &kv_pages, &block_table, &seq_lens, &out,
        &batch, &max_pages_per_seq, &page_size, &n_q, &n_kv, &head_dim,
        &q_stride, &attn_scale, &gmode, &slot_ids_or_null
    };
    return driver_->launch_kernel(fn_attn_paged_dec_, cfg.n_q, batch, 1u,
                                  256u, 1u, 1u, 0u, stream, a_dec);
}

orbiq_status_t CudaOpsDispatcher::causal_flash_attn_prefill(
    DevicePtr q_and_gate, DevicePtr k, DevicePtr v,
    DevicePtr q_norm_w, DevicePtr k_norm_w,
    DevicePtr kv_pages, DevicePtr block_table,
    uint32_t start_pos, uint32_t seq_len, DevicePtr out,
    StreamHandle stream, const AttentionConfig& cfg
) {
    if (!ready_ || !q_and_gate || !k || !v || !kv_pages || !block_table || !out) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (cfg.n_q == 0u || cfg.n_kv == 0u || (cfg.n_q % cfg.n_kv) != 0u ||
        cfg.head_dim == 0u || cfg.head_dim > 256u || cfg.page_size == 0u) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (seq_len == 0u) return ORBIQ_OK;

    const uint32_t q_dim = cfg.n_q * cfg.head_dim;
    const uint32_t cap   = std::min<uint32_t>(seq_len, kChunkCap);
    orbiq_status_t st = ensure_scratch(cap, ws_conv_dim_, ws_v_dim_, ws_n_v_, q_dim);
    if (st != ORBIQ_OK) return st;

    uint32_t page_size  = cfg.page_size;
    uint32_t n_q        = cfg.n_q;
    uint32_t n_kv       = cfg.n_kv;
    uint32_t head_dim   = cfg.head_dim;
    uint32_t q_stride   = resolve_q_row_stride(cfg);
    uint32_t kv_stride  = resolve_kv_row_stride(cfg);
    float    attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    int32_t  gmode      = static_cast<int32_t>(cfg.gate_mode);

    for (uint32_t off = 0u; off < seq_len; off += kChunkCap) {
        uint32_t chunk = std::min<uint32_t>(kChunkCap, seq_len - off);
        uint32_t cur_start = start_pos + off;
        DevicePtr qg_c  = q_and_gate + static_cast<size_t>(off) * q_stride * sizeof(float);
        DevicePtr k_c   = k          + static_cast<size_t>(off) * kv_stride * sizeof(float);
        DevicePtr v_c   = v          + static_cast<size_t>(off) * kv_stride * sizeof(float);
        DevicePtr out_c = out        + static_cast<size_t>(off) * q_dim * sizeof(float);
        DevicePtr q_rot = d_q_rot_;

        st = qknorm_rope_paged_append(
            qg_c, k_c, v_c, q_norm_w, k_norm_w, kv_pages, block_table,
            0u, 0ULL, cur_start, q_rot, chunk, false, stream, cfg, 0ULL);
        if (st != ORBIQ_OK) return st;

        void* a_pf[14] = {
            &q_rot, &qg_c, &kv_pages, &block_table, &out_c,
            &cur_start, &chunk, &page_size, &n_q, &n_kv, &head_dim,
            &q_stride, &attn_scale, &gmode
        };
        st = driver_->launch_kernel(fn_attn_flash_pf_, cfg.n_q, (chunk + 7u) / 8u, 1u,
                                    128u, 1u, 1u, 0u, stream, a_pf);
        if (st != ORBIQ_OK) return st;
    }
    return ORBIQ_OK;
}

} // namespace orbiq::cuda
