#include "backend/cuda/cuda_codec_backend.h"

#include <cmath>
#include <cstdlib>
#include <limits>

namespace orbiq::cuda {

namespace {

inline bool is_power_of_two(uint32_t v) noexcept {
    return v > 0u && (v & (v - 1u)) == 0u;
}

inline void resolve_alu_params(
    const CodecLutDevice& lut,
    bool& is_fast_f12,
    uint32_t& tr_mask,
    uint32_t& fold_sh,
    uint32_t& use_f12,
    uint32_t& is_ih4
) noexcept {
    const uint32_t L = (lut.trellis_l != 0u) ? lut.trellis_l : 16u;
    tr_mask     = (lut.tr_mask != 0u) ? lut.tr_mask : ((L >= 32u) ? 0xFFFFFFFFu : ((1u << L) - 1u));
    fold_sh     = (lut.fold_sh != 0u) ? lut.fold_sh : ((L == 16u) ? 5u : 3u);
    use_f12     = 1u;
    is_ih4      = 1u;
    is_fast_f12 = (L == 16u && fold_sh == 5u && tr_mask == 0xFFFFu);
}

inline bool is_q2_codec(omoe_codec_id_t codec) noexcept {
    return codec == OMOE_CODEC_Q2_IHT_F12;
}

} // namespace

CudaCodecBackend::CudaCodecBackend(const CudaDriver& driver, const PtxKernelRegistry& registry)
    : driver_(&driver), registry_(&registry) {}

CudaCodecBackend::CudaCodecBackend(CudaCodecBackend&& other) noexcept
    : driver_(other.driver_),
      registry_(other.registry_),
      last_error_(std::move(other.last_error_)),
      scratch_rot_f32_(std::move(other.scratch_rot_f32_)),
      scratch_xi8_(std::move(other.scratch_xi8_)),
      scratch_xsc_(std::move(other.scratch_xsc_)),
      scratch_xsum_(std::move(other.scratch_xsum_)),
      scratch_gu_g_(std::move(other.scratch_gu_g_)),
      scratch_gu_u_(std::move(other.scratch_gu_u_)),
      scratch_moe_sorted_slots_(std::move(other.scratch_moe_sorted_slots_)),
      scratch_moe_unique_eids_(std::move(other.scratch_moe_unique_eids_)),
      scratch_moe_group_offsets_(std::move(other.scratch_moe_group_offsets_)),
      scratch_moe_num_groups_(std::move(other.scratch_moe_num_groups_)),
      scratch_moe_slot_y_(std::move(other.scratch_moe_slot_y_)),
      on_scratch_realloc_(std::move(other.on_scratch_realloc_)) {
    other.driver_   = nullptr;
    other.registry_ = nullptr;
    other.on_scratch_realloc_ = nullptr;
}

CudaCodecBackend& CudaCodecBackend::operator=(CudaCodecBackend&& other) noexcept {
    if (this != &other) {
        driver_                    = other.driver_;
        registry_                  = other.registry_;
        last_error_                = std::move(other.last_error_);
        scratch_rot_f32_           = std::move(other.scratch_rot_f32_);
        scratch_xi8_               = std::move(other.scratch_xi8_);
        scratch_xsc_               = std::move(other.scratch_xsc_);
        scratch_xsum_              = std::move(other.scratch_xsum_);
        scratch_gu_g_              = std::move(other.scratch_gu_g_);
        scratch_gu_u_              = std::move(other.scratch_gu_u_);
        scratch_moe_sorted_slots_  = std::move(other.scratch_moe_sorted_slots_);
        scratch_moe_unique_eids_   = std::move(other.scratch_moe_unique_eids_);
        scratch_moe_group_offsets_ = std::move(other.scratch_moe_group_offsets_);
        scratch_moe_num_groups_    = std::move(other.scratch_moe_num_groups_);
        scratch_moe_slot_y_        = std::move(other.scratch_moe_slot_y_);
        on_scratch_realloc_        = std::move(other.on_scratch_realloc_);
        other.driver_              = nullptr;
        other.registry_            = nullptr;
        other.on_scratch_realloc_  = nullptr;
    }
    return *this;
}

orbiq_status_t CudaCodecBackend::fail(orbiq_status_t st, const std::string& msg) {
    last_error_ = msg;
    return st;
}

FunctionHandle CudaCodecBackend::require_kernel(const char* name) {
    if (!driver_ || !driver_->is_open() || !registry_) {
        last_error_ = "CudaCodecBackend is not bound to an active CudaDriver/PtxKernelRegistry";
        return nullptr;
    }
    FunctionHandle fn = registry_->get_func(name);
    if (!fn) {
        last_error_ = std::string("Missing CUDA kernel in PtxKernelRegistry: ") + name;
    }
    return fn;
}

orbiq_status_t CudaCodecBackend::ensure_scratch_f32(size_t num_floats) {
    if (!driver_ || !driver_->is_open()) return fail(ORBIQ_ERR_CUDA, "CudaDriver is not open");
    const size_t need = num_floats * sizeof(float);
    if (scratch_rot_f32_.size() >= need) return ORBIQ_OK;
    DeviceBuffer next_rot;
    const orbiq_status_t st = next_rot.allocate(*driver_, need);
    if (st != ORBIQ_OK) return fail(st, "Failed allocating RHT scratch_rot_f32: " + driver_->last_error());
    scratch_rot_f32_ = std::move(next_rot);
    if (on_scratch_realloc_) on_scratch_realloc_();
    return ORBIQ_OK;
}

orbiq_status_t CudaCodecBackend::ensure_scratch_q2(size_t rows, uint32_t K) {
    if (!driver_ || !driver_->is_open()) return fail(ORBIQ_ERR_CUDA, "CudaDriver is not open");
    const size_t need_i8  = rows * static_cast<size_t>(K);
    const size_t n_b256   = static_cast<size_t>(K >> 8u);
    const size_t need_sc  = rows * n_b256 * sizeof(float);
    const size_t need_sum = rows * n_b256 * sizeof(int32_t);
    const bool grow_i8  = (scratch_xi8_.size() < need_i8);
    const bool grow_sc  = (scratch_xsc_.size() < need_sc);
    const bool grow_sum = (scratch_xsum_.size() < need_sum);
    if (!grow_i8 && !grow_sc && !grow_sum) return ORBIQ_OK;

    // Allocate into temporary buffers first so OOM never leaves freed dangling pointers in cached CUDA Graphs.
    DeviceBuffer next_i8, next_sc, next_sum;
    if (grow_i8) {
        const orbiq_status_t st = next_i8.allocate(*driver_, need_i8);
        if (st != ORBIQ_OK) return fail(st, "Failed allocating scratch_xi8: " + driver_->last_error());
    }
    if (grow_sc) {
        const orbiq_status_t st = next_sc.allocate(*driver_, need_sc);
        if (st != ORBIQ_OK) return fail(st, "Failed allocating scratch_xsc: " + driver_->last_error());
    }
    if (grow_sum) {
        const orbiq_status_t st = next_sum.allocate(*driver_, need_sum);
        if (st != ORBIQ_OK) return fail(st, "Failed allocating scratch_xsum: " + driver_->last_error());
    }
    if (grow_i8)  scratch_xi8_  = std::move(next_i8);
    if (grow_sc)  scratch_xsc_  = std::move(next_sc);
    if (grow_sum) scratch_xsum_ = std::move(next_sum);
    if (on_scratch_realloc_) on_scratch_realloc_();
    return ORBIQ_OK;
}

orbiq_status_t CudaCodecBackend::ensure_scratch_moe(uint32_t max_slots, uint32_t out_dim) {
    if (!driver_ || !driver_->is_open()) return fail(ORBIQ_ERR_CUDA, "CudaDriver is not open");
    const size_t need_slots  = static_cast<size_t>(max_slots) * sizeof(int32_t);
    const size_t need_off    = static_cast<size_t>(max_slots + 1u) * sizeof(int32_t);
    const size_t need_ngrp   = sizeof(uint32_t);
    const size_t need_slot_y = static_cast<size_t>(max_slots) * out_dim * sizeof(float);
    const bool grow_s = (scratch_moe_sorted_slots_.size()  < need_slots);
    const bool grow_u = (scratch_moe_unique_eids_.size()   < need_slots);
    const bool grow_o = (scratch_moe_group_offsets_.size() < need_off);
    const bool grow_n = (scratch_moe_num_groups_.size()    < need_ngrp);
    const bool grow_y = (need_slot_y > 0u && scratch_moe_slot_y_.size() < need_slot_y);
    if (!grow_s && !grow_u && !grow_o && !grow_n && !grow_y) return ORBIQ_OK;

    DeviceBuffer ns, nu, no, nn, ny;
    if (grow_s) {
        const orbiq_status_t st = ns.allocate(*driver_, need_slots);
        if (st != ORBIQ_OK) return fail(st, "Failed allocating scratch_moe_sorted_slots");
    }
    if (grow_u) {
        const orbiq_status_t st = nu.allocate(*driver_, need_slots);
        if (st != ORBIQ_OK) return fail(st, "Failed allocating scratch_moe_unique_eids");
    }
    if (grow_o) {
        const orbiq_status_t st = no.allocate(*driver_, need_off);
        if (st != ORBIQ_OK) return fail(st, "Failed allocating scratch_moe_group_offsets");
    }
    if (grow_n) {
        const orbiq_status_t st = nn.allocate(*driver_, need_ngrp);
        if (st != ORBIQ_OK) return fail(st, "Failed allocating scratch_moe_num_groups");
    }
    if (grow_y) {
        const orbiq_status_t st = ny.allocate(*driver_, need_slot_y);
        if (st != ORBIQ_OK) return fail(st, "Failed allocating scratch_moe_slot_y");
    }
    if (grow_s) scratch_moe_sorted_slots_  = std::move(ns);
    if (grow_u) scratch_moe_unique_eids_   = std::move(nu);
    if (grow_o) scratch_moe_group_offsets_ = std::move(no);
    if (grow_n) scratch_moe_num_groups_    = std::move(nn);
    if (grow_y) scratch_moe_slot_y_        = std::move(ny);
    if (on_scratch_realloc_) on_scratch_realloc_();
    return ORBIQ_OK;
}

orbiq_status_t CudaCodecBackend::ensure_scratch_gu(size_t num_floats, StreamHandle stream) {
    if (!driver_ || !driver_->is_open()) return fail(ORBIQ_ERR_CUDA, "CudaDriver is not open");
    const size_t need = num_floats * sizeof(float);
    if (scratch_gu_g_.size() >= need && scratch_gu_u_.size() >= need) return ORBIQ_OK;
    DeviceBuffer ng, nu;
    if (scratch_gu_g_.size() < need) {
        const orbiq_status_t st = ng.allocate(*driver_, need);
        if (st != ORBIQ_OK) return fail(st, "Failed allocating scratch_gu_g: " + driver_->last_error());
        const orbiq_status_t zst = ng.zero(stream);
        if (zst != ORBIQ_OK) return zst;
    }
    if (scratch_gu_u_.size() < need) {
        const orbiq_status_t st = nu.allocate(*driver_, need);
        if (st != ORBIQ_OK) return fail(st, "Failed allocating scratch_gu_u: " + driver_->last_error());
        const orbiq_status_t zst = nu.zero(stream);
        if (zst != ORBIQ_OK) return zst;
    }
    if (ng.ptr() != 0ULL) scratch_gu_g_ = std::move(ng);
    if (nu.ptr() != 0ULL) scratch_gu_u_ = std::move(nu);
    if (on_scratch_realloc_) on_scratch_realloc_();
    return ORBIQ_OK;
}

orbiq_status_t CudaCodecBackend::reserve_scratch(uint32_t max_tokens, uint32_t max_k) {
    if (!driver_ || !driver_->is_open()) return fail(ORBIQ_ERR_CUDA, "CudaDriver is not open");
    if (max_tokens == 0u || max_k < 256u || (max_k % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "reserve_scratch requires max_tokens > 0 and max_k multiple of 256");
    }
    const size_t total = static_cast<size_t>(max_tokens) * static_cast<size_t>(max_k);
    orbiq_status_t st = ensure_scratch_f32(total);
    if (st != ORBIQ_OK) return st;
    st = ensure_scratch_q2(max_tokens, max_k);
    if (st != ORBIQ_OK) return st;
    st = ensure_scratch_gu(std::max<size_t>(max_k, 8192u), nullptr);
    if (st != ORBIQ_OK) return st;
    return ensure_scratch_moe(std::max<uint32_t>(max_tokens * 8u, 512u), max_k);
}

// =============================================================================
// External RHT-256 / RHT-Full Forward, Inverse & Quant-INT8
// =============================================================================

orbiq_status_t CudaCodecBackend::rht_forward(
    DevicePtr       x_in_f32,
    DevicePtr       x_out_f32,
    uint32_t        rows,
    uint32_t        K,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    if (rows == 0u) return ORBIQ_OK;
    if (!x_in_f32 || !x_out_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "rht_forward requires valid pointers and K multiple of 256");
    }
    const uint32_t n_blk = K >> 8u;
    if (n_blk > 65535u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "rht_forward K/256 exceeds CUDA gridDim.y limit 65535");
    }

    if (rht_mode == OMOE_RHT_NONE || rht_seed == 0ULL) {
        if (x_in_f32 != x_out_f32) {
            const size_t nbytes = static_cast<size_t>(rows) * K * sizeof(float);
            return driver_->memcpy_dtod_async(x_out_f32, x_in_f32, nbytes, stream);
        }
        return ORBIQ_OK;
    }

    int inverse = 0;
    if (rht_mode == OMOE_RHT_256 || K == 256u) {
        FunctionHandle fn = require_kernel("rht256_f32_kernel");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {&x_in_f32, &x_out_f32, &rows, &K, &rht_seed, &inverse};
        return driver_->launch_kernel(fn, rows, n_blk, 1u, 32u, 1u, 1u, 0u, stream, args);
    }

    if (rht_mode != OMOE_RHT_FULL || !is_power_of_two(K)) {
        return fail(ORBIQ_ERR_INVALID_ARG, "rht_forward RHT-Full requires power-of-two K >= 256");
    }

    const char* kname = nullptr;
    uint32_t n_thr = 256u;
    if (K == 512u)       { kname = "rht_full_f32_k512";  n_thr = 64u; }
    else if (K == 1024u) { kname = "rht_full_f32_k1024"; n_thr = 128u; }
    else if (K == 2048u) { kname = "rht_full_f32_k2048"; n_thr = 256u; }
    else if (K == 4096u) { kname = "rht_full_f32_k4096"; n_thr = 256u; }

    if (kname != nullptr) {
        FunctionHandle fn = require_kernel(kname);
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {&x_in_f32, &x_out_f32, &rows, &rht_seed, &inverse};
        return driver_->launch_kernel(fn, rows, 1u, 1u, n_thr, 1u, 1u, 0u, stream, args);
    }

    // Generic power-of-two K > 4096
    orbiq_status_t st = rht_forward(x_in_f32, x_out_f32, rows, K, rht_seed, OMOE_RHT_256, stream);
    if (st != ORBIQ_OK) return st;
    FunctionHandle fn_stage = require_kernel("fwht_blk_stage_f32");
    if (!fn_stage) return ORBIQ_ERR_NOT_FOUND;
    const float inv_sqrt_blk = 1.0f / std::sqrt(static_cast<float>(n_blk));
    uint32_t n_blk_arg = n_blk;
    for (uint32_t step = 1u; step < n_blk; step <<= 1u) {
        float sc = (step * 2u == n_blk) ? inv_sqrt_blk : 1.0f;
        uint32_t step_arg = step;
        void* args[] = {&x_out_f32, &rows, &n_blk_arg, &step_arg, &sc};
        st = driver_->launch_kernel(fn_stage, rows, n_blk >> 1u, 1u, 256u, 1u, 1u, 0u, stream, args);
        if (st != ORBIQ_OK) return st;
    }
    return ORBIQ_OK;
}

orbiq_status_t CudaCodecBackend::rht_inverse(
    DevicePtr       x_in_f32,
    DevicePtr       x_out_f32,
    uint32_t        rows,
    uint32_t        K,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    if (rows == 0u) return ORBIQ_OK;
    if (!x_in_f32 || !x_out_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "rht_inverse requires valid pointers and K multiple of 256");
    }
    const uint32_t n_blk = K >> 8u;
    if (n_blk > 65535u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "rht_inverse K/256 exceeds CUDA gridDim.y limit 65535");
    }

    if (rht_mode == OMOE_RHT_NONE || rht_seed == 0ULL) {
        if (x_in_f32 != x_out_f32) {
            const size_t nbytes = static_cast<size_t>(rows) * K * sizeof(float);
            return driver_->memcpy_dtod_async(x_out_f32, x_in_f32, nbytes, stream);
        }
        return ORBIQ_OK;
    }

    int inverse = 1;
    if (rht_mode == OMOE_RHT_256 || K == 256u) {
        FunctionHandle fn = require_kernel("rht256_f32_kernel");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {&x_in_f32, &x_out_f32, &rows, &K, &rht_seed, &inverse};
        return driver_->launch_kernel(fn, rows, n_blk, 1u, 32u, 1u, 1u, 0u, stream, args);
    }

    if (rht_mode != OMOE_RHT_FULL || !is_power_of_two(K)) {
        return fail(ORBIQ_ERR_INVALID_ARG, "rht_inverse RHT-Full requires power-of-two K >= 256");
    }

    const char* kname = nullptr;
    uint32_t n_thr = 256u;
    if (K == 512u)       { kname = "rht_full_f32_k512";  n_thr = 64u; }
    else if (K == 1024u) { kname = "rht_full_f32_k1024"; n_thr = 128u; }
    else if (K == 2048u) { kname = "rht_full_f32_k2048"; n_thr = 256u; }
    else if (K == 4096u) { kname = "rht_full_f32_k4096"; n_thr = 256u; }

    if (kname != nullptr) {
        FunctionHandle fn = require_kernel(kname);
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {&x_in_f32, &x_out_f32, &rows, &rht_seed, &inverse};
        return driver_->launch_kernel(fn, rows, 1u, 1u, n_thr, 1u, 1u, 0u, stream, args);
    }

    // Generic power-of-two K > 4096: run block-axis FWHT in scratch, then rht256_inv into x_out_f32
    const size_t total = static_cast<size_t>(rows) * K;
    orbiq_status_t st = ensure_scratch_f32(total);
    if (st != ORBIQ_OK) return st;
    DevicePtr buf = scratch_rot_f32_.ptr();
    st = driver_->memcpy_dtod_async(buf, x_in_f32, total * sizeof(float), stream);
    if (st != ORBIQ_OK) return st;

    FunctionHandle fn_stage = require_kernel("fwht_blk_stage_f32");
    if (!fn_stage) return ORBIQ_ERR_NOT_FOUND;
    const float inv_sqrt_blk = 1.0f / std::sqrt(static_cast<float>(n_blk));
    uint32_t n_blk_arg = n_blk;
    for (uint32_t step = 1u; step < n_blk; step <<= 1u) {
        float sc = (step * 2u == n_blk) ? inv_sqrt_blk : 1.0f;
        uint32_t step_arg = step;
        void* args[] = {&buf, &rows, &n_blk_arg, &step_arg, &sc};
        st = driver_->launch_kernel(fn_stage, rows, n_blk >> 1u, 1u, 256u, 1u, 1u, 0u, stream, args);
        if (st != ORBIQ_OK) return st;
    }
    return rht_inverse(buf, x_out_f32, rows, K, rht_seed, OMOE_RHT_256, stream);
}

orbiq_status_t CudaCodecBackend::rht256_quant_i8(
    DevicePtr       x_in_f32,
    DevicePtr       q_out_i8,
    DevicePtr       scales_out_f32,
    DevicePtr       sum_x_out_i32,
    uint32_t        rows,
    uint32_t        K,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    if (rows == 0u) return ORBIQ_OK;
    if (!x_in_f32 || !q_out_i8 || !scales_out_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "rht256_quant_i8 requires valid pointers and K multiple of 256");
    }
    const uint32_t n_blk = K >> 8u;
    if (n_blk > 65535u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "rht256_quant_i8 K/256 exceeds 65535");
    }

    const uint64_t eff_seed = (rht_mode == OMOE_RHT_NONE) ? 0ULL : rht_seed;
    if (rht_mode == OMOE_RHT_FULL && eff_seed != 0ULL && K > 256u) {
        if (!is_power_of_two(K)) {
            return fail(ORBIQ_ERR_INVALID_ARG, "rht256_quant_i8 RHT-Full requires power-of-two K");
        }
        const char* kname = nullptr;
        uint32_t n_thr = 256u;
        if (K == 512u)       { kname = "rht_full_quant_i8_k512";  n_thr = 64u; }
        else if (K == 1024u) { kname = "rht_full_quant_i8_k1024"; n_thr = 128u; }
        else if (K == 2048u) { kname = "rht_full_quant_i8_k2048"; n_thr = 256u; }
        else if (K == 4096u) { kname = "rht_full_quant_i8_k4096"; n_thr = 256u; }

        if (kname != nullptr) {
            FunctionHandle fn = require_kernel(kname);
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            uint64_t seed_arg = eff_seed;
            void* args[] = {&x_in_f32, &q_out_i8, &scales_out_f32, &sum_x_out_i32, &rows, &seed_arg};
            return driver_->launch_kernel(fn, rows, 1u, 1u, n_thr, 1u, 1u, 0u, stream, args);
        }

        // Power-of-two K > 4096: rotate in scratch then quantize with seed=0
        orbiq_status_t st = ensure_scratch_f32(static_cast<size_t>(rows) * K);
        if (st != ORBIQ_OK) return st;
        st = rht_forward(x_in_f32, scratch_rot_f32_.ptr(), rows, K, eff_seed, OMOE_RHT_FULL, stream);
        if (st != ORBIQ_OK) return st;
        FunctionHandle fn = require_kernel("rht256_quant_i8_sum_kernel");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        DevicePtr rot_ptr = scratch_rot_f32_.ptr();
        uint64_t zero_seed = 0ULL;
        void* args[] = {&rot_ptr, &q_out_i8, &scales_out_f32, &sum_x_out_i32, &rows, &K, &zero_seed};
        return driver_->launch_kernel(fn, rows, n_blk, 1u, 32u, 1u, 1u, 0u, stream, args);
    }

    FunctionHandle fn = require_kernel("rht256_quant_i8_sum_kernel");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    uint64_t seed_arg = eff_seed;
    void* args[] = {&x_in_f32, &q_out_i8, &scales_out_f32, &sum_x_out_i32, &rows, &K, &seed_arg};
    return driver_->launch_kernel(fn, rows, n_blk, 1u, 32u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::rmsnorm_rht256_quant_i8(
    DevicePtr       x_in_f32,
    DevicePtr       norm_w,
    float           eps,
    bool            zero_centered,
    bool            w_is_f32,
    DevicePtr       out_norm_or_null,
    DevicePtr       q_out_i8,
    DevicePtr       scales_out_f32,
    DevicePtr       sum_x_out_i32,
    uint32_t        rows,
    uint32_t        K,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    return axpy_rmsnorm_rht256_quant_i8(
        x_in_f32, 0ULL, 0ULL, norm_w, eps, zero_centered, w_is_f32,
        out_norm_or_null, q_out_i8, scales_out_f32, sum_x_out_i32,
        rows, K, rht_seed, rht_mode, stream);
}

orbiq_status_t CudaCodecBackend::axpy_rmsnorm_rht256_quant_i8(
    DevicePtr       h_in_f32,
    DevicePtr       res_add_or_null,
    DevicePtr       out_h_or_null,
    DevicePtr       norm_w,
    float           eps,
    bool            zero_centered,
    bool            w_is_f32,
    DevicePtr       out_norm_or_null,
    DevicePtr       q_out_i8,
    DevicePtr       scales_out_f32,
    DevicePtr       sum_x_out_i32,
    uint32_t        rows,
    uint32_t        K,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    if (rows == 0u) return ORBIQ_OK;
    if (!h_in_f32 || !q_out_i8 || !scales_out_f32 || K != 2048u ||
        (rht_mode != OMOE_RHT_NONE && rht_mode != OMOE_RHT_256 && rht_mode != OMOE_RHT_FULL)) {
        return fail(ORBIQ_ERR_INVALID_ARG, "axpy_rmsnorm_rht256_quant_i8 requires K==2048 and valid pointers");
    }
    FunctionHandle fn = require_kernel("rht_axpy_rmsnorm_quant_i8_k2048");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    int32_t zc_i32 = zero_centered ? 1 : 0;
    int32_t f32_i32 = w_is_f32 ? 1 : 0;
    uint64_t seed_arg = rht_seed;
    uint32_t mode_u32 = (rht_mode == OMOE_RHT_FULL) ? 2u : ((rht_mode == OMOE_RHT_256) ? 1u : 0u);
    void* args[] = {
        &h_in_f32, &res_add_or_null, &out_h_or_null, &norm_w, &eps, &zc_i32, &f32_i32,
        &out_norm_or_null, &q_out_i8, &scales_out_f32, &sum_x_out_i32, &rows, &seed_arg, &mode_u32
    };
    return driver_->launch_kernel(fn, rows, 1u, 1u, 256u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::mtp_eh_cat_rht256_quant_i8(
    DevicePtr       h_f32,
    DevicePtr       code_ptr_or_null,
    int32_t         direct_code,
    bool            is_sem,
    DevicePtr       emb_table_f16,
    int32_t         vocab_size,
    DevicePtr       unseen_f32_or_null,
    DevicePtr       enorm_w,
    DevicePtr       hnorm_w,
    bool            w_is_f32,
    float           eps,
    bool            zero_centered,
    DevicePtr       sem_slot_ids_or_null,
    DevicePtr       q_out_i8,
    DevicePtr       scales_out_f32,
    DevicePtr       sum_x_out_i32,
    uint32_t        rows,
    uint32_t        H_dim,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    if (rows == 0u) return ORBIQ_OK;
    if (!h_f32 || !q_out_i8 || !scales_out_f32 || H_dim != 2048u ||
        (rht_mode != OMOE_RHT_NONE && rht_mode != OMOE_RHT_256 && rht_mode != OMOE_RHT_FULL)) {
        return fail(ORBIQ_ERR_INVALID_ARG, "mtp_eh_cat_rht256_quant_i8 requires H==2048 and valid pointers");
    }
    FunctionHandle fn = require_kernel("mtp_eh_cat_rht256_quant_i8_k2048");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    int32_t is_sem_i32 = is_sem ? 1 : 0;
    int32_t f32_i32    = w_is_f32 ? 1 : 0;
    int32_t zc_i32     = zero_centered ? 1 : 0;
    uint64_t seed_arg  = rht_seed;
    uint32_t mode_u32  = (rht_mode == OMOE_RHT_FULL) ? 2u : ((rht_mode == OMOE_RHT_256) ? 1u : 0u);
    void* args[] = {
        &h_f32, &code_ptr_or_null, &direct_code, &is_sem_i32, &emb_table_f16, &vocab_size,
        &unseen_f32_or_null, &enorm_w, &hnorm_w, &f32_i32, &eps, &zc_i32,
        &sem_slot_ids_or_null, &q_out_i8, &scales_out_f32, &sum_x_out_i32,
        &rows, &seed_arg, &mode_u32
    };
    return driver_->launch_kernel(fn, rows, 1u, 1u, 512u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::mtp_eh_cat_rht256_quant_u4_gemv(
    DevicePtr       h_f32,
    DevicePtr       code_ptr_or_null,
    int32_t         direct_code,
    bool            is_sem,
    DevicePtr       emb_table_f16,
    int32_t         vocab_size,
    DevicePtr       unseen_f32_or_null,
    DevicePtr       enorm_w,
    DevicePtr       hnorm_w,
    bool            w_is_f32,
    float           eps,
    bool            zero_centered,
    DevicePtr       sem_slot_ids_or_null,
    DevicePtr       w_u4,
    DevicePtr       w_sc_u32,
    DevicePtr       y_out_f32,
    uint32_t        rows,
    uint32_t        M_out,
    uint32_t        H_dim,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    if (rows == 0u || M_out == 0u) return ORBIQ_OK;
    if (!w_u4 || !w_sc_u32 || !y_out_f32 || H_dim != 2048u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "mtp_eh_cat_rht256_quant_u4_gemv invalid arguments");
    }
    const uint32_t K = 2u * H_dim;
    orbiq_status_t st = ensure_scratch_q2(rows, K);
    if (st != ORBIQ_OK) return st;
    st = mtp_eh_cat_rht256_quant_i8(
        h_f32, code_ptr_or_null, direct_code, is_sem, emb_table_f16, vocab_size,
        unseen_f32_or_null, enorm_w, hnorm_w, w_is_f32, eps, zero_centered,
        sem_slot_ids_or_null, scratch_xi8_.ptr(), scratch_xsc_.ptr(), 0ULL,
        rows, H_dim, rht_seed, rht_mode, stream);
    if (st != ORBIQ_OK) return st;
    return (rows == 1u)
        ? dense_gemv_prerot_u4(w_u4, w_sc_u32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), y_out_f32, M_out, K, stream)
        : dense_gemm_prerot_u4(w_u4, w_sc_u32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), y_out_f32, rows, M_out, K, stream);
}

orbiq_status_t CudaCodecBackend::rht_moe_down_prep_dev(
    omoe_codec_id_t codec,
    DevicePtr       d_layer_table,
    DevicePtr       d_topk_ids_i32,
    DevicePtr       h_in_f32,
    DevicePtr       h_out_data,
    DevicePtr       h_out_scales,
    DevicePtr       h_out_sum,
    uint32_t        batch_size,
    uint32_t        top_k,
    uint32_t        inter_stride,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream,
    uint32_t        num_experts
) {
    if (batch_size == 0u || top_k == 0u) return ORBIQ_OK;
    if (!d_layer_table || !d_topk_ids_i32 || !h_in_f32 || !h_out_data) {
        return fail(ORBIQ_ERR_INVALID_ARG, "rht_moe_down_prep_dev received null device pointer");
    }
    if (inter_stride < 256u || (inter_stride % 256u) != 0u || inter_stride > 4096u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "rht_moe_down_prep_dev requires inter_stride multiple of 256 in [256, 4096]");
    }
    const uint64_t slots64 = static_cast<uint64_t>(batch_size) * top_k;
    if (slots64 > std::numeric_limits<uint32_t>::max()) {
        return fail(ORBIQ_ERR_INVALID_ARG, "rht_moe_down_prep_dev batch_size * top_k overflow");
    }
    uint32_t n_slots = static_cast<uint32_t>(slots64);
    uint32_t mode_u32 = static_cast<uint32_t>(rht_mode);
    const bool small = (inter_stride <= 512u);

    if (is_q2_codec(codec)) {
        if (!h_out_scales) {
            return fail(ORBIQ_ERR_INVALID_ARG, "rht_moe_down_prep_dev Q2 path requires h_out_scales");
        }
        FunctionHandle fn = require_kernel(small ? "rht_moe_down_prep_q2_512" : "rht_moe_down_prep_q2_gen");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {
            &d_layer_table, &d_topk_ids_i32, &h_in_f32,
            &h_out_data, &h_out_scales, &h_out_sum,
            &n_slots, &inter_stride, &rht_seed, &mode_u32, &num_experts
        };
        return driver_->launch_kernel(fn, n_slots, 1u, 1u, small ? 64u : 256u, 1u, 1u, 0u, stream, args);
    }

    if (codec == OMOE_CODEC_Q4_KWT_L16 || codec == OMOE_CODEC_RAW) {
        FunctionHandle fn = require_kernel(small ? "rht_moe_down_prep_f32_512" : "rht_moe_down_prep_f32_gen");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {
            &d_layer_table, &d_topk_ids_i32, &h_in_f32, &h_out_data,
            &n_slots, &inter_stride, &rht_seed, &mode_u32, &num_experts
        };
        return driver_->launch_kernel(fn, n_slots, 1u, 1u, small ? 64u : 256u, 1u, 1u, 0u, stream, args);
    }

    return fail(ORBIQ_ERR_UNSUPPORTED, "Unsupported codec for rht_moe_down_prep_dev");
}

// =============================================================================
// Fused DeltaNet Gated RMSNorm + RHT + INT8 Quant + GPU Warp-Tile Repacking
// =============================================================================

orbiq_status_t CudaCodecBackend::gdn_gnorm_rht_quant_i8_k4096(
    DevicePtr       y_in,
    DevicePtr       z_in,
    DevicePtr       norm_w,
    bool            norm_w_is_f32,
    float           eps,
    DevicePtr       q_out_i8,
    DevicePtr       scales_out_f32,
    DevicePtr       sum_x_out_i32,
    uint32_t        rows,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    if (rows == 0u) return ORBIQ_OK;
    if (!y_in || !z_in || !q_out_i8 || !scales_out_f32) {
        return fail(ORBIQ_ERR_INVALID_ARG, "gdn_gnorm_rht_quant_i8_k4096 invalid arguments");
    }
    const bool use_256 = (rht_mode != OMOE_RHT_FULL);
    FunctionHandle fn = require_kernel(use_256 ? "orbiq_gdn_gnorm_rht256_quant_i8_k4096"
                                               : "orbiq_gdn_gnorm_rht_quant_i8_k4096");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    int32_t nw32 = norm_w_is_f32 ? 1 : 0;
    uint32_t rmode = static_cast<uint32_t>(rht_mode);
    void* args[] = {
        &y_in, &z_in, &norm_w, &nw32, &eps,
        &q_out_i8, &scales_out_f32, &sum_x_out_i32,
        &rows, &rht_seed, &rmode
    };
    return driver_->launch_kernel(
        fn, rows, use_256 ? 16u : 1u, 1u, use_256 ? 32u : 512u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::repack_tiles(
    omoe_codec_id_t codec,
    DevicePtr       row_major_in,
    DevicePtr       warp_tiles_out,
    uint32_t        M,
    uint32_t        K,
    StreamHandle    stream
) {
    if (M == 0u) return ORBIQ_OK;
    if (!row_major_in || !warp_tiles_out || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "repack_tiles requires valid pointers and K multiple of 256");
    }
    const uint32_t mt_cnt = (M + 31u) >> 5u;
    const uint32_t n_b256 = K >> 8u;
    void* args[] = {&row_major_in, &warp_tiles_out, &M, &K};

    if (is_q2_codec(codec)) {
        FunctionHandle fn = require_kernel("repack_q2_tiles_u32");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        return driver_->launch_kernel(fn, mt_cnt, n_b256, 1u, 128u, 1u, 1u, 0u, stream, args);
    }
    if (codec == OMOE_CODEC_Q4_KWT_L16) {
        FunctionHandle fn = require_kernel("repack_q4_tiles_u32");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        return driver_->launch_kernel(fn, mt_cnt, n_b256, 1u, 256u, 1u, 1u, 0u, stream, args);
    }
    return fail(ORBIQ_ERR_UNSUPPORTED, "Unsupported codec for repack_tiles");
}

orbiq_status_t CudaCodecBackend::repack_q4_scales(
    DevicePtr    row_major_scales_in,
    DevicePtr    tiled_scales_out,
    uint32_t     M,
    uint32_t     K,
    StreamHandle stream
) {
    if (M == 0u) return ORBIQ_OK;
    if (!row_major_scales_in || !tiled_scales_out || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "repack_q4_scales requires valid pointers and K multiple of 256");
    }
    FunctionHandle fn = require_kernel("repack_q4_scales_u16");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t mt_cnt = (M + 31u) >> 5u;
    const uint32_t n_b256 = K >> 8u;
    const uint32_t gy = (n_b256 + 7u) >> 3u;
    void* args[] = {&row_major_scales_in, &tiled_scales_out, &M, &K};
    return driver_->launch_kernel(fn, mt_cnt, gy, 1u, 256u, 1u, 1u, 0u, stream, args);
}

// =============================================================================
// Dense GEMV (B = 1) & Multi-Column Batched Prefill GEMM (N >= 1)
// =============================================================================

orbiq_status_t CudaCodecBackend::dense_gemv_prerot_q4(
    DevicePtr             w_tiles,
    DevicePtr             scales,
    const CodecLutDevice& lut,
    DevicePtr             x_rot_f32,
    DevicePtr             y_f32,
    uint32_t              M,
    uint32_t              K,
    StreamHandle          stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w_tiles || !scales || !lut.ptr || !x_rot_f32 || !y_f32 || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_q4 invalid arguments");
    }
    DevicePtr x_aligned = x_rot_f32;
    if ((x_aligned & 15ULL) != 0ULL) {
        orbiq_status_t st = ensure_scratch_f32(K);
        if (st != ORBIQ_OK) return st;
        st = driver_->memcpy_dtod_async(scratch_rot_f32_.ptr(), x_rot_f32, static_cast<size_t>(K) * sizeof(float), stream);
        if (st != ORBIQ_OK) return st;
        x_aligned = scratch_rot_f32_.ptr();
    }
    FunctionHandle fn = require_kernel("gemv_dense_kwt_q4_l16");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t mt_cnt = (M + 31u) >> 5u;
    const uint32_t n_b256 = K >> 8u;
    uint32_t split_k = 1u;
    uint32_t gx = mt_cnt;
    if (n_b256 == 2u) {
        // 128-thread CTA handles 2 mt tiles (2 warps/tile -> 32 blocks for M=2048, 0 atomics)
        gx = (mt_cnt + 1u) >> 1u;
    } else if (mt_cnt < 120u && n_b256 >= 8u) {
        // Saturate all SMs on smaller-M / larger-K shapes ([512x2048], [2048x4096], [2048x6144])
        const uint32_t max_sk  = n_b256 >> 2u; // >= 4 b-blocks (1/warp) per split
        const uint32_t want_sk = (120u + mt_cnt - 1u) / mt_cnt;
        split_k = std::min(max_sk, std::max<uint32_t>(1u, want_sk));
    }
    if (split_k > 1u) {
        const orbiq_status_t zst = driver_->memset_d8_async(
            y_f32, 0u, static_cast<size_t>(M) * sizeof(float), stream);
        if (zst != ORBIQ_OK) return zst;
    }
    DevicePtr lut_ptr = lut.ptr;
    void* args[] = {&w_tiles, &scales, &lut_ptr, &x_aligned, &y_f32, &M, &K, &split_k};
    return driver_->launch_kernel(fn, gx, split_k, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemm_prerot_q4(
    DevicePtr             w_tiles,
    DevicePtr             scales,
    const CodecLutDevice& lut,
    DevicePtr             X_rot_f32,
    DevicePtr             Y_batch_f32,
    uint32_t              N_tokens,
    uint32_t              M,
    uint32_t              K,
    StreamHandle          stream
) {
    if (N_tokens == 0u || M == 0u || K == 0u) return ORBIQ_OK;
    if (N_tokens == 1u) {
        return dense_gemv_prerot_q4(w_tiles, scales, lut, X_rot_f32, Y_batch_f32, M, K, stream);
    }
    if (!w_tiles || !scales || !lut.ptr || !X_rot_f32 || !Y_batch_f32 || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemm_prerot_q4 invalid arguments");
    }
    if (N_tokens >= 16u) {
        const bool use_bm16 = (N_tokens < 24u) || (M <= 1024u);
        FunctionHandle fn = require_kernel(use_bm16 ? "gemm_dense_kwt_q4_l16_tc_bm16" : "gemm_dense_kwt_q4_l16_tc_bm32");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        const uint32_t bm = use_bm16 ? 16u : 32u;
        const uint32_t gx = (M + 31u) >> 5u;
        const uint32_t gy = (N_tokens + bm - 1u) / bm;
        DevicePtr lut_ptr = lut.ptr;
        void* args[] = {&w_tiles, &scales, &lut_ptr, &X_rot_f32, &Y_batch_f32, &N_tokens, &M, &K};
        return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
    }
    FunctionHandle fn = require_kernel("gemm_dense_kwt_q4_l16");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t gx = (M + 127u) >> 7u;
    const uint32_t gy = (N_tokens + 7u) >> 3u;
    DevicePtr lut_ptr = lut.ptr;
    void* args[] = {&w_tiles, &scales, &lut_ptr, &X_rot_f32, &Y_batch_f32, &N_tokens, &M, &K};
    return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::unpack_q4_to_i8_b256(
    DevicePtr             row_major_w_u32,
    DevicePtr             row_major_s_fp16,
    const CodecLutDevice& lut,
    DevicePtr             out_w_i8,
    DevicePtr             out_w_sc_fp16,
    uint32_t              M,
    uint32_t              K,
    StreamHandle          stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!row_major_w_u32 || !row_major_s_fp16 || !lut.ptr || !out_w_i8 || !out_w_sc_fp16 ||
        K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "unpack_q4_to_i8_b256 invalid arguments");
    }
    FunctionHandle fn = require_kernel("unpack_q4_l16_to_i8_b256");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t gx = (M + 3u) >> 2u;
    const uint32_t gy = K >> 8u;
    DevicePtr lut_ptr = lut.ptr;
    void* args[] = {&row_major_w_u32, &row_major_s_fp16, &lut_ptr, &out_w_i8, &out_w_sc_fp16, &M, &K};
    return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_prerot_i8(
    DevicePtr    w_i8,
    DevicePtr    w_sc_fp16,
    DevicePtr    x_i8,
    DevicePtr    x_sc_f32,
    DevicePtr    y_f32,
    uint32_t     M,
    uint32_t     K,
    StreamHandle stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w_i8 || !w_sc_fp16 || !x_i8 || !x_sc_f32 || !y_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_i8 invalid arguments");
    }
    if (M <= 4160u && (K >> 8u) >= 8u) {
        FunctionHandle fn = require_kernel("gemv_dense_i8_b256_kpar");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {&w_i8, &w_sc_fp16, &x_i8, &x_sc_f32, &y_f32, &M, &K};
        return driver_->launch_kernel(fn, M, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
    }
    FunctionHandle fn = require_kernel("gemv_dense_i8_b256");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t gx = (M + 1u) >> 1u;
    void* args[] = {&w_i8, &w_sc_fp16, &x_i8, &x_sc_f32, &y_f32, &M, &K};
    return driver_->launch_kernel(fn, gx, 1u, 1u, 64u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemm_prerot_i8(
    DevicePtr    w_i8,
    DevicePtr    w_sc_fp16,
    DevicePtr    X_i8,
    DevicePtr    X_sc_f32,
    DevicePtr    Y_batch_f32,
    uint32_t     N_tokens,
    uint32_t     M,
    uint32_t     K,
    StreamHandle stream
) {
    if (N_tokens == 0u || M == 0u || K == 0u) return ORBIQ_OK;
    if (N_tokens == 1u) {
        return dense_gemv_prerot_i8(w_i8, w_sc_fp16, X_i8, X_sc_f32, Y_batch_f32, M, K, stream);
    }
    if (!w_i8 || !w_sc_fp16 || !X_i8 || !X_sc_f32 || !Y_batch_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemm_prerot_i8 invalid arguments");
    }
    if (N_tokens >= 16u) {
        const bool use_bm16 = (N_tokens < 24u) || (M <= 1024u);
        FunctionHandle fn = require_kernel(use_bm16 ? "gemm_dense_i8_b256_tc_bm16" : "gemm_dense_i8_b256_tc_bm32");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        const uint32_t bm = use_bm16 ? 16u : 32u;
        const uint32_t gx = (M + 31u) >> 5u;
        const uint32_t gy = (N_tokens + bm - 1u) / bm;
        void* args[] = {&w_i8, &w_sc_fp16, &X_i8, &X_sc_f32, &Y_batch_f32, &N_tokens, &M, &K};
        return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
    }
    FunctionHandle fn = require_kernel("gemm_dense_i8_b256");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t gx = (M + 7u) >> 3u;
    const uint32_t gy = (N_tokens + 7u) >> 3u;
    void* args[] = {&w_i8, &w_sc_fp16, &X_i8, &X_sc_f32, &Y_batch_f32, &N_tokens, &M, &K};
    return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_i8_b256(
    DevicePtr       w_i8,
    DevicePtr       w_sc_fp16,
    DevicePtr       x_f32,
    DevicePtr       y_f32,
    uint32_t        M,
    uint32_t        K,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w_i8 || !w_sc_fp16 || !x_f32 || !y_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_i8_b256 invalid arguments");
    }
    orbiq_status_t st = ensure_scratch_q2(1u, K);
    if (st != ORBIQ_OK) return st;
    st = rht256_quant_i8(x_f32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), 0ULL, 1u, K, rht_seed, rht_mode, stream);
    if (st != ORBIQ_OK) return st;
    return dense_gemv_prerot_i8(w_i8, w_sc_fp16, scratch_xi8_.ptr(), scratch_xsc_.ptr(), y_f32, M, K, stream);
}

orbiq_status_t CudaCodecBackend::dense_gemm_i8_b256(
    DevicePtr       w_i8,
    DevicePtr       w_sc_fp16,
    DevicePtr       X_batch_f32,
    DevicePtr       Y_batch_f32,
    uint32_t        N_tokens,
    uint32_t        M,
    uint32_t        K,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    if (N_tokens == 0u || M == 0u || K == 0u) return ORBIQ_OK;
    if (N_tokens == 1u) {
        return dense_gemv_i8_b256(w_i8, w_sc_fp16, X_batch_f32, Y_batch_f32, M, K, rht_seed, rht_mode, stream);
    }
    if (!w_i8 || !w_sc_fp16 || !X_batch_f32 || !Y_batch_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemm_i8_b256 invalid arguments");
    }
    orbiq_status_t st = ensure_scratch_q2(N_tokens, K);
    if (st != ORBIQ_OK) return st;
    st = rht256_quant_i8(X_batch_f32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), 0ULL, N_tokens, K, rht_seed, rht_mode, stream);
    if (st != ORBIQ_OK) return st;
    return dense_gemm_prerot_i8(w_i8, w_sc_fp16, scratch_xi8_.ptr(), scratch_xsc_.ptr(), Y_batch_f32, N_tokens, M, K, stream);
}

orbiq_status_t CudaCodecBackend::unpack_q4_to_u6_b256(
    DevicePtr             row_major_w_u32,
    DevicePtr             row_major_s_fp16,
    const CodecLutDevice& lut,
    DevicePtr             out_w_u6,
    DevicePtr             out_w_sc_u32,
    uint32_t              M,
    uint32_t              K,
    StreamHandle          stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!row_major_w_u32 || !row_major_s_fp16 || !lut.ptr || !out_w_u6 || !out_w_sc_u32 ||
        K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "unpack_q4_to_u6_b256 invalid arguments");
    }
    FunctionHandle fn = require_kernel("unpack_q4_l16_to_u6_b256");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t gx = (M + 3u) >> 2u;
    const uint32_t gy = K >> 8u;
    DevicePtr lut_ptr = lut.ptr;
    void* args[] = {&row_major_w_u32, &row_major_s_fp16, &lut_ptr, &out_w_u6, &out_w_sc_u32, &M, &K};
    return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::unpack_q4_to_u6_b256_t32(
    DevicePtr             row_major_w_u32,
    DevicePtr             row_major_s_fp16,
    const CodecLutDevice& lut,
    DevicePtr             out_w_u6,
    DevicePtr             out_w_sc_u32,
    uint32_t              M,
    uint32_t              K,
    StreamHandle          stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!row_major_w_u32 || !row_major_s_fp16 || !lut.ptr || !out_w_u6 || !out_w_sc_u32 ||
        (M % 32u) != 0u || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "unpack_q4_to_u6_b256_t32 invalid arguments");
    }
    FunctionHandle fn = require_kernel("unpack_q4_l16_to_u6_b256_t32");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t gx = (M + 3u) >> 2u;
    const uint32_t gy = K >> 8u;
    DevicePtr lut_ptr = lut.ptr;
    void* args[] = {&row_major_w_u32, &row_major_s_fp16, &lut_ptr, &out_w_u6, &out_w_sc_u32, &M, &K};
    return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_prerot_u6(
    DevicePtr    w_u6,
    DevicePtr    w_sc_u32,
    DevicePtr    x_i8,
    DevicePtr    x_sc_f32,
    DevicePtr    x_sum_i32,
    DevicePtr    y_f32,
    uint32_t     M,
    uint32_t     K,
    StreamHandle stream,
    bool         tiled32
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w_u6 || !w_sc_u32 || !x_i8 || !x_sc_f32 || !x_sum_i32 || !y_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u6 invalid arguments");
    }
    if (tiled32) {
        if ((M % 32u) != 0u) return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u6 tiled32 requires M%32==0");
        const uint32_t mt_cnt = (M + 31u) >> 5u;
        const uint32_t n_b256 = K >> 8u;
        if (mt_cnt >= 48u && mt_cnt < 96u) {
            FunctionHandle fn8 = require_kernel("gemv_dense_u6_b256_t32_w8");
            if (!fn8) return ORBIQ_ERR_NOT_FOUND;
            void* args[] = {&w_u6, &w_sc_u32, &x_i8, &x_sc_f32, &x_sum_i32, &y_f32, &M, &K};
            return driver_->launch_kernel(fn8, mt_cnt, 1u, 1u, 256u, 1u, 1u, 0u, stream, args);
        }
        FunctionHandle fn = require_kernel("gemv_dense_u6_b256_t32");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        uint32_t split_b = 1u;
        if (mt_cnt < 48u && n_b256 >= 2u) {
            const uint32_t want_sb = (128u + mt_cnt - 1u) / mt_cnt;
            split_b = std::min(n_b256, std::max<uint32_t>(1u, want_sb));
        }
        if (split_b > 1u) {
            const orbiq_status_t zst = driver_->memset_d8_async(
                y_f32, 0u, static_cast<size_t>(M) * sizeof(float), stream);
            if (zst != ORBIQ_OK) return zst;
        }
        void* args[] = {&w_u6, &w_sc_u32, &x_i8, &x_sc_f32, &x_sum_i32, &y_f32, &M, &K, &split_b};
        return driver_->launch_kernel(fn, mt_cnt, split_b, 1u, 128u, 1u, 1u, 0u, stream, args);
    }
    if (!(M <= 768u && M >= 384u && (M & 1u) == 0u) &&
        ((M <= 8192u && (K >> 8u) >= 8u) || (M <= 2048u && (K >> 8u) >= 4u))) {
        FunctionHandle fn = require_kernel("gemv_dense_u6_b256_kpar64");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {&w_u6, &w_sc_u32, &x_i8, &x_sc_f32, &x_sum_i32, &y_f32, &M, &K};
        return driver_->launch_kernel(fn, M, 1u, 1u, 64u, 1u, 1u, 0u, stream, args);
    }
    FunctionHandle fn = require_kernel("gemv_dense_u6_b256");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t gx = (M + 1u) >> 1u;
    void* args[] = {&w_u6, &w_sc_u32, &x_i8, &x_sc_f32, &x_sum_i32, &y_f32, &M, &K};
    return driver_->launch_kernel(fn, gx, 1u, 1u, 64u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_prerot_u6_gu_swiglu(
    DevicePtr    w1_u6,
    DevicePtr    w1_sc_u32,
    DevicePtr    w3_u6,
    DevicePtr    w3_sc_u32,
    DevicePtr    x_i8,
    DevicePtr    x_sc_f32,
    DevicePtr    x_sum_i32,
    DevicePtr    act_out_f32,
    uint32_t     M,
    uint32_t     K,
    StreamHandle stream,
    bool         tiled32
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w1_u6 || !w1_sc_u32 || !w3_u6 || !w3_sc_u32 ||
        !x_i8 || !x_sc_f32 || !x_sum_i32 || !act_out_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u6_gu_swiglu invalid arguments");
    }
    if (tiled32) {
        if ((M % 32u) != 0u) return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u6_gu_swiglu tiled32 requires M%32==0");
        const uint32_t mt_cnt = (M + 31u) >> 5u;
        const uint32_t n_b256 = K >> 8u;
        if (mt_cnt < 48u && n_b256 >= 2u) {
            uint32_t split_b = std::min(n_b256, std::max<uint32_t>(1u, (128u + mt_cnt - 1u) / mt_cnt));
            if (split_b > 1u) {
                const orbiq_status_t sst = ensure_scratch_gu(M, stream);
                if (sst != ORBIQ_OK) return sst;
                FunctionHandle fn_sp  = require_kernel("gemv_dense_u6_b256_t32_gu_split");
                FunctionHandle fn_act = require_kernel("silu_mul_and_zero_f32");
                if (!fn_sp || !fn_act) return ORBIQ_ERR_NOT_FOUND;
                DevicePtr g_ptr = scratch_gu_g_.ptr();
                DevicePtr u_ptr = scratch_gu_u_.ptr();
                void* args_sp[] = {
                    &w1_u6, &w1_sc_u32, &w3_u6, &w3_sc_u32,
                    &x_i8, &x_sc_f32, &x_sum_i32, &g_ptr, &u_ptr, &M, &K, &split_b
                };
                const orbiq_status_t lst = driver_->launch_kernel(
                    fn_sp, mt_cnt, split_b, 1u, 128u, 1u, 1u, 0u, stream, args_sp);
                if (lst != ORBIQ_OK) return lst;
                const uint32_t gx_act = (M + 127u) >> 7u;
                void* args_act[] = {&g_ptr, &u_ptr, &act_out_f32, &M};
                return driver_->launch_kernel(fn_act, gx_act, 1u, 1u, 128u, 1u, 1u, 0u, stream, args_act);
            }
        }
        FunctionHandle fn = require_kernel("gemv_dense_u6_b256_t32_gu_swiglu");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {&w1_u6, &w1_sc_u32, &w3_u6, &w3_sc_u32, &x_i8, &x_sc_f32, &x_sum_i32, &act_out_f32, &M, &K};
        return driver_->launch_kernel(fn, mt_cnt, 1u, 1u, 256u, 1u, 1u, 0u, stream, args);
    }
    FunctionHandle fn = require_kernel("gemv_dense_u6_b256_gu_swiglu_kpar64");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    void* args[] = {&w1_u6, &w1_sc_u32, &w3_u6, &w3_sc_u32, &x_i8, &x_sc_f32, &x_sum_i32, &act_out_f32, &M, &K};
    return driver_->launch_kernel(fn, M, 1u, 1u, 64u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_prerot_u6_pair(
    DevicePtr w0_u6, DevicePtr w0_sc_u32, DevicePtr y0_f32, uint32_t M0,
    DevicePtr w1_u6, DevicePtr w1_sc_u32, DevicePtr y1_f32, uint32_t M1,
    DevicePtr x_i8,  DevicePtr x_sc_f32,  DevicePtr x_sum_i32,
    uint32_t K, StreamHandle stream, bool tiled32
) {
    if (M0 == 0u && M1 == 0u) return ORBIQ_OK;
    if (!w0_u6 || !w0_sc_u32 || !y0_f32 || !w1_u6 || !w1_sc_u32 || !y1_f32 ||
        !x_i8 || !x_sc_f32 || !x_sum_i32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u6_pair invalid arguments");
    }
    if (tiled32) {
        if ((M0 % 32u) != 0u || (M1 % 32u) != 0u) {
            return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u6_pair tiled32 requires M%32==0");
        }
        FunctionHandle fn = require_kernel("gemv_dense_u6_b256_t32_pair");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        const uint32_t mt_sum = ((M0 + 31u) >> 5u) + ((M1 + 31u) >> 5u);
        const uint32_t n_b256 = K >> 8u;
        uint32_t split_b = 1u;
        if (mt_sum < 96u && n_b256 >= 2u) {
            split_b = std::min(n_b256, std::max<uint32_t>(1u, (128u + mt_sum - 1u) / mt_sum));
        }
        if (split_b > 1u) {
            orbiq_status_t zst = driver_->memset_d8_async(y0_f32, 0u, static_cast<size_t>(M0) * sizeof(float), stream);
            if (zst != ORBIQ_OK) return zst;
            zst = driver_->memset_d8_async(y1_f32, 0u, static_cast<size_t>(M1) * sizeof(float), stream);
            if (zst != ORBIQ_OK) return zst;
        }
        void* args[] = {
            &w0_u6, &w0_sc_u32, &y0_f32, &M0,
            &w1_u6, &w1_sc_u32, &y1_f32, &M1,
            &x_i8, &x_sc_f32, &x_sum_i32, &K, &split_b
        };
        return driver_->launch_kernel(fn, mt_sum, split_b, 1u, 128u, 1u, 1u, 0u, stream, args);
    }
    FunctionHandle fn = require_kernel("gemv_dense_u6_b256_kpar64_pair");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    void* args[] = {&w0_u6, &w0_sc_u32, &y0_f32, &M0, &w1_u6, &w1_sc_u32, &y1_f32, &M1, &x_i8, &x_sc_f32, &x_sum_i32, &K};
    return driver_->launch_kernel(fn, M0 + M1, 1u, 1u, 64u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_prerot_u6_triple(
    DevicePtr w0_u6, DevicePtr w0_sc_u32, DevicePtr y0_f32, uint32_t M0,
    DevicePtr w1_u6, DevicePtr w1_sc_u32, DevicePtr y1_f32, uint32_t M1,
    DevicePtr w2_u6, DevicePtr w2_sc_u32, DevicePtr y2_f32, uint32_t M2,
    DevicePtr x_i8,  DevicePtr x_sc_f32,  DevicePtr x_sum_i32,
    uint32_t K, StreamHandle stream, bool tiled32
) {
    if (M0 == 0u && M1 == 0u && M2 == 0u) return ORBIQ_OK;
    if (!w0_u6 || !w0_sc_u32 || !y0_f32 || !w1_u6 || !w1_sc_u32 || !y1_f32 ||
        !w2_u6 || !w2_sc_u32 || !y2_f32 || !x_i8 || !x_sc_f32 || !x_sum_i32 ||
        K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u6_triple invalid arguments");
    }
    if (tiled32) {
        if ((M0 % 32u) != 0u || (M1 % 32u) != 0u || (M2 % 32u) != 0u) {
            return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u6_triple tiled32 requires M%32==0");
        }
        FunctionHandle fn = require_kernel("gemv_dense_u6_b256_t32_triple");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        const uint32_t mt_sum = ((M0 + 31u) >> 5u) + ((M1 + 31u) >> 5u) + ((M2 + 31u) >> 5u);
        const uint32_t n_b256 = K >> 8u;
        uint32_t split_b = 1u;
        if (mt_sum < 96u && n_b256 >= 2u) {
            split_b = std::min(n_b256, std::max<uint32_t>(1u, (128u + mt_sum - 1u) / mt_sum));
        }
        if (split_b > 1u) {
            orbiq_status_t zst = driver_->memset_d8_async(y0_f32, 0u, static_cast<size_t>(M0) * sizeof(float), stream);
            if (zst != ORBIQ_OK) return zst;
            zst = driver_->memset_d8_async(y1_f32, 0u, static_cast<size_t>(M1) * sizeof(float), stream);
            if (zst != ORBIQ_OK) return zst;
            zst = driver_->memset_d8_async(y2_f32, 0u, static_cast<size_t>(M2) * sizeof(float), stream);
            if (zst != ORBIQ_OK) return zst;
        }
        void* args[] = {
            &w0_u6, &w0_sc_u32, &y0_f32, &M0,
            &w1_u6, &w1_sc_u32, &y1_f32, &M1,
            &w2_u6, &w2_sc_u32, &y2_f32, &M2,
            &x_i8, &x_sc_f32, &x_sum_i32, &K, &split_b
        };
        return driver_->launch_kernel(fn, mt_sum, split_b, 1u, 128u, 1u, 1u, 0u, stream, args);
    }
    FunctionHandle fn = require_kernel("gemv_dense_u6_b256_kpar64_triple");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    void* args[] = {
        &w0_u6, &w0_sc_u32, &y0_f32, &M0,
        &w1_u6, &w1_sc_u32, &y1_f32, &M1,
        &w2_u6, &w2_sc_u32, &y2_f32, &M2,
        &x_i8, &x_sc_f32, &x_sum_i32, &K
    };
    return driver_->launch_kernel(fn, M0 + M1 + M2, 1u, 1u, 64u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_fp16_pair(
    DevicePtr w0_fp16, DevicePtr y0_f32, uint32_t M0,
    DevicePtr w1_fp16, DevicePtr y1_f32, uint32_t M1,
    DevicePtr x_f32,   uint32_t K,       StreamHandle stream
) {
    if (M0 == 0u && M1 == 0u) return ORBIQ_OK;
    if (!w0_fp16 || !y0_f32 || !w1_fp16 || !y1_f32 || !x_f32 || K == 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_fp16_pair invalid arguments");
    }
    const bool use_k8 = (M0 + M1 <= 128u && K >= 4096u);
    FunctionHandle fn = require_kernel(use_k8 ? "gemv_dense_fp16_pair_kpar8" : "gemv_dense_fp16_pair_kpar");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    void* args[] = {&w0_fp16, &y0_f32, &M0, &w1_fp16, &y1_f32, &M1, &x_f32, &K};
    return driver_->launch_kernel(fn, M0 + M1, 1u, 1u, use_k8 ? 256u : 64u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemm_prerot_u6(
    DevicePtr    w_u6,
    DevicePtr    w_sc_u32,
    DevicePtr    X_i8,
    DevicePtr    X_sc_f32,
    DevicePtr    X_sum_i32,
    DevicePtr    Y_batch_f32,
    uint32_t     N_tokens,
    uint32_t     M,
    uint32_t     K,
    StreamHandle stream,
    bool         tiled32
) {
    if (N_tokens == 0u || M == 0u || K == 0u) return ORBIQ_OK;
    if (N_tokens == 1u) {
        return dense_gemv_prerot_u6(w_u6, w_sc_u32, X_i8, X_sc_f32, X_sum_i32, Y_batch_f32, M, K, stream, tiled32);
    }
    if (!w_u6 || !w_sc_u32 || !X_i8 || !X_sc_f32 || !X_sum_i32 || !Y_batch_f32 ||
        K < 256u || (K % 256u) != 0u || (tiled32 && (M % 32u) != 0u)) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemm_prerot_u6 invalid arguments");
    }
    if (N_tokens >= 16u) {
        const bool use_bm16 = (N_tokens < 24u) || (M <= 1024u);
        const char* kname = tiled32
            ? (use_bm16 ? "gemm_dense_u6_b256_t32_tc_bm16" : "gemm_dense_u6_b256_t32_tc_bm32")
            : (use_bm16 ? "gemm_dense_u6_b256_tc_bm16" : "gemm_dense_u6_b256_tc_bm32");
        FunctionHandle fn = require_kernel(kname);
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        const uint32_t bm = use_bm16 ? 16u : 32u;
        const uint32_t gx = (M + 31u) >> 5u;
        const uint32_t gy = (N_tokens + bm - 1u) / bm;
        void* args[] = {&w_u6, &w_sc_u32, &X_i8, &X_sc_f32, &X_sum_i32, &Y_batch_f32, &N_tokens, &M, &K};
        return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
    }
    FunctionHandle fn = require_kernel(tiled32 ? "gemm_dense_u6_b256_t32" : "gemm_dense_u6_b256");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t gx = (M + 7u) >> 3u;
    const uint32_t gy = (N_tokens + 7u) >> 3u;
    void* args[] = {&w_u6, &w_sc_u32, &X_i8, &X_sc_f32, &X_sum_i32, &Y_batch_f32, &N_tokens, &M, &K};
    return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_u6_b256(
    DevicePtr       w_u6,
    DevicePtr       w_sc_u32,
    DevicePtr       x_f32,
    DevicePtr       y_f32,
    uint32_t        M,
    uint32_t        K,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream,
    bool            tiled32
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w_u6 || !w_sc_u32 || !x_f32 || !y_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_u6_b256 invalid arguments");
    }
    orbiq_status_t st = ensure_scratch_q2(1u, K);
    if (st != ORBIQ_OK) return st;
    st = rht256_quant_i8(x_f32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), scratch_xsum_.ptr(),
                         1u, K, rht_seed, rht_mode, stream);
    if (st != ORBIQ_OK) return st;
    return dense_gemv_prerot_u6(w_u6, w_sc_u32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), scratch_xsum_.ptr(),
                                y_f32, M, K, stream, tiled32);
}

orbiq_status_t CudaCodecBackend::dense_gemm_u6_b256(
    DevicePtr       w_u6,
    DevicePtr       w_sc_u32,
    DevicePtr       X_batch_f32,
    DevicePtr       Y_batch_f32,
    uint32_t        N_tokens,
    uint32_t        M,
    uint32_t        K,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream,
    bool            tiled32
) {
    if (N_tokens == 0u || M == 0u || K == 0u) return ORBIQ_OK;
    if (N_tokens == 1u) {
        return dense_gemv_u6_b256(w_u6, w_sc_u32, X_batch_f32, Y_batch_f32, M, K, rht_seed, rht_mode, stream, tiled32);
    }
    if (!w_u6 || !w_sc_u32 || !X_batch_f32 || !Y_batch_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemm_u6_b256 invalid arguments");
    }
    orbiq_status_t st = ensure_scratch_q2(N_tokens, K);
    if (st != ORBIQ_OK) return st;
    st = rht256_quant_i8(X_batch_f32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), scratch_xsum_.ptr(),
                         N_tokens, K, rht_seed, rht_mode, stream);
    if (st != ORBIQ_OK) return st;
    return dense_gemm_prerot_u6(w_u6, w_sc_u32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), scratch_xsum_.ptr(),
                                Y_batch_f32, N_tokens, M, K, stream, tiled32);
}

orbiq_status_t CudaCodecBackend::unpack_q4_to_u4_b64(
    DevicePtr             row_major_w_u32,
    DevicePtr             row_major_s_fp16,
    const CodecLutDevice& lut,
    DevicePtr             out_w_u4,
    DevicePtr             out_w_sc_u32,
    uint32_t              M,
    uint32_t              K,
    StreamHandle          stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!row_major_w_u32 || !row_major_s_fp16 || !lut.ptr || !out_w_u4 || !out_w_sc_u32 ||
        K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "unpack_q4_to_u4_b64 invalid arguments");
    }
    FunctionHandle fn = require_kernel("unpack_q4_l16_to_u4_b64");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t mt_cnt = (M + 31u) >> 5u;
    const uint32_t gx = mt_cnt * 8u;
    const uint32_t gy = K >> 8u;
    DevicePtr lut_ptr = lut.ptr;
    void* args[] = {&row_major_w_u32, &row_major_s_fp16, &lut_ptr, &out_w_u4, &out_w_sc_u32, &M, &K};
    return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_prerot_u4(
    DevicePtr    w_u4,
    DevicePtr    w_sc_u32,
    DevicePtr    x_i8,
    DevicePtr    x_sc_f32,
    DevicePtr    y_f32,
    uint32_t     M,
    uint32_t     K,
    StreamHandle stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w_u4 || !w_sc_u32 || !x_i8 || !x_sc_f32 || !y_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u4 invalid arguments");
    }
    const uint32_t mt_cnt = (M + 31u) >> 5u;
    const uint32_t qt_cnt = (M + 7u) >> 3u;
    const uint32_t n_g64  = K >> 6u;
    if (mt_cnt >= 48u && mt_cnt < 224u) {
        FunctionHandle fn8 = require_kernel("gemv_dense_u4_b64_w8");
        if (!fn8) return ORBIQ_ERR_NOT_FOUND;
        void* args8[] = {&w_u4, &w_sc_u32, &x_i8, &x_sc_f32, &y_f32, &M, &K};
        return driver_->launch_kernel(fn8, mt_cnt, 1u, 1u, 256u, 1u, 1u, 0u, stream, args8);
    }
    FunctionHandle fn_q8 = require_kernel("gemv_dense_u4_b64_q8");
    if (!fn_q8) return ORBIQ_ERR_NOT_FOUND;
    uint32_t split_k = 1u;
    if (qt_cnt < 32u && n_g64 >= 8u) {
        const uint32_t max_sk  = n_g64 >> 2u;
        const uint32_t want_sk = (64u + qt_cnt - 1u) / qt_cnt;
        split_k = std::min(max_sk, std::max<uint32_t>(1u, want_sk));
    }
    if (split_k > 1u) {
        const orbiq_status_t zst = driver_->memset_d8_async(
            y_f32, 0u, static_cast<size_t>(M) * sizeof(float), stream);
        if (zst != ORBIQ_OK) return zst;
    }
    void* args[] = {&w_u4, &w_sc_u32, &x_i8, &x_sc_f32, &y_f32, &M, &K, &split_k};
    return driver_->launch_kernel(fn_q8, qt_cnt, split_k, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_prerot_u4_gu_swiglu(
    DevicePtr    w1_u4,
    DevicePtr    w1_sc_u32,
    DevicePtr    w3_u4,
    DevicePtr    w3_sc_u32,
    DevicePtr    x_i8,
    DevicePtr    x_sc_f32,
    DevicePtr    act_out_f32,
    uint32_t     M,
    uint32_t     K,
    StreamHandle stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w1_u4 || !w1_sc_u32 || !w3_u4 || !w3_sc_u32 ||
        !x_i8 || !x_sc_f32 || !act_out_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u4_gu_swiglu invalid arguments");
    }
    const uint32_t mt_cnt = (M + 31u) >> 5u;
    const uint32_t qt_cnt = (M + 7u) >> 3u;
    if (mt_cnt >= 48u && mt_cnt < 160u) {
        FunctionHandle fn8 = require_kernel("gemv_dense_u4_b64_w8_gu_swiglu");
        if (!fn8) return ORBIQ_ERR_NOT_FOUND;
        void* args8[] = {&w1_u4, &w1_sc_u32, &w3_u4, &w3_sc_u32, &x_i8, &x_sc_f32, &act_out_f32, &M, &K};
        return driver_->launch_kernel(fn8, mt_cnt, 1u, 1u, 256u, 1u, 1u, 0u, stream, args8);
    }
    FunctionHandle fn_q8 = require_kernel("gemv_dense_u4_b64_q8_gu_swiglu");
    if (!fn_q8) return ORBIQ_ERR_NOT_FOUND;
    void* args_q8[] = {&w1_u4, &w1_sc_u32, &w3_u4, &w3_sc_u32, &x_i8, &x_sc_f32, &act_out_f32, &M, &K};
    return driver_->launch_kernel(fn_q8, qt_cnt, 1u, 1u, 128u, 1u, 1u, 0u, stream, args_q8);
}

orbiq_status_t CudaCodecBackend::dense_gemv_prerot_u4_pair(
    DevicePtr w0_u4, DevicePtr w0_sc_u32, DevicePtr y0_f32, uint32_t M0,
    DevicePtr w1_u4, DevicePtr w1_sc_u32, DevicePtr y1_f32, uint32_t M1,
    DevicePtr x_i8,  DevicePtr x_sc_f32,  uint32_t K,       StreamHandle stream
) {
    if (M0 == 0u && M1 == 0u) return ORBIQ_OK;
    if (!w0_u4 || !w0_sc_u32 || !y0_f32 || !w1_u4 || !w1_sc_u32 || !y1_f32 ||
        !x_i8 || !x_sc_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u4_pair invalid arguments");
    }
    const uint32_t n_g64  = K >> 6u;
    const uint32_t mt_sum = ((M0 + 31u) >> 5u) + ((M1 + 31u) >> 5u);
    const uint32_t qt_sum = ((M0 + 7u) >> 3u) + ((M1 + 7u) >> 3u);
    if (mt_sum >= 48u && mt_sum < 224u) {
        FunctionHandle fn8 = require_kernel("gemv_dense_u4_b64_pair_w8");
        if (!fn8) return ORBIQ_ERR_NOT_FOUND;
        void* args8[] = {&w0_u4, &w0_sc_u32, &y0_f32, &M0, &w1_u4, &w1_sc_u32, &y1_f32, &M1, &x_i8, &x_sc_f32, &K};
        return driver_->launch_kernel(fn8, mt_sum, 1u, 1u, 256u, 1u, 1u, 0u, stream, args8);
    }
    FunctionHandle fn_q8 = require_kernel("gemv_dense_u4_b64_pair_q8");
    if (!fn_q8) return ORBIQ_ERR_NOT_FOUND;
    uint32_t split_k = 1u;
    if (qt_sum < 32u && n_g64 >= 8u) {
        split_k = std::min(n_g64 >> 2u, std::max<uint32_t>(1u, (64u + qt_sum - 1u) / qt_sum));
    }
    if (split_k > 1u) {
        orbiq_status_t zst = driver_->memset_d8_async(y0_f32, 0u, static_cast<size_t>(M0) * sizeof(float), stream);
        if (zst != ORBIQ_OK) return zst;
        zst = driver_->memset_d8_async(y1_f32, 0u, static_cast<size_t>(M1) * sizeof(float), stream);
        if (zst != ORBIQ_OK) return zst;
    }
    void* args[] = {&w0_u4, &w0_sc_u32, &y0_f32, &M0, &w1_u4, &w1_sc_u32, &y1_f32, &M1, &x_i8, &x_sc_f32, &K, &split_k};
    return driver_->launch_kernel(fn_q8, qt_sum, split_k, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_prerot_u4_triple(
    DevicePtr w0_u4, DevicePtr w0_sc_u32, DevicePtr y0_f32, uint32_t M0,
    DevicePtr w1_u4, DevicePtr w1_sc_u32, DevicePtr y1_f32, uint32_t M1,
    DevicePtr w2_u4, DevicePtr w2_sc_u32, DevicePtr y2_f32, uint32_t M2,
    DevicePtr x_i8,  DevicePtr x_sc_f32,  uint32_t K,       StreamHandle stream
) {
    if (M0 == 0u && M1 == 0u && M2 == 0u) return ORBIQ_OK;
    if (!w0_u4 || !w0_sc_u32 || !y0_f32 || !w1_u4 || !w1_sc_u32 || !y1_f32 ||
        !w2_u4 || !w2_sc_u32 || !y2_f32 || !x_i8 || !x_sc_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_u4_triple invalid arguments");
    }
    const uint32_t n_g64  = K >> 6u;
    const uint32_t mt_sum = ((M0 + 31u) >> 5u) + ((M1 + 31u) >> 5u) + ((M2 + 31u) >> 5u);
    const uint32_t qt_sum = ((M0 + 7u) >> 3u) + ((M1 + 7u) >> 3u) + ((M2 + 7u) >> 3u);
    if (mt_sum >= 48u && mt_sum < 224u) {
        FunctionHandle fn8 = require_kernel("gemv_dense_u4_b64_triple_w8");
        if (!fn8) return ORBIQ_ERR_NOT_FOUND;
        void* args8[] = {
            &w0_u4, &w0_sc_u32, &y0_f32, &M0,
            &w1_u4, &w1_sc_u32, &y1_f32, &M1,
            &w2_u4, &w2_sc_u32, &y2_f32, &M2,
            &x_i8, &x_sc_f32, &K
        };
        return driver_->launch_kernel(fn8, mt_sum, 1u, 1u, 256u, 1u, 1u, 0u, stream, args8);
    }
    FunctionHandle fn_q8 = require_kernel("gemv_dense_u4_b64_triple_q8");
    if (!fn_q8) return ORBIQ_ERR_NOT_FOUND;
    uint32_t split_k = 1u;
    if (qt_sum < 32u && n_g64 >= 8u) {
        split_k = std::min(n_g64 >> 2u, std::max<uint32_t>(1u, (64u + qt_sum - 1u) / qt_sum));
    }
    if (split_k > 1u) {
        orbiq_status_t zst = driver_->memset_d8_async(y0_f32, 0u, static_cast<size_t>(M0) * sizeof(float), stream);
        if (zst != ORBIQ_OK) return zst;
        zst = driver_->memset_d8_async(y1_f32, 0u, static_cast<size_t>(M1) * sizeof(float), stream);
        if (zst != ORBIQ_OK) return zst;
        zst = driver_->memset_d8_async(y2_f32, 0u, static_cast<size_t>(M2) * sizeof(float), stream);
        if (zst != ORBIQ_OK) return zst;
    }
    void* args[] = {
        &w0_u4, &w0_sc_u32, &y0_f32, &M0,
        &w1_u4, &w1_sc_u32, &y1_f32, &M1,
        &w2_u4, &w2_sc_u32, &y2_f32, &M2,
        &x_i8, &x_sc_f32, &K, &split_k
    };
    return driver_->launch_kernel(fn_q8, qt_sum, split_k, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemm_prerot_u4(
    DevicePtr    w_u4,
    DevicePtr    w_sc_u32,
    DevicePtr    X_i8,
    DevicePtr    X_sc_f32,
    DevicePtr    Y_batch_f32,
    uint32_t     N_tokens,
    uint32_t     M,
    uint32_t     K,
    StreamHandle stream
) {
    if (N_tokens == 0u || M == 0u || K == 0u) return ORBIQ_OK;
    if (N_tokens == 1u) {
        return dense_gemv_prerot_u4(w_u4, w_sc_u32, X_i8, X_sc_f32, Y_batch_f32, M, K, stream);
    }
    if (!w_u4 || !w_sc_u32 || !X_i8 || !X_sc_f32 || !Y_batch_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemm_prerot_u4 invalid arguments");
    }
    const uint32_t mt_cnt = (M + 31u) >> 5u;
    if (N_tokens >= 16u) {
        const bool use_bm16 = (N_tokens < 24u) || (M <= 1024u);
        FunctionHandle fn = require_kernel(use_bm16 ? "gemm_dense_u4_b64_tc_bm16" : "gemm_dense_u4_b64_tc_bm32");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        const uint32_t bm = use_bm16 ? 16u : 32u;
        const uint32_t gy = (N_tokens + bm - 1u) / bm;
        void* args[] = {&w_u4, &w_sc_u32, &X_i8, &X_sc_f32, &Y_batch_f32, &N_tokens, &M, &K};
        return driver_->launch_kernel(fn, mt_cnt, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
    }
    FunctionHandle fn = require_kernel("gemm_dense_u4_b64");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t gy = (N_tokens + 7u) >> 3u;
    void* args[] = {&w_u4, &w_sc_u32, &X_i8, &X_sc_f32, &Y_batch_f32, &N_tokens, &M, &K};
    return driver_->launch_kernel(fn, mt_cnt, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv_u4_b64(
    DevicePtr       w_u4,
    DevicePtr       w_sc_u32,
    DevicePtr       x_f32,
    DevicePtr       y_f32,
    uint32_t        M,
    uint32_t        K,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w_u4 || !w_sc_u32 || !x_f32 || !y_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_u4_b64 invalid arguments");
    }
    orbiq_status_t st = ensure_scratch_q2(1u, K);
    if (st != ORBIQ_OK) return st;
    st = rht256_quant_i8(x_f32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), 0ULL,
                         1u, K, rht_seed, rht_mode, stream);
    if (st != ORBIQ_OK) return st;
    return dense_gemv_prerot_u4(w_u4, w_sc_u32, scratch_xi8_.ptr(), scratch_xsc_.ptr(),
                                y_f32, M, K, stream);
}

orbiq_status_t CudaCodecBackend::dense_gemm_u4_b64(
    DevicePtr       w_u4,
    DevicePtr       w_sc_u32,
    DevicePtr       X_batch_f32,
    DevicePtr       Y_batch_f32,
    uint32_t        N_tokens,
    uint32_t        M,
    uint32_t        K,
    uint64_t        rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle    stream
) {
    if (N_tokens == 0u || M == 0u || K == 0u) return ORBIQ_OK;
    if (N_tokens == 1u) {
        return dense_gemv_u4_b64(w_u4, w_sc_u32, X_batch_f32, Y_batch_f32, M, K, rht_seed, rht_mode, stream);
    }
    if (!w_u4 || !w_sc_u32 || !X_batch_f32 || !Y_batch_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemm_u4_b64 invalid arguments");
    }
    orbiq_status_t st = ensure_scratch_q2(N_tokens, K);
    if (st != ORBIQ_OK) return st;
    st = rht256_quant_i8(X_batch_f32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), 0ULL,
                         N_tokens, K, rht_seed, rht_mode, stream);
    if (st != ORBIQ_OK) return st;
    return dense_gemm_prerot_u4(w_u4, w_sc_u32, scratch_xi8_.ptr(), scratch_xsc_.ptr(),
                                Y_batch_f32, N_tokens, M, K, stream);
}

orbiq_status_t CudaCodecBackend::pack_f16_to_i8_b256(
    DevicePtr    w_fp16,
    DevicePtr    out_w_i8,
    DevicePtr    out_w_sc_fp16,
    uint32_t     M,
    uint32_t     K,
    StreamHandle stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w_fp16 || !out_w_i8 || !out_w_sc_fp16 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "pack_f16_to_i8_b256 invalid arguments");
    }
    FunctionHandle fn = require_kernel("pack_f16_to_i8_b256");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    const uint32_t gx = (M + 3u) >> 2u;
    const uint32_t gy = K >> 8u;
    void* args[] = {&w_fp16, &out_w_i8, &out_w_sc_fp16, &M, &K};
    return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemv(
    omoe_codec_id_t       codec,
    DevicePtr             w_tiles,
    DevicePtr             scales,
    const CodecLutDevice& lut,
    DevicePtr             x_f32,
    DevicePtr             y_f32,
    uint32_t              M,
    uint32_t              K,
    uint64_t              rht_seed,
    omoe_rht_mode_t       rht_mode,
    StreamHandle          stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w_tiles || !x_f32 || !y_f32) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv received null device pointer");
    }

    if (codec == OMOE_CODEC_RAW) {
        DevicePtr x_src = x_f32;
        if (rht_mode != OMOE_RHT_NONE && rht_seed != 0ULL) {
            orbiq_status_t st = ensure_scratch_f32(K);
            if (st != ORBIQ_OK) return st;
            st = rht_forward(x_f32, scratch_rot_f32_.ptr(), 1u, K, rht_seed, rht_mode, stream);
            if (st != ORBIQ_OK) return st;
            x_src = scratch_rot_f32_.ptr();
        }
        if (160u <= M && M <= 320u && K >= 1024u) {
            FunctionHandle fn = require_kernel("gemv_dense_fp16");
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            void* args[] = {&w_tiles, &x_src, &y_f32, &M, &K};
            return driver_->launch_kernel(fn, (M + 1u) >> 1u, 1u, 1u, 64u, 1u, 1u, 0u, stream, args);
        }
        if (M <= 512u && K >= 1024u) {
            FunctionHandle fn = require_kernel("gemv_dense_fp16_kpar4");
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            void* args[] = {&w_tiles, &x_src, &y_f32, &M, &K};
            return driver_->launch_kernel(fn, M, 1u, 1u, 128u, 1u, 1u, 0u, stream, args);
        }
        if (M <= 512u && K >= 512u) {
            FunctionHandle fn = require_kernel("gemv_dense_fp16_kpar");
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            void* args[] = {&w_tiles, &x_src, &y_f32, &M, &K};
            return driver_->launch_kernel(fn, M, 1u, 1u, 64u, 1u, 1u, 0u, stream, args);
        }
        FunctionHandle fn = require_kernel("gemv_dense_fp16");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        const uint32_t gx = (M + 1u) >> 1u;
        void* args[] = {&w_tiles, &x_src, &y_f32, &M, &K};
        return driver_->launch_kernel(fn, gx, 1u, 1u, 64u, 1u, 1u, 0u, stream, args);
    }

    if (K < 256u || (K % 256u) != 0u || !scales) {
        return fail(ORBIQ_ERR_INVALID_ARG, "Quantized dense_gemv requires K multiple of 256 and non-null scales");
    }

    if (codec == OMOE_CODEC_Q4_KWT_L16) {
        DevicePtr x_rot = x_f32;
        if (rht_mode != OMOE_RHT_NONE && rht_seed != 0ULL) {
            orbiq_status_t st = ensure_scratch_f32(K);
            if (st != ORBIQ_OK) return st;
            st = rht_forward(x_f32, scratch_rot_f32_.ptr(), 1u, K, rht_seed, rht_mode, stream);
            if (st != ORBIQ_OK) return st;
            x_rot = scratch_rot_f32_.ptr();
        }
        return dense_gemv_prerot_q4(w_tiles, scales, lut, x_rot, y_f32, M, K, stream);
    }

    if (!is_q2_codec(codec)) {
        return fail(ORBIQ_ERR_UNSUPPORTED, "Unsupported codec in dense_gemv");
    }

    const uint32_t eff_rht_mode = static_cast<uint32_t>(rht_mode);
    const uint64_t eff_seed = (rht_mode == OMOE_RHT_NONE) ? 0ULL : rht_seed;
    const bool can_fuse = (K <= 4096u) &&
        (!(rht_mode == OMOE_RHT_FULL && eff_seed != 0ULL && K > 256u) || is_power_of_two(K));
    if (can_fuse) {
        bool is_fast_f12 = false;
        uint32_t tr_mask = 0u, fold_sh = 0u, use_f12 = 0u, is_ih4 = 0u;
        resolve_alu_params(lut, is_fast_f12, tr_mask, fold_sh, use_f12, is_ih4);
        const bool is_k4k = (K > 2048u);
        const uint32_t gx = is_fast_f12 ? (((M + 31u) >> 5u) * 2u) : (((M + 31u) >> 5u) * 4u);
        float gamma = lut.gamma;
        uint64_t seed_arg = rht_seed;
        uint32_t rmode_arg = eff_rht_mode;
        if (is_fast_f12) {
            FunctionHandle fn = require_kernel(
                is_k4k ? "gemv_dense_alu_f12_b1_fused_k4096" : "gemv_dense_alu_f12_b1_fused_k2048");
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            void* args[] = {&w_tiles, &scales, &x_f32, &y_f32, &M, &K, &gamma, &seed_arg, &rmode_arg};
            return driver_->launch_kernel(fn, gx, 1u, 1u, 256u, 1u, 1u, 0u, stream, args);
        }
        FunctionHandle fn = require_kernel(
            is_k4k ? "gemv_dense_alu_generic_b1_fused_k4096" : "gemv_dense_alu_generic_b1_fused_k2048");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {
            &w_tiles, &scales, &x_f32, &y_f32, &M, &K, &gamma, &seed_arg, &rmode_arg,
            &tr_mask, &fold_sh, &use_f12, &is_ih4
        };
        return driver_->launch_kernel(fn, gx, 1u, 1u, 256u, 1u, 1u, 0u, stream, args);
    }

    // Q2 external RHT + symmetric INT8 quantization + exact int32 sum_x
    orbiq_status_t st = ensure_scratch_q2(1u, K);
    if (st != ORBIQ_OK) return st;
    st = rht256_quant_i8(
        x_f32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), scratch_xsum_.ptr(),
        1u, K, rht_seed, rht_mode, stream);
    if (st != ORBIQ_OK) return st;

    return dense_gemv_prerot_alu(
        codec, w_tiles, scales, lut,
        scratch_xi8_.ptr(), scratch_xsc_.ptr(), scratch_xsum_.ptr(),
        y_f32, M, K, stream);
}

orbiq_status_t CudaCodecBackend::dense_gemv_prerot_alu(
    omoe_codec_id_t       codec,
    DevicePtr             w_tiles,
    DevicePtr             scales,
    const CodecLutDevice& lut,
    DevicePtr             x_i8,
    DevicePtr             x_sc_f32,
    DevicePtr             x_sum_i32,
    DevicePtr             y_f32,
    uint32_t              M,
    uint32_t              K,
    StreamHandle          stream
) {
    if (M == 0u || K == 0u) return ORBIQ_OK;
    if (!w_tiles || !scales || !x_i8 || !x_sc_f32 || !x_sum_i32 || !y_f32 ||
        K < 256u || (K % 256u) != 0u || !is_q2_codec(codec)) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemv_prerot_alu invalid arguments");
    }

    DevicePtr xi8  = x_i8;
    DevicePtr xsc  = x_sc_f32;
    DevicePtr xsum = x_sum_i32;
    float gamma = lut.gamma;
    bool is_fast_f12 = false;
    uint32_t tr_mask = 0u, fold_sh = 0u, use_f12 = 0u, is_ih4 = 0u;
    resolve_alu_params(lut, is_fast_f12, tr_mask, fold_sh, use_f12, is_ih4);
    const uint32_t gx     = is_fast_f12 ? (((M + 31u) >> 5u) * 4u) : ((M + 31u) >> 5u);
    const uint32_t n_b256 = K >> 8u;
    const uint32_t gy     = (gx < 30u && n_b256 >= 16u) ? 2u : 1u;
    if (gy > 1u) {
        const orbiq_status_t zst = driver_->memset_d8_async(
            y_f32, 0u, static_cast<size_t>(M) * sizeof(float), stream);
        if (zst != ORBIQ_OK) return zst;
    }
    if (is_fast_f12) {
        FunctionHandle fn = require_kernel("gemv_dense_alu_f12");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {&w_tiles, &scales, &xi8, &xsc, &xsum, &y_f32, &M, &K, &gamma};
        return driver_->launch_kernel(fn, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, args);
    }
    FunctionHandle fn = require_kernel("gemv_dense_alu_generic");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    void* args[] = {
        &w_tiles, &scales, &xi8, &xsc, &xsum, &y_f32, &M, &K, &gamma,
        &tr_mask, &fold_sh, &use_f12, &is_ih4
    };
    return driver_->launch_kernel(fn, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t CudaCodecBackend::dense_gemm(
    omoe_codec_id_t       codec,
    DevicePtr             w_tiles,
    DevicePtr             scales,
    const CodecLutDevice& lut,
    DevicePtr             X_batch_f32,
    DevicePtr             Y_batch_f32,
    uint32_t              N_tokens,
    uint32_t              M,
    uint32_t              K,
    uint64_t              rht_seed,
    omoe_rht_mode_t       rht_mode,
    StreamHandle          stream
) {
    if (N_tokens == 0u || M == 0u || K == 0u) return ORBIQ_OK;
    if (N_tokens == 1u) {
        return dense_gemv(codec, w_tiles, scales, lut, X_batch_f32, Y_batch_f32, M, K, rht_seed, rht_mode, stream);
    }
    if (!w_tiles || !X_batch_f32 || !Y_batch_f32) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemm received null device pointer");
    }

    if (codec == OMOE_CODEC_RAW) {
        DevicePtr x_src = X_batch_f32;
        if (rht_mode != OMOE_RHT_NONE && rht_seed != 0ULL) {
            orbiq_status_t st = ensure_scratch_f32(static_cast<size_t>(N_tokens) * K);
            if (st != ORBIQ_OK) return st;
            st = rht_forward(X_batch_f32, scratch_rot_f32_.ptr(), N_tokens, K, rht_seed, rht_mode, stream);
            if (st != ORBIQ_OK) return st;
            x_src = scratch_rot_f32_.ptr();
        }
        FunctionHandle fn = require_kernel("gemm_dense_fp16");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        const uint32_t gx = (M + 7u) >> 3u;
        const uint32_t gy = (N_tokens + 7u) >> 3u;
        void* args[] = {&w_tiles, &x_src, &Y_batch_f32, &N_tokens, &M, &K};
        return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
    }

    if (K < 256u || (K % 256u) != 0u || !scales) {
        return fail(ORBIQ_ERR_INVALID_ARG, "Quantized dense_gemm requires K multiple of 256 and non-null scales");
    }

    if (codec == OMOE_CODEC_Q4_KWT_L16) {
        DevicePtr x_rot = X_batch_f32;
        if (rht_mode != OMOE_RHT_NONE && rht_seed != 0ULL) {
            orbiq_status_t st = ensure_scratch_f32(static_cast<size_t>(N_tokens) * K);
            if (st != ORBIQ_OK) return st;
            st = rht_forward(X_batch_f32, scratch_rot_f32_.ptr(), N_tokens, K, rht_seed, rht_mode, stream);
            if (st != ORBIQ_OK) return st;
            x_rot = scratch_rot_f32_.ptr();
        }
        return dense_gemm_prerot_q4(w_tiles, scales, lut, x_rot, Y_batch_f32, N_tokens, M, K, stream);
    }

    if (!is_q2_codec(codec)) {
        return fail(ORBIQ_ERR_UNSUPPORTED, "Unsupported codec in dense_gemm");
    }

    orbiq_status_t st = ensure_scratch_q2(N_tokens, K);
    if (st != ORBIQ_OK) return st;
    st = rht256_quant_i8(
        X_batch_f32, scratch_xi8_.ptr(), scratch_xsc_.ptr(), scratch_xsum_.ptr(),
        N_tokens, K, rht_seed, rht_mode, stream);
    if (st != ORBIQ_OK) return st;

    return dense_gemm_prerot_alu(
        codec, w_tiles, scales, lut,
        scratch_xi8_.ptr(), scratch_xsc_.ptr(), scratch_xsum_.ptr(),
        Y_batch_f32, N_tokens, M, K, stream);
}

orbiq_status_t CudaCodecBackend::dense_gemm_prerot_alu(
    omoe_codec_id_t       codec,
    DevicePtr             w_tiles,
    DevicePtr             scales,
    const CodecLutDevice& lut,
    DevicePtr             X_i8,
    DevicePtr             X_sc_f32,
    DevicePtr             X_sum_i32,
    DevicePtr             Y_batch_f32,
    uint32_t              N_tokens,
    uint32_t              M,
    uint32_t              K,
    StreamHandle          stream
) {
    if (N_tokens == 0u || M == 0u || K == 0u) return ORBIQ_OK;
    if (N_tokens == 1u) {
        return dense_gemv_prerot_alu(
            codec, w_tiles, scales, lut, X_i8, X_sc_f32, X_sum_i32, Y_batch_f32, M, K, stream);
    }
    if (!w_tiles || !scales || !X_i8 || !X_sc_f32 || !X_sum_i32 || !Y_batch_f32 ||
        K < 256u || (K % 256u) != 0u || !is_q2_codec(codec)) {
        return fail(ORBIQ_ERR_INVALID_ARG, "dense_gemm_prerot_alu invalid arguments");
    }

    DevicePtr xi8  = X_i8;
    DevicePtr xsc  = X_sc_f32;
    DevicePtr xsum = X_sum_i32;
    float gamma = lut.gamma;
    const uint32_t gx = (M + 127u) >> 7u;
    const uint32_t gy = (N_tokens + 7u) >> 3u;

    bool is_fast_f12 = false;
    uint32_t tr_mask = 0u, fold_sh = 0u, use_f12 = 0u, is_ih4 = 0u;
    resolve_alu_params(lut, is_fast_f12, tr_mask, fold_sh, use_f12, is_ih4);
    if (N_tokens >= 16u) {
        const bool use_bm16 = (N_tokens < 24u) || (M <= 1024u);
        const uint32_t bm = use_bm16 ? 16u : 32u;
        const uint32_t gx_tc = (M + 31u) >> 5u;
        const uint32_t gy_tc = (N_tokens + bm - 1u) / bm;
        if (is_fast_f12) {
            FunctionHandle fn = require_kernel(use_bm16 ? "gemm_dense_alu_f12_tc_bm16" : "gemm_dense_alu_f12_tc_bm32");
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            void* args[] = {
                &w_tiles, &scales, &xi8, &xsc, &xsum, &Y_batch_f32,
                &N_tokens, &M, &K, &gamma
            };
            return driver_->launch_kernel(fn, gx_tc, gy_tc, 1u, 128u, 1u, 1u, 0u, stream, args);
        }
        FunctionHandle fn = require_kernel(use_bm16 ? "gemm_dense_alu_generic_tc_bm16" : "gemm_dense_alu_generic_tc_bm32");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {
            &w_tiles, &scales, &xi8, &xsc, &xsum, &Y_batch_f32,
            &N_tokens, &M, &K, &gamma, &tr_mask, &fold_sh, &use_f12, &is_ih4
        };
        return driver_->launch_kernel(fn, gx_tc, gy_tc, 1u, 128u, 1u, 1u, 0u, stream, args);
    }
    if (is_fast_f12) {
        FunctionHandle fn = require_kernel("gemm_dense_alu_f12");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {
            &w_tiles, &scales, &xi8, &xsc, &xsum, &Y_batch_f32,
            &N_tokens, &M, &K, &gamma
        };
        return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
    }
    FunctionHandle fn = require_kernel("gemm_dense_alu_generic");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    void* args[] = {
        &w_tiles, &scales, &xi8, &xsc, &xsum, &Y_batch_f32,
        &N_tokens, &M, &K, &gamma, &tr_mask, &fold_sh, &use_f12, &is_ih4
    };
    return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
}

// =============================================================================
// GPU Embedding Row Gather (Q4_KWT_L16 & RAW FP16)
// =============================================================================

orbiq_status_t CudaCodecBackend::embed_gather_q4(
    DevicePtr             w_tiles,
    DevicePtr             scales,
    const CodecLutDevice& lut,
    DevicePtr             token_ids_i32_dev,
    DevicePtr             out_f32,
    uint32_t              n_tokens,
    uint32_t              K,
    uint64_t              rht_seed,
    omoe_rht_mode_t       rht_mode,
    StreamHandle          stream
) {
    if (n_tokens == 0u || K == 0u) return ORBIQ_OK;
    if (!w_tiles || !scales || !lut.ptr || !token_ids_i32_dev || !out_f32 || K < 256u || (K % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "embed_gather_q4 invalid arguments");
    }
    FunctionHandle fn = require_kernel("embed_gather_q4_l16");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;

    int apply_rht256 = (rht_mode == OMOE_RHT_256 && rht_seed != 0ULL) ? 1 : 0;
    DevicePtr lut_ptr = lut.ptr;
    void* args[] = {
        &w_tiles, &scales, &lut_ptr, &token_ids_i32_dev, &out_f32,
        &n_tokens, &K, &rht_seed, &apply_rht256
    };
    orbiq_status_t st = driver_->launch_kernel(fn, n_tokens, 1u, 1u, 256u, 1u, 1u, 0u, stream, args);
    if (st != ORBIQ_OK) return st;

    if (rht_mode == OMOE_RHT_FULL && rht_seed != 0ULL) {
        return rht_inverse(out_f32, out_f32, n_tokens, K, rht_seed, OMOE_RHT_FULL, stream);
    }
    return ORBIQ_OK;
}

orbiq_status_t CudaCodecBackend::embed_gather_fp16(
    DevicePtr    table_fp16,
    DevicePtr    token_ids_i32_dev,
    DevicePtr    out_f32,
    uint32_t     n_tokens,
    uint32_t     K,
    StreamHandle stream
) {
    if (n_tokens == 0u || K == 0u) return ORBIQ_OK;
    if (!table_fp16 || !token_ids_i32_dev || !out_f32) {
        return fail(ORBIQ_ERR_INVALID_ARG, "embed_gather_fp16 received null pointer");
    }
    FunctionHandle fn = require_kernel("embed_gather_fp16");
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    void* args[] = {&table_fp16, &token_ids_i32_dev, &out_f32, &n_tokens, &K};
    return driver_->launch_kernel(fn, n_tokens, 1u, 1u, 256u, 1u, 1u, 0u, stream, args);
}

// =============================================================================
// Zero-Sync Device-Indexed MoE (`d_layer_table[256]`)
// =============================================================================

orbiq_status_t CudaCodecBackend::moe_gate_up_swiglu_dev(
    omoe_codec_id_t       codec,
    DevicePtr             d_layer_table,
    DevicePtr             d_topk_ids_i32,
    DevicePtr             x_data,
    DevicePtr             x_scales,
    DevicePtr             x_sum,
    DevicePtr             h_out_f32,
    uint32_t              batch_size,
    uint32_t              top_k,
    uint32_t              inter_stride,
    uint32_t              in_dim,
    const CodecLutDevice& lut,
    StreamHandle          stream,
    uint32_t              num_experts
) {
    if (batch_size == 0u || top_k == 0u || inter_stride == 0u) return ORBIQ_OK;
    if (!d_layer_table || !d_topk_ids_i32 || !x_data || !h_out_f32 ||
        in_dim < 256u || (in_dim % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "moe_gate_up_swiglu_dev invalid arguments");
    }
    const uint64_t total_slots64 = static_cast<uint64_t>(batch_size) * top_k;
    if (total_slots64 > 65535ULL) {
        return fail(ORBIQ_ERR_INVALID_ARG, "moe_gate_up_swiglu_dev batch_size * top_k exceeds gridDim.y limit");
    }
    const uint32_t total_slots = static_cast<uint32_t>(total_slots64);
    const bool use_grouped = (batch_size >= 4u && num_experts > 0u && num_experts <= 511u);
    if (use_grouped) {
        orbiq_status_t st = ensure_scratch_moe(total_slots);
        if (st != ORBIQ_OK) return st;
        FunctionHandle grp_fn = require_kernel("moe_group_slots_u32");
        if (!grp_fn) return ORBIQ_ERR_NOT_FOUND;
        DevicePtr p_sorted = scratch_moe_sorted_slots_.ptr();
        DevicePtr p_ueids  = scratch_moe_unique_eids_.ptr();
        DevicePtr p_offs   = scratch_moe_group_offsets_.ptr();
        DevicePtr p_ngrp   = scratch_moe_num_groups_.ptr();
        uint32_t  ts_arg   = total_slots;
        void* grp_args[] = {&d_topk_ids_i32, &p_sorted, &p_ueids, &p_offs, &p_ngrp, &ts_arg, &num_experts};
        st = driver_->launch_kernel(grp_fn, 1u, 1u, 1u, 256u, 1u, 1u, 0u, stream, grp_args);
        if (st != ORBIQ_OK) return st;

        const uint32_t gx = (inter_stride + 127u) >> 7u;
        const uint32_t gy = total_slots;
        if (codec == OMOE_CODEC_Q4_KWT_L16) {
            if (!lut.ptr) return fail(ORBIQ_ERR_INVALID_ARG, "Q4 MoE requires non-null LUT");
            FunctionHandle fn = require_kernel("moe_gu_kwt_q4_l16_grouped_dev");
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            DevicePtr lut_ptr = lut.ptr;
            void* args[] = {
                &d_layer_table, &p_sorted, &p_ueids, &p_offs, &p_ngrp,
                &lut_ptr, &x_data, &h_out_f32, &top_k, &inter_stride, &in_dim, &num_experts
            };
            return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
        }
        if (!x_scales) return fail(ORBIQ_ERR_INVALID_ARG, "Q2 moe_gate_up_swiglu_dev requires x_scales");
        float gamma = lut.gamma;
        if (codec == OMOE_CODEC_Q2_IHT_F12) {
            bool is_fast_f12 = false;
            uint32_t tr_mask = 0u, fold_sh = 0u, use_f12 = 0u, is_ih4 = 0u;
            resolve_alu_params(lut, is_fast_f12, tr_mask, fold_sh, use_f12, is_ih4);
            if (is_fast_f12) {
                FunctionHandle fn = require_kernel("moe_gu_alu_f12_grouped_dev");
                if (!fn) return ORBIQ_ERR_NOT_FOUND;
                void* args[] = {
                    &d_layer_table, &p_sorted, &p_ueids, &p_offs, &p_ngrp,
                    &x_data, &x_scales, &x_sum, &h_out_f32, &top_k, &inter_stride, &in_dim, &gamma, &num_experts
                };
                return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
            }
            FunctionHandle fn = require_kernel("moe_gu_alu_generic_grouped_dev");
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            void* args[] = {
                &d_layer_table, &p_sorted, &p_ueids, &p_offs, &p_ngrp,
                &x_data, &x_scales, &x_sum, &h_out_f32, &top_k, &inter_stride, &in_dim, &gamma,
                &tr_mask, &fold_sh, &use_f12, &is_ih4, &num_experts
            };
            return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
        }
        return fail(ORBIQ_ERR_UNSUPPORTED, "Unsupported codec in moe_gate_up_swiglu_dev");
    }

    const uint32_t gx = (inter_stride + 31u) >> 5u;
    const uint32_t gy = total_slots;

    if (codec == OMOE_CODEC_Q4_KWT_L16) {
        if (!lut.ptr) return fail(ORBIQ_ERR_INVALID_ARG, "Q4 MoE requires non-null LUT");
        FunctionHandle fn = require_kernel("moe_gu_kwt_q4_l16_dev");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        DevicePtr lut_ptr = lut.ptr;
        void* args[] = {
            &d_layer_table, &d_topk_ids_i32, &lut_ptr, &x_data, &h_out_f32,
            &batch_size, &top_k, &inter_stride, &in_dim, &num_experts
        };
        return driver_->launch_kernel(fn, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, args);
    }

    if (!x_scales) {
        return fail(ORBIQ_ERR_INVALID_ARG, "Q2 moe_gate_up_swiglu_dev requires x_scales");
    }
    float gamma = lut.gamma;

    if (codec == OMOE_CODEC_Q2_IHT_F12) {
        bool is_fast_f12 = false;
        uint32_t tr_mask = 0u, fold_sh = 0u, use_f12 = 0u, is_ih4 = 0u;
        resolve_alu_params(lut, is_fast_f12, tr_mask, fold_sh, use_f12, is_ih4);
        if (batch_size == 1u) {
            if (is_fast_f12) {
                FunctionHandle fn = require_kernel("moe_gu_alu_f12_b1_dev");
                if (!fn) return ORBIQ_ERR_NOT_FOUND;
                void* args[] = {
                    &d_layer_table, &d_topk_ids_i32, &x_data, &x_scales, &x_sum, &h_out_f32,
                    &top_k, &inter_stride, &in_dim, &gamma, &num_experts
                };
                return driver_->launch_kernel(fn, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, args);
            }
            FunctionHandle fn = require_kernel("moe_gu_alu_generic_b1_dev");
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            void* args[] = {
                &d_layer_table, &d_topk_ids_i32, &x_data, &x_scales, &x_sum, &h_out_f32,
                &top_k, &inter_stride, &in_dim, &gamma,
                &tr_mask, &fold_sh, &use_f12, &is_ih4, &num_experts
            };
            return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
        }
        if (is_fast_f12) {
            FunctionHandle fn = require_kernel("moe_gu_alu_f12_dev");
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            void* args[] = {
                &d_layer_table, &d_topk_ids_i32, &x_data, &x_scales, &x_sum, &h_out_f32,
                &batch_size, &top_k, &inter_stride, &in_dim, &gamma, &num_experts
            };
            return driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
        }
        FunctionHandle fn = require_kernel("moe_gu_alu_generic_dev");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {
            &d_layer_table, &d_topk_ids_i32, &x_data, &x_scales, &x_sum, &h_out_f32,
            &batch_size, &top_k, &inter_stride, &in_dim, &gamma,
            &tr_mask, &fold_sh, &use_f12, &is_ih4, &num_experts
        };
        return driver_->launch_kernel(fn, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, args);
    }

    return fail(ORBIQ_ERR_UNSUPPORTED, "Unsupported codec in moe_gate_up_swiglu_dev");
}

orbiq_status_t CudaCodecBackend::moe_down_reduce_dev(
    omoe_codec_id_t       codec,
    DevicePtr             d_layer_table,
    DevicePtr             d_topk_ids_i32,
    DevicePtr             d_topk_w_f32,
    DevicePtr             h_data,
    DevicePtr             h_scales,
    DevicePtr             h_sum,
    DevicePtr             y_out_f32,
    uint32_t              batch_size,
    uint32_t              top_k,
    uint32_t              out_dim,
    uint32_t              inter_stride,
    const CodecLutDevice& lut,
    StreamHandle          stream,
    uint32_t              num_experts
) {
    return moe_down_reduce_impl(
        codec, d_layer_table, d_topk_ids_i32, d_topk_w_f32,
        h_data, h_scales, h_sum, y_out_f32, nullptr,
        batch_size, top_k, out_dim, inter_stride, lut, stream, num_experts);
}

orbiq_status_t CudaCodecBackend::moe_down_slots_b1_dev(
    omoe_codec_id_t       codec,
    DevicePtr             d_layer_table,
    DevicePtr             d_topk_ids_i32,
    DevicePtr             d_topk_w_f32,
    DevicePtr             h_data,
    DevicePtr             h_scales,
    DevicePtr             h_sum,
    DevicePtr*            out_slot_y_ptr,
    uint32_t              top_k,
    uint32_t              out_dim,
    uint32_t              inter_stride,
    const CodecLutDevice& lut,
    StreamHandle          stream,
    uint32_t              num_experts
) {
    if (!out_slot_y_ptr || codec != OMOE_CODEC_Q2_IHT_F12 || top_k <= 1u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "moe_down_slots_b1_dev invalid arguments");
    }
    return moe_down_reduce_impl(
        codec, d_layer_table, d_topk_ids_i32, d_topk_w_f32,
        h_data, h_scales, h_sum, 0ULL, out_slot_y_ptr,
        1u, top_k, out_dim, inter_stride, lut, stream, num_experts);
}

orbiq_status_t CudaCodecBackend::moe_down_reduce_impl(
    omoe_codec_id_t       codec,
    DevicePtr             d_layer_table,
    DevicePtr             d_topk_ids_i32,
    DevicePtr             d_topk_w_f32,
    DevicePtr             h_data,
    DevicePtr             h_scales,
    DevicePtr             h_sum,
    DevicePtr             y_out_f32,
    DevicePtr*            out_slot_y_ptr,
    uint32_t              batch_size,
    uint32_t              top_k,
    uint32_t              out_dim,
    uint32_t              inter_stride,
    const CodecLutDevice& lut,
    StreamHandle          stream,
    uint32_t              num_experts
) {
    if (batch_size == 0u || out_dim == 0u) return ORBIQ_OK;
    if (top_k == 0u) {
        if (!y_out_f32) return fail(ORBIQ_ERR_INVALID_ARG, "moe_down_reduce_dev null y_out_f32");
        return driver_->memset_d8_async(y_out_f32, 0u, static_cast<size_t>(batch_size) * out_dim * sizeof(float), stream);
    }
    if (!d_layer_table || !d_topk_ids_i32 || !d_topk_w_f32 || !h_data || (!y_out_f32 && !out_slot_y_ptr) ||
        inter_stride < 256u || (inter_stride % 256u) != 0u) {
        return fail(ORBIQ_ERR_INVALID_ARG, "moe_down_reduce_dev invalid arguments");
    }
    const uint64_t total_slots64 = static_cast<uint64_t>(batch_size) * top_k;
    const bool use_grouped = (batch_size >= 4u && num_experts > 0u && num_experts <= 511u && total_slots64 <= 65535ULL);
    if (use_grouped) {
        const uint32_t total_slots = static_cast<uint32_t>(total_slots64);
        orbiq_status_t st = ensure_scratch_moe(total_slots, out_dim);
        if (st != ORBIQ_OK) return st;
        FunctionHandle grp_fn = require_kernel("moe_group_slots_u32");
        if (!grp_fn) return ORBIQ_ERR_NOT_FOUND;
        FunctionHandle red_fn = require_kernel("moe_reduce_slots_f32");
        if (!red_fn) return ORBIQ_ERR_NOT_FOUND;
        DevicePtr p_sorted = scratch_moe_sorted_slots_.ptr();
        DevicePtr p_ueids  = scratch_moe_unique_eids_.ptr();
        DevicePtr p_offs   = scratch_moe_group_offsets_.ptr();
        DevicePtr p_ngrp   = scratch_moe_num_groups_.ptr();
        DevicePtr p_slot_y = scratch_moe_slot_y_.ptr();
        uint32_t  ts_arg   = total_slots;
        void* grp_args[] = {&d_topk_ids_i32, &p_sorted, &p_ueids, &p_offs, &p_ngrp, &ts_arg, &num_experts};
        st = driver_->launch_kernel(grp_fn, 1u, 1u, 1u, 256u, 1u, 1u, 0u, stream, grp_args);
        if (st != ORBIQ_OK) return st;

        const uint32_t gx = (out_dim + 127u) >> 7u;
        const uint32_t gy = total_slots;
        if (codec == OMOE_CODEC_Q4_KWT_L16) {
            if (!lut.ptr) return fail(ORBIQ_ERR_INVALID_ARG, "Q4 MoE down requires non-null LUT");
            FunctionHandle fn = require_kernel("moe_dn_kwt_q4_l16_grouped_dev");
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            DevicePtr lut_ptr = lut.ptr;
            void* args[] = {
                &d_layer_table, &p_sorted, &p_ueids, &p_offs, &p_ngrp, &d_topk_w_f32,
                &lut_ptr, &h_data, &p_slot_y, &top_k, &out_dim, &inter_stride, &num_experts
            };
            st = driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
        } else if (codec == OMOE_CODEC_Q2_IHT_F12) {
            if (!h_scales) return fail(ORBIQ_ERR_INVALID_ARG, "Q2 moe_down_reduce_dev requires h_scales");
            float gamma = lut.gamma;
            bool is_fast_f12 = false;
            uint32_t tr_mask = 0u, fold_sh = 0u, use_f12 = 0u, is_ih4 = 0u;
            resolve_alu_params(lut, is_fast_f12, tr_mask, fold_sh, use_f12, is_ih4);
            if (is_fast_f12) {
                FunctionHandle fn = require_kernel("moe_dn_alu_f12_grouped_dev");
                if (!fn) return ORBIQ_ERR_NOT_FOUND;
                void* args[] = {
                    &d_layer_table, &p_sorted, &p_ueids, &p_offs, &p_ngrp, &d_topk_w_f32,
                    &h_data, &h_scales, &h_sum, &p_slot_y, &top_k, &out_dim, &inter_stride, &gamma, &num_experts
                };
                st = driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
            } else {
                FunctionHandle fn = require_kernel("moe_dn_alu_generic_grouped_dev");
                if (!fn) return ORBIQ_ERR_NOT_FOUND;
                void* args[] = {
                    &d_layer_table, &p_sorted, &p_ueids, &p_offs, &p_ngrp, &d_topk_w_f32,
                    &h_data, &h_scales, &h_sum, &p_slot_y, &top_k, &out_dim, &inter_stride, &gamma,
                    &tr_mask, &fold_sh, &use_f12, &is_ih4, &num_experts
                };
                st = driver_->launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, stream, args);
            }
        } else {
            return fail(ORBIQ_ERR_UNSUPPORTED, "Unsupported codec in moe_down_reduce_dev");
        }
        if (st != ORBIQ_OK) return st;

        void* red_args[] = {&p_slot_y, &y_out_f32, &batch_size, &top_k, &out_dim};
        return driver_->launch_kernel(red_fn, gx, batch_size, 1u, 128u, 1u, 1u, 0u, stream, red_args);
    }

    const uint32_t gx = (out_dim + 31u) >> 5u;
    const uint32_t gy = batch_size;

    if (codec == OMOE_CODEC_Q4_KWT_L16) {
        if (!lut.ptr) return fail(ORBIQ_ERR_INVALID_ARG, "Q4 MoE down requires non-null LUT");
        FunctionHandle fn = require_kernel("moe_dn_kwt_q4_l16_dev");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        DevicePtr lut_ptr = lut.ptr;
        void* args[] = {
            &d_layer_table, &d_topk_ids_i32, &d_topk_w_f32, &lut_ptr, &h_data, &y_out_f32,
            &batch_size, &top_k, &out_dim, &inter_stride, &num_experts
        };
        return driver_->launch_kernel(fn, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, args);
    }

    if (!h_scales) {
        return fail(ORBIQ_ERR_INVALID_ARG, "Q2 moe_down_reduce_dev requires h_scales");
    }
    float gamma = lut.gamma;

    if (codec == OMOE_CODEC_Q2_IHT_F12) {
        bool is_fast_f12 = false;
        uint32_t tr_mask = 0u, fold_sh = 0u, use_f12 = 0u, is_ih4 = 0u;
        resolve_alu_params(lut, is_fast_f12, tr_mask, fold_sh, use_f12, is_ih4);
        if (batch_size == 1u) {
            DevicePtr dst_ptr = y_out_f32;
            FunctionHandle red_fn = nullptr;
            if (top_k > 1u) {
                const orbiq_status_t sst = ensure_scratch_moe(top_k, out_dim);
                if (sst != ORBIQ_OK) return sst;
                if (out_slot_y_ptr == nullptr) {
                    red_fn = require_kernel("moe_reduce_slots_f32");
                    if (!red_fn) return ORBIQ_ERR_NOT_FOUND;
                }
                dst_ptr = scratch_moe_slot_y_.ptr();
            }
            orbiq_status_t st = ORBIQ_OK;
            if (is_fast_f12) {
                FunctionHandle fn = require_kernel("moe_dn_alu_f12_b1_dev");
                if (!fn) return ORBIQ_ERR_NOT_FOUND;
                void* args[] = {
                    &d_layer_table, &d_topk_ids_i32, &d_topk_w_f32, &h_data, &h_scales, &h_sum, &dst_ptr,
                    &top_k, &out_dim, &inter_stride, &gamma, &num_experts
                };
                st = driver_->launch_kernel(fn, gx, top_k, 1u, 64u, 1u, 1u, 0u, stream, args);
            } else {
                FunctionHandle fn = require_kernel("moe_dn_alu_generic_b1_dev");
                if (!fn) return ORBIQ_ERR_NOT_FOUND;
                void* args[] = {
                    &d_layer_table, &d_topk_ids_i32, &d_topk_w_f32, &h_data, &h_scales, &h_sum, &dst_ptr,
                    &top_k, &out_dim, &inter_stride, &gamma,
                    &tr_mask, &fold_sh, &use_f12, &is_ih4, &num_experts
                };
                st = driver_->launch_kernel(fn, gx, top_k, 1u, 64u, 1u, 1u, 0u, stream, args);
            }
            if (st != ORBIQ_OK) return st;
            if (out_slot_y_ptr != nullptr) {
                *out_slot_y_ptr = dst_ptr;
                return ORBIQ_OK;
            }
            if (top_k == 1u) return ORBIQ_OK;
            const uint32_t rgx = (out_dim + 127u) >> 7u;
            void* red_args[] = {&dst_ptr, &y_out_f32, &batch_size, &top_k, &out_dim};
            return driver_->launch_kernel(red_fn, rgx, 1u, 1u, 128u, 1u, 1u, 0u, stream, red_args);
        }
        if (is_fast_f12) {
            FunctionHandle fn = require_kernel("moe_dn_alu_f12_dev");
            if (!fn) return ORBIQ_ERR_NOT_FOUND;
            void* args[] = {
                &d_layer_table, &d_topk_ids_i32, &d_topk_w_f32, &h_data, &h_scales, &h_sum, &y_out_f32,
                &batch_size, &top_k, &out_dim, &inter_stride, &gamma, &num_experts
            };
            return driver_->launch_kernel(fn, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, args);
        }
        FunctionHandle fn = require_kernel("moe_dn_alu_generic_dev");
        if (!fn) return ORBIQ_ERR_NOT_FOUND;
        void* args[] = {
            &d_layer_table, &d_topk_ids_i32, &d_topk_w_f32, &h_data, &h_scales, &h_sum, &y_out_f32,
            &batch_size, &top_k, &out_dim, &inter_stride, &gamma,
            &tr_mask, &fold_sh, &use_f12, &is_ih4, &num_experts
        };
        return driver_->launch_kernel(fn, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, args);
    }

    return fail(ORBIQ_ERR_UNSUPPORTED, "Unsupported codec in moe_down_reduce_dev");
}

} // namespace orbiq::cuda
