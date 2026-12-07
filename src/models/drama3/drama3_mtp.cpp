#include "models/drama3/drama3_mtp.h"

#include <algorithm>
#include <cstring>

namespace orbiq::models::drama3 {

namespace {

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

cuda::AttentionConfig make_mtp_attn_cfg(const Drama3Config& cfg, const Drama3MtpLayer& ml) noexcept {
    cuda::AttentionConfig ac{};
    ac.head_dim             = cfg.mtp.head_dim;
    ac.n_q                  = cfg.mtp.n_head;
    ac.n_kv                 = cfg.mtp.n_kv_head;
    ac.page_size            = 16u;
    ac.partial_rope         = cfg.mtp.partial_rotary_factor;
    ac.rope_theta           = cfg.mtp.rope_theta;
    ac.eps                  = cfg.mtp.norm_eps;
    ac.gate_mode            = cfg.mtp.attn_output_gate ? cuda::AttnGateMode::Planar : cuda::AttnGateMode::None;
    ac.rotary_interleaved   = cfg.mtp.rotary_interleaved;
    ac.zero_centered_qknorm = cfg.mtp.zero_centered_gamma;
    ac.qknorm_w_is_f32      = ml.q_norm.valid() ? ml.q_norm.is_f32 : true;
    ac.q_row_stride         = ml.wqkv.M;
    ac.kv_row_stride        = ml.wqkv.M;
    return ac;
}

} // namespace

orbiq_status_t run_mtp_prefill_chunk(
    Drama3ExecContext& ctx,
    uint32_t           slot_idx,
    uint32_t           start_pos,
    uint32_t           n_mtp,
    const int64_t*     pm_data,
    uint32_t           pm_cols,
    cuda::StreamHandle stream,
    std::string*       err_out
) {
    if (n_mtp == 0u || ctx.weights.mtp_layers().empty()) return ORBIQ_OK;

    const Drama3Config&  cfg = ctx.cfg;
    const Drama3Weights& w   = ctx.weights;
    Drama3Workspace&     ws  = ctx.ws;
    const uint32_t       H   = cfg.hidden_size;
    const uint32_t       n_sh = cfg.mtp.shared_enrichment_layers;
    const bool           zc  = cfg.mtp.zero_centered_gamma;
    const float          eps = cfg.mtp.norm_eps;

    const uint32_t q_elems  = cfg.mtp.n_head * cfg.mtp.head_dim;
    const uint32_t qg_elems = q_elems * (cfg.mtp.attn_output_gate ? 2u : 1u);
    const uint32_t kv_elems = cfg.mtp.n_kv_head * cfg.mtp.head_dim;

    // 1. Compute unseen residual sum for each row in `[start_pos, start_pos + n_mtp)`
    for (uint32_t t = 0u; t < n_mtp; ++t) {
        const int64_t* cur_row = pm_data + static_cast<size_t>(start_pos + t) * pm_cols;
        w.compute_mtp_unseen_row(cur_row, pm_cols, cfg, ws.h_unseen_rows.data() + static_cast<size_t>(t) * H);
    }
    orbiq_status_t st = ctx.driver.memcpy_htod_async(
        ws.d_mtp_unseen, ws.h_unseen_rows.data(),
        static_cast<size_t>(n_mtp) * H * sizeof(float), stream);
    if (st != ORBIQ_OK) return st;

    st = ctx.kv_pool.ensure_slot_pages(slot_idx, start_pos + n_mtp, stream, err_out);
    if (st != ORBIQ_OK) return st;
    const cuda::DevicePtr bt_slot = ctx.kv_pool.device_block_table_slot(slot_idx);

    cuda::DevicePtr cur_h = ws.d_h_final;
    cuda::DevicePtr nxt_h = ws.d_mtp_h_a;

    const auto& mtp_layers = w.mtp_layers();
    const uint32_t n_res_cfg = std::max<uint32_t>(cfg.mtp.residual_layers, 1u);
    const bool can_batch_codes =
        (n_mtp <= ws.mtp_code_stride &&
         static_cast<size_t>(1u + n_res_cfg) * n_mtp <= ws.h_mtp_codes_stage.size());

    // Pre-stage ALL host-emb slices & per-token semantic code slices ONCE asynchronously (0 host syncs!).
    uint32_t host_slots_used = 0u;
    std::vector<uint32_t> layer_host_slot(mtp_layers.size(), UINT32_MAX);
    if (can_batch_codes) {
        int32_t* h_codes = ws.h_mtp_codes_stage.data();
        for (uint32_t t = 0u; t < n_mtp; ++t) {
            const int64_t* nxt_row = pm_data + static_cast<size_t>(start_pos + t + 1u) * pm_cols;
            const bool is_sem = (nxt_row[0] >= cfg.semantic_start_id && nxt_row[0] <= cfg.semantic_end_id);
            h_codes[t] = is_sem ? static_cast<int32_t>(t) : -1;
            for (uint32_t r = 0u; r < n_res_cfg; ++r) {
                int32_t rc = -1;
                const uint32_t col = (r == 0u) ? 1u : (1u + r);
                if (is_sem && col < pm_cols) {
                    rc = static_cast<int32_t>(nxt_row[col]);
                }
                h_codes[static_cast<size_t>(1u + r) * n_mtp + t] = rc;
            }
        }
        st = ctx.driver.memcpy_htod_async(
            ws.d_mtp_codes, h_codes,
            static_cast<size_t>(1u + n_res_cfg) * n_mtp * sizeof(int32_t), stream);
        if (st != ORBIQ_OK) return st;

        for (uint32_t idx = 0u; idx < mtp_layers.size(); ++idx) {
            const Drama3MtpLayer& ml = mtp_layers[idx];
            if (!ml.emb_on_host || host_slots_used >= ws.mtp_host_emb_slots || n_mtp > ws.mtp_emb_cap) {
                continue;
            }
            const uint32_t hslot  = host_slots_used++;
            layer_host_slot[idx]  = hslot;
            const bool     is_res = !ml.is_shared;
            const uint32_t r_idx  = is_res ? (idx - n_sh) : 0u;
            uint16_t* dst_base    = ws.h_mtp_emb_rows.data() + static_cast<size_t>(hslot) * n_mtp * H;
            for (uint32_t t = 0u; t < n_mtp; ++t) {
                const int64_t* nxt_row = pm_data + static_cast<size_t>(start_pos + t + 1u) * pm_cols;
                const bool is_sem = (nxt_row[0] >= cfg.semantic_start_id && nxt_row[0] <= cfg.semantic_end_id);
                uint16_t* dst = dst_base + static_cast<size_t>(t) * H;
                const uint32_t col = (r_idx == 0u) ? 1u : (1u + r_idx);
                if (is_sem && col < pm_cols) {
                    (void)w.read_mtp_host_emb_row(ml, static_cast<int32_t>(nxt_row[col]), H, dst);
                } else {
                    std::memset(dst, 0, static_cast<size_t>(H) * sizeof(uint16_t));
                }
            }
        }
        if (host_slots_used > 0u) {
            st = ctx.driver.memcpy_htod_async(
                ws.d_mtp_emb_rows, ws.h_mtp_emb_rows.data(),
                static_cast<size_t>(host_slots_used) * n_mtp * H * sizeof(uint16_t), stream);
            if (st != ORBIQ_OK) return st;
        }
    }

    for (uint32_t idx = 0u; idx < mtp_layers.size(); ++idx) {
        const Drama3MtpLayer& ml     = mtp_layers[idx];
        const bool            is_res = !ml.is_shared;
        const uint32_t        r_idx  = is_res ? (idx - n_sh) : 0u;

        // Batched [RMSNorm(E), RMSNorm(H)] concat over all n_mtp tokens in ONE launch
        if (can_batch_codes && (!ml.emb_on_host || layer_host_slot[idx] != UINT32_MAX)) {
            const cuda::DevicePtr emb_ptr = ml.emb_on_host
                ? (ws.d_mtp_emb_rows + static_cast<size_t>(layer_host_slot[idx]) * n_mtp * H * sizeof(uint16_t))
                : ml.d_emb_f16;
            const cuda::DevicePtr code_dev_ptr = ml.emb_on_host
                ? ws.d_mtp_codes
                : (ws.d_mtp_codes + static_cast<size_t>(1u + r_idx) * n_mtp * sizeof(int32_t));
            const int32_t emb_vocab = ml.emb_on_host
                ? static_cast<int32_t>(n_mtp)
                : static_cast<int32_t>(ml.emb_vocab_rows);
            st = ctx.ops.mtp_unfolded_eh_cat(
                cur_h, code_dev_ptr, 0, 1, emb_ptr, emb_vocab,
                (idx == 0u) ? ws.d_mtp_unseen : 0ULL,
                ml.enorm.ptr, ml.hnorm.ptr, ws.d_mtp_eh_cat,
                n_mtp, H, eps, stream, zc, ml.enorm.is_f32);
            if (st != ORBIQ_OK) return st;
        } else {
            // Defensive fallback only if a synthetic config exceeds pre-staged host-emb slots
            if (ml.emb_on_host) {
                bool any_sem = false;
                for (uint32_t t = 0u; t < n_mtp; ++t) {
                    const int64_t* nxt_row = pm_data + static_cast<size_t>(start_pos + t + 1u) * pm_cols;
                    const bool is_sem = (nxt_row[0] >= cfg.semantic_start_id && nxt_row[0] <= cfg.semantic_end_id);
                    uint16_t* dst = ws.h_mtp_emb_rows.data() + static_cast<size_t>(t) * H;
                    if (is_sem) {
                        any_sem = true;
                        const uint32_t col = (r_idx == 0u) ? 1u : (1u + r_idx);
                        (void)w.read_mtp_host_emb_row(ml, static_cast<int32_t>(nxt_row[col]), H, dst);
                    } else {
                        std::memset(dst, 0, static_cast<size_t>(H) * sizeof(uint16_t));
                    }
                }
                if (any_sem) {
                    st = ctx.driver.memcpy_htod_async(
                        ws.d_mtp_emb_rows, ws.h_mtp_emb_rows.data(),
                        static_cast<size_t>(n_mtp) * H * sizeof(uint16_t), stream);
                    if (st != ORBIQ_OK) return st;
                }
            }
            for (uint32_t t = 0u; t < n_mtp; ++t) {
                const int64_t* nxt_row = pm_data + static_cast<size_t>(start_pos + t + 1u) * pm_cols;
                const bool is_sem = (nxt_row[0] >= cfg.semantic_start_id && nxt_row[0] <= cfg.semantic_end_id);
                const uint32_t col = (r_idx == 0u) ? 1u : (1u + r_idx);
                const int32_t direct_code = is_sem ? static_cast<int32_t>(nxt_row[col]) : 0;
                const cuda::DevicePtr emb_ptr = is_sem
                    ? (ml.emb_on_host ? (ws.d_mtp_emb_rows + static_cast<size_t>(t) * H * sizeof(uint16_t)) : ml.d_emb_f16)
                    : 0ULL;
                const int32_t emb_vocab = is_sem ? (ml.emb_on_host ? 1 : static_cast<int32_t>(ml.emb_vocab_rows)) : 0;
                const int32_t eff_code  = (is_sem && ml.emb_on_host) ? 0 : direct_code;
                st = ctx.ops.mtp_unfolded_eh_cat(
                    cur_h + static_cast<size_t>(t) * H * sizeof(float),
                    0ULL, eff_code, is_sem, emb_ptr, emb_vocab,
                    (idx == 0u) ? (ws.d_mtp_unseen + static_cast<size_t>(t) * H * sizeof(float)) : 0ULL,
                    ml.enorm.ptr, ml.hnorm.ptr,
                    ws.d_mtp_eh_cat + static_cast<size_t>(t) * 2u * H * sizeof(float),
                    1u, H, eps, stream, zc, ml.enorm.is_f32);
                if (st != ORBIQ_OK) return st;
            }
        }

        // eh_proj: [n_mtp, 2*H] -> [n_mtp, H]
        if ((st = dispatch_linear(ctx.codec, ml.eh_proj, ws.d_mtp_eh_cat, nxt_h, n_mtp, stream, err_out)) != ORBIQ_OK) {
            return st;
        }

        // Attention block: RMSNorm -> wqkv -> Causal FlashAttention (Planar gate + Interleaved RoPE) -> wo -> residual
        if ((st = ctx.ops.zero_centered_rmsnorm(nxt_h, ml.attn_norm.ptr, ws.d_h_norm, n_mtp, H, eps,
                                                stream, zc, ml.attn_norm.is_f32)) != ORBIQ_OK ||
            (st = dispatch_linear(ctx.codec, ml.wqkv, ws.d_h_norm, ws.d_qkv, n_mtp, stream, err_out)) != ORBIQ_OK) {
            return st;
        }

        const cuda::AttentionConfig ac = make_mtp_attn_cfg(cfg, ml);
        const cuda::DevicePtr kv_pages = ctx.kv_pool.kv_pages_layer(ml.kv_layer_idx);
        const cuda::DevicePtr k_ptr    = ws.d_qkv + static_cast<size_t>(qg_elems) * sizeof(float);
        const cuda::DevicePtr v_ptr    = k_ptr    + static_cast<size_t>(kv_elems) * sizeof(float);
        if ((st = ctx.ops.causal_flash_attn_prefill(
                ws.d_qkv, k_ptr, v_ptr,
                ml.q_norm.valid() ? ml.q_norm.ptr : 0ULL,
                ml.k_norm.valid() ? ml.k_norm.ptr : 0ULL,
                kv_pages, bt_slot, start_pos, n_mtp, ws.d_attn_out, stream, ac)) != ORBIQ_OK ||
            (st = dispatch_linear(ctx.codec, ml.wo, ws.d_attn_out, ws.d_tmp_h, n_mtp, stream, err_out)) != ORBIQ_OK ||
            (st = ctx.ops.axpy_rmsnorm(nxt_h, ws.d_tmp_h, 1.0f, ml.ffn_norm.ptr, ws.d_h_norm,
                                       n_mtp, H, eps, stream, zc, ml.ffn_norm.is_f32)) != ORBIQ_OK) {
            return st;
        }

        // SwiGLU FFN + final_layernorm (shared d_h_norm rotation between w1 and w3)
        const LinearProjTarget mtp_mlp[2] = {
            {&ml.w1, ws.d_mtp_g},
            {&ml.w3, ws.d_mtp_u}
        };
        if ((st = dispatch_shared_linears(ctx.codec, ws, ws.d_h_norm, n_mtp, H, mtp_mlp, 2u, stream, err_out)) != ORBIQ_OK ||
            (st = ctx.ops.silu_mul(ws.d_mtp_g, ws.d_mtp_u, ws.d_mtp_act, n_mtp * ml.w1.M, stream)) != ORBIQ_OK ||
            (st = dispatch_linear(ctx.codec, ml.w2, ws.d_mtp_act, ws.d_tmp_h, n_mtp, stream, err_out)) != ORBIQ_OK ||
            (st = ctx.ops.axpy_rmsnorm(nxt_h, ws.d_tmp_h, 1.0f, ml.final_norm.ptr, nxt_h,
                                       n_mtp, H, eps, stream, zc, ml.final_norm.is_f32)) != ORBIQ_OK) {
            return st;
        }

        cur_h = nxt_h;
        nxt_h = (cur_h == ws.d_mtp_h_a) ? ws.d_mtp_h_b : ws.d_mtp_h_a;
    }

    return ORBIQ_OK;
}

orbiq_status_t run_mtp_decode_step(
    Drama3ExecContext& ctx,
    uint32_t           slot_idx,
    uint32_t           pos,
    cuda::DevicePtr    h_normed_f32,
    int32_t            c0,
    bool               is_sem,
    const float*       unseen_host_or_null,
    float              temperature,
    int32_t            top_k,
    float              top_p,
    int32_t*                 out_c_res,
    const int32_t*           teacher_c_res,
    cuda::StreamHandle       stream,
    std::string*             err_out,
    runtime::CudaGraphCache* graph_cache
) {
    const Drama3Config&  cfg   = ctx.cfg;
    const Drama3Weights& w     = ctx.weights;
    Drama3Workspace&     ws    = ctx.ws;
    const uint32_t       H     = cfg.hidden_size;
    const uint32_t       n_sh  = cfg.mtp.shared_enrichment_layers;
    const uint32_t       n_res = cfg.mtp.residual_layers;
    const uint32_t       rv    = std::max<uint32_t>(1u, cfg.mtp.residual_vocab_size);
    const bool           zc    = cfg.mtp.zero_centered_gamma;
    const float          eps   = cfg.mtp.norm_eps;

    if (w.mtp_layers().empty()) {
        if (out_c_res && n_res > 0u) std::memset(out_c_res, 0, static_cast<size_t>(n_res) * sizeof(int32_t));
        return ORBIQ_OK;
    }

    orbiq_status_t st = ctx.kv_pool.ensure_slot_pages(slot_idx, pos + 1u, stream, err_out);
    if (st != ORBIQ_OK) return st;
    st = ctx.kv_pool.set_slot_seq_len(slot_idx, pos + 1u, stream);
    if (st != ORBIQ_OK) return st;

    const cuda::DevicePtr bt_slot   = ctx.kv_pool.device_block_table_slot(slot_idx);
    const uint32_t        max_pages = ctx.kv_pool.max_pages_per_seq();
    const cuda::DevicePtr d_sl      = ctx.kv_pool.device_seq_lens() + static_cast<size_t>(slot_idx) * sizeof(int32_t);

    if (unseen_host_or_null != nullptr) {
        if (unseen_host_or_null != ws.h_unseen_rows.data()) {
            std::memcpy(ws.h_unseen_rows.data(), unseen_host_or_null, static_cast<size_t>(H) * sizeof(float));
        }
        st = ctx.driver.memcpy_htod_async(ws.d_mtp_unseen, ws.h_unseen_rows.data(),
                                          static_cast<size_t>(H) * sizeof(float), stream);
    } else {
        st = ctx.driver.memset_d8_async(ws.d_mtp_unseen, 0u, static_cast<size_t>(H) * sizeof(float), stream);
    }
    if (st != ORBIQ_OK) return st;

    int32_t* h_codes = static_cast<int32_t*>(ws.h_mtp_codes_pinned.host_ptr());
    std::memset(h_codes, 0, 16u * sizeof(int32_t));
    h_codes[0] = c0;
    if (teacher_c_res != nullptr) {
        for (uint32_t r = 0u; r < n_res && (1u + r) < 16u; ++r) h_codes[1u + r] = teacher_c_res[r];
    }
    st = ctx.driver.memcpy_htod_async(ws.d_mtp_codes, h_codes, (1u + n_res) * sizeof(int32_t), stream);
    if (st != ORBIQ_OK) return st;

    const uint32_t q_elems  = cfg.mtp.n_head * cfg.mtp.head_dim;
    const uint32_t qg_elems = q_elems * (cfg.mtp.attn_output_gate ? 2u : 1u);
    const uint32_t kv_elems = cfg.mtp.n_kv_head * cfg.mtp.head_dim;

    // Pre-stage all host-side MTP embedding rows (shared 0..3 + res 0 = 5 rows * 4 KB = 20 KB) in ONE async H2D!
    const auto& mtp_layers = w.mtp_layers();
    if (is_sem) {
        uint32_t host_rows_staged = 0u;
        for (uint32_t idx = 0u; idx < mtp_layers.size(); ++idx) {
            const auto& ml = mtp_layers[idx];
            if (!ml.emb_on_host) continue;
            uint16_t* dst = ws.h_mtp_emb_rows.data() + static_cast<size_t>(idx) * H;
            (void)w.read_mtp_host_emb_row(ml, c0, H, dst);
            host_rows_staged = idx + 1u;
        }
        if (host_rows_staged > 0u) {
            st = ctx.driver.memcpy_htod_async(
                ws.d_mtp_emb_rows, ws.h_mtp_emb_rows.data(),
                static_cast<size_t>(host_rows_staged) * H * sizeof(uint16_t), stream);
            if (st != ORBIQ_OK) return st;
        }
    }

    cuda::RasSampleParams rpar{};
    rpar.temperature        = temperature;
    rpar.top_k              = (top_k > 0) ? top_k : 30;
    rpar.top_p              = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 0.8f;
    rpar.eps_cut            = 0.0f;
    rpar.repetition_penalty = 1.0f;
    rpar.rep_window         = 0u;
    rpar.ras_window         = 0u;
    rpar.eos_index          = -1;
    rpar.update_ring        = false;

    const bool can_graph_mtp =
        (graph_cache != nullptr && graph_cache->is_initialized() &&
         slot_idx == 0u && is_sem && teacher_c_res == nullptr &&
         h_normed_f32 == ws.d_last_h_final);
    const cuda::DevicePtr d_sample_params = can_graph_mtp ? graph_cache->device_sample_params() : 0ULL;

    auto run_mtp_kernels = [&](cuda::StreamHandle kstream) -> orbiq_status_t {
        cuda::DevicePtr cur_h = h_normed_f32;
        cuda::DevicePtr nxt_h = ws.d_mtp_h_a;
        for (uint32_t idx = 0u; idx < mtp_layers.size(); ++idx) {
            const Drama3MtpLayer& ml     = mtp_layers[idx];
            const bool            is_res = !ml.is_shared;
            const uint32_t        r_idx  = is_res ? (idx - n_sh) : 0u;

            cuda::DevicePtr emb_ptr      = 0ULL;
            cuda::DevicePtr code_dev_ptr = 0ULL;
            int32_t         emb_vocab    = 0;
            if (is_sem) {
                if (ml.emb_on_host) {
                    emb_ptr   = ws.d_mtp_emb_rows + static_cast<size_t>(idx) * H * sizeof(uint16_t);
                    emb_vocab = 1;
                } else {
                    emb_ptr      = ml.d_emb_f16;
                    code_dev_ptr = ws.d_mtp_codes + static_cast<size_t>(r_idx) * sizeof(int32_t);
                    emb_vocab    = static_cast<int32_t>(ml.emb_vocab_rows);
                }
            }

            orbiq_status_t kst = ORBIQ_OK;
            if ((kst = ctx.ops.mtp_unfolded_eh_cat(
                    cur_h, code_dev_ptr, 0, is_sem, emb_ptr, emb_vocab,
                    (idx == 0u) ? ws.d_mtp_unseen : 0ULL,
                    ml.enorm.ptr, ml.hnorm.ptr, ws.d_mtp_eh_cat,
                    1u, H, eps, kstream, zc, ml.enorm.is_f32)) != ORBIQ_OK ||
                (kst = dispatch_linear(ctx.codec, ml.eh_proj, ws.d_mtp_eh_cat, nxt_h, 1u, kstream, err_out)) != ORBIQ_OK ||
                (kst = ctx.ops.zero_centered_rmsnorm(nxt_h, ml.attn_norm.ptr, ws.d_h_norm, 1u, H, eps,
                                                    kstream, zc, ml.attn_norm.is_f32)) != ORBIQ_OK ||
                (kst = dispatch_linear(ctx.codec, ml.wqkv, ws.d_h_norm, ws.d_qkv, 1u, kstream, err_out)) != ORBIQ_OK) {
                return kst;
            }

            const cuda::AttentionConfig ac = make_mtp_attn_cfg(cfg, ml);
            const cuda::DevicePtr kv_pages = ctx.kv_pool.kv_pages_layer(ml.kv_layer_idx);
            const cuda::DevicePtr k_ptr    = ws.d_qkv + static_cast<size_t>(qg_elems) * sizeof(float);
            const cuda::DevicePtr v_ptr    = k_ptr    + static_cast<size_t>(kv_elems) * sizeof(float);
            const LinearProjTarget mtp_dec_mlp[2] = {
                {&ml.w1, ws.d_mtp_g},
                {&ml.w3, ws.d_mtp_u}
            };
            if ((kst = ctx.ops.paged_gqa_decode(
                    ws.d_qkv, k_ptr, v_ptr,
                    ml.q_norm.valid() ? ml.q_norm.ptr : 0ULL,
                    ml.k_norm.valid() ? ml.k_norm.ptr : 0ULL,
                    kv_pages, bt_slot, max_pages, d_sl, ws.d_attn_out, 1u, kstream, ac)) != ORBIQ_OK ||
                (kst = dispatch_linear(ctx.codec, ml.wo, ws.d_attn_out, ws.d_tmp_h, 1u, kstream, err_out)) != ORBIQ_OK ||
                (kst = ctx.ops.axpy_rmsnorm(nxt_h, ws.d_tmp_h, 1.0f, ml.ffn_norm.ptr, ws.d_h_norm,
                                           1u, H, eps, kstream, zc, ml.ffn_norm.is_f32)) != ORBIQ_OK ||
                (kst = dispatch_shared_linears(ctx.codec, ws, ws.d_h_norm, 1u, H, mtp_dec_mlp, 2u, kstream, err_out)) != ORBIQ_OK ||
                (kst = ctx.ops.silu_mul(ws.d_mtp_g, ws.d_mtp_u, ws.d_mtp_act, ml.w1.M, kstream)) != ORBIQ_OK ||
                (kst = dispatch_linear(ctx.codec, ml.w2, ws.d_mtp_act, ws.d_tmp_h, 1u, kstream, err_out)) != ORBIQ_OK ||
                (kst = ctx.ops.axpy_rmsnorm(nxt_h, ws.d_tmp_h, 1.0f, ml.final_norm.ptr, nxt_h,
                                           1u, H, eps, kstream, zc, ml.final_norm.is_f32)) != ORBIQ_OK) {
                return kst;
            }

            cur_h = nxt_h;
            nxt_h = (cur_h == ws.d_mtp_h_a) ? ws.d_mtp_h_b : ws.d_mtp_h_a;

            // Residual codebook head + GPU-side sampling (0 intermediate host syncs!)
            if (is_res && teacher_c_res == nullptr) {
                if (!ml.head_res.valid()) {
                    set_err(err_out, "Drama3Mtp: missing residual head weight");
                    return ORBIQ_ERR_INTERNAL;
                }
                if ((kst = dispatch_linear(ctx.codec, ml.head_res, cur_h, ws.d_mtp_logits, 1u, kstream, err_out)) != ORBIQ_OK) {
                    return kst;
                }
                const cuda::DevicePtr out_c_dev = ws.d_mtp_codes + static_cast<size_t>(r_idx + 1u) * sizeof(int32_t);
                kst = ctx.ops.sample_semantic_ras_gpu(
                    ws.d_mtp_logits, 0ULL, 0ULL, 0, 0u,
                    rpar, ws.d_mtp_rng, out_c_dev, 1u, ml.head_res.M, kstream, d_sample_params);
                if (kst != ORBIQ_OK) return kst;
            }
        }
        return ORBIQ_OK;
    };

    if (can_graph_mtp) {
        // Single cached MTP CUDA Graph (`variant_tag = 1u`) across ALL `(temp, top_p, top_k)` tuples:
        // dynamic sampling params are uploaded via event-fenced async H2D prior to graph launch.
        const cuda::DeviceSampleParams dsp = cuda::DeviceSampleParams::from_ras_params(rpar);
        st = graph_cache->update_sample_params_async(dsp, stream);
        if (st != ORBIQ_OK) return st;
        st = graph_cache->capture_or_replay(
            runtime::GraphCacheKey{1u, 1u}, stream, run_mtp_kernels, nullptr, err_out);
    } else {
        st = run_mtp_kernels(stream);
    }
    if (st != ORBIQ_OK) return st;

    if (teacher_c_res == nullptr && out_c_res != nullptr) {
        st = ctx.driver.memcpy_dtoh_async(
            h_codes, ws.d_mtp_codes + sizeof(int32_t), static_cast<size_t>(n_res) * sizeof(int32_t), stream);
        if (st != ORBIQ_OK) return st;
        st = ctx.driver.stream_synchronize(stream);
        if (st != ORBIQ_OK) return st;
        for (uint32_t r = 0u; r < n_res; ++r) {
            out_c_res[r] = std::clamp<int32_t>(h_codes[r], 0, static_cast<int32_t>(rv) - 1);
        }
    }
    return ORBIQ_OK;
}

} // namespace orbiq::models::drama3
