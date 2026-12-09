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
    ac.allow_splitk         = false;
    return ac;
}

orbiq_status_t run_mtp_layer_decode_core(
    Drama3ExecContext&           ctx,
    const Drama3MtpLayer&        ml,
    uint32_t                     idx,
    uint32_t                     r_idx,
    bool                         is_res,
    uint32_t                     B,
    cuda::DevicePtr              cur_h,
    cuda::DevicePtr              nxt_h,
    cuda::DevicePtr              code_dev_ptr,
    bool                         is_sem,
    cuda::DevicePtr              emb_ptr,
    int32_t                      emb_vocab,
    cuda::DevicePtr              bt_ptr,
    cuda::DevicePtr              d_seq_lens,
    cuda::DevicePtr              d_slot_ids_or_null,
    bool                         sample_residual,
    const cuda::RasSampleParams& rpar,
    cuda::DevicePtr              d_sample_params,
    bool                         params_per_batch,
    cuda::DevicePtr              d_sample_slot_ids_or_null,
    cuda::DevicePtr              out_code_dev,
    cuda::StreamHandle           kstream,
    std::string*                 err_out
) {
    const Drama3Config& cfg = ctx.cfg;
    Drama3Workspace&    ws  = ctx.ws;
    const uint32_t      H   = cfg.hidden_size;
    const bool          zc  = cfg.mtp.zero_centered_gamma;
    const float         eps = cfg.mtp.norm_eps;

    const uint32_t q_elems  = cfg.mtp.n_head * cfg.mtp.head_dim;
    const uint32_t qg_elems = q_elems * (cfg.mtp.attn_output_gate ? 2u : 1u);
    const uint32_t kv_elems = cfg.mtp.n_kv_head * cfg.mtp.head_dim;

    orbiq_status_t kst = ORBIQ_OK;
    const bool p_ev = (ctx.prof != nullptr && ctx.prof->no_sync_events && B == 1u);
    auto rec_m = [&](uint32_t off) {
        if (p_ev) {
            const size_t ei = static_cast<size_t>(idx) * 8u + off;
            if (ei < ctx.prof->mtp_evs.size()) (void)ctx.prof->mtp_evs[ei].record(kstream);
        }
    };
    rec_m(0u);
    const bool use_fused_eh_u4 =
        (B == 1u && H == 2048u && ml.eh_proj.is_u4_b64() && ml.eh_proj.K == 4096u &&
         ml.enorm.is_f32 == ml.hnorm.is_f32 &&
         (ml.eh_proj.rht_mode == OMOE_RHT_NONE || ml.eh_proj.rht_mode == OMOE_RHT_256 ||
          ml.eh_proj.rht_mode == OMOE_RHT_FULL));
    if (use_fused_eh_u4) {
        kst = ctx.codec.mtp_eh_cat_rht256_quant_u4_gemv(
            cur_h, code_dev_ptr, 0, is_sem, emb_ptr, emb_vocab,
            (idx == 0u) ? ws.d_mtp_unseen : 0ULL,
            ml.enorm.ptr, ml.hnorm.ptr, ml.enorm.is_f32, eps, zc,
            d_sample_slot_ids_or_null,
            ml.eh_proj.w_tiles, ml.eh_proj.scales, nxt_h,
            B, ml.eh_proj.M, H, ml.eh_proj.rht_seed, ml.eh_proj.rht_mode, kstream);
        if (kst != ORBIQ_OK) {
            if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
            return kst;
        }
    } else if ((kst = ctx.ops.mtp_unfolded_eh_cat(
            cur_h, code_dev_ptr, 0, is_sem, emb_ptr, emb_vocab,
            (idx == 0u) ? ws.d_mtp_unseen : 0ULL,
            ml.enorm.ptr, ml.hnorm.ptr, ws.d_mtp_eh_cat,
            B, H, eps, kstream, zc, ml.enorm.is_f32, d_sample_slot_ids_or_null)) != ORBIQ_OK ||
        (kst = dispatch_linear(ctx.codec, ml.eh_proj, ws.d_mtp_eh_cat, nxt_h, B, kstream, err_out)) != ORBIQ_OK) {
        return kst;
    }
    rec_m(1u);
    const bool rht_wqkv_ok = (B == 1u && H == 2048u && ml.wqkv.is_u4_b64() && ml.wqkv.K == H &&
                              (ml.wqkv.rht_mode == OMOE_RHT_NONE || ml.wqkv.rht_mode == OMOE_RHT_256 || ml.wqkv.rht_mode == OMOE_RHT_FULL));
    if (rht_wqkv_ok) {
        if ((kst = ctx.codec.rmsnorm_rht256_quant_i8(
                nxt_h, ml.attn_norm.ptr, eps, zc, ml.attn_norm.is_f32, 0ULL,
                ws.d_moe_x_i8, ws.d_moe_x_sc, 0ULL, 1u, H, ml.wqkv.rht_seed, ml.wqkv.rht_mode, kstream)) != ORBIQ_OK ||
            (kst = ctx.codec.dense_gemv_prerot_u4(
                ml.wqkv.w_tiles, ml.wqkv.scales, ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_qkv, ml.wqkv.M, H, kstream)) != ORBIQ_OK) {
            if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
            return kst;
        }
    } else if ((kst = ctx.ops.zero_centered_rmsnorm(nxt_h, ml.attn_norm.ptr, ws.d_h_norm, B, H, eps,
                                                     kstream, zc, ml.attn_norm.is_f32)) != ORBIQ_OK ||
               (kst = dispatch_linear(ctx.codec, ml.wqkv, ws.d_h_norm, ws.d_qkv, B, kstream, err_out)) != ORBIQ_OK) {
        return kst;
    }
    rec_m(2u);

    const cuda::AttentionConfig ac = make_mtp_attn_cfg(cfg, ml);
    const cuda::DevicePtr kv_pages = ctx.kv_pool.kv_pages_layer(ml.kv_layer_idx);
    const cuda::DevicePtr k_ptr    = ws.d_qkv + static_cast<size_t>(qg_elems) * sizeof(float);
    const cuda::DevicePtr v_ptr    = k_ptr    + static_cast<size_t>(kv_elems) * sizeof(float);
    const uint32_t max_pages = ctx.kv_pool.max_pages_per_seq();
    if ((kst = ctx.ops.paged_gqa_decode(
            ws.d_qkv, k_ptr, v_ptr,
            ml.q_norm.valid() ? ml.q_norm.ptr : 0ULL,
            ml.k_norm.valid() ? ml.k_norm.ptr : 0ULL,
            kv_pages, bt_ptr, max_pages, d_seq_lens, ws.d_attn_out, B, kstream, ac, d_slot_ids_or_null)) != ORBIQ_OK) {
        return kst;
    }
    rec_m(3u);
    if ((kst = dispatch_linear(ctx.codec, ml.wo, ws.d_attn_out, ws.d_tmp_h, B, kstream, err_out)) != ORBIQ_OK) {
        return kst;
    }
    rec_m(4u);
    const bool rht_ffn_ok = (B == 1u && H == 2048u && ml.w1.is_u4_b64() && ml.w3.is_u4_b64() &&
                             ml.w1.M == ml.w3.M && ml.w1.K == H && ml.w3.K == H &&
                             ml.w1.rht_seed == ml.w3.rht_seed && ml.w1.rht_mode == ml.w3.rht_mode &&
                             (ml.w1.rht_mode == OMOE_RHT_NONE || ml.w1.rht_mode == OMOE_RHT_256 || ml.w1.rht_mode == OMOE_RHT_FULL));
    if (rht_ffn_ok) {
        if ((kst = ctx.codec.axpy_rmsnorm_rht256_quant_i8(
                nxt_h, ws.d_tmp_h, nxt_h, ml.ffn_norm.ptr, eps, zc, ml.ffn_norm.is_f32, 0ULL,
                ws.d_moe_x_i8, ws.d_moe_x_sc, 0ULL, 1u, H, ml.w1.rht_seed, ml.w1.rht_mode, kstream)) != ORBIQ_OK ||
            (kst = ctx.codec.dense_gemv_prerot_u4_gu_swiglu(
                ml.w1.w_tiles, ml.w1.scales, ml.w3.w_tiles, ml.w3.scales,
                ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_mtp_act, ml.w1.M, H, kstream)) != ORBIQ_OK) {
            if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
            return kst;
        }
    } else if ((kst = ctx.ops.axpy_rmsnorm(nxt_h, ws.d_tmp_h, 1.0f, ml.ffn_norm.ptr, ws.d_h_norm,
                                            B, H, eps, kstream, zc, ml.ffn_norm.is_f32)) != ORBIQ_OK ||
               (kst = dispatch_gated_swiglu(ctx.ops, ctx.codec, ws, ml.w1, ml.w3, ws.d_h_norm,
                                            ws.d_mtp_g, ws.d_mtp_u, ws.d_mtp_act, B, H, kstream, err_out)) != ORBIQ_OK) {
        return kst;
    }
    if ((kst = dispatch_linear(ctx.codec, ml.w2, ws.d_mtp_act, ws.d_tmp_h, B, kstream, err_out)) != ORBIQ_OK) {
        return kst;
    }
    rec_m(5u);

    const bool can_fuse_head = (is_res && sample_residual && B == 1u && H == 2048u &&
                                ml.head_res.valid() && ml.head_res.is_i8_b256() && ml.head_res.K == H &&
                                (ml.head_res.rht_mode == OMOE_RHT_NONE || ml.head_res.rht_mode == OMOE_RHT_256 || ml.head_res.rht_mode == OMOE_RHT_FULL));
    if (can_fuse_head) {
        if (ml.head_res.M > ws.res_vocab_cap) {
            set_err(err_out, "Drama3Mtp: residual head vocab exceeds workspace capacity");
            return ORBIQ_ERR_INVALID_ARG;
        }
        if ((kst = ctx.codec.axpy_rmsnorm_rht256_quant_i8(
                nxt_h, ws.d_tmp_h, 0ULL, ml.final_norm.ptr, eps, zc, ml.final_norm.is_f32, nxt_h,
                ws.d_moe_x_i8, ws.d_moe_x_sc, 0ULL, 1u, H, ml.head_res.rht_seed, ml.head_res.rht_mode, kstream)) != ORBIQ_OK ||
            (kst = ctx.codec.dense_gemv_prerot_i8(
                ml.head_res.w_tiles, ml.head_res.scales, ws.d_moe_x_i8, ws.d_moe_x_sc,
                ws.d_mtp_logits, ml.head_res.M, H, kstream)) != ORBIQ_OK) {
            if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
            return kst;
        }
        rec_m(6u);
        kst = ctx.ops.sample_semantic_ras_gpu(
            ws.d_mtp_logits, 0ULL, 0ULL, 0, 0u,
            rpar, ws.d_mtp_rng, out_code_dev, B, ml.head_res.M, kstream,
            d_sample_params, params_per_batch, d_sample_slot_ids_or_null);
        if (kst != ORBIQ_OK) return kst;
        rec_m(7u);
        (void)r_idx;
        return ORBIQ_OK;
    }

    if ((kst = ctx.ops.axpy_rmsnorm(nxt_h, ws.d_tmp_h, 1.0f, ml.final_norm.ptr, nxt_h,
                                    B, H, eps, kstream, zc, ml.final_norm.is_f32)) != ORBIQ_OK) {
        return kst;
    }
    rec_m(6u);

    if (is_res && sample_residual) {
        if (!ml.head_res.valid()) {
            set_err(err_out, "Drama3Mtp: missing residual head weight");
            return ORBIQ_ERR_INTERNAL;
        }
        if (ml.head_res.M > ws.res_vocab_cap) {
            set_err(err_out, "Drama3Mtp: residual head vocab exceeds workspace capacity");
            return ORBIQ_ERR_INVALID_ARG;
        }
        if ((kst = dispatch_linear(ctx.codec, ml.head_res, nxt_h, ws.d_mtp_logits, B, kstream, err_out)) != ORBIQ_OK) {
            return kst;
        }
        kst = ctx.ops.sample_semantic_ras_gpu(
            ws.d_mtp_logits, 0ULL, 0ULL, 0, 0u,
            rpar, ws.d_mtp_rng, out_code_dev, B, ml.head_res.M, kstream,
            d_sample_params, params_per_batch, d_sample_slot_ids_or_null);
        if (kst != ORBIQ_OK) return kst;
    }
    rec_m(7u);
    (void)r_idx;
    return ORBIQ_OK;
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

    if (w.mtp_layers().empty()) {
        if (out_c_res && n_res > 0u) std::memset(out_c_res, 0, static_cast<size_t>(n_res) * sizeof(int32_t));
        return ORBIQ_OK;
    }

    orbiq_status_t st = ctx.kv_pool.ensure_slot_pages(slot_idx, pos + 1u, stream, err_out);
    if (st != ORBIQ_OK) return st;
    st = ctx.kv_pool.set_slot_seq_len(slot_idx, pos + 1u, stream);
    if (st != ORBIQ_OK) return st;

    const cuda::DevicePtr bt_slot   = ctx.kv_pool.device_block_table_slot(slot_idx);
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

            const cuda::DevicePtr out_c_dev = ws.d_mtp_codes + static_cast<size_t>(r_idx + 1u) * sizeof(int32_t);
            const orbiq_status_t kst = run_mtp_layer_decode_core(
                ctx, ml, idx, r_idx, is_res, 1u, cur_h, nxt_h,
                code_dev_ptr, is_sem, emb_ptr, emb_vocab,
                bt_slot, d_sl, 0ULL,
                (teacher_c_res == nullptr), rpar, d_sample_params, false, 0ULL,
                out_c_dev, kstream, err_out);
            if (kst != ORBIQ_OK) return kst;

            cur_h = nxt_h;
            nxt_h = (cur_h == ws.d_mtp_h_a) ? ws.d_mtp_h_b : ws.d_mtp_h_a;
        }
        return ORBIQ_OK;
    };

    const bool mtp_ev = (ctx.prof != nullptr && ctx.prof->no_sync_events && can_graph_mtp);
    if (mtp_ev && !ctx.prof->mtp_ev0.valid()) {
        (void)ctx.prof->mtp_ev0.create(ctx.driver, cuda::kCuEventDefault);
        (void)ctx.prof->mtp_ev1.create(ctx.driver, cuda::kCuEventDefault);
    }

    if (can_graph_mtp) {
        // Single cached MTP CUDA Graph (`variant_tag = 1u`) across ALL `(temp, top_p, top_k)` tuples:
        // dynamic sampling params are uploaded via event-fenced async H2D prior to graph launch.
        const cuda::DeviceSampleParams dsp = cuda::DeviceSampleParams::from_ras_params(rpar);
        st = graph_cache->update_sample_params_async(dsp, stream);
        if (st != ORBIQ_OK) return st;
        if (mtp_ev) (void)ctx.prof->mtp_ev0.record(stream);
        st = graph_cache->capture_or_replay(
            runtime::GraphCacheKey{1u, 1u}, stream, run_mtp_kernels, nullptr, err_out);
        if (mtp_ev && st == ORBIQ_OK) (void)ctx.prof->mtp_ev1.record(stream);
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
        if (mtp_ev) {
            float ms = 0.0f;
            if (cuda::CudaEvent::elapsed_ms(ctx.driver, ctx.prof->mtp_ev0, ctx.prof->mtp_ev1, &ms) == ORBIQ_OK) {
                ctx.prof->mtp_graph_ms += static_cast<double>(ms);
                ++ctx.prof->mtp_ev_frames;
            }
        }
        for (uint32_t r = 0u; r < n_res; ++r) {
            out_c_res[r] = std::clamp<int32_t>(h_codes[r], 0, static_cast<int32_t>(rv) - 1);
        }
    }
    return ORBIQ_OK;
}

orbiq_status_t run_mtp_decode_step_device_kernels(
    Drama3ExecContext&           ctx,
    uint32_t                     slot_idx,
    cuda::DevicePtr              h_normed_f32,
    cuda::DevicePtr              d_seq_len_slot,
    const cuda::RasSampleParams& rpar,
    cuda::DevicePtr              d_sample_params_or_null,
    cuda::StreamHandle           stream,
    std::string*                 err_out
) {
    const Drama3Config&  cfg   = ctx.cfg;
    const Drama3Weights& w     = ctx.weights;
    Drama3Workspace&     ws    = ctx.ws;
    const uint32_t       n_sh  = cfg.mtp.shared_enrichment_layers;
    const auto&          mtp_layers = w.mtp_layers();
    if (mtp_layers.empty()) return ORBIQ_OK;

    const cuda::DevicePtr bt_slot = ctx.kv_pool.device_block_table_slot(slot_idx);
    cuda::DevicePtr cur_h = h_normed_f32;
    cuda::DevicePtr nxt_h = ws.d_mtp_h_a;
    const bool p_ev = (ctx.prof != nullptr && ctx.prof->no_sync_events);
    if (p_ev) {
        const size_t need_evs = mtp_layers.size() * 8u + 1u;
        if (ctx.prof->mtp_evs.size() != need_evs) {
            ctx.prof->mtp_evs.resize(need_evs);
            for (size_t ei = 0u; ei < need_evs; ++ei) {
                const orbiq_status_t est = ctx.prof->mtp_evs[ei].create(ctx.driver, cuda::kCuEventDefault);
                if (est != ORBIQ_OK) return est;
            }
        }
    }

    for (uint32_t idx = 0u; idx < mtp_layers.size(); ++idx) {
        const Drama3MtpLayer& ml     = mtp_layers[idx];
        const bool            is_res = !ml.is_shared;
        const uint32_t        r_idx  = is_res ? (idx - n_sh) : 0u;
        const cuda::DevicePtr emb_ptr = ml.emb_on_host ? ml.d_emb_uva_f16 : ml.d_emb_f16;
        if (!emb_ptr) {
            set_err(err_out, "Drama3Mtp: missing device/UVA embedding for zero-sync decode");
            return ORBIQ_ERR_INVALID_ARG;
        }
        const cuda::DevicePtr code_dev_ptr = ml.emb_on_host
            ? ws.d_mtp_codes
            : (ws.d_mtp_codes + static_cast<size_t>(r_idx) * sizeof(int32_t));
        const int32_t         emb_vocab = static_cast<int32_t>(ml.emb_vocab_rows);
        const cuda::DevicePtr out_c_dev = ws.d_mtp_codes + static_cast<size_t>(r_idx + 1u) * sizeof(int32_t);

        const orbiq_status_t kst = run_mtp_layer_decode_core(
            ctx, ml, idx, r_idx, is_res, 1u, cur_h, nxt_h,
            code_dev_ptr, true, emb_ptr, emb_vocab,
            bt_slot, d_seq_len_slot, 0ULL,
            true, rpar, d_sample_params_or_null, false, 0ULL,
            out_c_dev, stream, err_out);
        if (kst != ORBIQ_OK) return kst;

        cur_h = nxt_h;
        nxt_h = (cur_h == ws.d_mtp_h_a) ? ws.d_mtp_h_b : ws.d_mtp_h_a;
    }
    if (p_ev) {
        const size_t n_m = mtp_layers.size();
        if (ctx.prof->mtp_evs[n_m * 8u].record(stream) != ORBIQ_OK ||
            ctx.driver.stream_synchronize(stream) != ORBIQ_OK) {
            return ORBIQ_ERR_CUDA;
        }
        const auto& evs = ctx.prof->mtp_evs;
        auto elap = [&](size_t a, size_t b) -> double {
            float ms = 0.0f;
            (void)cuda::CudaEvent::elapsed_ms(ctx.driver, evs[a], evs[b], &ms);
            return static_cast<double>(ms);
        };
        for (size_t i = 0u; i < n_m; ++i) {
            const size_t b = i * 8u;
            ctx.prof->mtp_eh_ms   += elap(b + 0u, b + 1u);
            ctx.prof->mtp_qkv_ms  += elap(b + 1u, b + 2u);
            ctx.prof->mtp_gqa_ms  += elap(b + 2u, b + 3u);
            ctx.prof->mtp_wo_ms   += elap(b + 3u, b + 4u);
            ctx.prof->mtp_ffn_ms  += elap(b + 4u, b + 5u);
            ctx.prof->mtp_head_ms += elap(b + 5u, b + 6u);
            ctx.prof->mtp_ras_ms  += elap(b + 6u, b + 7u);
        }
        ctx.prof->mtp_eager_span_ms += elap(0u, n_m * 8u);
        ++ctx.prof->mtp_sub_frames;
    }
    return ORBIQ_OK;
}

orbiq_status_t run_mtp_decode_step_batched(
    Drama3ExecContext&              ctx,
    uint32_t                        batch_bucket,
    const int32_t*                  slot_ids_host,
    const uint32_t*                 mtp_pos_host,
    cuda::DevicePtr                 d_last_h_final,
    const int32_t*                  c0_host,
    const bool*                     is_sem_host,
    const float*                    h_unseen_rows_batched,
    const cuda::DeviceSampleParams* per_slot_params_host,
    int32_t*                        c_res_out_batched,
    cuda::StreamHandle              stream,
    std::string*                    err_out,
    runtime::CudaGraphCache*        graph_cache
) {
    if (batch_bucket == 0u) return ORBIQ_OK;

    const Drama3Config&  cfg   = ctx.cfg;
    const Drama3Weights& w     = ctx.weights;
    Drama3Workspace&     ws    = ctx.ws;
    const uint32_t       H     = cfg.hidden_size;
    const uint32_t       n_sh  = cfg.mtp.shared_enrichment_layers;
    const uint32_t       n_res = cfg.mtp.residual_layers;
    const uint32_t       rv    = std::max<uint32_t>(1u, cfg.mtp.residual_vocab_size);

    if (!slot_ids_host || !mtp_pos_host || !d_last_h_final || !c0_host || !is_sem_host ||
        !per_slot_params_host || !c_res_out_batched ||
        batch_bucket > ws.max_batch ||
        batch_bucket > runtime::GraphStepScalars::kMaxBucketBatch ||
        batch_bucket > ws.mtp_emb_cap) {
        set_err(err_out, "run_mtp_decode_step_batched: invalid arguments or batch_bucket exceeds workspace");
        return ORBIQ_ERR_INVALID_ARG;
    }

    if (w.mtp_layers().empty()) {
        if (n_res > 0u) {
            std::memset(c_res_out_batched, 0, static_cast<size_t>(batch_bucket) * n_res * sizeof(int32_t));
        }
        return ORBIQ_OK;
    }

    const uint32_t B = batch_bucket;
    const uint32_t max_kv_slots = ctx.kv_pool.config().max_batch_size;
    int32_t* h_slots      = static_cast<int32_t*>(ws.h_slot_ids_pinned.host_ptr());
    int32_t* h_seq_lens   = static_cast<int32_t*>(ws.h_mtp_seq_lens_pinned.host_ptr());
    int32_t* h_samp_slots = static_cast<int32_t*>(ws.h_mtp_sample_slot_ids_pinned.host_ptr());
    int32_t* h_codes      = static_cast<int32_t*>(ws.h_mtp_codes_pinned.host_ptr());

    for (uint32_t b = 0u; b < B; ++b) {
        const int32_t sl = slot_ids_host[b];
        h_slots[b] = sl;
        float* dst_unseen = ws.h_unseen_rows.data() + static_cast<size_t>(b) * H;
        if (sl >= 0) {
            const uint32_t usl = static_cast<uint32_t>(sl);
            if (usl >= max_kv_slots || usl >= ws.max_batch) {
                set_err(err_out, "run_mtp_decode_step_batched: slot_id exceeds KvGdnPool or workspace max_batch_size");
                return ORBIQ_ERR_INVALID_ARG;
            }
            const orbiq_status_t pst = ctx.kv_pool.ensure_slot_pages(
                usl, mtp_pos_host[b] + 1u, stream, err_out);
            if (pst != ORBIQ_OK) return pst;

            h_seq_lens[b]   = static_cast<int32_t>(mtp_pos_host[b] + 1u);
            h_samp_slots[b] = is_sem_host[b] ? sl : -1;
            if (h_unseen_rows_batched != nullptr) {
                std::memcpy(dst_unseen, h_unseen_rows_batched + static_cast<size_t>(b) * H,
                            static_cast<size_t>(H) * sizeof(float));
            } else {
                std::memset(dst_unseen, 0, static_cast<size_t>(H) * sizeof(float));
            }
            h_codes[b]     = is_sem_host[b] ? static_cast<int32_t>(b) : -1;
            h_codes[B + b] = is_sem_host[b] ? c0_host[b] : -1;
        } else {
            h_seq_lens[b]   = 0;
            h_samp_slots[b] = -1;
            std::memset(dst_unseen, 0, static_cast<size_t>(H) * sizeof(float));
            h_codes[b]     = -1;
            h_codes[B + b] = -1;
        }
    }

    orbiq_status_t st = ctx.driver.memcpy_htod_async(
        ws.d_mtp_unseen, ws.h_unseen_rows.data(), static_cast<size_t>(B) * H * sizeof(float), stream);
    if (st != ORBIQ_OK) return st;

    st = ctx.driver.memcpy_htod_async(
        ws.d_mtp_codes, h_codes, static_cast<size_t>(2u * B) * sizeof(int32_t), stream);
    if (st != ORBIQ_OK) return st;

    const auto& mtp_layers = w.mtp_layers();
    constexpr size_t kMaxMtpLayers = 64u;
    if (mtp_layers.size() > kMaxMtpLayers) {
        set_err(err_out, "run_mtp_decode_step_batched: MTP layer count exceeds stack limit");
        return ORBIQ_ERR_INTERNAL;
    }
    uint32_t layer_host_slot[kMaxMtpLayers]{};
    uint32_t host_slots_used = 0u;
    for (uint32_t idx = 0u; idx < mtp_layers.size(); ++idx) {
        layer_host_slot[idx] = UINT32_MAX;
        const auto& ml = mtp_layers[idx];
        if (!ml.emb_on_host) continue;
        if (host_slots_used >= ws.mtp_host_emb_slots) {
            set_err(err_out, "run_mtp_decode_step_batched: host embedding layers exceed workspace capacity");
            return ORBIQ_ERR_INTERNAL;
        }
        const uint32_t hslot = host_slots_used++;
        layer_host_slot[idx] = hslot;
        for (uint32_t b = 0u; b < B; ++b) {
            uint16_t* dst = ws.h_mtp_emb_rows.data() + (static_cast<size_t>(hslot) * B + b) * H;
            if (slot_ids_host[b] >= 0 && is_sem_host[b]) {
                (void)w.read_mtp_host_emb_row(ml, c0_host[b], H, dst);
            } else {
                std::memset(dst, 0, static_cast<size_t>(H) * sizeof(uint16_t));
            }
        }
    }
    if (host_slots_used > 0u) {
        st = ctx.driver.memcpy_htod_async(
            ws.d_mtp_emb_rows, ws.h_mtp_emb_rows.data(),
            static_cast<size_t>(host_slots_used) * B * H * sizeof(uint16_t), stream);
        if (st != ORBIQ_OK) return st;
    }

    const bool can_graph_mtp =
        (graph_cache != nullptr && graph_cache->is_initialized() && d_last_h_final == ws.d_last_h_final);

    cuda::DevicePtr d_slot_ids        = ws.d_slot_ids;
    cuda::DevicePtr d_seq_lens        = ws.d_mtp_seq_lens;
    cuda::DevicePtr d_sample_slot_ids = ws.d_mtp_sample_slot_ids;
    cuda::DevicePtr d_sample_params   = ws.d_mtp_params;

    if (can_graph_mtp) {
        runtime::GraphStepScalars sc{};
        sc.active_batch = B;
        for (uint32_t b = 0u; b < B; ++b) {
            sc.slot_ids[b]  = h_slots[b];
            sc.seq_lens[b]  = h_seq_lens[b];
            sc.positions[b] = (h_slots[b] >= 0) ? static_cast<int32_t>(mtp_pos_host[b]) : 0;
            sc.token_ids[b] = h_samp_slots[b];
        }
        if ((st = graph_cache->update_step_scalars_async(sc, stream)) != ORBIQ_OK ||
            (st = graph_cache->update_sample_params_batch_async(per_slot_params_host, B, stream)) != ORBIQ_OK) {
            return st;
        }
        d_slot_ids        = graph_cache->device_slot_ids();
        d_seq_lens        = graph_cache->device_seq_lens();
        d_sample_slot_ids = graph_cache->device_token_ids();
        d_sample_params   = graph_cache->device_sample_params();
    } else {
        auto* h_params = static_cast<cuda::DeviceSampleParams*>(ws.h_mtp_params_pinned.host_ptr());
        std::memcpy(h_params, per_slot_params_host, static_cast<size_t>(B) * sizeof(cuda::DeviceSampleParams));
        if ((st = ctx.driver.memcpy_htod_async(ws.d_slot_ids, h_slots, B * sizeof(int32_t), stream)) != ORBIQ_OK ||
            (st = ctx.driver.memcpy_htod_async(ws.d_mtp_seq_lens, h_seq_lens, B * sizeof(int32_t), stream)) != ORBIQ_OK ||
            (st = ctx.driver.memcpy_htod_async(ws.d_mtp_sample_slot_ids, h_samp_slots, B * sizeof(int32_t), stream)) != ORBIQ_OK ||
            (st = ctx.driver.memcpy_htod_async(ws.d_mtp_params, h_params, B * sizeof(cuda::DeviceSampleParams), stream)) != ORBIQ_OK) {
            return st;
        }
    }

    const cuda::RasSampleParams rpar_placeholder{};
    const cuda::DevicePtr bt_all = ctx.kv_pool.device_block_table_all();

    auto run_mtp_kernels = [&](cuda::StreamHandle kstream) -> orbiq_status_t {
        cuda::DevicePtr cur_h = d_last_h_final;
        cuda::DevicePtr nxt_h = ws.d_mtp_h_a;
        for (uint32_t idx = 0u; idx < mtp_layers.size(); ++idx) {
            const Drama3MtpLayer& ml     = mtp_layers[idx];
            const bool            is_res = !ml.is_shared;
            const uint32_t        r_idx  = is_res ? (idx - n_sh) : 0u;

            cuda::DevicePtr emb_ptr      = 0ULL;
            cuda::DevicePtr code_dev_ptr = 0ULL;
            int32_t         emb_vocab    = 0;
            if (ml.emb_on_host) {
                emb_ptr      = ws.d_mtp_emb_rows + static_cast<size_t>(layer_host_slot[idx]) * B * H * sizeof(uint16_t);
                code_dev_ptr = ws.d_mtp_codes;
                emb_vocab    = static_cast<int32_t>(B);
            } else {
                emb_ptr      = ml.d_emb_f16;
                code_dev_ptr = ws.d_mtp_codes + static_cast<size_t>(1u + r_idx) * B * sizeof(int32_t);
                emb_vocab    = static_cast<int32_t>(ml.emb_vocab_rows);
            }

            const cuda::DevicePtr out_c_dev = ws.d_mtp_codes + static_cast<size_t>(2u + r_idx) * B * sizeof(int32_t);
            const orbiq_status_t kst = run_mtp_layer_decode_core(
                ctx, ml, idx, r_idx, is_res, B, cur_h, nxt_h,
                code_dev_ptr, true, emb_ptr, emb_vocab,
                bt_all, d_seq_lens, d_slot_ids,
                true, rpar_placeholder, d_sample_params, true, d_sample_slot_ids,
                out_c_dev, kstream, err_out);
            if (kst != ORBIQ_OK) return kst;

            cur_h = nxt_h;
            nxt_h = (cur_h == ws.d_mtp_h_a) ? ws.d_mtp_h_b : ws.d_mtp_h_a;
        }
        return ORBIQ_OK;
    };

    if (can_graph_mtp) {
        st = graph_cache->capture_or_replay(
            runtime::GraphCacheKey{B, 2u}, stream, run_mtp_kernels, nullptr, err_out);
    } else {
        st = run_mtp_kernels(stream);
    }
    if (st != ORBIQ_OK) return st;

    if (n_res > 0u) {
        st = ctx.driver.memcpy_dtoh_async(
            h_codes, ws.d_mtp_codes + static_cast<size_t>(2u * B) * sizeof(int32_t),
            static_cast<size_t>(n_res) * B * sizeof(int32_t), stream);
        if (st != ORBIQ_OK) return st;
        st = ctx.driver.stream_synchronize(stream);
        if (st != ORBIQ_OK) return st;

        for (uint32_t b = 0u; b < B; ++b) {
            int32_t* dst_b = c_res_out_batched + static_cast<size_t>(b) * n_res;
            if (slot_ids_host[b] < 0 || !is_sem_host[b]) {
                std::memset(dst_b, 0, static_cast<size_t>(n_res) * sizeof(int32_t));
            } else {
                for (uint32_t r = 0u; r < n_res; ++r) {
                    const int32_t code = h_codes[static_cast<size_t>(r) * B + b];
                    dst_b[r] = std::clamp<int32_t>(code, 0, static_cast<int32_t>(rv) - 1);
                }
            }
        }
    }
    return ORBIQ_OK;
}

} // namespace orbiq::models::drama3
