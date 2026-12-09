#include "models/drama3/drama3_prefill.h"

#include "models/drama3/drama3_mtp.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace orbiq::models::drama3 {

namespace {

inline size_t align_up_256(size_t v) noexcept {
    return (v + 255u) & ~size_t{255u};
}

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

cuda::DeltaNetConfig make_gdn_cfg(const Drama3Config& cfg, const Drama3BackboneLayer& ly) noexcept {
    cuda::DeltaNetConfig dc{};
    dc.n_k           = cfg.linear_num_k_heads;
    dc.n_v           = cfg.linear_num_v_heads;
    dc.head_dim      = cfg.linear_key_head_dim;
    dc.eps           = cfg.rms_norm_eps;
    dc.conv_w_is_f32 = ly.gdn_conv_w.is_f32;
    dc.aux_is_f32    = ly.gdn_a_log.is_f32;
    dc.norm_w_is_f32 = ly.gdn_norm.is_f32;
    dc.apply_silu    = true;
    return dc;
}

cuda::AttentionConfig make_backbone_attn_cfg(const Drama3Config& cfg, const Drama3BackboneLayer& ly) noexcept {
    cuda::AttentionConfig ac{};
    ac.head_dim             = cfg.head_dim;
    ac.n_q                  = cfg.num_attention_heads;
    ac.n_kv                 = cfg.num_key_value_heads;
    ac.page_size            = 16u;
    ac.partial_rope         = cfg.partial_rotary_factor;
    ac.rope_theta           = cfg.rope_theta;
    ac.eps                  = cfg.rms_norm_eps;
    ac.gate_mode            = (cfg.attn_output_gate && ly.attn_q.M == 2u * cfg.num_attention_heads * cfg.head_dim)
                                ? cuda::AttnGateMode::InterleavedPerHead
                                : cuda::AttnGateMode::None;
    ac.rotary_interleaved   = cfg.rotary_interleaved;
    ac.zero_centered_qknorm = cfg.zero_centered_rmsnorm;
    ac.qknorm_w_is_f32      = ly.attn_q_norm.valid() ? ly.attn_q_norm.is_f32 : true;
    ac.q_row_stride         = 0u;
    ac.kv_row_stride        = 0u;
    return ac;
}

// Runs Shared Expert + Routed MoE for `B` tokens (`B == 1` decode or `B > 1` batched prefill).
// On `Tier H` (`!all_experts_resident`), overlaps miss DMA + GPU tile repack on `copy_stream`
// directly behind `shared_expert` + input RHT on `compute_stream`.
// On `Tier S/M` (`all_experts_resident == true`), executes with 0 host syncs (CUDA-Graph safe!).
orbiq_status_t run_moe_block(
    Drama3ExecContext& ctx,
    uint32_t           L,
    uint32_t           B,
    cuda::DevicePtr    d_slot_ids_or_null,
    bool               is_decode_step,
    cuda::StreamHandle stream,
    std::string*       err_out,
    bool               post_norm_done = false,
    bool               moe_x_ready    = false
) {
    const Drama3Config&        cfg = ctx.cfg;
    const Drama3BackboneLayer& ly  = ctx.weights.layers()[L];
    Drama3Workspace&           ws  = ctx.ws;

    const uint32_t H     = cfg.hidden_size;
    const uint32_t E     = cfg.num_experts;
    const uint32_t K     = cfg.top_k;
    const uint32_t inter = cfg.moe_intermediate_size;
    const float    eps   = cfg.rms_norm_eps;
    const bool     zc    = cfg.zero_centered_rmsnorm;

    const bool prof_on = (ctx.prof != nullptr && ctx.prof->enabled && !ctx.prof->no_sync_events && B == 1u);
    const bool prof_ev = (ctx.prof != nullptr && ctx.prof->no_sync_events && is_decode_step &&
                          B == 1u && ctx.prof->layer_evs.size() > static_cast<size_t>(L) * 10u + 9u);
    auto prof_ts = [&]() -> std::chrono::steady_clock::time_point {
        if (prof_on) (void)ctx.driver.stream_synchronize(stream);
        return std::chrono::steady_clock::now();
    };
    auto rec_ev = [&](uint32_t off) {
        if (prof_ev) (void)ctx.prof->layer_evs[static_cast<size_t>(L) * 10u + off].record(stream);
    };

    // 1. Post-attention RMSNorm + Router GEMV/GEMM + Top-K softmax
    const auto tp0 = prof_ts();
    orbiq_status_t st = ORBIQ_OK;
    if (!post_norm_done) {
        st = ctx.ops.zero_centered_rmsnorm(
            ws.d_h, ly.post_norm.ptr, ws.d_h_norm, B, H, eps, stream, zc, ly.post_norm.is_f32);
        if (st != ORBIQ_OK) return st;
    }

    const cuda::DevicePtr router_log_dst =
        (ly.has_routed_moe && !ctx.all_experts_resident && ctx.uva_zero_sync_mode)
            ? ((is_decode_step ? ws.d_step_topk_log : ws.d_prefill_topk_log)
               + static_cast<size_t>(L) * B * K * sizeof(int32_t))
            : 0ULL;

    if (ly.has_routed_moe) {
        if ((st = dispatch_linear(ctx.codec, ly.moe_router, ws.d_h_norm, ws.d_router_logits, B, stream, err_out)) != ORBIQ_OK ||
            (st = ctx.ops.router_softmax_topk(ws.d_router_logits, ws.d_topk_ids, ws.d_topk_w,
                                              B, E, K, cfg.norm_topk_prob, stream,
                                              d_slot_ids_or_null, router_log_dst)) != ORBIQ_OK) {
            return st;
        }
    }

    // 2. On Tier H:
    //    - In `uva_zero_sync_mode`: all 10,240 entries of `d_layer_table` are pre-bound
    //      (hot experts -> VRAM slab, cold experts -> pre-tiled UVA). Zero per-layer host sync!
    //      `router_softmax_topk` writes directly into `d_step_topk_log` / `d_prefill_topk_log`,
    //      making the entire 40-layer backbone 100% CUDA-Graph capturable even on 6 GB GPUs!
    //    - In Staging DMA fallback mode: read `B * K` top-k IDs and overlap async H2D + repack
    //      on `copy_stream` behind `shared_expert` + input RHT on `compute_stream`.
    runtime::LayerMissPlan miss_plan{};
    if (ly.has_routed_moe && !ctx.all_experts_resident) {
        if (ctx.uva_zero_sync_mode) {
            // Already recorded atomically by `router_softmax_topk` into `router_log_dst`.
        } else {
            int32_t* h_ids = static_cast<int32_t*>(ws.h_topk_ids_pinned.host_ptr());
            const size_t ids_bytes = static_cast<size_t>(B) * K * sizeof(int32_t);
            if ((st = ctx.driver.memcpy_dtoh_async(h_ids, ws.d_topk_ids, ids_bytes, stream)) != ORBIQ_OK ||
                (st = ws.topk_ready_ev.record(stream)) != ORBIQ_OK ||
                (st = ws.topk_ready_ev.synchronize()) != ORBIQ_OK) {
                return st;
            }
            ws.scratch_req_experts.clear();
            ws.scratch_req_experts.reserve(static_cast<size_t>(B) * K);
            for (size_t i = 0u; i < static_cast<size_t>(B) * K; ++i) {
                const int32_t eid = h_ids[i];
                if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
                    ws.scratch_req_experts.push_back(static_cast<uint32_t>(eid));
                    if (prof_on && !ctx.prof->expert_freq.empty()) {
                        ++ctx.prof->expert_freq[static_cast<size_t>(L) * E + static_cast<uint32_t>(eid)];
                    }
                }
            }
            ctx.expert_cache.begin_layer_epoch();
            st = ctx.async_dma.prepare_layer_misses_async(
                L, ws.scratch_req_experts, ctx.expert_store, ctx.expert_cache, stream, miss_plan, err_out);
            if (st != ORBIQ_OK) return st;
        }
    }
    const auto tp1 = prof_ts();
    if (prof_on) ctx.prof->router_sync_dma_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    rec_ev(4u);

    const bool shared_all_u6 =
        ly.moe_shared_w1.is_u6_b256() && ly.moe_shared_w3.is_u6_b256() && ly.moe_shared_w2.is_u6_b256() &&
        ly.moe_shared_w1.M == ly.moe_shared_w3.M && ly.moe_shared_w1.K == H &&
        ly.moe_shared_w2.K == ly.moe_shared_w1.M &&
        ly.moe_shared_w1.rht_seed == ly.moe_shared_w3.rht_seed &&
        ly.moe_shared_w1.rht_mode == ly.moe_shared_w3.rht_mode &&
        ly.moe_shared_w2.K >= 256u && (ly.moe_shared_w2.K % 256u) == 0u;
    const bool overlap_shared =
        (B == 1u && is_decode_step && ly.has_routed_moe && !prof_on && !prof_ev &&
         ws.allow_overlap_shared && shared_all_u6 &&
         ws.shared_stream.valid() && ws.moe_fork_ev.valid() && ws.shared_done_ev.valid());

    // 3. Shared Expert: either forked onto `ws.shared_stream` inside the Single CUDA Graph
    //    so it overlaps 100% with `routed_moe` PCIe UVA stalls, or fused inline via `dispatch_gated_swiglu`.
    if (overlap_shared) {
        const cuda::StreamHandle sh_st = ws.shared_stream.handle();
        if ((st = ws.moe_fork_ev.record(stream)) != ORBIQ_OK ||
            (st = ws.shared_stream.wait_event(ws.moe_fork_ev.handle())) != ORBIQ_OK ||
            (st = ctx.codec.rht256_quant_i8(
                ws.d_h_norm, ws.d_sh_x_i8, ws.d_sh_x_sc, ws.d_sh_x_sum,
                1u, H, ly.moe_shared_w1.rht_seed, ly.moe_shared_w1.rht_mode, sh_st)) != ORBIQ_OK ||
            (st = ctx.codec.dense_gemv_prerot_u6_gu_swiglu(
                ly.moe_shared_w1.w_tiles, ly.moe_shared_w1.scales,
                ly.moe_shared_w3.w_tiles, ly.moe_shared_w3.scales,
                ws.d_sh_x_i8, ws.d_sh_x_sc, ws.d_sh_x_sum, ws.d_shared_act,
                ly.moe_shared_w1.M, H, sh_st,
                ly.moe_shared_w1.is_tiled32 && ly.moe_shared_w3.is_tiled32)) != ORBIQ_OK ||
            (st = ctx.codec.rht256_quant_i8(
                ws.d_shared_act, ws.d_sh_act_i8, ws.d_sh_act_sc, ws.d_sh_act_sum,
                1u, ly.moe_shared_w2.K, ly.moe_shared_w2.rht_seed, ly.moe_shared_w2.rht_mode, sh_st)) != ORBIQ_OK ||
            (st = ctx.codec.dense_gemv_prerot_u6(
                ly.moe_shared_w2.w_tiles, ly.moe_shared_w2.scales,
                ws.d_sh_act_i8, ws.d_sh_act_sc, ws.d_sh_act_sum, ws.d_shared_tmp_h,
                ly.moe_shared_w2.M, ly.moe_shared_w2.K, sh_st,
                ly.moe_shared_w2.is_tiled32)) != ORBIQ_OK ||
            (ly.moe_shared_gate.valid() &&
             (st = ctx.ops.shared_gate_scalar(
                 ly.moe_shared_gate.ptr, ws.d_h_norm, ws.d_shared_g, H, sh_st,
                 ly.moe_shared_gate.is_f32)) != ORBIQ_OK) ||
            (st = ws.shared_done_ev.record(sh_st)) != ORBIQ_OK) {
            if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
            return st;
        }
    } else {
        if ((st = dispatch_gated_swiglu(
                ctx.ops, ctx.codec, ws, ly.moe_shared_w1, ly.moe_shared_w3,
                ws.d_h_norm, ws.d_shared_g, ws.d_shared_u, ws.d_shared_act,
                B, H, stream, err_out)) != ORBIQ_OK ||
            (st = dispatch_linear(ctx.codec, ly.moe_shared_w2, ws.d_shared_act, ws.d_tmp_h, B, stream, err_out)) != ORBIQ_OK) {
            return st;
        }

        if (ly.moe_shared_gate.valid()) {
            st = ctx.ops.shared_gate_add(ws.d_h, ws.d_tmp_h, ly.moe_shared_gate.ptr, ws.d_h_norm,
                                         B, H, stream, ly.moe_shared_gate.is_f32);
        } else {
            st = ctx.ops.axpy(ws.d_h, ws.d_tmp_h, 1.0f, B * H, stream);
        }
        if (st != ORBIQ_OK) return st;
    }
    rec_ev(5u);

    if (!ly.has_routed_moe) {
        rec_ev(6u);
        rec_ev(7u);
        rec_ev(8u);
        rec_ev(9u);
        return ORBIQ_OK;
    }

    // 4. Prepare routed MoE input activations (still overlapped with Tier H miss DMA & `shared_stream`!)
    const bool routed_is_q4 = (ly.routed_codec == OMOE_CODEC_Q4_KWT_L16);
    cuda::DevicePtr x_data = 0ULL, x_sc = 0ULL, x_sum = 0ULL;
    if (routed_is_q4) {
        st = ctx.codec.rht_forward(ws.d_h_norm, ws.d_moe_x_f32, B, H,
                                   ly.routed_in_seed, ly.routed_rht_mode, stream);
        if (st != ORBIQ_OK) return st;
        x_data = ws.d_moe_x_f32;
    } else {
        if (!moe_x_ready) {
            st = ctx.codec.rht256_quant_i8(ws.d_h_norm, ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum,
                                           B, H, ly.routed_in_seed, ly.routed_rht_mode, stream);
            if (st != ORBIQ_OK) return st;
        }
        x_data = ws.d_moe_x_i8;
        x_sc   = ws.d_moe_x_sc;
        x_sum  = ws.d_moe_x_sum;
    }
    rec_ev(6u);

    const auto tp2 = prof_ts();
    if (prof_on) ctx.prof->shared_exp_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();

    // 5. GPU-side event fence on Tier H miss DMA (zero host stall)
    if (miss_plan.dma_launched) {
        st = ctx.async_dma.wait_misses_on_compute_stream(stream);
        if (st != ORBIQ_OK) return st;
    }

    // 6. Zero-sync Device-Indexed MoE Gate+Up+SwiGLU -> Down-Prep -> Down+Reduce -> Residual Add
    const cuda::DevicePtr layer_tbl = ctx.expert_cache.device_layer_table(L);

    if ((st = ctx.codec.moe_gate_up_swiglu_dev(
            ly.routed_codec, layer_tbl, ws.d_topk_ids, x_data, x_sc, x_sum, ws.d_moe_h_f32,
            B, K, inter, H, ly.routed_lut, stream, E)) != ORBIQ_OK) {
        if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
        return st;
    }
    rec_ev(7u);
    if ((st = ctx.codec.rht_moe_down_prep_dev(
            ly.routed_codec, layer_tbl, ws.d_topk_ids, ws.d_moe_h_f32,
            ws.d_moe_h_data, routed_is_q4 ? 0ULL : ws.d_moe_h_sc, routed_is_q4 ? 0ULL : ws.d_moe_h_sum,
            B, K, inter, ly.routed_down_seed, ly.routed_rht_mode, stream, E)) != ORBIQ_OK) {
        if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
        return st;
    }
    rec_ev(8u);
    const bool fuse_b1_reduce =
        (overlap_shared && ly.routed_codec == OMOE_CODEC_Q2_IHT_F12 && K > 1u && K <= 8u && (H & 3u) == 0u);
    if (fuse_b1_reduce) {
        cuda::DevicePtr d_slot_y = 0ULL;
        if ((st = ctx.codec.moe_down_slots_b1_dev(
                ly.routed_codec, layer_tbl, ws.d_topk_ids, ws.d_topk_w,
                ws.d_moe_h_data, ws.d_moe_h_sc, ws.d_moe_h_sum, &d_slot_y,
                K, H, inter, ly.routed_lut, stream, E)) != ORBIQ_OK) {
            if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
            return st;
        }
        if ((st = ctx.driver.stream_wait_event(stream, ws.shared_done_ev.handle())) != ORBIQ_OK ||
            (st = ctx.ops.moe_reduce_shared_residual(
                ws.d_h, d_slot_y, ws.d_shared_tmp_h,
                ly.moe_shared_gate.valid() ? ws.d_shared_g : 0ULL,
                K, H, stream)) != ORBIQ_OK) {
            return st;
        }
    } else {
        if ((st = ctx.codec.moe_down_reduce_dev(
                ly.routed_codec, layer_tbl, ws.d_topk_ids, ws.d_topk_w,
                ws.d_moe_h_data, routed_is_q4 ? 0ULL : ws.d_moe_h_sc, routed_is_q4 ? 0ULL : ws.d_moe_h_sum,
                ws.d_tmp_h, B, K, H, inter, ly.routed_lut, stream, E)) != ORBIQ_OK ||
            (st = ctx.ops.axpy(ws.d_h, ws.d_tmp_h, 1.0f, B * H, stream)) != ORBIQ_OK) {
            if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
            return st;
        }
        if (overlap_shared) {
            if ((st = ctx.driver.stream_wait_event(stream, ws.shared_done_ev.handle())) != ORBIQ_OK) {
                return st;
            }
            if (ly.moe_shared_gate.valid()) {
                st = ctx.ops.shared_gate_add(ws.d_h, ws.d_shared_tmp_h, ly.moe_shared_gate.ptr, ws.d_h_norm,
                                             B, H, stream, ly.moe_shared_gate.is_f32);
            } else {
                st = ctx.ops.axpy(ws.d_h, ws.d_shared_tmp_h, 1.0f, B * H, stream);
            }
            if (st != ORBIQ_OK) return st;
        }
    }
    rec_ev(9u);
    const auto tp3 = prof_ts();
    if (prof_on) ctx.prof->routed_moe_ms += std::chrono::duration<double, std::milli>(tp3 - tp2).count();

    return ORBIQ_OK;
}

} // namespace

// =============================================================================
// Drama3Workspace
// =============================================================================

void Drama3Workspace::reset() noexcept {
    shared_done_ev.destroy();
    moe_fork_ev.destroy();
    shared_stream.destroy();
    topk_ready_ev.destroy();
    allow_overlap_shared = true;
    h_topk_ids_pinned.free();
    h_step_topk_pinned.free();
    h_prefill_topk_pinned.free();
    h_sem_token_pinned.free();
    h_mtp_codes_pinned.free();
    h_slot_ids_pinned.free();
    h_decode_seq_lens_pinned.free();
    h_mtp_seq_lens_pinned.free();
    h_mtp_sample_slot_ids_pinned.free();
    h_sem_params_pinned.free();
    h_mtp_params_pinned.free();
    slab.free();
    h_in_rows.clear();
    h_unseen_rows.clear();
    h_mtp_emb_rows.clear();
    h_mtp_codes_stage.clear();
    scratch_req_experts.clear();
    max_chunk          = 0u;
    max_batch          = 0u;
    H                  = 0u;
    K_topk             = 0u;
    res_vocab_cap      = 0u;
    mtp_emb_cap        = 0u;
    mtp_host_emb_slots = 0u;
    mtp_code_stride    = 0u;

    d_h = d_h_norm = d_h_final = d_last_h_final = d_tmp_h = 0ULL;
    d_qkv = d_z = d_k = d_v = d_a = d_b = d_attn_out = 0ULL;
    d_router_logits = d_topk_ids = d_topk_w = 0ULL;
    d_shared_g = d_shared_u = d_shared_act = d_shared_tmp_h = 0ULL;
    d_sh_x_i8 = d_sh_x_sc = d_sh_x_sum = d_sh_act_i8 = d_sh_act_sc = d_sh_act_sum = 0ULL;
    d_moe_x_f32 = d_moe_x_i8 = d_moe_x_sc = d_moe_x_sum = 0ULL;
    d_moe_h_f32 = d_moe_h_data = d_moe_h_sc = d_moe_h_sum = 0ULL;
    d_mtp_eh_cat = d_mtp_h_a = d_mtp_h_b = d_mtp_unseen = d_mtp_emb_rows = 0ULL;
    d_mtp_g = d_mtp_u = d_mtp_act = 0ULL;
    d_sem_logits = d_mtp_logits = d_mtp_codes = d_sem_token = 0ULL;
    d_ras_ring = d_ras_hist_len = d_sem_rng = d_mtp_rng = 0ULL;
    d_slot_id_buf = d_slot_ids = d_decode_seq_lens = d_mtp_seq_lens = 0ULL;
    d_mtp_sample_slot_ids = d_sem_params = d_mtp_params = 0ULL;
    d_step_topk_log = d_prefill_topk_log = d_sg_pkt = 0ULL;
}

orbiq_status_t Drama3Workspace::init(
    const cuda::CudaDriver& driver,
    const Drama3Config&     cfg,
    uint32_t                chunk_cap,
    std::string*            err_out,
    uint32_t                max_batch_size
) {
    reset();
    if (!driver.is_open() || chunk_cap == 0u || max_batch_size == 0u) {
        set_err(err_out, "Drama3Workspace::init invalid arguments");
        return ORBIQ_ERR_INVALID_ARG;
    }
    max_chunk = chunk_cap;
    max_batch = max_batch_size;
    H         = cfg.hidden_size;
    K_topk    = std::max<uint32_t>(cfg.top_k, 1u);

    const uint32_t conv_dim   = cfg.deltanet_conv_dim();
    const uint32_t gdn_v_dim  = cfg.deltanet_v_dim();
    const uint32_t n_v        = std::max<uint32_t>(cfg.linear_num_v_heads, 1u);
    const uint32_t attn_q_dim = cfg.num_attention_heads * cfg.head_dim;
    const uint32_t attn_kv    = cfg.num_key_value_heads * cfg.head_dim;
    const uint32_t mtp_q_dim  = cfg.mtp.n_head * cfg.mtp.head_dim;
    const uint32_t mtp_kv     = cfg.mtp.n_kv_head * cfg.mtp.head_dim;
    const uint32_t mtp_qkv    = mtp_q_dim * (cfg.mtp.attn_output_gate ? 2u : 1u) + 2u * mtp_kv;

    const uint32_t max_qkv_dim = std::max({conv_dim, attn_q_dim * 2u, mtp_qkv, 256u});
    const uint32_t max_y_dim   = std::max({gdn_v_dim, attn_q_dim, mtp_q_dim, 256u});
    const uint32_t max_kv_dim  = std::max({attn_kv, mtp_kv, 256u});
    const uint32_t sh_inter    = std::max<uint32_t>(cfg.shared_expert_intermediate, 256u);
    const uint32_t moe_inter   = std::max<uint32_t>(cfg.moe_intermediate_size, 256u);
    const uint32_t mtp_inter   = std::max<uint32_t>(cfg.mtp.intermediate_size, 256u);
    const uint32_t E           = std::max<uint32_t>(cfg.num_experts, 1u);
    const uint32_t sem_rows    = cfg.semantic_head_rows();
    const uint32_t res_vocab   = std::max<uint32_t>(cfg.mtp.residual_vocab_size, 1024u);
    res_vocab_cap              = res_vocab;
    const uint32_t n_b256_h    = std::max<uint32_t>(1u, H / 256u);
    const uint32_t n_b256_sh   = std::max<uint32_t>(1u, sh_inter / 256u);
    const uint32_t n_b256_m    = std::max<uint32_t>(1u, moe_inter / 256u);
    const size_t   B_act       = static_cast<size_t>(std::max(chunk_cap, max_batch_size));
    const size_t   B_pf        = static_cast<size_t>(chunk_cap);
    const size_t   MB          = static_cast<size_t>(max_batch_size);
    const size_t   BK          = B_act * K_topk;
    const uint32_t n_sh_cfg    = std::max<uint32_t>(cfg.mtp.shared_enrichment_layers, 4u);
    const uint32_t n_res_cfg   = std::max<uint32_t>(cfg.mtp.residual_layers, 12u);
    const uint32_t emb_cap     = std::max<uint32_t>({chunk_cap, max_batch_size, 16u});
    const uint32_t host_slots  = std::max<uint32_t>(n_sh_cfg + 1u, 5u);
    const uint32_t code_stride = emb_cap;
    const size_t   codes_elems = std::max<size_t>(16u * MB, static_cast<size_t>(2u + n_res_cfg) * code_stride);

    mtp_emb_cap        = emb_cap;
    mtp_host_emb_slots = host_slots;
    mtp_code_stride    = code_stride;

    size_t total = 0u;
    auto add_sz = [&](size_t bytes) -> size_t {
        const size_t off = total;
        total += align_up_256(bytes);
        return off;
    };

    const size_t off_h          = add_sz(B_act * H * 4u);
    const size_t off_h_norm     = add_sz(B_act * H * 4u);
    const size_t off_h_final    = add_sz(B_act * H * 4u);
    const size_t off_last_hf    = add_sz(MB * H * 4u);
    const size_t off_tmp_h      = add_sz(B_act * H * 4u);

    const size_t off_qkv        = add_sz(B_act * max_qkv_dim * 4u);
    const size_t off_z          = add_sz(B_act * max_y_dim * 4u);
    const size_t off_k          = add_sz(B_act * max_kv_dim * 4u);
    const size_t off_v          = add_sz(B_act * max_kv_dim * 4u);
    const size_t off_a          = add_sz(B_act * n_v * 4u);
    const size_t off_b          = add_sz(B_act * n_v * 4u);
    const size_t off_attn_out   = add_sz(B_act * max_y_dim * 4u);

    const size_t off_rlog       = add_sz(B_act * E * 4u);
    const size_t off_tids       = add_sz(BK * 4u);
    const size_t off_tw         = add_sz(BK * 4u);

    const size_t off_sh_g       = add_sz(B_act * sh_inter * 4u);
    const size_t off_sh_u       = add_sz(B_act * sh_inter * 4u);
    const size_t off_sh_a       = add_sz(B_act * sh_inter * 4u);
    const size_t off_sh_tmp_h   = add_sz(H * 4u);
    const size_t off_sh_xi8     = add_sz(H);
    const size_t off_sh_xsc     = add_sz(n_b256_h * 4u);
    const size_t off_sh_xsum    = add_sz(n_b256_h * 4u);
    const size_t off_sh_ai8     = add_sz(sh_inter);
    const size_t off_sh_asc     = add_sz(n_b256_sh * 4u);
    const size_t off_sh_asum    = add_sz(n_b256_sh * 4u);

    const size_t off_mx_f32     = add_sz(B_act * H * 4u);
    const size_t off_mx_i8      = add_sz(B_act * H);
    const size_t off_mx_sc      = add_sz(B_act * n_b256_h * 4u);
    const size_t off_mx_sum     = add_sz(B_act * n_b256_h * 4u);
    const size_t off_mh_f32     = add_sz(BK * moe_inter * 4u);
    const size_t off_mh_data    = add_sz(BK * moe_inter * 4u);
    const size_t off_mh_sc      = add_sz(BK * n_b256_m * 4u);
    const size_t off_mh_sum     = add_sz(BK * n_b256_m * 4u);

    const size_t off_mtp_eh     = add_sz(B_act * 2u * H * 4u);
    const size_t off_mtp_ha     = add_sz(B_act * H * 4u);
    const size_t off_mtp_hb     = add_sz(B_act * H * 4u);
    const size_t off_mtp_un     = add_sz(B_act * H * 4u);
    const size_t off_mtp_emb    = add_sz(static_cast<size_t>(host_slots) * emb_cap * H * 2u);
    const size_t off_mtp_g      = add_sz(B_act * mtp_inter * 4u);
    const size_t off_mtp_u      = add_sz(B_act * mtp_inter * 4u);
    const size_t off_mtp_a      = add_sz(B_act * mtp_inter * 4u);

    const size_t off_sem_log         = add_sz(MB * sem_rows * 4u);
    const size_t off_mtp_log         = add_sz(MB * res_vocab * 4u);
    const size_t off_mtp_codes       = add_sz(codes_elems * 4u);
    const size_t off_sem_tok         = add_sz(MB * 4u);
    const size_t off_ras_ring        = add_sz(MB * 64u * 4u);
    const size_t off_ras_len         = add_sz(MB * 4u);
    const size_t off_sem_rng         = add_sz(MB * 8u);
    const size_t off_mtp_rng         = add_sz(MB * 8u);
    const size_t off_slot_id         = add_sz(MB * 4u);
    const size_t off_dec_sl          = add_sz(MB * 4u);
    const size_t off_mtp_sl          = add_sz(MB * 4u);
    const size_t off_mtp_samp_slots  = add_sz(MB * 4u);
    const size_t off_sem_params      = add_sz(MB * sizeof(cuda::DeviceSampleParams));
    const size_t off_mtp_params      = add_sz(MB * sizeof(cuda::DeviceSampleParams));
    const size_t layer_topk_elems    = static_cast<size_t>(std::max<uint32_t>(cfg.num_layers, 1u)) * K_topk;
    const size_t step_log_elems      = layer_topk_elems * MB;
    const size_t prefill_log_elems   = layer_topk_elems * B_pf;
    const size_t off_sg_pkt          = add_sz(256u + step_log_elems * sizeof(int32_t));
    const size_t off_prefill_topk    = add_sz(prefill_log_elems * sizeof(int32_t));

    orbiq_status_t st = slab.allocate(driver, total);
    if (st != ORBIQ_OK) {
        set_err(err_out, "Drama3Workspace: failed allocating GPU scratch slab");
        reset();
        return st;
    }

    const cuda::DevicePtr base = slab.ptr();
    d_h             = base + off_h;
    d_h_norm        = base + off_h_norm;
    d_h_final       = base + off_h_final;
    d_last_h_final  = base + off_last_hf;
    d_tmp_h         = base + off_tmp_h;

    d_qkv           = base + off_qkv;
    d_z             = base + off_z;
    d_k             = base + off_k;
    d_v             = base + off_v;
    d_a             = base + off_a;
    d_b             = base + off_b;
    d_attn_out      = base + off_attn_out;

    d_router_logits = base + off_rlog;
    d_topk_ids         = base + off_tids;
    d_topk_w           = base + off_tw;

    d_shared_g      = base + off_sh_g;
    d_shared_u      = base + off_sh_u;
    d_shared_act    = base + off_sh_a;
    d_shared_tmp_h  = base + off_sh_tmp_h;
    d_sh_x_i8       = base + off_sh_xi8;
    d_sh_x_sc       = base + off_sh_xsc;
    d_sh_x_sum      = base + off_sh_xsum;
    d_sh_act_i8     = base + off_sh_ai8;
    d_sh_act_sc     = base + off_sh_asc;
    d_sh_act_sum    = base + off_sh_asum;

    d_moe_x_f32     = base + off_mx_f32;
    d_moe_x_i8      = base + off_mx_i8;
    d_moe_x_sc      = base + off_mx_sc;
    d_moe_x_sum     = base + off_mx_sum;
    d_moe_h_f32     = base + off_mh_f32;
    d_moe_h_data    = base + off_mh_data;
    d_moe_h_sc      = base + off_mh_sc;
    d_moe_h_sum     = base + off_mh_sum;

    d_mtp_eh_cat    = base + off_mtp_eh;
    d_mtp_h_a       = base + off_mtp_ha;
    d_mtp_h_b       = base + off_mtp_hb;
    d_mtp_unseen    = base + off_mtp_un;
    d_mtp_emb_rows  = base + off_mtp_emb;
    d_mtp_g         = base + off_mtp_g;
    d_mtp_u         = base + off_mtp_u;
    d_mtp_act       = base + off_mtp_a;

    d_sem_logits          = base + off_sem_log;
    d_mtp_logits          = base + off_mtp_log;
    d_mtp_codes           = base + off_mtp_codes;
    d_sem_token           = base + off_sem_tok;
    d_ras_ring            = base + off_ras_ring;
    d_ras_hist_len        = base + off_ras_len;
    d_sem_rng             = base + off_sem_rng;
    d_mtp_rng             = base + off_mtp_rng;
    d_slot_id_buf         = base + off_slot_id;
    d_slot_ids            = d_slot_id_buf;
    d_decode_seq_lens     = base + off_dec_sl;
    d_mtp_seq_lens        = base + off_mtp_sl;
    d_mtp_sample_slot_ids = base + off_mtp_samp_slots;
    d_sem_params          = base + off_sem_params;
    d_mtp_params          = base + off_mtp_params;
    d_sg_pkt              = base + off_sg_pkt;
    d_step_topk_log       = d_sg_pkt + 256u;
    d_prefill_topk_log    = base + off_prefill_topk;

    allow_overlap_shared = true;

    const size_t pinned_mtp_codes_elems = std::max<size_t>(16u * MB, static_cast<size_t>(2u + n_res_cfg) * MB);
    if ((st = h_topk_ids_pinned.allocate(driver, BK * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_step_topk_pinned.allocate(driver, step_log_elems * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_prefill_topk_pinned.allocate(driver, prefill_log_elems * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_sem_token_pinned.allocate(driver, MB * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_mtp_codes_pinned.allocate(driver, pinned_mtp_codes_elems * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_slot_ids_pinned.allocate(driver, MB * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_decode_seq_lens_pinned.allocate(driver, MB * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_mtp_seq_lens_pinned.allocate(driver, MB * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_mtp_sample_slot_ids_pinned.allocate(driver, MB * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_sem_params_pinned.allocate(driver, MB * sizeof(cuda::DeviceSampleParams), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_mtp_params_pinned.allocate(driver, MB * sizeof(cuda::DeviceSampleParams), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = topk_ready_ev.create(driver, cuda::kCuEventDisableTiming)) != ORBIQ_OK ||
        (st = shared_stream.create(driver, cuda::kCuStreamNonBlocking)) != ORBIQ_OK ||
        (st = moe_fork_ev.create(driver, cuda::kCuEventDisableTiming)) != ORBIQ_OK ||
        (st = shared_done_ev.create(driver, cuda::kCuEventDisableTiming)) != ORBIQ_OK) {
        set_err(err_out, "Drama3Workspace: failed allocating pinned host staging or event");
        reset();
        return st;
    }

    h_in_rows.assign(B_act * H, 0.0f);
    h_unseen_rows.assign(B_act * H, 0.0f);
    h_mtp_emb_rows.assign(static_cast<size_t>(host_slots) * emb_cap * H, 0u);
    h_mtp_codes_stage.assign(codes_elems, 0);
    scratch_req_experts.reserve(BK);
    return ORBIQ_OK;
}

// =============================================================================
// Linear Dispatch & Backbone Decode / Batched Prefill
// =============================================================================

orbiq_status_t dispatch_linear(
    cuda::CudaCodecBackend&   codec,
    const Drama3LinearWeight& w,
    cuda::DevicePtr           x_f32,
    cuda::DevicePtr           y_f32,
    uint32_t                  B,
    cuda::StreamHandle        stream,
    std::string*              err_out
) {
    if (!w.valid() || B == 0u) return ORBIQ_ERR_INVALID_ARG;
    orbiq_status_t st = ORBIQ_OK;
    if (w.is_u4_b64()) {
        st = (B == 1u)
            ? codec.dense_gemv_u4_b64(w.w_tiles, w.scales, x_f32, y_f32, w.M, w.K, w.rht_seed, w.rht_mode, stream)
            : codec.dense_gemm_u4_b64(w.w_tiles, w.scales, x_f32, y_f32, B, w.M, w.K, w.rht_seed, w.rht_mode, stream);
    } else if (w.is_u6_b256()) {
        st = (B == 1u)
            ? codec.dense_gemv_u6_b256(w.w_tiles, w.scales, x_f32, y_f32, w.M, w.K, w.rht_seed, w.rht_mode, stream, w.is_tiled32)
            : codec.dense_gemm_u6_b256(w.w_tiles, w.scales, x_f32, y_f32, B, w.M, w.K, w.rht_seed, w.rht_mode, stream, w.is_tiled32);
    } else if (w.is_i8_b256()) {
        st = (B == 1u)
            ? codec.dense_gemv_i8_b256(w.w_tiles, w.scales, x_f32, y_f32, w.M, w.K, w.rht_seed, w.rht_mode, stream)
            : codec.dense_gemm_i8_b256(w.w_tiles, w.scales, x_f32, y_f32, B, w.M, w.K, w.rht_seed, w.rht_mode, stream);
    } else {
        st = (B == 1u)
            ? codec.dense_gemv(w.codec_id, w.w_tiles, w.scales, w.lut, x_f32, y_f32, w.M, w.K, w.rht_seed, w.rht_mode, stream)
            : codec.dense_gemm(w.codec_id, w.w_tiles, w.scales, w.lut, x_f32, y_f32, B, w.M, w.K, w.rht_seed, w.rht_mode, stream);
    }
    if (st != ORBIQ_OK && err_out && err_out->empty()) *err_out = codec.last_error();
    return st;
}

orbiq_status_t dispatch_shared_linears(
    cuda::CudaCodecBackend& codec,
    Drama3Workspace&        ws,
    cuda::DevicePtr         x_f32,
    uint32_t                B,
    uint32_t                K,
    const LinearProjTarget* targets,
    uint32_t                count,
    cuda::StreamHandle      stream,
    std::string*            err_out
) {
    if (count == 0u || B == 0u) return ORBIQ_OK;
    if (!targets) return ORBIQ_ERR_INVALID_ARG;

    if (count == 1u || count > 8u || B > std::max(ws.max_chunk, ws.max_batch) || K > ws.H || K < 256u || (K % 256u) != 0u ||
        x_f32 == ws.d_moe_x_f32) {
        for (uint32_t i = 0u; i < count; ++i) {
            if (!targets[i].w) return ORBIQ_ERR_INVALID_ARG;
            const orbiq_status_t st = dispatch_linear(codec, *targets[i].w, x_f32, targets[i].y_f32, B, stream, err_out);
            if (st != ORBIQ_OK) return st;
        }
        return ORBIQ_OK;
    }

    enum class RotFamily : uint8_t { None = 0, QuantI8 = 1, RotF32 = 2 };
    auto classify = [&](const Drama3LinearWeight& w) noexcept -> RotFamily {
        if (w.K != K) return RotFamily::None;
        if (w.is_u4_b64() || w.is_u6_b256() || w.is_i8_b256() ||
            (w.unpack_mode == DenseUnpackMode::None && w.codec_id == OMOE_CODEC_Q2_IHT_F12)) {
            return RotFamily::QuantI8;
        }
        if (w.unpack_mode == DenseUnpackMode::None && w.codec_id == OMOE_CODEC_Q4_KWT_L16 &&
            w.rht_mode != OMOE_RHT_NONE && w.rht_seed != 0ULL) {
            return RotFamily::RotF32;
        }
        return RotFamily::None;
    };

    bool done[8] = {};
    for (uint32_t i = 0u; i < count; ++i) {
        if (done[i]) continue;
        if (!targets[i].w || !targets[i].w->valid()) return ORBIQ_ERR_INVALID_ARG;
        const Drama3LinearWeight& wi = *targets[i].w;
        const RotFamily fam = classify(wi);
        if (fam == RotFamily::None) {
            done[i] = true;
            bool paired = false;
            if (B == 1u && wi.codec_id == OMOE_CODEC_RAW && wi.rht_mode == OMOE_RHT_NONE &&
                wi.K == K && wi.M <= 512u && K >= 512u) {
                for (uint32_t j = i + 1u; j < count; ++j) {
                    if (done[j] || !targets[j].w || !targets[j].w->valid()) continue;
                    const Drama3LinearWeight& wj = *targets[j].w;
                    if (classify(wj) == RotFamily::None && wj.codec_id == OMOE_CODEC_RAW &&
                        wj.rht_mode == OMOE_RHT_NONE && wj.K == K && wj.M <= 512u) {
                        done[j] = true;
                        const orbiq_status_t st = codec.dense_gemv_fp16_pair(
                            wi.w_tiles, targets[i].y_f32, wi.M,
                            wj.w_tiles, targets[j].y_f32, wj.M,
                            x_f32, K, stream);
                        if (st != ORBIQ_OK) {
                            if (err_out && err_out->empty()) *err_out = codec.last_error();
                            return st;
                        }
                        paired = true;
                        break;
                    }
                }
            }
            if (!paired) {
                const orbiq_status_t st = dispatch_linear(codec, wi, x_f32, targets[i].y_f32, B, stream, err_out);
                if (st != ORBIQ_OK) return st;
            }
            continue;
        }

        uint32_t matches = 0u;
        bool need_sum = false;
        for (uint32_t j = i; j < count; ++j) {
            if (done[j] || !targets[j].w) continue;
            const Drama3LinearWeight& wj = *targets[j].w;
            if (classify(wj) == fam && wj.rht_seed == wi.rht_seed && wj.rht_mode == wi.rht_mode) {
                ++matches;
                if (wj.is_u6_b256() || (!wj.is_i8_b256() && wj.codec_id == OMOE_CODEC_Q2_IHT_F12)) {
                    need_sum = true;
                }
            }
        }

        if (matches < 2u) {
            done[i] = true;
            const orbiq_status_t st = dispatch_linear(codec, wi, x_f32, targets[i].y_f32, B, stream, err_out);
            if (st != ORBIQ_OK) return st;
            continue;
        }

        orbiq_status_t st = ORBIQ_OK;
        if (fam == RotFamily::QuantI8) {
            st = codec.rht256_quant_i8(
                x_f32, ws.d_moe_x_i8, ws.d_moe_x_sc, need_sum ? ws.d_moe_x_sum : 0ULL,
                B, K, wi.rht_seed, wi.rht_mode, stream);
        } else {
            st = codec.rht_forward(
                x_f32, ws.d_moe_x_f32, B, K, wi.rht_seed, wi.rht_mode, stream);
        }
        if (st != ORBIQ_OK) {
            if (err_out && err_out->empty()) *err_out = codec.last_error();
            return st;
        }

        const Drama3LinearWeight* grp_w[8]{};
        cuda::DevicePtr           grp_y[8]{};
        uint32_t                  grp_n = 0u;
        for (uint32_t j = i; j < count; ++j) {
            if (done[j] || !targets[j].w) continue;
            const Drama3LinearWeight& wj = *targets[j].w;
            if (classify(wj) != fam || wj.rht_seed != wi.rht_seed || wj.rht_mode != wi.rht_mode) continue;
            done[j] = true;
            if (!wj.valid()) return ORBIQ_ERR_INVALID_ARG;
            grp_w[grp_n] = &wj;
            grp_y[grp_n] = targets[j].y_f32;
            ++grp_n;
        }

        if (B == 1u && grp_n == 2u && grp_w[0]->is_u4_b64() && grp_w[1]->is_u4_b64()) {
            st = codec.dense_gemv_prerot_u4_pair(
                grp_w[0]->w_tiles, grp_w[0]->scales, grp_y[0], grp_w[0]->M,
                grp_w[1]->w_tiles, grp_w[1]->scales, grp_y[1], grp_w[1]->M,
                ws.d_moe_x_i8, ws.d_moe_x_sc, K, stream);
            if (st != ORBIQ_OK) { if (err_out && err_out->empty()) *err_out = codec.last_error(); return st; }
            continue;
        }
        if (B == 1u && grp_n == 3u && grp_w[0]->is_u4_b64() && grp_w[1]->is_u4_b64() && grp_w[2]->is_u4_b64()) {
            st = codec.dense_gemv_prerot_u4_triple(
                grp_w[0]->w_tiles, grp_w[0]->scales, grp_y[0], grp_w[0]->M,
                grp_w[1]->w_tiles, grp_w[1]->scales, grp_y[1], grp_w[1]->M,
                grp_w[2]->w_tiles, grp_w[2]->scales, grp_y[2], grp_w[2]->M,
                ws.d_moe_x_i8, ws.d_moe_x_sc, K, stream);
            if (st != ORBIQ_OK) { if (err_out && err_out->empty()) *err_out = codec.last_error(); return st; }
            continue;
        }
        if (B == 1u && grp_n == 2u && grp_w[0]->is_u6_b256() && grp_w[1]->is_u6_b256() &&
            grp_w[0]->is_tiled32 == grp_w[1]->is_tiled32) {
            st = codec.dense_gemv_prerot_u6_pair(
                grp_w[0]->w_tiles, grp_w[0]->scales, grp_y[0], grp_w[0]->M,
                grp_w[1]->w_tiles, grp_w[1]->scales, grp_y[1], grp_w[1]->M,
                ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, K, stream, grp_w[0]->is_tiled32);
            if (st != ORBIQ_OK) { if (err_out && err_out->empty()) *err_out = codec.last_error(); return st; }
            continue;
        }
        if (B == 1u && grp_n == 3u && grp_w[0]->is_u6_b256() && grp_w[1]->is_u6_b256() && grp_w[2]->is_u6_b256() &&
            grp_w[0]->is_tiled32 == grp_w[1]->is_tiled32 && grp_w[1]->is_tiled32 == grp_w[2]->is_tiled32) {
            st = codec.dense_gemv_prerot_u6_triple(
                grp_w[0]->w_tiles, grp_w[0]->scales, grp_y[0], grp_w[0]->M,
                grp_w[1]->w_tiles, grp_w[1]->scales, grp_y[1], grp_w[1]->M,
                grp_w[2]->w_tiles, grp_w[2]->scales, grp_y[2], grp_w[2]->M,
                ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, K, stream, grp_w[0]->is_tiled32);
            if (st != ORBIQ_OK) { if (err_out && err_out->empty()) *err_out = codec.last_error(); return st; }
            continue;
        }

        for (uint32_t k = 0u; k < grp_n; ++k) {
            const Drama3LinearWeight& wj = *grp_w[k];
            const cuda::DevicePtr y = grp_y[k];
            if (wj.is_u4_b64()) {
                st = (B == 1u)
                    ? codec.dense_gemv_prerot_u4(wj.w_tiles, wj.scales, ws.d_moe_x_i8, ws.d_moe_x_sc, y, wj.M, K, stream)
                    : codec.dense_gemm_prerot_u4(wj.w_tiles, wj.scales, ws.d_moe_x_i8, ws.d_moe_x_sc, y, B, wj.M, K, stream);
            } else if (wj.is_u6_b256()) {
                st = (B == 1u)
                    ? codec.dense_gemv_prerot_u6(wj.w_tiles, wj.scales, ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, y, wj.M, K, stream, wj.is_tiled32)
                    : codec.dense_gemm_prerot_u6(wj.w_tiles, wj.scales, ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, y, B, wj.M, K, stream, wj.is_tiled32);
            } else if (wj.is_i8_b256()) {
                st = (B == 1u)
                    ? codec.dense_gemv_prerot_i8(wj.w_tiles, wj.scales, ws.d_moe_x_i8, ws.d_moe_x_sc, y, wj.M, K, stream)
                    : codec.dense_gemm_prerot_i8(wj.w_tiles, wj.scales, ws.d_moe_x_i8, ws.d_moe_x_sc, y, B, wj.M, K, stream);
            } else if (wj.codec_id == OMOE_CODEC_Q2_IHT_F12) {
                st = (B == 1u)
                    ? codec.dense_gemv_prerot_alu(wj.codec_id, wj.w_tiles, wj.scales, wj.lut, ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, y, wj.M, K, stream)
                    : codec.dense_gemm_prerot_alu(wj.codec_id, wj.w_tiles, wj.scales, wj.lut, ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, y, B, wj.M, K, stream);
            } else {
                st = (B == 1u)
                    ? codec.dense_gemv_prerot_q4(wj.w_tiles, wj.scales, wj.lut, ws.d_moe_x_f32, y, wj.M, K, stream)
                    : codec.dense_gemm_prerot_q4(wj.w_tiles, wj.scales, wj.lut, ws.d_moe_x_f32, y, B, wj.M, K, stream);
            }
            if (st != ORBIQ_OK) {
                if (err_out && err_out->empty()) *err_out = codec.last_error();
                return st;
            }
        }
    }
    return ORBIQ_OK;
}

orbiq_status_t dispatch_gated_swiglu(
    cuda::CudaOpsDispatcher&  ops,
    cuda::CudaCodecBackend&   codec,
    Drama3Workspace&          ws,
    const Drama3LinearWeight& w1,
    const Drama3LinearWeight& w3,
    cuda::DevicePtr           x_f32,
    cuda::DevicePtr           g_buf,
    cuda::DevicePtr           u_buf,
    cuda::DevicePtr           act_out,
    uint32_t                  B,
    uint32_t                  K,
    cuda::StreamHandle        stream,
    std::string*              err_out
) {
    if (B == 1u && w1.valid() && w3.valid() && w1.M == w3.M && w1.K == K && w3.K == K &&
        w1.rht_seed == w3.rht_seed && w1.rht_mode == w3.rht_mode &&
        K >= 256u && (K % 256u) == 0u && K <= ws.H && x_f32 != ws.d_moe_x_f32) {
        if (w1.is_u6_b256() && w3.is_u6_b256() && w1.is_tiled32 == w3.is_tiled32) {
            orbiq_status_t st = codec.rht256_quant_i8(
                x_f32, ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum,
                1u, K, w1.rht_seed, w1.rht_mode, stream);
            if (st == ORBIQ_OK) {
                st = codec.dense_gemv_prerot_u6_gu_swiglu(
                    w1.w_tiles, w1.scales, w3.w_tiles, w3.scales,
                    ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum,
                    act_out, w1.M, K, stream, w1.is_tiled32);
            }
            if (st != ORBIQ_OK && err_out && err_out->empty()) *err_out = codec.last_error();
            return st;
        }
        if (w1.is_u4_b64() && w3.is_u4_b64()) {
            orbiq_status_t st = codec.rht256_quant_i8(
                x_f32, ws.d_moe_x_i8, ws.d_moe_x_sc, 0ULL,
                1u, K, w1.rht_seed, w1.rht_mode, stream);
            if (st == ORBIQ_OK) {
                st = codec.dense_gemv_prerot_u4_gu_swiglu(
                    w1.w_tiles, w1.scales, w3.w_tiles, w3.scales,
                    ws.d_moe_x_i8, ws.d_moe_x_sc,
                    act_out, w1.M, K, stream);
            }
            if (st != ORBIQ_OK && err_out && err_out->empty()) *err_out = codec.last_error();
            return st;
        }
    }

    const LinearProjTarget mlp[2] = {
        {&w1, g_buf},
        {&w3, u_buf}
    };
    orbiq_status_t st = dispatch_shared_linears(codec, ws, x_f32, B, K, mlp, 2u, stream, err_out);
    if (st != ORBIQ_OK) return st;
    return ops.silu_mul(g_buf, u_buf, act_out, B * w1.M, stream);
}

namespace {

orbiq_status_t run_backbone_layers_decode_impl(
    Drama3ExecContext& ctx,
    uint32_t           B,
    uint32_t           single_slot_idx,
    cuda::DevicePtr    bt_ptr,
    cuda::DevicePtr    d_seq_lens,
    cuda::DevicePtr    d_slot_ids_or_null,
    cuda::StreamHandle stream,
    std::string*       err_out
) {
    const Drama3Config&  cfg = ctx.cfg;
    const Drama3Weights& w   = ctx.weights;
    Drama3Workspace&     ws  = ctx.ws;
    const uint32_t       H   = cfg.hidden_size;
    const float          eps = cfg.rms_norm_eps;
    const bool           zc  = cfg.zero_centered_rmsnorm;

    const uint32_t max_pages = ctx.kv_pool.max_pages_per_seq();
    const uint32_t n_layers = (ctx.max_layers > 0u && ctx.max_layers < cfg.num_layers)
        ? ctx.max_layers : cfg.num_layers;
    const bool prof_on = (ctx.prof != nullptr && ctx.prof->enabled && !ctx.prof->no_sync_events && B == 1u);
    const bool prof_ev = (ctx.prof != nullptr && ctx.prof->no_sync_events && B == 1u);
    bool in_cap = false;
    if (prof_ev) {
        (void)ctx.driver.stream_is_capturing(stream, &in_cap);
        const size_t need_evs = static_cast<size_t>(n_layers) * 10u + 1u;
        if (ctx.prof->layer_evs.size() != need_evs) {
            ctx.prof->layer_evs.resize(need_evs);
            for (size_t ei = 0u; ei < need_evs; ++ei) {
                const orbiq_status_t est = ctx.prof->layer_evs[ei].create(ctx.driver, cuda::kCuEventDefault);
                if (est != ORBIQ_OK) return est;
            }
        }
        for (size_t ei = 0u; ei < need_evs; ++ei) {
            ctx.prof->layer_evs[ei].set_external_in_capture(in_cap);
        }
    }

    for (uint32_t L = 0u; L < n_layers; ++L) {
        const Drama3BackboneLayer& ly = w.layers()[L];
        const size_t ev_base = static_cast<size_t>(L) * 10u;
        if (prof_on) (void)ctx.driver.stream_synchronize(stream);
        const auto ta0 = std::chrono::steady_clock::now();
        if (prof_ev) (void)ctx.prof->layer_evs[ev_base + 0u].record(stream);
        orbiq_status_t st = ORBIQ_OK;

        if (!ly.is_full_attn) {
            const cuda::DeltaNetConfig dc = make_gdn_cfg(cfg, ly);
            const cuda::DevicePtr conv_state = (d_slot_ids_or_null != 0ULL)
                ? ctx.kv_pool.gdn_conv_layer(ly.gdn_layer_idx)
                : ctx.kv_pool.gdn_conv_slot(ly.gdn_layer_idx, single_slot_idx);
            const cuda::DevicePtr ssm_state = (d_slot_ids_or_null != 0ULL)
                ? ctx.kv_pool.gdn_ssm_layer(ly.gdn_layer_idx)
                : ctx.kv_pool.gdn_ssm_slot(ly.gdn_layer_idx, single_slot_idx);
            const bool gdn_mode_ok = (ly.gdn_in_qkv.rht_mode == OMOE_RHT_256 || ly.gdn_in_qkv.rht_mode == OMOE_RHT_FULL);
            const bool fused_in =
                (B == 1u && H == 2048u && gdn_mode_ok &&
                 ly.gdn_in_qkv.K == H && ly.gdn_in_z.K == H &&
                 ly.gdn_in_z.rht_mode == ly.gdn_in_qkv.rht_mode &&
                 ly.gdn_in_z.rht_seed == ly.gdn_in_qkv.rht_seed &&
                 ((ly.gdn_in_qkv.is_u4_b64() && ly.gdn_in_z.is_u4_b64()) ||
                  (ly.gdn_in_qkv.is_u6_b256() && ly.gdn_in_z.is_u6_b256() &&
                   ly.gdn_in_qkv.is_tiled32 == ly.gdn_in_z.is_tiled32)));
            if (fused_in) {
                const bool is_u6 = ly.gdn_in_qkv.is_u6_b256();
                if ((st = ctx.codec.rmsnorm_rht256_quant_i8(
                        ws.d_h, ly.input_norm.ptr, eps, zc, ly.input_norm.is_f32, ws.d_h_norm,
                        ws.d_moe_x_i8, ws.d_moe_x_sc, is_u6 ? ws.d_moe_x_sum : 0ULL,
                        1u, H, ly.gdn_in_qkv.rht_seed, ly.gdn_in_qkv.rht_mode, stream)) != ORBIQ_OK) {
                    if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
                    return st;
                }
                if (is_u6) {
                    st = ctx.codec.dense_gemv_prerot_u6_pair(
                        ly.gdn_in_qkv.w_tiles, ly.gdn_in_qkv.scales, ws.d_qkv, ly.gdn_in_qkv.M,
                        ly.gdn_in_z.w_tiles, ly.gdn_in_z.scales, ws.d_z, ly.gdn_in_z.M,
                        ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, H, stream, ly.gdn_in_qkv.is_tiled32);
                } else {
                    st = ctx.codec.dense_gemv_prerot_u4_pair(
                        ly.gdn_in_qkv.w_tiles, ly.gdn_in_qkv.scales, ws.d_qkv, ly.gdn_in_qkv.M,
                        ly.gdn_in_z.w_tiles, ly.gdn_in_z.scales, ws.d_z, ly.gdn_in_z.M,
                        ws.d_moe_x_i8, ws.d_moe_x_sc, H, stream);
                }
                if (st != ORBIQ_OK) {
                    if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
                    return st;
                }
                const LinearProjTarget gdn_ab[2] = {
                    {&ly.gdn_in_a, ws.d_a},
                    {&ly.gdn_in_b, ws.d_b}
                };
                if ((st = dispatch_shared_linears(ctx.codec, ws, ws.d_h_norm, 1u, H, gdn_ab, 2u, stream, err_out)) != ORBIQ_OK) {
                    return st;
                }
            } else {
                const LinearProjTarget gdn_in[4] = {
                    {&ly.gdn_in_qkv, ws.d_qkv},
                    {&ly.gdn_in_z,   ws.d_z},
                    {&ly.gdn_in_a,   ws.d_a},
                    {&ly.gdn_in_b,   ws.d_b}
                };
                if ((st = ctx.ops.zero_centered_rmsnorm(
                        ws.d_h, ly.input_norm.ptr, ws.d_h_norm, B, H, eps, stream, zc, ly.input_norm.is_f32)) != ORBIQ_OK ||
                    (st = dispatch_shared_linears(ctx.codec, ws, ws.d_h_norm, B, H, gdn_in, 4u, stream, err_out)) != ORBIQ_OK) {
                    return st;
                }
            }
            if (prof_ev) (void)ctx.prof->layer_evs[ev_base + 1u].record(stream);
            const bool fuse_gnorm_rht = (B == 1u && ly.gdn_out.is_u6_b256() && ly.gdn_out.K == 4096u &&
                                          dc.n_v == 32u && dc.head_dim == 128u);
            if ((st = ctx.ops.deltanet_step(
                    ws.d_qkv, ws.d_z, ws.d_a, ws.d_b,
                    ly.gdn_conv_w.ptr, conv_state,
                    ly.gdn_a_log.ptr, ly.gdn_dt_bias.ptr, ly.gdn_norm.ptr,
                    ssm_state, ws.d_attn_out, B, stream, dc, d_slot_ids_or_null, fuse_gnorm_rht)) != ORBIQ_OK) {
                return st;
            }
            if (prof_ev) (void)ctx.prof->layer_evs[ev_base + 2u].record(stream);
            if (fuse_gnorm_rht) {
                if ((st = ctx.codec.gdn_gnorm_rht_quant_i8_k4096(
                        ws.d_attn_out, ws.d_z, ly.gdn_norm.ptr, dc.norm_w_is_f32, dc.eps,
                        ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum,
                        1u, ly.gdn_out.rht_seed, ly.gdn_out.rht_mode, stream)) != ORBIQ_OK ||
                    (st = ctx.codec.dense_gemv_prerot_u6(
                        ly.gdn_out.w_tiles, ly.gdn_out.scales,
                        ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, ws.d_tmp_h,
                        ly.gdn_out.M, ly.gdn_out.K, stream, ly.gdn_out.is_tiled32)) != ORBIQ_OK) {
                    if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
                    return st;
                }
            } else if ((st = dispatch_linear(ctx.codec, ly.gdn_out, ws.d_attn_out, ws.d_tmp_h, B, stream, err_out)) != ORBIQ_OK) {
                return st;
            }
            bool moe_x_ready = false;
            if (!prof_on) {
                if (B == 1u && H == 2048u && ly.has_routed_moe && ly.routed_codec != OMOE_CODEC_Q4_KWT_L16 &&
                    (ly.routed_rht_mode == OMOE_RHT_NONE || ly.routed_rht_mode == OMOE_RHT_256 || ly.routed_rht_mode == OMOE_RHT_FULL)) {
                    st = ctx.codec.axpy_rmsnorm_rht256_quant_i8(
                        ws.d_h, ws.d_tmp_h, ws.d_h, ly.post_norm.ptr, eps, zc, ly.post_norm.is_f32,
                        ws.d_h_norm, ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum,
                        1u, H, ly.routed_in_seed, ly.routed_rht_mode, stream);
                    moe_x_ready = (st == ORBIQ_OK);
                } else {
                    st = ctx.ops.axpy_rmsnorm(ws.d_h, ws.d_tmp_h, 1.0f, ly.post_norm.ptr, ws.d_h_norm,
                                              B, H, eps, stream, zc, ly.post_norm.is_f32);
                }
            } else {
                st = ctx.ops.axpy(ws.d_h, ws.d_tmp_h, 1.0f, B * H, stream);
            }
            if (st != ORBIQ_OK) return st;
            if (prof_ev) (void)ctx.prof->layer_evs[ev_base + 3u].record(stream);
            if (prof_on) {
                (void)ctx.driver.stream_synchronize(stream);
                ctx.prof->attn_gdn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
            }
            if ((st = run_moe_block(ctx, L, B, d_slot_ids_or_null, true, stream, err_out, !prof_on, moe_x_ready)) != ORBIQ_OK) return st;
            continue;
        } else {
            const cuda::AttentionConfig ac = make_backbone_attn_cfg(cfg, ly);
            const cuda::DevicePtr kv_pages = ctx.kv_pool.kv_pages_layer(ly.kv_layer_idx);
            const bool attn_mode_ok = (ly.attn_q.rht_mode == OMOE_RHT_256 || ly.attn_q.rht_mode == OMOE_RHT_FULL);
            const bool fused_qkv =
                (B == 1u && H == 2048u && attn_mode_ok &&
                 ly.attn_q.K == H && ly.attn_k.K == H && ly.attn_v.K == H &&
                 ly.attn_k.rht_mode == ly.attn_q.rht_mode && ly.attn_v.rht_mode == ly.attn_q.rht_mode &&
                 ly.attn_k.rht_seed == ly.attn_q.rht_seed && ly.attn_v.rht_seed == ly.attn_q.rht_seed &&
                 ((ly.attn_q.is_u4_b64() && ly.attn_k.is_u4_b64() && ly.attn_v.is_u4_b64()) ||
                  (ly.attn_q.is_u6_b256() && ly.attn_k.is_u6_b256() && ly.attn_v.is_u6_b256() &&
                   ly.attn_q.is_tiled32 == ly.attn_k.is_tiled32 && ly.attn_k.is_tiled32 == ly.attn_v.is_tiled32)));
            if (fused_qkv) {
                const bool is_u6 = ly.attn_q.is_u6_b256();
                if ((st = ctx.codec.rmsnorm_rht256_quant_i8(
                        ws.d_h, ly.input_norm.ptr, eps, zc, ly.input_norm.is_f32, 0ULL,
                        ws.d_moe_x_i8, ws.d_moe_x_sc, is_u6 ? ws.d_moe_x_sum : 0ULL,
                        1u, H, ly.attn_q.rht_seed, ly.attn_q.rht_mode, stream)) != ORBIQ_OK) {
                    if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
                    return st;
                }
                if (is_u6) {
                    st = ctx.codec.dense_gemv_prerot_u6_triple(
                        ly.attn_q.w_tiles, ly.attn_q.scales, ws.d_qkv, ly.attn_q.M,
                        ly.attn_k.w_tiles, ly.attn_k.scales, ws.d_k,   ly.attn_k.M,
                        ly.attn_v.w_tiles, ly.attn_v.scales, ws.d_v,   ly.attn_v.M,
                        ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, H, stream, ly.attn_q.is_tiled32);
                } else {
                    st = ctx.codec.dense_gemv_prerot_u4_triple(
                        ly.attn_q.w_tiles, ly.attn_q.scales, ws.d_qkv, ly.attn_q.M,
                        ly.attn_k.w_tiles, ly.attn_k.scales, ws.d_k,   ly.attn_k.M,
                        ly.attn_v.w_tiles, ly.attn_v.scales, ws.d_v,   ly.attn_v.M,
                        ws.d_moe_x_i8, ws.d_moe_x_sc, H, stream);
                }
                if (st != ORBIQ_OK) {
                    if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
                    return st;
                }
            } else {
                const LinearProjTarget attn_qkv[3] = {
                    {&ly.attn_q, ws.d_qkv},
                    {&ly.attn_k, ws.d_k},
                    {&ly.attn_v, ws.d_v}
                };
                if ((st = ctx.ops.zero_centered_rmsnorm(
                        ws.d_h, ly.input_norm.ptr, ws.d_h_norm, B, H, eps, stream, zc, ly.input_norm.is_f32)) != ORBIQ_OK ||
                    (st = dispatch_shared_linears(ctx.codec, ws, ws.d_h_norm, B, H, attn_qkv, 3u, stream, err_out)) != ORBIQ_OK) {
                    return st;
                }
            }
            if (prof_ev) (void)ctx.prof->layer_evs[ev_base + 1u].record(stream);
            if ((st = ctx.ops.paged_gqa_decode(
                    ws.d_qkv, ws.d_k, ws.d_v,
                    ly.attn_q_norm.valid() ? ly.attn_q_norm.ptr : 0ULL,
                    ly.attn_k_norm.valid() ? ly.attn_k_norm.ptr : 0ULL,
                    kv_pages, bt_ptr, max_pages, d_seq_lens, ws.d_attn_out, B, stream, ac, d_slot_ids_or_null)) != ORBIQ_OK) {
                return st;
            }
            if (prof_ev) (void)ctx.prof->layer_evs[ev_base + 2u].record(stream);
            if ((st = dispatch_linear(ctx.codec, ly.attn_o, ws.d_attn_out, ws.d_tmp_h, B, stream, err_out)) != ORBIQ_OK) {
                return st;
            }
            bool moe_x_ready = false;
            if (!prof_on) {
                if (B == 1u && H == 2048u && ly.has_routed_moe && ly.routed_codec != OMOE_CODEC_Q4_KWT_L16 &&
                    (ly.routed_rht_mode == OMOE_RHT_NONE || ly.routed_rht_mode == OMOE_RHT_256 || ly.routed_rht_mode == OMOE_RHT_FULL)) {
                    st = ctx.codec.axpy_rmsnorm_rht256_quant_i8(
                        ws.d_h, ws.d_tmp_h, ws.d_h, ly.post_norm.ptr, eps, zc, ly.post_norm.is_f32,
                        ws.d_h_norm, ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum,
                        1u, H, ly.routed_in_seed, ly.routed_rht_mode, stream);
                    moe_x_ready = (st == ORBIQ_OK);
                } else {
                    st = ctx.ops.axpy_rmsnorm(ws.d_h, ws.d_tmp_h, 1.0f, ly.post_norm.ptr, ws.d_h_norm,
                                              B, H, eps, stream, zc, ly.post_norm.is_f32);
                }
            } else {
                st = ctx.ops.axpy(ws.d_h, ws.d_tmp_h, 1.0f, B * H, stream);
            }
            if (st != ORBIQ_OK) return st;
            if (prof_ev) (void)ctx.prof->layer_evs[ev_base + 3u].record(stream);
            if (prof_on) {
                (void)ctx.driver.stream_synchronize(stream);
                ctx.prof->attn_gdn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
            }
            if ((st = run_moe_block(ctx, L, B, d_slot_ids_or_null, true, stream, err_out, !prof_on, moe_x_ready)) != ORBIQ_OK) return st;
        }
    }

    orbiq_status_t st_fn = ctx.ops.zero_centered_rmsnorm(
        ws.d_h, w.final_norm().ptr, ws.d_last_h_final, B, H, eps, stream, zc, w.final_norm().is_f32);
    if (st_fn != ORBIQ_OK || !prof_ev) return st_fn;

    if ((st_fn = ctx.prof->layer_evs[static_cast<size_t>(n_layers) * 10u].record(stream)) != ORBIQ_OK) {
        return st_fn;
    }
    if (in_cap) return ORBIQ_OK;
    if ((st_fn = ctx.driver.stream_synchronize(stream)) != ORBIQ_OK) {
        return st_fn;
    }
    const auto& evs = ctx.prof->layer_evs;
    auto elap = [&](size_t a, size_t b) -> double {
        float ms = 0.0f;
        (void)cuda::CudaEvent::elapsed_ms(ctx.driver, evs[a], evs[b], &ms);
        return static_cast<double>(ms);
    };
    for (uint32_t L = 0u; L < n_layers; ++L) {
        const size_t b = static_cast<size_t>(L) * 10u;
        if (!w.layers()[L].is_full_attn) {
            ctx.prof->gdn_proj_ms  += elap(b + 0u, b + 1u);
            ctx.prof->gdn_recur_ms += elap(b + 1u, b + 2u);
            ctx.prof->gdn_out_ms   += elap(b + 2u, b + 3u);
        } else {
            ctx.prof->attn_proj_ms += elap(b + 0u, b + 1u);
            ctx.prof->attn_gqa_ms  += elap(b + 1u, b + 2u);
            ctx.prof->attn_out_ms  += elap(b + 2u, b + 3u);
        }
        ctx.prof->post_router_ms += elap(b + 3u, b + 4u);
        ctx.prof->shared_exp_ms  += elap(b + 4u, b + 5u);
        ctx.prof->moe_rht_in_ms  += elap(b + 5u, b + 6u);
        ctx.prof->moe_gu_ms      += elap(b + 6u, b + 7u);
        ctx.prof->moe_rht_dn_ms  += elap(b + 7u, b + 8u);
        ctx.prof->moe_dn_ms      += elap(b + 8u, b + 9u);
    }
    if (n_layers > 0u) {
        ctx.prof->final_norm_ms    += elap(static_cast<size_t>(n_layers) * 10u - 1u, static_cast<size_t>(n_layers) * 10u);
        ctx.prof->bb_eager_span_ms += elap(0u, static_cast<size_t>(n_layers) * 10u);
    }
    ++ctx.prof->ev_frames;
    return ORBIQ_OK;
}

} // namespace

orbiq_status_t run_backbone_decode_step(
    Drama3ExecContext& ctx,
    uint32_t           slot_idx,
    cuda::DevicePtr    d_seq_len_slot,
    cuda::StreamHandle stream,
    std::string*       err_out
) {
    const cuda::DevicePtr bt_slot = ctx.kv_pool.device_block_table_slot(slot_idx);
    return run_backbone_layers_decode_impl(
        ctx, 1u, slot_idx, bt_slot, d_seq_len_slot, 0ULL, stream, err_out);
}

orbiq_status_t run_backbone_decode_step_batched(
    Drama3ExecContext& ctx,
    uint32_t           batch_bucket,
    cuda::DevicePtr    d_slot_ids,
    cuda::DevicePtr    d_seq_lens,
    cuda::StreamHandle stream,
    std::string*       err_out
) {
    if (batch_bucket == 0u) return ORBIQ_OK;
    if (!d_slot_ids || !d_seq_lens || batch_bucket > ctx.ws.max_batch) {
        set_err(err_out, "run_backbone_decode_step_batched: invalid batch_bucket or device pointer");
        return ORBIQ_ERR_INVALID_ARG;
    }
    const cuda::DevicePtr bt_all = ctx.kv_pool.device_block_table_all();
    return run_backbone_layers_decode_impl(
        ctx, batch_bucket, 0u, bt_all, d_seq_lens, d_slot_ids, stream, err_out);
}

orbiq_status_t run_backbone_prefill_range(
    Drama3ExecContext& ctx,
    uint32_t           slot_idx,
    uint32_t           start_row,
    uint32_t           end_row,
    const int64_t*     pm_data,
    uint32_t           pm_rows,
    uint32_t           pm_cols,
    bool               run_mtp_teacher_forcing,
    bool               run_mtp_for_end_row,
    bool               force_token_by_token,
    cuda::StreamHandle stream,
    std::string*       err_out
) {
    if (start_row >= end_row) return ORBIQ_OK;

    const Drama3Config&  cfg = ctx.cfg;
    const Drama3Weights& w   = ctx.weights;
    Drama3Workspace&     ws  = ctx.ws;
    const uint32_t       H   = cfg.hidden_size;
    const float          eps = cfg.rms_norm_eps;
    const bool           zc  = cfg.zero_centered_rmsnorm;

    orbiq_status_t st = ctx.kv_pool.ensure_slot_pages(slot_idx, end_row, stream, err_out);
    if (st != ORBIQ_OK) return st;
    const cuda::DevicePtr bt_slot = ctx.kv_pool.device_block_table_slot(slot_idx);
    const cuda::DevicePtr d_sl    = ctx.kv_pool.device_seq_lens() + static_cast<size_t>(slot_idx) * sizeof(int32_t);

    const uint32_t max_b = force_token_by_token ? 1u : std::max<uint32_t>(1u, ws.max_chunk);

    for (uint32_t chunk_start = start_row; chunk_start < end_row; ) {
        const uint32_t B = std::min<uint32_t>(max_b, end_row - chunk_start);

        // Stage input hidden rows [chunk_start .. chunk_start + B)
        for (uint32_t t = 0u; t < B; ++t) {
            const int64_t* row = pm_data + static_cast<size_t>(chunk_start + t) * pm_cols;
            if (!w.build_backbone_input_row(row, pm_cols, cfg, ws.h_in_rows.data() + static_cast<size_t>(t) * H)) {
                set_err(err_out, "Drama3Prefill: failed building input row at pos " + std::to_string(chunk_start + t));
                return ORBIQ_ERR_INVALID_ARG;
            }
        }
        st = ctx.driver.memcpy_htod_async(
            ws.d_h, ws.h_in_rows.data(), static_cast<size_t>(B) * H * sizeof(float), stream);
        if (st != ORBIQ_OK) return st;

        if (B == 1u) {
            if ((st = ctx.kv_pool.set_slot_seq_len(slot_idx, chunk_start + 1u, stream)) != ORBIQ_OK ||
                (st = run_backbone_decode_step(ctx, slot_idx, d_sl, stream, err_out)) != ORBIQ_OK) {
                return st;
            }
            if ((st = ctx.driver.memcpy_dtod_async(
                    ws.d_h_final, ws.d_last_h_final, static_cast<size_t>(H) * sizeof(float), stream)) != ORBIQ_OK) {
                return st;
            }
        } else {
            const uint32_t n_layers = (ctx.max_layers > 0u && ctx.max_layers < cfg.num_layers)
        ? ctx.max_layers : cfg.num_layers;
    for (uint32_t L = 0u; L < n_layers; ++L) {
                const Drama3BackboneLayer& ly = w.layers()[L];
                st = ctx.ops.zero_centered_rmsnorm(
                    ws.d_h, ly.input_norm.ptr, ws.d_h_norm, B, H, eps, stream, zc, ly.input_norm.is_f32);
                if (st != ORBIQ_OK) return st;

                if (!ly.is_full_attn) {
                    const cuda::DeltaNetConfig dc = make_gdn_cfg(cfg, ly);
                    const LinearProjTarget gdn_in[4] = {
                        {&ly.gdn_in_qkv, ws.d_qkv},
                        {&ly.gdn_in_z,   ws.d_z},
                        {&ly.gdn_in_a,   ws.d_a},
                        {&ly.gdn_in_b,   ws.d_b}
                    };
                    if ((st = dispatch_shared_linears(ctx.codec, ws, ws.d_h_norm, B, H, gdn_in, 4u, stream, err_out)) != ORBIQ_OK ||
                        (st = ctx.ops.deltanet_prefill_chunked(
                            ws.d_qkv, ws.d_z, ws.d_a, ws.d_b,
                            ly.gdn_conv_w.ptr, ctx.kv_pool.gdn_conv_slot(ly.gdn_layer_idx, slot_idx),
                            ly.gdn_a_log.ptr, ly.gdn_dt_bias.ptr, ly.gdn_norm.ptr,
                            ctx.kv_pool.gdn_ssm_slot(ly.gdn_layer_idx, slot_idx),
                            ws.d_attn_out, B, stream, dc)) != ORBIQ_OK ||
                        (st = dispatch_linear(ctx.codec, ly.gdn_out, ws.d_attn_out, ws.d_tmp_h, B, stream, err_out)) != ORBIQ_OK ||
                        (st = ctx.ops.axpy(ws.d_h, ws.d_tmp_h, 1.0f, B * H, stream)) != ORBIQ_OK) {
                        return st;
                    }
                } else {
                    const cuda::AttentionConfig ac = make_backbone_attn_cfg(cfg, ly);
                    const cuda::DevicePtr kv_pages = ctx.kv_pool.kv_pages_layer(ly.kv_layer_idx);
                    const LinearProjTarget attn_qkv[3] = {
                        {&ly.attn_q, ws.d_qkv},
                        {&ly.attn_k, ws.d_k},
                        {&ly.attn_v, ws.d_v}
                    };
                    if ((st = dispatch_shared_linears(ctx.codec, ws, ws.d_h_norm, B, H, attn_qkv, 3u, stream, err_out)) != ORBIQ_OK ||
                        (st = ctx.ops.causal_flash_attn_prefill(
                            ws.d_qkv, ws.d_k, ws.d_v,
                            ly.attn_q_norm.valid() ? ly.attn_q_norm.ptr : 0ULL,
                            ly.attn_k_norm.valid() ? ly.attn_k_norm.ptr : 0ULL,
                            kv_pages, bt_slot, chunk_start, B, ws.d_attn_out, stream, ac)) != ORBIQ_OK ||
                        (st = dispatch_linear(ctx.codec, ly.attn_o, ws.d_attn_out, ws.d_tmp_h, B, stream, err_out)) != ORBIQ_OK ||
                        (st = ctx.ops.axpy(ws.d_h, ws.d_tmp_h, 1.0f, B * H, stream)) != ORBIQ_OK) {
                        return st;
                    }
                }

                if ((st = run_moe_block(ctx, L, B, 0ULL, false, stream, err_out)) != ORBIQ_OK) return st;
            }

            if ((st = ctx.ops.zero_centered_rmsnorm(
                    ws.d_h, w.final_norm().ptr, ws.d_h_final, B, H, eps, stream, zc, w.final_norm().is_f32)) != ORBIQ_OK ||
                (st = ctx.driver.memcpy_dtod_async(
                    ws.d_last_h_final,
                    ws.d_h_final + static_cast<size_t>(B - 1u) * H * sizeof(float),
                    static_cast<size_t>(H) * sizeof(float), stream)) != ORBIQ_OK ||
                (st = ctx.kv_pool.set_slot_seq_len(slot_idx, chunk_start + B, stream)) != ORBIQ_OK) {
                return st;
            }
        }

        // Batched MTP teacher-forcing (skipped automatically when `run_mtp_teacher_forcing == false`, e.g., pure-text eval)
        if (run_mtp_teacher_forcing && !w.mtp_layers().empty()) {
            uint32_t n_mtp = B;
            if (chunk_start + n_mtp == end_row && !run_mtp_for_end_row) --n_mtp;
            if (chunk_start + n_mtp >= pm_rows) {
                n_mtp = (pm_rows > chunk_start + 1u) ? (pm_rows - 1u - chunk_start) : 0u;
            }
            if (n_mtp > 0u) {
                if ((st = run_mtp_prefill_chunk(ctx, slot_idx, chunk_start, n_mtp, pm_data, pm_cols, stream, err_out)) != ORBIQ_OK) {
                    return st;
                }
            }
        }

        // In `uva_zero_sync_mode`, read back this prefill chunk's device-logged top-k IDs
        // ONCE per chunk (zero per-layer sync!) to populate frequency counts & cache stats.
        const bool collect_prefill_freq =
            (ctx.uva_zero_sync_mode && !ctx.all_experts_resident && ctx.expert_freq_acc != nullptr);
        if (collect_prefill_freq) {
            const uint32_t n_layers = (ctx.max_layers > 0u && ctx.max_layers < cfg.num_layers)
                ? ctx.max_layers : cfg.num_layers;
            const size_t n_ids = static_cast<size_t>(n_layers) * B * cfg.top_k;
            const cuda::DevicePtr src_log = (B == 1u) ? ws.d_step_topk_log : ws.d_prefill_topk_log;
            void* dst_h = (B == 1u) ? ws.h_step_topk_pinned.host_ptr() : ws.h_prefill_topk_pinned.host_ptr();
            if ((st = ctx.driver.memcpy_dtoh_async(dst_h, src_log, n_ids * sizeof(int32_t), stream)) != ORBIQ_OK ||
                (st = ctx.driver.stream_synchronize(stream)) != ORBIQ_OK) {
                return st;
            }
            const int32_t* ids = static_cast<const int32_t*>(dst_h);
            const uint32_t E = cfg.num_experts;
            const uint32_t K = cfg.top_k;
            for (uint32_t L = 0u; L < n_layers; ++L) {
                if (!w.layers()[L].has_routed_moe) continue;
                const size_t base = static_cast<size_t>(L) * B * K;
                for (size_t j = 0u; j < static_cast<size_t>(B) * K; ++j) {
                    const int32_t eid = ids[base + j];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
                        const size_t fi = static_cast<size_t>(L) * E + static_cast<uint32_t>(eid);
                        if (fi < ctx.expert_freq_acc->size()) ++(*ctx.expert_freq_acc)[fi];
                        (void)ctx.expert_cache.record_external_access(L, static_cast<uint32_t>(eid));
                    }
                }
            }
        }
        chunk_start += B;
    }

    return ORBIQ_OK;
}

} // namespace orbiq::models::drama3
