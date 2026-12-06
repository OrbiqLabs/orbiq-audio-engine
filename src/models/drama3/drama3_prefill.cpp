#include "models/drama3/drama3_prefill.h"

#include "models/drama3/drama3_mtp.h"

#include <algorithm>
#include <chrono>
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
    cuda::StreamHandle stream,
    std::string*       err_out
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

    const bool prof_on = (ctx.prof != nullptr && ctx.prof->enabled && B == 1u);
    auto prof_ts = [&]() -> std::chrono::steady_clock::time_point {
        if (prof_on) (void)ctx.driver.stream_synchronize(stream);
        return std::chrono::steady_clock::now();
    };

    // 1. Post-attention RMSNorm + Router GEMV/GEMM + Top-K softmax
    const auto tp0 = prof_ts();
    orbiq_status_t st = ctx.ops.zero_centered_rmsnorm(
        ws.d_h, ly.post_norm.ptr, ws.d_h_norm, B, H, eps, stream, zc, ly.post_norm.is_f32);
    if (st != ORBIQ_OK) return st;

    if (ly.has_routed_moe) {
        if ((st = dispatch_linear(ctx.codec, ly.moe_router, ws.d_h_norm, ws.d_router_logits, B, stream, err_out)) != ORBIQ_OK ||
            (st = ctx.ops.router_softmax_topk(ws.d_router_logits, ws.d_topk_ids, ws.d_topk_w,
                                              B, E, K, cfg.norm_topk_prob, stream)) != ORBIQ_OK) {
            return st;
        }
    }

    // 2. On Tier H:
    //    - In `uva_zero_sync_mode`: all 10,240 entries of `d_layer_table` are pre-bound
    //      (hot experts -> VRAM slab, cold experts -> pre-tiled UVA). Zero per-layer host sync!
    //      We simply append `d_topk_ids` to a tiny device log (`d_step_topk_log` / `d_prefill_topk_log`),
    //      making the entire 40-layer backbone 100% CUDA-Graph capturable even on 6 GB GPUs!
    //    - In Staging DMA fallback mode: read `B * K` top-k IDs and overlap async H2D + repack
    //      on `copy_stream` behind `shared_expert` + input RHT on `compute_stream`.
    runtime::LayerMissPlan miss_plan{};
    if (ly.has_routed_moe && !ctx.all_experts_resident) {
        if (ctx.uva_zero_sync_mode) {
            const size_t ids_bytes = static_cast<size_t>(B) * K * sizeof(int32_t);
            const cuda::DevicePtr log_dst = (B == 1u)
                ? (ws.d_step_topk_log + static_cast<size_t>(L) * K * sizeof(int32_t))
                : (ws.d_prefill_topk_log + static_cast<size_t>(L) * B * K * sizeof(int32_t));
            st = ctx.driver.memcpy_dtod_async(log_dst, ws.d_topk_ids, ids_bytes, stream);
            if (st != ORBIQ_OK) return st;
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

    // 3. Shared Expert (overlapped with Tier H miss DMA on `copy_stream`!)
    const bool share_u6_rot =
        (ly.moe_shared_w1.is_u6_b256() && ly.moe_shared_w3.is_u6_b256() &&
         ly.moe_shared_w1.rht_seed == ly.moe_shared_w3.rht_seed &&
         ly.moe_shared_w1.rht_mode == ly.moe_shared_w3.rht_mode);

    const bool share_i8_rot =
        (ly.moe_shared_w1.is_i8_b256() && ly.moe_shared_w3.is_i8_b256() &&
         ly.moe_shared_w1.rht_seed == ly.moe_shared_w3.rht_seed &&
         ly.moe_shared_w1.rht_mode == ly.moe_shared_w3.rht_mode);

    const bool share_q4_rot =
        (ly.moe_shared_w1.unpack_mode == DenseUnpackMode::None &&
         ly.moe_shared_w3.unpack_mode == DenseUnpackMode::None &&
         ly.moe_shared_w1.codec_id == OMOE_CODEC_Q4_KWT_L16 &&
         ly.moe_shared_w3.codec_id == OMOE_CODEC_Q4_KWT_L16 &&
         ly.moe_shared_w1.rht_seed == ly.moe_shared_w3.rht_seed &&
         ly.moe_shared_w1.rht_mode == ly.moe_shared_w3.rht_mode &&
         ly.moe_shared_w1.rht_mode != OMOE_RHT_NONE && ly.moe_shared_w1.rht_seed != 0ULL);

    if (share_u6_rot) {
        st = ctx.codec.rht256_quant_i8(ws.d_h_norm, ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum,
                                       B, H, ly.moe_shared_w1.rht_seed, ly.moe_shared_w1.rht_mode, stream);
        if (st != ORBIQ_OK) return st;
        if (B == 1u) {
            if ((st = ctx.codec.dense_gemv_prerot_u6(ly.moe_shared_w1.w_tiles, ly.moe_shared_w1.scales,
                                                     ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, ws.d_shared_g,
                                                     ly.moe_shared_w1.M, H, stream)) != ORBIQ_OK ||
                (st = ctx.codec.dense_gemv_prerot_u6(ly.moe_shared_w3.w_tiles, ly.moe_shared_w3.scales,
                                                     ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, ws.d_shared_u,
                                                     ly.moe_shared_w3.M, H, stream)) != ORBIQ_OK) {
                return st;
            }
        } else {
            if ((st = ctx.codec.dense_gemm_prerot_u6(ly.moe_shared_w1.w_tiles, ly.moe_shared_w1.scales,
                                                     ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, ws.d_shared_g,
                                                     B, ly.moe_shared_w1.M, H, stream)) != ORBIQ_OK ||
                (st = ctx.codec.dense_gemm_prerot_u6(ly.moe_shared_w3.w_tiles, ly.moe_shared_w3.scales,
                                                     ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum, ws.d_shared_u,
                                                     B, ly.moe_shared_w3.M, H, stream)) != ORBIQ_OK) {
                return st;
            }
        }
    } else if (share_i8_rot) {
        st = ctx.codec.rht256_quant_i8(ws.d_h_norm, ws.d_moe_x_i8, ws.d_moe_x_sc, 0ULL,
                                       B, H, ly.moe_shared_w1.rht_seed, ly.moe_shared_w1.rht_mode, stream);
        if (st != ORBIQ_OK) return st;
        if (B == 1u) {
            if ((st = ctx.codec.dense_gemv_prerot_i8(ly.moe_shared_w1.w_tiles, ly.moe_shared_w1.scales,
                                                     ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_shared_g,
                                                     ly.moe_shared_w1.M, H, stream)) != ORBIQ_OK ||
                (st = ctx.codec.dense_gemv_prerot_i8(ly.moe_shared_w3.w_tiles, ly.moe_shared_w3.scales,
                                                     ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_shared_u,
                                                     ly.moe_shared_w3.M, H, stream)) != ORBIQ_OK) {
                return st;
            }
        } else {
            if ((st = ctx.codec.dense_gemm_prerot_i8(ly.moe_shared_w1.w_tiles, ly.moe_shared_w1.scales,
                                                     ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_shared_g,
                                                     B, ly.moe_shared_w1.M, H, stream)) != ORBIQ_OK ||
                (st = ctx.codec.dense_gemm_prerot_i8(ly.moe_shared_w3.w_tiles, ly.moe_shared_w3.scales,
                                                     ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_shared_u,
                                                     B, ly.moe_shared_w3.M, H, stream)) != ORBIQ_OK) {
                return st;
            }
        }
    } else if (share_q4_rot) {
        st = ctx.codec.rht_forward(ws.d_h_norm, ws.d_moe_x_f32, B, H,
                                   ly.moe_shared_w1.rht_seed, ly.moe_shared_w1.rht_mode, stream);
        if (st != ORBIQ_OK) return st;
        if (B == 1u) {
            if ((st = ctx.codec.dense_gemv_prerot_q4(ly.moe_shared_w1.w_tiles, ly.moe_shared_w1.scales,
                                                     ly.moe_shared_w1.lut, ws.d_moe_x_f32, ws.d_shared_g,
                                                     ly.moe_shared_w1.M, H, stream)) != ORBIQ_OK ||
                (st = ctx.codec.dense_gemv_prerot_q4(ly.moe_shared_w3.w_tiles, ly.moe_shared_w3.scales,
                                                     ly.moe_shared_w3.lut, ws.d_moe_x_f32, ws.d_shared_u,
                                                     ly.moe_shared_w3.M, H, stream)) != ORBIQ_OK) {
                return st;
            }
        } else {
            if ((st = ctx.codec.dense_gemm_prerot_q4(ly.moe_shared_w1.w_tiles, ly.moe_shared_w1.scales,
                                                     ly.moe_shared_w1.lut, ws.d_moe_x_f32, ws.d_shared_g,
                                                     B, ly.moe_shared_w1.M, H, stream)) != ORBIQ_OK ||
                (st = ctx.codec.dense_gemm_prerot_q4(ly.moe_shared_w3.w_tiles, ly.moe_shared_w3.scales,
                                                     ly.moe_shared_w3.lut, ws.d_moe_x_f32, ws.d_shared_u,
                                                     B, ly.moe_shared_w3.M, H, stream)) != ORBIQ_OK) {
                return st;
            }
        }
    } else {
        if ((st = dispatch_linear(ctx.codec, ly.moe_shared_w1, ws.d_h_norm, ws.d_shared_g, B, stream, err_out)) != ORBIQ_OK ||
            (st = dispatch_linear(ctx.codec, ly.moe_shared_w3, ws.d_h_norm, ws.d_shared_u, B, stream, err_out)) != ORBIQ_OK) {
            return st;
        }
    }

    if ((st = ctx.ops.silu_mul(ws.d_shared_g, ws.d_shared_u, ws.d_shared_act, B * ly.moe_shared_w1.M, stream)) != ORBIQ_OK ||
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

    if (!ly.has_routed_moe) return ORBIQ_OK;

    // 4. Prepare routed MoE input activations (still overlapped with Tier H miss DMA!)
    const bool routed_is_q4 = (ly.routed_codec == OMOE_CODEC_Q4_KWT_L16);
    cuda::DevicePtr x_data = 0ULL, x_sc = 0ULL, x_sum = 0ULL;
    if (routed_is_q4) {
        st = ctx.codec.rht_forward(ws.d_h_norm, ws.d_moe_x_f32, B, H,
                                   ly.routed_in_seed, ly.routed_rht_mode, stream);
        if (st != ORBIQ_OK) return st;
        x_data = ws.d_moe_x_f32;
    } else {
        st = ctx.codec.rht256_quant_i8(ws.d_h_norm, ws.d_moe_x_i8, ws.d_moe_x_sc, ws.d_moe_x_sum,
                                       B, H, ly.routed_in_seed, ly.routed_rht_mode, stream);
        if (st != ORBIQ_OK) return st;
        x_data = ws.d_moe_x_i8;
        x_sc   = ws.d_moe_x_sc;
        x_sum  = ws.d_moe_x_sum;
    }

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
            B, K, inter, H, ly.routed_lut, stream, E)) != ORBIQ_OK ||
        (st = ctx.codec.rht_moe_down_prep_dev(
            ly.routed_codec, layer_tbl, ws.d_topk_ids, ws.d_moe_h_f32,
            ws.d_moe_h_data, routed_is_q4 ? 0ULL : ws.d_moe_h_sc, routed_is_q4 ? 0ULL : ws.d_moe_h_sum,
            B, K, inter, ly.routed_down_seed, ly.routed_rht_mode, stream, E)) != ORBIQ_OK ||
        (st = ctx.codec.moe_down_reduce_dev(
            ly.routed_codec, layer_tbl, ws.d_topk_ids, ws.d_topk_w,
            ws.d_moe_h_data, routed_is_q4 ? 0ULL : ws.d_moe_h_sc, routed_is_q4 ? 0ULL : ws.d_moe_h_sum,
            ws.d_tmp_h, B, K, H, inter, ly.routed_lut, stream, E)) != ORBIQ_OK ||
        (st = ctx.ops.axpy(ws.d_h, ws.d_tmp_h, 1.0f, B * H, stream)) != ORBIQ_OK) {
        if (err_out && err_out->empty()) *err_out = ctx.codec.last_error();
        return st;
    }
    const auto tp3 = prof_ts();
    if (prof_on) ctx.prof->routed_moe_ms += std::chrono::duration<double, std::milli>(tp3 - tp2).count();

    return ORBIQ_OK;
}

} // namespace

// =============================================================================
// Drama3Workspace
// =============================================================================

void Drama3Workspace::reset() noexcept {
    topk_ready_ev.destroy();
    h_topk_ids_pinned.free();
    h_step_topk_pinned.free();
    h_prefill_topk_pinned.free();
    h_sem_token_pinned.free();
    h_mtp_codes_pinned.free();
    slab.free();
    h_in_rows.clear();
    h_unseen_rows.clear();
    h_mtp_emb_rows.clear();
    scratch_req_experts.clear();
    max_chunk = 0u;
    H         = 0u;
    K_topk    = 0u;
}

orbiq_status_t Drama3Workspace::init(
    const cuda::CudaDriver& driver,
    const Drama3Config&     cfg,
    uint32_t                chunk_cap,
    std::string*            err_out
) {
    reset();
    if (!driver.is_open() || chunk_cap == 0u) {
        set_err(err_out, "Drama3Workspace::init invalid arguments");
        return ORBIQ_ERR_INVALID_ARG;
    }
    max_chunk = chunk_cap;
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
    const uint32_t n_b256_h    = std::max<uint32_t>(1u, H / 256u);
    const uint32_t n_b256_m    = std::max<uint32_t>(1u, moe_inter / 256u);
    const size_t   B           = static_cast<size_t>(chunk_cap);
    const size_t   BK          = B * K_topk;
    const uint32_t mtp_emb_cap = std::max<uint32_t>(chunk_cap, 16u);

    size_t total = 0u;
    auto add_sz = [&](size_t bytes) -> size_t {
        const size_t off = total;
        total += align_up_256(bytes);
        return off;
    };

    const size_t off_h          = add_sz(B * H * 4u);
    const size_t off_h_norm     = add_sz(B * H * 4u);
    const size_t off_h_final    = add_sz(B * H * 4u);
    const size_t off_last_hf    = add_sz(static_cast<size_t>(H) * 4u);
    const size_t off_tmp_h      = add_sz(B * H * 4u);

    const size_t off_qkv        = add_sz(B * max_qkv_dim * 4u);
    const size_t off_z          = add_sz(B * max_y_dim * 4u);
    const size_t off_k          = add_sz(B * max_kv_dim * 4u);
    const size_t off_v          = add_sz(B * max_kv_dim * 4u);
    const size_t off_a          = add_sz(B * n_v * 4u);
    const size_t off_b          = add_sz(B * n_v * 4u);
    const size_t off_attn_out   = add_sz(B * max_y_dim * 4u);

    const size_t off_rlog       = add_sz(B * E * 4u);
    const size_t off_tids       = add_sz(BK * 4u);
    const size_t off_tw         = add_sz(BK * 4u);

    const size_t off_sh_g       = add_sz(B * sh_inter * 4u);
    const size_t off_sh_u       = add_sz(B * sh_inter * 4u);
    const size_t off_sh_a       = add_sz(B * sh_inter * 4u);

    const size_t off_mx_f32     = add_sz(B * H * 4u);
    const size_t off_mx_i8      = add_sz(B * H);
    const size_t off_mx_sc      = add_sz(B * n_b256_h * 4u);
    const size_t off_mx_sum     = add_sz(B * n_b256_h * 4u);
    const size_t off_mh_f32     = add_sz(BK * moe_inter * 4u);
    const size_t off_mh_data    = add_sz(BK * moe_inter * 4u);
    const size_t off_mh_sc      = add_sz(BK * n_b256_m * 4u);
    const size_t off_mh_sum     = add_sz(BK * n_b256_m * 4u);

    const size_t off_mtp_eh     = add_sz(B * 2u * H * 4u);
    const size_t off_mtp_ha     = add_sz(B * H * 4u);
    const size_t off_mtp_hb     = add_sz(B * H * 4u);
    const size_t off_mtp_un     = add_sz(B * H * 4u);
    const size_t off_mtp_emb    = add_sz(static_cast<size_t>(mtp_emb_cap) * H * 2u);
    const size_t off_mtp_g      = add_sz(B * mtp_inter * 4u);
    const size_t off_mtp_u      = add_sz(B * mtp_inter * 4u);
    const size_t off_mtp_a      = add_sz(B * mtp_inter * 4u);

    const size_t off_sem_log    = add_sz(static_cast<size_t>(sem_rows) * 4u);
    const size_t off_mtp_log    = add_sz(static_cast<size_t>(res_vocab) * 4u);
    const size_t off_mtp_codes  = add_sz(16u * 4u);
    const size_t off_sem_tok    = add_sz(4u);
    const size_t off_ras_ring   = add_sz(64u * 4u);
    const size_t off_ras_len    = add_sz(4u);
    const size_t off_sem_rng    = add_sz(8u);
    const size_t off_mtp_rng    = add_sz(8u);
    const size_t off_slot_id    = add_sz(4u);
    const size_t step_log_elems    = static_cast<size_t>(std::max<uint32_t>(cfg.num_layers, 1u)) * K_topk;
    const size_t prefill_log_elems = step_log_elems * B;
    const size_t off_step_topk     = add_sz(step_log_elems * sizeof(int32_t));
    const size_t off_prefill_topk  = add_sz(prefill_log_elems * sizeof(int32_t));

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
    d_topk_ids      = base + off_tids;
    d_topk_w        = base + off_tw;

    d_shared_g      = base + off_sh_g;
    d_shared_u      = base + off_sh_u;
    d_shared_act    = base + off_sh_a;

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

    d_sem_logits    = base + off_sem_log;
    d_mtp_logits    = base + off_mtp_log;
    d_mtp_codes     = base + off_mtp_codes;
    d_sem_token     = base + off_sem_tok;
    d_ras_ring      = base + off_ras_ring;
    d_ras_hist_len  = base + off_ras_len;
    d_sem_rng          = base + off_sem_rng;
    d_mtp_rng          = base + off_mtp_rng;
    d_slot_id_buf      = base + off_slot_id;
    d_step_topk_log    = base + off_step_topk;
    d_prefill_topk_log = base + off_prefill_topk;

    if ((st = h_topk_ids_pinned.allocate(driver, BK * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_step_topk_pinned.allocate(driver, step_log_elems * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_prefill_topk_pinned.allocate(driver, prefill_log_elems * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_sem_token_pinned.allocate(driver, sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = h_mtp_codes_pinned.allocate(driver, 16u * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
        (st = topk_ready_ev.create(driver, cuda::kCuEventDisableTiming)) != ORBIQ_OK) {
        set_err(err_out, "Drama3Workspace: failed allocating pinned host staging or event");
        reset();
        return st;
    }

    h_in_rows.assign(B * H, 0.0f);
    h_unseen_rows.assign(B * H, 0.0f);
    h_mtp_emb_rows.assign(static_cast<size_t>(mtp_emb_cap) * H, 0u);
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
    if (w.is_u6_b256()) {
        st = (B == 1u)
            ? codec.dense_gemv_u6_b256(w.w_tiles, w.scales, x_f32, y_f32, w.M, w.K, w.rht_seed, w.rht_mode, stream)
            : codec.dense_gemm_u6_b256(w.w_tiles, w.scales, x_f32, y_f32, B, w.M, w.K, w.rht_seed, w.rht_mode, stream);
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

orbiq_status_t run_backbone_decode_step(
    Drama3ExecContext& ctx,
    uint32_t           slot_idx,
    cuda::DevicePtr    d_seq_len_slot,
    cuda::StreamHandle stream,
    std::string*       err_out
) {
    const Drama3Config&  cfg = ctx.cfg;
    const Drama3Weights& w   = ctx.weights;
    Drama3Workspace&     ws  = ctx.ws;
    const uint32_t       H   = cfg.hidden_size;
    const float          eps = cfg.rms_norm_eps;
    const bool           zc  = cfg.zero_centered_rmsnorm;

    const cuda::DevicePtr bt_slot   = ctx.kv_pool.device_block_table_slot(slot_idx);
    const uint32_t        max_pages = ctx.kv_pool.max_pages_per_seq();

    const uint32_t n_layers = (ctx.max_layers > 0u && ctx.max_layers < cfg.num_layers)
        ? ctx.max_layers : cfg.num_layers;
    const bool prof_on = (ctx.prof != nullptr && ctx.prof->enabled);
    for (uint32_t L = 0u; L < n_layers; ++L) {
        const Drama3BackboneLayer& ly = w.layers()[L];
        if (prof_on) (void)ctx.driver.stream_synchronize(stream);
        const auto ta0 = std::chrono::steady_clock::now();
        orbiq_status_t st = ctx.ops.zero_centered_rmsnorm(
            ws.d_h, ly.input_norm.ptr, ws.d_h_norm, 1u, H, eps, stream, zc, ly.input_norm.is_f32);
        if (st != ORBIQ_OK) return st;

        if (!ly.is_full_attn) {
            const cuda::DeltaNetConfig dc = make_gdn_cfg(cfg, ly);
            if ((st = dispatch_linear(ctx.codec, ly.gdn_in_qkv, ws.d_h_norm, ws.d_qkv, 1u, stream, err_out)) != ORBIQ_OK ||
                (st = dispatch_linear(ctx.codec, ly.gdn_in_z,   ws.d_h_norm, ws.d_z,   1u, stream, err_out)) != ORBIQ_OK ||
                (st = dispatch_linear(ctx.codec, ly.gdn_in_a,   ws.d_h_norm, ws.d_a,   1u, stream, err_out)) != ORBIQ_OK ||
                (st = dispatch_linear(ctx.codec, ly.gdn_in_b,   ws.d_h_norm, ws.d_b,   1u, stream, err_out)) != ORBIQ_OK ||
                (st = ctx.ops.deltanet_step(
                    ws.d_qkv, ws.d_z, ws.d_a, ws.d_b,
                    ly.gdn_conv_w.ptr, ctx.kv_pool.gdn_conv_slot(ly.gdn_layer_idx, slot_idx),
                    ly.gdn_a_log.ptr, ly.gdn_dt_bias.ptr, ly.gdn_norm.ptr,
                    ctx.kv_pool.gdn_ssm_slot(ly.gdn_layer_idx, slot_idx),
                    ws.d_attn_out, 1u, stream, dc, 0ULL)) != ORBIQ_OK ||
                (st = dispatch_linear(ctx.codec, ly.gdn_out, ws.d_attn_out, ws.d_tmp_h, 1u, stream, err_out)) != ORBIQ_OK ||
                (st = ctx.ops.axpy(ws.d_h, ws.d_tmp_h, 1.0f, H, stream)) != ORBIQ_OK) {
                return st;
            }
        } else {
            const cuda::AttentionConfig ac = make_backbone_attn_cfg(cfg, ly);
            const cuda::DevicePtr kv_pages = ctx.kv_pool.kv_pages_layer(ly.kv_layer_idx);
            if ((st = dispatch_linear(ctx.codec, ly.attn_q, ws.d_h_norm, ws.d_qkv, 1u, stream, err_out)) != ORBIQ_OK ||
                (st = dispatch_linear(ctx.codec, ly.attn_k, ws.d_h_norm, ws.d_k,   1u, stream, err_out)) != ORBIQ_OK ||
                (st = dispatch_linear(ctx.codec, ly.attn_v, ws.d_h_norm, ws.d_v,   1u, stream, err_out)) != ORBIQ_OK ||
                (st = ctx.ops.paged_gqa_decode(
                    ws.d_qkv, ws.d_k, ws.d_v,
                    ly.attn_q_norm.valid() ? ly.attn_q_norm.ptr : 0ULL,
                    ly.attn_k_norm.valid() ? ly.attn_k_norm.ptr : 0ULL,
                    kv_pages, bt_slot, max_pages, d_seq_len_slot, ws.d_attn_out, 1u, stream, ac)) != ORBIQ_OK ||
                (st = dispatch_linear(ctx.codec, ly.attn_o, ws.d_attn_out, ws.d_tmp_h, 1u, stream, err_out)) != ORBIQ_OK ||
                (st = ctx.ops.axpy(ws.d_h, ws.d_tmp_h, 1.0f, H, stream)) != ORBIQ_OK) {
                return st;
            }
        }
        if (prof_on) {
            (void)ctx.driver.stream_synchronize(stream);
            ctx.prof->attn_gdn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
        }

        if ((st = run_moe_block(ctx, L, 1u, stream, err_out)) != ORBIQ_OK) return st;
    }

    return ctx.ops.zero_centered_rmsnorm(
        ws.d_h, w.final_norm().ptr, ws.d_last_h_final, 1u, H, eps, stream, zc, w.final_norm().is_f32);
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
                    if ((st = dispatch_linear(ctx.codec, ly.gdn_in_qkv, ws.d_h_norm, ws.d_qkv, B, stream, err_out)) != ORBIQ_OK ||
                        (st = dispatch_linear(ctx.codec, ly.gdn_in_z,   ws.d_h_norm, ws.d_z,   B, stream, err_out)) != ORBIQ_OK ||
                        (st = dispatch_linear(ctx.codec, ly.gdn_in_a,   ws.d_h_norm, ws.d_a,   B, stream, err_out)) != ORBIQ_OK ||
                        (st = dispatch_linear(ctx.codec, ly.gdn_in_b,   ws.d_h_norm, ws.d_b,   B, stream, err_out)) != ORBIQ_OK ||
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
                    if ((st = dispatch_linear(ctx.codec, ly.attn_q, ws.d_h_norm, ws.d_qkv, B, stream, err_out)) != ORBIQ_OK ||
                        (st = dispatch_linear(ctx.codec, ly.attn_k, ws.d_h_norm, ws.d_k,   B, stream, err_out)) != ORBIQ_OK ||
                        (st = dispatch_linear(ctx.codec, ly.attn_v, ws.d_h_norm, ws.d_v,   B, stream, err_out)) != ORBIQ_OK ||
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

                if ((st = run_moe_block(ctx, L, B, stream, err_out)) != ORBIQ_OK) return st;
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
        } else if (chunk_start + B < end_row) {
            // Synchronize stream before next chunk overwrites `ws.h_in_rows` on CPU
            if ((st = ctx.driver.stream_synchronize(stream)) != ORBIQ_OK) return st;
        }
        chunk_start += B;
    }

    return ORBIQ_OK;
}

} // namespace orbiq::models::drama3
