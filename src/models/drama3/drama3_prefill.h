#ifndef ORBIQ_MODELS_DRAMA3_DRAMA3_PREFILL_H
#define ORBIQ_MODELS_DRAMA3_DRAMA3_PREFILL_H

#include "backend/cuda/cuda_codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ops_dispatcher.h"
#include "models/drama3/drama3_config.h"
#include "models/drama3/drama3_loader.h"
#include "orbiq/engine.h"
#include "runtime/expert_lru_cache.h"
#include "runtime/kv_gdn_pool.h"
#include "runtime/pinned_dma.h"

#include <cstdint>
#include <string>
#include <vector>

namespace orbiq::models::drama3 {

// Pre-allocated bounded GPU + pinned-host scratch arena for zero-alloc decode & chunked prefill.
struct Drama3Workspace {
    uint32_t max_chunk          = 0u;
    uint32_t max_batch          = 0u;
    uint32_t H                  = 0u;
    uint32_t K_topk             = 0u;
    uint32_t res_vocab_cap      = 0u;
    uint32_t mtp_emb_cap        = 0u;
    uint32_t mtp_host_emb_slots = 0u;
    uint32_t mtp_code_stride    = 0u;

    cuda::DeviceBuffer slab;
    cuda::PinnedBuffer h_topk_ids_pinned;            // [max(max_chunk, max_batch) * top_k] int32
    cuda::PinnedBuffer h_step_topk_pinned;           // [num_layers * max_batch * top_k] int32
    cuda::PinnedBuffer h_prefill_topk_pinned;        // [num_layers * max_chunk * top_k] int32
    cuda::PinnedBuffer h_sem_token_pinned;           // [max_batch] int32
    cuda::PinnedBuffer h_mtp_codes_pinned;           // [max(16, (2 + n_res) * max_batch)] int32
    cuda::PinnedBuffer h_slot_ids_pinned;            // [max_batch] int32
    cuda::PinnedBuffer h_decode_seq_lens_pinned;     // [max_batch] int32
    cuda::PinnedBuffer h_mtp_seq_lens_pinned;        // [max_batch] int32
    cuda::PinnedBuffer h_mtp_sample_slot_ids_pinned; // [max_batch] int32
    cuda::PinnedBuffer h_sem_params_pinned;          // [max_batch] DeviceSampleParams
    cuda::PinnedBuffer h_mtp_params_pinned;          // [max_batch] DeviceSampleParams

    // Host staging buffers (pre-sized once at load)
    std::vector<float>    h_in_rows;         // [max_chunk * H]
    std::vector<float>    h_unseen_rows;     // [max_chunk * H]
    std::vector<uint16_t> h_mtp_emb_rows;    // [mtp_host_emb_slots * mtp_emb_cap * H]
    std::vector<int32_t>  h_mtp_codes_stage; // [(1 + n_res) * mtp_code_stride]
    std::vector<uint32_t> scratch_req_experts;

    // Sub-allocated device pointers inside `slab` (256-byte aligned)
    cuda::DevicePtr d_h             = 0ULL; // [max_chunk, H] f32
    cuda::DevicePtr d_h_norm        = 0ULL; // [max_chunk, H] f32
    cuda::DevicePtr d_h_final       = 0ULL; // [max_chunk, H] f32
    cuda::DevicePtr d_last_h_final  = 0ULL; // [H] f32 (final row of last chunk)
    cuda::DevicePtr d_tmp_h         = 0ULL; // [max_chunk, H] f32

    cuda::DevicePtr d_qkv           = 0ULL; // [max_chunk, max_qkv_dim] f32
    cuda::DevicePtr d_z             = 0ULL; // [max_chunk, max_y_dim] f32
    cuda::DevicePtr d_k             = 0ULL; // [max_chunk, max_kv_dim] f32
    cuda::DevicePtr d_v             = 0ULL; // [max_chunk, max_kv_dim] f32
    cuda::DevicePtr d_a             = 0ULL; // [max_chunk, n_v] f32
    cuda::DevicePtr d_b             = 0ULL; // [max_chunk, n_v] f32
    cuda::DevicePtr d_attn_out      = 0ULL; // [max_chunk, max_y_dim] f32

    cuda::DevicePtr d_router_logits    = 0ULL; // [max_chunk, num_experts] f32
    cuda::DevicePtr d_topk_ids         = 0ULL; // [max_chunk, top_k] i32
    cuda::DevicePtr d_topk_w           = 0ULL; // [max_chunk, top_k] f32

    cuda::DevicePtr d_shared_g      = 0ULL; // [max_chunk, sh_inter] f32
    cuda::DevicePtr d_shared_u      = 0ULL; // [max_chunk, sh_inter] f32
    cuda::DevicePtr d_shared_act    = 0ULL; // [max_chunk, sh_inter] f32
    cuda::DevicePtr d_shared_tmp_h  = 0ULL; // [H] f32 (overlapped shared_expert stream output)
    cuda::DevicePtr d_sh_x_i8       = 0ULL; // [H] i8 (shared_stream RHT quant scratch)
    cuda::DevicePtr d_sh_x_sc       = 0ULL; // [H/256] f32
    cuda::DevicePtr d_sh_x_sum      = 0ULL; // [H/256] i32
    cuda::DevicePtr d_sh_act_i8     = 0ULL; // [sh_inter] i8
    cuda::DevicePtr d_sh_act_sc     = 0ULL; // [sh_inter/256] f32
    cuda::DevicePtr d_sh_act_sum    = 0ULL; // [sh_inter/256] i32

    cuda::DevicePtr d_moe_x_f32     = 0ULL; // [max_chunk, H] f32 (Q4 rot / shared reuse)
    cuda::DevicePtr d_moe_x_i8      = 0ULL; // [max_chunk, H] i8
    cuda::DevicePtr d_moe_x_sc      = 0ULL; // [max_chunk, H/256] f32
    cuda::DevicePtr d_moe_x_sum     = 0ULL; // [max_chunk, H/256] i32
    cuda::DevicePtr d_moe_h_f32     = 0ULL; // [max_chunk * top_k, moe_inter] f32
    cuda::DevicePtr d_moe_h_data    = 0ULL; // [max_chunk * top_k, moe_inter] f32 or i8
    cuda::DevicePtr d_moe_h_sc      = 0ULL; // [max_chunk * top_k, moe_inter/256] f32
    cuda::DevicePtr d_moe_h_sum     = 0ULL; // [max_chunk * top_k, moe_inter/256] i32

    cuda::DevicePtr d_mtp_eh_cat    = 0ULL; // [max_chunk, 2 * H] f32
    cuda::DevicePtr d_mtp_h_a       = 0ULL; // [max_chunk, H] f32
    cuda::DevicePtr d_mtp_h_b       = 0ULL; // [max_chunk, H] f32
    cuda::DevicePtr d_mtp_unseen    = 0ULL; // [max_chunk, H] f32
    cuda::DevicePtr d_mtp_emb_rows  = 0ULL; // [max_chunk, H] u16
    cuda::DevicePtr d_mtp_g         = 0ULL; // [max_chunk, mtp_inter] f32
    cuda::DevicePtr d_mtp_u         = 0ULL; // [max_chunk, mtp_inter] f32
    cuda::DevicePtr d_mtp_act       = 0ULL; // [max_chunk, mtp_inter] f32

    cuda::DevicePtr d_sem_logits          = 0ULL; // [max_batch, sem_head_rows] f32
    cuda::DevicePtr d_mtp_logits          = 0ULL; // [max_batch, res_vocab] f32
    cuda::DevicePtr d_mtp_codes           = 0ULL; // [max(16 * max_batch, (2 + n_res) * mtp_emb_cap)] i32
    cuda::DevicePtr d_sem_token           = 0ULL; // [max_batch] i32
    cuda::DevicePtr d_ras_ring            = 0ULL; // [max_batch * 64] i32
    cuda::DevicePtr d_ras_hist_len        = 0ULL; // [max_batch] i32
    cuda::DevicePtr d_sem_rng             = 0ULL; // [max_batch] u64
    cuda::DevicePtr d_mtp_rng             = 0ULL; // [max_batch] u64
    cuda::DevicePtr d_slot_id_buf         = 0ULL; // [max_batch] i32 (alias of d_slot_ids)
    cuda::DevicePtr d_slot_ids            = 0ULL; // [max_batch] i32
    cuda::DevicePtr d_decode_seq_lens     = 0ULL; // [max_batch] i32
    cuda::DevicePtr d_mtp_seq_lens        = 0ULL; // [max_batch] i32
    cuda::DevicePtr d_mtp_sample_slot_ids = 0ULL; // [max_batch] i32
    cuda::DevicePtr d_sem_params          = 0ULL; // [max_batch] DeviceSampleParams
    cuda::DevicePtr d_mtp_params          = 0ULL; // [max_batch] DeviceSampleParams
    cuda::DevicePtr d_step_topk_log       = 0ULL; // [num_layers * max_batch * top_k] i32 (0-sync decode log)
    cuda::DevicePtr d_prefill_topk_log    = 0ULL; // [num_layers * max_chunk * top_k] i32
    cuda::DevicePtr d_sg_pkt              = 0ULL; // [64 i32 hdr + step_topk_log] contiguous single-graph D2H packet

    bool               allow_overlap_shared = true;
    cuda::CudaStream   shared_stream;
    cuda::CudaEvent    moe_fork_ev;
    cuda::CudaEvent    shared_done_ev;
    cuda::CudaEvent    topk_ready_ev;

    orbiq_status_t init(
        const cuda::CudaDriver& driver,
        const Drama3Config&     cfg,
        uint32_t                chunk_cap      = 32u,
        std::string*            err_out        = nullptr,
        uint32_t                max_batch_size = 1u
    );
    void reset() noexcept;
    size_t vram_bytes() const noexcept { return slab.size(); }
};

struct Drama3ProfileStats {
    bool     enabled            = false;
    bool     no_sync_events     = false; // ORBIQ_GRAPH_PROFILE=1: GPU-side CudaEvents without mid-layer sync
    double   attn_gdn_ms        = 0.0;
    double   router_sync_dma_ms = 0.0;
    double   shared_exp_ms      = 0.0;
    double   routed_moe_ms      = 0.0;
    double   gdn_proj_ms        = 0.0;
    double   gdn_recur_ms       = 0.0;
    double   gdn_out_ms         = 0.0;
    double   attn_proj_ms       = 0.0;
    double   attn_gqa_ms        = 0.0;
    double   attn_out_ms        = 0.0;
    double   post_router_ms     = 0.0;
    double   moe_rht_in_ms      = 0.0;
    double   moe_gu_ms          = 0.0;
    double   moe_rht_dn_ms      = 0.0;
    double   moe_dn_ms          = 0.0;
    double   final_norm_ms      = 0.0;
    double   bb_eager_span_ms   = 0.0;
    double   mtp_graph_ms       = 0.0;
    double   sem_eager_ms       = 0.0;
    double   mtp_eh_ms          = 0.0;
    double   mtp_qkv_ms         = 0.0;
    double   mtp_gqa_ms         = 0.0;
    double   mtp_wo_ms          = 0.0;
    double   mtp_ffn_ms         = 0.0;
    double   mtp_head_ms        = 0.0;
    double   mtp_ras_ms         = 0.0;
    double   mtp_eager_span_ms  = 0.0;
    uint64_t ev_frames          = 0ULL;
    uint64_t mtp_ev_frames      = 0ULL;
    uint64_t mtp_sub_frames     = 0ULL;
    std::vector<cuda::CudaEvent> layer_evs;
    std::vector<cuda::CudaEvent> mtp_evs;
    cuda::CudaEvent              mtp_ev0;
    cuda::CudaEvent              mtp_ev1;
    std::vector<uint32_t>        expert_freq; // [num_layers * num_experts]
};

// Shared execution context passed into backbone & MTP helpers (non-owning references).
struct Drama3ExecContext {
    const Drama3Config&             cfg;
    const Drama3Weights&            weights;
    const cuda::CudaDriver&         driver;
    cuda::CudaCodecBackend&         codec;
    cuda::CudaOpsDispatcher&        ops;
    runtime::KvGdnPool&             kv_pool;
    runtime::PinnedExpertStore&     expert_store;
    runtime::ExpertLruCache&        expert_cache;
    runtime::AsyncExpertDma&        async_dma;
    Drama3Workspace&                ws;
    bool                            all_experts_resident = false;
    bool                            uva_zero_sync_mode   = false;
    uint32_t                        max_layers           = 0u; // 0 = all cfg.num_layers
    Drama3ProfileStats*             prof                 = nullptr;
    std::vector<uint32_t>*          expert_freq_acc      = nullptr; // optional [num_layers * num_experts]
};

// Dispatches a single linear weight (`B == 1` -> GEMV, `B > 1` -> GEMM).
orbiq_status_t dispatch_linear(
    cuda::CudaCodecBackend&   codec,
    const Drama3LinearWeight& w,
    cuda::DevicePtr           x_f32,
    cuda::DevicePtr           y_f32,
    uint32_t                  B,
    cuda::StreamHandle        stream,
    std::string*              err_out = nullptr
);

struct LinearProjTarget {
    const Drama3LinearWeight* w     = nullptr;
    cuda::DevicePtr           y_f32 = 0ULL;
};

// Dispatches multiple linear projections sharing the SAME input tensor `x_f32` ([B, K]),
// running shared RHT/quant passes once across compatible targets.
orbiq_status_t dispatch_shared_linears(
    cuda::CudaCodecBackend& codec,
    Drama3Workspace&        ws,
    cuda::DevicePtr         x_f32,
    uint32_t                B,
    uint32_t                K,
    const LinearProjTarget* targets,
    uint32_t                count,
    cuda::StreamHandle      stream,
    std::string*            err_out = nullptr
);

// Dispatches fused Gate(w1) + Up(w3) + SwiGLU activation into `act_out` when B == 1
// on U6_b256 / U4_b64, falling back cleanly to `dispatch_shared_linears + silu_mul`.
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
    std::string*              err_out = nullptr
);

// Runs a single backbone decode step (`B = 1`) at `pos` for `slot_idx`.
// Expects input hidden state already staged in `ws.d_h` and `kv_pool` pages + seq_len=`pos+1` ready.
// Produces final RMS-normalized hidden state in `ws.d_last_h_final` (`[H]` f32).
// When `ctx.all_experts_resident == true`, this entire call performs 0 host syncs (CUDA-Graph safe!).
orbiq_status_t run_backbone_decode_step(
    Drama3ExecContext& ctx,
    uint32_t           slot_idx,
    cuda::DevicePtr    d_seq_len_slot,
    cuda::StreamHandle stream,
    std::string*       err_out = nullptr
);

// Runs a batched backbone decode step (`B = batch_bucket` in `{1, 2, 4, 8}`) with sparse `d_slot_ids`.
// Dummy padded lanes (`d_slot_ids[b] < 0`) cleanly skip KV/GDN/MoE state updates.
// Expects `[B, H]` FP32 input hidden states staged in `ws.d_h` and writes `[B, H]` FP32
// final RMS-normalized hidden states into `ws.d_last_h_final`.
// When `ctx.all_experts_resident || ctx.uva_zero_sync_mode`, performs 0 host syncs (CUDA-Graph safe!).
orbiq_status_t run_backbone_decode_step_batched(
    Drama3ExecContext& ctx,
    uint32_t           batch_bucket,
    cuda::DevicePtr    d_slot_ids,
    cuda::DevicePtr    d_seq_lens,
    cuda::StreamHandle stream,
    std::string*       err_out = nullptr
);

// Runs batched chunked prefill (chunk <= `ws.max_chunk`, e.g. 32) over prompt rows `[start_row, end_row)`.
// - If `run_mtp_teacher_forcing == true`, also runs batched MTP prefill over rows that precede another row.
// - If `force_token_by_token == true`, forces `chunk_size = 1` (used for batched-vs-sequential parity gate).
// Writes final row's RMS-normalized hidden state into `ws.d_last_h_final`.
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
    std::string*       err_out = nullptr
);

} // namespace orbiq::models::drama3

#endif // ORBIQ_MODELS_DRAMA3_DRAMA3_PREFILL_H
