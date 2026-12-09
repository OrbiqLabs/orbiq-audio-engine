#ifndef ORBIQ_MODELS_DRAMA3_DRAMA3_LOADER_H
#define ORBIQ_MODELS_DRAMA3_DRAMA3_LOADER_H

#include "backend/cuda/codec_backend.h"
#include "backend/cuda/cuda_codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "format/omoe_reader.h"
#include "models/drama3/drama3_config.h"
#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"
#include "runtime/expert_lru_cache.h"
#include "runtime/memory_planner.h"
#include "runtime/pinned_dma.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace orbiq::models::drama3 {

using DenseUnpackMode = runtime::DenseUnpackMode;

// GPU-resident dense or quantized linear projection weight (warp-tiled when Q2/Q4, or unpacked U6/I8).
struct Drama3LinearWeight {
    omoe_codec_id_t      codec_id    = OMOE_CODEC_RAW;
    omoe_rht_mode_t      rht_mode    = OMOE_RHT_NONE;
    uint64_t             rht_seed    = 0ULL;
    uint32_t             M           = 0u;
    uint32_t             K           = 0u;
    cuda::DevicePtr      w_tiles     = 0ULL;
    cuda::DevicePtr      scales      = 0ULL;
    cuda::CodecLutDevice lut{};
    DenseUnpackMode      unpack_mode = DenseUnpackMode::None;
    bool                 is_tiled32  = false;

    bool valid() const noexcept { return w_tiles != 0ULL && M > 0u && K > 0u; }
    bool is_i8_b256()     const noexcept { return unpack_mode == DenseUnpackMode::I8_b256; }
    bool is_u6_b256()     const noexcept { return unpack_mode == DenseUnpackMode::U6_b256; }
    bool is_u6_b256_t32() const noexcept { return unpack_mode == DenseUnpackMode::U6_b256 && is_tiled32; }
    bool is_u4_b64()      const noexcept { return unpack_mode == DenseUnpackMode::U4_b64; }
};

// GPU-resident 1D auxiliary tensor (RMSNorm weights, conv1d weights, A_log, dt_bias, shared_gate).
struct Drama3AuxVec {
    cuda::DevicePtr ptr    = 0ULL;
    uint32_t        elems  = 0u;
    bool            is_f32 = true;

    bool valid() const noexcept { return ptr != 0ULL && elems > 0u; }
};

struct Drama3BackboneLayer {
    bool is_full_attn = false;
    uint32_t kv_layer_idx  = 0u;
    uint32_t gdn_layer_idx = 0u;

    Drama3AuxVec input_norm;
    Drama3AuxVec post_norm;

    // Gated DeltaNet weights (`!is_full_attn`)
    Drama3LinearWeight gdn_in_qkv;
    Drama3LinearWeight gdn_in_z;
    Drama3LinearWeight gdn_in_a;
    Drama3LinearWeight gdn_in_b;
    Drama3LinearWeight gdn_out;
    Drama3AuxVec       gdn_conv_w;
    Drama3AuxVec       gdn_a_log;
    Drama3AuxVec       gdn_dt_bias;
    Drama3AuxVec       gdn_norm;

    // Full Attention weights (`is_full_attn`)
    Drama3LinearWeight attn_q;
    Drama3LinearWeight attn_k;
    Drama3LinearWeight attn_v;
    Drama3LinearWeight attn_o;
    Drama3AuxVec       attn_q_norm;
    Drama3AuxVec       attn_k_norm;

    // Sparse MoE + Shared Expert weights
    Drama3LinearWeight   moe_router;      // RAW FP16 [num_experts, hidden_size]
    Drama3AuxVec         moe_shared_gate; // RAW FP16 [hidden_size]
    Drama3LinearWeight   moe_shared_w1;
    Drama3LinearWeight   moe_shared_w3;
    Drama3LinearWeight   moe_shared_w2;

    bool                 has_routed_moe   = false;
    omoe_codec_id_t      routed_codec     = OMOE_CODEC_Q2_IHT_F12;
    omoe_rht_mode_t      routed_rht_mode  = OMOE_RHT_FULL;
    uint64_t             routed_in_seed   = 0ULL;
    uint64_t             routed_down_seed = 0ULL;
    cuda::CodecLutDevice routed_lut{};
};

struct Drama3MtpLayer {
    bool     is_shared      = false;
    uint32_t local_idx      = 0u;
    uint32_t kv_layer_idx   = 0u;
    uint32_t emb_vocab_rows = 0u;
    bool     emb_on_host    = true;

    const format::OmoeTensorView* emb_view      = nullptr; // Zero-copy mmap view (FP16)
    cuda::DevicePtr               d_emb_f16     = 0ULL;    // Resident GPU FP16 when !emb_on_host
    cuda::DevicePtr               d_emb_uva_f16 = 0ULL;    // Zero-VRAM host UVA FP16 when emb_on_host

    Drama3AuxVec       enorm;
    Drama3AuxVec       hnorm;
    Drama3AuxVec       final_norm;
    Drama3AuxVec       attn_norm;
    Drama3AuxVec       ffn_norm;
    Drama3AuxVec       q_norm;
    Drama3AuxVec       k_norm;

    Drama3LinearWeight eh_proj;
    Drama3LinearWeight wqkv;
    Drama3LinearWeight wo;
    Drama3LinearWeight w1;
    Drama3LinearWeight w2;
    Drama3LinearWeight w3;

    // Acoustic residual codebook head (`!is_shared`: RAW FP16 [residual_vocab_size, hidden_size])
    Drama3LinearWeight head_res;
};

// Owns all pinned-core GPU weights, codec LUTs, host mmap embedding views, and
// routed-expert slot layout for Fish Drama-3 (`OQ2_M`, `OQ4_M`, `OQ4_L`).
class Drama3Weights {
public:
    Drama3Weights() = default;
    ~Drama3Weights() noexcept { reset(); }

    Drama3Weights(const Drama3Weights&) = delete;
    Drama3Weights& operator=(const Drama3Weights&) = delete;

    orbiq_status_t load(
        const format::OmoeReader&    reader,
        const Drama3Config&          cfg,
        const cuda::CudaDriver&      driver,
        cuda::CudaCodecBackend&      codec_backend,
        bool                         upload_embed_to_gpu,
        runtime::PinnedExpertStore&  out_expert_store,
        cuda::StreamHandle           stream                      = nullptr,
        std::string*                 err_out                     = nullptr,
        size_t                       i8_dense_extra_budget_bytes = 0u,
        DenseUnpackMode              dense_unpack_mode           = DenseUnpackMode::I8_b256
    );

    void reset() noexcept;

    bool   is_loaded() const noexcept { return loaded_; }
    size_t core_vram_bytes() const noexcept { return core_vram_bytes_; }
    size_t i8_unpacked_count() const noexcept { return i8_unpacked_count_; }
    size_t i8_extra_vram_bytes() const noexcept { return i8_extra_vram_bytes_; }

    const Drama3AuxVec&                    final_norm() const noexcept { return final_norm_; }
    const Drama3LinearWeight&              semantic_head() const noexcept { return sem_head_; }
    const Drama3LinearWeight&              embed_gpu() const noexcept { return embed_gpu_; }
    bool                                   has_embed_on_gpu() const noexcept { return embed_gpu_.valid(); }
    cuda::DevicePtr                        d_sem_embed_f16() const noexcept { return d_sem_embed_f16_; }
    uint32_t                               sem_embed_rows() const noexcept { return sem_embed_rows_; }
    int32_t                                sem_embed_start_id() const noexcept { return sem_embed_start_id_; }
    int32_t                                sem_embed_end_id() const noexcept { return sem_embed_end_id_; }
    int32_t                                sem_embed_eos_id() const noexcept { return sem_embed_eos_id_; }
    uint32_t                               sem_embed_eos_row() const noexcept { return sem_embed_eos_row_; }
    cuda::DevicePtr                        d_mtp_cb_embed_f16(uint32_t mtp_layer_idx) const noexcept {
        return (mtp_layer_idx < mtp_layers_.size()) ? mtp_layers_[mtp_layer_idx].d_emb_f16 : 0ULL;
    }
    cuda::DevicePtr                        d_mtp_uva_embed_f16(uint32_t mtp_layer_idx) const noexcept {
        return (mtp_layer_idx < mtp_layers_.size()) ? mtp_layers_[mtp_layer_idx].d_emb_uva_f16 : 0ULL;
    }
    cuda::DevicePtr                        d_cb_emb_uva() const noexcept { return d_cb_emb_uva_; }
    uint32_t                               cb_emb_uva_start_cb() const noexcept { return cb_emb_uva_start_cb_; }
    uint32_t                               cb_emb_uva_rows() const noexcept { return cb_emb_uva_rows_; }
    size_t                                 mtp_cb_embed_bytes() const noexcept { return mtp_cb_embed_bytes_; }
    const std::vector<Drama3BackboneLayer>& layers() const noexcept { return layers_; }
    const std::vector<Drama3MtpLayer>&     mtp_layers() const noexcept { return mtp_layers_; }
    const runtime::ExpertSlotLayout&       expert_slot_layout() const noexcept { return expert_slot_layout_; }
    const format::OmoeTensorView*          embed_view() const noexcept { return embed_view_; }
    const format::OmoeTensorView*          lm_head_view() const noexcept { return lm_head_view_; }
    const format::OmoeTensorView*          codebook_emb_view() const noexcept { return codebook_emb_view_; }

    // Decodes a single row from `embed_tokens` (Q4_KWT_L16 or RAW FP16/FP32) on CPU bit-exact to GPU.
    bool decode_embed_row_cpu(uint32_t token_id, float* out_h) const noexcept;

    // Builds a single Drama-3 backbone input vector `out_h[hidden_size]` from prompt matrix row:
    //   text row  -> embed(row[0])
    //   audio row -> (embed(row[0]) + sum_{k=1..vq_bb} codebook_emb[k*cb_sz + row[1+k]]) / sqrt(1 + vq_bb)
    bool build_backbone_input_row(
        const int64_t*      frame_row,
        uint32_t            frame_cols,
        const Drama3Config& cfg,
        float*              out_h
    ) const noexcept;

    // Computes MTP layer-0 `unseen` residual sum for the previous semantic row (`cb = 1+vq_bb .. C-1`).
    void compute_mtp_unseen_row(
        const int64_t*      prev_frame_row,
        uint32_t            frame_cols,
        const Drama3Config& cfg,
        float*              out_u
    ) const noexcept;

    // Extracts raw FP16 row from `ml.emb_view` for host-side MTP embeddings.
    bool read_mtp_host_emb_row(
        const Drama3MtpLayer& ml,
        int32_t               code_id,
        uint32_t              hidden_size,
        uint16_t*             out_fp16
    ) const noexcept;

    // Bit-exact CPU row decoder for Q4_KWT_L16 / RAW FP16 / RAW FP32 tensors (used by embed & semantic head).
    static bool decode_tensor_row_cpu(
        const format::OmoeTensorView& tv,
        const uint16_t*               q4_lut_h16,
        uint32_t                      row_id,
        float*                        out_f32
    ) noexcept;

private:
    cuda::DevicePtr alloc_slab(size_t bytes);

    orbiq_status_t upload_aux_vec(
        const format::OmoeReader& reader,
        const std::string&        name,
        const std::string&        fallback_name,
        bool                      required,
        bool                      force_f16,
        Drama3AuxVec&             out,
        cuda::StreamHandle        stream,
        std::string*              err_out
    );

    orbiq_status_t upload_linear_weight(
        const format::OmoeReader& reader,
        const std::string&        name,
        const std::string&        fallback_name,
        bool                      required,
        cuda::CudaCodecBackend&   codec_backend,
        cuda::DeviceBuffer&       staging_raw,
        Drama3LinearWeight&       out,
        cuda::StreamHandle        stream,
        std::string*              err_out,
        bool                      allow_i8_unpack = false,
        size_t*                   i8_budget_rem   = nullptr,
        DenseUnpackMode           unpack_target   = DenseUnpackMode::None
    );

    orbiq_status_t build_semantic_head(
        const format::OmoeReader& reader,
        const Drama3Config&       cfg,
        cuda::StreamHandle        stream,
        std::vector<uint16_t>&    out_h_sem_embed_f16,
        std::string*              err_out
    );

    const cuda::CudaDriver*           driver_              = nullptr;
    bool                              loaded_              = false;
    std::vector<cuda::DeviceBuffer>   slabs_;
    size_t                            slab_cursor_         = 0u;
    size_t                            core_vram_bytes_     = 0u;
    size_t                            i8_unpacked_count_   = 0u;
    size_t                            i8_extra_vram_bytes_ = 0u;
    size_t                            mtp_cb_embed_bytes_  = 0u;

    cuda::DeviceBuffer                d_lut_q4_;
    const uint16_t*                   h_lut_q4_          = nullptr;
    cuda::CodecLutDevice              q4_lut_{};

    const format::OmoeTensorView*     embed_view_        = nullptr;
    const format::OmoeTensorView*     lm_head_view_      = nullptr;
    const format::OmoeTensorView*     codebook_emb_view_ = nullptr;

    cuda::DevicePtr                   d_sem_embed_f16_   = 0ULL;
    uint32_t                          sem_embed_rows_    = 0u;
    int32_t                           sem_embed_start_id_ = 0;
    int32_t                           sem_embed_end_id_   = -1;
    int32_t                           sem_embed_eos_id_   = -1;
    uint32_t                          sem_embed_eos_row_  = 0u;

    cuda::PinnedBuffer                h_decode_uva_emb_;
    cuda::DevicePtr                   d_cb_emb_uva_         = 0ULL;
    uint32_t                          cb_emb_uva_start_cb_  = 0u;
    uint32_t                          cb_emb_uva_rows_      = 0u;

    Drama3LinearWeight                embed_gpu_{};
    Drama3AuxVec                      final_norm_{};
    Drama3LinearWeight                sem_head_{};
    std::vector<Drama3BackboneLayer>  layers_;
    std::vector<Drama3MtpLayer>       mtp_layers_;
    runtime::ExpertSlotLayout         expert_slot_layout_{};
};

} // namespace orbiq::models::drama3

#endif // ORBIQ_MODELS_DRAMA3_DRAMA3_LOADER_H
