#ifndef ORBIQ_BACKEND_CUDA_CUDA_CODEC_BACKEND_H
#define ORBIQ_BACKEND_CUDA_CUDA_CODEC_BACKEND_H

#include "backend/cuda/codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ptx_registry.h"

#include <cstdint>
#include <functional>
#include <string>

namespace orbiq::cuda {

// Concrete Layer-2 CUDA implementation of `ICodecBackend` supporting:
//   - External SplitMix64 RHT-256 / RHT-Full & fused INT8 activation quantization
//   - Zero-sync device-indexed MoE down-prep (`down_padded_k` compaction)
//   - Warp-tile GPU repacking for Q2/Q4 payloads & Q4 scales
//   - Release codecs (`Q2_IHT_F12`, `Q4_KWT_L16`) & `RAW FP16`
//   - B=1 GEMV, multi-column batched prefill GEMM (`N >= 1`), GPU Q4/FP16 embed gather,
//     and zero-sync device-indexed MoE (`d_layer_table[256]`, CUDA-Graph safe).
class CudaCodecBackend final : public ICodecBackend {
public:
    CudaCodecBackend(const CudaDriver& driver, const PtxKernelRegistry& registry);
    ~CudaCodecBackend() override = default;

    CudaCodecBackend(const CudaCodecBackend&) = delete;
    CudaCodecBackend& operator=(const CudaCodecBackend&) = delete;
    CudaCodecBackend(CudaCodecBackend&& other) noexcept;
    CudaCodecBackend& operator=(CudaCodecBackend&& other) noexcept;

    // Pre-allocate internal reusable activation scratch buffers before CUDA Graph capture
    // so `dense_gemv`, `dense_gemm`, and `rht_inverse` (K > 4096) perform 0 `cuMemAlloc` calls.
    orbiq_status_t reserve_scratch(uint32_t max_tokens, uint32_t max_k);

    // Registers a callback fired whenever any internal scratch buffer reallocates (e.g. to
    // invalidate cached CUDA Graphs whose captured device pointers would otherwise dangle).
    void set_scratch_realloc_callback(std::function<void()> cb) {
        on_scratch_realloc_ = std::move(cb);
    }

    const std::string& last_error() const noexcept { return last_error_; }

    // `ICodecBackend` overrides
    orbiq_status_t rht_forward(
        DevicePtr       x_in_f32,
        DevicePtr       x_out_f32,
        uint32_t        rows,
        uint32_t        K,
        uint64_t        rht_seed,
        omoe_rht_mode_t rht_mode,
        StreamHandle    stream
    ) override;

    orbiq_status_t rht_inverse(
        DevicePtr       x_in_f32,
        DevicePtr       x_out_f32,
        uint32_t        rows,
        uint32_t        K,
        uint64_t        rht_seed,
        omoe_rht_mode_t rht_mode,
        StreamHandle    stream
    ) override;

    orbiq_status_t rht256_quant_i8(
        DevicePtr       x_in_f32,
        DevicePtr       q_out_i8,
        DevicePtr       scales_out_f32,
        DevicePtr       sum_x_out_i32,
        uint32_t        rows,
        uint32_t        K,
        uint64_t        rht_seed,
        omoe_rht_mode_t rht_mode,
        StreamHandle    stream
    ) override;

    orbiq_status_t rmsnorm_rht256_quant_i8(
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
    );

    orbiq_status_t axpy_rmsnorm_rht256_quant_i8(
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
    );

    orbiq_status_t mtp_eh_cat_rht256_quant_i8(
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
    );

    orbiq_status_t mtp_eh_cat_rht256_quant_u4_gemv(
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
    );

    orbiq_status_t rht_moe_down_prep_dev(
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
        uint32_t        num_experts = 256u
    ) override;

    orbiq_status_t repack_tiles(
        omoe_codec_id_t codec,
        DevicePtr       row_major_in,
        DevicePtr       warp_tiles_out,
        uint32_t        M,
        uint32_t        K,
        StreamHandle    stream
    ) override;

    orbiq_status_t repack_q4_scales(
        DevicePtr    row_major_scales_in,
        DevicePtr    tiled_scales_out,
        uint32_t     M,
        uint32_t     K,
        StreamHandle stream
    ) override;

    orbiq_status_t gdn_gnorm_rht_quant_i8_k4096(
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
    );

    orbiq_status_t dense_gemv(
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
    ) override;

    orbiq_status_t dense_gemm(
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
    ) override;

    orbiq_status_t embed_gather_q4(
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
    ) override;

    orbiq_status_t embed_gather_fp16(
        DevicePtr    table_fp16,
        DevicePtr    token_ids_i32_dev,
        DevicePtr    out_f32,
        uint32_t     n_tokens,
        uint32_t     K,
        StreamHandle stream
    ) override;

    orbiq_status_t moe_gate_up_swiglu_dev(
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
        uint32_t              num_experts = 256u
    ) override;

    orbiq_status_t moe_down_reduce_dev(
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
        uint32_t              num_experts = 256u
    ) override;

    orbiq_status_t moe_down_slots_b1_dev(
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
        uint32_t              num_experts = 256u
    );

    // Pre-rotated / pre-quantized direct dispatch helpers (avoids duplicate RHT on shared inputs).
    orbiq_status_t dense_gemv_prerot_q4(
        DevicePtr             w_tiles,
        DevicePtr             scales,
        const CodecLutDevice& lut,
        DevicePtr             x_rot_f32,
        DevicePtr             y_f32,
        uint32_t              M,
        uint32_t              K,
        StreamHandle          stream
    );

    orbiq_status_t dense_gemm_prerot_q4(
        DevicePtr             w_tiles,
        DevicePtr             scales,
        const CodecLutDevice& lut,
        DevicePtr             X_rot_f32,
        DevicePtr             Y_batch_f32,
        uint32_t              N_tokens,
        uint32_t              M,
        uint32_t              K,
        StreamHandle          stream
    );

    orbiq_status_t dense_gemv_prerot_alu(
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
    );

    orbiq_status_t dense_gemm_prerot_alu(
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
    );

    // Load-time lossless GPU unpack (`Q4_KWT_L16` row-major -> `W8A8-b256` int8 + FP16 amax)
    // and zero-LUT `dp4a.s32.s32` dense GEMV/GEMM dispatch.
    orbiq_status_t unpack_q4_to_i8_b256(
        DevicePtr             row_major_w_u32,
        DevicePtr             row_major_s_fp16,
        const CodecLutDevice& lut,
        DevicePtr             out_w_i8,
        DevicePtr             out_w_sc_fp16,
        uint32_t              M,
        uint32_t              K,
        StreamHandle          stream
    );

    orbiq_status_t dense_gemv_prerot_i8(
        DevicePtr    w_i8,
        DevicePtr    w_sc_fp16,
        DevicePtr    x_i8,
        DevicePtr    x_sc_f32,
        DevicePtr    y_f32,
        uint32_t     M,
        uint32_t     K,
        StreamHandle stream
    );

    orbiq_status_t dense_gemm_prerot_i8(
        DevicePtr    w_i8,
        DevicePtr    w_sc_fp16,
        DevicePtr    X_i8,
        DevicePtr    X_sc_f32,
        DevicePtr    Y_batch_f32,
        uint32_t     N_tokens,
        uint32_t     M,
        uint32_t     K,
        StreamHandle stream
    );

    orbiq_status_t dense_gemv_i8_b256(
        DevicePtr       w_i8,
        DevicePtr       w_sc_fp16,
        DevicePtr       x_f32,
        DevicePtr       y_f32,
        uint32_t        M,
        uint32_t        K,
        uint64_t        rht_seed,
        omoe_rht_mode_t rht_mode,
        StreamHandle    stream
    );

    orbiq_status_t dense_gemm_i8_b256(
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
    );

    // Load-time GPU unpack (`Q4_KWT_L16` -> `UINT6-asym-b256`, 6.125 bpw, 31.75 dB SQNR)
    // and zero-LUT `dp4a.u32.s32` dense GEMV/GEMM dispatch (saves 25% DRAM + 546 MiB VRAM vs W8A8).
    orbiq_status_t unpack_q4_to_u6_b256(
        DevicePtr             row_major_w_u32,
        DevicePtr             row_major_s_fp16,
        const CodecLutDevice& lut,
        DevicePtr             out_w_u6,
        DevicePtr             out_w_sc_u32,
        uint32_t              M,
        uint32_t              K,
        StreamHandle          stream
    );

    orbiq_status_t unpack_q4_to_u6_b256_t32(
        DevicePtr             row_major_w_u32,
        DevicePtr             row_major_s_fp16,
        const CodecLutDevice& lut,
        DevicePtr             out_w_u6,
        DevicePtr             out_w_sc_u32,
        uint32_t              M,
        uint32_t              K,
        StreamHandle          stream
    );

    orbiq_status_t dense_gemv_prerot_u6(
        DevicePtr    w_u6,
        DevicePtr    w_sc_u32,
        DevicePtr    x_i8,
        DevicePtr    x_sc_f32,
        DevicePtr    x_sum_i32,
        DevicePtr    y_f32,
        uint32_t     M,
        uint32_t     K,
        StreamHandle stream,
        bool         tiled32 = false
    );

    orbiq_status_t dense_gemv_prerot_u6_gu_swiglu(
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
        bool         tiled32 = false
    );

    orbiq_status_t dense_gemv_prerot_u6_pair(
        DevicePtr    w0_u6, DevicePtr w0_sc_u32, DevicePtr y0_f32, uint32_t M0,
        DevicePtr    w1_u6, DevicePtr w1_sc_u32, DevicePtr y1_f32, uint32_t M1,
        DevicePtr    x_i8,  DevicePtr x_sc_f32,  DevicePtr x_sum_i32,
        uint32_t     K,     StreamHandle stream, bool tiled32 = false
    );

    orbiq_status_t dense_gemv_prerot_u6_triple(
        DevicePtr    w0_u6, DevicePtr w0_sc_u32, DevicePtr y0_f32, uint32_t M0,
        DevicePtr    w1_u6, DevicePtr w1_sc_u32, DevicePtr y1_f32, uint32_t M1,
        DevicePtr    w2_u6, DevicePtr w2_sc_u32, DevicePtr y2_f32, uint32_t M2,
        DevicePtr    x_i8,  DevicePtr x_sc_f32,  DevicePtr x_sum_i32,
        uint32_t     K,     StreamHandle stream, bool tiled32 = false
    );

    orbiq_status_t dense_gemv_fp16_pair(
        DevicePtr    w0_fp16, DevicePtr y0_f32, uint32_t M0,
        DevicePtr    w1_fp16, DevicePtr y1_f32, uint32_t M1,
        DevicePtr    x_f32,   uint32_t K,       StreamHandle stream
    );

    orbiq_status_t dense_gemm_prerot_u6(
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
        bool         tiled32 = false
    );

    orbiq_status_t dense_gemv_u6_b256(
        DevicePtr       w_u6,
        DevicePtr       w_sc_u32,
        DevicePtr       x_f32,
        DevicePtr       y_f32,
        uint32_t        M,
        uint32_t        K,
        uint64_t        rht_seed,
        omoe_rht_mode_t rht_mode,
        StreamHandle    stream,
        bool            tiled32 = false
    );

    orbiq_status_t dense_gemm_u6_b256(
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
        bool            tiled32 = false
    );

    // Load-time GPU unpack (`Q4_KWT_L16` -> `UINT4-asym-b64`, 4.50 bpw, 32-row warp-tile)
    // and zero-LUT `dp4a.u32.s32` dense GEMV (Split-K) / GEMM (+ TC) dispatch.
    orbiq_status_t unpack_q4_to_u4_b64(
        DevicePtr             row_major_w_u32,
        DevicePtr             row_major_s_fp16,
        const CodecLutDevice& lut,
        DevicePtr             out_w_u4,
        DevicePtr             out_w_sc_u32,
        uint32_t              M,
        uint32_t              K,
        StreamHandle          stream
    );

    orbiq_status_t dense_gemv_prerot_u4(
        DevicePtr    w_u4,
        DevicePtr    w_sc_u32,
        DevicePtr    x_i8,
        DevicePtr    x_sc_f32,
        DevicePtr    y_f32,
        uint32_t     M,
        uint32_t     K,
        StreamHandle stream
    );

    orbiq_status_t dense_gemv_prerot_u4_gu_swiglu(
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
    );

    orbiq_status_t dense_gemv_prerot_u4_pair(
        DevicePtr    w0_u4, DevicePtr w0_sc_u32, DevicePtr y0_f32, uint32_t M0,
        DevicePtr    w1_u4, DevicePtr w1_sc_u32, DevicePtr y1_f32, uint32_t M1,
        DevicePtr    x_i8,  DevicePtr x_sc_f32,  uint32_t K,       StreamHandle stream
    );

    orbiq_status_t dense_gemv_prerot_u4_triple(
        DevicePtr    w0_u4, DevicePtr w0_sc_u32, DevicePtr y0_f32, uint32_t M0,
        DevicePtr    w1_u4, DevicePtr w1_sc_u32, DevicePtr y1_f32, uint32_t M1,
        DevicePtr    w2_u4, DevicePtr w2_sc_u32, DevicePtr y2_f32, uint32_t M2,
        DevicePtr    x_i8,  DevicePtr x_sc_f32,  uint32_t K,       StreamHandle stream
    );

    orbiq_status_t dense_gemm_prerot_u4(
        DevicePtr    w_u4,
        DevicePtr    w_sc_u32,
        DevicePtr    X_i8,
        DevicePtr    X_sc_f32,
        DevicePtr    Y_batch_f32,
        uint32_t     N_tokens,
        uint32_t     M,
        uint32_t     K,
        StreamHandle stream
    );

    orbiq_status_t dense_gemv_u4_b64(
        DevicePtr       w_u4,
        DevicePtr       w_sc_u32,
        DevicePtr       x_f32,
        DevicePtr       y_f32,
        uint32_t        M,
        uint32_t        K,
        uint64_t        rht_seed,
        omoe_rht_mode_t rht_mode,
        StreamHandle    stream
    );

    orbiq_status_t dense_gemm_u4_b64(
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
    );

    // Quantize row-major RAW FP16 [M, K] (K % 256 == 0) into I8_b256 layout on GPU.
    orbiq_status_t pack_f16_to_i8_b256(
        DevicePtr    w_fp16,
        DevicePtr    out_w_i8,
        DevicePtr    out_w_sc_fp16,
        uint32_t     M,
        uint32_t     K,
        StreamHandle stream
    );

private:
    orbiq_status_t moe_down_reduce_impl(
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
    );

    const CudaDriver*        driver_   = nullptr;
    const PtxKernelRegistry* registry_ = nullptr;
    mutable std::string      last_error_;

    // Reusable CUDA-Graph-safe scratch arena for external RHT / INT8 activation prep + grouped MoE.
    DeviceBuffer          scratch_rot_f32_;
    DeviceBuffer          scratch_xi8_;
    DeviceBuffer          scratch_xsc_;
    DeviceBuffer          scratch_xsum_;
    DeviceBuffer          scratch_gu_g_;
    DeviceBuffer          scratch_gu_u_;
    DeviceBuffer          scratch_moe_sorted_slots_;
    DeviceBuffer          scratch_moe_unique_eids_;
    DeviceBuffer          scratch_moe_group_offsets_;
    DeviceBuffer          scratch_moe_num_groups_;
    DeviceBuffer          scratch_moe_slot_y_;
    std::function<void()> on_scratch_realloc_;

    orbiq_status_t ensure_scratch_f32(size_t num_floats);
    orbiq_status_t ensure_scratch_q2(size_t rows, uint32_t K);
    orbiq_status_t ensure_scratch_gu(size_t num_floats, StreamHandle stream);
    orbiq_status_t ensure_scratch_moe(uint32_t max_slots, uint32_t out_dim = 0u);
    FunctionHandle require_kernel(const char* name);
    orbiq_status_t fail(orbiq_status_t st, const std::string& msg);
};

} // namespace orbiq::cuda

#endif // ORBIQ_BACKEND_CUDA_CUDA_CODEC_BACKEND_H
