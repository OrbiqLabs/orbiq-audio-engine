#ifndef ORBIQ_BACKEND_CUDA_CODEC_BACKEND_H
#define ORBIQ_BACKEND_CUDA_CODEC_BACKEND_H

#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"

#include <cstddef>
#include <cstdint>

namespace orbiq::cuda {

// ABI-compatible CUDA Driver API opaque handles (zero CUDA Toolkit header dependency).
using DevicePtr       = uint64_t;
using StreamHandle    = void*;
using EventHandle     = void*;
using ModuleHandle    = void*;
using FunctionHandle  = void*;
using GraphHandle     = void*;
using GraphExecHandle = void*;

// Device-resident MoE expert descriptor table entry (`d_expert_ptrs[L][256]`).
// Read directly on GPU by device-driven MoE kernels (zero host round-trip).
struct DeviceExpertSlot {
    uint64_t gw            = 0ULL; // gate_proj warp-tiled payload device pointer
    uint64_t gs            = 0ULL; // gate_proj FP16 scales device pointer
    uint64_t uw            = 0ULL; // up_proj warp-tiled payload device pointer
    uint64_t us            = 0ULL; // up_proj FP16 scales device pointer
    uint64_t dw            = 0ULL; // down_proj warp-tiled payload device pointer
    uint64_t ds            = 0ULL; // down_proj FP16 scales device pointer
    uint32_t n_active      = 0u;   // active neurons after lossless zero-skip (0 => empty)
    uint32_t down_padded_k = 0u;   // ceil(n_active / 256) * 256 (0 if n_active == 0)
};

static_assert(sizeof(DeviceExpertSlot) == 56u,
              "DeviceExpertSlot must match CUDA kernel struct layout (56 bytes)");

// Universal codec codebook LUT / ALU parameters uploaded once per codec variant.
struct CodecLutDevice {
    DevicePtr ptr       = 0ULL;   // 0 for lookup-free ALU codecs (`Q2_KWT_ALU_F12`)
    uint32_t  nbytes    = 0u;     // 4096 for V4_W3 & Q4_L16; 0 for ALU_F12
    uint32_t  n_states  = 0u;     // S64/256/512/1024 for V4_W3; 0 for ALU/Q4
    uint32_t  tr_mask   = 0u;     // V4_W3: e.g. 32767 (S1024); ALU_F12: 65535
    uint32_t  w_shift   = 0u;     // V4_W3 LUT hash shift (e.g. 5 for S1024)
    uint32_t  trellis_l = 16u;    // ALU_F12 trellis window length (16)
    uint32_t  fold_sh   = 5u;     // ALU_F12 coprime fold shift (5 for L16_FSH5)
    float     gamma     = 1.0f;   // universal codebook / ALU scale factor

    static CodecLutDevice for_v4_w3(DevicePtr lut_ptr, uint32_t nbytes_in,
                                    uint32_t n_states_in, uint32_t tr_mask_in,
                                    uint32_t w_shift_in, float gamma_in) noexcept {
        CodecLutDevice d{};
        d.ptr       = lut_ptr;
        d.nbytes    = nbytes_in;
        d.n_states  = n_states_in;
        d.tr_mask   = tr_mask_in;
        d.w_shift   = w_shift_in;
        d.trellis_l = 0u;
        d.fold_sh   = 0u;
        d.gamma     = gamma_in;
        return d;
    }

    static CodecLutDevice for_alu_f12(float gamma_in,
                                      uint32_t trellis_l_in = 16u,
                                      uint32_t fold_sh_in   = 5u) noexcept {
        CodecLutDevice d{};
        d.ptr       = 0ULL;
        d.nbytes    = 0u;
        d.n_states  = 0u;
        d.tr_mask   = (trellis_l_in >= 32u) ? 0xFFFFFFFFu : ((1u << trellis_l_in) - 1u);
        d.w_shift   = 0u;
        d.trellis_l = trellis_l_in;
        d.fold_sh   = fold_sh_in;
        d.gamma     = gamma_in;
        return d;
    }

    static CodecLutDevice for_q4_l16(DevicePtr lut_ptr, uint32_t nbytes_in = 4096u,
                                     float gamma_in = 1.0f) noexcept {
        CodecLutDevice d{};
        d.ptr       = lut_ptr;
        d.nbytes    = nbytes_in;
        d.n_states  = 0u;
        d.tr_mask   = 0xFFFFu;
        d.w_shift   = 21u;
        d.trellis_l = 16u;
        d.fold_sh   = 0u;
        d.gamma     = gamma_in;
        return d;
    }
};

// Abstract Layer-2 Compute Backend for `.omoe` v1 codecs (`Q2_KWT_V4_W3`,
// `Q2_KWT_ALU_F12`, `Q4_KWT_L16`, `RAW FP16`), external RHT, and warp-tile repack.
class ICodecBackend {
public:
    virtual ~ICodecBackend() = default;

    // External orthogonal Randomized Hadamard Transform (SplitMix64 signs).
    virtual orbiq_status_t rht_forward(
        DevicePtr       x_in_f32,
        DevicePtr       x_out_f32,
        uint32_t        rows,
        uint32_t        K,
        uint64_t        rht_seed,
        omoe_rht_mode_t rht_mode,
        StreamHandle    stream
    ) = 0;

    virtual orbiq_status_t rht_inverse(
        DevicePtr       x_in_f32,
        DevicePtr       x_out_f32,
        uint32_t        rows,
        uint32_t        K,
        uint64_t        rht_seed,
        omoe_rht_mode_t rht_mode,
        StreamHandle    stream
    ) = 0;

    // External RHT + per-256-block symmetric int8 quantization + exact int32 sum_x.
    // Degenerate all-zero 256-blocks MUST emit scale == 0.0f and q == 0 (no NaN).
    virtual orbiq_status_t rht256_quant_i8(
        DevicePtr       x_in_f32,
        DevicePtr       q_out_i8,
        DevicePtr       scales_out_f32,
        DevicePtr       sum_x_out_i32,
        uint32_t        rows,
        uint32_t        K,
        uint64_t        rht_seed,
        omoe_rht_mode_t rht_mode,
        StreamHandle    stream
    ) = 0;

    // Device-indexed intermediate RHT + optional i8 quantization before `moe_down_reduce_dev`.
    // Reads each active expert's own `down_padded_k` from `d_layer_table[d_topk_ids[slot]]` on GPU
    // so mixed compacted lengths (e.g., L0 `down_padded_k in {256, 512}`) execute with zero host sync.
    // - For Q2 codecs (`V4_W3`, `ALU_F12`): writes `h_out_data` (int8), `h_out_scales` (fp32), `h_out_sum` (int32).
    // - For Q4_KWT_L16: writes rotated fp32 activations into `h_out_data` (`h_out_scales`/`h_out_sum` unused).
    virtual orbiq_status_t rht_moe_down_prep_dev(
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
        StreamHandle    stream
    ) = 0;

    // GPU row-major `.omoe` payload -> 32-row coalesced `uint4` warp-tile layout.
    virtual orbiq_status_t repack_tiles(
        omoe_codec_id_t codec,
        DevicePtr       row_major_in,
        DevicePtr       warp_tiles_out,
        uint32_t        M,
        uint32_t        K,
        StreamHandle    stream
    ) = 0;

    // GPU row-major Q4 scales `[M, K/256]` FP16 -> warp-tiled `[ceil(M/32), K/256, 32]` FP16.
    virtual orbiq_status_t repack_q4_scales(
        DevicePtr    row_major_scales_in,
        DevicePtr    tiled_scales_out,
        uint32_t     M,
        uint32_t     K,
        StreamHandle stream
    ) = 0;

    // Single-vector dense projection (`B = 1`).
    virtual orbiq_status_t dense_gemv(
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
    ) = 0;

    // Multi-column batched prefill / continuous-batching projection (`N_tokens >= 1`).
    virtual orbiq_status_t dense_gemm(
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
    ) = 0;

    // GPU-side row gather for Q4-quantized `embed_tokens` (applies inverse RHT).
    virtual orbiq_status_t embed_gather_q4(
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
    ) = 0;

    // GPU-side row gather for RAW FP16 tables (e.g. `audio_decoder.codebook_embeddings`).
    virtual orbiq_status_t embed_gather_fp16(
        DevicePtr    table_fp16,
        DevicePtr    token_ids_i32_dev,
        DevicePtr    out_f32,
        uint32_t     n_tokens,
        uint32_t     K,
        StreamHandle stream
    ) = 0;

    // Device-driven MoE gate+up+SwiGLU over `d_layer_table[256]` and `d_topk_ids[batch * top_k]`.
    // - `inter_stride`: logical MoE intermediate dim / output row stride (`h_out_f32[batch*top_k, inter_stride]`).
    // - `in_dim`: hidden dimension (`x` row width, e.g., 2048).
    // - For Q2 codecs: `x_data` is int8 rotated activations with `x_scales` (fp32) & `x_sum` (int32).
    // - For Q4_KWT_L16: `x_data` is fp32 rotated activations (`x_scales == 0`, `x_sum == 0`).
    // - Compacted `n_active < inter_stride` computes `n_active` rows and zeroes `[n_active..down_padded_k)`;
    //   `n_active == 0` is a safe no-op.
    virtual orbiq_status_t moe_gate_up_swiglu_dev(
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
        StreamHandle          stream
    ) = 0;

    // Device-driven MoE down-projection + weighted top-k reduction into `y_out_f32[batch, out_dim]`.
    // - `out_dim`: hidden dimension (e.g., 2048), output matrix `y_out_f32[batch, out_dim]`.
    // - `inter_stride`: row stride of `h_data[batch * top_k, inter_stride]` (e.g., 512).
    // - Compacted `down_padded_k` runs directly from `d_layer_table[eid].down_padded_k`;
    //   `n_active == 0` contributes exact 0.0f.
    virtual orbiq_status_t moe_down_reduce_dev(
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
        StreamHandle          stream
    ) = 0;
};

} // namespace orbiq::cuda

#endif // ORBIQ_BACKEND_CUDA_CODEC_BACKEND_H
