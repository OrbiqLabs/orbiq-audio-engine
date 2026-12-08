#ifndef ORBIQ_AUDIO_DAC_DECODER_H
#define ORBIQ_AUDIO_DAC_DECODER_H

#include "audio/audio_codec.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ptx_registry.h"
#include "format/torch_zip_reader.h"
#include "orbiq/engine.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace orbiq::audio {

namespace detail {

inline size_t align_up_256(size_t v) noexcept {
    return (v + 255u) & ~size_t{255u};
}

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

uint16_t f32_to_fp16_rne(float f) noexcept;
float    fp16_to_f32_exact(uint16_t h) noexcept;
float    bf16_to_f32_exact(uint16_t b) noexcept;

struct DacSlabAlloc {
    cuda::DevicePtr base = 0ULL;
    size_t          cap  = 0u;
    size_t          used = 0u;

    cuda::DevicePtr alloc(size_t bytes) noexcept {
        const size_t off = align_up_256(used);
        if (off > cap || bytes > cap - off) return 0ULL;
        used = off + bytes;
        return base + off;
    }

    void reset() noexcept { used = 0u; }
};

// Reads a named tensor from `TorchZipReader` (`codec.pth`) as contiguous host FP16 or FP32.
// Handles plain `.weight`, legacy weight_norm (`weight_g`/`weight_v`), and PyTorch 2.x
// `parametrizations.weight.original0`/`original1` folding in FP64 along dim=0.
orbiq_status_t read_dac_tensor_fp16(
    const format::TorchZipReader& reader,
    const std::string&            key,
    size_t                        expected_elems,
    std::vector<uint16_t>&        out_buf,
    const uint16_t*&              out_ptr,
    std::string*                  err_out
);

orbiq_status_t read_dac_tensor_fp32(
    const format::TorchZipReader& reader,
    const std::string&            key,
    size_t                        expected_elems,
    std::vector<float>&           out_buf,
    const float*&                 out_ptr,
    std::string*                  err_out
);

orbiq_status_t upload_dac_fp16(
    const cuda::CudaDriver&       driver,
    const format::TorchZipReader& reader,
    DacSlabAlloc&                 slab,
    const std::string&            key,
    size_t                        elems,
    cuda::DevicePtr&              out_dev,
    cuda::StreamHandle            stream,
    std::string*                  err_out
);

orbiq_status_t upload_dac_fp32(
    const cuda::CudaDriver&       driver,
    const format::TorchZipReader& reader,
    DacSlabAlloc&                 slab,
    const std::string&            key,
    size_t                        elems,
    cuda::DevicePtr&              out_dev,
    cuda::StreamHandle            stream,
    std::string*                  err_out
);

} // namespace detail

struct DacPostLayerWeights {
    cuda::DevicePtr attn_norm_w = 0ULL;
    cuda::DevicePtr wqkv_w      = 0ULL;
    cuda::DevicePtr wqkv_scale  = 0ULL;
    cuda::DevicePtr wo_w        = 0ULL;
    cuda::DevicePtr wo_scale    = 0ULL;
    cuda::DevicePtr attn_gamma  = 0ULL;
    cuda::DevicePtr ffn_norm_w  = 0ULL;
    cuda::DevicePtr w13_w       = 0ULL;
    cuda::DevicePtr w13_scale   = 0ULL;
    cuda::DevicePtr w2_w        = 0ULL;
    cuda::DevicePtr w2_scale    = 0ULL;
    cuda::DevicePtr ffn_gamma   = 0ULL;
};

struct DacUpsampleWeights {
    cuda::DevicePtr up_w      = 0ULL;
    cuda::DevicePtr up_scale  = 0ULL;
    cuda::DevicePtr up_bias   = 0ULL;
    cuda::DevicePtr dw_w      = 0ULL;
    cuda::DevicePtr dw_bias   = 0ULL;
    cuda::DevicePtr ln_w      = 0ULL;
    cuda::DevicePtr ln_bias   = 0ULL;
    cuda::DevicePtr pw1_w     = 0ULL;
    cuda::DevicePtr pw1_scale = 0ULL;
    cuda::DevicePtr pw1_bias  = 0ULL;
    cuda::DevicePtr pw2_w     = 0ULL;
    cuda::DevicePtr pw2_scale = 0ULL;
    cuda::DevicePtr pw2_bias  = 0ULL;
    cuda::DevicePtr gamma     = 0ULL;
};

struct DacResUnitWeights {
    cuda::DevicePtr alpha1      = 0ULL;
    cuda::DevicePtr conv1_w     = 0ULL;
    cuda::DevicePtr conv1_scale = 0ULL;
    cuda::DevicePtr conv1_bias  = 0ULL;
    cuda::DevicePtr alpha2      = 0ULL;
    cuda::DevicePtr conv2_w     = 0ULL;
    cuda::DevicePtr conv2_scale = 0ULL;
    cuda::DevicePtr conv2_bias  = 0ULL;
    uint32_t        dilation    = 1u;
};

struct DacDecoderBlockWeights {
    cuda::DevicePtr   alpha_tc     = 0ULL;
    cuda::DevicePtr   tc_w         = 0ULL;
    cuda::DevicePtr   tc_scale     = 0ULL;
    cuda::DevicePtr   tc_bias      = 0ULL;
    uint32_t          in_channels  = 0u;
    uint32_t          out_channels = 0u;
    uint32_t          stride       = 1u;
    DacResUnitWeights res[3]{};
};

// Persistent strictly causal streaming state for Modded-DAC Decoder (~16.5 MiB VRAM).
class DacStreamState final : public IAudioStreamState {
public:
    static constexpr uint32_t kNumPostLayers = 8u;
    static constexpr uint32_t kAttnWindow    = 128u;
    static constexpr uint32_t kKvRingCap     = 256u;
    static constexpr uint32_t kNumHeads      = 16u;
    static constexpr uint32_t kHeadDim       = 64u;
    static constexpr uint32_t kNumDecBlocks  = 4u;
    static constexpr uint32_t kNumResUnits   = 3u;

    DacStreamState() noexcept = default;
    ~DacStreamState() noexcept override { destroy(); }

    DacStreamState(const DacStreamState&) = delete;
    DacStreamState& operator=(const DacStreamState&) = delete;
    DacStreamState(DacStreamState&& o) noexcept;
    DacStreamState& operator=(DacStreamState&& o) noexcept;

    orbiq_status_t init(const cuda::CudaDriver& driver, std::string* err_out = nullptr);
    void           destroy() noexcept;

    // `IAudioStreamState` overrides
    bool           is_initialized() const noexcept override { return initialized_; }
    orbiq_status_t reset(cuda::StreamHandle stream = nullptr) override;
    uint32_t       frame_pos() const noexcept override { return frame_pos_; }
    size_t         vram_bytes() const noexcept override { return slab_.size(); }

private:
    friend class DacDecoder;

    const cuda::CudaDriver* driver_ = nullptr;
    cuda::DeviceBuffer      slab_;
    cuda::DevicePtr         kv_cache_ptr_ = 0ULL;
    cuda::DevicePtr         up_dw_hist_ptr_[2]{};
    cuda::DevicePtr         dec0_hist_ptr_ = 0ULL;
    cuda::DevicePtr         blk_tc_hist_ptr_[kNumDecBlocks]{};
    cuda::DevicePtr         blk_res_hist_ptr_[kNumDecBlocks][kNumResUnits]{};
    cuda::DevicePtr         dec6_hist_ptr_ = 0ULL;
    uint32_t                frame_pos_   = 0u;
    bool                    initialized_ = false;
};

// Strictly causal stateful 44.1 kHz Modded-DAC Decoder (INT8 per-channel weights + 16-frame slab).
// Zero overlap/crossfade needed: streaming in arbitrary frame chunks matches offline bit-closely.
class DacDecoder {
public:
    static constexpr uint32_t kNumCodebooks = 10u;
    static constexpr uint32_t kHopLength    = 2048u;
    static constexpr uint32_t kSampleRate   = 44100u;

    DacDecoder() noexcept = default;
    ~DacDecoder() noexcept { reset(); }

    DacDecoder(const DacDecoder&) = delete;
    DacDecoder& operator=(const DacDecoder&) = delete;

    // Loads decoder-only FP16 weights from `TorchZipReader` (`codec.pth`) into resident VRAM.
    orbiq_status_t load_from_zip(
        const format::TorchZipReader&  zip_reader,
        const cuda::CudaDriver&        driver,
        const cuda::PtxKernelRegistry& registry,
        uint32_t                       max_chunk_frames = 64u,
        std::string*                   err_out          = nullptr
    );

    void reset() noexcept;

    bool     is_ready() const noexcept { return ready_; }
    uint32_t max_chunk_frames() const noexcept { return max_chunk_frames_; }
    size_t   resident_vram_bytes() const noexcept { return resident_vram_bytes_; }
    size_t   weight_vram_bytes() const noexcept { return weight_slab_.size(); }
    float    last_kernel_ms() const noexcept { return last_kernel_ms_; }

    // Async chunk decode from device codes [n_frames, 10] int32 -> device PCM [n_frames * 2048] float32.
    // If `state == nullptr`, resets internal offline state and runs offline decode.
    orbiq_status_t decode_chunk_async(
        cuda::DevicePtr    codes_tx10_dev,
        uint32_t           n_frames,
        DacStreamState*    state,
        cuda::DevicePtr    pcm_f32_dev_out,
        cuda::StreamHandle dac_stream = nullptr,
        std::string*       err_out    = nullptr
    );

    // Host convenience wrapper: stages host [n_frames, 10] int32 codes and downloads PCM float32.
    orbiq_status_t decode_chunk_to_host(
        const int32_t*      codes_tx10_host,
        uint32_t            n_frames,
        DacStreamState*     state,
        std::vector<float>& out_pcm_44k1,
        cuda::StreamHandle  dac_stream = nullptr,
        std::string*        err_out    = nullptr
    );

private:
    orbiq_status_t decode_slice(
        cuda::DevicePtr    slice_codes_dev,
        uint32_t           slice_frames,
        DacStreamState&    active_state,
        cuda::DevicePtr    out_pcm_slice_dev,
        cuda::StreamHandle stream,
        std::string*       err_out
    );

    orbiq_status_t launch_gemm(
        cuda::DevicePtr a_dev, cuda::DevicePtr b_i8_dev, cuda::DevicePtr b_scale_dev,
        cuda::DevicePtr bias_dev, cuda::DevicePtr gamma_dev,
        cuda::DevicePtr res_dev, cuda::DevicePtr c_dev,
        uint32_t M, uint32_t N, uint32_t K, uint32_t lda, uint32_t bias_mod,
        cuda::StreamHandle stream
    ) const;

    orbiq_status_t launch_conv_k7(
        cuda::DevicePtr a_padded_dev, cuda::DevicePtr w_ckc_i8_dev, cuda::DevicePtr w_scale_dev,
        cuda::DevicePtr bias_dev, cuda::DevicePtr c_dev,
        uint32_t T, uint32_t C_in, uint32_t C_out, uint32_t dilation,
        cuda::StreamHandle stream
    ) const;

    const cuda::CudaDriver* driver_ = nullptr;
    bool                    ready_  = false;

    cuda::FunctionHandle fn_rvq_lookup_        = nullptr;
    cuda::FunctionHandle fn_rmsnorm_           = nullptr;
    cuda::FunctionHandle fn_rope_kv_           = nullptr;
    cuda::FunctionHandle fn_window_attn_       = nullptr;
    cuda::FunctionHandle fn_swiglu_            = nullptr;
    cuda::FunctionHandle fn_pad_copy_          = nullptr;
    cuda::FunctionHandle fn_snake_pad_         = nullptr;
    cuda::FunctionHandle fn_snake_             = nullptr;
    cuda::FunctionHandle fn_dwconv_k7_         = nullptr;
    cuda::FunctionHandle fn_layernorm_         = nullptr;
    cuda::FunctionHandle fn_gelu_              = nullptr;
    cuda::FunctionHandle fn_gemm_bm16_bn64_    = nullptr;
    cuda::FunctionHandle fn_gemm_bm64_bn64_    = nullptr;
    cuda::FunctionHandle fn_gemm_bm64_bn32_    = nullptr;
    cuda::FunctionHandle fn_conv_k7_bm16_bn64_ = nullptr;
    cuda::FunctionHandle fn_conv_k7_bm64_bn64_ = nullptr;
    cuda::FunctionHandle fn_conv_k7_bm64_bn32_ = nullptr;
    cuda::FunctionHandle fn_final_conv96_tanh_ = nullptr;

    cuda::DeviceBuffer weight_slab_;
    cuda::DeviceBuffer work_slab_;

    cuda::DevicePtr        d_codebooks_    = 0ULL;
    cuda::DevicePtr        d_out_projs_    = 0ULL;
    cuda::DevicePtr        d_rvq_bias_sum_ = 0ULL;
    cuda::DevicePtr        d_inv_freq_     = 0ULL;
    cuda::DevicePtr        d_post_norm_w_  = 0ULL;
    DacPostLayerWeights    post_layers_[8]{};
    DacUpsampleWeights     upsample_[2]{};
    cuda::DevicePtr        d_dec0_w_       = 0ULL;
    cuda::DevicePtr        d_dec0_scale_   = 0ULL;
    cuda::DevicePtr        d_dec0_bias_    = 0ULL;
    DacDecoderBlockWeights dec_blocks_[4]{};
    cuda::DevicePtr        d_dec5_alpha_   = 0ULL;
    cuda::DevicePtr        d_dec6_w_       = 0ULL;
    cuda::DevicePtr        d_dec6_bias_    = 0ULL;

    cuda::DevicePtr d_codes_ = 0ULL;
    cuda::DevicePtr d_buf_a_ = 0ULL;
    cuda::DevicePtr d_buf_b_ = 0ULL;
    cuda::DevicePtr d_buf_c_ = 0ULL;
    DacStreamState  offline_state_{};

    uint32_t        max_chunk_frames_    = 0u;
    uint32_t        slice_cap_           = 0u;
    size_t          resident_vram_bytes_ = 0u;
    cuda::CudaEvent ev_start_{};
    cuda::CudaEvent ev_stop_{};
    float           last_kernel_ms_      = 0.0f;
};

} // namespace orbiq::audio

#endif // ORBIQ_AUDIO_DAC_DECODER_H
