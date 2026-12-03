#ifndef ORBIQ_AUDIO_DAC_ENCODER_H
#define ORBIQ_AUDIO_DAC_ENCODER_H

#include "audio/audio_codec.h"
#include "audio/dac_decoder.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ptx_registry.h"
#include "format/torch_zip_reader.h"
#include "orbiq/engine.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace orbiq::audio {

// Zero-steady-state-VRAM transient voice-cloning Modded-DAC Encoder.
// Streams encoder weights stage-by-stage from `TorchZipReader` (`codec.pth`) into a single
// bounded transient VRAM slab (borrowed via `DacTransientAllocator` on 6 GB `Tier H`),
// and guarantees 100% RAII VRAM release on both success and every error path.
class DacEncoder {
public:
    DacEncoder() noexcept = default;
    ~DacEncoder() noexcept { reset(); }

    DacEncoder(const DacEncoder&) = delete;
    DacEncoder& operator=(const DacEncoder&) = delete;

    // Binds PTX kernel function handles only (allocates 0 bytes permanent VRAM).
    orbiq_status_t init(
        const cuda::CudaDriver&        driver,
        const cuda::PtxKernelRegistry& registry,
        std::string*                   err_out = nullptr
    );
    void reset() noexcept;

    bool   is_ready() const noexcept { return ready_; }
    float  last_kernel_ms() const noexcept { return last_kernel_ms_; }
    size_t last_transient_peak_bytes() const noexcept { return last_transient_peak_bytes_; }

    // Encodes mono 44.1 kHz PCM float32 into `[out_frames, 10]` int32 RVQ codes.
    orbiq_status_t encode_wav_transient(
        const format::TorchZipReader& zip_reader,
        const cuda::CudaDriver&       driver,
        const DacTransientAllocator*  transient_alloc,
        std::span<const float>        pcm_44k1_mono,
        std::vector<int32_t>&         out_rvq_codes,
        uint32_t&                     out_frames,
        cuda::StreamHandle            stream  = nullptr,
        std::string*                  err_out = nullptr
    );

    orbiq_status_t encode_wav_transient(
        const format::TorchZipReader& zip_reader,
        const DacTransientAllocator*  transient_alloc,
        std::span<const float>        pcm_44k1_mono,
        std::vector<int32_t>&         out_rvq_codes,
        uint32_t&                     out_frames,
        cuda::StreamHandle            stream  = nullptr,
        std::string*                  err_out = nullptr
    ) {
        if (!driver_) {
            detail::set_err(err_out, "DacEncoder not initialized");
            return ORBIQ_ERR_INVALID_ARG;
        }
        return encode_wav_transient(zip_reader, *driver_, transient_alloc, pcm_44k1_mono,
                                    out_rvq_codes, out_frames, stream, err_out);
    }

private:
    orbiq_status_t launch_gemm(
        const cuda::CudaDriver& driver,
        cuda::DevicePtr a_dev, cuda::DevicePtr b_dev,
        cuda::DevicePtr bias_dev, cuda::DevicePtr gamma_dev,
        cuda::DevicePtr res_dev, cuda::DevicePtr c_dev,
        uint32_t M, uint32_t N, uint32_t K, uint32_t lda,
        cuda::StreamHandle stream
    ) const;

    orbiq_status_t launch_conv_k7(
        const cuda::CudaDriver& driver,
        cuda::DevicePtr a_padded_dev, cuda::DevicePtr w_ckc_dev,
        cuda::DevicePtr bias_dev, cuda::DevicePtr c_dev,
        uint32_t T, uint32_t C_in, uint32_t C_out, uint32_t dilation,
        cuda::StreamHandle stream
    ) const;

    orbiq_status_t launch_repack_oik(
        const cuda::CudaDriver& driver,
        cuda::DevicePtr src_dev, cuda::DevicePtr dst_dev,
        uint32_t C_out, uint32_t C_in, uint32_t K,
        cuda::StreamHandle stream
    ) const;

    const cuda::CudaDriver* driver_ = nullptr;
    bool                    ready_  = false;

    cuda::FunctionHandle fn_repack_oik_        = nullptr;
    cuda::FunctionHandle fn_pad_copy_1ch_      = nullptr;
    cuda::FunctionHandle fn_pad_copy_          = nullptr;
    cuda::FunctionHandle fn_snake_pad_         = nullptr;
    cuda::FunctionHandle fn_snake_             = nullptr;
    cuda::FunctionHandle fn_conv1_to_64_k7_    = nullptr;
    cuda::FunctionHandle fn_dwconv_k7_         = nullptr;
    cuda::FunctionHandle fn_layernorm_         = nullptr;
    cuda::FunctionHandle fn_gelu_              = nullptr;
    cuda::FunctionHandle fn_rmsnorm_           = nullptr;
    cuda::FunctionHandle fn_rope_kv_           = nullptr;
    cuda::FunctionHandle fn_window_attn_       = nullptr;
    cuda::FunctionHandle fn_swiglu_            = nullptr;
    cuda::FunctionHandle fn_gemm_bm16_bn64_    = nullptr;
    cuda::FunctionHandle fn_gemm_bm64_bn64_    = nullptr;
    cuda::FunctionHandle fn_conv_k7_bm16_bn64_ = nullptr;
    cuda::FunctionHandle fn_conv_k7_bm64_bn64_ = nullptr;
    cuda::FunctionHandle fn_rvq_in_proj_       = nullptr;
    cuda::FunctionHandle fn_rvq_argmin_        = nullptr;
    cuda::FunctionHandle fn_rvq_out_proj_sub_  = nullptr;

    cuda::CudaEvent ev_start_{};
    cuda::CudaEvent ev_stop_{};
    float           last_kernel_ms_            = 0.0f;
    size_t          last_transient_peak_bytes_ = 0u;
};

// Layer-4 Concrete `IAudioCodec` combining resident `DacDecoder` + transient `DacEncoder`.
class CausalDacCodec final : public IAudioCodec {
public:
    CausalDacCodec() = default;
    ~CausalDacCodec() override { reset(); }

    CausalDacCodec(const CausalDacCodec&) = delete;
    CausalDacCodec& operator=(const CausalDacCodec&) = delete;

    orbiq_status_t init(
        const format::TorchZipReader&  zip_reader,
        const cuda::CudaDriver&        driver,
        const cuda::PtxKernelRegistry& registry,
        uint32_t                       max_chunk_frames = 64u,
        std::string*                   err_out          = nullptr
    );
    void reset() noexcept;

    DacDecoder&       decoder() noexcept { return decoder_; }
    const DacDecoder& decoder() const noexcept { return decoder_; }
    DacEncoder&       encoder() noexcept { return encoder_; }
    const DacEncoder& encoder() const noexcept { return encoder_; }

    // `IAudioCodec` overrides
    AudioCodecSpec spec() const noexcept override { return AudioCodecSpec{}; }
    bool           is_decoder_ready() const noexcept override { return decoder_.is_ready(); }
    size_t         resident_vram_bytes() const noexcept override { return decoder_.resident_vram_bytes(); }

    std::unique_ptr<IAudioStreamState> create_stream_state(
        std::string* err_out = nullptr
    ) override;

    orbiq_status_t decode_chunk_async(
        cuda::DevicePtr    codes_tx10_dev,
        uint32_t           n_frames,
        IAudioStreamState* state,
        cuda::DevicePtr    pcm_f32_dev_out,
        cuda::StreamHandle dac_stream,
        std::string*       err_out = nullptr
    ) override;

    orbiq_status_t encode_wav_transient(
        const format::TorchZipReader& zip_reader,
        const DacTransientAllocator*  transient_alloc,
        std::span<const float>        pcm_44k1_mono,
        std::vector<int32_t>&         out_codes_tx10,
        uint32_t&                     out_frames,
        cuda::StreamHandle            stream  = nullptr,
        std::string*                  err_out = nullptr
    ) override;

private:
    const cuda::CudaDriver* driver_ = nullptr;
    DacDecoder              decoder_;
    DacEncoder              encoder_;
};

} // namespace orbiq::audio

#endif // ORBIQ_AUDIO_DAC_ENCODER_H
