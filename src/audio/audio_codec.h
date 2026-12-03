#ifndef ORBIQ_AUDIO_AUDIO_CODEC_H
#define ORBIQ_AUDIO_AUDIO_CODEC_H

#include "backend/cuda/codec_backend.h"
#include "orbiq/engine.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace orbiq::format {
class TorchZipReader;
}

namespace orbiq::audio {

// Optional VRAM borrow/return hooks for `MemoryPlanner` / `ExpertLruCache` on 6 GB `Tier H`.
// If `alloc_fn`/`free_fn` are empty, callers default to direct `CudaDriver` allocation.
struct DacTransientAllocator {
    std::function<cuda::DevicePtr(size_t bytes)> alloc_fn;
    std::function<void(cuda::DevicePtr ptr)>     free_fn;
    std::function<void()>                        on_begin_fn;
    std::function<void()>                        on_end_fn;
};

struct AudioCodecSpec {
    uint32_t sample_rate   = 44100u;
    uint32_t hop_length    = 2048u;
    uint32_t num_codebooks = 10u;
};

// Abstract per-slot persistent causal streaming audio state (e.g., `DacStreamState`, ~16.5 MiB).
class IAudioStreamState {
public:
    virtual ~IAudioStreamState() = default;

    virtual bool           is_initialized() const noexcept = 0;
    virtual orbiq_status_t reset(cuda::StreamHandle stream = nullptr) = 0;
    virtual uint32_t       frame_pos() const noexcept = 0;
    virtual size_t         vram_bytes() const noexcept = 0;
};

// Abstract Layer-4 Audio Codec interface implemented by Causal Modded-DAC (`DacDecoder` + `DacEncoder`).
class IAudioCodec {
public:
    virtual ~IAudioCodec() = default;

    virtual AudioCodecSpec spec() const noexcept = 0;
    virtual bool           is_decoder_ready() const noexcept = 0;
    virtual size_t         resident_vram_bytes() const noexcept = 0;

    virtual std::unique_ptr<IAudioStreamState> create_stream_state(
        std::string* err_out = nullptr
    ) = 0;

    // Strictly causal sample-exact async chunk decode on dedicated `dac_stream`.
    // `codes_tx10_dev` is [n_frames, num_codebooks] int32 on device.
    // `pcm_f32_dev_out` receives `n_frames * hop_length` float32 samples on device.
    virtual orbiq_status_t decode_chunk_async(
        cuda::DevicePtr    codes_tx10_dev,
        uint32_t           n_frames,
        IAudioStreamState* state,
        cuda::DevicePtr    pcm_f32_dev_out,
        cuda::StreamHandle dac_stream,
        std::string*       err_out = nullptr
    ) = 0;

    // Zero-steady-state-VRAM transient voice-cloning reference encoder.
    // Guarantees RAII return of all borrowed VRAM on both success and failure paths.
    virtual orbiq_status_t encode_wav_transient(
        const format::TorchZipReader& zip_reader,
        const DacTransientAllocator*  transient_alloc,
        std::span<const float>        pcm_44k1_mono,
        std::vector<int32_t>&         out_codes_tx10,
        uint32_t&                     out_frames,
        cuda::StreamHandle            stream = nullptr,
        std::string*                  err_out = nullptr
    ) = 0;
};

} // namespace orbiq::audio

#endif // ORBIQ_AUDIO_AUDIO_CODEC_H
