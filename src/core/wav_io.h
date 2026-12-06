#ifndef ORBIQ_CORE_WAV_IO_H
#define ORBIQ_CORE_WAV_IO_H

#include "orbiq/engine.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace orbiq::core {

struct WavInfo {
    uint32_t sample_rate     = 0u;
    uint16_t channels        = 0u;
    uint16_t bits_per_sample = 0u;
    uint16_t audio_format    = 0u; // 1 = PCM, 3 = IEEE float
    size_t   num_frames      = 0u;
};

struct VoiceRefPreprocessOptions {
    float    peak_limit_threshold = 0.99f;
    float    peak_target          = 0.95f;
    float    rms_silence_floor    = 0.003162f; // -50 dBFS
    float    rms_lift_threshold   = 0.050119f; // -26 dBFS
    float    rms_target           = 0.10f;     // -20 dBFS
    uint32_t hop_align            = 2048u;
    uint32_t tail_fade_samples    = 220u;      // ~5 ms @ 44.1 kHz
};

// Zero-dependency WAV reader/writer with automatic downmix to mono and
// polyphase Kaiser-windowed sinc resampling to 44.1 kHz (`DacDecoder` / `DacEncoder` native rate).
class WavIo {
public:
    static constexpr uint32_t kTargetSampleRate = 44100u;
    static constexpr uint32_t kMinSampleRate    = 8000u;
    static constexpr uint32_t kMaxSampleRate    = 192000u;
    static constexpr uint32_t kMaxDurationSec   = 60u;

    static void preprocess_voice_reference(
        std::vector<float>&              pcm,
        const VoiceRefPreprocessOptions& opts = {}
    );

    static orbiq_status_t read_mono_44k1(
        const std::string&  path_utf8,
        std::vector<float>& out_f32,
        WavInfo*            out_src_info = nullptr,
        std::string*        err_out = nullptr
    );

    static orbiq_status_t read_mono_44k1(
        std::span<const uint8_t> wav_bytes,
        std::vector<float>&      out_f32,
        WavInfo*                 out_src_info = nullptr,
        std::string*             err_out = nullptr
    );

    static orbiq_status_t encode_pcm16_bytes(
        std::span<const float> pcm_f32,
        uint32_t               sample_rate,
        std::vector<uint8_t>&  out_wav_bytes,
        std::string*           err_out = nullptr
    );

    static orbiq_status_t write_pcm16(
        const std::string&     path_utf8,
        std::span<const float> pcm_f32,
        uint32_t               sample_rate = kTargetSampleRate,
        std::string*           err_out = nullptr
    );

    static orbiq_status_t write_float32(
        const std::string&     path_utf8,
        std::span<const float> pcm_f32,
        uint32_t               sample_rate = kTargetSampleRate,
        std::string*           err_out = nullptr
    );

    static std::vector<float> resample_sinc(
        std::span<const float> src_mono,
        uint32_t               src_rate,
        uint32_t               dst_rate
    );
};

} // namespace orbiq::core

#endif // ORBIQ_CORE_WAV_IO_H
