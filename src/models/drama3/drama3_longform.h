#ifndef ORBIQ_MODELS_DRAMA3_DRAMA3_LONGFORM_H
#define ORBIQ_MODELS_DRAMA3_DRAMA3_LONGFORM_H

#include "models/drama3/drama3_decode_guard.h"
#include "orbiq/engine.h"
#include "tokenizer/drama3_prompt.h"
#include "tokenizer/text_chunker.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace orbiq::models::drama3 {

struct LongFormConfig {
    tokenizer::ChunkerConfig chunker{};
    DecodeGuardConfig        guard{};
    uint32_t                 max_retries            = 2u;
    uint32_t                 rolling_ref_max_frames = 75u;    // ~3.5s @ 21.53 fps
    uint32_t                 crossfade_samples      = 660u;   // 15 ms @ 44.1 kHz
    uint32_t                 sample_rate            = 44100u;
    uint32_t                 hop_length             = 2048u;
    uint32_t                 num_codebooks          = 10u;
    uint32_t                 max_seq_len            = 2048u;
};

struct ChunkAttemptResult {
    orbiq_status_t       status        = ORBIQ_OK;
    std::vector<int32_t> codes_tx10;
    std::vector<float>   pcm;
    uint32_t             frames        = 0u;
    GuardAbortReason     abort_reason  = GuardAbortReason::None;
    uint32_t             trim_to_frame = 0u;
    bool                 early_eos     = false;
    double               pcm_rms       = 0.0;
    orbiq_telemetry_t    telemetry{};
};

// Streaming cosine crossfade + natural pause PCM stitcher.
//   - When `pause_after_ms == 0`: direct raised-cosine crossfade over `crossfade_samples`
//     (output length = len(A) + len(B) - overlap).
//   - When `pause_after_ms > 0`: smooth cosine fade-out on tail of A -> exact silence ->
//     smooth cosine fade-in on head of B (output length = len(A) + pause_samples + len(B)).
class PcmStitcher {
public:
    explicit PcmStitcher(uint32_t sample_rate = 44100u, uint32_t crossfade_samples = 660u) noexcept
        : sample_rate_(sample_rate), crossfade_samples_(crossfade_samples) {}

    void reset() noexcept;

    orbiq_status_t push_chunk(
        std::span<const float> chunk_pcm,
        uint32_t               pause_after_ms,
        bool                   is_last_chunk,
        orbiq_pcm_callback_t   pcm_cb,
        void*                  user_data
    );

    uint64_t total_emitted_samples() const noexcept { return total_emitted_; }

private:
    orbiq_status_t emit(
        const float*         samples,
        size_t               count,
        orbiq_pcm_callback_t pcm_cb,
        void*                user_data
    );

    uint32_t           sample_rate_       = 44100u;
    uint32_t           crossfade_samples_ = 660u;
    std::vector<float> pending_tail_;
    uint32_t           pending_pause_ms_  = 0u;
    bool               has_pending_       = false;
    uint64_t           total_emitted_     = 0ULL;
};

// Builds a rolling `[Reference 2]` from the previous chunk's text and tail RVQ codes,
// clamped to `<= min(max_frames, frame_budget)` frames.
bool build_rolling_reference(
    std::string_view              prev_text,
    std::span<const int32_t>      prev_codes_tx10,
    uint32_t                      num_codebooks,
    uint32_t                      max_frames,
    uint32_t                      frame_budget,
    tokenizer::Drama3Reference&   out_ref
);

// Orchestrates multi-chunk long-form TTS with rolling `[Reference 2]` prosody context,
// `DecodeGuard` monitoring, bounded retry (up to `max_retries`), loop-tail trimming,
// 15 ms cosine crossfade + pause stitching, immediate cancellation, and telemetry aggregation.
class LongFormSynthesizer {
public:
    using ChunkSynthFn = std::function<orbiq_status_t(
        const tokenizer::TextChunk&                 chunk,
        std::span<const tokenizer::Drama3Reference> refs,
        const RetryParams&                          retry_params,
        uint32_t                                    chunk_max_frames,
        DecodeGuard&                                guard,
        ChunkAttemptResult&                         out_attempt,
        std::string*                                err_out
    )>;

    static orbiq_status_t synthesize(
        std::span<const tokenizer::TextChunk>       chunks,
        std::span<const tokenizer::Drama3Reference> base_refs,
        const orbiq_tts_params_t&                   base_params,
        const LongFormConfig&                       cfg,
        const ChunkSynthFn&                         synth_fn,
        orbiq_pcm_callback_t                        pcm_cb,
        void*                                       user_data,
        orbiq_telemetry_t*                          out_telemetry,
        std::vector<int32_t>*                       out_codes_tx10 = nullptr,
        std::string*                                err_out        = nullptr
    );

    // Convenience helper for stitching pre-rendered PCM chunks into a single contiguous buffer.
    static orbiq_status_t stitch_chunks(
        std::span<const std::span<const float>> chunks_pcm,
        std::span<const uint32_t>               pauses_after_ms,
        uint32_t                                sample_rate,
        uint32_t                                crossfade_samples,
        std::vector<float>&                     out_pcm
    );
};

} // namespace orbiq::models::drama3

#endif // ORBIQ_MODELS_DRAMA3_DRAMA3_LONGFORM_H
