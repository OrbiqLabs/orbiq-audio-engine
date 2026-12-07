#ifndef ORBIQ_MODELS_DRAMA3_DRAMA3_DECODE_GUARD_H
#define ORBIQ_MODELS_DRAMA3_DRAMA3_DECODE_GUARD_H

#include "tokenizer/text_chunker.h"

#include <cstdint>
#include <vector>

namespace orbiq::models::drama3 {

enum class GuardAbortReason : uint8_t {
    None          = 0,
    TokenStall    = 1,
    PhraseLoop    = 2,
    AcousticStall = 3
};

struct DecodeGuardConfig {
    uint32_t short_stall_min_frames    = 8u;
    uint32_t short_stall_max_period    = 3u;
    uint32_t phrase_loop_min_period    = 6u;
    uint32_t phrase_loop_max_period    = 160u;
    uint32_t phrase_loop_min_periods   = 2u;
    float    phrase_loop_min_match     = 0.85f;
    float    silence_rms_threshold     = 0.002f;
    float    clipping_rms_threshold    = 0.98f;
    float    flat_clip_ratio_threshold = 0.95f;
    uint32_t acoustic_stall_max_frames = 32u;
};

struct ExpectedFrameRange {
    uint32_t min_frames = 0u;
    uint32_t max_frames = 0u;
};

struct RetryParams {
    uint64_t seed               = 42ULL;
    float    temperature        = 0.7f;
    float    repetition_penalty = 1.05f;
};

// Incremental semantic-token & acoustic health monitor for Drama-3 TTS decoding:
//   - Short token stalls (period 1..3 repeating >= 8 frames)
//   - Long phrase periodicity loops (period 6..160 frames repeating >= 2 periods at >= 85% match)
//   - Extended acoustic stalls (silence < 0.002 RMS or flat-line clipping for > 32 consecutive frames)
//   - Exact `trim_to_frame` index so repeated/stalled tails can be cleanly discarded
//   - Conservative syllable-based Early-EOS / Anti-Skip estimator & deterministic retry policy
class DecodeGuard {
public:
    explicit DecodeGuard(const DecodeGuardConfig& cfg = {}) : cfg_(cfg) {}

    void reset();

    // Inspects next generated semantic token `c0` and optional per-frame RMS (`< 0.0f` if unavailable this frame).
    GuardAbortReason on_frame(int32_t c0, float chunk_rms = -1.0f);

    // Updates acoustic stall tracker when a multi-frame DAC chunk finishes decoding.
    GuardAbortReason on_acoustic_chunk(
        float    chunk_rms,
        float    flat_clip_ratio,
        uint32_t num_frames
    ) noexcept;

    GuardAbortReason abort_reason() const noexcept { return abort_reason_; }
    uint32_t         trim_to_frame() const noexcept {
        return (abort_reason_ == GuardAbortReason::None)
            ? static_cast<uint32_t>(c0_history_.size())
            : trim_to_frame_;
    }
    uint32_t detected_period() const noexcept { return detected_period_; }
    uint32_t frame_count() const noexcept { return static_cast<uint32_t>(c0_history_.size()); }

    static ExpectedFrameRange estimate_expected_frames(
        uint32_t estimated_syllables,
        uint32_t max_audio_frames_cap = 0u
    ) noexcept;

    static bool is_early_eos(
        uint32_t                    generated_frames,
        const tokenizer::TextChunk& chunk,
        uint32_t                    max_audio_frames_cap = 0u
    ) noexcept;

    static RetryParams next_retry_params(
        uint64_t         base_seed,
        float            base_temperature,
        float            base_rep_penalty,
        uint32_t         attempt_index,
        GuardAbortReason prev_abort,
        bool             prev_early_eos
    ) noexcept;

private:
    GuardAbortReason check_short_stall() noexcept;
    GuardAbortReason check_phrase_loop() noexcept;

    DecodeGuardConfig    cfg_{};
    std::vector<int32_t> c0_history_;
    uint32_t             acoustic_decoded_frames_ = 0u;
    uint32_t             acoustic_stall_frames_   = 0u;
    GuardAbortReason     abort_reason_            = GuardAbortReason::None;
    uint32_t             trim_to_frame_           = 0u;
    uint32_t             detected_period_         = 0u;
};

} // namespace orbiq::models::drama3

#endif // ORBIQ_MODELS_DRAMA3_DRAMA3_DECODE_GUARD_H
