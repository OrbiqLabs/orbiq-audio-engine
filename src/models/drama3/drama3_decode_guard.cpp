#include "models/drama3/drama3_decode_guard.h"

#include <algorithm>
#include <cmath>

namespace orbiq::models::drama3 {

void DecodeGuard::reset() {
    c0_history_.clear();
    acoustic_decoded_frames_ = 0u;
    acoustic_stall_frames_   = 0u;
    abort_reason_            = GuardAbortReason::None;
    trim_to_frame_           = 0u;
    detected_period_         = 0u;
}

GuardAbortReason DecodeGuard::check_short_stall() noexcept {
    const uint32_t n = static_cast<uint32_t>(c0_history_.size());
    const uint32_t min_len = std::max<uint32_t>(cfg_.short_stall_min_frames, 4u);
    if (n < min_len) return GuardAbortReason::None;

    const uint32_t max_p = std::min<uint32_t>(cfg_.short_stall_max_period, n / 2u);
    for (uint32_t p = 1u; p <= max_p; ++p) {
        uint32_t eq_count = 0u;
        for (uint32_t i = n - 1u; i >= p; --i) {
            if (c0_history_[i] != c0_history_[i - p]) break;
            ++eq_count;
            if (i == p) break;
        }
        const uint32_t run_len = (eq_count > 0u) ? (eq_count + p) : 0u;
        if (run_len >= min_len) {
            const uint32_t run_start = n - run_len;
            abort_reason_    = GuardAbortReason::TokenStall;
            detected_period_ = p;
            trim_to_frame_   = run_start + p;
            return abort_reason_;
        }
    }
    return GuardAbortReason::None;
}

GuardAbortReason DecodeGuard::check_phrase_loop() noexcept {
    const uint32_t n = static_cast<uint32_t>(c0_history_.size());
    const uint32_t min_periods = std::max<uint32_t>(cfg_.phrase_loop_min_periods, 2u);
    const uint32_t min_p = std::max<uint32_t>(cfg_.phrase_loop_min_period, 4u);
    const uint32_t max_p = std::min<uint32_t>(cfg_.phrase_loop_max_period, n / min_periods);
    if (max_p < min_p) return GuardAbortReason::None;

    const float ratio = std::clamp(cfg_.phrase_loop_min_match, 0.5f, 1.0f);

    for (uint32_t p = min_p; p <= max_p; ++p) {
        const uint32_t req_matches =
            static_cast<uint32_t>(std::ceil(static_cast<double>(p) * static_cast<double>(ratio) - 1e-9));
        const uint32_t max_mismatches = p - std::min(p, req_matches);

        bool all_periods_match = true;
        for (uint32_t rep = 1u; rep < min_periods; ++rep) {
            const uint32_t off_prev = n - (rep + 1u) * p;
            const uint32_t off_cur  = n - rep * p;
            // Require the period boundary token at offset 0 to match so a partial
            // (0.85 * P) overlap does not fire before the full P-frame period completes.
            if (c0_history_[off_prev] != c0_history_[off_cur]) {
                all_periods_match = false;
                break;
            }
            uint32_t mismatches = 0u;
            for (uint32_t k = 1u; k < p; ++k) {
                if (c0_history_[off_prev + k] != c0_history_[off_cur + k]) {
                    ++mismatches;
                    if (mismatches > max_mismatches) {
                        all_periods_match = false;
                        break;
                    }
                }
            }
            if (!all_periods_match) break;
        }
        if (!all_periods_match) continue;

        // Require at least 2 distinct semantic codes inside the tail period to avoid
        // misclassifying a constant token stall as a multi-second phrase loop.
        const int32_t first_tok = c0_history_[n - p];
        bool has_distinct = false;
        for (uint32_t k = 1u; k < p; ++k) {
            if (c0_history_[n - p + k] != first_tok) {
                has_distinct = true;
                break;
            }
        }
        if (!has_distinct) continue;

        abort_reason_    = GuardAbortReason::PhraseLoop;
        detected_period_ = p;
        trim_to_frame_   = n - (min_periods - 1u) * p;
        return abort_reason_;
    }

    return GuardAbortReason::None;
}

GuardAbortReason DecodeGuard::on_frame(int32_t c0, float chunk_rms) {
    if (abort_reason_ != GuardAbortReason::None) {
        return abort_reason_;
    }

    c0_history_.push_back(c0);

    if (chunk_rms >= 0.0f) {
        ++acoustic_decoded_frames_;
        const bool bad_rms = !std::isfinite(chunk_rms) ||
                             chunk_rms < cfg_.silence_rms_threshold ||
                             chunk_rms > cfg_.clipping_rms_threshold;
        if (bad_rms) {
            ++acoustic_stall_frames_;
            if (acoustic_stall_frames_ > cfg_.acoustic_stall_max_frames) {
                abort_reason_    = GuardAbortReason::AcousticStall;
                detected_period_ = 0u;
                trim_to_frame_   = (acoustic_decoded_frames_ > acoustic_stall_frames_)
                    ? (acoustic_decoded_frames_ - acoustic_stall_frames_)
                    : 0u;
                return abort_reason_;
            }
        } else {
            acoustic_stall_frames_ = 0u;
        }
    }

    if (check_short_stall() != GuardAbortReason::None) {
        return abort_reason_;
    }
    if (check_phrase_loop() != GuardAbortReason::None) {
        return abort_reason_;
    }

    return GuardAbortReason::None;
}

GuardAbortReason DecodeGuard::on_acoustic_chunk(
    float    chunk_rms,
    float    flat_clip_ratio,
    uint32_t num_frames
) noexcept {
    if (abort_reason_ != GuardAbortReason::None || num_frames == 0u) {
        return abort_reason_;
    }

    acoustic_decoded_frames_ += num_frames;

    const bool bad = !std::isfinite(chunk_rms) ||
                     chunk_rms < cfg_.silence_rms_threshold ||
                     chunk_rms > cfg_.clipping_rms_threshold ||
                     flat_clip_ratio >= cfg_.flat_clip_ratio_threshold;
    if (bad) {
        acoustic_stall_frames_ += num_frames;
        if (acoustic_stall_frames_ > cfg_.acoustic_stall_max_frames) {
            abort_reason_    = GuardAbortReason::AcousticStall;
            detected_period_ = 0u;
            trim_to_frame_   = (acoustic_decoded_frames_ > acoustic_stall_frames_)
                ? (acoustic_decoded_frames_ - acoustic_stall_frames_)
                : 0u;
        }
    } else {
        acoustic_stall_frames_ = 0u;
    }

    return abort_reason_;
}

ExpectedFrameRange DecodeGuard::estimate_expected_frames(
    uint32_t estimated_syllables,
    uint32_t max_audio_frames_cap
) noexcept {
    ExpectedFrameRange r{};
    if (estimated_syllables <= 3u) {
        r.min_frames = 0u;
        r.max_frames = (max_audio_frames_cap > 0u) ? std::min(max_audio_frames_cap, 128u) : 128u;
        return r;
    }

    // ~21.53 fps @ 44.1 kHz / 2048 hop; fast VI/EN speech <= 6.5 syl/s -> >= ~1.6 frames/syllable lower bound
    r.min_frames = std::max<uint32_t>(
        4u, static_cast<uint32_t>(std::floor(static_cast<double>(estimated_syllables) * 1.6)));
    r.max_frames = std::max<uint32_t>(
        r.min_frames + 64u,
        static_cast<uint32_t>(std::ceil(static_cast<double>(estimated_syllables) * 8.0)) + 64u);

    if (max_audio_frames_cap > 0u) {
        r.max_frames = std::min(r.max_frames, max_audio_frames_cap);
    }
    return r;
}

bool DecodeGuard::is_early_eos(
    uint32_t                    generated_frames,
    const tokenizer::TextChunk& chunk,
    uint32_t                    max_audio_frames_cap
) noexcept {
    const ExpectedFrameRange r = estimate_expected_frames(chunk.estimated_syllables, max_audio_frames_cap);
    if (r.min_frames == 0u) return false;
    if (max_audio_frames_cap > 0u &&
        (max_audio_frames_cap <= r.min_frames || generated_frames >= max_audio_frames_cap)) {
        return false;
    }
    return generated_frames < r.min_frames;
}

RetryParams DecodeGuard::next_retry_params(
    uint64_t         base_seed,
    float            base_temperature,
    float            base_rep_penalty,
    uint32_t         attempt_index,
    GuardAbortReason prev_abort,
    bool             prev_early_eos
) noexcept {
    const uint64_t effective_seed = (base_seed != 0ULL) ? base_seed : 42ULL;
    const float    effective_temp = (base_temperature >= 0.0f) ? base_temperature : 0.7f;
    const float    effective_rep  = (base_rep_penalty > 1.0f) ? base_rep_penalty : 1.0f;

    if (attempt_index == 0u) {
        return RetryParams{effective_seed, effective_temp, effective_rep};
    }

    RetryParams out{};
    out.seed = effective_seed ^
               (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(attempt_index) + 0xBF58476D1CE4E5B9ULL);
    if (out.seed == 0ULL) out.seed = 42ULL + attempt_index;

    if (prev_abort == GuardAbortReason::PhraseLoop || prev_abort == GuardAbortReason::TokenStall) {
        out.repetition_penalty = std::min(
            1.35f, std::max(1.05f, effective_rep) + 0.05f * static_cast<float>(attempt_index));
        out.temperature = (effective_temp > 0.0f)
            ? std::clamp(effective_temp + 0.08f * static_cast<float>(attempt_index), 0.1f, 1.0f)
            : 0.0f;
    } else if (prev_early_eos || prev_abort == GuardAbortReason::AcousticStall) {
        out.temperature = (effective_temp > 0.0f)
            ? std::clamp(effective_temp - 0.08f * static_cast<float>(attempt_index), 0.35f, 1.0f)
            : 0.0f;
        out.repetition_penalty = std::clamp(
            effective_rep - 0.02f * static_cast<float>(attempt_index), 1.0f, 1.35f);
    } else {
        out.temperature        = effective_temp;
        out.repetition_penalty = effective_rep;
    }

    return out;
}

} // namespace orbiq::models::drama3
