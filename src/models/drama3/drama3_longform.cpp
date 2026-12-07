#include "models/drama3/drama3_longform.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace orbiq::models::drama3 {
namespace {

constexpr double kPi = 3.14159265358979323846;

float cosine_fade_out_weight(size_t idx, size_t len) noexcept {
    if (len == 0u) return 0.0f;
    const double phase = kPi * (static_cast<double>(idx) + 0.5) / static_cast<double>(len);
    return static_cast<float>(0.5 * (1.0 + std::cos(phase)));
}

float cosine_fade_in_weight(size_t idx, size_t len) noexcept {
    return 1.0f - cosine_fade_out_weight(idx, len);
}

double compute_pcm_rms(std::span<const float> pcm) noexcept {
    if (pcm.empty()) return 0.0;
    double sum_sq = 0.0;
    for (float x : pcm) {
        if (!std::isfinite(x)) return 0.0;
        sum_sq += static_cast<double>(x) * static_cast<double>(x);
    }
    return std::sqrt(sum_sq / static_cast<double>(pcm.size()));
}

// Approximate token budget needed for a text string so `[Reference 2]` leaves ample room for decode.
uint32_t approx_text_rows(std::string_view s) noexcept {
    return static_cast<uint32_t>(s.size() / 2u + 24u);
}

// Returns true if `cand` is strictly better than `best`.
bool is_better_attempt(
    const ChunkAttemptResult& cand,
    const ChunkAttemptResult& best,
    uint32_t                  min_expected_frames,
    float                     silence_rms_threshold
) noexcept {
    if (cand.status != ORBIQ_OK) return false;
    if (best.status != ORBIQ_OK) return true;

    const auto score_tier = [&](const ChunkAttemptResult& a) -> int {
        const bool silent = !a.pcm.empty() && a.pcm_rms < static_cast<double>(silence_rms_threshold);
        if (a.abort_reason == GuardAbortReason::None && !a.early_eos && a.frames > 0u && !silent) {
            return 4; // Fully clean
        }
        if (a.abort_reason == GuardAbortReason::AcousticStall || silent || a.frames == 0u) {
            return 1; // Silent / clipped / empty
        }
        // Trimmable loop/stall that already covers the sentence
        if ((a.abort_reason == GuardAbortReason::PhraseLoop ||
             a.abort_reason == GuardAbortReason::TokenStall) &&
            a.trim_to_frame >= std::max<uint32_t>(min_expected_frames, 4u)) {
            return 3;
        }
        return 2; // Early EOS or very short loop
    };

    const int tc = score_tier(cand);
    const int tb = score_tier(best);
    if (tc != tb) return tc > tb;

    const uint32_t cand_eff = (cand.abort_reason == GuardAbortReason::None) ? cand.frames : cand.trim_to_frame;
    const uint32_t best_eff = (best.abort_reason == GuardAbortReason::None) ? best.frames : best.trim_to_frame;
    if (cand_eff != best_eff) return cand_eff > best_eff;

    return cand.pcm_rms > best.pcm_rms;
}

} // namespace

void PcmStitcher::reset() noexcept {
    pending_tail_.clear();
    pending_pause_ms_ = 0u;
    has_pending_      = false;
    total_emitted_    = 0ULL;
}

orbiq_status_t PcmStitcher::emit(
    const float*         samples,
    size_t               count,
    orbiq_pcm_callback_t pcm_cb,
    void*                user_data
) {
    if (count == 0u) return ORBIQ_OK;
    total_emitted_ += count;
    if (pcm_cb != nullptr) {
        if (pcm_cb(samples, count, sample_rate_, user_data) != 0) {
            return ORBIQ_ERR_CANCELLED;
        }
    }
    return ORBIQ_OK;
}

orbiq_status_t PcmStitcher::push_chunk(
    std::span<const float> chunk_pcm,
    uint32_t               pause_after_ms,
    bool                   is_last_chunk,
    orbiq_pcm_callback_t   pcm_cb,
    void*                  user_data
) {
    if (chunk_pcm.empty()) {
        if (is_last_chunk && has_pending_ && !pending_tail_.empty()) {
            const orbiq_status_t st = emit(pending_tail_.data(), pending_tail_.size(), pcm_cb, user_data);
            pending_tail_.clear();
            has_pending_ = false;
            return st;
        }
        if (has_pending_ && !is_last_chunk && pause_after_ms > 0u) {
            pending_pause_ms_ = std::max(pending_pause_ms_, pause_after_ms);
        }
        return ORBIQ_OK;
    }

    std::vector<float> working(chunk_pcm.begin(), chunk_pcm.end());

    if (has_pending_) {
        const size_t pause_samples =
            (static_cast<size_t>(sample_rate_) * static_cast<size_t>(pending_pause_ms_)) / 1000u;

        if (pause_samples > 0u) {
            // Fade out previous chunk tail cleanly into silence, emit pause, fade in current chunk head
            const size_t n_out = std::min<size_t>(crossfade_samples_, pending_tail_.size());
            if (n_out > 0u) {
                const size_t off = pending_tail_.size() - n_out;
                for (size_t k = 0u; k < n_out; ++k) {
                    pending_tail_[off + k] *= cosine_fade_out_weight(k, n_out);
                }
            }
            orbiq_status_t st = emit(pending_tail_.data(), pending_tail_.size(), pcm_cb, user_data);
            pending_tail_.clear();
            if (st != ORBIQ_OK) return st;

            std::vector<float> silence(pause_samples, 0.0f);
            st = emit(silence.data(), silence.size(), pcm_cb, user_data);
            if (st != ORBIQ_OK) return st;

            const size_t n_in = std::min<size_t>(crossfade_samples_, working.size());
            for (size_t k = 0u; k < n_in; ++k) {
                working[k] *= cosine_fade_in_weight(k, n_in);
            }
        } else {
            // Direct raised-cosine crossfade over overlap between `pending_tail_` and head of `working`
            const size_t xf = std::min<size_t>({
                static_cast<size_t>(crossfade_samples_),
                pending_tail_.size(),
                working.size()
            });
            if (pending_tail_.size() > xf) {
                const size_t lead = pending_tail_.size() - xf;
                const orbiq_status_t st = emit(pending_tail_.data(), lead, pcm_cb, user_data);
                if (st != ORBIQ_OK) return st;
            }
            const size_t tail_off = pending_tail_.size() - xf;
            for (size_t k = 0u; k < xf; ++k) {
                const float w_out = cosine_fade_out_weight(k, xf);
                const float w_in  = 1.0f - w_out;
                working[k] = pending_tail_[tail_off + k] * w_out + working[k] * w_in;
            }
            pending_tail_.clear();
        }
        has_pending_ = false;
    }

    if (is_last_chunk) {
        return emit(working.data(), working.size(), pcm_cb, user_data);
    }

    const size_t hold = std::min<size_t>(crossfade_samples_, working.size());
    const size_t body_len = working.size() - hold;
    if (body_len > 0u) {
        const orbiq_status_t st = emit(working.data(), body_len, pcm_cb, user_data);
        if (st != ORBIQ_OK) return st;
    }
    pending_tail_.assign(working.begin() + static_cast<std::ptrdiff_t>(body_len), working.end());
    pending_pause_ms_ = pause_after_ms;
    has_pending_      = true;
    return ORBIQ_OK;
}

bool build_rolling_reference(
    std::string_view            prev_text,
    std::span<const int32_t>    prev_codes_tx10,
    uint32_t                    num_codebooks,
    uint32_t                    max_frames,
    uint32_t                    frame_budget,
    tokenizer::Drama3Reference& out_ref
) {
    out_ref = tokenizer::Drama3Reference{};
    if (prev_text.empty() || num_codebooks == 0u || prev_codes_tx10.empty()) {
        return false;
    }
    const size_t total_frames = prev_codes_tx10.size() / num_codebooks;
    const uint32_t cap_frames = std::min<uint32_t>(
        static_cast<uint32_t>(total_frames),
        std::min(max_frames, frame_budget));
    if (cap_frames < 8u) {
        return false;
    }

    const size_t start_frame = total_frames - cap_frames;
    const size_t start_elem  = start_frame * num_codebooks;
    const size_t copy_elems  = static_cast<size_t>(cap_frames) * num_codebooks;

    out_ref.text        = std::string(prev_text);
    out_ref.n_codebooks = num_codebooks;
    out_ref.n_frames    = cap_frames;
    out_ref.codes_row_major.assign(
        prev_codes_tx10.begin() + static_cast<std::ptrdiff_t>(start_elem),
        prev_codes_tx10.begin() + static_cast<std::ptrdiff_t>(start_elem + copy_elems));
    return true;
}

orbiq_status_t LongFormSynthesizer::synthesize(
    std::span<const tokenizer::TextChunk>       chunks,
    std::span<const tokenizer::Drama3Reference> base_refs,
    const orbiq_tts_params_t&                   base_params,
    const LongFormConfig&                       cfg,
    const ChunkSynthFn&                         synth_fn,
    orbiq_pcm_callback_t                        pcm_cb,
    void*                                       user_data,
    orbiq_telemetry_t*                          out_telemetry,
    std::vector<int32_t>*                       out_codes_tx10,
    std::string*                                err_out
) {
    if (out_codes_tx10) out_codes_tx10->clear();
    if (chunks.empty()) {
        if (err_out) *err_out = "LongFormSynthesizer: no chunks to synthesize";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (!synth_fn) {
        if (err_out) *err_out = "LongFormSynthesizer: synth_fn must not be null";
        return ORBIQ_ERR_INVALID_ARG;
    }

    const auto t_all0 = std::chrono::steady_clock::now();

    orbiq_telemetry_t agg{};
    agg.struct_size = sizeof(orbiq_telemetry_t);

    uint32_t base_ref_rows = 0u;
    for (const auto& br : base_refs) {
        base_ref_rows += br.n_frames + approx_text_rows(br.text);
    }

    PcmStitcher stitcher(cfg.sample_rate, cfg.crossfade_samples);
    std::string prev_text;
    std::vector<int32_t> prev_codes;
    bool first_audio_sent = false;

    auto finalize_telemetry = [&]() {
        const auto t_now = std::chrono::steady_clock::now();
        agg.audio_samples = stitcher.total_emitted_samples();
        if (!first_audio_sent) {
            agg.ttfa_ms = std::chrono::duration<double, std::milli>(t_now - t_all0).count();
        }
        agg.tok_per_sec = (agg.decode_ms > 0.0)
            ? (static_cast<double>(agg.generated_tokens) * 1000.0 / agg.decode_ms)
            : 0.0;
        const double audio_ms = static_cast<double>(agg.audio_samples) * 1000.0 /
                                static_cast<double>(cfg.sample_rate);
        agg.audio_rtf = (agg.decode_ms > 0.0) ? (audio_ms / agg.decode_ms) : 0.0;
        if (out_telemetry != nullptr) *out_telemetry = agg;
    };

    for (size_t ci = 0u; ci < chunks.size(); ++ci) {
        const auto& chunk = chunks[ci];
        const ExpectedFrameRange exp =
            DecodeGuard::estimate_expected_frames(chunk.estimated_syllables, base_params.max_audio_frames);
        const uint32_t chunk_max_frames = (base_params.max_audio_frames > 0u)
            ? std::min(base_params.max_audio_frames, exp.max_frames)
            : exp.max_frames;

        // Prepare references: [Reference 1] = original voice ref, [Reference 2] = rolling tail of chunk i-1
        std::vector<tokenizer::Drama3Reference> chunk_refs(base_refs.begin(), base_refs.end());
        if (ci > 0u && !prev_text.empty() && !prev_codes.empty()) {
            const uint32_t fixed_rows =
                64u + base_ref_rows + approx_text_rows(prev_text) + approx_text_rows(chunk.text);
            const uint32_t needed_decode = chunk_max_frames + 32u;
            uint32_t frame_budget = 0u;
            if (cfg.max_seq_len > fixed_rows + needed_decode) {
                frame_budget = cfg.max_seq_len - fixed_rows - needed_decode;
            }
            tokenizer::Drama3Reference rolling_ref{};
            if (build_rolling_reference(
                    prev_text, prev_codes, cfg.num_codebooks,
                    cfg.rolling_ref_max_frames, frame_budget, rolling_ref)) {
                chunk_refs.push_back(std::move(rolling_ref));
            }
        }

        // Bounded retry loop (1 initial + up to `cfg.max_retries`)
        ChunkAttemptResult best{};
        best.status = ORBIQ_ERR_INTERNAL;
        bool has_best = false;
        GuardAbortReason prev_abort = GuardAbortReason::None;
        bool prev_early_eos = false;

        for (uint32_t attempt = 0u; attempt <= cfg.max_retries; ++attempt) {
            const RetryParams rp = DecodeGuard::next_retry_params(
                base_params.seed, base_params.temperature, base_params.repetition_penalty,
                attempt, prev_abort, prev_early_eos);

            DecodeGuard guard(cfg.guard);
            ChunkAttemptResult cand{};
            const orbiq_status_t st =
                synth_fn(chunk, chunk_refs, rp, chunk_max_frames, guard, cand, err_out);
            if (st == ORBIQ_ERR_CANCELLED) {
                finalize_telemetry();
                return ORBIQ_ERR_CANCELLED;
            }
            cand.status = st;

            if (st == ORBIQ_OK) {
                if (cand.abort_reason == GuardAbortReason::None) {
                    cand.abort_reason  = guard.abort_reason();
                    cand.trim_to_frame = guard.trim_to_frame();
                }
                if (cand.frames == 0u && cfg.num_codebooks > 0u && !cand.codes_tx10.empty()) {
                    cand.frames = static_cast<uint32_t>(cand.codes_tx10.size() / cfg.num_codebooks);
                }
                if (cand.pcm_rms == 0.0 && !cand.pcm.empty()) {
                    cand.pcm_rms = compute_pcm_rms(cand.pcm);
                }
                const uint32_t eff_frames =
                    (cand.abort_reason == GuardAbortReason::None) ? cand.frames : cand.trim_to_frame;
                cand.early_eos = DecodeGuard::is_early_eos(eff_frames, chunk, chunk_max_frames);
            }

            // Accumulate hardware cache / timing stats across executed attempts
            agg.active_tier          = cand.telemetry.active_tier;
            agg.prefill_ms          += cand.telemetry.prefill_ms;
            agg.decode_ms           += cand.telemetry.decode_ms;
            agg.expert_cache_hits   += cand.telemetry.expert_cache_hits;
            agg.expert_cache_misses += cand.telemetry.expert_cache_misses;
            agg.peak_vram_bytes      = std::max(agg.peak_vram_bytes, cand.telemetry.peak_vram_bytes);
            agg.peak_ram_bytes       = std::max(agg.peak_ram_bytes, cand.telemetry.peak_ram_bytes);
            if (cand.telemetry.gpu_clock_mhz > 0u) agg.gpu_clock_mhz = cand.telemetry.gpu_clock_mhz;
            if (cand.telemetry.gpu_temp_c > 0u) agg.gpu_temp_c = cand.telemetry.gpu_temp_c;

            if (!has_best || is_better_attempt(cand, best, exp.min_frames, cfg.guard.silence_rms_threshold)) {
                best     = std::move(cand);
                has_best = true;
            }

            if (best.status != ORBIQ_OK) {
                finalize_telemetry();
                return best.status;
            }

            const bool silent =
                !best.pcm.empty() && best.pcm_rms < static_cast<double>(cfg.guard.silence_rms_threshold);
            const bool clean = (best.abort_reason == GuardAbortReason::None) && !best.early_eos &&
                               best.frames > 0u && !silent;
            if (clean) {
                break;
            }

            prev_abort     = best.abort_reason;
            prev_early_eos = best.early_eos;
        }

        if (!has_best || best.status != ORBIQ_OK) {
            finalize_telemetry();
            return has_best ? best.status : ORBIQ_ERR_INTERNAL;
        }

        // Cleanly trim any repeated/stalled tail before stitching & rolling context
        if (best.abort_reason != GuardAbortReason::None) {
            const size_t keep_codes = static_cast<size_t>(best.trim_to_frame) * cfg.num_codebooks;
            if (keep_codes < best.codes_tx10.size()) {
                best.codes_tx10.resize(keep_codes);
            }
            const size_t keep_pcm = static_cast<size_t>(best.trim_to_frame) * cfg.hop_length;
            if (keep_pcm < best.pcm.size()) {
                best.pcm.resize(keep_pcm);
            }
            best.frames = std::min(best.frames, best.trim_to_frame);
        }

        agg.prompt_tokens    += best.telemetry.prompt_tokens;
        agg.generated_tokens += best.frames;

        if (!best.codes_tx10.empty()) {
            prev_text  = chunk.text;
            prev_codes = best.codes_tx10;
        }
        if (out_codes_tx10 != nullptr && !best.codes_tx10.empty()) {
            out_codes_tx10->insert(out_codes_tx10->end(), best.codes_tx10.begin(), best.codes_tx10.end());
        }

        const bool is_last = (ci + 1u == chunks.size());
        const orbiq_status_t st_emit = stitcher.push_chunk(
            best.pcm, chunk.pause_after_ms, is_last, pcm_cb, user_data);
        if (!first_audio_sent && stitcher.total_emitted_samples() > 0ULL) {
            first_audio_sent = true;
            agg.ttfa_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_all0).count();
        }
        if (st_emit != ORBIQ_OK) {
            finalize_telemetry();
            return st_emit;
        }
    }

    finalize_telemetry();
    return ORBIQ_OK;
}

orbiq_status_t LongFormSynthesizer::stitch_chunks(
    std::span<const std::span<const float>> chunks_pcm,
    std::span<const uint32_t>               pauses_after_ms,
    uint32_t                                sample_rate,
    uint32_t                                crossfade_samples,
    std::vector<float>&                     out_pcm
) {
    out_pcm.clear();
    if (chunks_pcm.empty()) return ORBIQ_OK;
    if (pauses_after_ms.size() < chunks_pcm.size()) return ORBIQ_ERR_INVALID_ARG;

    auto collect_cb = [](const float* samples, size_t count, uint32_t, void* ud) -> int {
        auto* dst = static_cast<std::vector<float>*>(ud);
        if (samples && count > 0u) {
            dst->insert(dst->end(), samples, samples + count);
        }
        return 0;
    };

    PcmStitcher stitcher(sample_rate, crossfade_samples);
    for (size_t i = 0u; i < chunks_pcm.size(); ++i) {
        const bool is_last = (i + 1u == chunks_pcm.size());
        const orbiq_status_t st = stitcher.push_chunk(
            chunks_pcm[i], pauses_after_ms[i], is_last, collect_cb, &out_pcm);
        if (st != ORBIQ_OK) return st;
    }
    return ORBIQ_OK;
}

} // namespace orbiq::models::drama3
