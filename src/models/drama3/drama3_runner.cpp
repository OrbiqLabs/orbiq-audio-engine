#include "models/drama3/drama3_runner.h"

#include "core/sha256.h"
#include "core/wav_io.h"
#include "models/drama3/drama3_decode_guard.h"
#include "models/drama3/drama3_longform.h"
#include "models/drama3/drama3_mtp.h"
#include "tokenizer/text_chunker.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <utility>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace orbiq::models {

namespace {

namespace fs = std::filesystem;

uint64_t query_available_host_ram_bytes() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
        return static_cast<uint64_t>(ms.ullAvailPhys);
    }
    return 0ULL;
#else
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t val_kb = 0ULL;
    std::string unit;
    while (f >> key >> val_kb >> unit) {
        if (key == "MemAvailable:") return val_kb * 1024ULL;
    }
    return 0ULL;
#endif
}

uint64_t query_available_host_commit_bytes() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
        return static_cast<uint64_t>(ms.ullAvailPageFile);
    }
    return 0ULL;
#else
    return query_available_host_ram_bytes();
#endif
}

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

bool is_blank_utf8(std::string_view sv) noexcept {
    for (unsigned char ch : sv) {
        if (ch > 0x20u) return false;
        if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n' && ch != '\v' && ch != '\f') {
            return false;
        }
    }
    return true;
}

fs::path utf8_path(std::string_view p) {
    return fs::path(std::u8string_view(reinterpret_cast<const char8_t*>(p.data()), p.size()));
}

void copy_cstr(char* dst, size_t dst_cap, const std::string& src) noexcept {
    if (!dst || dst_cap == 0u) return;
    const size_t n = std::min(src.size(), dst_cap - 1u);
    if (n > 0u) std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

cuda::RasSampleParams make_sem_ras_params(const orbiq_tts_params_t& params) noexcept {
    const float   temp    = (params.temperature >= 0.0f) ? params.temperature : 0.7f;
    const float   top_p   = (params.top_p > 0.0f && params.top_p <= 1.0f) ? params.top_p : 0.8f;
    const int32_t top_k   = (params.top_k > 0u) ? static_cast<int32_t>(params.top_k) : 30;
    const float   rep_pen = (params.repetition_penalty > 1.0f) ? params.repetition_penalty : 1.0f;

    cuda::RasSampleParams sem_ras{};
    sem_ras.temperature        = temp;
    sem_ras.top_k              = top_k;
    sem_ras.top_p              = top_p;
    sem_ras.eps_cut            = 1e-3f;
    sem_ras.repetition_penalty = rep_pen;
    sem_ras.rep_window         = 32u;
    sem_ras.ras_window         = 16u;
    sem_ras.ras_max_repeats    = 1u;
    sem_ras.ras_temperature    = std::max(temp, 0.9f);
    sem_ras.ras_top_k          = std::max(top_k, 30);
    sem_ras.ras_top_p          = 0.9f;
    sem_ras.eos_index          = 0;
    sem_ras.update_ring        = true;
    return sem_ras;
}

cuda::RasSampleParams make_mtp_ras_params(const orbiq_tts_params_t& params) noexcept {
    const float   temp  = (params.temperature >= 0.0f) ? params.temperature : 0.7f;
    const float   top_p = (params.top_p > 0.0f && params.top_p <= 1.0f) ? params.top_p : 0.8f;
    const int32_t top_k = (params.top_k > 0u) ? static_cast<int32_t>(params.top_k) : 30;

    cuda::RasSampleParams rpar{};
    rpar.temperature        = temp;
    rpar.top_k              = top_k;
    rpar.top_p              = top_p;
    rpar.eps_cut            = 0.0f;
    rpar.repetition_penalty = 1.0f;
    rpar.rep_window         = 0u;
    rpar.ras_window         = 0u;
    rpar.eos_index          = -1;
    rpar.update_ring        = false;
    return rpar;
}

void compute_pcm_chunk_metrics(
    const float* hpcm,
    size_t       ns,
    float&       out_rms,
    float&       out_flat_ratio
) noexcept {
    double sum_sq = 0.0;
    size_t flat_or_clip = 0u;
    bool has_non_finite = false;
    for (size_t s = 0u; s < ns; ++s) {
        const float x = hpcm[s];
        if (!std::isfinite(x)) {
            has_non_finite = true;
        } else {
            sum_sq += static_cast<double>(x) * static_cast<double>(x);
        }
        if (!std::isfinite(x) || std::fabs(x) >= 0.999f ||
            (s > 0u && std::isfinite(hpcm[s - 1u]) && std::fabs(x) > 0.01f &&
             std::fabs(x - hpcm[s - 1u]) < 1e-6f)) {
            ++flat_or_clip;
        }
    }
    out_rms = has_non_finite
        ? std::numeric_limits<float>::quiet_NaN()
        : static_cast<float>(std::sqrt(sum_sq / static_cast<double>(ns)));
    out_flat_ratio = static_cast<float>(flat_or_clip) / static_cast<float>(ns);
}

orbiq_status_t deliver_dac_pcm_chunk(
    const float*                          hpcm,
    size_t                                ns,
    std::chrono::steady_clock::time_point t_start,
    bool&                                 first_audio_sent,
    orbiq_telemetry_t&                    tel,
    drama3::DecodeGuard*                  guard_opt,
    std::vector<float>*                   out_pcm,
    orbiq_pcm_callback_t                  pcm_cb,
    void*                                 user_data,
    std::atomic<bool>*                    cancel_flag
) {
    if (ns == 0u || hpcm == nullptr) return ORBIQ_OK;
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        return ORBIQ_ERR_CANCELLED;
    }
    if (guard_opt != nullptr) {
        float chunk_rms = 0.0f;
        float flat_ratio = 0.0f;
        compute_pcm_chunk_metrics(hpcm, ns, chunk_rms, flat_ratio);
        const uint32_t nf_dec = static_cast<uint32_t>(ns / audio::DacDecoder::kHopLength);
        guard_opt->on_acoustic_chunk(chunk_rms, flat_ratio, nf_dec);
    }
    if (!first_audio_sent) {
        first_audio_sent = true;
        tel.ttfa_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
    }
    tel.audio_samples += ns;
    if (out_pcm != nullptr) {
        out_pcm->insert(out_pcm->end(), hpcm, hpcm + ns);
    }
    if (pcm_cb != nullptr) {
        if (pcm_cb(hpcm, ns, audio::DacDecoder::kSampleRate, user_data) != 0) {
            return ORBIQ_ERR_CANCELLED;
        }
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        return ORBIQ_ERR_CANCELLED;
    }
    return ORBIQ_OK;
}

void apply_guard_trim(
    drama3::DecodeGuard*  guard_opt,
    uint32_t              n_cb,
    std::vector<int32_t>* out_codes_tx10,
    std::vector<float>*   out_pcm,
    orbiq_telemetry_t&    tel
) {
    if (guard_opt == nullptr || guard_opt->abort_reason() == drama3::GuardAbortReason::None) {
        return;
    }
    const uint32_t trim_to = guard_opt->trim_to_frame();
    if (out_codes_tx10 != nullptr) {
        const size_t keep_codes = static_cast<size_t>(trim_to) * n_cb;
        if (keep_codes < out_codes_tx10->size()) {
            out_codes_tx10->resize(keep_codes);
        }
    }
    if (out_pcm != nullptr) {
        const size_t keep_pcm = static_cast<size_t>(trim_to) * audio::DacDecoder::kHopLength;
        if (keep_pcm < out_pcm->size()) {
            out_pcm->resize(keep_pcm);
        }
    }
    tel.generated_tokens = std::min<uint64_t>(tel.generated_tokens, trim_to);
}

} // namespace

struct Drama3Runner::BatchJob {
    enum class Kind : uint8_t {
        SynthesizeSinglePass = 0,
        ResolveRefOnly       = 1,
        EncodeRef            = 2,
        EvalLogits           = 3,
    };

    Kind                                    kind = Kind::SynthesizeSinglePass;
    std::string                             text_utf8;
    orbiq_tts_params_t                      params{};
    std::string                             owned_ref_wav_path;
    std::vector<uint8_t>                    owned_ref_wav_bytes;
    std::string                             owned_ref_text;

    bool                                    has_pre_resolved_refs = false;
    std::vector<tokenizer::Drama3Reference> pre_resolved_refs;
    ResolvedRefContext                      pre_resolved_ref_ctx;

    std::vector<int32_t>*                   out_codes_tx10 = nullptr;
    std::vector<float>*                     out_pcm        = nullptr;
    orbiq_pcm_callback_t                    pcm_cb         = nullptr;
    void*                                   user_data      = nullptr;
    std::atomic<bool>*                      cancel_flag    = nullptr;
    drama3::DecodeGuard*                    guard_opt      = nullptr;

    // For EncodeRef / EvalLogits
    std::span<const float>                  in_pcm;
    uint32_t*                               out_frames     = nullptr;
    std::span<const int32_t>                in_token_ids;
    bool                                    force_sequential = false;
    uint32_t                                max_layers       = 0u;
    std::vector<float>*                     out_logits       = nullptr;

    // Completion
    std::mutex                              done_mu;
    std::condition_variable                 done_cv;
    bool                                    completed = false;
    orbiq_status_t                          status    = ORBIQ_OK;
    std::string                             error_msg;
    orbiq_telemetry_t                       telemetry{};
    ResolvedRefContext                      out_ref_ctx{};
};

std::unique_ptr<IModelRunner> create_drama3_runner() {
    return std::make_unique<Drama3Runner>();
}

drama3::Drama3ExecContext Drama3Runner::make_exec_ctx() noexcept {
    drama3::Drama3ExecContext c{
        cfg_,
        weights_,
        driver_,
        *codec_backend_,
        ops_,
        kv_pool_,
        expert_store_,
        expert_cache_,
        async_dma_,
        ws_,
        plan_.all_experts_resident,
        uva_zero_sync_mode_,
    };
    if (uva_zero_sync_mode_ && !expert_freq_.empty() &&
        expert_cache_.free_slot_count() > expert_cache_.quarantine_reserve() + 64u) {
        c.expert_freq_acc = &expert_freq_;
    }
    return c;
}

orbiq_status_t Drama3Runner::bulk_promote_hot_experts(
    cuda::StreamHandle stream,
    uint32_t           max_swaps,
    std::string*       err_out
) {
    if (!uva_zero_sync_mode_ || plan_.all_experts_resident || expert_freq_.empty()) {
        return ORBIQ_OK;
    }
    struct Cand {
        uint32_t freq;
        uint32_t L;
        uint32_t E;
    };
    const uint32_t num_L = cfg_.num_layers;
    const uint32_t num_E = cfg_.num_experts;
    std::vector<Cand> cands;
    cands.reserve(2048u);
    for (uint32_t L = 0u; L < num_L; ++L) {
        for (uint32_t E = 0u; E < num_E; ++E) {
            const uint32_t fr = expert_freq_[static_cast<size_t>(L) * num_E + E];
            if (fr == 0u) continue;
            if (expert_cache_.lookup_readonly(L, E)) continue;
            cands.push_back(Cand{fr, L, E});
        }
    }
    if (cands.empty()) return ORBIQ_OK;

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.freq > b.freq;
    });

    expert_cache_.begin_layer_epoch();
    uint32_t swaps_done = 0u;
    for (const Cand& c : cands) {
        const bool has_free = (expert_cache_.free_slot_count() > expert_cache_.quarantine_reserve());
        if (!has_free && (swaps_done >= max_swaps || c.freq < 2u)) break;
        const auto* desc = expert_store_.find(c.L, c.E);
        if (!desc || desc->is_empty_expert()) continue;
        bool promoted = false;
        const uint32_t seed_freq = c.freq;
        const orbiq_status_t st = async_dma_.promote_expert_lfu_async(
            *desc, expert_cache_, seed_freq, stream, &promoted, err_out);
        if (st != ORBIQ_OK) {
            if (stream) (void)driver_.stream_synchronize(stream);
            return st;
        }
        if (promoted && !has_free) ++swaps_done;
    }
    return ORBIQ_OK;
}

orbiq_status_t Drama3Runner::process_step_topk_and_promote(
    cuda::StreamHandle          stream,
    uint32_t                    batch_lanes,
    drama3::Drama3ProfileStats* prof,
    uint32_t*                   out_promoted,
    std::string*                err_out
) {
    return process_step_topk_internal(
        stream, static_cast<const int32_t*>(ws_.h_step_topk_pinned.host_ptr()),
        batch_lanes, prof, false, nullptr, out_promoted, err_out);
}

orbiq_status_t Drama3Runner::process_step_topk_and_promote_staged(
    cuda::StreamHandle          stream,
    const int32_t*              topk_ids_host,
    uint32_t                    batch_lanes,
    drama3::Drama3ProfileStats* prof,
    std::vector<uint32_t>*      out_evicted_slots,
    uint32_t*                   out_promoted,
    std::string*                err_out
) {
    return process_step_topk_internal(
        stream, topk_ids_host, batch_lanes, prof, true, out_evicted_slots, out_promoted, err_out);
}

orbiq_status_t Drama3Runner::process_step_topk_internal(
    cuda::StreamHandle          stream,
    const int32_t*              ids,
    uint32_t                    batch_lanes,
    drama3::Drama3ProfileStats* prof,
    bool                        staged,
    std::vector<uint32_t>*      out_evicted_slots,
    uint32_t*                   out_promoted,
    std::string*                err_out
) {
    if (out_promoted) *out_promoted = 0u;
    if (!uva_zero_sync_mode_ || plan_.all_experts_resident || !ids) return ORBIQ_OK;

    const uint32_t num_L = cfg_.num_layers;
    const uint32_t num_E = cfg_.num_experts;
    const uint32_t K     = cfg_.top_k;
    const uint32_t BL    = std::max<uint32_t>(batch_lanes, 1u);

    expert_cache_.begin_layer_epoch();

    scratch_misses_.clear();
    const size_t cap = static_cast<size_t>(num_L) * BL * K;
    if (scratch_misses_.capacity() < cap) scratch_misses_.reserve(cap);

    for (uint32_t L = 0u; L < num_L; ++L) {
        if (!weights_.layers()[L].has_routed_moe) continue;
        const size_t base = static_cast<size_t>(L) * BL * K;
        for (uint32_t k = 0u; k < BL * K; ++k) {
            const int32_t eid = ids[base + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_E) continue;
            const uint32_t ue = static_cast<uint32_t>(eid);
            const size_t fi = static_cast<size_t>(L) * num_E + ue;
            if (fi < expert_freq_.size() && expert_freq_[fi] < 255u) {
                ++expert_freq_[fi];
            }
            if (prof != nullptr && !prof->expert_freq.empty() && fi < prof->expert_freq.size()) {
                ++prof->expert_freq[fi];
            }
            if (!expert_cache_.record_external_access(L, ue)) {
                scratch_misses_.push_back(MissCand{expert_freq_[fi], L, ue});
            }
        }
    }

    ++decode_token_counter_;
    if ((decode_token_counter_ & 127ULL) == 0ULL) {
        for (uint32_t& fr : expert_freq_) {
            if (fr > 1u) fr = std::max<uint32_t>(1u, fr >> 1u);
        }
        expert_cache_.decay_frequencies();
    }

    if (scratch_misses_.empty()) return ORBIQ_OK;

    std::sort(scratch_misses_.begin(), scratch_misses_.end(),
              [](const MissCand& a, const MissCand& b) { return a.freq > b.freq; });

    const uint32_t reserve_lim = staged ? expert_cache_.quarantine_reserve() : 0u;
    const bool     cache_full  = (expert_cache_.free_slot_count() <= reserve_lim);
    const uint32_t max_prom    = cache_full ? 16u : (staged ? 32u : 64u);
    const uint32_t min_evict_f = (decode_token_counter_ < 256ULL) ? 2u : 3u;
    uint32_t promoted_cnt = 0u;
    for (size_t i = 0u; i < scratch_misses_.size() && promoted_cnt < max_prom; ++i) {
        const MissCand& m = scratch_misses_[i];
        // When cache is full, only evict resident experts once a missing expert proves sustained frequency
        // (`>= 2` during initial ramp, `>= 3` steady-state), curbing PCIe DMA churn and 2-hit blips.
        if (cache_full && m.freq < min_evict_f) break;
        const auto* desc = expert_store_.find(m.L, m.E);
        if (!desc || desc->is_empty_expert()) continue;
        bool promoted = false;
        if (staged) {
            uint32_t evicted_slot = runtime::ExpertLruCache::kInvalidSlot;
            const orbiq_status_t st = async_dma_.promote_expert_lfu_staged_async(
                *desc, expert_cache_, m.freq, stream, &evicted_slot, &promoted, err_out);
            if (st != ORBIQ_OK) {
                if (stream) (void)driver_.stream_synchronize(stream);
                if (evicted_slot != runtime::ExpertLruCache::kInvalidSlot) {
                    expert_cache_.retire_slot(evicted_slot);
                }
                return st;
            }
            if (promoted && evicted_slot != runtime::ExpertLruCache::kInvalidSlot && out_evicted_slots) {
                out_evicted_slots->push_back(evicted_slot);
            }
        } else {
            const orbiq_status_t st = async_dma_.promote_expert_lfu_async(
                *desc, expert_cache_, m.freq, stream, &promoted, err_out);
            if (st != ORBIQ_OK) {
                if (stream) (void)driver_.stream_synchronize(stream);
                return st;
            }
        }
        if (promoted) ++promoted_cnt;
    }
    if (out_promoted) *out_promoted = promoted_cnt;
    return ORBIQ_OK;
}

void Drama3Runner::track_vram_peak() noexcept {
    if (!driver_.is_open()) return;
    const uint64_t exact_live = driver_.live_alloc_bytes();
    const uint64_t exact_peak = driver_.peak_alloc_bytes();
    vram_used_bytes_.store(exact_live, std::memory_order_release);
    uint64_t reported_peak = exact_peak;
    const uint64_t free_open = vram_free_at_open_.load(std::memory_order_acquire);
    uint64_t f = 0ULL, t = 0ULL;
    if (driver_.mem_get_info(&f, &t) == ORBIQ_OK && free_open > f) {
        const uint64_t delta_used = free_open - f;
#if defined(_WIN32)
        // On Windows WDDM, cuMemGetInfo reflects system-wide GPU memory and saturates to f == 0
        // whenever desktop/other processes + our engine exceed the WDDM local quota (~5,103 MiB on 6 GB).
        // Use cuMemGetInfo delta when unpolluted (f > 0 and within 384 MiB of exact_peak);
        // otherwise add a conservative 192 MiB CUDA-context/PTX/graph overhead estimate.
        constexpr uint64_t kWddmMaxDriverDelta = 384ULL * 1024ULL * 1024ULL;
        constexpr uint64_t kDriverOverheadEst  = 192ULL * 1024ULL * 1024ULL;
        if (f > 0ULL && delta_used >= exact_peak && delta_used <= exact_peak + kWddmMaxDriverDelta) {
            reported_peak = delta_used;
        } else {
            reported_peak = exact_peak + kDriverOverheadEst;
        }
#else
        reported_peak = std::max(exact_peak, delta_used);
#endif
    }
    const uint64_t candidate = std::max(reported_peak, exact_live);
    uint64_t prev = peak_vram_bytes_.load(std::memory_order_relaxed);
    while (prev < candidate &&
           !peak_vram_bytes_.compare_exchange_weak(prev, candidate,
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_relaxed)) {
    }
}

orbiq_telemetry_t Drama3Runner::last_telemetry() const noexcept {
    std::lock_guard<std::mutex> lk(telemetry_mu_);
    return last_telemetry_;
}

void Drama3Runner::record_last_telemetry(const orbiq_telemetry_t& tel) noexcept {
    std::lock_guard<std::mutex> lk(telemetry_mu_);
    last_telemetry_ = tel;
}

void Drama3Runner::stop_batch_worker() noexcept {
    std::deque<std::shared_ptr<BatchJob>> leftovers;
    if (batch_worker_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(batch_mu_);
            batch_stop_.store(true, std::memory_order_release);
            leftovers.swap(batch_queue_);
        }
        batch_cv_.notify_all();
        batch_worker_thread_.join();
    } else {
        std::lock_guard<std::mutex> lk(batch_mu_);
        batch_stop_.store(false, std::memory_order_release);
        leftovers.swap(batch_queue_);
    }
    for (auto& job : leftovers) {
        if (!job) continue;
        std::lock_guard<std::mutex> jlk(job->done_mu);
        if (!job->completed) {
            job->status    = ORBIQ_ERR_CANCELLED;
            job->error_msg = "Drama3Runner closing while job queued";
            job->completed = true;
        }
        job->done_cv.notify_all();
    }
}

void Drama3Runner::close() noexcept {
    stop_batch_worker();
    if (driver_.is_open()) {
        if (dac_stream_.valid())     (void)dac_stream_.synchronize();
        if (compute_stream_.valid()) (void)compute_stream_.synchronize();
    }
    graph_cache_.shutdown();
    scheduler_.reset();
    async_dma_.shutdown();
    expert_cache_.shutdown();
    expert_store_.clear();
    kv_pool_.shutdown();
    ws_.reset();
    weights_.reset();

    dac_states_.clear();
    d_slot_last_h_final_.free();
    dac_codec_.reset();
    has_dac_ = false;
    d_dac_codes_.free();
    d_dac_pcm_.free();
    h_dac_pcm_.free();

    dac_done_ev_.destroy();
    dac_stream_.destroy();
    compute_stream_.destroy();

    ops_.reset();
    codec_backend_.reset();
    ptx_registry_.unload_all();
    driver_.close();

    codec_zip_.close();
    omoe_reader_.close();
    tokenizer_        = tokenizer::BpeTokenizer{};
    cfg_              = drama3::Drama3Config{};
    plan_             = runtime::TierPlan{};
    opts_             = orbiq_open_options_t{};
    ref_prefix_cache_.invalidate_all();
    ref_prefix_cache_.reset_stats();
    ref_prefix_cache_.configure(runtime::RefPrefixCacheConfig{});

    vram_free_at_open_.store(0ULL, std::memory_order_release);
    vram_total_at_open_.store(0ULL, std::memory_order_release);
    vram_used_bytes_.store(0ULL, std::memory_order_release);
    peak_vram_bytes_.store(0ULL, std::memory_order_release);
    max_observed_batch_size_.store(0u, std::memory_order_release);
    batched_decode_steps_.store(0ULL, std::memory_order_release);
    record_last_telemetry(orbiq_telemetry_t{});
    loaded_.store(false, std::memory_order_release);
    uva_zero_sync_mode_   = false;
    expert_freq_.clear();
    scratch_misses_.clear();
    decode_token_counter_ = 0ULL;
}

orbiq_status_t Drama3Runner::load(
    const std::string&          bundle_or_omoe_path,
    const orbiq_open_options_t& opts,
    std::string*                err_out
) {
    close();
    if (opts.struct_size != 0u && opts.struct_size != sizeof(orbiq_open_options_t)) {
        set_err(err_out, "Drama3Runner::load: invalid orbiq_open_options_t::struct_size");
        return ORBIQ_ERR_INVALID_ARG;
    }
    opts_ = opts;

    // 1. Resolve local bundle paths & open `.omoe` v1 container
    drama3::Drama3Config path_cfg{};
    orbiq_status_t st = drama3::Drama3Config::resolve_paths(bundle_or_omoe_path, path_cfg, err_out);
    if (st != ORBIQ_OK) return st;

    st = omoe_reader_.open(path_cfg.omoe_path, err_out);
    if (st != ORBIQ_OK) { close(); return st; }

    st = omoe_reader_.verify_integrity(opts.verify_sha256 != 0u, err_out);
    if (st != ORBIQ_OK) { close(); return st; }

    st = drama3::Drama3Config::load_from_bundle(bundle_or_omoe_path, omoe_reader_, cfg_, err_out);
    if (st != ORBIQ_OK) { close(); return st; }

    // 2. Load tokenizer (if present in bundle) & companion `codec.pth` (zero-copy ZIP_STORED)
    if (!cfg_.tokenizer_path.empty()) {
        st = tokenizer_.load(cfg_.tokenizer_path, err_out);
        if (st != ORBIQ_OK) { close(); return st; }
    }
    if (cfg_.has_audio_codec) {
        st = codec_zip_.open(cfg_.codec_path, err_out);
        if (st != ORBIQ_OK) { close(); return st; }
    }

    // 3. Initialize CUDA Driver, enforce 100% `loc == 0 B` AOT PTX registry, & compute backends
    st = driver_.open(opts.cuda_device_id, err_out);
    if (st != ORBIQ_OK) { close(); return st; }

    uint64_t free_open = 0ULL, total_open = 0ULL;
    (void)driver_.mem_get_info(&free_open, &total_open);
    vram_free_at_open_.store(free_open, std::memory_order_release);
    vram_total_at_open_.store(total_open, std::memory_order_release);

    st = ptx_registry_.load_all(driver_, /*enforce_zero_local=*/true, err_out);
    if (st != ORBIQ_OK) { close(); return st; }

    codec_backend_ = std::make_unique<cuda::CudaCodecBackend>(driver_, ptx_registry_);
    st = codec_backend_->reserve_scratch(32u, std::max<uint32_t>(6144u, cfg_.hidden_size * 2u));
    if (st != ORBIQ_OK) {
        set_err(err_out, "Drama3Runner: CudaCodecBackend::reserve_scratch failed: " + codec_backend_->last_error());
        close();
        return st;
    }

    st = ops_.init(driver_, ptx_registry_, err_out);
    if (st != ORBIQ_OK) { close(); return st; }

    // Wire scratch reallocation callbacks so cached CUDA Graphs never dereference freed scratch pointers.
    codec_backend_->set_scratch_realloc_callback([this]() { graph_cache_.invalidate_all(); });
    ops_.set_scratch_realloc_callback([this]() { graph_cache_.invalidate_all(); });

    if ((st = compute_stream_.create(driver_, cuda::kCuStreamNonBlocking)) != ORBIQ_OK ||
        (st = dac_stream_.create(driver_, cuda::kCuStreamNonBlocking)) != ORBIQ_OK ||
        (st = dac_done_ev_.create(driver_, cuda::kCuEventDisableTiming)) != ORBIQ_OK) {
        set_err(err_out, "Drama3Runner: failed creating CUDA streams/events");
        close();
        return st;
    }

    // 4. Load decoder-only FP16 `CausalDacCodec` + `DacStreamState` (~421 MiB)
    dac_chunk_frames_ = (opts.dac_chunk_frames > 0u) ? std::min<uint32_t>(opts.dac_chunk_frames, 32u) : 16u;
    uint64_t dac_vram_bytes = 0ULL;
    if (cfg_.has_audio_codec) {
        st = dac_codec_.init(codec_zip_, driver_, ptx_registry_, 32u, err_out);
        if (st != ORBIQ_OK) { close(); return st; }

        std::unique_ptr<audio::IAudioStreamState> slot0_dac = dac_codec_.create_stream_state(err_out);
        if (!slot0_dac) { close(); return ORBIQ_ERR_OOM; }
        const uint64_t slot0_dac_vram = slot0_dac->vram_bytes();
        dac_states_.clear();
        dac_states_.push_back(std::move(slot0_dac));

        const uint32_t dac_cap = std::max<uint32_t>(dac_chunk_frames_, 32u);
        if ((st = d_dac_codes_.allocate(driver_, static_cast<size_t>(dac_cap) * 10u * sizeof(int32_t))) != ORBIQ_OK ||
            (st = d_dac_pcm_.allocate(driver_, static_cast<size_t>(dac_cap) * audio::DacDecoder::kHopLength * sizeof(float))) != ORBIQ_OK ||
            (st = h_dac_pcm_.allocate(driver_, static_cast<size_t>(dac_cap) * audio::DacDecoder::kHopLength * sizeof(float),
                                      cuda::kCuMemHostAllocPortable)) != ORBIQ_OK) {
            set_err(err_out, "Drama3Runner: failed allocating async DAC staging buffers");
            close();
            return st;
        }
        dac_vram_bytes = dac_codec_.resident_vram_bytes() + slot0_dac_vram +
                         d_dac_codes_.size() + d_dac_pcm_.size();
        has_dac_ = true;
    }

    // 5. Compute execution tier & VRAM partition plan (`Tier S`, `Tier M`, or `Tier H <= 4,900 MiB`)
    plan_ = runtime::MemoryPlanner::plan(
        omoe_reader_, dac_vram_bytes, free_open, opts, total_open);
    if (!plan_.fits_budget) {
        set_err(err_out, "Drama3Runner::load: model does not fit within available VRAM budget for requested tier");
        close();
        return ORBIQ_ERR_OOM;
    }

    // 6. Load pinned-core Drama-3 backbone + MTP weights & index routed experts.
    //    Single source of truth from `MemoryPlanner::plan()` (`plan_.dense_unpack_mode` +
    //    `plan_.dense_unpack_extra_bytes`), with optional env overrides for debugging.
    auto to_loader_unpack = [](runtime::DenseUnpackMode m) noexcept -> drama3::DenseUnpackMode {
        switch (m) {
            case runtime::DenseUnpackMode::U4_b64:  return drama3::DenseUnpackMode::U4_b64;
            case runtime::DenseUnpackMode::U6_b256: return drama3::DenseUnpackMode::U6_b256;
            case runtime::DenseUnpackMode::I8_b256: return drama3::DenseUnpackMode::I8_b256;
            default:                                return drama3::DenseUnpackMode::None;
        }
    };
    drama3::DenseUnpackMode unpack_mode = to_loader_unpack(plan_.dense_unpack_mode);
    size_t i8_dense_budget_bytes = static_cast<size_t>(plan_.dense_unpack_extra_bytes);

    if (const char* env_mode = std::getenv("ORBIQ_DENSE_MODE")) {
        if (std::strcmp(env_mode, "q4") == 0) {
            unpack_mode = drama3::DenseUnpackMode::None;
            i8_dense_budget_bytes = 0u;
        } else if (std::strcmp(env_mode, "i8") == 0) {
            unpack_mode = drama3::DenseUnpackMode::I8_b256;
            i8_dense_budget_bytes = std::max(i8_dense_budget_bytes, size_t(2048ULL * 1024ULL * 1024ULL));
        } else if (std::strcmp(env_mode, "u6") == 0) {
            unpack_mode = drama3::DenseUnpackMode::U6_b256;
            i8_dense_budget_bytes = std::max(i8_dense_budget_bytes, size_t(1200ULL * 1024ULL * 1024ULL));
        } else {
            unpack_mode = drama3::DenseUnpackMode::U4_b64;
            i8_dense_budget_bytes = std::max(i8_dense_budget_bytes, size_t(400ULL * 1024ULL * 1024ULL));
        }
    }
    if (unpack_mode != drama3::DenseUnpackMode::None) {
        if (const char* env_i8 = std::getenv("ORBIQ_I8_DENSE_MB")) {
            const unsigned long long mb = std::strtoull(env_i8, nullptr, 10);
            i8_dense_budget_bytes = static_cast<size_t>(mb) * 1024ULL * 1024ULL;
        }
    } else {
        i8_dense_budget_bytes = 0u;
    }

    st = weights_.load(
        omoe_reader_, cfg_, driver_, *codec_backend_,
        plan_.embed_on_gpu, expert_store_, compute_stream_.handle(), err_out,
        i8_dense_budget_bytes, unpack_mode);
    if (st != ORBIQ_OK) { close(); return st; }

    // Verify MTP KV geometry matches the shared backbone KV pool before allocating.
    if (cfg_.mtp.enabled && !weights_.mtp_layers().empty() &&
        (cfg_.mtp.n_kv_head != cfg_.num_key_value_heads || cfg_.mtp.head_dim != cfg_.head_dim)) {
        set_err(err_out, "Drama3Runner::load: MTP KV head dimensions differ from backbone KV pool");
        close();
        return ORBIQ_ERR_UNSUPPORTED;
    }

    // 7. Pre-allocate KvGdnPool (10 backbone + 13 MTP KV layers, 30 DeltaNet layers) & Workspace
    const uint32_t max_seq = (opts.max_seq_len > 0u) ? opts.max_seq_len : 2048u;
    const uint32_t max_b   = std::min<uint32_t>(8u, std::max<uint32_t>(plan_.max_batch_size, 1u));
    plan_.max_batch_size   = max_b;
    const uint32_t ws_batch_cap = (max_b <= 1u)
        ? 1u
        : runtime::CudaGraphCache::bucket_for_batch(max_b);

    runtime::KvGdnPoolConfig kv_cfg{};
    kv_cfg.max_batch_size      = max_b;
    kv_cfg.max_seq_len         = max_seq;
    kv_cfg.page_size           = 16u;
    kv_cfg.num_kv_layers       = cfg_.total_kv_layers();
    kv_cfg.num_kv_heads        = cfg_.num_key_value_heads;
    kv_cfg.kv_head_dim         = cfg_.head_dim;
    kv_cfg.num_deltanet_layers = cfg_.num_deltanet_layers;
    kv_cfg.deltanet_v_heads    = cfg_.linear_num_v_heads;
    kv_cfg.deltanet_head_dim   = cfg_.linear_key_head_dim;
    kv_cfg.deltanet_conv_dim   = cfg_.deltanet_conv_dim();
    kv_cfg.deltanet_conv_hist  = (cfg_.linear_conv_kernel_dim > 1u) ? (cfg_.linear_conv_kernel_dim - 1u) : 3u;

    st = kv_pool_.init(driver_, kv_cfg, err_out);
    if (st != ORBIQ_OK) { close(); return st; }

    st = ws_.init(driver_, cfg_, 32u, err_out, ws_batch_cap);
    if (st != ORBIQ_OK) { close(); return st; }

    if (has_dac_) {
        dac_states_.reserve(max_b);
        for (uint32_t s = static_cast<uint32_t>(dac_states_.size()); s < max_b; ++s) {
            auto ds = dac_codec_.create_stream_state(err_out);
            if (!ds) { close(); return ORBIQ_ERR_OOM; }
            dac_states_.push_back(std::move(ds));
        }
    }
    if (max_b > 1u) {
        st = d_slot_last_h_final_.allocate(
            driver_, static_cast<size_t>(max_b) * cfg_.hidden_size * sizeof(float));
        if (st != ORBIQ_OK) { close(); return st; }
        (void)driver_.memset_d8_async(
            d_slot_last_h_final_.ptr(), 0u, d_slot_last_h_final_.size(), compute_stream_.handle());
    }

    runtime::SchedulerConfig scfg{};
    scfg.max_batch_size     = max_b;
    scfg.max_seq_len        = max_seq;
    scfg.prefill_chunk_size = 32u;
    st = scheduler_.init(scfg, &kv_pool_, err_out);
    if (st != ORBIQ_OK) { close(); return st; }

    if (plan_.enable_cuda_graph && opts.disable_cuda_graph == 0u) {
        st = graph_cache_.init(driver_, err_out);
        if (st != ORBIQ_OK) { close(); return st; }
    }

    // 8. Initialize GPU ExpertLruCache & AsyncExpertDma strictly within live VRAM budget
    const uint32_t total_experts = cfg_.num_layers * cfg_.num_experts;
    const runtime::ExpertSlotLayout& slot_layout = weights_.expert_slot_layout();
    const uint64_t slot_bytes = std::max<uint64_t>(slot_layout.slot_bytes, 256ULL);

    uint64_t free_now = 0ULL, total_now = 0ULL;
    (void)driver_.mem_get_info(&free_now, &total_now);
    // Use exact per-process `live_alloc_bytes()` against `eff_budget` so unrelated desktop apps on
    // Windows WDDM never cause phantom OOM; still respect live `free_now` headroom below.
    const uint64_t used_so_far = driver_.live_alloc_bytes();
    constexpr uint64_t kSafetyReserve   = 64ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMinFreeHeadroom = 64ULL * 1024ULL * 1024ULL;

    // Never exceed `plan_.vram_budget_bytes` (which already accounts for WDDM reserve & explicit
    // `--vram-budget-mb`); only enforce `kTierHAllocCap` on <= 6.5 GiB Windows WDDM GPUs when
    // the user did not specify an explicit `--vram-budget-mb`.
    uint64_t eff_budget = plan_.vram_budget_bytes;
#if defined(_WIN32)
    constexpr uint64_t kTierHAllocCap   = 4625ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kSmallGpuMaxVram = 6656ULL * 1024ULL * 1024ULL;
    if (plan_.tier == ORBIQ_TIER_H && opts.vram_budget_mb == 0u && total_open <= kSmallGpuMaxVram) {
        constexpr uint64_t kLiveWddmSlack = 140ULL * 1024ULL * 1024ULL;
        if (free_now > kLiveWddmSlack) {
            eff_budget = std::max(eff_budget, used_so_far + free_now - kLiveWddmSlack);
        }
        eff_budget = std::min(eff_budget, kTierHAllocCap);
    }
#endif
    const uint64_t budget_rem = (eff_budget > used_so_far + kSafetyReserve)
        ? (eff_budget - used_so_far - kSafetyReserve)
        : 0ULL;
    const uint64_t live_rem = (free_now > kMinFreeHeadroom) ? (free_now - kMinFreeHeadroom) : 0ULL;
    const uint64_t table_bytes = static_cast<uint64_t>(total_experts) * sizeof(cuda::DeviceExpertSlot);
    const uint32_t min_slots   = std::min<uint32_t>(8u, total_experts);

    uint64_t avail_for_cache = std::min(budget_rem, live_rem);
#if defined(_WIN32)
    // On Windows WDDM, cuMemGetInfo can report free_now == 0 when unrelated desktop processes
    // share the GPU even though our process is well within `eff_budget` and cuMemAlloc succeeds
    // via WDDM surface paging. When live_rem falls below the minimum cache floor on Tier H while
    // `budget_rem` still has headroom, cap the fallback LRU cache to 256 MiB so we stay responsive
    // without thrashing desktop VRAM.
    const uint64_t min_cache_total = table_bytes + static_cast<uint64_t>(min_slots) * slot_bytes;
    if (opts.tier != ORBIQ_TIER_S && opts.tier != ORBIQ_TIER_M &&
        avail_for_cache < min_cache_total && budget_rem >= min_cache_total) {
        constexpr uint64_t kWddmContendedFallbackCap = 256ULL * 1024ULL * 1024ULL;
        avail_for_cache = std::min(budget_rem, std::max(min_cache_total, kWddmContendedFallbackCap));
    }
#endif

    // Reserve table VRAM (`total_experts * 56 B ~ 573 KB`)
    avail_for_cache = (avail_for_cache > table_bytes)
        ? (avail_for_cache - table_bytes)
        : 0ULL;

    uint32_t slot_count = 0u;
    if (plan_.all_experts_resident && (static_cast<uint64_t>(total_experts) * slot_bytes <= avail_for_cache)) {
        slot_count = total_experts;
    } else {
        if (opts.tier == ORBIQ_TIER_S || opts.tier == ORBIQ_TIER_M) {
            set_err(err_out, "Drama3Runner::load: insufficient live VRAM for forced full-resident tier");
            close();
            return ORBIQ_ERR_OOM;
        }
        plan_.tier                 = ORBIQ_TIER_H;
        plan_.all_experts_resident = false;
        plan_.enable_cuda_graph    = false;
        const uint32_t max_fit   = static_cast<uint32_t>(avail_for_cache / slot_bytes);
        if (max_fit < min_slots) {
            set_err(err_out, "Drama3Runner::load: insufficient VRAM headroom for minimum ExpertLruCache slots");
            close();
            return ORBIQ_ERR_OOM;
        }
        slot_count = std::min<uint32_t>(total_experts, max_fit);
    }

    st = expert_cache_.init(driver_, cfg_.num_layers, cfg_.num_experts, slot_count, slot_layout, err_out);
    while (st == ORBIQ_ERR_OOM && !plan_.all_experts_resident && slot_count > min_slots) {
        slot_count = std::max<uint32_t>(min_slots, slot_count / 2u);
        st = expert_cache_.init(driver_, cfg_.num_layers, cfg_.num_experts, slot_count, slot_layout, err_out);
    }
    if (st != ORBIQ_OK) { close(); return st; }
    plan_.lru_slot_count = slot_count;

    // Initialize AsyncExpertDma (tiny ~8 MiB pinned staging + 512 KiB GPU repack scratch)
    // BEFORE attempting the multi-GiB pinned UVA expert table so WDDM non-paged pool exhaustion
    // cleanly falls back to Staging DMA instead of failing `async_dma_.init` with OOM.
    st = async_dma_.init(driver_, slot_layout, 16u, false, codec_backend_.get(), err_out);
    if (st != ORBIQ_OK) { close(); return st; }

    // On Tier H, auto-enable Hybrid GPU-LFU + Contiguous Pre-Tiled UVA whenever the host has
    // enough physical RAM (`slot_bytes * total_experts + 3 GiB` headroom), unless disabled via env.
    // This eliminates all 40 per-layer topk host syncs AND enables full CUDA Graph capture on 6 GB!
    uva_zero_sync_mode_ = false;
    if (!plan_.all_experts_resident) {
        const bool env_disable_uva = (std::getenv("ORBIQ_DISABLE_UVA") != nullptr);
        const uint64_t est_uva_bytes = static_cast<uint64_t>(total_experts) * slot_bytes;
        const uint64_t avail_ram     = query_available_host_ram_bytes();
        const bool want_uva = !env_disable_uva &&
            (plan_.enable_uva_zero_copy ||
             (avail_ram >= est_uva_bytes + (3ULL * 1024ULL * 1024ULL * 1024ULL)));
        std::string uva_fail_reason;
        if (want_uva) {
            if (expert_store_.materialize_pinned_uva(driver_, &uva_fail_reason, &slot_layout) == ORBIQ_OK) {
                const auto uva_slots = expert_store_.collect_uva_slots();
                if (expert_cache_.install_uva_fallback(uva_slots, compute_stream_.handle()) == ORBIQ_OK) {
                    plan_.enable_uva_zero_copy = true;
                    uva_zero_sync_mode_        = true;
                    async_dma_.set_uva_zero_copy(true);
                    expert_cache_.set_quarantine_reserve(72u);
                    expert_freq_.assign(total_experts, 0u);
                    scratch_misses_.reserve(static_cast<size_t>(cfg_.num_layers) * cfg_.top_k);
                    decode_token_counter_      = 0ULL;
                    if (opts.disable_cuda_graph == 0u) {
                        plan_.enable_cuda_graph = true;
                        if (!graph_cache_.is_initialized()) {
                            st = graph_cache_.init(driver_, err_out);
                            if (st != ORBIQ_OK) { close(); return st; }
                        }
                    }
                } else {
                    uva_fail_reason = "install_uva_fallback failed";
                    expert_store_.release_pinned_uva();
                    plan_.enable_uva_zero_copy = false;
                }
            } else {
                plan_.enable_uva_zero_copy = false;
            }
        } else {
            uva_fail_reason = env_disable_uva ? "ORBIQ_DISABLE_UVA set" : "avail_ram < est_uva + 3GiB";
        }
        if (!uva_zero_sync_mode_ &&
            (std::getenv("ORBIQ_GRAPH_PROFILE") != nullptr || std::getenv("ORBIQ_PROFILE") != nullptr)) {
            const uint64_t avail_commit = query_available_host_commit_bytes();
            std::fprintf(stderr,
                "[ORBIQ_UVA_FALLBACK] avail_ram=%.2f GiB avail_commit=%.2f GiB est_uva=%.2f GiB enable_uva_plan=%d reason=%s\n",
                static_cast<double>(avail_ram) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(avail_commit) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(est_uva_bytes) / (1024.0 * 1024.0 * 1024.0),
                plan_.enable_uva_zero_copy ? 1 : 0,
                uva_fail_reason.c_str());
        }
    }

    // Even in Staging DMA fallback mode, initialize `graph_cache_` for the 13-layer Codebook-MTP graph!
    if (opts.disable_cuda_graph == 0u && !graph_cache_.is_initialized()) {
        st = graph_cache_.init(driver_, err_out);
        if (st != ORBIQ_OK) { close(); return st; }
    }

    // Preload all experts on Tier S/M; in Staging DMA fallback lightly seed 4/layer.
    // In `uva_zero_sync_mode_`, keep all VRAM slots free so the first prefill populates them
    // immediately with the true frequency-ranked Top-K hottest experts.
    if (plan_.all_experts_resident) {
        for (uint32_t L = 0u; L < cfg_.num_layers; ++L) {
            for (uint32_t E = 0u; E < cfg_.num_experts; ++E) {
                const auto* desc = expert_store_.find(L, E);
                if (!desc) continue;
                st = async_dma_.upload_expert_sync(*desc, expert_cache_, compute_stream_.handle(), err_out);
                if (st != ORBIQ_OK) { close(); return st; }
            }
        }
        st = expert_cache_.flush_device_table(compute_stream_.handle());
        if (st != ORBIQ_OK) { close(); return st; }
    } else if (!uva_zero_sync_mode_) {
        const uint32_t seed_per_layer = std::min<uint32_t>(4u, slot_count / std::max<uint32_t>(cfg_.num_layers, 1u));
        for (uint32_t L = 0u; L < cfg_.num_layers && seed_per_layer > 0u; ++L) {
            for (uint32_t E = 0u; E < seed_per_layer; ++E) {
                const auto* desc = expert_store_.find(L, E);
                if (!desc) continue;
                st = async_dma_.upload_expert_sync(*desc, expert_cache_, compute_stream_.handle(), err_out);
                if (st != ORBIQ_OK) { close(); return st; }
            }
        }
    }

    runtime::RefPrefixCacheConfig rpc_cfg{};
    rpc_cfg.max_entries   = (opts_.disable_prefix_cache == 0u) ? 4u : 0u;
    rpc_cfg.max_ram_bytes = 512ULL * 1024ULL * 1024ULL;
    ref_prefix_cache_.configure(rpc_cfg);
    ref_prefix_cache_.reset_stats();

    max_observed_batch_size_.store(0u, std::memory_order_release);
    batched_decode_steps_.store(0ULL, std::memory_order_release);

    (void)driver_.ctx_synchronize();
    track_vram_peak();
    loaded_.store(true, std::memory_order_release);
    if (max_b > 1u) {
        {
            std::lock_guard<std::mutex> lk(batch_mu_);
            batch_stop_.store(false, std::memory_order_release);
            batch_queue_.clear();
        }
        batch_worker_thread_ = std::thread(&Drama3Runner::batch_worker_loop, this);
    }
    return ORBIQ_OK;
}

ModelCapabilities Drama3Runner::capabilities() const noexcept {
    const bool is_ld = loaded_.load(std::memory_order_acquire);
    ModelCapabilities c{};
    c.supports_tts             = is_ld && has_dac_ && cfg_.mtp.enabled;
    c.supports_text_generation = false;
    c.supports_voice_cloning   = is_ld && has_dac_ && dac_codec_.encoder().is_ready();
    c.supports_concurrent_tts  = is_ld && has_dac_ && cfg_.mtp.enabled && (plan_.max_batch_size > 1u);
    c.native_sample_rate       = has_dac_ ? audio::DacDecoder::kSampleRate : 0u;
    c.max_concurrent_requests  = is_ld ? std::max<uint32_t>(1u, plan_.max_batch_size) : 1u;
    return c;
}

orbiq_model_info_t Drama3Runner::model_info() const noexcept {
    orbiq_model_info_t info{};
    info.struct_size           = sizeof(orbiq_model_info_t);
    info.format_version        = omoe_reader_.is_open() ? omoe_reader_.header().format_version : OMOE_VERSION;
    info.flags                 = omoe_reader_.is_open() ? omoe_reader_.header().flags : 0u;
    info.active_tier           = static_cast<uint32_t>(plan_.tier);
    info.tensor_count          = omoe_reader_.is_open() ? static_cast<uint64_t>(omoe_reader_.tensor_count()) : 0ULL;
    info.codec_table_count     = omoe_reader_.is_open() ? static_cast<uint32_t>(omoe_reader_.codec_tables().size()) : 0u;
    info.num_layers            = cfg_.num_layers;
    info.hidden_size           = cfg_.hidden_size;
    info.moe_intermediate_size = cfg_.moe_intermediate_size;
    info.vocab_size            = cfg_.vocab_size;
    info.num_experts           = cfg_.num_experts;
    info.top_k                 = cfg_.top_k;
    info.has_audio_codec       = has_dac_ ? 1u : 0u;
    info.max_batch_size        = plan_.max_batch_size;
    info.lru_slot_count        = plan_.lru_slot_count;
    info.model_file_bytes      = omoe_reader_.is_open() ? omoe_reader_.file_size_bytes() : 0ULL;
    info.vram_used_bytes       = vram_used_bytes_.load(std::memory_order_acquire);
    info.vram_budget_bytes     = plan_.vram_budget_bytes;
    copy_cstr(info.architecture, sizeof(info.architecture), cfg_.architecture);
    copy_cstr(info.recipe, sizeof(info.recipe), cfg_.recipe);
    copy_cstr(info.default_moe_codec, sizeof(info.default_moe_codec), cfg_.default_moe_codec);
    copy_cstr(info.shared_expert_codec, sizeof(info.shared_expert_codec), cfg_.shared_expert_codec);
    return info;
}

orbiq_status_t Drama3Runner::verify_weights(bool full_sha256, std::string* err_out) const {
    if (!loaded_ || !omoe_reader_.is_open()) {
        set_err(err_out, "Drama3Runner::verify_weights: model not loaded");
        return ORBIQ_ERR_INVALID_ARG;
    }
    orbiq_status_t st = omoe_reader_.verify_integrity(full_sha256, err_out);
    if (st != ORBIQ_OK) return st;
    if (codec_zip_.is_open()) {
        st = codec_zip_.verify_integrity(full_sha256, err_out);
    }
    return st;
}

orbiq_status_t Drama3Runner::encode_reference_pcm(
    std::span<const float> pcm_44k1_mono,
    std::vector<int32_t>&  out_codes_tx10,
    uint32_t&              out_frames,
    std::string*           err_out
) {
    if (!loaded_.load(std::memory_order_acquire)) {
        set_err(err_out, "Drama3Runner::encode_reference_pcm: model not loaded");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (!has_dac_ || !codec_zip_.is_open()) {
        set_err(err_out, "Drama3Runner::encode_reference_pcm: codec.pth unavailable");
        return ORBIQ_ERR_UNSUPPORTED;
    }
    if (pcm_44k1_mono.empty()) {
        set_err(err_out, "Drama3Runner::encode_reference_pcm: empty PCM input");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (plan_.max_batch_size > 1u && batch_worker_thread_.joinable() &&
        std::this_thread::get_id() != batch_worker_thread_.get_id()) {
        auto job        = std::make_shared<BatchJob>();
        job->kind       = BatchJob::Kind::EncodeRef;
        job->in_pcm     = pcm_44k1_mono;
        job->out_codes_tx10 = &out_codes_tx10;
        job->out_frames = &out_frames;
        const orbiq_status_t st = submit_batch_job(job);
        if (st != ORBIQ_OK && err_out && !job->error_msg.empty()) *err_out = job->error_msg;
        return st;
    }
    return encode_reference_pcm_direct(pcm_44k1_mono, out_codes_tx10, out_frames, err_out);
}

orbiq_status_t Drama3Runner::encode_reference_pcm_direct(
    std::span<const float> pcm_44k1_mono,
    std::vector<int32_t>&  out_codes_tx10,
    uint32_t&              out_frames,
    std::string*           err_out
) {
    if (!loaded_.load(std::memory_order_acquire)) {
        set_err(err_out, "Drama3Runner::encode_reference_pcm: model not loaded");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (!has_dac_ || !codec_zip_.is_open()) {
        set_err(err_out, "Drama3Runner::encode_reference_pcm: codec.pth unavailable");
        return ORBIQ_ERR_UNSUPPORTED;
    }
    if (pcm_44k1_mono.empty()) {
        set_err(err_out, "Drama3Runner::encode_reference_pcm: empty PCM input");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (const orbiq_status_t cst = driver_.ensure_current(); cst != ORBIQ_OK) return cst;

    // Drain compute/dac/copy streams so ExpertLruCache slots can be safely borrowed at frame boundary.
    if (dac_stream_.valid())     (void)dac_stream_.synchronize();
    if (compute_stream_.valid()) (void)compute_stream_.synchronize();
    if (async_dma_.copy_stream()) (void)driver_.stream_synchronize(async_dma_.copy_stream());

    orbiq_status_t st = ORBIQ_OK;
    if (plan_.all_experts_resident) {
        // Tier S/M: try direct VRAM allocation first so 100% resident experts stay untouched.
        std::string direct_err;
        st = dac_codec_.encode_wav_transient(
            codec_zip_, nullptr, pcm_44k1_mono, out_codes_tx10, out_frames,
            compute_stream_.handle(), &direct_err);
        if (st == ORBIQ_ERR_OOM) {
            // Fall back to borrowing from ExpertLruCache and restore every evicted expert before returning!
            std::vector<runtime::EvictedExpert> evicted;
            audio::DacTransientAllocator talloc = expert_cache_.make_dac_borrow_allocator(&evicted);
            st = dac_codec_.encode_wav_transient(
                codec_zip_, &talloc, pcm_44k1_mono, out_codes_tx10, out_frames,
                compute_stream_.handle(), err_out);
            for (const auto& ev : evicted) {
                const auto* desc = expert_store_.find(ev.layer_idx, ev.expert_idx);
                if (!desc) continue;
                const orbiq_status_t rst = async_dma_.upload_expert_sync(
                    *desc, expert_cache_, compute_stream_.handle(), err_out);
                if (rst != ORBIQ_OK && st == ORBIQ_OK) st = rst;
            }
            if (!evicted.empty()) {
                const orbiq_status_t fst = expert_cache_.flush_device_table(compute_stream_.handle());
                if (fst != ORBIQ_OK && st == ORBIQ_OK) st = fst;
                (void)compute_stream_.synchronize();
            }
        } else if (st != ORBIQ_OK && err_out) {
            *err_out = direct_err;
        }
    } else {
        audio::DacTransientAllocator talloc = expert_cache_.make_dac_borrow_allocator();
        st = dac_codec_.encode_wav_transient(
            codec_zip_, &talloc, pcm_44k1_mono, out_codes_tx10, out_frames,
            compute_stream_.handle(), err_out);
    }
    track_vram_peak();
    return st;
}

orbiq_status_t Drama3Runner::eval_next_semantic_logits(
    std::span<const int32_t> token_ids,
    bool                     force_sequential,
    std::vector<float>&      out_logits,
    std::string*             err_out,
    uint32_t                 max_layers
) {
    if (!loaded_.load(std::memory_order_acquire)) {
        set_err(err_out, "Drama3Runner::eval_next_semantic_logits: model not loaded");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (token_ids.empty() || token_ids.size() > kv_pool_.config().max_seq_len) {
        set_err(err_out, "Drama3Runner::eval_next_semantic_logits: invalid token count");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (plan_.max_batch_size > 1u && batch_worker_thread_.joinable() &&
        std::this_thread::get_id() != batch_worker_thread_.get_id()) {
        auto job              = std::make_shared<BatchJob>();
        job->kind             = BatchJob::Kind::EvalLogits;
        job->in_token_ids     = token_ids;
        job->force_sequential = force_sequential;
        job->max_layers       = max_layers;
        job->out_logits       = &out_logits;
        const orbiq_status_t st = submit_batch_job(job);
        if (st != ORBIQ_OK && err_out && !job->error_msg.empty()) *err_out = job->error_msg;
        return st;
    }
    return eval_next_semantic_logits_direct(token_ids, force_sequential, out_logits, err_out, max_layers);
}

orbiq_status_t Drama3Runner::eval_next_semantic_logits_direct(
    std::span<const int32_t> token_ids,
    bool                     force_sequential,
    std::vector<float>&      out_logits,
    std::string*             err_out,
    uint32_t                 max_layers
) {
    if (!loaded_.load(std::memory_order_acquire)) {
        set_err(err_out, "Drama3Runner::eval_next_semantic_logits: model not loaded");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (token_ids.empty() || token_ids.size() > kv_pool_.config().max_seq_len) {
        set_err(err_out, "Drama3Runner::eval_next_semantic_logits: invalid token count");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (const orbiq_status_t cst = driver_.ensure_current(); cst != ORBIQ_OK) return cst;

    cuda::StreamHandle st_h = compute_stream_.handle();
    orbiq_status_t st = kv_pool_.reset_slot(0u, st_h);
    if (st != ORBIQ_OK) return st;

    const uint32_t cols = 1u + cfg_.mtp.num_codebooks;
    std::vector<int64_t> pm(token_ids.size() * cols, 0);
    for (size_t i = 0u; i < token_ids.size(); ++i) pm[i * cols] = token_ids[i];

    drama3::Drama3ExecContext ctx = make_exec_ctx();
    ctx.max_layers = max_layers;
    st = drama3::run_backbone_prefill_range(
        ctx, 0u, 0u, static_cast<uint32_t>(token_ids.size()),
        pm.data(), static_cast<uint32_t>(token_ids.size()), cols,
        /*run_mtp_teacher_forcing=*/false,
        /*run_mtp_for_end_row=*/false,
        force_sequential, st_h, err_out);
    if (st != ORBIQ_OK) return st;

    st = drama3::dispatch_linear(
        *codec_backend_, weights_.semantic_head(), ws_.d_last_h_final, ws_.d_sem_logits, 1u, st_h, err_out);
    if (st != ORBIQ_OK) return st;

    const uint32_t sem_rows = weights_.semantic_head().M;
    out_logits.resize(sem_rows);
    if ((st = driver_.memcpy_dtoh_async(out_logits.data(), ws_.d_sem_logits, sem_rows * sizeof(float), st_h)) != ORBIQ_OK ||
        (st = driver_.stream_synchronize(st_h)) != ORBIQ_OK) {
        return st;
    }
    (void)kv_pool_.reset_slot(0u, st_h);
    (void)driver_.stream_synchronize(st_h);
    track_vram_peak();
    return ORBIQ_OK;
}

orbiq_status_t Drama3Runner::synthesize_tts(
    const TtsRequest&    req,
    orbiq_pcm_callback_t pcm_cb,
    void*                user_data,
    orbiq_telemetry_t*   out_telemetry,
    std::string*         err_out
) {
    return synthesize_tts_impl(req, nullptr, pcm_cb, user_data, nullptr, out_telemetry, err_out);
}

orbiq_status_t Drama3Runner::synthesize_tts_cancellable(
    const TtsRequest&    req,
    orbiq_pcm_callback_t pcm_cb,
    void*                user_data,
    std::atomic<bool>*   cancel_flag,
    orbiq_telemetry_t*   out_telemetry,
    std::string*         err_out
) {
    return synthesize_tts_impl(req, nullptr, pcm_cb, user_data, cancel_flag, out_telemetry, err_out);
}

orbiq_status_t Drama3Runner::synthesize_tts_with_codes(
    const TtsRequest&     req,
    std::vector<int32_t>& out_codes_tx10,
    orbiq_pcm_callback_t  pcm_cb,
    void*                 user_data,
    orbiq_telemetry_t*    out_telemetry,
    std::string*          err_out
) {
    return synthesize_tts_impl(req, &out_codes_tx10, pcm_cb, user_data, nullptr, out_telemetry, err_out);
}

orbiq_status_t Drama3Runner::build_ref_cache_key(
    const orbiq_tts_params_t& params,
    ResolvedRefContext&       out,
    std::string*              err_out
) {
    out = ResolvedRefContext{};
    const bool has_ref_bytes = (params.reference_wav_bytes != nullptr && params.reference_wav_len > 0u);
    const bool has_ref_path  = (!has_ref_bytes && params.reference_wav_path != nullptr && params.reference_wav_path[0] != '\0');
    out.has_any_ref          = has_ref_bytes || has_ref_path;
    if (!out.has_any_ref) return ORBIQ_OK;

    if (!has_dac_ || !codec_zip_.is_open()) {
        set_err(err_out, "Drama3Runner: voice-cloning requires codec.pth");
        return ORBIQ_ERR_UNSUPPORTED;
    }

    out.using_bytes = has_ref_bytes;
    out.ref_text = (params.reference_text != nullptr && params.reference_text[0] != '\0')
        ? std::string(params.reference_text)
        : std::string();

    if (has_ref_bytes) {
        const std::span<const uint8_t> wav_span(params.reference_wav_bytes, params.reference_wav_len);
        out.bytes_len    = params.reference_wav_len;
        out.bytes_sha256 = core::Sha256::hex(wav_span);
    } else {
        out.wav_path = std::string(params.reference_wav_path);
        std::error_code ec;
        const fs::path ref_fs_path = utf8_path(out.wav_path);
        const auto sz = fs::file_size(ref_fs_path, ec);
        if (ec) {
            set_err(err_out, "Drama3Runner: reference WAV not found: " + out.wav_path);
            return ORBIQ_ERR_IO;
        }
        out.file_size = static_cast<uint64_t>(sz);
        const auto mt = fs::last_write_time(ref_fs_path, ec);
        if (!ec) out.mtime_ns = static_cast<int64_t>(mt.time_since_epoch().count());
    }

    out.cache_key.using_bytes   = out.using_bytes;
    out.cache_key.wav_path      = out.wav_path;
    out.cache_key.wav_file_size = out.file_size;
    out.cache_key.wav_mtime_ns  = out.mtime_ns;
    out.cache_key.bytes_sha256  = out.bytes_sha256;
    out.cache_key.bytes_len     = out.bytes_len;
    out.cache_key.ref_text      = out.ref_text;
    return ORBIQ_OK;
}

orbiq_status_t Drama3Runner::resolve_tts_reference(
    const orbiq_tts_params_t& params,
    ResolvedRefContext&       out,
    std::string*              err_out
) {
    orbiq_status_t st = build_ref_cache_key(params, out, err_out);
    if (st != ORBIQ_OK || !out.has_any_ref) return st;

    const bool prefix_cache_on = (opts_.disable_prefix_cache == 0u);
    if (prefix_cache_on) {
        runtime::RefPrefixCacheEntry entry{};
        if (ref_prefix_cache_.lookup(out.cache_key, entry) && entry.encoded_ref.n_frames > 0u) {
            out.refs.push_back(entry.encoded_ref);
            out.cached_entry     = std::move(entry);
            out.prefix_cache_hit = true;
            return ORBIQ_OK;
        }
    }

    std::vector<float> ref_pcm;
    if (out.using_bytes) {
        const std::span<const uint8_t> wav_span(params.reference_wav_bytes, params.reference_wav_len);
        st = core::WavIo::read_mono_44k1(wav_span, ref_pcm, nullptr, err_out);
    } else {
        st = core::WavIo::read_mono_44k1(out.wav_path, ref_pcm, nullptr, err_out);
    }
    if (st != ORBIQ_OK) return st;

    core::WavIo::preprocess_voice_reference(ref_pcm);
    tokenizer::Drama3Reference r{};
    r.text        = out.ref_text;
    r.n_codebooks = cfg_.mtp.num_codebooks;
    st = encode_reference_pcm(ref_pcm, r.codes_row_major, r.n_frames, err_out);
    if (st != ORBIQ_OK) return st;
    if (r.n_frames > 0u) out.refs.push_back(std::move(r));
    return ORBIQ_OK;
}

orbiq_status_t Drama3Runner::bridge_mtp_after_prefix(
    drama3::Drama3ExecContext&           ctx,
    uint32_t                             slot_idx,
    const tokenizer::Drama3PromptMatrix& pm,
    cuda::StreamHandle                   stream,
    std::string*                         err_out
) {
    const uint32_t prefix_rows = pm.prefix_rows;
    if (prefix_rows < 2u || prefix_rows >= pm.rows) return ORBIQ_OK;
    const uint32_t br      = prefix_rows - 1u;
    const int64_t* cur_row = pm.data.data() + static_cast<size_t>(br) * pm.cols;
    const int64_t* nxt_row = pm.data.data() + static_cast<size_t>(br + 1u) * pm.cols;
    weights_.compute_mtp_unseen_row(cur_row, pm.cols, cfg_, ws_.h_unseen_rows.data());
    const bool nxt_sem = (nxt_row[0] >= cfg_.semantic_start_id && nxt_row[0] <= cfg_.semantic_end_id);
    std::vector<int32_t> teacher(cfg_.mtp.residual_layers, 0);
    for (uint32_t k = 0u; k < cfg_.mtp.residual_layers; ++k) {
        teacher[k] = static_cast<int32_t>(nxt_row[2u + k]);
    }
    return drama3::run_mtp_decode_step(
        ctx, slot_idx, br, ws_.d_last_h_final, static_cast<int32_t>(nxt_row[1]), nxt_sem,
        ws_.h_unseen_rows.data(), 0.0f, 1, 1.0f, nullptr, teacher.data(), stream, err_out);
}

void Drama3Runner::capture_ref_prefix_snapshot(
    uint32_t                          slot_idx,
    uint32_t                          prefix_rows,
    const ResolvedRefContext&         base_ref_ctx,
    const tokenizer::Drama3Reference& ref0,
    cuda::StreamHandle                stream
) {
    if (opts_.disable_prefix_cache != 0u || !base_ref_ctx.has_any_ref || prefix_rows < 2u) return;
    runtime::SlotStateSnapshot snap{};
    if (kv_pool_.capture_slot_snapshot(slot_idx, prefix_rows, snap, stream) != ORBIQ_OK) return;
    std::vector<float> h_last(cfg_.hidden_size, 0.0f);
    if (driver_.memcpy_dtoh_async(h_last.data(), ws_.d_last_h_final,
                                  static_cast<size_t>(cfg_.hidden_size) * sizeof(float), stream) != ORBIQ_OK ||
        driver_.stream_synchronize(stream) != ORBIQ_OK) {
        return;
    }
    runtime::RefPrefixCacheEntry entry{};
    entry.encoded_ref         = ref0;
    entry.prefix_rows         = prefix_rows;
    entry.snapshot            = std::move(snap);
    entry.last_prefix_h_final = std::move(h_last);
    ref_prefix_cache_.put(base_ref_ctx.cache_key, std::move(entry));
}

orbiq_status_t Drama3Runner::synthesize_tts_impl(
    const TtsRequest&     req,
    std::vector<int32_t>* out_codes_tx10,
    orbiq_pcm_callback_t  pcm_cb,
    void*                 user_data,
    std::atomic<bool>*    cancel_flag,
    orbiq_telemetry_t*    out_telemetry,
    std::string*          err_out
) {
    if (out_codes_tx10) out_codes_tx10->clear();
    if (!loaded_.load(std::memory_order_acquire)) {
        set_err(err_out, "Drama3Runner::synthesize_tts: model not loaded");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        return ORBIQ_ERR_CANCELLED;
    }
    if (is_blank_utf8(req.text_utf8)) {
        set_err(err_out, "Drama3Runner::synthesize_tts: empty or whitespace-only text prompt");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (!tokenizer_.is_loaded()) {
        set_err(err_out, "Drama3Runner::synthesize_tts: tokenizer.json not loaded");
        return ORBIQ_ERR_NOT_FOUND;
    }
    const orbiq_tts_params_t& params = req.params;
    if (params.struct_size != 0u && params.struct_size != sizeof(orbiq_tts_params_t)) {
        set_err(err_out, "Drama3Runner::synthesize_tts: invalid orbiq_tts_params_t::struct_size");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if ((params.reference_wav_bytes != nullptr) != (params.reference_wav_len > 0u)) {
        set_err(err_out, "Drama3Runner::synthesize_tts: reference_wav_bytes and reference_wav_len mismatch");
        return ORBIQ_ERR_INVALID_ARG;
    }

    auto init_job_params = [](BatchJob& job, const orbiq_tts_params_t& p) {
        job.params = p;
        if (p.reference_wav_path != nullptr && p.reference_wav_path[0] != '\0') {
            job.owned_ref_wav_path = p.reference_wav_path;
            job.params.reference_wav_path = job.owned_ref_wav_path.c_str();
        } else {
            job.params.reference_wav_path = nullptr;
        }
        if (p.reference_wav_bytes != nullptr && p.reference_wav_len > 0u) {
            job.owned_ref_wav_bytes.assign(p.reference_wav_bytes, p.reference_wav_bytes + p.reference_wav_len);
            job.params.reference_wav_bytes = job.owned_ref_wav_bytes.data();
            job.params.reference_wav_len   = job.owned_ref_wav_bytes.size();
        } else {
            job.params.reference_wav_bytes = nullptr;
            job.params.reference_wav_len   = 0u;
        }
        if (p.reference_text != nullptr && p.reference_text[0] != '\0') {
            job.owned_ref_text = p.reference_text;
            job.params.reference_text = job.owned_ref_text.c_str();
        } else {
            job.params.reference_text = nullptr;
        }
    };

    const bool use_batch_worker =
        (plan_.max_batch_size > 1u && batch_worker_thread_.joinable());

    if (!use_batch_worker) {
        if (const orbiq_status_t cst = driver_.ensure_current(); cst != ORBIQ_OK) {
            set_err(err_out, "Drama3Runner::synthesize_tts: failed binding CUDA context: " + driver_.last_error());
            return cst;
        }
    }

    const bool deterministic_or_short_cap =
        (params.temperature == 0.0f) ||
        (params.max_audio_frames > 0u && params.max_audio_frames <= 32u);

    if (!deterministic_or_short_cap) {
        tokenizer::ChunkerConfig ccfg{};
        const std::vector<tokenizer::TextChunk> chunks =
            tokenizer::TextChunker::chunk(req.text_utf8, ccfg, &tokenizer_);
        if (chunks.size() >= 2u) {
            ResolvedRefContext ref_ctx{};
            if (use_batch_worker) {
                orbiq_status_t key_st = build_ref_cache_key(params, ref_ctx, err_out);
                if (key_st != ORBIQ_OK) return key_st;
                if (ref_ctx.has_any_ref) {
                    const bool prefix_cache_on = (opts_.disable_prefix_cache == 0u);
                    runtime::RefPrefixCacheEntry entry{};
                    if (prefix_cache_on && ref_prefix_cache_.lookup(ref_ctx.cache_key, entry) &&
                        entry.encoded_ref.n_frames > 0u) {
                        ref_ctx.refs.push_back(entry.encoded_ref);
                        ref_ctx.cached_entry     = std::move(entry);
                        ref_ctx.prefix_cache_hit = true;
                    } else {
                        auto rjob         = std::make_shared<BatchJob>();
                        rjob->kind        = BatchJob::Kind::ResolveRefOnly;
                        rjob->cancel_flag = cancel_flag;
                        init_job_params(*rjob, params);
                        const orbiq_status_t rst = submit_batch_job(rjob);
                        if (rst != ORBIQ_OK) {
                            if (err_out && !rjob->error_msg.empty()) *err_out = rjob->error_msg;
                            return rst;
                        }
                        ref_ctx = std::move(rjob->out_ref_ctx);
                    }
                }
            } else {
                const orbiq_status_t ref_st = resolve_tts_reference(params, ref_ctx, err_out);
                if (ref_st != ORBIQ_OK) return ref_st;
            }

            drama3::LongFormConfig lf_cfg{};
            lf_cfg.chunker       = ccfg;
            lf_cfg.sample_rate   = audio::DacDecoder::kSampleRate;
            lf_cfg.hop_length    = audio::DacDecoder::kHopLength;
            lf_cfg.num_codebooks = cfg_.mtp.num_codebooks;
            lf_cfg.max_seq_len   = kv_pool_.config().max_seq_len;

            auto synth_fn = [&](
                const tokenizer::TextChunk&                 chunk,
                std::span<const tokenizer::Drama3Reference> chunk_refs,
                const drama3::RetryParams&                  rp,
                uint32_t                                    chunk_max_frames,
                drama3::DecodeGuard&                        guard,
                drama3::ChunkAttemptResult&                 out_att,
                std::string*                                chunk_err
            ) -> orbiq_status_t {
                if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                    return ORBIQ_ERR_CANCELLED;
                }
                orbiq_tts_params_t cp = params;
                cp.seed               = rp.seed;
                cp.temperature        = rp.temperature;
                cp.repetition_penalty = rp.repetition_penalty;
                cp.max_audio_frames   = chunk_max_frames;

                ResolvedRefContext eff_ctx = ref_ctx;
                if (chunk_refs.size() > 1u) {
                    eff_ctx.prefix_cache_hit = false;
                    eff_ctx.cached_entry     = runtime::RefPrefixCacheEntry{};
                } else if (chunk_refs.size() == 1u && ref_ctx.has_any_ref && !eff_ctx.prefix_cache_hit &&
                           opts_.disable_prefix_cache == 0u) {
                    runtime::RefPrefixCacheEntry entry{};
                    if (ref_prefix_cache_.lookup(ref_ctx.cache_key, entry) && entry.encoded_ref.n_frames > 0u) {
                        eff_ctx.cached_entry     = std::move(entry);
                        eff_ctx.prefix_cache_hit = true;
                    }
                }

                orbiq_status_t st = ORBIQ_OK;
                if (use_batch_worker) {
                    auto cjob                   = std::make_shared<BatchJob>();
                    cjob->kind                  = BatchJob::Kind::SynthesizeSinglePass;
                    cjob->text_utf8             = chunk.text;
                    init_job_params(*cjob, cp);
                    cjob->has_pre_resolved_refs = true;
                    cjob->pre_resolved_refs.assign(chunk_refs.begin(), chunk_refs.end());
                    cjob->pre_resolved_ref_ctx  = eff_ctx;
                    cjob->out_codes_tx10        = &out_att.codes_tx10;
                    cjob->out_pcm               = &out_att.pcm;
                    cjob->cancel_flag           = cancel_flag;
                    cjob->guard_opt             = &guard;
                    st = submit_batch_job(cjob);
                    out_att.telemetry = cjob->telemetry;
                    if (st != ORBIQ_OK && chunk_err && !cjob->error_msg.empty()) *chunk_err = cjob->error_msg;
                } else {
                    st = synthesize_tts_single_pass(
                        chunk.text, cp, chunk_refs, eff_ctx,
                        &out_att.codes_tx10, &out_att.pcm,
                        nullptr, nullptr, cancel_flag, &out_att.telemetry, &guard, chunk_err);
                }
                out_att.frames = (cfg_.mtp.num_codebooks > 0u)
                    ? static_cast<uint32_t>(out_att.codes_tx10.size() / cfg_.mtp.num_codebooks)
                    : 0u;
                return st;
            };

            struct CancelCbWrap {
                orbiq_pcm_callback_t cb;
                void*                ud;
                std::atomic<bool>*   cf;
            } cb_wrap{pcm_cb, user_data, cancel_flag};
            auto cancel_aware_cb = [](const float* pcm, size_t ns, uint32_t sr, void* ud) -> int {
                const auto* w = static_cast<const CancelCbWrap*>(ud);
                if (w->cf && w->cf->load(std::memory_order_acquire)) return 1;
                return w->cb ? w->cb(pcm, ns, sr, w->ud) : 0;
            };
            const orbiq_pcm_callback_t eff_cb = (pcm_cb != nullptr || cancel_flag != nullptr)
                ? static_cast<orbiq_pcm_callback_t>(cancel_aware_cb)
                : nullptr;
            void* eff_ud = (eff_cb != nullptr) ? &cb_wrap : nullptr;

            orbiq_telemetry_t lf_tel{};
            const orbiq_status_t st = drama3::LongFormSynthesizer::synthesize(
                chunks, ref_ctx.refs, params, lf_cfg, synth_fn,
                eff_cb, eff_ud, &lf_tel, out_codes_tx10, err_out);
            record_last_telemetry(lf_tel);
            if (out_telemetry != nullptr) *out_telemetry = lf_tel;
            return st;
        }
    }

    if (use_batch_worker) {
        drama3::DecodeGuard passive_guard;
        auto job            = std::make_shared<BatchJob>();
        job->kind           = BatchJob::Kind::SynthesizeSinglePass;
        job->text_utf8      = req.text_utf8;
        init_job_params(*job, params);
        job->out_codes_tx10 = out_codes_tx10;
        job->pcm_cb         = pcm_cb;
        job->user_data      = user_data;
        job->cancel_flag    = cancel_flag;
        job->guard_opt      = deterministic_or_short_cap ? nullptr : &passive_guard;
        const orbiq_status_t st = submit_batch_job(job);
        if (out_telemetry != nullptr) *out_telemetry = job->telemetry;
        if (st != ORBIQ_OK && err_out && !job->error_msg.empty()) *err_out = job->error_msg;
        return st;
    }

    ResolvedRefContext ref_ctx{};
    const orbiq_status_t ref_st = resolve_tts_reference(params, ref_ctx, err_out);
    if (ref_st != ORBIQ_OK) return ref_st;
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) return ORBIQ_ERR_CANCELLED;

    drama3::DecodeGuard passive_guard;
    drama3::DecodeGuard* guard_ptr = deterministic_or_short_cap ? nullptr : &passive_guard;
    return synthesize_tts_single_pass(
        req.text_utf8, params, ref_ctx.refs, ref_ctx,
        out_codes_tx10, nullptr, pcm_cb, user_data, cancel_flag, out_telemetry, guard_ptr, err_out);
}

orbiq_status_t Drama3Runner::synthesize_tts_single_pass(
    std::string_view                           text_utf8,
    const orbiq_tts_params_t&                  params,
    std::span<const tokenizer::Drama3Reference> refs,
    const ResolvedRefContext&                  base_ref_ctx,
    std::vector<int32_t>*                      out_codes_tx10,
    std::vector<float>*                        out_pcm,
    orbiq_pcm_callback_t                       pcm_cb,
    void*                                      user_data,
    std::atomic<bool>*                         cancel_flag,
    orbiq_telemetry_t*                         out_telemetry,
    drama3::DecodeGuard*                       guard_opt,
    std::string*                               err_out
) {
    if (out_codes_tx10) out_codes_tx10->clear();
    if (out_pcm) out_pcm->clear();
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        return ORBIQ_ERR_CANCELLED;
    }

    const auto t_start = std::chrono::steady_clock::now();

    const bool prefix_cache_on  = (opts_.disable_prefix_cache == 0u) && (refs.size() <= 1u);
    const bool prefix_cache_hit = prefix_cache_on && base_ref_ctx.prefix_cache_hit;

    // 2. Build `reference-bracket-v1` multimodal prompt matrix
    tokenizer::Drama3PromptMatrix pm{};
    orbiq_status_t st = tokenizer::Drama3PromptBuilder::build(
        tokenizer_, text_utf8, refs, pm,
        cfg_.semantic_start_id, cfg_.mtp.num_codebooks, kv_pool_.config().max_seq_len, err_out);
    if (st != ORBIQ_OK) return st;

    // 3. Admit sequence slot 0 & reset KV/GDN + Causal DAC stream state
    cuda::StreamHandle st_c = compute_stream_.handle();
    cuda::StreamHandle st_d = dac_stream_.handle();
    audio::IAudioStreamState* dac_slot0 = (!dac_states_.empty()) ? dac_states_[0].get() : nullptr;
    if ((st = kv_pool_.reset_slot(0u, st_c)) != ORBIQ_OK) return st;
    if (has_dac_ && dac_slot0) {
        if ((st = dac_slot0->reset(st_d)) != ORBIQ_OK) return st;
    }

    // Initialize GPU RNG states & device RAS history ring
    const uint64_t seed_base = (params.seed != 0ULL) ? params.seed : 42ULL;
    const uint64_t sem_rng   = seed_base;
    const uint64_t mtp_rng   = seed_base ^ 0xA5A5A5A55A5A5A5AULL;
    const int32_t  zero_i32  = 0;
    if ((st = driver_.memcpy_htod_async(ws_.d_sem_rng, &sem_rng, sizeof(sem_rng), st_c)) != ORBIQ_OK ||
        (st = driver_.memcpy_htod_async(ws_.d_mtp_rng, &mtp_rng, sizeof(mtp_rng), st_c)) != ORBIQ_OK ||
        (st = driver_.memcpy_htod_async(ws_.d_ras_hist_len, &zero_i32, sizeof(zero_i32), st_c)) != ORBIQ_OK ||
        (st = driver_.memset_d8_async(ws_.d_ras_ring, 0u, 64u * sizeof(int32_t), st_c)) != ORBIQ_OK) {
        return st;
    }

    const runtime::ExpertCacheStats cache_before = expert_cache_.stats();
    orbiq_telemetry_t tel{};
    tel.struct_size   = sizeof(orbiq_telemetry_t);
    tel.active_tier   = static_cast<uint32_t>(plan_.tier);
    tel.prompt_tokens = pm.rows;

    const auto t_pf0 = std::chrono::steady_clock::now();

    // Determine whether this prompt contains voice-cloning VQ rows (pure-text prompts skip MTP teacher-forcing!)
    bool prompt_has_vq = false;
    for (uint8_t fl : pm.is_vq_row) {
        if (fl != 0u) { prompt_has_vq = true; break; }
    }

    drama3::Drama3ExecContext ctx = make_exec_ctx();
    uint32_t start_r = 0u;
    const uint32_t prefix_rows = pm.prefix_rows;

    // 4. Prefill with RefPrefixCache snapshot restore/capture
    if (prefix_cache_on && prefix_cache_hit && prompt_has_vq &&
        prefix_rows >= 2u && prefix_rows < pm.rows &&
        base_ref_ctx.cached_entry.prefix_rows == prefix_rows &&
        base_ref_ctx.cached_entry.last_prefix_h_final.size() == cfg_.hidden_size &&
        kv_pool_.restore_slot_snapshot(0u, base_ref_ctx.cached_entry.snapshot, st_c) == ORBIQ_OK) {
        st = driver_.memcpy_htod_async(
            ws_.d_last_h_final, base_ref_ctx.cached_entry.last_prefix_h_final.data(),
            static_cast<size_t>(cfg_.hidden_size) * sizeof(float), st_c);
        if (st != ORBIQ_OK) return st;

        st = bridge_mtp_after_prefix(ctx, 0u, pm, st_c, err_out);
        if (st != ORBIQ_OK) return st;
        start_r = prefix_rows;
    }

    const bool should_capture_prefix =
        (prefix_cache_on && base_ref_ctx.has_any_ref && !prefix_cache_hit && refs.size() == 1u &&
         prompt_has_vq && prefix_rows >= 2u && prefix_rows < pm.rows);

    if (should_capture_prefix) {
        if (uva_zero_sync_mode_ && !plan_.all_experts_resident &&
            expert_cache_.free_slot_count() > 256u && prefix_rows > start_r + 64u) {
            const uint32_t mid_r = start_r + 32u;
            st = drama3::run_backbone_prefill_range(
                ctx, 0u, start_r, mid_r, pm.data.data(), pm.rows, pm.cols,
                /*run_mtp_teacher_forcing=*/true, /*run_mtp_for_end_row=*/true,
                /*force_token_by_token=*/false, st_c, err_out);
            if (st != ORBIQ_OK) return st;
            st = bulk_promote_hot_experts(st_c, 0u, err_out);
            if (st != ORBIQ_OK) return st;
            st = drama3::run_backbone_prefill_range(
                ctx, 0u, mid_r, prefix_rows, pm.data.data(), pm.rows, pm.cols,
                /*run_mtp_teacher_forcing=*/true, /*run_mtp_for_end_row=*/false,
                /*force_token_by_token=*/false, st_c, err_out);
            if (st != ORBIQ_OK) return st;
        } else {
            st = drama3::run_backbone_prefill_range(
                ctx, 0u, start_r, prefix_rows, pm.data.data(), pm.rows, pm.cols,
                /*run_mtp_teacher_forcing=*/true, /*run_mtp_for_end_row=*/false,
                /*force_token_by_token=*/false, st_c, err_out);
            if (st != ORBIQ_OK) return st;
        }

        capture_ref_prefix_snapshot(0u, prefix_rows, base_ref_ctx, refs[0], st_c);

        if ((st = bridge_mtp_after_prefix(ctx, 0u, pm, st_c, err_out)) != ORBIQ_OK ||
            (st = drama3::run_backbone_prefill_range(
                ctx, 0u, prefix_rows, pm.rows, pm.data.data(), pm.rows, pm.cols,
                /*run_mtp_teacher_forcing=*/true, /*run_mtp_for_end_row=*/false,
                /*force_token_by_token=*/false, st_c, err_out)) != ORBIQ_OK) {
            return st;
        }
    } else {
        // Always populate the 13-layer MTP KV cache over prompt rows [0, pm.rows - 1)
        // even on pure-text prompts so residual codebooks cb1..cb9 attend to full prompt context.
        st = drama3::run_backbone_prefill_range(
            ctx, 0u, start_r, pm.rows, pm.data.data(), pm.rows, pm.cols,
            /*run_mtp_teacher_forcing=*/true, /*run_mtp_for_end_row=*/false,
            /*force_token_by_token=*/false, st_c, err_out);
        if (st != ORBIQ_OK) return st;
    }

    if (uva_zero_sync_mode_ && !plan_.all_experts_resident) {
        // Bulk-promote into free VRAM slots before frame 0 without evicting warm decode experts.
        st = bulk_promote_hot_experts(st_c, 0u, err_out);
        if (st != ORBIQ_OK) return st;
    }

    if ((st = driver_.stream_synchronize(st_c)) != ORBIQ_OK) return st;
    const auto t_pf1 = std::chrono::steady_clock::now();
    tel.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        (void)kv_pool_.reset_slot(0u, st_c);
        (void)driver_.stream_synchronize(st_c);
        return ORBIQ_ERR_CANCELLED;
    }

    // 5. Autoregressive Frame Loop (GPU RAS Sampler + 13L MTP + Overlapped Async Causal DAC)
    const uint32_t max_frames = (params.max_audio_frames > 0u) ? params.max_audio_frames : 512u;
    const uint32_t max_seq    = kv_pool_.config().max_seq_len;
    const float    temp       = (params.temperature >= 0.0f) ? params.temperature : 0.7f;
    const float    top_p      = (params.top_p > 0.0f && params.top_p <= 1.0f) ? params.top_p : 0.8f;
    const int32_t  top_k      = (params.top_k > 0u) ? static_cast<int32_t>(params.top_k) : 30;
    const uint32_t n_cb       = cfg_.mtp.num_codebooks;
    const uint32_t n_res      = cfg_.mtp.residual_layers;

    const cuda::RasSampleParams sem_ras = make_sem_ras_params(params);

    std::vector<int32_t> chunk_codes;
    chunk_codes.reserve(static_cast<size_t>(dac_chunk_frames_) * n_cb);
    std::vector<int32_t> c_res(n_res, 0);
    std::vector<int64_t> prev_row(pm.cols, 0);
    std::memcpy(prev_row.data(), pm.data.data() + static_cast<size_t>(pm.rows - 1u) * pm.cols,
                pm.cols * sizeof(int64_t));

    bool   dac_in_flight       = false;
    size_t dac_pending_samples = 0u;
    bool   first_audio_sent    = false;

    auto drain_async_dac = [&](bool deliver) -> orbiq_status_t {
        if (!dac_in_flight) return ORBIQ_OK;
        const orbiq_status_t es = dac_done_ev_.synchronize();
        dac_in_flight = false;
        const size_t ns = dac_pending_samples;
        dac_pending_samples = 0u;
        if (es != ORBIQ_OK) return es;
        if (deliver && ns > 0u) {
            const float* hpcm = static_cast<const float*>(h_dac_pcm_.host_ptr());
            return deliver_dac_pcm_chunk(
                hpcm, ns, t_start, first_audio_sent, tel, guard_opt, out_pcm, pcm_cb, user_data, cancel_flag);
        }
        return ORBIQ_OK;
    };

    auto launch_async_dac = [&](const std::vector<int32_t>& codes_src, uint32_t nf) -> orbiq_status_t {
        const size_t code_bytes = static_cast<size_t>(nf) * n_cb * sizeof(int32_t);
        const size_t n_samp     = static_cast<size_t>(nf) * audio::DacDecoder::kHopLength;
        orbiq_status_t dst = driver_.memcpy_htod_async(d_dac_codes_.ptr(), codes_src.data(), code_bytes, st_d);
        if (dst != ORBIQ_OK) return dst;
        dst = dac_codec_.decode_chunk_async(
            d_dac_codes_.ptr(), nf, dac_slot0, d_dac_pcm_.ptr(), st_d, err_out);
        if (dst != ORBIQ_OK) return dst;
        dst = driver_.memcpy_dtoh_async(h_dac_pcm_.host_ptr(), d_dac_pcm_.ptr(), n_samp * sizeof(float), st_d);
        if (dst != ORBIQ_OK) return dst;
        dst = dac_done_ev_.record(st_d);
        if (dst != ORBIQ_OK) return dst;
        dac_in_flight       = true;
        dac_pending_samples = n_samp;
        return ORBIQ_OK;
    };

    const bool prof_env       = (std::getenv("ORBIQ_PROFILE") != nullptr);
    const bool graph_prof_env = (!prof_env && std::getenv("ORBIQ_GRAPH_PROFILE") != nullptr);
    const bool use_bb_graph = (!prof_env && plan_.enable_cuda_graph &&
                               (plan_.all_experts_resident || uva_zero_sync_mode_) &&
                               opts_.disable_cuda_graph == 0u && graph_cache_.is_initialized());
    runtime::CudaGraphCache* mtp_graph_ptr =
        (!prof_env && opts_.disable_cuda_graph == 0u && graph_cache_.is_initialized())
            ? &graph_cache_
            : nullptr;
    const cuda::DevicePtr d_sl0 = kv_pool_.device_seq_lens();
    int32_t* h_sem_tok = static_cast<int32_t*>(ws_.h_sem_token_pinned.host_ptr());
    const size_t step_topk_bytes = static_cast<size_t>(cfg_.num_layers) * cfg_.top_k * sizeof(int32_t);

    uint32_t pos     = pm.rows - 1u;
    uint32_t mtp_pos = pm.rows - 1u;
    orbiq_status_t ret = ORBIQ_OK;

    drama3::Drama3ProfileStats prof_stats{};
    double prof_sem_ms = 0.0, prof_mtp_ms = 0.0, prof_dac_ms = 0.0, prof_cpu_ms = 0.0, prof_bb_ms = 0.0;
    if (prof_env) {
        prof_stats.enabled = true;
        prof_stats.expert_freq.assign(static_cast<size_t>(cfg_.num_layers) * cfg_.num_experts, 0u);
        ctx.prof = &prof_stats;
    } else if (graph_prof_env) {
        prof_stats.no_sync_events = true;
        prof_stats.expert_freq.assign(static_cast<size_t>(cfg_.num_layers) * cfg_.num_experts, 0u);
    }

    cuda::CudaEvent gp_ev0, gp_ev_sem, gp_ev_bb0, gp_ev_bb1;
    if (graph_prof_env) {
        (void)gp_ev0.create(driver_, cuda::kCuEventDefault);
        (void)gp_ev_sem.create(driver_, cuda::kCuEventDefault);
        (void)gp_ev_bb0.create(driver_, cuda::kCuEventDefault);
        (void)gp_ev_bb1.create(driver_, cuda::kCuEventDefault);
    }
    double gp_sem_gpu_ms = 0.0, gp_sem_wall_ms = 0.0, gp_prom_cpu_ms = 0.0;
    double gp_mtp_unseen_ms = 0.0, gp_mtp_wall_ms = 0.0, gp_dac_ms = 0.0;
    double gp_bb_prep_ms = 0.0, gp_bb_graph_ms = 0.0, gp_total_wall_ms = 0.0;
    double gp_prep_patch_ms = 0.0, gp_prep_kv_ms = 0.0, gp_prep_graph_ms = 0.0, gp_prep_dtoh_ms = 0.0;
    uint64_t gp_frames = 0ULL, gp_bb_graph_cnt = 0ULL;
    const runtime::ExpertCacheStats gp_dec_cache_before = expert_cache_.stats();
    int32_t  gp_codes0[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    bool gp_bb_ev_pending = false;
    const uint32_t gp_ev_start_f = (max_frames >= 80u) ? 64u : ((max_frames >= 20u) ? 12u : 2u);

    const auto t_dec0 = std::chrono::steady_clock::now();
    bool promo_in_flight = false;

    bool all_mtp_emb_ready = true;
    for (const auto& ml : weights_.mtp_layers()) {
        const cuda::DevicePtr ep = ml.emb_on_host ? ml.d_emb_uva_f16 : ml.d_emb_f16;
        if (ep == 0ULL) { all_mtp_emb_ready = false; break; }
    }
    const bool can_single_graph =
        use_bb_graph && (mtp_graph_ptr != nullptr) && !prof_env &&
        (std::getenv("ORBIQ_NO_SINGLE_GRAPH") == nullptr) &&
        (weights_.d_sem_embed_f16() != 0ULL) &&
        (n_cb <= 1u || weights_.d_cb_emb_uva() != 0ULL) &&
        all_mtp_emb_ready && (n_cb <= 16u);

    if (can_single_graph) {
        const uint32_t rv = std::max<uint32_t>(1u, cfg_.mtp.residual_vocab_size);
        const uint32_t cb_stride = cfg_.mtp.codebook_size;
        const uint32_t first_unseen = 1u + cfg_.mtp.vq_backbone_codebooks;
        const float inv_bb_scale = 1.0f / std::sqrt(static_cast<float>(1u + cfg_.mtp.vq_backbone_codebooks));

        cuda::RasSampleParams mtp_rpar{};
        mtp_rpar.temperature        = temp;
        mtp_rpar.top_k              = (top_k > 0) ? top_k : 30;
        mtp_rpar.top_p              = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 0.8f;
        mtp_rpar.eps_cut            = 0.0f;
        mtp_rpar.repetition_penalty = 1.0f;
        mtp_rpar.update_ring        = false;

        const cuda::DeviceSampleParams sem_dsp = cuda::DeviceSampleParams::from_ras_params(sem_ras);
        const cuda::DeviceSampleParams mtp_dsp = cuda::DeviceSampleParams::from_ras_params(mtp_rpar);
        std::memcpy(ws_.h_sem_params_pinned.host_ptr(), &sem_dsp, sizeof(sem_dsp));

        const bool prev_is_sem = (prev_row[0] >= cfg_.semantic_start_id && prev_row[0] <= cfg_.semantic_end_id);
        const int32_t cb_sz_i32 = static_cast<int32_t>(cb_stride);
        const int32_t init_c0 = (prev_is_sem && pm.cols > 1u && cb_sz_i32 > 0)
            ? std::clamp<int32_t>(static_cast<int32_t>(prev_row[1]), 0, cb_sz_i32 - 1)
            : 0;
        *h_sem_tok = prev_is_sem ? (init_c0 + 1) : 0;
        int32_t* h_init_codes = static_cast<int32_t*>(ws_.h_mtp_codes_pinned.host_ptr());
        std::memset(h_init_codes, 0, 16u * sizeof(int32_t));
        if (prev_is_sem) {
            h_init_codes[0] = init_c0;
            for (uint32_t k = 0u; k < n_res && (2u + k) < pm.cols; ++k) {
                h_init_codes[1u + k] = static_cast<int32_t>(prev_row[2u + k]);
            }
        }

        constexpr uint32_t kRingDepth = 3u;
        const size_t sg_topk_i32 = std::max<size_t>(static_cast<size_t>(cfg_.num_layers) * cfg_.top_k, 1u);
        const size_t sg_slot_i32 = 64u + sg_topk_i32;
        cuda::PinnedBuffer sg_out_pinned;
        cuda::CudaEvent sg_ev_done[kRingDepth], sg_ev_g0[kRingDepth], sg_ev_g1[kRingDepth];
        const uint32_t ev_flags = graph_prof_env ? cuda::kCuEventDefault : cuda::kCuEventDisableTiming;

        if ((st = sg_out_pinned.allocate(driver_, kRingDepth * sg_slot_i32 * sizeof(int32_t), cuda::kCuMemHostAllocPortable)) != ORBIQ_OK) {
            ret = st;
        }
        for (uint32_t s = 0u; ret == ORBIQ_OK && s < kRingDepth; ++s) {
            if ((st = sg_ev_done[s].create(driver_, ev_flags)) != ORBIQ_OK) ret = st;
        }
        if (ret == ORBIQ_OK && graph_prof_env) {
            for (uint32_t s = 0u; ret == ORBIQ_OK && s < kRingDepth; ++s) {
                if ((st = sg_ev_g0[s].create(driver_, cuda::kCuEventDefault)) != ORBIQ_OK ||
                    (st = sg_ev_g1[s].create(driver_, cuda::kCuEventDefault)) != ORBIQ_OK) {
                    ret = st;
                }
            }
        }
        if (ret == ORBIQ_OK) {
            if ((st = driver_.memcpy_htod_async(ws_.d_sem_params, ws_.h_sem_params_pinned.host_ptr(), sizeof(sem_dsp), st_c)) != ORBIQ_OK ||
                (st = graph_cache_.update_sample_params_async(mtp_dsp, st_c)) != ORBIQ_OK ||
                (st = driver_.memcpy_htod_async(ws_.d_sem_token, h_sem_tok, sizeof(int32_t), st_c)) != ORBIQ_OK ||
                (st = driver_.memcpy_htod_async(ws_.d_mtp_codes, h_init_codes, 16u * sizeof(int32_t), st_c)) != ORBIQ_OK) {
                ret = st;
            }
        }

        if (ret == ORBIQ_OK && uva_zero_sync_mode_ && !plan_.all_experts_resident) {
            expert_cache_.set_quarantine_reserve(64u);
        }

        int32_t* sg_base = static_cast<int32_t*>(sg_out_pinned.host_ptr());
        auto sg_sem_ptr  = [&](uint32_t s) -> int32_t* { return sg_base + static_cast<size_t>(s) * sg_slot_i32; };
        auto sg_res_ptr  = [&](uint32_t s) -> int32_t* { return sg_sem_ptr(s) + 1u; };
        auto sg_topk_ptr = [&](uint32_t s) -> int32_t* { return sg_sem_ptr(s) + 64u; };

        auto run_pre_bb_graph_step = [&](cuda::StreamHandle g_st) -> orbiq_status_t {
            orbiq_status_t gst = ops_.mtp_prep_from_prev(
                ws_.d_sem_token, ws_.d_mtp_codes, weights_.d_cb_emb_uva(),
                weights_.cb_emb_uva_start_cb(), first_unseen, n_cb, cb_stride,
                weights_.cb_emb_uva_rows(), ws_.d_mtp_unseen, cfg_.hidden_size, g_st);
            if (gst != ORBIQ_OK) return gst;

            if ((gst = drama3::dispatch_linear(
                    *codec_backend_, weights_.semantic_head(), ws_.d_last_h_final, ws_.d_sem_logits, 1u, g_st, err_out)) != ORBIQ_OK ||
                (gst = ops_.sample_semantic_ras_gpu(
                    ws_.d_sem_logits, ws_.d_ras_ring, ws_.d_ras_hist_len, 0, 64u,
                    sem_ras, ws_.d_sem_rng, ws_.d_sem_token, 1u, weights_.semantic_head().M, g_st,
                    ws_.d_sem_params, false, 0ULL)) != ORBIQ_OK ||
                (gst = ops_.sem_tok_to_c0(
                    ws_.d_sem_token, ws_.d_mtp_codes, cb_sz_i32 - 1, g_st)) != ORBIQ_OK) {
                return gst;
            }

            gst = drama3::run_mtp_decode_step_device_kernels(
                ctx, 0u, ws_.d_last_h_final, d_sl0, mtp_rpar, graph_cache_.device_sample_params(), g_st, err_out);
            if (gst != ORBIQ_OK) return gst;

            return ops_.build_bb_input_and_advance(
                ws_.d_sem_token, ws_.d_mtp_codes,
                weights_.d_sem_embed_f16(), weights_.sem_embed_rows(), weights_.sem_embed_eos_row(),
                weights_.d_cb_emb_uva(), weights_.cb_emb_uva_start_cb(),
                cfg_.mtp.vq_backbone_codebooks, cb_stride, weights_.cb_emb_uva_rows(),
                inv_bb_scale, ws_.d_h, d_sl0, cfg_.hidden_size, g_st);
        };

        auto run_single_graph_step = [&](cuda::StreamHandle g_st) -> orbiq_status_t {
            orbiq_status_t gst = run_pre_bb_graph_step(g_st);
            if (gst != ORBIQ_OK) return gst;
            gst = drama3::run_backbone_decode_step(ctx, 0u, d_sl0, g_st, err_out);
            if (gst != ORBIQ_OK) return gst;
            return ops_.pack_sg_header(ws_.d_sem_token, ws_.d_mtp_codes, ws_.d_sg_pkt, n_res, g_st);
        };

        auto queue_frame = [&](uint32_t fq) -> orbiq_status_t {
            const uint32_t slot = fq % kRingDepth;
            const auto tp_a = std::chrono::steady_clock::now();
            if (promo_in_flight) {
                const orbiq_status_t wst = async_dma_.wait_misses_on_compute_stream(st_c);
                if (wst != ORBIQ_OK) return wst;
                promo_in_flight = false;
            }
            if (expert_cache_.staged_patch_count() > 0u) {
                cuda::DevicePtr d_patches = 0ULL;
                uint32_t pcount = 0u;
                orbiq_status_t pst = expert_cache_.prepare_staged_patches_h2d_async(st_c, &d_patches, &pcount, err_out);
                if (pst != ORBIQ_OK) return pst;
                if (pcount > 0u) {
                    pst = ops_.patch_expert_table_slots(expert_cache_.device_table_base(), d_patches, pcount, st_c);
                    if (pst != ORBIQ_OK) return pst;
                }
            }
            const auto tp_b = std::chrono::steady_clock::now();
            orbiq_status_t qst = kv_pool_.ensure_slot_pages(0u, pm.rows + fq + 1u, st_c, err_out);
            if (qst != ORBIQ_OK) return qst;
            const auto tp_c = std::chrono::steady_clock::now();

            const bool is_ev = graph_prof_env && (fq >= gp_ev_start_f && fq < gp_ev_start_f + 4u);
            const bool count_g = graph_prof_env && (fq >= 4u) && !is_ev;
            if (is_ev) {
                if (!prof_stats.mtp_ev0.valid()) {
                    (void)prof_stats.mtp_ev0.create(driver_, cuda::kCuEventDefault);
                    (void)prof_stats.mtp_ev1.create(driver_, cuda::kCuEventDefault);
                }
                if (fq == gp_ev_start_f) {
                    (void)prof_stats.mtp_ev0.record(st_c);
                    qst = ops_.mtp_prep_from_prev(
                        ws_.d_sem_token, ws_.d_mtp_codes, weights_.d_cb_emb_uva(),
                        weights_.cb_emb_uva_start_cb(), first_unseen, n_cb, cb_stride,
                        weights_.cb_emb_uva_rows(), ws_.d_mtp_unseen, cfg_.hidden_size, st_c);
                    if (qst == ORBIQ_OK) {
                        qst = drama3::dispatch_linear(
                            *codec_backend_, weights_.semantic_head(), ws_.d_last_h_final, ws_.d_sem_logits, 1u, st_c, err_out);
                    }
                    if (qst == ORBIQ_OK) {
                        qst = ops_.sample_semantic_ras_gpu(
                            ws_.d_sem_logits, ws_.d_ras_ring, ws_.d_ras_hist_len, 0, 64u,
                            sem_ras, ws_.d_sem_rng, ws_.d_sem_token, 1u, weights_.semantic_head().M, st_c,
                            ws_.d_sem_params, false, 0ULL);
                    }
                    if (qst == ORBIQ_OK) {
                        qst = ops_.sem_tok_to_c0(ws_.d_sem_token, ws_.d_mtp_codes, cb_sz_i32 - 1, st_c);
                    }
                    if (qst == ORBIQ_OK) (void)prof_stats.mtp_ev1.record(st_c);
                    if (qst == ORBIQ_OK) {
                        ctx.prof = &prof_stats;
                        qst = drama3::run_mtp_decode_step_device_kernels(
                            ctx, 0u, ws_.d_last_h_final, d_sl0, mtp_rpar, graph_cache_.device_sample_params(), st_c, err_out);
                        ctx.prof = nullptr;
                    }
                    if (qst == ORBIQ_OK) {
                        float sms = 0.0f;
                        if (cuda::CudaEvent::elapsed_ms(driver_, prof_stats.mtp_ev0, prof_stats.mtp_ev1, &sms) == ORBIQ_OK) {
                            prof_stats.sem_eager_ms += static_cast<double>(sms);
                        }
                        qst = ops_.build_bb_input_and_advance(
                            ws_.d_sem_token, ws_.d_mtp_codes,
                            weights_.d_sem_embed_f16(), weights_.sem_embed_rows(), weights_.sem_embed_eos_row(),
                            weights_.d_cb_emb_uva(), weights_.cb_emb_uva_start_cb(),
                            cfg_.mtp.vq_backbone_codebooks, cb_stride, weights_.cb_emb_uva_rows(),
                            inv_bb_scale, ws_.d_h, d_sl0, cfg_.hidden_size, st_c);
                    }
                } else {
                    (void)prof_stats.mtp_ev0.record(st_c);
                    qst = graph_cache_.capture_or_replay(
                        runtime::GraphCacheKey{1u, 10u}, st_c,
                        [&](cuda::StreamHandle cap_st) -> orbiq_status_t {
                            return run_pre_bb_graph_step(cap_st);
                        },
                        nullptr, err_out);
                    if (qst == ORBIQ_OK) (void)prof_stats.mtp_ev1.record(st_c);
                }
                if (qst == ORBIQ_OK) {
                    ctx.prof = &prof_stats;
                    qst = drama3::run_backbone_decode_step(ctx, 0u, d_sl0, st_c, err_out);
                    ctx.prof = nullptr;
                }
                if (qst == ORBIQ_OK && fq != gp_ev_start_f) {
                    float mms = 0.0f;
                    if (cuda::CudaEvent::elapsed_ms(driver_, prof_stats.mtp_ev0, prof_stats.mtp_ev1, &mms) == ORBIQ_OK) {
                        prof_stats.mtp_graph_ms += static_cast<double>(mms);
                        ++prof_stats.mtp_ev_frames;
                    }
                }
                if (qst == ORBIQ_OK) {
                    qst = ops_.pack_sg_header(ws_.d_sem_token, ws_.d_mtp_codes, ws_.d_sg_pkt, n_res, st_c);
                }
            } else {
                if (count_g) (void)sg_ev_g0[slot].record(st_c);
                qst = graph_cache_.capture_or_replay(
                    runtime::GraphCacheKey{1u, 4u}, st_c,
                    [&](cuda::StreamHandle cap_st) -> orbiq_status_t {
                        return run_single_graph_step(cap_st);
                    },
                    nullptr, err_out);
                if (count_g && qst == ORBIQ_OK) (void)sg_ev_g1[slot].record(st_c);
            }
            if (qst != ORBIQ_OK) return qst;
            const auto tp_d = std::chrono::steady_clock::now();

            const size_t dtoh_bytes = (uva_zero_sync_mode_ && !plan_.all_experts_resident)
                ? (sg_slot_i32 * sizeof(int32_t))
                : (17u * sizeof(int32_t));
            if ((qst = driver_.memcpy_dtoh_async(sg_sem_ptr(slot), ws_.d_sg_pkt, dtoh_bytes, st_c)) != ORBIQ_OK) {
                return qst;
            }
            qst = sg_ev_done[slot].record(st_c);
            if (qst == ORBIQ_OK) {
                bool qdone = false;
                (void)driver_.stream_query(st_c, &qdone);
            }
            const auto tp_e = std::chrono::steady_clock::now();
            if (count_g) {
                gp_prep_patch_ms += std::chrono::duration<double, std::milli>(tp_b - tp_a).count();
                gp_prep_kv_ms    += std::chrono::duration<double, std::milli>(tp_c - tp_b).count();
                gp_prep_graph_ms += std::chrono::duration<double, std::milli>(tp_d - tp_c).count();
                gp_prep_dtoh_ms  += std::chrono::duration<double, std::milli>(tp_e - tp_d).count();
            }
            return qst;
        };

        const uint32_t max_possible_f = (pm.rows < max_seq)
            ? std::min<uint32_t>(max_frames, max_seq - pm.rows)
            : 0u;
        uint32_t next_q = 0u;
        std::vector<uint32_t> retire_slots[kRingDepth];

        for (uint32_t q = 0u; ret == ORBIQ_OK && q < kRingDepth && next_q < max_possible_f; ++q) {
            st = queue_frame(next_q++);
            if (st != ORBIQ_OK) ret = st;
        }

        for (uint32_t f = 0u; ret == ORBIQ_OK && f < max_possible_f; ++f) {
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                ret = ORBIQ_ERR_CANCELLED;
                break;
            }
            const uint32_t slot = f % kRingDepth;
            const bool is_ev = graph_prof_env && (f >= gp_ev_start_f && f < gp_ev_start_f + 4u);
            const bool gp_count_frame = graph_prof_env && (f >= 4u) && !is_ev;

            const auto ts0 = std::chrono::steady_clock::now();
            if ((st = sg_ev_done[slot].synchronize()) != ORBIQ_OK) {
                ret = st;
                break;
            }
            const auto ts1 = std::chrono::steady_clock::now();
            if (gp_count_frame) {
                float sg_ms = 0.0f;
                if (cuda::CudaEvent::elapsed_ms(driver_, sg_ev_g0[slot], sg_ev_g1[slot], &sg_ms) == ORBIQ_OK) {
                    gp_bb_graph_ms += static_cast<double>(sg_ms);
                    ++gp_bb_graph_cnt;
                }
                gp_sem_wall_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            }

            if (!retire_slots[slot].empty()) {
                for (uint32_t rs : retire_slots[slot]) expert_cache_.retire_slot(rs);
                retire_slots[slot].clear();
            }

            const int32_t sem_idx = *sg_sem_ptr(slot);
            if (sem_idx <= 0) break; // EOS emitted
            const int32_t c0 = std::clamp<int32_t>(sem_idx - 1, 0, cb_sz_i32 - 1);
            const int32_t* rcodes = sg_res_ptr(slot);
            for (uint32_t k = 0u; k < n_res; ++k) {
                c_res[k] = std::clamp<int32_t>(rcodes[k], 0, static_cast<int32_t>(rv) - 1);
            }

            chunk_codes.push_back(c0);
            for (uint32_t k = 0u; k < n_res; ++k) chunk_codes.push_back(c_res[k]);
            if (out_codes_tx10 != nullptr) {
                out_codes_tx10->push_back(c0);
                for (uint32_t k = 0u; k < n_res; ++k) out_codes_tx10->push_back(c_res[k]);
            }
            ++tel.generated_tokens;

            if (tel.generated_tokens <= 8u) {
                gp_codes0[tel.generated_tokens - 1u] = c0;
            }

            if (guard_opt != nullptr && guard_opt->on_frame(c0) != drama3::GuardAbortReason::None) {
                break;
            }

            const auto tp_m0 = std::chrono::steady_clock::now();
            if (uva_zero_sync_mode_ && !plan_.all_experts_resident) {
                cuda::StreamHandle cp_st = async_dma_.copy_stream();
                uint32_t promoted_now = 0u;
                st = process_step_topk_and_promote_staged(
                    cp_st, sg_topk_ptr(slot), 1u, graph_prof_env ? &prof_stats : nullptr,
                    &retire_slots[slot], &promoted_now, err_out);
                if (st != ORBIQ_OK) { ret = st; break; }
                if (promoted_now > 0u) {
                    st = driver_.event_record(async_dma_.copy_done_event(), cp_st);
                    if (st != ORBIQ_OK) { ret = st; break; }
                    promo_in_flight = true;
                }
            }
            const auto tq0 = std::chrono::steady_clock::now();
            if (gp_count_frame) gp_prom_cpu_ms += std::chrono::duration<double, std::milli>(tq0 - tp_m0).count();

            bool next_is_ev = false;
            if (next_q < max_possible_f) {
                next_is_ev = graph_prof_env && (next_q >= gp_ev_start_f && next_q < gp_ev_start_f + 4u);
                st = queue_frame(next_q++);
                if (st != ORBIQ_OK) { ret = st; break; }
            }
            const auto tq1 = std::chrono::steady_clock::now();
            if (gp_count_frame && !next_is_ev) gp_bb_prep_ms += std::chrono::duration<double, std::milli>(tq1 - tq0).count();

            if (has_dac_ && dac_slot0 && (chunk_codes.size() / n_cb) >= dac_chunk_frames_) {
                const uint32_t nf = static_cast<uint32_t>(chunk_codes.size() / n_cb);
                st = drain_async_dac(true);
                if (st != ORBIQ_OK) { ret = st; break; }
                if (guard_opt != nullptr && guard_opt->abort_reason() != drama3::GuardAbortReason::None) {
                    break;
                }
                st = launch_async_dac(chunk_codes, nf);
                if (st != ORBIQ_OK) { ret = st; break; }
                chunk_codes.clear();
            }
            const auto ts2 = std::chrono::steady_clock::now();
            if (gp_count_frame) {
                gp_dac_ms += std::chrono::duration<double, std::milli>(ts2 - tq1).count();
                gp_total_wall_ms += std::chrono::duration<double, std::milli>(ts2 - ts0).count();
                ++gp_frames;
            }
            if ((f & 15u) == 15u) track_vram_peak();
        }

        (void)driver_.stream_synchronize(st_c);
        if (promo_in_flight) {
            (void)driver_.stream_synchronize(async_dma_.copy_stream());
            promo_in_flight = false;
        }
        expert_cache_.retire_all_quarantined();
        expert_cache_.set_quarantine_reserve(0u);
        if (uva_zero_sync_mode_ && !plan_.all_experts_resident) {
            (void)expert_cache_.flush_device_table(st_c);
        }
    } else {
    for (uint32_t f = 0u; f < max_frames && pos + 1u < max_seq; ++f) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            ret = ORBIQ_ERR_CANCELLED;
            break;
        }
        const bool is_ev_sample_frame = graph_prof_env && (f >= gp_ev_start_f && f < gp_ev_start_f + 4u);
        const bool gp_count_frame     = graph_prof_env && (f >= 4u) && !is_ev_sample_frame;
        const auto ts0 = std::chrono::steady_clock::now();
        if (gp_count_frame) (void)gp_ev0.record(st_c);
        // 5A. Semantic LM Head GEMV + GPU-side RAS Sampler (reads 4B sem_tok + 1.25KB step topk log in 1 sync!)
        if ((st = drama3::dispatch_linear(
                *codec_backend_, weights_.semantic_head(), ws_.d_last_h_final, ws_.d_sem_logits, 1u, st_c, err_out)) != ORBIQ_OK ||
            (st = ops_.sample_semantic_ras_gpu(
                ws_.d_sem_logits, ws_.d_ras_ring, ws_.d_ras_hist_len, 0, 64u,
                sem_ras, ws_.d_sem_rng, ws_.d_sem_token, 1u, weights_.semantic_head().M, st_c)) != ORBIQ_OK ||
            (st = driver_.memcpy_dtoh_async(h_sem_tok, ws_.d_sem_token, sizeof(int32_t), st_c)) != ORBIQ_OK) {
            ret = st;
            break;
        }
        if (f > 0u && uva_zero_sync_mode_ && !plan_.all_experts_resident) {
            st = driver_.memcpy_dtoh_async(ws_.h_step_topk_pinned.host_ptr(), ws_.d_step_topk_log, step_topk_bytes, st_c);
            if (st != ORBIQ_OK) { ret = st; break; }
        }
        if (gp_count_frame) (void)gp_ev_sem.record(st_c);
        if ((st = driver_.stream_synchronize(st_c)) != ORBIQ_OK) {
            ret = st;
            break;
        }
        const auto ts1 = std::chrono::steady_clock::now();
        if (prof_env) prof_sem_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        if (graph_prof_env && gp_bb_ev_pending) {
            float bb_ms = 0.0f;
            if (cuda::CudaEvent::elapsed_ms(driver_, gp_ev_bb0, gp_ev_bb1, &bb_ms) == ORBIQ_OK) {
                gp_bb_graph_ms += static_cast<double>(bb_ms);
                ++gp_bb_graph_cnt;
            }
            gp_bb_ev_pending = false;
        }
        if (gp_count_frame) {
            float sem_ms = 0.0f;
            if (cuda::CudaEvent::elapsed_ms(driver_, gp_ev0, gp_ev_sem, &sem_ms) == ORBIQ_OK) {
                gp_sem_gpu_ms += static_cast<double>(sem_ms);
            }
            gp_sem_wall_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }

        // Update LFU cache stats & launch <= 4 background hot-expert promotions on `copy_stream`
        // overlapped 100% behind 13-layer Codebook-MTP on `compute_stream` (0 ms wall overhead!).
        promo_in_flight = false;
        if (f > 0u && uva_zero_sync_mode_ && !plan_.all_experts_resident) {
            cuda::StreamHandle cp_st = async_dma_.copy_stream();
            uint32_t promoted_now = 0u;
            st = process_step_topk_and_promote(
                cp_st, 1u, (prof_env || graph_prof_env) ? &prof_stats : nullptr, &promoted_now, err_out);
            if (st != ORBIQ_OK) { ret = st; break; }
            if (promoted_now > 0u) {
                st = driver_.event_record(async_dma_.copy_done_event(), cp_st);
                if (st != ORBIQ_OK) { ret = st; break; }
                promo_in_flight = true;
            }
        }
        const auto ts1b = std::chrono::steady_clock::now();
        if (gp_count_frame) gp_prom_cpu_ms += std::chrono::duration<double, std::milli>(ts1b - ts1).count();

        const int32_t sem_idx = *h_sem_tok;
        if (sem_idx <= 0) break; // EOS emitted
        const int32_t c0 = std::clamp<int32_t>(sem_idx - 1, 0, static_cast<int32_t>(cfg_.mtp.codebook_size) - 1);
        const int32_t main_tok = cfg_.semantic_start_id + c0;

        // 5B. 13-layer Codebook-MTP (CUDA Graph #2 when enabled; 0 intermediate host syncs!)
        weights_.compute_mtp_unseen_row(prev_row.data(), pm.cols, cfg_, ws_.h_unseen_rows.data());
        const auto ts1c = std::chrono::steady_clock::now();
        if (gp_count_frame) ctx.prof = &prof_stats;
        st = drama3::run_mtp_decode_step(
            ctx, 0u, mtp_pos, ws_.d_last_h_final, c0, true, ws_.h_unseen_rows.data(),
            temp, top_k, top_p, c_res.data(), nullptr, st_c, err_out, mtp_graph_ptr);
        if (gp_count_frame) ctx.prof = nullptr;
        if (st != ORBIQ_OK) { ret = st; break; }
        ++mtp_pos;
        const auto ts2 = std::chrono::steady_clock::now();
        if (prof_env) prof_mtp_ms += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        if (gp_count_frame) {
            gp_mtp_unseen_ms += std::chrono::duration<double, std::milli>(ts1c - ts1b).count();
            gp_mtp_wall_ms   += std::chrono::duration<double, std::milli>(ts2 - ts1c).count();
        }

        chunk_codes.push_back(c0);
        for (uint32_t k = 0u; k < n_res; ++k) chunk_codes.push_back(c_res[k]);
        if (out_codes_tx10 != nullptr) {
            out_codes_tx10->push_back(c0);
            for (uint32_t k = 0u; k < n_res; ++k) out_codes_tx10->push_back(c_res[k]);
        }
        ++tel.generated_tokens;
        if (tel.generated_tokens <= 8u) {
            gp_codes0[tel.generated_tokens - 1u] = c0;
        }

        if (guard_opt != nullptr && guard_opt->on_frame(c0) != drama3::GuardAbortReason::None) {
            break;
        }

        // 5C. Overlapped Async Causal `DacDecoder` on `dac_stream` every `dac_chunk_frames_` frames
        if (has_dac_ && dac_slot0 && (chunk_codes.size() / n_cb) >= dac_chunk_frames_) {
            const uint32_t nf = static_cast<uint32_t>(chunk_codes.size() / n_cb);
            st = drain_async_dac(true);
            if (st != ORBIQ_OK) { ret = st; break; }
            if (guard_opt != nullptr && guard_opt->abort_reason() != drama3::GuardAbortReason::None) {
                break;
            }
            st = launch_async_dac(chunk_codes, nf);
            if (st != ORBIQ_OK) { ret = st; break; }
            chunk_codes.clear();
        }
        const auto ts3 = std::chrono::steady_clock::now();
        if (prof_env) prof_dac_ms += std::chrono::duration<double, std::milli>(ts3 - ts2).count();
        if (gp_count_frame) gp_dac_ms += std::chrono::duration<double, std::milli>(ts3 - ts2).count();

        // 5D. Advance backbone step `pos + 1` (overlapped with `dac_stream`!)
        prev_row[0] = main_tok;
        prev_row[1] = c0;
        for (uint32_t k = 0u; k < n_res; ++k) prev_row[2u + k] = c_res[k];
        ++pos;

        if (!weights_.build_backbone_input_row(prev_row.data(), pm.cols, cfg_, ws_.h_in_rows.data())) {
            set_err(err_out, "Drama3Runner: failed building decode backbone input row");
            ret = ORBIQ_ERR_INTERNAL;
            break;
        }
        if ((st = kv_pool_.ensure_slot_pages(0u, pos + 1u, st_c, err_out)) != ORBIQ_OK ||
            (st = kv_pool_.set_slot_seq_len(0u, pos + 1u, st_c)) != ORBIQ_OK ||
            (st = driver_.memcpy_htod_async(ws_.d_h, ws_.h_in_rows.data(),
                                            static_cast<size_t>(cfg_.hidden_size) * sizeof(float), st_c)) != ORBIQ_OK) {
            ret = st;
            break;
        }
        if (promo_in_flight) {
            st = async_dma_.wait_misses_on_compute_stream(st_c);
            if (st != ORBIQ_OK) { ret = st; break; }
            promo_in_flight = false;
        }
        const auto ts4 = std::chrono::steady_clock::now();
        if (prof_env) prof_cpu_ms += std::chrono::duration<double, std::milli>(ts4 - ts3).count();
        if (gp_count_frame) gp_bb_prep_ms += std::chrono::duration<double, std::milli>(ts4 - ts3).count();

        if (use_bb_graph && !is_ev_sample_frame) {
            if (gp_count_frame) (void)gp_ev_bb0.record(st_c);
            st = graph_cache_.capture_or_replay(
                runtime::GraphCacheKey{1u, 0u}, st_c,
                [&](cuda::StreamHandle cap_st) -> orbiq_status_t {
                    return drama3::run_backbone_decode_step(ctx, 0u, d_sl0, cap_st, err_out);
                },
                nullptr, err_out);
            if (gp_count_frame && st == ORBIQ_OK) {
                (void)gp_ev_bb1.record(st_c);
                gp_bb_ev_pending = true;
            }
        } else {
            if (is_ev_sample_frame) ctx.prof = &prof_stats;
            st = drama3::run_backbone_decode_step(ctx, 0u, d_sl0, st_c, err_out);
            if (is_ev_sample_frame) ctx.prof = nullptr;
        }
        if (st != ORBIQ_OK) { ret = st; break; }
        if (prof_env) {
            (void)driver_.stream_synchronize(st_c);
            prof_bb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts4).count();
        }
        if (gp_count_frame) {
            gp_total_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ++gp_frames;
        }

        if ((f & 15u) == 15u) track_vram_peak();
    }
    }

    if (promo_in_flight) {
        (void)driver_.stream_synchronize(async_dma_.copy_stream());
    }
    // Kick off non-blocking LFU convergence on `copy_stream` overlapped with final DAC tail drain.
    bool tail_promo = false;
    if (uva_zero_sync_mode_ && !plan_.all_experts_resident && ret == ORBIQ_OK &&
        (expert_cache_.free_slot_count() > 0u || decode_token_counter_ < 2048ULL)) {
        if (bulk_promote_hot_experts(async_dma_.copy_stream(), 96u, nullptr) == ORBIQ_OK) {
            tail_promo = true;
        }
    }

    if (graph_prof_env && gp_bb_ev_pending) {
        (void)driver_.stream_synchronize(st_c);
        float bb_ms = 0.0f;
        if (cuda::CudaEvent::elapsed_ms(driver_, gp_ev_bb0, gp_ev_bb1, &bb_ms) == ORBIQ_OK) {
            gp_bb_graph_ms += static_cast<double>(bb_ms);
            ++gp_bb_graph_cnt;
        }
        gp_bb_ev_pending = false;
    }

    if (prof_env && tel.generated_tokens > 0ULL) {
        const double nf = static_cast<double>(tel.generated_tokens);
        uint64_t total_acc = 0ULL, unique_used = 0ULL;
        std::vector<uint32_t> freqs = prof_stats.expert_freq;
        for (uint32_t c : freqs) {
            total_acc += c;
            if (c > 0u) ++unique_used;
        }
        std::sort(freqs.begin(), freqs.end(), std::greater<uint32_t>());
        const size_t cap = std::min<size_t>(plan_.lru_slot_count, freqs.size());
        auto top_pct = [&](size_t k) -> double {
            const size_t n = std::min(k, freqs.size());
            uint64_t s = 0ULL;
            for (size_t i = 0u; i < n; ++i) s += freqs[i];
            return (total_acc > 0ULL) ? (100.0 * static_cast<double>(s) / static_cast<double>(total_acc)) : 0.0;
        };
        std::fprintf(stderr,
            "[ORBIQ_PROFILE] frames=%llu | per-token ms: sem=%.2f mtp=%.2f dac=%.2f cpu_in=%.2f bb_total=%.2f "
            "(attn_gdn=%.2f router_sync_dma=%.2f shared=%.2f routed_moe=%.2f) | "
            "experts: unique=%llu/%zu oracle[1500=%.1f%% 1800=%.1f%% 2200=%.1f%% %zu=%.1f%%]\n",
            static_cast<unsigned long long>(tel.generated_tokens),
            prof_sem_ms / nf, prof_mtp_ms / nf, prof_dac_ms / nf, prof_cpu_ms / nf, prof_bb_ms / nf,
            prof_stats.attn_gdn_ms / nf, prof_stats.router_sync_dma_ms / nf,
            prof_stats.shared_exp_ms / nf, prof_stats.routed_moe_ms / nf,
            static_cast<unsigned long long>(unique_used), freqs.size(),
            top_pct(1500u), top_pct(1800u), top_pct(2200u), cap, top_pct(cap)
        );
    } else if (graph_prof_env && gp_frames > 0ULL) {
        const double gnf = static_cast<double>(gp_frames);
        const double bnf = static_cast<double>(std::max<uint64_t>(gp_bb_graph_cnt, 1ULL));
        const double mnf = static_cast<double>(std::max<uint64_t>(prof_stats.mtp_ev_frames, 1ULL));
        const double enf = static_cast<double>(std::max<uint64_t>(prof_stats.ev_frames, 1ULL));
        const double bb_graph_avg = (gp_bb_graph_cnt > 0ULL) ? (gp_bb_graph_ms / bnf) : 0.0;
        const double mtp_graph_avg = (prof_stats.mtp_ev_frames > 0ULL) ? (prof_stats.mtp_graph_ms / mnf) : 0.0;
        const double sem_gpu_avg = gp_sem_gpu_ms / gnf;
        const double sem_wall_avg = gp_sem_wall_ms / gnf;
        const double mtp_wall_avg = gp_mtp_wall_ms / gnf;
        const double tot_avg = gp_total_wall_ms / gnf;

        uint64_t total_acc = 0ULL, unique_used = 0ULL;
        std::vector<uint32_t> freqs = prof_stats.expert_freq;
        for (uint32_t c : freqs) {
            total_acc += c;
            if (c > 0u) ++unique_used;
        }
        std::sort(freqs.begin(), freqs.end(), std::greater<uint32_t>());
        const size_t cap = std::min<size_t>(plan_.lru_slot_count, freqs.size());
        auto top_pct = [&](size_t k) -> double {
            const size_t n = std::min(k, freqs.size());
            uint64_t s = 0ULL;
            for (size_t i = 0u; i < n; ++i) s += freqs[i];
            return (total_acc > 0ULL) ? (100.0 * static_cast<double>(s) / static_cast<double>(total_acc)) : 0.0;
        };
        const double gdn_sum  = (prof_stats.gdn_proj_ms + prof_stats.gdn_recur_ms + prof_stats.gdn_out_ms) / enf;
        const double attn_sum = (prof_stats.attn_proj_ms + prof_stats.attn_gqa_ms + prof_stats.attn_out_ms) / enf;
        const double moe_sum  = (prof_stats.moe_rht_in_ms + prof_stats.moe_gu_ms +
                                 prof_stats.moe_rht_dn_ms + prof_stats.moe_dn_ms) / enf;
        const runtime::ExpertCacheStats gp_dec_cache_after = expert_cache_.stats();
        const uint64_t dec_hits   = gp_dec_cache_after.hits - gp_dec_cache_before.hits;
        const uint64_t dec_misses = gp_dec_cache_after.misses - gp_dec_cache_before.misses;
        const uint64_t dec_tot    = dec_hits + dec_misses;
        const uint64_t pf_hits    = (gp_dec_cache_before.hits - cache_before.hits);
        const uint64_t pf_misses  = (gp_dec_cache_before.misses - cache_before.misses);
        const uint64_t pf_tot     = pf_hits + pf_misses;
        const double dec_hit_pct  = (dec_tot > 0ULL) ? (100.0 * static_cast<double>(dec_hits) / static_cast<double>(dec_tot)) : 100.0;
        const double pf_hit_pct   = (pf_tot > 0ULL) ? (100.0 * static_cast<double>(pf_hits) / static_cast<double>(pf_tot)) : 100.0;
        const double misses_per_tok = (tel.generated_tokens > 0ULL)
            ? (static_cast<double>(dec_misses) / static_cast<double>(tel.generated_tokens))
            : 0.0;
        const double pnf = static_cast<double>(std::max<uint64_t>(gp_frames, 1ULL));
        std::fprintf(stderr,
            "[ORBIQ_GRAPH_PROFILE] warm_frames=%llu tok/s=%.2f (%.2f ms/tok) | "
            "sem(gpu=%.2f sync1=%.2f) promote_cpu=%.2f pre_bb_graph=%.2f mtp(u=%.2f h2d=%.2f) "
            "dac_cpu=%.2f bb_prep=%.2f(patch=%.2f kv=%.2f launch=%.2f dtoh=%.2f) sg_graph_gpu=%.2f | "
            "hit(pf=%.1f%% dec=%.1f%% miss/tok=%.1f) | codes0=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
            static_cast<unsigned long long>(gp_frames),
            (tot_avg > 0.0) ? (1000.0 / tot_avg) : 0.0, tot_avg,
            sem_gpu_avg, std::max(0.0, sem_wall_avg - sem_gpu_avg),
            gp_prom_cpu_ms / gnf, mtp_graph_avg,
            gp_mtp_unseen_ms / gnf, std::max(0.0, mtp_wall_avg - mtp_graph_avg),
            gp_dac_ms / gnf, gp_bb_prep_ms / gnf,
            gp_prep_patch_ms / pnf, gp_prep_kv_ms / pnf, gp_prep_graph_ms / pnf, gp_prep_dtoh_ms / pnf,
            bb_graph_avg,
            pf_hit_pct, dec_hit_pct, misses_per_tok,
            gp_codes0[0], gp_codes0[1], gp_codes0[2], gp_codes0[3],
            gp_codes0[4], gp_codes0[5], gp_codes0[6], gp_codes0[7]
        );
        if (prof_stats.ev_frames > 0ULL) {
            const double eager_span = prof_stats.bb_eager_span_ms / enf;
            const double bb_graph_est = std::max(0.0, bb_graph_avg - mtp_graph_avg);
            std::fprintf(stderr,
                "[ORBIQ_GRAPH_PROFILE_BB] ev_frames=%llu bb_eager_span=%.2f vs bb_graph_est=%.2f (launch_overhead=%.2f) | "
                "gdn=%.2f(proj=%.2f recur=%.2f out=%.2f) attn=%.2f(qkv=%.2f gqa=%.2f out=%.2f) "
                "post_router=%.2f shared_exp=%.2f moe=%.2f(rht_in=%.2f gu=%.2f rht_dn=%.2f dn=%.2f) final_norm=%.2f | "
                "experts: unique=%llu/%zu oracle[%zu=%.1f%%]\n",
                static_cast<unsigned long long>(prof_stats.ev_frames),
                eager_span, bb_graph_est, std::max(0.0, eager_span - bb_graph_est),
                gdn_sum, prof_stats.gdn_proj_ms / enf, prof_stats.gdn_recur_ms / enf, prof_stats.gdn_out_ms / enf,
                attn_sum, prof_stats.attn_proj_ms / enf, prof_stats.attn_gqa_ms / enf, prof_stats.attn_out_ms / enf,
                prof_stats.post_router_ms / enf, prof_stats.shared_exp_ms / enf,
                moe_sum, prof_stats.moe_rht_in_ms / enf, prof_stats.moe_gu_ms / enf,
                prof_stats.moe_rht_dn_ms / enf, prof_stats.moe_dn_ms / enf,
                prof_stats.final_norm_ms / enf,
                static_cast<unsigned long long>(unique_used), freqs.size(), cap, top_pct(cap)
            );
            if (prof_stats.mtp_sub_frames > 0ULL) {
                const double mn = static_cast<double>(prof_stats.mtp_sub_frames);
                std::fprintf(stderr,
                    "[ORBIQ_GRAPH_PROFILE_MTP] sub_frames=%llu pre_bb_graph=%.2f vs eager(sem=%.2f mtp=%.2f | "
                    "eh=%.2f qkv=%.2f gqa=%.2f wo=%.2f ffn=%.2f head=%.2f ras=%.2f)\n",
                    static_cast<unsigned long long>(prof_stats.mtp_sub_frames),
                    mtp_graph_avg,
                    prof_stats.sem_eager_ms / mn, prof_stats.mtp_eager_span_ms / mn,
                    prof_stats.mtp_eh_ms / mn, prof_stats.mtp_qkv_ms / mn, prof_stats.mtp_gqa_ms / mn,
                    prof_stats.mtp_wo_ms / mn, prof_stats.mtp_ffn_ms / mn,
                    prof_stats.mtp_head_ms / mn, prof_stats.mtp_ras_ms / mn
                );
            }
        }
    }

    // 6. Drain in-flight DAC & flush remaining tail frames cleanly (always draining on cancel/error -> 0 leak!)
    {
        const orbiq_status_t ds = drain_async_dac(ret == ORBIQ_OK);
        if (ret == ORBIQ_OK && ds != ORBIQ_OK) ret = ds;
    }
    if (ret == ORBIQ_OK && has_dac_ && dac_slot0 && !chunk_codes.empty()) {
        uint32_t nf = static_cast<uint32_t>(chunk_codes.size() / n_cb);
        if (guard_opt != nullptr && guard_opt->abort_reason() != drama3::GuardAbortReason::None) {
            const uint64_t delivered_frames = tel.audio_samples / audio::DacDecoder::kHopLength;
            const uint64_t trim_to = guard_opt->trim_to_frame();
            nf = (delivered_frames < trim_to)
                ? static_cast<uint32_t>(std::min<uint64_t>(nf, trim_to - delivered_frames))
                : 0u;
        }
        if (nf > 0u) {
            orbiq_status_t ls = launch_async_dac(chunk_codes, nf);
            if (ls != ORBIQ_OK) {
                ret = ls;
            } else {
                ret = drain_async_dac(true);
            }
        }
    }
    if (ret == ORBIQ_OK) {
        apply_guard_trim(guard_opt, n_cb, out_codes_tx10, out_pcm, tel);
    }

    // Reclaim KV pages cleanly before returning (guarantees 0 page leak on both success and cancel!)
    (void)driver_.stream_synchronize(st_c);
    (void)driver_.stream_synchronize(st_d);
    if (tail_promo || (uva_zero_sync_mode_ && !plan_.all_experts_resident)) {
        (void)driver_.stream_synchronize(async_dma_.copy_stream());
    }
    (void)kv_pool_.reset_slot(0u, st_c);
    (void)driver_.stream_synchronize(st_c);

    const auto t_dec1 = std::chrono::steady_clock::now();
    tel.decode_ms   = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    tel.tok_per_sec = (tel.decode_ms > 0.0) ? (static_cast<double>(tel.generated_tokens) * 1000.0 / tel.decode_ms) : 0.0;
    const double audio_ms = static_cast<double>(tel.audio_samples) * 1000.0 /
                            static_cast<double>(audio::DacDecoder::kSampleRate);
    tel.audio_rtf = (tel.decode_ms > 0.0) ? (audio_ms / tel.decode_ms) : 0.0;
    if (!first_audio_sent) {
        tel.ttfa_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_start).count();
    }

    track_vram_peak();
    const runtime::ExpertCacheStats cache_after = expert_cache_.stats();
    const cuda::GpuTelemetryInfo    gpu_telem   = driver_.query_telemetry();
    tel.peak_vram_bytes     = peak_vram_bytes();
    tel.peak_ram_bytes      = runtime::MemoryPlanner::query_process_ram_bytes();
    tel.expert_cache_hits   = cache_after.hits - cache_before.hits;
    tel.expert_cache_misses = cache_after.misses - cache_before.misses;
    tel.gpu_clock_mhz       = gpu_telem.sm_clock_mhz;
    tel.gpu_temp_c          = gpu_telem.temp_c;

    record_last_telemetry(tel);
    if (out_telemetry != nullptr) *out_telemetry = tel;
    if (ret == ORBIQ_OK && std::getenv("ORBIQ_GRAPH_PROFILE") != nullptr &&
        tel.generated_tokens >= 32u && kv_pool_.is_initialized()) {
        const uint32_t dbg_seq = std::min<uint32_t>(180u, kv_pool_.config().max_seq_len);
        if (dbg_seq >= 2u && kv_pool_.ensure_slot_pages(0u, dbg_seq, st_c) == ORBIQ_OK) {
            cuda::DeviceBuffer d_dbg_sl;
            if (d_dbg_sl.allocate(driver_, 256u) == ORBIQ_OK) {
                const uint32_t sl_v = dbg_seq;
                (void)d_dbg_sl.copy_from_host(&sl_v, sizeof(uint32_t));
                cuda::CudaEvent ev_a, ev_b;
                (void)ev_a.create(driver_, cuda::kCuEventDefault);
                (void)ev_b.create(driver_, cuda::kCuEventDefault);

                auto time_graph = [&](auto&& record_fn, uint32_t iters) -> double {
                    if (record_fn() != ORBIQ_OK) return -1.0;
                    (void)driver_.stream_synchronize(st_c);
                    if (driver_.stream_begin_capture(st_c) != ORBIQ_OK) return -1.0;
                    if (record_fn() != ORBIQ_OK) {
                        cuda::CudaGraph ab;
                        (void)ab.end_capture(driver_, st_c);
                        return -1.0;
                    }
                    cuda::CudaGraph cg;
                    if (cg.end_capture(driver_, st_c) != ORBIQ_OK) return -1.0;
                    cuda::CudaGraphExec cge;
                    if (cg.instantiate(&cge) != ORBIQ_OK) return -1.0;
                    if (cge.launch(st_c) != ORBIQ_OK) return -1.0;
                    (void)driver_.stream_synchronize(st_c);
                    double tot = 0.0;
                    for (uint32_t r = 0u; r < iters; ++r) {
                        (void)ev_a.record(st_c);
                        if (cge.launch(st_c) != ORBIQ_OK) return -1.0;
                        (void)ev_b.record(st_c);
                        (void)ev_b.synchronize();
                        float ms = 0.0f;
                        if (cuda::CudaEvent::elapsed_ms(driver_, ev_a, ev_b, &ms) == ORBIQ_OK) {
                            tot += static_cast<double>(ms);
                        }
                    }
                    return tot / static_cast<double>(iters);
                };

                drama3::Drama3ExecContext dbg_ctx = make_exec_ctx();
                dbg_ctx.prof = nullptr;

                const double sem_g_ms = time_graph([&]() -> orbiq_status_t {
                    const orbiq_status_t st0 = drama3::dispatch_linear(
                        *codec_backend_, weights_.semantic_head(), ws_.d_last_h_final, ws_.d_sem_logits, 1u, st_c);
                    if (st0 != ORBIQ_OK) return st0;
                    cuda::RasSampleParams rp{};
                    rp.temperature        = params.temperature;
                    rp.top_k              = params.top_k;
                    rp.top_p              = params.top_p;
                    rp.repetition_penalty = params.repetition_penalty;
                    return ops_.sample_semantic_ras_gpu(
                        ws_.d_sem_logits, ws_.d_ras_ring, ws_.d_ras_hist_len, 0, 16u,
                        rp, ws_.d_sem_rng, ws_.d_sem_token, 1u, weights_.semantic_head().M, st_c);
                }, 8u);

                const double mtp_g_ms = time_graph([&]() -> orbiq_status_t {
                    (void)kv_pool_.set_slot_seq_len(0u, 1u, st_c);
                    return drama3::run_mtp_decode_step(
                        dbg_ctx, 0u, 0u, ws_.d_last_h_final, cfg_.semantic_start_id, true,
                        nullptr, params.temperature, params.top_k, params.top_p, nullptr, nullptr, st_c);
                }, 8u);

                drama3::Drama3ProfileStats dbg_prof{};
                dbg_prof.enabled        = true;
                dbg_prof.no_sync_events = true;
                dbg_ctx.prof            = &dbg_prof;

                const bool saved_ov = ws_.allow_overlap_shared;
                ws_.allow_overlap_shared = true;
                double bb_g_ms = 0.0;
                double gdn_p = 0.0, gdn_r = 0.0, gdn_o = 0.0;
                double att_p = 0.0, att_g = 0.0, att_o = 0.0;
                double router_m = 0.0, sh_m = 0.0, m_rin = 0.0, m_gu = 0.0, m_rdn = 0.0, m_dn = 0.0, fn_m = 0.0;
                {
                    cuda::CudaGraph cg;
                    cuda::CudaGraphExec cge;
                    if (drama3::run_backbone_decode_step(dbg_ctx, 0u, d_dbg_sl.ptr(), st_c) == ORBIQ_OK &&
                        driver_.stream_synchronize(st_c) == ORBIQ_OK &&
                        driver_.stream_begin_capture(st_c) == ORBIQ_OK) {
                        const orbiq_status_t rst = drama3::run_backbone_decode_step(dbg_ctx, 0u, d_dbg_sl.ptr(), st_c);
                        if (rst == ORBIQ_OK && cg.end_capture(driver_, st_c) == ORBIQ_OK &&
                            cg.instantiate(&cge) == ORBIQ_OK && cge.launch(st_c) == ORBIQ_OK) {
                            (void)driver_.stream_synchronize(st_c);
                            constexpr uint32_t kBbRep = 4u;
                            for (uint32_t r = 0u; r < kBbRep; ++r) {
                                (void)ev_a.record(st_c);
                                (void)cge.launch(st_c);
                                (void)ev_b.record(st_c);
                                (void)ev_b.synchronize();
                                float ms = 0.0f;
                                if (cuda::CudaEvent::elapsed_ms(driver_, ev_a, ev_b, &ms) == ORBIQ_OK) {
                                    bb_g_ms += static_cast<double>(ms);
                                }
                                auto elap = [&](size_t a, size_t b) -> double {
                                    float em = 0.0f;
                                    if (a < dbg_prof.layer_evs.size() && b < dbg_prof.layer_evs.size() &&
                                        cuda::CudaEvent::elapsed_ms(driver_, dbg_prof.layer_evs[a], dbg_prof.layer_evs[b], &em) == ORBIQ_OK) {
                                        return static_cast<double>(em);
                                    }
                                    return 0.0;
                                };
                                for (uint32_t L = 0u; L < cfg_.num_layers; ++L) {
                                    const size_t base = static_cast<size_t>(L) * 10u;
                                    if (!weights_.layers()[L].is_full_attn) {
                                        gdn_p += elap(base + 0u, base + 1u);
                                        gdn_r += elap(base + 1u, base + 2u);
                                        gdn_o += elap(base + 2u, base + 3u);
                                    } else {
                                        att_p += elap(base + 0u, base + 1u);
                                        att_g += elap(base + 1u, base + 2u);
                                        att_o += elap(base + 2u, base + 3u);
                                    }
                                    router_m += elap(base + 3u, base + 4u);
                                    sh_m     += elap(base + 4u, base + 5u);
                                    m_rin    += elap(base + 5u, base + 6u);
                                    m_gu     += elap(base + 6u, base + 7u);
                                    m_rdn    += elap(base + 7u, base + 8u);
                                    m_dn     += elap(base + 8u, base + 9u);
                                }
                                fn_m += elap(static_cast<size_t>(cfg_.num_layers) * 10u - 1u,
                                             static_cast<size_t>(cfg_.num_layers) * 10u);
                            }
                            bb_g_ms /= kBbRep;
                            gdn_p /= kBbRep; gdn_r /= kBbRep; gdn_o /= kBbRep;
                            att_p /= kBbRep; att_g /= kBbRep; att_o /= kBbRep;
                            router_m /= kBbRep; sh_m /= kBbRep;
                            m_rin /= kBbRep; m_gu /= kBbRep; m_rdn /= kBbRep; m_dn /= kBbRep;
                            fn_m /= kBbRep;
                        } else {
                            cuda::CudaGraph ab;
                            (void)ab.end_capture(driver_, st_c);
                        }
                    }
                }
                ws_.allow_overlap_shared = false;
                dbg_ctx.prof = nullptr;
                const double bb_no_ov_ms = time_graph([&]() -> orbiq_status_t {
                    return drama3::run_backbone_decode_step(dbg_ctx, 0u, d_dbg_sl.ptr(), st_c);
                }, 4u);
                ws_.allow_overlap_shared = saved_ov;

                std::fprintf(stderr,
                    "[ORBIQ_INGRAPH] sem=%.2f mtp=%.2f | bb=%.2f (no_ov=%.2f) | "
                    "gdn=%.2f(proj=%.2f rec=%.2f out=%.2f) attn=%.2f(qkv=%.2f gqa=%.2f out=%.2f) "
                    "router=%.2f sh_launch=%.2f moe=%.2f(rin=%.2f gu=%.2f rdn=%.2f dn+shw=%.2f) fn=%.2f | "
                    "slots=%u/%u res=%u\n",
                    sem_g_ms, mtp_g_ms, bb_g_ms, bb_no_ov_ms,
                    gdn_p + gdn_r + gdn_o, gdn_p, gdn_r, gdn_o,
                    att_p + att_g + att_o, att_p, att_g, att_o,
                    router_m, sh_m,
                    m_rin + m_gu + m_rdn + m_dn, m_rin, m_gu, m_rdn, m_dn, fn_m,
                    expert_cache_.usable_slots(), expert_cache_.capacity_slots(),
                    expert_cache_.stats().resident_count);
            }
            (void)kv_pool_.reset_slot(0u, st_c);
            (void)driver_.stream_synchronize(st_c);
        }
    }
    return ret;
}

orbiq_status_t Drama3Runner::submit_batch_job(std::shared_ptr<BatchJob> job) {
    if (!job) return ORBIQ_ERR_INVALID_ARG;
    {
        std::lock_guard<std::mutex> lk(batch_mu_);
        if (batch_stop_.load(std::memory_order_acquire) || !batch_worker_thread_.joinable()) {
            return ORBIQ_ERR_CANCELLED;
        }
        batch_queue_.push_back(job);
    }
    batch_cv_.notify_one();

    std::unique_lock<std::mutex> jlk(job->done_mu);
    job->done_cv.wait(jlk, [&]() { return job->completed; });
    return job->status;
}

void Drama3Runner::batch_worker_loop() noexcept {
    if (const orbiq_status_t cst = driver_.ensure_current(); cst != ORBIQ_OK) {
        const std::string err = "Drama3Runner batch worker: failed binding CUDA context: " + driver_.last_error();
        std::deque<std::shared_ptr<BatchJob>> leftovers;
        {
            std::lock_guard<std::mutex> lk(batch_mu_);
            batch_stop_.store(true, std::memory_order_release);
            leftovers.swap(batch_queue_);
        }
        for (auto& j : leftovers) {
            if (!j) continue;
            std::lock_guard<std::mutex> jlk(j->done_mu);
            j->status    = cst;
            j->error_msg = err;
            j->completed = true;
            j->done_cv.notify_all();
        }
        return;
    }

    struct ActiveBatchReq {
        std::shared_ptr<BatchJob>             job;
        uint64_t                              req_id                = 0ULL;
        uint32_t                              slot_idx              = 0u;
        bool                                  slot_initialized      = false;
        bool                                  cancelled             = false;
        orbiq_status_t                        error_st              = ORBIQ_OK;
        std::string                           error_msg;

        tokenizer::Drama3PromptMatrix         pm{};
        ResolvedRefContext                    ref_ctx{};
        bool                                  prompt_has_vq         = false;
        bool                                  prefix_cache_on       = false;
        bool                                  should_capture_prefix = false;
        uint32_t                              max_frames            = 512u;

        cuda::RasSampleParams                 sem_ras{};
        cuda::DeviceSampleParams              sem_dev_params{};
        cuda::DeviceSampleParams              mtp_dev_params{};

        std::vector<int64_t>                  prev_row;
        std::vector<int32_t>                  chunk_codes;
        orbiq_telemetry_t                     tel{};
        runtime::ExpertCacheStats             cache_before{};
        std::chrono::steady_clock::time_point t_start{};
        std::chrono::steady_clock::time_point t_pf0{};
        std::chrono::steady_clock::time_point t_dec0{};
        bool                                  prefill_started       = false;
        bool                                  decode_started        = false;
        bool                                  first_audio_sent      = false;
    };

    struct PendingDacJob {
        bool     active    = false;
        uint64_t req_id    = 0ULL;
        uint32_t slot_idx  = 0u;
        size_t   n_samples = 0u;
    };

    const cuda::StreamHandle st_c = compute_stream_.handle();
    const cuda::StreamHandle st_d = dac_stream_.handle();
    const uint32_t H          = cfg_.hidden_size;
    const uint32_t n_cb       = cfg_.mtp.num_codebooks;
    const uint32_t n_res      = cfg_.mtp.residual_layers;
    const uint32_t max_seq    = kv_pool_.config().max_seq_len;
    const uint32_t max_b      = std::max<uint32_t>(1u, kv_pool_.config().max_batch_size);
    const uint32_t ws_cap     = std::max<uint32_t>(ws_.max_batch, max_b);
    const size_t   step_topk_stride_i32 = static_cast<size_t>(cfg_.num_layers) * cfg_.top_k;

    const bool prof_env = (std::getenv("ORBIQ_PROFILE") != nullptr);
    const bool use_bb_graph = (!prof_env && plan_.enable_cuda_graph &&
                               (plan_.all_experts_resident || uva_zero_sync_mode_) &&
                               opts_.disable_cuda_graph == 0u && graph_cache_.is_initialized());
    runtime::CudaGraphCache* mtp_graph_ptr =
        (!prof_env && opts_.disable_cuda_graph == 0u && graph_cache_.is_initialized())
            ? &graph_cache_
            : nullptr;

    drama3::Drama3ExecContext ctx = make_exec_ctx();

    std::vector<ActiveBatchReq>            active_reqs;
    std::vector<std::shared_ptr<BatchJob>> deferred_evals;
    PendingDacJob                          pending_dac{};
    uint32_t                               pending_topk_lanes = 0u;
    bool                                   promo_in_flight    = false;
    bool                                   bb_h2d_pending     = false;
    uint64_t                               step_counter       = 0ULL;

    cuda::CudaEvent bb_h2d_ev;
    if (const orbiq_status_t ev_st = bb_h2d_ev.create(driver_, cuda::kCuEventDisableTiming); ev_st != ORBIQ_OK) {
        const std::string err = "Drama3Runner batch worker: failed creating bb_h2d_ev";
        std::deque<std::shared_ptr<BatchJob>> leftovers;
        {
            std::lock_guard<std::mutex> lk(batch_mu_);
            batch_stop_.store(true, std::memory_order_release);
            leftovers.swap(batch_queue_);
        }
        for (auto& j : leftovers) {
            if (!j) continue;
            std::lock_guard<std::mutex> jlk(j->done_mu);
            j->status    = ev_st;
            j->error_msg = err;
            j->completed = true;
            j->done_cv.notify_all();
        }
        return;
    }

    std::vector<float>                    batch_unseen_stage(static_cast<size_t>(ws_cap) * H, 0.0f);
    std::vector<int32_t>                  c_res_batched(static_cast<size_t>(ws_cap) * std::max<uint32_t>(n_res, 1u), 0);
    std::array<int32_t, 8>                mtp_slots{};
    std::array<uint32_t, 8>               mtp_pos_host{};
    std::array<int32_t, 8>                c0_host{};
    std::array<bool, 8>                   mtp_is_sem{};
    std::array<cuda::DeviceSampleParams, 8> mtp_params{};
    std::array<int32_t, 8>                bb_slots{};
    std::array<int32_t, 8>                bb_seq_lens{};

    auto find_active = [&](uint64_t req_id) noexcept -> ActiveBatchReq* {
        for (auto& r : active_reqs) {
            if (r.req_id == req_id) return &r;
        }
        return nullptr;
    };

    auto notify_job = [&](const std::shared_ptr<BatchJob>& job, orbiq_status_t st,
                          const std::string& err_msg, const orbiq_telemetry_t* tel_opt) {
        if (!job) return;
        if (tel_opt != nullptr) record_last_telemetry(*tel_opt);
        std::lock_guard<std::mutex> jlk(job->done_mu);
        if (!job->completed) {
            job->status    = st;
            job->error_msg = err_msg;
            if (tel_opt != nullptr) job->telemetry = *tel_opt;
            job->completed = true;
        }
        job->done_cv.notify_all();
    };

    auto finalize_req_entry = [&](ActiveBatchReq& r, orbiq_status_t st, const std::string& err_msg) {
        const auto t_now = std::chrono::steady_clock::now();
        if (r.decode_started) {
            r.tel.decode_ms   = std::chrono::duration<double, std::milli>(t_now - r.t_dec0).count();
            r.tel.tok_per_sec = (r.tel.decode_ms > 0.0)
                ? (static_cast<double>(r.tel.generated_tokens) * 1000.0 / r.tel.decode_ms)
                : 0.0;
            const double audio_ms = static_cast<double>(r.tel.audio_samples) * 1000.0 /
                                    static_cast<double>(audio::DacDecoder::kSampleRate);
            r.tel.audio_rtf = (r.tel.decode_ms > 0.0) ? (audio_ms / r.tel.decode_ms) : 0.0;
        }
        if (!r.first_audio_sent) {
            r.tel.ttfa_ms = std::chrono::duration<double, std::milli>(t_now - r.t_start).count();
        }
        track_vram_peak();
        const runtime::ExpertCacheStats cache_after = expert_cache_.stats();
        const cuda::GpuTelemetryInfo    gpu_telem   = driver_.query_telemetry();
        r.tel.peak_vram_bytes     = peak_vram_bytes();
        r.tel.peak_ram_bytes      = runtime::MemoryPlanner::query_process_ram_bytes();
        r.tel.expert_cache_hits   = cache_after.hits - r.cache_before.hits;
        r.tel.expert_cache_misses = cache_after.misses - r.cache_before.misses;
        r.tel.gpu_clock_mhz       = gpu_telem.sm_clock_mhz;
        r.tel.gpu_temp_c          = gpu_telem.temp_c;
        notify_job(r.job, st, err_msg, &r.tel);
    };

    auto erase_active_by_id = [&](uint64_t req_id) {
        active_reqs.erase(
            std::remove_if(active_reqs.begin(), active_reqs.end(),
                           [&](const ActiveBatchReq& r) { return r.req_id == req_id; }),
            active_reqs.end());
    };

    auto flush_pending_dac = [&](bool deliver) -> orbiq_status_t {
        if (!pending_dac.active) return ORBIQ_OK;
        const orbiq_status_t es = dac_done_ev_.synchronize();
        const uint64_t       rid = pending_dac.req_id;
        const size_t         ns  = pending_dac.n_samples;
        pending_dac.active       = false;
        pending_dac.n_samples    = 0u;
        ActiveBatchReq* r = find_active(rid);
        if (es != ORBIQ_OK) {
            if (r && r->error_st == ORBIQ_OK) {
                r->error_st  = es;
                r->error_msg = "Async DAC decode synchronization failed";
            }
            return es;
        }
        if (!deliver || ns == 0u || !r || r->cancelled || r->error_st != ORBIQ_OK) {
            return ORBIQ_OK;
        }
        const float* hpcm = static_cast<const float*>(h_dac_pcm_.host_ptr());
        const orbiq_status_t dst = deliver_dac_pcm_chunk(
            hpcm, ns, r->t_start, r->first_audio_sent, r->tel,
            r->job->guard_opt, r->job->out_pcm, r->job->pcm_cb, r->job->user_data, r->job->cancel_flag);
        if (dst == ORBIQ_ERR_CANCELLED) {
            r->cancelled = true;
        } else if (dst != ORBIQ_OK) {
            r->error_st  = dst;
            r->error_msg = "DAC PCM delivery failed";
        }
        return ORBIQ_OK;
    };

    auto enqueue_async_dac = [&](uint64_t req_id, uint32_t slot_idx,
                                 const std::vector<int32_t>& codes_src, uint32_t nf) -> orbiq_status_t {
        const orbiq_status_t fst = flush_pending_dac(/*deliver=*/true);
        if (fst != ORBIQ_OK) return fst;
        ActiveBatchReq* r = find_active(req_id);
        if (!r || r->cancelled || r->error_st != ORBIQ_OK) return ORBIQ_OK;
        audio::IAudioStreamState* ds = (slot_idx < dac_states_.size()) ? dac_states_[slot_idx].get() : nullptr;
        if (!ds) {
            r->error_st  = ORBIQ_ERR_INVALID_ARG;
            r->error_msg = "Missing DAC stream state for slot";
            return ORBIQ_OK;
        }
        const size_t code_bytes = static_cast<size_t>(nf) * n_cb * sizeof(int32_t);
        const size_t n_samp     = static_cast<size_t>(nf) * audio::DacDecoder::kHopLength;
        std::string derr;
        orbiq_status_t dst = driver_.memcpy_htod_async(d_dac_codes_.ptr(), codes_src.data(), code_bytes, st_d);
        if (dst == ORBIQ_OK) {
            dst = dac_codec_.decode_chunk_async(d_dac_codes_.ptr(), nf, ds, d_dac_pcm_.ptr(), st_d, &derr);
        }
        if (dst == ORBIQ_OK) {
            dst = driver_.memcpy_dtoh_async(h_dac_pcm_.host_ptr(), d_dac_pcm_.ptr(), n_samp * sizeof(float), st_d);
        }
        if (dst == ORBIQ_OK) {
            dst = dac_done_ev_.record(st_d);
        }
        if (dst != ORBIQ_OK) {
            r->error_st  = dst;
            r->error_msg = derr.empty() ? "DAC async launch failed" : derr;
            return ORBIQ_OK;
        }
        pending_dac.active    = true;
        pending_dac.req_id    = req_id;
        pending_dac.slot_idx  = slot_idx;
        pending_dac.n_samples = n_samp;
        return ORBIQ_OK;
    };

    auto sync_streams_for_transient_dac = [&]() {
        (void)flush_pending_dac(/*deliver=*/true);
        if (compute_stream_.valid()) (void)driver_.stream_synchronize(st_c);
        if (dac_stream_.valid())     (void)driver_.stream_synchronize(st_d);
        if (async_dma_.copy_stream()) (void)driver_.stream_synchronize(async_dma_.copy_stream());
        pending_topk_lanes = 0u;
        promo_in_flight    = false;
        bb_h2d_pending     = false;
    };

    auto admit_synth_job = [&](const std::shared_ptr<BatchJob>& job) {
        if (job->cancel_flag && job->cancel_flag->load(std::memory_order_acquire)) {
            notify_job(job, ORBIQ_ERR_CANCELLED, {}, nullptr);
            return;
        }
        if (job->out_codes_tx10) job->out_codes_tx10->clear();
        if (job->out_pcm) job->out_pcm->clear();

        std::string err;
        ActiveBatchReq req{};
        req.job     = job;
        req.t_start = std::chrono::steady_clock::now();
        req.ref_ctx = std::move(job->pre_resolved_ref_ctx);

        const std::span<const tokenizer::Drama3Reference> refs = job->has_pre_resolved_refs
            ? std::span<const tokenizer::Drama3Reference>(job->pre_resolved_refs)
            : std::span<const tokenizer::Drama3Reference>(req.ref_ctx.refs);

        orbiq_status_t st = tokenizer::Drama3PromptBuilder::build(
            tokenizer_, job->text_utf8, refs, req.pm,
            cfg_.semantic_start_id, cfg_.mtp.num_codebooks, max_seq, &err);
        if (st != ORBIQ_OK) {
            notify_job(job, st, err, nullptr);
            return;
        }

        const uint32_t max_frames  = (job->params.max_audio_frames > 0u) ? job->params.max_audio_frames : 512u;
        const uint32_t avail_dec   = (max_seq > req.pm.rows) ? (max_seq - req.pm.rows) : 0u;
        const uint32_t eff_max_new = std::min(max_frames, avail_dec);

        st = scheduler_.submit_request(req.pm.rows, eff_max_new, req.req_id, st_c, &err);
        if (st != ORBIQ_OK) {
            notify_job(job, st, err, nullptr);
            return;
        }

        req.max_frames      = eff_max_new;
        req.prefix_cache_on = (opts_.disable_prefix_cache == 0u) && (refs.size() <= 1u);
        for (uint8_t fl : req.pm.is_vq_row) {
            if (fl != 0u) { req.prompt_has_vq = true; break; }
        }
        req.should_capture_prefix =
            (req.prefix_cache_on && req.ref_ctx.has_any_ref && !req.ref_ctx.prefix_cache_hit &&
             refs.size() == 1u && req.prompt_has_vq &&
             req.pm.prefix_rows >= 2u && req.pm.prefix_rows < req.pm.rows);
        if (job->has_pre_resolved_refs && refs.size() == 1u && req.ref_ctx.refs.empty()) {
            req.ref_ctx.refs.push_back(refs[0]);
        }

        req.sem_ras        = make_sem_ras_params(job->params);
        req.sem_dev_params = cuda::DeviceSampleParams::from_ras_params(req.sem_ras);
        const cuda::RasSampleParams mtp_ras = make_mtp_ras_params(job->params);
        req.mtp_dev_params = cuda::DeviceSampleParams::from_ras_params(mtp_ras);

        req.tel.struct_size   = sizeof(orbiq_telemetry_t);
        req.tel.active_tier   = static_cast<uint32_t>(plan_.tier);
        req.tel.prompt_tokens = req.pm.rows;
        req.cache_before      = expert_cache_.stats();
        req.chunk_codes.reserve(static_cast<size_t>(dac_chunk_frames_) * n_cb);
        req.prev_row.assign(req.pm.cols, 0);
        if (req.pm.rows > 0u) {
            std::memcpy(req.prev_row.data(),
                        req.pm.data.data() + static_cast<size_t>(req.pm.rows - 1u) * req.pm.cols,
                        req.pm.cols * sizeof(int64_t));
        }

        active_reqs.push_back(std::move(req));
    };

    auto fail_all_active = [&](orbiq_status_t st, const std::string& err) {
        (void)flush_pending_dac(/*deliver=*/false);
        if (compute_stream_.valid()) (void)driver_.stream_synchronize(st_c);
        if (dac_stream_.valid())     (void)driver_.stream_synchronize(st_d);
        if (async_dma_.copy_stream()) (void)driver_.stream_synchronize(async_dma_.copy_stream());
        pending_topk_lanes = 0u;
        promo_in_flight    = false;
        bb_h2d_pending     = false;
        for (auto& r : active_reqs) {
            (void)scheduler_.cancel_request(r.req_id, st_c);
            finalize_req_entry(r, r.cancelled ? ORBIQ_ERR_CANCELLED : st,
                               r.error_msg.empty() ? err : r.error_msg);
        }
        (void)driver_.stream_synchronize(st_c);
        active_reqs.clear();
    };

    for (;;) {
        // 0. Prompt shutdown abort even while active slots are mid-decode.
        if (batch_stop_.load(std::memory_order_acquire)) {
            break;
        }

        // 1. Drain newly queued jobs non-blocking (wait only when completely idle).
        std::deque<std::shared_ptr<BatchJob>> incoming;
        bool should_exit = false;
        {
            std::unique_lock<std::mutex> lk(batch_mu_);
            if (batch_queue_.empty() && active_reqs.empty() && deferred_evals.empty() && !scheduler_.has_pending_work()) {
                batch_cv_.wait(lk, [&]() {
                    return batch_stop_.load(std::memory_order_acquire) || !batch_queue_.empty();
                });
            }
            if (batch_stop_.load(std::memory_order_acquire)) {
                should_exit = true;
            } else if (!batch_queue_.empty()) {
                incoming.swap(batch_queue_);
            }
        }
        if (should_exit) break;

        if (!incoming.empty()) {
            std::vector<std::shared_ptr<BatchJob>> encode_misses;
            std::vector<std::shared_ptr<BatchJob>> resolve_misses;
            std::vector<std::shared_ptr<BatchJob>> synth_misses;

            while (!incoming.empty()) {
                auto job = std::move(incoming.front());
                incoming.pop_front();
                if (!job) continue;

                if (job->kind == BatchJob::Kind::EvalLogits) {
                    deferred_evals.push_back(std::move(job));
                } else if (job->kind == BatchJob::Kind::EncodeRef) {
                    encode_misses.push_back(std::move(job));
                } else if (job->kind == BatchJob::Kind::ResolveRefOnly) {
                    if (job->cancel_flag && job->cancel_flag->load(std::memory_order_acquire)) {
                        notify_job(job, ORBIQ_ERR_CANCELLED, {}, nullptr);
                        continue;
                    }
                    std::string err;
                    ResolvedRefContext ctx_out{};
                    orbiq_status_t st = build_ref_cache_key(job->params, ctx_out, &err);
                    if (st != ORBIQ_OK || !ctx_out.has_any_ref) {
                        job->out_ref_ctx = std::move(ctx_out);
                        notify_job(job, st, err, nullptr);
                        continue;
                    }
                    if (opts_.disable_prefix_cache == 0u) {
                        runtime::RefPrefixCacheEntry entry{};
                        if (ref_prefix_cache_.lookup(ctx_out.cache_key, entry) &&
                            entry.encoded_ref.n_frames > 0u) {
                            ctx_out.refs.push_back(entry.encoded_ref);
                            ctx_out.cached_entry     = std::move(entry);
                            ctx_out.prefix_cache_hit = true;
                            job->out_ref_ctx = std::move(ctx_out);
                            notify_job(job, ORBIQ_OK, {}, nullptr);
                            continue;
                        }
                    }
                    resolve_misses.push_back(std::move(job));
                } else if (job->kind == BatchJob::Kind::SynthesizeSinglePass) {
                    if (job->cancel_flag && job->cancel_flag->load(std::memory_order_acquire)) {
                        notify_job(job, ORBIQ_ERR_CANCELLED, {}, nullptr);
                        continue;
                    }
                    if (!job->has_pre_resolved_refs) {
                        std::string err;
                        ResolvedRefContext ctx_out{};
                        const orbiq_status_t st = build_ref_cache_key(job->params, ctx_out, &err);
                        if (st != ORBIQ_OK) {
                            notify_job(job, st, err, nullptr);
                            continue;
                        }
                        if (ctx_out.has_any_ref) {
                            bool hit = false;
                            if (opts_.disable_prefix_cache == 0u) {
                                runtime::RefPrefixCacheEntry entry{};
                                if (ref_prefix_cache_.lookup(ctx_out.cache_key, entry) &&
                                    entry.encoded_ref.n_frames > 0u) {
                                    ctx_out.refs.push_back(entry.encoded_ref);
                                    ctx_out.cached_entry     = std::move(entry);
                                    ctx_out.prefix_cache_hit = true;
                                    hit = true;
                                }
                            }
                            if (!hit) {
                                synth_misses.push_back(std::move(job));
                                continue;
                            }
                        }
                        job->pre_resolved_ref_ctx = std::move(ctx_out);
                    }
                    admit_synth_job(job);
                }
            }

            if (!encode_misses.empty() || !resolve_misses.empty() || !synth_misses.empty()) {
                sync_streams_for_transient_dac();
                for (auto& job : encode_misses) {
                    std::string err;
                    uint32_t nf = 0u;
                    const orbiq_status_t st = (job->out_codes_tx10 != nullptr)
                        ? encode_reference_pcm_direct(job->in_pcm, *job->out_codes_tx10, nf, &err)
                        : ORBIQ_ERR_INVALID_ARG;
                    if (job->out_frames) *job->out_frames = nf;
                    notify_job(job, st, err, nullptr);
                }
                for (auto& job : resolve_misses) {
                    if (job->cancel_flag && job->cancel_flag->load(std::memory_order_acquire)) {
                        notify_job(job, ORBIQ_ERR_CANCELLED, {}, nullptr);
                        continue;
                    }
                    std::string err;
                    const orbiq_status_t st = resolve_tts_reference(job->params, job->out_ref_ctx, &err);
                    notify_job(job, st, err, nullptr);
                }
                for (auto& job : synth_misses) {
                    if (job->cancel_flag && job->cancel_flag->load(std::memory_order_acquire)) {
                        notify_job(job, ORBIQ_ERR_CANCELLED, {}, nullptr);
                        continue;
                    }
                    std::string err;
                    const orbiq_status_t st = resolve_tts_reference(job->params, job->pre_resolved_ref_ctx, &err);
                    if (st != ORBIQ_OK) {
                        notify_job(job, st, err, nullptr);
                        continue;
                    }
                    admit_synth_job(job);
                }
            }
        }

        // 2. Service EvalLogits safely once no requests occupy scheduler slots.
        if (!scheduler_.has_pending_work() && active_reqs.empty()) {
            (void)flush_pending_dac(/*deliver=*/true);
            if (!deferred_evals.empty()) {
                sync_streams_for_transient_dac();
                for (auto& job : deferred_evals) {
                    std::string err;
                    const orbiq_status_t st = (job->out_logits != nullptr)
                        ? eval_next_semantic_logits_direct(
                              job->in_token_ids, job->force_sequential, *job->out_logits, &err, job->max_layers)
                        : ORBIQ_ERR_INVALID_ARG;
                    notify_job(job, st, err, nullptr);
                }
                deferred_evals.clear();
            }
            if (batch_stop_.load(std::memory_order_acquire)) break;
            continue;
        }

        // 3. Pre-step cancellation check for all active/queued synthesis requests.
        std::vector<uint64_t> cancel_now_ids;
        for (const auto& r : active_reqs) {
            if (r.cancelled || (r.job->cancel_flag && r.job->cancel_flag->load(std::memory_order_acquire))) {
                cancel_now_ids.push_back(r.req_id);
            }
        }
        for (uint64_t cid : cancel_now_ids) {
            if (pending_dac.active && pending_dac.req_id == cid) {
                (void)flush_pending_dac(/*deliver=*/false);
            }
            (void)driver_.stream_synchronize(st_c);
            (void)scheduler_.cancel_request(cid, st_c);
            (void)driver_.stream_synchronize(st_c);
            if (ActiveBatchReq* r = find_active(cid)) {
                r->cancelled = true;
                finalize_req_entry(*r, ORBIQ_ERR_CANCELLED, {});
            }
            erase_active_by_id(cid);
        }

        if (!scheduler_.has_pending_work()) {
            continue;
        }

        // 4. Ask ContinuousBatchScheduler for the next GPU step (`ChunkedPrefill` or `BatchedDecode`).
        runtime::ScheduledStep step{};
        std::string step_err;
        orbiq_status_t st = scheduler_.next_step(step, st_c, &step_err);
        if (st != ORBIQ_OK) {
            fail_all_active(st, step_err);
            continue;
        }

        if (step.kind == runtime::ScheduledStepKind::Idle) {
            continue;
        }

        if (step.kind == runtime::ScheduledStepKind::ChunkedPrefill) {
            // `ChunkedPrefill` may execute `B == 1` tails overwriting `ws_.d_step_topk_log` / `h_step_topk_pinned`.
            pending_topk_lanes = 0u;
            ActiveBatchReq* r = find_active(step.prefill_req_id);
            if (!r) {
                (void)scheduler_.cancel_request(step.prefill_req_id, st_c);
                continue;
            }
            const uint32_t slot = step.prefill_slot_idx;

            if (!r->slot_initialized) {
                r->slot_idx = slot;
                if (has_dac_ && slot < dac_states_.size() && dac_states_[slot]) {
                    st = dac_states_[slot]->reset(st_d);
                    if (st != ORBIQ_OK) {
                        r->error_st  = st;
                        r->error_msg = "Failed resetting slot DAC stream state";
                    }
                }
                const uint64_t seed_base = (r->job->params.seed != 0ULL) ? r->job->params.seed : 42ULL;
                const uint64_t sem_rng   = seed_base;
                const uint64_t mtp_rng   = seed_base ^ 0xA5A5A5A55A5A5A5AULL;
                const int32_t  zero_i32  = 0;
                if (st == ORBIQ_OK) {
                    st = driver_.memcpy_htod_async(
                        ws_.d_sem_rng + static_cast<size_t>(slot) * sizeof(uint64_t),
                        &sem_rng, sizeof(sem_rng), st_c);
                }
                if (st == ORBIQ_OK) {
                    st = driver_.memcpy_htod_async(
                        ws_.d_mtp_rng + static_cast<size_t>(slot) * sizeof(uint64_t),
                        &mtp_rng, sizeof(mtp_rng), st_c);
                }
                if (st == ORBIQ_OK) {
                    st = driver_.memcpy_htod_async(
                        ws_.d_ras_hist_len + static_cast<size_t>(slot) * sizeof(int32_t),
                        &zero_i32, sizeof(zero_i32), st_c);
                }
                if (st == ORBIQ_OK) {
                    st = driver_.memset_d8_async(
                        ws_.d_ras_ring + static_cast<size_t>(slot) * 64u * sizeof(int32_t),
                        0u, 64u * sizeof(int32_t), st_c);
                }
                if (st != ORBIQ_OK) {
                    fail_all_active(st, "Failed initializing slot device RNG/RAS state");
                    continue;
                }
                r->slot_initialized = true;
                r->prefill_started  = true;
                r->t_pf0            = std::chrono::steady_clock::now();
            }

            if (step.prefill_start == 0u && r->prefix_cache_on && !r->ref_ctx.prefix_cache_hit &&
                !r->job->has_pre_resolved_refs && r->ref_ctx.has_any_ref && r->ref_ctx.refs.size() == 1u) {
                runtime::RefPrefixCacheEntry live_entry{};
                if (ref_prefix_cache_.lookup(r->ref_ctx.cache_key, live_entry) &&
                    live_entry.encoded_ref.n_frames > 0u) {
                    r->ref_ctx.cached_entry     = std::move(live_entry);
                    r->ref_ctx.prefix_cache_hit = true;
                    r->should_capture_prefix    = false;
                }
            }

            runtime::ScheduledStep commit_step = step;
            const uint32_t prefix_rows = r->pm.prefix_rows;
            bool used_prefix_restore = false;

            if (step.prefill_start == 0u && r->prefix_cache_on && r->ref_ctx.prefix_cache_hit &&
                r->prompt_has_vq && prefix_rows >= 2u && prefix_rows < r->pm.rows &&
                r->ref_ctx.cached_entry.prefix_rows == prefix_rows &&
                r->ref_ctx.cached_entry.last_prefix_h_final.size() == H &&
                kv_pool_.restore_slot_snapshot(slot, r->ref_ctx.cached_entry.snapshot, st_c) == ORBIQ_OK) {
                st = driver_.memcpy_htod_async(
                    ws_.d_last_h_final, r->ref_ctx.cached_entry.last_prefix_h_final.data(),
                    static_cast<size_t>(H) * sizeof(float), st_c);
                if (st == ORBIQ_OK) {
                    st = bridge_mtp_after_prefix(ctx, slot, r->pm, st_c, &step_err);
                }
                if (st != ORBIQ_OK) {
                    fail_all_active(st, step_err);
                    continue;
                }
                commit_step.prefill_len = prefix_rows;
                used_prefix_restore     = true;
            }

            if (!used_prefix_restore) {
                const uint32_t start_r = step.prefill_start;
                uint32_t       end_r   = std::min<uint32_t>(r->pm.rows, start_r + step.prefill_len);
                const bool capture_now =
                    (r->should_capture_prefix && start_r < prefix_rows && end_r >= prefix_rows);
                if (capture_now) {
                    end_r = prefix_rows;
                    commit_step.prefill_len = end_r - start_r;
                }
                const bool run_mtp_end = capture_now ? false : (end_r < r->pm.rows);
                st = drama3::run_backbone_prefill_range(
                    ctx, slot, start_r, end_r, r->pm.data.data(), r->pm.rows, r->pm.cols,
                    /*run_mtp_teacher_forcing=*/true, run_mtp_end,
                    /*force_token_by_token=*/false, st_c, &step_err);
                if (st != ORBIQ_OK) {
                    fail_all_active(st, step_err);
                    continue;
                }
                if (capture_now && !r->ref_ctx.refs.empty()) {
                    capture_ref_prefix_snapshot(slot, prefix_rows, r->ref_ctx, r->ref_ctx.refs[0], st_c);
                    st = bridge_mtp_after_prefix(ctx, slot, r->pm, st_c, &step_err);
                    if (st != ORBIQ_OK) {
                        fail_all_active(st, step_err);
                        continue;
                    }
                    r->should_capture_prefix = false;
                }
            }

            // Preserve per-slot `d_last_h_final` in `d_slot_last_h_final_[slot]` across interleaved steps.
            st = driver_.memcpy_dtod_async(
                d_slot_last_h_final_.ptr() + static_cast<size_t>(slot) * H * sizeof(float),
                ws_.d_last_h_final, static_cast<size_t>(H) * sizeof(float), st_c);
            if (st != ORBIQ_OK) {
                fail_all_active(st, "Failed saving slot d_last_h_final");
                continue;
            }

            const uint32_t prefilled_after = commit_step.prefill_start + commit_step.prefill_len;
            if (uva_zero_sync_mode_ && !plan_.all_experts_resident) {
                if (prefilled_after >= r->pm.rows) {
                    st = bulk_promote_hot_experts(st_c, 256u, &step_err);
                } else if (commit_step.prefill_start == 0u && expert_cache_.free_slot_count() > 256u) {
                    st = bulk_promote_hot_experts(st_c, 0u, &step_err);
                }
                if (st != ORBIQ_OK) {
                    fail_all_active(st, step_err);
                    continue;
                }
            }

            const bool prompt_done  = (prefilled_after >= r->pm.rows);
            const bool finish_at_pf = prompt_done && (r->max_frames == 0u || r->pm.rows >= max_seq);
            if (prompt_done) {
                st = driver_.stream_synchronize(st_c);
                if (st != ORBIQ_OK) {
                    fail_all_active(st, "Prefill stream synchronization failed");
                    continue;
                }
                const auto t_pf1 = std::chrono::steady_clock::now();
                r->tel.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - r->t_pf0).count();
                if (!finish_at_pf) {
                    r->t_dec0         = t_pf1;
                    r->decode_started = true;
                }
            }

            const uint64_t finished_rid = r->req_id;
            st = scheduler_.commit_step(commit_step, {}, st_c, &step_err);
            if (st != ORBIQ_OK) {
                fail_all_active(st, step_err);
                continue;
            }
            if (finish_at_pf) {
                (void)driver_.stream_synchronize(st_c);
                if (ActiveBatchReq* fr = find_active(finished_rid)) {
                    finalize_req_entry(*fr, fr->cancelled ? ORBIQ_ERR_CANCELLED : fr->error_st, fr->error_msg);
                }
                erase_active_by_id(finished_rid);
            }
            ++step_counter;
            continue;
        }

        // 5. `BatchedDecode` across `step.decode_items` packed into `graph_bucket` ({1, 2, 4, 8}).
        const uint32_t active_n = static_cast<uint32_t>(step.decode_items.size());
        const uint32_t bucket   = std::max<uint32_t>(
            1u, std::min<uint32_t>(ws_cap, runtime::CudaGraphCache::bucket_for_batch(active_n)));
        if (active_n > 0u) {
            uint32_t prev_obs = max_observed_batch_size_.load(std::memory_order_relaxed);
            while (prev_obs < active_n &&
                   !max_observed_batch_size_.compare_exchange_weak(prev_obs, active_n,
                                                                   std::memory_order_acq_rel,
                                                                   std::memory_order_relaxed)) {
            }
            if (active_n >= 2u) {
                batched_decode_steps_.fetch_add(1ULL, std::memory_order_relaxed);
            }
        }

        // Ensure prior non-graph pinned H2D (`ws_.h_slot_ids_pinned` / `ws_.h_decode_seq_lens_pinned`)
        // has been consumed by GPU before overwriting pinned staging for Stage 5A.
        if (bb_h2d_pending) {
            st = bb_h2d_ev.synchronize();
            bb_h2d_pending = false;
            if (st != ORBIQ_OK) {
                fail_all_active(st, "Pinned backbone step scalar H2D sync failed");
                continue;
            }
        }

        // Gather each active slot's saved `d_last_h_final` into contiguous batch lanes `ws_.d_last_h_final[0..bucket)`.
        int32_t* h_sem_slots = static_cast<int32_t*>(ws_.h_slot_ids_pinned.host_ptr());
        auto*    h_sem_pars  = static_cast<cuda::DeviceSampleParams*>(ws_.h_sem_params_pinned.host_ptr());
        int32_t* h_sem_tok   = static_cast<int32_t*>(ws_.h_sem_token_pinned.host_ptr());

        st = ORBIQ_OK;
        for (uint32_t b = 0u; b < bucket; ++b) {
            if (b < active_n) {
                const auto& item = step.decode_items[b];
                const ActiveBatchReq* r = find_active(item.req_id);
                const bool valid_lane = (r != nullptr && !r->cancelled && r->error_st == ORBIQ_OK);
                h_sem_slots[b] = valid_lane ? static_cast<int32_t>(item.slot_idx) : -1;
                h_sem_pars[b]  = valid_lane ? r->sem_dev_params : cuda::DeviceSampleParams{};
                if (valid_lane) {
                    st = driver_.memcpy_dtod_async(
                        ws_.d_last_h_final + static_cast<size_t>(b) * H * sizeof(float),
                        d_slot_last_h_final_.ptr() + static_cast<size_t>(item.slot_idx) * H * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), st_c);
                } else {
                    st = driver_.memset_d8_async(
                        ws_.d_last_h_final + static_cast<size_t>(b) * H * sizeof(float),
                        0u, static_cast<size_t>(H) * sizeof(float), st_c);
                }
            } else {
                h_sem_slots[b] = -1;
                h_sem_pars[b]  = cuda::DeviceSampleParams{};
                st = driver_.memset_d8_async(
                    ws_.d_last_h_final + static_cast<size_t>(b) * H * sizeof(float),
                    0u, static_cast<size_t>(H) * sizeof(float), st_c);
            }
            if (st != ORBIQ_OK) break;
        }
        if (st != ORBIQ_OK) {
            fail_all_active(st, "Failed preparing batched semantic inputs");
            continue;
        }

        // 5A. Batched Semantic Head GEMV/GEMM + Per-Slot GPU RAS Sampler (+ TopK harvest from previous decode step).
        const cuda::RasSampleParams sem_placeholder{};
        if ((st = driver_.memcpy_htod_async(ws_.d_slot_ids, h_sem_slots, bucket * sizeof(int32_t), st_c)) != ORBIQ_OK ||
            (st = driver_.memcpy_htod_async(ws_.d_sem_params, h_sem_pars,
                                            bucket * sizeof(cuda::DeviceSampleParams), st_c)) != ORBIQ_OK ||
            (st = drama3::dispatch_linear(
                *codec_backend_, weights_.semantic_head(), ws_.d_last_h_final, ws_.d_sem_logits,
                bucket, st_c, &step_err)) != ORBIQ_OK ||
            (st = ops_.sample_semantic_ras_gpu(
                ws_.d_sem_logits, ws_.d_ras_ring, ws_.d_ras_hist_len, 0, 64u,
                sem_placeholder, ws_.d_sem_rng, ws_.d_sem_token, bucket,
                weights_.semantic_head().M, st_c, ws_.d_sem_params, true, ws_.d_slot_ids)) != ORBIQ_OK ||
            (st = driver_.memcpy_dtoh_async(h_sem_tok, ws_.d_sem_token, bucket * sizeof(int32_t), st_c)) != ORBIQ_OK) {
            fail_all_active(st, step_err.empty() ? "Batched Stage 5A semantic step failed" : step_err);
            continue;
        }
        if (pending_topk_lanes > 0u && uva_zero_sync_mode_ && !plan_.all_experts_resident) {
            const size_t read_bytes = step_topk_stride_i32 * pending_topk_lanes * sizeof(int32_t);
            st = driver_.memcpy_dtoh_async(ws_.h_step_topk_pinned.host_ptr(), ws_.d_step_topk_log, read_bytes, st_c);
            if (st != ORBIQ_OK) {
                fail_all_active(st, "Failed harvesting batched step topk log");
                continue;
            }
        }
        if ((st = driver_.stream_synchronize(st_c)) != ORBIQ_OK) {
            fail_all_active(st, "Batched Stage 5A stream sync failed");
            continue;
        }

        // Launch hot-expert promotions on `copy_stream` overlapped behind Stage 5B Codebook-MTP.
        promo_in_flight = false;
        if (pending_topk_lanes > 0u && uva_zero_sync_mode_ && !plan_.all_experts_resident) {
            cuda::StreamHandle cp_st = async_dma_.copy_stream();
            uint32_t promoted_now = 0u;
            st = process_step_topk_and_promote(cp_st, pending_topk_lanes, nullptr, &promoted_now, &step_err);
            pending_topk_lanes = 0u;
            if (st != ORBIQ_OK) {
                fail_all_active(st, step_err);
                continue;
            }
            if (promoted_now > 0u) {
                st = driver_.event_record(async_dma_.copy_done_event(), cp_st);
                if (st != ORBIQ_OK) {
                    fail_all_active(st, "Failed recording DMA copy_done_event");
                    continue;
                }
                promo_in_flight = true;
            }
        } else {
            pending_topk_lanes = 0u;
        }

        // Deliver any previously overlapped async DAC chunk right now (`0 ms` stall behind prev backbone step).
        st = flush_pending_dac(/*deliver=*/true);
        if (st != ORBIQ_OK) {
            fail_all_active(st, "Async DAC drain failed");
            continue;
        }

        // Check cancellation & sampled `c0` per lane, prepare Stage 5B (Codebook-MTP).
        std::vector<bool> eos_flags(active_n, false);
        mtp_slots.fill(-1);
        mtp_pos_host.fill(0u);
        c0_host.fill(0);
        mtp_is_sem.fill(false);
        mtp_params.fill(cuda::DeviceSampleParams{});
        bool any_mtp_active = false;

        for (uint32_t b = 0u; b < active_n; ++b) {
            const auto& item = step.decode_items[b];
            ActiveBatchReq* r = find_active(item.req_id);
            if (!r) {
                eos_flags[b] = true;
                continue;
            }
            if (r->job->cancel_flag && r->job->cancel_flag->load(std::memory_order_acquire)) {
                r->cancelled = true;
            }
            const bool guard_aborted_now =
                (r->job->guard_opt != nullptr &&
                 r->job->guard_opt->abort_reason() != drama3::GuardAbortReason::None);
            if (r->cancelled || r->error_st != ORBIQ_OK || guard_aborted_now) {
                eos_flags[b] = true;
                continue;
            }
            const int32_t sem_idx = h_sem_tok[b];
            if (sem_idx <= 0) {
                eos_flags[b] = true;
                continue;
            }
            const int32_t c0 = std::clamp<int32_t>(
                sem_idx - 1, 0, static_cast<int32_t>(cfg_.mtp.codebook_size) - 1);
            c0_host[b]      = c0;
            mtp_slots[b]    = static_cast<int32_t>(item.slot_idx);
            mtp_pos_host[b] = (item.pos > 0u) ? (item.pos - 1u) : 0u;
            mtp_is_sem[b]   = true;
            mtp_params[b]   = r->mtp_dev_params;
            weights_.compute_mtp_unseen_row(
                r->prev_row.data(), r->pm.cols, cfg_, batch_unseen_stage.data() + static_cast<size_t>(b) * H);
            any_mtp_active = true;
        }

        // 5B. Batched 13-layer Codebook-MTP (`B = bucket`, dummy lanes masked by `mtp_slots[b] = -1`).
        if (any_mtp_active) {
            st = drama3::run_mtp_decode_step_batched(
                ctx, bucket, mtp_slots.data(), mtp_pos_host.data(), ws_.d_last_h_final,
                c0_host.data(), mtp_is_sem.data(), batch_unseen_stage.data(),
                mtp_params.data(), c_res_batched.data(), st_c, &step_err, mtp_graph_ptr);
            if (st != ORBIQ_OK) {
                if (promo_in_flight) (void)driver_.stream_synchronize(async_dma_.copy_stream());
                fail_all_active(st, step_err);
                continue;
            }
        }

        // 5C. Emit codes, update DecodeGuard, launch chunk DAC decode, & build Stage 5D backbone inputs.
        bb_slots.fill(-1);
        bb_seq_lens.fill(0);
        std::fill(ws_.h_in_rows.begin(), ws_.h_in_rows.begin() + static_cast<size_t>(bucket) * H, 0.0f);
        bool any_bb_active = false;

        for (uint32_t b = 0u; b < active_n; ++b) {
            if (mtp_slots[b] < 0) continue;
            const auto& item = step.decode_items[b];
            ActiveBatchReq* r = find_active(item.req_id);
            if (!r || r->cancelled || r->error_st != ORBIQ_OK) continue;

            const int32_t  c0       = c0_host[b];
            const int32_t* c_res_b  = c_res_batched.data() + static_cast<size_t>(b) * n_res;
            const int32_t  main_tok = cfg_.semantic_start_id + c0;

            r->chunk_codes.push_back(c0);
            for (uint32_t k = 0u; k < n_res; ++k) r->chunk_codes.push_back(c_res_b[k]);
            if (r->job->out_codes_tx10 != nullptr) {
                r->job->out_codes_tx10->push_back(c0);
                for (uint32_t k = 0u; k < n_res; ++k) r->job->out_codes_tx10->push_back(c_res_b[k]);
            }
            ++r->tel.generated_tokens;

            bool guard_aborted = false;
            if (r->job->guard_opt != nullptr &&
                r->job->guard_opt->on_frame(c0) != drama3::GuardAbortReason::None) {
                guard_aborted = true;
                eos_flags[b]  = true;
            }

            if (has_dac_ && !guard_aborted && (r->chunk_codes.size() / n_cb) >= dac_chunk_frames_) {
                const uint32_t nf = static_cast<uint32_t>(r->chunk_codes.size() / n_cb);
                st = enqueue_async_dac(r->req_id, r->slot_idx, r->chunk_codes, nf);
                r->chunk_codes.clear();
                if (st != ORBIQ_OK) {
                    if (promo_in_flight) (void)driver_.stream_synchronize(async_dma_.copy_stream());
                    fail_all_active(st, "Async DAC chunk enqueue failed");
                    break;
                }
                if (r->job->guard_opt != nullptr &&
                    r->job->guard_opt->abort_reason() != drama3::GuardAbortReason::None) {
                    guard_aborted = true;
                    eos_flags[b]  = true;
                }
            }

            const uint32_t gen_after = (item.pos >= r->pm.rows) ? (item.pos - r->pm.rows + 1u) : 1u;
            const bool is_last_frame = eos_flags[b] || guard_aborted || r->cancelled ||
                                       (r->error_st != ORBIQ_OK) ||
                                       (gen_after >= r->max_frames) ||
                                       (item.pos + 1u >= max_seq);
            if (!is_last_frame) {
                r->prev_row[0] = main_tok;
                r->prev_row[1] = c0;
                for (uint32_t k = 0u; k < n_res; ++k) r->prev_row[2u + k] = c_res_b[k];

                if (!weights_.build_backbone_input_row(
                        r->prev_row.data(), r->pm.cols, cfg_,
                        ws_.h_in_rows.data() + static_cast<size_t>(b) * H)) {
                    r->error_st  = ORBIQ_ERR_INTERNAL;
                    r->error_msg = "Drama3Runner: failed building batched decode input row";
                    eos_flags[b] = true;
                    continue;
                }
                bb_slots[b]    = static_cast<int32_t>(item.slot_idx);
                bb_seq_lens[b] = static_cast<int32_t>(item.pos + 1u);
                any_bb_active  = true;
            }
        }
        if (st != ORBIQ_OK) {
            continue;
        }

        // Check if `enqueue_async_dac` discovered any cancelled/errored/guard-aborted sibling from a flushed DAC chunk.
        for (uint32_t b = 0u; b < active_n; ++b) {
            if (bb_slots[b] < 0) continue;
            const ActiveBatchReq* r = find_active(step.decode_items[b].req_id);
            const bool guard_aborted_now =
                (r != nullptr && r->job->guard_opt != nullptr &&
                 r->job->guard_opt->abort_reason() != drama3::GuardAbortReason::None);
            if (!r || r->cancelled || r->error_st != ORBIQ_OK || guard_aborted_now) {
                bb_slots[b]    = -1;
                bb_seq_lens[b] = 0;
                std::memset(ws_.h_in_rows.data() + static_cast<size_t>(b) * H, 0,
                            static_cast<size_t>(H) * sizeof(float));
                eos_flags[b] = true;
            }
        }
        any_bb_active = false;
        for (uint32_t b = 0u; b < bucket; ++b) {
            if (bb_slots[b] >= 0) { any_bb_active = true; break; }
        }

        // 5D. Batched 40-layer Backbone Decode Step (`B = bucket`, overlapped behind `dac_stream`!).
        if (any_bb_active) {
            st = driver_.memcpy_htod_async(
                ws_.d_h, ws_.h_in_rows.data(), static_cast<size_t>(bucket) * H * sizeof(float), st_c);
            if (st == ORBIQ_OK && promo_in_flight) {
                st = async_dma_.wait_misses_on_compute_stream(st_c);
                promo_in_flight = false;
            }
            if (st == ORBIQ_OK) {
                if (use_bb_graph) {
                    runtime::GraphStepScalars bb_sc{};
                    bb_sc.active_batch = bucket;
                    for (uint32_t b = 0u; b < bucket; ++b) {
                        bb_sc.slot_ids[b]  = bb_slots[b];
                        bb_sc.seq_lens[b]  = bb_seq_lens[b];
                        bb_sc.positions[b] = (bb_slots[b] >= 0 && bb_seq_lens[b] > 0) ? (bb_seq_lens[b] - 1) : 0;
                    }
                    st = graph_cache_.update_step_scalars_async(bb_sc, st_c);
                    if (st == ORBIQ_OK) {
                        const cuda::DevicePtr d_bb_slots = graph_cache_.device_slot_ids();
                        const cuda::DevicePtr d_bb_sl    = graph_cache_.device_seq_lens();
                        st = graph_cache_.capture_or_replay(
                            runtime::GraphCacheKey{bucket, 3u}, st_c,
                            [&](cuda::StreamHandle cap_st) -> orbiq_status_t {
                                return drama3::run_backbone_decode_step_batched(
                                    ctx, bucket, d_bb_slots, d_bb_sl, cap_st, &step_err);
                            },
                            nullptr, &step_err);
                    }
                } else {
                    int32_t* h_bb_slots = static_cast<int32_t*>(ws_.h_slot_ids_pinned.host_ptr());
                    int32_t* h_bb_sl    = static_cast<int32_t*>(ws_.h_decode_seq_lens_pinned.host_ptr());
                    std::memcpy(h_bb_slots, bb_slots.data(), bucket * sizeof(int32_t));
                    std::memcpy(h_bb_sl, bb_seq_lens.data(), bucket * sizeof(int32_t));
                    if ((st = driver_.memcpy_htod_async(ws_.d_slot_ids, h_bb_slots,
                                                        bucket * sizeof(int32_t), st_c)) == ORBIQ_OK &&
                        (st = driver_.memcpy_htod_async(ws_.d_decode_seq_lens, h_bb_sl,
                                                        bucket * sizeof(int32_t), st_c)) == ORBIQ_OK &&
                        (st = bb_h2d_ev.record(st_c)) == ORBIQ_OK) {
                        bb_h2d_pending = true;
                        st = drama3::run_backbone_decode_step_batched(
                            ctx, bucket, ws_.d_slot_ids, ws_.d_decode_seq_lens, st_c, &step_err);
                    }
                }
            }
            if (st == ORBIQ_OK) {
                for (uint32_t b = 0u; b < active_n; ++b) {
                    if (bb_slots[b] < 0) continue;
                    st = driver_.memcpy_dtod_async(
                        d_slot_last_h_final_.ptr() + static_cast<size_t>(bb_slots[b]) * H * sizeof(float),
                        ws_.d_last_h_final + static_cast<size_t>(b) * H * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), st_c);
                    if (st != ORBIQ_OK) break;
                }
            }
            if (st != ORBIQ_OK) {
                fail_all_active(st, step_err.empty() ? "Batched Stage 5D backbone step failed" : step_err);
                continue;
            }
            pending_topk_lanes = bucket;
        } else if (promo_in_flight) {
            (void)driver_.stream_synchronize(async_dma_.copy_stream());
            promo_in_flight = false;
        }

        // 5E. Finalize any cancelled or completed requests before `scheduler_.commit_step` frees their slots.
        std::vector<uint64_t> cancel_post_ids;
        std::vector<uint64_t> finish_post_ids;
        for (uint32_t b = 0u; b < active_n; ++b) {
            const auto& item = step.decode_items[b];
            ActiveBatchReq* r = find_active(item.req_id);
            if (!r) continue;
            const uint32_t gen_after = (item.pos >= r->pm.rows) ? (item.pos - r->pm.rows + 1u) : 1u;
            const bool finishes = eos_flags[b] || (r->error_st != ORBIQ_OK) ||
                                  (gen_after >= r->max_frames) || (item.pos + 1u >= max_seq);
            if (r->cancelled) {
                cancel_post_ids.push_back(r->req_id);
            } else if (finishes) {
                finish_post_ids.push_back(r->req_id);
            }
        }

        if (!finish_post_ids.empty() && has_dac_) {
            st = flush_pending_dac(/*deliver=*/true);
            if (st != ORBIQ_OK) {
                fail_all_active(st, "Final DAC flush failed");
                continue;
            }
            // Flushing may have flipped another active slot to `cancelled`.
            for (const auto& r : active_reqs) {
                if (r.cancelled &&
                    std::find(cancel_post_ids.begin(), cancel_post_ids.end(), r.req_id) == cancel_post_ids.end()) {
                    cancel_post_ids.push_back(r.req_id);
                }
            }
            for (uint64_t fid : finish_post_ids) {
                ActiveBatchReq* r = find_active(fid);
                if (!r || r->cancelled || r->error_st != ORBIQ_OK || r->chunk_codes.empty()) continue;
                uint32_t nf = static_cast<uint32_t>(r->chunk_codes.size() / n_cb);
                if (r->job->guard_opt != nullptr &&
                    r->job->guard_opt->abort_reason() != drama3::GuardAbortReason::None) {
                    const uint64_t delivered_frames = r->tel.audio_samples / audio::DacDecoder::kHopLength;
                    const uint64_t trim_to = r->job->guard_opt->trim_to_frame();
                    nf = (delivered_frames < trim_to)
                        ? static_cast<uint32_t>(std::min<uint64_t>(nf, trim_to - delivered_frames))
                        : 0u;
                }
                if (nf > 0u) {
                    orbiq_status_t ts = enqueue_async_dac(r->req_id, r->slot_idx, r->chunk_codes, nf);
                    r->chunk_codes.clear();
                    if (ts == ORBIQ_OK) ts = flush_pending_dac(/*deliver=*/true);
                    if (ts != ORBIQ_OK && r->error_st == ORBIQ_OK) {
                        r->error_st  = ts;
                        r->error_msg = "Tail DAC decode failed";
                    }
                    if (r->cancelled) cancel_post_ids.push_back(r->req_id);
                }
            }
        }

        if (!cancel_post_ids.empty() || !finish_post_ids.empty()) {
            (void)driver_.stream_synchronize(st_c);
            if (dac_stream_.valid()) (void)driver_.stream_synchronize(st_d);
            bb_h2d_pending = false;
        }

        for (uint64_t cid : cancel_post_ids) {
            if (pending_dac.active && pending_dac.req_id == cid) {
                (void)flush_pending_dac(/*deliver=*/false);
            }
            (void)scheduler_.cancel_request(cid, st_c);
        }

        st = scheduler_.commit_step(step, eos_flags, st_c, &step_err);
        if (st != ORBIQ_OK) {
            for (uint64_t cid : cancel_post_ids) {
                if (ActiveBatchReq* r = find_active(cid)) {
                    finalize_req_entry(*r, ORBIQ_ERR_CANCELLED, {});
                }
                erase_active_by_id(cid);
            }
            fail_all_active(st, step_err);
            continue;
        }
        if (!cancel_post_ids.empty() || !finish_post_ids.empty()) {
            (void)driver_.stream_synchronize(st_c);
        }

        // Notify waiting callers ONLY AFTER `cancel_request`/`commit_step` + stream sync have freed KV pages!
        for (uint64_t cid : cancel_post_ids) {
            if (ActiveBatchReq* r = find_active(cid)) {
                finalize_req_entry(*r, ORBIQ_ERR_CANCELLED, {});
            }
            erase_active_by_id(cid);
        }

        for (uint64_t fid : finish_post_ids) {
            ActiveBatchReq* r = find_active(fid);
            if (!r) continue;
            if (r->error_st == ORBIQ_OK) {
                apply_guard_trim(r->job->guard_opt, n_cb, r->job->out_codes_tx10, r->job->out_pcm, r->tel);
            }
            finalize_req_entry(*r, r->error_st, r->error_msg);
            erase_active_by_id(fid);
        }

        ++step_counter;
        if ((step_counter & 15ULL) == 15ULL) track_vram_peak();
    }

    fail_all_active(ORBIQ_ERR_CANCELLED, "Drama3Runner batch worker stopped");
    for (auto& job : deferred_evals) {
        notify_job(job, ORBIQ_ERR_CANCELLED, "Drama3Runner batch worker stopped", nullptr);
    }
    deferred_evals.clear();
}

orbiq_status_t Drama3Runner::generate_text(
    const TextGenRequest&,
    orbiq_token_callback_t,
    void*,
    orbiq_telemetry_t*,
    std::string* err_out
) {
    if (!loaded_.load(std::memory_order_acquire)) {
        set_err(err_out, "Drama3Runner::generate_text: model not loaded");
        return ORBIQ_ERR_INVALID_ARG;
    }
    set_err(err_out, "Drama3Runner: Fish Drama-3 is a speech-synthesis (TTS) model; text generation is unsupported");
    return ORBIQ_ERR_UNSUPPORTED;
}

} // namespace orbiq::models
