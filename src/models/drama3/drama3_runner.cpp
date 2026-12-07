#include "models/drama3/drama3_runner.h"

#include "core/sha256.h"
#include "core/wav_io.h"
#include "models/drama3/drama3_decode_guard.h"
#include "models/drama3/drama3_longform.h"
#include "models/drama3/drama3_mtp.h"
#include "tokenizer/text_chunker.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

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

} // namespace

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
    if (uva_zero_sync_mode_ && !expert_freq_.empty()) {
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
        const bool has_free = (expert_cache_.free_slot_count() > 0u);
        if (!has_free && swaps_done >= max_swaps) break;
        const auto* desc = expert_store_.find(c.L, c.E);
        if (!desc || desc->is_empty_expert()) continue;
        bool promoted = false;
        const orbiq_status_t st = async_dma_.promote_expert_lfu_async(
            *desc, expert_cache_, c.freq, stream, &promoted, err_out);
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
    drama3::Drama3ProfileStats* prof,
    uint32_t*                   out_promoted,
    std::string*                err_out
) {
    if (out_promoted) *out_promoted = 0u;
    if (!uva_zero_sync_mode_ || plan_.all_experts_resident) return ORBIQ_OK;

    const int32_t* ids = static_cast<const int32_t*>(ws_.h_step_topk_pinned.host_ptr());
    const uint32_t num_L = cfg_.num_layers;
    const uint32_t num_E = cfg_.num_experts;
    const uint32_t K     = cfg_.top_k;

    expert_cache_.begin_layer_epoch();

    scratch_misses_.clear();
    const size_t cap = static_cast<size_t>(num_L) * K;
    if (scratch_misses_.capacity() < cap) scratch_misses_.reserve(cap);

    for (uint32_t L = 0u; L < num_L; ++L) {
        if (!weights_.layers()[L].has_routed_moe) continue;
        const size_t base = static_cast<size_t>(L) * K;
        for (uint32_t k = 0u; k < K; ++k) {
            const int32_t eid = ids[base + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_E) continue;
            const uint32_t ue = static_cast<uint32_t>(eid);
            const size_t fi = static_cast<size_t>(L) * num_E + ue;
            if (fi < expert_freq_.size() && expert_freq_[fi] < 0xFFFFFFFEu) {
                ++expert_freq_[fi];
            }
            if (prof != nullptr && prof->enabled && fi < prof->expert_freq.size()) {
                ++prof->expert_freq[fi];
            }
            if (!expert_cache_.record_external_access(L, ue)) {
                scratch_misses_.push_back(MissCand{expert_freq_[fi], L, ue});
            }
        }
    }

    ++decode_token_counter_;
    if ((decode_token_counter_ & 511ULL) == 0ULL) {
        for (uint32_t& fr : expert_freq_) {
            if (fr > 1u) fr >>= 1u;
        }
        expert_cache_.decay_frequencies();
    }

    if (scratch_misses_.empty()) return ORBIQ_OK;

    std::sort(scratch_misses_.begin(), scratch_misses_.end(),
              [](const MissCand& a, const MissCand& b) { return a.freq > b.freq; });

    const uint32_t max_prom = (expert_cache_.free_slot_count() > 0u) ? 64u : 8u;
    uint32_t promoted_cnt = 0u;
    for (size_t i = 0u; i < scratch_misses_.size() && promoted_cnt < max_prom; ++i) {
        const MissCand& m = scratch_misses_[i];
        // Require at least 2 accesses to evict a resident expert (zero 1-off thrashing)
        if (expert_cache_.free_slot_count() == 0u && m.freq < 2u) break;
        const auto* desc = expert_store_.find(m.L, m.E);
        if (!desc || desc->is_empty_expert()) continue;
        bool promoted = false;
        const orbiq_status_t st = async_dma_.promote_expert_lfu_async(
            *desc, expert_cache_, m.freq, stream, &promoted, err_out);
        if (st != ORBIQ_OK) {
            if (stream) (void)driver_.stream_synchronize(stream);
            return st;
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
    vram_used_bytes_ = exact_live;
    uint64_t reported_peak = exact_peak;
    uint64_t f = 0ULL, t = 0ULL;
    if (driver_.mem_get_info(&f, &t) == ORBIQ_OK && vram_free_at_open_ > f) {
        const uint64_t delta_used = vram_free_at_open_ - f;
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
    peak_vram_bytes_ = std::max({peak_vram_bytes_, reported_peak, exact_live});
}

void Drama3Runner::close() noexcept {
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

    dac_state_.reset();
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
    ref_prefix_cache_ = RefPrefixCache{};

    vram_free_at_open_  = 0ULL;
    vram_total_at_open_ = 0ULL;
    vram_used_bytes_    = 0ULL;
    peak_vram_bytes_    = 0ULL;
    last_telemetry_       = orbiq_telemetry_t{};
    loaded_               = false;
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

    (void)driver_.mem_get_info(&vram_free_at_open_, &vram_total_at_open_);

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

        dac_state_ = dac_codec_.create_stream_state(err_out);
        if (!dac_state_) { close(); return ORBIQ_ERR_OOM; }

        const uint32_t dac_cap = std::max<uint32_t>(dac_chunk_frames_, 32u);
        if ((st = d_dac_codes_.allocate(driver_, static_cast<size_t>(dac_cap) * 10u * sizeof(int32_t))) != ORBIQ_OK ||
            (st = d_dac_pcm_.allocate(driver_, static_cast<size_t>(dac_cap) * audio::DacDecoder::kHopLength * sizeof(float))) != ORBIQ_OK ||
            (st = h_dac_pcm_.allocate(driver_, static_cast<size_t>(dac_cap) * audio::DacDecoder::kHopLength * sizeof(float),
                                      cuda::kCuMemHostAllocPortable)) != ORBIQ_OK) {
            set_err(err_out, "Drama3Runner: failed allocating async DAC staging buffers");
            close();
            return st;
        }
        dac_vram_bytes = dac_codec_.resident_vram_bytes() + dac_state_->vram_bytes() +
                         d_dac_codes_.size() + d_dac_pcm_.size();
        has_dac_ = true;
    }

    // 5. Compute execution tier & VRAM partition plan (`Tier S`, `Tier M`, or `Tier H <= 4,900 MiB`)
    plan_ = runtime::MemoryPlanner::plan(
        omoe_reader_, dac_vram_bytes, vram_free_at_open_, opts, vram_total_at_open_);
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
            if (i8_dense_budget_bytes == 0u) i8_dense_budget_bytes = 2048ULL * 1024ULL * 1024ULL;
        } else {
            unpack_mode = drama3::DenseUnpackMode::U6_b256;
            if (i8_dense_budget_bytes == 0u) i8_dense_budget_bytes = 1200ULL * 1024ULL * 1024ULL;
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
    runtime::KvGdnPoolConfig kv_cfg{};
    kv_cfg.max_batch_size      = std::max<uint32_t>(plan_.max_batch_size, 1u);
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

    st = ws_.init(driver_, cfg_, 32u, err_out);
    if (st != ORBIQ_OK) { close(); return st; }

    runtime::SchedulerConfig scfg{};
    scfg.max_batch_size     = kv_cfg.max_batch_size;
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
    constexpr uint64_t kSafetyReserve   = 128ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMinFreeHeadroom = 64ULL * 1024ULL * 1024ULL;

    // Never exceed `plan_.vram_budget_bytes` (which already accounts for WDDM reserve & explicit
    // `--vram-budget-mb`); only enforce `kTierHAllocCap` on <= 6.5 GiB Windows WDDM GPUs when
    // the user did not specify an explicit `--vram-budget-mb`.
    uint64_t eff_budget = plan_.vram_budget_bytes;
#if defined(_WIN32)
    constexpr uint64_t kTierHAllocCap   = 4650ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kSmallGpuMaxVram = 6656ULL * 1024ULL * 1024ULL;
    if (plan_.tier == ORBIQ_TIER_H && opts.vram_budget_mb == 0u && vram_total_at_open_ <= kSmallGpuMaxVram) {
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
    avail_for_cache = (avail_for_cache > table_bytes) ? (avail_for_cache - table_bytes) : 0ULL;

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
        if (want_uva) {
            if (expert_store_.materialize_pinned_uva(driver_, nullptr, &slot_layout) == ORBIQ_OK) {
                const auto uva_slots = expert_store_.collect_uva_slots();
                if (expert_cache_.install_uva_fallback(uva_slots, compute_stream_.handle()) == ORBIQ_OK) {
                    plan_.enable_uva_zero_copy = true;
                    uva_zero_sync_mode_        = true;
                    async_dma_.set_uva_zero_copy(true);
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
                    expert_store_.release_pinned_uva();
                    plan_.enable_uva_zero_copy = false;
                }
            } else {
                plan_.enable_uva_zero_copy = false;
            }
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

    (void)driver_.ctx_synchronize();
    track_vram_peak();
    loaded_ = true;
    return ORBIQ_OK;
}

ModelCapabilities Drama3Runner::capabilities() const noexcept {
    ModelCapabilities c{};
    c.supports_tts             = loaded_ && has_dac_ && cfg_.mtp.enabled;
    c.supports_text_generation = false;
    c.supports_voice_cloning   = loaded_ && has_dac_ && dac_codec_.encoder().is_ready();
    c.native_sample_rate       = has_dac_ ? audio::DacDecoder::kSampleRate : 0u;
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
    info.vram_used_bytes       = vram_used_bytes_;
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
    if (!loaded_) {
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

    // Drain compute_stream so ExpertLruCache slots can be safely borrowed at frame boundary!
    (void)compute_stream_.synchronize();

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
    if (!loaded_) {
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
    return synthesize_tts_impl(req, nullptr, pcm_cb, user_data, out_telemetry, err_out);
}

orbiq_status_t Drama3Runner::synthesize_tts_with_codes(
    const TtsRequest&     req,
    std::vector<int32_t>& out_codes_tx10,
    orbiq_pcm_callback_t  pcm_cb,
    void*                 user_data,
    orbiq_telemetry_t*    out_telemetry,
    std::string*          err_out
) {
    return synthesize_tts_impl(req, &out_codes_tx10, pcm_cb, user_data, out_telemetry, err_out);
}

orbiq_status_t Drama3Runner::resolve_tts_reference(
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
    const bool prefix_cache_on = (opts_.disable_prefix_cache == 0u);

    if (has_ref_bytes) {
        const std::span<const uint8_t> wav_span(params.reference_wav_bytes, params.reference_wav_len);
        out.bytes_len    = params.reference_wav_len;
        out.bytes_sha256 = core::Sha256::hex(wav_span);
        if (prefix_cache_on && ref_prefix_cache_.valid && ref_prefix_cache_.using_bytes &&
            ref_prefix_cache_.bytes_len == out.bytes_len &&
            ref_prefix_cache_.bytes_sha256 == out.bytes_sha256 &&
            ref_prefix_cache_.ref_text == out.ref_text &&
            ref_prefix_cache_.encoded_ref.n_frames > 0u) {
            out.refs.push_back(ref_prefix_cache_.encoded_ref);
            out.prefix_cache_hit = true;
        } else {
            std::vector<float> ref_pcm;
            orbiq_status_t ws_st = core::WavIo::read_mono_44k1(wav_span, ref_pcm, nullptr, err_out);
            if (ws_st != ORBIQ_OK) return ws_st;
            core::WavIo::preprocess_voice_reference(ref_pcm);
            tokenizer::Drama3Reference r{};
            r.text        = out.ref_text;
            r.n_codebooks = cfg_.mtp.num_codebooks;
            ws_st = encode_reference_pcm(ref_pcm, r.codes_row_major, r.n_frames, err_out);
            if (ws_st != ORBIQ_OK) return ws_st;
            if (r.n_frames > 0u) out.refs.push_back(std::move(r));
        }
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

        if (prefix_cache_on && ref_prefix_cache_.valid && !ref_prefix_cache_.using_bytes &&
            ref_prefix_cache_.wav_path == out.wav_path &&
            ref_prefix_cache_.wav_file_size == out.file_size &&
            ref_prefix_cache_.wav_mtime_ns == out.mtime_ns &&
            ref_prefix_cache_.ref_text == out.ref_text &&
            ref_prefix_cache_.encoded_ref.n_frames > 0u) {
            out.refs.push_back(ref_prefix_cache_.encoded_ref);
            out.prefix_cache_hit = true;
        } else {
            std::vector<float> ref_pcm;
            orbiq_status_t ws_st = core::WavIo::read_mono_44k1(out.wav_path, ref_pcm, nullptr, err_out);
            if (ws_st != ORBIQ_OK) return ws_st;
            core::WavIo::preprocess_voice_reference(ref_pcm);
            tokenizer::Drama3Reference r{};
            r.text        = out.ref_text;
            r.n_codebooks = cfg_.mtp.num_codebooks;
            ws_st = encode_reference_pcm(ref_pcm, r.codes_row_major, r.n_frames, err_out);
            if (ws_st != ORBIQ_OK) return ws_st;
            if (r.n_frames > 0u) out.refs.push_back(std::move(r));
        }
    }

    return ORBIQ_OK;
}

orbiq_status_t Drama3Runner::synthesize_tts_impl(
    const TtsRequest&     req,
    std::vector<int32_t>* out_codes_tx10,
    orbiq_pcm_callback_t  pcm_cb,
    void*                 user_data,
    orbiq_telemetry_t*    out_telemetry,
    std::string*          err_out
) {
    if (out_codes_tx10) out_codes_tx10->clear();
    if (!loaded_) {
        set_err(err_out, "Drama3Runner::synthesize_tts: model not loaded");
        return ORBIQ_ERR_INVALID_ARG;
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
    if (const orbiq_status_t cst = driver_.ensure_current(); cst != ORBIQ_OK) {
        set_err(err_out, "Drama3Runner::synthesize_tts: failed binding CUDA context: " + driver_.last_error());
        return cst;
    }

    ResolvedRefContext ref_ctx{};
    const orbiq_status_t ref_st = resolve_tts_reference(params, ref_ctx, err_out);
    if (ref_st != ORBIQ_OK) return ref_st;

    const bool deterministic_or_short_cap =
        (params.temperature == 0.0f) ||
        (params.max_audio_frames > 0u && params.max_audio_frames <= 32u);

    if (!deterministic_or_short_cap) {
        tokenizer::ChunkerConfig ccfg{};
        const std::vector<tokenizer::TextChunk> chunks =
            tokenizer::TextChunker::chunk(req.text_utf8, ccfg, &tokenizer_);
        if (chunks.size() >= 2u) {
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
                orbiq_tts_params_t cp = params;
                cp.seed               = rp.seed;
                cp.temperature        = rp.temperature;
                cp.repetition_penalty = rp.repetition_penalty;
                cp.max_audio_frames   = chunk_max_frames;

                ResolvedRefContext eff_ctx = ref_ctx;
                if (chunk_refs.size() > 1u) {
                    eff_ctx.prefix_cache_hit = false;
                } else if (chunk_refs.size() == 1u && ref_ctx.has_any_ref && !eff_ctx.prefix_cache_hit &&
                           opts_.disable_prefix_cache == 0u && ref_prefix_cache_.valid &&
                           ref_prefix_cache_.using_bytes == ref_ctx.using_bytes &&
                           ref_prefix_cache_.ref_text == ref_ctx.ref_text &&
                           ref_prefix_cache_.encoded_ref.n_frames > 0u) {
                    const bool match = ref_ctx.using_bytes
                        ? (ref_prefix_cache_.bytes_len == ref_ctx.bytes_len &&
                           ref_prefix_cache_.bytes_sha256 == ref_ctx.bytes_sha256)
                        : (ref_prefix_cache_.wav_path == ref_ctx.wav_path &&
                           ref_prefix_cache_.wav_file_size == ref_ctx.file_size &&
                           ref_prefix_cache_.wav_mtime_ns == ref_ctx.mtime_ns);
                    if (match) eff_ctx.prefix_cache_hit = true;
                }

                const orbiq_status_t st = synthesize_tts_single_pass(
                    chunk.text, cp, chunk_refs, eff_ctx,
                    &out_att.codes_tx10, &out_att.pcm,
                    nullptr, nullptr, &out_att.telemetry, &guard, chunk_err);
                out_att.frames = (cfg_.mtp.num_codebooks > 0u)
                    ? static_cast<uint32_t>(out_att.codes_tx10.size() / cfg_.mtp.num_codebooks)
                    : 0u;
                return st;
            };

            orbiq_telemetry_t lf_tel{};
            const orbiq_status_t st = drama3::LongFormSynthesizer::synthesize(
                chunks, ref_ctx.refs, params, lf_cfg, synth_fn,
                pcm_cb, user_data, &lf_tel, out_codes_tx10, err_out);
            last_telemetry_ = lf_tel;
            if (out_telemetry != nullptr) *out_telemetry = lf_tel;
            return st;
        }
    }

    drama3::DecodeGuard passive_guard;
    drama3::DecodeGuard* guard_ptr = deterministic_or_short_cap ? nullptr : &passive_guard;
    return synthesize_tts_single_pass(
        req.text_utf8, params, ref_ctx.refs, ref_ctx,
        out_codes_tx10, nullptr, pcm_cb, user_data, out_telemetry, guard_ptr, err_out);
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
    orbiq_telemetry_t*                         out_telemetry,
    drama3::DecodeGuard*                       guard_opt,
    std::string*                               err_out
) {
    if (out_codes_tx10) out_codes_tx10->clear();
    if (out_pcm) out_pcm->clear();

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
    if ((st = kv_pool_.reset_slot(0u, st_c)) != ORBIQ_OK) return st;
    if (has_dac_ && dac_state_) {
        if ((st = dac_state_->reset(st_d)) != ORBIQ_OK) return st;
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
        ref_prefix_cache_.prefix_rows == prefix_rows &&
        ref_prefix_cache_.last_prefix_h_final.size() == cfg_.hidden_size &&
        kv_pool_.restore_slot_snapshot(0u, ref_prefix_cache_.snapshot, st_c) == ORBIQ_OK) {
        st = driver_.memcpy_htod_async(
            ws_.d_last_h_final, ref_prefix_cache_.last_prefix_h_final.data(),
            static_cast<size_t>(cfg_.hidden_size) * sizeof(float), st_c);
        if (st != ORBIQ_OK) return st;

        // Bridge single MTP step at `br = prefix_rows - 1`
        const uint32_t br = prefix_rows - 1u;
        const int64_t* cur_row = pm.data.data() + static_cast<size_t>(br) * pm.cols;
        const int64_t* nxt_row = pm.data.data() + static_cast<size_t>(br + 1u) * pm.cols;
        weights_.compute_mtp_unseen_row(cur_row, pm.cols, cfg_, ws_.h_unseen_rows.data());
        const bool nxt_sem = (nxt_row[0] >= cfg_.semantic_start_id && nxt_row[0] <= cfg_.semantic_end_id);
        std::vector<int32_t> teacher(cfg_.mtp.residual_layers, 0);
        for (uint32_t k = 0u; k < cfg_.mtp.residual_layers; ++k) teacher[k] = static_cast<int32_t>(nxt_row[2u + k]);
        st = drama3::run_mtp_decode_step(
            ctx, 0u, br, ws_.d_last_h_final, static_cast<int32_t>(nxt_row[1]), nxt_sem,
            ws_.h_unseen_rows.data(), 0.0f, 1, 1.0f, nullptr, teacher.data(), st_c, err_out);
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

        runtime::SlotStateSnapshot snap{};
        if (kv_pool_.capture_slot_snapshot(0u, prefix_rows, snap, st_c) == ORBIQ_OK) {
            std::vector<float> h_last(cfg_.hidden_size, 0.0f);
            if (driver_.memcpy_dtoh_async(h_last.data(), ws_.d_last_h_final,
                                          static_cast<size_t>(cfg_.hidden_size) * sizeof(float), st_c) == ORBIQ_OK &&
                driver_.stream_synchronize(st_c) == ORBIQ_OK) {
                ref_prefix_cache_.valid               = true;
                ref_prefix_cache_.using_bytes         = base_ref_ctx.using_bytes;
                ref_prefix_cache_.wav_path            = base_ref_ctx.wav_path;
                ref_prefix_cache_.wav_file_size       = base_ref_ctx.file_size;
                ref_prefix_cache_.wav_mtime_ns        = base_ref_ctx.mtime_ns;
                ref_prefix_cache_.bytes_sha256        = base_ref_ctx.bytes_sha256;
                ref_prefix_cache_.bytes_len           = base_ref_ctx.bytes_len;
                ref_prefix_cache_.ref_text            = base_ref_ctx.ref_text;
                ref_prefix_cache_.encoded_ref         = refs[0];
                ref_prefix_cache_.prefix_rows         = prefix_rows;
                ref_prefix_cache_.snapshot            = std::move(snap);
                ref_prefix_cache_.last_prefix_h_final = std::move(h_last);
            }
        }

        // Bridge MTP at `br = prefix_rows - 1`, then prefill remaining user text rows `[prefix_rows, pm.rows)`
        const uint32_t br = prefix_rows - 1u;
        const int64_t* cur_row = pm.data.data() + static_cast<size_t>(br) * pm.cols;
        const int64_t* nxt_row = pm.data.data() + static_cast<size_t>(br + 1u) * pm.cols;
        weights_.compute_mtp_unseen_row(cur_row, pm.cols, cfg_, ws_.h_unseen_rows.data());
        const bool nxt_sem = (nxt_row[0] >= cfg_.semantic_start_id && nxt_row[0] <= cfg_.semantic_end_id);
        std::vector<int32_t> teacher(cfg_.mtp.residual_layers, 0);
        for (uint32_t k = 0u; k < cfg_.mtp.residual_layers; ++k) teacher[k] = static_cast<int32_t>(nxt_row[2u + k]);
        if ((st = drama3::run_mtp_decode_step(
                ctx, 0u, br, ws_.d_last_h_final, static_cast<int32_t>(nxt_row[1]), nxt_sem,
                ws_.h_unseen_rows.data(), 0.0f, 1, 1.0f, nullptr, teacher.data(), st_c, err_out)) != ORBIQ_OK ||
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
        // Bulk-promote the hottest prompt experts into free VRAM slots before frame 0!
        // Note: on warm requests slots are already full, so `max_swaps=64` takes <= 4 ms.
        st = bulk_promote_hot_experts(st_c, 256u, err_out);
        if (st != ORBIQ_OK) return st;
    }

    if ((st = driver_.stream_synchronize(st_c)) != ORBIQ_OK) return st;
    const auto t_pf1 = std::chrono::steady_clock::now();
    tel.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    // 5. Autoregressive Frame Loop (GPU RAS Sampler + 13L MTP + Overlapped Async Causal DAC)
    const uint32_t max_frames = (params.max_audio_frames > 0u) ? params.max_audio_frames : 512u;
    const uint32_t max_seq    = kv_pool_.config().max_seq_len;
    const float    temp       = (params.temperature >= 0.0f) ? params.temperature : 0.7f;
    const float    top_p      = (params.top_p > 0.0f && params.top_p <= 1.0f) ? params.top_p : 0.8f;
    const int32_t  top_k      = (params.top_k > 0u) ? static_cast<int32_t>(params.top_k) : 30;
    const float    rep_pen    = (params.repetition_penalty > 1.0f) ? params.repetition_penalty : 1.0f;
    const uint32_t n_cb       = cfg_.mtp.num_codebooks;
    const uint32_t n_res      = cfg_.mtp.residual_layers;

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
            if (guard_opt != nullptr) {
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
                const float chunk_rms = has_non_finite
                    ? std::numeric_limits<float>::quiet_NaN()
                    : static_cast<float>(std::sqrt(sum_sq / static_cast<double>(ns)));
                const float flat_ratio = static_cast<float>(flat_or_clip) / static_cast<float>(ns);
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
        }
        return ORBIQ_OK;
    };

    auto launch_async_dac = [&](const std::vector<int32_t>& codes_src, uint32_t nf) -> orbiq_status_t {
        const size_t code_bytes = static_cast<size_t>(nf) * n_cb * sizeof(int32_t);
        const size_t n_samp     = static_cast<size_t>(nf) * audio::DacDecoder::kHopLength;
        orbiq_status_t dst = driver_.memcpy_htod_async(d_dac_codes_.ptr(), codes_src.data(), code_bytes, st_d);
        if (dst != ORBIQ_OK) return dst;
        dst = dac_codec_.decode_chunk_async(
            d_dac_codes_.ptr(), nf, dac_state_.get(), d_dac_pcm_.ptr(), st_d, err_out);
        if (dst != ORBIQ_OK) return dst;
        dst = driver_.memcpy_dtoh_async(h_dac_pcm_.host_ptr(), d_dac_pcm_.ptr(), n_samp * sizeof(float), st_d);
        if (dst != ORBIQ_OK) return dst;
        dst = dac_done_ev_.record(st_d);
        if (dst != ORBIQ_OK) return dst;
        dac_in_flight       = true;
        dac_pending_samples = n_samp;
        return ORBIQ_OK;
    };

    const bool prof_env = (std::getenv("ORBIQ_PROFILE") != nullptr);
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
    }

    const auto t_dec0 = std::chrono::steady_clock::now();
    bool promo_in_flight = false;

    for (uint32_t f = 0u; f < max_frames && pos + 1u < max_seq; ++f) {
        const auto ts0 = std::chrono::steady_clock::now();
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
        if ((st = driver_.stream_synchronize(st_c)) != ORBIQ_OK) {
            ret = st;
            break;
        }
        const auto ts1 = std::chrono::steady_clock::now();
        if (prof_env) prof_sem_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();

        // Update LFU cache stats & launch <= 4 background hot-expert promotions on `copy_stream`
        // overlapped 100% behind 13-layer Codebook-MTP on `compute_stream` (0 ms wall overhead!).
        promo_in_flight = false;
        if (f > 0u && uva_zero_sync_mode_ && !plan_.all_experts_resident) {
            cuda::StreamHandle cp_st = async_dma_.copy_stream();
            uint32_t promoted_now = 0u;
            st = process_step_topk_and_promote(cp_st, prof_env ? &prof_stats : nullptr, &promoted_now, err_out);
            if (st != ORBIQ_OK) { ret = st; break; }
            if (promoted_now > 0u) {
                st = driver_.event_record(async_dma_.copy_done_event(), cp_st);
                if (st != ORBIQ_OK) { ret = st; break; }
                promo_in_flight = true;
            }
        }

        const int32_t sem_idx = *h_sem_tok;
        if (sem_idx <= 0) break; // EOS emitted
        const int32_t c0 = std::clamp<int32_t>(sem_idx - 1, 0, static_cast<int32_t>(cfg_.mtp.codebook_size) - 1);
        const int32_t main_tok = cfg_.semantic_start_id + c0;

        // 5B. 13-layer Codebook-MTP (CUDA Graph #2 when enabled; 0 intermediate host syncs!)
        weights_.compute_mtp_unseen_row(prev_row.data(), pm.cols, cfg_, ws_.h_unseen_rows.data());
        st = drama3::run_mtp_decode_step(
            ctx, 0u, mtp_pos, ws_.d_last_h_final, c0, true, ws_.h_unseen_rows.data(),
            temp, top_k, top_p, c_res.data(), nullptr, st_c, err_out, mtp_graph_ptr);
        if (st != ORBIQ_OK) { ret = st; break; }
        ++mtp_pos;
        const auto ts2 = std::chrono::steady_clock::now();
        if (prof_env) prof_mtp_ms += std::chrono::duration<double, std::milli>(ts2 - ts1).count();

        chunk_codes.push_back(c0);
        for (uint32_t k = 0u; k < n_res; ++k) chunk_codes.push_back(c_res[k]);
        if (out_codes_tx10 != nullptr) {
            out_codes_tx10->push_back(c0);
            for (uint32_t k = 0u; k < n_res; ++k) out_codes_tx10->push_back(c_res[k]);
        }
        ++tel.generated_tokens;

        if (guard_opt != nullptr && guard_opt->on_frame(c0) != drama3::GuardAbortReason::None) {
            break;
        }

        // 5C. Overlapped Async Causal `DacDecoder` on `dac_stream` every `dac_chunk_frames_` frames
        if (has_dac_ && (chunk_codes.size() / n_cb) >= dac_chunk_frames_) {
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

        if (use_bb_graph) {
            st = graph_cache_.capture_or_replay(
                runtime::GraphCacheKey{1u, 0u}, st_c,
                [&](cuda::StreamHandle cap_st) -> orbiq_status_t {
                    return drama3::run_backbone_decode_step(ctx, 0u, d_sl0, cap_st, err_out);
                },
                nullptr, err_out);
        } else {
            st = drama3::run_backbone_decode_step(ctx, 0u, d_sl0, st_c, err_out);
        }
        if (st != ORBIQ_OK) { ret = st; break; }
        if (prof_env) {
            (void)driver_.stream_synchronize(st_c);
            prof_bb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts4).count();
        }

        if ((f & 15u) == 15u) track_vram_peak();
    }

    if (promo_in_flight) {
        (void)driver_.stream_synchronize(async_dma_.copy_stream());
    }
    // Kick off non-blocking LFU convergence on `copy_stream` overlapped with final DAC tail drain.
    bool tail_promo = false;
    if (uva_zero_sync_mode_ && !plan_.all_experts_resident && ret == ORBIQ_OK) {
        if (bulk_promote_hot_experts(async_dma_.copy_stream(), 128u, nullptr) == ORBIQ_OK) {
            tail_promo = true;
        }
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
    }

    // 6. Drain in-flight DAC & flush remaining tail frames cleanly (always draining on cancel/error -> 0 leak!)
    {
        const orbiq_status_t ds = drain_async_dac(ret == ORBIQ_OK);
        if (ret == ORBIQ_OK && ds != ORBIQ_OK) ret = ds;
    }
    if (ret == ORBIQ_OK && has_dac_ && !chunk_codes.empty()) {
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
    if (ret == ORBIQ_OK && guard_opt != nullptr &&
        guard_opt->abort_reason() != drama3::GuardAbortReason::None) {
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
    tel.peak_vram_bytes     = peak_vram_bytes_;
    tel.peak_ram_bytes      = runtime::MemoryPlanner::query_process_ram_bytes();
    tel.expert_cache_hits   = cache_after.hits - cache_before.hits;
    tel.expert_cache_misses = cache_after.misses - cache_before.misses;
    tel.gpu_clock_mhz       = gpu_telem.sm_clock_mhz;
    tel.gpu_temp_c          = gpu_telem.temp_c;

    last_telemetry_ = tel;
    if (out_telemetry != nullptr) *out_telemetry = tel;
    return ret;
}

orbiq_status_t Drama3Runner::generate_text(
    const TextGenRequest&,
    orbiq_token_callback_t,
    void*,
    orbiq_telemetry_t*,
    std::string* err_out
) {
    if (!loaded_) {
        set_err(err_out, "Drama3Runner::generate_text: model not loaded");
        return ORBIQ_ERR_INVALID_ARG;
    }
    set_err(err_out, "Drama3Runner: Fish Drama-3 is a speech-synthesis (TTS) model; text generation is unsupported");
    return ORBIQ_ERR_UNSUPPORTED;
}

} // namespace orbiq::models
