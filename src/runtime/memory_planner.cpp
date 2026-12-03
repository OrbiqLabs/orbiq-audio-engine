#include "runtime/memory_planner.h"

#include <algorithm>
#include <sstream>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <psapi.h>
#else
#  include <cstdio>
#  include <unistd.h>
#endif

namespace orbiq::runtime {
namespace {

uint64_t align_up_256(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

uint64_t compute_tiled_payload_bytes(const format::OmoeTensorView& tv) noexcept {
    if (tv.codec_id == OMOE_CODEC_RAW) return tv.payload_nbytes;
    if (tv.shape.size() < 2u || tv.shape[0] <= 0 || tv.shape[1] <= 0) return tv.payload_nbytes;
    const uint64_t M = static_cast<uint64_t>(tv.shape[0]);
    const uint64_t K = static_cast<uint64_t>(tv.shape[1]);
    const uint64_t m_tiles = (M + 31ULL) / 32ULL;
    const uint64_t k_words = (tv.codec_id == OMOE_CODEC_Q4_KWT_L16) ? (K / 8ULL) : (K / 16ULL);
    return m_tiles * 32ULL * k_words * 4ULL;
}

uint64_t compute_tiled_scales_bytes(const format::OmoeTensorView& tv) noexcept {
    if (tv.scales_nbytes == 0ULL) return 0ULL;
    if (tv.codec_id == OMOE_CODEC_Q4_KWT_L16 && tv.shape.size() >= 2u && tv.shape[0] > 0 &&
        tv.shape[1] > 0) {
        const uint64_t m_tiles = (static_cast<uint64_t>(tv.shape[0]) + 31ULL) / 32ULL;
        const uint64_t n_b256  = static_cast<uint64_t>(tv.shape[1]) / 256ULL;
        return m_tiles * n_b256 * 32ULL * 2ULL;
    }
    return tv.scales_nbytes;
}

std::string format_mib(uint64_t bytes) {
    const double mib = static_cast<double>(bytes) / static_cast<double>(MemoryPlanner::kMiB);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f MiB", mib);
    return std::string(buf);
}

const char* tier_name(orbiq_tier_t t) noexcept {
    switch (t) {
        case ORBIQ_TIER_S: return "Tier S";
        case ORBIQ_TIER_M: return "Tier M";
        case ORBIQ_TIER_H: return "Tier H";
        case ORBIQ_TIER_AUTO:
        default:           return "AUTO";
    }
}

} // namespace

ModelMemoryFootprint ModelMemoryFootprint::analyze(
    const format::OmoeReader& reader,
    uint64_t                  dac_decoder_bytes
) {
    ModelMemoryFootprint fp{};
    fp.dac_decoder_bytes = dac_decoder_bytes;
    if (!reader.is_open()) return fp;

    const auto& hdr = reader.header();
    fp.default_moe_codec = format::parse_omoe_codec_id(hdr.default_moe_codec);
    if (const auto* nl = hdr.model_metadata.find("num_layers")) {
        fp.num_layers = static_cast<uint32_t>(nl->as_uint64(40u));
    }
    if (const auto* ne = hdr.model_metadata.find("num_experts")) {
        fp.num_experts_per_layer = static_cast<uint32_t>(ne->as_uint64(256u));
    }
    if (const auto* hs = hdr.model_metadata.find("hidden_size")) {
        fp.hidden_size = static_cast<uint32_t>(hs->as_uint64(2048u));
    }
    if (const auto* mi = hdr.model_metadata.find("moe_intermediate_size")) {
        fp.moe_intermediate_size = static_cast<uint32_t>(mi->as_uint64(512u));
    }

    uint64_t max_gate_w = 0ULL, max_gate_s = 0ULL;
    uint64_t max_up_w   = 0ULL, max_up_s   = 0ULL;
    uint64_t max_down_w = 0ULL, max_down_s = 0ULL;

    for (const auto& tv : reader.tensors()) {
        const uint64_t pbytes = compute_tiled_payload_bytes(tv);
        const uint64_t sbytes = compute_tiled_scales_bytes(tv);
        const uint64_t total  = align_up_256(pbytes) + align_up_256(sbytes);

        if (tv.role == OMOE_ROLE_ROUTED_EXPERT_GATE) {
            fp.routed_experts_bytes += total;
            max_gate_w = std::max(max_gate_w, pbytes);
            max_gate_s = std::max(max_gate_s, sbytes);
        } else if (tv.role == OMOE_ROLE_ROUTED_EXPERT_UP) {
            fp.routed_experts_bytes += total;
            max_up_w = std::max(max_up_w, pbytes);
            max_up_s = std::max(max_up_s, sbytes);
        } else if (tv.role == OMOE_ROLE_ROUTED_EXPERT_DOWN) {
            fp.routed_experts_bytes += total;
            max_down_w = std::max(max_down_w, pbytes);
            max_down_s = std::max(max_down_s, sbytes);
        } else if (tv.role == OMOE_ROLE_EMBEDDING &&
                   tv.name.find("embed_tokens") != std::string::npos) {
            fp.embed_tokens_bytes += total;
        } else {
            fp.pinned_core_weights_bytes += total;
        }
    }

    fp.single_expert_slot_bytes =
        align_up_256(max_gate_w) + align_up_256(max_gate_s) +
        align_up_256(max_up_w)   + align_up_256(max_up_s)   +
        align_up_256(max_down_w) + align_up_256(max_down_s);
    if (fp.single_expert_slot_bytes == 0ULL) {
        fp.single_expert_slot_bytes = 800ULL * 1024ULL;
    }
    return fp;
}

ModelMemoryFootprint ModelMemoryFootprint::drama3_q2_profile(uint64_t dac_decoder_bytes) noexcept {
    ModelMemoryFootprint fp{};
    fp.default_moe_codec         = OMOE_CODEC_Q2_KWT_ALU_F12;
    fp.num_layers                = 40u;
    fp.num_experts_per_layer     = 256u;
    fp.num_kv_layers             = 10u;
    fp.num_deltanet_layers       = 30u;
    fp.hidden_size               = 2048u;
    fp.moe_intermediate_size     = 512u;
    fp.pinned_core_weights_bytes = 1965ULL * MemoryPlanner::kMiB; // Dense + shared + audio + lm_head
    fp.embed_tokens_bytes        = 250ULL * MemoryPlanner::kMiB;  // Q4_KWT_L16 embed_tokens
    fp.single_expert_slot_bytes  = 792576ULL;                     // ~0.756 MiB (aligned 256B Q2 expert)
    fp.routed_experts_bytes      = 7700ULL * MemoryPlanner::kMiB; // 10,240 Q2 experts (with L0 zero-skip)
    fp.dac_decoder_bytes         = dac_decoder_bytes;
    return fp;
}

ModelMemoryFootprint ModelMemoryFootprint::drama3_q4_studio_profile(uint64_t dac_decoder_bytes) noexcept {
    ModelMemoryFootprint fp = drama3_q2_profile(dac_decoder_bytes);
    fp.default_moe_codec        = OMOE_CODEC_Q4_KWT_L16;
    fp.embed_tokens_bytes       = 1000ULL * MemoryPlanner::kMiB;   // FP16 embed_tokens
    fp.pinned_core_weights_bytes = 2715ULL * MemoryPlanner::kMiB;  // Dense + FP16 lm_head + audio
    fp.single_expert_slot_bytes = 1615872ULL;                      // ~1.54 MiB Q4 expert
    fp.routed_experts_bytes     = 15450ULL * MemoryPlanner::kMiB;  // ~15.1 GiB Q4 routed experts
    return fp;
}

uint32_t MemoryPlanner::round_to_graph_bucket(uint32_t batch_size) noexcept {
    if (batch_size <= 1u) return 1u;
    if (batch_size <= 2u) return 2u;
    if (batch_size <= 4u) return 4u;
    return 8u;
}

uint64_t MemoryPlanner::estimate_per_slot_state_bytes(
    const ModelMemoryFootprint& fp,
    uint32_t                    max_seq_len
) noexcept {
    const uint32_t seq_len = (max_seq_len > 0u) ? max_seq_len : fp.default_max_seq_len;
    constexpr uint32_t kPageSize = 16u;
    const uint32_t pages_per_seq = (seq_len + kPageSize - 1u) / kPageSize;
    const uint64_t kv_bytes =
        static_cast<uint64_t>(fp.num_kv_layers) * pages_per_seq *
        2ULL * fp.num_kv_heads * kPageSize * fp.kv_head_dim * sizeof(uint16_t);
    const uint64_t ssm_bytes =
        static_cast<uint64_t>(fp.num_deltanet_layers) * fp.deltanet_v_heads *
        fp.deltanet_head_dim * fp.deltanet_head_dim * sizeof(float);
    const uint64_t conv_bytes =
        static_cast<uint64_t>(fp.num_deltanet_layers) * fp.deltanet_conv_dim * 3ULL * sizeof(float);
    const uint64_t dac_stream_bytes = (fp.dac_decoder_bytes > 0ULL) ? kPerSlotDacStreamBytes : 0ULL;
    return kv_bytes + ssm_bytes + conv_bytes + dac_stream_bytes;
}

TierPlan MemoryPlanner::plan(
    const format::OmoeReader&   reader,
    uint64_t                    dac_decoder_bytes,
    uint64_t                    free_vram_bytes,
    const orbiq_open_options_t& opts,
    uint64_t                    total_vram_bytes,
    bool                        is_windows_wddm
) {
    const ModelMemoryFootprint fp = ModelMemoryFootprint::analyze(reader, dac_decoder_bytes);
    return plan_from_footprint(fp, free_vram_bytes, opts, total_vram_bytes, is_windows_wddm);
}

TierPlan MemoryPlanner::plan_from_footprint(
    const ModelMemoryFootprint& fp,
    uint64_t                    free_vram_bytes,
    const orbiq_open_options_t& opts,
    uint64_t                    total_vram_bytes,
    bool                        is_windows_wddm
) {
    TierPlan p{};
    p.single_expert_slot_bytes = fp.single_expert_slot_bytes;
    p.enable_uva_zero_copy     = (opts.enable_uva_zero_copy != 0u);

    const uint64_t ref_total = (total_vram_bytes > 0ULL) ? total_vram_bytes : free_vram_bytes;
    const uint64_t reserve   = is_windows_wddm ? kWddmReserveBytes : kCudaContextReserveBytes;

    uint64_t budget = (free_vram_bytes > reserve) ? (free_vram_bytes - reserve) : free_vram_bytes;
    if (is_windows_wddm && ref_total <= kSmallGpuThresholdBytes) {
        budget = std::min(budget, kTierHHardCapBytes);
    }
    if (opts.vram_budget_mb > 0u) {
        const uint64_t user_cap = static_cast<uint64_t>(opts.vram_budget_mb) * kMiB;
        budget = std::min(budget, user_cap);
    }
    p.vram_budget_bytes = budget;

    const orbiq_tier_t forced = static_cast<orbiq_tier_t>(opts.tier);
    const uint32_t user_batch = opts.max_batch_size;
    const uint64_t table_bytes =
        static_cast<uint64_t>(fp.num_layers) * fp.num_experts_per_layer * 56ULL;

    const uint64_t per_slot_bytes = estimate_per_slot_state_bytes(fp, opts.max_seq_len);
    auto arena_for_batch = [per_slot_bytes](uint32_t B) noexcept -> uint64_t {
        return kBaseActivationArenaBytes + static_cast<uint64_t>(B) * per_slot_bytes;
    };

    const uint64_t full_with_embed =
        fp.pinned_core_weights_bytes + fp.embed_tokens_bytes + fp.dac_decoder_bytes +
        fp.routed_experts_bytes + table_bytes;
    const uint64_t full_no_embed =
        fp.pinned_core_weights_bytes + fp.dac_decoder_bytes +
        fp.routed_experts_bytes + table_bytes;

    // 1. Check Tier S (24 GB+ class: full-resident + embed on GPU + B in {4, 8} + CUDA Graphs)
    const bool allow_s = (forced == ORBIQ_TIER_AUTO || forced == ORBIQ_TIER_S);
    if (allow_s && full_with_embed + arena_for_batch(4u) <= budget && ref_total >= 20ULL * kGiB) {
        p.tier                 = ORBIQ_TIER_S;
        p.all_experts_resident = true;
        p.embed_on_gpu         = true;
        p.enable_cuda_graph    = (opts.disable_cuda_graph == 0u);
        uint32_t best_b = (full_with_embed + arena_for_batch(8u) <= budget) ? 8u : 4u;
        if (user_batch > 0u) best_b = std::min(best_b, round_to_graph_bucket(user_batch));
        p.max_batch_size            = std::max(1u, best_b);
        p.pinned_core_bytes         = fp.pinned_core_weights_bytes + fp.embed_tokens_bytes +
                                      fp.dac_decoder_bytes;
        p.kv_gdn_arena_bytes        = arena_for_batch(p.max_batch_size);
        p.expert_cache_bytes        = fp.routed_experts_bytes + table_bytes;
        p.lru_slot_count            = fp.num_layers * fp.num_experts_per_layer;
        p.estimated_peak_vram_bytes = p.pinned_core_bytes + p.kv_gdn_arena_bytes + p.expert_cache_bytes;
    }
    // 2. Check Tier M (12-16 GB class: preserve full-token CUDA Graphs by keeping 100% of
    //    routed experts resident and capping max_batch_size to 2..4, offloading embed_tokens
    //    to pinned host RAM if needed!)
    else if ((forced == ORBIQ_TIER_AUTO || forced == ORBIQ_TIER_M) &&
             full_no_embed + arena_for_batch(1u) <= budget) {
        p.tier                 = ORBIQ_TIER_M;
        p.all_experts_resident = true;
        p.enable_cuda_graph    = (opts.disable_cuda_graph == 0u);

        // Prefer B=4 if it fits; try keeping embed_on_gpu if B>=2 fits with it.
        uint32_t chosen_b = 1u;
        bool chosen_embed_gpu = false;
        const uint32_t cap_b = (user_batch > 0u) ? round_to_graph_bucket(user_batch) : 4u;
        for (uint32_t b : {4u, 2u, 1u}) {
            if (b > cap_b) continue;
            if (full_with_embed + arena_for_batch(b) <= budget) {
                chosen_b = b;
                chosen_embed_gpu = true;
                break;
            }
        }
        // If embed_on_gpu forced B=1, check if offloading embed_tokens unlocks B=2..4!
        if (!chosen_embed_gpu || (chosen_b < 2u && cap_b >= 2u)) {
            for (uint32_t b : {4u, 2u, 1u}) {
                if (b > cap_b) continue;
                if (full_no_embed + arena_for_batch(b) <= budget) {
                    if (b > chosen_b || !chosen_embed_gpu) {
                        chosen_b = b;
                        chosen_embed_gpu = false;
                    }
                    break;
                }
            }
        }
        p.max_batch_size            = chosen_b;
        p.embed_on_gpu              = chosen_embed_gpu;
        p.pinned_core_bytes         = fp.pinned_core_weights_bytes +
                                      (chosen_embed_gpu ? fp.embed_tokens_bytes : 0ULL) +
                                      fp.dac_decoder_bytes;
        p.kv_gdn_arena_bytes        = arena_for_batch(chosen_b);
        p.expert_cache_bytes        = fp.routed_experts_bytes + table_bytes;
        p.lru_slot_count            = fp.num_layers * fp.num_experts_per_layer;
        p.estimated_peak_vram_bytes = p.pinned_core_bytes + p.kv_gdn_arena_bytes + p.expert_cache_bytes;
    }
    // 3. Tier H (6-10 GB GPU, or Q4-Studio on 12-16 GB GPU):
    //    Pin non-MoE core + DAC decoder; keep embed_tokens in pinned host RAM (+250 MiB for
    //    +324 more cached experts); dedicate all remaining budget to GPU Expert LRU Cache!
    else {
        p.tier                 = ORBIQ_TIER_H;
        p.all_experts_resident = false;
        p.embed_on_gpu         = false;
        p.enable_cuda_graph    = false;
        p.max_batch_size       = (user_batch > 0u) ? std::min(user_batch, 2u) : 1u;
        p.pinned_core_bytes    = fp.pinned_core_weights_bytes + fp.dac_decoder_bytes;
        p.kv_gdn_arena_bytes   = arena_for_batch(p.max_batch_size);

        const uint64_t fixed_bytes =
            p.pinned_core_bytes + p.kv_gdn_arena_bytes + table_bytes + kTierHSafetyMarginBytes;
        uint64_t avail_for_lru = (budget > fixed_bytes) ? (budget - fixed_bytes) : 0ULL;
        const uint64_t slot_sz = std::max<uint64_t>(fp.single_expert_slot_bytes, 1ULL);
        const uint64_t max_experts =
            static_cast<uint64_t>(fp.num_layers) * fp.num_experts_per_layer;
        const uint64_t raw_slots = avail_for_lru / slot_sz;
        p.lru_slot_count = static_cast<uint32_t>(std::min(raw_slots, max_experts));
        p.expert_cache_bytes = static_cast<uint64_t>(p.lru_slot_count) * slot_sz + table_bytes;
        p.estimated_peak_vram_bytes = p.pinned_core_bytes + p.kv_gdn_arena_bytes + p.expert_cache_bytes;
    }

    std::ostringstream oss;
    oss << tier_name(p.tier)
        << " | budget=" << format_mib(p.vram_budget_bytes)
        << " | peak_est=" << format_mib(p.estimated_peak_vram_bytes)
        << " | B=" << p.max_batch_size
        << " | embed_gpu=" << (p.embed_on_gpu ? "yes" : "no")
        << " | graph=" << (p.enable_cuda_graph ? "on" : "off")
        << " | lru_slots=" << p.lru_slot_count;
    p.summary = oss.str();
    return p;
}

uint64_t MemoryPlanner::query_process_ram_bytes() noexcept {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(
            GetCurrentProcess(),
            reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
            sizeof(pmc))) {
        return static_cast<uint64_t>(pmc.WorkingSetSize);
    }
    return 0ULL;
#else
    long pages = 0;
    long resident = 0;
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (f) {
        if (std::fscanf(f, "%ld %ld", &pages, &resident) != 2) resident = 0;
        std::fclose(f);
    }
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    return (resident > 0 && page_sz > 0)
        ? static_cast<uint64_t>(resident) * static_cast<uint64_t>(page_sz)
        : 0ULL;
#endif
}

} // namespace orbiq::runtime
