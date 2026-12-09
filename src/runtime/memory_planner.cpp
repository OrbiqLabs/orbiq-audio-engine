#include "runtime/memory_planner.h"

#include <algorithm>
#include <cstdio>
#include <sstream>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <psapi.h>
#else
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
    if (tv.codec_id == OMOE_CODEC_Q2_IHT_F12 && tv.shape.size() >= 1u && tv.shape[0] > 0) {
        const uint64_t padded_rows = ((static_cast<uint64_t>(tv.shape[0]) + 31ULL) / 32ULL) * 32ULL;
        return std::max<uint64_t>(tv.scales_nbytes, padded_rows * 2ULL);
    }
    return tv.scales_nbytes;
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool is_embed_tensor(
    const format::OmoeTensorView&              tv,
    const models::ModelArchitectureDescriptor* arch_desc
) noexcept {
    if (tv.role != OMOE_ROLE_EMBEDDING) return false;
    if (arch_desc) {
        for (const auto& cand : arch_desc->embed_tensor_names) {
            if (tv.name == cand) return true;
        }
    }
    return tv.name.find("embed_tokens") != std::string_view::npos;
}

bool is_host_mmap_only_tensor(
    const format::OmoeTensorView&              tv,
    const models::ModelArchitectureDescriptor* arch_desc
) noexcept {
    if (arch_desc && arch_desc->is_host_mmap_tensor) {
        return arch_desc->is_host_mmap_tensor(tv);
    }
    const std::string_view name = tv.name;
    return name == "lm_head.weight" || ends_with(name, ".lm_head.weight");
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

const char* unpack_name(DenseUnpackMode m) noexcept {
    switch (m) {
        case DenseUnpackMode::U4_b64:  return "U4_b64";
        case DenseUnpackMode::U6_b256: return "U6_b256";
        case DenseUnpackMode::I8_b256: return "I8_b256";
        case DenseUnpackMode::None:
        default:                       return "Q4";
    }
}

} // namespace

ModelMemoryFootprint ModelMemoryFootprint::analyze(
    const format::OmoeReader&                  reader,
    uint64_t                                   dac_decoder_bytes,
    const models::LayerTopologySpec&           topology,
    const models::ModelArchitectureDescriptor* arch_desc
) {
    ModelMemoryFootprint fp{};
    fp.has_audio_codec            = topology.has_audio_codec && (dac_decoder_bytes > 0ULL);
    fp.dac_decoder_bytes          = fp.has_audio_codec ? dac_decoder_bytes : 0ULL;
    fp.per_slot_audio_codec_bytes = fp.has_audio_codec ? topology.per_slot_audio_codec_bytes : 0ULL;
    fp.num_layers                 = topology.num_layers;
    fp.num_moe_layers             = topology.num_moe_layers;
    fp.num_experts_per_layer      = topology.num_experts_per_layer;
    fp.num_kv_layers              = topology.num_kv_layers;
    fp.num_mtp_kv_layers          = topology.num_mtp_kv_layers;
    fp.num_kv_heads               = topology.num_kv_heads;
    fp.kv_head_dim                = topology.kv_head_dim;
    fp.num_deltanet_layers        = topology.num_deltanet_layers;
    fp.deltanet_v_heads           = topology.deltanet_v_heads;
    fp.deltanet_head_dim          = topology.deltanet_head_dim;
    fp.deltanet_conv_dim          = topology.deltanet_conv_dim;
    fp.default_max_seq_len        = (topology.default_max_seq_len > 0u) ? topology.default_max_seq_len : 2048u;
    fp.hidden_size                = topology.hidden_size;
    fp.moe_intermediate_size      = topology.moe_intermediate_size;

    if (!reader.is_open()) return fp;

    fp.default_moe_codec = format::parse_omoe_codec_id(reader.header().default_moe_codec);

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
        } else if (is_embed_tensor(tv, arch_desc)) {
            fp.embed_tokens_bytes += total;
        } else if (is_host_mmap_only_tensor(tv, arch_desc)) {
            // Host-mmap-only tensors are never uploaded in full to VRAM.
        } else {
            fp.pinned_core_weights_bytes += total;
            if (tv.codec_id == OMOE_CODEC_Q4_KWT_L16 &&
                tv.shape.size() >= 2u && tv.shape[1] >= 256 && (tv.shape[1] % 256) == 0 &&
                tv.scales_nbytes > 0ULL) {
                fp.dense_q4_bytes += total;
            }
        }
    }

    fp.single_expert_slot_bytes =
        align_up_256(max_gate_w) + align_up_256(max_gate_s) +
        align_up_256(max_up_w)   + align_up_256(max_up_s)   +
        align_up_256(max_down_w) + align_up_256(max_down_s);
    if (fp.single_expert_slot_bytes == 0ULL &&
        fp.effective_moe_layers() > 0u &&
        fp.num_experts_per_layer > 0u) {
        fp.single_expert_slot_bytes = 800ULL * 1024ULL;
    }
    return fp;
}

ModelMemoryFootprint ModelMemoryFootprint::analyze(
    const format::OmoeReader& reader,
    uint64_t                  dac_decoder_bytes
) {
    return analyze_bundle(reader, dac_decoder_bytes, {});
}

ModelMemoryFootprint ModelMemoryFootprint::analyze_bundle(
    const format::OmoeReader& reader,
    uint64_t                  dac_decoder_bytes,
    const std::string&        config_json_path
) {
    std::string arch_name;
    core::JsonValue config_json;
    const core::JsonValue* cfg_ptr = nullptr;
    if (models::detect_model_architecture(
            reader, config_json_path, arch_name,
            config_json_path.empty() ? nullptr : &config_json, nullptr) == ORBIQ_OK &&
        config_json.is_object()) {
        cfg_ptr = &config_json;
    }
    const auto desc_opt = models::ModelArchitectureRegistry::instance().find(arch_name);
    const models::ModelArchitectureDescriptor* desc_ptr = desc_opt ? &(*desc_opt) : nullptr;
    const models::LayerTopologySpec topo =
        models::resolve_layer_topology(desc_ptr, reader, cfg_ptr, dac_decoder_bytes);
    return analyze(reader, dac_decoder_bytes, topo, desc_ptr);
}

ModelMemoryFootprint ModelMemoryFootprint::drama3_q2_profile(uint64_t dac_decoder_bytes) noexcept {
    ModelMemoryFootprint fp{};
    fp.default_moe_codec          = OMOE_CODEC_Q2_IHT_F12;
    fp.num_layers                 = 40u;
    fp.num_moe_layers             = 40u;
    fp.num_experts_per_layer      = 256u;
    fp.num_kv_layers              = 10u;
    fp.num_mtp_kv_layers          = 13u;
    fp.num_deltanet_layers        = 30u;
    fp.hidden_size                = 2048u;
    fp.moe_intermediate_size      = 512u;
    fp.pinned_core_weights_bytes  = 1750ULL * MemoryPlanner::kMiB; // Dense + shared + audio + MTP (excl. host-mmap)
    fp.dense_q4_bytes             = 1150ULL * MemoryPlanner::kMiB; // Q4_KWT_L16 dense + MTP eligible for U6/I8 unpack
    fp.embed_tokens_bytes         = 250ULL * MemoryPlanner::kMiB;  // Q4_KWT_L16 embed_tokens (host mmap)
    fp.single_expert_slot_bytes   = 792576ULL;                     // ~0.756 MiB (aligned 256B Q2 expert)
    fp.routed_experts_bytes       = 7700ULL * MemoryPlanner::kMiB; // 10,240 Q2 experts (with L0 zero-skip)
    fp.dac_decoder_bytes          = dac_decoder_bytes;
    fp.has_audio_codec            = (dac_decoder_bytes > 0ULL);
    fp.per_slot_audio_codec_bytes = (dac_decoder_bytes > 0ULL) ? MemoryPlanner::kPerSlotDacStreamBytes : 0ULL;
    return fp;
}

ModelMemoryFootprint ModelMemoryFootprint::drama3_q4_studio_profile(uint64_t dac_decoder_bytes) noexcept {
    ModelMemoryFootprint fp = drama3_q2_profile(dac_decoder_bytes);
    fp.default_moe_codec         = OMOE_CODEC_Q4_KWT_L16;
    fp.embed_tokens_bytes        = 1000ULL * MemoryPlanner::kMiB;  // FP16 embed_tokens (host mmap)
    fp.pinned_core_weights_bytes = 2200ULL * MemoryPlanner::kMiB;  // Dense + audio + MTP (excl. host-mmap)
    fp.dense_q4_bytes            = 1150ULL * MemoryPlanner::kMiB;
    fp.single_expert_slot_bytes  = 1615872ULL;                     // ~1.54 MiB Q4 expert
    fp.routed_experts_bytes      = 15450ULL * MemoryPlanner::kMiB; // ~15.1 GiB Q4 routed experts
    return fp;
}

uint32_t MemoryPlanner::round_to_graph_bucket(uint32_t batch_size) noexcept {
    if (batch_size <= 1u) return 1u;
    if (batch_size <= 2u) return 2u;
    if (batch_size <= 4u) return 4u;
    return 8u;
}

uint64_t MemoryPlanner::estimate_dense_unpack_extra_bytes(
    const ModelMemoryFootprint& fp,
    DenseUnpackMode             mode
) noexcept {
    if (fp.dense_q4_bytes == 0ULL) return 0ULL;
    switch (mode) {
        case DenseUnpackMode::U4_b64:
            // Selective U4_b64 (DeltaNet in_proj + MTP) + U6_b256 (self_attn + shared_expert + gdn_out) vs Q4: ~+33% delta (~379 MiB covering all 40L backbone + 13L MTP)
            return (fp.dense_q4_bytes * 33ULL) / 100ULL;
        case DenseUnpackMode::U6_b256:
            // UINT6-asym-b256 (6.125 bpw) vs Q4_KWT_L16 (4.0625 bpw): ~+51..55% delta
            return (fp.dense_q4_bytes * 55ULL) / 100ULL;
        case DenseUnpackMode::I8_b256:
            // W8A8-b256 (8.0625 bpw) vs Q4_KWT_L16 (4.0625 bpw): ~+100% delta
            return fp.dense_q4_bytes;
        case DenseUnpackMode::None:
        default:
            return 0ULL;
    }
}

uint64_t MemoryPlanner::estimate_per_slot_state_bytes(
    const ModelMemoryFootprint& fp,
    uint32_t                    max_seq_len
) noexcept {
    const uint32_t seq_len = (max_seq_len > 0u) ? max_seq_len : fp.default_max_seq_len;
    constexpr uint32_t kPageSize = 16u;
    const uint32_t pages_per_seq = (seq_len + kPageSize - 1u) / kPageSize;
    const uint64_t total_kv_layers =
        static_cast<uint64_t>(fp.num_kv_layers) + static_cast<uint64_t>(fp.num_mtp_kv_layers);
    const uint64_t kv_bytes =
        total_kv_layers * pages_per_seq *
        2ULL * fp.num_kv_heads * kPageSize * fp.kv_head_dim * sizeof(uint16_t);
    const uint64_t ssm_bytes =
        static_cast<uint64_t>(fp.num_deltanet_layers) * fp.deltanet_v_heads *
        fp.deltanet_head_dim * fp.deltanet_head_dim * sizeof(uint16_t);
    const uint64_t conv_bytes =
        static_cast<uint64_t>(fp.num_deltanet_layers) * fp.deltanet_conv_dim * 3ULL * sizeof(float);
    const uint64_t dac_stream_bytes = (fp.per_slot_audio_codec_bytes > 0ULL)
        ? fp.per_slot_audio_codec_bytes
        : ((fp.dac_decoder_bytes > 0ULL) ? kPerSlotDacStreamBytes : 0ULL);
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
    p.embed_on_gpu             = false; // Phase 1: host-mmap embed_tokens (no dead GPU embed copy)
    p.fits_budget              = true;

    const uint64_t ref_total = (total_vram_bytes > 0ULL) ? total_vram_bytes : free_vram_bytes;
    const uint64_t reserve   = is_windows_wddm ? kWddmReserveBytes : kCudaContextReserveBytes;

    // Fix reserve cliff: when free_vram_bytes <= reserve, usable budget is strictly 0.
    uint64_t budget = (free_vram_bytes > reserve) ? (free_vram_bytes - reserve) : 0ULL;
    if (opts.vram_budget_mb > 0u) {
        const uint64_t user_cap = static_cast<uint64_t>(opts.vram_budget_mb) * kMiB;
        budget = std::min(budget, user_cap);
    } else if (is_windows_wddm && ref_total <= kSmallGpuThresholdBytes) {
        budget = std::min(budget, kTierHHardCapBytes);
    }
    p.vram_budget_bytes = budget;

    const orbiq_tier_t forced = static_cast<orbiq_tier_t>(opts.tier);
    const uint32_t user_batch = opts.max_batch_size;
    const uint64_t total_routed_experts =
        static_cast<uint64_t>(fp.effective_moe_layers()) * static_cast<uint64_t>(fp.num_experts_per_layer);
    const uint64_t table_entries =
        (total_routed_experts > 0ULL)
            ? static_cast<uint64_t>(fp.num_layers) * static_cast<uint64_t>(fp.num_experts_per_layer)
            : 0ULL;
    const uint64_t table_bytes = table_entries * 56ULL;

    const uint64_t per_slot_bytes = estimate_per_slot_state_bytes(fp, opts.max_seq_len);
    auto arena_for_batch = [per_slot_bytes](uint32_t B) noexcept -> uint64_t {
        return kBaseActivationArenaBytes + static_cast<uint64_t>(B) * per_slot_bytes;
    };

    const uint64_t extra_u4 = estimate_dense_unpack_extra_bytes(fp, DenseUnpackMode::U4_b64);
    const uint64_t extra_u6 = estimate_dense_unpack_extra_bytes(fp, DenseUnpackMode::U6_b256);
    const uint64_t extra_i8 = estimate_dense_unpack_extra_bytes(fp, DenseUnpackMode::I8_b256);
    auto extra_for = [&](DenseUnpackMode m) noexcept -> uint64_t {
        if (m == DenseUnpackMode::I8_b256) return extra_i8;
        if (m == DenseUnpackMode::U6_b256) return extra_u6;
        if (m == DenseUnpackMode::U4_b64)  return extra_u4;
        return 0ULL;
    };

    const uint64_t full_base =
        fp.pinned_core_weights_bytes + fp.dac_decoder_bytes + fp.routed_experts_bytes + table_bytes;

    auto populate_full_resident = [&](orbiq_tier_t tier, uint32_t B, DenseUnpackMode mode, bool fits) {
        p.tier                     = tier;
        p.all_experts_resident     = true;
        p.embed_on_gpu             = false;
        p.enable_cuda_graph        = (opts.disable_cuda_graph == 0u);
        p.max_batch_size           = std::max(1u, B);
        p.dense_unpack_mode        = mode;
        p.dense_unpack_extra_bytes = extra_for(mode);
        p.pinned_core_bytes        = fp.pinned_core_weights_bytes + fp.dac_decoder_bytes + p.dense_unpack_extra_bytes;
        p.kv_gdn_arena_bytes       = arena_for_batch(p.max_batch_size);
        p.expert_cache_bytes       = fp.routed_experts_bytes + table_bytes;
        p.lru_slot_count           = static_cast<uint32_t>(total_routed_experts);
        p.estimated_peak_vram_bytes = p.pinned_core_bytes + p.kv_gdn_arena_bytes + p.expert_cache_bytes;
        p.fits_budget              = fits;
    };

    auto try_pick_mode = [&](uint32_t B, DenseUnpackMode& out_mode) noexcept -> bool {
        for (DenseUnpackMode m : {DenseUnpackMode::I8_b256, DenseUnpackMode::U6_b256, DenseUnpackMode::None}) {
            if (m != DenseUnpackMode::None && fp.dense_q4_bytes == 0ULL) continue;
            if (full_base + extra_for(m) + arena_for_batch(B) <= budget) {
                out_mode = m;
                return true;
            }
        }
        return false;
    };

    auto plan_tier_s = [&](bool is_forced) -> bool {
        if (!is_forced && ref_total < 20ULL * kGiB) return false;
        if (user_batch > 0u) {
            const uint32_t b = round_to_graph_bucket(user_batch);
            DenseUnpackMode m = DenseUnpackMode::None;
            if (try_pick_mode(b, m)) {
                populate_full_resident(ORBIQ_TIER_S, b, m, true);
                return true;
            }
            if (is_forced) {
                populate_full_resident(ORBIQ_TIER_S, b, DenseUnpackMode::None, false);
                return true;
            }
            return false;
        }
        const uint32_t candidates_auto[]   = {8u, 4u};
        const uint32_t candidates_forced[] = {8u, 4u, 2u, 1u};
        const uint32_t* cands = is_forced ? candidates_forced : candidates_auto;
        const size_t    ncand = is_forced ? 4u : 2u;
        for (size_t i = 0u; i < ncand; ++i) {
            DenseUnpackMode m = DenseUnpackMode::None;
            if (try_pick_mode(cands[i], m)) {
                populate_full_resident(ORBIQ_TIER_S, cands[i], m, true);
                return true;
            }
        }
        if (is_forced) {
            populate_full_resident(ORBIQ_TIER_S, 1u, DenseUnpackMode::None, false);
            return true;
        }
        return false;
    };

    auto plan_tier_m = [&](bool is_forced) -> bool {
        if (user_batch > 0u) {
            const uint32_t b = round_to_graph_bucket(user_batch);
            DenseUnpackMode m = DenseUnpackMode::None;
            if (try_pick_mode(b, m)) {
                populate_full_resident(ORBIQ_TIER_M, b, m, true);
                return true;
            }
            if (is_forced) {
                populate_full_resident(ORBIQ_TIER_M, b, DenseUnpackMode::None, false);
                return true;
            }
            return false;
        }
        // Auto precedence (12-16 GB): prefer fast unpacked U6/I8 at B=2 over slow Q4 LUT at B=4.
        struct Cand { uint32_t b; DenseUnpackMode m; };
        constexpr Cand kOrder[] = {
            {4u, DenseUnpackMode::I8_b256},
            {4u, DenseUnpackMode::U6_b256},
            {2u, DenseUnpackMode::I8_b256},
            {2u, DenseUnpackMode::U6_b256},
            {4u, DenseUnpackMode::None},
            {2u, DenseUnpackMode::None},
            {1u, DenseUnpackMode::I8_b256},
            {1u, DenseUnpackMode::U6_b256},
            {1u, DenseUnpackMode::None},
        };
        for (const auto& c : kOrder) {
            if (c.m != DenseUnpackMode::None && fp.dense_q4_bytes == 0ULL) continue;
            if (full_base + extra_for(c.m) + arena_for_batch(c.b) <= budget) {
                populate_full_resident(ORBIQ_TIER_M, c.b, c.m, true);
                return true;
            }
        }
        if (is_forced) {
            populate_full_resident(ORBIQ_TIER_M, 1u, DenseUnpackMode::None, false);
            return true;
        }
        return false;
    };

    bool planned = false;
    if (forced == ORBIQ_TIER_S) {
        planned = plan_tier_s(true);
    } else if (forced == ORBIQ_TIER_M) {
        planned = plan_tier_m(true);
    } else if (forced == ORBIQ_TIER_AUTO) {
        planned = plan_tier_s(false);
        if (!planned) planned = plan_tier_m(false);
    }

    if (!planned) {
        p.tier                 = ORBIQ_TIER_H;
        p.all_experts_resident = false;
        p.embed_on_gpu         = false;
        p.enable_cuda_graph    = false;
        p.max_batch_size       = (user_batch > 0u) ? std::min(user_batch, 2u) : 1u;
        p.kv_gdn_arena_bytes   = arena_for_batch(p.max_batch_size);

        const uint64_t slot_sz = std::max<uint64_t>(fp.single_expert_slot_bytes, 1ULL);
        const uint64_t base_fixed =
            fp.pinned_core_weights_bytes + fp.dac_decoder_bytes +
            p.kv_gdn_arena_bytes + table_bytes + kTierHSafetyMarginBytes;

        // Prefer U4_b64 dense unpack on Tier H (+23% budget vs Q4, ~+331 MiB VRAM saved vs full U6_b256)
        // when budget still leaves >= 64 expert cache slots.
        const uint64_t min_u4_slots = std::min<uint64_t>(64ULL, total_routed_experts);
        if (fp.dense_q4_bytes > 0ULL &&
            budget >= base_fixed + extra_u4 + min_u4_slots * slot_sz) {
            p.dense_unpack_mode        = DenseUnpackMode::U4_b64;
            p.dense_unpack_extra_bytes = extra_u4;
        } else {
            p.dense_unpack_mode        = DenseUnpackMode::None;
            p.dense_unpack_extra_bytes = 0ULL;
        }

        p.pinned_core_bytes =
            fp.pinned_core_weights_bytes + fp.dac_decoder_bytes + p.dense_unpack_extra_bytes;
        const uint64_t fixed_bytes =
            p.pinned_core_bytes + p.kv_gdn_arena_bytes + table_bytes + kTierHSafetyMarginBytes;
        const uint64_t avail_for_lru = (budget > fixed_bytes) ? (budget - fixed_bytes) : 0ULL;
        const uint64_t raw_slots     = avail_for_lru / slot_sz;
        p.lru_slot_count             = static_cast<uint32_t>(std::min(raw_slots, total_routed_experts));
        p.expert_cache_bytes         = static_cast<uint64_t>(p.lru_slot_count) * slot_sz + table_bytes;
        p.estimated_peak_vram_bytes  = p.pinned_core_bytes + p.kv_gdn_arena_bytes + p.expert_cache_bytes;

        const uint64_t min_required_slots = std::min<uint64_t>(8ULL, total_routed_experts);
        p.fits_budget = (budget > 0ULL) &&
                        (p.estimated_peak_vram_bytes <= budget) &&
                        (static_cast<uint64_t>(p.lru_slot_count) >= min_required_slots);
    }

    std::ostringstream oss;
    oss << tier_name(p.tier)
        << " | budget=" << format_mib(p.vram_budget_bytes)
        << " | peak_est=" << format_mib(p.estimated_peak_vram_bytes)
        << " | B=" << p.max_batch_size
        << " | dense=" << unpack_name(p.dense_unpack_mode)
        << " | embed_gpu=" << (p.embed_on_gpu ? "yes" : "no")
        << " | graph=" << (p.enable_cuda_graph ? "on" : "off")
        << " | lru_slots=" << p.lru_slot_count
        << " | fits=" << (p.fits_budget ? "yes" : "no");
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
