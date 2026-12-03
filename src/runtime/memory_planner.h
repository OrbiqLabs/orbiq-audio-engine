#ifndef ORBIQ_RUNTIME_MEMORY_PLANNER_H
#define ORBIQ_RUNTIME_MEMORY_PLANNER_H

#include "format/omoe_reader.h"
#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"

#include <cstdint>
#include <string>

namespace orbiq::runtime {

// Summarizes weight & architecture memory requirements of an `.omoe` v1 bundle.
struct ModelMemoryFootprint {
    uint64_t        routed_experts_bytes      = 0ULL; // Total bytes of all routed MoE experts
    uint64_t        single_expert_slot_bytes  = 0ULL; // Aligned GPU slab stride for 1 tiled expert
    uint64_t        pinned_core_weights_bytes = 0ULL; // Non-MoE resident core (excl. embed_tokens)
    uint64_t        embed_tokens_bytes        = 0ULL; // embed_tokens (host on Tier H, GPU on Tier S/M)
    uint64_t        dac_decoder_bytes         = 0ULL; // Decoder-only FP16 DAC + stream state (~480 MiB)
    uint32_t        num_layers                = 40u;
    uint32_t        num_experts_per_layer     = 256u;
    uint32_t        num_kv_layers             = 10u;
    uint32_t        num_kv_heads              = 2u;
    uint32_t        kv_head_dim               = 256u;
    uint32_t        num_deltanet_layers       = 30u;
    uint32_t        deltanet_v_heads          = 32u;
    uint32_t        deltanet_head_dim         = 128u;
    uint32_t        deltanet_conv_dim         = 8192u;
    uint32_t        default_max_seq_len       = 2048u;
    uint32_t        hidden_size               = 2048u;
    uint32_t        moe_intermediate_size     = 512u;
    omoe_codec_id_t default_moe_codec         = OMOE_CODEC_Q2_KWT_ALU_F12;

    // Inspect an open `.omoe` v1 container to compute exact byte footprints.
    static ModelMemoryFootprint analyze(
        const format::OmoeReader& reader,
        uint64_t                  dac_decoder_bytes
    );

    // Reference profiles for deterministic planner simulation & unit testing.
    static ModelMemoryFootprint drama3_q2_profile(uint64_t dac_decoder_bytes = 480ULL * 1024ULL * 1024ULL) noexcept;
    static ModelMemoryFootprint drama3_q4_studio_profile(uint64_t dac_decoder_bytes = 480ULL * 1024ULL * 1024ULL) noexcept;
};

// Concrete runtime execution tier and VRAM partition plan computed at engine startup.
struct TierPlan {
    orbiq_tier_t tier                      = ORBIQ_TIER_H;
    uint32_t     max_batch_size            = 1u;
    bool         embed_on_gpu              = false;
    bool         all_experts_resident      = false;
    bool         enable_cuda_graph         = false;
    bool         enable_uva_zero_copy      = false;
    uint32_t     lru_slot_count            = 0u;
    uint64_t     single_expert_slot_bytes  = 0ULL;
    uint64_t     vram_budget_bytes         = 0ULL;
    uint64_t     pinned_core_bytes         = 0ULL;
    uint64_t     kv_gdn_arena_bytes        = 0ULL;
    uint64_t     expert_cache_bytes        = 0ULL;
    uint64_t     estimated_peak_vram_bytes = 0ULL;
    std::string  summary;
};

// Selects Tier S (24 GB+ full-resident + CUDA Graph), Tier M (12-16 GB full-resident +
// CUDA Graph preserved via batch cap 2-4), or Tier H (6-10 GB pinned core + GPU Expert
// LRU Cache <= 4,900 MiB on Windows WDDM RTX 2060).
class MemoryPlanner {
public:
    static constexpr uint64_t kMiB                      = 1024ULL * 1024ULL;
    static constexpr uint64_t kGiB                      = 1024ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kWddmReserveBytes         = 700ULL * kMiB;
    static constexpr uint64_t kTierHHardCapBytes        = 4900ULL * kMiB;
    static constexpr uint64_t kSmallGpuThresholdBytes   = 6656ULL * kMiB; // <= 6.5 GiB physical
    static constexpr uint64_t kCudaContextReserveBytes  = 300ULL * kMiB;
    static constexpr uint64_t kBaseActivationArenaBytes = 96ULL * kMiB;   // Activations + ops/MTP scratch
    static constexpr uint64_t kPerSlotDacStreamBytes    = 17ULL * kMiB;   // DacStreamState (~16.51 MiB)
    static constexpr uint64_t kTierHSafetyMarginBytes   = 64ULL * kMiB;   // Fragmentation headroom below cap

    static uint64_t estimate_per_slot_state_bytes(
        const ModelMemoryFootprint& fp,
        uint32_t                    max_seq_len = 0u
    ) noexcept;

    static TierPlan plan(
        const format::OmoeReader&   reader,
        uint64_t                    dac_decoder_bytes,
        uint64_t                    free_vram_bytes,
        const orbiq_open_options_t& opts,
        uint64_t                    total_vram_bytes = 0ULL,
        bool                        is_windows_wddm  =
#if defined(_WIN32)
            true
#else
            false
#endif
    );

    static TierPlan plan_from_footprint(
        const ModelMemoryFootprint& fp,
        uint64_t                    free_vram_bytes,
        const orbiq_open_options_t& opts,
        uint64_t                    total_vram_bytes = 0ULL,
        bool                        is_windows_wddm  =
#if defined(_WIN32)
            true
#else
            false
#endif
    );

    static uint64_t query_process_ram_bytes() noexcept;
    static uint32_t round_to_graph_bucket(uint32_t batch_size) noexcept;
};

} // namespace orbiq::runtime

#endif // ORBIQ_RUNTIME_MEMORY_PLANNER_H
