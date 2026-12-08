#ifndef ORBIQ_RUNTIME_MEMORY_PLANNER_H
#define ORBIQ_RUNTIME_MEMORY_PLANNER_H

#include "format/omoe_reader.h"
#include "models/model_registry.h"
#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"

#include <algorithm>
#include <cstdint>
#include <string>

namespace orbiq::runtime {

enum class DenseUnpackMode : uint8_t {
    None    = 0,
    U6_b256 = 1, // Compact UINT6-asym-b256 (6.125 bpw, 31.75 dB SQNR)
    I8_b256 = 2, // Lossless W8A8-b256 (8.06 bpw, 43.15 dB SQNR)
    U4_b64  = 3, // Zero-LUT DP4A UINT4-asym-b64 (4.50 bpw, +12% vs Q4_KWT_L16)
};

// Summarizes weight & architecture memory requirements of an `.omoe` v1 bundle.
struct ModelMemoryFootprint {
    static constexpr uint32_t kAllLayersMoE = 0xFFFFFFFFu;

    uint64_t        routed_experts_bytes       = 0ULL; // Total bytes of all routed MoE experts
    uint64_t        single_expert_slot_bytes   = 0ULL; // Aligned GPU slab stride for 1 tiled expert
    uint64_t        pinned_core_weights_bytes  = 0ULL; // Non-MoE GPU-resident core (excl. host-mmap tensors)
    uint64_t        dense_q4_bytes             = 0ULL; // Q4_KWT_L16 dense + MTP bytes eligible for U6/I8 unpack
    uint64_t        embed_tokens_bytes         = 0ULL; // embed_tokens (host mmap in Phase 1)
    uint64_t        dac_decoder_bytes          = 0ULL; // Decoder-only FP16 audio codec VRAM footprint
    uint64_t        per_slot_audio_codec_bytes = 0ULL; // Per-slot audio stream state (0 if no audio codec)
    uint32_t        num_layers                 = 40u;
    uint32_t        num_moe_layers             = kAllLayersMoE; // kAllLayersMoE => num_layers
    uint32_t        num_experts_per_layer      = 256u;
    uint32_t        num_kv_layers              = 10u;
    uint32_t        num_mtp_kv_layers          = 0u;   // Additional Codebook-MTP KV layers (13 on Drama-3)
    uint32_t        num_kv_heads               = 2u;
    uint32_t        kv_head_dim                = 256u;
    uint32_t        num_deltanet_layers        = 30u;
    uint32_t        deltanet_v_heads           = 32u;
    uint32_t        deltanet_head_dim          = 128u;
    uint32_t        deltanet_conv_dim          = 8192u;
    uint32_t        default_max_seq_len        = 2048u;
    uint32_t        hidden_size                = 2048u;
    uint32_t        moe_intermediate_size      = 512u;
    omoe_codec_id_t default_moe_codec          = OMOE_CODEC_Q2_IHT_F12;
    bool            has_audio_codec            = false;

    uint32_t effective_moe_layers() const noexcept {
        return (num_moe_layers == kAllLayersMoE)
            ? num_layers
            : std::min(num_moe_layers, num_layers);
    }

    // Inspect an open `.omoe` v1 container using `ModelArchitectureRegistry` topology rules.
    static ModelMemoryFootprint analyze(
        const format::OmoeReader& reader,
        uint64_t                  dac_decoder_bytes
    );

    // Inspect an open `.omoe` v1 container with an explicit resolved topology & optional descriptor.
    static ModelMemoryFootprint analyze(
        const format::OmoeReader&                  reader,
        uint64_t                                   dac_decoder_bytes,
        const models::LayerTopologySpec&           topology,
        const models::ModelArchitectureDescriptor* arch_desc = nullptr
    );

    // Inspect an open `.omoe` v1 container together with an optional companion `config.json`.
    static ModelMemoryFootprint analyze_bundle(
        const format::OmoeReader& reader,
        uint64_t                  dac_decoder_bytes,
        const std::string&        config_json_path
    );

    // Reference profiles for deterministic planner simulation & unit testing.
    static ModelMemoryFootprint drama3_q2_profile(uint64_t dac_decoder_bytes = 480ULL * 1024ULL * 1024ULL) noexcept;
    static ModelMemoryFootprint drama3_q4_studio_profile(uint64_t dac_decoder_bytes = 480ULL * 1024ULL * 1024ULL) noexcept;
};

// Concrete runtime execution tier and VRAM partition plan computed at engine startup.
struct TierPlan {
    orbiq_tier_t    tier                      = ORBIQ_TIER_H;
    uint32_t        max_batch_size            = 1u;
    bool            embed_on_gpu              = false;
    bool            all_experts_resident      = false;
    bool            enable_cuda_graph         = false;
    bool            enable_uva_zero_copy      = false;
    bool            fits_budget               = true;
    DenseUnpackMode dense_unpack_mode         = DenseUnpackMode::None;
    uint64_t        dense_unpack_extra_bytes  = 0ULL;
    uint32_t        lru_slot_count            = 0u;
    uint64_t        single_expert_slot_bytes  = 0ULL;
    uint64_t        vram_budget_bytes         = 0ULL;
    uint64_t        pinned_core_bytes         = 0ULL;
    uint64_t        kv_gdn_arena_bytes        = 0ULL;
    uint64_t        expert_cache_bytes        = 0ULL;
    uint64_t        estimated_peak_vram_bytes = 0ULL;
    std::string     summary;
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
    static constexpr uint64_t kBaseActivationArenaBytes = 112ULL * kMiB;  // Activations + ops/MTP scratch + 16 MiB sem_head
    static constexpr uint64_t kPerSlotDacStreamBytes    = 17ULL * kMiB;   // DacStreamState (~16.51 MiB)
    static constexpr uint64_t kTierHSafetyMarginBytes   = 64ULL * kMiB;   // Fragmentation headroom below cap

    static uint64_t estimate_dense_unpack_extra_bytes(
        const ModelMemoryFootprint& fp,
        DenseUnpackMode             mode
    ) noexcept;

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
