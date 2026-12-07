#ifndef ORBIQ_MODELS_MODEL_REGISTRY_H
#define ORBIQ_MODELS_MODEL_REGISTRY_H

#include "core/json_reader.h"
#include "format/omoe_reader.h"
#include "models/model_runner.h"
#include "orbiq/engine.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace orbiq::models {

enum class LayerMixerType : uint8_t {
    FullAttention = 0,
    DeltaNet      = 1,
    DenseMlp      = 2,
    SparseMoE     = 3,
};

// Describes routed MoE expert tensor naming templates and non-uniform dense/MoE layer placement.
struct ExpertNamingSpec {
    // Prefix template supporting `{layer}` and `{expert}` placeholders.
    // Default matches Fish Drama-3: `layers.{layer}.mlp.experts.{expert}.`
    std::string tensor_prefix_template = "layers.{layer}.mlp.experts.{expert}.";
    std::string gate_proj_name         = "gate_proj";
    std::string up_proj_name           = "up_proj";
    std::string down_proj_name         = "down_proj";
    std::string tensor_suffix          = ""; // e.g. "" or ".weight"

    // Non-uniform MoE layer schedule:
    //   1. If `layer_has_moe` is non-empty, `layer_idx < layer_has_moe.size() && layer_has_moe[layer_idx] != 0`.
    //   2. Otherwise, layer is MoE iff `layer_idx >= first_moe_layer` and
    //      `((layer_idx - first_moe_layer) % std::max(1u, moe_layer_step)) == 0`.
    uint32_t             first_moe_layer = 0u;
    uint32_t             moe_layer_step  = 1u;
    std::vector<uint8_t> layer_has_moe;

    bool is_moe_layer(uint32_t layer_idx) const noexcept;
    std::string format_prefix(uint32_t layer_idx, uint32_t expert_idx) const;
    std::string format_tensor_name(
        uint32_t         layer_idx,
        uint32_t         expert_idx,
        std::string_view proj_name
    ) const;

    static ExpertNamingSpec drama3();
    static ExpertNamingSpec huggingface_gate_up_down();
    static ExpertNamingSpec mixtral_w1_w2_w3();
};

// Resolved layer topology and KV/DeltaNet/audio state parameters for one model instance.
struct LayerTopologySpec {
    uint32_t                    num_layers                 = 0u;
    uint32_t                    num_moe_layers             = 0u;
    uint32_t                    num_experts_per_layer      = 0u;
    uint32_t                    hidden_size                = 0u;
    uint32_t                    moe_intermediate_size      = 0u;
    uint32_t                    num_kv_layers              = 0u;
    uint32_t                    num_mtp_kv_layers          = 0u;
    uint32_t                    num_kv_heads               = 0u;
    uint32_t                    kv_head_dim                = 0u;
    uint32_t                    num_deltanet_layers        = 0u;
    uint32_t                    deltanet_v_heads           = 0u;
    uint32_t                    deltanet_head_dim          = 0u;
    uint32_t                    deltanet_conv_dim          = 0u;
    uint32_t                    default_max_seq_len        = 2048u;
    uint64_t                    per_slot_audio_codec_bytes = 0ULL;
    bool                        has_audio_codec            = false;
    std::vector<LayerMixerType> attention_mixers;
    ExpertNamingSpec            expert_naming{};
};

// Pluggable descriptor defining a model architecture's identity, tensor naming,
// mixer topology rules, capabilities, and runner factory.
struct ModelArchitectureDescriptor {
    using TopologyResolverFn = std::function<LayerTopologySpec(
        const ModelArchitectureDescriptor& desc,
        const format::OmoeReader&          reader,
        const core::JsonValue*             config_json,
        uint64_t                           audio_codec_vram_bytes
    )>;
    using HostMmapPredicateFn = std::function<bool(const format::OmoeTensorView& tv)>;
    using RunnerFactoryFn     = std::function<std::unique_ptr<IModelRunner>()>;

    std::string              canonical_name;
    std::vector<std::string> aliases;
    ModelCapabilities        capabilities{};
    ExpertNamingSpec         expert_naming{};

    // Architectural defaults (overridden per instance by `config.json` and `.omoe` metadata).
    uint32_t default_num_layers                 = 0u;
    uint32_t default_num_experts                = 0u;
    uint32_t default_hidden_size                = 0u;
    uint32_t default_moe_intermediate_size      = 0u;
    uint32_t default_num_kv_heads               = 0u;
    uint32_t default_kv_head_dim                = 0u;
    uint32_t default_deltanet_v_heads           = 0u;
    uint32_t default_deltanet_head_dim          = 0u;
    uint32_t default_deltanet_conv_dim          = 0u;
    uint32_t default_max_seq_len                = 2048u;
    uint32_t deltanet_period                    = 0u; // 0 = pure FullAttention; 4 = 3:1 GDN:FullAttn
    uint32_t full_attn_phase_offset             = 3u; // (L % deltanet_period) == offset => FullAttn
    uint64_t default_per_slot_audio_codec_bytes = 0ULL;

    std::vector<std::string> embed_tensor_names = {
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
    };
    std::vector<std::string> mtp_layer_prefixes;

    TopologyResolverFn  topology_resolver;
    HostMmapPredicateFn is_host_mmap_tensor;
    RunnerFactoryFn     create_runner;
};

// Thread-safe singleton registry of pluggable model architectures.
class ModelArchitectureRegistry {
public:
    static ModelArchitectureRegistry& instance();

    ModelArchitectureRegistry(const ModelArchitectureRegistry&) = delete;
    ModelArchitectureRegistry& operator=(const ModelArchitectureRegistry&) = delete;

    // Registers a new architecture descriptor (names/aliases matched case-insensitively).
    // Returns `ORBIQ_ERR_INVALID_ARG` on empty name or duplicate name/alias unless `allow_overwrite` is true.
    orbiq_status_t register_architecture(
        ModelArchitectureDescriptor desc,
        bool                        allow_overwrite = false,
        std::string*                err_out         = nullptr
    );

    // Attaches or updates the runner factory on an already-registered architecture.
    orbiq_status_t attach_runner_factory(
        std::string_view                           name_or_alias,
        ModelArchitectureDescriptor::RunnerFactoryFn factory,
        std::string*                               err_out = nullptr
    );

    // Removes an architecture by canonical name or alias. Returns true if found and removed.
    bool unregister_architecture(std::string_view name_or_alias) noexcept;

    std::optional<ModelArchitectureDescriptor> find(std::string_view name_or_alias) const;
    bool contains(std::string_view name_or_alias) const;
    std::vector<std::string> registered_names() const;

    // Instantiates an `IModelRunner` for `name_or_alias`; returns `ORBIQ_ERR_UNSUPPORTED` if unknown
    // or if no runner factory is attached.
    orbiq_status_t create_runner(
        std::string_view               name_or_alias,
        std::unique_ptr<IModelRunner>& out_runner,
        std::string*                   err_out = nullptr
    ) const;

private:
    ModelArchitectureRegistry();

    static std::string normalize_key(std::string_view name);
    std::string        format_supported_list_locked() const;
    void               erase_entry_locked(size_t idx) noexcept;

    mutable std::mutex                      mu_;
    std::vector<ModelArchitectureDescriptor> descriptors_;
    std::unordered_map<std::string, size_t> name_index_;
};

// RAII helper for registering temporary/mock architectures in unit tests.
class ScopedArchitectureRegistration {
public:
    ScopedArchitectureRegistration() = default;
    ~ScopedArchitectureRegistration() noexcept;

    ScopedArchitectureRegistration(const ScopedArchitectureRegistration&) = delete;
    ScopedArchitectureRegistration& operator=(const ScopedArchitectureRegistration&) = delete;

    orbiq_status_t register_arch(
        ModelArchitectureDescriptor desc,
        std::string*                err_out = nullptr
    );
    void reset() noexcept;

private:
    std::string canonical_name_;
};

// Builds the built-in Fish Drama-3 (`FishOmniModel` / `drama3`) architecture descriptor.
ModelArchitectureDescriptor make_fish_omni_descriptor();

// Detects the model architecture name from `.omoe` `model_metadata` or `config.json`.
// Optionally outputs parsed `config.json` DOM when `config_json_path` is non-empty.
orbiq_status_t detect_model_architecture(
    const format::OmoeReader& reader,
    const std::string&        config_json_path,
    std::string&              out_arch,
    core::JsonValue*          out_config_json = nullptr,
    std::string*              err_out         = nullptr
);

// Resolves layer mixer topology using `desc` (may be null), `.omoe` metadata, and optional `config.json`.
LayerTopologySpec resolve_layer_topology(
    const ModelArchitectureDescriptor* desc,
    const format::OmoeReader&          reader,
    const core::JsonValue*             config_json,
    uint64_t                           audio_codec_vram_bytes
);

} // namespace orbiq::models

#endif // ORBIQ_MODELS_MODEL_REGISTRY_H
