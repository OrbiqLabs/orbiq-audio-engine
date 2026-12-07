#include "models/model_registry.h"

#include "models/model_bundle_resolver.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <unordered_set>

namespace orbiq::models {
namespace {

constexpr uint64_t kDrama3PerSlotDacBytes = 17ULL * 1024ULL * 1024ULL;

void set_err(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

std::string replace_placeholder(std::string s, std::string_view token, std::string_view value) {
    size_t pos = 0u;
    while ((pos = s.find(token, pos)) != std::string::npos) {
        s.replace(pos, token.size(), value);
        pos += value.size();
    }
    return s;
}

bool read_utf8_text_file(const std::string& path_utf8, std::string& out) {
    std::ifstream ifs(ModelBundleResolver::utf8_to_path(path_utf8), std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return ifs.good() || ifs.eof();
}

bool fish_omni_is_host_mmap_tensor(const format::OmoeTensorView& tv) noexcept {
    const std::string_view name = tv.name;
    if (name == "lm_head.weight" || ends_with(name, ".lm_head.weight")) return true;
    if (name.find("codebook_embeddings") != std::string_view::npos) return true;
    if (name.find("audio_decoder_mtp_shared.layers.") != std::string_view::npos &&
        name.find("semantic_embedding") != std::string_view::npos) {
        return true;
    }
    if (name == "audio_decoder_mtp.layers.0.codebook_embedding.weight") return true;
    return false;
}

uint32_t count_mtp_kv_layers(
    const format::OmoeReader&       reader,
    const std::vector<std::string>& prefixes
) {
    if (!reader.is_open() || prefixes.empty()) return 0u;
    std::unordered_set<std::string> keys;
    for (const auto& tv : reader.tensors()) {
        for (const auto& pfx : prefixes) {
            if (tv.name.size() > pfx.size() && tv.name.compare(0u, pfx.size(), pfx) == 0) {
                const size_t dot = tv.name.find('.', pfx.size());
                if (dot != std::string::npos) {
                    keys.insert(tv.name.substr(0u, dot));
                }
            }
        }
    }
    return static_cast<uint32_t>(keys.size());
}

const core::JsonValue* find_first(const core::JsonValue& obj, std::initializer_list<std::string_view> keys) {
    if (!obj.is_object()) return nullptr;
    for (std::string_view k : keys) {
        if (const auto* v = obj.find(k)) return v;
    }
    return nullptr;
}

void apply_metadata_object(
    const core::JsonValue& obj,
    LayerTopologySpec&     topo,
    bool&                  explicit_mixers,
    bool&                  has_explicit_conv_dim
) {
    if (!obj.is_object()) return;

    if (const auto* v = find_first(obj, {"num_layers", "num_hidden_layers"})) {
        topo.num_layers = static_cast<uint32_t>(v->as_uint64(topo.num_layers));
    }
    if (const auto* v = find_first(obj, {"num_experts", "n_routed_experts"})) {
        topo.num_experts_per_layer = static_cast<uint32_t>(v->as_uint64(topo.num_experts_per_layer));
    }
    if (const auto* v = obj.find("hidden_size")) {
        topo.hidden_size = static_cast<uint32_t>(v->as_uint64(topo.hidden_size));
    }
    if (const auto* v = obj.find("moe_intermediate_size")) {
        topo.moe_intermediate_size = static_cast<uint32_t>(v->as_uint64(topo.moe_intermediate_size));
    }
    if (const auto* v = find_first(obj, {"num_key_value_heads", "num_kv_heads"})) {
        topo.num_kv_heads = static_cast<uint32_t>(v->as_uint64(topo.num_kv_heads));
    }
    if (const auto* v = find_first(obj, {"head_dim", "kv_head_dim"})) {
        topo.kv_head_dim = static_cast<uint32_t>(v->as_uint64(topo.kv_head_dim));
    } else if (topo.kv_head_dim == 0u && topo.hidden_size > 0u) {
        if (const auto* nah = obj.find("num_attention_heads")) {
            const uint32_t n_heads = static_cast<uint32_t>(nah->as_uint64(0ULL));
            if (n_heads > 0u) topo.kv_head_dim = topo.hidden_size / n_heads;
        }
    }

    bool gdn_dims_updated = false;
    uint32_t gdn_k_heads = 0u;
    uint32_t gdn_k_dim   = 0u;
    if (const auto* v = obj.find("linear_num_key_heads")) {
        gdn_k_heads = static_cast<uint32_t>(v->as_uint64(0ULL));
        gdn_dims_updated = true;
    }
    if (const auto* v = obj.find("linear_key_head_dim")) {
        gdn_k_dim = static_cast<uint32_t>(v->as_uint64(0ULL));
        gdn_dims_updated = true;
    }
    if (const auto* v = find_first(obj, {"linear_num_value_heads", "deltanet_v_heads"})) {
        topo.deltanet_v_heads = static_cast<uint32_t>(v->as_uint64(topo.deltanet_v_heads));
        gdn_dims_updated = true;
    }
    if (const auto* v = find_first(obj, {"linear_value_head_dim", "deltanet_head_dim"})) {
        topo.deltanet_head_dim = static_cast<uint32_t>(v->as_uint64(topo.deltanet_head_dim));
        gdn_dims_updated = true;
    }
    if (const auto* v = obj.find("deltanet_conv_dim")) {
        topo.deltanet_conv_dim = static_cast<uint32_t>(v->as_uint64(topo.deltanet_conv_dim));
        has_explicit_conv_dim = true;
    } else if (gdn_dims_updated && !has_explicit_conv_dim && gdn_k_heads > 0u && gdn_k_dim > 0u &&
               topo.deltanet_v_heads > 0u && topo.deltanet_head_dim > 0u) {
        topo.deltanet_conv_dim = 2u * gdn_k_heads * gdn_k_dim +
                                 topo.deltanet_v_heads * topo.deltanet_head_dim;
    }

    if (const auto* v = find_first(obj, {"default_max_seq_len", "max_seq_len"})) {
        const uint32_t msl = static_cast<uint32_t>(v->as_uint64(topo.default_max_seq_len));
        if (msl > 0u) topo.default_max_seq_len = msl;
    }
    if (const auto* v = find_first(obj, {"first_k_dense_replace", "first_moe_layer"})) {
        topo.expert_naming.first_moe_layer = static_cast<uint32_t>(v->as_uint64(topo.expert_naming.first_moe_layer));
    }
    if (const auto* v = find_first(obj, {"moe_layer_freq", "moe_layer_step"})) {
        const uint32_t step = static_cast<uint32_t>(v->as_uint64(topo.expert_naming.moe_layer_step));
        if (step > 0u) topo.expert_naming.moe_layer_step = step;
    }

    if (const auto* lts = obj.find("layer_types"); lts && lts->is_array() && !lts->as_array().empty()) {
        topo.attention_mixers.clear();
        topo.attention_mixers.reserve(lts->as_array().size());
        for (const auto& item : lts->as_array()) {
            const std::string_view sv = item.as_string();
            topo.attention_mixers.push_back(
                (sv == "full_attention" || sv == "attention")
                    ? LayerMixerType::FullAttention
                    : LayerMixerType::DeltaNet);
        }
        explicit_mixers = true;
    }
}

} // namespace

// =============================================================================
// ExpertNamingSpec
// =============================================================================

bool ExpertNamingSpec::is_moe_layer(uint32_t layer_idx) const noexcept {
    if (!layer_has_moe.empty()) {
        return layer_idx < layer_has_moe.size() && layer_has_moe[layer_idx] != 0u;
    }
    if (layer_idx < first_moe_layer) return false;
    const uint32_t step = (moe_layer_step > 0u) ? moe_layer_step : 1u;
    return ((layer_idx - first_moe_layer) % step) == 0u;
}

std::string ExpertNamingSpec::format_prefix(uint32_t layer_idx, uint32_t expert_idx) const {
    const std::string l_str = std::to_string(layer_idx);
    const std::string e_str = std::to_string(expert_idx);
    if (tensor_prefix_template.find("{layer}") != std::string::npos ||
        tensor_prefix_template.find("{expert}") != std::string::npos) {
        std::string out = replace_placeholder(tensor_prefix_template, "{layer}", l_str);
        return replace_placeholder(std::move(out), "{expert}", e_str);
    }
    return tensor_prefix_template + l_str + ".mlp.experts." + e_str + ".";
}

std::string ExpertNamingSpec::format_tensor_name(
    uint32_t         layer_idx,
    uint32_t         expert_idx,
    std::string_view proj_name
) const {
    std::string out = format_prefix(layer_idx, expert_idx);
    out.append(proj_name.data(), proj_name.size());
    out += tensor_suffix;
    return out;
}

ExpertNamingSpec ExpertNamingSpec::drama3() {
    return ExpertNamingSpec{};
}

ExpertNamingSpec ExpertNamingSpec::huggingface_gate_up_down() {
    ExpertNamingSpec s{};
    s.tensor_prefix_template = "model.layers.{layer}.mlp.experts.{expert}.";
    s.gate_proj_name         = "gate_proj";
    s.up_proj_name           = "up_proj";
    s.down_proj_name         = "down_proj";
    s.tensor_suffix          = ".weight";
    return s;
}

ExpertNamingSpec ExpertNamingSpec::mixtral_w1_w2_w3() {
    ExpertNamingSpec s{};
    s.tensor_prefix_template = "model.layers.{layer}.block_sparse_moe.experts.{expert}.";
    s.gate_proj_name         = "w1";
    s.up_proj_name           = "w3";
    s.down_proj_name         = "w2";
    s.tensor_suffix          = ".weight";
    return s;
}

// =============================================================================
// Built-in FishOmniModel (Drama-3) Descriptor
// =============================================================================

ModelArchitectureDescriptor make_fish_omni_descriptor() {
    ModelArchitectureDescriptor desc{};
    desc.canonical_name                    = "FishOmniModel";
    desc.aliases                           = {"drama3", "drama-3", "fish_omni", "fish_omni_model"};
    desc.capabilities.supports_tts         = true;
    desc.capabilities.supports_text_generation = false;
    desc.capabilities.supports_voice_cloning   = true;
    desc.capabilities.native_sample_rate       = 44100u;
    desc.expert_naming                     = ExpertNamingSpec::drama3();
    desc.default_num_layers                = 40u;
    desc.default_num_experts               = 256u;
    desc.default_hidden_size               = 2048u;
    desc.default_moe_intermediate_size     = 512u;
    desc.default_num_kv_heads              = 2u;
    desc.default_kv_head_dim               = 256u;
    desc.default_deltanet_v_heads          = 32u;
    desc.default_deltanet_head_dim         = 128u;
    desc.default_deltanet_conv_dim         = 8192u;
    desc.default_max_seq_len               = 2048u;
    desc.deltanet_period                   = 4u;
    desc.full_attn_phase_offset            = 3u;
    desc.default_per_slot_audio_codec_bytes = kDrama3PerSlotDacBytes;
    desc.embed_tensor_names = {
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
    };
    desc.mtp_layer_prefixes = {
        "audio_decoder_mtp_shared.layers.",
        "audio_decoder_mtp.layers.",
    };
    desc.is_host_mmap_tensor = &fish_omni_is_host_mmap_tensor;
    return desc;
}

// =============================================================================
// ModelArchitectureRegistry
// =============================================================================

std::string ModelArchitectureRegistry::normalize_key(std::string_view name) {
    std::string out;
    out.reserve(name.size());
    for (unsigned char c : name) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

ModelArchitectureRegistry::ModelArchitectureRegistry() {
    std::string err;
    (void)register_architecture(make_fish_omni_descriptor(), true, &err);
}

ModelArchitectureRegistry& ModelArchitectureRegistry::instance() {
    static ModelArchitectureRegistry reg;
    return reg;
}

void ModelArchitectureRegistry::erase_entry_locked(size_t idx) noexcept {
    const auto& old = descriptors_[idx];
    name_index_.erase(normalize_key(old.canonical_name));
    for (const auto& alias : old.aliases) {
        name_index_.erase(normalize_key(alias));
    }
}

std::string ModelArchitectureRegistry::format_supported_list_locked() const {
    std::string list;
    bool first = true;
    for (const auto& d : descriptors_) {
        if (d.canonical_name.empty()) continue;
        if (!first) list += ", ";
        list += d.canonical_name;
        first = false;
    }
    return list;
}

orbiq_status_t ModelArchitectureRegistry::register_architecture(
    ModelArchitectureDescriptor desc,
    bool                        allow_overwrite,
    std::string*                err_out
) {
    if (desc.canonical_name.empty() || ModelBundleResolver::is_blank_utf8(desc.canonical_name)) {
        set_err(err_out, "ModelArchitectureRegistry: canonical_name must not be empty");
        return ORBIQ_ERR_INVALID_ARG;
    }

    std::vector<std::string> keys;
    keys.reserve(1u + desc.aliases.size());
    keys.push_back(normalize_key(desc.canonical_name));
    for (const auto& alias : desc.aliases) {
        if (alias.empty() || ModelBundleResolver::is_blank_utf8(alias)) {
            set_err(err_out, "ModelArchitectureRegistry: alias must not be empty for " + desc.canonical_name);
            return ORBIQ_ERR_INVALID_ARG;
        }
        const std::string k = normalize_key(alias);
        if (std::find(keys.begin(), keys.end(), k) != keys.end()) {
            set_err(err_out, "ModelArchitectureRegistry: duplicate alias '" + alias +
                             "' within descriptor '" + desc.canonical_name + "'");
            return ORBIQ_ERR_INVALID_ARG;
        }
        keys.push_back(k);
    }

    std::lock_guard<std::mutex> lk(mu_);
    std::unordered_set<size_t> colliding_indices;
    for (const auto& k : keys) {
        const auto it = name_index_.find(k);
        if (it != name_index_.end()) {
            if (!allow_overwrite) {
                set_err(err_out, "ModelArchitectureRegistry: duplicate architecture registration for '" +
                                 k + "' (already registered as '" +
                                 descriptors_[it->second].canonical_name + "')");
                return ORBIQ_ERR_INVALID_ARG;
            }
            colliding_indices.insert(it->second);
        }
    }

    size_t target_idx = descriptors_.size();
    if (!colliding_indices.empty()) {
        // Erase all colliding entries' keys, reuse the lowest index slot for the new descriptor.
        std::vector<size_t> sorted_idx(colliding_indices.begin(), colliding_indices.end());
        std::sort(sorted_idx.begin(), sorted_idx.end());
        for (size_t idx : sorted_idx) {
            erase_entry_locked(idx);
            descriptors_[idx] = ModelArchitectureDescriptor{};
        }
        target_idx = sorted_idx[0];
        descriptors_[target_idx] = std::move(desc);
    } else {
        auto empty_it = std::find_if(descriptors_.begin(), descriptors_.end(),
                                     [](const ModelArchitectureDescriptor& d) {
                                         return d.canonical_name.empty();
                                     });
        if (empty_it != descriptors_.end()) {
            target_idx = static_cast<size_t>(empty_it - descriptors_.begin());
            *empty_it = std::move(desc);
        } else {
            descriptors_.push_back(std::move(desc));
        }
    }

    for (const auto& k : keys) {
        name_index_[k] = target_idx;
    }
    return ORBIQ_OK;
}

orbiq_status_t ModelArchitectureRegistry::attach_runner_factory(
    std::string_view                           name_or_alias,
    ModelArchitectureDescriptor::RunnerFactoryFn factory,
    std::string*                               err_out
) {
    if (name_or_alias.empty()) {
        set_err(err_out, "ModelArchitectureRegistry: architecture name must not be empty");
        return ORBIQ_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = name_index_.find(normalize_key(name_or_alias));
    if (it == name_index_.end()) {
        set_err(err_out, "ModelArchitectureRegistry: architecture '" + std::string(name_or_alias) + "' not registered");
        return ORBIQ_ERR_NOT_FOUND;
    }
    descriptors_[it->second].create_runner = std::move(factory);
    return ORBIQ_OK;
}

bool ModelArchitectureRegistry::unregister_architecture(std::string_view name_or_alias) noexcept {
    try {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = name_index_.find(normalize_key(name_or_alias));
        if (it == name_index_.end()) return false;
        const size_t idx = it->second;
        erase_entry_locked(idx);
        descriptors_[idx] = ModelArchitectureDescriptor{};
        return true;
    } catch (...) {
        return false;
    }
}

std::optional<ModelArchitectureDescriptor> ModelArchitectureRegistry::find(std::string_view name_or_alias) const {
    if (name_or_alias.empty()) return std::nullopt;
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = name_index_.find(normalize_key(name_or_alias));
    if (it == name_index_.end()) return std::nullopt;
    return descriptors_[it->second];
}

bool ModelArchitectureRegistry::contains(std::string_view name_or_alias) const {
    if (name_or_alias.empty()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    return name_index_.find(normalize_key(name_or_alias)) != name_index_.end();
}

std::vector<std::string> ModelArchitectureRegistry::registered_names() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::string> out;
    out.reserve(descriptors_.size());
    for (const auto& d : descriptors_) {
        if (!d.canonical_name.empty()) out.push_back(d.canonical_name);
    }
    return out;
}

orbiq_status_t ModelArchitectureRegistry::create_runner(
    std::string_view               name_or_alias,
    std::unique_ptr<IModelRunner>& out_runner,
    std::string*                   err_out
) const {
    out_runner.reset();
    if (name_or_alias.empty() || ModelBundleResolver::is_blank_utf8(name_or_alias)) {
        std::lock_guard<std::mutex> lk(mu_);
        set_err(err_out, "Missing model architecture name (supported: " +
                         format_supported_list_locked() + ")");
        return ORBIQ_ERR_UNSUPPORTED;
    }

    ModelArchitectureDescriptor::RunnerFactoryFn factory;
    std::string canonical;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = name_index_.find(normalize_key(name_or_alias));
        if (it == name_index_.end()) {
            set_err(err_out, "Unsupported model architecture '" + std::string(name_or_alias) +
                             "' (supported: " + format_supported_list_locked() + ")");
            return ORBIQ_ERR_UNSUPPORTED;
        }
        canonical = descriptors_[it->second].canonical_name;
        factory   = descriptors_[it->second].create_runner;
    }

    if (!factory) {
        set_err(err_out, "Architecture '" + canonical + "' has no runner factory registered in this build");
        return ORBIQ_ERR_UNSUPPORTED;
    }

    out_runner = factory();
    if (!out_runner) {
        set_err(err_out, "Runner factory returned null for architecture '" + canonical + "'");
        return ORBIQ_ERR_INTERNAL;
    }
    return ORBIQ_OK;
}

// =============================================================================
// ScopedArchitectureRegistration
// =============================================================================

ScopedArchitectureRegistration::~ScopedArchitectureRegistration() noexcept {
    reset();
}

orbiq_status_t ScopedArchitectureRegistration::register_arch(
    ModelArchitectureDescriptor desc,
    std::string*                err_out
) {
    reset();
    const std::string name = desc.canonical_name;
    const orbiq_status_t st = ModelArchitectureRegistry::instance().register_architecture(
        std::move(desc), false, err_out);
    if (st == ORBIQ_OK) {
        canonical_name_ = name;
    }
    return st;
}

void ScopedArchitectureRegistration::reset() noexcept {
    if (!canonical_name_.empty()) {
        (void)ModelArchitectureRegistry::instance().unregister_architecture(canonical_name_);
        canonical_name_.clear();
    }
}

// =============================================================================
// Architecture Detection & Topology Resolution
// =============================================================================

orbiq_status_t detect_model_architecture(
    const format::OmoeReader& reader,
    const std::string&        config_json_path,
    std::string&              out_arch,
    core::JsonValue*          out_config_json,
    std::string*              err_out
) {
    out_arch.clear();
    if (out_config_json) *out_config_json = core::JsonValue{};

    if (reader.is_open()) {
        const auto& mm = reader.header().model_metadata;
        if (mm.is_object()) {
            if (const auto* v = mm.find("architecture"); v && v->is_string() && !v->as_string().empty()) {
                out_arch.assign(v->as_string().data(), v->as_string().size());
            }
        }
    }

    if (!config_json_path.empty() && (out_arch.empty() || out_config_json != nullptr)) {
        std::string text;
        if (!read_utf8_text_file(config_json_path, text)) {
            set_err(err_out, "Failed reading config.json: " + config_json_path);
            return ORBIQ_ERR_IO;
        }
        core::JsonValue root;
        std::string jerr;
        if (!core::JsonValue::parse(text, root, &jerr) || !root.is_object()) {
            set_err(err_out, "Invalid config.json: " + jerr);
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        if (out_arch.empty()) {
            if (const auto* archs = root.find("architectures");
                archs && archs->is_array() && !archs->as_array().empty() &&
                archs->as_array()[0].is_string() && !archs->as_array()[0].as_string().empty()) {
                const auto sv = archs->as_array()[0].as_string();
                out_arch.assign(sv.data(), sv.size());
            } else if (const auto* mt = root.find("model_type");
                       mt && mt->is_string() && !mt->as_string().empty()) {
                const auto sv = mt->as_string();
                out_arch.assign(sv.data(), sv.size());
            }
        }
        if (out_config_json) {
            *out_config_json = std::move(root);
        }
    }

    return ORBIQ_OK;
}

LayerTopologySpec resolve_layer_topology(
    const ModelArchitectureDescriptor* desc,
    const format::OmoeReader&          reader,
    const core::JsonValue*             config_json,
    uint64_t                           audio_codec_vram_bytes
) {
    if (desc && desc->topology_resolver) {
        return desc->topology_resolver(*desc, reader, config_json, audio_codec_vram_bytes);
    }

    LayerTopologySpec topo{};
    if (desc) {
        topo.num_layers                 = desc->default_num_layers;
        topo.num_experts_per_layer      = desc->default_num_experts;
        topo.hidden_size                = desc->default_hidden_size;
        topo.moe_intermediate_size      = desc->default_moe_intermediate_size;
        topo.num_kv_heads               = desc->default_num_kv_heads;
        topo.kv_head_dim                = desc->default_kv_head_dim;
        topo.deltanet_v_heads           = desc->default_deltanet_v_heads;
        topo.deltanet_head_dim          = desc->default_deltanet_head_dim;
        topo.deltanet_conv_dim          = desc->default_deltanet_conv_dim;
        topo.default_max_seq_len        = (desc->default_max_seq_len > 0u) ? desc->default_max_seq_len : 2048u;
        topo.expert_naming              = desc->expert_naming;
        topo.has_audio_codec            = desc->capabilities.supports_tts || (audio_codec_vram_bytes > 0ULL);
        topo.per_slot_audio_codec_bytes = (audio_codec_vram_bytes > 0ULL)
            ? desc->default_per_slot_audio_codec_bytes
            : 0ULL;
    } else {
        topo.default_max_seq_len = 2048u;
        topo.has_audio_codec     = (audio_codec_vram_bytes > 0ULL);
        topo.per_slot_audio_codec_bytes = (audio_codec_vram_bytes > 0ULL) ? kDrama3PerSlotDacBytes : 0ULL;
    }

    bool explicit_mixers       = false;
    bool has_explicit_conv_dim = false;

    if (config_json && config_json->is_object()) {
        if (const auto* tc = config_json->find("text_config"); tc && tc->is_object()) {
            apply_metadata_object(*tc, topo, explicit_mixers, has_explicit_conv_dim);
        } else {
            apply_metadata_object(*config_json, topo, explicit_mixers, has_explicit_conv_dim);
        }
    }

    if (reader.is_open()) {
        const auto& mm = reader.header().model_metadata;
        apply_metadata_object(mm, topo, explicit_mixers, has_explicit_conv_dim);
    }

    // Finalize per-layer attention mixer map.
    if (!explicit_mixers || topo.attention_mixers.size() != topo.num_layers) {
        topo.attention_mixers.assign(topo.num_layers, LayerMixerType::FullAttention);
        if (desc && desc->deltanet_period > 0u) {
            const uint32_t period = desc->deltanet_period;
            const uint32_t offset = desc->full_attn_phase_offset % period;
            for (uint32_t L = 0u; L < topo.num_layers; ++L) {
                topo.attention_mixers[L] = ((L % period) == offset)
                    ? LayerMixerType::FullAttention
                    : LayerMixerType::DeltaNet;
            }
        }
    }

    topo.num_kv_layers       = 0u;
    topo.num_deltanet_layers = 0u;
    for (LayerMixerType m : topo.attention_mixers) {
        if (m == LayerMixerType::FullAttention) {
            ++topo.num_kv_layers;
        } else if (m == LayerMixerType::DeltaNet) {
            ++topo.num_deltanet_layers;
        }
    }

    // Explicit count overrides when `layer_types` was not provided.
    if (!explicit_mixers && reader.is_open() && reader.header().model_metadata.is_object()) {
        const auto& mm = reader.header().model_metadata;
        const auto* n_kv_v  = mm.find("num_kv_layers");
        const auto* n_gdn_v = mm.find("num_deltanet_layers");
        if (n_kv_v || n_gdn_v) {
            if (n_kv_v)  topo.num_kv_layers       = static_cast<uint32_t>(n_kv_v->as_uint64(topo.num_kv_layers));
            if (n_gdn_v) topo.num_deltanet_layers = static_cast<uint32_t>(n_gdn_v->as_uint64(topo.num_deltanet_layers));
        }
    }

    if (topo.num_deltanet_layers == 0u) {
        topo.deltanet_v_heads  = 0u;
        topo.deltanet_head_dim = 0u;
        topo.deltanet_conv_dim = 0u;
    }

    if (desc && !desc->mtp_layer_prefixes.empty()) {
        topo.num_mtp_kv_layers = count_mtp_kv_layers(reader, desc->mtp_layer_prefixes);
    } else if (!desc) {
        topo.num_mtp_kv_layers = count_mtp_kv_layers(
            reader, {"audio_decoder_mtp_shared.layers.", "audio_decoder_mtp.layers."});
    } else {
        topo.num_mtp_kv_layers = 0u;
    }

    topo.num_moe_layers = 0u;
    if (topo.num_experts_per_layer > 0u) {
        for (uint32_t L = 0u; L < topo.num_layers; ++L) {
            if (topo.expert_naming.is_moe_layer(L)) ++topo.num_moe_layers;
        }
    }

    return topo;
}

} // namespace orbiq::models
