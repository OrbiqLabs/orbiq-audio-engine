#include "models/drama3/drama3_config.h"

#include "core/json_reader.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace orbiq::models::drama3 {

namespace {

namespace fs = std::filesystem;

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0u; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
    if (suffix.size() > s.size()) return false;
    return to_lower_ascii(s.substr(s.size() - suffix.size())) == to_lower_ascii(suffix);
}

// Splits optional `<dir>:<quant>` suffix (ignoring Windows drive colons like `E:\...`).
void split_quant_spec(const std::string& raw, std::string& out_base, std::string& out_quant) {
    out_base  = raw;
    out_quant.clear();
    const size_t colon = raw.rfind(':');
    if (colon == std::string::npos || colon <= 1u) return;
    const std::string tail = raw.substr(colon + 1u);
    if (tail.empty()) return;
    if (tail.find('/') != std::string::npos || tail.find('\\') != std::string::npos) return;
    out_base  = raw.substr(0u, colon);
    out_quant = tail;
}

std::string canonicalize_recipe_name(std::string_view raw) {
    if (raw == "q2-pro")    return "OQ2_M";
    if (raw == "q4-studio") return "OQ4_L";
    return std::string(raw);
}

fs::path utf8_path(std::string_view p) {
    return fs::path(std::u8string_view(reinterpret_cast<const char8_t*>(p.data()), p.size()));
}

std::string path_to_utf8(const fs::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

bool read_file_text(const std::string& path, std::string& out) {
    std::ifstream ifs(utf8_path(path), std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return ifs.good() || ifs.eof();
}

} // namespace

orbiq_status_t Drama3Config::resolve_paths(
    const std::string& bundle_or_omoe_path,
    Drama3Config&      out,
    std::string*       err_out
) {
    if (bundle_or_omoe_path.empty()) {
        set_err(err_out, "Drama3Config: empty model path");
        return ORBIQ_ERR_INVALID_ARG;
    }

    std::string base_path;
    std::string quant_tag;
    split_quant_spec(bundle_or_omoe_path, base_path, quant_tag);

    std::error_code ec;
    const fs::path p = utf8_path(base_path);
    if (!fs::exists(p, ec)) {
        set_err(err_out, "Drama3Config: path does not exist: " + base_path);
        return ORBIQ_ERR_NOT_FOUND;
    }

    fs::path dir;
    fs::path omoe;
    if (fs::is_directory(p, ec)) {
        dir = p;
        std::vector<fs::path> omoe_files;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (entry.is_regular_file(ec) && ends_with_ci(path_to_utf8(entry.path().filename()), ".omoe")) {
                omoe_files.push_back(entry.path());
            }
        }
        std::sort(omoe_files.begin(), omoe_files.end());

        if (!quant_tag.empty()) {
            const std::string q_low = to_lower_ascii(quant_tag);
            for (const auto& cand : omoe_files) {
                const std::string fname = to_lower_ascii(path_to_utf8(cand.filename()));
                const std::string stem  = to_lower_ascii(path_to_utf8(cand.stem()));
                if (fname == q_low || stem == q_low ||
                    ends_with_ci(stem, "-" + q_low) || ends_with_ci(stem, "_" + q_low)) {
                    omoe = cand;
                    break;
                }
            }
            if (omoe.empty()) {
                std::string avail;
                for (size_t i = 0u; i < omoe_files.size(); ++i) {
                    if (i > 0u) avail += ", ";
                    avail += path_to_utf8(omoe_files[i].filename());
                }
                set_err(err_out, "Drama3Config: quant '" + quant_tag + "' not found in " + path_to_utf8(dir) +
                                 (avail.empty() ? " (no .omoe files)" : (" (available: " + avail + ")")));
                return ORBIQ_ERR_NOT_FOUND;
            }
        } else {
            const fs::path legacy = dir / "model.omoe";
            if (fs::is_regular_file(legacy, ec)) {
                omoe = legacy;
            } else if (omoe_files.size() == 1u) {
                omoe = omoe_files[0];
            } else if (omoe_files.empty()) {
                set_err(err_out, "Drama3Config: no .omoe file found inside bundle directory: " + path_to_utf8(dir));
                return ORBIQ_ERR_NOT_FOUND;
            } else {
                std::string avail;
                for (size_t i = 0u; i < omoe_files.size(); ++i) {
                    if (i > 0u) avail += ", ";
                    avail += path_to_utf8(omoe_files[i].filename());
                }
                set_err(err_out, "Drama3Config: multiple .omoe quants found in " + path_to_utf8(dir) +
                                 " (" + avail + "); pass an explicit .omoe path or <dir>:<QUANT>");
                return ORBIQ_ERR_INVALID_ARG;
            }
        }
    } else if (fs::is_regular_file(p, ec)) {
        omoe = p;
        dir  = p.has_parent_path() ? p.parent_path() : fs::path(".");
    } else {
        set_err(err_out, "Drama3Config: unsupported path type: " + bundle_or_omoe_path);
        return ORBIQ_ERR_INVALID_ARG;
    }

    out.bundle_dir = path_to_utf8(dir);
    out.omoe_path  = path_to_utf8(omoe);

    const fs::path cfg_p = dir / "config.json";
    if (fs::is_regular_file(cfg_p, ec)) out.config_path = path_to_utf8(cfg_p);

    const fs::path tok_p = dir / "tokenizer.json";
    if (fs::is_regular_file(tok_p, ec)) out.tokenizer_path = path_to_utf8(tok_p);

    const fs::path dac_p = dir / "codec.pth";
    if (fs::is_regular_file(dac_p, ec)) {
        out.codec_path      = path_to_utf8(dac_p);
        out.has_audio_codec = true;
    } else {
        out.codec_path.clear();
        out.has_audio_codec = false;
    }
    return ORBIQ_OK;
}

orbiq_status_t Drama3Config::load_from_bundle(
    const std::string&        bundle_or_omoe_path,
    const format::OmoeReader& reader,
    Drama3Config&             out,
    std::string*              err_out
) {
    out = Drama3Config{};
    const orbiq_status_t rp = resolve_paths(bundle_or_omoe_path, out, err_out);
    if (rp != ORBIQ_OK) return rp;

    // 1. Parse config.json if present (authoritative FishOmniModel architecture spec).
    if (!out.config_path.empty()) {
        std::string text;
        if (!read_file_text(out.config_path, text)) {
            set_err(err_out, "Drama3Config: failed reading " + out.config_path);
            return ORBIQ_ERR_IO;
        }
        core::JsonValue root;
        std::string jerr;
        if (!core::JsonValue::parse(text, root, &jerr) || !root.is_object()) {
            set_err(err_out, "Drama3Config: invalid config.json: " + jerr);
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }

        if (const auto* archs = root.find("architectures");
            archs && archs->is_array() && !archs->as_array().empty() && archs->as_array()[0].is_string()) {
            out.architecture = archs->as_array()[0].as_string();
        }
        if (const auto* v = root.find("eos_token_id"))          out.eos_token_id      = static_cast<int32_t>(v->as_int(out.eos_token_id));
        if (const auto* v = root.find("pad_token_id"))          out.pad_token_id      = static_cast<int32_t>(v->as_int(out.pad_token_id));
        if (const auto* v = root.find("semantic_start_token_id")) out.semantic_start_id = static_cast<int32_t>(v->as_int(out.semantic_start_id));
        if (const auto* v = root.find("semantic_end_token_id"))   out.semantic_end_id   = static_cast<int32_t>(v->as_int(out.semantic_end_id));

        if (const auto* tc = root.find("text_config"); tc && tc->is_object()) {
            if (const auto* v = tc->find("num_hidden_layers"))            out.num_layers                 = static_cast<uint32_t>(v->as_uint64(out.num_layers));
            if (const auto* v = tc->find("hidden_size"))                  out.hidden_size                = static_cast<uint32_t>(v->as_uint64(out.hidden_size));
            if (const auto* v = tc->find("vocab_size"))                   out.vocab_size                 = static_cast<uint32_t>(v->as_uint64(out.vocab_size));
            if (const auto* v = tc->find("num_attention_heads"))          out.num_attention_heads        = static_cast<uint32_t>(v->as_uint64(out.num_attention_heads));
            if (const auto* v = tc->find("num_key_value_heads"))          out.num_key_value_heads        = static_cast<uint32_t>(v->as_uint64(out.num_key_value_heads));
            if (const auto* v = tc->find("head_dim"))                     out.head_dim                   = static_cast<uint32_t>(v->as_uint64(out.head_dim));
            if (const auto* v = tc->find("attn_output_gate"))             out.attn_output_gate           = v->as_bool(out.attn_output_gate);
            if (const auto* v = tc->find("use_qk_norm"))                  out.use_qk_norm                = v->as_bool(out.use_qk_norm);
            if (const auto* v = tc->find("rotary_interleaved"))           out.rotary_interleaved         = v->as_bool(out.rotary_interleaved);
            if (const auto* v = tc->find("linear_num_key_heads"))         out.linear_num_k_heads         = static_cast<uint32_t>(v->as_uint64(out.linear_num_k_heads));
            if (const auto* v = tc->find("linear_num_value_heads"))       out.linear_num_v_heads         = static_cast<uint32_t>(v->as_uint64(out.linear_num_v_heads));
            if (const auto* v = tc->find("linear_key_head_dim"))          out.linear_key_head_dim        = static_cast<uint32_t>(v->as_uint64(out.linear_key_head_dim));
            if (const auto* v = tc->find("linear_value_head_dim"))        out.linear_val_head_dim        = static_cast<uint32_t>(v->as_uint64(out.linear_val_head_dim));
            if (const auto* v = tc->find("linear_conv_kernel_dim"))       out.linear_conv_kernel_dim     = static_cast<uint32_t>(v->as_uint64(out.linear_conv_kernel_dim));
            if (const auto* v = tc->find("num_experts"))                  out.num_experts                = static_cast<uint32_t>(v->as_uint64(out.num_experts));
            if (const auto* v = tc->find("num_experts_per_tok"))          out.top_k                      = static_cast<uint32_t>(v->as_uint64(out.top_k));
            if (const auto* v = tc->find("moe_intermediate_size"))        out.moe_intermediate_size      = static_cast<uint32_t>(v->as_uint64(out.moe_intermediate_size));
            if (const auto* v = tc->find("shared_expert_intermediate_size")) out.shared_expert_intermediate = static_cast<uint32_t>(v->as_uint64(out.shared_expert_intermediate));
            if (const auto* v = tc->find("shared_expert_gate"))           out.has_shared_expert_gate     = v->as_bool(out.has_shared_expert_gate);
            if (const auto* v = tc->find("layernorm_zero_centered_gamma")) out.zero_centered_rmsnorm     = v->as_bool(out.zero_centered_rmsnorm);
            if (const auto* v = tc->find("tie_word_embeddings"))          out.tie_word_embeddings        = v->as_bool(out.tie_word_embeddings);
            if (const auto* v = tc->find("rms_norm_eps"))                 out.rms_norm_eps               = static_cast<float>(v->as_double(out.rms_norm_eps));
            if (const auto* v = tc->find("max_position_embeddings"))      out.max_position_embeddings    = static_cast<uint32_t>(v->as_uint64(out.max_position_embeddings));
            if (const auto* v = tc->find("eos_token_id"))                 out.eos_token_id               = static_cast<int32_t>(v->as_int(out.eos_token_id));
            if (const auto* rp_obj = tc->find("rope_parameters"); rp_obj && rp_obj->is_object()) {
                if (const auto* v = rp_obj->find("partial_rotary_factor")) out.partial_rotary_factor = static_cast<float>(v->as_double(out.partial_rotary_factor));
                if (const auto* v = rp_obj->find("rope_theta"))            out.rope_theta            = static_cast<float>(v->as_double(out.rope_theta));
            }
            if (const auto* lts = tc->find("layer_types"); lts && lts->is_array()) {
                out.layer_is_full_attn.clear();
                out.layer_is_full_attn.reserve(lts->as_array().size());
                for (const auto& item : lts->as_array()) {
                    out.layer_is_full_attn.push_back((item.as_string() == "full_attention") ? 1u : 0u);
                }
            }
        }

        if (const auto* ac = root.find("audio_decoder_config"); ac && ac->is_object()) {
            out.mtp.enabled = true;
            if (const auto* v = ac->find("shared_enrichment_layers"))       out.mtp.shared_enrichment_layers = static_cast<uint32_t>(v->as_uint64(out.mtp.shared_enrichment_layers));
            if (const auto* v = ac->find("num_codebooks"))                  out.mtp.num_codebooks            = static_cast<uint32_t>(v->as_uint64(out.mtp.num_codebooks));
            if (const auto* v = ac->find("vq_backbone_codebooks"))          out.mtp.vq_backbone_codebooks    = static_cast<uint32_t>(v->as_uint64(out.mtp.vq_backbone_codebooks));
            if (const auto* v = ac->find("vocab_size"))                     out.mtp.codebook_size            = static_cast<uint32_t>(v->as_uint64(out.mtp.codebook_size));
            if (const auto* v = ac->find("n_head"))                         out.mtp.n_head                   = static_cast<uint32_t>(v->as_uint64(out.mtp.n_head));
            if (const auto* v = ac->find("n_local_heads"))                  out.mtp.n_kv_head                = static_cast<uint32_t>(v->as_uint64(out.mtp.n_kv_head));
            if (const auto* v = ac->find("head_dim"))                       out.mtp.head_dim                 = static_cast<uint32_t>(v->as_uint64(out.mtp.head_dim));
            if (const auto* v = ac->find("intermediate_size"))              out.mtp.intermediate_size        = static_cast<uint32_t>(v->as_uint64(out.mtp.intermediate_size));
            if (const auto* v = ac->find("rope_base"))                      out.mtp.rope_theta               = static_cast<float>(v->as_double(out.mtp.rope_theta));
            if (const auto* v = ac->find("rotary_percent"))                 out.mtp.partial_rotary_factor    = static_cast<float>(v->as_double(out.mtp.partial_rotary_factor));
            if (const auto* v = ac->find("rotary_interleaved"))             out.mtp.rotary_interleaved       = v->as_bool(out.mtp.rotary_interleaved);
            if (const auto* v = ac->find("attention_output_gate"))          out.mtp.attn_output_gate         = v->as_bool(out.mtp.attn_output_gate);
            if (const auto* v = ac->find("layernorm_zero_centered_gamma"))  out.mtp.zero_centered_gamma      = v->as_bool(out.mtp.zero_centered_gamma);
            if (const auto* v = ac->find("norm_eps"))                       out.mtp.norm_eps                 = static_cast<float>(v->as_double(out.mtp.norm_eps));
            out.mtp.residual_layers = (out.mtp.num_codebooks > 1u) ? (out.mtp.num_codebooks - 1u) : 0u;
        }
    }

    // 2. Overlay authoritative metadata from `.omoe` v1 header (recipe, codecs, dims).
    if (reader.is_open()) {
        const auto& hdr = reader.header();
        out.moe_codec_id        = format::parse_omoe_codec_id(hdr.default_moe_codec);
        out.shared_codec_id     = format::parse_omoe_codec_id(hdr.shared_expert_codec);
        out.default_moe_codec   = (out.moe_codec_id != OMOE_CODEC_UNKNOWN)
            ? std::string(format::codec_id_to_string(out.moe_codec_id)) : hdr.default_moe_codec;
        out.shared_expert_codec = (out.shared_codec_id != OMOE_CODEC_UNKNOWN)
            ? std::string(format::codec_id_to_string(out.shared_codec_id)) : hdr.shared_expert_codec;

        const auto& meta = hdr.model_metadata;
        if (const auto* v = meta.find("architecture"); v && v->is_string())           out.architecture = v->as_string();
        if (const auto* v = meta.find("recipe"); v && v->is_string())                 out.recipe = canonicalize_recipe_name(v->as_string());
        else if (const auto* v2 = meta.find("release_profile"); v2 && v2->is_string()) out.recipe = canonicalize_recipe_name(v2->as_string());
        else if (out.moe_codec_id == OMOE_CODEC_Q2_IHT_F12)                           out.recipe = "OQ2_M";
        else if (out.moe_codec_id == OMOE_CODEC_Q4_KWT_L16)                           out.recipe = "OQ4_L";

        if (const auto* v = meta.find("num_layers"))                     out.num_layers                 = static_cast<uint32_t>(v->as_uint64(out.num_layers));
        if (const auto* v = meta.find("hidden_size"))                    out.hidden_size                = static_cast<uint32_t>(v->as_uint64(out.hidden_size));
        if (const auto* v = meta.find("num_experts"))                    out.num_experts                = static_cast<uint32_t>(v->as_uint64(out.num_experts));
        if (const auto* v = meta.find("top_k"))                          out.top_k                      = static_cast<uint32_t>(v->as_uint64(out.top_k));
        if (const auto* v = meta.find("moe_intermediate_size"))          out.moe_intermediate_size      = static_cast<uint32_t>(v->as_uint64(out.moe_intermediate_size));
        if (const auto* v = meta.find("shared_expert_intermediate_size")) out.shared_expert_intermediate = static_cast<uint32_t>(v->as_uint64(out.shared_expert_intermediate));
        if (const auto* v = meta.find("norm_topk_prob"))                 out.norm_topk_prob             = v->as_bool(out.norm_topk_prob);
        if (const auto* v = meta.find("has_shared_expert_gate"))         out.has_shared_expert_gate     = v->as_bool(out.has_shared_expert_gate);
        if (const auto* v = meta.find("zero_centered_rmsnorm"))          out.zero_centered_rmsnorm      = v->as_bool(out.zero_centered_rmsnorm);
        if (const auto* v = meta.find("rms_norm_eps"))                   out.rms_norm_eps               = static_cast<float>(v->as_double(out.rms_norm_eps));

        // Detect actual presence of MTP layers in `.omoe`
        if (reader.find_tensor("audio_decoder_mtp.layers.0.eh_proj.weight") != nullptr) {
            out.mtp.enabled = true;
            uint32_t n_sh = 0u;
            while (reader.find_tensor("audio_decoder_mtp_shared.layers." + std::to_string(n_sh) + ".eh_proj.weight") != nullptr) {
                ++n_sh;
            }
            uint32_t n_res = 0u;
            while (reader.find_tensor("audio_decoder_mtp.layers." + std::to_string(n_res) + ".eh_proj.weight") != nullptr) {
                ++n_res;
            }
            out.mtp.shared_enrichment_layers = n_sh;
            out.mtp.residual_layers          = n_res;
        } else {
            out.mtp.enabled = false;
        }
    }

    // 3. Finalize layer mixer routing indices (default: 3:1 GDN : FullAttn)
    if (out.layer_is_full_attn.size() != out.num_layers) {
        out.layer_is_full_attn.resize(out.num_layers, 0u);
        for (uint32_t L = 0u; L < out.num_layers; ++L) {
            out.layer_is_full_attn[L] = ((L % 4u) == 3u) ? 1u : 0u;
        }
    }
    out.kv_layer_index.assign(out.num_layers, 0u);
    out.gdn_layer_index.assign(out.num_layers, 0u);
    out.num_full_attn_layers = 0u;
    out.num_deltanet_layers  = 0u;
    for (uint32_t L = 0u; L < out.num_layers; ++L) {
        if (out.layer_is_full_attn[L]) {
            out.kv_layer_index[L] = out.num_full_attn_layers++;
        } else {
            out.gdn_layer_index[L] = out.num_deltanet_layers++;
        }
    }

    if (out.num_layers == 0u || out.hidden_size == 0u || out.vocab_size == 0u) {
        set_err(err_out, "Drama3Config: invalid architecture dimensions");
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }
    return ORBIQ_OK;
}

} // namespace orbiq::models::drama3
