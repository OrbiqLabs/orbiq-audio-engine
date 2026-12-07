#include "models/model_bundle_resolver.h"

#include <algorithm>
#include <cctype>
#include <vector>

namespace orbiq::models {
namespace {

namespace fs = std::filesystem;

void set_err(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0u; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

std::string normalize_quant_token(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0u; i < s.size(); ++i) {
        const char ch = s[i];
        out[i] = (ch == '-') ? '_' : static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return out;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
    if (suffix.size() > s.size()) return false;
    return to_lower_ascii(s.substr(s.size() - suffix.size())) == to_lower_ascii(suffix);
}

bool has_remote_scheme(std::string_view p) noexcept {
    const std::string low = to_lower_ascii(p.substr(0u, std::min<size_t>(p.size(), 8u)));
    return low.rfind("http://", 0) == 0 ||
           low.rfind("https://", 0) == 0 ||
           low.rfind("hf://", 0) == 0;
}

bool candidate_matches_quant(const fs::path& cand, std::string_view norm_quant) {
    if (norm_quant.empty()) return false;
    const std::string fname_norm = normalize_quant_token(ModelBundleResolver::path_to_utf8(cand.filename()));
    const std::string stem_norm  = normalize_quant_token(ModelBundleResolver::path_to_utf8(cand.stem()));
    if (fname_norm == norm_quant || stem_norm == norm_quant) return true;
    const std::string suffix = "_" + std::string(norm_quant);
    return stem_norm.size() > suffix.size() &&
           stem_norm.compare(stem_norm.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string format_candidate_list(const std::vector<fs::path>& files) {
    std::string avail;
    for (size_t i = 0u; i < files.size(); ++i) {
        if (i > 0u) avail += ", ";
        avail += ModelBundleResolver::path_to_utf8(files[i].filename());
    }
    return avail;
}

} // namespace

fs::path ModelBundleResolver::utf8_to_path(std::string_view utf8) {
    return fs::path(std::u8string_view(
        reinterpret_cast<const char8_t*>(utf8.data()), utf8.size()));
}

std::string ModelBundleResolver::path_to_utf8(const fs::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

bool ModelBundleResolver::is_blank_utf8(std::string_view s) noexcept {
    for (unsigned char c : s) {
        if (c > 0x20u) return false;
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\v' && c != '\f') {
            return false;
        }
    }
    return true;
}

void ModelBundleResolver::split_quant_spec(
    std::string_view raw,
    std::string&     out_base,
    std::string&     out_quant
) {
    out_base.assign(raw.data(), raw.size());
    out_quant.clear();

    const size_t colon = raw.rfind(':');
    if (colon == std::string_view::npos || colon == 0u) return;

    // Ignore Windows drive-letter prefix (e.g. `C:\...` or `D:model.omoe`).
    if (colon == 1u && std::isalpha(static_cast<unsigned char>(raw[0]))) return;

    const std::string_view tail = raw.substr(colon + 1u);
    if (tail.empty()) return;
    if (tail.find('/') != std::string_view::npos || tail.find('\\') != std::string_view::npos) {
        return;
    }

    out_base.assign(raw.data(), colon);
    out_quant.assign(tail.data(), tail.size());
}

std::string ModelBundleResolver::canonicalize_quant_alias(std::string_view raw) {
    const std::string norm = normalize_quant_token(raw);
    if (norm == "Q2_PRO" || norm == "OQ2_M")    return "OQ2_M";
    if (norm == "Q4_STUDIO" || norm == "OQ4_L") return "OQ4_L";
    return std::string(raw);
}

orbiq_status_t ModelBundleResolver::resolve(
    const std::string&   bundle_or_omoe_path,
    ResolvedModelBundle& out,
    std::string*         err_out
) {
    out = ResolvedModelBundle{};

    if (bundle_or_omoe_path.empty() || is_blank_utf8(bundle_or_omoe_path)) {
        set_err(err_out, "Model path must not be empty");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (has_remote_scheme(bundle_or_omoe_path)) {
        set_err(err_out,
                "Native C++ runtime loads local paths only; use python orbiq_engine.OrbiqEngine.from_pretrained() for HuggingFace downloads");
        return ORBIQ_ERR_INVALID_ARG;
    }

    std::error_code ec;
    std::string base_path = bundle_or_omoe_path;
    std::string quant_tag;

    // Only split `<dir>:<quant>` when the literal string does not already exist on disk.
    if (!fs::exists(utf8_to_path(bundle_or_omoe_path), ec)) {
        // Reject explicit trailing colon such as `/path/to/dir:` unless it is a Windows drive root (`C:`).
        const size_t colon = bundle_or_omoe_path.rfind(':');
        if (colon != std::string::npos && colon + 1u == bundle_or_omoe_path.size() &&
            !(colon == 1u && std::isalpha(static_cast<unsigned char>(bundle_or_omoe_path[0])))) {
            set_err(err_out, "ModelBundleResolver: empty quant suffix after ':' in path: " + bundle_or_omoe_path);
            return ORBIQ_ERR_INVALID_ARG;
        }
        split_quant_spec(bundle_or_omoe_path, base_path, quant_tag);
    }

    out.requested_quant = quant_tag;

    ec.clear();
    const fs::path p = utf8_to_path(base_path);
    if (!fs::exists(p, ec)) {
        set_err(err_out, "ModelBundleResolver: path does not exist: " + base_path);
        return ORBIQ_ERR_NOT_FOUND;
    }

    fs::path dir;
    fs::path omoe;

    if (fs::is_directory(p, ec)) {
        dir = p;
        std::vector<fs::path> omoe_files;
        fs::directory_iterator it(dir, ec);
        if (ec) {
            set_err(err_out, "ModelBundleResolver: failed opening directory: " + base_path);
            return ORBIQ_ERR_IO;
        }
        const fs::directory_iterator end;
        while (it != end) {
            std::error_code entry_ec;
            if (it->is_regular_file(entry_ec) && !entry_ec &&
                ends_with_ci(path_to_utf8(it->path().filename()), ".omoe")) {
                omoe_files.push_back(it->path());
            }
            it.increment(ec);
            if (ec) {
                set_err(err_out, "ModelBundleResolver: failed enumerating directory: " + base_path);
                return ORBIQ_ERR_IO;
            }
        }
        std::sort(omoe_files.begin(), omoe_files.end(),
                  [](const fs::path& a, const fs::path& b) {
                      return path_to_utf8(a) < path_to_utf8(b);
                  });

        if (!quant_tag.empty()) {
            const std::string q_raw   = normalize_quant_token(quant_tag);
            const std::string q_canon = normalize_quant_token(canonicalize_quant_alias(quant_tag));

            std::vector<fs::path> matches;
            for (const auto& cand : omoe_files) {
                if (candidate_matches_quant(cand, q_raw)) {
                    matches.push_back(cand);
                }
            }
            if (matches.empty() && q_canon != q_raw) {
                for (const auto& cand : omoe_files) {
                    if (candidate_matches_quant(cand, q_canon)) {
                        matches.push_back(cand);
                    }
                }
            }

            if (matches.empty()) {
                const std::string avail = format_candidate_list(omoe_files);
                set_err(err_out, "ModelBundleResolver: quant '" + quant_tag + "' not found in " +
                                 path_to_utf8(dir) +
                                 (avail.empty() ? " (no .omoe files)" : (" (available: " + avail + ")")));
                return ORBIQ_ERR_NOT_FOUND;
            }
            if (matches.size() > 1u) {
                set_err(err_out, "ModelBundleResolver: quant '" + quant_tag + "' is ambiguous in " +
                                 path_to_utf8(dir) + " (matches: " + format_candidate_list(matches) + ")");
                return ORBIQ_ERR_INVALID_ARG;
            }
            omoe = matches[0];
        } else {
            const fs::path legacy = dir / "model.omoe";
            if (fs::is_regular_file(legacy, ec) && omoe_files.size() <= 1u) {
                omoe = legacy;
            } else if (omoe_files.size() == 1u) {
                omoe = omoe_files[0];
            } else if (omoe_files.empty()) {
                set_err(err_out, "ModelBundleResolver: no .omoe file found inside bundle directory: " +
                                 path_to_utf8(dir));
                return ORBIQ_ERR_NOT_FOUND;
            } else {
                set_err(err_out, "ModelBundleResolver: multiple .omoe quants found in " +
                                 path_to_utf8(dir) + " (" + format_candidate_list(omoe_files) +
                                 "); pass an explicit .omoe path or <dir>:<QUANT>");
                return ORBIQ_ERR_INVALID_ARG;
            }
        }
    } else if (fs::is_regular_file(p, ec)) {
        if (!quant_tag.empty()) {
            const std::string q_raw   = normalize_quant_token(quant_tag);
            const std::string q_canon = normalize_quant_token(canonicalize_quant_alias(quant_tag));
            if (!candidate_matches_quant(p, q_raw) &&
                (q_canon == q_raw || !candidate_matches_quant(p, q_canon))) {
                set_err(err_out, "ModelBundleResolver: explicit file '" + base_path +
                                 "' does not match requested quant '" + quant_tag + "'");
                return ORBIQ_ERR_INVALID_ARG;
            }
        }
        omoe = p;
        dir  = p.has_parent_path() ? p.parent_path() : fs::path(".");
    } else {
        set_err(err_out, "ModelBundleResolver: unsupported path type: " + bundle_or_omoe_path);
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
    }

    return ORBIQ_OK;
}

} // namespace orbiq::models
