#ifndef ORBIQ_MODELS_MODEL_BUNDLE_RESOLVER_H
#define ORBIQ_MODELS_MODEL_BUNDLE_RESOLVER_H

#include "orbiq/engine.h"

#include <filesystem>
#include <string>
#include <string_view>

namespace orbiq::models {

// Resolved local filesystem artifacts for a model bundle or standalone `.omoe` file.
struct ResolvedModelBundle {
    std::string bundle_dir;
    std::string omoe_path;
    std::string config_path;
    std::string tokenizer_path;
    std::string codec_path;
    std::string requested_quant;
    bool        has_audio_codec = false;
};

// Unified local path & quant resolver for `<dir>`, `<dir>:<quant>`, and explicit `.omoe` files.
// Handles UTF-8 Windows/Linux paths, `Q2_PRO`/`Q4_STUDIO` aliases, and rejects missing/ambiguous quants.
class ModelBundleResolver {
public:
    // Converts UTF-8 string to `std::filesystem::path` safely on both Windows and POSIX.
    static std::filesystem::path utf8_to_path(std::string_view utf8);

    // Converts `std::filesystem::path` to UTF-8 `std::string`.
    static std::string path_to_utf8(const std::filesystem::path& p);

    // Returns true if `s` is empty or contains only ASCII whitespace.
    static bool is_blank_utf8(std::string_view s) noexcept;

    // Splits optional `<base>:<quant>` suffix while preserving Windows drive colons (e.g. `E:\...`).
    static void split_quant_spec(
        std::string_view raw,
        std::string&     out_base,
        std::string&     out_quant
    );

    // Canonicalizes quant/recipe aliases (`q2-pro`/`Q2_PRO` -> `OQ2_M`, `q4-studio`/`Q4_STUDIO` -> `OQ4_L`).
    // Unrecognized strings are returned unchanged.
    static std::string canonicalize_quant_alias(std::string_view raw);

    // Resolves a local bundle directory, `<dir>:<quant>`, or `.omoe` file path.
    // Rejects remote URLs (`http://`, `https://`, `hf://`) with `ORBIQ_ERR_INVALID_ARG`.
    static orbiq_status_t resolve(
        const std::string&   bundle_or_omoe_path,
        ResolvedModelBundle& out,
        std::string*         err_out = nullptr
    );
};

} // namespace orbiq::models

#endif // ORBIQ_MODELS_MODEL_BUNDLE_RESOLVER_H
