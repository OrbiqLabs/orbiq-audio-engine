#ifndef ORBIQ_MODELS_MODEL_RUNNER_H
#define ORBIQ_MODELS_MODEL_RUNNER_H

#include "orbiq/engine.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace orbiq::models {

struct ModelCapabilities {
    bool     supports_tts             = false;
    bool     supports_text_generation = false;
    bool     supports_voice_cloning   = false;
    uint32_t native_sample_rate       = 0u;
};

struct TtsRequest {
    std::string        text_utf8;
    orbiq_tts_params_t params{};
};

struct TextGenRequest {
    std::string        prompt_utf8;
    orbiq_gen_params_t params{};
};

// Pure OOP Layer-4 Model Runner interface (`Drama3Runner` in v1.0; MoE LLMs in v1.1).
class IModelRunner {
public:
    virtual ~IModelRunner() = default;

    virtual orbiq_status_t load(
        const std::string&          bundle_or_omoe_path,
        const orbiq_open_options_t& opts,
        std::string*                err_out = nullptr
    ) = 0;

    virtual void close() noexcept = 0;
    virtual bool is_loaded() const noexcept = 0;

    virtual ModelCapabilities  capabilities() const noexcept = 0;
    virtual orbiq_model_info_t model_info() const noexcept = 0;
    virtual orbiq_telemetry_t  last_telemetry() const noexcept = 0;

    virtual orbiq_status_t verify_weights(
        bool         full_sha256,
        std::string* err_out = nullptr
    ) const = 0;

    virtual orbiq_status_t synthesize_tts(
        const TtsRequest&    req,
        orbiq_pcm_callback_t pcm_cb,
        void*                user_data,
        orbiq_telemetry_t*   out_telemetry,
        std::string*         err_out = nullptr
    ) = 0;

    virtual orbiq_status_t generate_text(
        const TextGenRequest&  req,
        orbiq_token_callback_t tok_cb,
        void*                  user_data,
        orbiq_telemetry_t*     out_telemetry,
        std::string*           err_out = nullptr
    ) = 0;
};

} // namespace orbiq::models

#endif // ORBIQ_MODELS_MODEL_RUNNER_H
