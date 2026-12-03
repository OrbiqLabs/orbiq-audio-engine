#ifndef ORBIQ_API_ENGINE_IMPL_H
#define ORBIQ_API_ENGINE_IMPL_H

#include "models/model_runner.h"
#include "orbiq/engine.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace orbiq::api {

// Thread-local last error storage backing `orbiq_last_error()`.
void        set_thread_last_error(std::string msg);
const char* get_thread_last_error() noexcept;

// Resolves a local bundle directory or direct `.omoe` path (rejects remote URLs).
orbiq_status_t resolve_local_omoe_path(
    const std::string& bundle_or_omoe_path,
    std::string&       out_omoe_path,
    bool&              out_has_codec_pth,
    std::string*       err_out = nullptr
);

// Offline inspection / verification with zero GPU allocation.
orbiq_status_t inspect_local_path(
    const std::string&  bundle_or_omoe_path,
    orbiq_model_info_t* out_info,
    std::string*        err_out = nullptr
);

orbiq_status_t verify_local_path(
    const std::string& bundle_or_omoe_path,
    bool               full_sha256,
    std::string*       err_out = nullptr
);

// Concrete backing implementation for opaque `orbiq_engine_t`.
// Serializes GPU execution safely across concurrent C11 ABI / HTTP sessions.
class EngineImpl {
public:
    EngineImpl() = default;
    ~EngineImpl();

    EngineImpl(const EngineImpl&) = delete;
    EngineImpl& operator=(const EngineImpl&) = delete;

    orbiq_status_t open(
        const std::string&          bundle_or_omoe_path,
        const orbiq_open_options_t& opts,
        std::string*                err_out = nullptr
    );

    // Dependency-injection helper for unit tests using a custom `IModelRunner`.
    explicit EngineImpl(std::unique_ptr<models::IModelRunner> runner);

    void close() noexcept;
    bool is_open() const noexcept;

    orbiq_status_t inspect(orbiq_model_info_t* out_info) const;
    orbiq_status_t verify(bool full_sha256, std::string* err_out = nullptr) const;

    orbiq_status_t synthesize_tts(
        const char*               text_utf8,
        size_t                    text_len,
        const orbiq_tts_params_t* params,
        orbiq_pcm_callback_t      pcm_cb,
        void*                     user_data,
        orbiq_telemetry_t*        out_telemetry
    );

    orbiq_status_t generate_text(
        const char*               prompt_utf8,
        size_t                    prompt_len,
        const orbiq_gen_params_t* params,
        orbiq_token_callback_t    tok_cb,
        void*                     user_data,
        orbiq_telemetry_t*        out_telemetry
    );

    orbiq_status_t            last_telemetry(orbiq_telemetry_t* out_telemetry) const;
    const char*               last_error() const noexcept;
    models::ModelCapabilities capabilities() const noexcept;

private:
    mutable std::mutex                    exec_mu_;
    mutable std::mutex                    meta_mu_;
    std::unique_ptr<models::IModelRunner> runner_;
    orbiq_telemetry_t                     last_telemetry_{};
    std::string                           last_error_;

    void record_error(const std::string& msg);
};

// Concrete backing implementation for opaque `orbiq_session_t`.
class SessionImpl {
public:
    explicit SessionImpl(EngineImpl* engine) noexcept : engine_(engine) {}

    EngineImpl* engine() const noexcept { return engine_; }

    orbiq_status_t synthesize_tts(
        const char*               text_utf8,
        size_t                    text_len,
        const orbiq_tts_params_t* params,
        orbiq_pcm_callback_t      pcm_cb,
        void*                     user_data,
        orbiq_telemetry_t*        out_telemetry
    );

private:
    EngineImpl* engine_ = nullptr;
};

} // namespace orbiq::api

#endif // ORBIQ_API_ENGINE_IMPL_H
