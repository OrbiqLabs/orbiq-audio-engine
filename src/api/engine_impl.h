#ifndef ORBIQ_API_ENGINE_IMPL_H
#define ORBIQ_API_ENGINE_IMPL_H

#include "models/model_runner.h"
#include "orbiq/engine.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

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
        orbiq_telemetry_t*        out_telemetry,
        std::atomic<bool>*        cancel_flag = nullptr
    );

    void notify_cancel() noexcept;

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
    mutable std::mutex                    state_mu_;
    mutable std::condition_variable       state_cv_;
    mutable std::mutex                    meta_mu_;
    std::unique_ptr<models::IModelRunner> runner_;
    bool                                  runner_active_       = false;
    bool                                  closing_             = false;
    mutable bool                          exclusive_op_active_ = false;
    models::ModelCapabilities             active_caps_{};
    mutable uint32_t                      active_inflight_     = 0u;
    std::vector<std::atomic<bool>*>       active_cancel_flags_;

    bool                                  open_cached_ = false;
    orbiq_model_info_t                    cached_model_info_{};
    models::ModelCapabilities             cached_caps_{};
    orbiq_telemetry_t                     last_telemetry_{};
    std::string                           last_error_;

    void record_error(const std::string& msg);
    void refresh_metadata_locked() noexcept;
    void drain_and_close_runner_locked() noexcept;
};

// Concrete backing implementation for opaque `orbiq_session_t`.
// Holds a `std::shared_ptr<EngineImpl>` so out-of-order `orbiq_engine_close()` before
// `orbiq_session_close()` never causes a use-after-free.
class SessionImpl {
public:
    explicit SessionImpl(std::shared_ptr<EngineImpl> engine) noexcept : engine_(std::move(engine)) {}

    EngineImpl* engine() const noexcept { return engine_.get(); }

    void cancel() noexcept;
    bool is_cancelled() const noexcept { return cancel_flag_.load(std::memory_order_acquire); }

    orbiq_status_t synthesize_tts(
        const char*               text_utf8,
        size_t                    text_len,
        const orbiq_tts_params_t* params,
        orbiq_pcm_callback_t      pcm_cb,
        void*                     user_data,
        orbiq_telemetry_t*        out_telemetry
    );

private:
    std::shared_ptr<EngineImpl> engine_;
    std::atomic<bool>           cancel_flag_{false};
};

// Internal C++ test factory (not part of the public C11 ABI) wrapping a custom `EngineImpl`
// (e.g. with a mock `IModelRunner`) into an opaque `orbiq_engine_t*` owned via `orbiq_engine_close()`.
orbiq_engine_t* wrap_engine_impl_for_test(std::shared_ptr<EngineImpl> impl);

} // namespace orbiq::api

#endif // ORBIQ_API_ENGINE_IMPL_H
