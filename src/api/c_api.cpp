#include "api/engine_impl.h"
#include "orbiq/engine.h"

#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>

struct orbiq_engine {
    std::shared_ptr<orbiq::api::EngineImpl> impl;
};

struct orbiq_session {
    std::unique_ptr<orbiq::api::SessionImpl> impl;
};

namespace orbiq::api {

orbiq_engine_t* wrap_engine_impl_for_test(std::shared_ptr<EngineImpl> impl) {
    if (!impl) return nullptr;
    return new orbiq_engine{std::move(impl)};
}

} // namespace orbiq::api

namespace {

template <typename Fn>
orbiq_status_t guard_c_abi(Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        orbiq::api::set_thread_last_error("Out of host memory");
        return ORBIQ_ERR_OOM;
    } catch (const std::exception& ex) {
        orbiq::api::set_thread_last_error(ex.what());
        return ORBIQ_ERR_INTERNAL;
    } catch (...) {
        orbiq::api::set_thread_last_error("Unknown internal C++ exception");
        return ORBIQ_ERR_INTERNAL;
    }
}

} // namespace

extern "C" {

ORBIQ_API uint32_t orbiq_abi_version(void) {
    return ORBIQ_ABI_VERSION;
}

ORBIQ_API const char* orbiq_status_string(orbiq_status_t status) {
    switch (status) {
        case ORBIQ_OK:                 return "ORBIQ_OK";
        case ORBIQ_ERR_INVALID_ARG:    return "ORBIQ_ERR_INVALID_ARG";
        case ORBIQ_ERR_IO:             return "ORBIQ_ERR_IO";
        case ORBIQ_ERR_CORRUPT_FORMAT: return "ORBIQ_ERR_CORRUPT_FORMAT";
        case ORBIQ_ERR_UNSUPPORTED:    return "ORBIQ_ERR_UNSUPPORTED";
        case ORBIQ_ERR_OOM:            return "ORBIQ_ERR_OOM";
        case ORBIQ_ERR_CUDA:           return "ORBIQ_ERR_CUDA";
        case ORBIQ_ERR_NOT_FOUND:      return "ORBIQ_ERR_NOT_FOUND";
        case ORBIQ_ERR_CANCELLED:      return "ORBIQ_ERR_CANCELLED";
        case ORBIQ_ERR_INTERNAL:       return "ORBIQ_ERR_INTERNAL";
        default:                       return "ORBIQ_ERR_UNKNOWN";
    }
}

ORBIQ_API const char* orbiq_last_error(void) {
    return orbiq::api::get_thread_last_error();
}

ORBIQ_API void orbiq_open_options_default(orbiq_open_options_t* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->struct_size          = sizeof(orbiq_open_options_t);
    out->tier                 = ORBIQ_TIER_AUTO;
    out->vram_budget_mb       = 0u;
    out->max_seq_len          = 0u;
    out->max_batch_size       = 0u;
    out->cuda_device_id       = 0;
    out->verify_sha256        = 0u;
    out->enable_uva_zero_copy = 0u;
    out->disable_prefix_cache = 0u;
    out->disable_cuda_graph   = 0u;
    out->dac_chunk_frames     = 0u;
    out->reserved             = 0u;
}

ORBIQ_API void orbiq_tts_params_default(orbiq_tts_params_t* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->struct_size        = sizeof(orbiq_tts_params_t);
    out->sample_rate        = 44100u;
    out->temperature        = 0.7f;
    out->top_p              = 0.8f;
    out->top_k              = 30u;
    out->repetition_penalty = 1.1f;
    out->max_audio_frames   = 512u;
    out->reserved           = 0u;
    out->seed               = 42ULL;
}

ORBIQ_API void orbiq_gen_params_default(orbiq_gen_params_t* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->struct_size        = sizeof(orbiq_gen_params_t);
    out->max_new_tokens     = 256u;
    out->temperature        = 0.7f;
    out->top_p              = 0.9f;
    out->top_k              = 40u;
    out->repetition_penalty = 1.05f;
    out->seed               = 42ULL;
    out->stop_token_id      = -1;
    out->reserved           = 0u;
}

ORBIQ_API orbiq_status_t orbiq_inspect_path(
    const char*         bundle_or_omoe_path,
    orbiq_model_info_t* out_info
) {
    return guard_c_abi([&]() -> orbiq_status_t {
        if (!bundle_or_omoe_path || !out_info) {
            orbiq::api::set_thread_last_error("bundle_or_omoe_path and out_info must not be null");
            return ORBIQ_ERR_INVALID_ARG;
        }
        std::string err;
        const orbiq_status_t st = orbiq::api::inspect_local_path(bundle_or_omoe_path, out_info, &err);
        if (st != ORBIQ_OK) orbiq::api::set_thread_last_error(err.empty() ? orbiq_status_string(st) : err);
        return st;
    });
}

ORBIQ_API orbiq_status_t orbiq_verify_path(
    const char* bundle_or_omoe_path,
    int         verify_all_sha256
) {
    return guard_c_abi([&]() -> orbiq_status_t {
        if (!bundle_or_omoe_path) {
            orbiq::api::set_thread_last_error("bundle_or_omoe_path must not be null");
            return ORBIQ_ERR_INVALID_ARG;
        }
        std::string err;
        const orbiq_status_t st = orbiq::api::verify_local_path(
            bundle_or_omoe_path, verify_all_sha256 != 0, &err);
        if (st != ORBIQ_OK) orbiq::api::set_thread_last_error(err.empty() ? orbiq_status_string(st) : err);
        return st;
    });
}

ORBIQ_API orbiq_status_t orbiq_engine_open(
    const char*                 bundle_or_omoe_path,
    const orbiq_open_options_t* opts,
    orbiq_engine_t**            out_engine
) {
    return guard_c_abi([&]() -> orbiq_status_t {
        if (!bundle_or_omoe_path || !out_engine) {
            orbiq::api::set_thread_last_error("bundle_or_omoe_path and out_engine must not be null");
            return ORBIQ_ERR_INVALID_ARG;
        }
        *out_engine = nullptr;

        orbiq_open_options_t eff_opts{};
        if (opts) {
            if (opts->struct_size != sizeof(orbiq_open_options_t)) {
                orbiq::api::set_thread_last_error("opts->struct_size mismatch");
                return ORBIQ_ERR_INVALID_ARG;
            }
            eff_opts = *opts;
        } else {
            orbiq_open_options_default(&eff_opts);
        }

        auto impl = std::make_shared<orbiq::api::EngineImpl>();
        std::string err;
        const orbiq_status_t st = impl->open(bundle_or_omoe_path, eff_opts, &err);
        if (st != ORBIQ_OK) {
            orbiq::api::set_thread_last_error(err.empty() ? orbiq_status_string(st) : err);
            return st;
        }

        auto* handle = new orbiq_engine{std::move(impl)};
        *out_engine = handle;
        return ORBIQ_OK;
    });
}

ORBIQ_API void orbiq_engine_close(orbiq_engine_t* engine) {
    if (!engine) return;
    try {
        auto impl = std::move(engine->impl);
        delete engine;
        if (impl) impl->close();
    } catch (...) {
        delete engine;
    }
}

ORBIQ_API orbiq_status_t orbiq_engine_inspect(
    const orbiq_engine_t* engine,
    orbiq_model_info_t*   out_info
) {
    return guard_c_abi([&]() -> orbiq_status_t {
        auto impl = engine ? engine->impl : nullptr;
        if (!impl) {
            orbiq::api::set_thread_last_error("Invalid engine handle");
            return ORBIQ_ERR_INVALID_ARG;
        }
        return impl->inspect(out_info);
    });
}

ORBIQ_API orbiq_status_t orbiq_engine_verify(
    const orbiq_engine_t* engine,
    int                   verify_all_sha256
) {
    return guard_c_abi([&]() -> orbiq_status_t {
        auto impl = engine ? engine->impl : nullptr;
        if (!impl) {
            orbiq::api::set_thread_last_error("Invalid engine handle");
            return ORBIQ_ERR_INVALID_ARG;
        }
        std::string err;
        return impl->verify(verify_all_sha256 != 0, &err);
    });
}

ORBIQ_API orbiq_status_t orbiq_engine_synthesize_tts(
    orbiq_engine_t*           engine,
    const char*               text_utf8,
    size_t                    text_len,
    const orbiq_tts_params_t* params,
    orbiq_pcm_callback_t      pcm_cb,
    void*                     user_data,
    orbiq_telemetry_t*        out_telemetry
) {
    return guard_c_abi([&]() -> orbiq_status_t {
        auto impl = engine ? engine->impl : nullptr;
        if (!impl) {
            orbiq::api::set_thread_last_error("Invalid engine handle");
            return ORBIQ_ERR_INVALID_ARG;
        }
        return impl->synthesize_tts(
            text_utf8, text_len, params, pcm_cb, user_data, out_telemetry);
    });
}

ORBIQ_API orbiq_status_t orbiq_engine_generate(
    orbiq_engine_t*           engine,
    const char*               prompt_utf8,
    size_t                    prompt_len,
    const orbiq_gen_params_t* params,
    orbiq_token_callback_t    tok_cb,
    void*                     user_data,
    orbiq_telemetry_t*        out_telemetry
) {
    return guard_c_abi([&]() -> orbiq_status_t {
        auto impl = engine ? engine->impl : nullptr;
        if (!impl) {
            orbiq::api::set_thread_last_error("Invalid engine handle");
            return ORBIQ_ERR_INVALID_ARG;
        }
        return impl->generate_text(
            prompt_utf8, prompt_len, params, tok_cb, user_data, out_telemetry);
    });
}

ORBIQ_API orbiq_status_t orbiq_engine_last_telemetry(
    const orbiq_engine_t* engine,
    orbiq_telemetry_t*    out_telemetry
) {
    return guard_c_abi([&]() -> orbiq_status_t {
        auto impl = engine ? engine->impl : nullptr;
        if (!impl) {
            orbiq::api::set_thread_last_error("Invalid engine handle");
            return ORBIQ_ERR_INVALID_ARG;
        }
        return impl->last_telemetry(out_telemetry);
    });
}

ORBIQ_API const char* orbiq_engine_last_error(const orbiq_engine_t* engine) {
    auto impl = engine ? engine->impl : nullptr;
    if (!impl) return orbiq::api::get_thread_last_error();
    return impl->last_error();
}

ORBIQ_API orbiq_status_t orbiq_session_create(
    orbiq_engine_t*   engine,
    orbiq_session_t** out_session
) {
    return guard_c_abi([&]() -> orbiq_status_t {
        auto impl = engine ? engine->impl : nullptr;
        if (!impl || !out_session) {
            orbiq::api::set_thread_last_error("engine and out_session must not be null");
            return ORBIQ_ERR_INVALID_ARG;
        }
        *out_session = nullptr;
        auto sess = std::make_unique<orbiq::api::SessionImpl>(std::move(impl));
        *out_session = new orbiq_session{std::move(sess)};
        return ORBIQ_OK;
    });
}

ORBIQ_API void orbiq_session_close(orbiq_session_t* session) {
    delete session;
}

ORBIQ_API orbiq_status_t orbiq_session_synthesize_tts(
    orbiq_session_t*          session,
    const char*               text_utf8,
    size_t                    text_len,
    const orbiq_tts_params_t* params,
    orbiq_pcm_callback_t      pcm_cb,
    void*                     user_data,
    orbiq_telemetry_t*        out_telemetry
) {
    return guard_c_abi([&]() -> orbiq_status_t {
        if (!session || !session->impl) {
            orbiq::api::set_thread_last_error("Invalid session handle");
            return ORBIQ_ERR_INVALID_ARG;
        }
        return session->impl->synthesize_tts(
            text_utf8, text_len, params, pcm_cb, user_data, out_telemetry);
    });
}

} // extern "C"
