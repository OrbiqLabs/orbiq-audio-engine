#include "api/engine_impl.h"

#include "format/omoe_reader.h"
#include "models/drama3/drama3_runner.h"

#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>

namespace orbiq::api {

namespace {

thread_local std::string g_thread_last_error;
thread_local std::string g_thread_engine_last_error;

void copy_cstr(char* dst, size_t dst_cap, std::string_view src) noexcept {
    if (!dst || dst_cap == 0u) return;
    const size_t n = (src.size() < dst_cap - 1u) ? src.size() : (dst_cap - 1u);
    if (n > 0u) std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

bool is_blank_utf8(std::string_view s) noexcept {
    for (unsigned char c : s) {
        if (c > 0x20u) return false;
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\v' && c != '\f') {
            return false;
        }
    }
    return true;
}

bool has_remote_scheme(std::string_view p) noexcept {
    return p.rfind("http://", 0) == 0 ||
           p.rfind("https://", 0) == 0 ||
           p.rfind("hf://", 0) == 0;
}

} // namespace

void set_thread_last_error(std::string msg) {
    g_thread_last_error = std::move(msg);
}

const char* get_thread_last_error() noexcept {
    return g_thread_last_error.c_str();
}

orbiq_status_t resolve_local_omoe_path(
    const std::string& bundle_or_omoe_path,
    std::string&       out_omoe_path,
    bool&              out_has_codec_pth,
    std::string*       err_out
) {
    out_omoe_path.clear();
    out_has_codec_pth = false;

    if (bundle_or_omoe_path.empty() || is_blank_utf8(bundle_or_omoe_path)) {
        if (err_out) *err_out = "Model path must not be empty";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (has_remote_scheme(bundle_or_omoe_path)) {
        if (err_out) {
            *err_out = "Native C++ runtime loads local paths only; use python orbiq_engine.OrbiqEngine.from_pretrained() for HuggingFace downloads";
        }
        return ORBIQ_ERR_INVALID_ARG;
    }

    models::drama3::Drama3Config cfg{};
    const orbiq_status_t rp = models::drama3::Drama3Config::resolve_paths(bundle_or_omoe_path, cfg, err_out);
    if (rp != ORBIQ_OK) {
        return (rp == ORBIQ_ERR_NOT_FOUND) ? ORBIQ_ERR_IO : rp;
    }
    out_omoe_path     = cfg.omoe_path;
    out_has_codec_pth = cfg.has_audio_codec;
    return ORBIQ_OK;
}

orbiq_status_t inspect_local_path(
    const std::string&  bundle_or_omoe_path,
    orbiq_model_info_t* out_info,
    std::string*        err_out
) {
    if (!out_info) {
        if (err_out) *err_out = "out_info must not be null";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (out_info->struct_size != 0u && out_info->struct_size != sizeof(orbiq_model_info_t)) {
        if (err_out) *err_out = "out_info->struct_size mismatch";
        return ORBIQ_ERR_INVALID_ARG;
    }

    std::string omoe_path;
    bool has_codec = false;
    orbiq_status_t st = resolve_local_omoe_path(bundle_or_omoe_path, omoe_path, has_codec, err_out);
    if (st != ORBIQ_OK) return st;

    format::OmoeReader reader;
    st = reader.open(omoe_path, err_out);
    if (st != ORBIQ_OK) return st;

    std::memset(out_info, 0, sizeof(*out_info));
    out_info->struct_size       = sizeof(orbiq_model_info_t);
    out_info->format_version    = reader.header().format_version;
    out_info->flags             = reader.header().flags;
    out_info->active_tier       = ORBIQ_TIER_AUTO;
    out_info->tensor_count      = static_cast<uint64_t>(reader.tensor_count());
    out_info->codec_table_count = static_cast<uint32_t>(reader.codec_tables().size());
    out_info->has_audio_codec   = has_codec ? 1u : 0u;
    out_info->model_file_bytes  = reader.file_size_bytes();

    const auto& mm = reader.header().model_metadata;
    if (mm.is_object()) {
        if (const auto* v = mm.find("num_layers"))            out_info->num_layers = static_cast<uint32_t>(v->as_uint64());
        if (const auto* v = mm.find("hidden_size"))           out_info->hidden_size = static_cast<uint32_t>(v->as_uint64());
        if (const auto* v = mm.find("moe_intermediate_size")) out_info->moe_intermediate_size = static_cast<uint32_t>(v->as_uint64());
        if (const auto* v = mm.find("vocab_size"))            out_info->vocab_size = static_cast<uint32_t>(v->as_uint64());
        if (const auto* v = mm.find("num_experts"))           out_info->num_experts = static_cast<uint32_t>(v->as_uint64());
        if (const auto* v = mm.find("top_k"))                 out_info->top_k = static_cast<uint32_t>(v->as_uint64());
        if (const auto* v = mm.find("architecture"))          copy_cstr(out_info->architecture, sizeof(out_info->architecture), v->as_string());
        if (const auto* v = mm.find("recipe"))                copy_cstr(out_info->recipe, sizeof(out_info->recipe), v->as_string());
        else if (const auto* v2 = mm.find("release_profile")) copy_cstr(out_info->recipe, sizeof(out_info->recipe), v2->as_string());
    }
    if (out_info->vocab_size == 0u) {
        if (const auto* emb = reader.find_tensor("model.language_model.embed_tokens.weight")) {
            if (!emb->shape.empty() && emb->shape[0] > 0) {
                out_info->vocab_size = static_cast<uint32_t>(emb->shape[0]);
            }
        }
    }
    const omoe_codec_id_t moe_cid = format::parse_omoe_codec_id(reader.header().default_moe_codec);
    const omoe_codec_id_t sh_cid  = format::parse_omoe_codec_id(reader.header().shared_expert_codec);
    copy_cstr(out_info->default_moe_codec, sizeof(out_info->default_moe_codec),
              (moe_cid != OMOE_CODEC_UNKNOWN) ? format::codec_id_to_string(moe_cid) : std::string_view(reader.header().default_moe_codec));
    copy_cstr(out_info->shared_expert_codec, sizeof(out_info->shared_expert_codec),
              (sh_cid != OMOE_CODEC_UNKNOWN) ? format::codec_id_to_string(sh_cid) : std::string_view(reader.header().shared_expert_codec));
    return ORBIQ_OK;
}

orbiq_status_t verify_local_path(
    const std::string& bundle_or_omoe_path,
    bool               full_sha256,
    std::string*       err_out
) {
    std::string omoe_path;
    bool has_codec = false;
    orbiq_status_t st = resolve_local_omoe_path(bundle_or_omoe_path, omoe_path, has_codec, err_out);
    if (st != ORBIQ_OK) return st;

    format::OmoeReader reader;
    st = reader.open(omoe_path, err_out);
    if (st != ORBIQ_OK) return st;
    return reader.verify_integrity(full_sha256, err_out);
}

// =============================================================================
// EngineImpl
// =============================================================================

EngineImpl::EngineImpl(std::unique_ptr<models::IModelRunner> runner)
    : runner_(std::move(runner)) {
    refresh_metadata_locked();
}

EngineImpl::~EngineImpl() {
    close();
}

void EngineImpl::refresh_metadata_locked() noexcept {
    const bool open_now = (runner_ != nullptr && runner_->is_loaded());
    orbiq_model_info_t info{};
    models::ModelCapabilities caps{};
    if (open_now) {
        info = runner_->model_info();
        info.struct_size = sizeof(orbiq_model_info_t);
        caps = runner_->capabilities();
    }
    std::lock_guard<std::mutex> lk(meta_mu_);
    open_cached_       = open_now;
    cached_model_info_ = info;
    cached_caps_       = caps;
}

void EngineImpl::record_error(const std::string& msg) {
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        last_error_ = msg;
    }
    set_thread_last_error(msg);
}

orbiq_status_t EngineImpl::open(
    const std::string&          bundle_or_omoe_path,
    const orbiq_open_options_t& opts,
    std::string*                err_out
) {
    if (opts.tier > ORBIQ_TIER_H) {
        const std::string err = "Invalid orbiq_tier_t value";
        record_error(err);
        if (err_out) *err_out = err;
        return ORBIQ_ERR_INVALID_ARG;
    }

    std::string omoe_path;
    bool has_codec = false;
    std::string err;
    orbiq_status_t st = resolve_local_omoe_path(bundle_or_omoe_path, omoe_path, has_codec, &err);
    if (st != ORBIQ_OK) {
        record_error(err);
        if (err_out) *err_out = err;
        return st;
    }

    std::lock_guard<std::mutex> lk(exec_mu_);
    // Release any previously loaded runner BEFORE loading the new one so VRAM is freed first.
    if (runner_) {
        runner_->close();
        runner_.reset();
        refresh_metadata_locked();
    }

    auto runner = models::create_drama3_runner();
    if (!runner) {
        err = "Failed to allocate Drama3Runner";
        record_error(err);
        if (err_out) *err_out = err;
        return ORBIQ_ERR_INTERNAL;
    }

    st = runner->load(bundle_or_omoe_path, opts, &err);
    if (st != ORBIQ_OK) {
        if (err.empty()) err = orbiq_status_string(st);
        record_error(err);
        if (err_out) *err_out = err;
        return st;
    }

    runner_ = std::move(runner);
    refresh_metadata_locked();
    {
        std::lock_guard<std::mutex> mlk(meta_mu_);
        last_error_.clear();
        std::memset(&last_telemetry_, 0, sizeof(last_telemetry_));
        last_telemetry_.struct_size = sizeof(orbiq_telemetry_t);
    }
    return ORBIQ_OK;
}

void EngineImpl::close() noexcept {
    std::lock_guard<std::mutex> lk(exec_mu_);
    if (runner_) {
        runner_->close();
        runner_.reset();
    }
    refresh_metadata_locked();
}

bool EngineImpl::is_open() const noexcept {
    std::lock_guard<std::mutex> lk(meta_mu_);
    return open_cached_;
}

orbiq_status_t EngineImpl::inspect(orbiq_model_info_t* out_info) const {
    if (!out_info) {
        set_thread_last_error("out_info must not be null");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (out_info->struct_size != 0u && out_info->struct_size != sizeof(orbiq_model_info_t)) {
        set_thread_last_error("out_info->struct_size mismatch");
        return ORBIQ_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lk(meta_mu_);
    if (!open_cached_) {
        set_thread_last_error("Engine is not loaded");
        return ORBIQ_ERR_INVALID_ARG;
    }
    *out_info = cached_model_info_;
    out_info->struct_size = sizeof(orbiq_model_info_t);
    return ORBIQ_OK;
}

orbiq_status_t EngineImpl::verify(bool full_sha256, std::string* err_out) const {
    std::lock_guard<std::mutex> lk(exec_mu_);
    if (!runner_ || !runner_->is_loaded()) {
        const std::string msg = "Engine is not loaded";
        set_thread_last_error(msg);
        if (err_out) *err_out = msg;
        return ORBIQ_ERR_INVALID_ARG;
    }
    std::string err;
    const orbiq_status_t st = runner_->verify_weights(full_sha256, &err);
    if (st != ORBIQ_OK) {
        if (err.empty()) err = orbiq_status_string(st);
        set_thread_last_error(err);
        if (err_out) *err_out = err;
    }
    return st;
}

orbiq_status_t EngineImpl::synthesize_tts(
    const char*               text_utf8,
    size_t                    text_len,
    const orbiq_tts_params_t* params,
    orbiq_pcm_callback_t      pcm_cb,
    void*                     user_data,
    orbiq_telemetry_t*        out_telemetry
) {
    if (!text_utf8) {
        record_error("TTS prompt text_utf8 must not be null");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (!pcm_cb) {
        record_error("TTS pcm_cb must not be null");
        return ORBIQ_ERR_INVALID_ARG;
    }
    const size_t eff_len = (text_len > 0u) ? text_len : std::strlen(text_utf8);
    const std::string_view prompt_sv(text_utf8, eff_len);
    if (prompt_sv.empty() || is_blank_utf8(prompt_sv)) {
        record_error("TTS prompt must not be empty or blank");
        return ORBIQ_ERR_INVALID_ARG;
    }

    if (out_telemetry && out_telemetry->struct_size != 0u &&
        out_telemetry->struct_size != sizeof(orbiq_telemetry_t)) {
        record_error("out_telemetry->struct_size mismatch");
        return ORBIQ_ERR_INVALID_ARG;
    }

    orbiq_tts_params_t eff_params{};
    if (params) {
        if (params->struct_size != sizeof(orbiq_tts_params_t)) {
            record_error("params->struct_size mismatch");
            return ORBIQ_ERR_INVALID_ARG;
        }
        eff_params = *params;
    } else {
        orbiq_tts_params_default(&eff_params);
    }

    if (!std::isfinite(eff_params.temperature) || eff_params.temperature < 0.0f ||
        !std::isfinite(eff_params.top_p) || eff_params.top_p < 0.0f || eff_params.top_p > 1.0f ||
        !std::isfinite(eff_params.repetition_penalty) || eff_params.repetition_penalty < 0.0f) {
        record_error("Invalid TTS sampling hyperparameters");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (eff_params.reference_wav_len > 0u && !eff_params.reference_wav_bytes) {
        record_error("reference_wav_bytes is null with non-zero reference_wav_len");
        return ORBIQ_ERR_INVALID_ARG;
    }

    models::TtsRequest req{};
    req.text_utf8.assign(prompt_sv.data(), prompt_sv.size());
    req.params = eff_params;

    orbiq_telemetry_t tel{};
    tel.struct_size = sizeof(orbiq_telemetry_t);
    std::string err;

    orbiq_status_t st = ORBIQ_OK;
    {
        std::lock_guard<std::mutex> lk(exec_mu_);
        if (!runner_ || !runner_->is_loaded()) {
            record_error("Engine is not loaded");
            return ORBIQ_ERR_INVALID_ARG;
        }
        st = runner_->synthesize_tts(req, pcm_cb, user_data, &tel, &err);
        refresh_metadata_locked();
    }

    tel.struct_size = sizeof(orbiq_telemetry_t);
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        last_telemetry_ = tel;
    }
    if (out_telemetry) {
        *out_telemetry = tel;
    }
    if (st != ORBIQ_OK) {
        if (err.empty()) err = orbiq_status_string(st);
        record_error(err);
    }
    return st;
}

orbiq_status_t EngineImpl::generate_text(
    const char*               prompt_utf8,
    size_t                    prompt_len,
    const orbiq_gen_params_t* params,
    orbiq_token_callback_t    tok_cb,
    void*                     user_data,
    orbiq_telemetry_t*        out_telemetry
) {
    if (!prompt_utf8 || !tok_cb) {
        record_error("prompt_utf8 and tok_cb must not be null");
        return ORBIQ_ERR_INVALID_ARG;
    }
    const size_t eff_len = (prompt_len > 0u) ? prompt_len : std::strlen(prompt_utf8);
    const std::string_view prompt_sv(prompt_utf8, eff_len);
    if (prompt_sv.empty() || is_blank_utf8(prompt_sv)) {
        record_error("Prompt must not be empty or blank");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (out_telemetry && out_telemetry->struct_size != 0u &&
        out_telemetry->struct_size != sizeof(orbiq_telemetry_t)) {
        record_error("out_telemetry->struct_size mismatch");
        return ORBIQ_ERR_INVALID_ARG;
    }

    orbiq_gen_params_t eff_params{};
    if (params) {
        if (params->struct_size != sizeof(orbiq_gen_params_t)) {
            record_error("params->struct_size mismatch");
            return ORBIQ_ERR_INVALID_ARG;
        }
        eff_params = *params;
    } else {
        orbiq_gen_params_default(&eff_params);
    }

    if (!std::isfinite(eff_params.temperature) || eff_params.temperature < 0.0f ||
        !std::isfinite(eff_params.top_p) || eff_params.top_p < 0.0f || eff_params.top_p > 1.0f ||
        !std::isfinite(eff_params.repetition_penalty) || eff_params.repetition_penalty < 0.0f) {
        record_error("Invalid text generation sampling hyperparameters");
        return ORBIQ_ERR_INVALID_ARG;
    }

    models::TextGenRequest req{};
    req.prompt_utf8.assign(prompt_sv.data(), prompt_sv.size());
    req.params = eff_params;

    orbiq_telemetry_t tel{};
    tel.struct_size = sizeof(orbiq_telemetry_t);
    std::string err;

    orbiq_status_t st = ORBIQ_OK;
    {
        std::lock_guard<std::mutex> lk(exec_mu_);
        if (!runner_ || !runner_->is_loaded()) {
            record_error("Engine is not loaded");
            return ORBIQ_ERR_INVALID_ARG;
        }
        st = runner_->generate_text(req, tok_cb, user_data, &tel, &err);
        refresh_metadata_locked();
    }

    tel.struct_size = sizeof(orbiq_telemetry_t);
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        last_telemetry_ = tel;
    }
    if (out_telemetry) {
        *out_telemetry = tel;
    }
    if (st != ORBIQ_OK) {
        if (err.empty()) err = orbiq_status_string(st);
        record_error(err);
    }
    return st;
}

orbiq_status_t EngineImpl::last_telemetry(orbiq_telemetry_t* out_telemetry) const {
    if (!out_telemetry) return ORBIQ_ERR_INVALID_ARG;
    if (out_telemetry->struct_size != 0u && out_telemetry->struct_size != sizeof(orbiq_telemetry_t)) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lk(meta_mu_);
    *out_telemetry = last_telemetry_;
    out_telemetry->struct_size = sizeof(orbiq_telemetry_t);
    return ORBIQ_OK;
}

const char* EngineImpl::last_error() const noexcept {
    try {
        std::lock_guard<std::mutex> lk(meta_mu_);
        g_thread_engine_last_error = last_error_;
        return g_thread_engine_last_error.c_str();
    } catch (...) {
        return "";
    }
}

models::ModelCapabilities EngineImpl::capabilities() const noexcept {
    std::lock_guard<std::mutex> lk(meta_mu_);
    if (!open_cached_) return {};
    return cached_caps_;
}

orbiq_status_t SessionImpl::synthesize_tts(
    const char*               text_utf8,
    size_t                    text_len,
    const orbiq_tts_params_t* params,
    orbiq_pcm_callback_t      pcm_cb,
    void*                     user_data,
    orbiq_telemetry_t*        out_telemetry
) {
    if (!engine_) {
        set_thread_last_error("Invalid session handle");
        return ORBIQ_ERR_INVALID_ARG;
    }
    return engine_->synthesize_tts(text_utf8, text_len, params, pcm_cb, user_data, out_telemetry);
}

} // namespace orbiq::api
