#include "api/engine_impl.h"

#include "core/json_reader.h"
#include "format/omoe_reader.h"
#include "models/model_bundle_resolver.h"
#include "models/model_registry.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

namespace orbiq::models::drama3 {
void register_drama3_architecture();
} // namespace orbiq::models::drama3

namespace orbiq::api {

namespace {

thread_local std::string g_thread_last_error;
thread_local std::string g_thread_engine_last_error;

void ensure_builtin_architectures_registered() {
    static std::once_flag once;
    std::call_once(once, []() {
        models::drama3::register_drama3_architecture();
    });
}

void copy_cstr(char* dst, size_t dst_cap, std::string_view src) noexcept {
    if (!dst || dst_cap == 0u) return;
    const size_t n = (src.size() < dst_cap - 1u) ? src.size() : (dst_cap - 1u);
    if (n > 0u) std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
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

    models::ResolvedModelBundle resolved{};
    const orbiq_status_t st = models::ModelBundleResolver::resolve(
        bundle_or_omoe_path, resolved, err_out);
    if (st != ORBIQ_OK) return st;

    out_omoe_path     = std::move(resolved.omoe_path);
    out_has_codec_pth = resolved.has_audio_codec;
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

    ensure_builtin_architectures_registered();

    models::ResolvedModelBundle resolved{};
    orbiq_status_t st = models::ModelBundleResolver::resolve(bundle_or_omoe_path, resolved, err_out);
    if (st != ORBIQ_OK) return st;

    format::OmoeReader reader;
    st = reader.open(resolved.omoe_path, err_out);
    if (st != ORBIQ_OK) return st;

    std::string detected_arch;
    core::JsonValue config_json;
    const core::JsonValue* cfg_ptr = nullptr;
    if (models::detect_model_architecture(
            reader, resolved.config_path, detected_arch,
            resolved.config_path.empty() ? nullptr : &config_json, nullptr) == ORBIQ_OK &&
        config_json.is_object()) {
        cfg_ptr = &config_json;
    }

    const auto arch_desc = models::ModelArchitectureRegistry::instance().find(detected_arch);
    const models::LayerTopologySpec topo = models::resolve_layer_topology(
        arch_desc ? &(*arch_desc) : nullptr, reader, cfg_ptr, resolved.has_audio_codec ? 1ULL : 0ULL);

    std::memset(out_info, 0, sizeof(*out_info));
    out_info->struct_size       = sizeof(orbiq_model_info_t);
    out_info->format_version    = reader.header().format_version;
    out_info->flags             = reader.header().flags;
    out_info->active_tier       = ORBIQ_TIER_AUTO;
    out_info->tensor_count      = static_cast<uint64_t>(reader.tensor_count());
    out_info->codec_table_count = static_cast<uint32_t>(reader.codec_tables().size());
    out_info->has_audio_codec   = resolved.has_audio_codec ? 1u : 0u;
    out_info->model_file_bytes  = reader.file_size_bytes();

    out_info->num_layers            = topo.num_layers;
    out_info->hidden_size           = topo.hidden_size;
    out_info->moe_intermediate_size = topo.moe_intermediate_size;
    out_info->num_experts           = topo.num_experts_per_layer;

    const core::JsonValue* cfg_fields = nullptr;
    if (cfg_ptr) {
        if (const auto* tc = cfg_ptr->find("text_config"); tc && tc->is_object()) {
            cfg_fields = tc;
        } else {
            cfg_fields = cfg_ptr;
        }
    }
    if (cfg_fields) {
        if (const auto* v = cfg_fields->find("vocab_size")) {
            out_info->vocab_size = static_cast<uint32_t>(v->as_uint64(out_info->vocab_size));
        }
        if (const auto* v = cfg_fields->find("num_experts_per_tok")) {
            out_info->top_k = static_cast<uint32_t>(v->as_uint64(out_info->top_k));
        }
    }

    const auto& mm = reader.header().model_metadata;
    if (mm.is_object()) {
        if (const auto* v = mm.find("vocab_size"))            out_info->vocab_size = static_cast<uint32_t>(v->as_uint64(out_info->vocab_size));
        if (const auto* v = mm.find("top_k"))                 out_info->top_k = static_cast<uint32_t>(v->as_uint64(out_info->top_k));
        if (const auto* v = mm.find("num_experts_per_tok"))   out_info->top_k = static_cast<uint32_t>(v->as_uint64(out_info->top_k));
        if (const auto* v = mm.find("recipe"))                copy_cstr(out_info->recipe, sizeof(out_info->recipe), models::ModelBundleResolver::canonicalize_quant_alias(v->as_string()));
        else if (const auto* v2 = mm.find("release_profile")) copy_cstr(out_info->recipe, sizeof(out_info->recipe), models::ModelBundleResolver::canonicalize_quant_alias(v2->as_string()));
    }
    if (!detected_arch.empty()) {
        copy_cstr(out_info->architecture, sizeof(out_info->architecture), detected_arch);
    }

    if (out_info->vocab_size == 0u) {
        auto try_embed = [&](std::string_view tname) {
            if (out_info->vocab_size != 0u) return;
            if (const auto* emb = reader.find_tensor(tname)) {
                if (!emb->shape.empty() && emb->shape[0] > 0) {
                    out_info->vocab_size = static_cast<uint32_t>(emb->shape[0]);
                }
            }
        };
        if (arch_desc) {
            for (const auto& tname : arch_desc->embed_tensor_names) try_embed(tname);
        }
        try_embed("model.language_model.embed_tokens.weight");
        try_embed("model.embed_tokens.weight");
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
    {
        std::lock_guard<std::mutex> slk(state_mu_);
        runner_active_ = (runner_ != nullptr && runner_->is_loaded());
        active_caps_   = runner_active_ ? runner_->capabilities() : models::ModelCapabilities{};
    }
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

void EngineImpl::drain_and_close_runner_locked() noexcept {
    {
        std::unique_lock<std::mutex> slk(state_mu_);
        closing_       = true;
        runner_active_ = false;
        for (std::atomic<bool>* cf : active_cancel_flags_) {
            if (cf) cf->store(true, std::memory_order_release);
        }
        state_cv_.notify_all();
        state_cv_.wait(slk, [this]() { return active_inflight_ == 0u; });
    }
    if (runner_) {
        runner_->close();
        runner_.reset();
    }
    refresh_metadata_locked();
    {
        std::lock_guard<std::mutex> slk(state_mu_);
        active_caps_ = models::ModelCapabilities{};
        closing_     = false;
    }
    state_cv_.notify_all();
}

void EngineImpl::notify_cancel() noexcept {
    std::lock_guard<std::mutex> slk(state_mu_);
    state_cv_.notify_all();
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

    ensure_builtin_architectures_registered();

    models::ResolvedModelBundle resolved{};
    std::string err;
    orbiq_status_t st = models::ModelBundleResolver::resolve(bundle_or_omoe_path, resolved, &err);
    if (st != ORBIQ_OK) {
        record_error(err);
        if (err_out) *err_out = err;
        return st;
    }

    std::string arch;
    {
        format::OmoeReader probe_reader;
        st = probe_reader.open(resolved.omoe_path, &err);
        if (st != ORBIQ_OK) {
            record_error(err);
            if (err_out) *err_out = err;
            return st;
        }
        st = models::detect_model_architecture(
            probe_reader, resolved.config_path, arch, nullptr, &err);
        if (st != ORBIQ_OK) {
            record_error(err);
            if (err_out) *err_out = err;
            return st;
        }
    }

    std::unique_ptr<models::IModelRunner> runner;
    st = models::ModelArchitectureRegistry::instance().create_runner(arch, runner, &err);
    if (st != ORBIQ_OK) {
        record_error(err);
        if (err_out) *err_out = err;
        return st;
    }

    std::lock_guard<std::mutex> lk(exec_mu_);
    // Drain and release any previously loaded runner BEFORE loading the new one so VRAM is freed first.
    if (runner_) {
        drain_and_close_runner_locked();
    }

    st = runner->load(bundle_or_omoe_path, opts, &err);
    if (st != ORBIQ_OK) {
        if (err.empty()) err = orbiq_status_string(st);
        record_error(err);
        if (err_out) *err_out = err;
        return st;
    }

    runner_ = std::move(runner);
    {
        std::lock_guard<std::mutex> slk(state_mu_);
        runner_active_ = runner_->is_loaded();
        active_caps_   = runner_active_ ? runner_->capabilities() : models::ModelCapabilities{};
        closing_       = false;
    }
    refresh_metadata_locked();
    state_cv_.notify_all();
    {
        std::lock_guard<std::mutex> mlk(meta_mu_);
        last_error_.clear();
        std::memset(&last_telemetry_, 0, sizeof(last_telemetry_));
        last_telemetry_.struct_size = sizeof(orbiq_telemetry_t);
    }
    return ORBIQ_OK;
}

void EngineImpl::close() noexcept {
    {
        std::lock_guard<std::mutex> slk(state_mu_);
        closing_       = true;
        runner_active_ = false;
        for (std::atomic<bool>* cf : active_cancel_flags_) {
            if (cf) cf->store(true, std::memory_order_release);
        }
        state_cv_.notify_all();
    }
    std::lock_guard<std::mutex> lk(exec_mu_);
    drain_and_close_runner_locked();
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
    struct ExclusiveOpGuard {
        const EngineImpl* self;
        explicit ExclusiveOpGuard(const EngineImpl* s) : self(s) {
            std::unique_lock<std::mutex> slk(self->state_mu_);
            self->exclusive_op_active_ = true;
            self->state_cv_.notify_all();
            self->state_cv_.wait(slk, [this]() { return self->active_inflight_ == 0u; });
        }
        ~ExclusiveOpGuard() {
            {
                std::lock_guard<std::mutex> slk(self->state_mu_);
                self->exclusive_op_active_ = false;
            }
            self->state_cv_.notify_all();
        }
    } ex_guard{this};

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
    orbiq_telemetry_t*        out_telemetry,
    std::atomic<bool>*        cancel_flag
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
    if (prompt_sv.empty() || models::ModelBundleResolver::is_blank_utf8(prompt_sv)) {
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

    std::atomic<bool>  local_cancel{false};
    std::atomic<bool>* eff_cancel = cancel_flag ? cancel_flag : &local_cancel;

    struct InflightGuard {
        EngineImpl*        self;
        std::atomic<bool>* cf;
        bool               armed = false;
        ~InflightGuard() {
            if (!armed) return;
            {
                std::lock_guard<std::mutex> slk(self->state_mu_);
                auto& vec = self->active_cancel_flags_;
                const auto it = std::find(vec.begin(), vec.end(), cf);
                if (it != vec.end()) {
                    vec.erase(it);
                }
                if (self->active_inflight_ > 0u) --self->active_inflight_;
            }
            self->state_cv_.notify_all();
        }
    } guard{this, eff_cancel, false};

    orbiq_telemetry_t tel{};
    tel.struct_size = sizeof(orbiq_telemetry_t);
    std::string err;
    orbiq_status_t st = ORBIQ_OK;

    bool use_concurrent = false;
    {
        std::lock_guard<std::mutex> slk(state_mu_);
        if (!runner_active_ || closing_) {
            record_error("Engine is not loaded");
            return ORBIQ_ERR_INVALID_ARG;
        }
        use_concurrent = active_caps_.supports_concurrent_tts;
    }

    if (!use_concurrent) {
        std::lock_guard<std::mutex> lk(exec_mu_);
        {
            std::lock_guard<std::mutex> slk(state_mu_);
            if (!runner_active_ || closing_ || !runner_ || !runner_->is_loaded()) {
                record_error("Engine is not loaded");
                return ORBIQ_ERR_INVALID_ARG;
            }
            if (eff_cancel->load(std::memory_order_acquire)) {
                record_error("Synthesis cancelled");
                return ORBIQ_ERR_CANCELLED;
            }
            if (active_caps_.supports_concurrent_tts) {
                use_concurrent = true;
            } else {
                active_cancel_flags_.push_back(eff_cancel);
                ++active_inflight_;
                guard.armed = true;
            }
        }
        if (!use_concurrent) {
            st = runner_->synthesize_tts_cancellable(req, pcm_cb, user_data, eff_cancel, &tel, &err);
            refresh_metadata_locked();
        }
    }

    if (use_concurrent) {
        {
            std::unique_lock<std::mutex> slk(state_mu_);
            state_cv_.wait(slk, [this, eff_cancel]() {
                if (closing_ || !runner_active_) return true;
                if (eff_cancel->load(std::memory_order_acquire)) return true;
                if (exclusive_op_active_) return false;
                const uint32_t max_conc = std::max<uint32_t>(1u, active_caps_.max_concurrent_requests);
                return active_inflight_ < max_conc;
            });
            if (closing_ || !runner_active_ || !runner_ || !runner_->is_loaded()) {
                record_error("Engine is not loaded");
                return ORBIQ_ERR_INVALID_ARG;
            }
            if (eff_cancel->load(std::memory_order_acquire)) {
                record_error("Synthesis cancelled");
                return ORBIQ_ERR_CANCELLED;
            }
            active_cancel_flags_.push_back(eff_cancel);
            ++active_inflight_;
            guard.armed = true;
        }
        st = runner_->synthesize_tts_cancellable(req, pcm_cb, user_data, eff_cancel, &tel, &err);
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
    if (prompt_sv.empty() || models::ModelBundleResolver::is_blank_utf8(prompt_sv)) {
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
        struct ExclusiveOpGuard {
            EngineImpl* self;
            explicit ExclusiveOpGuard(EngineImpl* s) : self(s) {
                std::unique_lock<std::mutex> slk(self->state_mu_);
                self->exclusive_op_active_ = true;
                self->state_cv_.notify_all();
                self->state_cv_.wait(slk, [this]() { return self->active_inflight_ == 0u; });
            }
            ~ExclusiveOpGuard() {
                {
                    std::lock_guard<std::mutex> slk(self->state_mu_);
                    self->exclusive_op_active_ = false;
                }
                self->state_cv_.notify_all();
            }
        } ex_guard{this};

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

void SessionImpl::cancel() noexcept {
    cancel_flag_.store(true, std::memory_order_release);
    if (engine_) {
        engine_->notify_cancel();
    }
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
    return engine_->synthesize_tts(
        text_utf8, text_len, params, pcm_cb, user_data, out_telemetry, &cancel_flag_);
}

} // namespace orbiq::api
