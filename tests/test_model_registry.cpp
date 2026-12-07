#include "api/engine_impl.h"
#include "format/omoe_reader.h"
#include "models/drama3/drama3_config.h"
#include "models/model_bundle_resolver.h"
#include "models/model_registry.h"
#include "models/model_runner.h"
#include "orbiq/engine.h"
#include "runtime/memory_planner.h"
#include "runtime/pinned_dma.h"
#include "tests/common/synthetic_fixtures.h"
#include "tests/common/test_env.h"
#include "tests/common/test_harness.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

bool write_text_utf8(const std::string& path_utf8, const std::string& text) {
    const fs::path p = orbiq::models::ModelBundleResolver::utf8_to_path(path_utf8);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(ofs);
}

bool write_bytes_utf8(const std::string& path_utf8, const std::vector<uint8_t>& bytes) {
    const fs::path p = orbiq::models::ModelBundleResolver::utf8_to_path(path_utf8);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(ofs);
}

class MockTextGenRunner final : public orbiq::models::IModelRunner {
public:
    explicit MockTextGenRunner(std::string arch_name) : arch_name_(std::move(arch_name)) {}

    orbiq_status_t load(
        const std::string&          bundle_or_omoe_path,
        const orbiq_open_options_t&,
        std::string*                err_out
    ) override {
        orbiq::models::ResolvedModelBundle res{};
        const orbiq_status_t st = orbiq::models::ModelBundleResolver::resolve(
            bundle_or_omoe_path, res, err_out);
        if (st != ORBIQ_OK) return st;
        orbiq::format::OmoeReader r;
        const orbiq_status_t ost = r.open(res.omoe_path, err_out);
        if (ost != ORBIQ_OK) return ost;
        if (const auto* nl = r.header().model_metadata.find("num_layers")) {
            num_layers_ = static_cast<uint32_t>(nl->as_uint64(24u));
        }
        if (const auto* ne = r.header().model_metadata.find("num_experts")) {
            num_experts_ = static_cast<uint32_t>(ne->as_uint64(128u));
        }
        loaded_ = true;
        return ORBIQ_OK;
    }

    void close() noexcept override { loaded_ = false; }
    bool is_loaded() const noexcept override { return loaded_; }

    orbiq::models::ModelCapabilities capabilities() const noexcept override {
        orbiq::models::ModelCapabilities caps{};
        caps.supports_tts             = false;
        caps.supports_text_generation = loaded_;
        caps.supports_voice_cloning   = false;
        caps.native_sample_rate       = 0u;
        return caps;
    }

    orbiq_model_info_t model_info() const noexcept override {
        orbiq_model_info_t info{};
        info.struct_size     = sizeof(info);
        info.format_version  = 1u;
        info.active_tier     = ORBIQ_TIER_S;
        info.num_layers      = num_layers_;
        info.num_experts     = num_experts_;
        info.has_audio_codec = 0u;
        const size_t n = std::min(arch_name_.size(), sizeof(info.architecture) - 1u);
        std::memcpy(info.architecture, arch_name_.data(), n);
        info.architecture[n] = '\0';
        return info;
    }

    orbiq_telemetry_t last_telemetry() const noexcept override {
        orbiq_telemetry_t t{};
        t.struct_size = sizeof(t);
        return t;
    }

    orbiq_status_t verify_weights(bool, std::string*) const override { return ORBIQ_OK; }

    orbiq_status_t synthesize_tts(
        const orbiq::models::TtsRequest&,
        orbiq_pcm_callback_t,
        void*,
        orbiq_telemetry_t*,
        std::string* err_out
    ) override {
        if (err_out) *err_out = "TTS is not supported by text-generation architecture";
        return ORBIQ_ERR_UNSUPPORTED;
    }

    orbiq_status_t generate_text(
        const orbiq::models::TextGenRequest&,
        orbiq_token_callback_t tok_cb,
        void*                  user_data,
        orbiq_telemetry_t*     out_telemetry,
        std::string*
    ) override {
        if (tok_cb) (void)tok_cb(42, "ok", 2u, user_data);
        if (out_telemetry) {
            out_telemetry->struct_size      = sizeof(orbiq_telemetry_t);
            out_telemetry->generated_tokens = 1ULL;
        }
        return ORBIQ_OK;
    }

private:
    std::string arch_name_;
    bool        loaded_      = false;
    uint32_t    num_layers_  = 24u;
    uint32_t    num_experts_ = 128u;
};

orbiq::models::ModelArchitectureDescriptor make_qwen3_moe_descriptor(bool with_runner) {
    using namespace orbiq::models;
    ModelArchitectureDescriptor desc{};
    desc.canonical_name                        = "Qwen3MoE";
    desc.aliases                               = {"qwen3_moe", "Qwen3MoeForCausalLM"};
    desc.capabilities.supports_tts             = false;
    desc.capabilities.supports_text_generation = true;
    desc.capabilities.supports_voice_cloning   = false;
    desc.capabilities.native_sample_rate       = 0u;
    desc.expert_naming                         = ExpertNamingSpec::huggingface_gate_up_down();
    desc.default_num_layers                    = 24u;
    desc.default_num_experts                   = 128u;
    desc.default_hidden_size                   = 2048u;
    desc.default_moe_intermediate_size         = 768u;
    desc.default_num_kv_heads                  = 4u;
    desc.default_kv_head_dim                   = 128u;
    desc.default_max_seq_len                   = 2048u;
    desc.deltanet_period                       = 0u; // Pure full-attention (0 DeltaNet layers)
    desc.default_per_slot_audio_codec_bytes    = 0ULL;
    if (with_runner) {
        desc.create_runner = []() -> std::unique_ptr<IModelRunner> {
            return std::make_unique<MockTextGenRunner>("Qwen3MoE");
        };
    }
    return desc;
}

orbiq::models::ModelArchitectureDescriptor make_deepseek_v3_descriptor() {
    using namespace orbiq::models;
    ModelArchitectureDescriptor desc{};
    desc.canonical_name                        = "DeepSeekV3";
    desc.aliases                               = {"deepseek_v3", "DeepseekV3ForCausalLM"};
    desc.capabilities.supports_tts             = false;
    desc.capabilities.supports_text_generation = true;
    desc.capabilities.supports_voice_cloning   = false;
    desc.capabilities.native_sample_rate       = 0u;
    desc.expert_naming.tensor_prefix_template  = "model.layers.{layer}.mlp.experts.{expert}.";
    desc.expert_naming.gate_proj_name          = "w1";
    desc.expert_naming.down_proj_name          = "w2";
    desc.expert_naming.up_proj_name            = "w3";
    desc.expert_naming.tensor_suffix           = ".weight";
    desc.expert_naming.first_moe_layer         = 2u; // Leading layers 0..1 are dense
    desc.expert_naming.moe_layer_step          = 1u;
    desc.default_num_layers                    = 6u;
    desc.default_num_experts                   = 4u;
    desc.default_hidden_size                   = 256u;
    desc.default_moe_intermediate_size         = 64u;
    desc.default_num_kv_heads                  = 4u;
    desc.default_kv_head_dim                   = 64u;
    desc.default_max_seq_len                   = 2048u;
    desc.deltanet_period                       = 0u;
    desc.default_per_slot_audio_codec_bytes    = 0ULL;
    return desc;
}

} // namespace

ORBIQ_TEST(ModelRegistry, BundleResolverSingleMultiQuantAliasesAndUtf8) {
    using namespace orbiq::models;
    using namespace orbiq::test;

    TempDir tmp("bundle_res");
    const std::string root_utf8 = ModelBundleResolver::path_to_utf8(tmp.path());
    std::string err;

    // 1. Blank and remote URL validation
    ResolvedModelBundle res{};
    EXPECT_EQ(ModelBundleResolver::resolve("", res, &err), ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(ModelBundleResolver::resolve("   \t\n ", res, &err), ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(ModelBundleResolver::resolve("https://huggingface.co/OrbiqProject/drama-3-OMOE", res, &err),
              ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(ModelBundleResolver::resolve("hf://OrbiqProject/drama-3-OMOE", res, &err),
              ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(ModelBundleResolver::resolve(root_utf8 + "/does_not_exist", res, &err),
              ORBIQ_ERR_NOT_FOUND);

    // 2. Empty directory -> ORBIQ_ERR_NOT_FOUND
    const std::string empty_dir = root_utf8 + "/empty_dir";
    REQUIRE_TRUE(fs::create_directories(ModelBundleResolver::utf8_to_path(empty_dir)));
    EXPECT_EQ(ModelBundleResolver::resolve(empty_dir, res, &err), ORBIQ_ERR_NOT_FOUND);

    // 3. Single `.omoe` bundle with UTF-8 Vietnamese directory name + companion files
    const std::string utf8_dir =
        root_utf8 + "/m\xC3\xB4_h\xC3\xACnh_gi\xE1\xBB\x8Dng_n\xC3\xB3i"; // "mô_hình_giọng_nói"
    SyntheticOmoeBuilder b;
    b.add_raw_f16("w0", {4, 4});
    const std::string single_omoe = utf8_dir + "/drama-3-OQ2_M.omoe";
    REQUIRE_TRUE(write_bytes_utf8(single_omoe, b.build_bytes()));
    REQUIRE_TRUE(write_text_utf8(utf8_dir + "/config.json", "{\"architectures\":[\"FishOmniModel\"]}"));
    REQUIRE_TRUE(write_text_utf8(utf8_dir + "/tokenizer.json", "{}"));
    REQUIRE_TRUE(write_bytes_utf8(utf8_dir + "/codec.pth", {1, 2, 3, 4}));
    // Non-regular sibling directory & optional dangling symlink must not abort `.omoe` discovery
    REQUIRE_TRUE(fs::create_directories(ModelBundleResolver::utf8_to_path(utf8_dir + "/nested.omoe")));
    {
        std::error_code sym_ec;
        fs::create_symlink(
            ModelBundleResolver::utf8_to_path(utf8_dir + "/nonexistent_target.omoe"),
            ModelBundleResolver::utf8_to_path(utf8_dir + "/dangling.omoe"),
            sym_ec);
    }

    REQUIRE_EQ(ModelBundleResolver::resolve(utf8_dir, res, &err), ORBIQ_OK);
    std::error_code eq_ec;
    EXPECT_TRUE(fs::equivalent(
        ModelBundleResolver::utf8_to_path(res.omoe_path),
        ModelBundleResolver::utf8_to_path(single_omoe),
        eq_ec));
    EXPECT_FALSE(eq_ec);
    EXPECT_NE(res.omoe_path.find("m\xC3\xB4_h\xC3\xACnh_gi\xE1\xBB\x8Dng_n\xC3\xB3i"), std::string::npos);
    EXPECT_FALSE(res.config_path.empty());
    EXPECT_FALSE(res.tokenizer_path.empty());
    EXPECT_TRUE(res.has_audio_codec);
    EXPECT_FALSE(res.codec_path.empty());

    // Direct `.omoe` path inside UTF-8 directory
    REQUIRE_EQ(ModelBundleResolver::resolve(single_omoe, res, &err), ORBIQ_OK);
    EXPECT_TRUE(res.has_audio_codec);

    // 4. Multi-quant directory: ambiguity error, `:OQ2_M` / `:Q2_PRO` / `:Q4_STUDIO`, missing quant
    const std::string multi_dir = root_utf8 + "/multi_quant";
    const std::string q2_omoe   = multi_dir + "/drama-3-OQ2_M.omoe";
    const std::string q4_omoe   = multi_dir + "/drama-3-OQ4_L.omoe";
    REQUIRE_TRUE(write_bytes_utf8(q2_omoe, b.build_bytes()));
    REQUIRE_TRUE(write_bytes_utf8(q4_omoe, b.build_bytes()));

    // Bare directory with 2 quants -> explicit ambiguity error
    err.clear();
    EXPECT_EQ(ModelBundleResolver::resolve(multi_dir, res, &err), ORBIQ_ERR_INVALID_ARG);
    EXPECT_NE(err.find("drama-3-OQ2_M.omoe"), std::string::npos);
    EXPECT_NE(err.find("drama-3-OQ4_L.omoe"), std::string::npos);

    // `:OQ2_M`, `:Q2_PRO`, `:q2-pro` resolve to OQ2_M
    for (const char* tag : {":OQ2_M", ":oq2_m", ":Q2_PRO", ":q2-pro"}) {
        REQUIRE_EQ(ModelBundleResolver::resolve(multi_dir + tag, res, &err), ORBIQ_OK);
        EXPECT_NE(res.omoe_path.find("drama-3-OQ2_M.omoe"), std::string::npos);
        EXPECT_FALSE(res.has_audio_codec);
    }

    // `:OQ4_L`, `:Q4_STUDIO`, `:q4-studio` resolve to OQ4_L
    for (const char* tag : {":OQ4_L", ":Q4_STUDIO", ":q4-studio"}) {
        REQUIRE_EQ(ModelBundleResolver::resolve(multi_dir + tag, res, &err), ORBIQ_OK);
        EXPECT_NE(res.omoe_path.find("drama-3-OQ4_L.omoe"), std::string::npos);
    }

    // Missing quant -> ORBIQ_ERR_NOT_FOUND with available list
    err.clear();
    EXPECT_EQ(ModelBundleResolver::resolve(multi_dir + ":Q8_FANTASY", res, &err), ORBIQ_ERR_NOT_FOUND);
    EXPECT_NE(err.find("Q8_FANTASY"), std::string::npos);
    EXPECT_NE(err.find("drama-3-OQ2_M.omoe"), std::string::npos);

    // Trailing colon -> ORBIQ_ERR_INVALID_ARG
    EXPECT_EQ(ModelBundleResolver::resolve(multi_dir + ":", res, &err), ORBIQ_ERR_INVALID_ARG);

    // Explicit file mismatched with `:quant` -> ORBIQ_ERR_INVALID_ARG
    EXPECT_EQ(ModelBundleResolver::resolve(q2_omoe + ":OQ4_L", res, &err), ORBIQ_ERR_INVALID_ARG);

    // `Drama3Config::resolve_paths` delegates cleanly (Q2_PRO alias + multi-quant rejection)
    orbiq::models::drama3::Drama3Config dcfg{};
    REQUIRE_EQ(orbiq::models::drama3::Drama3Config::resolve_paths(multi_dir + ":Q2_PRO", dcfg, &err),
               ORBIQ_OK);
    EXPECT_NE(dcfg.omoe_path.find("drama-3-OQ2_M.omoe"), std::string::npos);
    EXPECT_EQ(orbiq::models::drama3::Drama3Config::resolve_paths(multi_dir, dcfg, &err),
              ORBIQ_ERR_INVALID_ARG);

    // `orbiq_inspect_path` works on UTF-8 directory and `:Q2_PRO`
    orbiq_model_info_t info{};
    info.struct_size = sizeof(info);
    REQUIRE_EQ(orbiq_inspect_path(utf8_dir.c_str(), &info), ORBIQ_OK);
    EXPECT_EQ(std::string(info.architecture), std::string("drama3"));
    EXPECT_EQ(info.has_audio_codec, 1u);
}

ORBIQ_TEST(ModelRegistry, RegistryDispatchDuplicateAndUnsupportedErrors) {
    using namespace orbiq::api;
    using namespace orbiq::models;
    using namespace orbiq::test;

    auto& reg = ModelArchitectureRegistry::instance();
    std::string err;

    // 1. Built-in FishOmniModel / drama3 is automatically registered
    EXPECT_TRUE(reg.contains("FishOmniModel"));
    EXPECT_TRUE(reg.contains("drama3"));
    EXPECT_TRUE(reg.contains("DRAMA3"));
    const auto fish = reg.find("drama3");
    REQUIRE_TRUE(fish.has_value());
    EXPECT_TRUE(fish->capabilities.supports_tts);
    EXPECT_FALSE(fish->capabilities.supports_text_generation);
    EXPECT_EQ(fish->capabilities.native_sample_rate, 44100u);

    {
        std::unique_ptr<IModelRunner> drama_runner;
        REQUIRE_EQ(reg.create_runner("FishOmniModel", drama_runner, &err), ORBIQ_OK);
        REQUIRE_TRUE(drama_runner != nullptr);
        EXPECT_FALSE(drama_runner->is_loaded());
        EXPECT_FALSE(drama_runner->capabilities().supports_tts);
        EXPECT_FALSE(drama_runner->capabilities().supports_text_generation);
    }

    // Duplicate registration of existing canonical name or alias must fail cleanly
    EXPECT_EQ(reg.register_architecture(make_fish_omni_descriptor(), false, &err),
              ORBIQ_ERR_INVALID_ARG);
    {
        ModelArchitectureDescriptor clash = make_qwen3_moe_descriptor(false);
        clash.aliases.push_back("drama3");
        EXPECT_EQ(reg.register_architecture(std::move(clash), false, &err),
                  ORBIQ_ERR_INVALID_ARG);
        EXPECT_FALSE(reg.contains("Qwen3MoE"));
    }

    // 2. Register mock `Qwen3MoE` with `ScopedArchitectureRegistration`
    ScopedArchitectureRegistration qwen_guard;
    REQUIRE_EQ(qwen_guard.register_arch(make_qwen3_moe_descriptor(true), &err), ORBIQ_OK);
    EXPECT_TRUE(reg.contains("Qwen3MoE"));
    EXPECT_TRUE(reg.contains("qwen3_moe"));
    EXPECT_TRUE(reg.contains("Qwen3MoeForCausalLM"));

    // Duplicate registration of `Qwen3MoE` rejected
    EXPECT_EQ(reg.register_architecture(make_qwen3_moe_descriptor(true), false, &err),
              ORBIQ_ERR_INVALID_ARG);

    // Create synthetic `Qwen3MoE` bundle (architecture declared in `config.json` + `.omoe`)
    TempDir tmp("reg_dispatch");
    SyntheticOmoeBuilder qb;
    qb.model_metadata_json =
        "{\"architecture\":\"Qwen3MoE\",\"num_layers\":24,\"hidden_size\":2048,"
        "\"moe_intermediate_size\":768,\"vocab_size\":151936,\"num_experts\":128,"
        "\"top_k\":8,\"num_kv_heads\":4,\"head_dim\":128}";
    qb.add_raw_f16("model.embed_tokens.weight", {16, 64}, "embedding");
    const std::string qwen_dir = tmp.file("qwen3_bundle");
    REQUIRE_TRUE(write_bytes_utf8(qwen_dir + "/qwen3-OQ4_L.omoe", qb.build_bytes()));

    // Dispatch via `EngineImpl::open` without touching core dispatch!
    EngineImpl engine;
    orbiq_open_options_t opts{};
    orbiq_open_options_default(&opts);
    REQUIRE_EQ(engine.open(qwen_dir, opts, &err), ORBIQ_OK);
    EXPECT_TRUE(engine.is_open());
    EXPECT_FALSE(engine.capabilities().supports_tts);
    EXPECT_TRUE(engine.capabilities().supports_text_generation);

    orbiq_model_info_t qinfo{};
    qinfo.struct_size = sizeof(qinfo);
    REQUIRE_EQ(engine.inspect(&qinfo), ORBIQ_OK);
    EXPECT_EQ(std::string(qinfo.architecture), std::string("Qwen3MoE"));
    EXPECT_EQ(qinfo.num_layers, 24u);
    EXPECT_EQ(qinfo.num_experts, 128u);
    EXPECT_EQ(qinfo.has_audio_codec, 0u);

    std::string tok_out;
    auto tok_cb = [](int32_t, const char* txt, size_t len, void* ud) -> int {
        static_cast<std::string*>(ud)->append(txt, len);
        return 0;
    };
    EXPECT_EQ(engine.generate_text("hello", 5u, nullptr, tok_cb, &tok_out, nullptr), ORBIQ_OK);
    EXPECT_EQ(tok_out, std::string("ok"));
    engine.close();

    // Also verify architecture resolution via `config.json` when `.omoe` metadata omits `architecture`
    SyntheticOmoeBuilder cfg_only_b;
    cfg_only_b.model_metadata_json = "{\"num_layers\":24,\"num_experts\":128}";
    const std::string cfg_dir = tmp.file("qwen3_cfg_only");
    REQUIRE_TRUE(write_bytes_utf8(cfg_dir + "/model.omoe", cfg_only_b.build_bytes()));
    REQUIRE_TRUE(write_text_utf8(
        cfg_dir + "/config.json",
        "{\"architectures\":[\"Qwen3MoeForCausalLM\"],\"num_hidden_layers\":24,\"num_experts\":128}"));
    REQUIRE_EQ(engine.open(cfg_dir, opts, &err), ORBIQ_OK);
    EXPECT_EQ(engine.inspect(&qinfo), ORBIQ_OK);
    EXPECT_EQ(qinfo.num_layers, 24u);
    engine.close();

    // Unregister Qwen3MoE -> opening it must now return `ORBIQ_ERR_UNSUPPORTED`
    qwen_guard.reset();
    EXPECT_FALSE(reg.contains("Qwen3MoE"));
    EXPECT_EQ(engine.open(qwen_dir, opts, &err), ORBIQ_ERR_UNSUPPORTED);

    // 3. Unknown architecture -> `ORBIQ_ERR_UNSUPPORTED` with clear message
    SyntheticOmoeBuilder ub;
    ub.model_metadata_json = "{\"architecture\":\"AlienUnknownNet\",\"num_layers\":8}";
    const std::string unk_omoe = tmp.file("alien.omoe");
    REQUIRE_TRUE(write_bytes_utf8(unk_omoe, ub.build_bytes()));
    err.clear();
    EXPECT_EQ(engine.open(unk_omoe, opts, &err), ORBIQ_ERR_UNSUPPORTED);
    EXPECT_NE(err.find("AlienUnknownNet"), std::string::npos);

    std::unique_ptr<IModelRunner> r;
    EXPECT_EQ(reg.create_runner("AlienUnknownNet", r, &err), ORBIQ_ERR_UNSUPPORTED);
    EXPECT_TRUE(r == nullptr);

    orbiq_engine_t* c_eng = nullptr;
    EXPECT_EQ(orbiq_engine_open(unk_omoe.c_str(), &opts, &c_eng), ORBIQ_ERR_UNSUPPORTED);
    EXPECT_TRUE(c_eng == nullptr);
    const char* last_err = orbiq_last_error();
    REQUIRE_TRUE(last_err != nullptr);
    EXPECT_NE(std::string(last_err).find("AlienUnknownNet"), std::string::npos);
}

ORBIQ_TEST(ModelRegistry, MemoryPlannerNonDrama3AndDrama3Baseline) {
    using namespace orbiq::format;
    using namespace orbiq::models;
    using namespace orbiq::runtime;
    using namespace orbiq::test;

    TempDir tmp("planner_reg");
    std::string err;

    // 1. Register Qwen3MoE (24 FullAttention MoE layers, 0 DeltaNet, 0 MTP, 0 DAC)
    ScopedArchitectureRegistration qwen_guard;
    REQUIRE_EQ(qwen_guard.register_arch(make_qwen3_moe_descriptor(false), &err), ORBIQ_OK);

    SyntheticOmoeBuilder qb;
    qb.default_moe_codec   = "Q4_KWT_L16";
    qb.shared_expert_codec = "Q4_KWT_L16";
    qb.model_metadata_json =
        "{\"architecture\":\"Qwen3MoE\",\"num_layers\":24,\"hidden_size\":2048,"
        "\"moe_intermediate_size\":768,\"vocab_size\":151936,\"num_experts\":16,"
        "\"top_k\":4,\"num_key_value_heads\":4,\"head_dim\":128}";
    qb.add_default_q4_lut();
    qb.add_raw_f16("model.embed_tokens.weight", {32, 256}, "embedding");
    qb.add_raw_f16("lm_head.weight", {32, 256}, "lm_head");
    qb.add_q4_matrix("model.layers.0.self_attn.q_proj.weight", "attention", 256, 256);
    qb.add_q4_matrix("model.layers.0.mlp.experts.0.gate_proj.weight", "routed_expert_gate", 64, 256);
    qb.add_q4_matrix("model.layers.0.mlp.experts.0.up_proj.weight",   "routed_expert_up",   64, 256);
    qb.add_q4_matrix("model.layers.0.mlp.experts.0.down_proj.weight", "routed_expert_down", 256, 256);
    const std::string qwen_omoe = tmp.file("qwen3.omoe");
    REQUIRE_TRUE(qb.write_to_file(qwen_omoe));

    OmoeReader qreader;
    REQUIRE_EQ(qreader.open(qwen_omoe, &err), ORBIQ_OK);

    const ModelMemoryFootprint qfp = ModelMemoryFootprint::analyze(qreader, 0ULL);
    EXPECT_EQ(qfp.num_layers, 24u);
    EXPECT_EQ(qfp.num_moe_layers, 24u);
    EXPECT_EQ(qfp.num_kv_layers, 24u);
    EXPECT_EQ(qfp.num_deltanet_layers, 0u);
    EXPECT_EQ(qfp.num_mtp_kv_layers, 0u);
    EXPECT_EQ(qfp.num_kv_heads, 4u);
    EXPECT_EQ(qfp.kv_head_dim, 128u);
    EXPECT_EQ(qfp.deltanet_v_heads, 0u);
    EXPECT_EQ(qfp.deltanet_head_dim, 0u);
    EXPECT_EQ(qfp.deltanet_conv_dim, 0u);
    EXPECT_EQ(qfp.dac_decoder_bytes, 0ULL);
    EXPECT_EQ(qfp.per_slot_audio_codec_bytes, 0ULL);
    EXPECT_FALSE(qfp.has_audio_codec);
    EXPECT_GT(qfp.routed_experts_bytes, 0ULL);
    EXPECT_GT(qfp.embed_tokens_bytes, 0ULL);

    // Exact KV-only per-slot bytes: 24 layers * 128 pages * 2 * 4 kv_heads * 16 * 128 * 2B = 96 MiB
    const uint64_t expected_kv_only =
        24ULL * (2048ULL / 16ULL) * 2ULL * 4ULL * 16ULL * 128ULL * sizeof(uint16_t);
    EXPECT_EQ(MemoryPlanner::estimate_per_slot_state_bytes(qfp, 2048u), expected_kv_only);

    orbiq_open_options_t opts{};
    orbiq_open_options_default(&opts);
    const TierPlan qplan = MemoryPlanner::plan(
        qreader, 0ULL, 8ULL * MemoryPlanner::kGiB, opts, 8ULL * MemoryPlanner::kGiB, false);
    EXPECT_TRUE(qplan.fits_budget);
    EXPECT_EQ(qplan.kv_gdn_arena_bytes,
              MemoryPlanner::kBaseActivationArenaBytes +
              static_cast<uint64_t>(qplan.max_batch_size) * expected_kv_only);

    // 2. Drama-3 synthetic `.omoe` (40 layers, 3:1 GDN:FullAttn + 480 MiB DAC) preserves 10 KV + 30 GDN + 17 MiB DAC
    SyntheticOmoeBuilder db;
    db.model_metadata_json =
        "{\"architecture\":\"FishOmniModel\",\"num_layers\":40,\"hidden_size\":2048,"
        "\"moe_intermediate_size\":512,\"vocab_size\":252288,\"num_experts\":256,\"top_k\":8}";
    db.add_raw_f16("audio_decoder_mtp_shared.layers.0.eh_proj.weight", {32, 32});
    db.add_raw_f16("audio_decoder_mtp.layers.0.eh_proj.weight", {32, 32});
    const std::string drama_omoe = tmp.file("drama3_synth.omoe");
    REQUIRE_TRUE(db.write_to_file(drama_omoe));

    OmoeReader dreader;
    REQUIRE_EQ(dreader.open(drama_omoe, &err), ORBIQ_OK);
    const ModelMemoryFootprint dfp = ModelMemoryFootprint::analyze(dreader, 480ULL * MemoryPlanner::kMiB);
    EXPECT_EQ(dfp.num_layers, 40u);
    EXPECT_EQ(dfp.num_kv_layers, 10u);
    EXPECT_EQ(dfp.num_deltanet_layers, 30u);
    EXPECT_EQ(dfp.num_mtp_kv_layers, 2u);
    EXPECT_EQ(dfp.per_slot_audio_codec_bytes, MemoryPlanner::kPerSlotDacStreamBytes);
    EXPECT_TRUE(dfp.has_audio_codec);

    // Drama-3 static profile baseline check
    const auto baseline_fp = ModelMemoryFootprint::drama3_q2_profile();
    EXPECT_EQ(baseline_fp.num_kv_layers, 10u);
    EXPECT_EQ(baseline_fp.num_deltanet_layers, 30u);
    EXPECT_EQ(baseline_fp.num_mtp_kv_layers, 13u);
    EXPECT_EQ(baseline_fp.per_slot_audio_codec_bytes, MemoryPlanner::kPerSlotDacStreamBytes);
    const TierPlan baseline_6g = MemoryPlanner::plan_from_footprint(
        baseline_fp, 5400ULL * MemoryPlanner::kMiB, opts, 6144ULL * MemoryPlanner::kMiB, true);
    EXPECT_EQ(baseline_6g.tier, ORBIQ_TIER_H);
    EXPECT_LE(baseline_6g.estimated_peak_vram_bytes, MemoryPlanner::kTierHHardCapBytes);
}

ORBIQ_TEST(ModelRegistry, PinnedExpertStoreDenseLeadingLayersAndW1W2W3) {
    using namespace orbiq::format;
    using namespace orbiq::models;
    using namespace orbiq::runtime;
    using namespace orbiq::test;

    TempDir tmp("pinned_ds");
    std::string err;

    ScopedArchitectureRegistration ds_guard;
    const auto ds_desc = make_deepseek_v3_descriptor();
    REQUIRE_EQ(ds_guard.register_arch(ds_desc, &err), ORBIQ_OK);

    constexpr uint32_t kLayers  = 5u;
    constexpr uint32_t kExperts = 3u;

    SyntheticOmoeBuilder b;
    b.model_metadata_json =
        "{\"architecture\":\"DeepSeekV3\",\"num_layers\":5,\"hidden_size\":256,"
        "\"moe_intermediate_size\":64,\"vocab_size\":512,\"num_experts\":3,"
        "\"top_k\":2,\"first_k_dense_replace\":2}";

    // Layers 0 and 1 are dense leading layers (no routed experts at all!)
    for (uint32_t L = 0u; L < 2u; ++L) {
        b.add_raw_f16("model.layers." + std::to_string(L) + ".mlp.gate_proj.weight", {64, 256}, "dense");
        b.add_raw_f16("model.layers." + std::to_string(L) + ".mlp.up_proj.weight",   {64, 256}, "dense");
        b.add_raw_f16("model.layers." + std::to_string(L) + ".mlp.down_proj.weight", {256, 64}, "dense");
    }

    // Layers 2..4 are MoE layers with custom w1/w2/w3 expert tensor names
    for (uint32_t L = 2u; L < kLayers; ++L) {
        for (uint32_t E = 0u; E < kExperts; ++E) {
            const std::string pfx = ds_desc.expert_naming.format_prefix(L, E);
            b.add_q2_expert_proj(pfx + "w1.weight", "routed_expert_gate", 64, 256);
            b.tensors.back().payload[0] = static_cast<uint8_t>(0x10u + L * 4u + E);
            b.add_q2_expert_proj(pfx + "w3.weight", "routed_expert_up",   64, 256);
            b.tensors.back().payload[0] = static_cast<uint8_t>(0x40u + L * 4u + E);
            b.add_q2_expert_proj(pfx + "w2.weight", "routed_expert_down", 256, 64);
            b.tensors.back().payload[0] = static_cast<uint8_t>(0x80u + L * 4u + E);
        }
    }

    const std::string ds_omoe = tmp.file("deepseek_v3.omoe");
    REQUIRE_TRUE(b.write_to_file(ds_omoe));

    OmoeReader reader;
    REQUIRE_EQ(reader.open(ds_omoe, &err), ORBIQ_OK);

    // Verify MemoryPlanner counts only 3 MoE layers (layers 2..4) and 0 DeltaNet/DAC
    const ModelMemoryFootprint fp = ModelMemoryFootprint::analyze(reader, 0ULL);
    EXPECT_EQ(fp.num_layers, kLayers);
    EXPECT_EQ(fp.num_moe_layers, 3u);
    EXPECT_EQ(fp.effective_moe_layers(), 3u);
    EXPECT_EQ(fp.num_kv_layers, kLayers);
    EXPECT_EQ(fp.num_deltanet_layers, 0u);
    EXPECT_GT(fp.pinned_core_weights_bytes, 0ULL);
    EXPECT_GT(fp.routed_experts_bytes, 0ULL);

    // Verify TierPlan::lru_slot_count counts only routed MoE experts (3 MoE layers * 3 experts = 9, NOT 15)
    orbiq_open_options_t ds_opts{};
    orbiq_open_options_default(&ds_opts);
    const TierPlan ds_plan = MemoryPlanner::plan(
        reader, 0ULL, 8ULL * MemoryPlanner::kGiB, ds_opts, 8ULL * MemoryPlanner::kGiB, false);
    EXPECT_TRUE(ds_plan.fits_budget);
    EXPECT_EQ(ds_plan.lru_slot_count, 9u);

    // Also verify Tier H slot cap respects total_routed_experts == 9 (not 15)
    ds_opts.tier = ORBIQ_TIER_H;
    const TierPlan ds_tierh = MemoryPlanner::plan(
        reader, 0ULL, 8ULL * MemoryPlanner::kGiB, ds_opts, 8ULL * MemoryPlanner::kGiB, false);
    EXPECT_EQ(ds_tierh.tier, ORBIQ_TIER_H);
    EXPECT_TRUE(ds_tierh.fits_budget);
    EXPECT_EQ(ds_tierh.lru_slot_count, 9u);

    // Verify PinnedExpertStore skips dense leading layers 0..1 cleanly and loads w1/w3/w2 on layers 2..4
    PinnedExpertStore store;
    REQUIRE_EQ(store.init_from_omoe(reader, kLayers, kExperts, ds_desc.expert_naming, &err), ORBIQ_OK);
    EXPECT_EQ(store.num_layers(), kLayers);
    EXPECT_EQ(store.experts_per_layer(), kExperts);
    EXPECT_EQ(store.moe_layer_count(), 3u);

    for (uint32_t L = 0u; L < 2u; ++L) {
        EXPECT_FALSE(store.is_moe_layer(L));
        for (uint32_t E = 0u; E < kExperts; ++E) {
            const ExpertHostDesc* d = store.find(L, E);
            REQUIRE_TRUE(d != nullptr);
            EXPECT_TRUE(d->is_empty_expert());
            EXPECT_TRUE(d->gw_ptr == nullptr);
        }
    }

    for (uint32_t L = 2u; L < kLayers; ++L) {
        EXPECT_TRUE(store.is_moe_layer(L));
        for (uint32_t E = 0u; E < kExperts; ++E) {
            const ExpertHostDesc* d = store.find(L, E);
            REQUIRE_TRUE(d != nullptr);
            EXPECT_FALSE(d->is_empty_expert());
            REQUIRE_TRUE(d->gw_ptr != nullptr && d->uw_ptr != nullptr && d->dw_ptr != nullptr);
            EXPECT_EQ(d->gw_ptr[0], static_cast<uint8_t>(0x10u + L * 4u + E));
            EXPECT_EQ(d->uw_ptr[0], static_cast<uint8_t>(0x40u + L * 4u + E));
            EXPECT_EQ(d->dw_ptr[0], static_cast<uint8_t>(0x80u + L * 4u + E));
        }
    }

    // Default Drama-3 4-arg overload still rejects missing Drama-3 tensor names with ORBIQ_ERR_NOT_FOUND
    PinnedExpertStore drama_store;
    EXPECT_EQ(drama_store.init_from_omoe(reader, kLayers, kExperts, &err), ORBIQ_ERR_NOT_FOUND);
    EXPECT_EQ(drama_store.num_layers(), 0u);

    // Missing `w2` tensor on an MoE layer with custom naming returns ORBIQ_ERR_NOT_FOUND and clears store
    SyntheticOmoeBuilder bad_b = b;
    bad_b.tensors.pop_back(); // drop last expert's w2.weight
    const std::string bad_omoe = tmp.file("deepseek_missing_w2.omoe");
    REQUIRE_TRUE(bad_b.write_to_file(bad_omoe));
    OmoeReader bad_reader;
    REQUIRE_EQ(bad_reader.open(bad_omoe, &err), ORBIQ_OK);
    PinnedExpertStore bad_store;
    err.clear();
    EXPECT_EQ(bad_store.init_from_omoe(bad_reader, kLayers, kExperts, ds_desc.expert_naming, &err),
              ORBIQ_ERR_NOT_FOUND);
    EXPECT_NE(err.find("w2.weight"), std::string::npos);
    EXPECT_EQ(bad_store.num_layers(), 0u);
}

ORBIQ_TEST_MAIN("test_model_registry")
