#include "api/engine_impl.h"
#include "audio/dac_decoder.h"
#include "models/drama3/drama3_loader.h"
#include "models/model_runner.h"
#include "runtime/memory_planner.h"
#include "runtime/ref_prefix_cache.h"
#include "runtime/scheduler.h"
#include "tests/common/synthetic_fixtures.h"
#include "tests/common/test_env.h"
#include "tests/common/test_harness.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

ORBIQ_TEST(RuntimeCpu, MemoryPlannerBaseline6GBWddm) {
    using namespace orbiq::runtime;
    const auto fp = ModelMemoryFootprint::drama3_q2_profile();
    orbiq_open_options_t opts{};
    orbiq_open_options_default(&opts);
    const TierPlan plan = MemoryPlanner::plan_from_footprint(
        fp, 5400ULL * MemoryPlanner::kMiB, opts, 6144ULL * MemoryPlanner::kMiB, true);
    EXPECT_EQ(plan.tier, ORBIQ_TIER_H);
    EXPECT_LE(plan.estimated_peak_vram_bytes, MemoryPlanner::kTierHHardCapBytes);
    EXPECT_GT(plan.lru_slot_count, 0u);
    EXPECT_FALSE(plan.embed_on_gpu);
}

ORBIQ_TEST(RuntimeCpu, MemoryPlannerEdgeCasesAndProfiles) {
    using namespace orbiq::runtime;

    // 1. Reserve cliff: free < reserve must produce budget == 0 and fits_budget == false
    {
        const auto fp = ModelMemoryFootprint::drama3_q2_profile();
        orbiq_open_options_t opts{};
        orbiq_open_options_default(&opts);
        const TierPlan plan = MemoryPlanner::plan_from_footprint(
            fp, 500ULL * MemoryPlanner::kMiB, opts, 6144ULL * MemoryPlanner::kMiB, true);
        EXPECT_EQ(plan.vram_budget_bytes, 0ULL);
        EXPECT_EQ(plan.lru_slot_count, 0u);
        EXPECT_FALSE(plan.fits_budget);
    }

    // 2. 8-16 GB Tier H (e.g. 10 GB WDDM): budget NOT clamped to 4,900 MiB
    {
        const auto fp = ModelMemoryFootprint::drama3_q2_profile();
        orbiq_open_options_t opts{};
        orbiq_open_options_default(&opts);
        const TierPlan plan = MemoryPlanner::plan_from_footprint(
            fp, 9200ULL * MemoryPlanner::kMiB, opts, 10240ULL * MemoryPlanner::kMiB, true);
        EXPECT_EQ(plan.tier, ORBIQ_TIER_H);
        EXPECT_GT(plan.vram_budget_bytes, 8000ULL * MemoryPlanner::kMiB);
        EXPECT_TRUE(plan.fits_budget);
        EXPECT_EQ(plan.dense_unpack_mode, DenseUnpackMode::U4_b64);
        EXPECT_EQ(plan.dense_unpack_extra_bytes,
                  MemoryPlanner::estimate_dense_unpack_extra_bytes(fp, DenseUnpackMode::U4_b64));
    }

    // 3. 12 GB Q2 (RTX 3060 WDDM: 11,800 MiB free -> 11,100 MiB budget) auto vs explicit max_batch_size=4:
    //    auto prefers U6_b256 @ B=2 (~11,019 MiB) over Q4 (None) @ B=4 (~10,730 MiB);
    //    explicit max_batch_size=4 honors B=4 with None!
    {
        const auto fp = ModelMemoryFootprint::drama3_q2_profile();
        orbiq_open_options_t opts{};
        orbiq_open_options_default(&opts);
        const TierPlan auto_plan = MemoryPlanner::plan_from_footprint(
            fp, 11800ULL * MemoryPlanner::kMiB, opts, 12288ULL * MemoryPlanner::kMiB, true);
        EXPECT_EQ(auto_plan.tier, ORBIQ_TIER_M);
        EXPECT_TRUE(auto_plan.all_experts_resident);
        EXPECT_TRUE(auto_plan.fits_budget);
        EXPECT_FALSE(auto_plan.embed_on_gpu);
        EXPECT_EQ(auto_plan.max_batch_size, 2u);
        EXPECT_EQ(auto_plan.dense_unpack_mode, DenseUnpackMode::U6_b256);

        opts.max_batch_size = 4u;
        const TierPlan b4_plan = MemoryPlanner::plan_from_footprint(
            fp, 11800ULL * MemoryPlanner::kMiB, opts, 12288ULL * MemoryPlanner::kMiB, true);
        EXPECT_EQ(b4_plan.tier, ORBIQ_TIER_M);
        EXPECT_TRUE(b4_plan.all_experts_resident);
        EXPECT_TRUE(b4_plan.fits_budget);
        EXPECT_EQ(b4_plan.max_batch_size, 4u);
        EXPECT_EQ(b4_plan.dense_unpack_mode, DenseUnpackMode::None);
    }

    // 4. 24 GB OQ4_L Studio: Tier S, all experts resident, embed_on_gpu == false (Phase 1)
    {
        const auto fp = ModelMemoryFootprint::drama3_q4_studio_profile();
        orbiq_open_options_t opts{};
        orbiq_open_options_default(&opts);
        const TierPlan plan = MemoryPlanner::plan_from_footprint(
            fp, 23000ULL * MemoryPlanner::kMiB, opts, 24576ULL * MemoryPlanner::kMiB, false);
        EXPECT_EQ(plan.tier, ORBIQ_TIER_S);
        EXPECT_TRUE(plan.all_experts_resident);
        EXPECT_TRUE(plan.fits_budget);
        EXPECT_FALSE(plan.embed_on_gpu);
    }

    // 5. Forced Tier S on small synthetic model on 6 GB GPU must succeed (budget-only, no >= 20 GiB lock)
    {
        ModelMemoryFootprint small_fp{};
        small_fp.num_layers                = 2u;
        small_fp.num_experts_per_layer     = 8u;
        small_fp.num_kv_layers             = 1u;
        small_fp.num_deltanet_layers       = 1u;
        small_fp.pinned_core_weights_bytes = 64ULL * MemoryPlanner::kMiB;
        small_fp.routed_experts_bytes      = 16ULL * MemoryPlanner::kMiB;
        small_fp.single_expert_slot_bytes  = 1ULL * MemoryPlanner::kMiB;
        small_fp.dac_decoder_bytes         = 0ULL;
        orbiq_open_options_t opts{};
        orbiq_open_options_default(&opts);
        opts.tier = ORBIQ_TIER_S;
        const TierPlan plan = MemoryPlanner::plan_from_footprint(
            small_fp, 5400ULL * MemoryPlanner::kMiB, opts, 6144ULL * MemoryPlanner::kMiB, true);
        EXPECT_EQ(plan.tier, ORBIQ_TIER_S);
        EXPECT_TRUE(plan.all_experts_resident);
        EXPECT_TRUE(plan.fits_budget);
        EXPECT_FALSE(plan.embed_on_gpu);
    }

    // 6. Forced Tier S on 35B Q2 on 6 GB GPU must NOT silently downgrade (fits_budget == false)
    {
        const auto fp = ModelMemoryFootprint::drama3_q2_profile();
        orbiq_open_options_t opts{};
        orbiq_open_options_default(&opts);
        opts.tier = ORBIQ_TIER_S;
        const TierPlan plan = MemoryPlanner::plan_from_footprint(
            fp, 5400ULL * MemoryPlanner::kMiB, opts, 6144ULL * MemoryPlanner::kMiB, true);
        EXPECT_EQ(plan.tier, ORBIQ_TIER_S);
        EXPECT_FALSE(plan.fits_budget);
    }

    // 7. ModelMemoryFootprint::analyze() excludes host-mmap tensors & counts MTP KV layers
    {
        orbiq::test::TempDir tmp("planner_omoe");
        orbiq::test::SyntheticOmoeBuilder b;
        b.add_q4_matrix("model.layers.0.attn.q_proj.weight", "attention", 256, 256);
        b.add_raw_f16("lm_head.weight", {4096, 256});
        b.add_raw_f16("codebook_embeddings.weight", {4096, 256});
        b.add_raw_f16("audio_decoder_mtp_shared.layers.0.semantic_embedding.weight", {4096, 256});
        b.add_raw_f16("audio_decoder_mtp.layers.0.codebook_embedding.weight", {4096, 256});
        b.add_raw_f16("audio_decoder_mtp.layers.0.enorm.weight", {256});
        const std::string p = tmp.file("tiny.omoe");
        REQUIRE_TRUE(b.write_to_file(p));
        orbiq::format::OmoeReader r;
        std::string err;
        REQUIRE_EQ(r.open(p, &err), ORBIQ_OK);
        const auto fp = ModelMemoryFootprint::analyze(r, 0ULL);
        EXPECT_LT(fp.pinned_core_weights_bytes, 1ULL * MemoryPlanner::kMiB);
        EXPECT_EQ(fp.num_mtp_kv_layers, 2u);
        EXPECT_GT(fp.dense_q4_bytes, 0ULL);
        ModelMemoryFootprint fp_no_mtp = fp;
        fp_no_mtp.num_mtp_kv_layers = 0u;
        EXPECT_GT(MemoryPlanner::estimate_per_slot_state_bytes(fp, 2048u),
                  MemoryPlanner::estimate_per_slot_state_bytes(fp_no_mtp, 2048u));
    }
}

ORBIQ_TEST(RuntimeCpu, SchedulerBasicLifecycle) {
    using namespace orbiq::runtime;
    ContinuousBatchScheduler sched;
    SchedulerConfig cfg{};
    cfg.max_batch_size = 2u;
    cfg.max_seq_len = 256u;
    cfg.prefill_chunk_size = 32u;
    std::string err;
    REQUIRE_EQ(sched.init(cfg, nullptr, &err), ORBIQ_OK);

    uint64_t r1 = 0ULL;
    REQUIRE_EQ(sched.submit_request(48u, 2u, r1, nullptr, &err), ORBIQ_OK);
    EXPECT_TRUE(sched.has_pending_work());

    ScheduledStep step{};
    REQUIRE_EQ(sched.next_step(step, nullptr, &err), ORBIQ_OK);
    EXPECT_EQ(step.kind, ScheduledStepKind::ChunkedPrefill);
    EXPECT_EQ(step.prefill_len, 32u);
    REQUIRE_EQ(sched.commit_step(step, {}, nullptr, &err), ORBIQ_OK);

    REQUIRE_EQ(sched.next_step(step, nullptr, &err), ORBIQ_OK);
    EXPECT_EQ(step.kind, ScheduledStepKind::ChunkedPrefill);
    EXPECT_EQ(step.prefill_len, 16u);
    REQUIRE_EQ(sched.commit_step(step, {}, nullptr, &err), ORBIQ_OK);

    REQUIRE_EQ(sched.next_step(step, nullptr, &err), ORBIQ_OK);
    EXPECT_EQ(step.kind, ScheduledStepKind::BatchedDecode);
    REQUIRE_EQ(sched.commit_step(step, {true}, nullptr, &err), ORBIQ_OK);
    EXPECT_FALSE(sched.has_pending_work());
}

ORBIQ_TEST(RuntimeCpu, SchedulerReapsOldRequestsAndConcurrentStress) {
    using namespace orbiq::runtime;
    ContinuousBatchScheduler sched;
    SchedulerConfig cfg{};
    cfg.max_batch_size = 4u;
    cfg.max_seq_len = 64u;
    cfg.prefill_chunk_size = 32u;
    std::string err;
    REQUIRE_EQ(sched.init(cfg, nullptr, &err), ORBIQ_OK);

    // 1. 10,000 submit+complete cycles must keep tracked_request_count() <= 64
    uint64_t first_rid = 0ULL;
    for (int i = 0; i < 10000; ++i) {
        uint64_t rid = 0ULL;
        REQUIRE_EQ(sched.submit_request(16u, 1u, rid, nullptr, &err), ORBIQ_OK);
        if (i == 0) first_rid = rid;
        ScheduledStep step{};
        REQUIRE_EQ(sched.next_step(step, nullptr, &err), ORBIQ_OK);
        REQUIRE_EQ(sched.commit_step(step, {}, nullptr, &err), ORBIQ_OK);
        REQUIRE_EQ(sched.next_step(step, nullptr, &err), ORBIQ_OK);
        REQUIRE_EQ(sched.commit_step(step, {true}, nullptr, &err), ORBIQ_OK);
    }
    EXPECT_TRUE(sched.find_request(first_rid) == nullptr);
    EXPECT_LE(sched.tracked_request_count(), 64u);
    EXPECT_EQ(sched.stats().total_completed, 10000ULL);

    // 2. Concurrent multi-thread submit / cancel / step / stats stress (race-free)
    REQUIRE_EQ(sched.init(cfg, nullptr, &err), ORBIQ_OK);
    std::atomic<bool> producers_done{false};
    std::vector<std::thread> producers;
    for (int t = 0; t < 4; ++t) {
        producers.emplace_back([&sched, t]() {
            for (int k = 0; k < 250; ++k) {
                uint64_t rid = 0ULL;
                std::string local_err;
                if (sched.submit_request(16u, 2u, rid, nullptr, &local_err) == ORBIQ_OK) {
                    if ((k + t) % 5 == 0) {
                        (void)sched.cancel_request(rid, nullptr);
                    } else {
                        SequenceRequest snap{};
                        if (sched.get_request_snapshot(rid, snap)) {
                            EXPECT_EQ(snap.req_id, rid);
                        }
                    }
                }
                (void)sched.stats();
            }
        });
    }

    std::thread driver_thr([&]() {
        std::string local_err;
        while (!producers_done.load() || sched.has_pending_work()) {
            ScheduledStep step{};
            if (sched.next_step(step, nullptr, &local_err) == ORBIQ_OK &&
                step.kind != ScheduledStepKind::Idle) {
                (void)sched.commit_step(step, {}, nullptr, &local_err);
            } else {
                std::this_thread::yield();
            }
        }
    });

    for (auto& th : producers) th.join();
    producers_done.store(true);
    driver_thr.join();

    const auto st = sched.stats();
    EXPECT_EQ(st.total_admitted, 1000ULL);
    EXPECT_EQ(st.total_completed + st.total_cancelled, 1000ULL);
    EXPECT_EQ(st.active_slots, 0u);
    EXPECT_EQ(st.queued_count, 0u);
    EXPECT_LE(sched.tracked_request_count(), 64u);
}

namespace {

class MockTtsRunner final : public orbiq::models::IModelRunner {
public:
    std::atomic<bool> in_synth{false};
    std::atomic<bool> allow_finish{false};
    std::atomic<int>  gen_calls{0};
    bool              loaded = true;
    uint64_t          vram_used = 123456789ULL;

    orbiq_status_t load(const std::string&, const orbiq_open_options_t&, std::string*) override {
        loaded = true;
        return ORBIQ_OK;
    }
    void close() noexcept override { loaded = false; }
    bool is_loaded() const noexcept override { return loaded; }

    orbiq::models::ModelCapabilities capabilities() const noexcept override {
        orbiq::models::ModelCapabilities c{};
        c.supports_tts             = loaded;
        c.supports_text_generation = false;
        c.supports_voice_cloning   = loaded;
        c.native_sample_rate       = 44100u;
        return c;
    }

    orbiq_model_info_t model_info() const noexcept override {
        orbiq_model_info_t info{};
        info.struct_size      = sizeof(info);
        info.format_version   = 1u;
        info.active_tier      = ORBIQ_TIER_H;
        info.vram_used_bytes  = vram_used;
        std::strncpy(info.architecture, "mock-drama3", sizeof(info.architecture) - 1u);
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
        orbiq_pcm_callback_t pcm_cb,
        void*                user_data,
        orbiq_telemetry_t*   out_telemetry,
        std::string*
    ) override {
        in_synth.store(true, std::memory_order_release);
        while (!allow_finish.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        vram_used = 222222222ULL;
        const float sample = 0.25f;
        if (pcm_cb) (void)pcm_cb(&sample, 1u, 44100u, user_data);
        if (out_telemetry) {
            out_telemetry->struct_size = sizeof(orbiq_telemetry_t);
            out_telemetry->audio_samples = 1ULL;
        }
        return ORBIQ_OK;
    }

    orbiq_status_t generate_text(
        const orbiq::models::TextGenRequest&,
        orbiq_token_callback_t,
        void*,
        orbiq_telemetry_t*,
        std::string* err_out
    ) override {
        gen_calls.fetch_add(1, std::memory_order_relaxed);
        if (err_out) *err_out = "Text generation is not supported by this TTS model";
        return ORBIQ_ERR_UNSUPPORTED;
    }
};

} // namespace

ORBIQ_TEST(RuntimeCpu, EngineImplNonBlockingMetadataAndValidation) {
    using namespace orbiq::api;

    auto mock_up = std::make_unique<MockTtsRunner>();
    auto* mock = mock_up.get();
    EngineImpl engine(std::move(mock_up));

    // 1. generate_text must reject NaN / out-of-range sampling params BEFORE touching runner!
    auto dummy_tok_cb = [](int32_t, const char*, size_t, void*) -> int { return 0; };
    orbiq_gen_params_t gp{};
    orbiq_gen_params_default(&gp);
    gp.temperature = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(engine.generate_text("hello", 5u, &gp, dummy_tok_cb, nullptr, nullptr),
              ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(mock->gen_calls.load(), 0);

    orbiq_gen_params_default(&gp);
    gp.top_p = 1.5f;
    EXPECT_EQ(engine.generate_text("hello", 5u, &gp, dummy_tok_cb, nullptr, nullptr),
              ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(mock->gen_calls.load(), 0);

    orbiq_gen_params_default(&gp);
    gp.repetition_penalty = -0.5f;
    EXPECT_EQ(engine.generate_text("hello", 5u, &gp, dummy_tok_cb, nullptr, nullptr),
              ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(mock->gen_calls.load(), 0);

    orbiq_gen_params_default(&gp);
    EXPECT_EQ(engine.generate_text("hello", 5u, &gp, dummy_tok_cb, nullptr, nullptr),
              ORBIQ_ERR_UNSUPPORTED);
    EXPECT_EQ(mock->gen_calls.load(), 1);

    // 2. inspect(), capabilities(), and is_open() must NOT block while synthesize_tts() holds exec_mu_!
    auto dummy_pcm_cb = [](const float*, size_t, uint32_t, void*) -> int { return 0; };
    std::atomic<orbiq_status_t> synth_st{ORBIQ_ERR_INTERNAL};
    std::thread synth_thr([&]() {
        synth_st.store(engine.synthesize_tts("hello", 5u, nullptr, dummy_pcm_cb, nullptr, nullptr));
    });

    while (!mock->in_synth.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Release synth after 150ms on a separate timer thread so a blocking inspect() won't hang forever,
    // while still clearly violating the < 30ms non-blocking SLA!
    std::thread release_thr([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        mock->allow_finish.store(true, std::memory_order_release);
    });

    const auto t0 = std::chrono::steady_clock::now();
    const bool open_now = engine.is_open();
    orbiq_model_info_t info{};
    info.struct_size = sizeof(info);
    const orbiq_status_t ist = engine.inspect(&info);
    const auto caps = engine.capabilities();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    release_thr.join();
    synth_thr.join();

    EXPECT_EQ(synth_st.load(), ORBIQ_OK);
    EXPECT_TRUE(open_now);
    EXPECT_EQ(ist, ORBIQ_OK);
    EXPECT_TRUE(caps.supports_tts);
    EXPECT_FALSE(caps.supports_text_generation);
    EXPECT_LT(elapsed_ms, 50.0);

    // After synthesize_tts finishes, cached model_info should reflect refreshed vram_used_bytes!
    orbiq_model_info_t info_after{};
    info_after.struct_size = sizeof(info_after);
    EXPECT_EQ(engine.inspect(&info_after), ORBIQ_OK);
    EXPECT_EQ(info_after.vram_used_bytes, 222222222ULL);

    // 3. Out-of-order `orbiq_engine_close` BEFORE `orbiq_session_close` must NOT UAF!
    {
        auto mock2 = std::make_unique<MockTtsRunner>();
        mock2->allow_finish.store(true);
        auto impl = std::make_shared<EngineImpl>(std::move(mock2));
        orbiq_engine_t* eng = wrap_engine_impl_for_test(impl);
        REQUIRE_TRUE(eng != nullptr);

        orbiq_session_t* sess = nullptr;
        REQUIRE_EQ(orbiq_session_create(eng, &sess), ORBIQ_OK);
        REQUIRE_TRUE(sess != nullptr);

        // Close engine handle BEFORE session handle!
        orbiq_engine_close(eng);

        // Session must still safely hold its shared_ptr<EngineImpl>, cleanly reporting not loaded.
        EXPECT_FALSE(impl->is_open());
        const orbiq_status_t st = orbiq_session_synthesize_tts(
            sess, "hello", 5u, nullptr, dummy_pcm_cb, nullptr, nullptr);
        EXPECT_EQ(st, ORBIQ_ERR_INVALID_ARG);
        orbiq_session_close(sess);
    }
}

namespace {

orbiq::runtime::RefPrefixCacheKey make_path_key(
    const std::string& path,
    uint64_t           file_size,
    int64_t            mtime_ns,
    const std::string& ref_text
) {
    orbiq::runtime::RefPrefixCacheKey k{};
    k.using_bytes   = false;
    k.wav_path      = path;
    k.wav_file_size = file_size;
    k.wav_mtime_ns  = mtime_ns;
    k.ref_text      = ref_text;
    return k;
}

orbiq::runtime::RefPrefixCacheKey make_bytes_key(
    const std::string& sha256,
    size_t             len,
    const std::string& ref_text
) {
    orbiq::runtime::RefPrefixCacheKey k{};
    k.using_bytes  = true;
    k.bytes_sha256 = sha256;
    k.bytes_len    = len;
    k.ref_text     = ref_text;
    return k;
}

orbiq::runtime::RefPrefixCacheEntry make_prefix_entry(
    int32_t  tag,
    uint32_t prefix_rows,
    size_t   kv_bytes,
    size_t   ssm_bytes
) {
    orbiq::runtime::RefPrefixCacheEntry e{};
    e.encoded_ref.n_frames    = 2u;
    e.encoded_ref.n_codebooks = 2u;
    e.encoded_ref.codes_row_major.assign(4u, tag);
    e.prefix_rows = prefix_rows;
    e.snapshot.valid_tokens = prefix_rows;
    e.snapshot.kv_pages_raw.assign(kv_bytes, static_cast<uint8_t>(tag & 0xFF));
    e.snapshot.gdn_ssm_raw.assign(ssm_bytes, static_cast<uint8_t>((tag + 1) & 0xFF));
    e.last_prefix_h_final.assign(4u, static_cast<float>(tag));
    return e;
}

class MockConcurrentTtsRunner final : public orbiq::models::IModelRunner {
public:
    explicit MockConcurrentTtsRunner(
        uint32_t               max_conc             = 4u,
        std::atomic<uint32_t>* ext_close_inflight   = nullptr,
        std::atomic<uint32_t>* ext_dtor_inflight    = nullptr
    )
        : max_concurrent_(max_conc),
          ext_inflight_at_close_(ext_close_inflight),
          ext_inflight_at_dtor_(ext_dtor_inflight) {}

    ~MockConcurrentTtsRunner() override {
        const uint32_t inf = inflight.load(std::memory_order_acquire);
        inflight_at_dtor.store(inf, std::memory_order_release);
        if (ext_inflight_at_dtor_) ext_inflight_at_dtor_->store(inf, std::memory_order_release);
    }

    std::atomic<bool>      loaded{true};
    uint32_t               max_concurrent_ = 4u;
    std::atomic<uint32_t>* ext_inflight_at_close_ = nullptr;
    std::atomic<uint32_t>* ext_inflight_at_dtor_  = nullptr;
    std::atomic<uint32_t>  inflight{0u};
    std::atomic<uint32_t>  peak_inflight{0u};
    std::atomic<uint32_t>  inflight_at_close{0u};
    std::atomic<uint32_t>  inflight_at_dtor{0u};
    std::atomic<uint32_t>  target_barrier_count{0u};
    std::atomic<bool>      hold_until_released{false};
    std::atomic<bool>      released{false};
    std::atomic<bool>      hold_exclusive{false};
    std::atomic<bool>      in_exclusive{false};
    std::atomic<bool>      saw_exclusive_overlap{false};
    mutable std::atomic<uint32_t> verify_calls{0u};
    std::atomic<uint32_t>         gen_calls{0u};

    std::mutex              gate_mu;
    std::condition_variable gate_cv;

    void release_all() {
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            released.store(true, std::memory_order_release);
        }
        gate_cv.notify_all();
    }

    orbiq_status_t load(const std::string&, const orbiq_open_options_t&, std::string*) override {
        loaded.store(true, std::memory_order_release);
        return ORBIQ_OK;
    }

    void close() noexcept override {
        const uint32_t inf = inflight.load(std::memory_order_acquire);
        inflight_at_close.store(inf, std::memory_order_release);
        if (ext_inflight_at_close_) ext_inflight_at_close_->store(inf, std::memory_order_release);
        loaded.store(false, std::memory_order_release);
    }

    bool is_loaded() const noexcept override {
        return loaded.load(std::memory_order_acquire);
    }

    orbiq::models::ModelCapabilities capabilities() const noexcept override {
        orbiq::models::ModelCapabilities c{};
        const bool is_on = loaded.load(std::memory_order_acquire);
        c.supports_tts             = is_on;
        c.supports_text_generation = false;
        c.supports_voice_cloning   = is_on;
        c.supports_concurrent_tts  = is_on;
        c.native_sample_rate       = 44100u;
        c.max_concurrent_requests  = max_concurrent_;
        return c;
    }

    orbiq_model_info_t model_info() const noexcept override {
        orbiq_model_info_t info{};
        info.struct_size    = sizeof(info);
        info.format_version = 1u;
        info.active_tier    = ORBIQ_TIER_M;
        info.max_batch_size = max_concurrent_;
        std::strncpy(info.architecture, "mock-concurrent", sizeof(info.architecture) - 1u);
        return info;
    }

    orbiq_telemetry_t last_telemetry() const noexcept override {
        orbiq_telemetry_t t{};
        t.struct_size = sizeof(t);
        return t;
    }

    orbiq_status_t verify_weights(bool, std::string*) const override {
        if (inflight.load(std::memory_order_acquire) != 0u) {
            const_cast<std::atomic<bool>&>(saw_exclusive_overlap).store(true, std::memory_order_release);
        }
        const_cast<std::atomic<bool>&>(in_exclusive).store(true, std::memory_order_release);
        while (hold_exclusive.load(std::memory_order_acquire)) {
            if (inflight.load(std::memory_order_acquire) != 0u) {
                const_cast<std::atomic<bool>&>(saw_exclusive_overlap).store(true, std::memory_order_release);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        verify_calls.fetch_add(1u, std::memory_order_relaxed);
        const_cast<std::atomic<bool>&>(in_exclusive).store(false, std::memory_order_release);
        return ORBIQ_OK;
    }

    orbiq_status_t synthesize_tts(
        const orbiq::models::TtsRequest& req,
        orbiq_pcm_callback_t             pcm_cb,
        void*                            user_data,
        orbiq_telemetry_t*               out_telemetry,
        std::string*                     err_out
    ) override {
        return synthesize_tts_cancellable(req, pcm_cb, user_data, nullptr, out_telemetry, err_out);
    }

    orbiq_status_t synthesize_tts_cancellable(
        const orbiq::models::TtsRequest& req,
        orbiq_pcm_callback_t             pcm_cb,
        void*                            user_data,
        std::atomic<bool>*               cancel_flag,
        orbiq_telemetry_t*               out_telemetry,
        std::string*                     err_out
    ) override {
        if (in_exclusive.load(std::memory_order_acquire)) {
            saw_exclusive_overlap.store(true, std::memory_order_release);
        }
        const uint32_t cur = inflight.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        uint32_t prev_peak = peak_inflight.load(std::memory_order_relaxed);
        while (cur > prev_peak &&
               !peak_inflight.compare_exchange_weak(prev_peak, cur, std::memory_order_acq_rel)) {}

        struct InflightDec {
            std::atomic<uint32_t>& cnt;
            std::mutex&              mu;
            std::condition_variable& cv;
            ~InflightDec() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    cnt.fetch_sub(1u, std::memory_order_acq_rel);
                }
                cv.notify_all();
            }
        } dec{inflight, gate_mu, gate_cv};

        const uint32_t barrier = target_barrier_count.load(std::memory_order_acquire);
        if (barrier > 0u) {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.notify_all();
            const bool ok = gate_cv.wait_for(lk, std::chrono::milliseconds(2000), [&]() {
                return peak_inflight.load(std::memory_order_acquire) >= barrier ||
                       (cancel_flag && cancel_flag->load(std::memory_order_acquire));
            });
            if (!ok) {
                if (err_out) *err_out = "Barrier timeout";
                return ORBIQ_ERR_INTERNAL;
            }
        }

        if (hold_until_released.load(std::memory_order_acquire) ||
            req.text_utf8 == "hold_until_cancel") {
            while (!released.load(std::memory_order_acquire)) {
                if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                    if (err_out) *err_out = "Cancelled";
                    return ORBIQ_ERR_CANCELLED;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }

        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            if (err_out) *err_out = "Cancelled";
            return ORBIQ_ERR_CANCELLED;
        }

        const float val = req.text_utf8.empty()
            ? 0.25f
            : static_cast<float>(static_cast<unsigned char>(req.text_utf8[0])) / 256.0f;
        const float samples[4] = {val, val, val, val};
        if (pcm_cb && pcm_cb(samples, 4u, 44100u, user_data) != 0) {
            if (err_out) *err_out = "Callback cancelled";
            return ORBIQ_ERR_CANCELLED;
        }

        if (out_telemetry) {
            out_telemetry->struct_size   = sizeof(orbiq_telemetry_t);
            out_telemetry->audio_samples = 4ULL;
        }
        return ORBIQ_OK;
    }

    orbiq_status_t generate_text(
        const orbiq::models::TextGenRequest&,
        orbiq_token_callback_t,
        void*,
        orbiq_telemetry_t*,
        std::string* err_out
    ) override {
        if (inflight.load(std::memory_order_acquire) != 0u) {
            saw_exclusive_overlap.store(true, std::memory_order_release);
        }
        in_exclusive.store(true, std::memory_order_release);
        while (hold_exclusive.load(std::memory_order_acquire)) {
            if (inflight.load(std::memory_order_acquire) != 0u) {
                saw_exclusive_overlap.store(true, std::memory_order_release);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        gen_calls.fetch_add(1u, std::memory_order_relaxed);
        in_exclusive.store(false, std::memory_order_release);
        if (err_out) *err_out = "Unsupported";
        return ORBIQ_ERR_UNSUPPORTED;
    }
};

} // namespace

ORBIQ_TEST(RuntimeCpu, RefPrefixCacheMultiVoiceLruAndBounds) {
    using namespace orbiq::runtime;

    // 1. Default max_entries=4, LRU promotion & eviction order
    {
        RefPrefixCache cache;
        EXPECT_EQ(cache.max_entries(), 4u);
        EXPECT_EQ(cache.size(), 0u);
        EXPECT_EQ(cache.ram_bytes(), 0u);

        for (int i = 0; i < 4; ++i) {
            cache.put(make_path_key("voice_" + std::to_string(i) + ".wav", 1000ULL + i, 100LL + i, "hello"),
                      make_prefix_entry(i + 1, 10u + static_cast<uint32_t>(i), 64u, 64u));
        }
        EXPECT_EQ(cache.size(), 4u);
        EXPECT_EQ(cache.evictions(), 0ULL);

        // Promote voice_0 to MRU (order MRU->LRU becomes: v0, v3, v2, v1)
        RefPrefixCacheEntry got{};
        REQUIRE_TRUE(cache.lookup(make_path_key("voice_0.wav", 1000ULL, 100LL, "hello"), got));
        EXPECT_EQ(got.prefix_rows, 10u);
        EXPECT_EQ(cache.hits(), 1ULL);

        // Insert voice_4 -> must evict LRU (voice_1), keeping voice_0, voice_2, voice_3, voice_4!
        cache.put(make_path_key("voice_4.wav", 1004ULL, 104LL, "hello"),
                  make_prefix_entry(5, 14u, 64u, 64u));
        EXPECT_EQ(cache.size(), 4u);
        EXPECT_EQ(cache.evictions(), 1ULL);
        EXPECT_FALSE(cache.lookup(make_path_key("voice_1.wav", 1001ULL, 101LL, "hello"), got));
        EXPECT_TRUE(cache.lookup(make_path_key("voice_0.wav", 1000ULL, 100LL, "hello"), got));
        EXPECT_TRUE(cache.lookup(make_path_key("voice_2.wav", 1002ULL, 102LL, "hello"), got));
        EXPECT_TRUE(cache.lookup(make_path_key("voice_3.wav", 1003ULL, 103LL, "hello"), got));
        EXPECT_TRUE(cache.lookup(make_path_key("voice_4.wav", 1004ULL, 104LL, "hello"), got));
    }

    // 2. Path mtime/size/ref_text & bytes SHA-256 invalidation + no path/bytes collision
    {
        RefPrefixCache cache(4u, 1024ULL * 1024ULL);
        cache.put(make_path_key("spk.wav", 4096ULL, 999LL, "ref one"),
                  make_prefix_entry(11, 20u, 32u, 32u));
        cache.put(make_bytes_key("deadbeef", 2048u, "ref one"),
                  make_prefix_entry(22, 30u, 32u, 32u));

        RefPrefixCacheEntry got{};
        EXPECT_TRUE(cache.lookup(make_path_key("spk.wav", 4096ULL, 999LL, "ref one"), got));
        EXPECT_EQ(got.prefix_rows, 20u);
        EXPECT_FALSE(cache.lookup(make_path_key("spk.wav", 4097ULL, 999LL, "ref one"), got)); // size changed
        EXPECT_FALSE(cache.lookup(make_path_key("spk.wav", 4096ULL, 1000LL, "ref one"), got)); // mtime changed
        EXPECT_FALSE(cache.lookup(make_path_key("spk.wav", 4096ULL, 999LL, "ref two"), got)); // ref_text changed

        EXPECT_TRUE(cache.lookup(make_bytes_key("deadbeef", 2048u, "ref one"), got));
        EXPECT_EQ(got.prefix_rows, 30u);
        EXPECT_FALSE(cache.lookup(make_bytes_key("cafebabe", 2048u, "ref one"), got)); // sha256 changed
        EXPECT_FALSE(cache.lookup(make_bytes_key("deadbeef", 2049u, "ref one"), got)); // len changed
        EXPECT_FALSE(cache.lookup(make_bytes_key("deadbeef", 2048u, "ref two"), got)); // ref_text changed
    }

    // 3. max_ram_bytes cap, oversized entry rejection, update-in-place, invalidate_all
    {
        // Entry with kv=100, ssm=100, codes=4*4=16, h=4*4=16 -> 232 bytes
        const RefPrefixCacheEntry e232 = make_prefix_entry(1, 5u, 100u, 100u);
        EXPECT_EQ(e232.ram_bytes(), 232u);

        RefPrefixCache cache(8u, 500u);
        const auto k0 = make_path_key("a.wav", 1ULL, 1LL, "");
        const auto k1 = make_path_key("b.wav", 2ULL, 2LL, "");
        const auto k2 = make_path_key("c.wav", 3ULL, 3LL, "");
        cache.put(k0, e232);
        cache.put(k1, e232);
        EXPECT_EQ(cache.size(), 2u);
        EXPECT_EQ(cache.ram_bytes(), 464u);

        // Adding 3rd (464 + 232 = 696 > 500) evicts k0 (LRU)
        cache.put(k2, e232);
        EXPECT_EQ(cache.size(), 2u);
        EXPECT_EQ(cache.ram_bytes(), 464u);
        RefPrefixCacheEntry got{};
        EXPECT_FALSE(cache.lookup(k0, got));
        EXPECT_TRUE(cache.lookup(k1, got));
        EXPECT_TRUE(cache.lookup(k2, got));

        // Update k1 in place with larger entry (300 bytes -> total 300 + 232 = 532 > 500 -> evicts k2!)
        const auto e300 = make_prefix_entry(9, 77u, 134u, 134u);
        EXPECT_EQ(e300.ram_bytes(), 300u);
        cache.put(k1, e300);
        EXPECT_EQ(cache.size(), 1u);
        EXPECT_EQ(cache.ram_bytes(), 300u);
        REQUIRE_TRUE(cache.lookup(k1, got));
        EXPECT_EQ(got.prefix_rows, 77u);
        EXPECT_FALSE(cache.lookup(k2, got));

        // Single oversized entry (> 500 bytes) must be rejected without evicting k1
        const auto e600 = make_prefix_entry(3, 99u, 300u, 268u);
        EXPECT_EQ(e600.ram_bytes(), 600u);
        const auto k_big = make_path_key("big.wav", 9ULL, 9LL, "");
        cache.put(k_big, e600);
        EXPECT_EQ(cache.size(), 1u);
        EXPECT_EQ(cache.ram_bytes(), 300u);
        EXPECT_TRUE(cache.lookup(k1, got));
        EXPECT_FALSE(cache.lookup(k_big, got));

        cache.invalidate_all();
        EXPECT_EQ(cache.size(), 0u);
        EXPECT_EQ(cache.ram_bytes(), 0u);
        EXPECT_FALSE(cache.lookup(k1, got));
    }

    // 4. max_entries == 0 disabled mode
    {
        RefPrefixCache disabled(0u, 1024ULL * 1024ULL);
        const auto k = make_path_key("x.wav", 10ULL, 10LL, "t");
        disabled.put(k, make_prefix_entry(1, 5u, 64u, 64u));
        EXPECT_EQ(disabled.size(), 0u);
        EXPECT_EQ(disabled.ram_bytes(), 0u);
        RefPrefixCacheEntry got{};
        EXPECT_FALSE(disabled.lookup(k, got));
        EXPECT_EQ(disabled.hits(), 0ULL);
        EXPECT_EQ(disabled.misses(), 1ULL);
    }
}

ORBIQ_TEST(RuntimeCpu, RefPrefixCacheConcurrentStress) {
    using namespace orbiq::runtime;
    RefPrefixCache cache(4u, 2048u);

    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&cache, t]() {
            RefPrefixCacheEntry got{};
            for (int i = 0; i < 400; ++i) {
                const int voice_id = (t * 3 + i) % 10;
                const auto k = make_path_key(
                    "voice_" + std::to_string(voice_id) + ".wav",
                    100ULL + static_cast<uint64_t>(voice_id),
                    500LL + voice_id,
                    "speaker");
                if ((i + t) % 3 == 0) {
                    cache.put(k, make_prefix_entry(voice_id + 1, static_cast<uint32_t>(voice_id + 1), 128u, 128u));
                } else if ((i + t) % 29 == 0) {
                    cache.invalidate_all();
                } else {
                    if (cache.lookup(k, got)) {
                        EXPECT_GT(got.prefix_rows, 0u);
                    }
                }
                EXPECT_LE(cache.size(), 4u);
                EXPECT_LE(cache.ram_bytes(), 2048u);
            }
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_LE(cache.size(), 4u);
    EXPECT_LE(cache.ram_bytes(), 2048u);
}

ORBIQ_TEST(RuntimeCpu, EngineImplConcurrentTtsOverlapAndMaxCap) {
    using namespace orbiq::api;

    // 1. Prove 4 concurrent synthesize_tts calls genuinely overlap in-flight (barrier requires all 4 simultaneously!)
    {
        auto mock_up = std::make_unique<MockConcurrentTtsRunner>(4u);
        auto* mock = mock_up.get();
        mock->target_barrier_count.store(4u, std::memory_order_release);
        EngineImpl engine(std::move(mock_up));

        std::vector<std::thread> workers;
        std::vector<orbiq_status_t> statuses(4, ORBIQ_ERR_INTERNAL);
        std::vector<float> first_samples(4, 0.0f);

        for (int i = 0; i < 4; ++i) {
            workers.emplace_back([&, i]() {
                struct Ctx {
                    float* out;
                } ctx{&first_samples[i]};
                auto cb = [](const float* s, size_t n, uint32_t, void* ud) -> int {
                    if (s && n > 0u) *static_cast<Ctx*>(ud)->out = s[0];
                    return 0;
                };
                const std::string txt(1u, static_cast<char>('A' + i));
                statuses[i] = engine.synthesize_tts(txt.c_str(), txt.size(), nullptr, cb, &ctx, nullptr);
            });
        }
        for (auto& w : workers) w.join();

        EXPECT_EQ(mock->peak_inflight.load(), 4u);
        for (int i = 0; i < 4; ++i) {
            EXPECT_EQ(statuses[i], ORBIQ_OK);
            EXPECT_NEAR(first_samples[i], static_cast<float>('A' + i) / 256.0f, 1e-6);
        }
    }

    // 2. Prove max_concurrent_requests=4 caps 6 simultaneous callers cleanly without overflow
    {
        auto mock_up = std::make_unique<MockConcurrentTtsRunner>(4u);
        auto* mock = mock_up.get();
        mock->hold_until_released.store(true, std::memory_order_release);
        EngineImpl engine(std::move(mock_up));

        std::vector<std::thread> workers;
        std::vector<orbiq_status_t> statuses(6, ORBIQ_ERR_INTERNAL);
        for (int i = 0; i < 6; ++i) {
            workers.emplace_back([&, i]() {
                auto cb = [](const float*, size_t, uint32_t, void*) -> int { return 0; };
                const std::string txt = "msg_" + std::to_string(i);
                statuses[i] = engine.synthesize_tts(txt.c_str(), txt.size(), nullptr, cb, nullptr, nullptr);
            });
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
        while (mock->inflight.load(std::memory_order_acquire) < 4u &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_EQ(mock->inflight.load(), 4u);
        EXPECT_EQ(mock->peak_inflight.load(), 4u);

        mock->release_all();
        for (auto& w : workers) w.join();

        EXPECT_EQ(mock->peak_inflight.load(), 4u);
        for (int i = 0; i < 6; ++i) {
            EXPECT_EQ(statuses[i], ORBIQ_OK);
        }
    }
}

ORBIQ_TEST(RuntimeCpu, EngineImplPerSessionCancelAndCloseDrain) {
    using namespace orbiq::api;

    // 1. Cancel 1 of 4 active sessions while sibling 3 finish ORBIQ_OK with exact PCM
    {
        auto mock_up = std::make_unique<MockConcurrentTtsRunner>(4u);
        auto* mock = mock_up.get();
        mock->hold_until_released.store(true, std::memory_order_release);
        auto engine = std::make_shared<EngineImpl>(std::move(mock_up));

        std::vector<std::unique_ptr<SessionImpl>> sessions;
        for (int i = 0; i < 4; ++i) {
            sessions.push_back(std::make_unique<SessionImpl>(engine));
        }

        std::vector<std::thread> workers;
        std::vector<orbiq_status_t> statuses(4, ORBIQ_ERR_INTERNAL);
        std::vector<std::vector<float>> pcms(4);

        for (int i = 0; i < 4; ++i) {
            workers.emplace_back([&, i]() {
                auto cb = [](const float* s, size_t n, uint32_t, void* ud) -> int {
                    auto* out = static_cast<std::vector<float>*>(ud);
                    if (s && n > 0u) out->insert(out->end(), s, s + n);
                    return 0;
                };
                const std::string txt(1u, static_cast<char>('K' + i));
                statuses[i] = sessions[i]->synthesize_tts(
                    txt.c_str(), txt.size(), nullptr, cb, &pcms[i], nullptr);
            });
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
        while (mock->inflight.load(std::memory_order_acquire) < 4u &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        REQUIRE_EQ(mock->inflight.load(), 4u);

        // Cancel ONLY session 1 and verify it exits BEFORE releasing the other 3!
        sessions[1]->cancel();
        while (mock->inflight.load(std::memory_order_acquire) > 3u &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        EXPECT_EQ(mock->inflight.load(), 3u);

        mock->release_all();
        for (auto& w : workers) w.join();

        EXPECT_EQ(statuses[1], ORBIQ_ERR_CANCELLED);
        EXPECT_TRUE(pcms[1].empty());
        for (int i : {0, 2, 3}) {
            EXPECT_EQ(statuses[i], ORBIQ_OK);
            REQUIRE_EQ(pcms[i].size(), 4u);
            EXPECT_NEAR(pcms[i][0], static_cast<float>('K' + i) / 256.0f, 1e-6);
        }
    }

    // 2. Closing engine (sole shared_ptr refcount=1) while 4 concurrent calls are active
    //    cleanly cancels & drains all 4 before destroying runner (zero UAF)!
    {
        std::atomic<uint32_t> ext_close_inf{999u};
        std::atomic<uint32_t> ext_dtor_inf{999u};
        auto mock_up = std::make_unique<MockConcurrentTtsRunner>(4u, &ext_close_inf, &ext_dtor_inf);
        auto* mock = mock_up.get();
        mock->hold_until_released.store(true, std::memory_order_release);
        auto impl = std::make_shared<EngineImpl>(std::move(mock_up));
        std::weak_ptr<EngineImpl> weak_impl = impl;
        orbiq_engine_t* eng = wrap_engine_impl_for_test(std::move(impl));
        REQUIRE_TRUE(eng != nullptr);

        std::vector<std::thread> workers;
        std::vector<orbiq_status_t> statuses(4, ORBIQ_OK);
        for (int i = 0; i < 4; ++i) {
            workers.emplace_back([&, i]() {
                auto cb = [](const float*, size_t, uint32_t, void*) -> int { return 0; };
                statuses[i] = orbiq_engine_synthesize_tts(
                    eng, "drain", 5u, nullptr, cb, nullptr, nullptr);
            });
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
        while (mock->inflight.load(std::memory_order_acquire) < 4u &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        REQUIRE_EQ(mock->inflight.load(), 4u);

        orbiq_engine_close(eng);
        for (auto& w : workers) w.join();

        EXPECT_TRUE(weak_impl.expired());
        EXPECT_EQ(ext_close_inf.load(), 0u);
        EXPECT_EQ(ext_dtor_inf.load(), 0u);
        for (int i = 0; i < 4; ++i) {
            EXPECT_EQ(statuses[i], ORBIQ_ERR_CANCELLED);
        }
    }

    // 3. Two concurrent calls sharing ONE SessionImpl: finishing one must NOT erase the other's cancel flag!
    {
        auto mock_up = std::make_unique<MockConcurrentTtsRunner>(4u);
        auto* mock = mock_up.get();
        auto engine = std::make_shared<EngineImpl>(std::move(mock_up));
        SessionImpl shared_sess(engine);

        std::atomic<orbiq_status_t> st_slow{ORBIQ_OK};
        std::atomic<orbiq_status_t> st_fast{ORBIQ_ERR_INTERNAL};

        std::thread t_slow([&]() {
            auto cb = [](const float*, size_t, uint32_t, void*) -> int { return 0; };
            st_slow.store(shared_sess.synthesize_tts(
                "hold_until_cancel", 17u, nullptr, cb, nullptr, nullptr));
        });

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
        while (mock->inflight.load(std::memory_order_acquire) < 1u &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        REQUIRE_EQ(mock->inflight.load(), 1u);

        std::thread t_fast([&]() {
            auto cb = [](const float*, size_t, uint32_t, void*) -> int { return 0; };
            st_fast.store(shared_sess.synthesize_tts("fast", 4u, nullptr, cb, nullptr, nullptr));
        });
        t_fast.join();
        EXPECT_EQ(st_fast.load(), ORBIQ_OK);
        EXPECT_EQ(mock->inflight.load(), 1u);

        // t_fast finished and removed ONE entry for &cancel_flag_; close() must STILL cancel t_slow!
        engine->close();
        t_slow.join();
        EXPECT_EQ(st_slow.load(), ORBIQ_ERR_CANCELLED);
    }
}

ORBIQ_TEST(RuntimeCpu, EngineImplVerifyAndGenerateExcludeConcurrentTts) {
    using namespace orbiq::api;

    auto mock_up = std::make_unique<MockConcurrentTtsRunner>(4u);
    auto* mock = mock_up.get();
    mock->hold_until_released.store(true, std::memory_order_release);
    EngineImpl engine(std::move(mock_up));

    // 1. Start 2 concurrent TTS calls, then start verify() which must wait for them to drain (inflight == 0)!
    std::vector<std::thread> tts_threads;
    std::vector<orbiq_status_t> tts_st(2, ORBIQ_ERR_INTERNAL);
    for (int i = 0; i < 2; ++i) {
        tts_threads.emplace_back([&, i]() {
            auto cb = [](const float*, size_t, uint32_t, void*) -> int { return 0; };
            tts_st[i] = engine.synthesize_tts("hello", 5u, nullptr, cb, nullptr, nullptr);
        });
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
    while (mock->inflight.load(std::memory_order_acquire) < 2u &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    REQUIRE_EQ(mock->inflight.load(), 2u);

    mock->hold_exclusive.store(true, std::memory_order_release);
    std::atomic<orbiq_status_t> verify_st{ORBIQ_ERR_INTERNAL};
    std::thread verify_thr([&]() {
        verify_st.store(engine.verify(false));
    });

    // verify_thr MUST block waiting for active_inflight_ == 0 (cannot enter verify_weights yet!)
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_FALSE(mock->in_exclusive.load());

    // Release the 2 TTS calls -> verify_thr enters verify_weights with inflight == 0!
    mock->release_all();
    for (auto& t : tts_threads) t.join();

    while (!mock->in_exclusive.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    EXPECT_TRUE(mock->in_exclusive.load());

    // Launch a new concurrent TTS call while verify() is holding exclusive_op_active_ -> MUST wait!
    std::atomic<orbiq_status_t> late_tts_st{ORBIQ_ERR_INTERNAL};
    std::thread late_tts_thr([&]() {
        auto cb = [](const float*, size_t, uint32_t, void*) -> int { return 0; };
        late_tts_st.store(engine.synthesize_tts("after_verify", 12u, nullptr, cb, nullptr, nullptr));
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_EQ(mock->inflight.load(), 0u);
    EXPECT_FALSE(mock->saw_exclusive_overlap.load());

    mock->hold_exclusive.store(false, std::memory_order_release);
    verify_thr.join();
    late_tts_thr.join();

    EXPECT_EQ(verify_st.load(), ORBIQ_OK);
    EXPECT_EQ(mock->verify_calls.load(), 1u);
    EXPECT_EQ(late_tts_st.load(), ORBIQ_OK);
    EXPECT_FALSE(mock->saw_exclusive_overlap.load());

    // 2. Same mutual exclusion check for generate_text() vs concurrent synthesize_tts()
    mock->hold_exclusive.store(true, std::memory_order_release);
    std::atomic<orbiq_status_t> gen_st{ORBIQ_OK};
    std::thread gen_thr([&]() {
        auto tok_cb = [](int32_t, const char*, size_t, void*) -> int { return 0; };
        gen_st.store(engine.generate_text("hi", 2u, nullptr, tok_cb, nullptr, nullptr));
    });
    while (!mock->in_exclusive.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    EXPECT_TRUE(mock->in_exclusive.load());

    std::atomic<orbiq_status_t> during_gen_tts{ORBIQ_ERR_INTERNAL};
    std::thread tts_during_gen([&]() {
        auto cb = [](const float*, size_t, uint32_t, void*) -> int { return 0; };
        during_gen_tts.store(engine.synthesize_tts("after_gen", 9u, nullptr, cb, nullptr, nullptr));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_EQ(mock->inflight.load(), 0u);
    EXPECT_FALSE(mock->saw_exclusive_overlap.load());

    mock->hold_exclusive.store(false, std::memory_order_release);
    gen_thr.join();
    tts_during_gen.join();

    EXPECT_EQ(gen_st.load(), ORBIQ_ERR_UNSUPPORTED);
    EXPECT_EQ(mock->gen_calls.load(), 1u);
    EXPECT_EQ(during_gen_tts.load(), ORBIQ_OK);
    EXPECT_FALSE(mock->saw_exclusive_overlap.load());
}

ORBIQ_TEST(RuntimeCpu, Drama3WeightsGettersAndCpuEmbedDecodeRoundtrip) {
    using namespace orbiq::format;
    using namespace orbiq::models::drama3;
    using namespace orbiq::runtime;
    using namespace orbiq::test;

    // 1. Default-constructed Drama3Weights exposes null/empty GPU decode embedding getters
    {
        Drama3Weights w;
        EXPECT_FALSE(w.is_loaded());
        EXPECT_EQ(w.d_sem_embed_f16(), 0ULL);
        EXPECT_EQ(w.sem_embed_rows(), 0u);
        EXPECT_EQ(w.sem_embed_start_id(), 0);
        EXPECT_EQ(w.sem_embed_end_id(), -1);
        EXPECT_EQ(w.sem_embed_eos_id(), -1);
        EXPECT_EQ(w.sem_embed_eos_row(), 0u);
        EXPECT_EQ(w.d_mtp_cb_embed_f16(0u), 0ULL);
        EXPECT_EQ(w.mtp_cb_embed_bytes(), 0u);
    }

    // 2. Verify `MemoryPlanner::estimate_dense_unpack_extra_bytes` for U4_b64 vs U6_b256
    {
        const auto fp = ModelMemoryFootprint::drama3_q2_profile();
        const uint64_t ex_u4 = MemoryPlanner::estimate_dense_unpack_extra_bytes(fp, DenseUnpackMode::U4_b64);
        const uint64_t ex_u6 = MemoryPlanner::estimate_dense_unpack_extra_bytes(fp, DenseUnpackMode::U6_b256);
        EXPECT_GT(ex_u4, 0ULL);
        EXPECT_LT(ex_u4, ex_u6);
        EXPECT_GE(ex_u6 - ex_u4, 240ULL * MemoryPlanner::kMiB);
    }

    // 3. Verify `Drama3Weights::decode_tensor_row_cpu` & `read_mtp_host_emb_row` FP16 roundtrip
    TempDir tmp("drama3_emb_cpu");
    SyntheticOmoeBuilder b;
    b.model_metadata_json = "{\"architecture\":\"FishOmniModel\",\"num_layers\":1,\"hidden_size\":256}";
    b.add_raw_f16("model.embed_tokens.weight", {8, 256}, "embedding");
    b.add_raw_f16("audio_decoder_mtp.layers.1.codebook_embedding.weight", {8, 256}, "embedding");
    const std::string p = tmp.file("emb_check.omoe");
    REQUIRE_TRUE(b.write_to_file(p));

    std::string err;
    OmoeReader reader;
    REQUIRE_EQ(reader.open(p, &err), ORBIQ_OK);
    const auto* emb_tv = reader.find_tensor("model.embed_tokens.weight");
    const auto* mtp_tv = reader.find_tensor("audio_decoder_mtp.layers.1.codebook_embedding.weight");
    REQUIRE_TRUE(emb_tv && mtp_tv);

    std::vector<float> row_f32(256, 0.0f);
    REQUIRE_TRUE(Drama3Weights::decode_tensor_row_cpu(*emb_tv, nullptr, 3u, row_f32.data()));
    const uint16_t* raw_emb = reinterpret_cast<const uint16_t*>(emb_tv->payload.data) + 3u * 256u;
    for (uint32_t d = 0u; d < 256u; ++d) {
        EXPECT_EQ(orbiq::audio::detail::fp16_to_f32_exact(raw_emb[d]), row_f32[d]);
    }

    Drama3Weights w;
    Drama3MtpLayer ml{};
    ml.emb_view       = mtp_tv;
    ml.emb_vocab_rows = 8u;
    std::vector<uint16_t> mtp_f16(256, 0u);
    REQUIRE_TRUE(w.read_mtp_host_emb_row(ml, 5, 256u, mtp_f16.data()));
    const uint16_t* raw_mtp = reinterpret_cast<const uint16_t*>(mtp_tv->payload.data) + 5u * 256u;
    for (uint32_t d = 0u; d < 256u; ++d) {
        EXPECT_EQ(mtp_f16[d], raw_mtp[d]);
    }
}

ORBIQ_TEST_MAIN("test_runtime_cpu")
