#include "runtime/memory_planner.h"
#include "runtime/scheduler.h"
#include "tests/common/synthetic_fixtures.h"
#include "tests/common/test_env.h"
#include "tests/common/test_harness.h"

#include <atomic>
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
        EXPECT_EQ(plan.dense_unpack_mode, DenseUnpackMode::U6_b256);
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

ORBIQ_TEST_MAIN("test_runtime_cpu")
