#include "runtime/memory_planner.h"
#include "runtime/scheduler.h"
#include "tests/common/synthetic_fixtures.h"
#include "tests/common/test_env.h"
#include "tests/common/test_harness.h"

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

ORBIQ_TEST_MAIN("test_runtime_cpu")
