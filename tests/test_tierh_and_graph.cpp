#include "backend/cuda/cuda_codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ops_dispatcher.h"
#include "backend/cuda/ptx_registry.h"
#include "format/omoe_reader.h"
#include "orbiq/engine.h"
#include "runtime/cuda_graph_cache.h"
#include "runtime/expert_lru_cache.h"
#include "runtime/kv_gdn_pool.h"
#include "runtime/memory_planner.h"
#include "runtime/pinned_dma.h"
#include "runtime/scheduler.h"
#include "tests/common/synthetic_fixtures.h"
#include "tests/common/test_env.h"
#include "tests/common/test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

orbiq_open_options_t make_default_opts() {
    orbiq_open_options_t o{};
    o.struct_size = static_cast<uint32_t>(sizeof(o));
    o.tier        = static_cast<uint32_t>(ORBIQ_TIER_AUTO);
    return o;
}

} // namespace

ORBIQ_TEST(TierHAndGraph, MemoryPlannerProfilesAndArena) {
    using namespace orbiq::runtime;
    constexpr uint64_t kGiB = MemoryPlanner::kGiB;
    constexpr uint64_t kMiB = MemoryPlanner::kMiB;

    const auto q2_fp = ModelMemoryFootprint::drama3_q2_profile();
    const auto q4_fp = ModelMemoryFootprint::drama3_q4_studio_profile();
    const auto opts  = make_default_opts();

    auto check_arena_covers_pool = [&](const TierPlan& plan, const ModelMemoryFootprint& fp) {
        KvGdnPoolConfig pcfg{};
        pcfg.max_batch_size      = plan.max_batch_size;
        pcfg.max_seq_len         = fp.default_max_seq_len;
        pcfg.page_size           = 16u;
        pcfg.num_kv_layers       = fp.num_kv_layers + fp.num_mtp_kv_layers;
        pcfg.num_kv_heads        = fp.num_kv_heads;
        pcfg.kv_head_dim         = fp.kv_head_dim;
        pcfg.num_deltanet_layers = fp.num_deltanet_layers;
        pcfg.deltanet_v_heads    = fp.deltanet_v_heads;
        pcfg.deltanet_head_dim   = fp.deltanet_head_dim;
        pcfg.deltanet_conv_dim   = fp.deltanet_conv_dim;
        const uint64_t real_pool = KvGdnPool::estimate_vram_bytes(pcfg);
        EXPECT_GE(plan.kv_gdn_arena_bytes, real_pool + 64ULL * kMiB);
    };

    // 1. 6 GB RTX 2060 Windows WDDM + q2-pro -> Tier H, <= 4,900 MiB (with >= 64 MiB safety margin)
    const TierPlan p6_q2 = MemoryPlanner::plan_from_footprint(
        q2_fp, 5600ULL * kMiB, opts, 6ULL * kGiB, true);
    EXPECT_EQ(p6_q2.tier, ORBIQ_TIER_H);
    EXPECT_FALSE(p6_q2.all_experts_resident);
    EXPECT_FALSE(p6_q2.embed_on_gpu);
    EXPECT_FALSE(p6_q2.enable_cuda_graph);
    EXPECT_TRUE(p6_q2.fits_budget);
    EXPECT_LE(p6_q2.vram_budget_bytes, 4900ULL * kMiB);
    EXPECT_LE(p6_q2.estimated_peak_vram_bytes + 64ULL * kMiB, 4900ULL * kMiB);
    EXPECT_GE(p6_q2.lru_slot_count, 1600u);
    check_arena_covers_pool(p6_q2, q2_fp);

    // 2. 12 GB RTX 3060 Windows WDDM + q2-pro -> Tier M preserving full CUDA Graphs, U6_b256 @ B=2
    const TierPlan p12_q2 = MemoryPlanner::plan_from_footprint(
        q2_fp, 11800ULL * kMiB, opts, 12ULL * kGiB, true);
    EXPECT_EQ(p12_q2.tier, ORBIQ_TIER_M);
    EXPECT_TRUE(p12_q2.all_experts_resident);
    EXPECT_TRUE(p12_q2.enable_cuda_graph);
    EXPECT_TRUE(p12_q2.fits_budget);
    EXPECT_FALSE(p12_q2.embed_on_gpu);
    EXPECT_EQ(p12_q2.max_batch_size, 2u);
    EXPECT_EQ(p12_q2.dense_unpack_mode, DenseUnpackMode::U6_b256);
    EXPECT_LE(p12_q2.estimated_peak_vram_bytes, p12_q2.vram_budget_bytes);
    check_arena_covers_pool(p12_q2, q2_fp);

    // 3. 16 GB GPU + q2-pro -> Tier M, full CUDA Graphs preserved, B=4
    const TierPlan p16_q2 = MemoryPlanner::plan_from_footprint(
        q2_fp, 15500ULL * kMiB, opts, 16ULL * kGiB, true);
    EXPECT_TRUE(p16_q2.all_experts_resident);
    EXPECT_TRUE(p16_q2.enable_cuda_graph);
    EXPECT_TRUE(p16_q2.fits_budget);
    EXPECT_GE(p16_q2.max_batch_size, 4u);
    check_arena_covers_pool(p16_q2, q2_fp);

    // 4. 24 GB RTX 4090 + q2-pro -> Tier S, full-resident + CUDA Graphs B>=4 (embed_on_gpu=false in Phase 1)
    const TierPlan p24_q2 = MemoryPlanner::plan_from_footprint(
        q2_fp, 23200ULL * kMiB, opts, 24ULL * kGiB, true);
    EXPECT_EQ(p24_q2.tier, ORBIQ_TIER_S);
    EXPECT_TRUE(p24_q2.all_experts_resident);
    EXPECT_FALSE(p24_q2.embed_on_gpu);
    EXPECT_TRUE(p24_q2.enable_cuda_graph);
    EXPECT_GE(p24_q2.max_batch_size, 4u);
    check_arena_covers_pool(p24_q2, q2_fp);

    // 5. Q4-Studio: 12 GB & 16 GB -> auto Tier H; 24 GB -> Tier S
    const TierPlan p12_q4 = MemoryPlanner::plan_from_footprint(
        q4_fp, 11800ULL * kMiB, opts, 12ULL * kGiB, true);
    EXPECT_EQ(p12_q4.tier, ORBIQ_TIER_H);
    EXPECT_FALSE(p12_q4.all_experts_resident);
    EXPECT_GT(p12_q4.lru_slot_count, 1000u);
    check_arena_covers_pool(p12_q4, q4_fp);

    const TierPlan p16_q4 = MemoryPlanner::plan_from_footprint(
        q4_fp, 15500ULL * kMiB, opts, 16ULL * kGiB, true);
    EXPECT_EQ(p16_q4.tier, ORBIQ_TIER_H);
    EXPECT_FALSE(p16_q4.all_experts_resident);
    EXPECT_GT(p16_q4.lru_slot_count, 3000u);
    check_arena_covers_pool(p16_q4, q4_fp);

    const TierPlan p24_q4 = MemoryPlanner::plan_from_footprint(
        q4_fp, 23400ULL * kMiB, opts, 24ULL * kGiB, false);
    EXPECT_EQ(p24_q4.tier, ORBIQ_TIER_S);
    EXPECT_TRUE(p24_q4.all_experts_resident);
    EXPECT_TRUE(p24_q4.enable_cuda_graph);
    check_arena_covers_pool(p24_q4, q4_fp);
}

ORBIQ_TEST(TierHAndGraph, CudaGraphCaptureAndZeroSyncReplay) {
    using namespace orbiq::cuda;
    using namespace orbiq::runtime;

    CudaDriver driver;
    std::string err;
    REQUIRE_EQ(driver.open(0, &err), ORBIQ_OK);
    const uint64_t live_before = driver.live_alloc_bytes();

    {
        PtxKernelRegistry registry;
        REQUIRE_EQ(registry.load_all(driver, true, &err), ORBIQ_OK);
        CudaOpsDispatcher ops;
        REQUIRE_EQ(ops.init(driver, registry, &err), ORBIQ_OK);

        CudaStream stream;
        REQUIRE_EQ(stream.create(driver), ORBIQ_OK);

        CudaCodecBackend codec(driver, registry);
        REQUIRE_EQ(codec.reserve_scratch(4u, 512u), ORBIQ_OK);

        CudaGraphCache graph_cache;
        REQUIRE_EQ(graph_cache.init(driver, &err), ORBIQ_OK);

        constexpr uint32_t kNumLayers = 4u;
        constexpr uint32_t kDim       = 512u;
        constexpr uint32_t kExperts   = 32u;
        constexpr uint32_t kTopK      = 8u;

        DeviceBuffer d_x_in, d_x_work, d_norm_out, d_rht_out, d_norm_w;
        DeviceBuffer d_topk_ids, d_topk_w;
        REQUIRE_EQ(d_x_in.allocate(driver, 4u * kDim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_x_work.allocate(driver, 4u * kDim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_norm_out.allocate(driver, 4u * kDim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_rht_out.allocate(driver, 4u * kDim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_norm_w.allocate(driver, kNumLayers * kDim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_topk_ids.allocate(driver, 4u * kTopK * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_topk_w.allocate(driver, 4u * kTopK * sizeof(float)), ORBIQ_OK);

        std::vector<float> h_w(kNumLayers * kDim);
        for (size_t i = 0u; i < h_w.size(); ++i) {
            h_w[i] = 0.05f * std::sin(static_cast<float>(i) * 0.13f);
        }
        REQUIRE_EQ(d_norm_w.copy_from_host(h_w.data(), h_w.size() * sizeof(float)), ORBIQ_OK);

        auto run_4layer_step = [&](uint32_t B, StreamHandle st) -> orbiq_status_t {
            orbiq_status_t s = driver.memcpy_dtod_async(
                d_x_work.ptr(), d_x_in.ptr(), static_cast<size_t>(B) * kDim * sizeof(float), st);
            if (s != ORBIQ_OK) return s;

            for (uint32_t L = 0u; L < kNumLayers; ++L) {
                const DevicePtr w_ptr = d_norm_w.ptr() + static_cast<size_t>(L) * kDim * sizeof(float);
                s = ops.zero_centered_rmsnorm(
                    d_x_work.ptr(), w_ptr, d_norm_out.ptr(), B, kDim, 1e-6f, st, true, true);
                if (s != ORBIQ_OK) return s;

                const uint64_t seed = 0x123456789ABCDEF0ULL + L;
                s = codec.rht_forward(
                    d_norm_out.ptr(), d_rht_out.ptr(), B, kDim, seed, OMOE_RHT_FULL, st);
                if (s != ORBIQ_OK) return s;

                s = ops.partial_rope(
                    d_rht_out.ptr(), graph_cache.device_positions(), 0,
                    B, 8u, 64u, 32u, 10000.0f, false, st);
                if (s != ORBIQ_OK) return s;

                s = ops.router_softmax_topk(
                    d_rht_out.ptr(), d_topk_ids.ptr(), d_topk_w.ptr(),
                    B, kExperts, kTopK, true, st);
                if (s != ORBIQ_OK) return s;

                s = ops.axpy(d_x_work.ptr(), d_rht_out.ptr(), 0.25f, B * kDim, st);
                if (s != ORBIQ_OK) return s;
            }
            return ORBIQ_OK;
        };

        DeviceBuffer d_replay_outs[3];
        for (int r = 0; r < 3; ++r) {
            REQUIRE_EQ(d_replay_outs[r].allocate(driver, 4u * kDim * sizeof(float)), ORBIQ_OK);
        }

        for (uint32_t B : {1u, 4u}) {
            std::vector<float> h_in(static_cast<size_t>(B) * kDim);
            for (size_t i = 0u; i < h_in.size(); ++i) {
                h_in[i] = std::cos(static_cast<float>(i) * 0.07f + static_cast<float>(B));
            }
            REQUIRE_EQ(d_x_in.copy_from_host(h_in.data(), h_in.size() * sizeof(float)), ORBIQ_OK);

            const int32_t step_pos_base[3] = {5, 29, 73};
            std::vector<std::vector<float>> eager_outs(3, std::vector<float>(h_in.size()));
            for (int rep = 0; rep < 3; ++rep) {
                GraphStepScalars sc{};
                sc.active_batch = B;
                sc.step_index   = static_cast<uint32_t>(rep);
                for (uint32_t b = 0u; b < B; ++b) {
                    sc.slot_ids[b]  = static_cast<int32_t>(b);
                    sc.positions[b] = step_pos_base[rep] + static_cast<int32_t>(b * 7u);
                    sc.seq_lens[b]  = sc.positions[b] + 1;
                }
                REQUIRE_EQ(graph_cache.update_step_scalars_async(sc, stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(run_4layer_step(B, stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(stream.synchronize(), ORBIQ_OK);
                REQUIRE_EQ(d_x_work.copy_to_host(eager_outs[rep].data(), h_in.size() * sizeof(float)), ORBIQ_OK);
            }

            GraphStepScalars sc_init{};
            sc_init.active_batch = B;
            REQUIRE_EQ(graph_cache.update_step_scalars_async(sc_init, stream.handle()), ORBIQ_OK);
            bool was_captured = false;
            const GraphCacheKey key{CudaGraphCache::bucket_for_batch(B), 0u};
            REQUIRE_EQ(graph_cache.capture_or_replay(
                           key, stream.handle(),
                           [&](StreamHandle st) { return run_4layer_step(B, st); },
                           &was_captured, &err),
                       ORBIQ_OK);
            EXPECT_TRUE(was_captured);

            for (int rep = 0; rep < 3; ++rep) {
                GraphStepScalars sc{};
                sc.active_batch = B;
                sc.step_index   = static_cast<uint32_t>(rep + 1);
                for (uint32_t b = 0u; b < B; ++b) {
                    sc.slot_ids[b]  = static_cast<int32_t>(b);
                    sc.positions[b] = step_pos_base[rep] + static_cast<int32_t>(b * 7u);
                    sc.seq_lens[b]  = sc.positions[b] + 1;
                }
                REQUIRE_EQ(graph_cache.update_step_scalars_async(sc, stream.handle()), ORBIQ_OK);
                bool cap2 = true;
                REQUIRE_EQ(graph_cache.capture_or_replay(
                               key, stream.handle(),
                               [&](StreamHandle st) { return run_4layer_step(B, st); },
                               &cap2, &err),
                           ORBIQ_OK);
                EXPECT_FALSE(cap2);
                REQUIRE_EQ(driver.memcpy_dtod_async(
                               d_replay_outs[rep].ptr(), d_x_work.ptr(),
                               h_in.size() * sizeof(float), stream.handle()),
                           ORBIQ_OK);
            }
            REQUIRE_EQ(stream.synchronize(), ORBIQ_OK);

            float worst_abs = 0.0f;
            std::vector<std::vector<float>> graph_outs(3, std::vector<float>(h_in.size()));
            for (int rep = 0; rep < 3; ++rep) {
                REQUIRE_EQ(d_replay_outs[rep].copy_to_host(
                               graph_outs[rep].data(), h_in.size() * sizeof(float)),
                           ORBIQ_OK);
                for (size_t i = 0u; i < h_in.size(); ++i) {
                    worst_abs = std::max(worst_abs, std::abs(eager_outs[rep][i] - graph_outs[rep][i]));
                }
            }
            EXPECT_LE(worst_abs, 1e-5f);
            float diff_01 = 0.0f, diff_12 = 0.0f;
            for (size_t i = 0u; i < h_in.size(); ++i) {
                diff_01 = std::max(diff_01, std::abs(graph_outs[0][i] - graph_outs[1][i]));
                diff_12 = std::max(diff_12, std::abs(graph_outs[1][i] - graph_outs[2][i]));
            }
            EXPECT_GT(diff_01, 1e-2f);
            EXPECT_GT(diff_12, 1e-2f);
        }

        const GraphCacheStats gs = graph_cache.stats();
        EXPECT_EQ(gs.captures, 2u);
        EXPECT_EQ(gs.replays, 8u);
        EXPECT_EQ(gs.cached_count, 2u);
        EXPECT_EQ(driver.live_graph_exec_count(), 2ULL);
    }

    EXPECT_EQ(driver.live_alloc_bytes(), live_before);
    EXPECT_EQ(driver.live_graph_exec_count(), 0ULL);
}

ORBIQ_TEST(TierHAndGraph, ExpertLruAsyncDmaBorrowAndHardening) {
    using namespace orbiq::cuda;
    using namespace orbiq::runtime;

    CudaDriver driver;
    std::string err;
    REQUIRE_EQ(driver.open(0, &err), ORBIQ_OK);
    const uint64_t live_before = driver.live_alloc_bytes();

    {
        CudaStream compute_stream;
        REQUIRE_EQ(compute_stream.create(driver), ORBIQ_OK);

        constexpr uint32_t kLayers       = 4u;
        constexpr uint32_t kExpPerLayer  = 16u;
        constexpr uint32_t kCacheSlots   = 16u;
        constexpr size_t   kGwBytes      = 16384u;
        constexpr size_t   kGsBytes      = 512u;
        constexpr size_t   kUwBytes      = 16384u;
        constexpr size_t   kUsBytes      = 512u;
        constexpr size_t   kDwBytes      = 16384u;
        constexpr size_t   kDsBytes      = 512u;

        const ExpertSlotLayout layout = ExpertSlotLayout::compute(
            kGwBytes, kGsBytes, kUwBytes, kUsBytes, kDwBytes, kDsBytes);

        std::vector<std::vector<uint8_t>> host_blobs(kLayers * kExpPerLayer);
        PinnedExpertStore store;
        REQUIRE_EQ(store.init(kLayers, kExpPerLayer, &err), ORBIQ_OK);

        for (uint32_t L = 0u; L < kLayers; ++L) {
            for (uint32_t E = 0u; E < kExpPerLayer; ++E) {
                const size_t idx = static_cast<size_t>(L) * kExpPerLayer + E;
                auto& buf = host_blobs[idx];
                buf.resize(kGwBytes + kGsBytes + kUwBytes + kUsBytes + kDwBytes + kDsBytes);
                const uint8_t tag = static_cast<uint8_t>((L * 31u + E * 7u + 13u) & 0xFFu);
                for (size_t k = 0u; k < buf.size(); ++k) {
                    buf[k] = static_cast<uint8_t>((tag + (k & 0xFFu) + ((k >> 8) * 3u)) & 0xFFu);
                }
                ExpertHostDesc desc{};
                desc.layer_idx     = L;
                desc.expert_idx    = E;
                desc.codec_id      = OMOE_CODEC_RAW;
                desc.m_inter       = 256u;
                desc.k_hidden      = 256u;
                desc.n_active      = 256u;
                desc.down_padded_k = 256u;
                size_t off = 0u;
                desc.gw_ptr = buf.data() + off; desc.gw_bytes = kGwBytes; off += kGwBytes;
                desc.gs_ptr = buf.data() + off; desc.gs_bytes = kGsBytes; off += kGsBytes;
                desc.uw_ptr = buf.data() + off; desc.uw_bytes = kUwBytes; off += kUwBytes;
                desc.us_ptr = buf.data() + off; desc.us_bytes = kUsBytes; off += kUsBytes;
                desc.dw_ptr = buf.data() + off; desc.dw_bytes = kDwBytes; off += kDwBytes;
                desc.ds_ptr = buf.data() + off; desc.ds_bytes = kDsBytes;
                REQUIRE_EQ(store.set_expert(desc), ORBIQ_OK);
            }
        }

        ExpertLruCache cache;
        REQUIRE_EQ(cache.init(driver, kLayers, kExpPerLayer, kCacheSlots, layout, &err), ORBIQ_OK);
        AsyncExpertDma dma;
        REQUIRE_EQ(dma.init(driver, layout, 8u, false, nullptr, &err), ORBIQ_OK);

        std::vector<uint8_t> readback_gw(kGwBytes), readback_ds(kDsBytes);

        // Heavy churn test across 4 layers x 8 steps
        for (uint32_t step = 0u; step < 8u; ++step) {
            for (uint32_t L = 0u; L < kLayers; ++L) {
                cache.begin_layer_epoch();
                uint32_t req[4] = {
                    (step * 3u + L + 0u) % kExpPerLayer,
                    (step * 3u + L + 1u) % kExpPerLayer,
                    (step * 3u + L + 2u) % kExpPerLayer,
                    (step * 3u + L + 5u) % kExpPerLayer,
                };
                LayerMissPlan plan{};
                REQUIRE_EQ(dma.prepare_layer_misses_async(
                               L, req, store, cache, compute_stream.handle(), plan, &err),
                           ORBIQ_OK);
                if (plan.dma_launched) {
                    REQUIRE_EQ(dma.wait_misses_on_compute_stream(compute_stream.handle()), ORBIQ_OK);
                }
                std::vector<DeviceExpertSlot> dev_tbl(kExpPerLayer);
                REQUIRE_EQ(driver.memcpy_dtoh_async(
                               dev_tbl.data(), cache.device_layer_table(L),
                               kExpPerLayer * sizeof(DeviceExpertSlot), compute_stream.handle()),
                           ORBIQ_OK);
                REQUIRE_EQ(compute_stream.synchronize(), ORBIQ_OK);

                for (uint32_t e : req) {
                    const auto& slot = dev_tbl[e];
                    REQUIRE_TRUE(slot.gw != 0ULL && slot.ds != 0ULL && slot.n_active == 256u);
                    const ExpertHostDesc* ref = store.find(L, e);
                    REQUIRE_TRUE(ref != nullptr);
                    REQUIRE_EQ(driver.memcpy_dtoh(readback_gw.data(), slot.gw, kGwBytes), ORBIQ_OK);
                    REQUIRE_EQ(driver.memcpy_dtoh(readback_ds.data(), slot.ds, kDsBytes), ORBIQ_OK);
                    EXPECT_EQ(std::memcmp(readback_gw.data(), ref->gw_ptr, kGwBytes), 0);
                    EXPECT_EQ(std::memcmp(readback_ds.data(), ref->ds_ptr, kDsBytes), 0);
                }
            }
        }

        // Fixed leak test: >= 16 MiB fallback alloc + exact driver.live_alloc_bytes() == 0 delta!
        const uint64_t live_before_borrow = driver.live_alloc_bytes();
        {
            auto talloc = cache.make_dac_borrow_allocator();
            talloc.on_begin_fn();
            const DevicePtr p_slab = talloc.alloc_fn(static_cast<size_t>(layout.slot_bytes * 3u));
            const DevicePtr p_fb   = talloc.alloc_fn(16ULL * 1024ULL * 1024ULL); // >= 16 MiB fallback
            REQUIRE_TRUE(p_slab != 0ULL && p_fb != 0ULL);
            EXPECT_GE(driver.live_alloc_bytes(), live_before_borrow + 16ULL * 1024ULL * 1024ULL);
            // Early error return: only on_end_fn() runs without manual free_fn!
            talloc.on_end_fn();
        }
        EXPECT_EQ(driver.live_alloc_bytes(), live_before_borrow);
        EXPECT_FALSE(cache.is_borrow_active());
        EXPECT_EQ(cache.usable_slots(), cache.capacity_slots());

        // Regression: free_fn shrinking borrow range inside active scope must keep free_list_ consistent!
        {
            ExpertLruCache shrink_cache;
            REQUIRE_EQ(shrink_cache.init(driver, 1u, 16u, 8u, layout, &err), ORBIQ_OK);
            // Fill slots 0..7
            for (uint32_t e = 0u; e < 8u; ++e) {
                DeviceExpertSlot ds{};
                REQUIRE_EQ(shrink_cache.acquire_slot_for_expert(0u, e, 256u, 256u, nullptr, &ds), ORBIQ_OK);
            }
            shrink_cache.begin_layer_epoch();
            std::vector<EvictedExpert> evicted;
            auto talloc = shrink_cache.make_dac_borrow_allocator(&evicted);
            talloc.on_begin_fn();
            // Borrow last 4 slots (evicts slots 4..7)
            const DevicePtr pb = talloc.alloc_fn(static_cast<size_t>(layout.slot_bytes * 4u));
            REQUIRE_NE(pb, 0ULL);
            EXPECT_EQ(shrink_cache.usable_slots(), 4u);
            EXPECT_EQ(evicted.size(), 4u);
            for (uint32_t i = 0u; i < evicted.size(); ++i) {
                EXPECT_EQ(evicted[i].layer_idx, 0u);
                EXPECT_EQ(evicted[i].expert_idx, 4u + i);
            }
            // Release borrowed slab while still inside borrow scope -> usable_slots_ grows back to 8u!
            talloc.free_fn(pb);
            EXPECT_EQ(shrink_cache.usable_slots(), 8u);
            // Now acquire 4 NEW experts WITHOUT evicting slots 0..3 (must use free slots 4..7!)
            const uint64_t ev_before = shrink_cache.stats().evictions;
            for (uint32_t e = 8u; e < 12u; ++e) {
                DeviceExpertSlot ds{};
                REQUIRE_EQ(shrink_cache.acquire_slot_for_expert(0u, e, 256u, 256u, nullptr, &ds), ORBIQ_OK);
            }
            // If free_list_ was updated on free_fn shrink, 0 evictions occurred!
            EXPECT_EQ(shrink_cache.stats().evictions, ev_before);
            talloc.on_end_fn();
        }

        // Regression: AsyncExpertDma per-field bounds check rejects gw_bytes spilling into gs_offset
        // AND rolls back the acquired cache slot cleanly!
        {
            ExpertLruCache bcache;
            REQUIRE_EQ(bcache.init(driver, 1u, 8u, 4u, layout, &err), ORBIQ_OK);
            std::vector<uint8_t> huge_gw(kGwBytes + 4096u, 0xCCu);
            ExpertHostDesc bad{};
            bad.layer_idx = 0u; bad.expert_idx = 0u; bad.codec_id = OMOE_CODEC_RAW;
            bad.m_inter = 256u; bad.k_hidden = 256u; bad.n_active = 256u; bad.down_padded_k = 256u;
            bad.gw_ptr = huge_gw.data();
            bad.gw_bytes = huge_gw.size(); // > gs_offset - gw_offset, but < slot_bytes!
            EXPECT_EQ(dma.upload_expert_sync(bad, bcache, compute_stream.handle(), &err),
                      ORBIQ_ERR_INVALID_ARG);
            // Slot must be rolled back (not left occupied with corrupted/missing weights)
            EXPECT_FALSE(bcache.lookup_readonly(0u, 0u));
            EXPECT_EQ(bcache.stats().resident_count, 0u);
        }

        // Regression: AsyncExpertDma multi-promotion (> max_inflight) without uva_slot_host_ptr
        // must NOT overwrite stage slot 0 in-flight!
        {
            ExpertLruCache pcache;
            REQUIRE_EQ(pcache.init(driver, 1u, 16u, 8u, layout, &err), ORBIQ_OK);
            AsyncExpertDma pdma;
            // Small ring depth = 2 while promoting 8 distinct experts back-to-back on copy_stream!
            REQUIRE_EQ(pdma.init(driver, layout, 2u, false, nullptr, &err), ORBIQ_OK);
            pcache.begin_layer_epoch();
            for (uint32_t e = 0u; e < 8u; ++e) {
                bool promoted = false;
                REQUIRE_EQ(pdma.promote_expert_lfu_async(
                               *store.find(0u, e), pcache, 10u, pdma.copy_stream(), &promoted, &err),
                           ORBIQ_OK);
                EXPECT_TRUE(promoted);
            }
            REQUIRE_EQ(driver.stream_synchronize(pdma.copy_stream()), ORBIQ_OK);
            for (uint32_t e = 0u; e < 8u; ++e) {
                DeviceExpertSlot ds{};
                REQUIRE_TRUE(pcache.lookup_readonly(0u, e, &ds));
                REQUIRE_EQ(driver.memcpy_dtoh(readback_gw.data(), ds.gw, kGwBytes), ORBIQ_OK);
                REQUIRE_EQ(driver.memcpy_dtoh(readback_ds.data(), ds.ds, kDsBytes), ORBIQ_OK);
                EXPECT_EQ(std::memcmp(readback_gw.data(), store.find(0u, e)->gw_ptr, kGwBytes), 0);
                EXPECT_EQ(std::memcmp(readback_ds.data(), store.find(0u, e)->ds_ptr, kDsBytes), 0);
            }
        }
    }

    EXPECT_EQ(driver.live_alloc_bytes(), live_before);
}

ORBIQ_TEST(TierHAndGraph, KvGdnPoolSnapshotHardeningAndScheduler) {
    using namespace orbiq::cuda;
    using namespace orbiq::runtime;

    CudaDriver driver;
    std::string err;
    REQUIRE_EQ(driver.open(0, &err), ORBIQ_OK);
    const uint64_t live_before = driver.live_alloc_bytes();

    {
        CudaStream stream;
        REQUIRE_EQ(stream.create(driver), ORBIQ_OK);

        KvGdnPoolConfig pcfg{};
        pcfg.max_batch_size      = 4u;
        pcfg.max_seq_len         = 128u;
        pcfg.page_size           = 16u;
        pcfg.num_kv_layers       = 2u;
        pcfg.num_kv_heads        = 2u;
        pcfg.kv_head_dim         = 256u;
        pcfg.num_deltanet_layers = 2u;
        pcfg.deltanet_v_heads    = 4u;
        pcfg.deltanet_head_dim   = 64u;
        pcfg.deltanet_conv_dim   = 256u;

        KvGdnPool pool;
        REQUIRE_EQ(pool.init(driver, pcfg, &err), ORBIQ_OK);
        const uint32_t total_pages = pool.total_kv_pages();
        EXPECT_EQ(total_pages, 32u);

        REQUIRE_EQ(pool.ensure_slot_pages(0u, 24u, stream.handle(), &err), ORBIQ_OK);
        REQUIRE_EQ(pool.set_slot_seq_len(0u, 24u, stream.handle()), ORBIQ_OK);
        std::vector<float> conv_pat(256u * 3u);
        for (size_t i = 0u; i < conv_pat.size(); ++i) conv_pat[i] = static_cast<float>(i) * 0.25f;
        REQUIRE_EQ(driver.memcpy_htod_async(
                       pool.gdn_conv_slot(0u, 0u), conv_pat.data(),
                       conv_pat.size() * sizeof(float), stream.handle()),
                   ORBIQ_OK);

        SlotStateSnapshot snap;
        REQUIRE_EQ(pool.capture_slot_snapshot(0u, 24u, snap, stream.handle(), &err), ORBIQ_OK);
        EXPECT_EQ(snap.valid_tokens, 24u);
        EXPECT_EQ(snap.num_pages_saved, 2u);

        // Regression: mismatched snapshot dims (page_size/num_kv_heads/kv_head_dim) & oversized num_pages_saved rejected!
        {
            SlotStateSnapshot bad_ps = snap;
            bad_ps.page_size = 32u;
            EXPECT_EQ(pool.restore_slot_snapshot(1u, bad_ps, stream.handle(), &err), ORBIQ_ERR_INVALID_ARG);

            SlotStateSnapshot bad_nh = snap;
            bad_nh.num_kv_heads = 4u;
            EXPECT_EQ(pool.restore_slot_snapshot(1u, bad_nh, stream.handle(), &err), ORBIQ_ERR_INVALID_ARG);

            SlotStateSnapshot bad_hd = snap;
            bad_hd.kv_head_dim = 128u;
            EXPECT_EQ(pool.restore_slot_snapshot(1u, bad_hd, stream.handle(), &err), ORBIQ_ERR_INVALID_ARG);

            SlotStateSnapshot bad_snap = snap;
            bad_snap.num_pages_saved = 5u;
            bad_snap.kv_pages_raw.resize(static_cast<size_t>(pcfg.num_kv_layers) * 5u *
                                         2u * pcfg.num_kv_heads * pcfg.page_size * pcfg.kv_head_dim * 2u, 0u);
            EXPECT_EQ(pool.restore_slot_snapshot(1u, bad_snap, stream.handle(), &err), ORBIQ_ERR_INVALID_ARG);
        }

        // Restore into slot 1, IMMEDIATELY overwrite host snapshot buffer to verify restore synchronized!
        {
            SlotStateSnapshot tmp_snap = snap;
            REQUIRE_EQ(pool.restore_slot_snapshot(1u, tmp_snap, stream.handle(), &err), ORBIQ_OK);
            std::fill(tmp_snap.gdn_conv_raw.begin(), tmp_snap.gdn_conv_raw.end(), uint8_t{0xFFu});
            std::fill(tmp_snap.kv_pages_raw.begin(), tmp_snap.kv_pages_raw.end(), uint8_t{0xFFu});
        }
        std::vector<float> conv_got(conv_pat.size(), 0.0f);
        REQUIRE_EQ(driver.memcpy_dtoh_async(
                       conv_got.data(), pool.gdn_conv_slot(0u, 1u),
                       conv_got.size() * sizeof(float), stream.handle()),
                   ORBIQ_OK);
        REQUIRE_EQ(stream.synchronize(), ORBIQ_OK);
        EXPECT_EQ(conv_got, conv_pat);

        REQUIRE_EQ(pool.reset_slot(0u, stream.handle()), ORBIQ_OK);
        REQUIRE_EQ(pool.reset_slot(1u, stream.handle()), ORBIQ_OK);
        EXPECT_EQ(pool.free_kv_pages(), total_pages);

        // Scheduler + KV pool interleaving & cancel
        SchedulerConfig scfg{};
        scfg.max_batch_size     = 2u;
        scfg.max_seq_len        = 128u;
        scfg.prefill_chunk_size = 32u;
        ContinuousBatchScheduler sched;
        REQUIRE_EQ(sched.init(scfg, &pool, &err), ORBIQ_OK);

        uint64_t r1 = 0, r2 = 0, r3 = 0;
        REQUIRE_EQ(sched.submit_request(64u, 4u, r1, stream.handle(), &err), ORBIQ_OK);
        REQUIRE_EQ(sched.submit_request(48u, 3u, r2, stream.handle(), &err), ORBIQ_OK);
        REQUIRE_EQ(sched.submit_request(16u, 2u, r3, stream.handle(), &err), ORBIQ_OK);

        bool saw_interleaved = false, cancelled_r2 = false;
        int guard = 0;
        while (sched.has_pending_work() && guard++ < 64) {
            ScheduledStep step{};
            REQUIRE_EQ(sched.next_step(step, stream.handle(), &err), ORBIQ_OK);
            if (step.kind == ScheduledStepKind::ChunkedPrefill) {
                REQUIRE_EQ(sched.commit_step(step, {}, stream.handle(), &err), ORBIQ_OK);
            } else if (step.kind == ScheduledStepKind::BatchedDecode) {
                const auto* rq2 = sched.find_request(r2);
                if (rq2 && rq2->state == RequestState::Prefilling) saw_interleaved = true;
                REQUIRE_EQ(sched.commit_step(step, {}, stream.handle(), &err), ORBIQ_OK);
                if (!cancelled_r2 && rq2 && rq2->state != RequestState::Cancelled) {
                    REQUIRE_EQ(sched.cancel_request(r2, stream.handle()), ORBIQ_OK);
                    cancelled_r2 = true;
                }
            }
        }
        REQUIRE_EQ(stream.synchronize(), ORBIQ_OK);
        EXPECT_TRUE(saw_interleaved);
        EXPECT_TRUE(cancelled_r2);
        EXPECT_EQ(pool.free_kv_pages(), total_pages);
        EXPECT_EQ(sched.stats().total_completed, 2u);
        EXPECT_EQ(sched.stats().total_cancelled, 1u);
    }

    EXPECT_EQ(driver.live_alloc_bytes(), live_before);
}

ORBIQ_TEST(TierHAndGraph, SyntheticCompactedQ2MoETierHAndUvaParity) {
    using namespace orbiq::cuda;
    using namespace orbiq::runtime;

    // 100% synthetic `.omoe` with 16 compacted Q2_IHT_F12 experts (mixed n_active=232/dk=256 and 512/512)
    // -> runs cleanly in Tier 2 (`test-gpu`) with ZERO external 10 GB model!
    constexpr uint32_t kNumExp = 16u;
    constexpr uint32_t kTopK   = 4u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kInter  = 512u;

    orbiq::test::TempDir tmp("tierh_synth_q2");
    orbiq::test::SyntheticOmoeBuilder b;
    for (uint32_t e = 0u; e < kNumExp; ++e) {
        const bool compacted = (e % 2u == 0u);
        const uint32_t na = compacted ? 232u : kInter;
        const uint32_t dk = compacted ? 256u : kInter;
        const std::string pfx = "layers.0.mlp.experts." + std::to_string(e) + ".";
        b.add_q2_expert_proj(pfx + "gate_proj", "routed_expert_gate", na, kHidden, compacted, na, kInter, dk);
        b.add_q2_expert_proj(pfx + "up_proj",   "routed_expert_up",   na, kHidden, compacted, na, kInter, dk);
        b.add_q2_expert_proj(pfx + "down_proj", "routed_expert_down", kHidden, dk, compacted, na, kInter, dk);
        // Make each expert's payload deterministic & distinct
        for (size_t k = b.tensors.size() - 3u; k < b.tensors.size(); ++k) {
            auto& p = b.tensors[k].payload;
            for (size_t i = 0u; i < p.size(); ++i) {
                p[i] = static_cast<uint8_t>((e * 37u + k * 17u + i * 5u) & 0xFFu);
            }
        }
    }
    const std::string omoe_path = tmp.file("synth_q2_moe.omoe");
    REQUIRE_TRUE(b.write_to_file(omoe_path));

    orbiq::format::OmoeReader reader;
    std::string err;
    REQUIRE_EQ(reader.open(omoe_path, &err), ORBIQ_OK);

    CudaDriver driver;
    REQUIRE_EQ(driver.open(0, &err), ORBIQ_OK);
    const uint64_t live_before = driver.live_alloc_bytes();

    {
        PtxKernelRegistry registry;
        REQUIRE_EQ(registry.load_all(driver, true, &err), ORBIQ_OK);

        PinnedExpertStore store;
        REQUIRE_EQ(store.init_from_omoe(reader, 1u, kNumExp, &err), ORBIQ_OK);

        const CodecLutDevice lut = CodecLutDevice::for_alu_f12(1.0f, 16u, 5u);
        const ExpertSlotLayout layout = ExpertSlotLayout::compute(
            262144u, 1024u, 262144u, 1024u, 262144u, 4096u);

        CudaCodecBackend codec(driver, registry);
        REQUIRE_EQ(codec.reserve_scratch(kTopK, kHidden), ORBIQ_OK);

        CudaStream compute_stream;
        REQUIRE_EQ(compute_stream.create(driver), ORBIQ_OK);

        ExpertLruCache resident_cache;
        REQUIRE_EQ(resident_cache.init(driver, 1u, kNumExp, kNumExp, layout, &err), ORBIQ_OK);
        AsyncExpertDma res_dma;
        REQUIRE_EQ(res_dma.init(driver, layout, 4u, false, &codec, &err), ORBIQ_OK);
        for (uint32_t e = 0u; e < kNumExp; ++e) {
            REQUIRE_EQ(res_dma.upload_expert_sync(*store.find(0u, e), resident_cache, compute_stream.handle(), &err),
                       ORBIQ_OK);
        }

        ExpertLruCache tierh_cache;
        REQUIRE_EQ(tierh_cache.init(driver, 1u, kNumExp, 6u, layout, &err), ORBIQ_OK);
        AsyncExpertDma tierh_dma;
        REQUIRE_EQ(tierh_dma.init(driver, layout, 8u, false, &codec, &err), ORBIQ_OK);

        const uint64_t seed_gu = reader.find_tensor("layers.0.mlp.experts.0.gate_proj")->rht_seed;
        const uint64_t seed_dn = reader.find_tensor("layers.0.mlp.experts.0.down_proj")->rht_seed;

        DeviceBuffer d_x, d_xq, d_xsc, d_xsum, d_h, d_hq, d_hsc, d_hsum, d_y_res, d_y_th, d_ids, d_w;
        REQUIRE_EQ(d_x.allocate(driver, kHidden * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_xq.allocate(driver, kHidden), ORBIQ_OK);
        REQUIRE_EQ(d_xsc.allocate(driver, (kHidden / 256u) * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_xsum.allocate(driver, (kHidden / 256u) * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_h.allocate(driver, kTopK * kInter * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_hq.allocate(driver, kTopK * kInter), ORBIQ_OK);
        REQUIRE_EQ(d_hsc.allocate(driver, kTopK * (kInter / 256u) * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_hsum.allocate(driver, kTopK * (kInter / 256u) * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_y_res.allocate(driver, kHidden * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_y_th.allocate(driver, kHidden * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_ids.allocate(driver, kTopK * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_w.allocate(driver, kTopK * sizeof(float)), ORBIQ_OK);

        std::vector<float> h_x(kHidden);
        for (size_t i = 0u; i < kHidden; ++i) h_x[i] = 0.25f * std::sin(static_cast<float>(i) * 0.031f);
        REQUIRE_EQ(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(codec.rht256_quant_i8(
                       d_x.ptr(), d_xq.ptr(), d_xsc.ptr(), d_xsum.ptr(),
                       1u, kHidden, seed_gu, OMOE_RHT_FULL, compute_stream.handle()),
                   ORBIQ_OK);

        const float weights[kTopK] = {0.4f, 0.3f, 0.2f, 0.1f};
        REQUIRE_EQ(d_w.copy_from_host(weights, sizeof(weights)), ORBIQ_OK);

        auto run_moe = [&](DevicePtr d_table, DevicePtr y_out) {
            REQUIRE_EQ(codec.moe_gate_up_swiglu_dev(
                           OMOE_CODEC_Q2_IHT_F12, d_table, d_ids.ptr(),
                           d_xq.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_h.ptr(),
                           1u, kTopK, kInter, kHidden, lut, compute_stream.handle()),
                       ORBIQ_OK);
            REQUIRE_EQ(codec.rht_moe_down_prep_dev(
                           OMOE_CODEC_Q2_IHT_F12, d_table, d_ids.ptr(),
                           d_h.ptr(), d_hq.ptr(), d_hsc.ptr(), d_hsum.ptr(),
                           1u, kTopK, kInter, seed_dn, OMOE_RHT_FULL, compute_stream.handle()),
                       ORBIQ_OK);
            REQUIRE_EQ(codec.moe_down_reduce_dev(
                           OMOE_CODEC_Q2_IHT_F12, d_table, d_ids.ptr(), d_w.ptr(),
                           d_hq.ptr(), d_hsc.ptr(), d_hsum.ptr(), y_out,
                           1u, kTopK, kHidden, kInter, lut, compute_stream.handle()),
                       ORBIQ_OK);
        };

        float worst_abs = 0.0f;
        std::vector<float> y_res(kHidden), y_th(kHidden);
        for (uint32_t step = 0u; step < 6u; ++step) {
            uint32_t req_u[kTopK] = {
                (step * 3u + 0u) % kNumExp,
                (step * 3u + 1u) % kNumExp,
                (step * 3u + 2u) % kNumExp,
                (step * 3u + 7u) % kNumExp,
            };
            int32_t req_i[kTopK] = {
                static_cast<int32_t>(req_u[0]), static_cast<int32_t>(req_u[1]),
                static_cast<int32_t>(req_u[2]), static_cast<int32_t>(req_u[3]),
            };
            REQUIRE_EQ(d_ids.copy_from_host_async(req_i, sizeof(req_i), compute_stream.handle()), ORBIQ_OK);

            run_moe(resident_cache.device_layer_table(0u), d_y_res.ptr());

            tierh_cache.begin_layer_epoch();
            LayerMissPlan mp{};
            REQUIRE_EQ(tierh_dma.prepare_layer_misses_async(
                           0u, req_u, store, tierh_cache, compute_stream.handle(), mp, &err),
                       ORBIQ_OK);
            if (mp.dma_launched) {
                REQUIRE_EQ(tierh_dma.wait_misses_on_compute_stream(compute_stream.handle()), ORBIQ_OK);
            }
            run_moe(tierh_cache.device_layer_table(0u), d_y_th.ptr());
            REQUIRE_EQ(compute_stream.synchronize(), ORBIQ_OK);

            REQUIRE_EQ(d_y_res.copy_to_host(y_res.data(), y_res.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_y_th.copy_to_host(y_th.data(), y_th.size() * sizeof(float)), ORBIQ_OK);
            for (size_t i = 0u; i < kHidden; ++i) {
                worst_abs = std::max(worst_abs, std::abs(y_res[i] - y_th[i]));
            }
        }
        EXPECT_EQ(worst_abs, 0.0f);
        EXPECT_GT(tierh_cache.stats().evictions, 0u);

        // UVA zero-copy + pre-tiled 1-shot DMA parity
        REQUIRE_EQ(store.materialize_pinned_uva(driver, &err, &layout), ORBIQ_OK);
        EXPECT_TRUE(store.has_pinned_uva());
        EXPECT_TRUE(store.find(0u, 0u)->is_tiled);

        ExpertLruCache uva_cache, tiled_cache;
        REQUIRE_EQ(uva_cache.init(driver, 1u, kNumExp, 4u, layout, &err), ORBIQ_OK);
        REQUIRE_EQ(tiled_cache.init(driver, 1u, kNumExp, 6u, layout, &err), ORBIQ_OK);
        AsyncExpertDma uva_dma, tiled_dma;
        REQUIRE_EQ(uva_dma.init(driver, layout, 8u, true, &codec, &err), ORBIQ_OK);
        REQUIRE_EQ(tiled_dma.init(driver, layout, 8u, false, &codec, &err), ORBIQ_OK);

        float uva_worst = 0.0f, td_worst = 0.0f;
        for (uint32_t step = 0u; step < 3u; ++step) {
            uint32_t req_u[kTopK] = {
                (step * 4u + 0u) % kNumExp,
                (step * 4u + 1u) % kNumExp,
                (step * 4u + 2u) % kNumExp,
                (step * 4u + 3u) % kNumExp,
            };
            int32_t req_i[kTopK] = {
                static_cast<int32_t>(req_u[0]), static_cast<int32_t>(req_u[1]),
                static_cast<int32_t>(req_u[2]), static_cast<int32_t>(req_u[3]),
            };
            REQUIRE_EQ(d_ids.copy_from_host_async(req_i, sizeof(req_i), compute_stream.handle()), ORBIQ_OK);
            run_moe(resident_cache.device_layer_table(0u), d_y_res.ptr());

            uva_cache.begin_layer_epoch();
            LayerMissPlan mp_uva{};
            REQUIRE_EQ(uva_dma.prepare_layer_misses_async(
                           0u, req_u, store, uva_cache, compute_stream.handle(), mp_uva, &err),
                       ORBIQ_OK);
            EXPECT_TRUE(mp_uva.used_uva);
            run_moe(uva_cache.device_layer_table(0u), d_y_th.ptr());
            REQUIRE_EQ(compute_stream.synchronize(), ORBIQ_OK);
            REQUIRE_EQ(d_y_res.copy_to_host(y_res.data(), y_res.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_y_th.copy_to_host(y_th.data(), y_th.size() * sizeof(float)), ORBIQ_OK);
            for (size_t i = 0u; i < kHidden; ++i) {
                uva_worst = std::max(uva_worst, std::abs(y_res[i] - y_th[i]));
            }

            tiled_cache.begin_layer_epoch();
            LayerMissPlan mp_td{};
            REQUIRE_EQ(tiled_dma.prepare_layer_misses_async(
                           0u, req_u, store, tiled_cache, compute_stream.handle(), mp_td, &err),
                       ORBIQ_OK);
            if (mp_td.dma_launched) {
                REQUIRE_EQ(tiled_dma.wait_misses_on_compute_stream(compute_stream.handle()), ORBIQ_OK);
            }
            run_moe(tiled_cache.device_layer_table(0u), d_y_th.ptr());
            REQUIRE_EQ(compute_stream.synchronize(), ORBIQ_OK);
            REQUIRE_EQ(d_y_th.copy_to_host(y_th.data(), y_th.size() * sizeof(float)), ORBIQ_OK);
            for (size_t i = 0u; i < kHidden; ++i) {
                td_worst = std::max(td_worst, std::abs(y_res[i] - y_th[i]));
            }
        }
        EXPECT_EQ(uva_worst, 0.0f);
        EXPECT_EQ(td_worst, 0.0f);

        // Verify `release_pinned_uva()` frees pinned backing & restores valid mmap pointers!
        store.release_pinned_uva();
        EXPECT_FALSE(store.has_pinned_uva());
        REQUIRE_TRUE(store.find(0u, 0u) != nullptr);
        EXPECT_TRUE(store.find(0u, 0u)->gw_ptr != nullptr);
        EXPECT_FALSE(store.find(0u, 0u)->is_tiled);
    }

    EXPECT_EQ(driver.live_alloc_bytes(), live_before);
}

ORBIQ_TEST(TierHAndGraph, CudaGraphHardeningSingleGraphMtpAndTierSMBorrowRestore) {
    using namespace orbiq::cuda;
    using namespace orbiq::runtime;

    CudaDriver driver;
    std::string err;
    REQUIRE_EQ(driver.open(0, &err), ORBIQ_OK);
    const uint64_t live_before = driver.live_alloc_bytes();

    {
        PtxKernelRegistry registry;
        REQUIRE_EQ(registry.load_all(driver, true, &err), ORBIQ_OK);
        CudaOpsDispatcher ops;
        REQUIRE_EQ(ops.init(driver, registry, &err), ORBIQ_OK);
        CudaCodecBackend codec(driver, registry);
        REQUIRE_EQ(codec.reserve_scratch(4u, 512u), ORBIQ_OK);

        CudaStream stream;
        REQUIRE_EQ(stream.create(driver), ORBIQ_OK);

        CudaGraphCache graph_cache;
        REQUIRE_EQ(graph_cache.init(driver, &err), ORBIQ_OK);

        codec.set_scratch_realloc_callback([&]() { graph_cache.invalidate_all(); });
        ops.set_scratch_realloc_callback([&]() { graph_cache.invalidate_all(); });

        // 1. Failed capture body must NOT cache any graph or leak CUgraphExec.
        bool was_cap = true;
        EXPECT_EQ(graph_cache.capture_or_replay(
                      GraphCacheKey{1u, 99u}, stream.handle(),
                      [](StreamHandle) -> orbiq_status_t { return ORBIQ_ERR_INTERNAL; },
                      &was_cap, &err),
                  ORBIQ_ERR_INTERNAL);
        EXPECT_FALSE(was_cap);
        EXPECT_EQ(graph_cache.stats().cached_count, 0u);
        EXPECT_EQ(driver.live_graph_exec_count(), 0ULL);

        // 2. Single-graph MTP sampling across 20 distinct `(temp, top_p, top_k)` tuples:
        //    graph count MUST remain == 1 while dynamically obeying updated device params!
        constexpr uint32_t kV = 1024u;
        DeviceBuffer d_logits, d_rng, d_out;
        REQUIRE_EQ(d_logits.allocate(driver, kV * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_rng.allocate(driver, sizeof(uint64_t)), ORBIQ_OK);
        REQUIRE_EQ(d_out.allocate(driver, sizeof(int32_t)), ORBIQ_OK);

        std::vector<float> h_logits(kV, -10.0f);
        // Put argmax at 77, and 15 close runner-ups so stochastic sampling explores multiple tokens!
        h_logits[77] = 5.0f;
        for (uint32_t i = 0u; i < 15u; ++i) {
            h_logits[100u + i] = 4.9f - 0.01f * static_cast<float>(i);
        }
        REQUIRE_EQ(d_logits.copy_from_host(h_logits.data(), h_logits.size() * sizeof(float)), ORBIQ_OK);

        uint64_t seed = 0xCAFEBABE12345678ULL;
        REQUIRE_EQ(d_rng.copy_from_host(&seed, sizeof(seed)), ORBIQ_OK);

        RasSampleParams placeholder{};
        placeholder.temperature = 0.7f;
        placeholder.top_k       = 30;
        placeholder.top_p       = 0.8f;
        placeholder.eos_index   = -1;

        auto mtp_sample_body = [&](StreamHandle st) -> orbiq_status_t {
            return ops.sample_semantic_ras_gpu(
                d_logits.ptr(), 0ULL, 0ULL, 0, 0u,
                placeholder, d_rng.ptr(), d_out.ptr(), 1u, kV, st,
                graph_cache.device_sample_params());
        };

        int32_t non_argmax_stochastic = 0;
        for (int i = 0; i < 20; ++i) {
            RasSampleParams p{};
            p.eos_index = -1;
            if (i % 2 == 0) {
                // Greedy tuple (varying top_k / top_p values too)
                p.temperature = 0.0f;
                p.top_k       = 1 + (i % 5);
                p.top_p       = 0.5f + 0.02f * static_cast<float>(i);
            } else {
                // High-temp stochastic tuple across 10 distinct (temp, top_p, top_k) combos
                p.temperature = 0.8f + 0.07f * static_cast<float>(i);
                p.top_k       = 10 + i;
                p.top_p       = 0.85f + 0.005f * static_cast<float>(i);
            }
            const DeviceSampleParams dsp = DeviceSampleParams::from_ras_params(p);
            REQUIRE_EQ(graph_cache.update_sample_params_async(dsp, stream.handle()), ORBIQ_OK);

            bool cap_i = false;
            REQUIRE_EQ(graph_cache.capture_or_replay(
                           GraphCacheKey{1u, 1u}, stream.handle(), mtp_sample_body, &cap_i, &err),
                       ORBIQ_OK);
            EXPECT_EQ(cap_i, (i == 0));

            int32_t tok = -1;
            REQUIRE_EQ(driver.memcpy_dtoh_async(&tok, d_out.ptr(), sizeof(tok), stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(stream.synchronize(), ORBIQ_OK);
            if (i % 2 == 0) {
                EXPECT_EQ(tok, 77); // greedy MUST always return argmax 77!
            } else {
                EXPECT_GE(tok, 0);
                EXPECT_LT(tok, static_cast<int32_t>(kV));
                if (tok != 77) ++non_argmax_stochastic;
            }
        }
        EXPECT_GT(non_argmax_stochastic, 0);
        EXPECT_EQ(graph_cache.stats().cached_count, 1u);
        EXPECT_EQ(graph_cache.stats().captures, 1u);
        EXPECT_EQ(graph_cache.stats().replays, 20u);
        EXPECT_EQ(driver.live_graph_exec_count(), 1ULL);

        // 3. Ring wrap stress (> 64 rapid async scalar + sample-param updates fenced cleanly)
        for (uint32_t w = 0u; w < 80u; ++w) {
            GraphStepScalars sc{};
            sc.active_batch = 1u;
            sc.step_index   = w;
            sc.positions[0] = static_cast<int32_t>(w);
            REQUIRE_EQ(graph_cache.update_step_scalars_async(sc, stream.handle()), ORBIQ_OK);
            RasSampleParams rp{};
            rp.temperature = 0.0f;
            rp.top_k       = 1;
            rp.top_p       = 1.0f;
            rp.eos_index   = -1;
            REQUIRE_EQ(graph_cache.update_sample_params_async(
                           DeviceSampleParams::from_ras_params(rp), stream.handle()),
                       ORBIQ_OK);
        }
        REQUIRE_EQ(stream.synchronize(), ORBIQ_OK);

        // 4. Scratch reallocation callback must invalidate cached graphs immediately!
        REQUIRE_EQ(codec.reserve_scratch(64u, 8192u), ORBIQ_OK);
        EXPECT_EQ(graph_cache.stats().cached_count, 0u);
        EXPECT_EQ(driver.live_graph_exec_count(), 0ULL);

        // Re-capture and verify ops workspace growth also triggers invalidation!
        REQUIRE_EQ(graph_cache.capture_or_replay(
                       GraphCacheKey{1u, 1u}, stream.handle(), mtp_sample_body, nullptr, &err),
                   ORBIQ_OK);
        EXPECT_EQ(graph_cache.stats().cached_count, 1u);
        REQUIRE_EQ(ops.reserve_workspace(1024u), ORBIQ_OK);
        EXPECT_EQ(graph_cache.stats().cached_count, 0u);
        EXPECT_EQ(driver.live_graph_exec_count(), 0ULL);

        // 5. Tier S/M borrow-and-restore cycle: 100% resident table slots remain valid & byte-identical!
        constexpr uint32_t kLayers = 2u;
        constexpr uint32_t kExp    = 8u;
        constexpr size_t   kSz     = 4096u;
        const ExpertSlotLayout layout = ExpertSlotLayout::compute(kSz, 256u, kSz, 256u, kSz, 256u);

        PinnedExpertStore store;
        REQUIRE_EQ(store.init(kLayers, kExp, &err), ORBIQ_OK);
        std::vector<std::vector<uint8_t>> blobs(kLayers * kExp);
        for (uint32_t L = 0u; L < kLayers; ++L) {
            for (uint32_t E = 0u; E < kExp; ++E) {
                auto& buf = blobs[static_cast<size_t>(L) * kExp + E];
                buf.resize(kSz * 3u + 256u * 3u);
                for (size_t k = 0u; k < buf.size(); ++k) {
                    buf[k] = static_cast<uint8_t>((L * 53u + E * 19u + k * 7u) & 0xFFu);
                }
                ExpertHostDesc d{};
                d.layer_idx = L; d.expert_idx = E; d.codec_id = OMOE_CODEC_RAW;
                d.m_inter = 64u; d.k_hidden = 64u; d.n_active = 64u; d.down_padded_k = 64u;
                size_t off = 0u;
                d.gw_ptr = buf.data() + off; d.gw_bytes = kSz;  off += kSz;
                d.gs_ptr = buf.data() + off; d.gs_bytes = 256u; off += 256u;
                d.uw_ptr = buf.data() + off; d.uw_bytes = kSz;  off += kSz;
                d.us_ptr = buf.data() + off; d.us_bytes = 256u; off += 256u;
                d.dw_ptr = buf.data() + off; d.dw_bytes = kSz;  off += kSz;
                d.ds_ptr = buf.data() + off; d.ds_bytes = 256u;
                REQUIRE_EQ(store.set_expert(d), ORBIQ_OK);
            }
        }

        ExpertLruCache res_cache;
        REQUIRE_EQ(res_cache.init(driver, kLayers, kExp, kLayers * kExp, layout, &err), ORBIQ_OK);
        AsyncExpertDma dma;
        REQUIRE_EQ(dma.init(driver, layout, 4u, false, nullptr, &err), ORBIQ_OK);
        for (uint32_t L = 0u; L < kLayers; ++L) {
            for (uint32_t E = 0u; E < kExp; ++E) {
                REQUIRE_EQ(dma.upload_expert_sync(*store.find(L, E), res_cache, stream.handle(), &err), ORBIQ_OK);
            }
        }
        REQUIRE_EQ(res_cache.flush_device_table(stream.handle()), ORBIQ_OK);
        REQUIRE_EQ(stream.synchronize(), ORBIQ_OK);
        EXPECT_EQ(res_cache.stats().resident_count, kLayers * kExp);

        // Borrow 6 slots from 100%-resident Tier S/M cache, then restore every EvictedExpert!
        std::vector<EvictedExpert> evicted;
        {
            auto talloc = res_cache.make_dac_borrow_allocator(&evicted);
            talloc.on_begin_fn();
            const DevicePtr pb = talloc.alloc_fn(static_cast<size_t>(layout.slot_bytes * 6u));
            REQUIRE_NE(pb, 0ULL);
            EXPECT_EQ(evicted.size(), 6u);
            talloc.free_fn(pb);
            talloc.on_end_fn();
        }
        for (const auto& ev : evicted) {
            REQUIRE_EQ(dma.upload_expert_sync(
                           *store.find(ev.layer_idx, ev.expert_idx), res_cache, stream.handle(), &err),
                       ORBIQ_OK);
        }
        REQUIRE_EQ(res_cache.flush_device_table(stream.handle()), ORBIQ_OK);
        REQUIRE_EQ(stream.synchronize(), ORBIQ_OK);
        EXPECT_EQ(res_cache.stats().resident_count, kLayers * kExp);

        // Read back GPU device tables & verify EVERY slot is non-null AND byte-identical!
        std::vector<uint8_t> rb(kSz);
        for (uint32_t L = 0u; L < kLayers; ++L) {
            std::vector<DeviceExpertSlot> tbl(kExp);
            REQUIRE_EQ(driver.memcpy_dtoh(tbl.data(), res_cache.device_layer_table(L),
                                          kExp * sizeof(DeviceExpertSlot)),
                       ORBIQ_OK);
            for (uint32_t E = 0u; E < kExp; ++E) {
                REQUIRE_NE(tbl[E].gw, 0ULL);
                REQUIRE_EQ(tbl[E].n_active, 64u);
                REQUIRE_EQ(driver.memcpy_dtoh(rb.data(), tbl[E].gw, kSz), ORBIQ_OK);
                EXPECT_EQ(std::memcmp(rb.data(), store.find(L, E)->gw_ptr, kSz), 0);
            }
        }
    }

    EXPECT_EQ(driver.live_alloc_bytes(), live_before);
    EXPECT_EQ(driver.live_graph_exec_count(), 0ULL);
}

ORBIQ_TEST_MAIN("test_tierh_and_graph")
