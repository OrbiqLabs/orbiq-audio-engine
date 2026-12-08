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
        std::vector<uint16_t> ssm_pat(4u * 64u * 64u);
        for (size_t i = 0u; i < ssm_pat.size(); ++i) ssm_pat[i] = static_cast<uint16_t>(0x3C00u + (i & 0xFFu));
        REQUIRE_EQ(driver.memcpy_htod_async(
                       pool.gdn_ssm_slot(0u, 0u), ssm_pat.data(),
                       ssm_pat.size() * sizeof(uint16_t), stream.handle()),
                   ORBIQ_OK);

        SlotStateSnapshot snap;
        REQUIRE_EQ(pool.capture_slot_snapshot(0u, 24u, snap, stream.handle(), &err), ORBIQ_OK);
        EXPECT_EQ(snap.valid_tokens, 24u);
        EXPECT_EQ(snap.num_pages_saved, 2u);
        EXPECT_EQ(snap.gdn_ssm_raw.size(), static_cast<size_t>(pcfg.num_deltanet_layers) * ssm_pat.size() * sizeof(uint16_t));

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
            std::fill(tmp_snap.gdn_ssm_raw.begin(), tmp_snap.gdn_ssm_raw.end(), uint8_t{0xFFu});
            std::fill(tmp_snap.kv_pages_raw.begin(), tmp_snap.kv_pages_raw.end(), uint8_t{0xFFu});
        }
        std::vector<float> conv_got(conv_pat.size(), 0.0f);
        std::vector<uint16_t> ssm_got(ssm_pat.size(), 0u);
        REQUIRE_EQ(driver.memcpy_dtoh_async(
                       conv_got.data(), pool.gdn_conv_slot(0u, 1u),
                       conv_got.size() * sizeof(float), stream.handle()),
                   ORBIQ_OK);
        REQUIRE_EQ(driver.memcpy_dtoh_async(
                       ssm_got.data(), pool.gdn_ssm_slot(0u, 1u),
                       ssm_got.size() * sizeof(uint16_t), stream.handle()),
                   ORBIQ_OK);
        REQUIRE_EQ(stream.synchronize(), ORBIQ_OK);
        EXPECT_EQ(conv_got, conv_pat);
        EXPECT_EQ(ssm_got, ssm_pat);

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

ORBIQ_TEST(TierHAndGraph, MultiBucketCudaGraphRingAndSparseSampleReplay) {
    using namespace orbiq::cuda;
    using namespace orbiq::runtime;

    auto det_val = [](uint64_t seed, size_t idx, float scale) -> float {
        uint64_t x = seed * 0x9E3779B97F4A7C15ULL ^
                     static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x ^= (x >> 31);
        const float u = static_cast<float>(x & 0xFFFFFFu) / static_cast<float>(0x1000000u);
        return (u * 2.0f - 1.0f) * scale;
    };
    auto f32_to_fp16 = [](float f) -> uint16_t {
        uint32_t x = 0;
        std::memcpy(&x, &f, sizeof(float));
        const uint32_t sign = (x >> 16) & 0x8000u;
        const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = x & 0x7FFFFFu;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    };

    EXPECT_EQ(CudaGraphCache::bucket_for_batch(1), 1u);
    EXPECT_EQ(CudaGraphCache::bucket_for_batch(2), 2u);
    EXPECT_EQ(CudaGraphCache::bucket_for_batch(3), 4u);
    EXPECT_EQ(CudaGraphCache::bucket_for_batch(4), 4u);
    EXPECT_EQ(CudaGraphCache::bucket_for_batch(5), 8u);
    EXPECT_EQ(CudaGraphCache::bucket_for_batch(8), 8u);

    CudaDriver driver;
    std::string err;
    REQUIRE_EQ(driver.open(0, &err), ORBIQ_OK);
    const uint64_t live_before = driver.live_alloc_bytes();

    {
        PtxKernelRegistry registry;
        REQUIRE_EQ(registry.load_all(driver, true, &err), ORBIQ_OK);

        CudaOpsDispatcher ops;
        REQUIRE_EQ(ops.init(driver, registry, &err), ORBIQ_OK);
        REQUIRE_EQ(ops.reserve_workspace(64u, &err), ORBIQ_OK);

        CudaStream stream;
        REQUIRE_EQ(stream.create(driver), ORBIQ_OK);

        CudaGraphCache graph_cache;
        REQUIRE_EQ(graph_cache.init(driver, &err), ORBIQ_OK);

        constexpr uint32_t kSteps = 16u;
        constexpr uint32_t kMaxB = 8u;
        constexpr uint32_t kMaxSlots = 8u;

        // Attention config
        AttentionConfig acfg{};
        acfg.head_dim = 64u;
        acfg.n_q = 4u;
        acfg.n_kv = 2u;
        acfg.page_size = 16u;
        acfg.partial_rope = 1.0f;
        acfg.rope_theta = 10000.0f;
        acfg.eps = 1e-6f;
        acfg.gate_mode = AttnGateMode::InterleavedPerHead;
        acfg.rotary_interleaved = false;
        acfg.zero_centered_qknorm = true;
        acfg.qknorm_w_is_f32 = true;
        acfg.allow_splitk = true;
        constexpr uint32_t kMaxPagesPerSeq = 8u;
        const uint32_t qg_dim = acfg.n_q * acfg.head_dim * 2u;
        const uint32_t kv_dim = acfg.n_kv * acfg.head_dim;
        const uint32_t attn_out_dim = acfg.n_q * acfg.head_dim;
        const size_t kv_bytes = static_cast<size_t>(kMaxSlots) * kMaxPagesPerSeq * 2ULL *
                                acfg.n_kv * acfg.page_size * acfg.head_dim * sizeof(uint16_t);

        // DeltaNet config
        DeltaNetConfig dcfg{};
        dcfg.n_k = 2u;
        dcfg.n_v = 4u;
        dcfg.head_dim = 16u;
        dcfg.eps = 1e-6f;
        const uint32_t qkv_dim = (2u * dcfg.n_k + dcfg.n_v) * dcfg.head_dim;
        const uint32_t v_dim = dcfg.n_v * dcfg.head_dim;
        const size_t conv_bytes = static_cast<size_t>(kMaxSlots) * 3u * qkv_dim * sizeof(float);
        const size_t ssm_bytes = static_cast<size_t>(kMaxSlots) * dcfg.n_v * dcfg.head_dim * dcfg.head_dim * sizeof(uint16_t);

        // Sampler config
        constexpr uint32_t kVocab = 128u;
        constexpr uint32_t kRingCap = 64u;
        const size_t ring_bytes = static_cast<size_t>(kMaxSlots) * kRingCap * sizeof(int32_t);
        const size_t hlen_bytes = static_cast<size_t>(kMaxSlots) * sizeof(int32_t);
        const size_t rng_bytes = static_cast<size_t>(kMaxSlots) * sizeof(uint64_t);

        std::vector<uint16_t> h_kv_init(kv_bytes / sizeof(uint16_t));
        for (size_t i = 0; i < h_kv_init.size(); ++i) h_kv_init[i] = f32_to_fp16(det_val(101ULL, i, 0.25f));
        std::vector<int32_t> h_bt(static_cast<size_t>(kMaxSlots) * kMaxPagesPerSeq, 0);
        for (uint32_t s = 0; s < kMaxSlots; ++s) {
            for (uint32_t p = 0; p < kMaxPagesPerSeq; ++p) {
                h_bt[static_cast<size_t>(s) * kMaxPagesPerSeq + p] = static_cast<int32_t>(s * kMaxPagesPerSeq + p);
            }
        }
        std::vector<float> h_qnw(acfg.head_dim), h_knw(acfg.head_dim);
        for (uint32_t i = 0; i < acfg.head_dim; ++i) {
            h_qnw[i] = det_val(102ULL, i, 0.1f);
            h_knw[i] = det_val(103ULL, i, 0.1f);
        }

        std::vector<float> h_cw(static_cast<size_t>(qkv_dim) * 4u);
        std::vector<float> h_dt(dcfg.n_v), h_A(dcfg.n_v), h_nw(dcfg.head_dim);
        for (size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = det_val(104ULL, i, 0.2f);
        for (uint32_t h = 0; h < dcfg.n_v; ++h) {
            h_dt[h] = det_val(105ULL, h, 0.25f);
            h_A[h] = -0.4f + det_val(106ULL, h, 0.15f);
        }
        for (uint32_t d = 0; d < dcfg.head_dim; ++d) h_nw[d] = 0.95f + det_val(107ULL, d, 0.08f);

        std::vector<float> h_conv_init(conv_bytes / sizeof(float));
        std::vector<uint16_t> h_ssm_init(ssm_bytes / sizeof(uint16_t));
        for (size_t i = 0; i < h_conv_init.size(); ++i) h_conv_init[i] = det_val(108ULL, i, 0.2f);
        for (size_t i = 0; i < h_ssm_init.size(); ++i) h_ssm_init[i] = f32_to_fp16(det_val(109ULL, i, 0.2f));

        std::vector<int32_t> h_ring_init(kMaxSlots * kRingCap);
        for (size_t i = 0; i < h_ring_init.size(); ++i) h_ring_init[i] = static_cast<int32_t>((i * 73u + 11u) % kVocab);
        const std::vector<int32_t> h_hlen_init = {5, 7, 11, 13, 6, 9, 14, 8};
        const std::vector<uint64_t> h_rng_init = {
            0x1111222233334444ULL, 0x5555666677778888ULL,
            0x9999AAAABBBBCCCCULL, 0xDDDDEEEEFFFF0001ULL,
            0x0123456789ABCDEFULL, 0xFEDCBA9876543210ULL,
            0xA5A55A5AF00F0FF0ULL, 0x13579BDF2468ACE0ULL
        };

        std::vector<float> h_qg_all(kSteps * kMaxB * qg_dim);
        std::vector<float> h_k_all(kSteps * kMaxB * kv_dim);
        std::vector<float> h_v_all(kSteps * kMaxB * kv_dim);
        std::vector<float> h_qkv_all(kSteps * kMaxB * qkv_dim);
        std::vector<float> h_z_all(kSteps * kMaxB * v_dim);
        std::vector<float> h_a_all(kSteps * kMaxB * dcfg.n_v);
        std::vector<float> h_bin_all(kSteps * kMaxB * dcfg.n_v);
        std::vector<float> h_logits_all(kSteps * kMaxB * kVocab);
        for (size_t i = 0; i < h_qg_all.size(); ++i) h_qg_all[i] = det_val(201ULL, i, 0.35f);
        for (size_t i = 0; i < h_k_all.size(); ++i) h_k_all[i] = det_val(202ULL, i, 0.35f);
        for (size_t i = 0; i < h_v_all.size(); ++i) h_v_all[i] = det_val(203ULL, i, 0.35f);
        for (size_t i = 0; i < h_qkv_all.size(); ++i) h_qkv_all[i] = det_val(204ULL, i, 0.3f);
        for (size_t i = 0; i < h_z_all.size(); ++i) h_z_all[i] = det_val(207ULL, i, 0.3f);
        for (size_t i = 0; i < h_a_all.size(); ++i) h_a_all[i] = det_val(205ULL, i, 0.4f) - 0.5f;
        for (size_t i = 0; i < h_bin_all.size(); ++i) h_bin_all[i] = det_val(206ULL, i, 0.4f);
        for (size_t i = 0; i < h_logits_all.size(); ++i) h_logits_all[i] = det_val(208ULL, i, 2.5f);

        DeviceBuffer g_bt, g_qnw, g_knw, g_cw, g_dt, g_A, g_nw;
        DeviceBuffer g_qg_all, g_k_all, g_v_all, g_qkv_all, g_z_all, g_a_all, g_bin_all, g_log_all;
        DeviceBuffer g_step_qg, g_step_k, g_step_v, g_step_qkv, g_step_z, g_step_a, g_step_bin, g_step_log;
        DeviceBuffer g_step_attn_out, g_step_gdn_out, g_step_tok_out;
        DeviceBuffer g_kv_g, g_conv_g, g_ssm_g, g_ring_g, g_hlen_g, g_rng_g;
        DeviceBuffer g_kv_e, g_conv_e, g_ssm_e, g_ring_e, g_hlen_e, g_rng_e;
        DeviceBuffer g_attn_all_g, g_gdn_all_g, g_tok_all_g;
        DeviceBuffer g_attn_all_e, g_gdn_all_e, g_tok_all_e;
        DeviceBuffer g_eager_slots, g_eager_seqs, g_eager_params;

        REQUIRE_EQ(g_bt.allocate(driver, h_bt.size() * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(g_qnw.allocate(driver, h_qnw.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_knw.allocate(driver, h_knw.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_cw.allocate(driver, h_cw.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_dt.allocate(driver, h_dt.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_A.allocate(driver, h_A.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_nw.allocate(driver, h_nw.size() * sizeof(float)), ORBIQ_OK);

        REQUIRE_EQ(g_qg_all.allocate(driver, h_qg_all.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_k_all.allocate(driver, h_k_all.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_v_all.allocate(driver, h_v_all.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_qkv_all.allocate(driver, h_qkv_all.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_z_all.allocate(driver, h_z_all.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_a_all.allocate(driver, h_a_all.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_bin_all.allocate(driver, h_bin_all.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_log_all.allocate(driver, h_logits_all.size() * sizeof(float)), ORBIQ_OK);

        REQUIRE_EQ(g_step_qg.allocate(driver, static_cast<size_t>(kMaxB) * qg_dim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_step_k.allocate(driver, static_cast<size_t>(kMaxB) * kv_dim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_step_v.allocate(driver, static_cast<size_t>(kMaxB) * kv_dim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_step_qkv.allocate(driver, static_cast<size_t>(kMaxB) * qkv_dim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_step_z.allocate(driver, static_cast<size_t>(kMaxB) * v_dim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_step_a.allocate(driver, static_cast<size_t>(kMaxB) * dcfg.n_v * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_step_bin.allocate(driver, static_cast<size_t>(kMaxB) * dcfg.n_v * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_step_log.allocate(driver, static_cast<size_t>(kMaxB) * kVocab * sizeof(float)), ORBIQ_OK);

        REQUIRE_EQ(g_step_attn_out.allocate(driver, static_cast<size_t>(kMaxB) * attn_out_dim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_step_gdn_out.allocate(driver, static_cast<size_t>(kMaxB) * v_dim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_step_tok_out.allocate(driver, static_cast<size_t>(kMaxB) * sizeof(int32_t)), ORBIQ_OK);

        REQUIRE_EQ(g_kv_g.allocate(driver, kv_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_conv_g.allocate(driver, conv_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_ssm_g.allocate(driver, ssm_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_ring_g.allocate(driver, ring_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_hlen_g.allocate(driver, hlen_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_rng_g.allocate(driver, rng_bytes), ORBIQ_OK);

        REQUIRE_EQ(g_kv_e.allocate(driver, kv_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_conv_e.allocate(driver, conv_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_ssm_e.allocate(driver, ssm_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_ring_e.allocate(driver, ring_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_hlen_e.allocate(driver, hlen_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_rng_e.allocate(driver, rng_bytes), ORBIQ_OK);

        REQUIRE_EQ(g_attn_all_g.allocate(driver, static_cast<size_t>(kSteps) * kMaxB * attn_out_dim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_gdn_all_g.allocate(driver, static_cast<size_t>(kSteps) * kMaxB * v_dim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_tok_all_g.allocate(driver, static_cast<size_t>(kSteps) * kMaxB * sizeof(int32_t)), ORBIQ_OK);

        REQUIRE_EQ(g_attn_all_e.allocate(driver, static_cast<size_t>(kSteps) * kMaxB * attn_out_dim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_gdn_all_e.allocate(driver, static_cast<size_t>(kSteps) * kMaxB * v_dim * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(g_tok_all_e.allocate(driver, static_cast<size_t>(kSteps) * kMaxB * sizeof(int32_t)), ORBIQ_OK);

        REQUIRE_EQ(g_eager_slots.allocate(driver, 8u * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(g_eager_seqs.allocate(driver, 8u * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(g_eager_params.allocate(driver, 8u * sizeof(DeviceSampleParams)), ORBIQ_OK);

        REQUIRE_EQ(g_bt.copy_from_host(h_bt.data(), g_bt.size()), ORBIQ_OK);
        REQUIRE_EQ(g_qnw.copy_from_host(h_qnw.data(), g_qnw.size()), ORBIQ_OK);
        REQUIRE_EQ(g_knw.copy_from_host(h_knw.data(), g_knw.size()), ORBIQ_OK);
        REQUIRE_EQ(g_cw.copy_from_host(h_cw.data(), g_cw.size()), ORBIQ_OK);
        REQUIRE_EQ(g_dt.copy_from_host(h_dt.data(), g_dt.size()), ORBIQ_OK);
        REQUIRE_EQ(g_A.copy_from_host(h_A.data(), g_A.size()), ORBIQ_OK);
        REQUIRE_EQ(g_nw.copy_from_host(h_nw.data(), g_nw.size()), ORBIQ_OK);

        REQUIRE_EQ(g_qg_all.copy_from_host(h_qg_all.data(), g_qg_all.size()), ORBIQ_OK);
        REQUIRE_EQ(g_k_all.copy_from_host(h_k_all.data(), g_k_all.size()), ORBIQ_OK);
        REQUIRE_EQ(g_v_all.copy_from_host(h_v_all.data(), g_v_all.size()), ORBIQ_OK);
        REQUIRE_EQ(g_qkv_all.copy_from_host(h_qkv_all.data(), g_qkv_all.size()), ORBIQ_OK);
        REQUIRE_EQ(g_z_all.copy_from_host(h_z_all.data(), g_z_all.size()), ORBIQ_OK);
        REQUIRE_EQ(g_a_all.copy_from_host(h_a_all.data(), g_a_all.size()), ORBIQ_OK);
        REQUIRE_EQ(g_bin_all.copy_from_host(h_bin_all.data(), g_bin_all.size()), ORBIQ_OK);
        REQUIRE_EQ(g_log_all.copy_from_host(h_logits_all.data(), g_log_all.size()), ORBIQ_OK);

        REQUIRE_EQ(g_kv_g.copy_from_host(h_kv_init.data(), kv_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_conv_g.copy_from_host(h_conv_init.data(), conv_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_ssm_g.copy_from_host(h_ssm_init.data(), ssm_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_ring_g.copy_from_host(h_ring_init.data(), ring_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_hlen_g.copy_from_host(h_hlen_init.data(), hlen_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_rng_g.copy_from_host(h_rng_init.data(), rng_bytes), ORBIQ_OK);

        REQUIRE_EQ(g_kv_e.copy_from_host(h_kv_init.data(), kv_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_conv_e.copy_from_host(h_conv_init.data(), conv_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_ssm_e.copy_from_host(h_ssm_init.data(), ssm_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_ring_e.copy_from_host(h_ring_init.data(), ring_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_hlen_e.copy_from_host(h_hlen_init.data(), hlen_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_rng_e.copy_from_host(h_rng_init.data(), rng_bytes), ORBIQ_OK);

        g_attn_all_g.zero();
        g_gdn_all_g.zero();
        g_tok_all_g.zero();
        g_attn_all_e.zero();
        g_gdn_all_e.zero();
        g_tok_all_e.zero();

        struct StepSchedule {
            uint32_t bucket;
            int32_t slots[8];
        };
        const StepSchedule kPlan[kSteps] = {
            {1u, {2, -1, -1, -1, -1, -1, -1, -1}},
            {4u, {2, -1, 0, -1, -1, -1, -1, -1}},
            {8u, {2, -1, 5, 0, -1, 7, 1, -1}},
            {2u, {3, 1, -1, -1, -1, -1, -1, -1}},
            {4u, {-1, 6, -1, 4, -1, -1, -1, -1}},
            {1u, {5, -1, -1, -1, -1, -1, -1, -1}},
            {8u, {4, 6, -1, 3, 7, -1, 2, 0}},
            {2u, {0, 2, -1, -1, -1, -1, -1, -1}},
            {4u, {1, 2, 0, 3, -1, -1, -1, -1}},
            {8u, {7, 5, 6, 4, 3, 2, 1, 0}},
            {2u, {6, 4, -1, -1, -1, -1, -1, -1}},
            {1u, {7, -1, -1, -1, -1, -1, -1, -1}},
            {4u, {-1, -1, 5, 7, -1, -1, -1, -1}},
            {8u, {-1, 3, 5, -1, 1, 6, -1, 4}},
            {2u, {0, 7, -1, -1, -1, -1, -1, -1}},
            {4u, {2, -1, 0, -1, -1, -1, -1, -1}},
        };

        RasSampleParams host_ras_default{};
        host_ras_default.temperature = 0.0f;
        host_ras_default.top_k = 1;
        host_ras_default.top_p = 1.0f;
        host_ras_default.eps_cut = 0.0f;
        host_ras_default.repetition_penalty = 1.0f;
        host_ras_default.rep_window = 32u;
        host_ras_default.ras_window = 16u;
        host_ras_default.ras_max_repeats = 1u;
        host_ras_default.eos_index = 0;
        host_ras_default.update_ring = true;

        std::vector<GraphStepScalars> h_scalars(kSteps);
        std::vector<std::vector<DeviceSampleParams>> h_step_params(kSteps, std::vector<DeviceSampleParams>(8));
        int32_t cur_seq[8] = {18, 20, 24, 26, 22, 28, 30, 32};
        for (uint32_t t = 0; t < kSteps; ++t) {
            const uint32_t B = kPlan[t].bucket;
            h_scalars[t] = GraphStepScalars{};
            h_scalars[t].active_batch = B;
            h_scalars[t].step_index = t;
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < B && kPlan[t].slots[b] >= 0) {
                    const uint32_t s = static_cast<uint32_t>(kPlan[t].slots[b]);
                    cur_seq[s] += 1;
                    h_scalars[t].slot_ids[b] = static_cast<int32_t>(s);
                    h_scalars[t].seq_lens[b] = cur_seq[s];
                    h_scalars[t].positions[b] = cur_seq[s] - 1;
                } else {
                    h_scalars[t].slot_ids[b] = -1;
                    h_scalars[t].seq_lens[b] = 999; // poison dummy seq_len
                    h_scalars[t].positions[b] = 999;
                }
                RasSampleParams rp = host_ras_default;
                if (b % 2u != 0u) {
                    rp.temperature = 0.65f + 0.1f * static_cast<float>(t % 3u);
                    rp.top_p = 0.85f;
                    rp.repetition_penalty = 1.12f;
                    rp.top_k = 24;
                }
                h_step_params[t][b] = DeviceSampleParams::from_ras_params(rp);
            }
        }

        // Launch all 16 mixed-bucket CUDA Graph capture/replays back-to-back WITHOUT per-step stream.synchronize()!
        for (uint32_t t = 0; t < kSteps; ++t) {
            const uint32_t B = kPlan[t].bucket;
            REQUIRE_EQ(driver.memcpy_dtod_async(
                g_step_qg.ptr(), g_qg_all.ptr() + static_cast<size_t>(t) * kMaxB * qg_dim * sizeof(float),
                static_cast<size_t>(B) * qg_dim * sizeof(float), stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(driver.memcpy_dtod_async(
                g_step_k.ptr(), g_k_all.ptr() + static_cast<size_t>(t) * kMaxB * kv_dim * sizeof(float),
                static_cast<size_t>(B) * kv_dim * sizeof(float), stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(driver.memcpy_dtod_async(
                g_step_v.ptr(), g_v_all.ptr() + static_cast<size_t>(t) * kMaxB * kv_dim * sizeof(float),
                static_cast<size_t>(B) * kv_dim * sizeof(float), stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(driver.memcpy_dtod_async(
                g_step_qkv.ptr(), g_qkv_all.ptr() + static_cast<size_t>(t) * kMaxB * qkv_dim * sizeof(float),
                static_cast<size_t>(B) * qkv_dim * sizeof(float), stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(driver.memcpy_dtod_async(
                g_step_z.ptr(), g_z_all.ptr() + static_cast<size_t>(t) * kMaxB * v_dim * sizeof(float),
                static_cast<size_t>(B) * v_dim * sizeof(float), stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(driver.memcpy_dtod_async(
                g_step_a.ptr(), g_a_all.ptr() + static_cast<size_t>(t) * kMaxB * dcfg.n_v * sizeof(float),
                static_cast<size_t>(B) * dcfg.n_v * sizeof(float), stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(driver.memcpy_dtod_async(
                g_step_bin.ptr(), g_bin_all.ptr() + static_cast<size_t>(t) * kMaxB * dcfg.n_v * sizeof(float),
                static_cast<size_t>(B) * dcfg.n_v * sizeof(float), stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(driver.memcpy_dtod_async(
                g_step_log.ptr(), g_log_all.ptr() + static_cast<size_t>(t) * kMaxB * kVocab * sizeof(float),
                static_cast<size_t>(B) * kVocab * sizeof(float), stream.handle()), ORBIQ_OK);

            REQUIRE_EQ(graph_cache.upload_scalars_async(h_scalars[t], stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(graph_cache.update_sample_params_batch_async(
                h_step_params[t].data(), B, stream.handle()), ORBIQ_OK);

            const GraphCacheKey key{B, 1u};
            auto record_fn = [&](StreamHandle cap_stream) -> orbiq_status_t {
                const DevicePtr d_slots = graph_cache.device_slot_ids();
                const DevicePtr d_seqs = graph_cache.device_seq_lens();
                const DevicePtr d_params = graph_cache.device_sample_params();
                orbiq_status_t st = ops.deltanet_step(
                    g_step_qkv.ptr(), g_step_z.ptr(), g_step_a.ptr(), g_step_bin.ptr(),
                    g_cw.ptr(), g_conv_g.ptr(), g_A.ptr(), g_dt.ptr(), g_nw.ptr(), g_ssm_g.ptr(),
                    g_step_gdn_out.ptr(), B, cap_stream, dcfg, d_slots);
                if (st != ORBIQ_OK) return st;
                st = ops.paged_gqa_decode(
                    g_step_qg.ptr(), g_step_k.ptr(), g_step_v.ptr(),
                    g_qnw.ptr(), g_knw.ptr(), g_kv_g.ptr(), g_bt.ptr(), kMaxPagesPerSeq,
                    d_seqs, g_step_attn_out.ptr(), B, cap_stream, acfg, d_slots);
                if (st != ORBIQ_OK) return st;
                return ops.sample_semantic_ras_gpu(
                    g_step_log.ptr(), g_ring_g.ptr(), g_hlen_g.ptr(), 0, kRingCap, host_ras_default,
                    g_rng_g.ptr(), g_step_tok_out.ptr(), B, kVocab, cap_stream, d_params, true, d_slots);
            };
            bool was_captured = false;
            REQUIRE_EQ(graph_cache.capture_or_replay(key, stream.handle(), record_fn, &was_captured, &err), ORBIQ_OK);

            REQUIRE_EQ(driver.memcpy_dtod_async(
                g_attn_all_g.ptr() + static_cast<size_t>(t) * kMaxB * attn_out_dim * sizeof(float),
                g_step_attn_out.ptr(), static_cast<size_t>(B) * attn_out_dim * sizeof(float),
                stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(driver.memcpy_dtod_async(
                g_gdn_all_g.ptr() + static_cast<size_t>(t) * kMaxB * v_dim * sizeof(float),
                g_step_gdn_out.ptr(), static_cast<size_t>(B) * v_dim * sizeof(float),
                stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(driver.memcpy_dtod_async(
                g_tok_all_g.ptr() + static_cast<size_t>(t) * kMaxB * sizeof(int32_t),
                g_step_tok_out.ptr(), static_cast<size_t>(B) * sizeof(int32_t),
                stream.handle()), ORBIQ_OK);
        }
        REQUIRE_EQ(stream.synchronize(), ORBIQ_OK);
        EXPECT_EQ(graph_cache.stats().cached_count, 4u); // buckets {1, 2, 4, 8} captured once each

        // Eager ground-truth replay over the exact same 16-step sequence
        for (uint32_t t = 0; t < kSteps; ++t) {
            const uint32_t B = kPlan[t].bucket;
            REQUIRE_EQ(g_eager_slots.copy_from_host(h_scalars[t].slot_ids, 8u * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(g_eager_seqs.copy_from_host(h_scalars[t].seq_lens, 8u * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(g_eager_params.copy_from_host(h_step_params[t].data(), 8u * sizeof(DeviceSampleParams)), ORBIQ_OK);

            REQUIRE_EQ(ops.deltanet_step(
                g_qkv_all.ptr() + static_cast<size_t>(t) * kMaxB * qkv_dim * sizeof(float),
                g_z_all.ptr() + static_cast<size_t>(t) * kMaxB * v_dim * sizeof(float),
                g_a_all.ptr() + static_cast<size_t>(t) * kMaxB * dcfg.n_v * sizeof(float),
                g_bin_all.ptr() + static_cast<size_t>(t) * kMaxB * dcfg.n_v * sizeof(float),
                g_cw.ptr(), g_conv_e.ptr(), g_A.ptr(), g_dt.ptr(), g_nw.ptr(), g_ssm_e.ptr(),
                g_gdn_all_e.ptr() + static_cast<size_t>(t) * kMaxB * v_dim * sizeof(float),
                B, stream.handle(), dcfg, g_eager_slots.ptr()), ORBIQ_OK);

            REQUIRE_EQ(ops.paged_gqa_decode(
                g_qg_all.ptr() + static_cast<size_t>(t) * kMaxB * qg_dim * sizeof(float),
                g_k_all.ptr() + static_cast<size_t>(t) * kMaxB * kv_dim * sizeof(float),
                g_v_all.ptr() + static_cast<size_t>(t) * kMaxB * kv_dim * sizeof(float),
                g_qnw.ptr(), g_knw.ptr(), g_kv_e.ptr(), g_bt.ptr(), kMaxPagesPerSeq,
                g_eager_seqs.ptr(),
                g_attn_all_e.ptr() + static_cast<size_t>(t) * kMaxB * attn_out_dim * sizeof(float),
                B, stream.handle(), acfg, g_eager_slots.ptr()), ORBIQ_OK);

            REQUIRE_EQ(ops.sample_semantic_ras_gpu(
                g_log_all.ptr() + static_cast<size_t>(t) * kMaxB * kVocab * sizeof(float),
                g_ring_e.ptr(), g_hlen_e.ptr(), 0, kRingCap, host_ras_default,
                g_rng_e.ptr(),
                g_tok_all_e.ptr() + static_cast<size_t>(t) * kMaxB * sizeof(int32_t),
                B, kVocab, stream.handle(), g_eager_params.ptr(), true, g_eager_slots.ptr()), ORBIQ_OK);
            REQUIRE_EQ(stream.synchronize(), ORBIQ_OK);
        }

        std::vector<float> h_attn_g(kSteps * kMaxB * attn_out_dim), h_attn_e(kSteps * kMaxB * attn_out_dim);
        std::vector<float> h_gdn_g(kSteps * kMaxB * v_dim), h_gdn_e(kSteps * kMaxB * v_dim);
        std::vector<int32_t> h_tok_g(kSteps * kMaxB), h_tok_e(kSteps * kMaxB);
        REQUIRE_EQ(g_attn_all_g.copy_to_host(h_attn_g.data(), g_attn_all_g.size()), ORBIQ_OK);
        REQUIRE_EQ(g_attn_all_e.copy_to_host(h_attn_e.data(), g_attn_all_e.size()), ORBIQ_OK);
        REQUIRE_EQ(g_gdn_all_g.copy_to_host(h_gdn_g.data(), g_gdn_all_g.size()), ORBIQ_OK);
        REQUIRE_EQ(g_gdn_all_e.copy_to_host(h_gdn_e.data(), g_gdn_all_e.size()), ORBIQ_OK);
        REQUIRE_EQ(g_tok_all_g.copy_to_host(h_tok_g.data(), g_tok_all_g.size()), ORBIQ_OK);
        REQUIRE_EQ(g_tok_all_e.copy_to_host(h_tok_e.data(), g_tok_all_e.size()), ORBIQ_OK);

        for (uint32_t t = 0; t < kSteps; ++t) {
            const uint32_t B = kPlan[t].bucket;
            for (uint32_t b = 0; b < B; ++b) {
                EXPECT_EQ(h_tok_g[t * kMaxB + b], h_tok_e[t * kMaxB + b]);
                if (kPlan[t].slots[b] < 0) {
                    EXPECT_EQ(h_tok_g[t * kMaxB + b], 0);
                }
                for (uint32_t d = 0; d < attn_out_dim; ++d) {
                    const float diff = std::abs(
                        h_attn_g[(t * kMaxB + b) * attn_out_dim + d] -
                        h_attn_e[(t * kMaxB + b) * attn_out_dim + d]);
                    EXPECT_LE(diff, 5e-4f);
                }
                for (uint32_t d = 0; d < v_dim; ++d) {
                    const float diff = std::abs(
                        h_gdn_g[(t * kMaxB + b) * v_dim + d] -
                        h_gdn_e[(t * kMaxB + b) * v_dim + d]);
                    EXPECT_LE(diff, 1e-4f);
                }
            }
        }

        // Verify persistent GPU states match bit-for-bit between graph & eager
        std::vector<int32_t> h_ring_g(kMaxSlots * kRingCap), h_ring_e(kMaxSlots * kRingCap);
        std::vector<int32_t> h_hlen_g(kMaxSlots), h_hlen_e(kMaxSlots);
        std::vector<uint64_t> h_rng_g(kMaxSlots), h_rng_e(kMaxSlots);
        REQUIRE_EQ(g_ring_g.copy_to_host(h_ring_g.data(), ring_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_ring_e.copy_to_host(h_ring_e.data(), ring_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_hlen_g.copy_to_host(h_hlen_g.data(), hlen_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_hlen_e.copy_to_host(h_hlen_e.data(), hlen_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_rng_g.copy_to_host(h_rng_g.data(), rng_bytes), ORBIQ_OK);
        REQUIRE_EQ(g_rng_e.copy_to_host(h_rng_e.data(), rng_bytes), ORBIQ_OK);
        EXPECT_EQ(std::memcmp(h_ring_g.data(), h_ring_e.data(), ring_bytes), 0);
        EXPECT_EQ(std::memcmp(h_hlen_g.data(), h_hlen_e.data(), hlen_bytes), 0);
        EXPECT_EQ(std::memcmp(h_rng_g.data(), h_rng_e.data(), rng_bytes), 0);

        graph_cache.shutdown();
    }

    EXPECT_EQ(driver.live_alloc_bytes(), live_before);
    EXPECT_EQ(driver.live_graph_exec_count(), 0ULL);
}

ORBIQ_TEST_MAIN("test_tierh_and_graph")
