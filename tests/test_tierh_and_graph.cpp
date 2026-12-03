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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

constexpr const char* kQ2FastOmoe = "E:/orbiq-moe-builds/release_drama3_q2_fast/model.omoe";

orbiq_open_options_t make_default_opts() {
    orbiq_open_options_t o{};
    o.struct_size = static_cast<uint32_t>(sizeof(o));
    o.tier        = static_cast<uint32_t>(ORBIQ_TIER_AUTO);
    return o;
}

void test_memory_planner_profiles() {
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
        pcfg.num_kv_layers       = fp.num_kv_layers;
        pcfg.num_kv_heads        = fp.num_kv_heads;
        pcfg.kv_head_dim         = fp.kv_head_dim;
        pcfg.num_deltanet_layers = fp.num_deltanet_layers;
        pcfg.deltanet_v_heads    = fp.deltanet_v_heads;
        pcfg.deltanet_head_dim   = fp.deltanet_head_dim;
        pcfg.deltanet_conv_dim   = fp.deltanet_conv_dim;
        const uint64_t real_pool = KvGdnPool::estimate_vram_bytes(pcfg);
        CHECK(plan.kv_gdn_arena_bytes >= real_pool + 64ULL * kMiB);
    };

    // 1. 6 GB RTX 2060 Windows WDDM + q2-fast -> Tier H, <= 4,900 MiB (with >= 64 MiB safety margin)
    const TierPlan p6_q2 = MemoryPlanner::plan_from_footprint(
        q2_fp, 5600ULL * kMiB, opts, 6ULL * kGiB, true);
    CHECK(p6_q2.tier == ORBIQ_TIER_H);
    CHECK(!p6_q2.all_experts_resident);
    CHECK(!p6_q2.embed_on_gpu);
    CHECK(!p6_q2.enable_cuda_graph);
    CHECK(p6_q2.vram_budget_bytes <= 4900ULL * kMiB);
    CHECK(p6_q2.estimated_peak_vram_bytes + 64ULL * kMiB <= 4900ULL * kMiB);
    CHECK(p6_q2.lru_slot_count >= 2000u);
    check_arena_covers_pool(p6_q2, q2_fp);
    std::printf("[PLAN] 6GB q2-fast: %s\n", p6_q2.summary.c_str());

    // 2. 12 GB RTX 3060 Windows WDDM + q2-fast -> Tier M preserving full CUDA Graphs, max_batch 2..4
    const TierPlan p12_q2 = MemoryPlanner::plan_from_footprint(
        q2_fp, 11800ULL * kMiB, opts, 12ULL * kGiB, true);
    CHECK(p12_q2.tier == ORBIQ_TIER_M);
    CHECK(p12_q2.all_experts_resident);
    CHECK(p12_q2.enable_cuda_graph);
    CHECK(p12_q2.max_batch_size >= 2u && p12_q2.max_batch_size <= 4u);
    CHECK(p12_q2.estimated_peak_vram_bytes <= p12_q2.vram_budget_bytes);
    check_arena_covers_pool(p12_q2, q2_fp);
    std::printf("[PLAN] 12GB q2-fast: %s\n", p12_q2.summary.c_str());

    // 3. 16 GB GPU + q2-fast -> Tier M (or Tier S), full CUDA Graphs preserved
    const TierPlan p16_q2 = MemoryPlanner::plan_from_footprint(
        q2_fp, 15500ULL * kMiB, opts, 16ULL * kGiB, true);
    CHECK(p16_q2.all_experts_resident);
    CHECK(p16_q2.enable_cuda_graph);
    CHECK(p16_q2.max_batch_size >= 4u);
    check_arena_covers_pool(p16_q2, q2_fp);
    std::printf("[PLAN] 16GB q2-fast: %s\n", p16_q2.summary.c_str());

    // 4. 24 GB RTX 4090 + q2-fast -> Tier S, full-resident + embed on GPU + CUDA Graphs B>=4
    const TierPlan p24_q2 = MemoryPlanner::plan_from_footprint(
        q2_fp, 23200ULL * kMiB, opts, 24ULL * kGiB, true);
    CHECK(p24_q2.tier == ORBIQ_TIER_S);
    CHECK(p24_q2.all_experts_resident);
    CHECK(p24_q2.embed_on_gpu);
    CHECK(p24_q2.enable_cuda_graph);
    CHECK(p24_q2.max_batch_size >= 4u);
    check_arena_covers_pool(p24_q2, q2_fp);
    std::printf("[PLAN] 24GB q2-fast: %s\n", p24_q2.summary.c_str());

    // 5. Q4-Studio (18.7 GiB): 12 GB & 16 GB -> auto Tier H; 24 GB -> Tier S
    const TierPlan p12_q4 = MemoryPlanner::plan_from_footprint(
        q4_fp, 11800ULL * kMiB, opts, 12ULL * kGiB, true);
    CHECK(p12_q4.tier == ORBIQ_TIER_H);
    CHECK(!p12_q4.all_experts_resident);
    CHECK(p12_q4.lru_slot_count > 1000u);
    check_arena_covers_pool(p12_q4, q4_fp);

    const TierPlan p16_q4 = MemoryPlanner::plan_from_footprint(
        q4_fp, 15500ULL * kMiB, opts, 16ULL * kGiB, true);
    CHECK(p16_q4.tier == ORBIQ_TIER_H);
    CHECK(!p16_q4.all_experts_resident);
    CHECK(p16_q4.lru_slot_count > 3000u);
    check_arena_covers_pool(p16_q4, q4_fp);

    const TierPlan p24_q4 = MemoryPlanner::plan_from_footprint(
        q4_fp, 23400ULL * kMiB, opts, 24ULL * kGiB, false);
    CHECK(p24_q4.tier == ORBIQ_TIER_S);
    CHECK(p24_q4.all_experts_resident);
    CHECK(p24_q4.enable_cuda_graph);
    check_arena_covers_pool(p24_q4, q4_fp);
    std::printf("[PLAN] 24GB q4-studio: %s\n", p24_q4.summary.c_str());

    // 6. Real `q2-fast\model.omoe` footprint analysis on simulated 6 GB RTX 2060
    if (std::filesystem::exists(kQ2FastOmoe)) {
        orbiq::format::OmoeReader reader;
        std::string err;
        CHECK(reader.open(kQ2FastOmoe, &err) == ORBIQ_OK);
        const auto real_fp = ModelMemoryFootprint::analyze(reader, 480ULL * kMiB);
        const TierPlan real_p6 = MemoryPlanner::plan_from_footprint(
            real_fp, 5600ULL * kMiB, opts, 6ULL * kGiB, true);
        CHECK(real_p6.tier == ORBIQ_TIER_H);
        CHECK(real_p6.estimated_peak_vram_bytes + 64ULL * kMiB <= 4900ULL * kMiB);
        CHECK(real_p6.lru_slot_count >= 1800u);
        check_arena_covers_pool(real_p6, real_fp);
        std::printf("[PLAN] Real q2-fast on 6GB: %s\n", real_p6.summary.c_str());
    }
}

void test_gpu_cuda_graph_capture_and_replay(
    const orbiq::cuda::CudaDriver&        driver,
    const orbiq::cuda::PtxKernelRegistry& registry,
    const orbiq::cuda::CudaOpsDispatcher& ops
) {
    using namespace orbiq::cuda;
    using namespace orbiq::runtime;

    std::string err;
    CudaStream stream;
    CHECK(stream.create(driver) == ORBIQ_OK);

    CudaCodecBackend codec(driver, registry);
    CHECK(codec.reserve_scratch(4u, 512u) == ORBIQ_OK);

    CudaGraphCache graph_cache;
    CHECK(graph_cache.init(driver, &err) == ORBIQ_OK);

    // Synthetic 4-layer backbone (4 layers of RMSNorm -> RHT-Full -> Router Top-K -> Residual AXPY)
    // tested at BOTH B=1 and B=4!
    constexpr uint32_t kNumLayers = 4u;
    constexpr uint32_t kDim       = 512u;
    constexpr uint32_t kExperts   = 32u;
    constexpr uint32_t kTopK      = 8u;

    DeviceBuffer d_x_in, d_x_work, d_norm_out, d_rht_out, d_norm_w;
    DeviceBuffer d_topk_ids, d_topk_w;
    CHECK(d_x_in.allocate(driver, 4u * kDim * sizeof(float)) == ORBIQ_OK);
    CHECK(d_x_work.allocate(driver, 4u * kDim * sizeof(float)) == ORBIQ_OK);
    CHECK(d_norm_out.allocate(driver, 4u * kDim * sizeof(float)) == ORBIQ_OK);
    CHECK(d_rht_out.allocate(driver, 4u * kDim * sizeof(float)) == ORBIQ_OK);
    CHECK(d_norm_w.allocate(driver, kNumLayers * kDim * sizeof(float)) == ORBIQ_OK);
    CHECK(d_topk_ids.allocate(driver, 4u * kTopK * sizeof(int32_t)) == ORBIQ_OK);
    CHECK(d_topk_w.allocate(driver, 4u * kTopK * sizeof(float)) == ORBIQ_OK);

    std::vector<float> h_w(kNumLayers * kDim);
    for (size_t i = 0u; i < h_w.size(); ++i) {
        h_w[i] = 0.05f * std::sin(static_cast<float>(i) * 0.13f);
    }
    CHECK(d_norm_w.copy_from_host(h_w.data(), h_w.size() * sizeof(float)) == ORBIQ_OK);

    auto run_4layer_step = [&](uint32_t B, StreamHandle st) -> orbiq_status_t {
        // Copy d_x_in -> d_x_work on device (graph-safe async D2D)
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

            // Captured kernel genuinely reads device_positions() updated via pinned ring buffer!
            s = ops.partial_rope(
                d_rht_out.ptr(), graph_cache.device_positions(), 0,
                B, 8u, 64u, 32u, 10000.0f, false, st);
            if (s != ORBIQ_OK) return s;

            // Router softmax + top-k over first kExperts channels of rotated vector (no host sync!)
            s = ops.router_softmax_topk(
                d_rht_out.ptr(), d_topk_ids.ptr(), d_topk_w.ptr(),
                B, kExperts, kTopK, true, st);
            if (s != ORBIQ_OK) return s;

            // Residual update
            s = ops.axpy(d_x_work.ptr(), d_rht_out.ptr(), 0.25f, B * kDim, st);
            if (s != ORBIQ_OK) return s;
        }
        return ORBIQ_OK;
    };

    DeviceBuffer d_replay_outs[3];
    for (int r = 0; r < 3; ++r) {
        CHECK(d_replay_outs[r].allocate(driver, 4u * kDim * sizeof(float)) == ORBIQ_OK);
    }

    for (uint32_t B : {1u, 4u}) {
        std::vector<float> h_in(static_cast<size_t>(B) * kDim);
        for (size_t i = 0u; i < h_in.size(); ++i) {
            h_in[i] = std::cos(static_cast<float>(i) * 0.07f + static_cast<float>(B));
        }
        CHECK(d_x_in.copy_from_host(h_in.data(), h_in.size() * sizeof(float)) == ORBIQ_OK);

        // Compute eager references at 3 DISTINCT position vectors (proving zero scalar ring race!)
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
            CHECK(graph_cache.update_step_scalars_async(sc, stream.handle()) == ORBIQ_OK);
            CHECK(run_4layer_step(B, stream.handle()) == ORBIQ_OK);
            CHECK(stream.synchronize() == ORBIQ_OK);
            CHECK(d_x_work.copy_to_host(eager_outs[rep].data(), h_in.size() * sizeof(float)) == ORBIQ_OK);
        }

        // Capture once at pos=0
        GraphStepScalars sc_init{};
        sc_init.active_batch = B;
        CHECK(graph_cache.update_step_scalars_async(sc_init, stream.handle()) == ORBIQ_OK);
        bool was_captured = false;
        const GraphCacheKey key{CudaGraphCache::bucket_for_batch(B), 0u};
        CHECK(graph_cache.capture_or_replay(
                  key, stream.handle(),
                  [&](StreamHandle st) { return run_4layer_step(B, st); },
                  &was_captured, &err) == ORBIQ_OK);
        CHECK(was_captured == true);

        // Queue 3 back-to-back zero-sync scalar updates + graph replays at distinct positions!
        for (int rep = 0; rep < 3; ++rep) {
            GraphStepScalars sc{};
            sc.active_batch = B;
            sc.step_index   = static_cast<uint32_t>(rep + 1);
            for (uint32_t b = 0u; b < B; ++b) {
                sc.slot_ids[b]  = static_cast<int32_t>(b);
                sc.positions[b] = step_pos_base[rep] + static_cast<int32_t>(b * 7u);
                sc.seq_lens[b]  = sc.positions[b] + 1;
            }
            CHECK(graph_cache.update_step_scalars_async(sc, stream.handle()) == ORBIQ_OK);
            bool cap2 = true;
            CHECK(graph_cache.capture_or_replay(
                      key, stream.handle(),
                      [&](StreamHandle st) { return run_4layer_step(B, st); },
                      &cap2, &err) == ORBIQ_OK);
            CHECK(cap2 == false);
            CHECK(driver.memcpy_dtod_async(
                      d_replay_outs[rep].ptr(), d_x_work.ptr(),
                      h_in.size() * sizeof(float), stream.handle()) == ORBIQ_OK);
        }
        // Single sync AFTER all 3 queued steps!
        CHECK(stream.synchronize() == ORBIQ_OK);

        float worst_abs = 0.0f;
        std::vector<std::vector<float>> graph_outs(3, std::vector<float>(h_in.size()));
        for (int rep = 0; rep < 3; ++rep) {
            CHECK(d_replay_outs[rep].copy_to_host(
                      graph_outs[rep].data(), h_in.size() * sizeof(float)) == ORBIQ_OK);
            for (size_t i = 0u; i < h_in.size(); ++i) {
                worst_abs = std::max(worst_abs, std::abs(eager_outs[rep][i] - graph_outs[rep][i]));
            }
        }
        CHECK(worst_abs <= 1e-5f);
        // Confirm distinct step positions genuinely produced distinct outputs (proving RoPE read d_positions)
        float diff_01 = 0.0f, diff_12 = 0.0f;
        for (size_t i = 0u; i < h_in.size(); ++i) {
            diff_01 = std::max(diff_01, std::abs(graph_outs[0][i] - graph_outs[1][i]));
            diff_12 = std::max(diff_12, std::abs(graph_outs[1][i] - graph_outs[2][i]));
        }
        CHECK(diff_01 > 1e-2f && diff_12 > 1e-2f);
        std::printf("[GRAPH] B=%u 4-layer + RoPE(d_positions) 3-step zero-sync replay max_abs=%.3e (diff01=%.3f diff12=%.3f)\n",
                    B, static_cast<double>(worst_abs),
                    static_cast<double>(diff_01), static_cast<double>(diff_12));
    }

    const GraphCacheStats gs = graph_cache.stats();
    CHECK(gs.captures == 2u);
    CHECK(gs.replays == 8u); // 2 initial launches + 6 replays
    CHECK(gs.cached_count == 2u);
}

void test_gpu_tierh_lru_async_dma_uva_and_dac_borrow(const orbiq::cuda::CudaDriver& driver) {
    using namespace orbiq::cuda;
    using namespace orbiq::runtime;

    std::string err;
    CudaStream compute_stream;
    CHECK(compute_stream.create(driver) == ORBIQ_OK);

    // 4 layers x 16 experts = 64 experts, but LRU cache holds ONLY 16 slots -> forces heavy evictions!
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
    CHECK(layout.slot_bytes >= kGwBytes + kGsBytes + kUwBytes + kUsBytes + kDwBytes + kDsBytes);

    // Build deterministic unique byte pattern for each of the 64 experts.
    std::vector<std::vector<uint8_t>> host_blobs(kLayers * kExpPerLayer);
    PinnedExpertStore store;
    CHECK(store.init(kLayers, kExpPerLayer, &err) == ORBIQ_OK);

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
            CHECK(store.set_expert(desc) == ORBIQ_OK);
        }
    }

    ExpertLruCache cache;
    CHECK(cache.init(driver, kLayers, kExpPerLayer, kCacheSlots, layout, &err) == ORBIQ_OK);

    AsyncExpertDma dma;
    CHECK(dma.init(driver, layout, 8u, false, nullptr, &err) == ORBIQ_OK);

    std::vector<uint8_t> readback_gw(kGwBytes);
    std::vector<uint8_t> readback_ds(kDsBytes);

    // Run 8 steps across all 4 layers requesting 4 experts/layer (128 lookups across 64 experts -> heavy churn!)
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
            CHECK(dma.prepare_layer_misses_async(
                      L, req, store, cache, compute_stream.handle(), plan, &err) == ORBIQ_OK);
            if (plan.dma_launched) {
                CHECK(dma.wait_misses_on_compute_stream(compute_stream.handle()) == ORBIQ_OK);
            }
            // Read back device expert table for layer L and verify EVERY requested expert payload bit-exact!
            std::vector<DeviceExpertSlot> dev_tbl(kExpPerLayer);
            CHECK(driver.memcpy_dtoh_async(
                      dev_tbl.data(), cache.device_layer_table(L),
                      kExpPerLayer * sizeof(DeviceExpertSlot), compute_stream.handle()) == ORBIQ_OK);
            CHECK(compute_stream.synchronize() == ORBIQ_OK);

            for (uint32_t e : req) {
                const auto& slot = dev_tbl[e];
                CHECK(slot.gw != 0ULL && slot.ds != 0ULL && slot.n_active == 256u);
                const ExpertHostDesc* ref = store.find(L, e);
                CHECK(ref != nullptr);
                CHECK(driver.memcpy_dtoh(readback_gw.data(), slot.gw, kGwBytes) == ORBIQ_OK);
                CHECK(driver.memcpy_dtoh(readback_ds.data(), slot.ds, kDsBytes) == ORBIQ_OK);
                CHECK(std::memcmp(readback_gw.data(), ref->gw_ptr, kGwBytes) == 0);
                CHECK(std::memcmp(readback_ds.data(), ref->ds_ptr, kDsBytes) == 0);
            }
        }
    }

    const ExpertCacheStats st = cache.stats();
    CHECK(st.hits > 0ULL && st.misses > 0ULL && st.evictions > 0ULL);
    CHECK(dma.total_dma_experts() == st.misses);
    std::printf("[TIERH-LRU] hits=%llu misses=%llu evictions=%llu dma_bytes=%llu (100%% bit-exact)\n",
                static_cast<unsigned long long>(st.hits),
                static_cast<unsigned long long>(st.misses),
                static_cast<unsigned long long>(st.evictions),
                static_cast<unsigned long long>(dma.total_dma_bytes()));

    // Review Focus #3: `make_dac_borrow_allocator()` borrow/return cycle + error path + 0 VRAM leak!
    uint64_t vram_free_before = 0ULL, vram_total = 0ULL;
    CHECK(driver.mem_get_info(&vram_free_before, &vram_total) == ORBIQ_OK);

    auto talloc = cache.make_dac_borrow_allocator();
    {
        talloc.on_begin_fn();
        CHECK(cache.is_borrow_active());

        // Borrow ~4 slots from tail of LRU slab + 1 oversized fallback allocation
        const size_t borrow1_bytes = static_cast<size_t>(layout.slot_bytes * 2u);
        const size_t borrow2_bytes = static_cast<size_t>(layout.slot_bytes * 2u);
        const size_t fallback_bytes = static_cast<size_t>(layout.slot_bytes * (kCacheSlots + 2u));

        const DevicePtr p1 = talloc.alloc_fn(borrow1_bytes);
        const DevicePtr p2 = talloc.alloc_fn(borrow2_bytes);
        const DevicePtr p3 = talloc.alloc_fn(fallback_bytes);
        CHECK(p1 != 0ULL && p2 != 0ULL && p3 != 0ULL);
        CHECK(cache.usable_slots() < cache.capacity_slots());

        // Write into borrowed GPU memory to verify valid writable GPU addresses
        CHECK(driver.memset_d8(p1, 0x5Au, borrow1_bytes) == ORBIQ_OK);
        CHECK(driver.memset_d8(p2, 0xA5u, borrow2_bytes) == ORBIQ_OK);
        CHECK(driver.memset_d8(p3, 0x3Cu, 4096u) == ORBIQ_OK);

        talloc.free_fn(p3);
        talloc.free_fn(p2);
        talloc.free_fn(p1);
        // Repeated alloc/free inside ONE borrow scope must reclaim slab tail without draining!
        const DevicePtr slab_first_ptr = talloc.alloc_fn(borrow1_bytes);
        CHECK(slab_first_ptr != 0ULL);
        talloc.free_fn(slab_first_ptr);
        for (int iter = 0; iter < 10; ++iter) {
            const DevicePtr rp = talloc.alloc_fn(borrow1_bytes);
            CHECK(rp == slab_first_ptr);
            talloc.free_fn(rp);
        }
        CHECK(cache.usable_slots() == cache.capacity_slots());
        talloc.on_end_fn();
    }
    CHECK(!cache.is_borrow_active());
    CHECK(cache.usable_slots() == cache.capacity_slots());

    // Epoch-protection test: refuse to evict slots belonging to the current active layer epoch!
    {
        ExpertLruCache tiny_cache;
        CHECK(tiny_cache.init(driver, 1u, 8u, 4u, layout, &err) == ORBIQ_OK);
        tiny_cache.begin_layer_epoch();
        DeviceExpertSlot ds{};
        for (uint32_t e = 0u; e < 4u; ++e) {
            CHECK(tiny_cache.acquire_slot_for_expert(0u, e, 256u, 256u, nullptr, &ds) == ORBIQ_OK);
        }
        // 5th expert in the SAME epoch must fail with ORBIQ_ERR_OOM rather than corrupting slot 0..3!
        CHECK(tiny_cache.acquire_slot_for_expert(0u, 4u, 256u, 256u, nullptr, &ds) == ORBIQ_ERR_OOM);
        for (uint32_t e = 0u; e < 4u; ++e) {
            CHECK(tiny_cache.lookup_readonly(0u, e));
        }
        // Once epoch advances, eviction succeeds cleanly!
        tiny_cache.begin_layer_epoch();
        CHECK(tiny_cache.acquire_slot_for_expert(0u, 4u, 256u, 256u, nullptr, &ds) == ORBIQ_OK);
    }

    // Error-path simulation: allocate inside borrow scope and call on_end_fn() without manual free ->
    // verify RAII/end-hook cleans up every remaining allocation with 0 VRAM leak!
    {
        talloc.on_begin_fn();
        const DevicePtr leak_test_slab = talloc.alloc_fn(static_cast<size_t>(layout.slot_bytes * 3u));
        const DevicePtr leak_test_fb   = talloc.alloc_fn(static_cast<size_t>(layout.slot_bytes * (kCacheSlots + 1u)));
        CHECK(leak_test_slab != 0ULL && leak_test_fb != 0ULL);
        // Simulate early error return that invokes only on_end_fn()
        talloc.on_end_fn();
    }
    CHECK(!cache.is_borrow_active());
    CHECK(cache.usable_slots() == cache.capacity_slots());

    uint64_t vram_free_after = 0ULL;
    CHECK(driver.mem_get_info(&vram_free_after, &vram_total) == ORBIQ_OK);
    // WDDM free VRAM can fluctuate slightly (~2 MiB) from OS compositor, never by fallback size.
    const uint64_t vram_delta = (vram_free_before > vram_free_after)
        ? (vram_free_before - vram_free_after) : 0ULL;
    CHECK(vram_delta < 4ULL * 1024ULL * 1024ULL);

    // Post-borrow cache lookup & DMA must continue working bit-exactly!
    cache.begin_layer_epoch();
    uint32_t post_req[2] = {0u, 15u};
    LayerMissPlan post_plan{};
    CHECK(dma.prepare_layer_misses_async(
              0u, post_req, store, cache, compute_stream.handle(), post_plan, &err) == ORBIQ_OK);
    if (post_plan.dma_launched) {
        CHECK(dma.wait_misses_on_compute_stream(compute_stream.handle()) == ORBIQ_OK);
    }
    CHECK(compute_stream.synchronize() == ORBIQ_OK);

    // Optional UVA zero-copy path test
    CHECK(store.materialize_pinned_uva(driver, &err) == ORBIQ_OK);
    CHECK(store.has_pinned_uva());
    AsyncExpertDma uva_dma;
    CHECK(uva_dma.init(driver, layout, 8u, true, nullptr, &err) == ORBIQ_OK);
    ExpertLruCache uva_cache;
    CHECK(uva_cache.init(driver, kLayers, kExpPerLayer, 4u, layout, &err) == ORBIQ_OK);
    uva_cache.begin_layer_epoch();
    uint32_t uva_req[2] = {2u, 9u};
    LayerMissPlan uva_plan{};
    CHECK(uva_dma.prepare_layer_misses_async(
              1u, uva_req, store, uva_cache, compute_stream.handle(), uva_plan, &err) == ORBIQ_OK);
    CHECK(uva_plan.used_uva);
    CHECK(uva_dma.total_uva_misses() == 2u);
    CHECK(compute_stream.synchronize() == ORBIQ_OK);
    DeviceExpertSlot uva_dev_slot{};
    CHECK(driver.memcpy_dtoh(
              &uva_dev_slot,
              uva_cache.device_layer_table(1u) + 2u * sizeof(DeviceExpertSlot),
              sizeof(DeviceExpertSlot)) == ORBIQ_OK);
    CHECK(uva_dev_slot.gw != 0ULL);
    CHECK(driver.memcpy_dtoh(readback_gw.data(), uva_dev_slot.gw, kGwBytes) == ORBIQ_OK);
    CHECK(std::memcmp(readback_gw.data(), store.find(1u, 2u)->gw_ptr, kGwBytes) == 0);
    std::printf("[TIERH-UVA] UVA zero-copy miss readback PASS (bit-exact)\n");
}

void test_kv_gdn_pool_and_continuous_scheduler(const orbiq::cuda::CudaDriver& driver) {
    using namespace orbiq::cuda;
    using namespace orbiq::runtime;

    std::string err;
    CudaStream stream;
    CHECK(stream.create(driver) == ORBIQ_OK);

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
    CHECK(pool.init(driver, pcfg, &err) == ORBIQ_OK);
    const uint32_t total_pages = pool.total_kv_pages();
    CHECK(total_pages == 4u * 8u);
    CHECK(pool.free_kv_pages() == total_pages);

    // Snapshot capture & restore parity test on live GPU
    CHECK(pool.ensure_slot_pages(0u, 24u, stream.handle(), &err) == ORBIQ_OK);
    CHECK(pool.slot_allocated_pages(0u) == 2u);
    CHECK(pool.set_slot_seq_len(0u, 24u, stream.handle()) == ORBIQ_OK);
    // Write a pattern into slot 0's DeltaNet conv_state layer 0
    std::vector<float> conv_pat(256u * 3u);
    for (size_t i = 0u; i < conv_pat.size(); ++i) conv_pat[i] = static_cast<float>(i) * 0.25f;
    CHECK(driver.memcpy_htod_async(
              pool.gdn_conv_slot(0u, 0u), conv_pat.data(),
              conv_pat.size() * sizeof(float), stream.handle()) == ORBIQ_OK);

    SlotStateSnapshot snap;
    CHECK(pool.capture_slot_snapshot(0u, 24u, snap, stream.handle(), &err) == ORBIQ_OK);
    CHECK(snap.valid_tokens == 24u && snap.num_pages_saved == 2u);

    // Restore into slot 1 and verify bit-exact match
    CHECK(pool.restore_slot_snapshot(1u, snap, stream.handle(), &err) == ORBIQ_OK);
    CHECK(pool.slot_allocated_pages(1u) == 2u);
    std::vector<float> conv_got(conv_pat.size(), 0.0f);
    CHECK(driver.memcpy_dtoh_async(
              conv_got.data(), pool.gdn_conv_slot(0u, 1u),
              conv_got.size() * sizeof(float), stream.handle()) == ORBIQ_OK);
    CHECK(stream.synchronize() == ORBIQ_OK);
    CHECK(conv_got == conv_pat);

    CHECK(pool.reset_slot(0u, stream.handle()) == ORBIQ_OK);
    CHECK(pool.reset_slot(1u, stream.handle()) == ORBIQ_OK);
    CHECK(pool.free_kv_pages() == total_pages);

    // ContinuousBatchScheduler: alternating chunked prefill (chunk=32) & batched decode + cancel!
    SchedulerConfig scfg{};
    scfg.max_batch_size     = 2u;
    scfg.max_seq_len        = 128u;
    scfg.prefill_chunk_size = 32u;

    ContinuousBatchScheduler sched;
    CHECK(sched.init(scfg, &pool, &err) == ORBIQ_OK);

    uint64_t r1 = 0, r2 = 0, r3 = 0;
    CHECK(sched.submit_request(64u, 4u, r1, stream.handle(), &err) == ORBIQ_OK);
    CHECK(sched.submit_request(48u, 3u, r2, stream.handle(), &err) == ORBIQ_OK);
    CHECK(sched.submit_request(16u, 2u, r3, stream.handle(), &err) == ORBIQ_OK); // queued (max_batch=2)
    CHECK(sched.stats().active_slots == 2u && sched.stats().queued_count == 1u);

    bool saw_interleaved_decode_during_prefill = false;
    bool cancelled_r2 = false;
    int guard = 0;
    while (sched.has_pending_work() && guard++ < 64) {
        ScheduledStep step{};
        CHECK(sched.next_step(step, stream.handle(), &err) == ORBIQ_OK);
        if (step.kind == ScheduledStepKind::ChunkedPrefill) {
            CHECK(step.prefill_len <= 32u);
            CHECK(sched.commit_step(step, {}, stream.handle(), &err) == ORBIQ_OK);
        } else if (step.kind == ScheduledStepKind::BatchedDecode) {
            // Check if another request is still prefilling while decode runs -> true interleaving!
            const auto* rq2 = sched.find_request(r2);
            if (rq2 && rq2->state == RequestState::Prefilling) {
                saw_interleaved_decode_during_prefill = true;
            }
            CHECK(sched.commit_step(step, {}, stream.handle(), &err) == ORBIQ_OK);
            // Cancel r2 mid-flight once r1 has decoded at least 1 token!
            if (!cancelled_r2 && rq2 && rq2->state != RequestState::Cancelled) {
                CHECK(sched.cancel_request(r2, stream.handle()) == ORBIQ_OK);
                cancelled_r2 = true;
            }
        }
    }
    CHECK(stream.synchronize() == ORBIQ_OK);
    CHECK(saw_interleaved_decode_during_prefill);
    CHECK(cancelled_r2);
    CHECK(!sched.has_pending_work());
    CHECK(pool.free_kv_pages() == total_pages); // 0 leaked KV pages across completion + cancellation!
    const SchedulerStats ss = sched.stats();
    CHECK(ss.total_completed == 2u && ss.total_cancelled == 1u && ss.active_slots == 0u);
    std::printf("[SCHED] prefill_steps=%llu decode_steps=%llu completed=%llu cancelled=%llu free_pages=%u/%u PASS\n",
                static_cast<unsigned long long>(ss.prefill_steps),
                static_cast<unsigned long long>(ss.decode_steps),
                static_cast<unsigned long long>(ss.total_completed),
                static_cast<unsigned long long>(ss.total_cancelled),
                pool.free_kv_pages(), total_pages);
}

void test_gpu_tierh_real_q2fast_codec_parity(
    const orbiq::cuda::CudaDriver&        driver,
    const orbiq::cuda::PtxKernelRegistry& registry
) {
    using namespace orbiq::cuda;
    using namespace orbiq::runtime;
    if (!std::filesystem::exists(kQ2FastOmoe)) return;

    orbiq::format::OmoeReader reader;
    std::string err;
    CHECK(reader.open(kQ2FastOmoe, &err) == ORBIQ_OK);
    if (!reader.is_open()) return;

    // Load Layer 0 experts 0..15 (real compacted Q2_KWT_V4_W3 S1024 experts with mixed n_active & down_padded_k!)
    constexpr uint32_t kNumExp = 16u;
    constexpr uint32_t kTopK   = 4u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kInter  = 512u;

    PinnedExpertStore store;
    CHECK(store.init_from_omoe(reader, 1u, kNumExp, &err) == ORBIQ_OK);

    const auto* lut_tbl = reader.codec_table(OMOE_CODEC_Q2_KWT_V4_W3, "S1024");
    CHECK(lut_tbl != nullptr && lut_tbl->data.size == 4096u);
    DeviceBuffer d_lut;
    CHECK(d_lut.allocate(driver, lut_tbl->data.size) == ORBIQ_OK);
    CHECK(d_lut.copy_from_host(lut_tbl->data.data, lut_tbl->data.size) == ORBIQ_OK);
    const CodecLutDevice lut = CodecLutDevice::for_v4_w3(
        d_lut.ptr(), static_cast<uint32_t>(lut_tbl->data.size),
        1024u, 32767u, 5u, static_cast<float>(lut_tbl->gamma));

    // Max GPU warp-tiled slot layout for [512, 2048] Q2 expert:
    // gate/up: 512 * (2048/16) * 4 = 262,144 B payload, 512 * 2 = 1,024 B scales
    // down:    2048 * (512/16) * 4 = 262,144 B payload, 2048 * 2 = 4,096 B scales
    const ExpertSlotLayout layout = ExpertSlotLayout::compute(
        262144u, 1024u, 262144u, 1024u, 262144u, 4096u);

    CudaCodecBackend codec(driver, registry);
    CHECK(codec.reserve_scratch(kTopK, kHidden) == ORBIQ_OK);

    CudaStream compute_stream;
    CHECK(compute_stream.create(driver) == ORBIQ_OK);

    // 1. Full-resident baseline (16 slots holding all 16 Layer-0 experts)
    ExpertLruCache resident_cache;
    CHECK(resident_cache.init(driver, 1u, kNumExp, kNumExp, layout, &err) == ORBIQ_OK);
    AsyncExpertDma res_dma;
    CHECK(res_dma.init(driver, layout, 4u, false, &codec, &err) == ORBIQ_OK);
    for (uint32_t e = 0u; e < kNumExp; ++e) {
        CHECK(res_dma.upload_expert_sync(*store.find(0u, e), resident_cache, compute_stream.handle(), &err) == ORBIQ_OK);
    }

    // 2. Small Tier H LRU cache (6 slots for 16 experts -> forces evictions + live GPU repack!)
    ExpertLruCache tierh_cache;
    CHECK(tierh_cache.init(driver, 1u, kNumExp, 6u, layout, &err) == ORBIQ_OK);
    AsyncExpertDma tierh_dma;
    CHECK(tierh_dma.init(driver, layout, 8u, false, &codec, &err) == ORBIQ_OK);

    // Prepare activations + intermediate buffers
    const uint64_t seed_gu = reader.find_tensor("layers.0.mlp.experts.0.gate_proj")->rht_seed;
    const uint64_t seed_dn = reader.find_tensor("layers.0.mlp.experts.0.down_proj")->rht_seed;

    DeviceBuffer d_x, d_xq, d_xsc, d_xsum, d_h, d_hq, d_hsc, d_hsum, d_y_res, d_y_th;
    DeviceBuffer d_ids, d_w;
    CHECK(d_x.allocate(driver, kHidden * sizeof(float)) == ORBIQ_OK);
    CHECK(d_xq.allocate(driver, kHidden) == ORBIQ_OK);
    CHECK(d_xsc.allocate(driver, (kHidden / 256u) * sizeof(float)) == ORBIQ_OK);
    CHECK(d_xsum.allocate(driver, (kHidden / 256u) * sizeof(int32_t)) == ORBIQ_OK);
    CHECK(d_h.allocate(driver, kTopK * kInter * sizeof(float)) == ORBIQ_OK);
    CHECK(d_hq.allocate(driver, kTopK * kInter) == ORBIQ_OK);
    CHECK(d_hsc.allocate(driver, kTopK * (kInter / 256u) * sizeof(float)) == ORBIQ_OK);
    CHECK(d_hsum.allocate(driver, kTopK * (kInter / 256u) * sizeof(int32_t)) == ORBIQ_OK);
    CHECK(d_y_res.allocate(driver, kHidden * sizeof(float)) == ORBIQ_OK);
    CHECK(d_y_th.allocate(driver, kHidden * sizeof(float)) == ORBIQ_OK);
    CHECK(d_ids.allocate(driver, kTopK * sizeof(int32_t)) == ORBIQ_OK);
    CHECK(d_w.allocate(driver, kTopK * sizeof(float)) == ORBIQ_OK);

    std::vector<float> h_x(kHidden);
    for (size_t i = 0u; i < kHidden; ++i) h_x[i] = 0.25f * std::sin(static_cast<float>(i) * 0.031f);
    CHECK(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)) == ORBIQ_OK);
    CHECK(codec.rht256_quant_i8(
              d_x.ptr(), d_xq.ptr(), d_xsc.ptr(), d_xsum.ptr(),
              1u, kHidden, seed_gu, OMOE_RHT_FULL, compute_stream.handle()) == ORBIQ_OK);

    const float weights[kTopK] = {0.4f, 0.3f, 0.2f, 0.1f};
    CHECK(d_w.copy_from_host(weights, sizeof(weights)) == ORBIQ_OK);

    auto run_moe = [&](DevicePtr d_table, DevicePtr y_out) {
        CHECK(codec.moe_gate_up_swiglu_dev(
                  OMOE_CODEC_Q2_KWT_V4_W3, d_table, d_ids.ptr(),
                  d_xq.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_h.ptr(),
                  1u, kTopK, kInter, kHidden, lut, compute_stream.handle()) == ORBIQ_OK);
        CHECK(codec.rht_moe_down_prep_dev(
                  OMOE_CODEC_Q2_KWT_V4_W3, d_table, d_ids.ptr(),
                  d_h.ptr(), d_hq.ptr(), d_hsc.ptr(), d_hsum.ptr(),
                  1u, kTopK, kInter, seed_dn, OMOE_RHT_FULL, compute_stream.handle()) == ORBIQ_OK);
        CHECK(codec.moe_down_reduce_dev(
                  OMOE_CODEC_Q2_KWT_V4_W3, d_table, d_ids.ptr(), d_w.ptr(),
                  d_hq.ptr(), d_hsc.ptr(), d_hsum.ptr(), y_out,
                  1u, kTopK, kHidden, kInter, lut, compute_stream.handle()) == ORBIQ_OK);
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
        CHECK(d_ids.copy_from_host_async(req_i, sizeof(req_i), compute_stream.handle()) == ORBIQ_OK);

        // Resident reference
        run_moe(resident_cache.device_layer_table(0u), d_y_res.ptr());

        // Tier H LRU + AsyncExpertDma + live GPU warp-tile repack
        tierh_cache.begin_layer_epoch();
        LayerMissPlan mp{};
        CHECK(tierh_dma.prepare_layer_misses_async(
                  0u, req_u, store, tierh_cache, compute_stream.handle(), mp, &err) == ORBIQ_OK);
        if (mp.dma_launched) {
            CHECK(tierh_dma.wait_misses_on_compute_stream(compute_stream.handle()) == ORBIQ_OK);
        }
        run_moe(tierh_cache.device_layer_table(0u), d_y_th.ptr());
        CHECK(compute_stream.synchronize() == ORBIQ_OK);

        CHECK(d_y_res.copy_to_host(y_res.data(), y_res.size() * sizeof(float)) == ORBIQ_OK);
        CHECK(d_y_th.copy_to_host(y_th.data(), y_th.size() * sizeof(float)) == ORBIQ_OK);
        for (size_t i = 0u; i < kHidden; ++i) {
            worst_abs = std::max(worst_abs, std::abs(y_res[i] - y_th[i]));
        }
    }
    CHECK(worst_abs == 0.0f);
    CHECK(tierh_cache.stats().evictions > 0u);
    std::printf("[TIERH-Q2FAST] Real L0 compacted Q2_KWT_V4_W3 MoE Tier-H vs Resident parity max_abs=%.3e (evictions=%llu)\n",
                static_cast<double>(worst_abs),
                static_cast<unsigned long long>(tierh_cache.stats().evictions));

    // Real L0 compacted Q2_KWT_V4_W3 MoE with `--uva-zero-copy` (CPU-repacked warp tiles + zero-padded tails)
    // AND staged DMA from already-tiled store (`is_tiled == true`, skipping GPU repack)!
    CHECK(store.materialize_pinned_uva(driver, &err) == ORBIQ_OK);
    CHECK(store.has_pinned_uva());
    CHECK(store.find(0u, 0u)->is_tiled == true);

    ExpertLruCache uva_q2_cache;
    CHECK(uva_q2_cache.init(driver, 1u, kNumExp, 4u, layout, &err) == ORBIQ_OK);
    AsyncExpertDma uva_q2_dma;
    CHECK(uva_q2_dma.init(driver, layout, 8u, true, &codec, &err) == ORBIQ_OK);

    ExpertLruCache tiled_dma_cache;
    CHECK(tiled_dma_cache.init(driver, 1u, kNumExp, 6u, layout, &err) == ORBIQ_OK);
    AsyncExpertDma tiled_dma;
    CHECK(tiled_dma.init(driver, layout, 8u, false, &codec, &err) == ORBIQ_OK);

    float uva_worst = 0.0f;
    float tiled_dma_worst = 0.0f;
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
        CHECK(d_ids.copy_from_host_async(req_i, sizeof(req_i), compute_stream.handle()) == ORBIQ_OK);

        // Resident reference
        run_moe(resident_cache.device_layer_table(0u), d_y_res.ptr());

        // 1) UVA zero-copy directly from CPU-repacked pinned host tiles (includes compacted n_active=232!)
        uva_q2_cache.begin_layer_epoch();
        LayerMissPlan mp_uva{};
        CHECK(uva_q2_dma.prepare_layer_misses_async(
                  0u, req_u, store, uva_q2_cache, compute_stream.handle(), mp_uva, &err) == ORBIQ_OK);
        CHECK(mp_uva.used_uva);
        run_moe(uva_q2_cache.device_layer_table(0u), d_y_th.ptr());
        CHECK(compute_stream.synchronize() == ORBIQ_OK);
        CHECK(d_y_res.copy_to_host(y_res.data(), y_res.size() * sizeof(float)) == ORBIQ_OK);
        CHECK(d_y_th.copy_to_host(y_th.data(), y_th.size() * sizeof(float)) == ORBIQ_OK);
        for (size_t i = 0u; i < kHidden; ++i) {
            uva_worst = std::max(uva_worst, std::abs(y_res[i] - y_th[i]));
        }

        // 2) Staged DMA from already-tiled pinned store (skips GPU repack via `is_tiled == true`)
        tiled_dma_cache.begin_layer_epoch();
        LayerMissPlan mp_td{};
        CHECK(tiled_dma.prepare_layer_misses_async(
                  0u, req_u, store, tiled_dma_cache, compute_stream.handle(), mp_td, &err) == ORBIQ_OK);
        if (mp_td.dma_launched) {
            CHECK(tiled_dma.wait_misses_on_compute_stream(compute_stream.handle()) == ORBIQ_OK);
        }
        run_moe(tiled_dma_cache.device_layer_table(0u), d_y_th.ptr());
        CHECK(compute_stream.synchronize() == ORBIQ_OK);
        CHECK(d_y_th.copy_to_host(y_th.data(), y_th.size() * sizeof(float)) == ORBIQ_OK);
        for (size_t i = 0u; i < kHidden; ++i) {
            tiled_dma_worst = std::max(tiled_dma_worst, std::abs(y_res[i] - y_th[i]));
        }
    }
    CHECK(uva_worst == 0.0f);
    CHECK(tiled_dma_worst == 0.0f);
    std::printf("[TIERH-Q2FAST-UVA] Real L0 compacted Q2_KWT_V4_W3 MoE UVA zero-copy max_abs=%.3e, pre-tiled DMA max_abs=%.3e\n",
                static_cast<double>(uva_worst), static_cast<double>(tiled_dma_worst));
}

} // namespace

int main() {
    test_memory_planner_profiles();

    orbiq::cuda::CudaDriver driver;
    std::string err;
    CHECK(driver.open(0, &err) == ORBIQ_OK);
    if (driver.is_open()) {
        orbiq::cuda::PtxKernelRegistry registry;
        CHECK(registry.load_all(driver, true, &err) == ORBIQ_OK);
        orbiq::cuda::CudaOpsDispatcher ops;
        CHECK(ops.init(driver, registry, &err) == ORBIQ_OK);

        test_gpu_cuda_graph_capture_and_replay(driver, registry, ops);
        test_gpu_tierh_lru_async_dma_uva_and_dac_borrow(driver);
        test_kv_gdn_pool_and_continuous_scheduler(driver);
        test_gpu_tierh_real_q2fast_codec_parity(driver, registry);
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d assertions failed in test_tierh_and_graph\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_tierh_and_graph (G3-GRAPH-AND-TIERH green: MemoryPlanner, CUDA Graph B=1/4, Tier H LRU+DMA+UVA+DAC borrow, KvGdnPool, Scheduler)\n");
    return 0;
}
