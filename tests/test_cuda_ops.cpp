#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ops_dispatcher.h"
#include "backend/cuda/ptx_registry.h"
#include "tests/common/test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace orbiq::cuda;

namespace {

uint64_t splitmix64_cpu(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

float det_f32(uint64_t seed, uint64_t idx, float scale) noexcept {
    const uint64_t h = splitmix64_cpu(seed ^ idx);
    const int32_t s = static_cast<int32_t>(h % 2001ULL) - 1000;
    return static_cast<float>(s) * (scale / 1000.0f);
}

uint16_t f32_to_fp16_cpu(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, 4u);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -14) {
        if (exp < -24) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t sub = (m + round_bit) >> shift;
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t h_exp  = static_cast<uint32_t>(exp + 15) << 10u;
    const uint32_t h_mant = (mant + 0x00001000u) >> 13u;
    return static_cast<uint16_t>(sign | (h_exp + h_mant));
}

float fp16_to_f32_cpu(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1u; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4u);
    return out;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0u; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30;
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

struct GpuOpsEnv {
    CudaDriver        drv;
    PtxKernelRegistry reg;
    CudaOpsDispatcher ops;
    bool              ready = false;

    void ensure() {
        if (ready) return;
        std::string err;
        REQUIRE_EQ(drv.open(0, &err), ORBIQ_OK);
        REQUIRE_EQ(reg.load_all(drv, /*enforce_zero_local=*/true, &err), ORBIQ_OK);
        REQUIRE_EQ(ops.init(drv, reg, &err), ORBIQ_OK);
        ready = true;
    }
};

GpuOpsEnv& env() {
    static GpuOpsEnv e;
    e.ensure();
    return e;
}

// =============================================================================
// Exact CPU Reference for Top-K -> Top-P (cum_before < top_p over topk_sum) + RAS
// =============================================================================
int32_t sample_ras_cpu_ref(
    const std::vector<float>& logits,
    const std::vector<int32_t>& history,
    const RasSampleParams& p,
    uint64_t& rng_state
) {
    const int32_t V = static_cast<int32_t>(logits.size());
    std::vector<float> work = logits;
    if (p.repetition_penalty > 1.0001f && !history.empty() && p.rep_window > 0u) {
        const size_t win = std::min<size_t>({history.size(), p.rep_window, 64u});
        std::vector<int32_t> seen;
        for (size_t k = 0; k < win; ++k) {
            const int32_t tok = history[history.size() - 1u - k];
            if (tok < 0 || tok >= V || tok == p.eos_index) continue;
            if (std::find(seen.begin(), seen.end(), tok) != seen.end()) continue;
            seen.push_back(tok);
            work[static_cast<size_t>(tok)] = (work[static_cast<size_t>(tok)] > 0.0f)
                ? (work[static_cast<size_t>(tok)] / p.repetition_penalty)
                : (work[static_cast<size_t>(tok)] * p.repetition_penalty);
        }
    }

    auto draw = [&](float temp, int32_t tk, float tp, float eps_cut, uint64_t seed) -> int32_t {
        float mx = -1e38f;
        int32_t midx = 0;
        for (int32_t i = 0; i < V; ++i) {
            if (work[static_cast<size_t>(i)] > mx) { mx = work[static_cast<size_t>(i)]; midx = i; }
        }
        if (temp <= 1e-5f || tk == 1 || V <= 1) return midx;
        const float inv_t = 1.0f / temp;
        std::vector<std::pair<float, int32_t>> items(static_cast<size_t>(V));
        for (int32_t i = 0; i < V; ++i) {
            items[static_cast<size_t>(i)] = {work[static_cast<size_t>(i)], i};
        }
        const int32_t eff_k = (tk > 0 && tk < V) ? tk : V;
        std::partial_sort(items.begin(), items.begin() + eff_k, items.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        double topk_sum = 0.0;
        for (int32_t j = 0; j < eff_k; ++j) {
            topk_sum += std::exp(static_cast<double>(items[static_cast<size_t>(j)].first - mx) * inv_t);
        }
        if (!(topk_sum > 0.0)) return midx;

        double cum_before = 0.0, kept_sum = 0.0;
        std::vector<double> probs;
        std::vector<int32_t> ids;
        for (int32_t j = 0; j < eff_k; ++j) {
            const double pr = std::exp(static_cast<double>(items[static_cast<size_t>(j)].first - mx) * inv_t) / topk_sum;
            const bool pass_tp = (tp >= 1.0f || tp <= 0.0f) || (cum_before < static_cast<double>(tp));
            const bool pass_ep = (eps_cut <= 0.0f) || (pr >= static_cast<double>(eps_cut));
            if (j == 0 || (pass_tp && pass_ep)) {
                probs.push_back(pr);
                ids.push_back(items[static_cast<size_t>(j)].second);
                kept_sum += pr;
            } else {
                break;
            }
            cum_before += pr;
        }
        if (probs.size() <= 1u || kept_sum <= 0.0) return ids[0];
        const uint64_t h = splitmix64_cpu(seed);
        const double u = (static_cast<double>(h >> 11u) + 0.5) * (1.0 / 9007199254740992.0) * kept_sum;
        double acc = 0.0;
        for (size_t j = 0; j < probs.size(); ++j) {
            acc += probs[j];
            if (u <= acc) return ids[j];
        }
        return ids.back();
    };

    const uint64_t seed0 = rng_state;
    const uint64_t seed1 = rng_state + 0x9E3779B97F4A7C15ULL;
    int32_t tok = draw(p.temperature, p.top_k, p.top_p, p.eps_cut, seed0);
    bool ras_hit = false;
    if (p.temperature > 1e-5f && p.top_k != 1 && V > 1 &&
        tok != p.eos_index && p.ras_window > 0u && p.ras_max_repeats > 0u) {
        const size_t w = std::min<size_t>({history.size(), p.ras_window, 64u});
        uint32_t hits = 0u;
        for (size_t k = 0; k < w; ++k) {
            if (history[history.size() - 1u - k] == tok) ++hits;
        }
        if (hits >= p.ras_max_repeats) {
            ras_hit = true;
            tok = draw(std::max(p.temperature, p.ras_temperature),
                       p.ras_top_k, p.ras_top_p, 0.0f, seed1);
        }
    }
    if (p.temperature > 1e-5f && p.top_k != 1 && V > 1) {
        rng_state += 0x9E3779B97F4A7C15ULL;
        if (ras_hit) rng_state += 0x9E3779B97F4A7C15ULL;
    }
    return tok;
}

ORBIQ_TEST(CudaOps, ZeroLocalSpillAudit) {
    auto& e = env();
    static constexpr const char* kTask5Kernels[22] = {
        "orbiq_zero_centered_rmsnorm_f32",
        "orbiq_axpy_f32",
        "orbiq_axpy_rmsnorm_f32",
        "orbiq_silu_mul_f32",
        "orbiq_shared_gate_add_f32",
        "orbiq_mtp_unfolded_eh_cat_f32",
        "orbiq_partial_rope_f32",
        "orbiq_router_softmax_topk_f32",
        "orbiq_sample_semantic_ras_gpu",
        "orbiq_gdn_conv1d_step_f32",
        "orbiq_gdn_conv1d_prefill_f32",
        "orbiq_gdn_step_fused_f32",
        "orbiq_gdn_prep_ab_qkv_prefill_f32",
        "orbiq_gdn_chunk64_wy_f32",
        "orbiq_gdn_chunk64_wy_prep_f32",
        "orbiq_gdn_chunk64_wy_apply_f32",
        "orbiq_gdn_gated_rmsnorm_batch_f32",
        "orbiq_attn_qknorm_rope_paged_append_f32",
        "orbiq_paged_gqa_decode_f32",
        "orbiq_paged_gqa_decode_splitk_f32",
        "orbiq_paged_gqa_splitk_reduce_f32",
        "orbiq_causal_flash_attn_prefill_f32",
    };

    for (const char* name : kTask5Kernels) {
        const KernelAttributes* attr = e.reg.get_attributes(name);
        REQUIRE_TRUE(attr != nullptr);
        EXPECT_EQ(attr->local_bytes, 0);
    }
}

ORBIQ_TEST(CudaOps, NormRouterElementwiseAndAxpyExact) {
    auto& e = env();
    const uint32_t rows = 5u, dim = 2048u;
    const float eps = 1e-6f;
    std::vector<float> hx(static_cast<size_t>(rows) * dim);
    std::vector<float> hw(dim);
    std::vector<uint16_t> hw16(dim);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = det_f32(0x101ULL, i, 2.0f);
    for (uint32_t i = 0; i < dim; ++i) {
        hw[i] = det_f32(0x202ULL, i, 0.25f);
        hw16[i] = f32_to_fp16_cpu(hw[i]);
    }

    DeviceBuffer dx, dw, dw16, dout;
    REQUIRE_EQ(dx.allocate(e.drv, hx.size() * 4u), ORBIQ_OK);
    REQUIRE_EQ(dw.allocate(e.drv, hw.size() * 4u), ORBIQ_OK);
    REQUIRE_EQ(dw16.allocate(e.drv, hw16.size() * 2u), ORBIQ_OK);
    REQUIRE_EQ(dout.allocate(e.drv, hx.size() * 4u), ORBIQ_OK);
    REQUIRE_EQ(dx.copy_from_host(hx.data(), dx.size()), ORBIQ_OK);
    REQUIRE_EQ(dw.copy_from_host(hw.data(), dw.size()), ORBIQ_OK);
    REQUIRE_EQ(dw16.copy_from_host(hw16.data(), dw16.size()), ORBIQ_OK);

    REQUIRE_EQ(e.ops.zero_centered_rmsnorm(dx.ptr(), dw.ptr(), dout.ptr(), rows, dim, eps, nullptr, true, true), ORBIQ_OK);
    REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
    std::vector<float> gout(hx.size());
    REQUIRE_EQ(dout.copy_to_host(gout.data(), dout.size()), ORBIQ_OK);

    std::vector<float> ref(hx.size());
    for (uint32_t r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            const double v = hx[static_cast<size_t>(r) * dim + d];
            sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sq / dim + eps);
        for (uint32_t d = 0; d < dim; ++d) {
            ref[static_cast<size_t>(r) * dim + d] =
                static_cast<float>(hx[static_cast<size_t>(r) * dim + d] * inv * (1.0 + hw[d]));
        }
    }
    EXPECT_LE(max_abs_diff(gout, ref), 1e-5);

    // In-place FP16 weights
    REQUIRE_EQ(e.ops.zero_centered_rmsnorm(dx.ptr(), dw16.ptr(), dx.ptr(), rows, dim, eps, nullptr, true, false), ORBIQ_OK);
    REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
    REQUIRE_EQ(dx.copy_to_host(gout.data(), dx.size()), ORBIQ_OK);
    for (uint32_t r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            const double v = hx[static_cast<size_t>(r) * dim + d];
            sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sq / dim + eps);
        for (uint32_t d = 0; d < dim; ++d) {
            ref[static_cast<size_t>(r) * dim + d] =
                static_cast<float>(hx[static_cast<size_t>(r) * dim + d] * inv * (1.0 + fp16_to_f32_cpu(hw16[d])));
        }
    }
    EXPECT_LE(max_abs_diff(gout, ref), 1e-5);

    // Router softmax_topk
    auto run_router_case = [&](uint32_t B, uint32_t E, uint32_t K, bool renorm) {
        std::vector<float> hlog(static_cast<size_t>(B) * E);
        for (size_t i = 0; i < hlog.size(); ++i) hlog[i] = det_f32(0x303ULL + E, i, 4.0f);
        DeviceBuffer dl, dids, dwts;
        REQUIRE_EQ(dl.allocate(e.drv, hlog.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(dids.allocate(e.drv, static_cast<size_t>(B) * K * 4u), ORBIQ_OK);
        REQUIRE_EQ(dwts.allocate(e.drv, static_cast<size_t>(B) * K * 4u), ORBIQ_OK);
        REQUIRE_EQ(dl.copy_from_host(hlog.data(), dl.size()), ORBIQ_OK);
        REQUIRE_EQ(e.ops.router_softmax_topk(dl.ptr(), dids.ptr(), dwts.ptr(), B, E, K, renorm, nullptr), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

        std::vector<int32_t> gids(static_cast<size_t>(B) * K);
        std::vector<float>   gwts(static_cast<size_t>(B) * K);
        REQUIRE_EQ(dids.copy_to_host(gids.data(), dids.size()), ORBIQ_OK);
        REQUIRE_EQ(dwts.copy_to_host(gwts.data(), dwts.size()), ORBIQ_OK);

        for (uint32_t b = 0; b < B; ++b) {
            const float* row = hlog.data() + static_cast<size_t>(b) * E;
            double mx = -1e30;
            for (uint32_t ex = 0; ex < E; ++ex) mx = std::max<double>(mx, row[ex]);
            std::vector<std::pair<double, int32_t>> probs(E);
            double sum = 0.0;
            for (uint32_t ex = 0; ex < E; ++ex) {
                const double p = std::exp(static_cast<double>(row[ex]) - mx);
                probs[ex] = {p, static_cast<int32_t>(ex)};
                sum += p;
            }
            for (auto& pr : probs) pr.first /= sum;
            std::partial_sort(probs.begin(), probs.begin() + K, probs.end(),
                              [](const auto& a, const auto& b) {
                                  if (a.first != b.first) return a.first > b.first;
                                  return a.second < b.second;
                              });
            double wsum = 0.0;
            for (uint32_t k = 0; k < K; ++k) wsum += probs[k].first;
            for (uint32_t k = 0; k < K; ++k) {
                const double ref_w = renorm ? (probs[k].first / wsum) : probs[k].first;
                EXPECT_EQ(gids[static_cast<size_t>(b) * K + k], probs[k].second);
                EXPECT_NEAR(gwts[static_cast<size_t>(b) * K + k], ref_w, 1e-5);
            }
        }
    };
    run_router_case(4u, 256u, 8u, true);
    run_router_case(4u, 256u, 8u, false);
    run_router_case(2u, 600u, 8u, true);

    // Elementwise ops: verify `axpy(..., 0.0f)` AND `axpy(..., 1.5f)` BEFORE overwriting `do2`!
    {
        const uint32_t R = 3u, D = 256u;
        std::vector<float> a(R * D), b(R * D), nw(D), gw(D);
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = det_f32(0x601ULL, i, 1.5f);
            b[i] = det_f32(0x602ULL, i, 1.2f);
        }
        for (uint32_t i = 0; i < D; ++i) {
            nw[i] = det_f32(0x603ULL, i, 0.25f);
            gw[i] = det_f32(0x604ULL, i, 0.3f);
        }
        DeviceBuffer da, db, dnw, dgw, do1, do2;
        REQUIRE_EQ(da.allocate(e.drv, a.size() * 4u), ORBIQ_OK);  REQUIRE_EQ(da.copy_from_host(a.data(), da.size()), ORBIQ_OK);
        REQUIRE_EQ(db.allocate(e.drv, b.size() * 4u), ORBIQ_OK);  REQUIRE_EQ(db.copy_from_host(b.data(), db.size()), ORBIQ_OK);
        REQUIRE_EQ(dnw.allocate(e.drv, nw.size() * 4u), ORBIQ_OK); REQUIRE_EQ(dnw.copy_from_host(nw.data(), dnw.size()), ORBIQ_OK);
        REQUIRE_EQ(dgw.allocate(e.drv, gw.size() * 4u), ORBIQ_OK); REQUIRE_EQ(dgw.copy_from_host(gw.data(), dgw.size()), ORBIQ_OK);
        REQUIRE_EQ(do1.allocate(e.drv, a.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(do2.allocate(e.drv, a.size() * 4u), ORBIQ_OK);

        // Verify axpy(alpha=0.0f) leaves dst bit-identical, and axpy(alpha=1.5f) computes dst + 1.5*src!
        REQUIRE_EQ(do2.copy_from_host(a.data(), do2.size()), ORBIQ_OK);
        REQUIRE_EQ(e.ops.axpy(do2.ptr(), db.ptr(), 0.0f, R * D, nullptr), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
        std::vector<float> gax0(R * D);
        REQUIRE_EQ(do2.copy_to_host(gax0.data(), do2.size()), ORBIQ_OK);
        EXPECT_LE(max_abs_diff(gax0, a), 1e-6);

        REQUIRE_EQ(e.ops.axpy(do2.ptr(), db.ptr(), 1.5f, R * D, nullptr), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
        std::vector<float> gax15(R * D), ref_ax15(R * D);
        REQUIRE_EQ(do2.copy_to_host(gax15.data(), do2.size()), ORBIQ_OK);
        for (size_t i = 0; i < ref_ax15.size(); ++i) ref_ax15[i] = a[i] + 1.5f * b[i];
        EXPECT_LE(max_abs_diff(gax15, ref_ax15), 1e-5);

        REQUIRE_EQ(e.ops.axpy_rmsnorm(da.ptr(), db.ptr(), 0.75f, dnw.ptr(), do1.ptr(), R, D, eps, nullptr, true, true), ORBIQ_OK);
        REQUIRE_EQ(e.ops.silu_mul(da.ptr(), db.ptr(), do2.ptr(), R * D, nullptr), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

        std::vector<float> ga(R * D), gn(R * D), gs(R * D);
        REQUIRE_EQ(da.copy_to_host(ga.data(), da.size()), ORBIQ_OK);
        REQUIRE_EQ(do1.copy_to_host(gn.data(), do1.size()), ORBIQ_OK);
        REQUIRE_EQ(do2.copy_to_host(gs.data(), do2.size()), ORBIQ_OK);

        std::vector<float> ref_a(R * D), ref_n(R * D), ref_s(R * D);
        for (uint32_t r = 0u; r < R; ++r) {
            double sq = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                const double v = static_cast<double>(a[r * D + d]) + 0.75 * static_cast<double>(b[r * D + d]);
                ref_a[r * D + d] = static_cast<float>(v);
                sq += v * v;
            }
            const double inv = 1.0 / std::sqrt(sq / D + eps);
            for (uint32_t d = 0u; d < D; ++d) {
                ref_n[r * D + d] = static_cast<float>(ref_a[r * D + d] * inv * (1.0 + nw[d]));
                const double g = ref_a[r * D + d];
                ref_s[r * D + d] = static_cast<float>((g / (1.0 + std::exp(-g))) * b[r * D + d]);
            }
        }
        EXPECT_LE(max_abs_diff(ga, ref_a), 1e-5);
        EXPECT_LE(max_abs_diff(gn, ref_n), 1e-5);
        EXPECT_LE(max_abs_diff(gs, ref_s), 1e-5);

        REQUIRE_EQ(e.ops.shared_gate_add(do1.ptr(), db.ptr(), dgw.ptr(), da.ptr(), R, D, nullptr, true), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
        std::vector<float> gsg(R * D), ref_sg = ref_n;
        REQUIRE_EQ(do1.copy_to_host(gsg.data(), do1.size()), ORBIQ_OK);
        for (uint32_t r = 0u; r < R; ++r) {
            double dot = 0.0;
            for (uint32_t d = 0u; d < D; ++d) dot += static_cast<double>(gw[d]) * ref_a[r * D + d];
            const double gate = 1.0 / (1.0 + std::exp(-dot));
            for (uint32_t d = 0u; d < D; ++d) ref_sg[r * D + d] = static_cast<float>(ref_sg[r * D + d] + gate * b[r * D + d]);
        }
        EXPECT_LE(max_abs_diff(gsg, ref_sg), 1e-5);

        std::vector<uint16_t> emb16(16u * D);
        for (size_t i = 0; i < emb16.size(); ++i) emb16[i] = f32_to_fp16_cpu(det_f32(0x605ULL, i, 1.0f));
        DeviceBuffer demb, dcat;
        REQUIRE_EQ(demb.allocate(e.drv, emb16.size() * 2u), ORBIQ_OK);
        REQUIRE_EQ(demb.copy_from_host(emb16.data(), demb.size()), ORBIQ_OK);
        REQUIRE_EQ(dcat.allocate(e.drv, static_cast<size_t>(R) * 2u * D * 4u), ORBIQ_OK);
        REQUIRE_EQ(e.ops.mtp_unfolded_eh_cat(da.ptr(), 0ULL, 5, true, demb.ptr(), 16, 0ULL,
                                             dnw.ptr(), dgw.ptr(), dcat.ptr(), R, D, eps, nullptr, true, true), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
        std::vector<float> gcat(static_cast<size_t>(R) * 2u * D), ref_cat(static_cast<size_t>(R) * 2u * D);
        REQUIRE_EQ(dcat.copy_to_host(gcat.data(), dcat.size()), ORBIQ_OK);
        for (uint32_t r = 0u; r < R; ++r) {
            double sqe = 0.0, sqh = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                const double ev = fp16_to_f32_cpu(emb16[5u * D + d]);
                const double hv = ref_a[r * D + d];
                sqe += ev * ev; sqh += hv * hv;
            }
            const double inve = 1.0 / std::sqrt(sqe / D + eps);
            const double invh = 1.0 / std::sqrt(sqh / D + eps);
            for (uint32_t d = 0u; d < D; ++d) {
                ref_cat[r * 2u * D + d]     = static_cast<float>(fp16_to_f32_cpu(emb16[5u * D + d]) * inve * (1.0 + nw[d]));
                ref_cat[r * 2u * D + D + d] = static_cast<float>(ref_a[r * D + d] * invh * (1.0 + gw[d]));
            }
        }
        EXPECT_LE(max_abs_diff(gcat, ref_cat), 1e-5);

        const uint32_t n_tok = 2u, n_hd = 4u, hd = 64u, rd = 16u;
        std::vector<float> hr0(n_tok * n_hd * hd);
        for (size_t i = 0; i < hr0.size(); ++i) hr0[i] = det_f32(0x606ULL, i, 1.0f);
        DeviceBuffer drope;
        REQUIRE_EQ(drope.allocate(e.drv, hr0.size() * 4u), ORBIQ_OK);
        for (int il = 0; il < 2; ++il) {
            REQUIRE_EQ(drope.copy_from_host(hr0.data(), drope.size()), ORBIQ_OK);
            REQUIRE_EQ(e.ops.partial_rope(drope.ptr(), 0ULL, 17, n_tok, n_hd, hd, rd, 1e7f, il != 0, nullptr), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            std::vector<float> gr(hr0.size()), rr = hr0;
            REQUIRE_EQ(drope.copy_to_host(gr.data(), drope.size()), ORBIQ_OK);
            for (uint32_t t = 0u; t < n_tok; ++t) {
                const double pos = 17.0 + t;
                for (uint32_t h = 0u; h < n_hd; ++h) {
                    for (uint32_t i = 0u; i < rd / 2u; ++i) {
                        const double freq = std::pow(1e7, -static_cast<double>(2u * i) / rd);
                        const double cs = std::cos(pos * freq), sn = std::sin(pos * freq);
                        const size_t base = (static_cast<size_t>(t) * n_hd + h) * hd;
                        const size_t i0 = base + (il ? 2u * i : i);
                        const size_t i1 = base + (il ? 2u * i + 1u : i + rd / 2u);
                        const double av = rr[i0], bv = rr[i1];
                        rr[i0] = static_cast<float>(av * cs - bv * sn);
                        rr[i1] = static_cast<float>(av * sn + bv * cs);
                    }
                }
            }
            EXPECT_LE(max_abs_diff(gr, rr), 1e-5);
        }
    }
}

ORBIQ_TEST(CudaOps, GpuSamplerBasicAndRasCpuParity) {
    auto& e = env();
    const uint32_t V = 4097u;
    const uint32_t ring_cap = 64u;

    std::vector<float> hlogits(V);
    for (uint32_t i = 0; i < V; ++i) hlogits[i] = det_f32(0x404ULL, i, 2.0f);
    hlogits[777] = 6.0f;
    hlogits[888] = 5.2f;
    hlogits[999] = 4.9f;

    DeviceBuffer d_logits, d_ring, d_hlen, d_rng, d_out;
    REQUIRE_EQ(d_logits.allocate(e.drv, V * 4u), ORBIQ_OK);
    REQUIRE_EQ(d_ring.allocate(e.drv, ring_cap * 4u), ORBIQ_OK);
    REQUIRE_EQ(d_hlen.allocate(e.drv, 4u), ORBIQ_OK);
    REQUIRE_EQ(d_rng.allocate(e.drv, 8u), ORBIQ_OK);
    REQUIRE_EQ(d_out.allocate(e.drv, 4u), ORBIQ_OK);
    REQUIRE_EQ(d_logits.copy_from_host(hlogits.data(), d_logits.size()), ORBIQ_OK);

    // 2A: Greedy
    {
        RasSampleParams p{};
        p.temperature = 0.0f;
        p.repetition_penalty = 1.0f;
        p.ras_window = 0u;
        uint64_t rng = 42ULL;
        REQUIRE_EQ(d_rng.copy_from_host(&rng, 8u), ORBIQ_OK);
        REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(d_logits.ptr(), 0ULL, 0ULL, 0, 0u, p, d_rng.ptr(), d_out.ptr(), 1u, V, nullptr), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
        int32_t tok = -1;
        REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
        EXPECT_EQ(tok, 777);
    }

    // 2B: Repetition penalty deduplicated
    {
        std::vector<int32_t> hring(ring_cap, 0);
        hring[0] = 777;
        hring[1] = 777;
        REQUIRE_EQ(d_ring.copy_from_host(hring.data(), d_ring.size()), ORBIQ_OK);
        RasSampleParams p{};
        p.temperature = 0.0f;
        p.repetition_penalty = 1.5f;
        p.rep_window = 32u;
        p.ras_window = 0u;
        uint64_t rng = 42ULL;
        REQUIRE_EQ(d_rng.copy_from_host(&rng, 8u), ORBIQ_OK);
        REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(d_logits.ptr(), d_ring.ptr(), 0ULL, 2, ring_cap, p, d_rng.ptr(), d_out.ptr(), 1u, V, nullptr), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
        int32_t tok = -1;
        REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
        EXPECT_EQ(tok, 888);
    }

    // 2C: Deterministic Top-K + Top-P + RAS + Device Ring Update across 12 steps vs exact CPU ref
    {
        std::vector<float> hlog2(V);
        for (uint32_t i = 0; i < V; ++i) hlog2[i] = det_f32(0x505ULL, i, 1.5f);
        for (uint32_t k = 0; k < 8u; ++k) hlog2[100u + k] = 4.2f - 0.05f * static_cast<float>(k);
        REQUIRE_EQ(d_logits.copy_from_host(hlog2.data(), d_logits.size()), ORBIQ_OK);

        d_ring.zero();
        int32_t init_len = 0;
        REQUIRE_EQ(d_hlen.copy_from_host(&init_len, 4u), ORBIQ_OK);
        uint64_t rng_gpu = 0xCAFEBABE12345678ULL;
        uint64_t rng_cpu = rng_gpu;
        REQUIRE_EQ(d_rng.copy_from_host(&rng_gpu, 8u), ORBIQ_OK);

        RasSampleParams p{};
        p.temperature        = 0.7f;
        p.top_k              = 30;
        p.top_p              = 0.8f;
        p.eps_cut            = 1e-3f;
        p.repetition_penalty = 1.15f;
        p.rep_window         = 32u;
        p.ras_window         = 16u;
        p.ras_max_repeats    = 1u;
        p.ras_temperature    = 0.95f;
        p.ras_top_k          = 30;
        p.ras_top_p          = 0.92f;
        p.eos_index          = 0;
        p.update_ring        = true;

        std::vector<int32_t> hist_cpu;
        constexpr int kSteps = 12;
        for (int s = 0; s < kSteps; ++s) {
            REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(
                d_logits.ptr(), d_ring.ptr(), d_hlen.ptr(), 0, ring_cap,
                p, d_rng.ptr(), d_out.ptr(), 1u, V, nullptr), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            int32_t gtok = -1;
            REQUIRE_EQ(d_out.copy_to_host(&gtok, 4u), ORBIQ_OK);
            const int32_t ctok = sample_ras_cpu_ref(hlog2, hist_cpu, p, rng_cpu);
            hist_cpu.push_back(ctok);
            EXPECT_EQ(gtok, ctok);
        }
        uint64_t rng_after = 0ULL;
        REQUIRE_EQ(d_rng.copy_to_host(&rng_after, 8u), ORBIQ_OK);
        EXPECT_EQ(rng_after, rng_cpu);
    }

    // 2D: 4097-way tie determinism
    {
        std::vector<float> hties(V, 1.0f);
        REQUIRE_EQ(d_logits.copy_from_host(hties.data(), d_logits.size()), ORBIQ_OK);
        RasSampleParams p{};
        p.temperature = 0.8f;
        p.top_k = 16;
        p.top_p = 1.0f;
        p.eps_cut = 0.0f;
        p.repetition_penalty = 1.0f;
        p.ras_window = 0u;
        uint64_t rng = 7777ULL;
        REQUIRE_EQ(d_rng.copy_from_host(&rng, 8u), ORBIQ_OK);
        REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(d_logits.ptr(), 0ULL, 0ULL, 0, 0u, p, d_rng.ptr(), d_out.ptr(), 1u, V, nullptr), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
        int32_t gtok = -1;
        REQUIRE_EQ(d_out.copy_to_host(&gtok, 4u), ORBIQ_OK);
        uint64_t rng_cpu = 7777ULL;
        const int32_t ctok = sample_ras_cpu_ref(hties, {}, p, rng_cpu);
        EXPECT_EQ(gtok, ctok);
        EXPECT_GE(gtok, 0);
        EXPECT_LT(gtok, 16);
    }
}

ORBIQ_TEST(CudaOps, GpuSamplerMathematicalEdgeCases) {
    auto& e = env();

    // 1. Top-P boundary crossing (`probs = [0.6, 0.3, 0.1]`, `top_p = 0.85`):
    //    Token 1 crosses 0.85 (cum_before=0.6 < 0.85 <= cum_after=0.9) and MUST be kept (~1/3 of draws)!
    {
        const std::vector<float> hlog = {std::log(0.6f), std::log(0.3f), std::log(0.1f)};
        DeviceBuffer d_log, d_rng, d_out;
        REQUIRE_EQ(d_log.allocate(e.drv, 3u * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_rng.allocate(e.drv, 8u), ORBIQ_OK);
        REQUIRE_EQ(d_out.allocate(e.drv, 4u), ORBIQ_OK);
        REQUIRE_EQ(d_log.copy_from_host(hlog.data(), d_log.size()), ORBIQ_OK);

        RasSampleParams p{};
        p.temperature = 1.0f;
        p.top_k = 0;
        p.top_p = 0.85f;
        p.eps_cut = 0.0f;
        p.repetition_penalty = 1.0f;
        p.ras_window = 0u;

        int cnt[3] = {0, 0, 0};
        for (uint64_t s = 1; s <= 200; ++s) {
            uint64_t rng = s * 0x9E3779B97F4A7C15ULL;
            REQUIRE_EQ(d_rng.copy_from_host(&rng, 8u), ORBIQ_OK);
            REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(d_log.ptr(), 0ULL, 0ULL, 0, 0u, p, d_rng.ptr(), d_out.ptr(), 1u, 3u, nullptr), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            int32_t tok = -1;
            REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
            REQUIRE_GE(tok, 0);
            REQUIRE_LT(tok, 3);
            ++cnt[tok];
        }
        EXPECT_GT(cnt[0], 90);
        EXPECT_GT(cnt[1], 35); // exact expected ~67/200; buggy `cum <= top_p` gives 0!
        EXPECT_EQ(cnt[2], 0);  // token 2 has cum_before=0.9 >= 0.85 -> excluded
    }

    // 2. Top-K then Top-P normalization (`probs = [0.2 x 5]`, `top_k = 2`, `top_p = 0.9`):
    //    After Top-K=2, normalized probs are [0.5, 0.5] -> BOTH token 0 and token 1 must be sampled!
    {
        const std::vector<float> hlog(5u, 0.0f);
        DeviceBuffer d_log, d_rng, d_out;
        REQUIRE_EQ(d_log.allocate(e.drv, 5u * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_rng.allocate(e.drv, 8u), ORBIQ_OK);
        REQUIRE_EQ(d_out.allocate(e.drv, 4u), ORBIQ_OK);
        REQUIRE_EQ(d_log.copy_from_host(hlog.data(), d_log.size()), ORBIQ_OK);

        RasSampleParams p{};
        p.temperature = 1.0f;
        p.top_k = 2;
        p.top_p = 0.9f;
        p.eps_cut = 0.0f;
        p.repetition_penalty = 1.0f;
        p.ras_window = 0u;

        int cnt[5] = {};
        for (uint64_t s = 1; s <= 200; ++s) {
            uint64_t rng = s * 0xBF58476D1CE4E5B9ULL;
            REQUIRE_EQ(d_rng.copy_from_host(&rng, 8u), ORBIQ_OK);
            REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(d_log.ptr(), 0ULL, 0ULL, 0, 0u, p, d_rng.ptr(), d_out.ptr(), 1u, 5u, nullptr), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            int32_t tok = -1;
            REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
            REQUIRE_GE(tok, 0);
            REQUIRE_LT(tok, 5);
            ++cnt[tok];
        }
        EXPECT_GT(cnt[0], 60);
        EXPECT_GT(cnt[1], 60);
        EXPECT_EQ(cnt[2] + cnt[3] + cnt[4], 0);

        // 2b. Distinguish `topk_sum` vs `full_sum`: with `top_k=2, top_p=0.45` on `[0.2 x 5]`,
        //     after Top-K normalization probs are `[0.5, 0.5]`, so token 0 already covers 0.5 >= 0.45
        //     and token 1 MUST be excluded (whereas buggy `full_sum` has `0.2 < 0.45` and keeps token 1!).
        p.top_p = 0.45f;
        int cnt_norm[5] = {};
        for (uint64_t s = 1; s <= 100; ++s) {
            uint64_t rng = s * 0xBF58476D1CE4E5B9ULL;
            REQUIRE_EQ(d_rng.copy_from_host(&rng, 8u), ORBIQ_OK);
            REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(d_log.ptr(), 0ULL, 0ULL, 0, 0u, p, d_rng.ptr(), d_out.ptr(), 1u, 5u, nullptr), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            int32_t tok = -1;
            REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
            REQUIRE_GE(tok, 0);
            REQUIRE_LT(tok, 5);
            ++cnt_norm[tok];
        }
        EXPECT_EQ(cnt_norm[0], 100);
        EXPECT_EQ(cnt_norm[1], 0);
    }

    // 3. Extreme wide-range logit bisection (`[-1e30f, ..., 10.0, 9.99, 9.98]`, `top_k = 3`, `V = 4097`):
    //    Float-space bisection completely fails to separate 10.0/9.99/9.98 from -1e30; IEEE-754 bit-space bisection must retain all 3!
    {
        const uint32_t V = 4097u;
        std::vector<float> hlog(V, -1e30f);
        hlog[500]  = 10.0f;
        hlog[1500] = 9.99f;
        hlog[2500] = 9.98f;
        DeviceBuffer d_log, d_rng, d_out;
        REQUIRE_EQ(d_log.allocate(e.drv, V * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_rng.allocate(e.drv, 8u), ORBIQ_OK);
        REQUIRE_EQ(d_out.allocate(e.drv, 4u), ORBIQ_OK);
        REQUIRE_EQ(d_log.copy_from_host(hlog.data(), d_log.size()), ORBIQ_OK);

        RasSampleParams p{};
        p.temperature = 1.0f;
        p.top_k = 3;
        p.top_p = 1.0f;
        p.eps_cut = 0.0f;
        p.repetition_penalty = 1.0f;
        p.ras_window = 0u;

        int c0 = 0, c1 = 0, c2 = 0, c_other = 0;
        for (uint64_t s = 1; s <= 180; ++s) {
            uint64_t rng = s * 0x94D049BB133111EBULL;
            REQUIRE_EQ(d_rng.copy_from_host(&rng, 8u), ORBIQ_OK);
            REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(d_log.ptr(), 0ULL, 0ULL, 0, 0u, p, d_rng.ptr(), d_out.ptr(), 1u, V, nullptr), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            int32_t tok = -1;
            REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
            if (tok == 500) ++c0;
            else if (tok == 1500) ++c1;
            else if (tok == 2500) ++c2;
            else ++c_other;
        }
        EXPECT_GT(c0, 30);
        EXPECT_GT(c1, 30);
        EXPECT_GT(c2, 30);
        EXPECT_EQ(c_other, 0);
    }

    // 4. Greedy `top_k == 1` with repeated token in RAS window -> RAS MUST NOT override greedy argmax,
    //    and `d_rng_state` must NOT advance!
    {
        const uint32_t V = 32u;
        std::vector<float> hlog(V, 0.0f);
        hlog[7] = 5.0f;
        hlog[8] = 4.9f;
        std::vector<int32_t> hring(16u, 7);
        DeviceBuffer d_log, d_ring, d_rng, d_out;
        REQUIRE_EQ(d_log.allocate(e.drv, V * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_ring.allocate(e.drv, 16u * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_rng.allocate(e.drv, 8u), ORBIQ_OK);
        REQUIRE_EQ(d_out.allocate(e.drv, 4u), ORBIQ_OK);
        REQUIRE_EQ(d_log.copy_from_host(hlog.data(), d_log.size()), ORBIQ_OK);
        REQUIRE_EQ(d_ring.copy_from_host(hring.data(), d_ring.size()), ORBIQ_OK);

        RasSampleParams p{};
        p.temperature = 0.8f;
        p.top_k = 1; // greedy!
        p.top_p = 1.0f;
        p.eps_cut = 0.0f;
        p.repetition_penalty = 1.0f;
        p.ras_window = 16u;
        p.ras_max_repeats = 1u;
        p.ras_temperature = 1.5f;
        p.ras_top_k = 16;
        p.ras_top_p = 1.0f;
        p.eos_index = 0;

        for (uint64_t s = 1; s <= 25; ++s) {
            uint64_t rng0 = s * 1337ULL;
            REQUIRE_EQ(d_rng.copy_from_host(&rng0, 8u), ORBIQ_OK);
            REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(d_log.ptr(), d_ring.ptr(), 0ULL, 16, 16u, p, d_rng.ptr(), d_out.ptr(), 1u, V, nullptr), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            int32_t tok = -1;
            uint64_t rng1 = 0ULL;
            REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
            REQUIRE_EQ(d_rng.copy_to_host(&rng1, 8u), ORBIQ_OK);
            EXPECT_EQ(tok, 7);
            EXPECT_EQ(rng1, rng0);
        }
    }

    // 5. Large-K (`top_k == 512 > 256`) + `eps_cut` + `vocab_slice == 5000` (> 4097 SMEM bypass):
    //    Verify exact Top-K + `eps_cut` filtering and zero `exp(> 0)` overflow/NaN!
    {
        const uint32_t V = 5000u;
        std::vector<float> hlog(V, -1e5f);
        // 4 high-prob tokens (prob ~0.249 each), 508 medium tokens (prob ~1e-5 each -> filtered by eps_cut=0.05),
        // remaining 4488 tokens at -1e5f!
        hlog[10]   = 12.0f;
        hlog[20]   = 12.0f;
        hlog[4500] = 12.0f; // index > 4097!
        hlog[4999] = 12.0f; // index > 4097!
        for (uint32_t i = 100; i < 608; ++i) hlog[i] = 2.0f;

        DeviceBuffer d_log, d_rng, d_out;
        REQUIRE_EQ(d_log.allocate(e.drv, V * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_rng.allocate(e.drv, 8u), ORBIQ_OK);
        REQUIRE_EQ(d_out.allocate(e.drv, 4u), ORBIQ_OK);
        REQUIRE_EQ(d_log.copy_from_host(hlog.data(), d_log.size()), ORBIQ_OK);

        RasSampleParams p{};
        p.temperature = 1.0f;
        p.top_k = 512;
        p.top_p = 0.99f;
        p.eps_cut = 0.05f;
        p.repetition_penalty = 1.0f;
        p.ras_window = 0u;

        int high_hits = 0, tail_hits = 0;
        for (uint64_t s = 1; s <= 120; ++s) {
            uint64_t rng = s * 0x517CC1B727220A95ULL;
            REQUIRE_EQ(d_rng.copy_from_host(&rng, 8u), ORBIQ_OK);
            REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(d_log.ptr(), 0ULL, 0ULL, 0, 0u, p, d_rng.ptr(), d_out.ptr(), 1u, V, nullptr), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            int32_t tok = -1;
            REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
            if (tok == 10 || tok == 20 || tok == 4500 || tok == 4999) ++high_hits;
            else ++tail_hits;
        }
        EXPECT_EQ(high_hits, 120);
        EXPECT_EQ(tail_hits, 0);

        // Now verify `eps_cut` filters out medium-prob tokens (prob ~0.0005 < eps_cut=0.05) when `top_p=1.0`,
        // even when `top_k == 512` would otherwise admit them!
        for (uint32_t i = 100; i < 608; ++i) hlog[i] = 6.0f; // exp(-6) ~ 0.0025 / 4 ~ 0.0006 < 0.05
        REQUIRE_EQ(d_log.copy_from_host(hlog.data(), d_log.size()), ORBIQ_OK);
        p.top_p = 1.0f;
        p.eps_cut = 0.05f;
        int filtered_tail = 0;
        for (uint64_t s = 1; s <= 120; ++s) {
            uint64_t rng = s * 0x2545F4914F6CDD1DULL;
            REQUIRE_EQ(d_rng.copy_from_host(&rng, 8u), ORBIQ_OK);
            REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(d_log.ptr(), 0ULL, 0ULL, 0, 0u, p, d_rng.ptr(), d_out.ptr(), 1u, V, nullptr), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            int32_t tok = -1;
            REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
            if (tok != 10 && tok != 20 && tok != 4500 && tok != 4999) ++filtered_tail;
        }
        EXPECT_EQ(filtered_tail, 0);
    }

    // 6. `top_k == 0` with `ras_top_k == 2` + RNG state advancement (+1 normal, +2 RAS)
    {
        const uint32_t V = 16u;
        std::vector<float> hlog(V, 0.0f); // uniform across all 16 tokens
        std::vector<int32_t> hring(16u, 5); // token 5 repeated in RAS window
        DeviceBuffer d_log, d_ring, d_rng, d_out;
        REQUIRE_EQ(d_log.allocate(e.drv, V * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_ring.allocate(e.drv, 16u * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_rng.allocate(e.drv, 8u), ORBIQ_OK);
        REQUIRE_EQ(d_out.allocate(e.drv, 4u), ORBIQ_OK);
        REQUIRE_EQ(d_log.copy_from_host(hlog.data(), d_log.size()), ORBIQ_OK);
        REQUIRE_EQ(d_ring.copy_from_host(hring.data(), d_ring.size()), ORBIQ_OK);

        RasSampleParams p{};
        p.temperature = 1.0f;
        p.top_k = 0; // full vocab!
        p.top_p = 1.0f;
        p.eps_cut = 0.0f;
        p.repetition_penalty = 1.0f;
        p.ras_window = 16u;
        p.ras_max_repeats = 1u;
        p.ras_temperature = 1.0f;
        p.ras_top_k = 2; // RAS fallback uses top-2 explicitly, must NOT affect normal path!
        p.ras_top_p = 1.0f;
        p.eos_index = -1;

        int normal_high_idx_hits = 0;
        int ras_step2_hits = 0;
        constexpr uint64_t kStep = 0x9E3779B97F4A7C15ULL;
        for (uint64_t s = 1; s <= 128; ++s) {
            uint64_t rng0 = s * 0x100000001B3ULL;
            REQUIRE_EQ(d_rng.copy_from_host(&rng0, 8u), ORBIQ_OK);
            REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(d_log.ptr(), d_ring.ptr(), 0ULL, 16, 16u, p, d_rng.ptr(), d_out.ptr(), 1u, V, nullptr), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            int32_t tok = -1;
            uint64_t rng1 = 0ULL;
            REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
            REQUIRE_EQ(d_rng.copy_to_host(&rng1, 8u), ORBIQ_OK);
            if (tok >= 2) ++normal_high_idx_hits;
            if (rng1 == rng0 + 2ULL * kStep) {
                ++ras_step2_hits;
                // When RAS triggered with ras_top_k == 2, result MUST be in {0, 1}
                EXPECT_LT(tok, 2);
            } else {
                EXPECT_EQ(rng1, rng0 + kStep);
            }
        }
        EXPECT_GT(normal_high_idx_hits, 80); // normal path spans all 16 tokens
        EXPECT_GT(ras_step2_hits, 0);        // RAS triggered on token 5 and advanced RNG by +2
    }

    // 7. `DeviceSampleParams` device-pointer override updates sampling dynamically without changing host args!
    {
        const uint32_t V = 8u;
        std::vector<float> hlog = {5.0f, 4.95f, 4.90f, 4.85f, -5.0f, -5.0f, -5.0f, -5.0f};
        DeviceBuffer d_log, d_rng, d_out, d_params;
        REQUIRE_EQ(d_log.allocate(e.drv, V * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_rng.allocate(e.drv, 8u), ORBIQ_OK);
        REQUIRE_EQ(d_out.allocate(e.drv, 4u), ORBIQ_OK);
        REQUIRE_EQ(d_params.allocate(e.drv, sizeof(DeviceSampleParams)), ORBIQ_OK);
        REQUIRE_EQ(d_log.copy_from_host(hlog.data(), d_log.size()), ORBIQ_OK);

        // Host scalar args are greedy (temp=0), but DeviceSampleParams overrides to stochastic (temp=1.0, top_k=4)!
        RasSampleParams host_greedy{};
        host_greedy.temperature = 0.0f;
        host_greedy.top_k = 1;
        host_greedy.repetition_penalty = 1.0f;
        host_greedy.ras_window = 0u;

        RasSampleParams dev_stoch = host_greedy;
        dev_stoch.temperature = 1.0f;
        dev_stoch.top_k = 4;
        dev_stoch.top_p = 1.0f;
        dev_stoch.eps_cut = 0.0f;
        DeviceSampleParams dsp = DeviceSampleParams::from_ras_params(dev_stoch);
        REQUIRE_EQ(d_params.copy_from_host(&dsp, sizeof(dsp)), ORBIQ_OK);

        int non_zero_hits = 0;
        for (uint64_t s = 1; s <= 64; ++s) {
            uint64_t rng = s * 0x9E3779B97F4A7C15ULL;
            REQUIRE_EQ(d_rng.copy_from_host(&rng, 8u), ORBIQ_OK);
            REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(
                d_log.ptr(), 0ULL, 0ULL, 0, 0u, host_greedy,
                d_rng.ptr(), d_out.ptr(), 1u, V, nullptr, d_params.ptr()), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            int32_t tok = -1;
            REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
            if (tok > 0) ++non_zero_hits;
            EXPECT_LT(tok, 4);
        }
        EXPECT_GT(non_zero_hits, 20);

        // Now flip ONLY DeviceSampleParams on GPU back to greedy (temp=0, top_k=1) with SAME host args!
        dsp.temperature = 0.0f;
        dsp.top_k = 1;
        REQUIRE_EQ(d_params.copy_from_host(&dsp, sizeof(dsp)), ORBIQ_OK);
        for (uint64_t s = 1; s <= 16; ++s) {
            uint64_t rng = s * 777ULL;
            REQUIRE_EQ(d_rng.copy_from_host(&rng, 8u), ORBIQ_OK);
            REQUIRE_EQ(e.ops.sample_semantic_ras_gpu(
                d_log.ptr(), 0ULL, 0ULL, 0, 0u, host_greedy,
                d_rng.ptr(), d_out.ptr(), 1u, V, nullptr, d_params.ptr()), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);
            int32_t tok = -1;
            REQUIRE_EQ(d_out.copy_to_host(&tok, 4u), ORBIQ_OK);
            EXPECT_EQ(tok, 0);
        }
    }

    // 8. `CudaOpsDispatcher::set_scratch_realloc_callback` fires on workspace growth.
    {
        CudaOpsDispatcher local_ops;
        std::string err;
        REQUIRE_EQ(local_ops.init(e.drv, e.reg, &err), ORBIQ_OK);
        int realloc_hits = 0;
        local_ops.set_scratch_realloc_callback([&]() { ++realloc_hits; });
        REQUIRE_EQ(local_ops.reserve_workspace(32u, &err), ORBIQ_OK);
        EXPECT_EQ(realloc_hits, 0);
        REQUIRE_EQ(local_ops.reserve_workspace(128u, &err), ORBIQ_OK);
        EXPECT_EQ(realloc_hits, 1);
    }
}

ORBIQ_TEST(CudaOps, DeltaNetChunkedAndBatchedAllSlotsVerified) {
    auto& e = env();
    DeltaNetConfig cfg{};
    cfg.n_k = 16u;
    cfg.n_v = 32u;
    cfg.head_dim = 128u;
    cfg.eps = 1e-6f;

    const uint32_t T = 96u;
    const uint32_t conv_dim = (2u * cfg.n_k + cfg.n_v) * cfg.head_dim;
    const uint32_t v_dim    = cfg.n_v * cfg.head_dim;

    std::vector<float> h_qkv(static_cast<size_t>(T) * conv_dim);
    std::vector<float> h_z(static_cast<size_t>(T) * v_dim);
    std::vector<float> h_a(static_cast<size_t>(T) * cfg.n_v);
    std::vector<float> h_b(static_cast<size_t>(T) * cfg.n_v);
    std::vector<float> h_cw(static_cast<size_t>(conv_dim) * 4u);
    std::vector<float> h_alog(cfg.n_v);
    std::vector<float> h_dt(cfg.n_v);
    std::vector<float> h_nw(cfg.head_dim);
    std::vector<float> h_cstate0(static_cast<size_t>(conv_dim) * 3u);
    std::vector<float> h_sstate0(static_cast<size_t>(cfg.n_v) * cfg.head_dim * cfg.head_dim);

    for (size_t i = 0; i < h_qkv.size(); ++i)    h_qkv[i]    = det_f32(0x1001ULL, i, 0.8f);
    for (size_t i = 0; i < h_z.size(); ++i)      h_z[i]      = det_f32(0x1002ULL, i, 1.2f);
    for (size_t i = 0; i < h_a.size(); ++i)      h_a[i]      = det_f32(0x1003ULL, i, 1.0f) - 1.5f;
    for (size_t i = 0; i < h_b.size(); ++i)      h_b[i]      = det_f32(0x1004ULL, i, 1.5f);
    for (size_t i = 0; i < h_cw.size(); ++i)     h_cw[i]     = det_f32(0x1005ULL, i, 0.35f);
    for (size_t i = 0; i < h_alog.size(); ++i)   h_alog[i]   = det_f32(0x1006ULL, i, 0.5f) - 1.0f;
    for (size_t i = 0; i < h_dt.size(); ++i)     h_dt[i]     = det_f32(0x1007ULL, i, 0.3f) - 0.5f;
    for (size_t i = 0; i < h_nw.size(); ++i)     h_nw[i]     = 1.0f + det_f32(0x1008ULL, i, 0.2f);
    for (size_t i = 0; i < h_cstate0.size(); ++i) h_cstate0[i] = det_f32(0x1009ULL, i, 0.5f);
    for (size_t i = 0; i < h_sstate0.size(); ++i) h_sstate0[i] = det_f32(0x100AULL, i, 0.08f);

    DeviceBuffer d_qkv, d_z, d_a, d_b, d_cw, d_alog, d_dt, d_nw;
    DeviceBuffer d_cs_seq, d_ss_seq, d_out_seq;
    DeviceBuffer d_cs_chk, d_ss_chk, d_out_chk;

    REQUIRE_EQ(d_qkv.allocate(e.drv, h_qkv.size() * 4u), ORBIQ_OK);       REQUIRE_EQ(d_qkv.copy_from_host(h_qkv.data(), d_qkv.size()), ORBIQ_OK);
    REQUIRE_EQ(d_z.allocate(e.drv, h_z.size() * 4u), ORBIQ_OK);           REQUIRE_EQ(d_z.copy_from_host(h_z.data(), d_z.size()), ORBIQ_OK);
    REQUIRE_EQ(d_a.allocate(e.drv, h_a.size() * 4u), ORBIQ_OK);           REQUIRE_EQ(d_a.copy_from_host(h_a.data(), d_a.size()), ORBIQ_OK);
    REQUIRE_EQ(d_b.allocate(e.drv, h_b.size() * 4u), ORBIQ_OK);           REQUIRE_EQ(d_b.copy_from_host(h_b.data(), d_b.size()), ORBIQ_OK);
    REQUIRE_EQ(d_cw.allocate(e.drv, h_cw.size() * 4u), ORBIQ_OK);         REQUIRE_EQ(d_cw.copy_from_host(h_cw.data(), d_cw.size()), ORBIQ_OK);
    REQUIRE_EQ(d_alog.allocate(e.drv, h_alog.size() * 4u), ORBIQ_OK);     REQUIRE_EQ(d_alog.copy_from_host(h_alog.data(), d_alog.size()), ORBIQ_OK);
    REQUIRE_EQ(d_dt.allocate(e.drv, h_dt.size() * 4u), ORBIQ_OK);         REQUIRE_EQ(d_dt.copy_from_host(h_dt.data(), d_dt.size()), ORBIQ_OK);
    REQUIRE_EQ(d_nw.allocate(e.drv, h_nw.size() * 4u), ORBIQ_OK);         REQUIRE_EQ(d_nw.copy_from_host(h_nw.data(), d_nw.size()), ORBIQ_OK);

    REQUIRE_EQ(d_cs_seq.allocate(e.drv, h_cstate0.size() * 4u), ORBIQ_OK); REQUIRE_EQ(d_cs_seq.copy_from_host(h_cstate0.data(), d_cs_seq.size()), ORBIQ_OK);
    REQUIRE_EQ(d_ss_seq.allocate(e.drv, h_sstate0.size() * 4u), ORBIQ_OK); REQUIRE_EQ(d_ss_seq.copy_from_host(h_sstate0.data(), d_ss_seq.size()), ORBIQ_OK);
    REQUIRE_EQ(d_out_seq.allocate(e.drv, static_cast<size_t>(T) * v_dim * 4u), ORBIQ_OK);

    REQUIRE_EQ(d_cs_chk.allocate(e.drv, h_cstate0.size() * 4u), ORBIQ_OK); REQUIRE_EQ(d_cs_chk.copy_from_host(h_cstate0.data(), d_cs_chk.size()), ORBIQ_OK);
    REQUIRE_EQ(d_ss_chk.allocate(e.drv, h_sstate0.size() * 4u), ORBIQ_OK); REQUIRE_EQ(d_ss_chk.copy_from_host(h_sstate0.data(), d_ss_chk.size()), ORBIQ_OK);
    REQUIRE_EQ(d_out_chk.allocate(e.drv, static_cast<size_t>(T) * v_dim * 4u), ORBIQ_OK);

    for (uint32_t t = 0; t < T; ++t) {
        REQUIRE_EQ(e.ops.deltanet_step(
            d_qkv.ptr() + static_cast<size_t>(t) * conv_dim * 4u,
            d_z.ptr()   + static_cast<size_t>(t) * v_dim * 4u,
            d_a.ptr()   + static_cast<size_t>(t) * cfg.n_v * 4u,
            d_b.ptr()   + static_cast<size_t>(t) * cfg.n_v * 4u,
            d_cw.ptr(), d_cs_seq.ptr(), d_alog.ptr(), d_dt.ptr(), d_nw.ptr(),
            d_ss_seq.ptr(),
            d_out_seq.ptr() + static_cast<size_t>(t) * v_dim * 4u,
            1u, nullptr, cfg), ORBIQ_OK);
    }
    REQUIRE_EQ(e.ops.deltanet_prefill_chunked(
        d_qkv.ptr(), d_z.ptr(), d_a.ptr(), d_b.ptr(),
        d_cw.ptr(), d_cs_chk.ptr(), d_alog.ptr(), d_dt.ptr(), d_nw.ptr(),
        d_ss_chk.ptr(), d_out_chk.ptr(), T, nullptr, cfg), ORBIQ_OK);
    REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

    std::vector<float> out_seq(static_cast<size_t>(T) * v_dim), out_chk(out_seq.size());
    std::vector<float> ss_seq(h_sstate0.size()), ss_chk(h_sstate0.size());
    std::vector<float> cs_seq(h_cstate0.size()), cs_chk(h_cstate0.size());
    REQUIRE_EQ(d_out_seq.copy_to_host(out_seq.data(), d_out_seq.size()), ORBIQ_OK);
    REQUIRE_EQ(d_out_chk.copy_to_host(out_chk.data(), d_out_chk.size()), ORBIQ_OK);
    REQUIRE_EQ(d_ss_seq.copy_to_host(ss_seq.data(), d_ss_seq.size()), ORBIQ_OK);
    REQUIRE_EQ(d_ss_chk.copy_to_host(ss_chk.data(), d_ss_chk.size()), ORBIQ_OK);
    REQUIRE_EQ(d_cs_seq.copy_to_host(cs_seq.data(), d_cs_seq.size()), ORBIQ_OK);
    REQUIRE_EQ(d_cs_chk.copy_to_host(cs_chk.data(), d_cs_chk.size()), ORBIQ_OK);

    EXPECT_LE(max_abs_diff(out_chk, out_seq), 1e-4);
    EXPECT_LE(max_abs_diff(ss_chk, ss_seq), 1e-4);
    EXPECT_LE(max_abs_diff(cs_chk, cs_seq), 1e-5);

    // Batched decode (B=3 with distinct initial states & non-contiguous slot_ids {2, 0, 1}):
    // Verify ALL 3 batch outputs AND ALL 3 updated conv_state & ssm_state slots!
    {
        const uint32_t B = 3u;
        const int32_t slots[3] = {2, 0, 1};
        std::vector<std::vector<float>> init_cs(B, std::vector<float>(h_cstate0.size()));
        std::vector<std::vector<float>> init_ss(B, std::vector<float>(h_sstate0.size()));
        for (uint32_t s = 0; s < B; ++s) {
            for (size_t i = 0; i < h_cstate0.size(); ++i) init_cs[s][i] = det_f32(0x7000ULL + s, i, 0.5f);
            for (size_t i = 0; i < h_sstate0.size(); ++i) init_ss[s][i] = det_f32(0x8000ULL + s, i, 0.08f);
        }

        DeviceBuffer d_slots, d_cs_b, d_ss_b, d_out_b;
        REQUIRE_EQ(d_slots.allocate(e.drv, sizeof(slots)), ORBIQ_OK);
        REQUIRE_EQ(d_slots.copy_from_host(slots, sizeof(slots)), ORBIQ_OK);
        REQUIRE_EQ(d_cs_b.allocate(e.drv, static_cast<size_t>(B) * h_cstate0.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_ss_b.allocate(e.drv, static_cast<size_t>(B) * h_sstate0.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_out_b.allocate(e.drv, static_cast<size_t>(B) * v_dim * 4u), ORBIQ_OK);
        for (uint32_t s = 0; s < B; ++s) {
            REQUIRE_EQ(e.drv.memcpy_htod(d_cs_b.ptr() + static_cast<size_t>(s) * h_cstate0.size() * 4u,
                                         init_cs[s].data(), h_cstate0.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(e.drv.memcpy_htod(d_ss_b.ptr() + static_cast<size_t>(s) * h_sstate0.size() * 4u,
                                         init_ss[s].data(), h_sstate0.size() * 4u), ORBIQ_OK);
        }

        REQUIRE_EQ(e.ops.deltanet_step(d_qkv.ptr(), d_z.ptr(), d_a.ptr(), d_b.ptr(),
                                       d_cw.ptr(), d_cs_b.ptr(), d_alog.ptr(), d_dt.ptr(), d_nw.ptr(),
                                       d_ss_b.ptr(), d_out_b.ptr(), B, nullptr, cfg, d_slots.ptr()), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

        std::vector<float> out_b(static_cast<size_t>(B) * v_dim);
        std::vector<float> cs_b(static_cast<size_t>(B) * h_cstate0.size());
        std::vector<float> ss_b(static_cast<size_t>(B) * h_sstate0.size());
        REQUIRE_EQ(d_out_b.copy_to_host(out_b.data(), d_out_b.size()), ORBIQ_OK);
        REQUIRE_EQ(d_cs_b.copy_to_host(cs_b.data(), d_cs_b.size()), ORBIQ_OK);
        REQUIRE_EQ(d_ss_b.copy_to_host(ss_b.data(), d_ss_b.size()), ORBIQ_OK);

        // Compare every batch item b=0,1,2 against an independent single-step reference on its target slot `slots[b]`!
        DeviceBuffer d_cs_ref, d_ss_ref, d_out_ref;
        REQUIRE_EQ(d_cs_ref.allocate(e.drv, h_cstate0.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_ss_ref.allocate(e.drv, h_sstate0.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_out_ref.allocate(e.drv, v_dim * 4u), ORBIQ_OK);

        for (uint32_t bi = 0; bi < B; ++bi) {
            const uint32_t sl = static_cast<uint32_t>(slots[bi]);
            REQUIRE_EQ(d_cs_ref.copy_from_host(init_cs[sl].data(), d_cs_ref.size()), ORBIQ_OK);
            REQUIRE_EQ(d_ss_ref.copy_from_host(init_ss[sl].data(), d_ss_ref.size()), ORBIQ_OK);
            REQUIRE_EQ(e.ops.deltanet_step(
                d_qkv.ptr() + static_cast<size_t>(bi) * conv_dim * 4u,
                d_z.ptr()   + static_cast<size_t>(bi) * v_dim * 4u,
                d_a.ptr()   + static_cast<size_t>(bi) * cfg.n_v * 4u,
                d_b.ptr()   + static_cast<size_t>(bi) * cfg.n_v * 4u,
                d_cw.ptr(), d_cs_ref.ptr(), d_alog.ptr(), d_dt.ptr(), d_nw.ptr(),
                d_ss_ref.ptr(), d_out_ref.ptr(), 1u, nullptr, cfg), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

            std::vector<float> ref_o(v_dim), ref_c(h_cstate0.size()), ref_s(h_sstate0.size());
            REQUIRE_EQ(d_out_ref.copy_to_host(ref_o.data(), d_out_ref.size()), ORBIQ_OK);
            REQUIRE_EQ(d_cs_ref.copy_to_host(ref_c.data(), d_cs_ref.size()), ORBIQ_OK);
            REQUIRE_EQ(d_ss_ref.copy_to_host(ref_s.data(), d_ss_ref.size()), ORBIQ_OK);

            std::vector<float> got_o(out_b.begin() + static_cast<size_t>(bi) * v_dim,
                                     out_b.begin() + static_cast<size_t>(bi + 1u) * v_dim);
            std::vector<float> got_c(cs_b.begin() + static_cast<size_t>(sl) * h_cstate0.size(),
                                     cs_b.begin() + static_cast<size_t>(sl + 1u) * h_cstate0.size());
            std::vector<float> got_s(ss_b.begin() + static_cast<size_t>(sl) * h_sstate0.size(),
                                     ss_b.begin() + static_cast<size_t>(sl + 1u) * h_sstate0.size());
            EXPECT_LE(max_abs_diff(got_o, ref_o), 1e-5);
            EXPECT_LE(max_abs_diff(got_c, ref_c), 1e-5);
            EXPECT_LE(max_abs_diff(got_s, ref_s), 1e-5);
        }
    }
}

void naive_attn_ref(
    const std::vector<float>& qg,
    const std::vector<float>& k_in,
    const std::vector<float>& v_in,
    const std::vector<float>* q_nw,
    const std::vector<float>* k_nw,
    uint32_t seq_len,
    const AttentionConfig& cfg,
    std::vector<float>& out_ref
) {
    const uint32_t n_q = cfg.n_q, n_kv = cfg.n_kv, D = cfg.head_dim;
    const uint32_t rot_dim = static_cast<uint32_t>(std::lround(static_cast<double>(D) * cfg.partial_rope)) & ~1u;
    const uint32_t half_r = rot_dim / 2u;
    const uint32_t q_stride = (cfg.q_row_stride > 0u)
        ? cfg.q_row_stride
        : (n_q * D * (cfg.gate_mode == AttnGateMode::None ? 1u : 2u));
    const uint32_t kv_stride = (cfg.kv_row_stride > 0u) ? cfg.kv_row_stride : (n_kv * D);

    std::vector<float> q_rot(static_cast<size_t>(seq_len) * n_q * D);
    std::vector<float> k_rot(static_cast<size_t>(seq_len) * n_kv * D);
    std::vector<float> v_all(static_cast<size_t>(seq_len) * n_kv * D);

    auto norm_and_rope = [&](std::vector<float>& vec, const std::vector<float>* nw, uint32_t pos) {
        if (nw) {
            double sq = 0.0;
            for (uint32_t d = 0; d < D; ++d) sq += static_cast<double>(vec[d]) * vec[d];
            const double inv = 1.0 / std::sqrt(sq / D + cfg.eps);
            for (uint32_t d = 0; d < D; ++d) {
                const double w = (*nw)[d] + (cfg.zero_centered_qknorm ? 1.0 : 0.0);
                vec[d] = static_cast<float>(vec[d] * inv * w);
            }
        }
        for (uint32_t i = 0; i < half_r; ++i) {
            const double freq = std::pow(static_cast<double>(cfg.rope_theta), -static_cast<double>(2u * i) / rot_dim);
            const double ang  = static_cast<double>(pos) * freq;
            const double sn = std::sin(ang), cs = std::cos(ang);
            const uint32_t i0 = cfg.rotary_interleaved ? (2u * i) : i;
            const uint32_t i1 = cfg.rotary_interleaved ? (2u * i + 1u) : (i + half_r);
            const double a = vec[i0], b = vec[i1];
            vec[i0] = static_cast<float>(a * cs - b * sn);
            vec[i1] = static_cast<float>(a * sn + b * cs);
        }
    };

    std::vector<float> tmp(D);
    for (uint32_t t = 0; t < seq_len; ++t) {
        for (uint32_t h = 0; h < n_q; ++h) {
            const size_t q_off = (cfg.gate_mode == AttnGateMode::InterleavedPerHead)
                ? (static_cast<size_t>(t) * q_stride + static_cast<size_t>(h) * 2u * D)
                : (static_cast<size_t>(t) * q_stride + static_cast<size_t>(h) * D);
            for (uint32_t d = 0; d < D; ++d) tmp[d] = qg[q_off + d];
            norm_and_rope(tmp, q_nw, t);
            std::memcpy(q_rot.data() + (static_cast<size_t>(t) * n_q + h) * D, tmp.data(), D * 4u);
        }
        for (uint32_t h = 0; h < n_kv; ++h) {
            const size_t kv_off = static_cast<size_t>(t) * kv_stride + static_cast<size_t>(h) * D;
            for (uint32_t d = 0; d < D; ++d) tmp[d] = k_in[kv_off + d];
            norm_and_rope(tmp, k_nw, t);
            std::memcpy(k_rot.data() + (static_cast<size_t>(t) * n_kv + h) * D, tmp.data(), D * 4u);
            std::memcpy(v_all.data() + (static_cast<size_t>(t) * n_kv + h) * D, v_in.data() + kv_off, D * 4u);
        }
    }

    out_ref.assign(static_cast<size_t>(seq_len) * n_q * D, 0.0f);
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    for (uint32_t t = 0; t < seq_len; ++t) {
        for (uint32_t hq = 0; hq < n_q; ++hq) {
            const uint32_t hk = hq / (n_q / n_kv);
            const float* qr = q_rot.data() + (static_cast<size_t>(t) * n_q + hq) * D;
            std::vector<double> scores(t + 1u);
            double mx = -1e30;
            for (uint32_t s = 0; s <= t; ++s) {
                const float* kr = k_rot.data() + (static_cast<size_t>(s) * n_kv + hk) * D;
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) dot += static_cast<double>(qr[d]) * kr[d];
                scores[s] = dot * scale;
                mx = std::max(mx, scores[s]);
            }
            double lsum = 0.0;
            for (uint32_t s = 0; s <= t; ++s) {
                scores[s] = std::exp(scores[s] - mx);
                lsum += scores[s];
            }
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t s = 0; s <= t; ++s) {
                    acc += scores[s] * v_all[(static_cast<size_t>(s) * n_kv + hk) * D + d];
                }
                double val = acc / lsum;
                if (cfg.gate_mode != AttnGateMode::None) {
                    const size_t g_off = (cfg.gate_mode == AttnGateMode::InterleavedPerHead)
                        ? (static_cast<size_t>(t) * q_stride + static_cast<size_t>(hq) * 2u * D + D + d)
                        : (static_cast<size_t>(t) * q_stride + static_cast<size_t>(n_q + hq) * D + d);
                    const double gv = 1.0 / (1.0 + std::exp(-static_cast<double>(qg[g_off])));
                    val *= gv;
                }
                out_ref[(static_cast<size_t>(t) * n_q + hq) * D + d] = static_cast<float>(val);
            }
        }
    }
}

ORBIQ_TEST(CudaOps, AttentionPrefillPagedDecodeAndMoveSemantics) {
    auto& e = env();
    AttentionConfig cfg{};
    cfg.head_dim = 256u;
    cfg.n_q = 16u;
    cfg.n_kv = 2u;
    cfg.page_size = 16u;
    cfg.partial_rope = 0.25f;
    cfg.rope_theta = 1e7f;
    cfg.eps = 1e-6f;
    cfg.gate_mode = AttnGateMode::InterleavedPerHead;
    cfg.rotary_interleaved = false;
    cfg.zero_centered_qknorm = true;
    cfg.qknorm_w_is_f32 = true;

    const uint32_t T_total = 70u;
    const uint32_t q_stride  = cfg.n_q * cfg.head_dim * 2u;
    const uint32_t kv_stride = cfg.n_kv * cfg.head_dim;

    std::vector<float> h_qg(static_cast<size_t>(T_total) * q_stride);
    std::vector<float> h_k(static_cast<size_t>(T_total) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(T_total) * kv_stride);
    std::vector<float> h_qnw(cfg.head_dim), h_knw(cfg.head_dim);

    for (size_t i = 0; i < h_qg.size(); ++i)  h_qg[i]  = det_f32(0x2001ULL, i, 0.9f);
    for (size_t i = 0; i < h_k.size(); ++i)   h_k[i]   = det_f32(0x2002ULL, i, 0.9f);
    for (size_t i = 0; i < h_v.size(); ++i)   h_v[i]   = det_f32(0x2003ULL, i, 0.9f);
    for (uint32_t i = 0; i < cfg.head_dim; ++i) {
        h_qnw[i] = det_f32(0x2004ULL, i, 0.2f);
        h_knw[i] = det_f32(0x2005ULL, i, 0.2f);
    }

    std::vector<float> ref_all;
    naive_attn_ref(h_qg, h_k, h_v, &h_qnw, &h_knw, T_total, cfg, ref_all);

    const uint32_t num_pages = 16u;
    const uint32_t max_pages_per_seq = 8u;
    const int32_t bt_seq0[8] = {5, 2, 7, 1, 4, 0, 6, 3};

    DeviceBuffer d_qg, d_k, d_v, d_qnw, d_knw, d_kv_pages, d_bt, d_out;
    REQUIRE_EQ(d_qg.allocate(e.drv, h_qg.size() * 4u), ORBIQ_OK);   REQUIRE_EQ(d_qg.copy_from_host(h_qg.data(), d_qg.size()), ORBIQ_OK);
    REQUIRE_EQ(d_k.allocate(e.drv, h_k.size() * 4u), ORBIQ_OK);     REQUIRE_EQ(d_k.copy_from_host(h_k.data(), d_k.size()), ORBIQ_OK);
    REQUIRE_EQ(d_v.allocate(e.drv, h_v.size() * 4u), ORBIQ_OK);     REQUIRE_EQ(d_v.copy_from_host(h_v.data(), d_v.size()), ORBIQ_OK);
    REQUIRE_EQ(d_qnw.allocate(e.drv, h_qnw.size() * 4u), ORBIQ_OK); REQUIRE_EQ(d_qnw.copy_from_host(h_qnw.data(), d_qnw.size()), ORBIQ_OK);
    REQUIRE_EQ(d_knw.allocate(e.drv, h_knw.size() * 4u), ORBIQ_OK); REQUIRE_EQ(d_knw.copy_from_host(h_knw.data(), d_knw.size()), ORBIQ_OK);
    REQUIRE_EQ(d_kv_pages.allocate(e.drv, static_cast<size_t>(num_pages) * 2u * cfg.n_kv * cfg.page_size * cfg.head_dim * 2u), ORBIQ_OK);
    d_kv_pages.zero();
    REQUIRE_EQ(d_bt.allocate(e.drv, sizeof(bt_seq0)), ORBIQ_OK);    REQUIRE_EQ(d_bt.copy_from_host(bt_seq0, sizeof(bt_seq0)), ORBIQ_OK);
    REQUIRE_EQ(d_out.allocate(e.drv, static_cast<size_t>(T_total) * cfg.n_q * cfg.head_dim * 4u), ORBIQ_OK);

    const uint32_t T_pf = 64u;
    REQUIRE_EQ(e.ops.causal_flash_attn_prefill(
        d_qg.ptr(), d_k.ptr(), d_v.ptr(), d_qnw.ptr(), d_knw.ptr(),
        d_kv_pages.ptr(), d_bt.ptr(), 0u, T_pf, d_out.ptr(), nullptr, cfg), ORBIQ_OK);
    REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

    std::vector<float> gout_pf(static_cast<size_t>(T_pf) * cfg.n_q * cfg.head_dim);
    REQUIRE_EQ(e.drv.memcpy_dtoh(gout_pf.data(), d_out.ptr(), gout_pf.size() * 4u), ORBIQ_OK);
    std::vector<float> ref_pf(ref_all.begin(), ref_all.begin() + gout_pf.size());
    EXPECT_LE(max_abs_diff(gout_pf, ref_pf), 5e-4);

    DeviceBuffer d_sl;
    REQUIRE_EQ(d_sl.allocate(e.drv, 4u), ORBIQ_OK);
    for (uint32_t t = T_pf; t < T_total; ++t) {
        int32_t sl = static_cast<int32_t>(t + 1u);
        REQUIRE_EQ(d_sl.copy_from_host(&sl, 4u), ORBIQ_OK);
        REQUIRE_EQ(e.ops.paged_gqa_decode(
            d_qg.ptr() + static_cast<size_t>(t) * q_stride * 4u,
            d_k.ptr()  + static_cast<size_t>(t) * kv_stride * 4u,
            d_v.ptr()  + static_cast<size_t>(t) * kv_stride * 4u,
            d_qnw.ptr(), d_knw.ptr(),
            d_kv_pages.ptr(), d_bt.ptr(), max_pages_per_seq, d_sl.ptr(),
            d_out.ptr() + static_cast<size_t>(t) * cfg.n_q * cfg.head_dim * 4u,
            1u, nullptr, cfg), ORBIQ_OK);
    }
    REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

    std::vector<float> gout_dec(static_cast<size_t>(T_total - T_pf) * cfg.n_q * cfg.head_dim);
    REQUIRE_EQ(e.drv.memcpy_dtoh(gout_dec.data(),
                                 d_out.ptr() + static_cast<size_t>(T_pf) * cfg.n_q * cfg.head_dim * 4u,
                                 gout_dec.size() * 4u), ORBIQ_OK);
    std::vector<float> ref_dec(ref_all.begin() + static_cast<size_t>(T_pf) * cfg.n_q * cfg.head_dim, ref_all.end());
    EXPECT_LE(max_abs_diff(gout_dec, ref_dec), 5e-4);

    // Batched Paged GQA Decode (B=2)
    {
        const uint32_t T1_pf = 16u;
        const int32_t bt_batch[16] = {
            5, 2, 7, 1, 4, 0, 6, 3,
            8, 9, 10, 11, 12, 13, 14, 15
        };
        DeviceBuffer d_bt2, d_sl2, d_qg2, d_k2, d_v2, d_out2, d_out_s1pf;
        REQUIRE_EQ(d_bt2.allocate(e.drv, sizeof(bt_batch)), ORBIQ_OK);
        REQUIRE_EQ(d_bt2.copy_from_host(bt_batch, sizeof(bt_batch)), ORBIQ_OK);
        REQUIRE_EQ(d_out_s1pf.allocate(e.drv, static_cast<size_t>(T1_pf) * cfg.n_q * cfg.head_dim * 4u), ORBIQ_OK);
        REQUIRE_EQ(e.ops.causal_flash_attn_prefill(
            d_qg.ptr(), d_k.ptr(), d_v.ptr(), d_qnw.ptr(), d_knw.ptr(),
            d_kv_pages.ptr(), d_bt2.ptr() + 8u * 4u, 0u, T1_pf, d_out_s1pf.ptr(), nullptr, cfg), ORBIQ_OK);

        std::vector<float> b_qg(2u * q_stride), b_k(2u * kv_stride), b_v(2u * kv_stride);
        std::memcpy(b_qg.data(),            h_qg.data() + 69u * q_stride,  q_stride * 4u);
        std::memcpy(b_qg.data() + q_stride, h_qg.data() + 16u * q_stride,  q_stride * 4u);
        std::memcpy(b_k.data(),             h_k.data()  + 69u * kv_stride, kv_stride * 4u);
        std::memcpy(b_k.data() + kv_stride, h_k.data()  + 16u * kv_stride, kv_stride * 4u);
        std::memcpy(b_v.data(),             h_v.data()  + 69u * kv_stride, kv_stride * 4u);
        std::memcpy(b_v.data() + kv_stride, h_v.data()  + 16u * kv_stride, kv_stride * 4u);
        const int32_t sl2[2] = {70, 17};

        REQUIRE_EQ(d_qg2.allocate(e.drv, b_qg.size() * 4u), ORBIQ_OK); REQUIRE_EQ(d_qg2.copy_from_host(b_qg.data(), d_qg2.size()), ORBIQ_OK);
        REQUIRE_EQ(d_k2.allocate(e.drv, b_k.size() * 4u), ORBIQ_OK);   REQUIRE_EQ(d_k2.copy_from_host(b_k.data(), d_k2.size()), ORBIQ_OK);
        REQUIRE_EQ(d_v2.allocate(e.drv, b_v.size() * 4u), ORBIQ_OK);   REQUIRE_EQ(d_v2.copy_from_host(b_v.data(), d_v2.size()), ORBIQ_OK);
        REQUIRE_EQ(d_sl2.allocate(e.drv, sizeof(sl2)), ORBIQ_OK);      REQUIRE_EQ(d_sl2.copy_from_host(sl2, sizeof(sl2)), ORBIQ_OK);
        REQUIRE_EQ(d_out2.allocate(e.drv, 2u * cfg.n_q * cfg.head_dim * 4u), ORBIQ_OK);

        REQUIRE_EQ(e.ops.paged_gqa_decode(
            d_qg2.ptr(), d_k2.ptr(), d_v2.ptr(), d_qnw.ptr(), d_knw.ptr(),
            d_kv_pages.ptr(), d_bt2.ptr(), max_pages_per_seq, d_sl2.ptr(),
            d_out2.ptr(), 2u, nullptr, cfg), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

        std::vector<float> gout2(2u * cfg.n_q * cfg.head_dim);
        REQUIRE_EQ(d_out2.copy_to_host(gout2.data(), d_out2.size()), ORBIQ_OK);
        const size_t row_el = cfg.n_q * cfg.head_dim;
        EXPECT_LE(max_abs_diff(std::vector<float>(gout2.begin(), gout2.begin() + row_el),
                               std::vector<float>(ref_all.begin() + 69u * row_el, ref_all.begin() + 70u * row_el)), 5e-4);
        EXPECT_LE(max_abs_diff(std::vector<float>(gout2.begin() + row_el, gout2.end()),
                               std::vector<float>(ref_all.begin() + 16u * row_el, ref_all.begin() + 17u * row_el)), 5e-4);
    }

    // MTP Planar-gate + Interleaved-RoPE
    {
        AttentionConfig mtp = cfg;
        mtp.gate_mode = AttnGateMode::Planar;
        mtp.rotary_interleaved = true;
        mtp.q_row_stride = (2u * mtp.n_q + 2u * mtp.n_kv) * mtp.head_dim;
        mtp.kv_row_stride = mtp.q_row_stride;

        const uint32_t Tm = 20u;
        std::vector<float> h_wqkv(static_cast<size_t>(Tm) * mtp.q_row_stride);
        for (size_t i = 0; i < h_wqkv.size(); ++i) h_wqkv[i] = det_f32(0x3001ULL, i, 0.6f);

        const size_t k_off_el = 2u * mtp.n_q * mtp.head_dim;
        const size_t v_off_el = k_off_el + mtp.n_kv * mtp.head_dim;
        std::vector<float> hk_view(h_wqkv.begin() + k_off_el, h_wqkv.end());
        std::vector<float> hv_view(h_wqkv.begin() + v_off_el, h_wqkv.end());
        std::vector<float> ref_mtp;
        naive_attn_ref(h_wqkv, hk_view, hv_view, nullptr, nullptr, Tm, mtp, ref_mtp);

        DeviceBuffer d_wqkv, d_out_m;
        REQUIRE_EQ(d_wqkv.allocate(e.drv, h_wqkv.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_wqkv.copy_from_host(h_wqkv.data(), d_wqkv.size()), ORBIQ_OK);
        REQUIRE_EQ(d_out_m.allocate(e.drv, static_cast<size_t>(Tm) * mtp.n_q * mtp.head_dim * 4u), ORBIQ_OK);
        d_kv_pages.zero();

        REQUIRE_EQ(e.ops.causal_flash_attn_prefill(
            d_wqkv.ptr(), d_wqkv.ptr() + k_off_el * 4u, d_wqkv.ptr() + v_off_el * 4u,
            0ULL, 0ULL, d_kv_pages.ptr(), d_bt.ptr(), 0u, Tm, d_out_m.ptr(), nullptr, mtp), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

        std::vector<float> gm(ref_mtp.size());
        REQUIRE_EQ(d_out_m.copy_to_host(gm.data(), d_out_m.size()), ORBIQ_OK);
        EXPECT_LE(max_abs_diff(gm, ref_mtp), 5e-4);
    }

    // Move semantics check on a fresh local dispatcher
    {
        CudaOpsDispatcher local_ops;
        std::string err;
        REQUIRE_EQ(local_ops.init(e.drv, e.reg, &err), ORBIQ_OK);
        CudaOpsDispatcher moved_ops(std::move(local_ops));
        EXPECT_FALSE(local_ops.is_ready());
        EXPECT_EQ(local_ops.workspace_bytes(), 0u);
        EXPECT_TRUE(moved_ops.is_ready());
        EXPECT_GT(moved_ops.workspace_bytes(), 0u);
        CudaOpsDispatcher moved_ops2;
        moved_ops2 = std::move(moved_ops);
        EXPECT_FALSE(moved_ops.is_ready());
        EXPECT_EQ(moved_ops.workspace_bytes(), 0u);
        EXPECT_TRUE(moved_ops2.is_ready());
        EXPECT_GT(moved_ops2.workspace_bytes(), 0u);
    }
}

void naive_deltanet_ref(
    const std::vector<float>& qkv_in,
    const std::vector<float>& z_in,
    const std::vector<float>& a_in,
    const std::vector<float>& b_in,
    const std::vector<float>& conv_w,
    const std::vector<float>& a_log,
    const std::vector<float>& dt_bias,
    const std::vector<float>& norm_w,
    uint32_t T,
    const DeltaNetConfig& cfg,
    std::vector<float>& conv_state_io,
    std::vector<float>& ssm_state_io,
    std::vector<float>& out_ref
) {
    const uint32_t nk = cfg.n_k, nv = cfg.n_v, D = cfg.head_dim;
    const uint32_t conv_dim = (2u * nk + nv) * D;
    const uint32_t v_dim = nv * D;
    const uint32_t rep = nv / nk;
    out_ref.assign(static_cast<size_t>(T) * v_dim, 0.0f);

    std::vector<double> cs(conv_state_io.begin(), conv_state_io.end());
    std::vector<double> ss(ssm_state_io.begin(), ssm_state_io.end());
    std::vector<double> conv_y(conv_dim);

    for (uint32_t t = 0; t < T; ++t) {
        const float* x_t = qkv_in.data() + static_cast<size_t>(t) * conv_dim;
        for (uint32_t c = 0; c < conv_dim; ++c) {
            const double s0 = cs[static_cast<size_t>(c) * 3u + 0u];
            const double s1 = cs[static_cast<size_t>(c) * 3u + 1u];
            const double s2 = cs[static_cast<size_t>(c) * 3u + 2u];
            const double s3 = static_cast<double>(x_t[c]);
            const double raw = s0 * conv_w[c * 4u + 0u] + s1 * conv_w[c * 4u + 1u]
                             + s2 * conv_w[c * 4u + 2u] + s3 * conv_w[c * 4u + 3u];
            conv_y[c] = raw / (1.0 + std::exp(-raw));
            cs[static_cast<size_t>(c) * 3u + 0u] = s1;
            cs[static_cast<size_t>(c) * 3u + 1u] = s2;
            cs[static_cast<size_t>(c) * 3u + 2u] = s3;
        }
        for (uint32_t hv = 0; hv < nv; ++hv) {
            const uint32_t hk = hv / rep;
            const double* qp = conv_y.data() + static_cast<size_t>(hk) * D;
            const double* kp = conv_y.data() + static_cast<size_t>(nk + hk) * D;
            const double* vp = conv_y.data() + static_cast<size_t>(2u * nk + hv) * D;

            double nq = 0.0, nk2 = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                nq  += qp[d] * qp[d];
                nk2 += kp[d] * kp[d];
            }
            const double inv_q = 1.0 / (std::sqrt(nq + 1e-6) * std::sqrt(static_cast<double>(D)));
            const double inv_k = 1.0 / std::sqrt(nk2 + 1e-6);

            const double av = static_cast<double>(a_in[static_cast<size_t>(t) * nv + hv]) + dt_bias[hv];
            const double sp = (av > 20.0) ? av : std::log1p(std::exp(av));
            const double alpha = std::exp(-std::exp(static_cast<double>(a_log[hv])) * sp);
            const double beta  = 1.0 / (1.0 + std::exp(-static_cast<double>(b_in[static_cast<size_t>(t) * nv + hv])));

            double* S = ss.data() + static_cast<size_t>(hv) * D * D;
            std::vector<double> yv(D, 0.0);
            for (uint32_t j = 0; j < D; ++j) {
                double pred = 0.0;
                for (uint32_t c = 0; c < D; ++c) pred += S[static_cast<size_t>(c) * D + j] * (kp[c] * inv_k);
                const double delta = beta * (vp[j] - alpha * pred);
                double yj = 0.0;
                for (uint32_t c = 0; c < D; ++c) {
                    const double val = alpha * S[static_cast<size_t>(c) * D + j] + delta * (kp[c] * inv_k);
                    S[static_cast<size_t>(c) * D + j] = val;
                    yj += val * (qp[c] * inv_q);
                }
                yv[j] = yj;
            }
            double sqy = 0.0;
            for (uint32_t j = 0; j < D; ++j) sqy += yv[j] * yv[j];
            const double inv_rms = 1.0 / std::sqrt(sqy / D + cfg.eps);
            const size_t ooff = (static_cast<size_t>(t) * nv + hv) * D;
            for (uint32_t j = 0; j < D; ++j) {
                const double zv = static_cast<double>(z_in[ooff + j]);
                const double silu_z = zv / (1.0 + std::exp(-zv));
                out_ref[ooff + j] = static_cast<float>(yv[j] * inv_rms * norm_w[j] * silu_z);
            }
        }
    }
    for (size_t i = 0; i < cs.size(); ++i) conv_state_io[i] = static_cast<float>(cs[i]);
    for (size_t i = 0; i < ss.size(); ++i) ssm_state_io[i]  = static_cast<float>(ss[i]);
}

ORBIQ_TEST(CudaOps, SplitKGqaAndDeltaNetEdgeLengthsZeroLeak) {
    auto& e = env();
    const uint64_t base_live = e.drv.live_alloc_bytes();

    {
        // 1. Split-K Paged GQA Decode parity vs CPU ref AND non-Split-K kernel across edge seq_lens
        AttentionConfig cfg{};
        cfg.head_dim = 256u;
        cfg.n_q      = 16u;
        cfg.n_kv     = 2u;
        cfg.page_size = 16u;
        cfg.partial_rope = 0.25f;
        cfg.rope_theta   = 1e7f;
        cfg.eps          = 1e-6f;
        cfg.gate_mode    = AttnGateMode::InterleavedPerHead;
        cfg.rotary_interleaved = false;
        cfg.zero_centered_qknorm = true;
        cfg.qknorm_w_is_f32 = true;

        const uint32_t max_len = 512u;
        const uint32_t q_stride = 2u * cfg.n_q * cfg.head_dim;
        const uint32_t kv_stride = cfg.n_kv * cfg.head_dim;
        const uint32_t num_pages = 32u;

        std::vector<float> h_qg(static_cast<size_t>(max_len) * q_stride);
        std::vector<float> h_k(static_cast<size_t>(max_len) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(max_len) * kv_stride);
        std::vector<float> h_qnw(cfg.head_dim), h_knw(cfg.head_dim);
        for (size_t i = 0; i < h_qg.size(); ++i) h_qg[i] = det_f32(0x2101ULL, i, 0.7f);
        for (size_t i = 0; i < h_k.size(); ++i)  h_k[i]  = det_f32(0x2102ULL, i, 0.7f);
        for (size_t i = 0; i < h_v.size(); ++i)  h_v[i]  = det_f32(0x2103ULL, i, 0.7f);
        for (uint32_t i = 0; i < cfg.head_dim; ++i) {
            h_qnw[i] = det_f32(0x2104ULL, i, 0.1f);
            h_knw[i] = det_f32(0x2105ULL, i, 0.1f);
        }
        std::vector<float> ref_all;
        naive_attn_ref(h_qg, h_k, h_v, &h_qnw, &h_knw, max_len, cfg, ref_all);

        std::vector<int32_t> bt(num_pages);
        for (uint32_t i = 0; i < num_pages; ++i) bt[i] = static_cast<int32_t>((i * 7u + 3u) % num_pages);

        DeviceBuffer d_qg, d_k, d_v, d_qnw, d_knw, d_kv_pages, d_bt, d_sl, d_out, d_out_pf;
        REQUIRE_EQ(d_qg.allocate(e.drv, h_qg.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_k.allocate(e.drv, h_k.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_v.allocate(e.drv, h_v.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_qnw.allocate(e.drv, h_qnw.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_knw.allocate(e.drv, h_knw.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_kv_pages.allocate(e.drv, static_cast<size_t>(num_pages) * 2u * cfg.n_kv * cfg.page_size * cfg.head_dim * 2u), ORBIQ_OK);
        REQUIRE_EQ(d_bt.allocate(e.drv, bt.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_sl.allocate(e.drv, 4u), ORBIQ_OK);
        REQUIRE_EQ(d_out.allocate(e.drv, static_cast<size_t>(cfg.n_q) * cfg.head_dim * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_out_pf.allocate(e.drv, static_cast<size_t>(max_len) * cfg.n_q * cfg.head_dim * 4u), ORBIQ_OK);

        REQUIRE_EQ(d_qg.copy_from_host(h_qg.data(), d_qg.size()), ORBIQ_OK);
        REQUIRE_EQ(d_k.copy_from_host(h_k.data(), d_k.size()), ORBIQ_OK);
        REQUIRE_EQ(d_v.copy_from_host(h_v.data(), d_v.size()), ORBIQ_OK);
        REQUIRE_EQ(d_qnw.copy_from_host(h_qnw.data(), d_qnw.size()), ORBIQ_OK);
        REQUIRE_EQ(d_knw.copy_from_host(h_knw.data(), d_knw.size()), ORBIQ_OK);
        d_kv_pages.zero();
        REQUIRE_EQ(d_bt.copy_from_host(bt.data(), d_bt.size()), ORBIQ_OK);

        // Populate prefix KV pages [0..max_len-1) via vectorized prefill
        REQUIRE_EQ(e.ops.causal_flash_attn_prefill(
            d_qg.ptr(), d_k.ptr(), d_v.ptr(), d_qnw.ptr(), d_knw.ptr(),
            d_kv_pages.ptr(), d_bt.ptr(), 0u, max_len, d_out_pf.ptr(), nullptr, cfg), ORBIQ_OK);
        REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

        std::vector<float> gpf(ref_all.size());
        REQUIRE_EQ(d_out_pf.copy_to_host(gpf.data(), d_out_pf.size()), ORBIQ_OK);
        EXPECT_LE(max_abs_diff(gpf, ref_all), 5e-4);

        const uint32_t edge_lens[] = {1u, 15u, 16u, 17u, 64u, 256u, 512u};
        const size_t row_el = static_cast<size_t>(cfg.n_q) * cfg.head_dim;
        for (uint32_t sl : edge_lens) {
            const uint32_t t = sl - 1u;
            const int32_t sl_i = static_cast<int32_t>(sl);
            REQUIRE_EQ(d_sl.copy_from_host(&sl_i, 4u), ORBIQ_OK);
            REQUIRE_EQ(e.ops.paged_gqa_decode(
                d_qg.ptr() + static_cast<size_t>(t) * q_stride * 4u,
                d_k.ptr()  + static_cast<size_t>(t) * kv_stride * 4u,
                d_v.ptr()  + static_cast<size_t>(t) * kv_stride * 4u,
                d_qnw.ptr(), d_knw.ptr(),
                d_kv_pages.ptr(), d_bt.ptr(), num_pages, d_sl.ptr(),
                d_out.ptr(), 1u, nullptr, cfg), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

            std::vector<float> g_sk(row_el);
            REQUIRE_EQ(d_out.copy_to_host(g_sk.data(), d_out.size()), ORBIQ_OK);
            std::vector<float> ref_row(ref_all.begin() + static_cast<size_t>(t) * row_el,
                                       ref_all.begin() + static_cast<size_t>(t + 1u) * row_el);
            EXPECT_LE(max_abs_diff(g_sk, ref_row), 5e-4);
        }

        // 1b. Multi-batch Split-K (batch=3 -> n_splits=2) AND batch=5 (n_splits=1 fallback) parity vs naive_attn_ref
        for (uint32_t B_multi : {3u, 5u}) {
            const uint32_t sls_pool[5] = {511u, 64u, 256u, 17u, 128u};
            std::vector<int32_t> h_bt_m(static_cast<size_t>(B_multi) * num_pages);
            std::vector<int32_t> h_sl_m(B_multi);
            std::vector<float> h_qg_m(static_cast<size_t>(B_multi) * q_stride);
            std::vector<float> h_k_m(static_cast<size_t>(B_multi) * kv_stride);
            std::vector<float> h_v_m(static_cast<size_t>(B_multi) * kv_stride);
            for (uint32_t b = 0; b < B_multi; ++b) {
                const uint32_t sl = sls_pool[b];
                h_sl_m[b] = static_cast<int32_t>(sl);
                const uint32_t t = sl - 1u;
                std::memcpy(h_qg_m.data() + static_cast<size_t>(b) * q_stride,
                            h_qg.data() + static_cast<size_t>(t) * q_stride, q_stride * 4u);
                std::memcpy(h_k_m.data() + static_cast<size_t>(b) * kv_stride,
                            h_k.data() + static_cast<size_t>(t) * kv_stride, kv_stride * 4u);
                std::memcpy(h_v_m.data() + static_cast<size_t>(b) * kv_stride,
                            h_v.data() + static_cast<size_t>(t) * kv_stride, kv_stride * 4u);
                for (uint32_t p = 0; p < num_pages; ++p) h_bt_m[static_cast<size_t>(b) * num_pages + p] = bt[p];
            }
            DeviceBuffer d_qgm, d_km, d_vm, d_btm, d_slm, d_om;
            REQUIRE_EQ(d_qgm.allocate(e.drv, h_qg_m.size() * 4u), ORBIQ_OK); REQUIRE_EQ(d_qgm.copy_from_host(h_qg_m.data(), d_qgm.size()), ORBIQ_OK);
            REQUIRE_EQ(d_km.allocate(e.drv, h_k_m.size() * 4u), ORBIQ_OK);   REQUIRE_EQ(d_km.copy_from_host(h_k_m.data(), d_km.size()), ORBIQ_OK);
            REQUIRE_EQ(d_vm.allocate(e.drv, h_v_m.size() * 4u), ORBIQ_OK);   REQUIRE_EQ(d_vm.copy_from_host(h_v_m.data(), d_vm.size()), ORBIQ_OK);
            REQUIRE_EQ(d_btm.allocate(e.drv, h_bt_m.size() * 4u), ORBIQ_OK); REQUIRE_EQ(d_btm.copy_from_host(h_bt_m.data(), d_btm.size()), ORBIQ_OK);
            REQUIRE_EQ(d_slm.allocate(e.drv, h_sl_m.size() * 4u), ORBIQ_OK); REQUIRE_EQ(d_slm.copy_from_host(h_sl_m.data(), d_slm.size()), ORBIQ_OK);
            REQUIRE_EQ(d_om.allocate(e.drv, static_cast<size_t>(B_multi) * row_el * 4u), ORBIQ_OK);

            REQUIRE_EQ(e.ops.paged_gqa_decode(
                d_qgm.ptr(), d_km.ptr(), d_vm.ptr(), d_qnw.ptr(), d_knw.ptr(),
                d_kv_pages.ptr(), d_btm.ptr(), num_pages, d_slm.ptr(),
                d_om.ptr(), B_multi, nullptr, cfg), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

            std::vector<float> gm(static_cast<size_t>(B_multi) * row_el);
            REQUIRE_EQ(d_om.copy_to_host(gm.data(), gm.size() * 4u), ORBIQ_OK);
            for (uint32_t b = 0; b < B_multi; ++b) {
                const uint32_t t = static_cast<uint32_t>(h_sl_m[b]) - 1u;
                std::vector<float> g_row(gm.begin() + static_cast<size_t>(b) * row_el,
                                         gm.begin() + static_cast<size_t>(b + 1u) * row_el);
                std::vector<float> ref_row(ref_all.begin() + static_cast<size_t>(t) * row_el,
                                           ref_all.begin() + static_cast<size_t>(t + 1u) * row_el);
                EXPECT_LE(max_abs_diff(g_row, ref_row), 5e-4);
            }
        }

        // 1c. MTP Split-K path: gate_mode = Planar + rotary_interleaved = true at seq_len = 256
        {
            AttentionConfig mtp = cfg;
            mtp.gate_mode = AttnGateMode::Planar;
            mtp.rotary_interleaved = true;
            mtp.q_row_stride  = (2u * mtp.n_q + 2u * mtp.n_kv) * mtp.head_dim;
            mtp.kv_row_stride = mtp.q_row_stride;

            const uint32_t Tm = 256u;
            std::vector<float> h_wqkv(static_cast<size_t>(Tm) * mtp.q_row_stride);
            for (size_t i = 0; i < h_wqkv.size(); ++i) h_wqkv[i] = det_f32(0x3099ULL, i, 0.5f);
            const size_t k_off_el = 2u * mtp.n_q * mtp.head_dim;
            const size_t v_off_el = k_off_el + mtp.n_kv * mtp.head_dim;
            std::vector<float> hk_view(h_wqkv.begin() + k_off_el, h_wqkv.end());
            std::vector<float> hv_view(h_wqkv.begin() + v_off_el, h_wqkv.end());
            std::vector<float> ref_mtp;
            naive_attn_ref(h_wqkv, hk_view, hv_view, nullptr, nullptr, Tm, mtp, ref_mtp);

            DeviceBuffer d_wqkv, d_kv_m, d_out_m;
            REQUIRE_EQ(d_wqkv.allocate(e.drv, h_wqkv.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_wqkv.copy_from_host(h_wqkv.data(), d_wqkv.size()), ORBIQ_OK);
            REQUIRE_EQ(d_kv_m.allocate(e.drv, static_cast<size_t>(num_pages) * 2u * mtp.n_kv * mtp.page_size * mtp.head_dim * 2u), ORBIQ_OK);
            d_kv_m.zero();
            REQUIRE_EQ(d_out_m.allocate(e.drv, static_cast<size_t>(Tm) * row_el * 4u), ORBIQ_OK);

            REQUIRE_EQ(e.ops.causal_flash_attn_prefill(
                d_wqkv.ptr(), d_wqkv.ptr() + k_off_el * 4u, d_wqkv.ptr() + v_off_el * 4u,
                0ULL, 0ULL, d_kv_m.ptr(), d_bt.ptr(), 0u, Tm - 1u, d_out_m.ptr(), nullptr, mtp), ORBIQ_OK);
            const int32_t sl_m = static_cast<int32_t>(Tm);
            REQUIRE_EQ(d_sl.copy_from_host(&sl_m, 4u), ORBIQ_OK);
            const size_t last_byte = static_cast<size_t>(Tm - 1u) * mtp.q_row_stride * 4u;
            REQUIRE_EQ(e.ops.paged_gqa_decode(
                d_wqkv.ptr() + last_byte,
                d_wqkv.ptr() + last_byte + k_off_el * 4u,
                d_wqkv.ptr() + last_byte + v_off_el * 4u,
                0ULL, 0ULL, d_kv_m.ptr(), d_bt.ptr(), num_pages, d_sl.ptr(),
                d_out.ptr(), 1u, nullptr, mtp), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

            std::vector<float> gm(row_el);
            REQUIRE_EQ(d_out.copy_to_host(gm.data(), gm.size() * 4u), ORBIQ_OK);
            std::vector<float> ref_last(ref_mtp.begin() + static_cast<size_t>(Tm - 1u) * row_el, ref_mtp.end());
            EXPECT_LE(max_abs_diff(gm, ref_last), 5e-4);
        }

        // 2. DeltaNet 1-pass decode vs Split WY prefill across edge lengths (1, 15, 16, 17, 64, 65, 128)
        DeltaNetConfig dcfg{};
        dcfg.n_k = 16u; dcfg.n_v = 32u; dcfg.head_dim = 128u; dcfg.eps = 1e-6f;
        const uint32_t max_T = 128u;
        const uint32_t conv_dim = (2u * dcfg.n_k + dcfg.n_v) * dcfg.head_dim;
        const uint32_t v_dim = dcfg.n_v * dcfg.head_dim;

        std::vector<float> hqkv(static_cast<size_t>(max_T) * conv_dim);
        std::vector<float> hz(static_cast<size_t>(max_T) * v_dim);
        std::vector<float> ha(static_cast<size_t>(max_T) * dcfg.n_v);
        std::vector<float> hb(static_cast<size_t>(max_T) * dcfg.n_v);
        std::vector<float> hcw(static_cast<size_t>(conv_dim) * 4u);
        std::vector<float> hal(dcfg.n_v), hdt(dcfg.n_v), hnw(dcfg.head_dim);
        for (size_t i = 0; i < hqkv.size(); ++i) hqkv[i] = det_f32(0x3101ULL, i, 0.7f);
        for (size_t i = 0; i < hz.size(); ++i)   hz[i]   = det_f32(0x3102ULL, i, 1.1f);
        for (size_t i = 0; i < ha.size(); ++i)   ha[i]   = det_f32(0x3103ULL, i, 0.9f) - 1.2f;
        for (size_t i = 0; i < hb.size(); ++i)   hb[i]   = det_f32(0x3104ULL, i, 1.3f);
        for (size_t i = 0; i < hcw.size(); ++i)  hcw[i]  = det_f32(0x3105ULL, i, 0.3f);
        for (size_t i = 0; i < hal.size(); ++i)  hal[i]  = det_f32(0x3106ULL, i, 0.4f) - 1.0f;
        for (size_t i = 0; i < hdt.size(); ++i)  hdt[i]  = det_f32(0x3107ULL, i, 0.25f) - 0.4f;
        for (size_t i = 0; i < hnw.size(); ++i)  hnw[i]  = 1.0f + det_f32(0x3108ULL, i, 0.2f);

        DeviceBuffer dqkv, dz, da, db, dcw, dal, ddt, dnw, dcs1, dss1, dcs2, dss2, do1, do2;
        REQUIRE_EQ(dqkv.allocate(e.drv, hqkv.size() * 4u), ORBIQ_OK); REQUIRE_EQ(dqkv.copy_from_host(hqkv.data(), dqkv.size()), ORBIQ_OK);
        REQUIRE_EQ(dz.allocate(e.drv, hz.size() * 4u), ORBIQ_OK);     REQUIRE_EQ(dz.copy_from_host(hz.data(), dz.size()), ORBIQ_OK);
        REQUIRE_EQ(da.allocate(e.drv, ha.size() * 4u), ORBIQ_OK);     REQUIRE_EQ(da.copy_from_host(ha.data(), da.size()), ORBIQ_OK);
        REQUIRE_EQ(db.allocate(e.drv, hb.size() * 4u), ORBIQ_OK);     REQUIRE_EQ(db.copy_from_host(hb.data(), db.size()), ORBIQ_OK);
        REQUIRE_EQ(dcw.allocate(e.drv, hcw.size() * 4u), ORBIQ_OK);   REQUIRE_EQ(dcw.copy_from_host(hcw.data(), dcw.size()), ORBIQ_OK);
        REQUIRE_EQ(dal.allocate(e.drv, hal.size() * 4u), ORBIQ_OK);   REQUIRE_EQ(dal.copy_from_host(hal.data(), dal.size()), ORBIQ_OK);
        REQUIRE_EQ(ddt.allocate(e.drv, hdt.size() * 4u), ORBIQ_OK);   REQUIRE_EQ(ddt.copy_from_host(hdt.data(), ddt.size()), ORBIQ_OK);
        REQUIRE_EQ(dnw.allocate(e.drv, hnw.size() * 4u), ORBIQ_OK);   REQUIRE_EQ(dnw.copy_from_host(hnw.data(), dnw.size()), ORBIQ_OK);
        REQUIRE_EQ(dcs1.allocate(e.drv, static_cast<size_t>(conv_dim) * 3u * 4u), ORBIQ_OK);
        REQUIRE_EQ(dcs2.allocate(e.drv, static_cast<size_t>(conv_dim) * 3u * 4u), ORBIQ_OK);
        REQUIRE_EQ(dss1.allocate(e.drv, static_cast<size_t>(dcfg.n_v) * dcfg.head_dim * dcfg.head_dim * 4u), ORBIQ_OK);
        REQUIRE_EQ(dss2.allocate(e.drv, static_cast<size_t>(dcfg.n_v) * dcfg.head_dim * dcfg.head_dim * 4u), ORBIQ_OK);
        REQUIRE_EQ(do1.allocate(e.drv, static_cast<size_t>(max_T) * v_dim * 4u), ORBIQ_OK);
        REQUIRE_EQ(do2.allocate(e.drv, static_cast<size_t>(max_T) * v_dim * 4u), ORBIQ_OK);

        const uint32_t dn_lens[] = {1u, 15u, 16u, 17u, 64u, 65u, 128u};
        for (uint32_t T : dn_lens) {
            dcs1.zero(); dcs2.zero(); dss1.zero(); dss2.zero();
            for (uint32_t t = 0; t < T; ++t) {
                REQUIRE_EQ(e.ops.deltanet_step(
                    dqkv.ptr() + static_cast<size_t>(t) * conv_dim * 4u,
                    dz.ptr()   + static_cast<size_t>(t) * v_dim * 4u,
                    da.ptr()   + static_cast<size_t>(t) * dcfg.n_v * 4u,
                    db.ptr()   + static_cast<size_t>(t) * dcfg.n_v * 4u,
                    dcw.ptr(), dcs1.ptr(), dal.ptr(), ddt.ptr(), dnw.ptr(),
                    dss1.ptr(), do1.ptr() + static_cast<size_t>(t) * v_dim * 4u, 1u, nullptr, dcfg), ORBIQ_OK);
            }
            REQUIRE_EQ(e.ops.deltanet_prefill_chunked(
                dqkv.ptr(), dz.ptr(), da.ptr(), db.ptr(),
                dcw.ptr(), dcs2.ptr(), dal.ptr(), ddt.ptr(), dnw.ptr(),
                dss2.ptr(), do2.ptr(), T, nullptr, dcfg), ORBIQ_OK);
            REQUIRE_EQ(e.drv.ctx_synchronize(), ORBIQ_OK);

            std::vector<float> o1(static_cast<size_t>(T) * v_dim), o2(static_cast<size_t>(T) * v_dim);
            std::vector<float> s1(dcfg.n_v * dcfg.head_dim * dcfg.head_dim), s2(s1.size());
            std::vector<float> c1(static_cast<size_t>(conv_dim) * 3u), c2(c1.size());
            REQUIRE_EQ(e.drv.memcpy_dtoh(o1.data(), do1.ptr(), o1.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(e.drv.memcpy_dtoh(o2.data(), do2.ptr(), o2.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(dss1.copy_to_host(s1.data(), s1.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(dss2.copy_to_host(s2.data(), s2.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(dcs1.copy_to_host(c1.data(), c1.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(dcs2.copy_to_host(c2.data(), c2.size() * 4u), ORBIQ_OK);
            EXPECT_LE(max_abs_diff(o1, o2), 1e-4);
            EXPECT_LE(max_abs_diff(s1, s2), 1e-4);
            EXPECT_LE(max_abs_diff(c1, c2), 1e-5);

            if (T == 17u || T == 65u) {
                std::vector<float> ref_c(c1.size(), 0.0f), ref_s(s1.size(), 0.0f), ref_o;
                naive_deltanet_ref(hqkv, hz, ha, hb, hcw, hal, hdt, hnw, T, dcfg, ref_c, ref_s, ref_o);
                EXPECT_LE(max_abs_diff(o1, ref_o), 1e-4);
                EXPECT_LE(max_abs_diff(o2, ref_o), 1e-4);
                EXPECT_LE(max_abs_diff(s1, ref_s), 1e-4);
                EXPECT_LE(max_abs_diff(s2, ref_s), 1e-4);
                EXPECT_LE(max_abs_diff(c1, ref_c), 1e-5);
                EXPECT_LE(max_abs_diff(c2, ref_c), 1e-5);
            }
        }
    }

    EXPECT_EQ(e.drv.live_alloc_bytes(), base_live);
}

} // namespace

ORBIQ_TEST_MAIN("test_cuda_ops")
