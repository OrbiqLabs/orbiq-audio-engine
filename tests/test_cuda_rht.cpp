#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ptx_registry.h"
#include "format/weight_store.h"
#include "tests/common/test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace orbiq::cuda;

// Exact CPU SplitMix64 matching `orbiq_moe.rht.splitmix64` and `cuda/common.cuh`
uint64_t splitmix64_cpu(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

void make_signs_cpu(uint32_t K, uint64_t seed, std::vector<float>& signs) {
    signs.assign(K, 1.0f);
    if (seed == 0ULL) return;
    const uint32_t n_blk = K / 256u;
    for (uint32_t b = 0; b < n_blk; ++b) {
        for (uint32_t w = 0; w < 4u; ++w) {
            const uint64_t mask = splitmix64_cpu(seed ^ ((static_cast<uint64_t>(b) << 2u) | w));
            for (uint32_t bit = 0; bit < 64u; ++bit) {
                if ((mask >> bit) & 1ULL) {
                    signs[b * 256u + w * 64u + bit] = -1.0f;
                }
            }
        }
    }
}

void fwht_inplace_cpu(float* data, uint32_t n) {
    for (uint32_t len = 1u; len < n; len <<= 1u) {
        for (uint32_t i = 0u; i < n; i += (len << 1u)) {
            for (uint32_t j = 0u; j < len; ++j) {
                const float a = data[i + j];
                const float b = data[i + j + len];
                data[i + j]       = a + b;
                data[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0u; i < n; ++i) data[i] *= inv;
}

void rht256_cpu(const float* in, float* out, uint32_t rows, uint32_t K, uint64_t seed, bool inverse) {
    std::vector<float> signs;
    make_signs_cpu(K, seed, signs);
    const uint32_t n_blk = K / 256u;
    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = in + static_cast<size_t>(r) * K;
        float*       yr = out + static_cast<size_t>(r) * K;
        if (seed == 0ULL) {
            std::memcpy(yr, xr, K * sizeof(float));
            continue;
        }
        if (!inverse) {
            for (uint32_t i = 0; i < K; ++i) yr[i] = xr[i] * signs[i];
            for (uint32_t b = 0; b < n_blk; ++b) fwht_inplace_cpu(yr + b * 256u, 256u);
        } else {
            std::memcpy(yr, xr, K * sizeof(float));
            for (uint32_t b = 0; b < n_blk; ++b) fwht_inplace_cpu(yr + b * 256u, 256u);
            for (uint32_t i = 0; i < K; ++i) yr[i] *= signs[i];
        }
    }
}

void rht_full_cpu(const float* in, float* out, uint32_t rows, uint32_t K, uint64_t seed, bool inverse) {
    std::vector<float> signs;
    make_signs_cpu(K, seed, signs);
    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = in + static_cast<size_t>(r) * K;
        float*       yr = out + static_cast<size_t>(r) * K;
        if (seed == 0ULL) {
            std::memcpy(yr, xr, K * sizeof(float));
            continue;
        }
        if (!inverse) {
            for (uint32_t i = 0; i < K; ++i) yr[i] = xr[i] * signs[i];
            fwht_inplace_cpu(yr, K);
        } else {
            std::memcpy(yr, xr, K * sizeof(float));
            fwht_inplace_cpu(yr, K);
            for (uint32_t i = 0; i < K; ++i) yr[i] *= signs[i];
        }
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

void fill_det_f32(std::vector<float>& v, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < v.size(); ++i) {
        s = splitmix64_cpu(s);
        const double u = static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
        v[i] = static_cast<float>((u - 0.5) * 3.0);
    }
}

struct GpuRhtEnv {
    CudaDriver        drv;
    PtxKernelRegistry reg;
    CudaStream        stream;
    bool              ready = false;

    void ensure() {
        if (ready) return;
        std::string err;
        REQUIRE_EQ(drv.open(0, &err), ORBIQ_OK);
        REQUIRE_EQ(reg.load_all(drv, /*enforce_zero_local=*/true, &err), ORBIQ_OK);
        REQUIRE_EQ(stream.create(drv), ORBIQ_OK);
        ready = true;
    }
};

GpuRhtEnv& env() {
    static GpuRhtEnv e;
    e.ensure();
    return e;
}

void run_rht256_gpu(const CudaDriver& drv, const PtxKernelRegistry& reg,
                    DevicePtr d_in, DevicePtr d_out, uint32_t rows, uint32_t K,
                    uint64_t seed, int inverse, StreamHandle stream) {
    FunctionHandle fn = reg.get_func("rht256_f32_kernel");
    REQUIRE_TRUE(fn != nullptr);
    void* args[] = {&d_in, &d_out, &rows, &K, &seed, &inverse};
    const uint32_t n_blk = K / 256u;
    REQUIRE_EQ(drv.launch_kernel(fn, rows, n_blk, 1u, 32u, 1u, 1u, 0u, stream, args), ORBIQ_OK);
}

void run_rht_full_gpu(const CudaDriver& drv, const PtxKernelRegistry& reg,
                      DevicePtr d_in, DevicePtr d_out, uint32_t rows, uint32_t K,
                      uint64_t seed, int inverse, StreamHandle stream) {
    if (K == 256u) {
        run_rht256_gpu(drv, reg, d_in, d_out, rows, K, seed, inverse, stream);
        return;
    }
    const char* kname = nullptr;
    uint32_t n_thr = 256u;
    if (K == 512u)       { kname = "rht_full_f32_k512";  n_thr = 64u; }
    else if (K == 1024u) { kname = "rht_full_f32_k1024"; n_thr = 128u; }
    else if (K == 2048u) { kname = "rht_full_f32_k2048"; n_thr = 256u; }
    else if (K == 4096u) { kname = "rht_full_f32_k4096"; n_thr = 256u; }

    if (kname != nullptr) {
        FunctionHandle fn = reg.get_func(kname);
        REQUIRE_TRUE(fn != nullptr);
        void* args[] = {&d_in, &d_out, &rows, &seed, &inverse};
        REQUIRE_EQ(drv.launch_kernel(fn, rows, 1u, 1u, n_thr, 1u, 1u, 0u, stream, args), ORBIQ_OK);
        return;
    }

    uint32_t n_blk = K / 256u;
    const float inv_sqrt_blk = 1.0f / std::sqrt(static_cast<float>(n_blk));
    FunctionHandle fn_stage = reg.get_func("fwht_blk_stage_f32");
    REQUIRE_TRUE(fn_stage != nullptr);
    if (!inverse) {
        run_rht256_gpu(drv, reg, d_in, d_out, rows, K, seed, 0, stream);
        for (uint32_t step = 1u; step < n_blk; step <<= 1u) {
            float sc = (step * 2u == n_blk) ? inv_sqrt_blk : 1.0f;
            void* args[] = {&d_out, &rows, &n_blk, &step, &sc};
            REQUIRE_EQ(drv.launch_kernel(fn_stage, rows, n_blk / 2u, 1u, 256u, 1u, 1u, 0u, stream, args), ORBIQ_OK);
        }
    } else {
        DeviceBuffer tmp;
        REQUIRE_EQ(tmp.allocate(drv, static_cast<size_t>(rows) * K * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(drv.memcpy_dtod_async(tmp.ptr(), d_in, static_cast<size_t>(rows) * K * sizeof(float), stream), ORBIQ_OK);
        DevicePtr p = tmp.ptr();
        for (uint32_t step = 1u; step < n_blk; step <<= 1u) {
            float sc = (step * 2u == n_blk) ? inv_sqrt_blk : 1.0f;
            void* args[] = {&p, &rows, &n_blk, &step, &sc};
            REQUIRE_EQ(drv.launch_kernel(fn_stage, rows, n_blk / 2u, 1u, 256u, 1u, 1u, 0u, stream, args), ORBIQ_OK);
        }
        run_rht256_gpu(drv, reg, tmp.ptr(), d_out, rows, K, seed, 1, stream);
        REQUIRE_EQ(drv.stream_synchronize(stream), ORBIQ_OK);
    }
}

void verify_q2_blocks_against_ref(
    const std::vector<int8_t>& h_q,
    const std::vector<float>& h_sc,
    const std::vector<int32_t>& h_sum,
    size_t q_offset,
    size_t blk_offset,
    const std::vector<float>& ref_f32,
    uint32_t n_active_blocks
) {
    for (uint32_t b = 0; b < n_active_blocks; ++b) {
        const float sc = h_sc[blk_offset + b];
        EXPECT_TRUE(std::isfinite(sc));
        float ref_amax = 0.0f;
        for (uint32_t j = 0; j < 256u; ++j) {
            ref_amax = std::max(ref_amax, std::fabs(ref_f32[b * 256u + j]));
        }
        if (ref_amax == 0.0f) {
            EXPECT_EQ(sc, 0.0f);
            EXPECT_EQ(h_sum[blk_offset + b], 0);
        } else {
            EXPECT_GT(sc, 0.0f);
            EXPECT_NEAR(sc, ref_amax / 127.0f, 1e-5f * (1.0f + ref_amax));
        }
        int32_t sum_acc = 0;
        for (uint32_t j = 0; j < 256u; ++j) {
            const int8_t qv = h_q[q_offset + b * 256u + j];
            sum_acc += static_cast<int32_t>(qv);
            const float dq = static_cast<float>(qv) * sc;
            const float diff = std::fabs(dq - ref_f32[b * 256u + j]);
            EXPECT_LE(diff, 0.51f * sc + 1e-5f);
        }
        EXPECT_EQ(sum_acc, h_sum[blk_offset + b]);
    }
}

ORBIQ_TEST(CudaRht, ZeroLocalSpillAuditAndZeroDimLaunchRejection) {
    auto& e = env();
    EXPECT_GE(e.reg.kernel_count(), 18u);
    for (const auto& ka : e.reg.all_attributes()) {
        EXPECT_EQ(ka.local_bytes, 0);
    }
    const auto* grp_attr = e.reg.get_attributes("moe_group_slots_u32");
    REQUIRE_TRUE(grp_attr != nullptr);
    EXPECT_EQ(grp_attr->local_bytes, 0);
    const auto* red_attr = e.reg.get_attributes("moe_reduce_slots_f32");
    REQUIRE_TRUE(red_attr != nullptr);
    EXPECT_EQ(red_attr->local_bytes, 0);
    const auto* axr_attr = e.reg.get_attributes("rht_axpy_rmsnorm_quant_i8_k2048");
    REQUIRE_TRUE(axr_attr != nullptr);
    EXPECT_EQ(axr_attr->local_bytes, 0);
    const auto* mtpf_attr = e.reg.get_attributes("mtp_eh_cat_rht256_quant_i8_k2048");
    REQUIRE_TRUE(mtpf_attr != nullptr);
    EXPECT_EQ(mtpf_attr->local_bytes, 0);
    const auto* rhtf_attr = e.reg.get_attributes("rht_full_rmsnorm_quant_i8_k2048");
    REQUIRE_TRUE(rhtf_attr != nullptr);
    EXPECT_EQ(rhtf_attr->local_bytes, 0);
    const auto* gdnf_attr = e.reg.get_attributes("orbiq_gdn_gnorm_rht_quant_i8_k4096");
    REQUIRE_TRUE(gdnf_attr != nullptr);
    EXPECT_EQ(gdnf_attr->local_bytes, 0);
    const auto* gdn256_attr = e.reg.get_attributes("orbiq_gdn_gnorm_rht256_quant_i8_k4096");
    REQUIRE_TRUE(gdn256_attr != nullptr);
    EXPECT_EQ(gdn256_attr->local_bytes, 0);

    // CudaDriver::launch_kernel MUST reject zero grid or block dimensions with ORBIQ_ERR_INVALID_ARG.
    FunctionHandle fn = e.reg.get_func("rht256_f32_kernel");
    REQUIRE_TRUE(fn != nullptr);
    void* dummy_args[6] = {};
    EXPECT_EQ(e.drv.launch_kernel(fn, 0u, 1u, 1u, 32u, 1u, 1u, 0u, e.stream.handle(), dummy_args),
              ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(e.drv.launch_kernel(fn, 1u, 0u, 1u, 32u, 1u, 1u, 0u, e.stream.handle(), dummy_args),
              ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(e.drv.launch_kernel(fn, 1u, 1u, 1u, 0u, 1u, 1u, 0u, e.stream.handle(), dummy_args),
              ORBIQ_ERR_INVALID_ARG);
    EXPECT_EQ(e.drv.launch_kernel(fn, 1u, 1u, 1u, 32u, 0u, 1u, 0u, e.stream.handle(), dummy_args),
              ORBIQ_ERR_INVALID_ARG);
}

ORBIQ_TEST(CudaRht, ForwardInverseParityAndPythonGolden) {
    auto& e = env();
    const uint64_t seed = orbiq::format::make_rht_seed(0, "gate");
    EXPECT_EQ(seed, 6741819538770190798ULL);

    const uint32_t rht256_ks[] = {512u, 2048u, 4096u, 6144u};
    for (uint32_t K : rht256_ks) {
        const uint32_t rows = 4u;
        std::vector<float> h_x(rows * K), h_fwd_gpu(rows * K), h_rec_gpu(rows * K), h_fwd_cpu(rows * K);
        fill_det_f32(h_x, 1000ULL + K);
        rht256_cpu(h_x.data(), h_fwd_cpu.data(), rows, K, seed, false);

        DeviceBuffer d_x, d_fwd, d_rec;
        REQUIRE_EQ(d_x.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_fwd.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_rec.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)), ORBIQ_OK);

        run_rht256_gpu(e.drv, e.reg, d_x.ptr(), d_fwd.ptr(), rows, K, seed, 0, e.stream.handle());
        run_rht256_gpu(e.drv, e.reg, d_fwd.ptr(), d_rec.ptr(), rows, K, seed, 1, e.stream.handle());
        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

        REQUIRE_EQ(d_fwd.copy_to_host(h_fwd_gpu.data(), h_fwd_gpu.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_rec.copy_to_host(h_rec_gpu.data(), h_rec_gpu.size() * sizeof(float)), ORBIQ_OK);

        EXPECT_LE(max_abs_diff(h_fwd_gpu, h_fwd_cpu), 1e-5f);
        EXPECT_LE(max_abs_diff(h_rec_gpu, h_x), 1e-5f);
    }

    const uint32_t rht_full_ks[] = {256u, 512u, 1024u, 2048u, 4096u, 8192u};
    for (uint32_t K : rht_full_ks) {
        const uint32_t rows = 4u;
        std::vector<float> h_x(rows * K), h_fwd_gpu(rows * K), h_rec_gpu(rows * K), h_fwd_cpu(rows * K);
        fill_det_f32(h_x, 2000ULL + K);
        rht_full_cpu(h_x.data(), h_fwd_cpu.data(), rows, K, seed, false);

        DeviceBuffer d_x, d_fwd, d_rec;
        REQUIRE_EQ(d_x.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_fwd.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_rec.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)), ORBIQ_OK);

        run_rht_full_gpu(e.drv, e.reg, d_x.ptr(), d_fwd.ptr(), rows, K, seed, 0, e.stream.handle());
        run_rht_full_gpu(e.drv, e.reg, d_fwd.ptr(), d_rec.ptr(), rows, K, seed, 1, e.stream.handle());
        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

        REQUIRE_EQ(d_fwd.copy_to_host(h_fwd_gpu.data(), h_fwd_gpu.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_rec.copy_to_host(h_rec_gpu.data(), h_rec_gpu.size() * sizeof(float)), ORBIQ_OK);

        EXPECT_LE(max_abs_diff(h_fwd_gpu, h_fwd_cpu), 1e-5f);
        EXPECT_LE(max_abs_diff(h_rec_gpu, h_x), 1e-5f);
    }

    // Exact Python golden cross-check
    const uint32_t K = 2048u;
    std::vector<float> h_x(K), h_y256(K), h_yfull(K);
    for (uint32_t i = 0; i < K; ++i) h_x[i] = static_cast<float>(i) * 0.001f - 1.0f;

    DeviceBuffer d_x, d_y256, d_yfull;
    REQUIRE_EQ(d_x.allocate(e.drv, K * sizeof(float)), ORBIQ_OK);
    REQUIRE_EQ(d_y256.allocate(e.drv, K * sizeof(float)), ORBIQ_OK);
    REQUIRE_EQ(d_yfull.allocate(e.drv, K * sizeof(float)), ORBIQ_OK);
    REQUIRE_EQ(d_x.copy_from_host(h_x.data(), K * sizeof(float)), ORBIQ_OK);

    run_rht256_gpu(e.drv, e.reg, d_x.ptr(), d_y256.ptr(), 1u, K, seed, 0, e.stream.handle());
    run_rht_full_gpu(e.drv, e.reg, d_x.ptr(), d_yfull.ptr(), 1u, K, seed, 0, e.stream.handle());
    REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
    REQUIRE_EQ(d_y256.copy_to_host(h_y256.data(), K * sizeof(float)), ORBIQ_OK);
    REQUIRE_EQ(d_yfull.copy_to_host(h_yfull.data(), K * sizeof(float)), ORBIQ_OK);

    const float ref_y256[8] = {
        1.46625006f, -1.22225010f, 0.38000044f, 1.62399995f,
        -0.63075006f, 1.03675079f, 0.25650010f, -0.17449972f
    };
    const float ref_yfull[8] = {
        -0.25469115f, 0.29181412f, 0.25796142f, 0.18574812f,
        -0.07261115f, 0.57006073f, -0.31444138f, -0.31028718f
    };
    const float ref_yfull_tail[4] = {
        -0.12926793f, 0.90213585f, 0.26777244f, 0.26892155f
    };
    float err_g = 0.0f;
    for (int i = 0; i < 8; ++i) {
        err_g = std::max(err_g, std::fabs(h_y256[i] - ref_y256[i]));
        err_g = std::max(err_g, std::fabs(h_yfull[i] - ref_yfull[i]));
    }
    for (int i = 0; i < 4; ++i) {
        err_g = std::max(err_g, std::fabs(h_yfull[K - 4 + i] - ref_yfull_tail[i]));
    }
    EXPECT_LE(err_g, 1e-5f);
}

ORBIQ_TEST(CudaRht, QuantZeroBlockAndParity) {
    auto& e = env();
    const uint32_t rows = 2u;
    const uint32_t K = 2048u;
    const uint32_t n_blk = K / 256u;
    const uint64_t seed = orbiq::format::make_rht_seed(1, "gate");

    std::vector<float> h_x(rows * K, 0.0f);
    fill_det_f32(h_x, 9999ULL);
    for (uint32_t j = 0; j < 256u; ++j) {
        h_x[0 * 256u + j] = 0.0f;
        h_x[2 * 256u + j] = 0.0f;
    }
    for (uint32_t j = 0; j < K; ++j) h_x[K + j] = 0.0f;

    DeviceBuffer d_x, d_q, d_sc, d_sum;
    REQUIRE_EQ(d_x.allocate(e.drv, rows * K * sizeof(float)), ORBIQ_OK);
    REQUIRE_EQ(d_q.allocate(e.drv, rows * K * sizeof(int8_t)), ORBIQ_OK);
    REQUIRE_EQ(d_sc.allocate(e.drv, rows * n_blk * sizeof(float)), ORBIQ_OK);
    REQUIRE_EQ(d_sum.allocate(e.drv, rows * n_blk * sizeof(int32_t)), ORBIQ_OK);
    REQUIRE_EQ(d_x.copy_from_host(h_x.data(), rows * K * sizeof(float)), ORBIQ_OK);

    // rht256_quant_i8_sum_kernel
    {
        FunctionHandle fn = e.reg.get_func("rht256_quant_i8_sum_kernel");
        DevicePtr px = d_x.ptr(), pq = d_q.ptr(), psc = d_sc.ptr(), psum = d_sum.ptr();
        uint32_t nb = rows, kd = K;
        uint64_t sd = seed;
        void* args[] = {&px, &pq, &psc, &psum, &nb, &kd, &sd};
        REQUIRE_EQ(e.drv.launch_kernel(fn, rows, n_blk, 1u, 32u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

        std::vector<int8_t> h_q(rows * K);
        std::vector<float> h_sc(rows * n_blk);
        std::vector<int32_t> h_sum(rows * n_blk);
        REQUIRE_EQ(d_q.copy_to_host(h_q.data(), h_q.size()), ORBIQ_OK);
        REQUIRE_EQ(d_sc.copy_to_host(h_sc.data(), h_sc.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_sum.copy_to_host(h_sum.data(), h_sum.size() * sizeof(int32_t)), ORBIQ_OK);

        std::vector<float> h_ref(rows * K);
        rht256_cpu(h_x.data(), h_ref.data(), rows, K, seed, false);
        verify_q2_blocks_against_ref(h_q, h_sc, h_sum, 0u, 0u,
                                     std::vector<float>(h_ref.begin(), h_ref.begin() + K), n_blk);
        verify_q2_blocks_against_ref(h_q, h_sc, h_sum, K, n_blk,
                                     std::vector<float>(h_ref.begin() + K, h_ref.end()), n_blk);
    }

    // rht_full_quant_i8_k2048
    {
        FunctionHandle fn = e.reg.get_func("rht_full_quant_i8_k2048");
        DevicePtr px = d_x.ptr(), pq = d_q.ptr(), psc = d_sc.ptr(), psum = d_sum.ptr();
        uint32_t nb = rows;
        uint64_t sd = seed;
        void* args[] = {&px, &pq, &psc, &psum, &nb, &sd};
        REQUIRE_EQ(e.drv.launch_kernel(fn, rows, 1u, 1u, 256u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

        std::vector<int8_t> h_q(rows * K);
        std::vector<float> h_sc(rows * n_blk);
        std::vector<int32_t> h_sum(rows * n_blk);
        REQUIRE_EQ(d_q.copy_to_host(h_q.data(), h_q.size()), ORBIQ_OK);
        REQUIRE_EQ(d_sc.copy_to_host(h_sc.data(), h_sc.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_sum.copy_to_host(h_sum.data(), h_sum.size() * sizeof(int32_t)), ORBIQ_OK);

        std::vector<float> h_ref(rows * K);
        rht_full_cpu(h_x.data(), h_ref.data(), rows, K, seed, false);
        verify_q2_blocks_against_ref(h_q, h_sc, h_sum, 0u, 0u,
                                     std::vector<float>(h_ref.begin(), h_ref.begin() + K), n_blk);
        verify_q2_blocks_against_ref(h_q, h_sc, h_sum, K, n_blk,
                                     std::vector<float>(h_ref.begin() + K, h_ref.end()), n_blk);
    }

    // rht_full_rmsnorm_quant_i8_k2048
    {
        FunctionHandle fn = e.reg.get_func("rht_full_rmsnorm_quant_i8_k2048");
        REQUIRE_TRUE(fn != nullptr);
        std::vector<float> h_w(K);
        fill_det_f32(h_w, 7777ULL);
        DeviceBuffer d_w, d_norm_out;
        REQUIRE_EQ(d_w.allocate(e.drv, K * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_norm_out.allocate(e.drv, rows * K * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_w.copy_from_host(h_w.data(), d_w.size()), ORBIQ_OK);

        DevicePtr px = d_x.ptr(), pw = d_w.ptr(), pno = d_norm_out.ptr();
        DevicePtr pq = d_q.ptr(), psc = d_sc.ptr(), psum = d_sum.ptr();
        float eps = 1e-6f;
        int32_t zc = 1, wf32 = 1;
        uint32_t nb = rows;
        uint64_t sd = seed;
        void* args[] = {&px, &pw, &eps, &zc, &wf32, &pno, &pq, &psc, &psum, &nb, &sd};
        REQUIRE_EQ(e.drv.launch_kernel(fn, rows, 1u, 1u, 256u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

        std::vector<float> h_norm_gpu(rows * K), h_norm_cpu(rows * K, 0.0f), h_ref(rows * K);
        std::vector<int8_t> h_q(rows * K);
        std::vector<float> h_sc(rows * n_blk);
        std::vector<int32_t> h_sum(rows * n_blk);
        REQUIRE_EQ(d_norm_out.copy_to_host(h_norm_gpu.data(), h_norm_gpu.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_q.copy_to_host(h_q.data(), h_q.size()), ORBIQ_OK);
        REQUIRE_EQ(d_sc.copy_to_host(h_sc.data(), h_sc.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_sum.copy_to_host(h_sum.data(), h_sum.size() * sizeof(int32_t)), ORBIQ_OK);

        for (uint32_t r = 0u; r < rows; ++r) {
            double sq = 0.0;
            for (uint32_t j = 0u; j < K; ++j) {
                const double v = h_x[r * K + j];
                sq += v * v;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(K) + eps));
            for (uint32_t j = 0u; j < K; ++j) {
                h_norm_cpu[r * K + j] = h_x[r * K + j] * inv * (h_w[j] + 1.0f);
                EXPECT_NEAR(h_norm_gpu[r * K + j], h_norm_cpu[r * K + j], 1e-5f);
            }
        }
        rht_full_cpu(h_norm_cpu.data(), h_ref.data(), rows, K, seed, false);
        verify_q2_blocks_against_ref(h_q, h_sc, h_sum, 0u, 0u,
                                     std::vector<float>(h_ref.begin(), h_ref.begin() + K), n_blk);
        verify_q2_blocks_against_ref(h_q, h_sc, h_sum, K, n_blk,
                                     std::vector<float>(h_ref.begin() + K, h_ref.end()), n_blk);
    }

    // rht_axpy_rmsnorm_quant_i8_k2048 (NONE / RHT_256 / RHT_FULL with residual add + out_h + out_norm)
    {
        FunctionHandle fn = e.reg.get_func("rht_axpy_rmsnorm_quant_i8_k2048");
        REQUIRE_TRUE(fn != nullptr);
        std::vector<float> h_res(rows * K), h_w(K);
        fill_det_f32(h_res, 3333ULL);
        fill_det_f32(h_w, 7777ULL);
        DeviceBuffer d_res, d_w, d_h_out, d_norm_out;
        REQUIRE_EQ(d_res.allocate(e.drv, rows * K * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_w.allocate(e.drv, K * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_h_out.allocate(e.drv, rows * K * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_norm_out.allocate(e.drv, rows * K * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_res.copy_from_host(h_res.data(), d_res.size()), ORBIQ_OK);
        REQUIRE_EQ(d_w.copy_from_host(h_w.data(), d_w.size()), ORBIQ_OK);

        std::vector<float> h_sum_cpu(rows * K), h_norm_cpu(rows * K);
        for (uint32_t r = 0u; r < rows; ++r) {
            double sq = 0.0;
            for (uint32_t j = 0u; j < K; ++j) {
                const float s = h_x[r * K + j] + h_res[r * K + j];
                h_sum_cpu[r * K + j] = s;
                sq += static_cast<double>(s) * s;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(K) + 1e-6));
            for (uint32_t j = 0u; j < K; ++j) {
                h_norm_cpu[r * K + j] = h_sum_cpu[r * K + j] * inv * (h_w[j] + 1.0f);
            }
        }

        for (uint32_t mode_u32 : {0u, 1u, 2u}) {
            DevicePtr px = d_x.ptr(), pr = d_res.ptr(), poh = d_h_out.ptr(), pw = d_w.ptr(), pno = d_norm_out.ptr();
            DevicePtr pq = d_q.ptr(), psc = d_sc.ptr(), psum = d_sum.ptr();
            float eps = 1e-6f;
            int32_t zc = 1, wf32 = 1;
            uint32_t nb = rows, m_arg = mode_u32;
            uint64_t sd = seed;
            void* args[] = {&px, &pr, &poh, &pw, &eps, &zc, &wf32, &pno, &pq, &psc, &psum, &nb, &sd, &m_arg};
            REQUIRE_EQ(e.drv.launch_kernel(fn, rows, 1u, 1u, 256u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<float> h_hg(rows * K), h_ng(rows * K), h_ref(rows * K);
            std::vector<int8_t> h_q(rows * K);
            std::vector<float> h_sc(rows * n_blk);
            std::vector<int32_t> h_sum(rows * n_blk);
            REQUIRE_EQ(d_h_out.copy_to_host(h_hg.data(), h_hg.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_norm_out.copy_to_host(h_ng.data(), h_ng.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_q.copy_to_host(h_q.data(), h_q.size()), ORBIQ_OK);
            REQUIRE_EQ(d_sc.copy_to_host(h_sc.data(), h_sc.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_sum.copy_to_host(h_sum.data(), h_sum.size() * sizeof(int32_t)), ORBIQ_OK);
            for (size_t i = 0; i < h_hg.size(); ++i) {
                EXPECT_NEAR(h_hg[i], h_sum_cpu[i], 1e-5f);
                EXPECT_NEAR(h_ng[i], h_norm_cpu[i], 1e-5f);
            }
            if (mode_u32 == 0u) {
                h_ref = h_norm_cpu;
            } else if (mode_u32 == 1u) {
                rht256_cpu(h_norm_cpu.data(), h_ref.data(), rows, K, seed, false);
            } else {
                rht_full_cpu(h_norm_cpu.data(), h_ref.data(), rows, K, seed, false);
            }
            verify_q2_blocks_against_ref(h_q, h_sc, h_sum, 0u, 0u,
                                         std::vector<float>(h_ref.begin(), h_ref.begin() + K), n_blk);
            verify_q2_blocks_against_ref(h_q, h_sc, h_sum, K, n_blk,
                                         std::vector<float>(h_ref.begin() + K, h_ref.end()), n_blk);
        }
    }
}

ORBIQ_TEST(CudaRht, RepackBitExactAllLayouts) {
    auto& e = env();
    const uint32_t ms[] = {64u, 93u, 232u, 510u};
    for (uint32_t M : ms) {
        const uint32_t K = 2048u;
        const uint32_t mt_cnt = (M + 31u) / 32u;
        const uint32_t n_b256 = K / 256u;

        // 1. Q2 payload
        {
            const uint32_t n_words = K / 16u;
            std::vector<uint32_t> h_in(static_cast<size_t>(M) * n_words);
            for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = static_cast<uint32_t>(i * 2654435761u + 17u);

            std::vector<uint32_t> h_ref(static_cast<size_t>(mt_cnt) * n_b256 * 4u * 32u * 4u, 0u);
            for (uint32_t mt = 0; mt < mt_cnt; ++mt) {
                for (uint32_t b = 0; b < n_b256; ++b) {
                    const size_t tile_idx = static_cast<size_t>(mt) * n_b256 + b;
                    for (uint32_t q = 0; q < 4u; ++q) {
                        for (uint32_t lane = 0; lane < 32u; ++lane) {
                            const uint32_t row = mt * 32u + lane;
                            if (row < M) {
                                const size_t dst = (tile_idx * 128u + q * 32u + lane) * 4u;
                                const size_t src = static_cast<size_t>(row) * n_words + b * 16u + q * 4u;
                                for (uint32_t c = 0; c < 4u; ++c) h_ref[dst + c] = h_in[src + c];
                            }
                        }
                    }
                }
            }

            DeviceBuffer d_in, d_out;
            REQUIRE_EQ(d_in.allocate(e.drv, h_in.size() * sizeof(uint32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_out.allocate(e.drv, h_ref.size() * sizeof(uint32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_in.copy_from_host(h_in.data(), h_in.size() * sizeof(uint32_t)), ORBIQ_OK);

            FunctionHandle fn = e.reg.get_func("repack_q2_tiles_u32");
            DevicePtr pi = d_in.ptr(), po = d_out.ptr();
            uint32_t m_arg = M, k_arg = K;
            void* args[] = {&pi, &po, &m_arg, &k_arg};
            REQUIRE_EQ(e.drv.launch_kernel(fn, mt_cnt, n_b256, 1u, 128u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<uint32_t> h_gpu(h_ref.size());
            REQUIRE_EQ(d_out.copy_to_host(h_gpu.data(), h_gpu.size() * sizeof(uint32_t)), ORBIQ_OK);
            EXPECT_TRUE(h_gpu == h_ref);
        }

        // 2. Q4 payload
        {
            const uint32_t n_words = K / 8u;
            std::vector<uint32_t> h_in(static_cast<size_t>(M) * n_words);
            for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = static_cast<uint32_t>(i * 2246822519u + 31u);

            std::vector<uint32_t> h_ref(static_cast<size_t>(mt_cnt) * n_b256 * 8u * 32u * 4u, 0u);
            for (uint32_t mt = 0; mt < mt_cnt; ++mt) {
                for (uint32_t b = 0; b < n_b256; ++b) {
                    const size_t tile_idx = static_cast<size_t>(mt) * n_b256 + b;
                    for (uint32_t c = 0; c < 8u; ++c) {
                        for (uint32_t lane = 0; lane < 32u; ++lane) {
                            const uint32_t row = mt * 32u + lane;
                            if (row < M) {
                                const size_t dst = (tile_idx * 256u + c * 32u + lane) * 4u;
                                const size_t src = static_cast<size_t>(row) * n_words + b * 32u + c * 4u;
                                for (uint32_t j = 0; j < 4u; ++j) h_ref[dst + j] = h_in[src + j];
                            }
                        }
                    }
                }
            }

            DeviceBuffer d_in, d_out;
            REQUIRE_EQ(d_in.allocate(e.drv, h_in.size() * sizeof(uint32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_out.allocate(e.drv, h_ref.size() * sizeof(uint32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_in.copy_from_host(h_in.data(), h_in.size() * sizeof(uint32_t)), ORBIQ_OK);

            FunctionHandle fn = e.reg.get_func("repack_q4_tiles_u32");
            DevicePtr pi = d_in.ptr(), po = d_out.ptr();
            uint32_t m_arg = M, k_arg = K;
            void* args[] = {&pi, &po, &m_arg, &k_arg};
            REQUIRE_EQ(e.drv.launch_kernel(fn, mt_cnt, n_b256, 1u, 256u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<uint32_t> h_gpu(h_ref.size());
            REQUIRE_EQ(d_out.copy_to_host(h_gpu.data(), h_gpu.size() * sizeof(uint32_t)), ORBIQ_OK);
            EXPECT_TRUE(h_gpu == h_ref);
        }

        // 3. Q4 scales
        {
            std::vector<uint16_t> h_in(static_cast<size_t>(M) * n_b256);
            for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = static_cast<uint16_t>((i * 40503u + 5u) & 0xFFFFu);

            std::vector<uint16_t> h_ref(static_cast<size_t>(mt_cnt) * n_b256 * 32u, 0u);
            for (uint32_t mt = 0; mt < mt_cnt; ++mt) {
                for (uint32_t b = 0; b < n_b256; ++b) {
                    const size_t ti = static_cast<size_t>(mt) * n_b256 + b;
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint32_t row = mt * 32u + lane;
                        if (row < M) h_ref[ti * 32u + lane] = h_in[static_cast<size_t>(row) * n_b256 + b];
                    }
                }
            }

            DeviceBuffer d_in, d_out;
            REQUIRE_EQ(d_in.allocate(e.drv, h_in.size() * sizeof(uint16_t)), ORBIQ_OK);
            REQUIRE_EQ(d_out.allocate(e.drv, h_ref.size() * sizeof(uint16_t)), ORBIQ_OK);
            REQUIRE_EQ(d_in.copy_from_host(h_in.data(), h_in.size() * sizeof(uint16_t)), ORBIQ_OK);

            FunctionHandle fn = e.reg.get_func("repack_q4_scales_u16");
            DevicePtr pi = d_in.ptr(), po = d_out.ptr();
            uint32_t m_arg = M, k_arg = K;
            void* args[] = {&pi, &po, &m_arg, &k_arg};
            const uint32_t gy = (n_b256 + 7u) / 8u;
            REQUIRE_EQ(e.drv.launch_kernel(fn, mt_cnt, gy, 1u, 256u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<uint16_t> h_gpu(h_ref.size());
            REQUIRE_EQ(d_out.copy_to_host(h_gpu.data(), h_gpu.size() * sizeof(uint16_t)), ORBIQ_OK);
            EXPECT_TRUE(h_gpu == h_ref);
        }
    }
}

ORBIQ_TEST(CudaRht, MoeDownPrep512AndGenFullNumericalParity) {
    auto& e = env();
    const uint64_t seed = orbiq::format::make_rht_seed(0, "down");

    // 1. Small inter_stride = 512 (`rht_moe_down_prep_f32_512` & `rht_moe_down_prep_q2_512`)
    {
        const uint32_t inter_stride = 512u;
        const uint32_t n_slots = 3u;
        std::vector<DeviceExpertSlot> table(4);
        table[0].n_active = 0u;   table[0].down_padded_k = 0u;
        table[1].n_active = 232u; table[1].down_padded_k = 256u;
        table[2].n_active = 410u; table[2].down_padded_k = 512u;
        std::vector<int32_t> topk = {0, 1, 2};

        std::vector<float> h_in(n_slots * inter_stride, 0.0f);
        fill_det_f32(h_in, 7777ULL);
        for (uint32_t j = 232u; j < 512u; ++j) h_in[1 * inter_stride + j] = 0.0f;
        for (uint32_t j = 410u; j < 512u; ++j) h_in[2 * inter_stride + j] = 0.0f;

        DeviceBuffer d_tbl, d_ids, d_in, d_out_f32, d_out_i8, d_out_sc, d_out_sum;
        REQUIRE_EQ(d_tbl.allocate(e.drv, table.size() * sizeof(DeviceExpertSlot)), ORBIQ_OK);
        REQUIRE_EQ(d_ids.allocate(e.drv, topk.size() * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_in.allocate(e.drv, h_in.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_out_f32.allocate(e.drv, h_in.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_out_i8.allocate(e.drv, h_in.size() * sizeof(int8_t)), ORBIQ_OK);
        REQUIRE_EQ(d_out_sc.allocate(e.drv, n_slots * 2u * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_out_sum.allocate(e.drv, n_slots * 2u * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_tbl.copy_from_host(table.data(), table.size() * sizeof(DeviceExpertSlot)), ORBIQ_OK);
        REQUIRE_EQ(d_ids.copy_from_host(topk.data(), topk.size() * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_in.copy_from_host(h_in.data(), h_in.size() * sizeof(float)), ORBIQ_OK);

        // Compute exact CPU references for slots 1 (dk=256) and 2 (dk=512)
        std::vector<float> ref1(256u), ref2(512u);
        rht256_cpu(h_in.data() + inter_stride, ref1.data(), 1u, 256u, seed, false);
        rht_full_cpu(h_in.data() + 2 * inter_stride, ref2.data(), 1u, 512u, seed, false);

        // FP32 path
        {
            FunctionHandle fn = e.reg.get_func("rht_moe_down_prep_f32_512");
            DevicePtr pt = d_tbl.ptr(), pi = d_ids.ptr(), pin = d_in.ptr(), pout = d_out_f32.ptr();
            uint32_t ns = n_slots, istr = inter_stride, mode = static_cast<uint32_t>(OMOE_RHT_FULL);
            uint32_t ne = static_cast<uint32_t>(table.size());
            uint64_t sd = seed;
            void* args[] = {&pt, &pi, &pin, &pout, &ns, &istr, &sd, &mode, &ne};
            REQUIRE_EQ(e.drv.launch_kernel(fn, n_slots, 1u, 1u, 64u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<float> h_gpu(n_slots * inter_stride);
            REQUIRE_EQ(d_out_f32.copy_to_host(h_gpu.data(), h_gpu.size() * sizeof(float)), ORBIQ_OK);
            for (uint32_t j = 0; j < 512u; ++j) EXPECT_EQ(h_gpu[j], 0.0f);
            float err1 = 0.0f;
            for (uint32_t j = 0; j < 256u; ++j) err1 = std::max(err1, std::fabs(h_gpu[inter_stride + j] - ref1[j]));
            EXPECT_LE(err1, 1e-5f);
            for (uint32_t j = 256u; j < 512u; ++j) EXPECT_EQ(h_gpu[inter_stride + j], 0.0f);
            float err2 = 0.0f;
            for (uint32_t j = 0; j < 512u; ++j) err2 = std::max(err2, std::fabs(h_gpu[2 * inter_stride + j] - ref2[j]));
            EXPECT_LE(err2, 1e-5f);
        }

        // Q2 i8 path (`rht_moe_down_prep_q2_512`) — full numerical parity vs CPU ref!
        {
            FunctionHandle fn = e.reg.get_func("rht_moe_down_prep_q2_512");
            DevicePtr pt = d_tbl.ptr(), pi = d_ids.ptr(), pin = d_in.ptr();
            DevicePtr pq = d_out_i8.ptr(), psc = d_out_sc.ptr(), psum = d_out_sum.ptr();
            uint32_t ns = n_slots, istr = inter_stride, mode = static_cast<uint32_t>(OMOE_RHT_FULL);
            uint32_t ne = static_cast<uint32_t>(table.size());
            uint64_t sd = seed;
            void* args[] = {&pt, &pi, &pin, &pq, &psc, &psum, &ns, &istr, &sd, &mode, &ne};
            REQUIRE_EQ(e.drv.launch_kernel(fn, n_slots, 1u, 1u, 64u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<int8_t> h_q(n_slots * inter_stride);
            std::vector<float> h_sc(n_slots * 2u);
            std::vector<int32_t> h_sum(n_slots * 2u);
            REQUIRE_EQ(d_out_i8.copy_to_host(h_q.data(), h_q.size()), ORBIQ_OK);
            REQUIRE_EQ(d_out_sc.copy_to_host(h_sc.data(), h_sc.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_out_sum.copy_to_host(h_sum.data(), h_sum.size() * sizeof(int32_t)), ORBIQ_OK);

            EXPECT_EQ(h_sc[0], 0.0f);
            EXPECT_EQ(h_sc[1], 0.0f);
            EXPECT_EQ(h_sum[0], 0);
            EXPECT_EQ(h_sum[1], 0);
            verify_q2_blocks_against_ref(h_q, h_sc, h_sum, inter_stride, 2u, ref1, 1u);
            EXPECT_EQ(h_sc[3], 0.0f);
            EXPECT_EQ(h_sum[3], 0);
            verify_q2_blocks_against_ref(h_q, h_sc, h_sum, 2u * inter_stride, 4u, ref2, 2u);
        }
    }

    // 2. General inter_stride = 1024 (`rht_moe_down_prep_q2_gen` & `rht_moe_down_prep_f32_gen`)
    {
        const uint32_t inter_stride = 1024u;
        const uint32_t n_b_stride = inter_stride / 256u;
        const uint32_t n_slots = 4u;
        std::vector<DeviceExpertSlot> table(4);
        table[0].n_active = 0u;   table[0].down_padded_k = 0u;
        table[1].n_active = 200u; table[1].down_padded_k = 256u;
        table[2].n_active = 450u; table[2].down_padded_k = 512u;
        table[3].n_active = 900u; table[3].down_padded_k = 1024u;
        std::vector<int32_t> topk = {0, 1, 2, 3};

        std::vector<float> h_in(n_slots * inter_stride, 0.0f);
        fill_det_f32(h_in, 12345ULL);
        for (uint32_t j = 200u; j < inter_stride; ++j) h_in[1 * inter_stride + j] = 0.0f;
        for (uint32_t j = 450u; j < inter_stride; ++j) h_in[2 * inter_stride + j] = 0.0f;
        for (uint32_t j = 900u; j < inter_stride; ++j) h_in[3 * inter_stride + j] = 0.0f;

        std::vector<float> ref1(256u), ref2(512u), ref3(1024u);
        rht256_cpu(h_in.data() + 1 * inter_stride, ref1.data(), 1u, 256u, seed, false);
        rht_full_cpu(h_in.data() + 2 * inter_stride, ref2.data(), 1u, 512u, seed, false);
        rht_full_cpu(h_in.data() + 3 * inter_stride, ref3.data(), 1u, 1024u, seed, false);

        DeviceBuffer d_tbl, d_ids, d_in, d_out_f32, d_out_i8, d_out_sc, d_out_sum;
        REQUIRE_EQ(d_tbl.allocate(e.drv, table.size() * sizeof(DeviceExpertSlot)), ORBIQ_OK);
        REQUIRE_EQ(d_ids.allocate(e.drv, topk.size() * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_in.allocate(e.drv, h_in.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_out_f32.allocate(e.drv, h_in.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_out_i8.allocate(e.drv, h_in.size() * sizeof(int8_t)), ORBIQ_OK);
        REQUIRE_EQ(d_out_sc.allocate(e.drv, n_slots * n_b_stride * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_out_sum.allocate(e.drv, n_slots * n_b_stride * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_tbl.copy_from_host(table.data(), table.size() * sizeof(DeviceExpertSlot)), ORBIQ_OK);
        REQUIRE_EQ(d_ids.copy_from_host(topk.data(), topk.size() * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_in.copy_from_host(h_in.data(), h_in.size() * sizeof(float)), ORBIQ_OK);

        // rht_moe_down_prep_f32_gen
        {
            FunctionHandle fn = e.reg.get_func("rht_moe_down_prep_f32_gen");
            DevicePtr pt = d_tbl.ptr(), pi = d_ids.ptr(), pin = d_in.ptr(), pout = d_out_f32.ptr();
            uint32_t ns = n_slots, istr = inter_stride, mode = static_cast<uint32_t>(OMOE_RHT_FULL);
            uint32_t ne = static_cast<uint32_t>(table.size());
            uint64_t sd = seed;
            void* args[] = {&pt, &pi, &pin, &pout, &ns, &istr, &sd, &mode, &ne};
            REQUIRE_EQ(e.drv.launch_kernel(fn, n_slots, 1u, 1u, 256u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<float> h_gpu(n_slots * inter_stride);
            REQUIRE_EQ(d_out_f32.copy_to_host(h_gpu.data(), h_gpu.size() * sizeof(float)), ORBIQ_OK);
            for (uint32_t j = 0; j < inter_stride; ++j) EXPECT_EQ(h_gpu[j], 0.0f);
            float e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            for (uint32_t j = 0; j < 256u; ++j)  e1 = std::max(e1, std::fabs(h_gpu[1 * inter_stride + j] - ref1[j]));
            for (uint32_t j = 0; j < 512u; ++j)  e2 = std::max(e2, std::fabs(h_gpu[2 * inter_stride + j] - ref2[j]));
            for (uint32_t j = 0; j < 1024u; ++j) e3 = std::max(e3, std::fabs(h_gpu[3 * inter_stride + j] - ref3[j]));
            EXPECT_LE(e1, 1e-5f);
            EXPECT_LE(e2, 1e-5f);
            EXPECT_LE(e3, 1e-5f);
        }

        // rht_moe_down_prep_q2_gen
        {
            FunctionHandle fn = e.reg.get_func("rht_moe_down_prep_q2_gen");
            DevicePtr pt = d_tbl.ptr(), pi = d_ids.ptr(), pin = d_in.ptr();
            DevicePtr pq = d_out_i8.ptr(), psc = d_out_sc.ptr(), psum = d_out_sum.ptr();
            uint32_t ns = n_slots, istr = inter_stride, mode = static_cast<uint32_t>(OMOE_RHT_FULL);
            uint32_t ne = static_cast<uint32_t>(table.size());
            uint64_t sd = seed;
            void* args[] = {&pt, &pi, &pin, &pq, &psc, &psum, &ns, &istr, &sd, &mode, &ne};
            REQUIRE_EQ(e.drv.launch_kernel(fn, n_slots, 1u, 1u, 256u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<int8_t> h_q(n_slots * inter_stride);
            std::vector<float> h_sc(n_slots * n_b_stride);
            std::vector<int32_t> h_sum(n_slots * n_b_stride);
            REQUIRE_EQ(d_out_i8.copy_to_host(h_q.data(), h_q.size()), ORBIQ_OK);
            REQUIRE_EQ(d_out_sc.copy_to_host(h_sc.data(), h_sc.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_out_sum.copy_to_host(h_sum.data(), h_sum.size() * sizeof(int32_t)), ORBIQ_OK);

            for (uint32_t b = 0; b < n_b_stride; ++b) {
                EXPECT_EQ(h_sc[b], 0.0f);
                EXPECT_EQ(h_sum[b], 0);
            }
            verify_q2_blocks_against_ref(h_q, h_sc, h_sum, 1u * inter_stride, 1u * n_b_stride, ref1, 1u);
            verify_q2_blocks_against_ref(h_q, h_sc, h_sum, 2u * inter_stride, 2u * n_b_stride, ref2, 2u);
            verify_q2_blocks_against_ref(h_q, h_sc, h_sum, 3u * inter_stride, 3u * n_b_stride, ref3, 4u);
        }
    }
}

ORBIQ_TEST(CudaRht, MoveSemanticsAndZeroVramLeak) {
    auto& e = env();
    const uint64_t base_live = e.drv.live_alloc_bytes();

    {
        CudaStream s1;
        REQUIRE_EQ(s1.create(e.drv), ORBIQ_OK);
        CudaStream s2 = std::move(s1);
        EXPECT_FALSE(s1.valid());
        EXPECT_TRUE(s2.valid());

        DeviceBuffer b1;
        REQUIRE_EQ(b1.allocate(e.drv, 256u), ORBIQ_OK);
        DeviceBuffer b2 = std::move(b1);
        EXPECT_TRUE(b1.empty());
        EXPECT_EQ(b1.ptr(), 0ULL);
        EXPECT_FALSE(b2.empty());
    }

    EXPECT_EQ(e.drv.live_alloc_bytes(), base_live);
}

ORBIQ_TEST(CudaRht, MoeGroupSlotsGroupingExact) {
    auto& e = env();
    const uint64_t base_live = e.drv.live_alloc_bytes();

    {
        FunctionHandle fn = e.reg.get_func("moe_group_slots_u32");
        REQUIRE_TRUE(fn != nullptr);

        const uint32_t num_experts = 16u;
        const std::vector<int32_t> h_ids = {
            5, 2, -1, 5, 16, 0, 2, 15,
            5, 200, 0, 7, 5, 2, 15, -9,
            1, 5, 2, 0, 3, 5, 7, 15,
            5, 5, 2, 2, 0, 1, 15, 14
        };
        const uint32_t total_slots = static_cast<uint32_t>(h_ids.size());

        DeviceBuffer d_ids, d_sorted, d_ueids, d_offs, d_ngrp;
        REQUIRE_EQ(d_ids.allocate(e.drv, total_slots * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_sorted.allocate(e.drv, total_slots * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_ueids.allocate(e.drv, total_slots * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_offs.allocate(e.drv, (total_slots + 1u) * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_ngrp.allocate(e.drv, sizeof(uint32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_ids.copy_from_host(h_ids.data(), d_ids.size()), ORBIQ_OK);

        DevicePtr p_ids = d_ids.ptr(), p_s = d_sorted.ptr(), p_u = d_ueids.ptr(),
                  p_o = d_offs.ptr(), p_n = d_ngrp.ptr();
        uint32_t ts = total_slots, ne = num_experts;
        void* args[] = {&p_ids, &p_s, &p_u, &p_o, &p_n, &ts, &ne};
        REQUIRE_EQ(e.drv.launch_kernel(fn, 1u, 1u, 1u, 256u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

        uint32_t ngrp = 0u;
        std::vector<int32_t> h_s(total_slots), h_u(total_slots), h_o(total_slots + 1u);
        REQUIRE_EQ(d_ngrp.copy_to_host(&ngrp, sizeof(uint32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_sorted.copy_to_host(h_s.data(), h_s.size() * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_ueids.copy_to_host(h_u.data(), h_u.size() * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_offs.copy_to_host(h_o.data(), h_o.size() * sizeof(int32_t)), ORBIQ_OK);

        EXPECT_GT(ngrp, 0u);
        EXPECT_LE(ngrp, total_slots);
        EXPECT_EQ(h_o[0], 0);
        EXPECT_EQ(h_o[ngrp], static_cast<int32_t>(total_slots));

        std::vector<uint32_t> seen_slots(total_slots, 0u);
        for (uint32_t g = 0u; g < ngrp; ++g) {
            const int32_t eid = h_u[g];
            const int32_t st  = h_o[g];
            const int32_t en  = h_o[g + 1u];
            EXPECT_GT(en, st);
            for (int32_t p = st; p < en; ++p) {
                const int32_t sl = h_s[p];
                REQUIRE_TRUE(sl >= 0 && static_cast<uint32_t>(sl) < total_slots);
                seen_slots[static_cast<uint32_t>(sl)] += 1u;
                const int32_t orig_eid = h_ids[static_cast<uint32_t>(sl)];
                const int32_t norm_eid = (orig_eid >= 0 && static_cast<uint32_t>(orig_eid) < num_experts) ? orig_eid : -1;
                EXPECT_EQ(norm_eid, eid);
            }
        }
        for (uint32_t sl = 0u; sl < total_slots; ++sl) {
            EXPECT_EQ(seen_slots[sl], 1u);
        }
    }

    EXPECT_EQ(e.drv.live_alloc_bytes(), base_live);
}

ORBIQ_TEST(CudaRht, MtpEhCatRht256QuantI8K2048Parity) {
    auto& e = env();
    const uint64_t base_live = e.drv.live_alloc_bytes();

    {
        FunctionHandle fn_cat   = e.reg.get_func("orbiq_mtp_unfolded_eh_cat_f32");
        FunctionHandle fn_r256  = e.reg.get_func("rht256_quant_i8_sum_kernel");
        FunctionHandle fn_rfull = e.reg.get_func("rht_full_quant_i8_k4096");
        FunctionHandle fn_fused = e.reg.get_func("mtp_eh_cat_rht256_quant_i8_k2048");
        REQUIRE_TRUE(fn_cat != nullptr && fn_r256 != nullptr && fn_rfull != nullptr && fn_fused != nullptr);

        constexpr uint32_t H = 2048u;
        constexpr uint32_t K = 4096u;
        constexpr uint32_t B = 4u;
        constexpr uint32_t n_blk = K >> 8u;
        constexpr int32_t vocab = 16;

        std::vector<float> h_in(B * H), h_unseen(B * H), h_enorm(H), h_hnorm(H);
        fill_det_f32(h_in, 1234ULL);
        fill_det_f32(h_unseen, 5678ULL);
        fill_det_f32(h_enorm, 9012ULL);
        fill_det_f32(h_hnorm, 3456ULL);

        std::vector<uint16_t> h_emb(static_cast<size_t>(vocab) * H);
        std::vector<float> tmp_emb(h_emb.size());
        fill_det_f32(tmp_emb, 7777ULL);
        for (size_t i = 0u; i < h_emb.size(); ++i) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &tmp_emb[i], 4u);
            const uint32_t sign = (bits >> 16u) & 0x8000u;
            const int32_t  exp  = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
            const uint32_t mant = (bits >> 13u) & 0x3FFu;
            h_emb[i] = static_cast<uint16_t>((exp <= 0) ? sign : ((exp >= 31) ? (sign | 0x7C00u) : (sign | (static_cast<uint32_t>(exp) << 10u) | mant)));
        }

        const std::vector<int32_t> h_codes = {3, 0, 12, 7};
        const std::vector<int32_t> h_slots = {0, -1, 2, 1};

        DeviceBuffer d_h, d_codes, d_emb, d_unseen, d_ew, d_hw, d_slots, d_cat;
        DeviceBuffer d_xi8_ref, d_xsc_ref, d_xsum_ref, d_xi8_fus, d_xsc_fus, d_xsum_fus;
        REQUIRE_EQ(d_h.allocate(e.drv, h_in.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_codes.allocate(e.drv, h_codes.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_emb.allocate(e.drv, h_emb.size() * 2u), ORBIQ_OK);
        REQUIRE_EQ(d_unseen.allocate(e.drv, h_unseen.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_ew.allocate(e.drv, h_enorm.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_hw.allocate(e.drv, h_hnorm.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_slots.allocate(e.drv, h_slots.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_cat.allocate(e.drv, B * K * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_xi8_ref.allocate(e.drv, B * K), ORBIQ_OK);
        REQUIRE_EQ(d_xsc_ref.allocate(e.drv, B * n_blk * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_xsum_ref.allocate(e.drv, B * n_blk * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_xi8_fus.allocate(e.drv, B * K), ORBIQ_OK);
        REQUIRE_EQ(d_xsc_fus.allocate(e.drv, B * n_blk * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_xsum_fus.allocate(e.drv, B * n_blk * 4u), ORBIQ_OK);

        REQUIRE_EQ(d_h.copy_from_host(h_in.data(), d_h.size()), ORBIQ_OK);
        REQUIRE_EQ(d_codes.copy_from_host(h_codes.data(), d_codes.size()), ORBIQ_OK);
        REQUIRE_EQ(d_emb.copy_from_host(h_emb.data(), d_emb.size()), ORBIQ_OK);
        REQUIRE_EQ(d_unseen.copy_from_host(h_unseen.data(), d_unseen.size()), ORBIQ_OK);
        REQUIRE_EQ(d_ew.copy_from_host(h_enorm.data(), d_ew.size()), ORBIQ_OK);
        REQUIRE_EQ(d_hw.copy_from_host(h_hnorm.data(), d_hw.size()), ORBIQ_OK);
        REQUIRE_EQ(d_slots.copy_from_host(h_slots.data(), d_slots.size()), ORBIQ_OK);

        const uint64_t seed = orbiq::format::make_rht_seed(0, "eh_proj");
        for (uint32_t rmode : {1u, 2u}) {
            for (int32_t zc : {0, 1}) {
                DevicePtr ph = d_h.ptr(), pc = d_codes.ptr(), pe = d_emb.ptr(), pu = d_unseen.ptr();
                DevicePtr pew = d_ew.ptr(), phw = d_hw.ptr(), psl = d_slots.ptr(), pcat = d_cat.ptr();
                DevicePtr pqi_r = d_xi8_ref.ptr(), pqs_r = d_xsc_ref.ptr(), pqm_r = d_xsum_ref.ptr();
                DevicePtr pqi_f = d_xi8_fus.ptr(), pqs_f = d_xsc_fus.ptr(), pqm_f = d_xsum_fus.ptr();
                int32_t dcode = 0, is_sem = 1, voc = vocab, wf32 = 1, zc_a = zc;
                uint32_t rows = B, d_dim = H, k_dim = K, rm = rmode;
                float eps = 1e-6f;
                uint64_t sd = seed;

                void* cat_args[] = {&ph, &pc, &dcode, &is_sem, &pe, &voc, &pu, &pew, &phw, &wf32, &pcat, &rows, &d_dim, &eps, &zc_a, &psl};
                REQUIRE_EQ(e.drv.launch_kernel(fn_cat, B, 1u, 1u, 128u, 1u, 1u, 0u, e.stream.handle(), cat_args), ORBIQ_OK);
                if (rmode == 1u) {
                    void* r_args[] = {&pcat, &pqi_r, &pqs_r, &pqm_r, &rows, &k_dim, &sd};
                    REQUIRE_EQ(e.drv.launch_kernel(fn_r256, B, n_blk, 1u, 32u, 1u, 1u, 0u, e.stream.handle(), r_args), ORBIQ_OK);
                } else {
                    void* r_args[] = {&pcat, &pqi_r, &pqs_r, &pqm_r, &rows, &sd};
                    REQUIRE_EQ(e.drv.launch_kernel(fn_rfull, B, 1u, 1u, 256u, 1u, 1u, 0u, e.stream.handle(), r_args), ORBIQ_OK);
                }

                void* fus_args[] = {&ph, &pc, &dcode, &is_sem, &pe, &voc, &pu, &pew, &phw, &wf32, &eps, &zc_a, &psl, &pqi_f, &pqs_f, &pqm_f, &rows, &sd, &rm};
                REQUIRE_EQ(e.drv.launch_kernel(fn_fused, B, 1u, 1u, 512u, 1u, 1u, 0u, e.stream.handle(), fus_args), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

                std::vector<int8_t> qi_r(B * K), qi_f(B * K);
                std::vector<float> qsc_r(B * n_blk), qsc_f(B * n_blk);
                std::vector<int32_t> qsm_r(B * n_blk), qsm_f(B * n_blk);
                REQUIRE_EQ(d_xi8_ref.copy_to_host(qi_r.data(), qi_r.size()), ORBIQ_OK);
                REQUIRE_EQ(d_xi8_fus.copy_to_host(qi_f.data(), qi_f.size()), ORBIQ_OK);
                REQUIRE_EQ(d_xsc_ref.copy_to_host(qsc_r.data(), qsc_r.size() * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_xsc_fus.copy_to_host(qsc_f.data(), qsc_f.size() * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_xsum_ref.copy_to_host(qsm_r.data(), qsm_r.size() * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_xsum_fus.copy_to_host(qsm_f.data(), qsm_f.size() * 4u), ORBIQ_OK);

                for (size_t i = 0u; i < qsc_r.size(); ++i) {
                    EXPECT_LE(std::fabs(qsc_r[i] - qsc_f[i]), 1e-5f);
                }
                for (size_t i = 0u; i < qi_r.size(); ++i) {
                    EXPECT_LE(std::abs(static_cast<int>(qi_r[i]) - static_cast<int>(qi_f[i])), 1);
                }
            }
        }
    }

    EXPECT_EQ(e.drv.live_alloc_bytes(), base_live);
}

ORBIQ_TEST(CudaRht, GdnGnormRht256QuantI8K4096Parity) {
    auto& e = env();
    const uint64_t base_live = e.drv.live_alloc_bytes();

    {
        FunctionHandle fn_full = e.reg.get_func("orbiq_gdn_gnorm_rht_quant_i8_k4096");
        FunctionHandle fn_p256 = e.reg.get_func("orbiq_gdn_gnorm_rht256_quant_i8_k4096");
        REQUIRE_TRUE(fn_full != nullptr && fn_p256 != nullptr);

        constexpr uint32_t B = 3u;
        constexpr uint32_t K = 4096u;
        constexpr uint32_t n_blk = K >> 8u;
        constexpr uint32_t norm_dim = 128u;
        std::vector<float> h_y(B * K), h_z(B * K), h_nw(norm_dim);
        fill_det_f32(h_y, 2468ULL);
        fill_det_f32(h_z, 1357ULL);
        fill_det_f32(h_nw, 9753ULL);

        DeviceBuffer d_y, d_z, d_nw, d_q0, d_s0, d_m0, d_q1, d_s1, d_m1;
        REQUIRE_EQ(d_y.allocate(e.drv, h_y.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_z.allocate(e.drv, h_z.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_nw.allocate(e.drv, h_nw.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_q0.allocate(e.drv, B * K), ORBIQ_OK);
        REQUIRE_EQ(d_s0.allocate(e.drv, B * n_blk * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_m0.allocate(e.drv, B * n_blk * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_q1.allocate(e.drv, B * K), ORBIQ_OK);
        REQUIRE_EQ(d_s1.allocate(e.drv, B * n_blk * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_m1.allocate(e.drv, B * n_blk * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_y.copy_from_host(h_y.data(), d_y.size()), ORBIQ_OK);
        REQUIRE_EQ(d_z.copy_from_host(h_z.data(), d_z.size()), ORBIQ_OK);
        REQUIRE_EQ(d_nw.copy_from_host(h_nw.data(), d_nw.size()), ORBIQ_OK);

        const uint64_t seed = orbiq::format::make_rht_seed(0, "gdn_out");
        for (uint32_t rmode : {0u, 1u}) {
            DevicePtr py = d_y.ptr(), pz = d_z.ptr(), pnw = d_nw.ptr();
            DevicePtr pq0 = d_q0.ptr(), ps0 = d_s0.ptr(), pm0 = d_m0.ptr();
            DevicePtr pq1 = d_q1.ptr(), ps1 = d_s1.ptr(), pm1 = d_m1.ptr();
            int32_t nw_f32 = 1;
            float eps = 1e-6f;
            uint32_t rows = B, rm = rmode;
            uint64_t sd = seed;
            void* args0[] = {&py, &pz, &pnw, &nw_f32, &eps, &pq0, &ps0, &pm0, &rows, &sd, &rm};
            void* args1[] = {&py, &pz, &pnw, &nw_f32, &eps, &pq1, &ps1, &pm1, &rows, &sd, &rm};
            REQUIRE_EQ(e.drv.launch_kernel(fn_full, B, 1u, 1u, 512u, 1u, 1u, 0u, e.stream.handle(), args0), ORBIQ_OK);
            REQUIRE_EQ(e.drv.launch_kernel(fn_p256, B, 16u, 1u, 32u, 1u, 1u, 0u, e.stream.handle(), args1), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<int8_t> q0(B * K), q1(B * K);
            std::vector<float> s0(B * n_blk), s1(B * n_blk);
            std::vector<int32_t> m0(B * n_blk), m1(B * n_blk);
            REQUIRE_EQ(d_q0.copy_to_host(q0.data(), q0.size()), ORBIQ_OK);
            REQUIRE_EQ(d_q1.copy_to_host(q1.data(), q1.size()), ORBIQ_OK);
            REQUIRE_EQ(d_s0.copy_to_host(s0.data(), s0.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_s1.copy_to_host(s1.data(), s1.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_m0.copy_to_host(m0.data(), m0.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_m1.copy_to_host(m1.data(), m1.size() * 4u), ORBIQ_OK);

            for (size_t i = 0u; i < q0.size(); ++i) EXPECT_EQ(q0[i], q1[i]);
            for (size_t i = 0u; i < s0.size(); ++i) EXPECT_EQ(s0[i], s1[i]);
            for (size_t i = 0u; i < m0.size(); ++i) EXPECT_EQ(m0[i], m1[i]);
        }
    }

    EXPECT_EQ(e.drv.live_alloc_bytes(), base_live);
}

} // namespace

ORBIQ_TEST_MAIN("test_cuda_rht")
