#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ptx_registry.h"
#include "format/weight_store.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace orbiq::cuda;

int g_failures = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << msg \
                      << "\n";                                                     \
            ++g_failures;                                                          \
            return;                                                                \
        }                                                                          \
    } while (0)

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

// Deterministic pseudo-random normal-ish inputs
void fill_det_f32(std::vector<float>& v, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < v.size(); ++i) {
        s = splitmix64_cpu(s);
        const double u = static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
        v[i] = static_cast<float>((u - 0.5) * 3.0);
    }
}

void test_loc_zero_audit(const CudaDriver& drv, const PtxKernelRegistry& reg) {
    std::cout << "[TEST] Zero-spill audit (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`)\n";
    CHECK(reg.kernel_count() >= 18u, "Expected at least 18 kernels across rht + repack modules");
    for (const auto& ka : reg.all_attributes()) {
        std::cout << "  kernel=" << ka.name << " mod=" << ka.module_name
                  << " arch=" << ka.arch << " loc=" << ka.local_bytes
                  << "B regs=" << ka.num_regs << " smem=" << ka.shared_bytes << "B\n";
        CHECK(ka.local_bytes == 0, "Non-zero local memory spill in " + ka.name);
    }
    const auto tel = drv.query_telemetry();
    std::cout << "  GPU=" << drv.device_info().name
              << " sm_" << drv.device_info().cc_major << drv.device_info().cc_minor
              << " VRAM=" << (drv.device_info().total_vram_bytes / (1024ULL * 1024ULL)) << " MiB"
              << " clock=" << tel.sm_clock_mhz << "MHz temp=" << tel.temp_c << "C\n";
}

void run_rht256_gpu(const CudaDriver& drv, const PtxKernelRegistry& reg,
                    DevicePtr d_in, DevicePtr d_out, uint32_t rows, uint32_t K,
                    uint64_t seed, int inverse, StreamHandle stream) {
    FunctionHandle fn = reg.get_func("rht256_f32_kernel");
    void* args[] = {&d_in, &d_out, &rows, &K, &seed, &inverse};
    const uint32_t n_blk = K / 256u;
    const auto st = drv.launch_kernel(fn, rows, n_blk, 1u, 32u, 1u, 1u, 0u, stream, args);
    CHECK(st == ORBIQ_OK, "rht256_f32_kernel launch failed: " + drv.last_error());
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
        void* args[] = {&d_in, &d_out, &rows, &seed, &inverse};
        const auto st = drv.launch_kernel(fn, rows, 1u, 1u, n_thr, 1u, 1u, 0u, stream, args);
        CHECK(st == ORBIQ_OK, std::string(kname) + " launch failed: " + drv.last_error());
        return;
    }

    // Generic power-of-2 K > 4096 (e.g. K = 8192)
    uint32_t n_blk = K / 256u;
    const float inv_sqrt_blk = 1.0f / std::sqrt(static_cast<float>(n_blk));
    FunctionHandle fn_stage = reg.get_func("fwht_blk_stage_f32");
    if (!inverse) {
        run_rht256_gpu(drv, reg, d_in, d_out, rows, K, seed, 0, stream);
        for (uint32_t step = 1u; step < n_blk; step <<= 1u) {
            float sc = (step * 2u == n_blk) ? inv_sqrt_blk : 1.0f;
            void* args[] = {&d_out, &rows, &n_blk, &step, &sc};
            const auto st = drv.launch_kernel(fn_stage, rows, n_blk / 2u, 1u, 256u, 1u, 1u, 0u, stream, args);
            CHECK(st == ORBIQ_OK, "fwht_blk_stage_f32 failed: " + drv.last_error());
        }
    } else {
        DeviceBuffer tmp;
        CHECK(tmp.allocate(drv, static_cast<size_t>(rows) * K * sizeof(float)) == ORBIQ_OK, "tmp alloc failed");
        CHECK(drv.memcpy_dtod_async(tmp.ptr(), d_in, static_cast<size_t>(rows) * K * sizeof(float), stream) == ORBIQ_OK, "dtod failed");
        DevicePtr p = tmp.ptr();
        for (uint32_t step = 1u; step < n_blk; step <<= 1u) {
            float sc = (step * 2u == n_blk) ? inv_sqrt_blk : 1.0f;
            void* args[] = {&p, &rows, &n_blk, &step, &sc};
            const auto st = drv.launch_kernel(fn_stage, rows, n_blk / 2u, 1u, 256u, 1u, 1u, 0u, stream, args);
            CHECK(st == ORBIQ_OK, "fwht_blk_stage_f32 inv failed: " + drv.last_error());
        }
        run_rht256_gpu(drv, reg, tmp.ptr(), d_out, rows, K, seed, 1, stream);
        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync failed");
    }
}

void test_rht_parity_and_roundtrip(const CudaDriver& drv, const PtxKernelRegistry& reg, StreamHandle stream) {
    std::cout << "[TEST] RHT-256 & RHT-Full forward/inverse CPU parity & roundtrip\n";
    const uint64_t seed = orbiq::format::make_rht_seed(0, "gate");
    CHECK(seed == 6741819538770190798ULL,
          "make_rht_seed(0, 'gate') mismatch vs real model.omoe");

    const uint32_t rht256_ks[] = {512u, 2048u, 4096u, 6144u};
    for (uint32_t K : rht256_ks) {
        const uint32_t rows = 4u;
        std::vector<float> h_x(rows * K), h_fwd_gpu(rows * K), h_rec_gpu(rows * K), h_fwd_cpu(rows * K);
        fill_det_f32(h_x, 1000ULL + K);
        rht256_cpu(h_x.data(), h_fwd_cpu.data(), rows, K, seed, false);

        DeviceBuffer d_x, d_fwd, d_rec;
        CHECK(d_x.allocate(drv, h_x.size() * sizeof(float)) == ORBIQ_OK, "alloc d_x");
        CHECK(d_fwd.allocate(drv, h_x.size() * sizeof(float)) == ORBIQ_OK, "alloc d_fwd");
        CHECK(d_rec.allocate(drv, h_x.size() * sizeof(float)) == ORBIQ_OK, "alloc d_rec");
        CHECK(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)) == ORBIQ_OK, "htod");

        run_rht256_gpu(drv, reg, d_x.ptr(), d_fwd.ptr(), rows, K, seed, 0, stream);
        run_rht256_gpu(drv, reg, d_fwd.ptr(), d_rec.ptr(), rows, K, seed, 1, stream);
        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync");

        CHECK(d_fwd.copy_to_host(h_fwd_gpu.data(), h_fwd_gpu.size() * sizeof(float)) == ORBIQ_OK, "dtoh fwd");
        CHECK(d_rec.copy_to_host(h_rec_gpu.data(), h_rec_gpu.size() * sizeof(float)) == ORBIQ_OK, "dtoh rec");

        const float err_fwd = max_abs_diff(h_fwd_gpu, h_fwd_cpu);
        const float err_rec = max_abs_diff(h_rec_gpu, h_x);
        std::cout << "  RHT-256  K=" << K << " fwd_err=" << err_fwd << " roundtrip_err=" << err_rec << "\n";
        CHECK(err_fwd <= 1e-5f, "RHT-256 forward error > 1e-5");
        CHECK(err_rec <= 1e-5f, "RHT-256 roundtrip error > 1e-5");
    }

    const uint32_t rht_full_ks[] = {256u, 512u, 1024u, 2048u, 4096u, 8192u};
    for (uint32_t K : rht_full_ks) {
        const uint32_t rows = 4u;
        std::vector<float> h_x(rows * K), h_fwd_gpu(rows * K), h_rec_gpu(rows * K), h_fwd_cpu(rows * K);
        fill_det_f32(h_x, 2000ULL + K);
        rht_full_cpu(h_x.data(), h_fwd_cpu.data(), rows, K, seed, false);

        DeviceBuffer d_x, d_fwd, d_rec;
        CHECK(d_x.allocate(drv, h_x.size() * sizeof(float)) == ORBIQ_OK, "alloc d_x");
        CHECK(d_fwd.allocate(drv, h_x.size() * sizeof(float)) == ORBIQ_OK, "alloc d_fwd");
        CHECK(d_rec.allocate(drv, h_x.size() * sizeof(float)) == ORBIQ_OK, "alloc d_rec");
        CHECK(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)) == ORBIQ_OK, "htod");

        run_rht_full_gpu(drv, reg, d_x.ptr(), d_fwd.ptr(), rows, K, seed, 0, stream);
        run_rht_full_gpu(drv, reg, d_fwd.ptr(), d_rec.ptr(), rows, K, seed, 1, stream);
        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync");

        CHECK(d_fwd.copy_to_host(h_fwd_gpu.data(), h_fwd_gpu.size() * sizeof(float)) == ORBIQ_OK, "dtoh fwd");
        CHECK(d_rec.copy_to_host(h_rec_gpu.data(), h_rec_gpu.size() * sizeof(float)) == ORBIQ_OK, "dtoh rec");

        const float err_fwd = max_abs_diff(h_fwd_gpu, h_fwd_cpu);
        const float err_rec = max_abs_diff(h_rec_gpu, h_x);
        std::cout << "  RHT-Full K=" << K << " fwd_err=" << err_fwd << " roundtrip_err=" << err_rec << "\n";
        CHECK(err_fwd <= 1e-5f, "RHT-Full forward error > 1e-5");
        CHECK(err_rec <= 1e-5f, "RHT-Full roundtrip error > 1e-5");
    }

    // Exact golden values cross-checked against Python `orbiq_moe.rht.{rht_256,rht_full}_forward`
    // on x[i] = i * 0.001f - 1.0f (K=2048, seed=make_rht_seed(0, "gate") = 6741819538770190798).
    {
        const uint32_t K = 2048u;
        std::vector<float> h_x(K), h_y256(K), h_yfull(K);
        for (uint32_t i = 0; i < K; ++i) h_x[i] = static_cast<float>(i) * 0.001f - 1.0f;

        DeviceBuffer d_x, d_y256, d_yfull;
        CHECK(d_x.allocate(drv, K * sizeof(float)) == ORBIQ_OK, "alloc golden x");
        CHECK(d_y256.allocate(drv, K * sizeof(float)) == ORBIQ_OK, "alloc golden y256");
        CHECK(d_yfull.allocate(drv, K * sizeof(float)) == ORBIQ_OK, "alloc golden yfull");
        CHECK(d_x.copy_from_host(h_x.data(), K * sizeof(float)) == ORBIQ_OK, "htod golden");

        run_rht256_gpu(drv, reg, d_x.ptr(), d_y256.ptr(), 1u, K, seed, 0, stream);
        run_rht_full_gpu(drv, reg, d_x.ptr(), d_yfull.ptr(), 1u, K, seed, 0, stream);
        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync golden");
        CHECK(d_y256.copy_to_host(h_y256.data(), K * sizeof(float)) == ORBIQ_OK, "dtoh y256");
        CHECK(d_yfull.copy_to_host(h_yfull.data(), K * sizeof(float)) == ORBIQ_OK, "dtoh yfull");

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
        std::cout << "  orbiq_moe.rht Python golden max_abs=" << err_g << "\n";
        CHECK(err_g <= 1e-5f, "orbiq_moe.rht Python golden mismatch > 1e-5");
    }
}

void test_quant_zero_block_and_parity(const CudaDriver& drv, const PtxKernelRegistry& reg, StreamHandle stream) {
    std::cout << "[TEST] Review Focus #2: rht256_quant_i8 zero-block safety + RHT-Full quant parity\n";
    const uint32_t rows = 2u;
    const uint32_t K = 2048u;
    const uint32_t n_blk = K / 256u;
    const uint64_t seed = orbiq::format::make_rht_seed(1, "gate");

    // Row 0: block 0 = ALL ZEROS, block 1 = normal, block 2 = ALL ZEROS, rest normal
    // Row 1: ALL ZEROS across entire row
    std::vector<float> h_x(rows * K, 0.0f);
    fill_det_f32(h_x, 9999ULL);
    for (uint32_t j = 0; j < 256u; ++j) {
        h_x[0 * 256u + j] = 0.0f;
        h_x[2 * 256u + j] = 0.0f;
    }
    for (uint32_t j = 0; j < K; ++j) {
        h_x[K + j] = 0.0f;
    }

    DeviceBuffer d_x, d_q, d_sc, d_sum;
    CHECK(d_x.allocate(drv, rows * K * sizeof(float)) == ORBIQ_OK, "alloc d_x");
    CHECK(d_q.allocate(drv, rows * K * sizeof(int8_t)) == ORBIQ_OK, "alloc d_q");
    CHECK(d_sc.allocate(drv, rows * n_blk * sizeof(float)) == ORBIQ_OK, "alloc d_sc");
    CHECK(d_sum.allocate(drv, rows * n_blk * sizeof(int32_t)) == ORBIQ_OK, "alloc d_sum");
    CHECK(d_x.copy_from_host(h_x.data(), rows * K * sizeof(float)) == ORBIQ_OK, "htod");

    // Test rht256_quant_i8_sum_kernel
    {
        FunctionHandle fn = reg.get_func("rht256_quant_i8_sum_kernel");
        DevicePtr px = d_x.ptr(), pq = d_q.ptr(), psc = d_sc.ptr(), psum = d_sum.ptr();
        uint32_t nb = rows, kd = K;
        uint64_t sd = seed;
        void* args[] = {&px, &pq, &psc, &psum, &nb, &kd, &sd};
        CHECK(drv.launch_kernel(fn, rows, n_blk, 1u, 32u, 1u, 1u, 0u, stream, args) == ORBIQ_OK, "launch");
        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync");

        std::vector<int8_t> h_q(rows * K);
        std::vector<float> h_sc(rows * n_blk);
        std::vector<int32_t> h_sum(rows * n_blk);
        CHECK(d_q.copy_to_host(h_q.data(), h_q.size()) == ORBIQ_OK, "dtoh q");
        CHECK(d_sc.copy_to_host(h_sc.data(), h_sc.size() * sizeof(float)) == ORBIQ_OK, "dtoh sc");
        CHECK(d_sum.copy_to_host(h_sum.data(), h_sum.size() * sizeof(int32_t)) == ORBIQ_OK, "dtoh sum");

        // Verify zero blocks in row 0 (blocks 0, 2) and all blocks in row 1
        CHECK(h_sc[0] == 0.0f && !std::isnan(h_sc[0]) && h_sum[0] == 0, "Row 0 block 0 not clean zero");
        CHECK(h_sc[2] == 0.0f && !std::isnan(h_sc[2]) && h_sum[2] == 0, "Row 0 block 2 not clean zero");
        for (uint32_t j = 0; j < 256u; ++j) {
            CHECK(h_q[j] == 0 && h_q[2 * 256u + j] == 0, "Zero block produced non-zero q");
        }
        for (uint32_t b = 0; b < n_blk; ++b) {
            CHECK(h_sc[n_blk + b] == 0.0f && h_sum[n_blk + b] == 0, "All-zero row 1 scale/sum not zero");
        }
        // Verify exact int32 sum_x matches sum of int8 elements on every block
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t b = 0; b < n_blk; ++b) {
                int32_t acc = 0;
                for (uint32_t j = 0; j < 256u; ++j) {
                    acc += static_cast<int32_t>(h_q[(r * K) + b * 256u + j]);
                }
                CHECK(acc == h_sum[r * n_blk + b], "sum_x mismatch");
            }
        }
        // Verify dequantized values match CPU rht256 within int8 quant step
        std::vector<float> h_ref(rows * K);
        rht256_cpu(h_x.data(), h_ref.data(), rows, K, seed, false);
        float max_qerr = 0.0f;
        for (uint32_t b = 0; b < n_blk; ++b) {
            float sc = h_sc[b];
            for (uint32_t j = 0; j < 256u; ++j) {
                const float dq = static_cast<float>(h_q[b * 256u + j]) * sc;
                max_qerr = std::max(max_qerr, std::fabs(dq - h_ref[b * 256u + j]));
                // Exact round-trip check vs CPU quantization
                if (sc > 0.0f) {
                    CHECK(std::fabs(dq - h_ref[b * 256u + j]) <= 0.51f * sc + 1e-5f, "quant error too large");
                }
            }
        }
        std::cout << "  rht256_quant_i8 zero-block PASS, max_qerr=" << max_qerr << "\n";
    }

    // Test rht_full_quant_i8_k2048 on row 0 (normal) + row 1 (all-zero)
    {
        FunctionHandle fn = reg.get_func("rht_full_quant_i8_k2048");
        DevicePtr px = d_x.ptr(), pq = d_q.ptr(), psc = d_sc.ptr(), psum = d_sum.ptr();
        uint32_t nb = rows;
        uint64_t sd = seed;
        void* args[] = {&px, &pq, &psc, &psum, &nb, &sd};
        CHECK(drv.launch_kernel(fn, rows, 1u, 1u, 256u, 1u, 1u, 0u, stream, args) == ORBIQ_OK, "launch k2048");
        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync");

        std::vector<int8_t> h_q(rows * K);
        std::vector<float> h_sc(rows * n_blk);
        std::vector<int32_t> h_sum(rows * n_blk);
        CHECK(d_q.copy_to_host(h_q.data(), h_q.size()) == ORBIQ_OK, "dtoh q");
        CHECK(d_sc.copy_to_host(h_sc.data(), h_sc.size() * sizeof(float)) == ORBIQ_OK, "dtoh sc");
        CHECK(d_sum.copy_to_host(h_sum.data(), h_sum.size() * sizeof(int32_t)) == ORBIQ_OK, "dtoh sum");

        for (uint32_t b = 0; b < n_blk; ++b) {
            CHECK(h_sc[n_blk + b] == 0.0f && h_sum[n_blk + b] == 0, "RHT-Full all-zero row 1 not clean zero");
        }
        std::vector<float> h_ref(rows * K);
        rht_full_cpu(h_x.data(), h_ref.data(), rows, K, seed, false);
        for (uint32_t b = 0; b < n_blk; ++b) {
            const float sc = h_sc[b];
            int32_t acc = 0;
            for (uint32_t j = 0; j < 256u; ++j) {
                acc += static_cast<int32_t>(h_q[b * 256u + j]);
                const float dq = static_cast<float>(h_q[b * 256u + j]) * sc;
                CHECK(std::fabs(dq - h_ref[b * 256u + j]) <= 0.51f * sc + 1e-5f, "RHT-Full quant mismatch");
            }
            CHECK(acc == h_sum[b], "RHT-Full sum_x mismatch");
        }
        std::cout << "  rht_full_quant_i8_k2048 PASS\n";
    }
}

void test_repack_bit_exact(const CudaDriver& drv, const PtxKernelRegistry& reg, StreamHandle stream) {
    std::cout << "[TEST] Repack Q2/Q4 payloads & Q4 scales bit-exact layout check\n";
    // Include real L0 non-32-aligned M (e.g. 93, 232, 510) and aligned M (64)
    const uint32_t ms[] = {64u, 93u, 232u, 510u};
    for (uint32_t M : ms) {
        const uint32_t K = 2048u;
        const uint32_t mt_cnt = (M + 31u) / 32u;
        const uint32_t n_b256 = K / 256u;

        // 1. Q2 payload: [M, K/16] u32 -> [mt_cnt, n_b256, 4, 32, 4] u32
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
            CHECK(d_in.allocate(drv, h_in.size() * sizeof(uint32_t)) == ORBIQ_OK, "alloc q2 in");
            CHECK(d_out.allocate(drv, h_ref.size() * sizeof(uint32_t)) == ORBIQ_OK, "alloc q2 out");
            CHECK(d_in.copy_from_host(h_in.data(), h_in.size() * sizeof(uint32_t)) == ORBIQ_OK, "htod q2");

            FunctionHandle fn = reg.get_func("repack_q2_tiles_u32");
            DevicePtr pi = d_in.ptr(), po = d_out.ptr();
            uint32_t m_arg = M, k_arg = K;
            void* args[] = {&pi, &po, &m_arg, &k_arg};
            CHECK(drv.launch_kernel(fn, mt_cnt, n_b256, 1u, 128u, 1u, 1u, 0u, stream, args) == ORBIQ_OK, "launch q2");
            CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync q2");

            std::vector<uint32_t> h_gpu(h_ref.size());
            CHECK(d_out.copy_to_host(h_gpu.data(), h_gpu.size() * sizeof(uint32_t)) == ORBIQ_OK, "dtoh q2");
            CHECK(h_gpu == h_ref, "repack_q2_tiles_u32 bit mismatch for M=" + std::to_string(M));
        }

        // 2. Q4 payload: [M, K/8] u32 -> [mt_cnt, n_b256, 8, 32, 4] u32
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
            CHECK(d_in.allocate(drv, h_in.size() * sizeof(uint32_t)) == ORBIQ_OK, "alloc q4 in");
            CHECK(d_out.allocate(drv, h_ref.size() * sizeof(uint32_t)) == ORBIQ_OK, "alloc q4 out");
            CHECK(d_in.copy_from_host(h_in.data(), h_in.size() * sizeof(uint32_t)) == ORBIQ_OK, "htod q4");

            FunctionHandle fn = reg.get_func("repack_q4_tiles_u32");
            DevicePtr pi = d_in.ptr(), po = d_out.ptr();
            uint32_t m_arg = M, k_arg = K;
            void* args[] = {&pi, &po, &m_arg, &k_arg};
            CHECK(drv.launch_kernel(fn, mt_cnt, n_b256, 1u, 256u, 1u, 1u, 0u, stream, args) == ORBIQ_OK, "launch q4");
            CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync q4");

            std::vector<uint32_t> h_gpu(h_ref.size());
            CHECK(d_out.copy_to_host(h_gpu.data(), h_gpu.size() * sizeof(uint32_t)) == ORBIQ_OK, "dtoh q4");
            CHECK(h_gpu == h_ref, "repack_q4_tiles_u32 bit mismatch for M=" + std::to_string(M));
        }

        // 3. Q4 scales: [M, n_b256] u16 -> [mt_cnt, n_b256, 32] u16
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
            CHECK(d_in.allocate(drv, h_in.size() * sizeof(uint16_t)) == ORBIQ_OK, "alloc q4s in");
            CHECK(d_out.allocate(drv, h_ref.size() * sizeof(uint16_t)) == ORBIQ_OK, "alloc q4s out");
            CHECK(d_in.copy_from_host(h_in.data(), h_in.size() * sizeof(uint16_t)) == ORBIQ_OK, "htod q4s");

            FunctionHandle fn = reg.get_func("repack_q4_scales_u16");
            DevicePtr pi = d_in.ptr(), po = d_out.ptr();
            uint32_t m_arg = M, k_arg = K;
            void* args[] = {&pi, &po, &m_arg, &k_arg};
            const uint32_t gy = (n_b256 + 7u) / 8u;
            CHECK(drv.launch_kernel(fn, mt_cnt, gy, 1u, 256u, 1u, 1u, 0u, stream, args) == ORBIQ_OK, "launch q4s");
            CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync q4s");

            std::vector<uint16_t> h_gpu(h_ref.size());
            CHECK(d_out.copy_to_host(h_gpu.data(), h_gpu.size() * sizeof(uint16_t)) == ORBIQ_OK, "dtoh q4s");
            CHECK(h_gpu == h_ref, "repack_q4_scales_u16 bit mismatch for M=" + std::to_string(M));
        }
    }
    std::cout << "  repack_q2_tiles_u32 / repack_q4_tiles_u32 / repack_q4_scales_u16 PASS (bit-exact)\n";
}

void test_moe_down_prep_mixed_compacted(const CudaDriver& drv, const PtxKernelRegistry& reg, StreamHandle stream) {
    std::cout << "[TEST] Device-indexed rht_moe_down_prep (mixed n_active=0, dk=256, dk=512)\n";
    const uint32_t inter_stride = 512u;
    const uint32_t n_slots = 3u;
    const uint64_t seed = orbiq::format::make_rht_seed(0, "down");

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
    CHECK(d_tbl.allocate(drv, table.size() * sizeof(DeviceExpertSlot)) == ORBIQ_OK, "alloc tbl");
    CHECK(d_ids.allocate(drv, topk.size() * sizeof(int32_t)) == ORBIQ_OK, "alloc ids");
    CHECK(d_in.allocate(drv, h_in.size() * sizeof(float)) == ORBIQ_OK, "alloc in");
    CHECK(d_out_f32.allocate(drv, h_in.size() * sizeof(float)) == ORBIQ_OK, "alloc out f32");
    CHECK(d_out_i8.allocate(drv, h_in.size() * sizeof(int8_t)) == ORBIQ_OK, "alloc out i8");
    CHECK(d_out_sc.allocate(drv, n_slots * 2u * sizeof(float)) == ORBIQ_OK, "alloc out sc");
    CHECK(d_out_sum.allocate(drv, n_slots * 2u * sizeof(int32_t)) == ORBIQ_OK, "alloc out sum");

    CHECK(d_tbl.copy_from_host(table.data(), table.size() * sizeof(DeviceExpertSlot)) == ORBIQ_OK, "htod tbl");
    CHECK(d_ids.copy_from_host(topk.data(), topk.size() * sizeof(int32_t)) == ORBIQ_OK, "htod ids");
    CHECK(d_in.copy_from_host(h_in.data(), h_in.size() * sizeof(float)) == ORBIQ_OK, "htod in");

    // 1. FP32 path (`rht_moe_down_prep_f32_512`)
    {
        FunctionHandle fn = reg.get_func("rht_moe_down_prep_f32_512");
        DevicePtr pt = d_tbl.ptr(), pi = d_ids.ptr(), pin = d_in.ptr(), pout = d_out_f32.ptr();
        uint32_t ns = n_slots, istr = inter_stride, mode = static_cast<uint32_t>(OMOE_RHT_FULL);
        uint64_t sd = seed;
        void* args[] = {&pt, &pi, &pin, &pout, &ns, &istr, &sd, &mode};
        CHECK(drv.launch_kernel(fn, n_slots, 1u, 1u, 64u, 1u, 1u, 0u, stream, args) == ORBIQ_OK, "launch prep f32");
        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync");

        std::vector<float> h_gpu(n_slots * inter_stride);
        CHECK(d_out_f32.copy_to_host(h_gpu.data(), h_gpu.size() * sizeof(float)) == ORBIQ_OK, "dtoh");

        // Slot 0 (n_active == 0): exact zeros
        for (uint32_t j = 0; j < 512u; ++j) CHECK(h_gpu[j] == 0.0f, "slot 0 f32 not zero");
        // Slot 1 (dk == 256): exact RHT-256 on first 256, zeros on [256..512)
        std::vector<float> ref1(256u);
        rht256_cpu(h_in.data() + inter_stride, ref1.data(), 1u, 256u, seed, false);
        float err1 = 0.0f;
        for (uint32_t j = 0; j < 256u; ++j) err1 = std::max(err1, std::fabs(h_gpu[inter_stride + j] - ref1[j]));
        CHECK(err1 <= 1e-5f, "slot 1 dk=256 RHT mismatch");
        for (uint32_t j = 256u; j < 512u; ++j) CHECK(h_gpu[inter_stride + j] == 0.0f, "slot 1 tail not zero");
        // Slot 2 (dk == 512): exact RHT-Full(512)
        std::vector<float> ref2(512u);
        rht_full_cpu(h_in.data() + 2 * inter_stride, ref2.data(), 1u, 512u, seed, false);
        float err2 = 0.0f;
        for (uint32_t j = 0; j < 512u; ++j) err2 = std::max(err2, std::fabs(h_gpu[2 * inter_stride + j] - ref2[j]));
        CHECK(err2 <= 1e-5f, "slot 2 dk=512 RHT-Full mismatch");
        std::cout << "  rht_moe_down_prep_f32_512 PASS (err1=" << err1 << ", err2=" << err2 << ")\n";
    }

    // 2. Q2 i8 path (`rht_moe_down_prep_q2_512`)
    {
        FunctionHandle fn = reg.get_func("rht_moe_down_prep_q2_512");
        DevicePtr pt = d_tbl.ptr(), pi = d_ids.ptr(), pin = d_in.ptr();
        DevicePtr pq = d_out_i8.ptr(), psc = d_out_sc.ptr(), psum = d_out_sum.ptr();
        uint32_t ns = n_slots, istr = inter_stride, mode = static_cast<uint32_t>(OMOE_RHT_FULL);
        uint64_t sd = seed;
        void* args[] = {&pt, &pi, &pin, &pq, &psc, &psum, &ns, &istr, &sd, &mode};
        CHECK(drv.launch_kernel(fn, n_slots, 1u, 1u, 64u, 1u, 1u, 0u, stream, args) == ORBIQ_OK, "launch prep q2");
        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync");

        std::vector<int8_t> h_q(n_slots * inter_stride);
        std::vector<float> h_sc(n_slots * 2u);
        std::vector<int32_t> h_sum(n_slots * 2u);
        CHECK(d_out_i8.copy_to_host(h_q.data(), h_q.size()) == ORBIQ_OK, "dtoh q");
        CHECK(d_out_sc.copy_to_host(h_sc.data(), h_sc.size() * sizeof(float)) == ORBIQ_OK, "dtoh sc");
        CHECK(d_out_sum.copy_to_host(h_sum.data(), h_sum.size() * sizeof(int32_t)) == ORBIQ_OK, "dtoh sum");

        CHECK(h_sc[0] == 0.0f && h_sc[1] == 0.0f && h_sum[0] == 0 && h_sum[1] == 0, "slot 0 q2 scales/sum not zero");
        CHECK(h_sc[2] > 0.0f && h_sc[3] == 0.0f && h_sum[3] == 0, "slot 1 dk=256 block 1 not zero");
        CHECK(h_sc[4] > 0.0f && h_sc[5] > 0.0f, "slot 2 dk=512 scales must be positive");
        std::cout << "  rht_moe_down_prep_q2_512 PASS\n";
    }
}

} // namespace

int main() {
    CudaDriver drv;
    std::string err;
    if (drv.open(0, &err) != ORBIQ_OK) {
        std::cerr << "[FAIL] CudaDriver::open failed: " << err << "\n";
        return 1;
    }

    PtxKernelRegistry reg;
    if (reg.load_all(drv, /*enforce_zero_local=*/true, &err) != ORBIQ_OK) {
        std::cerr << "[FAIL] PtxKernelRegistry::load_all failed: " << err << "\n";
        return 1;
    }

    CudaStream stream;
    if (stream.create(drv) != ORBIQ_OK) {
        std::cerr << "[FAIL] CudaStream::create failed: " << drv.last_error() << "\n";
        return 1;
    }

    test_loc_zero_audit(drv, reg);
    test_rht_parity_and_roundtrip(drv, reg, stream.handle());
    test_quant_zero_block_and_parity(drv, reg, stream.handle());
    test_repack_bit_exact(drv, reg, stream.handle());
    test_moe_down_prep_mixed_compacted(drv, reg, stream.handle());

    // RAII move-semantics audit (moved-from objects must report closed/empty)
    {
        CudaStream s2 = std::move(stream);
        if (stream.valid() || !s2.valid()) {
            std::cerr << "[FAIL] CudaStream moved-from state invalid\n";
            ++g_failures;
        }
        DeviceBuffer b1;
        if (b1.allocate(drv, 256u) != ORBIQ_OK) {
            std::cerr << "[FAIL] DeviceBuffer allocate failed\n";
            ++g_failures;
        }
        DeviceBuffer b2 = std::move(b1);
        if (!b1.empty() || b1.ptr() != 0ULL || b2.empty()) {
            std::cerr << "[FAIL] DeviceBuffer moved-from state invalid\n";
            ++g_failures;
        }
        PtxKernelRegistry reg2 = std::move(reg);
        if (reg.kernel_count() != 0u || reg.module_count() != 0u || reg2.kernel_count() < 18u) {
            std::cerr << "[FAIL] PtxKernelRegistry moved-from state invalid\n";
            ++g_failures;
        }
    }

    if (g_failures > 0) {
        std::cerr << "[SUMMARY] test_cuda_rht FAILED (" << g_failures << " failure(s))\n";
        return 1;
    }
    std::cout << "[SUMMARY] test_cuda_rht PASSED (100% loc=0B, parity<=1e-5, zero-block & repack verified)\n";
    return 0;
}
