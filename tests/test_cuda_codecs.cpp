#include "backend/cuda/cuda_codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ptx_registry.h"
#include "format/omoe_reader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace orbiq::cuda;
using namespace orbiq::format;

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

// Exact IEEE-754 binary16 -> binary32 conversion (CPU reference)
float fp16_to_f32_cpu(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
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
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint64_t splitmix64_cpu(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

void fill_det_f32(std::vector<float>& v, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < v.size(); ++i) {
        s = splitmix64_cpu(s);
        const double u = static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
        v[i] = static_cast<float>((u - 0.5) * 1.5);
    }
}

void make_signs_cpu(uint32_t K, uint64_t seed, std::vector<float>& signs) {
    signs.assign(K, 1.0f);
    if (seed == 0ULL) return;
    const uint32_t n_blk = K / 256u;
    for (uint32_t b = 0; b < n_blk; ++b) {
        for (uint32_t w = 0; w < 4u; ++w) {
            const uint64_t mask = splitmix64_cpu(seed ^ ((static_cast<uint64_t>(b) << 2u) | w));
            for (uint32_t bit = 0; bit < 64u; ++bit) {
                if ((mask >> bit) & 1ULL) signs[b * 256u + w * 64u + bit] = -1.0f;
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

void apply_rht_cpu(const float* in, float* out, uint32_t rows, uint32_t K,
                   uint64_t seed, omoe_rht_mode_t mode, bool inverse) {
    if (mode == OMOE_RHT_NONE || seed == 0ULL) {
        std::memcpy(out, in, static_cast<size_t>(rows) * K * sizeof(float));
        return;
    }
    std::vector<float> signs;
    make_signs_cpu(K, seed, signs);
    const uint32_t n_blk = K / 256u;
    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = in + static_cast<size_t>(r) * K;
        float*       yr = out + static_cast<size_t>(r) * K;
        if (!inverse) {
            for (uint32_t i = 0; i < K; ++i) yr[i] = xr[i] * signs[i];
            if (mode == OMOE_RHT_256) {
                for (uint32_t b = 0; b < n_blk; ++b) fwht_inplace_cpu(yr + b * 256u, 256u);
            } else {
                fwht_inplace_cpu(yr, K);
            }
        } else {
            std::memcpy(yr, xr, K * sizeof(float));
            if (mode == OMOE_RHT_256) {
                for (uint32_t b = 0; b < n_blk; ++b) fwht_inplace_cpu(yr + b * 256u, 256u);
            } else {
                fwht_inplace_cpu(yr, K);
            }
            for (uint32_t i = 0; i < K; ++i) yr[i] *= signs[i];
        }
    }
}

// CPU exact decode of rotated Q2_IHT_F12 (L16_FSH5) weight matrix [M, K] (in RHT domain!)
std::vector<float> dequant_rot_alu_f12_cpu(
    const uint32_t* payload, const uint16_t* scales, float gamma,
    uint32_t M, uint32_t K, uint32_t tr_mask = 0xFFFFu, uint32_t fold_sh = 5u
) {
    const uint32_t n_words = K / 16u;
    std::vector<float> W(static_cast<size_t>(M) * K);
    const uint32_t shifts[8] = {28u, 24u, 20u, 16u, 12u, 8u, 4u, 0u};
    for (uint32_t r = 0; r < M; ++r) {
        const float sc = fp16_to_f32_cpu(scales[r]) * gamma;
        const uint32_t* rw = payload + static_cast<size_t>(r) * n_words;
        uint32_t prev = 0u;
        for (uint32_t w = 0; w < n_words; ++w) {
            const uint32_t cur = rw[w];
            for (uint32_t s = 0; s < 8u; ++s) {
                const uint32_t bi = shifts[s];
                uint32_t tr = (bi > 16u) ? ((cur >> bi) | (prev << (32u - bi))) : (cur >> bi);
                tr &= tr_mask;
                const uint32_t f = (tr ^ ((tr >> fold_sh) & 0xFF8u)) & 4095u;
                uint32_t h = f * 0x27D4EB2Du;
                h ^= (h >> 13u);
                const uint32_t b0 = h & 0xFFu;
                const uint32_t b1 = (h >> 8u) & 0xFFu;
                const uint32_t b2 = (h >> 16u) & 0xFFu;
                const uint32_t b3 = (h >> 24u) & 0xFFu;
                const int32_t w0 = static_cast<int32_t>((b0 & 15u) + (b0 >> 4u) + (b2 & 15u) + (b2 >> 4u)) - 30;
                const int32_t w1 = static_cast<int32_t>((b1 & 15u) + (b1 >> 4u) + (b3 & 15u) + (b3 >> 4u)) - 30;
                const size_t base = static_cast<size_t>(r) * K + w * 16u + s * 2u;
                W[base + 0u] = static_cast<float>(w0) * sc;
                W[base + 1u] = static_cast<float>(w1) * sc;
            }
            prev = cur;
        }
    }
    return W;
}

// CPU exact decode of rotated Q4_KWT_L16 weight matrix [M, K] (in RHT domain!)
std::vector<float> dequant_rot_q4_l16_cpu(
    const uint32_t* payload, const uint16_t* scales,
    const uint16_t* icdf_h16, uint32_t M, uint32_t K
) {
    const uint32_t n_words = K / 8u;
    const uint32_t n_b256  = K / 256u;
    const uint32_t shifts[8] = {28u, 24u, 20u, 16u, 12u, 8u, 4u, 0u};
    std::vector<float> W(static_cast<size_t>(M) * K);
    for (uint32_t r = 0; r < M; ++r) {
        const uint32_t* rw = payload + static_cast<size_t>(r) * n_words;
        const uint16_t* rs = scales  + static_cast<size_t>(r) * n_b256;
        uint32_t prev = 0u;
        for (uint32_t w = 0; w < n_words; ++w) {
            const uint32_t cur = rw[w];
            const float sc = fp16_to_f32_cpu(rs[w / 32u]);
            for (uint32_t s = 0; s < 8u; ++s) {
                const uint32_t bi = shifts[s];
                const uint32_t tr = ((bi > 16u) ? ((cur >> bi) | (prev << (32u - bi))) : (cur >> bi)) & 0xFFFFu;
                const uint32_t idx = (tr * 0x9E3779B1u) >> 21u;
                W[static_cast<size_t>(r) * K + w * 8u + s] = fp16_to_f32_cpu(icdf_h16[idx]) * sc;
            }
            prev = cur;
        }
    }
    return W;
}

// CPU reference for `Y[N, M] = X_dequant[N, K] @ W_rot[M, K]^T`
std::vector<float> matmul_nt_cpu(const std::vector<float>& X, const std::vector<float>& W,
                                 uint32_t N, uint32_t M, uint32_t K) {
    std::vector<float> Y(static_cast<size_t>(N) * M, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t m = 0; m < M; ++m) {
            double acc = 0.0;
            const float* xr = X.data() + static_cast<size_t>(n) * K;
            const float* wr = W.data() + static_cast<size_t>(m) * K;
            for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(xr[k]) * wr[k];
            Y[static_cast<size_t>(n) * M + m] = static_cast<float>(acc);
        }
    }
    return Y;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

// Upload a row-major OmoeTensorView to GPU and repack into warp tiles (+ tiled scales for Q4).
struct GpuPackedTensor {
    DeviceBuffer w_tiles;
    DeviceBuffer scales;
    uint32_t M = 0u;
    uint32_t K = 0u;
};

GpuPackedTensor upload_and_repack(
    const CudaDriver& drv,
    CudaCodecBackend& backend,
    const OmoeTensorView& tv,
    StreamHandle stream
) {
    GpuPackedTensor out{};
    out.M = static_cast<uint32_t>(tv.shape[0]);
    out.K = static_cast<uint32_t>(tv.shape[1]);
    const uint32_t mt_cnt = (out.M + 31u) >> 5u;
    const uint32_t n_b256 = out.K >> 8u;

    DeviceBuffer d_raw;
    if (d_raw.allocate(drv, tv.payload.size) != ORBIQ_OK) return out;
    if (d_raw.copy_from_host(tv.payload.data, tv.payload.size) != ORBIQ_OK) return out;

    const size_t tile_bytes = (tv.codec_id == OMOE_CODEC_Q4_KWT_L16)
        ? (static_cast<size_t>(mt_cnt) * n_b256 * 256u * 16u)
        : (static_cast<size_t>(mt_cnt) * n_b256 * 128u * 16u);
    if (out.w_tiles.allocate(drv, tile_bytes) != ORBIQ_OK) return out;
    if (backend.repack_tiles(tv.codec_id, d_raw.ptr(), out.w_tiles.ptr(), out.M, out.K, stream) != ORBIQ_OK) {
        return out;
    }

    if (tv.codec_id == OMOE_CODEC_Q4_KWT_L16) {
        DeviceBuffer d_sraw;
        if (d_sraw.allocate(drv, tv.scales.size) != ORBIQ_OK) return out;
        if (d_sraw.copy_from_host(tv.scales.data, tv.scales.size) != ORBIQ_OK) return out;
        const size_t tiled_sc_bytes = static_cast<size_t>(mt_cnt) * n_b256 * 32u * sizeof(uint16_t);
        if (out.scales.allocate(drv, tiled_sc_bytes) != ORBIQ_OK) return out;
        if (backend.repack_q4_scales(d_sraw.ptr(), out.scales.ptr(), out.M, out.K, stream) != ORBIQ_OK) return out;
    } else {
        if (out.scales.allocate(drv, tv.scales.size) != ORBIQ_OK) return out;
        if (out.scales.copy_from_host(tv.scales.data, tv.scales.size) != ORBIQ_OK) return out;
    }
    drv.stream_synchronize(stream);
    return out;
}

// Helper: get exact dequantized i8 activations from GPU `rht256_quant_i8` so Q2 parity checks
// against exact `dequant(W) @ dequant(rht256_quant_i8(x))` per spec §6!
std::vector<float> get_dequant_act_from_gpu(
    const CudaDriver& drv,
    CudaCodecBackend& backend,
    DevicePtr d_x,
    uint32_t N,
    uint32_t K,
    uint64_t rht_seed,
    omoe_rht_mode_t rht_mode,
    StreamHandle stream
) {
    const uint32_t n_blk = K >> 8u;
    DeviceBuffer d_q, d_sc, d_sum;
    d_q.allocate(drv, static_cast<size_t>(N) * K);
    d_sc.allocate(drv, static_cast<size_t>(N) * n_blk * sizeof(float));
    d_sum.allocate(drv, static_cast<size_t>(N) * n_blk * sizeof(int32_t));
    backend.rht256_quant_i8(d_x, d_q.ptr(), d_sc.ptr(), d_sum.ptr(), N, K, rht_seed, rht_mode, stream);
    drv.stream_synchronize(stream);

    std::vector<int8_t> h_q(static_cast<size_t>(N) * K);
    std::vector<float>  h_sc(static_cast<size_t>(N) * n_blk);
    d_q.copy_to_host(h_q.data(), h_q.size());
    d_sc.copy_to_host(h_sc.data(), h_sc.size() * sizeof(float));

    std::vector<float> dq(static_cast<size_t>(N) * K);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t b = 0; b < n_blk; ++b) {
            const float sc = h_sc[n * n_blk + b];
            for (uint32_t j = 0; j < 256u; ++j) {
                dq[static_cast<size_t>(n) * K + b * 256u + j] =
                    static_cast<float>(h_q[static_cast<size_t>(n) * K + b * 256u + j]) * sc;
            }
        }
    }
    return dq;
}

void test_loc_zero_all_codecs(const PtxKernelRegistry& reg) {
    std::cout << "[TEST] Zero-spill audit across ALL RHT/Repack/Codec kernels\n";
    const char* expected[] = {
        "gemv_dense_alu_f12", "gemm_dense_alu_f12", "moe_gu_alu_f12_dev", "moe_dn_alu_f12_dev",
        "gemv_dense_alu_generic", "gemm_dense_alu_generic", "moe_gu_alu_generic_dev", "moe_dn_alu_generic_dev",
        "gemv_dense_kwt_q4_l16", "gemm_dense_kwt_q4_l16", "moe_gu_kwt_q4_l16_dev", "moe_dn_kwt_q4_l16_dev",
        "embed_gather_q4_l16", "embed_gather_fp16", "gemv_dense_fp16", "gemm_dense_fp16",
        "unpack_q4_l16_to_i8_b256", "gemv_dense_i8_b256", "gemm_dense_i8_b256",
        "unpack_q4_l16_to_u6_b256", "gemv_dense_u6_b256", "gemm_dense_u6_b256"
    };
    for (const char* name : expected) {
        const auto* ka = reg.get_attributes(name);
        CHECK(ka != nullptr, std::string("Missing expected kernel: ") + name);
        std::cout << "  " << ka->name << " [" << ka->module_name << "/" << ka->arch
                  << "] loc=" << ka->local_bytes << "B regs=" << ka->num_regs
                  << " smem=" << ka->shared_bytes << "B\n";
        CHECK(ka->local_bytes == 0, std::string("Spill > 0B in ") + name);
    }
    for (const auto& ka : reg.all_attributes()) {
        CHECK(ka.local_bytes == 0, "Global audit spill > 0B in " + ka.name);
    }
    std::cout << "  ALL " << reg.kernel_count() << " kernels verified loc = 0 B!\n";
}

void test_real_q2_pro_q4_and_fp16(
    const CudaDriver& drv,
    CudaCodecBackend& backend,
    StreamHandle stream
) {
    std::cout << "[TEST] Real `drama-3-OMOE\\drama-3-OQ2_M.omoe` (Q4_KWT_L16 + FP16 + embed_gather)\n";
    OmoeReader reader;
    std::string err;
    const std::string path = "E:\\Orbiq\\models\\drama-3-OMOE\\drama-3-OQ2_M.omoe";
    CHECK(reader.open(path, &err) == ORBIQ_OK, "Failed opening q2_pro model.omoe: " + err);

    const auto* lut_q4_tbl = reader.codec_table(OMOE_CODEC_Q4_KWT_L16);
    CHECK(lut_q4_tbl != nullptr && lut_q4_tbl->data.size == 4096u, "Missing Q4_L16 4096B LUT");

    DeviceBuffer d_lut_q4;
    CHECK(d_lut_q4.allocate(drv, 4096u) == ORBIQ_OK, "alloc lut q4");
    CHECK(d_lut_q4.copy_from_host(lut_q4_tbl->data.data, 4096u) == ORBIQ_OK, "htod lut q4");

    const CodecLutDevice lut_q4 = CodecLutDevice::for_q4_l16(d_lut_q4.ptr(), 4096u, 1.0f);

    // 3. Q4_KWT_L16 Dense GEMV & Batched GEMM (N=1,16,32,64) on real shared_expert gate [512,2048] AND down [2048,512]!
    for (const char* tname : {"layers.0.mlp.shared_expert.gate_proj", "layers.0.mlp.shared_expert.down_proj"}) {
        const auto* tv = reader.find_tensor(tname);
        CHECK(tv != nullptr, std::string("Missing Q4 tensor ") + tname);
        const uint32_t M = static_cast<uint32_t>(tv->shape[0]);
        const uint32_t K = static_cast<uint32_t>(tv->shape[1]);
        auto gpu_w = upload_and_repack(drv, backend, *tv, stream);
        auto W_rot = dequant_rot_q4_l16_cpu(
            reinterpret_cast<const uint32_t*>(tv->payload.data),
            reinterpret_cast<const uint16_t*>(tv->scales.data),
            reinterpret_cast<const uint16_t*>(lut_q4_tbl->data.data), M, K);

        for (uint32_t N : {1u, 16u, 32u, 64u}) {
            std::vector<float> h_x(static_cast<size_t>(N) * K), h_xrot(static_cast<size_t>(N) * K);
            fill_det_f32(h_x, 30000ULL + N + K);
            apply_rht_cpu(h_x.data(), h_xrot.data(), N, K, tv->rht_seed, tv->rht_mode, false);
            auto Y_ref = matmul_nt_cpu(h_xrot, W_rot, N, M, K);

            DeviceBuffer d_x, d_y;
            CHECK(d_x.allocate(drv, h_x.size() * sizeof(float)) == ORBIQ_OK, "alloc q4 x");
            CHECK(d_y.allocate(drv, static_cast<size_t>(N) * M * sizeof(float)) == ORBIQ_OK, "alloc q4 y");
            CHECK(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)) == ORBIQ_OK, "htod q4 x");

            orbiq_status_t st = (N == 1u)
                ? backend.dense_gemv(OMOE_CODEC_Q4_KWT_L16, gpu_w.w_tiles.ptr(), gpu_w.scales.ptr(),
                                     lut_q4, d_x.ptr(), d_y.ptr(), M, K, tv->rht_seed, tv->rht_mode, stream)
                : backend.dense_gemm(OMOE_CODEC_Q4_KWT_L16, gpu_w.w_tiles.ptr(), gpu_w.scales.ptr(),
                                     lut_q4, d_x.ptr(), d_y.ptr(), N, M, K, tv->rht_seed, tv->rht_mode, stream);
            CHECK(st == ORBIQ_OK, "Q4 dense launch failed: " + backend.last_error());
            CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync q4");

            std::vector<float> h_y(static_cast<size_t>(N) * M);
            CHECK(d_y.copy_to_host(h_y.data(), h_y.size() * sizeof(float)) == ORBIQ_OK, "dtoh q4 y");
            const float err_m = max_abs_diff(h_y, Y_ref);
            std::cout << "  Q4_L16 " << tname << " [" << M << "x" << K << "] N=" << N << " max_abs=" << err_m << "\n";
            CHECK(err_m <= 1e-5f, "Q4_L16 parity > 1e-5");
        }
    }

    // 4. Q4_KWT_L16 Device-Driven Fused 8-Expert MoE (with empty expert + real shared_expert weights!)
    {
        const auto* tg = reader.find_tensor("layers.0.mlp.shared_expert.gate_proj");
        const auto* tu = reader.find_tensor("layers.0.mlp.shared_expert.up_proj");
        const auto* td = reader.find_tensor("layers.0.mlp.shared_expert.down_proj");
        CHECK(tg && tu && td, "Missing shared_expert Q4 tensors");
        auto gw = upload_and_repack(drv, backend, *tg, stream);
        auto uw = upload_and_repack(drv, backend, *tu, stream);
        auto dw = upload_and_repack(drv, backend, *td, stream);
        auto Wg = dequant_rot_q4_l16_cpu(
            reinterpret_cast<const uint32_t*>(tg->payload.data),
            reinterpret_cast<const uint16_t*>(tg->scales.data),
            reinterpret_cast<const uint16_t*>(lut_q4_tbl->data.data), 512u, 2048u);
        auto Wu = dequant_rot_q4_l16_cpu(
            reinterpret_cast<const uint32_t*>(tu->payload.data),
            reinterpret_cast<const uint16_t*>(tu->scales.data),
            reinterpret_cast<const uint16_t*>(lut_q4_tbl->data.data), 512u, 2048u);
        auto Wd = dequant_rot_q4_l16_cpu(
            reinterpret_cast<const uint32_t*>(td->payload.data),
            reinterpret_cast<const uint16_t*>(td->scales.data),
            reinterpret_cast<const uint16_t*>(lut_q4_tbl->data.data), 2048u, 512u);

        std::vector<DeviceExpertSlot> tbl(8);
        for (int e = 0; e < 7; ++e) {
            tbl[e] = {gw.w_tiles.ptr(), gw.scales.ptr(), uw.w_tiles.ptr(), uw.scales.ptr(),
                      dw.w_tiles.ptr(), dw.scales.ptr(), 512u, 512u};
        }
        tbl[7] = DeviceExpertSlot{}; // empty n_active==0

        std::vector<int32_t> ids = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<float> rw = {0.20f, 0.15f, 0.15f, 0.12f, 0.12f, 0.10f, 0.08f, 0.08f};
        std::vector<float> h_x(2048u), h_xrot(2048u);
        fill_det_f32(h_x, 40404ULL);
        // Realistic RMSNorm-scale activations (~unit variance -> SwiGLU outputs O(1), avoiding FP32 ULP saturation)
        for (float& v : h_x) v *= 0.25f;
        apply_rht_cpu(h_x.data(), h_xrot.data(), 1u, 2048u, tg->rht_seed, tg->rht_mode, false);

        DeviceBuffer d_tbl, d_ids, d_rw, d_x, d_xrot, d_h, d_hrot, d_y;
        d_tbl.allocate(drv, tbl.size() * sizeof(DeviceExpertSlot));
        d_ids.allocate(drv, ids.size() * sizeof(int32_t));
        d_rw.allocate(drv, rw.size() * sizeof(float));
        d_x.allocate(drv, 2048u * sizeof(float));
        d_xrot.allocate(drv, 2048u * sizeof(float));
        d_h.allocate(drv, 8u * 512u * sizeof(float));
        d_hrot.allocate(drv, 8u * 512u * sizeof(float));
        d_y.allocate(drv, 2048u * sizeof(float));
        d_tbl.copy_from_host(tbl.data(), tbl.size() * sizeof(DeviceExpertSlot));
        d_ids.copy_from_host(ids.data(), ids.size() * sizeof(int32_t));
        d_rw.copy_from_host(rw.data(), rw.size() * sizeof(float));
        d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float));

        CHECK(backend.rht_forward(d_x.ptr(), d_xrot.ptr(), 1u, 2048u, tg->rht_seed, tg->rht_mode, stream) == ORBIQ_OK, "q4 rht");
        CHECK(backend.moe_gate_up_swiglu_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl.ptr(), d_ids.ptr(),
                                             d_xrot.ptr(), 0ULL, 0ULL, d_h.ptr(),
                                             1u, 8u, 512u, 2048u, lut_q4, stream) == ORBIQ_OK, "q4 moe gu");
        CHECK(backend.rht_moe_down_prep_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl.ptr(), d_ids.ptr(),
                                            d_h.ptr(), d_hrot.ptr(), 0ULL, 0ULL,
                                            1u, 8u, 512u, td->rht_seed, td->rht_mode, stream) == ORBIQ_OK, "q4 prep");
        CHECK(backend.moe_down_reduce_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl.ptr(), d_ids.ptr(), d_rw.ptr(),
                                          d_hrot.ptr(), 0ULL, 0ULL, d_y.ptr(),
                                          1u, 8u, 2048u, 512u, lut_q4, stream) == ORBIQ_OK, "q4 moe dn");
        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync q4 moe");

        std::vector<float> h_h_gpu(8u * 512u), h_y(2048u);
        d_h.copy_to_host(h_h_gpu.data(), h_h_gpu.size() * sizeof(float));
        d_y.copy_to_host(h_y.data(), h_y.size() * sizeof(float));

        // CPU ref for Stage 1 (SwiGLU) + chained Stage 2 (down_reduce)
        auto g_r = matmul_nt_cpu(h_xrot, Wg, 1u, 512u, 2048u);
        auto u_r = matmul_nt_cpu(h_xrot, Wu, 1u, 512u, 2048u);
        std::vector<float> h_cpu(512u), h_cpu_rot(512u);
        for (uint32_t i = 0; i < 512u; ++i) h_cpu[i] = (g_r[i] / (1.0f + std::exp(-g_r[i]))) * u_r[i];
        float err_q4_gu = 0.0f;
        for (uint32_t i = 0; i < 512u; ++i) {
            err_q4_gu = std::max(err_q4_gu, std::fabs(h_h_gpu[i] - h_cpu[i]));
            CHECK(h_h_gpu[7u * 512u + i] == 0.0f, "Q4 empty slot 7 h_out not zero");
        }
        apply_rht_cpu(h_cpu.data(), h_cpu_rot.data(), 1u, 512u, td->rht_seed, td->rht_mode, false);
        auto dn_r = matmul_nt_cpu(h_cpu_rot, Wd, 1u, 2048u, 512u);
        float w_sum = 0.0f;
        for (int e = 0; e < 7; ++e) w_sum += rw[e];
        std::vector<float> y_ref(2048u);
        for (uint32_t j = 0; j < 2048u; ++j) y_ref[j] = dn_r[j] * w_sum;

        const float err_q4m = max_abs_diff(h_y, y_ref);
        std::cout << "  Q4_L16 8-expert Fused MoE (7 active + 1 empty): gu_err=" << err_q4_gu
                  << " y_err=" << err_q4m << "\n";
        CHECK(err_q4_gu <= 1e-5f, "Q4_L16 MoE gate_up_swiglu parity > 1e-5");
        CHECK(err_q4m <= 1e-5f, "Q4_L16 MoE down_reduce parity > 1e-5");
    }

    // 5. GPU `embed_gather_q4` on real `model.language_model.embed_tokens.weight` (slice of 128 real vocab rows!)
    {
        const auto* te = reader.find_tensor("model.language_model.embed_tokens.weight");
        CHECK(te != nullptr, "Missing embed_tokens.weight");
        const uint32_t M_slice = 128u;
        const uint32_t K = static_cast<uint32_t>(te->shape[1]);
        const size_t pay_bytes = static_cast<size_t>(M_slice) * (K / 8u) * sizeof(uint32_t);
        const size_t sc_bytes  = static_cast<size_t>(M_slice) * (K / 256u) * sizeof(uint16_t);

        DeviceBuffer d_raw, d_tiles, d_sraw, d_stiled;
        d_raw.allocate(drv, pay_bytes);
        d_raw.copy_from_host(te->payload.data, pay_bytes);
        d_tiles.allocate(drv, static_cast<size_t>((M_slice + 31u) >> 5u) * (K >> 8u) * 256u * 16u);
        backend.repack_tiles(OMOE_CODEC_Q4_KWT_L16, d_raw.ptr(), d_tiles.ptr(), M_slice, K, stream);
        d_sraw.allocate(drv, sc_bytes);
        d_sraw.copy_from_host(te->scales.data, sc_bytes);
        d_stiled.allocate(drv, static_cast<size_t>((M_slice + 31u) >> 5u) * (K >> 8u) * 32u * sizeof(uint16_t));
        backend.repack_q4_scales(d_sraw.ptr(), d_stiled.ptr(), M_slice, K, stream);

        std::vector<int32_t> tok_ids = {0, 1, 31, 32, 65, 127, -1};
        DeviceBuffer d_tids, d_out;
        d_tids.allocate(drv, tok_ids.size() * sizeof(int32_t));
        d_out.allocate(drv, tok_ids.size() * K * sizeof(float));
        d_tids.copy_from_host(tok_ids.data(), tok_ids.size() * sizeof(int32_t));

        CHECK(backend.embed_gather_q4(
            d_tiles.ptr(), d_stiled.ptr(), lut_q4, d_tids.ptr(), d_out.ptr(),
            static_cast<uint32_t>(tok_ids.size()), K, te->rht_seed, te->rht_mode, stream) == ORBIQ_OK,
            "embed_gather_q4 failed");
        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync embed_q4");

        std::vector<float> h_out(tok_ids.size() * K);
        d_out.copy_to_host(h_out.data(), h_out.size() * sizeof(float));

        auto W_rot = dequant_rot_q4_l16_cpu(
            reinterpret_cast<const uint32_t*>(te->payload.data),
            reinterpret_cast<const uint16_t*>(te->scales.data),
            reinterpret_cast<const uint16_t*>(lut_q4_tbl->data.data), M_slice, K);
        std::vector<float> W_unrot(W_rot.size());
        apply_rht_cpu(W_rot.data(), W_unrot.data(), M_slice, K, te->rht_seed, te->rht_mode, true);

        float max_e = 0.0f;
        for (size_t t = 0; t < tok_ids.size(); ++t) {
            const int32_t id = tok_ids[t];
            for (uint32_t j = 0; j < K; ++j) {
                const float ref = (id >= 0) ? W_unrot[static_cast<size_t>(id) * K + j] : 0.0f;
                max_e = std::max(max_e, std::fabs(h_out[t * K + j] - ref));
            }
        }
        std::cout << "  Q4_L16 embed_gather_q4 (real embed_tokens + neg guard): max_abs=" << max_e << "\n";
        CHECK(max_e <= 1e-5f, "embed_gather_q4 parity > 1e-5");
    }

    // 5b. Load-time lossless GPU unpack `Q4_KWT_L16` -> `W8A8-b256` GEMV & Batched GEMM parity!
    {
        for (const char* tname : {
                "layers.0.mlp.shared_expert.gate_proj",
                "layers.0.mlp.shared_expert.down_proj",
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                "model.language_model.layers.0.linear_attn.out_proj.weight"}) {
            const auto* tv = reader.find_tensor(tname);
            CHECK(tv != nullptr, std::string("Missing Q4 tensor for W8A8 test: ") + tname);
            const uint32_t M = static_cast<uint32_t>(tv->shape[0]);
            const uint32_t K = static_cast<uint32_t>(tv->shape[1]);

            DeviceBuffer d_wraw, d_sraw, d_wi8, d_wsc;
            CHECK(d_wraw.allocate(drv, tv->payload.size) == ORBIQ_OK, "alloc wraw");
            CHECK(d_sraw.allocate(drv, tv->scales.size) == ORBIQ_OK, "alloc sraw");
            CHECK(d_wraw.copy_from_host(tv->payload.data, tv->payload.size) == ORBIQ_OK, "htod wraw");
            CHECK(d_sraw.copy_from_host(tv->scales.data, tv->scales.size) == ORBIQ_OK, "htod sraw");
            CHECK(d_wi8.allocate(drv, static_cast<size_t>(M) * K) == ORBIQ_OK, "alloc wi8");
            CHECK(d_wsc.allocate(drv, static_cast<size_t>(M) * (K >> 8u) * sizeof(uint16_t)) == ORBIQ_OK, "alloc wsc");

            CHECK(backend.unpack_q4_to_i8_b256(
                d_wraw.ptr(), d_sraw.ptr(), lut_q4, d_wi8.ptr(), d_wsc.ptr(), M, K, stream) == ORBIQ_OK,
                "unpack_q4_to_i8_b256 failed");

            // Reference Q4 weights for cosine similarity check
            auto tw = upload_and_repack(drv, backend, *tv, stream);
            for (uint32_t N : {1u, 16u, 32u}) {
                std::vector<float> h_x(static_cast<size_t>(N) * K);
                fill_det_f32(h_x, 88800ULL + N + M);
                DeviceBuffer d_x, d_y_q4, d_y_i8;
                d_x.allocate(drv, h_x.size() * sizeof(float));
                d_y_q4.allocate(drv, static_cast<size_t>(N) * M * sizeof(float));
                d_y_i8.allocate(drv, static_cast<size_t>(N) * M * sizeof(float));
                d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float));

                if (N == 1u) {
                    CHECK(backend.dense_gemv(OMOE_CODEC_Q4_KWT_L16, tw.w_tiles.ptr(), tw.scales.ptr(), lut_q4,
                                             d_x.ptr(), d_y_q4.ptr(), M, K, tv->rht_seed, tv->rht_mode, stream) == ORBIQ_OK, "q4 ref gemv");
                    CHECK(backend.dense_gemv_i8_b256(d_wi8.ptr(), d_wsc.ptr(), d_x.ptr(), d_y_i8.ptr(),
                                                     M, K, tv->rht_seed, tv->rht_mode, stream) == ORBIQ_OK, "i8 gemv");
                } else {
                    CHECK(backend.dense_gemm(OMOE_CODEC_Q4_KWT_L16, tw.w_tiles.ptr(), tw.scales.ptr(), lut_q4,
                                             d_x.ptr(), d_y_q4.ptr(), N, M, K, tv->rht_seed, tv->rht_mode, stream) == ORBIQ_OK, "q4 ref gemm");
                    CHECK(backend.dense_gemm_i8_b256(d_wi8.ptr(), d_wsc.ptr(), d_x.ptr(), d_y_i8.ptr(),
                                                     N, M, K, tv->rht_seed, tv->rht_mode, stream) == ORBIQ_OK, "i8 gemm");
                }
                CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync w8a8");

                std::vector<float> y_q4(static_cast<size_t>(N) * M), y_i8(static_cast<size_t>(N) * M);
                d_y_q4.copy_to_host(y_q4.data(), y_q4.size() * sizeof(float));
                d_y_i8.copy_to_host(y_i8.data(), y_i8.size() * sizeof(float));

                double dot = 0.0, n1 = 0.0, n2 = 0.0;
                for (size_t i = 0; i < y_q4.size(); ++i) {
                    dot += static_cast<double>(y_q4[i]) * static_cast<double>(y_i8[i]);
                    n1  += static_cast<double>(y_q4[i]) * static_cast<double>(y_q4[i]);
                    n2  += static_cast<double>(y_i8[i]) * static_cast<double>(y_i8[i]);
                }
                const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
                std::cout << "  W8A8-b256 vs Q4_L16 " << tname << " [" << M << "x" << K << "] N=" << N
                          << ": cos=" << cos_sim << "\n";
                CHECK(cos_sim >= 0.99985, "W8A8-b256 cosine similarity < 0.99985");

                if (N == 16u) {
                    // Verify GEMM row 0 matches B=1 GEMV bit-close (`<= 1e-5`)
                    DeviceBuffer d_y1;
                    d_y1.allocate(drv, static_cast<size_t>(M) * sizeof(float));
                    CHECK(backend.dense_gemv_i8_b256(d_wi8.ptr(), d_wsc.ptr(), d_x.ptr(), d_y1.ptr(),
                                                     M, K, tv->rht_seed, tv->rht_mode, stream) == ORBIQ_OK, "i8 gemv vs gemm");
                    CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync i8 gemv vs gemm");
                    std::vector<float> y1(M), y0(y_i8.begin(), y_i8.begin() + M);
                    d_y1.copy_to_host(y1.data(), y1.size() * sizeof(float));
                    const float mv_err = max_abs_diff(y1, y0);
                    std::cout << "  W8A8-b256 GEMV vs GEMM row0 max_abs=" << mv_err << "\n";
                    CHECK(mv_err <= 1e-5f, "W8A8-b256 GEMV vs GEMM row0 mismatch > 1e-5");
                }
            }

            // Also verify `UINT6-asym-b256` (6.125 bpw) unpack + GEMV/GEMM parity!
            DeviceBuffer d_wu6, d_wu6sc;
            CHECK(d_wu6.allocate(drv, static_cast<size_t>(M) * (K >> 8u) * 192u) == ORBIQ_OK, "alloc wu6");
            CHECK(d_wu6sc.allocate(drv, static_cast<size_t>(M) * (K >> 8u) * sizeof(uint32_t)) == ORBIQ_OK, "alloc wu6sc");
            CHECK(backend.unpack_q4_to_u6_b256(
                d_wraw.ptr(), d_sraw.ptr(), lut_q4, d_wu6.ptr(), d_wu6sc.ptr(), M, K, stream) == ORBIQ_OK,
                "unpack_q4_to_u6_b256 failed");

            for (uint32_t N : {1u, 15u, 16u, 32u}) {
                std::vector<float> h_x(static_cast<size_t>(N) * K);
                fill_det_f32(h_x, 99900ULL + N + M);
                DeviceBuffer d_x, d_y_q4, d_y_u6;
                d_x.allocate(drv, h_x.size() * sizeof(float));
                d_y_q4.allocate(drv, static_cast<size_t>(N) * M * sizeof(float));
                d_y_u6.allocate(drv, static_cast<size_t>(N) * M * sizeof(float));
                d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float));

                if (N == 1u) {
                    CHECK(backend.dense_gemv(OMOE_CODEC_Q4_KWT_L16, tw.w_tiles.ptr(), tw.scales.ptr(), lut_q4,
                                             d_x.ptr(), d_y_q4.ptr(), M, K, tv->rht_seed, tv->rht_mode, stream) == ORBIQ_OK, "q4 ref u6 gemv");
                    CHECK(backend.dense_gemv_u6_b256(d_wu6.ptr(), d_wu6sc.ptr(), d_x.ptr(), d_y_u6.ptr(),
                                                     M, K, tv->rht_seed, tv->rht_mode, stream) == ORBIQ_OK, "u6 gemv");
                } else {
                    CHECK(backend.dense_gemm(OMOE_CODEC_Q4_KWT_L16, tw.w_tiles.ptr(), tw.scales.ptr(), lut_q4,
                                             d_x.ptr(), d_y_q4.ptr(), N, M, K, tv->rht_seed, tv->rht_mode, stream) == ORBIQ_OK, "q4 ref u6 gemm");
                    CHECK(backend.dense_gemm_u6_b256(d_wu6.ptr(), d_wu6sc.ptr(), d_x.ptr(), d_y_u6.ptr(),
                                                     N, M, K, tv->rht_seed, tv->rht_mode, stream) == ORBIQ_OK, "u6 gemm");
                }
                CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync u6");

                std::vector<float> y_q4(static_cast<size_t>(N) * M), y_u6(static_cast<size_t>(N) * M);
                d_y_q4.copy_to_host(y_q4.data(), y_q4.size() * sizeof(float));
                d_y_u6.copy_to_host(y_u6.data(), y_u6.size() * sizeof(float));

                double dot = 0.0, n1 = 0.0, n2 = 0.0;
                for (size_t i = 0; i < y_q4.size(); ++i) {
                    dot += static_cast<double>(y_q4[i]) * static_cast<double>(y_u6[i]);
                    n1  += static_cast<double>(y_q4[i]) * static_cast<double>(y_q4[i]);
                    n2  += static_cast<double>(y_u6[i]) * static_cast<double>(y_u6[i]);
                }
                const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
                std::cout << "  UINT6-b256 vs Q4_L16 " << tname << " [" << M << "x" << K << "] N=" << N
                          << ": cos=" << cos_sim << "\n";
                CHECK(cos_sim >= 0.9994, "UINT6-b256 cosine similarity < 0.9994");

                if (N == 15u) {
                    DeviceBuffer d_y1;
                    d_y1.allocate(drv, static_cast<size_t>(M) * sizeof(float));
                    float max_all_rows = 0.0f;
                    for (uint32_t t = 0u; t < N; ++t) {
                        CHECK(backend.dense_gemv_u6_b256(
                            d_wu6.ptr(), d_wu6sc.ptr(),
                            d_x.ptr() + static_cast<size_t>(t) * K * sizeof(float), d_y1.ptr(),
                            M, K, tv->rht_seed, tv->rht_mode, stream) == ORBIQ_OK, "u6 gemv vs gemm all rows");
                        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync u6 gemv vs gemm");
                        std::vector<float> y1(M), yt(y_u6.begin() + static_cast<size_t>(t) * M,
                                                     y_u6.begin() + static_cast<size_t>(t + 1u) * M);
                        d_y1.copy_to_host(y1.data(), y1.size() * sizeof(float));
                        max_all_rows = std::max(max_all_rows, max_abs_diff(y1, yt));
                    }
                    std::cout << "  UINT6-b256 GEMV vs GEMM all-15-rows max_abs=" << max_all_rows << "\n";
                    CHECK(max_all_rows <= 1e-5f, "UINT6-b256 GEMV vs GEMM all-rows mismatch > 1e-5");
                }
            }
        }
    }

    // 6. RAW FP16 dense GEMV, Batched GEMM & `embed_gather_fp16` on real router [256, 2048]
    {
        const auto* tr = reader.find_tensor("layers.0.mlp.gate.weight");
        if (!tr) tr = reader.find_tensor("model.language_model.layers.0.mlp.gate.weight");
        if (!tr) {
            for (const auto& t : reader.tensors()) {
                if (t.role == OMOE_ROLE_ROUTER && t.shape.size() == 2 && t.shape[0] == 256) {
                    tr = &t;
                    break;
                }
            }
        }
        CHECK(tr != nullptr, "Could not find RAW FP16 router [256, 2048]");
        const uint32_t M = static_cast<uint32_t>(tr->shape[0]);
        const uint32_t K = static_cast<uint32_t>(tr->shape[1]);
        DeviceBuffer d_w;
        d_w.allocate(drv, tr->payload.size);
        d_w.copy_from_host(tr->payload.data, tr->payload.size);

        const auto* w16 = reinterpret_cast<const uint16_t*>(tr->payload.data);
        std::vector<float> W_f32(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < W_f32.size(); ++i) W_f32[i] = fp16_to_f32_cpu(w16[i]);

        const CodecLutDevice empty_lut{};
        for (uint32_t N : {1u, 16u, 32u}) {
            std::vector<float> h_x(static_cast<size_t>(N) * K);
            fill_det_f32(h_x, 55500ULL + N);
            auto Y_ref = matmul_nt_cpu(h_x, W_f32, N, M, K);
            DeviceBuffer d_x, d_y;
            d_x.allocate(drv, h_x.size() * sizeof(float));
            d_y.allocate(drv, static_cast<size_t>(N) * M * sizeof(float));
            d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float));
            orbiq_status_t st = (N == 1u)
                ? backend.dense_gemv(OMOE_CODEC_RAW, d_w.ptr(), 0ULL, empty_lut, d_x.ptr(), d_y.ptr(), M, K, 0ULL, OMOE_RHT_NONE, stream)
                : backend.dense_gemm(OMOE_CODEC_RAW, d_w.ptr(), 0ULL, empty_lut, d_x.ptr(), d_y.ptr(), N, M, K, 0ULL, OMOE_RHT_NONE, stream);
            CHECK(st == ORBIQ_OK, "RAW FP16 dense failed");
            drv.stream_synchronize(stream);
            std::vector<float> h_y(static_cast<size_t>(N) * M);
            d_y.copy_to_host(h_y.data(), h_y.size() * sizeof(float));
            const float err_m = max_abs_diff(h_y, Y_ref);
            std::cout << "  RAW FP16 router [" << M << "x" << K << "] N=" << N << " max_abs=" << err_m << "\n";
            CHECK(err_m <= 1e-5f, "RAW FP16 dense parity > 1e-5");
        }

        // embed_gather_fp16
        std::vector<int32_t> tids = {0, 17, 255, -1};
        DeviceBuffer d_tids, d_emb;
        d_tids.allocate(drv, tids.size() * sizeof(int32_t));
        d_emb.allocate(drv, tids.size() * K * sizeof(float));
        d_tids.copy_from_host(tids.data(), tids.size() * sizeof(int32_t));
        CHECK(backend.embed_gather_fp16(d_w.ptr(), d_tids.ptr(), d_emb.ptr(),
                                        static_cast<uint32_t>(tids.size()), K, stream) == ORBIQ_OK,
              "embed_gather_fp16 failed");
        drv.stream_synchronize(stream);
        std::vector<float> h_emb(tids.size() * K);
        d_emb.copy_to_host(h_emb.data(), h_emb.size() * sizeof(float));
        float err_e = 0.0f;
        for (size_t t = 0; t < tids.size(); ++t) {
            for (uint32_t j = 0; j < K; ++j) {
                const float ref = (tids[t] >= 0) ? W_f32[static_cast<size_t>(tids[t]) * K + j] : 0.0f;
                err_e = std::max(err_e, std::fabs(h_emb[t * K + j] - ref));
            }
        }
        std::cout << "  RAW FP16 embed_gather_fp16: max_abs=" << err_e << "\n";
        CHECK(err_e == 0.0f, "embed_gather_fp16 must be exact");
    }
}

void test_real_q2_pro_alu_f12(
    const CudaDriver& drv,
    CudaCodecBackend& backend,
    StreamHandle stream
) {
    std::cout << "[TEST] Real `drama-3-OMOE\\drama-3-OQ2_M.omoe` (0 B LUT Q2_IHT_F12:L16_FSH5)\n";
    OmoeReader reader;
    std::string err;
    const std::string path = "E:\\Orbiq\\models\\drama-3-OMOE\\drama-3-OQ2_M.omoe";
    CHECK(reader.open(path, &err) == ORBIQ_OK, "Failed opening drama-3-OQ2_M.omoe: " + err);

    const auto* lut_alu_tbl = reader.codec_table(OMOE_CODEC_Q2_IHT_F12);
    CHECK(lut_alu_tbl != nullptr && lut_alu_tbl->nbytes == 0ULL, "Expected 0 B ALU_F12 LUT");
    const CodecLutDevice lut_alu = CodecLutDevice::for_alu_f12(static_cast<float>(lut_alu_tbl->gamma), 16u, 5u);

    // 1. ALU_F12 Dense GEMV & Batched GEMM (N=1, 16, 32, 64) on real L0E0 gate_proj
    {
        const auto* tv = reader.find_tensor("layers.0.mlp.experts.0.gate_proj");
        CHECK(tv != nullptr, "Missing L0E0 gate_proj in q2_pro");
        const uint32_t M = static_cast<uint32_t>(tv->shape[0]);
        const uint32_t K = static_cast<uint32_t>(tv->shape[1]);
        auto gpu_w = upload_and_repack(drv, backend, *tv, stream);
        auto W_rot = dequant_rot_alu_f12_cpu(
            reinterpret_cast<const uint32_t*>(tv->payload.data),
            reinterpret_cast<const uint16_t*>(tv->scales.data),
            static_cast<float>(tv->gamma), M, K);

        for (uint32_t N : {1u, 16u, 32u, 64u}) {
            std::vector<float> h_x(static_cast<size_t>(N) * K);
            fill_det_f32(h_x, 70000ULL + N);
            DeviceBuffer d_x, d_y;
            d_x.allocate(drv, h_x.size() * sizeof(float));
            d_y.allocate(drv, static_cast<size_t>(N) * M * sizeof(float));
            d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float));

            orbiq_status_t st = (N == 1u)
                ? backend.dense_gemv(OMOE_CODEC_Q2_IHT_F12, gpu_w.w_tiles.ptr(), gpu_w.scales.ptr(),
                                     lut_alu, d_x.ptr(), d_y.ptr(), M, K, tv->rht_seed, tv->rht_mode, stream)
                : backend.dense_gemm(OMOE_CODEC_Q2_IHT_F12, gpu_w.w_tiles.ptr(), gpu_w.scales.ptr(),
                                     lut_alu, d_x.ptr(), d_y.ptr(), N, M, K, tv->rht_seed, tv->rht_mode, stream);
            CHECK(st == ORBIQ_OK, "ALU_F12 dense launch failed: " + backend.last_error());
            drv.stream_synchronize(stream);

            std::vector<float> h_y(static_cast<size_t>(N) * M);
            d_y.copy_to_host(h_y.data(), h_y.size() * sizeof(float));
            auto X_dq = get_dequant_act_from_gpu(drv, backend, d_x.ptr(), N, K, tv->rht_seed, tv->rht_mode, stream);
            auto Y_ref = matmul_nt_cpu(X_dq, W_rot, N, M, K);
            const float err_m = max_abs_diff(h_y, Y_ref);
            std::cout << "  ALU_F12 real L0E0 [" << M << "x" << K << "] N=" << N << " max_abs=" << err_m << "\n";
            CHECK(err_m <= 1e-5f, "ALU_F12 dense parity > 1e-5");
        }
    }

    // 2. Real Layer 0 8-Expert Device-Driven MoE (ALU_F12 0 B LUT, mixed dk=256/512 + empty n_active==0)
    {
        const uint32_t inter_stride = 512u;
        const uint32_t hidden = 2048u;
        const uint32_t top_k = 8u;
        const uint32_t B = 2u;

        std::vector<GpuPackedTensor> g_bufs(8), u_bufs(8), d_bufs(8);
        std::vector<DeviceExpertSlot> table(16);
        std::vector<std::vector<float>> Wg_cpu(8), Wu_cpu(8), Wd_cpu(8);
        std::vector<uint32_t> n_acts(8, 0u), dks(8, 0u);
        uint64_t seed_gu = 0ULL, seed_dn = 0ULL;
        omoe_rht_mode_t mode_gu = OMOE_RHT_FULL, mode_dn = OMOE_RHT_FULL;

        for (uint32_t e = 0; e < 7u; ++e) {
            const std::string pfx = "layers.0.mlp.experts." + std::to_string(e) + ".";
            const auto* tg = reader.find_tensor(pfx + "gate_proj");
            const auto* tu = reader.find_tensor(pfx + "up_proj");
            const auto* td = reader.find_tensor(pfx + "down_proj");
            CHECK(tg && tu && td, "Missing q2_pro L0 expert " + std::to_string(e));
            seed_gu = tg->rht_seed; mode_gu = tg->rht_mode;
            seed_dn = td->rht_seed; mode_dn = td->rht_mode;

            g_bufs[e] = upload_and_repack(drv, backend, *tg, stream);
            u_bufs[e] = upload_and_repack(drv, backend, *tu, stream);
            d_bufs[e] = upload_and_repack(drv, backend, *td, stream);
            n_acts[e] = tg->metadata.n_active;
            dks[e]    = td->metadata.down_padded_k;
            table[e] = {
                g_bufs[e].w_tiles.ptr(), g_bufs[e].scales.ptr(),
                u_bufs[e].w_tiles.ptr(), u_bufs[e].scales.ptr(),
                d_bufs[e].w_tiles.ptr(), d_bufs[e].scales.ptr(),
                n_acts[e], dks[e]
            };

            Wg_cpu[e] = dequant_rot_alu_f12_cpu(
                reinterpret_cast<const uint32_t*>(tg->payload.data),
                reinterpret_cast<const uint16_t*>(tg->scales.data),
                static_cast<float>(tg->gamma), n_acts[e], hidden);
            Wu_cpu[e] = dequant_rot_alu_f12_cpu(
                reinterpret_cast<const uint32_t*>(tu->payload.data),
                reinterpret_cast<const uint16_t*>(tu->scales.data),
                static_cast<float>(tu->gamma), n_acts[e], hidden);
            Wd_cpu[e] = dequant_rot_alu_f12_cpu(
                reinterpret_cast<const uint32_t*>(td->payload.data),
                reinterpret_cast<const uint16_t*>(td->scales.data),
                static_cast<float>(td->gamma), hidden, dks[e]);
        }
        table[7] = DeviceExpertSlot{};

        std::vector<int32_t> h_topk_ids = {
            0, 1, 2, 3, 4, 5, 6, 7,
            7, 7, 7, 7, 7, 7, 7, 7
        };
        std::vector<float> h_topk_w(B * top_k, 0.125f);
        std::vector<float> h_x(B * hidden);
        fill_det_f32(h_x, 80808ULL);

        DeviceBuffer d_tbl, d_ids, d_w, d_x, d_xi8, d_xsc, d_xsum, d_h, d_hi8, d_hsc, d_hsum, d_y;
        d_tbl.allocate(drv, table.size() * sizeof(DeviceExpertSlot));
        d_ids.allocate(drv, h_topk_ids.size() * sizeof(int32_t));
        d_w.allocate(drv, h_topk_w.size() * sizeof(float));
        d_x.allocate(drv, h_x.size() * sizeof(float));
        d_xi8.allocate(drv, B * hidden);
        d_xsc.allocate(drv, B * (hidden / 256u) * sizeof(float));
        d_xsum.allocate(drv, B * (hidden / 256u) * sizeof(int32_t));
        d_h.allocate(drv, B * top_k * inter_stride * sizeof(float));
        d_hi8.allocate(drv, B * top_k * inter_stride);
        d_hsc.allocate(drv, B * top_k * (inter_stride / 256u) * sizeof(float));
        d_hsum.allocate(drv, B * top_k * (inter_stride / 256u) * sizeof(int32_t));
        d_y.allocate(drv, B * hidden * sizeof(float));

        d_tbl.copy_from_host(table.data(), table.size() * sizeof(DeviceExpertSlot));
        d_ids.copy_from_host(h_topk_ids.data(), h_topk_ids.size() * sizeof(int32_t));
        d_w.copy_from_host(h_topk_w.data(), h_topk_w.size() * sizeof(float));
        d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float));

        CHECK(backend.rht256_quant_i8(d_x.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(),
                                      B, hidden, seed_gu, mode_gu, stream) == ORBIQ_OK, "alu rht gu");
        CHECK(backend.moe_gate_up_swiglu_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_ids.ptr(),
                                             d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_h.ptr(),
                                             B, top_k, inter_stride, hidden, lut_alu, stream) == ORBIQ_OK, "alu moe gu");
        CHECK(backend.rht_moe_down_prep_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_ids.ptr(),
                                            d_h.ptr(), d_hi8.ptr(), d_hsc.ptr(), d_hsum.ptr(),
                                            B, top_k, inter_stride, seed_dn, mode_dn, stream) == ORBIQ_OK, "alu prep dn");
        CHECK(backend.moe_down_reduce_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_ids.ptr(), d_w.ptr(),
                                          d_hi8.ptr(), d_hsc.ptr(), d_hsum.ptr(), d_y.ptr(),
                                          B, top_k, hidden, inter_stride, lut_alu, stream) == ORBIQ_OK, "alu moe dn");
        CHECK(drv.stream_synchronize(stream) == ORBIQ_OK, "sync alu moe");

        std::vector<float> h_y_gpu(B * hidden);
        d_y.copy_to_host(h_y_gpu.data(), h_y_gpu.size() * sizeof(float));
        for (uint32_t j = 0; j < hidden; ++j) {
            CHECK(h_y_gpu[hidden + j] == 0.0f && !std::isnan(h_y_gpu[hidden + j]),
                  "ALU_F12 all-empty n_active==0 batch did not produce exact 0.0f");
        }

        std::vector<int8_t> h_xi8(B * hidden), h_hi8(B * top_k * inter_stride);
        std::vector<float> h_xsc(B * (hidden / 256u)), h_hsc(B * top_k * (inter_stride / 256u));
        d_xi8.copy_to_host(h_xi8.data(), h_xi8.size());
        d_xsc.copy_to_host(h_xsc.data(), h_xsc.size() * sizeof(float));
        d_hi8.copy_to_host(h_hi8.data(), h_hi8.size());
        d_hsc.copy_to_host(h_hsc.data(), h_hsc.size() * sizeof(float));

        std::vector<float> y0_ref(hidden, 0.0f);
        for (uint32_t e = 0; e < 7u; ++e) {
            std::vector<float> he_dq(dks[e]);
            const uint32_t nb = dks[e] / 256u;
            for (uint32_t b = 0; b < nb; ++b) {
                const float sc = h_hsc[e * (inter_stride / 256u) + b];
                for (uint32_t j = 0; j < 256u; ++j) {
                    he_dq[b * 256u + j] = static_cast<float>(h_hi8[e * inter_stride + b * 256u + j]) * sc;
                }
            }
            auto dn_ref = matmul_nt_cpu(he_dq, Wd_cpu[e], 1u, hidden, dks[e]);
            for (uint32_t j = 0; j < hidden; ++j) y0_ref[j] += 0.125f * dn_ref[j];
        }
        std::vector<float> y0_gpu(h_y_gpu.begin(), h_y_gpu.begin() + hidden);
        const float err_y0 = max_abs_diff(y0_gpu, y0_ref);
        std::cout << "  ALU_F12 L0 8-expert MoE (0 B LUT, mixed dk=256/512 + empty): max_y_err=" << err_y0 << "\n";
        CHECK(err_y0 <= 1e-5f, "ALU_F12 MoE parity > 1e-5");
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

    CudaCodecBackend backend(drv, reg);
    if (backend.reserve_scratch(64u, 9216u) != ORBIQ_OK) {
        std::cerr << "[FAIL] reserve_scratch failed: " << backend.last_error() << "\n";
        return 1;
    }

    test_loc_zero_all_codecs(reg);
    test_real_q2_pro_q4_and_fp16(drv, backend, stream.handle());
    test_real_q2_pro_alu_f12(drv, backend, stream.handle());

    if (g_failures > 0) {
        std::cerr << "[SUMMARY] test_cuda_codecs FAILED (" << g_failures << " failure(s))\n";
        return 1;
    }
    std::cout << "[SUMMARY] test_cuda_codecs PASSED (100% loc=0B, ALU_F12 + Q4_L16 + FP16 parity<=1e-5 on real .omoe bundle)\n";
    return 0;
}
