#include "backend/cuda/cuda_codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ptx_registry.h"
#include "format/omoe_reader.h"
#include "format/weight_store.h"
#include "tests/common/synthetic_fixtures.h"
#include "tests/common/test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace orbiq::cuda;
using namespace orbiq::format;
using namespace orbiq::test;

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
        return static_cast<uint16_t>(sign | ((m + round_bit) >> shift));
    }
    const uint32_t h_exp  = static_cast<uint32_t>(exp + 15) << 10u;
    const uint32_t h_mant = (mant + 0x00001000u) >> 13u;
    return static_cast<uint16_t>(sign | (h_exp + h_mant));
}

float fp16_to_f32_cpu(uint16_t h) noexcept {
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

uint64_t splitmix64_cpu(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

void fill_det_f32(std::vector<float>& v, uint64_t seed, float amp = 1.5f) {
    uint64_t s = seed;
    for (size_t i = 0; i < v.size(); ++i) {
        s = splitmix64_cpu(s);
        const double u = static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
        v[i] = static_cast<float>((u - 0.5) * amp);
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

// Pure-CPU RHT + per-256-block symmetric int8 quantize + dequantize (matches GPU `quant_warp_i8_sum` exactly!)
void rht_quant_dequant_cpu(
    const float* in,
    uint32_t rows,
    uint32_t K,
    uint64_t seed,
    omoe_rht_mode_t mode,
    std::vector<float>& out_dq
) {
    std::vector<float> rot(static_cast<size_t>(rows) * K);
    apply_rht_cpu(in, rot.data(), rows, K, seed, mode, false);
    out_dq.assign(static_cast<size_t>(rows) * K, 0.0f);
    const uint32_t n_blk = K / 256u;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < n_blk; ++b) {
            const size_t base = static_cast<size_t>(r) * K + b * 256u;
            float amax = 0.0f;
            for (uint32_t j = 0; j < 256u; ++j) amax = std::max(amax, std::fabs(rot[base + j]));
            if (amax <= 0.0f || !std::isfinite(amax)) continue;
            const float sc = amax / 127.0f;
            const float inv_sc = 127.0f / amax;
            for (uint32_t j = 0; j < 256u; ++j) {
                float qf = std::nearbyintf(rot[base + j] * inv_sc);
                int32_t q = std::clamp(static_cast<int32_t>(qf), -127, 127);
                out_dq[base + j] = static_cast<float>(q) * sc;
            }
        }
    }
}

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
    REQUIRE_EQ(d_raw.allocate(drv, tv.payload.size), ORBIQ_OK);
    REQUIRE_EQ(d_raw.copy_from_host(tv.payload.data, tv.payload.size), ORBIQ_OK);

    const size_t tile_bytes = (tv.codec_id == OMOE_CODEC_Q4_KWT_L16)
        ? (static_cast<size_t>(mt_cnt) * n_b256 * 256u * 16u)
        : (static_cast<size_t>(mt_cnt) * n_b256 * 128u * 16u);
    REQUIRE_EQ(out.w_tiles.allocate(drv, tile_bytes), ORBIQ_OK);
    REQUIRE_EQ(backend.repack_tiles(tv.codec_id, d_raw.ptr(), out.w_tiles.ptr(), out.M, out.K, stream), ORBIQ_OK);

    if (tv.codec_id == OMOE_CODEC_Q4_KWT_L16) {
        DeviceBuffer d_sraw;
        REQUIRE_EQ(d_sraw.allocate(drv, tv.scales.size), ORBIQ_OK);
        REQUIRE_EQ(d_sraw.copy_from_host(tv.scales.data, tv.scales.size), ORBIQ_OK);
        const size_t tiled_sc_bytes = static_cast<size_t>(mt_cnt) * n_b256 * 32u * sizeof(uint16_t);
        REQUIRE_EQ(out.scales.allocate(drv, tiled_sc_bytes), ORBIQ_OK);
        REQUIRE_EQ(backend.repack_q4_scales(d_sraw.ptr(), out.scales.ptr(), out.M, out.K, stream), ORBIQ_OK);
    } else {
        REQUIRE_EQ(out.scales.allocate(drv, tv.scales.size), ORBIQ_OK);
        REQUIRE_EQ(out.scales.copy_from_host(tv.scales.data, tv.scales.size), ORBIQ_OK);
    }
    REQUIRE_EQ(drv.stream_synchronize(stream), ORBIQ_OK);
    return out;
}

// Build a deterministic, rich synthetic `.omoe` bundle in a temp file covering
// Q4_KWT_L16, Q2_IHT_F12 (mixed compacted L0 experts), and RAW FP16 — zero external 10 GB model required!
SyntheticOmoeTensor make_q4_tensor(
    const std::string& name, const std::string& role,
    uint32_t M, uint32_t K, uint64_t rht_seed, const std::string& rht_mode_str, uint64_t fill_seed
) {
    SyntheticOmoeTensor t;
    t.name              = name;
    t.role_str          = role;
    t.codec_id_str      = "Q4_KWT_L16";
    t.variant           = "V1_L16_WEYL_EM";
    t.shape             = {static_cast<int64_t>(M), static_cast<int64_t>(K)};
    t.orig_shape        = t.shape;
    t.rht_seed          = rht_seed;
    t.rht_mode_str      = rht_mode_str;
    t.gamma             = 1.0;
    t.payload_dtype_str = "uint32";
    t.scales_dtype_str  = "float16";

    const size_t n_words = static_cast<size_t>(M) * (K / 8u);
    t.payload.resize(n_words * sizeof(uint32_t));
    uint64_t s = fill_seed;
    for (size_t i = 0; i < n_words; ++i) {
        s = splitmix64_cpu(s);
        const uint32_t w = static_cast<uint32_t>(s);
        std::memcpy(t.payload.data() + i * 4u, &w, 4u);
    }
    const size_t n_sc = static_cast<size_t>(M) * (K / 256u);
    t.scales.resize(n_sc * sizeof(uint16_t));
    for (size_t i = 0; i < n_sc; ++i) {
        s = splitmix64_cpu(s);
        const float v = 0.02f + 0.06f * static_cast<float>((s & 1023u)) / 1023.0f;
        const uint16_t h = f32_to_fp16_cpu(v);
        std::memcpy(t.scales.data() + i * 2u, &h, 2u);
    }
    return t;
}

SyntheticOmoeTensor make_q2_tensor(
    const std::string& name, const std::string& role,
    uint32_t M, uint32_t K, uint64_t rht_seed, const std::string& rht_mode_str,
    uint64_t fill_seed, bool zero_skip, uint32_t n_active, uint32_t orig_inter, uint32_t down_padded_k
) {
    SyntheticOmoeTensor t;
    t.name              = name;
    t.role_str          = role;
    t.codec_id_str      = "Q2_IHT_F12";
    t.variant           = "L16_FSH5";
    t.shape             = {static_cast<int64_t>(M), static_cast<int64_t>(K)};
    t.orig_shape        = {static_cast<int64_t>(orig_inter > 0u ? orig_inter : M), static_cast<int64_t>(K)};
    t.rht_seed          = rht_seed;
    t.rht_mode_str      = rht_mode_str;
    t.gamma             = 0.085;
    t.payload_dtype_str = "uint32";
    t.scales_dtype_str  = "float16";
    t.zero_skip         = zero_skip;
    t.n_active          = n_active;
    t.orig_inter        = orig_inter;
    t.n_zero            = (orig_inter > n_active) ? (orig_inter - n_active) : 0u;
    t.down_padded_k     = down_padded_k;

    const size_t n_words = static_cast<size_t>(M) * (K / 16u);
    t.payload.resize(n_words * sizeof(uint32_t));
    uint64_t s = fill_seed;
    for (size_t i = 0; i < n_words; ++i) {
        s = splitmix64_cpu(s);
        const uint32_t w = static_cast<uint32_t>(s);
        std::memcpy(t.payload.data() + i * 4u, &w, 4u);
    }
    t.scales.resize(static_cast<size_t>(M) * sizeof(uint16_t));
    for (uint32_t r = 0; r < M; ++r) {
        s = splitmix64_cpu(s);
        const float v = 0.015f + 0.035f * static_cast<float>((s & 1023u)) / 1023.0f;
        const uint16_t h = f32_to_fp16_cpu(v);
        std::memcpy(t.scales.data() + r * 2u, &h, 2u);
    }
    return t;
}

struct GpuCodecEnv {
    CudaDriver        drv;
    PtxKernelRegistry reg;
    CudaStream        stream;
    std::string       synth_path;
    OmoeReader        reader;
    bool              ready = false;

    void ensure() {
        if (ready) return;
        std::string err;
        REQUIRE_EQ(drv.open(0, &err), ORBIQ_OK);
        REQUIRE_EQ(reg.load_all(drv, /*enforce_zero_local=*/true, &err), ORBIQ_OK);
        REQUIRE_EQ(stream.create(drv), ORBIQ_OK);

        SyntheticOmoeBuilder b;
        b.default_moe_codec   = "Q2_IHT_F12";
        b.shared_expert_codec = "Q4_KWT_L16";
        b.rht_mode            = "rht_full";
        b.flags               = OMOE_FLAG_HAS_ZERO_MASK;

        // Proper 2048-entry FP16 Weyl-EM LUT (4096 B) spanning [-2.4, +2.4]
        {
            SyntheticOmoeCodecTable tbl;
            tbl.codec_id_str = "Q4_KWT_L16";
            tbl.variant      = "V1_L16_WEYL_EM";
            tbl.dtype_str    = "float16";
            tbl.shape        = {2048};
            tbl.gamma        = 1.0;
            tbl.data.resize(2048u * sizeof(uint16_t));
            for (uint32_t i = 0; i < 2048u; ++i) {
                const double u = (static_cast<double>(i) + 0.5) / 2048.0;
                const double centered = (u - 0.5) * 2.0;
                const float val = static_cast<float>(centered * (1.2 + 1.2 * centered * centered));
                const uint16_t h = f32_to_fp16_cpu(val);
                std::memcpy(tbl.data.data() + i * 2u, &h, 2u);
            }
            b.codec_tables.push_back(std::move(tbl));
        }
        // 0-byte ALU_F12 codec table
        {
            SyntheticOmoeCodecTable tbl;
            tbl.codec_id_str = "Q2_IHT_F12";
            tbl.variant      = "L16_FSH5";
            tbl.dtype_str    = "float16";
            tbl.shape        = {0};
            tbl.gamma        = 0.085;
            b.codec_tables.push_back(std::move(tbl));
        }

        // Q4 dense / shared expert / embed tensors
        b.tensors.push_back(make_q4_tensor("layers.0.mlp.shared_expert.gate_proj", "shared_expert",
                                           512u, 2048u, make_rht_seed(0, "shared_gate"), "rht_full", 0x1111ULL));
        b.tensors.push_back(make_q4_tensor("layers.0.mlp.shared_expert.up_proj", "shared_expert",
                                           512u, 2048u, make_rht_seed(0, "shared_gate"), "rht_full", 0x2222ULL));
        b.tensors.push_back(make_q4_tensor("layers.0.mlp.shared_expert.down_proj", "shared_expert",
                                           2048u, 512u, make_rht_seed(0, "shared_down"), "rht_full", 0x3333ULL));
        b.tensors.push_back(make_q4_tensor("model.language_model.embed_tokens.weight", "embedding",
                                           128u, 2048u, make_rht_seed(0, "embed"), "rht_256", 0x4444ULL));

        // RAW FP16 router [256, 2048] with varied values
        {
            SyntheticOmoeTensor tr;
            tr.name              = "layers.0.mlp.gate.weight";
            tr.role_str          = "router";
            tr.codec_id_str      = "RAW";
            tr.shape             = {256, 2048};
            tr.orig_shape        = {256, 2048};
            tr.payload_dtype_str = "float16";
            tr.payload.resize(256u * 2048u * 2u);
            uint64_t s = 0x5555ULL;
            for (size_t i = 0; i < 256u * 2048u; ++i) {
                s = splitmix64_cpu(s);
                const float v = (static_cast<float>(s & 2047u) / 1024.0f - 1.0f) * 0.2f;
                const uint16_t h = f32_to_fp16_cpu(v);
                std::memcpy(tr.payload.data() + i * 2u, &h, 2u);
            }
            b.tensors.push_back(std::move(tr));
        }

        // 7 compacted Q2_IHT_F12 MoE experts (mixed n_active -> dk=256 and dk=512)
        const uint32_t n_acts[7] = {232u, 256u, 410u, 180u, 512u, 93u, 333u};
        const uint32_t dks[7]    = {256u, 256u, 512u, 256u, 512u, 256u, 512u};
        const uint64_t seed_gu = make_rht_seed(0, "gate");
        const uint64_t seed_dn = make_rht_seed(0, "down");
        for (uint32_t e = 0; e < 7u; ++e) {
            const std::string pfx = "layers.0.mlp.experts." + std::to_string(e) + ".";
            b.tensors.push_back(make_q2_tensor(pfx + "gate_proj", "moe_expert",
                                               n_acts[e], 2048u, seed_gu, "rht_full",
                                               0xA000ULL + e * 3u, true, n_acts[e], 512u, 0u));
            b.tensors.push_back(make_q2_tensor(pfx + "up_proj", "moe_expert",
                                               n_acts[e], 2048u, seed_gu, "rht_full",
                                               0xA000ULL + e * 3u + 1u, true, n_acts[e], 512u, 0u));
            b.tensors.push_back(make_q2_tensor(pfx + "down_proj", "moe_expert",
                                               2048u, dks[e], seed_dn, "rht_full",
                                               0xA000ULL + e * 3u + 2u, true, n_acts[e], 512u, dks[e]));
        }

        synth_path = (std::filesystem::temp_directory_path() / "orbiq_test_cuda_codecs_synth.omoe").string();
        REQUIRE_TRUE(b.write_to_file(synth_path));
        REQUIRE_EQ(reader.open(synth_path, &err), ORBIQ_OK);
        ready = true;
    }

    ~GpuCodecEnv() {
        reader.close();
        if (!synth_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(synth_path, ec);
        }
    }
};

GpuCodecEnv& env() {
    static GpuCodecEnv e;
    e.ensure();
    return e;
}

ORBIQ_TEST(CudaCodecs, ZeroSpillAuditAllCodecs) {
    auto& e = env();
    const char* expected[] = {
        "moe_group_slots_u32", "moe_reduce_slots_f32",
        "gemv_dense_alu_f12", "gemm_dense_alu_f12", "gemm_dense_alu_f12_tc_bm16", "gemm_dense_alu_f12_tc_bm32",
        "moe_gu_alu_f12_dev", "moe_dn_alu_f12_dev", "moe_gu_alu_f12_grouped_dev", "moe_dn_alu_f12_grouped_dev",
        "gemv_dense_alu_generic", "gemm_dense_alu_generic", "gemm_dense_alu_generic_tc_bm16", "gemm_dense_alu_generic_tc_bm32",
        "moe_gu_alu_generic_dev", "moe_dn_alu_generic_dev", "moe_gu_alu_generic_grouped_dev", "moe_dn_alu_generic_grouped_dev",
        "gemv_dense_kwt_q4_l16", "gemm_dense_kwt_q4_l16", "gemm_dense_kwt_q4_l16_tc_bm16", "gemm_dense_kwt_q4_l16_tc_bm32",
        "moe_gu_kwt_q4_l16_dev", "moe_dn_kwt_q4_l16_dev", "moe_gu_kwt_q4_l16_grouped_dev", "moe_dn_kwt_q4_l16_grouped_dev",
        "embed_gather_q4_l16", "embed_gather_fp16", "gemv_dense_fp16", "gemv_dense_fp16_kpar", "gemv_dense_fp16_kpar4", "gemv_dense_fp16_pair_kpar", "gemv_dense_fp16_pair_kpar8", "gemm_dense_fp16",
        "unpack_q4_l16_to_i8_b256", "pack_f16_to_i8_b256", "gemv_dense_i8_b256", "gemv_dense_i8_b256_kpar", "gemm_dense_i8_b256", "gemm_dense_i8_b256_tc_bm16", "gemm_dense_i8_b256_tc_bm32",
        "unpack_q4_l16_to_u6_b256", "unpack_q4_l16_to_u6_b256_t32",
        "gemv_dense_u6_b256", "gemv_dense_u6_b256_kpar", "gemv_dense_u6_b256_kpar64", "gemv_dense_u6_b256_pair", "gemv_dense_u6_b256_kpar64_pair", "gemv_dense_u6_b256_triple", "gemv_dense_u6_b256_kpar64_triple", "gemv_dense_u6_b256_gu_swiglu", "gemv_dense_u6_b256_gu_swiglu_kpar64",
        "gemv_dense_u6_b256_t32", "gemv_dense_u6_b256_t32_w8", "gemv_dense_u6_b256_t32_pair", "gemv_dense_u6_b256_t32_triple", "gemv_dense_u6_b256_t32_gu_swiglu", "gemv_dense_u6_b256_t32_gu_split", "silu_mul_and_zero_f32",
        "gemm_dense_u6_b256", "gemm_dense_u6_b256_tc_bm16", "gemm_dense_u6_b256_tc_bm32",
        "gemm_dense_u6_b256_t32", "gemm_dense_u6_b256_t32_tc_bm16", "gemm_dense_u6_b256_t32_tc_bm32",
        "unpack_q4_l16_to_u4_b64", "gemv_dense_u4_b64", "gemv_dense_u4_b64_w8", "gemv_dense_u4_b64_k64", "gemv_dense_u4_b64_q8", "gemv_dense_u4_b64_pair", "gemv_dense_u4_b64_pair_w8", "gemv_dense_u4_b64_pair_q8", "gemv_dense_u4_b64_triple", "gemv_dense_u4_b64_triple_w8", "gemv_dense_u4_b64_triple_q8", "gemv_dense_u4_b64_gu_swiglu", "gemv_dense_u4_b64_w8_gu_swiglu", "gemv_dense_u4_b64_k64_gu_swiglu", "gemv_dense_u4_b64_q8_gu_swiglu", "gemv_dense_u4_b64_gu_split", "gemm_dense_u4_b64", "gemm_dense_u4_b64_tc_bm16", "gemm_dense_u4_b64_tc_bm32",
        "gemv_dense_alu_f12_b1_fused_k2048", "gemv_dense_alu_f12_b1_fused_k4096",
        "gemv_dense_alu_generic_b1_fused_k2048", "gemv_dense_alu_generic_b1_fused_k4096",
        "moe_gu_alu_f12_b1_dev", "moe_gu_alu_generic_b1_dev",
        "moe_dn_alu_f12_b1_dev", "moe_dn_alu_generic_b1_dev"
    };
    for (const char* name : expected) {
        const auto* ka = e.reg.get_attributes(name);
        REQUIRE_TRUE(ka != nullptr);
        EXPECT_EQ(ka->local_bytes, 0);
    }
    for (const auto& ka : e.reg.all_attributes()) {
        EXPECT_EQ(ka.local_bytes, 0);
    }
    EXPECT_GE(e.reg.kernel_count(), 94u);
}

ORBIQ_TEST(CudaCodecs, SyntheticQ4DenseMoeEmbedW8A8U6AndFp16) {
    auto& e = env();
    const uint64_t base_live = e.drv.live_alloc_bytes();

    {
        CudaCodecBackend backend(e.drv, e.reg);
        REQUIRE_EQ(backend.reserve_scratch(64u, 2048u), ORBIQ_OK);

        const auto* lut_q4_tbl = e.reader.codec_table(OMOE_CODEC_Q4_KWT_L16);
        REQUIRE_TRUE(lut_q4_tbl != nullptr && lut_q4_tbl->data.size == 4096u);
        DeviceBuffer d_lut_q4;
        REQUIRE_EQ(d_lut_q4.allocate(e.drv, 4096u), ORBIQ_OK);
        REQUIRE_EQ(d_lut_q4.copy_from_host(lut_q4_tbl->data.data, 4096u), ORBIQ_OK);
        const CodecLutDevice lut_q4 = CodecLutDevice::for_q4_l16(d_lut_q4.ptr(), 4096u, 1.0f);

        // 1. Q4_KWT_L16 Dense GEMV & Batched GEMM (N=1,16,32,64)
        for (const char* tname : {"layers.0.mlp.shared_expert.gate_proj", "layers.0.mlp.shared_expert.down_proj"}) {
            const auto* tv = e.reader.find_tensor(tname);
            REQUIRE_TRUE(tv != nullptr);
            const uint32_t M = static_cast<uint32_t>(tv->shape[0]);
            const uint32_t K = static_cast<uint32_t>(tv->shape[1]);
            auto gpu_w = upload_and_repack(e.drv, backend, *tv, e.stream.handle());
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
                REQUIRE_EQ(d_x.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y.allocate(e.drv, static_cast<size_t>(N) * M * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)), ORBIQ_OK);

                orbiq_status_t st = (N == 1u)
                    ? backend.dense_gemv(OMOE_CODEC_Q4_KWT_L16, gpu_w.w_tiles.ptr(), gpu_w.scales.ptr(),
                                         lut_q4, d_x.ptr(), d_y.ptr(), M, K, tv->rht_seed, tv->rht_mode, e.stream.handle())
                    : backend.dense_gemm(OMOE_CODEC_Q4_KWT_L16, gpu_w.w_tiles.ptr(), gpu_w.scales.ptr(),
                                         lut_q4, d_x.ptr(), d_y.ptr(), N, M, K, tv->rht_seed, tv->rht_mode, e.stream.handle());
                REQUIRE_EQ(st, ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

                std::vector<float> h_y(static_cast<size_t>(N) * M);
                REQUIRE_EQ(d_y.copy_to_host(h_y.data(), h_y.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(h_y, Y_ref), 1e-5f);
            }

            // W8A8-b256, UINT6-asym-b256, & UINT4-asym-b64 unpack + GEMV/GEMM parity
            const uint32_t mt_u4 = (M + 31u) >> 5u;
            const uint32_t ng64  = K >> 6u;
            DeviceBuffer d_wraw, d_sraw, d_wi8, d_wsc, d_wu6, d_wu6sc, d_wu4, d_wu4sc;
            REQUIRE_EQ(d_wraw.allocate(e.drv, tv->payload.size), ORBIQ_OK);
            REQUIRE_EQ(d_sraw.allocate(e.drv, tv->scales.size), ORBIQ_OK);
            REQUIRE_EQ(d_wraw.copy_from_host(tv->payload.data, tv->payload.size), ORBIQ_OK);
            REQUIRE_EQ(d_sraw.copy_from_host(tv->scales.data, tv->scales.size), ORBIQ_OK);
            REQUIRE_EQ(d_wi8.allocate(e.drv, static_cast<size_t>(M) * K), ORBIQ_OK);
            REQUIRE_EQ(d_wsc.allocate(e.drv, static_cast<size_t>(M) * (K >> 8u) * sizeof(uint16_t)), ORBIQ_OK);
            REQUIRE_EQ(d_wu6.allocate(e.drv, static_cast<size_t>(M) * (K >> 8u) * 192u), ORBIQ_OK);
            REQUIRE_EQ(d_wu6sc.allocate(e.drv, static_cast<size_t>(M) * (K >> 8u) * sizeof(uint32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_wu4.allocate(e.drv, static_cast<size_t>(mt_u4) * ng64 * 64u * 16u), ORBIQ_OK);
            REQUIRE_EQ(d_wu4sc.allocate(e.drv, static_cast<size_t>(mt_u4) * ng64 * 32u * sizeof(uint32_t)), ORBIQ_OK);

            REQUIRE_EQ(backend.unpack_q4_to_i8_b256(d_wraw.ptr(), d_sraw.ptr(), lut_q4, d_wi8.ptr(), d_wsc.ptr(), M, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_u6_b256(d_wraw.ptr(), d_sraw.ptr(), lut_q4, d_wu6.ptr(), d_wu6sc.ptr(), M, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_u4_b64(d_wraw.ptr(), d_sraw.ptr(), lut_q4, d_wu4.ptr(), d_wu4sc.ptr(), M, K, e.stream.handle()), ORBIQ_OK);

            for (uint32_t N : {1u, 15u}) {
                std::vector<float> h_x(static_cast<size_t>(N) * K);
                fill_det_f32(h_x, 88800ULL + N + M);
                DeviceBuffer d_x, d_y_q4, d_y_i8, d_y_u6, d_y_u4;
                REQUIRE_EQ(d_x.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y_q4.allocate(e.drv, static_cast<size_t>(N) * M * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y_i8.allocate(e.drv, static_cast<size_t>(N) * M * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y_u6.allocate(e.drv, static_cast<size_t>(N) * M * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y_u4.allocate(e.drv, static_cast<size_t>(N) * M * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)), ORBIQ_OK);

                if (N == 1u) {
                    REQUIRE_EQ(backend.dense_gemv(OMOE_CODEC_Q4_KWT_L16, gpu_w.w_tiles.ptr(), gpu_w.scales.ptr(), lut_q4,
                                                  d_x.ptr(), d_y_q4.ptr(), M, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);
                    REQUIRE_EQ(backend.dense_gemv_i8_b256(d_wi8.ptr(), d_wsc.ptr(), d_x.ptr(), d_y_i8.ptr(), M, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);
                    REQUIRE_EQ(backend.dense_gemv_u6_b256(d_wu6.ptr(), d_wu6sc.ptr(), d_x.ptr(), d_y_u6.ptr(), M, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);
                    REQUIRE_EQ(backend.dense_gemv_u4_b64(d_wu4.ptr(), d_wu4sc.ptr(), d_x.ptr(), d_y_u4.ptr(), M, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);
                } else {
                    REQUIRE_EQ(backend.dense_gemm(OMOE_CODEC_Q4_KWT_L16, gpu_w.w_tiles.ptr(), gpu_w.scales.ptr(), lut_q4,
                                                  d_x.ptr(), d_y_q4.ptr(), N, M, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);
                    REQUIRE_EQ(backend.dense_gemm_i8_b256(d_wi8.ptr(), d_wsc.ptr(), d_x.ptr(), d_y_i8.ptr(), N, M, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);
                    REQUIRE_EQ(backend.dense_gemm_u6_b256(d_wu6.ptr(), d_wu6sc.ptr(), d_x.ptr(), d_y_u6.ptr(), N, M, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);
                    REQUIRE_EQ(backend.dense_gemm_u4_b64(d_wu4.ptr(), d_wu4sc.ptr(), d_x.ptr(), d_y_u4.ptr(), N, M, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);
                }
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

                std::vector<float> y_q4(static_cast<size_t>(N) * M), y_i8(static_cast<size_t>(N) * M), y_u6(static_cast<size_t>(N) * M), y_u4(static_cast<size_t>(N) * M);
                REQUIRE_EQ(d_y_q4.copy_to_host(y_q4.data(), y_q4.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y_i8.copy_to_host(y_i8.data(), y_i8.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y_u6.copy_to_host(y_u6.data(), y_u6.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y_u4.copy_to_host(y_u4.data(), y_u4.size() * sizeof(float)), ORBIQ_OK);

                auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
                    double dot = 0.0, n1 = 0.0, n2 = 0.0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        dot += static_cast<double>(a[i]) * b[i];
                        n1  += static_cast<double>(a[i]) * a[i];
                        n2  += static_cast<double>(b[i]) * b[i];
                    }
                    return dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
                };
                EXPECT_GE(cos_sim(y_q4, y_i8), 0.9998);
                EXPECT_GE(cos_sim(y_q4, y_u6), 0.9993);
                EXPECT_GE(cos_sim(y_q4, y_u4), 0.9950);

                if (N == 15u) {
                    DeviceBuffer d_y1_i8, d_y1_u6, d_y1_u4;
                    REQUIRE_EQ(d_y1_i8.allocate(e.drv, M * sizeof(float)), ORBIQ_OK);
                    REQUIRE_EQ(d_y1_u6.allocate(e.drv, M * sizeof(float)), ORBIQ_OK);
                    REQUIRE_EQ(d_y1_u4.allocate(e.drv, M * sizeof(float)), ORBIQ_OK);
                    REQUIRE_EQ(backend.dense_gemv_i8_b256(d_wi8.ptr(), d_wsc.ptr(), d_x.ptr(), d_y1_i8.ptr(), M, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);
                    REQUIRE_EQ(backend.dense_gemv_u6_b256(d_wu6.ptr(), d_wu6sc.ptr(), d_x.ptr(), d_y1_u6.ptr(), M, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);
                    REQUIRE_EQ(backend.dense_gemv_u4_b64(d_wu4.ptr(), d_wu4sc.ptr(), d_x.ptr(), d_y1_u4.ptr(), M, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);
                    REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                    std::vector<float> r0_i8(M), r0_u6(M), r0_u4(M);
                    REQUIRE_EQ(d_y1_i8.copy_to_host(r0_i8.data(), M * sizeof(float)), ORBIQ_OK);
                    REQUIRE_EQ(d_y1_u6.copy_to_host(r0_u6.data(), M * sizeof(float)), ORBIQ_OK);
                    REQUIRE_EQ(d_y1_u4.copy_to_host(r0_u4.data(), M * sizeof(float)), ORBIQ_OK);
                    EXPECT_LE(max_abs_diff(r0_i8, std::vector<float>(y_i8.begin(), y_i8.begin() + M)), 1e-5f);
                    EXPECT_LE(max_abs_diff(r0_u6, std::vector<float>(y_u6.begin(), y_u6.begin() + M)), 1e-5f);
                    EXPECT_LE(max_abs_diff(r0_u4, std::vector<float>(y_u4.begin(), y_u4.begin() + M)), 1e-5f);
                }
            }
        }

        // 2. Q4_KWT_L16 8-expert Fused MoE (7 active + 1 empty)
        {
            const auto* tg = e.reader.find_tensor("layers.0.mlp.shared_expert.gate_proj");
            const auto* tu = e.reader.find_tensor("layers.0.mlp.shared_expert.up_proj");
            const auto* td = e.reader.find_tensor("layers.0.mlp.shared_expert.down_proj");
            REQUIRE_TRUE(tg && tu && td);
            auto gw = upload_and_repack(e.drv, backend, *tg, e.stream.handle());
            auto uw = upload_and_repack(e.drv, backend, *tu, e.stream.handle());
            auto dw = upload_and_repack(e.drv, backend, *td, e.stream.handle());
            auto Wg = dequant_rot_q4_l16_cpu(reinterpret_cast<const uint32_t*>(tg->payload.data),
                                             reinterpret_cast<const uint16_t*>(tg->scales.data),
                                             reinterpret_cast<const uint16_t*>(lut_q4_tbl->data.data), 512u, 2048u);
            auto Wu = dequant_rot_q4_l16_cpu(reinterpret_cast<const uint32_t*>(tu->payload.data),
                                             reinterpret_cast<const uint16_t*>(tu->scales.data),
                                             reinterpret_cast<const uint16_t*>(lut_q4_tbl->data.data), 512u, 2048u);
            auto Wd = dequant_rot_q4_l16_cpu(reinterpret_cast<const uint32_t*>(td->payload.data),
                                             reinterpret_cast<const uint16_t*>(td->scales.data),
                                             reinterpret_cast<const uint16_t*>(lut_q4_tbl->data.data), 2048u, 512u);

            std::vector<DeviceExpertSlot> tbl(8);
            for (int ex = 0; ex < 7; ++ex) {
                tbl[ex] = {gw.w_tiles.ptr(), gw.scales.ptr(), uw.w_tiles.ptr(), uw.scales.ptr(),
                           dw.w_tiles.ptr(), dw.scales.ptr(), 512u, 512u};
            }
            tbl[7] = DeviceExpertSlot{};

            std::vector<int32_t> ids = {0, 1, 2, 3, 4, 5, 6, 7};
            std::vector<float> rw = {0.20f, 0.15f, 0.15f, 0.12f, 0.12f, 0.10f, 0.08f, 0.08f};
            std::vector<float> h_x(2048u), h_xrot(2048u);
            fill_det_f32(h_x, 40404ULL, 0.35f);
            apply_rht_cpu(h_x.data(), h_xrot.data(), 1u, 2048u, tg->rht_seed, tg->rht_mode, false);

            DeviceBuffer d_tbl, d_ids, d_rw, d_x, d_xrot, d_h, d_hrot, d_y;
            REQUIRE_EQ(d_tbl.allocate(e.drv, tbl.size() * sizeof(DeviceExpertSlot)), ORBIQ_OK);
            REQUIRE_EQ(d_ids.allocate(e.drv, ids.size() * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_rw.allocate(e.drv, rw.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_x.allocate(e.drv, 2048u * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_xrot.allocate(e.drv, 2048u * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_h.allocate(e.drv, 8u * 512u * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_hrot.allocate(e.drv, 8u * 512u * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_y.allocate(e.drv, 2048u * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_tbl.copy_from_host(tbl.data(), tbl.size() * sizeof(DeviceExpertSlot)), ORBIQ_OK);
            REQUIRE_EQ(d_ids.copy_from_host(ids.data(), ids.size() * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_rw.copy_from_host(rw.data(), rw.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)), ORBIQ_OK);

            REQUIRE_EQ(backend.rht_forward(d_x.ptr(), d_xrot.ptr(), 1u, 2048u, tg->rht_seed, tg->rht_mode, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.moe_gate_up_swiglu_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl.ptr(), d_ids.ptr(),
                                                      d_xrot.ptr(), 0ULL, 0ULL, d_h.ptr(),
                                                      1u, 8u, 512u, 2048u, lut_q4, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.rht_moe_down_prep_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl.ptr(), d_ids.ptr(),
                                                     d_h.ptr(), d_hrot.ptr(), 0ULL, 0ULL,
                                                     1u, 8u, 512u, td->rht_seed, td->rht_mode, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.moe_down_reduce_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl.ptr(), d_ids.ptr(), d_rw.ptr(),
                                                   d_hrot.ptr(), 0ULL, 0ULL, d_y.ptr(),
                                                   1u, 8u, 2048u, 512u, lut_q4, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<float> h_h_gpu(8u * 512u), h_y(2048u);
            REQUIRE_EQ(d_h.copy_to_host(h_h_gpu.data(), h_h_gpu.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_y.copy_to_host(h_y.data(), h_y.size() * sizeof(float)), ORBIQ_OK);

            auto g_r = matmul_nt_cpu(h_xrot, Wg, 1u, 512u, 2048u);
            auto u_r = matmul_nt_cpu(h_xrot, Wu, 1u, 512u, 2048u);
            std::vector<float> h_cpu(512u), h_cpu_rot(512u);
            for (uint32_t i = 0; i < 512u; ++i) h_cpu[i] = (g_r[i] / (1.0f + std::exp(-g_r[i]))) * u_r[i];
            float err_gu = 0.0f;
            for (uint32_t i = 0; i < 512u; ++i) {
                err_gu = std::max(err_gu, std::fabs(h_h_gpu[i] - h_cpu[i]));
                EXPECT_EQ(h_h_gpu[7u * 512u + i], 0.0f);
            }
            apply_rht_cpu(h_cpu.data(), h_cpu_rot.data(), 1u, 512u, td->rht_seed, td->rht_mode, false);
            auto dn_r = matmul_nt_cpu(h_cpu_rot, Wd, 1u, 2048u, 512u);
            float w_sum = 0.0f;
            for (int ex = 0; ex < 7; ++ex) w_sum += rw[ex];
            std::vector<float> y_ref(2048u);
            for (uint32_t j = 0; j < 2048u; ++j) y_ref[j] = dn_r[j] * w_sum;

            EXPECT_LE(err_gu, 1e-5f);
            EXPECT_LE(max_abs_diff(h_y, y_ref), 1e-5f);
        }

        // 3. embed_gather_q4 + RAW FP16 dense & embed_gather_fp16
        {
            const auto* te = e.reader.find_tensor("model.language_model.embed_tokens.weight");
            REQUIRE_TRUE(te != nullptr);
            const uint32_t M = static_cast<uint32_t>(te->shape[0]);
            const uint32_t K = static_cast<uint32_t>(te->shape[1]);
            auto gpu_e = upload_and_repack(e.drv, backend, *te, e.stream.handle());

            std::vector<int32_t> tok_ids = {0, 1, 31, 32, 65, 127, -1};
            DeviceBuffer d_tids, d_out;
            REQUIRE_EQ(d_tids.allocate(e.drv, tok_ids.size() * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_out.allocate(e.drv, tok_ids.size() * K * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_tids.copy_from_host(tok_ids.data(), tok_ids.size() * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(backend.embed_gather_q4(gpu_e.w_tiles.ptr(), gpu_e.scales.ptr(), lut_q4,
                                               d_tids.ptr(), d_out.ptr(), static_cast<uint32_t>(tok_ids.size()),
                                               K, te->rht_seed, te->rht_mode, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
            std::vector<float> h_out(tok_ids.size() * K);
            REQUIRE_EQ(d_out.copy_to_host(h_out.data(), h_out.size() * sizeof(float)), ORBIQ_OK);

            auto W_rot = dequant_rot_q4_l16_cpu(reinterpret_cast<const uint32_t*>(te->payload.data),
                                                reinterpret_cast<const uint16_t*>(te->scales.data),
                                                reinterpret_cast<const uint16_t*>(lut_q4_tbl->data.data), M, K);
            std::vector<float> W_unrot(W_rot.size());
            apply_rht_cpu(W_rot.data(), W_unrot.data(), M, K, te->rht_seed, te->rht_mode, true);
            float max_e = 0.0f;
            for (size_t t = 0; t < tok_ids.size(); ++t) {
                for (uint32_t j = 0; j < K; ++j) {
                    const float ref = (tok_ids[t] >= 0) ? W_unrot[static_cast<size_t>(tok_ids[t]) * K + j] : 0.0f;
                    max_e = std::max(max_e, std::fabs(h_out[t * K + j] - ref));
                }
            }
            EXPECT_LE(max_e, 1e-5f);
        }

        // RAW FP16 router
        {
            const auto* tr = e.reader.find_tensor("layers.0.mlp.gate.weight");
            REQUIRE_TRUE(tr != nullptr);
            const uint32_t M = static_cast<uint32_t>(tr->shape[0]);
            const uint32_t K = static_cast<uint32_t>(tr->shape[1]);
            DeviceBuffer d_w;
            REQUIRE_EQ(d_w.allocate(e.drv, tr->payload.size), ORBIQ_OK);
            REQUIRE_EQ(d_w.copy_from_host(tr->payload.data, tr->payload.size), ORBIQ_OK);

            const auto* w16 = reinterpret_cast<const uint16_t*>(tr->payload.data);
            std::vector<float> W_f32(static_cast<size_t>(M) * K);
            for (size_t i = 0; i < W_f32.size(); ++i) W_f32[i] = fp16_to_f32_cpu(w16[i]);

            const CodecLutDevice empty_lut{};
            for (uint32_t N : {1u, 16u, 32u}) {
                std::vector<float> h_x(static_cast<size_t>(N) * K);
                fill_det_f32(h_x, 55500ULL + N);
                auto Y_ref = matmul_nt_cpu(h_x, W_f32, N, M, K);
                DeviceBuffer d_x, d_y;
                REQUIRE_EQ(d_x.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y.allocate(e.drv, static_cast<size_t>(N) * M * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)), ORBIQ_OK);
                orbiq_status_t st = (N == 1u)
                    ? backend.dense_gemv(OMOE_CODEC_RAW, d_w.ptr(), 0ULL, empty_lut, d_x.ptr(), d_y.ptr(), M, K, 0ULL, OMOE_RHT_NONE, e.stream.handle())
                    : backend.dense_gemm(OMOE_CODEC_RAW, d_w.ptr(), 0ULL, empty_lut, d_x.ptr(), d_y.ptr(), N, M, K, 0ULL, OMOE_RHT_NONE, e.stream.handle());
                REQUIRE_EQ(st, ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> h_y(static_cast<size_t>(N) * M);
                REQUIRE_EQ(d_y.copy_to_host(h_y.data(), h_y.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(h_y, Y_ref), 1e-5f);
            }

            std::vector<int32_t> tids = {0, 17, 255, -1};
            DeviceBuffer d_tids, d_emb;
            REQUIRE_EQ(d_tids.allocate(e.drv, tids.size() * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_emb.allocate(e.drv, tids.size() * K * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_tids.copy_from_host(tids.data(), tids.size() * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(backend.embed_gather_fp16(d_w.ptr(), d_tids.ptr(), d_emb.ptr(),
                                                 static_cast<uint32_t>(tids.size()), K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
            std::vector<float> h_emb(tids.size() * K);
            REQUIRE_EQ(d_emb.copy_to_host(h_emb.data(), h_emb.size() * sizeof(float)), ORBIQ_OK);
            float err_e = 0.0f;
            for (size_t t = 0; t < tids.size(); ++t) {
                for (uint32_t j = 0; j < K; ++j) {
                    const float ref = (tids[t] >= 0) ? W_f32[static_cast<size_t>(tids[t]) * K + j] : 0.0f;
                    err_e = std::max(err_e, std::fabs(h_emb[t * K + j] - ref));
                }
            }
            EXPECT_EQ(err_e, 0.0f);
        }
    }

    EXPECT_EQ(e.drv.live_alloc_bytes(), base_live);
}

ORBIQ_TEST(CudaCodecs, AluF12DenseNullXsumAndTrueEndToEndStage1Plus2MoeParity) {
    auto& e = env();
    const uint64_t base_live = e.drv.live_alloc_bytes();

    {
        CudaCodecBackend backend(e.drv, e.reg);
        REQUIRE_EQ(backend.reserve_scratch(64u, 2048u), ORBIQ_OK);

        const auto* lut_alu_tbl = e.reader.codec_table(OMOE_CODEC_Q2_IHT_F12);
        REQUIRE_TRUE(lut_alu_tbl != nullptr && lut_alu_tbl->nbytes == 0ULL);
        const CodecLutDevice lut_alu = CodecLutDevice::for_alu_f12(static_cast<float>(lut_alu_tbl->gamma), 16u, 5u);

        // 1. ALU_F12 Dense GEMV & GEMM + explicit `x_sum == nullptr` safety check on BOTH
        //    `gemm_dense_alu_f12` and `gemm_dense_alu_generic`!
        {
            const auto* tv = e.reader.find_tensor("layers.0.mlp.experts.0.gate_proj");
            REQUIRE_TRUE(tv != nullptr);
            const uint32_t M = static_cast<uint32_t>(tv->shape[0]);
            const uint32_t K = static_cast<uint32_t>(tv->shape[1]);
            auto gpu_w = upload_and_repack(e.drv, backend, *tv, e.stream.handle());
            auto W_rot = dequant_rot_alu_f12_cpu(
                reinterpret_cast<const uint32_t*>(tv->payload.data),
                reinterpret_cast<const uint16_t*>(tv->scales.data),
                static_cast<float>(tv->gamma), M, K);

            for (uint32_t N : {1u, 16u, 32u}) {
                std::vector<float> h_x(static_cast<size_t>(N) * K);
                fill_det_f32(h_x, 70000ULL + N);
                // Add a strong non-zero DC bias so `sum_x != 0` and any broken `x_sum == nullptr`
                // path produces massive error!
                for (float& v : h_x) v += 0.65f;

                std::vector<float> X_dq_cpu;
                rht_quant_dequant_cpu(h_x.data(), N, K, tv->rht_seed, tv->rht_mode, X_dq_cpu);
                auto Y_ref = matmul_nt_cpu(X_dq_cpu, W_rot, N, M, K);

                DeviceBuffer d_x, d_y;
                REQUIRE_EQ(d_x.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y.allocate(e.drv, static_cast<size_t>(N) * M * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)), ORBIQ_OK);

                orbiq_status_t st = (N == 1u)
                    ? backend.dense_gemv(OMOE_CODEC_Q2_IHT_F12, gpu_w.w_tiles.ptr(), gpu_w.scales.ptr(),
                                         lut_alu, d_x.ptr(), d_y.ptr(), M, K, tv->rht_seed, tv->rht_mode, e.stream.handle())
                    : backend.dense_gemm(OMOE_CODEC_Q2_IHT_F12, gpu_w.w_tiles.ptr(), gpu_w.scales.ptr(),
                                         lut_alu, d_x.ptr(), d_y.ptr(), N, M, K, tv->rht_seed, tv->rht_mode, e.stream.handle());
                REQUIRE_EQ(st, ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

                std::vector<float> h_y(static_cast<size_t>(N) * M);
                REQUIRE_EQ(d_y.copy_to_host(h_y.data(), h_y.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(h_y, Y_ref), 1e-5f);

                // Direct launch of `gemm_dense_alu_f12` & `gemm_dense_alu_generic` with `x_sum == nullptr`
                if (N == 16u) {
                    DeviceBuffer d_xi8, d_xsc, d_y_null;
                    REQUIRE_EQ(d_xi8.allocate(e.drv, static_cast<size_t>(N) * K), ORBIQ_OK);
                    REQUIRE_EQ(d_xsc.allocate(e.drv, static_cast<size_t>(N) * (K >> 8u) * sizeof(float)), ORBIQ_OK);
                    REQUIRE_EQ(d_y_null.allocate(e.drv, static_cast<size_t>(N) * M * sizeof(float)), ORBIQ_OK);
                    REQUIRE_EQ(backend.rht256_quant_i8(d_x.ptr(), d_xi8.ptr(), d_xsc.ptr(), 0ULL,
                                                       N, K, tv->rht_seed, tv->rht_mode, e.stream.handle()), ORBIQ_OK);

                    DevicePtr pw = gpu_w.w_tiles.ptr(), ps = gpu_w.scales.ptr();
                    DevicePtr pxi = d_xi8.ptr(), pxsc = d_xsc.ptr(), null_sum = 0ULL, py = d_y_null.ptr();
                    uint32_t nt = N, m_arg = M, k_arg = K;
                    float gamma = static_cast<float>(tv->gamma);
                    const uint32_t gx = (M + 127u) >> 7u;
                    const uint32_t gy = (N + 7u) >> 3u;

                    // 1) gemm_dense_alu_f12 with x_sum == nullptr
                    {
                        FunctionHandle fn = e.reg.get_func("gemm_dense_alu_f12");
                        REQUIRE_TRUE(fn != nullptr);
                        void* args[] = {&pw, &ps, &pxi, &pxsc, &null_sum, &py, &nt, &m_arg, &k_arg, &gamma};
                        REQUIRE_EQ(e.drv.launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
                        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                        std::vector<float> h_yn(static_cast<size_t>(N) * M);
                        REQUIRE_EQ(d_y_null.copy_to_host(h_yn.data(), h_yn.size() * sizeof(float)), ORBIQ_OK);
                        EXPECT_LE(max_abs_diff(h_yn, Y_ref), 1e-5f);
                    }
                    // 2) gemm_dense_alu_generic with x_sum == nullptr
                    {
                        FunctionHandle fn = e.reg.get_func("gemm_dense_alu_generic");
                        REQUIRE_TRUE(fn != nullptr);
                        uint32_t tr_mask = 0xFFFFu, fold_sh = 5u, use_f12 = 1u, is_ih4 = 1u;
                        void* args[] = {&pw, &ps, &pxi, &pxsc, &null_sum, &py, &nt, &m_arg, &k_arg, &gamma,
                                        &tr_mask, &fold_sh, &use_f12, &is_ih4};
                        REQUIRE_EQ(e.drv.launch_kernel(fn, gx, gy, 1u, 128u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
                        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                        std::vector<float> h_yn(static_cast<size_t>(N) * M);
                        REQUIRE_EQ(d_y_null.copy_to_host(h_yn.data(), h_yn.size() * sizeof(float)), ORBIQ_OK);
                        EXPECT_LE(max_abs_diff(h_yn, Y_ref), 1e-5f);
                    }
                }
            }
        }

        // 2. TRUE End-to-End Stage 1 + Stage 2 ALU_F12 8-Expert MoE CPU Reference (ZERO GPU Stage-1 Bypass!)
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

            for (uint32_t ex = 0; ex < 7u; ++ex) {
                const std::string pfx = "layers.0.mlp.experts." + std::to_string(ex) + ".";
                const auto* tg = e.reader.find_tensor(pfx + "gate_proj");
                const auto* tu = e.reader.find_tensor(pfx + "up_proj");
                const auto* td = e.reader.find_tensor(pfx + "down_proj");
                REQUIRE_TRUE(tg && tu && td);
                seed_gu = tg->rht_seed; mode_gu = tg->rht_mode;
                seed_dn = td->rht_seed; mode_dn = td->rht_mode;

                g_bufs[ex] = upload_and_repack(e.drv, backend, *tg, e.stream.handle());
                u_bufs[ex] = upload_and_repack(e.drv, backend, *tu, e.stream.handle());
                d_bufs[ex] = upload_and_repack(e.drv, backend, *td, e.stream.handle());
                n_acts[ex] = tg->metadata.n_active;
                dks[ex]    = td->metadata.down_padded_k;
                table[ex] = {
                    g_bufs[ex].w_tiles.ptr(), g_bufs[ex].scales.ptr(),
                    u_bufs[ex].w_tiles.ptr(), u_bufs[ex].scales.ptr(),
                    d_bufs[ex].w_tiles.ptr(), d_bufs[ex].scales.ptr(),
                    n_acts[ex], dks[ex]
                };

                Wg_cpu[ex] = dequant_rot_alu_f12_cpu(
                    reinterpret_cast<const uint32_t*>(tg->payload.data),
                    reinterpret_cast<const uint16_t*>(tg->scales.data),
                    static_cast<float>(tg->gamma), n_acts[ex], hidden);
                Wu_cpu[ex] = dequant_rot_alu_f12_cpu(
                    reinterpret_cast<const uint32_t*>(tu->payload.data),
                    reinterpret_cast<const uint16_t*>(tu->scales.data),
                    static_cast<float>(tu->gamma), n_acts[ex], hidden);
                Wd_cpu[ex] = dequant_rot_alu_f12_cpu(
                    reinterpret_cast<const uint32_t*>(td->payload.data),
                    reinterpret_cast<const uint16_t*>(td->scales.data),
                    static_cast<float>(td->gamma), hidden, dks[ex]);
            }
            table[7] = DeviceExpertSlot{};

            std::vector<int32_t> h_topk_ids = {
                0, 1, 2, 3, 4, 5, 6, 7,
                7, 7, 7, 7, 7, 7, 7, 7
            };
            std::vector<float> h_topk_w(B * top_k, 0.125f);
            std::vector<float> h_x(B * hidden);
            fill_det_f32(h_x, 80808ULL, 0.5f);

            DeviceBuffer d_tbl, d_ids, d_w, d_x, d_xi8, d_xsc, d_xsum, d_h, d_hi8, d_hsc, d_hsum, d_y;
            REQUIRE_EQ(d_tbl.allocate(e.drv, table.size() * sizeof(DeviceExpertSlot)), ORBIQ_OK);
            REQUIRE_EQ(d_ids.allocate(e.drv, h_topk_ids.size() * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_w.allocate(e.drv, h_topk_w.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_x.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_xi8.allocate(e.drv, B * hidden), ORBIQ_OK);
            REQUIRE_EQ(d_xsc.allocate(e.drv, B * (hidden / 256u) * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_xsum.allocate(e.drv, B * (hidden / 256u) * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_h.allocate(e.drv, B * top_k * inter_stride * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_hi8.allocate(e.drv, B * top_k * inter_stride), ORBIQ_OK);
            REQUIRE_EQ(d_hsc.allocate(e.drv, B * top_k * (inter_stride / 256u) * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_hsum.allocate(e.drv, B * top_k * (inter_stride / 256u) * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_y.allocate(e.drv, B * hidden * sizeof(float)), ORBIQ_OK);

            REQUIRE_EQ(d_tbl.copy_from_host(table.data(), table.size() * sizeof(DeviceExpertSlot)), ORBIQ_OK);
            REQUIRE_EQ(d_ids.copy_from_host(h_topk_ids.data(), h_topk_ids.size() * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_w.copy_from_host(h_topk_w.data(), h_topk_w.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float)), ORBIQ_OK);

            REQUIRE_EQ(backend.rht256_quant_i8(d_x.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(),
                                               B, hidden, seed_gu, mode_gu, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.moe_gate_up_swiglu_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_ids.ptr(),
                                                      d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_h.ptr(),
                                                      B, top_k, inter_stride, hidden, lut_alu, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.rht_moe_down_prep_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_ids.ptr(),
                                                     d_h.ptr(), d_hi8.ptr(), d_hsc.ptr(), d_hsum.ptr(),
                                                     B, top_k, inter_stride, seed_dn, mode_dn, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.moe_down_reduce_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_ids.ptr(), d_w.ptr(),
                                                   d_hi8.ptr(), d_hsc.ptr(), d_hsum.ptr(), d_y.ptr(),
                                                   B, top_k, hidden, inter_stride, lut_alu, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<float> h_h_gpu(B * top_k * inter_stride), h_y_gpu(B * hidden);
            REQUIRE_EQ(d_h.copy_to_host(h_h_gpu.data(), h_h_gpu.size() * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_y.copy_to_host(h_y_gpu.data(), h_y_gpu.size() * sizeof(float)), ORBIQ_OK);

            // Batch 1 is all-empty experts -> exact 0.0f
            for (uint32_t j = 0; j < hidden; ++j) {
                EXPECT_EQ(h_y_gpu[hidden + j], 0.0f);
            }

            // Pure-CPU Stage 1 + RHT-quant + Stage 2 reference directly from `h_x`, `Wg_cpu`, `Wu_cpu`, `Wd_cpu`!
            std::vector<float> x0_dq_cpu;
            rht_quant_dequant_cpu(h_x.data(), 1u, hidden, seed_gu, mode_gu, x0_dq_cpu);

            std::vector<float> y0_ref(hidden, 0.0f);
            for (uint32_t ex = 0; ex < 7u; ++ex) {
                auto g_cpu = matmul_nt_cpu(x0_dq_cpu, Wg_cpu[ex], 1u, n_acts[ex], hidden);
                auto u_cpu = matmul_nt_cpu(x0_dq_cpu, Wu_cpu[ex], 1u, n_acts[ex], hidden);
                std::vector<float> h_cpu(dks[ex], 0.0f);
                for (uint32_t i = 0; i < n_acts[ex]; ++i) {
                    h_cpu[i] = (g_cpu[i] / (1.0f + std::exp(-g_cpu[i]))) * u_cpu[i];
                }
                // Verify GPU Stage 1 output directly against CPU SwiGLU!
                float err_s1 = 0.0f;
                for (uint32_t i = 0; i < n_acts[ex]; ++i) {
                    err_s1 = std::max(err_s1, std::fabs(h_h_gpu[ex * inter_stride + i] - h_cpu[i]));
                }
                EXPECT_LE(err_s1, 1e-5f);
                for (uint32_t i = n_acts[ex]; i < inter_stride; ++i) {
                    EXPECT_EQ(h_h_gpu[ex * inter_stride + i], 0.0f);
                }

                // Pure-CPU Stage 1.5 (rht_moe_down_prep_dev) + Stage 2 (moe_down_reduce_dev)
                const omoe_rht_mode_t eff_dn_mode = (dks[ex] == 256u) ? OMOE_RHT_256 : mode_dn;
                std::vector<float> h_dq_cpu;
                rht_quant_dequant_cpu(h_cpu.data(), 1u, dks[ex], seed_dn, eff_dn_mode, h_dq_cpu);
                auto dn_ref = matmul_nt_cpu(h_dq_cpu, Wd_cpu[ex], 1u, hidden, dks[ex]);
                for (uint32_t j = 0; j < hidden; ++j) y0_ref[j] += 0.125f * dn_ref[j];
            }
            // Empty slot 7 must be all zeros in Stage 1
            for (uint32_t i = 0; i < inter_stride; ++i) {
                EXPECT_EQ(h_h_gpu[7u * inter_stride + i], 0.0f);
            }

            std::vector<float> y0_gpu(h_y_gpu.begin(), h_y_gpu.begin() + hidden);
            EXPECT_LE(max_abs_diff(y0_gpu, y0_ref), 1e-5f);

            // B = 1 High-BW ALU MoE parity (Stage 1 + Stage 2, fast F12 + generic direct) vs y0_ref!
            {
                DeviceBuffer d_h1, d_hi8_1, d_hsc_1, d_hsum_1, d_y1;
                REQUIRE_EQ(d_h1.allocate(e.drv, top_k * inter_stride * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_hi8_1.allocate(e.drv, top_k * inter_stride), ORBIQ_OK);
                REQUIRE_EQ(d_hsc_1.allocate(e.drv, top_k * (inter_stride / 256u) * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_hsum_1.allocate(e.drv, top_k * (inter_stride / 256u) * sizeof(int32_t)), ORBIQ_OK);
                REQUIRE_EQ(d_y1.allocate(e.drv, hidden * sizeof(float)), ORBIQ_OK);

                REQUIRE_EQ(backend.moe_gate_up_swiglu_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_ids.ptr(),
                                                          d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_h1.ptr(),
                                                          1u, top_k, inter_stride, hidden, lut_alu, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.rht_moe_down_prep_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_ids.ptr(),
                                                         d_h1.ptr(), d_hi8_1.ptr(), d_hsc_1.ptr(), d_hsum_1.ptr(),
                                                         1u, top_k, inter_stride, seed_dn, mode_dn, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.moe_down_reduce_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_ids.ptr(), d_w.ptr(),
                                                       d_hi8_1.ptr(), d_hsc_1.ptr(), d_hsum_1.ptr(), d_y1.ptr(),
                                                       1u, top_k, hidden, inter_stride, lut_alu, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> y1_fast(hidden);
                REQUIRE_EQ(d_y1.copy_to_host(y1_fast.data(), y1_fast.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(y1_fast, y0_ref), 1e-5f);

                // Verify `moe_gu_alu_generic_b1_dev` and `moe_dn_alu_generic_b1_dev` + `moe_reduce_slots_f32` with `x_sum == nullptr`
                FunctionHandle fn_gu_gen  = e.reg.get_func("moe_gu_alu_generic_b1_dev");
                FunctionHandle fn_dn_gen  = e.reg.get_func("moe_dn_alu_generic_b1_dev");
                FunctionHandle fn_red_gen = e.reg.get_func("moe_reduce_slots_f32");
                REQUIRE_TRUE(fn_gu_gen != nullptr && fn_dn_gen != nullptr && fn_red_gen != nullptr);
                DeviceBuffer d_slot_y1;
                REQUIRE_EQ(d_slot_y1.allocate(e.drv, top_k * hidden * sizeof(float)), ORBIQ_OK);
                DevicePtr ptbl = d_tbl.ptr(), pids = d_ids.ptr(), pw = d_w.ptr();
                DevicePtr pxi = d_xi8.ptr(), pxsc = d_xsc.ptr(), phi8 = d_hi8_1.ptr(), phsc = d_hsc_1.ptr();
                DevicePtr ph1 = d_h1.ptr(), psly1 = d_slot_y1.ptr(), py1 = d_y1.ptr(), null_sum = 0ULL;
                uint32_t bs1 = 1u, tk = top_k, istd = inter_stride, hd = hidden, ne = 16u;
                float gm = static_cast<float>(lut_alu_tbl->gamma);
                uint32_t tr_m = 0xFFFFu, fsh = 5u, uf12 = 1u, ih4 = 1u;
                void* gu_args[] = {&ptbl, &pids, &pxi, &pxsc, &null_sum, &ph1, &tk, &istd, &hd, &gm, &tr_m, &fsh, &uf12, &ih4, &ne};
                REQUIRE_EQ(e.drv.launch_kernel(fn_gu_gen, (inter_stride + 31u) >> 5u, top_k, 1u, 128u, 1u, 1u, 0u, e.stream.handle(), gu_args), ORBIQ_OK);
                void* dn_args[] = {&ptbl, &pids, &pw, &phi8, &phsc, &null_sum, &psly1, &tk, &hd, &istd, &gm, &tr_m, &fsh, &uf12, &ih4, &ne};
                REQUIRE_EQ(e.drv.launch_kernel(fn_dn_gen, (hidden + 31u) >> 5u, top_k, 1u, 64u, 1u, 1u, 0u, e.stream.handle(), dn_args), ORBIQ_OK);
                void* red_args[] = {&psly1, &py1, &bs1, &tk, &hd};
                REQUIRE_EQ(e.drv.launch_kernel(fn_red_gen, (hidden + 127u) >> 7u, 1u, 1u, 128u, 1u, 1u, 0u, e.stream.handle(), red_args), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> y1_gen(hidden);
                REQUIRE_EQ(d_y1.copy_to_host(y1_gen.data(), y1_gen.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(y1_gen, y0_ref), 1e-5f);
            }

            // 3. Out-of-bounds expert ID (`eid >= num_experts` and `eid < 0`) guard check on
            //    Q2 ALU_F12 + Q4 KWT_L16 MoE kernels (must NOT crash or corrupt valid slots!).
            {
                const uint32_t num_experts = 8u;
                std::vector<int32_t> oob_ids = {999999, -5, 8, 1000000, 7, 7, 7, 7};
                DeviceBuffer d_oob_ids, d_oob_w, d_oob_h, d_oob_y;
                REQUIRE_EQ(d_oob_ids.allocate(e.drv, oob_ids.size() * sizeof(int32_t)), ORBIQ_OK);
                REQUIRE_EQ(d_oob_w.allocate(e.drv, 8u * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_oob_h.allocate(e.drv, 8u * inter_stride * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_oob_y.allocate(e.drv, hidden * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_oob_ids.copy_from_host(oob_ids.data(), oob_ids.size() * sizeof(int32_t)), ORBIQ_OK);
                std::vector<float> oob_w(8u, 0.125f);
                REQUIRE_EQ(d_oob_w.copy_from_host(oob_w.data(), oob_w.size() * sizeof(float)), ORBIQ_OK);
                d_oob_h.zero();
                d_oob_y.zero();

                REQUIRE_EQ(backend.moe_gate_up_swiglu_dev(
                    OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_oob_ids.ptr(),
                    d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_oob_h.ptr(),
                    1u, 8u, inter_stride, hidden, lut_alu, e.stream.handle(), num_experts), ORBIQ_OK);
                REQUIRE_EQ(backend.rht_moe_down_prep_dev(
                    OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_oob_ids.ptr(),
                    d_oob_h.ptr(), d_hi8.ptr(), d_hsc.ptr(), d_hsum.ptr(),
                    1u, 8u, inter_stride, seed_dn, mode_dn, e.stream.handle(), num_experts), ORBIQ_OK);
                REQUIRE_EQ(backend.moe_down_reduce_dev(
                    OMOE_CODEC_Q2_IHT_F12, d_tbl.ptr(), d_oob_ids.ptr(), d_oob_w.ptr(),
                    d_hi8.ptr(), d_hsc.ptr(), d_hsum.ptr(), d_oob_y.ptr(),
                    1u, 8u, hidden, inter_stride, lut_alu, e.stream.handle(), num_experts), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

                std::vector<float> oob_y(hidden, 1.0f);
                REQUIRE_EQ(d_oob_y.copy_to_host(oob_y.data(), oob_y.size() * sizeof(float)), ORBIQ_OK);
                for (float v : oob_y) EXPECT_EQ(v, 0.0f);

                // Also test Q4_KWT_L16 MoE OOB guard
                const auto* lut_q4_tbl = e.reader.codec_table(OMOE_CODEC_Q4_KWT_L16);
                REQUIRE_TRUE(lut_q4_tbl != nullptr);
                DeviceBuffer d_lut_q4, d_hrot_q4;
                REQUIRE_EQ(d_lut_q4.allocate(e.drv, 4096u), ORBIQ_OK);
                REQUIRE_EQ(d_lut_q4.copy_from_host(lut_q4_tbl->data.data, 4096u), ORBIQ_OK);
                REQUIRE_EQ(d_hrot_q4.allocate(e.drv, 8u * inter_stride * sizeof(float)), ORBIQ_OK);
                const CodecLutDevice lut_q4 = CodecLutDevice::for_q4_l16(d_lut_q4.ptr(), 4096u, 1.0f);

                REQUIRE_EQ(backend.moe_gate_up_swiglu_dev(
                    OMOE_CODEC_Q4_KWT_L16, d_tbl.ptr(), d_oob_ids.ptr(),
                    d_x.ptr(), 0ULL, 0ULL, d_oob_h.ptr(),
                    1u, 8u, inter_stride, hidden, lut_q4, e.stream.handle(), num_experts), ORBIQ_OK);
                REQUIRE_EQ(backend.rht_moe_down_prep_dev(
                    OMOE_CODEC_Q4_KWT_L16, d_tbl.ptr(), d_oob_ids.ptr(),
                    d_oob_h.ptr(), d_hrot_q4.ptr(), 0ULL, 0ULL,
                    1u, 8u, inter_stride, seed_dn, mode_dn, e.stream.handle(), num_experts), ORBIQ_OK);
                REQUIRE_EQ(backend.moe_down_reduce_dev(
                    OMOE_CODEC_Q4_KWT_L16, d_tbl.ptr(), d_oob_ids.ptr(), d_oob_w.ptr(),
                    d_hrot_q4.ptr(), 0ULL, 0ULL, d_oob_y.ptr(),
                    1u, 8u, hidden, inter_stride, lut_q4, e.stream.handle(), num_experts), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(d_oob_y.copy_to_host(oob_y.data(), oob_y.size() * sizeof(float)), ORBIQ_OK);
                for (float v : oob_y) EXPECT_EQ(v, 0.0f);
            }
        }

        // 4. Scratch reallocation callback fires when growing scratch and not when already large enough.
        {
            int realloc_hits = 0;
            backend.set_scratch_realloc_callback([&]() { ++realloc_hits; });
            REQUIRE_EQ(backend.reserve_scratch(32u, 2048u), ORBIQ_OK);
            EXPECT_EQ(realloc_hits, 0);
            REQUIRE_EQ(backend.reserve_scratch(128u, 2048u), ORBIQ_OK);
            EXPECT_GT(realloc_hits, 0);
        }
    }

    EXPECT_EQ(e.drv.live_alloc_bytes(), base_live);
}

ORBIQ_TEST(CudaCodecs, PrefillEdgeSizesAndGroupedMoeParity) {
    auto& e = env();
    const uint64_t base_live = e.drv.live_alloc_bytes();

    {
        CudaCodecBackend backend(e.drv, e.reg);
        REQUIRE_EQ(backend.reserve_scratch(64u, 2048u), ORBIQ_OK);

        const auto* lut_q4_tbl = e.reader.codec_table(OMOE_CODEC_Q4_KWT_L16);
        REQUIRE_TRUE(lut_q4_tbl != nullptr && lut_q4_tbl->data.size == 4096u);
        DeviceBuffer d_lut_q4;
        REQUIRE_EQ(d_lut_q4.allocate(e.drv, 4096u), ORBIQ_OK);
        REQUIRE_EQ(d_lut_q4.copy_from_host(lut_q4_tbl->data.data, 4096u), ORBIQ_OK);
        const CodecLutDevice lut_q4 = CodecLutDevice::for_q4_l16(d_lut_q4.ptr(), 4096u, 1.0f);

        const uint32_t edge_ns[] = {1u, 3u, 7u, 15u, 16u, 17u, 31u, 32u, 48u, 64u};
        const uint32_t M_odd = 259u;
        const uint32_t K     = 512u;
        const uint32_t mt_odd = (M_odd + 31u) >> 5u;
        const uint32_t n_b256 = K >> 8u;
        const uint64_t seed   = 0xCAFEBABE12345678ULL;
        const omoe_rht_mode_t rmode = OMOE_RHT_256;

        std::vector<float> h_X(64u * K);
        fill_det_f32(h_X, 0x5150ULL, 0.5f);
        DeviceBuffer d_X, d_Y, d_Y1;
        REQUIRE_EQ(d_X.allocate(e.drv, h_X.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_Y.allocate(e.drv, 64u * M_odd * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_Y1.allocate(e.drv, M_odd * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_X.copy_from_host(h_X.data(), d_X.size()), ORBIQ_OK);

        std::vector<float> h_Xrot(64u * K);
        apply_rht_cpu(h_X.data(), h_Xrot.data(), 64u, K, seed, rmode, false);

        // 1. Q4_KWT_L16, I8_b256, U6_b256, U4_b64 on odd M=259 across ALL N edge sizes (non-TC + TC bm16 + TC bm32)
        {
            const uint32_t ng64 = K >> 6u;
            std::vector<uint32_t> raw_q4(static_cast<size_t>(M_odd) * (K / 8u));
            std::vector<uint16_t> sc_q4(static_cast<size_t>(M_odd) * n_b256);
            for (size_t i = 0; i < raw_q4.size(); ++i) raw_q4[i] = static_cast<uint32_t>(i * 0x9E3779B1u + 0x13579BDFu);
            for (size_t i = 0; i < sc_q4.size(); ++i) sc_q4[i] = (i & 1u) ? 0x3800u : 0x3400u; // 0.5, 0.25

            auto W_q4 = dequant_rot_q4_l16_cpu(
                raw_q4.data(), sc_q4.data(),
                reinterpret_cast<const uint16_t*>(lut_q4_tbl->data.data), M_odd, K);

            DeviceBuffer d_rw, d_rs, d_wt, d_ws, d_wi8, d_wsc, d_wu6, d_wu6sc, d_wu4, d_wu4sc;
            REQUIRE_EQ(d_rw.allocate(e.drv, raw_q4.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_rs.allocate(e.drv, sc_q4.size() * 2u), ORBIQ_OK);
            REQUIRE_EQ(d_wt.allocate(e.drv, static_cast<size_t>(mt_odd) * n_b256 * 256u * 16u), ORBIQ_OK);
            REQUIRE_EQ(d_ws.allocate(e.drv, static_cast<size_t>(mt_odd) * n_b256 * 32u * 2u), ORBIQ_OK);
            REQUIRE_EQ(d_wi8.allocate(e.drv, static_cast<size_t>(M_odd) * K), ORBIQ_OK);
            REQUIRE_EQ(d_wsc.allocate(e.drv, static_cast<size_t>(M_odd) * n_b256 * 2u), ORBIQ_OK);
            REQUIRE_EQ(d_wu6.allocate(e.drv, static_cast<size_t>(M_odd) * n_b256 * 192u), ORBIQ_OK);
            REQUIRE_EQ(d_wu6sc.allocate(e.drv, static_cast<size_t>(M_odd) * n_b256 * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_wu4.allocate(e.drv, static_cast<size_t>(mt_odd) * ng64 * 64u * 16u), ORBIQ_OK);
            REQUIRE_EQ(d_wu4sc.allocate(e.drv, static_cast<size_t>(mt_odd) * ng64 * 32u * 4u), ORBIQ_OK);

            REQUIRE_EQ(d_rw.copy_from_host(raw_q4.data(), d_rw.size()), ORBIQ_OK);
            REQUIRE_EQ(d_rs.copy_from_host(sc_q4.data(), d_rs.size()), ORBIQ_OK);
            REQUIRE_EQ(backend.repack_tiles(OMOE_CODEC_Q4_KWT_L16, d_rw.ptr(), d_wt.ptr(), M_odd, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.repack_q4_scales(d_rs.ptr(), d_ws.ptr(), M_odd, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_i8_b256(d_rw.ptr(), d_rs.ptr(), lut_q4, d_wi8.ptr(), d_wsc.ptr(), M_odd, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_u6_b256(d_rw.ptr(), d_rs.ptr(), lut_q4, d_wu6.ptr(), d_wu6sc.ptr(), M_odd, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_u4_b64(d_rw.ptr(), d_rs.ptr(), lut_q4, d_wu4.ptr(), d_wu4sc.ptr(), M_odd, K, e.stream.handle()), ORBIQ_OK);

            auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
                double dot = 0.0, n1 = 0.0, n2 = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += static_cast<double>(a[i]) * b[i];
                    n1  += static_cast<double>(a[i]) * a[i];
                    n2  += static_cast<double>(b[i]) * b[i];
                }
                return dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
            };

            for (uint32_t N : edge_ns) {
                auto Y_ref = matmul_nt_cpu(h_Xrot, W_q4, N, M_odd, K);
                std::vector<float> y_q4(static_cast<size_t>(N) * M_odd);
                std::vector<float> y_i8(static_cast<size_t>(N) * M_odd);
                std::vector<float> y_u6(static_cast<size_t>(N) * M_odd);
                std::vector<float> y_u4(static_cast<size_t>(N) * M_odd);

                REQUIRE_EQ(backend.dense_gemm(OMOE_CODEC_Q4_KWT_L16, d_wt.ptr(), d_ws.ptr(), lut_q4,
                                              d_X.ptr(), d_Y.ptr(), N, M_odd, K, seed, rmode, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(d_Y.copy_to_host(y_q4.data(), y_q4.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(y_q4, Y_ref), 1e-4f);

                REQUIRE_EQ(backend.dense_gemm_i8_b256(d_wi8.ptr(), d_wsc.ptr(), d_X.ptr(), d_Y.ptr(),
                                                      N, M_odd, K, seed, rmode, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(d_Y.copy_to_host(y_i8.data(), y_i8.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_GE(cos_sim(Y_ref, y_i8), 0.9998);

                REQUIRE_EQ(backend.dense_gemv_i8_b256(d_wi8.ptr(), d_wsc.ptr(), d_X.ptr(), d_Y1.ptr(),
                                                      M_odd, K, seed, rmode, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> r0(M_odd);
                REQUIRE_EQ(d_Y1.copy_to_host(r0.data(), M_odd * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(r0, std::vector<float>(y_i8.begin(), y_i8.begin() + M_odd)), 1e-5f);

                REQUIRE_EQ(backend.dense_gemm_u6_b256(d_wu6.ptr(), d_wu6sc.ptr(), d_X.ptr(), d_Y.ptr(),
                                                      N, M_odd, K, seed, rmode, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(d_Y.copy_to_host(y_u6.data(), y_u6.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_GE(cos_sim(Y_ref, y_u6), 0.9990);

                REQUIRE_EQ(backend.dense_gemv_u6_b256(d_wu6.ptr(), d_wu6sc.ptr(), d_X.ptr(), d_Y1.ptr(),
                                                      M_odd, K, seed, rmode, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(d_Y1.copy_to_host(r0.data(), M_odd * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(r0, std::vector<float>(y_u6.begin(), y_u6.begin() + M_odd)), 1e-5f);

                REQUIRE_EQ(backend.dense_gemm_u4_b64(d_wu4.ptr(), d_wu4sc.ptr(), d_X.ptr(), d_Y.ptr(),
                                                     N, M_odd, K, seed, rmode, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(d_Y.copy_to_host(y_u4.data(), y_u4.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_GE(cos_sim(Y_ref, y_u4), 0.9940);

                REQUIRE_EQ(backend.dense_gemv_u4_b64(d_wu4.ptr(), d_wu4sc.ptr(), d_X.ptr(), d_Y1.ptr(),
                                                     M_odd, K, seed, rmode, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(d_Y1.copy_to_host(r0.data(), M_odd * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(r0, std::vector<float>(y_u4.begin(), y_u4.begin() + M_odd)), 1e-4f);
            }
        }

        // 2. Q2_IHT_F12 (fast + generic LUT) on odd M=259 across ALL N edge sizes
        {
            std::vector<uint32_t> raw_q2(static_cast<size_t>(M_odd) * (K / 16u));
            std::vector<uint16_t> sc_q2(M_odd);
            for (size_t i = 0; i < raw_q2.size(); ++i) raw_q2[i] = static_cast<uint32_t>(i * 0x85EBCA6Bu + 0x2468ACE1u);
            for (size_t i = 0; i < sc_q2.size(); ++i) sc_q2[i] = (i & 1u) ? 0x3800u : 0x3400u;

            DeviceBuffer d_rw, d_wt, d_ws;
            REQUIRE_EQ(d_rw.allocate(e.drv, raw_q2.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_wt.allocate(e.drv, static_cast<size_t>(mt_odd) * n_b256 * 128u * 16u), ORBIQ_OK);
            REQUIRE_EQ(d_ws.allocate(e.drv, sc_q2.size() * 2u), ORBIQ_OK);
            REQUIRE_EQ(d_rw.copy_from_host(raw_q2.data(), d_rw.size()), ORBIQ_OK);
            REQUIRE_EQ(d_ws.copy_from_host(sc_q2.data(), d_ws.size()), ORBIQ_OK);
            REQUIRE_EQ(backend.repack_tiles(OMOE_CODEC_Q2_IHT_F12, d_rw.ptr(), d_wt.ptr(), M_odd, K, e.stream.handle()), ORBIQ_OK);

            std::vector<float> X_dq;
            rht_quant_dequant_cpu(h_X.data(), 64u, K, seed, rmode, X_dq);

            CodecLutDevice luts[2] = {
                CodecLutDevice::for_alu_f12(0.5f, 16u, 5u),
                CodecLutDevice::for_alu_f12(0.5f, 15u, 5u)
            };
            for (const CodecLutDevice& lut : luts) {
                auto W_alu = dequant_rot_alu_f12_cpu(
                    raw_q2.data(), sc_q2.data(), lut.gamma, M_odd, K, lut.tr_mask, lut.fold_sh);
                for (uint32_t N : edge_ns) {
                    auto Y_ref = matmul_nt_cpu(X_dq, W_alu, N, M_odd, K);
                    REQUIRE_EQ(backend.dense_gemm(OMOE_CODEC_Q2_IHT_F12, d_wt.ptr(), d_ws.ptr(), lut,
                                                  d_X.ptr(), d_Y.ptr(), N, M_odd, K, seed, rmode, e.stream.handle()), ORBIQ_OK);
                    REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                    std::vector<float> y_gpu(static_cast<size_t>(N) * M_odd);
                    REQUIRE_EQ(d_Y.copy_to_host(y_gpu.data(), y_gpu.size() * sizeof(float)), ORBIQ_OK);
                    EXPECT_LE(max_abs_diff(y_gpu, Y_ref), 1e-5f);
                }
            }
        }

        // 3. RAW FP16 (gemm_dense_fp16 + gemv_dense_fp16) on odd M=259 across ALL N edge sizes
        {
            std::vector<uint16_t> raw_w16(static_cast<size_t>(M_odd) * K);
            std::vector<float>    W_fp16(static_cast<size_t>(M_odd) * K);
            for (size_t i = 0; i < raw_w16.size(); ++i) {
                const uint32_t m = static_cast<uint32_t>(i % 7u);
                const uint16_t h16 = static_cast<uint16_t>(0x3400u + m * 0x0111u);
                raw_w16[i] = (i & 1u) ? static_cast<uint16_t>(h16 | 0x8000u) : h16;
                // Decode exact FP16 via existing helper logic: IEEE 754 normal sub-table
                const int sgn = (raw_w16[i] & 0x8000u) ? -1 : 1;
                const int exp = static_cast<int>((raw_w16[i] >> 10u) & 0x1Fu) - 15;
                const int man = static_cast<int>(raw_w16[i] & 0x3FFu);
                W_fp16[i] = static_cast<float>(sgn * std::ldexp(1.0 + man / 1024.0, exp));
            }
            DeviceBuffer d_w16;
            REQUIRE_EQ(d_w16.allocate(e.drv, raw_w16.size() * sizeof(uint16_t)), ORBIQ_OK);
            REQUIRE_EQ(d_w16.copy_from_host(raw_w16.data(), d_w16.size()), ORBIQ_OK);
            for (uint32_t N : edge_ns) {
                auto Y_ref = matmul_nt_cpu(h_X, W_fp16, N, M_odd, K);
                REQUIRE_EQ(backend.dense_gemm(OMOE_CODEC_RAW, d_w16.ptr(), 0ULL, CodecLutDevice{},
                                              d_X.ptr(), d_Y.ptr(), N, M_odd, K, 0ULL, OMOE_RHT_NONE, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> y_gpu(static_cast<size_t>(N) * M_odd);
                REQUIRE_EQ(d_Y.copy_to_host(y_gpu.data(), y_gpu.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(y_gpu, Y_ref), 1e-5f);
            }
        }

        // 4. Grouped MoE Prefill Parity (B = 4, 8, 16, 32) vs per-token B=1 MoE on Q2_IHT_F12 (fast+generic) AND Q4_KWT_L16
        {
            const uint32_t hidden = 2048u, inter_stride = 512u, top_k = 8u;
            const uint32_t num_experts = 8u;
            const uint32_t max_B = 32u;

            std::vector<GpuPackedTensor> g_q2(7), u_q2(7), d_q2(7);
            std::vector<GpuPackedTensor> g_q4(7), u_q4(7), d_q4(7);
            std::vector<DeviceExpertSlot> tbl_q2(num_experts), tbl_q4(num_experts);
            uint64_t s_gu2 = 0ULL, s_dn2 = 0ULL, s_gu4 = 0ULL, s_dn4 = 0ULL;
            omoe_rht_mode_t m_gu2 = OMOE_RHT_FULL, m_dn2 = OMOE_RHT_FULL;
            omoe_rht_mode_t m_gu4 = OMOE_RHT_FULL, m_dn4 = OMOE_RHT_FULL;
            float gamma_q2 = 1.0f;

            for (uint32_t ex = 0; ex < 7u; ++ex) {
                const std::string pfx = "layers.0.mlp.experts." + std::to_string(ex) + ".";
                const auto* tg = e.reader.find_tensor(pfx + "gate_proj");
                const auto* tu = e.reader.find_tensor(pfx + "up_proj");
                const auto* td = e.reader.find_tensor(pfx + "down_proj");
                REQUIRE_TRUE(tg && tu && td);
                s_gu2 = tg->rht_seed; m_gu2 = tg->rht_mode;
                s_dn2 = td->rht_seed; m_dn2 = td->rht_mode;
                gamma_q2 = static_cast<float>(tg->gamma);
                g_q2[ex] = upload_and_repack(e.drv, backend, *tg, e.stream.handle());
                u_q2[ex] = upload_and_repack(e.drv, backend, *tu, e.stream.handle());
                d_q2[ex] = upload_and_repack(e.drv, backend, *td, e.stream.handle());
                tbl_q2[ex] = {
                    g_q2[ex].w_tiles.ptr(), g_q2[ex].scales.ptr(),
                    u_q2[ex].w_tiles.ptr(), u_q2[ex].scales.ptr(),
                    d_q2[ex].w_tiles.ptr(), d_q2[ex].scales.ptr(),
                    tg->metadata.n_active, td->metadata.down_padded_k
                };
            }
            tbl_q2[7] = DeviceExpertSlot{};

            const auto* sg = e.reader.find_tensor("layers.0.mlp.shared_expert.gate_proj");
            const auto* su = e.reader.find_tensor("layers.0.mlp.shared_expert.up_proj");
            const auto* sd = e.reader.find_tensor("layers.0.mlp.shared_expert.down_proj");
            REQUIRE_TRUE(sg && su && sd);
            s_gu4 = sg->rht_seed; m_gu4 = sg->rht_mode;
            s_dn4 = sd->rht_seed; m_dn4 = sd->rht_mode;
            for (uint32_t ex = 0; ex < 7u; ++ex) {
                g_q4[ex] = upload_and_repack(e.drv, backend, *sg, e.stream.handle());
                u_q4[ex] = upload_and_repack(e.drv, backend, *su, e.stream.handle());
                d_q4[ex] = upload_and_repack(e.drv, backend, *sd, e.stream.handle());
                tbl_q4[ex] = {
                    g_q4[ex].w_tiles.ptr(), g_q4[ex].scales.ptr(),
                    u_q4[ex].w_tiles.ptr(), u_q4[ex].scales.ptr(),
                    d_q4[ex].w_tiles.ptr(), d_q4[ex].scales.ptr(),
                    512u, 512u
                };
            }
            tbl_q4[7] = DeviceExpertSlot{};

            std::vector<int32_t> ids(max_B * top_k);
            std::vector<float>   tws(max_B * top_k);
            for (uint32_t b = 0; b < max_B; ++b) {
                for (uint32_t k = 0; k < top_k; ++k) {
                    if (k == 0u) ids[b * top_k + k] = 0;
                    else if (k == 7u && (b & 3u) == 3u) ids[b * top_k + k] = -1; // negative OOB test
                    else if (k == 6u && (b & 3u) == 2u) ids[b * top_k + k] = 7;  // compacted empty test
                    else ids[b * top_k + k] = static_cast<int32_t>((b * 3u + k) % 7u);
                    tws[b * top_k + k] = 0.08f + 0.01f * static_cast<float>((b + k) % 5u);
                }
            }
            std::vector<float> hx(max_B * hidden);
            fill_det_f32(hx, 0x99887766ULL, 0.4f);

            DeviceBuffer d_tbl2, d_tbl4, d_ids, d_w, d_x, d_xi8, d_xsc, d_xsum, d_h, d_hi8, d_hsc, d_hsum;
            DeviceBuffer d_xrot, d_hrot, d_hrot_seq, d_h_seq, d_hi8_seq, d_hsc_seq, d_hsum_seq, d_y_grp, d_y_seq;
            REQUIRE_EQ(d_tbl2.allocate(e.drv, tbl_q2.size() * sizeof(DeviceExpertSlot)), ORBIQ_OK);
            REQUIRE_EQ(d_tbl4.allocate(e.drv, tbl_q4.size() * sizeof(DeviceExpertSlot)), ORBIQ_OK);
            REQUIRE_EQ(d_ids.allocate(e.drv, ids.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_w.allocate(e.drv, tws.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_x.allocate(e.drv, hx.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_xi8.allocate(e.drv, max_B * hidden), ORBIQ_OK);
            REQUIRE_EQ(d_xsc.allocate(e.drv, max_B * (hidden / 256u) * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_xsum.allocate(e.drv, max_B * (hidden / 256u) * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_h.allocate(e.drv, max_B * top_k * inter_stride * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_h_seq.allocate(e.drv, max_B * top_k * inter_stride * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_hi8.allocate(e.drv, max_B * top_k * inter_stride), ORBIQ_OK);
            REQUIRE_EQ(d_hsc.allocate(e.drv, max_B * top_k * (inter_stride / 256u) * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_hsum.allocate(e.drv, max_B * top_k * (inter_stride / 256u) * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_hi8_seq.allocate(e.drv, max_B * top_k * inter_stride), ORBIQ_OK);
            REQUIRE_EQ(d_hsc_seq.allocate(e.drv, max_B * top_k * (inter_stride / 256u) * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_hsum_seq.allocate(e.drv, max_B * top_k * (inter_stride / 256u) * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_xrot.allocate(e.drv, max_B * hidden * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_hrot.allocate(e.drv, max_B * top_k * inter_stride * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_hrot_seq.allocate(e.drv, max_B * top_k * inter_stride * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_y_grp.allocate(e.drv, max_B * hidden * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_y_seq.allocate(e.drv, max_B * hidden * 4u), ORBIQ_OK);

            REQUIRE_EQ(d_tbl2.copy_from_host(tbl_q2.data(), d_tbl2.size()), ORBIQ_OK);
            REQUIRE_EQ(d_tbl4.copy_from_host(tbl_q4.data(), d_tbl4.size()), ORBIQ_OK);
            REQUIRE_EQ(d_ids.copy_from_host(ids.data(), d_ids.size()), ORBIQ_OK);
            REQUIRE_EQ(d_w.copy_from_host(tws.data(), d_w.size()), ORBIQ_OK);
            REQUIRE_EQ(d_x.copy_from_host(hx.data(), d_x.size()), ORBIQ_OK);

            const CodecLutDevice lut_alu_fast = CodecLutDevice::for_alu_f12(gamma_q2, 16u, 5u);
            const CodecLutDevice lut_alu_gen  = CodecLutDevice::for_alu_f12(gamma_q2, 15u, 5u);
            const uint32_t batch_cases[] = {4u, 8u, 13u, 16u, 32u};

            for (uint32_t B : batch_cases) {
                for (const CodecLutDevice& lut2 : {lut_alu_fast, lut_alu_gen}) {
                    for (bool use_xsum : {true, false}) {
                        const DevicePtr p_xs_grp = use_xsum ? d_xsum.ptr() : 0ULL;
                        const DevicePtr p_hs_grp = use_xsum ? d_hsum.ptr() : 0ULL;
                        d_h.zero();
                        d_h_seq.zero();
                        REQUIRE_EQ(backend.rht256_quant_i8(d_x.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(),
                                                           B, hidden, s_gu2, m_gu2, e.stream.handle()), ORBIQ_OK);
                        REQUIRE_EQ(backend.moe_gate_up_swiglu_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl2.ptr(), d_ids.ptr(),
                                                                  d_xi8.ptr(), d_xsc.ptr(), p_xs_grp, d_h.ptr(),
                                                                  B, top_k, inter_stride, hidden, lut2, e.stream.handle(), num_experts), ORBIQ_OK);
                        REQUIRE_EQ(backend.rht_moe_down_prep_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl2.ptr(), d_ids.ptr(),
                                                                 d_h.ptr(), d_hi8.ptr(), d_hsc.ptr(), d_hsum.ptr(),
                                                                 B, top_k, inter_stride, s_dn2, m_dn2, e.stream.handle(), num_experts), ORBIQ_OK);
                        REQUIRE_EQ(backend.moe_down_reduce_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl2.ptr(), d_ids.ptr(), d_w.ptr(),
                                                               d_hi8.ptr(), d_hsc.ptr(), p_hs_grp, d_y_grp.ptr(),
                                                               B, top_k, hidden, inter_stride, lut2, e.stream.handle(), num_experts), ORBIQ_OK);

                        for (uint32_t t = 0; t < B; ++t) {
                            const DevicePtr p_ids = d_ids.ptr()     + static_cast<size_t>(t) * top_k * 4u;
                            const DevicePtr p_w   = d_w.ptr()       + static_cast<size_t>(t) * top_k * 4u;
                            const DevicePtr p_xi  = d_xi8.ptr()     + static_cast<size_t>(t) * hidden;
                            const DevicePtr p_xs  = d_xsc.ptr()     + static_cast<size_t>(t) * (hidden / 256u) * 4u;
                            const DevicePtr p_xm  = d_xsum.ptr()    + static_cast<size_t>(t) * (hidden / 256u) * 4u;
                            const DevicePtr p_h   = d_h_seq.ptr()   + static_cast<size_t>(t) * top_k * inter_stride * 4u;
                            const DevicePtr p_hi  = d_hi8_seq.ptr() + static_cast<size_t>(t) * top_k * inter_stride;
                            const DevicePtr p_hs  = d_hsc_seq.ptr() + static_cast<size_t>(t) * top_k * (inter_stride / 256u) * 4u;
                            const DevicePtr p_hm  = d_hsum_seq.ptr() + static_cast<size_t>(t) * top_k * (inter_stride / 256u) * 4u;
                            const DevicePtr p_y   = d_y_seq.ptr()   + static_cast<size_t>(t) * hidden * 4u;
                            REQUIRE_EQ(backend.moe_gate_up_swiglu_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl2.ptr(), p_ids,
                                                                      p_xi, p_xs, p_xm, p_h,
                                                                      1u, top_k, inter_stride, hidden, lut2, e.stream.handle(), num_experts), ORBIQ_OK);
                            REQUIRE_EQ(backend.rht_moe_down_prep_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl2.ptr(), p_ids,
                                                                     p_h, p_hi, p_hs, p_hm,
                                                                     1u, top_k, inter_stride, s_dn2, m_dn2, e.stream.handle(), num_experts), ORBIQ_OK);
                            REQUIRE_EQ(backend.moe_down_reduce_dev(OMOE_CODEC_Q2_IHT_F12, d_tbl2.ptr(), p_ids, p_w,
                                                                   p_hi, p_hs, p_hm, p_y,
                                                                   1u, top_k, hidden, inter_stride, lut2, e.stream.handle(), num_experts), ORBIQ_OK);
                        }
                        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                        std::vector<float> hg(B * top_k * inter_stride), hs(B * top_k * inter_stride);
                        std::vector<float> yg(B * hidden), ys(B * hidden);
                        REQUIRE_EQ(d_h.copy_to_host(hg.data(), hg.size() * 4u), ORBIQ_OK);
                        REQUIRE_EQ(d_h_seq.copy_to_host(hs.data(), hs.size() * 4u), ORBIQ_OK);
                        REQUIRE_EQ(d_y_grp.copy_to_host(yg.data(), yg.size() * 4u), ORBIQ_OK);
                        REQUIRE_EQ(d_y_seq.copy_to_host(ys.data(), ys.size() * 4u), ORBIQ_OK);
                        EXPECT_LE(max_abs_diff(hg, hs), 1e-5f);
                        EXPECT_LE(max_abs_diff(yg, ys), 1e-5f);
                    }
                }

                // Q4_KWT_L16 Grouped vs B=1 per-token MoE
                d_h.zero();
                d_h_seq.zero();
                REQUIRE_EQ(backend.rht_forward(d_x.ptr(), d_xrot.ptr(), B, hidden, s_gu4, m_gu4, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.moe_gate_up_swiglu_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl4.ptr(), d_ids.ptr(),
                                                          d_xrot.ptr(), 0ULL, 0ULL, d_h.ptr(),
                                                          B, top_k, inter_stride, hidden, lut_q4, e.stream.handle(), num_experts), ORBIQ_OK);
                REQUIRE_EQ(backend.rht_moe_down_prep_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl4.ptr(), d_ids.ptr(),
                                                         d_h.ptr(), d_hrot.ptr(), 0ULL, 0ULL,
                                                         B, top_k, inter_stride, s_dn4, m_dn4, e.stream.handle(), num_experts), ORBIQ_OK);
                REQUIRE_EQ(backend.moe_down_reduce_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl4.ptr(), d_ids.ptr(), d_w.ptr(),
                                                       d_hrot.ptr(), 0ULL, 0ULL, d_y_grp.ptr(),
                                                       B, top_k, hidden, inter_stride, lut_q4, e.stream.handle(), num_experts), ORBIQ_OK);

                for (uint32_t t = 0; t < B; ++t) {
                    const DevicePtr p_ids = d_ids.ptr()     + static_cast<size_t>(t) * top_k * 4u;
                    const DevicePtr p_w   = d_w.ptr()       + static_cast<size_t>(t) * top_k * 4u;
                    const DevicePtr p_xr  = d_xrot.ptr()    + static_cast<size_t>(t) * hidden * 4u;
                    const DevicePtr p_h   = d_h_seq.ptr()   + static_cast<size_t>(t) * top_k * inter_stride * 4u;
                    const DevicePtr p_hr  = d_hrot_seq.ptr() + static_cast<size_t>(t) * top_k * inter_stride * 4u;
                    const DevicePtr p_y   = d_y_seq.ptr()   + static_cast<size_t>(t) * hidden * 4u;
                    REQUIRE_EQ(backend.moe_gate_up_swiglu_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl4.ptr(), p_ids,
                                                              p_xr, 0ULL, 0ULL, p_h,
                                                              1u, top_k, inter_stride, hidden, lut_q4, e.stream.handle(), num_experts), ORBIQ_OK);
                    REQUIRE_EQ(backend.rht_moe_down_prep_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl4.ptr(), p_ids,
                                                             p_h, p_hr, 0ULL, 0ULL,
                                                             1u, top_k, inter_stride, s_dn4, m_dn4, e.stream.handle(), num_experts), ORBIQ_OK);
                    REQUIRE_EQ(backend.moe_down_reduce_dev(OMOE_CODEC_Q4_KWT_L16, d_tbl4.ptr(), p_ids, p_w,
                                                           p_hr, 0ULL, 0ULL, p_y,
                                                           1u, top_k, hidden, inter_stride, lut_q4, e.stream.handle(), num_experts), ORBIQ_OK);
                }
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> hg(B * top_k * inter_stride), hs(B * top_k * inter_stride);
                std::vector<float> yg(B * hidden), ys(B * hidden);
                REQUIRE_EQ(d_h.copy_to_host(hg.data(), hg.size() * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_h_seq.copy_to_host(hs.data(), hs.size() * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_y_grp.copy_to_host(yg.data(), yg.size() * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_y_seq.copy_to_host(ys.data(), ys.size() * 4u), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(hg, hs), 1e-5f);
                EXPECT_LE(max_abs_diff(yg, ys), 1e-5f);
            }
        }
    }

    EXPECT_EQ(e.drv.live_alloc_bytes(), base_live);
}

ORBIQ_TEST(CudaCodecs, MultiBlockBm32TcDeterminismAndParity) {
    auto& e = env();
    const uint64_t base_live = e.drv.live_alloc_bytes();

    {
        CudaCodecBackend backend(e.drv, e.reg);
        constexpr uint32_t N = 46u;
        constexpr uint32_t M = 1057u; // > 1024 to select tc_bm32 kernels
        constexpr uint32_t K = 2048u; // 8 x b256 blocks to stress cross-iteration sync
        constexpr uint32_t mt = (M + 31u) >> 5u;
        constexpr uint32_t n_b256 = K >> 8u;
        constexpr uint64_t seed = 0xCAFEBABE12345678ULL;
        constexpr omoe_rht_mode_t rmode = OMOE_RHT_256;
        REQUIRE_EQ(backend.reserve_scratch(N, K), ORBIQ_OK);

        const auto* lut_q4_tbl = e.reader.codec_table(OMOE_CODEC_Q4_KWT_L16);
        REQUIRE_TRUE(lut_q4_tbl != nullptr && lut_q4_tbl->data.size == 4096u);
        DeviceBuffer d_lut_q4;
        REQUIRE_EQ(d_lut_q4.allocate(e.drv, 4096u), ORBIQ_OK);
        REQUIRE_EQ(d_lut_q4.copy_from_host(lut_q4_tbl->data.data, 4096u), ORBIQ_OK);
        const CodecLutDevice lut_q4 = CodecLutDevice::for_q4_l16(d_lut_q4.ptr(), 4096u, 1.0f);

        std::vector<float> h_X(static_cast<size_t>(N) * K);
        fill_det_f32(h_X, 0xA11CE46ULL, 0.35f);
        DeviceBuffer d_X, d_Y, d_Y1;
        REQUIRE_EQ(d_X.allocate(e.drv, h_X.size() * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_Y.allocate(e.drv, static_cast<size_t>(N) * M * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_Y1.allocate(e.drv, M * sizeof(float)), ORBIQ_OK);
        REQUIRE_EQ(d_X.copy_from_host(h_X.data(), d_X.size()), ORBIQ_OK);

        const uint32_t probe_rows[] = {0u, 15u, 16u, 31u, 32u, 45u};
        auto check_tc_codec = [&](auto&& run_gemm, auto&& run_gemv, float tol) {
            std::vector<float> y_a(static_cast<size_t>(N) * M), y_b(static_cast<size_t>(N) * M), y_row(M);
            REQUIRE_EQ(run_gemm(), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(d_Y.copy_to_host(y_a.data(), y_a.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(run_gemm(), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(d_Y.copy_to_host(y_b.data(), y_b.size() * 4u), ORBIQ_OK);
            EXPECT_TRUE(y_a == y_b);
            for (uint32_t t : probe_rows) {
                const DevicePtr xt = d_X.ptr() + static_cast<size_t>(t) * K * 4u;
                REQUIRE_EQ(run_gemv(xt), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(d_Y1.copy_to_host(y_row.data(), M * 4u), ORBIQ_OK);
                std::vector<float> slice(y_a.begin() + static_cast<size_t>(t) * M, y_a.begin() + static_cast<size_t>(t + 1u) * M);
                EXPECT_LE(max_abs_diff(slice, y_row), tol);
            }
        };

        // 1. Q4_KWT_L16 / I8_b256 / U6_b256 tc_bm32
        {
            std::vector<uint32_t> raw_q4(static_cast<size_t>(M) * (K / 8u));
            std::vector<uint16_t> sc_q4(static_cast<size_t>(M) * n_b256);
            for (size_t i = 0; i < raw_q4.size(); ++i) raw_q4[i] = static_cast<uint32_t>(i * 0x9E3779B1u + 0x13579BDFu);
            for (size_t i = 0; i < sc_q4.size(); ++i) sc_q4[i] = (i & 1u) ? 0x3800u : 0x3400u;

            const uint32_t ng64 = K >> 6u;
            DeviceBuffer d_rw, d_rs, d_wt, d_ws, d_wi8, d_wsc, d_wu6, d_wu6sc, d_wu4, d_wu4sc;
            REQUIRE_EQ(d_rw.allocate(e.drv, raw_q4.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_rs.allocate(e.drv, sc_q4.size() * 2u), ORBIQ_OK);
            REQUIRE_EQ(d_wt.allocate(e.drv, static_cast<size_t>(mt) * n_b256 * 256u * 16u), ORBIQ_OK);
            REQUIRE_EQ(d_ws.allocate(e.drv, static_cast<size_t>(mt) * n_b256 * 32u * 2u), ORBIQ_OK);
            REQUIRE_EQ(d_wi8.allocate(e.drv, static_cast<size_t>(M) * K), ORBIQ_OK);
            REQUIRE_EQ(d_wsc.allocate(e.drv, static_cast<size_t>(M) * n_b256 * 2u), ORBIQ_OK);
            REQUIRE_EQ(d_wu6.allocate(e.drv, static_cast<size_t>(M) * n_b256 * 192u), ORBIQ_OK);
            REQUIRE_EQ(d_wu6sc.allocate(e.drv, static_cast<size_t>(M) * n_b256 * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_wu4.allocate(e.drv, static_cast<size_t>(mt) * ng64 * 64u * 16u), ORBIQ_OK);
            REQUIRE_EQ(d_wu4sc.allocate(e.drv, static_cast<size_t>(mt) * ng64 * 32u * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_rw.copy_from_host(raw_q4.data(), d_rw.size()), ORBIQ_OK);
            REQUIRE_EQ(d_rs.copy_from_host(sc_q4.data(), d_rs.size()), ORBIQ_OK);
            REQUIRE_EQ(backend.repack_tiles(OMOE_CODEC_Q4_KWT_L16, d_rw.ptr(), d_wt.ptr(), M, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.repack_q4_scales(d_rs.ptr(), d_ws.ptr(), M, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_i8_b256(d_rw.ptr(), d_rs.ptr(), lut_q4, d_wi8.ptr(), d_wsc.ptr(), M, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_u6_b256(d_rw.ptr(), d_rs.ptr(), lut_q4, d_wu6.ptr(), d_wu6sc.ptr(), M, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_u4_b64(d_rw.ptr(), d_rs.ptr(), lut_q4, d_wu4.ptr(), d_wu4sc.ptr(), M, K, e.stream.handle()), ORBIQ_OK);

            check_tc_codec(
                [&]() { return backend.dense_gemm(OMOE_CODEC_Q4_KWT_L16, d_wt.ptr(), d_ws.ptr(), lut_q4, d_X.ptr(), d_Y.ptr(), N, M, K, seed, rmode, e.stream.handle()); },
                [&](DevicePtr xt) { return backend.dense_gemv(OMOE_CODEC_Q4_KWT_L16, d_wt.ptr(), d_ws.ptr(), lut_q4, xt, d_Y1.ptr(), M, K, seed, rmode, e.stream.handle()); },
                5e-4f);
            check_tc_codec(
                [&]() { return backend.dense_gemm_i8_b256(d_wi8.ptr(), d_wsc.ptr(), d_X.ptr(), d_Y.ptr(), N, M, K, seed, rmode, e.stream.handle()); },
                [&](DevicePtr xt) { return backend.dense_gemv_i8_b256(d_wi8.ptr(), d_wsc.ptr(), xt, d_Y1.ptr(), M, K, seed, rmode, e.stream.handle()); },
                1e-4f);
            check_tc_codec(
                [&]() { return backend.dense_gemm_u6_b256(d_wu6.ptr(), d_wu6sc.ptr(), d_X.ptr(), d_Y.ptr(), N, M, K, seed, rmode, e.stream.handle()); },
                [&](DevicePtr xt) { return backend.dense_gemv_u6_b256(d_wu6.ptr(), d_wu6sc.ptr(), xt, d_Y1.ptr(), M, K, seed, rmode, e.stream.handle()); },
                1e-4f);
            check_tc_codec(
                [&]() { return backend.dense_gemm_u4_b64(d_wu4.ptr(), d_wu4sc.ptr(), d_X.ptr(), d_Y.ptr(), N, M, K, seed, rmode, e.stream.handle()); },
                [&](DevicePtr xt) { return backend.dense_gemv_u4_b64(d_wu4.ptr(), d_wu4sc.ptr(), xt, d_Y1.ptr(), M, K, seed, rmode, e.stream.handle()); },
                1e-4f);
        }

        // 2. Q2_IHT_F12 tc_bm32
        {
            std::vector<uint32_t> raw_q2(static_cast<size_t>(M) * (K / 16u));
            std::vector<uint16_t> sc_q2(M);
            for (size_t i = 0; i < raw_q2.size(); ++i) raw_q2[i] = static_cast<uint32_t>(i * 0x85EBCA6Bu + 0x2468ACE1u);
            for (size_t i = 0; i < sc_q2.size(); ++i) sc_q2[i] = (i & 1u) ? 0x3800u : 0x3400u;

            DeviceBuffer d_rw, d_wt, d_ws;
            REQUIRE_EQ(d_rw.allocate(e.drv, raw_q2.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_wt.allocate(e.drv, static_cast<size_t>(mt) * n_b256 * 128u * 16u), ORBIQ_OK);
            REQUIRE_EQ(d_ws.allocate(e.drv, sc_q2.size() * 2u), ORBIQ_OK);
            REQUIRE_EQ(d_rw.copy_from_host(raw_q2.data(), d_rw.size()), ORBIQ_OK);
            REQUIRE_EQ(d_ws.copy_from_host(sc_q2.data(), d_ws.size()), ORBIQ_OK);
            REQUIRE_EQ(backend.repack_tiles(OMOE_CODEC_Q2_IHT_F12, d_rw.ptr(), d_wt.ptr(), M, K, e.stream.handle()), ORBIQ_OK);

            const CodecLutDevice lut = CodecLutDevice::for_alu_f12(0.5f, 16u, 5u);
            check_tc_codec(
                [&]() { return backend.dense_gemm(OMOE_CODEC_Q2_IHT_F12, d_wt.ptr(), d_ws.ptr(), lut, d_X.ptr(), d_Y.ptr(), N, M, K, seed, rmode, e.stream.handle()); },
                [&](DevicePtr xt) { return backend.dense_gemv(OMOE_CODEC_Q2_IHT_F12, d_wt.ptr(), d_ws.ptr(), lut, xt, d_Y1.ptr(), M, K, seed, rmode, e.stream.handle()); },
                1e-4f);
        }
    }

    EXPECT_EQ(e.drv.live_alloc_bytes(), base_live);
}

ORBIQ_TEST(CudaCodecs, U4b64SplitKPackF16AndFusedAluB1Parity) {
    auto& e = env();
    const uint64_t base_live = e.drv.live_alloc_bytes();

    {
        CudaCodecBackend backend(e.drv, e.reg);
        REQUIRE_EQ(backend.reserve_scratch(32u, 4096u), ORBIQ_OK);

        const auto* lut_q4_tbl = e.reader.codec_table(OMOE_CODEC_Q4_KWT_L16);
        REQUIRE_TRUE(lut_q4_tbl != nullptr);
        DeviceBuffer d_lut_q4;
        REQUIRE_EQ(d_lut_q4.allocate(e.drv, lut_q4_tbl->data.size), ORBIQ_OK);
        REQUIRE_EQ(d_lut_q4.copy_from_host(lut_q4_tbl->data.data, lut_q4_tbl->data.size), ORBIQ_OK);
        const CodecLutDevice lut_q4 = CodecLutDevice::for_q4_l16(
            d_lut_q4.ptr(), static_cast<uint32_t>(lut_q4_tbl->data.size), 1.0f);

        auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
            double dot = 0.0, n1 = 0.0, n2 = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                dot += static_cast<double>(a[i]) * b[i];
                n1  += static_cast<double>(a[i]) * a[i];
                n2  += static_cast<double>(b[i]) * b[i];
            }
            return dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
        };

        // 1. Small-M Split-K U4_b64 GEMV (M = 32 and M = 512, K = 2048) vs Q4_KWT_L16 reference
        for (uint32_t M_small : {32u, 512u}) {
            const uint32_t K = 2048u;
            const uint32_t n_b256 = K >> 8u;
            const uint32_t n_g64  = K >> 6u;
            const uint32_t mt     = (M_small + 31u) >> 5u;

            std::vector<uint32_t> raw_q4(static_cast<size_t>(M_small) * (K / 8u));
            std::vector<uint16_t> sc_q4(static_cast<size_t>(M_small) * n_b256);
            for (size_t i = 0; i < raw_q4.size(); ++i) raw_q4[i] = static_cast<uint32_t>(i * 0x9E3779B1u + 0x55AA3311u);
            for (size_t i = 0; i < sc_q4.size(); ++i) sc_q4[i] = (i & 1u) ? 0x3800u : 0x3400u;

            auto W_q4 = dequant_rot_q4_l16_cpu(
                raw_q4.data(), sc_q4.data(),
                reinterpret_cast<const uint16_t*>(lut_q4_tbl->data.data), M_small, K);

            std::vector<float> h_x(K), h_xrot(K);
            fill_det_f32(h_x, 42420ULL + M_small);
            const uint64_t seed = 0x1122334455667788ULL;
            const omoe_rht_mode_t rmode = OMOE_RHT_FULL;
            apply_rht_cpu(h_x.data(), h_xrot.data(), 1u, K, seed, rmode, false);
            auto y_ref = matmul_nt_cpu(h_xrot, W_q4, 1u, M_small, K);

            DeviceBuffer d_rw, d_rs, d_wu4, d_wu4sc, d_x, d_y;
            REQUIRE_EQ(d_rw.allocate(e.drv, raw_q4.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_rs.allocate(e.drv, sc_q4.size() * 2u), ORBIQ_OK);
            REQUIRE_EQ(d_wu4.allocate(e.drv, static_cast<size_t>(mt) * n_g64 * 64u * 16u), ORBIQ_OK);
            REQUIRE_EQ(d_wu4sc.allocate(e.drv, static_cast<size_t>(mt) * n_g64 * 32u * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_x.allocate(e.drv, K * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_y.allocate(e.drv, M_small * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_rw.copy_from_host(raw_q4.data(), d_rw.size()), ORBIQ_OK);
            REQUIRE_EQ(d_rs.copy_from_host(sc_q4.data(), d_rs.size()), ORBIQ_OK);
            REQUIRE_EQ(d_x.copy_from_host(h_x.data(), d_x.size()), ORBIQ_OK);

            REQUIRE_EQ(backend.unpack_q4_to_u4_b64(d_rw.ptr(), d_rs.ptr(), lut_q4, d_wu4.ptr(), d_wu4sc.ptr(), M_small, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.dense_gemv_u4_b64(d_wu4.ptr(), d_wu4sc.ptr(), d_x.ptr(), d_y.ptr(), M_small, K, seed, rmode, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

            std::vector<float> y_u4(M_small);
            REQUIRE_EQ(d_y.copy_to_host(y_u4.data(), y_u4.size() * sizeof(float)), ORBIQ_OK);
            EXPECT_GE(cos_sim(y_ref, y_u4), 0.9940);
        }

        // 1B. Wave-2 K-parallel FP16, U6_b256 K-par, and Fused Gate+Up+SwiGLU (U6 & U4 split_k=0/1) exact parity
        {
            const uint32_t K = 2048u;
            const uint32_t n_b256 = K >> 8u;
            const uint32_t n_g64  = K >> 6u;

            // (a) gemv_dense_fp16_kpar (M=256, K=2048)
            {
                const uint32_t M_fp = 256u;
                std::vector<uint16_t> h_w16(static_cast<size_t>(M_fp) * K);
                std::vector<float>    h_wref(static_cast<size_t>(M_fp) * K);
                std::vector<float>    h_xf(K);
                fill_det_f32(h_xf, 7171ULL);
                for (size_t i = 0; i < h_w16.size(); ++i) {
                    const uint16_t bits = static_cast<uint16_t>(0x3000u + ((i * 131u) & 0x07FFu));
                    h_w16[i]  = (i & 1u) ? static_cast<uint16_t>(bits | 0x8000u) : bits;
                    h_wref[i] = fp16_to_f32_cpu(h_w16[i]);
                }
                auto y_ref = matmul_nt_cpu(h_xf, h_wref, 1u, M_fp, K);

                DeviceBuffer d_w16, d_x, d_y;
                REQUIRE_EQ(d_w16.allocate(e.drv, h_w16.size() * sizeof(uint16_t)), ORBIQ_OK);
                REQUIRE_EQ(d_x.allocate(e.drv, K * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y.allocate(e.drv, M_fp * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_w16.copy_from_host(h_w16.data(), d_w16.size()), ORBIQ_OK);
                REQUIRE_EQ(d_x.copy_from_host(h_xf.data(), d_x.size()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv(OMOE_CODEC_RAW, d_w16.ptr(), 0ULL, CodecLutDevice{},
                                              d_x.ptr(), d_y.ptr(), M_fp, K, 0ULL, OMOE_RHT_NONE, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> y_gpu(M_fp);
                REQUIRE_EQ(d_y.copy_to_host(y_gpu.data(), y_gpu.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(y_gpu, y_ref), 1e-5f);
            }

            // (b) gemv_dense_u6_b256_kpar (M=512) & gemv_dense_u6_b256_gu_swiglu vs exact reference
            {
                const uint32_t M_u6 = 512u;
                std::vector<uint32_t> raw1(static_cast<size_t>(M_u6) * (K / 8u)), raw3(static_cast<size_t>(M_u6) * (K / 8u));
                std::vector<uint16_t> sc1(static_cast<size_t>(M_u6) * n_b256), sc3(static_cast<size_t>(M_u6) * n_b256);
                for (size_t i = 0; i < raw1.size(); ++i) {
                    raw1[i] = static_cast<uint32_t>(i * 0x9E3779B1u + 0x11223344u);
                    raw3[i] = static_cast<uint32_t>(i * 0x85EBCA6Bu + 0x55667788u);
                }
                for (size_t i = 0; i < sc1.size(); ++i) {
                    sc1[i] = (i & 1u) ? 0x3800u : 0x3400u;
                    sc3[i] = (i & 2u) ? 0x3600u : 0x3A00u;
                }
                std::vector<float> h_x(K);
                fill_det_f32(h_x, 8282ULL);

                DeviceBuffer d_rw1, d_rs1, d_rw3, d_rs3, d_u6_1, d_u6s_1, d_u6_3, d_u6s_3;
                DeviceBuffer d_x, d_xi8, d_xsc, d_xsum, d_g, d_u, d_act;
                REQUIRE_EQ(d_rw1.allocate(e.drv, raw1.size() * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_rs1.allocate(e.drv, sc1.size() * 2u), ORBIQ_OK);
                REQUIRE_EQ(d_rw3.allocate(e.drv, raw3.size() * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_rs3.allocate(e.drv, sc3.size() * 2u), ORBIQ_OK);
                REQUIRE_EQ(d_u6_1.allocate(e.drv, static_cast<size_t>(M_u6) * n_b256 * 192u), ORBIQ_OK);
                REQUIRE_EQ(d_u6s_1.allocate(e.drv, static_cast<size_t>(M_u6) * n_b256 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_u6_3.allocate(e.drv, static_cast<size_t>(M_u6) * n_b256 * 192u), ORBIQ_OK);
                REQUIRE_EQ(d_u6s_3.allocate(e.drv, static_cast<size_t>(M_u6) * n_b256 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_x.allocate(e.drv, K * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_xi8.allocate(e.drv, K), ORBIQ_OK);
                REQUIRE_EQ(d_xsc.allocate(e.drv, n_b256 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_xsum.allocate(e.drv, n_b256 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_g.allocate(e.drv, M_u6 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_u.allocate(e.drv, M_u6 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_act.allocate(e.drv, M_u6 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_rw1.copy_from_host(raw1.data(), d_rw1.size()), ORBIQ_OK);
                REQUIRE_EQ(d_rs1.copy_from_host(sc1.data(), d_rs1.size()), ORBIQ_OK);
                REQUIRE_EQ(d_rw3.copy_from_host(raw3.data(), d_rw3.size()), ORBIQ_OK);
                REQUIRE_EQ(d_rs3.copy_from_host(sc3.data(), d_rs3.size()), ORBIQ_OK);
                REQUIRE_EQ(d_x.copy_from_host(h_x.data(), d_x.size()), ORBIQ_OK);

                REQUIRE_EQ(backend.unpack_q4_to_u6_b256(d_rw1.ptr(), d_rs1.ptr(), lut_q4, d_u6_1.ptr(), d_u6s_1.ptr(), M_u6, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.unpack_q4_to_u6_b256(d_rw3.ptr(), d_rs3.ptr(), lut_q4, d_u6_3.ptr(), d_u6s_3.ptr(), M_u6, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.rht256_quant_i8(d_x.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), 1u, K, 0xCAFE1234ULL, OMOE_RHT_FULL, e.stream.handle()), ORBIQ_OK);

                // Compare kpar vs base `gemv_dense_u6_b256` directly
                FunctionHandle fn_base_u6 = e.reg.get_func("gemv_dense_u6_b256");
                REQUIRE_TRUE(fn_base_u6 != nullptr);
                DevicePtr pw1 = d_u6_1.ptr(), ps1 = d_u6s_1.ptr(), pxi = d_xi8.ptr(), pxsc = d_xsc.ptr(), pxsum = d_xsum.ptr(), pyu = d_u.ptr();
                uint32_t m_arg = M_u6, k_arg = K;
                void* base_args[] = {&pw1, &ps1, &pxi, &pxsc, &pxsum, &pyu, &m_arg, &k_arg};
                REQUIRE_EQ(e.drv.launch_kernel(fn_base_u6, (M_u6 + 1u) >> 1u, 1u, 1u, 64u, 1u, 1u, 0u, e.stream.handle(), base_args), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_prerot_u6(d_u6_1.ptr(), d_u6s_1.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_g.ptr(), M_u6, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> y_kpar(M_u6), y_base(M_u6);
                REQUIRE_EQ(d_g.copy_to_host(y_kpar.data(), y_kpar.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_u.copy_to_host(y_base.data(), y_base.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(y_kpar, y_base), 1e-5f);

                // Compare fused gu_swiglu vs separate g, u + CPU SiLU(g)*u
                REQUIRE_EQ(backend.dense_gemv_prerot_u6(d_u6_3.ptr(), d_u6s_3.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_u.ptr(), M_u6, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_prerot_u6_gu_swiglu(d_u6_1.ptr(), d_u6s_1.ptr(), d_u6_3.ptr(), d_u6s_3.ptr(),
                                                                  d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_act.ptr(), M_u6, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> h_u(M_u6), h_act(M_u6), h_act_ref(M_u6);
                REQUIRE_EQ(d_u.copy_to_host(h_u.data(), h_u.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_act.copy_to_host(h_act.data(), h_act.size() * sizeof(float)), ORBIQ_OK);
                for (uint32_t i = 0; i < M_u6; ++i) {
                    const float g = y_kpar[i];
                    h_act_ref[i] = (g / (1.0f + std::exp(-g))) * h_u[i];
                }
                EXPECT_LE(max_abs_diff(h_act, h_act_ref), 5e-4f);
            }

            // (c) gemv_dense_u4_b64_gu_swiglu across both split_k=1 (M=192) and split_k=0 (M=512)
            for (uint32_t M_u4 : {192u, 512u}) {
                const uint32_t mt = (M_u4 + 31u) >> 5u;
                std::vector<uint32_t> raw1(static_cast<size_t>(M_u4) * (K / 8u)), raw3(static_cast<size_t>(M_u4) * (K / 8u));
                std::vector<uint16_t> sc1(static_cast<size_t>(M_u4) * n_b256), sc3(static_cast<size_t>(M_u4) * n_b256);
                for (size_t i = 0; i < raw1.size(); ++i) {
                    raw1[i] = static_cast<uint32_t>(i * 0xA5A5A5A5u + 0x13579BDFu);
                    raw3[i] = static_cast<uint32_t>(i * 0x5A5A5A5Au + 0x2468ACE0u);
                }
                for (size_t i = 0; i < sc1.size(); ++i) {
                    sc1[i] = (i & 1u) ? 0x3800u : 0x3400u;
                    sc3[i] = (i & 1u) ? 0x3600u : 0x3900u;
                }
                std::vector<float> h_x(K);
                fill_det_f32(h_x, 9393ULL + M_u4);

                DeviceBuffer d_rw1, d_rs1, d_rw3, d_rs3, d_u4_1, d_u4s_1, d_u4_3, d_u4s_3;
                DeviceBuffer d_x, d_xi8, d_xsc, d_g, d_u, d_act;
                REQUIRE_EQ(d_rw1.allocate(e.drv, raw1.size() * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_rs1.allocate(e.drv, sc1.size() * 2u), ORBIQ_OK);
                REQUIRE_EQ(d_rw3.allocate(e.drv, raw3.size() * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_rs3.allocate(e.drv, sc3.size() * 2u), ORBIQ_OK);
                REQUIRE_EQ(d_u4_1.allocate(e.drv, static_cast<size_t>(mt) * n_g64 * 64u * 16u), ORBIQ_OK);
                REQUIRE_EQ(d_u4s_1.allocate(e.drv, static_cast<size_t>(mt) * n_g64 * 32u * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_u4_3.allocate(e.drv, static_cast<size_t>(mt) * n_g64 * 64u * 16u), ORBIQ_OK);
                REQUIRE_EQ(d_u4s_3.allocate(e.drv, static_cast<size_t>(mt) * n_g64 * 32u * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_x.allocate(e.drv, K * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_xi8.allocate(e.drv, K), ORBIQ_OK);
                REQUIRE_EQ(d_xsc.allocate(e.drv, n_b256 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_g.allocate(e.drv, M_u4 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_u.allocate(e.drv, M_u4 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_act.allocate(e.drv, M_u4 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_rw1.copy_from_host(raw1.data(), d_rw1.size()), ORBIQ_OK);
                REQUIRE_EQ(d_rs1.copy_from_host(sc1.data(), d_rs1.size()), ORBIQ_OK);
                REQUIRE_EQ(d_rw3.copy_from_host(raw3.data(), d_rw3.size()), ORBIQ_OK);
                REQUIRE_EQ(d_rs3.copy_from_host(sc3.data(), d_rs3.size()), ORBIQ_OK);
                REQUIRE_EQ(d_x.copy_from_host(h_x.data(), d_x.size()), ORBIQ_OK);

                REQUIRE_EQ(backend.unpack_q4_to_u4_b64(d_rw1.ptr(), d_rs1.ptr(), lut_q4, d_u4_1.ptr(), d_u4s_1.ptr(), M_u4, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.unpack_q4_to_u4_b64(d_rw3.ptr(), d_rs3.ptr(), lut_q4, d_u4_3.ptr(), d_u4s_3.ptr(), M_u4, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.rht256_quant_i8(d_x.ptr(), d_xi8.ptr(), d_xsc.ptr(), 0ULL, 1u, K, 0xFACE5678ULL, OMOE_RHT_FULL, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_prerot_u4(d_u4_1.ptr(), d_u4s_1.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_g.ptr(), M_u4, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_prerot_u4(d_u4_3.ptr(), d_u4s_3.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_u.ptr(), M_u4, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_prerot_u4_gu_swiglu(d_u4_1.ptr(), d_u4s_1.ptr(), d_u4_3.ptr(), d_u4s_3.ptr(),
                                                                  d_xi8.ptr(), d_xsc.ptr(), d_act.ptr(), M_u4, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> h_g(M_u4), h_u(M_u4), h_act(M_u4), h_act_ref(M_u4);
                REQUIRE_EQ(d_g.copy_to_host(h_g.data(), h_g.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_u.copy_to_host(h_u.data(), h_u.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_act.copy_to_host(h_act.data(), h_act.size() * sizeof(float)), ORBIQ_OK);
                for (uint32_t i = 0; i < M_u4; ++i) {
                    const float g = h_g[i];
                    h_act_ref[i] = (g / (1.0f + std::exp(-g))) * h_u[i];
                }
                EXPECT_LE(max_abs_diff(h_act, h_act_ref), 5e-4f);
            }

            // (d) Multi-target pair/triple exact parity (FP16 pair, U6 pair/triple, U4 pair/triple across k0/k1)
            {
                const uint32_t M0 = 256u, M1 = 64u, M2 = 32u;
                std::vector<uint16_t> h_fp0(static_cast<size_t>(M0) * K), h_fp1(static_cast<size_t>(M1) * K);
                for (size_t i = 0; i < h_fp0.size(); ++i) h_fp0[i] = static_cast<uint16_t>(0x3000u + ((i * 73u) & 0x07FFu));
                for (size_t i = 0; i < h_fp1.size(); ++i) h_fp1[i] = static_cast<uint16_t>(0x3200u + ((i * 97u) & 0x07FFu));
                std::vector<float> h_xf(K);
                fill_det_f32(h_xf, 1313ULL);
                DeviceBuffer d_w0, d_w1, d_x, d_y0p, d_y1p, d_y0r, d_y1r;
                REQUIRE_EQ(d_w0.allocate(e.drv, h_fp0.size() * 2u), ORBIQ_OK);
                REQUIRE_EQ(d_w1.allocate(e.drv, h_fp1.size() * 2u), ORBIQ_OK);
                REQUIRE_EQ(d_x.allocate(e.drv, K * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_y0p.allocate(e.drv, M0 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_y1p.allocate(e.drv, M1 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_y0r.allocate(e.drv, M0 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_y1r.allocate(e.drv, M1 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_w0.copy_from_host(h_fp0.data(), d_w0.size()), ORBIQ_OK);
                REQUIRE_EQ(d_w1.copy_from_host(h_fp1.data(), d_w1.size()), ORBIQ_OK);
                REQUIRE_EQ(d_x.copy_from_host(h_xf.data(), d_x.size()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_fp16_pair(d_w0.ptr(), d_y0p.ptr(), M0, d_w1.ptr(), d_y1p.ptr(), M1, d_x.ptr(), K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv(OMOE_CODEC_RAW, d_w0.ptr(), 0ULL, CodecLutDevice{}, d_x.ptr(), d_y0r.ptr(), M0, K, 0ULL, OMOE_RHT_NONE, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv(OMOE_CODEC_RAW, d_w1.ptr(), 0ULL, CodecLutDevice{}, d_x.ptr(), d_y1r.ptr(), M1, K, 0ULL, OMOE_RHT_NONE, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> y0p(M0), y0r(M0), y1p(M1), y1r(M1);
                REQUIRE_EQ(d_y0p.copy_to_host(y0p.data(), M0 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_y0r.copy_to_host(y0r.data(), M0 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_y1p.copy_to_host(y1p.data(), M1 * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_y1r.copy_to_host(y1r.data(), M1 * 4u), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(y0p, y0r), 1e-5f);
                EXPECT_LE(max_abs_diff(y1p, y1r), 1e-5f);

                // Also verify small pair (`M=32+32 <= 128` -> `gemv_dense_fp16_pair_kpar8`)
                REQUIRE_EQ(backend.dense_gemv_fp16_pair(d_w0.ptr(), d_y0p.ptr(), 32u, d_w1.ptr(), d_y1p.ptr(), 32u, d_x.ptr(), K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(d_y0p.copy_to_host(y0p.data(), 32u * 4u), ORBIQ_OK);
                REQUIRE_EQ(d_y1p.copy_to_host(y1p.data(), 32u * 4u), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(std::vector<float>(y0p.begin(), y0p.begin() + 32u),
                                       std::vector<float>(y0r.begin(), y0r.begin() + 32u)), 1e-5f);
                EXPECT_LE(max_abs_diff(std::vector<float>(y1p.begin(), y1p.begin() + 32u),
                                       std::vector<float>(y1r.begin(), y1r.begin() + 32u)), 1e-5f);

                const uint32_t U0 = 512u, U1 = 256u, U2 = 128u;
                auto make_raw = [&](uint32_t m, uint32_t salt, std::vector<uint32_t>& rq, std::vector<uint16_t>& sq) {
                    rq.resize(static_cast<size_t>(m) * (K / 8u));
                    sq.resize(static_cast<size_t>(m) * n_b256);
                    for (size_t i = 0; i < rq.size(); ++i) rq[i] = static_cast<uint32_t>(i * 0x9E3779B1u + salt);
                    for (size_t i = 0; i < sq.size(); ++i) sq[i] = (i & 1u) ? 0x3800u : 0x3400u;
                };
                std::vector<uint32_t> rq0, rq1, rq2; std::vector<uint16_t> sq0, sq1, sq2;
                make_raw(U0, 0x111u, rq0, sq0); make_raw(U1, 0x222u, rq1, sq1); make_raw(U2, 0x333u, rq2, sq2);
                DeviceBuffer drw0, drs0, drw1, drs1, drw2, drs2, du6_0, du6s_0, du6_1, du6s_1, du6_2, du6s_2;
                DeviceBuffer du4_0, du4s_0, du4_1, du4s_1, du4_2, du4s_2, dxi8, dxsc, dxsum;
                DeviceBuffer dy0a, dy1a, dy2a, dy0b, dy1b, dy2b;
                REQUIRE_EQ(drw0.allocate(e.drv, rq0.size() * 4u), ORBIQ_OK); REQUIRE_EQ(drs0.allocate(e.drv, sq0.size() * 2u), ORBIQ_OK);
                REQUIRE_EQ(drw1.allocate(e.drv, rq1.size() * 4u), ORBIQ_OK); REQUIRE_EQ(drs1.allocate(e.drv, sq1.size() * 2u), ORBIQ_OK);
                REQUIRE_EQ(drw2.allocate(e.drv, rq2.size() * 4u), ORBIQ_OK); REQUIRE_EQ(drs2.allocate(e.drv, sq2.size() * 2u), ORBIQ_OK);
                REQUIRE_EQ(du6_0.allocate(e.drv, static_cast<size_t>(U0) * n_b256 * 192u), ORBIQ_OK); REQUIRE_EQ(du6s_0.allocate(e.drv, static_cast<size_t>(U0) * n_b256 * 4u), ORBIQ_OK);
                REQUIRE_EQ(du6_1.allocate(e.drv, static_cast<size_t>(U1) * n_b256 * 192u), ORBIQ_OK); REQUIRE_EQ(du6s_1.allocate(e.drv, static_cast<size_t>(U1) * n_b256 * 4u), ORBIQ_OK);
                REQUIRE_EQ(du6_2.allocate(e.drv, static_cast<size_t>(U2) * n_b256 * 192u), ORBIQ_OK); REQUIRE_EQ(du6s_2.allocate(e.drv, static_cast<size_t>(U2) * n_b256 * 4u), ORBIQ_OK);
                REQUIRE_EQ(du4_0.allocate(e.drv, static_cast<size_t>((U0 + 31u) >> 5u) * n_g64 * 64u * 16u), ORBIQ_OK);
                REQUIRE_EQ(du4s_0.allocate(e.drv, static_cast<size_t>((U0 + 31u) >> 5u) * n_g64 * 32u * 4u), ORBIQ_OK);
                REQUIRE_EQ(du4_1.allocate(e.drv, static_cast<size_t>((U1 + 31u) >> 5u) * n_g64 * 64u * 16u), ORBIQ_OK);
                REQUIRE_EQ(du4s_1.allocate(e.drv, static_cast<size_t>((U1 + 31u) >> 5u) * n_g64 * 32u * 4u), ORBIQ_OK);
                REQUIRE_EQ(du4_2.allocate(e.drv, static_cast<size_t>((U2 + 31u) >> 5u) * n_g64 * 64u * 16u), ORBIQ_OK);
                REQUIRE_EQ(du4s_2.allocate(e.drv, static_cast<size_t>((U2 + 31u) >> 5u) * n_g64 * 32u * 4u), ORBIQ_OK);
                REQUIRE_EQ(dxi8.allocate(e.drv, K), ORBIQ_OK); REQUIRE_EQ(dxsc.allocate(e.drv, n_b256 * 4u), ORBIQ_OK); REQUIRE_EQ(dxsum.allocate(e.drv, n_b256 * 4u), ORBIQ_OK);
                REQUIRE_EQ(dy0a.allocate(e.drv, U0 * 4u), ORBIQ_OK); REQUIRE_EQ(dy1a.allocate(e.drv, U1 * 4u), ORBIQ_OK); REQUIRE_EQ(dy2a.allocate(e.drv, U2 * 4u), ORBIQ_OK);
                REQUIRE_EQ(dy0b.allocate(e.drv, U0 * 4u), ORBIQ_OK); REQUIRE_EQ(dy1b.allocate(e.drv, U1 * 4u), ORBIQ_OK); REQUIRE_EQ(dy2b.allocate(e.drv, U2 * 4u), ORBIQ_OK);
                REQUIRE_EQ(drw0.copy_from_host(rq0.data(), drw0.size()), ORBIQ_OK); REQUIRE_EQ(drs0.copy_from_host(sq0.data(), drs0.size()), ORBIQ_OK);
                REQUIRE_EQ(drw1.copy_from_host(rq1.data(), drw1.size()), ORBIQ_OK); REQUIRE_EQ(drs1.copy_from_host(sq1.data(), drs1.size()), ORBIQ_OK);
                REQUIRE_EQ(drw2.copy_from_host(rq2.data(), drw2.size()), ORBIQ_OK); REQUIRE_EQ(drs2.copy_from_host(sq2.data(), drs2.size()), ORBIQ_OK);
                REQUIRE_EQ(backend.unpack_q4_to_u6_b256(drw0.ptr(), drs0.ptr(), lut_q4, du6_0.ptr(), du6s_0.ptr(), U0, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.unpack_q4_to_u6_b256(drw1.ptr(), drs1.ptr(), lut_q4, du6_1.ptr(), du6s_1.ptr(), U1, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.unpack_q4_to_u6_b256(drw2.ptr(), drs2.ptr(), lut_q4, du6_2.ptr(), du6s_2.ptr(), U2, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.unpack_q4_to_u4_b64(drw0.ptr(), drs0.ptr(), lut_q4, du4_0.ptr(), du4s_0.ptr(), U0, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.unpack_q4_to_u4_b64(drw1.ptr(), drs1.ptr(), lut_q4, du4_1.ptr(), du4s_1.ptr(), U1, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.unpack_q4_to_u4_b64(drw2.ptr(), drs2.ptr(), lut_q4, du4_2.ptr(), du4s_2.ptr(), U2, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.rht256_quant_i8(d_x.ptr(), dxi8.ptr(), dxsc.ptr(), dxsum.ptr(), 1u, K, 0x99887766ULL, OMOE_RHT_FULL, e.stream.handle()), ORBIQ_OK);

                REQUIRE_EQ(backend.dense_gemv_prerot_u6_triple(du6_0.ptr(), du6s_0.ptr(), dy0a.ptr(), U0, du6_1.ptr(), du6s_1.ptr(), dy1a.ptr(), U1, du6_2.ptr(), du6s_2.ptr(), dy2a.ptr(), U2, dxi8.ptr(), dxsc.ptr(), dxsum.ptr(), K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_prerot_u6(du6_0.ptr(), du6s_0.ptr(), dxi8.ptr(), dxsc.ptr(), dxsum.ptr(), dy0b.ptr(), U0, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_prerot_u6(du6_1.ptr(), du6s_1.ptr(), dxi8.ptr(), dxsc.ptr(), dxsum.ptr(), dy1b.ptr(), U1, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_prerot_u6(du6_2.ptr(), du6s_2.ptr(), dxi8.ptr(), dxsc.ptr(), dxsum.ptr(), dy2b.ptr(), U2, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> v0a(U0), v0b(U0), v1a(U1), v1b(U1), v2a(U2), v2b(U2);
                REQUIRE_EQ(dy0a.copy_to_host(v0a.data(), U0 * 4u), ORBIQ_OK); REQUIRE_EQ(dy0b.copy_to_host(v0b.data(), U0 * 4u), ORBIQ_OK);
                REQUIRE_EQ(dy1a.copy_to_host(v1a.data(), U1 * 4u), ORBIQ_OK); REQUIRE_EQ(dy1b.copy_to_host(v1b.data(), U1 * 4u), ORBIQ_OK);
                REQUIRE_EQ(dy2a.copy_to_host(v2a.data(), U2 * 4u), ORBIQ_OK); REQUIRE_EQ(dy2b.copy_to_host(v2b.data(), U2 * 4u), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(v0a, v0b), 1e-5f); EXPECT_LE(max_abs_diff(v1a, v1b), 1e-5f); EXPECT_LE(max_abs_diff(v2a, v2b), 1e-5f);

                REQUIRE_EQ(backend.dense_gemv_prerot_u4_triple(du4_0.ptr(), du4s_0.ptr(), dy0a.ptr(), U0, du4_1.ptr(), du4s_1.ptr(), dy1a.ptr(), U1, du4_2.ptr(), du4s_2.ptr(), dy2a.ptr(), U2, dxi8.ptr(), dxsc.ptr(), K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_prerot_u4(du4_0.ptr(), du4s_0.ptr(), dxi8.ptr(), dxsc.ptr(), dy0b.ptr(), U0, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_prerot_u4(du4_1.ptr(), du4s_1.ptr(), dxi8.ptr(), dxsc.ptr(), dy1b.ptr(), U1, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(backend.dense_gemv_prerot_u4(du4_2.ptr(), du4s_2.ptr(), dxi8.ptr(), dxsc.ptr(), dy2b.ptr(), U2, K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(dy0a.copy_to_host(v0a.data(), U0 * 4u), ORBIQ_OK); REQUIRE_EQ(dy0b.copy_to_host(v0b.data(), U0 * 4u), ORBIQ_OK);
                REQUIRE_EQ(dy1a.copy_to_host(v1a.data(), U1 * 4u), ORBIQ_OK); REQUIRE_EQ(dy1b.copy_to_host(v1b.data(), U1 * 4u), ORBIQ_OK);
                REQUIRE_EQ(dy2a.copy_to_host(v2a.data(), U2 * 4u), ORBIQ_OK); REQUIRE_EQ(dy2b.copy_to_host(v2b.data(), U2 * 4u), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(v0a, v0b), 1e-5f); EXPECT_LE(max_abs_diff(v1a, v1b), 1e-5f); EXPECT_LE(max_abs_diff(v2a, v2b), 1e-5f);
                REQUIRE_EQ(backend.dense_gemv_prerot_u4_pair(du4_0.ptr(), du4s_0.ptr(), dy0a.ptr(), U0, du4_2.ptr(), du4s_2.ptr(), dy2a.ptr(), U2, dxi8.ptr(), dxsc.ptr(), K, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(dy0a.copy_to_host(v0a.data(), U0 * 4u), ORBIQ_OK); REQUIRE_EQ(dy2a.copy_to_host(v2a.data(), U2 * 4u), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(v0a, v0b), 1e-5f); EXPECT_LE(max_abs_diff(v2a, v2b), 1e-5f);
                (void)M2;
            }
        }

        // 2. pack_f16_to_i8_b256 parity (`cos >= 0.9999`), including odd `n_b256 = 9` (`K = 2304`) for `kpar`
        for (uint32_t K : {2048u, 2304u}) {
            const uint32_t M = 256u;
            std::vector<float> h_w_f32(static_cast<size_t>(M) * K);
            fill_det_f32(h_w_f32, 91919ULL + K);
            std::vector<uint16_t> h_w_f16(static_cast<size_t>(M) * K);
            std::vector<float> h_w_ref(static_cast<size_t>(M) * K);
            for (size_t i = 0; i < h_w_f32.size(); ++i) {
                h_w_f16[i] = f32_to_fp16_cpu(h_w_f32[i]);
                h_w_ref[i] = fp16_to_f32_cpu(h_w_f16[i]);
            }

            DeviceBuffer d_wf16, d_wi8, d_wsc;
            REQUIRE_EQ(d_wf16.allocate(e.drv, h_w_f16.size() * sizeof(uint16_t)), ORBIQ_OK);
            REQUIRE_EQ(d_wi8.allocate(e.drv, static_cast<size_t>(M) * K), ORBIQ_OK);
            REQUIRE_EQ(d_wsc.allocate(e.drv, static_cast<size_t>(M) * (K >> 8u) * sizeof(uint16_t)), ORBIQ_OK);
            REQUIRE_EQ(d_wf16.copy_from_host(h_w_f16.data(), d_wf16.size()), ORBIQ_OK);
            REQUIRE_EQ(backend.pack_f16_to_i8_b256(d_wf16.ptr(), d_wi8.ptr(), d_wsc.ptr(), M, K, e.stream.handle()), ORBIQ_OK);

            for (uint32_t N : {1u, 16u}) {
                std::vector<float> h_x(static_cast<size_t>(N) * K);
                fill_det_f32(h_x, 31310ULL + N);
                auto y_ref = matmul_nt_cpu(h_x, h_w_ref, N, M, K);

                DeviceBuffer d_x, d_y;
                REQUIRE_EQ(d_x.allocate(e.drv, h_x.size() * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_y.allocate(e.drv, static_cast<size_t>(N) * M * sizeof(float)), ORBIQ_OK);
                REQUIRE_EQ(d_x.copy_from_host(h_x.data(), d_x.size()), ORBIQ_OK);

                const orbiq_status_t st = (N == 1u)
                    ? backend.dense_gemv_i8_b256(d_wi8.ptr(), d_wsc.ptr(), d_x.ptr(), d_y.ptr(), M, K, 0ULL, OMOE_RHT_NONE, e.stream.handle())
                    : backend.dense_gemm_i8_b256(d_wi8.ptr(), d_wsc.ptr(), d_x.ptr(), d_y.ptr(), N, M, K, 0ULL, OMOE_RHT_NONE, e.stream.handle());
                REQUIRE_EQ(st, ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

                std::vector<float> y_gpu(static_cast<size_t>(N) * M);
                REQUIRE_EQ(d_y.copy_to_host(y_gpu.data(), y_gpu.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_GE(cos_sim(y_ref, y_gpu), 0.9999);
            }
        }

        // 3. Fused B=1 ALU dense_gemv parity across K = 2048/4096 and RHT_NONE / RHT_256 / RHT_FULL (fast + generic)
        for (uint32_t K : {2048u, 4096u}) {
            const uint32_t M = 67u;
            const uint32_t mt = (M + 31u) >> 5u;
            const uint32_t n_b256 = K >> 8u;
            std::vector<uint32_t> raw_q2(static_cast<size_t>(M) * (K / 16u));
            std::vector<uint16_t> sc_q2(M);
            for (size_t i = 0; i < raw_q2.size(); ++i) raw_q2[i] = static_cast<uint32_t>(i * 0x85EBCA6Bu + 0x13572468u);
            for (size_t i = 0; i < sc_q2.size(); ++i) sc_q2[i] = (i & 1u) ? 0x3800u : 0x3400u;

            DeviceBuffer d_rw, d_wt, d_ws;
            REQUIRE_EQ(d_rw.allocate(e.drv, raw_q2.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_wt.allocate(e.drv, static_cast<size_t>(mt) * n_b256 * 128u * 16u), ORBIQ_OK);
            REQUIRE_EQ(d_ws.allocate(e.drv, sc_q2.size() * 2u), ORBIQ_OK);
            REQUIRE_EQ(d_rw.copy_from_host(raw_q2.data(), d_rw.size()), ORBIQ_OK);
            REQUIRE_EQ(d_ws.copy_from_host(sc_q2.data(), d_ws.size()), ORBIQ_OK);
            REQUIRE_EQ(backend.repack_tiles(OMOE_CODEC_Q2_IHT_F12, d_rw.ptr(), d_wt.ptr(), M, K, e.stream.handle()), ORBIQ_OK);

            auto W_q2 = dequant_rot_alu_f12_cpu(raw_q2.data(), sc_q2.data(), 0.5f, M, K);
            std::vector<float> h_x(K);
            fill_det_f32(h_x, 55500ULL + K, 0.35f);
            DeviceBuffer d_x, d_y;
            REQUIRE_EQ(d_x.allocate(e.drv, K * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_y.allocate(e.drv, M * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_x.copy_from_host(h_x.data(), d_x.size()), ORBIQ_OK);

            const CodecLutDevice lut_fast = CodecLutDevice::for_alu_f12(0.5f, 16u, 5u);
            const uint64_t seed = 0xCAFEBABE12345678ULL;
            for (omoe_rht_mode_t rmode : {OMOE_RHT_NONE, OMOE_RHT_256, OMOE_RHT_FULL}) {
                std::vector<float> x_dq;
                rht_quant_dequant_cpu(h_x.data(), 1u, K, seed, rmode, x_dq);
                auto y_ref = matmul_nt_cpu(x_dq, W_q2, 1u, M, K);

                REQUIRE_EQ(backend.dense_gemv(OMOE_CODEC_Q2_IHT_F12, d_wt.ptr(), d_ws.ptr(), lut_fast,
                                              d_x.ptr(), d_y.ptr(), M, K, seed, rmode, e.stream.handle()), ORBIQ_OK);
                REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
                std::vector<float> y_gpu(M);
                REQUIRE_EQ(d_y.copy_to_host(y_gpu.data(), y_gpu.size() * sizeof(float)), ORBIQ_OK);
                EXPECT_LE(max_abs_diff(y_gpu, y_ref), 1e-5f);
            }

            // Also verify `gemv_dense_alu_generic_b1_fused_k2048/k4096` directly
            FunctionHandle fn_gen = e.reg.get_func((K > 2048u) ? "gemv_dense_alu_generic_b1_fused_k4096" : "gemv_dense_alu_generic_b1_fused_k2048");
            REQUIRE_TRUE(fn_gen != nullptr);
            std::vector<float> x_dq_full;
            rht_quant_dequant_cpu(h_x.data(), 1u, K, seed, OMOE_RHT_FULL, x_dq_full);
            auto y_ref_full = matmul_nt_cpu(x_dq_full, W_q2, 1u, M, K);
            DevicePtr pw = d_wt.ptr(), ps = d_ws.ptr(), px = d_x.ptr(), py = d_y.ptr();
            uint32_t m_arg = M, k_arg = K, rmode_u32 = static_cast<uint32_t>(OMOE_RHT_FULL);
            uint64_t seed_arg = seed;
            float gm = 0.5f;
            uint32_t tr_m = 0xFFFFu, fsh = 5u, uf12 = 1u, ih4 = 1u;
            void* args[] = {&pw, &ps, &px, &py, &m_arg, &k_arg, &gm, &seed_arg, &rmode_u32, &tr_m, &fsh, &uf12, &ih4};
            REQUIRE_EQ(e.drv.launch_kernel(fn_gen, ((M + 31u) >> 5u) * 4u, 1u, 1u, 256u, 1u, 1u, 0u, e.stream.handle(), args), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
            std::vector<float> y_gen(M);
            REQUIRE_EQ(d_y.copy_to_host(y_gen.data(), y_gen.size() * sizeof(float)), ORBIQ_OK);
            EXPECT_LE(max_abs_diff(y_gen, y_ref_full), 1e-5f);
        }
    }

    EXPECT_EQ(e.drv.live_alloc_bytes(), base_live);
}

ORBIQ_TEST(CudaCodecs, U6B256Tiled32ExactParity) {
    auto& e = env();
    const uint64_t base_live = e.drv.live_alloc_bytes();

    {
        CudaCodecBackend backend(e.drv, e.reg);

        constexpr uint32_t M0 = 512u, M1 = 256u, M2 = 256u, M4 = 1056u, K = 2048u;
        constexpr uint32_t n_b256 = K >> 8u;
        const auto* lut_q4_tbl = e.reader.codec_table(OMOE_CODEC_Q4_KWT_L16);
        REQUIRE_TRUE(lut_q4_tbl != nullptr && lut_q4_tbl->data.size == 4096u);
        DeviceBuffer d_lut;
        REQUIRE_EQ(d_lut.allocate(e.drv, 4096u), ORBIQ_OK);
        REQUIRE_EQ(d_lut.copy_from_host(lut_q4_tbl->data.data, 4096u), ORBIQ_OK);
        const CodecLutDevice lut = CodecLutDevice::for_q4_l16(d_lut.ptr(), 4096u, 1.0f);

        auto make_u6 = [&](uint32_t M, uint32_t seed_add, DeviceBuffer& w_rm, DeviceBuffer& s_rm, DeviceBuffer& w_t32, DeviceBuffer& s_t32) {
            std::vector<uint32_t> raw(static_cast<size_t>(M) * (K / 8u));
            std::vector<uint16_t> sc(static_cast<size_t>(M) * n_b256);
            for (size_t i = 0u; i < raw.size(); ++i) raw[i] = static_cast<uint32_t>(i * 0x9E3779B1u + seed_add);
            for (size_t i = 0u; i < sc.size(); ++i)  sc[i] = (i & 1u) ? 0x3800u : 0x3500u;
            DeviceBuffer dr, ds;
            REQUIRE_EQ(dr.allocate(e.drv, raw.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(ds.allocate(e.drv, sc.size() * 2u), ORBIQ_OK);
            REQUIRE_EQ(dr.copy_from_host(raw.data(), dr.size()), ORBIQ_OK);
            REQUIRE_EQ(ds.copy_from_host(sc.data(), ds.size()), ORBIQ_OK);
            REQUIRE_EQ(w_rm.allocate(e.drv, static_cast<size_t>(M) * n_b256 * 192u), ORBIQ_OK);
            REQUIRE_EQ(s_rm.allocate(e.drv, static_cast<size_t>(M) * n_b256 * 4u), ORBIQ_OK);
            REQUIRE_EQ(w_t32.allocate(e.drv, static_cast<size_t>(M) * n_b256 * 192u), ORBIQ_OK);
            REQUIRE_EQ(s_t32.allocate(e.drv, static_cast<size_t>(M) * n_b256 * 4u), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_u6_b256(dr.ptr(), ds.ptr(), lut, w_rm.ptr(), s_rm.ptr(), M, K, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_u6_b256_t32(dr.ptr(), ds.ptr(), lut, w_t32.ptr(), s_t32.ptr(), M, K, e.stream.handle()), ORBIQ_OK);
        };

        DeviceBuffer w0_rm, s0_rm, w0_t32, s0_t32;
        DeviceBuffer w1_rm, s1_rm, w1_t32, s1_t32;
        DeviceBuffer w2_rm, s2_rm, w2_t32, s2_t32;
        DeviceBuffer w3_rm, s3_rm, w3_t32, s3_t32;
        make_u6(M0, 0x1111u, w0_rm, s0_rm, w0_t32, s0_t32);
        make_u6(M1, 0x2222u, w1_rm, s1_rm, w1_t32, s1_t32);
        make_u6(M2, 0x3333u, w2_rm, s2_rm, w2_t32, s2_t32);
        make_u6(M0, 0x4444u, w3_rm, s3_rm, w3_t32, s3_t32);

        constexpr uint32_t max_N = 36u;
        std::vector<float> h_x(static_cast<size_t>(max_N) * K);
        fill_det_f32(h_x, 5150ULL);
        DeviceBuffer d_x, d_xi8, d_xsc, d_xsum;
        REQUIRE_EQ(d_x.allocate(e.drv, h_x.size() * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_xi8.allocate(e.drv, static_cast<size_t>(max_N) * K), ORBIQ_OK);
        REQUIRE_EQ(d_xsc.allocate(e.drv, static_cast<size_t>(max_N) * n_b256 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_xsum.allocate(e.drv, static_cast<size_t>(max_N) * n_b256 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_x.copy_from_host(h_x.data(), d_x.size()), ORBIQ_OK);
        REQUIRE_EQ(backend.rht256_quant_i8(d_x.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), max_N, K, 0x12345678ULL, OMOE_RHT_256, e.stream.handle()), ORBIQ_OK);

        // 1. Single, pair, triple, gu_swiglu GEMV
        DeviceBuffer d_yr0, d_yt0, d_yr1, d_yt1, d_yr2, d_yt2, d_act_r, d_act_t;
        REQUIRE_EQ(d_yr0.allocate(e.drv, M0 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_yt0.allocate(e.drv, M0 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_yr1.allocate(e.drv, M1 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_yt1.allocate(e.drv, M1 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_yr2.allocate(e.drv, M2 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_yt2.allocate(e.drv, M2 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_act_r.allocate(e.drv, M0 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_act_t.allocate(e.drv, M0 * 4u), ORBIQ_OK);

        REQUIRE_EQ(backend.dense_gemv_prerot_u6(w0_rm.ptr(), s0_rm.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_yr0.ptr(), M0, K, e.stream.handle(), false), ORBIQ_OK);
        REQUIRE_EQ(backend.dense_gemv_prerot_u6(w0_t32.ptr(), s0_t32.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_yt0.ptr(), M0, K, e.stream.handle(), true), ORBIQ_OK);
        REQUIRE_EQ(backend.dense_gemv_prerot_u6_gu_swiglu(w0_rm.ptr(), s0_rm.ptr(), w3_rm.ptr(), s3_rm.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_act_r.ptr(), M0, K, e.stream.handle(), false), ORBIQ_OK);
        REQUIRE_EQ(backend.dense_gemv_prerot_u6_gu_swiglu(w0_t32.ptr(), s0_t32.ptr(), w3_t32.ptr(), s3_t32.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_act_t.ptr(), M0, K, e.stream.handle(), true), ORBIQ_OK);
        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);

        std::vector<float> a(M0), b(M0);
        REQUIRE_EQ(d_yr0.copy_to_host(a.data(), M0 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_yt0.copy_to_host(b.data(), M0 * 4u), ORBIQ_OK);
        EXPECT_LE(max_abs_diff(a, b), 1e-5f);
        REQUIRE_EQ(d_act_r.copy_to_host(a.data(), M0 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_act_t.copy_to_host(b.data(), M0 * 4u), ORBIQ_OK);
        EXPECT_LE(max_abs_diff(a, b), 2e-4f);

        REQUIRE_EQ(backend.dense_gemv_prerot_u6_pair(w0_rm.ptr(), s0_rm.ptr(), d_yr0.ptr(), M0, w1_rm.ptr(), s1_rm.ptr(), d_yr1.ptr(), M1, d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), K, e.stream.handle(), false), ORBIQ_OK);
        REQUIRE_EQ(backend.dense_gemv_prerot_u6_pair(w0_t32.ptr(), s0_t32.ptr(), d_yt0.ptr(), M0, w1_t32.ptr(), s1_t32.ptr(), d_yt1.ptr(), M1, d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), K, e.stream.handle(), true), ORBIQ_OK);
        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
        std::vector<float> a1(M1), b1(M1);
        REQUIRE_EQ(d_yr0.copy_to_host(a.data(), M0 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_yt0.copy_to_host(b.data(), M0 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_yr1.copy_to_host(a1.data(), M1 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_yt1.copy_to_host(b1.data(), M1 * 4u), ORBIQ_OK);
        EXPECT_LE(max_abs_diff(a, b), 1e-5f);
        EXPECT_LE(max_abs_diff(a1, b1), 1e-5f);

        REQUIRE_EQ(backend.dense_gemv_prerot_u6_triple(w0_rm.ptr(), s0_rm.ptr(), d_yr0.ptr(), M0, w1_rm.ptr(), s1_rm.ptr(), d_yr1.ptr(), M1, w2_rm.ptr(), s2_rm.ptr(), d_yr2.ptr(), M2, d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), K, e.stream.handle(), false), ORBIQ_OK);
        REQUIRE_EQ(backend.dense_gemv_prerot_u6_triple(w0_t32.ptr(), s0_t32.ptr(), d_yt0.ptr(), M0, w1_t32.ptr(), s1_t32.ptr(), d_yt1.ptr(), M1, w2_t32.ptr(), s2_t32.ptr(), d_yt2.ptr(), M2, d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), K, e.stream.handle(), true), ORBIQ_OK);
        REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
        std::vector<float> a2(M2), b2(M2);
        REQUIRE_EQ(d_yr2.copy_to_host(a2.data(), M2 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_yt2.copy_to_host(b2.data(), M2 * 4u), ORBIQ_OK);
        EXPECT_LE(max_abs_diff(a2, b2), 1e-5f);

        // 2. GEMM scalar (N=4) + TC bm16 (N=20) + TC bm32 (M=1056, N=36)
        DeviceBuffer w4_rm, s4_rm, w4_t32, s4_t32;
        make_u6(M4, 0x5555u, w4_rm, s4_rm, w4_t32, s4_t32);
        DeviceBuffer d_gr, d_gt;
        REQUIRE_EQ(d_gr.allocate(e.drv, static_cast<size_t>(max_N) * M4 * 4u), ORBIQ_OK);
        REQUIRE_EQ(d_gt.allocate(e.drv, static_cast<size_t>(max_N) * M4 * 4u), ORBIQ_OK);
        for (uint32_t N : {4u, 20u}) {
            REQUIRE_EQ(backend.dense_gemm_prerot_u6(w0_rm.ptr(), s0_rm.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_gr.ptr(), N, M0, K, e.stream.handle(), false), ORBIQ_OK);
            REQUIRE_EQ(backend.dense_gemm_prerot_u6(w0_t32.ptr(), s0_t32.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_gt.ptr(), N, M0, K, e.stream.handle(), true), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
            std::vector<float> gr(static_cast<size_t>(N) * M0), gt(static_cast<size_t>(N) * M0);
            REQUIRE_EQ(d_gr.copy_to_host(gr.data(), gr.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_gt.copy_to_host(gt.data(), gt.size() * 4u), ORBIQ_OK);
            EXPECT_LE(max_abs_diff(gr, gt), 1e-5f);
        }
        {
            const uint32_t N = 36u;
            REQUIRE_EQ(backend.dense_gemm_prerot_u6(w4_rm.ptr(), s4_rm.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_gr.ptr(), N, M4, K, e.stream.handle(), false), ORBIQ_OK);
            REQUIRE_EQ(backend.dense_gemm_prerot_u6(w4_t32.ptr(), s4_t32.ptr(), d_xi8.ptr(), d_xsc.ptr(), d_xsum.ptr(), d_gt.ptr(), N, M4, K, e.stream.handle(), true), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
            std::vector<float> gr(static_cast<size_t>(N) * M4), gt(static_cast<size_t>(N) * M4);
            REQUIRE_EQ(d_gr.copy_to_host(gr.data(), gr.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_gt.copy_to_host(gt.data(), gt.size() * 4u), ORBIQ_OK);
            EXPECT_LE(max_abs_diff(gr, gt), 1e-5f);
        }

        // 3. `gemv_dense_u6_b256_t32_w8` with `n_b256 == 2` (`M=2048, K=512`) and distinct per-block scales
        {
            constexpr uint32_t Mw8 = 2048u, Kw8 = 512u, nb2 = Kw8 >> 8u;
            std::vector<uint32_t> raw(static_cast<size_t>(Mw8) * (Kw8 / 8u));
            std::vector<uint16_t> sc(static_cast<size_t>(Mw8) * nb2);
            for (size_t i = 0u; i < raw.size(); ++i) raw[i] = static_cast<uint32_t>(i * 0x9E3779B1u + 0x7777u);
            for (size_t i = 0u; i < sc.size(); ++i)  sc[i] = (i & 1u) ? 0x3C00u : 0x3400u; // block0=0.25, block1=1.0
            DeviceBuffer dr, ds, w_rm, s_rm, w_t32, s_t32;
            REQUIRE_EQ(dr.allocate(e.drv, raw.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(ds.allocate(e.drv, sc.size() * 2u), ORBIQ_OK);
            REQUIRE_EQ(dr.copy_from_host(raw.data(), dr.size()), ORBIQ_OK);
            REQUIRE_EQ(ds.copy_from_host(sc.data(), ds.size()), ORBIQ_OK);
            REQUIRE_EQ(w_rm.allocate(e.drv, static_cast<size_t>(Mw8) * nb2 * 192u), ORBIQ_OK);
            REQUIRE_EQ(s_rm.allocate(e.drv, static_cast<size_t>(Mw8) * nb2 * 4u), ORBIQ_OK);
            REQUIRE_EQ(w_t32.allocate(e.drv, static_cast<size_t>(Mw8) * nb2 * 192u), ORBIQ_OK);
            REQUIRE_EQ(s_t32.allocate(e.drv, static_cast<size_t>(Mw8) * nb2 * 4u), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_u6_b256(dr.ptr(), ds.ptr(), lut, w_rm.ptr(), s_rm.ptr(), Mw8, Kw8, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.unpack_q4_to_u6_b256_t32(dr.ptr(), ds.ptr(), lut, w_t32.ptr(), s_t32.ptr(), Mw8, Kw8, e.stream.handle()), ORBIQ_OK);

            std::vector<float> hx2(Kw8);
            for (uint32_t i = 0u; i < 256u; ++i) hx2[i] = 0.05f * std::sin(0.11f * static_cast<float>(i + 1u));
            for (uint32_t i = 256u; i < Kw8; ++i) hx2[i] = 1.25f * std::cos(0.07f * static_cast<float>(i + 1u));
            DeviceBuffer dx2, dxi8, dxsc, dxsum, d_yrw, d_ytw;
            REQUIRE_EQ(dx2.allocate(e.drv, hx2.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(dxi8.allocate(e.drv, Kw8), ORBIQ_OK);
            REQUIRE_EQ(dxsc.allocate(e.drv, nb2 * 4u), ORBIQ_OK);
            REQUIRE_EQ(dxsum.allocate(e.drv, nb2 * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_yrw.allocate(e.drv, Mw8 * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_ytw.allocate(e.drv, Mw8 * 4u), ORBIQ_OK);
            REQUIRE_EQ(dx2.copy_from_host(hx2.data(), dx2.size()), ORBIQ_OK);
            REQUIRE_EQ(backend.rht256_quant_i8(dx2.ptr(), dxi8.ptr(), dxsc.ptr(), dxsum.ptr(), 1u, Kw8, 0xABCDEF01ULL, OMOE_RHT_256, e.stream.handle()), ORBIQ_OK);
            REQUIRE_EQ(backend.dense_gemv_prerot_u6(w_rm.ptr(), s_rm.ptr(), dxi8.ptr(), dxsc.ptr(), dxsum.ptr(), d_yrw.ptr(), Mw8, Kw8, e.stream.handle(), false), ORBIQ_OK);
            REQUIRE_EQ(backend.dense_gemv_prerot_u6(w_t32.ptr(), s_t32.ptr(), dxi8.ptr(), dxsc.ptr(), dxsum.ptr(), d_ytw.ptr(), Mw8, Kw8, e.stream.handle(), true), ORBIQ_OK);
            REQUIRE_EQ(e.drv.stream_synchronize(e.stream.handle()), ORBIQ_OK);
            std::vector<float> rw(Mw8), tw(Mw8);
            REQUIRE_EQ(d_yrw.copy_to_host(rw.data(), rw.size() * 4u), ORBIQ_OK);
            REQUIRE_EQ(d_ytw.copy_to_host(tw.data(), tw.size() * 4u), ORBIQ_OK);
            EXPECT_LE(max_abs_diff(rw, tw), 1e-5f);
        }
    }

    EXPECT_EQ(e.drv.live_alloc_bytes(), base_live);
}

} // namespace

ORBIQ_TEST_MAIN("test_cuda_codecs")
