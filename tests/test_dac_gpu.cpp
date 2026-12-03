#include "audio/dac_decoder.h"
#include "audio/dac_encoder.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ptx_registry.h"
#include "core/wav_io.h"
#include "format/torch_zip_reader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace orbiq;
using namespace orbiq::cuda;
using namespace orbiq::audio;
using namespace orbiq::format;

namespace {

int g_failures = 0;

void check(bool ok, const char* label, const std::string& detail = "") {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s%s%s\n", label, detail.empty() ? "" : " -- ", detail.c_str());
    } else {
        std::printf("  [PASS] %s%s%s\n", label, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

double max_abs_diff(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30;
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double rms_f32(const float* a, size_t n) {
    if (n == 0u) return 0.0;
    double sq = 0.0;
    for (size_t i = 0u; i < n; ++i) sq += static_cast<double>(a[i]) * a[i];
    return std::sqrt(sq / static_cast<double>(n));
}

// Build a synthetic stereo 16 kHz 16-bit PCM WAV byte buffer for Review Focus #3 testing.
std::vector<uint8_t> build_synthetic_stereo_16k_wav(uint32_t num_frames) {
    const uint16_t audio_fmt = 1u;
    const uint16_t channels = 2u;
    const uint32_t sr = 16000u;
    const uint16_t bits = 16u;
    const uint16_t block_align = channels * (bits / 8u);
    const uint32_t byte_rate = sr * block_align;
    const uint32_t data_bytes = num_frames * block_align;
    const uint32_t riff_size = 36u + data_bytes;
    const uint32_t fmt_size = 16u;

    std::vector<uint8_t> buf;
    buf.reserve(44u + data_bytes);
    auto append = [&](const void* p, size_t n) {
        const auto* b = reinterpret_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    };
    append("RIFF", 4u); append(&riff_size, 4u); append("WAVE", 4u);
    append("fmt ", 4u); append(&fmt_size, 4u);
    append(&audio_fmt, 2u); append(&channels, 2u); append(&sr, 4u);
    append(&byte_rate, 4u); append(&block_align, 2u); append(&bits, 2u);
    append("data", 4u); append(&data_bytes, 4u);

    constexpr double kTwoPi = 6.28318530717958647692;
    for (uint32_t i = 0u; i < num_frames; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(sr);
        const double env = 0.5 + 0.5 * std::sin(kTwoPi * 3.0 * t);
        const double left  = 0.35 * env * (std::sin(kTwoPi * 220.0 * t) + 0.4 * std::sin(kTwoPi * 660.0 * t));
        const double right = 0.35 * env * (std::sin(kTwoPi * 220.0 * t) + 0.3 * std::sin(kTwoPi * 440.0 * t));
        const int16_t sl = static_cast<int16_t>(std::lrint(std::clamp(left, -1.0, 1.0) * 32767.0));
        const int16_t sr_s = static_cast<int16_t>(std::lrint(std::clamp(right, -1.0, 1.0) * 32767.0));
        append(&sl, 2u);
        append(&sr_s, 2u);
    }
    return buf;
}

// =============================================================================
// TEST 0: Strict loc == 0 B Audit Across All 28 DAC Kernels (18 Dec + 10 Enc)
// =============================================================================
void test_dac_zero_local_audit(const PtxKernelRegistry& reg) {
    std::printf("\n--- [TEST 0] DAC Kernel Spill Gate (CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0) ---\n");
    static constexpr const char* kDacKernels[28] = {
        "orbiq_dac_rvq_lookup_f32",
        "orbiq_dac_rmsnorm_f32",
        "orbiq_dac_rope_kv_cache_f32",
        "orbiq_dac_window_attn_f32",
        "orbiq_dac_swiglu_f32",
        "orbiq_dac_pad_copy_f32",
        "orbiq_dac_snake_pad_f32",
        "orbiq_dac_snake_f32",
        "orbiq_dac_dwconv_k7_f32",
        "orbiq_dac_layernorm_f32",
        "orbiq_dac_gelu_f32",
        "orbiq_dac_gemm_bm16_bn64",
        "orbiq_dac_gemm_bm64_bn64",
        "orbiq_dac_gemm_bm64_bn32",
        "orbiq_dac_conv1d_k7_bm16_bn64",
        "orbiq_dac_conv1d_k7_bm64_bn64",
        "orbiq_dac_conv1d_k7_bm64_bn32",
        "orbiq_dac_final_conv96_tanh_f32",
        "orbiq_enc_repack_oik_to_oki_f16",
        "orbiq_enc_pad_copy_1ch_f32",
        "orbiq_enc_conv1_to_64_k7_f32",
        "orbiq_enc_gemm_bm16_bn64",
        "orbiq_enc_gemm_bm64_bn64",
        "orbiq_enc_conv1d_k7_bm16_bn64",
        "orbiq_enc_conv1d_k7_bm64_bn64",
        "orbiq_enc_rvq_in_proj_f32",
        "orbiq_enc_rvq_argmin_f32",
        "orbiq_enc_rvq_out_proj_sub_f32",
    };

    int ok_cnt = 0, max_loc = 0, max_regs = 0;
    for (const char* name : kDacKernels) {
        const KernelAttributes* attr = reg.get_attributes(name);
        if (!attr) {
            check(false, "Missing DAC kernel in PtxKernelRegistry", name);
            continue;
        }
        max_loc  = std::max(max_loc, attr->local_bytes);
        max_regs = std::max(max_regs, attr->num_regs);
        if (attr->local_bytes == 0) {
            ++ok_cnt;
        } else {
            check(false, "DAC kernel non-zero local_bytes spill",
                  std::string(name) + " loc=" + std::to_string(attr->local_bytes));
        }
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg), "%d/28 kernels loc=0 B (max_regs=%d, max_loc=%d)", ok_cnt, max_regs, max_loc);
    check(ok_cnt == 28 && max_loc == 0, "All 28 DAC kernels loc == 0 B", msg);
}

struct PyTorchDacGolden {
    uint32_t             T_frames  = 0u;
    uint32_t             n_samples = 0u;
    uint32_t             sr        = 0u;
    std::vector<int32_t> codes_tx10;
    std::vector<float>   pcm_ref;
};

bool load_pytorch_dac_golden(const std::string& path, PyTorchDacGolden& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char magic[8]{};
    uint32_t hdr[6]{};
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || std::memcmp(magic, "VOXGDAC1", 8) != 0) return false;

    const uint32_t T = hdr[0], C_cb = hdr[1], D_lat = hdr[2], T_up = hdr[3], n_samp = hdr[4], sr = hdr[5];
    if (T == 0u || C_cb != 10u || D_lat != 1024u || T_up != 4u * T || n_samp != T * 2048u || sr != 44100u) {
        return false;
    }

    out.T_frames  = T;
    out.n_samples = n_samp;
    out.sr        = sr;
    out.codes_tx10.resize(static_cast<size_t>(T) * 10u);
    ifs.read(reinterpret_cast<char*>(out.codes_tx10.data()),
             static_cast<std::streamsize>(out.codes_tx10.size() * sizeof(int32_t)));

    // Skip intermediate z_rvq [T, 1024], z_post [T, 1024], z_up [4*T, 1024]
    const std::streamoff skip_bytes = static_cast<std::streamoff>(
        (static_cast<size_t>(T) * 1024u * 2u + static_cast<size_t>(T_up) * 1024u) * sizeof(float));
    ifs.seekg(skip_bytes, std::ios::cur);

    out.pcm_ref.resize(n_samp);
    ifs.read(reinterpret_cast<char*>(out.pcm_ref.data()),
             static_cast<std::streamsize>(n_samp * sizeof(float)));
    return ifs.good();
}

struct PyTorchDacEncGolden {
    uint32_t             n_samples = 0u;
    uint32_t             T_frames  = 0u;
    std::vector<float>   pcm_44k;
    std::vector<int32_t> codes_tx10;
    std::vector<float>   rec_pcm;
};

bool load_pytorch_dac_enc_golden(const std::string& path, PyTorchDacEncGolden& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char magic[8]{};
    uint32_t hdr[6]{};
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || std::memcmp(magic, "VOXGENC1", 8) != 0) return false;
    const uint32_t n_samp = hdr[0], T = hdr[1], T_enc = hdr[2], n_q = hdr[3], D_lat = hdr[4], sr = hdr[5];
    if (n_samp == 0u || T == 0u || T_enc != 4u * T || n_q != 10u || D_lat != 1024u || sr != 44100u) {
        return false;
    }
    out.n_samples = n_samp;
    out.T_frames  = T;
    out.pcm_44k.resize(n_samp);
    out.codes_tx10.resize(static_cast<size_t>(T) * 10u);
    ifs.read(reinterpret_cast<char*>(out.pcm_44k.data()),
             static_cast<std::streamsize>(n_samp * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(out.codes_tx10.data()),
             static_cast<std::streamsize>(out.codes_tx10.size() * sizeof(int32_t)));
    // Skip intermediate z_enc [T_enc, 1024], z_down [T, 1024], z_pre [T, 1024]
    const std::streamoff skip_bytes = static_cast<std::streamoff>(
        (static_cast<size_t>(T_enc) + 2u * static_cast<size_t>(T)) * 1024u * sizeof(float));
    ifs.seekg(skip_bytes, std::ios::cur);
    out.rec_pcm.resize(static_cast<size_t>(T) * 2048u);
    ifs.read(reinterpret_cast<char*>(out.rec_pcm.data()),
             static_cast<std::streamsize>(out.rec_pcm.size() * sizeof(float)));
    return ifs.good();
}

// Writes a minimal valid ZIP_STORED PyTorch archive with 1 dummy FP32 tensor ("dummy.w")
// so TorchZipReader opens cleanly, alloc_fn succeeds, and Stage 1 tensor lookup fails mid-encode.
bool write_empty_torch_zip(const std::filesystem::path& path) {
    std::vector<uint8_t> pk;
    auto push_str = [&](std::string_view s) {
        pk.push_back(0x8Cu); // SHORT_BINUNICODE
        pk.push_back(static_cast<uint8_t>(s.size()));
        pk.insert(pk.end(), s.begin(), s.end());
    };
    auto push_global = [&](std::string_view mod, std::string_view name) {
        pk.push_back('c');
        pk.insert(pk.end(), mod.begin(), mod.end()); pk.push_back('\n');
        pk.insert(pk.end(), name.begin(), name.end()); pk.push_back('\n');
    };
    auto push_i32 = [&](int32_t v) {
        pk.push_back('J');
        const uint32_t u = static_cast<uint32_t>(v);
        pk.push_back(static_cast<uint8_t>(u & 0xFFu));
        pk.push_back(static_cast<uint8_t>((u >> 8u) & 0xFFu));
        pk.push_back(static_cast<uint8_t>((u >> 16u) & 0xFFu));
        pk.push_back(static_cast<uint8_t>((u >> 24u) & 0xFFu));
    };
    pk.push_back(0x80u); pk.push_back(2u); // PROTO 2
    pk.push_back('}');                     // EMPTY_DICT
    push_str("dummy.w");
    push_global("torch._utils", "_rebuild_tensor_v2");
    pk.push_back('(');
    pk.push_back('(');
    push_str("storage");
    push_global("torch", "FloatStorage");
    push_str("0");
    push_str("cpu");
    push_i32(1);
    pk.push_back('t');
    pk.push_back('Q'); // BINPERSID
    push_i32(0);
    pk.push_back('('); push_i32(1); pk.push_back('t'); // shape (1,)
    pk.push_back('('); push_i32(1); pk.push_back('t'); // strides (1,)
    pk.push_back(0x89u); // NEWFALSE
    pk.push_back('}');   // empty hooks
    pk.push_back('t');
    pk.push_back('R');   // REDUCE
    pk.push_back('s');   // SETITEM
    pk.push_back('.');   // STOP

    const std::vector<uint8_t> blob(4u, 0u);
    const std::pair<std::string, std::vector<uint8_t>> files[2] = {
        {"archive/data.pkl", pk},
        {"archive/data/0",   blob},
    };

    std::vector<uint8_t> z;
    auto push_u16 = [&](uint16_t v) { z.push_back(uint8_t(v & 0xFFu)); z.push_back(uint8_t(v >> 8u)); };
    auto push_u32 = [&](uint32_t v) {
        z.push_back(uint8_t(v & 0xFFu)); z.push_back(uint8_t((v >> 8u) & 0xFFu));
        z.push_back(uint8_t((v >> 16u) & 0xFFu)); z.push_back(uint8_t((v >> 24u) & 0xFFu));
    };
    uint32_t local_offs[2]{};
    for (int i = 0; i < 2; ++i) {
        local_offs[i] = static_cast<uint32_t>(z.size());
        const uint32_t sz = static_cast<uint32_t>(files[i].second.size());
        push_u32(0x04034B50u); push_u16(20u); push_u16(0u); push_u16(0u);
        push_u16(0u); push_u16(0u); push_u32(0u); push_u32(sz); push_u32(sz);
        push_u16(static_cast<uint16_t>(files[i].first.size())); push_u16(0u);
        z.insert(z.end(), files[i].first.begin(), files[i].first.end());
        z.insert(z.end(), files[i].second.begin(), files[i].second.end());
    }
    const uint32_t cd_off = static_cast<uint32_t>(z.size());
    for (int i = 0; i < 2; ++i) {
        const uint32_t sz = static_cast<uint32_t>(files[i].second.size());
        push_u32(0x02014B50u); push_u16(20u); push_u16(20u); push_u16(0u); push_u16(0u);
        push_u16(0u); push_u16(0u); push_u32(0u); push_u32(sz); push_u32(sz);
        push_u16(static_cast<uint16_t>(files[i].first.size())); push_u16(0u); push_u16(0u);
        push_u16(0u); push_u16(0u); push_u32(0u); push_u32(local_offs[i]);
        z.insert(z.end(), files[i].first.begin(), files[i].first.end());
    }
    const uint32_t cd_size = static_cast<uint32_t>(z.size()) - cd_off;
    push_u32(0x06054B50u); push_u16(0u); push_u16(0u); push_u16(2u); push_u16(2u);
    push_u32(cd_size); push_u32(cd_off); push_u16(0u);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(z.data()), static_cast<std::streamsize>(z.size()));
    return ofs.good();
}

} // namespace

int main() {
    std::printf("=== Orbiq Engine G2-DAC Live GPU Verification ===\n");
    CudaDriver drv;
    std::string err;
    if (drv.open(0, &err) != ORBIQ_OK) {
        std::fprintf(stderr, "FATAL: CudaDriver::open failed: %s\n", err.c_str());
        return 1;
    }
    const auto& info = drv.device_info();
    const auto telem = drv.query_telemetry();
    std::printf("GPU: %s (sm_%d%d, %.2f GiB VRAM, SM=%u MHz, temp=%u C)\n",
                info.name.c_str(), info.cc_major, info.cc_minor,
                static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                telem.sm_clock_mhz, telem.temp_c);

    PtxKernelRegistry reg;
    if (reg.load_all(drv, /*enforce_zero_local=*/true, &err) != ORBIQ_OK) {
        std::fprintf(stderr, "FATAL: PtxKernelRegistry::load_all failed: %s\n", err.c_str());
        return 1;
    }

    test_dac_zero_local_audit(reg);

    // -------------------------------------------------------------------------
    // TEST 1: Load real codec.pth via TorchZipReader (< 550 MiB decoder-only FP16)
    // -------------------------------------------------------------------------
    std::printf("\n--- [TEST 1] DacDecoder Load from Real codec.pth (< 550 MiB VRAM) ---\n");
    const std::string codec_path = "E:\\orbiq-moe-builds\\release_drama3_q2_fast\\codec.pth";
    TorchZipReader zip;
    if (zip.open(codec_path, &err) != ORBIQ_OK) {
        check(false, "TorchZipReader::open(codec.pth)", err);
        return 1;
    }
    check(zip.tensor_count() == 541u, "codec.pth tensor count == 541",
          "count=" + std::to_string(zip.tensor_count()));

    CausalDacCodec codec;
    if (codec.init(zip, drv, reg, 64u, &err) != ORBIQ_OK) {
        check(false, "CausalDacCodec::init(codec.pth)", err);
        return 1;
    }

    const double dec_mib = static_cast<double>(codec.resident_vram_bytes()) / (1024.0 * 1024.0);
    const double wt_mib  = static_cast<double>(codec.decoder().weight_vram_bytes()) / (1024.0 * 1024.0);
    char msg[200];
    std::snprintf(msg, sizeof(msg), "resident=%.2f MiB (weights=%.2f MiB, limit < 550 MiB)", dec_mib, wt_mib);
    check(codec.resident_vram_bytes() < 550ULL * 1024ULL * 1024ULL,
          "DacDecoder decoder-only FP16 VRAM < 550 MiB", msg);

    auto state_ptr = codec.create_stream_state(&err);
    if (!state_ptr) {
        check(false, "CausalDacCodec::create_stream_state", err);
        return 1;
    }
    const double state_mib = static_cast<double>(state_ptr->vram_bytes()) / (1024.0 * 1024.0);
    std::snprintf(msg, sizeof(msg), "state=%.2f MiB (~16.5 MiB)", state_mib);
    check(state_ptr->vram_bytes() >= 15ULL * 1024ULL * 1024ULL &&
          state_ptr->vram_bytes() <= 19ULL * 1024ULL * 1024ULL,
          "DacStreamState VRAM ~16.5 MiB", msg);

    // Moved-from RAII check on DacStreamState
    {
        DacStreamState s_a;
        const bool init_ok = (s_a.init(drv, &err) == ORBIQ_OK) && s_a.is_initialized() && (s_a.vram_bytes() > 0u);
        DacStreamState s_b(std::move(s_a));
        const bool mv_ok = !s_a.is_initialized() && (s_a.vram_bytes() == 0u) && (s_a.frame_pos() == 0u) &&
                           s_b.is_initialized() && (s_b.vram_bytes() == state_ptr->vram_bytes());
        check(init_ok && mv_ok, "DacStreamState move ctor clears moved-from RAII state");
    }

    // -------------------------------------------------------------------------
    // TEST 2: Strictly Causal Streaming (16-frame chunks on dac_stream) vs Offline (<= 1e-4)
    //         AND vs Offline PyTorch FP32 Reference (<= 1e-3)
    // -------------------------------------------------------------------------
    std::printf("\n--- [TEST 2] Strictly Causal Streaming (<= 1e-4) & PyTorch FP32 Parity (<= 1e-3) ---\n");
    PyTorchDacGolden golden;
    const std::string golden_path = "D:\\Work\\models\\s2pro_golden_dac_dec.bin";
    const bool have_golden = load_pytorch_dac_golden(golden_path, golden);
    check(have_golden, "Load PyTorch FP32 DAC golden binary", golden_path);
    if (!have_golden) return 1;

    const uint32_t T_frames = std::min<uint32_t>(golden.T_frames, 64u);
    const size_t   n_samp   = static_cast<size_t>(T_frames) * DacDecoder::kHopLength;

    // 2A: Single-shot offline decode
    std::vector<float> pcm_offline;
    if (codec.decoder().decode_chunk_to_host(golden.codes_tx10.data(), T_frames, nullptr, pcm_offline, nullptr, &err) != ORBIQ_OK) {
        check(false, "DacDecoder offline decode", err);
        return 1;
    }
    const float offline_ms = codec.decoder().last_kernel_ms();

    // 2B: Streaming 16-frame chunks on a dedicated async `dac_stream` using `IAudioCodec::decode_chunk_async`
    CudaStream dac_stream;
    if (dac_stream.create(drv, kCuStreamNonBlocking) != ORBIQ_OK) {
        check(false, "CudaStream::create(dac_stream)");
        return 1;
    }
    state_ptr->reset(dac_stream.handle());

    DeviceBuffer d_codes, d_pcm_chunk;
    d_codes.allocate(drv, 16u * 10u * sizeof(int32_t));
    d_pcm_chunk.allocate(drv, 16u * DacDecoder::kHopLength * sizeof(float));
    std::vector<float> pcm_stream_16(n_samp, 0.0f);

    for (uint32_t off = 0u; off < T_frames; off += 16u) {
        const uint32_t cf = std::min<uint32_t>(16u, T_frames - off);
        d_codes.copy_from_host_async(golden.codes_tx10.data() + static_cast<size_t>(off) * 10u,
                                     static_cast<size_t>(cf) * 10u * sizeof(int32_t),
                                     dac_stream.handle());
        if (codec.decode_chunk_async(d_codes.ptr(), cf, state_ptr.get(),
                                     d_pcm_chunk.ptr(), dac_stream.handle(), &err) != ORBIQ_OK) {
            check(false, "CausalDacCodec::decode_chunk_async(16 frames)", err);
            return 1;
        }
        d_pcm_chunk.copy_to_host_async(pcm_stream_16.data() + static_cast<size_t>(off) * DacDecoder::kHopLength,
                                       static_cast<size_t>(cf) * DacDecoder::kHopLength * sizeof(float),
                                       dac_stream.handle());
    }
    dac_stream.synchronize();

    // 2C: Uneven chunk streaming (1 + 3 + 5 + 7 + 16 + ... frames) to prove arbitrary chunk-boundary invariance
    state_ptr->reset(nullptr);
    std::vector<float> pcm_stream_uneven(n_samp, 0.0f);
    const uint32_t uneven_sizes[6] = {1u, 3u, 5u, 7u, 11u, 37u};
    uint32_t u_off = 0u;
    for (uint32_t s : uneven_sizes) {
        if (u_off >= T_frames) break;
        const uint32_t cf = std::min<uint32_t>(s, T_frames - u_off);
        std::vector<float> tmp_chunk;
        if (codec.decoder().decode_chunk_to_host(
                golden.codes_tx10.data() + static_cast<size_t>(u_off) * 10u,
                cf, dynamic_cast<DacStreamState*>(state_ptr.get()), tmp_chunk, nullptr, &err) != ORBIQ_OK) {
            check(false, "DacDecoder uneven streaming", err);
            return 1;
        }
        std::memcpy(pcm_stream_uneven.data() + static_cast<size_t>(u_off) * DacDecoder::kHopLength,
                    tmp_chunk.data(), tmp_chunk.size() * sizeof(float));
        u_off += cf;
    }

    const double err_stream16 = max_abs_diff(pcm_stream_16.data(), pcm_offline.data(), n_samp);
    const double err_uneven   = max_abs_diff(pcm_stream_uneven.data(), pcm_offline.data(), n_samp);
    const double err_pytorch  = max_abs_diff(pcm_offline.data(), golden.pcm_ref.data(), n_samp);
    const double cos_pytorch  = cosine_sim(pcm_offline.data(), golden.pcm_ref.data(), n_samp);

    std::snprintf(msg, sizeof(msg), "16-frame max_abs=%.2e, uneven max_abs=%.2e (<=1e-4)", err_stream16, err_uneven);
    check(err_stream16 <= 1e-4 && err_uneven <= 1e-4 && state_ptr->frame_pos() == T_frames,
          "Strictly causal streaming vs offline sample-exact (0 overlap/crossfade)", msg);

    std::snprintf(msg, sizeof(msg), "max_abs=%.2e (<=1e-3), cos=%.6f, offline_kernel=%.2f ms (%.1fx RT)",
                  err_pytorch, cos_pytorch, offline_ms,
                  (static_cast<double>(n_samp) / 44100.0 * 1000.0) / std::max<double>(offline_ms, 0.01));
    check(err_pytorch <= 1e-3 && cos_pytorch >= 0.9999,
          "DacDecoder FP16 vs PyTorch FP32 reference WAV", msg);

    // -------------------------------------------------------------------------
    // TEST 3: Transient DacEncoder + DacTransientAllocator RAII Borrow/Return
    //         Real user_vi_ref.wav + Synthetic Stereo 16 kHz Resample + Error Paths
    // -------------------------------------------------------------------------
    std::printf("\n--- [TEST 3] Transient DacEncoder + DacTransientAllocator (0 VRAM Leak) ---\n");
    drv.ctx_synchronize();
    uint64_t vram_free_before = 0ULL, vram_total = 0ULL;
    drv.mem_get_info(&vram_free_before, &vram_total);

    int n_begin = 0, n_end = 0, n_alloc = 0, n_free = 0;
    size_t peak_borrowed = 0u;
    bool force_alloc_fail = false;

    DacTransientAllocator talloc{};
    talloc.on_begin_fn = [&]() { ++n_begin; };
    talloc.on_end_fn   = [&]() { ++n_end; };
    talloc.alloc_fn    = [&](size_t bytes) -> DevicePtr {
        if (force_alloc_fail) return 0ULL;
        DevicePtr p = 0ULL;
        if (drv.mem_alloc(&p, bytes) != ORBIQ_OK) return 0ULL;
        ++n_alloc;
        peak_borrowed = std::max(peak_borrowed, bytes);
        return p;
    };
    talloc.free_fn = [&](DevicePtr p) {
        if (p != 0ULL) {
            ++n_free;
            (void)drv.mem_free(p);
        }
    };

    // 3A: Real Vietnamese voice reference WAV
    const std::string ref_wav_path = "D:\\Work\\speech-engine\\eval_out_v02\\user_vi_ref.wav";
    std::vector<float> vi_pcm;
    core::WavInfo vi_info{};
    if (core::WavIo::read_mono_44k1(ref_wav_path, vi_pcm, &vi_info, &err) != ORBIQ_OK) {
        check(false, "WavIo::read_mono_44k1(user_vi_ref.wav)", err);
        return 1;
    }
    std::vector<int32_t> vi_codes1, vi_codes2;
    uint32_t vi_frames1 = 0u, vi_frames2 = 0u;
    if (codec.encode_wav_transient(zip, &talloc, vi_pcm, vi_codes1, vi_frames1, nullptr, &err) != ORBIQ_OK) {
        check(false, "DacEncoder encode real user_vi_ref.wav (run 1)", err);
        return 1;
    }
    drv.ctx_synchronize();
    uint64_t vram_after_vi1 = 0ULL;
    drv.mem_get_info(&vram_after_vi1, &vram_total);

    if (codec.encode_wav_transient(zip, &talloc, vi_pcm, vi_codes2, vi_frames2, nullptr, &err) != ORBIQ_OK) {
        check(false, "DacEncoder encode real user_vi_ref.wav (run 2)", err);
        return 1;
    }
    drv.ctx_synchronize();
    uint64_t vram_after_vi2 = 0ULL;
    drv.mem_get_info(&vram_after_vi2, &vram_total);

    bool ranges_ok = (vi_frames1 > 0u && vi_frames1 == vi_frames2 &&
                      vi_codes1.size() == static_cast<size_t>(vi_frames1) * 10u &&
                      vi_codes1 == vi_codes2);
    for (uint32_t f = 0u; f < vi_frames1 && ranges_ok; ++f) {
        if (vi_codes1[f * 10u] < 0 || vi_codes1[f * 10u] >= 4096) ranges_ok = false;
        for (uint32_t q = 1u; q < 10u; ++q) {
            if (vi_codes1[f * 10u + q] < 0 || vi_codes1[f * 10u + q] >= 1024) ranges_ok = false;
        }
    }
    // Round-trip decode first 16 frames of user_vi_ref.wav to prove valid audible waveform
    std::vector<float> vi_recon;
    const uint32_t rt_frames = std::min<uint32_t>(vi_frames1, 16u);
    const bool rt_ok = (codec.decoder().decode_chunk_to_host(vi_codes1.data(), rt_frames, nullptr, vi_recon, nullptr, &err) == ORBIQ_OK) &&
                       (rms_f32(vi_recon.data(), vi_recon.size()) > 0.005);

    std::snprintf(msg, sizeof(msg),
                  "frames=%u (src=%uHz %uch), peak_trans=%.2f MiB, enc=%.2f ms, recon_rms=%.4f",
                  vi_frames1, vi_info.sample_rate, vi_info.channels,
                  static_cast<double>(peak_borrowed) / (1024.0 * 1024.0),
                  codec.encoder().last_kernel_ms(), rms_f32(vi_recon.data(), vi_recon.size()));
    check(ranges_ok && rt_ok && vram_after_vi1 == vram_free_before && vram_after_vi2 == vram_free_before,
          "DacEncoder real user_vi_ref.wav determinism, round-trip & 0 VRAM leak", msg);

    // 3B: Synthetic stereo 16 kHz WAV -> WavIo downmix & sinc resample to 44.1 kHz -> DacEncoder
    const std::vector<uint8_t> synth_wav = build_synthetic_stereo_16k_wav(16000u); // 1.0s stereo 16 kHz
    std::vector<float> synth_44k1;
    core::WavInfo synth_info{};
    const bool resamp_ok = (core::WavIo::read_mono_44k1(synth_wav, synth_44k1, &synth_info, &err) == ORBIQ_OK) &&
                           (synth_info.sample_rate == 16000u && synth_info.channels == 2u) &&
                           (synth_44k1.size() >= 44000u && synth_44k1.size() <= 44200u);
    std::vector<int32_t> synth_codes;
    uint32_t synth_frames = 0u;
    const bool enc_synth_ok = resamp_ok &&
        (codec.encode_wav_transient(zip, &talloc, synth_44k1, synth_codes, synth_frames, nullptr, &err) == ORBIQ_OK) &&
        (synth_frames == (synth_44k1.size() - 1u) / 2048u + 1u);
    drv.ctx_synchronize();
    uint64_t vram_after_synth = 0ULL;
    drv.mem_get_info(&vram_after_synth, &vram_total);
    std::snprintf(msg, sizeof(msg), "16kHz stereo -> %zu @ 44.1kHz -> %u frames, leak=%lld B",
                  synth_44k1.size(), synth_frames,
                  static_cast<long long>(vram_free_before) - static_cast<long long>(vram_after_synth));
    check(enc_synth_ok && vram_after_synth == vram_free_before,
          "Review Focus #3: stereo 16 kHz WAV resample + transient encode", msg);

    // 3C: Error Path 1 — deliberately rejected empty PCM input
    std::vector<int32_t> err_codes;
    uint32_t err_frames = 0u;
    std::string err_msg;
    const orbiq_status_t st_empty = codec.encode_wav_transient(
        zip, &talloc, std::span<const float>{}, err_codes, err_frames, nullptr, &err_msg);
    drv.ctx_synchronize();
    uint64_t vram_after_empty = 0ULL;
    drv.mem_get_info(&vram_after_empty, &vram_total);
    check(st_empty == ORBIQ_ERR_INVALID_ARG && vram_after_empty == vram_free_before,
          "Error path: empty PCM rejected cleanly with 0 VRAM leak", err_msg);

    // 3D: Error Path 2 — alloc_fn fails AFTER on_begin_fn (verifies RAII on_end_fn runs)
    force_alloc_fail = true;
    const orbiq_status_t st_oom = codec.encode_wav_transient(
        zip, &talloc, synth_44k1, err_codes, err_frames, nullptr, &err_msg);
    force_alloc_fail = false;
    drv.ctx_synchronize();
    uint64_t vram_after_oom = 0ULL;
    drv.mem_get_info(&vram_after_oom, &vram_total);
    check(st_oom == ORBIQ_ERR_OOM && vram_after_oom == vram_free_before,
          "Error path: transient alloc failure triggers RAII on_end_fn with 0 leak", err_msg);

    // 3E: Error Path 3 — mid-encode failure AFTER on_begin_fn AND alloc_fn BOTH succeeded
    {
        const std::filesystem::path tmp_empty = std::filesystem::temp_directory_path() / "orbiq_empty_dac_test.pth";
        struct TempUnlink {
            std::filesystem::path p;
            ~TempUnlink() { std::error_code ec; std::filesystem::remove(p, ec); }
        } cleanup{tmp_empty};

        TorchZipReader empty_zip;
        const bool opened_empty = write_empty_torch_zip(tmp_empty) && (empty_zip.open(tmp_empty.string(), &err) == ORBIQ_OK);
        const int a_before = n_alloc, f_before = n_free, b_before = n_begin, e_before = n_end;
        const orbiq_status_t st_mid = opened_empty
            ? codec.encode_wav_transient(empty_zip, &talloc, synth_44k1, err_codes, err_frames, nullptr, &err_msg)
            : ORBIQ_ERR_IO;
        empty_zip.close();
        drv.ctx_synchronize();
        uint64_t vram_after_mid = 0ULL;
        drv.mem_get_info(&vram_after_mid, &vram_total);
        check(opened_empty && st_mid == ORBIQ_ERR_NOT_FOUND &&
              (n_begin == b_before + 1) && (n_end == e_before + 1) &&
              (n_alloc == a_before + 1) && (n_free == f_before + 1) &&
              vram_after_mid == vram_free_before,
              "Error path: mid-encode missing tensor triggers RAII free_fn + on_end_fn with 0 leak", err_msg);
    }

    // 3F: PyTorch FP32 DacEncoder Golden Parity (D:\Work\models\s2pro_golden_dac_enc.bin)
    {
        PyTorchDacEncGolden enc_golden;
        const std::string enc_golden_path = "D:\\Work\\models\\s2pro_golden_dac_enc.bin";
        if (load_pytorch_dac_enc_golden(enc_golden_path, enc_golden)) {
            std::vector<int32_t> enc_codes;
            uint32_t enc_frames = 0u;
            const orbiq_status_t st_eg = codec.encode_wav_transient(
                zip, &talloc, enc_golden.pcm_44k, enc_codes, enc_frames, nullptr, &err);
            drv.ctx_synchronize();
            uint64_t vram_after_eg = 0ULL;
            drv.mem_get_info(&vram_after_eg, &vram_total);

            size_t cb0_match = 0u, all_match = 0u;
            if (st_eg == ORBIQ_OK && enc_frames == enc_golden.T_frames) {
                for (uint32_t f = 0u; f < enc_frames; ++f) {
                    if (enc_codes[f * 10u] == enc_golden.codes_tx10[f * 10u]) ++cb0_match;
                    for (uint32_t q = 0u; q < 10u; ++q) {
                        if (enc_codes[f * 10u + q] == enc_golden.codes_tx10[f * 10u + q]) ++all_match;
                    }
                }
            }
            const double cb0_pct = (enc_frames > 0u) ? (100.0 * static_cast<double>(cb0_match) / enc_frames) : 0.0;
            const double all_pct = (enc_frames > 0u) ? (100.0 * static_cast<double>(all_match) / (enc_frames * 10u)) : 0.0;
            std::vector<float> rt_pcm;
            const bool rt_dec_ok = (st_eg == ORBIQ_OK) &&
                (codec.decoder().decode_chunk_to_host(enc_codes.data(), enc_frames, nullptr, rt_pcm, nullptr, &err) == ORBIQ_OK);
            const double rt_cos = rt_dec_ok ? cosine_sim(rt_pcm.data(), enc_golden.rec_pcm.data(), enc_golden.rec_pcm.size()) : 0.0;
            std::snprintf(msg, sizeof(msg),
                          "T=%u, cb0_exact=%.1f%%, all_10cb=%.1f%%, roundtrip_vs_pt_cos=%.4f, leak=%lld B",
                          enc_frames, cb0_pct, all_pct, rt_cos,
                          static_cast<long long>(vram_free_before) - static_cast<long long>(vram_after_eg));
            check(st_eg == ORBIQ_OK && enc_frames == enc_golden.T_frames &&
                  cb0_pct >= 90.0 && rt_cos >= 0.90 && vram_after_eg == vram_free_before,
                  "DacEncoder FP16 vs PyTorch FP32 reference (s2pro_golden_dac_enc.bin)", msg);
        }
    }

    // Final balanced hook & VRAM baseline check
    drv.ctx_synchronize();
    uint64_t vram_final = 0ULL;
    drv.mem_get_info(&vram_final, &vram_total);
    std::snprintf(msg, sizeof(msg),
                  "begin=%d end=%d alloc=%d free=%d | vram_before=%.2f MiB vram_after=%.2f MiB",
                  n_begin, n_end, n_alloc, n_free,
                  static_cast<double>(vram_free_before) / (1024.0 * 1024.0),
                  static_cast<double>(vram_final) / (1024.0 * 1024.0));
    check(n_begin == n_end && n_alloc == n_free && n_begin >= 5 && n_alloc >= 4 &&
          vram_final == vram_free_before,
          "DacTransientAllocator balanced hooks (alloc==free, begin==end) & 0 B VRAM leak", msg);

    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAIL: test_dac_gpu (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("\nPASS: test_dac_gpu (G2-DAC green: 28/28 loc=0 B, <550 MiB, streaming <=1e-4, PyTorch <=1e-3, 0 B leak)\n");
    return 0;
}
