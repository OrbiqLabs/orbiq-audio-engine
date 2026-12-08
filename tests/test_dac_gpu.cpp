#include "audio/dac_decoder.h"
#include "audio/dac_encoder.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ptx_registry.h"
#include "core/wav_io.h"
#include "format/torch_zip_reader.h"
#include "tests/common/synthetic_fixtures.h"
#include "tests/common/test_env.h"
#include "tests/common/test_harness.h"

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
    const std::streamoff skip_bytes = static_cast<std::streamoff>(
        (static_cast<size_t>(T_enc) + 2u * static_cast<size_t>(T)) * 1024u * sizeof(float));
    ifs.seekg(skip_bytes, std::ios::cur);
    out.rec_pcm.resize(static_cast<size_t>(T) * 2048u);
    ifs.read(reinterpret_cast<char*>(out.rec_pcm.data()),
             static_cast<std::streamsize>(out.rec_pcm.size() * sizeof(float)));
    return ifs.good();
}

} // namespace

ORBIQ_TEST(DacGpu, ZeroLocalSpillAndCodecPipeline) {
    CudaDriver drv;
    std::string err;
    REQUIRE_EQ(drv.open(0, &err), ORBIQ_OK);

    PtxKernelRegistry reg;
    REQUIRE_EQ(reg.load_all(drv, /*enforce_zero_local=*/true, &err), ORBIQ_OK);

    // Audit all 34 DAC kernels (FP16 + INT8) for loc == 0 B
    static constexpr const char* kDacKernels[34] = {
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
        "orbiq_dac_gemm_i8_bm16_bn64",
        "orbiq_dac_gemm_i8_bm64_bn64",
        "orbiq_dac_gemm_i8_bm64_bn32",
        "orbiq_dac_conv1d_k7_bm16_bn64",
        "orbiq_dac_conv1d_k7_bm64_bn64",
        "orbiq_dac_conv1d_k7_bm64_bn32",
        "orbiq_dac_conv1d_k7_i8_bm16_bn64",
        "orbiq_dac_conv1d_k7_i8_bm64_bn64",
        "orbiq_dac_conv1d_k7_i8_bm64_bn32",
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
    for (const char* name : kDacKernels) {
        const KernelAttributes* attr = reg.get_attributes(name);
        REQUIRE_TRUE(attr != nullptr);
        EXPECT_EQ(attr->local_bytes, 0);
    }

    const auto env = test::resolve_test_env();
    const std::string codec_path = test::resolve_model_file(env, "codec.pth");
    if (codec_path.empty()) {
        TEST_SKIP("ORBIQ_TEST_MODEL_DIR is not set; skipping real codec.pth DAC GPU checks");
    }

    TorchZipReader zip;
    REQUIRE_EQ(zip.open(codec_path, &err), ORBIQ_OK);
    EXPECT_EQ(zip.tensor_count(), 541u);

    CausalDacCodec codec;
    REQUIRE_EQ(codec.init(zip, drv, reg, 64u, &err), ORBIQ_OK);
    auto state_ptr = codec.create_stream_state(&err);
    REQUIRE_TRUE(state_ptr != nullptr);
    EXPECT_GE(state_ptr->vram_bytes(), 15ULL * 1024ULL * 1024ULL);
    EXPECT_LE(state_ptr->vram_bytes(), 19ULL * 1024ULL * 1024ULL);

    // Phase 3 VRAM lock: INT8 DAC weights + 16-frame work slab + stream state <= 310 MiB
    const uint64_t total_dac_vram = codec.resident_vram_bytes() + state_ptr->vram_bytes();
    std::printf("[DAC INT8 VRAM] weights=%.2f MiB resident=%.2f MiB stream_state=%.2f MiB total=%.2f MiB\n",
                static_cast<double>(codec.decoder().weight_vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(codec.resident_vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(state_ptr->vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(total_dac_vram) / (1024.0 * 1024.0));
    EXPECT_LE(codec.decoder().weight_vram_bytes(), 185ULL * 1024ULL * 1024ULL);
    EXPECT_LE(codec.resident_vram_bytes(), 250ULL * 1024ULL * 1024ULL);
    EXPECT_LE(total_dac_vram, 310ULL * 1024ULL * 1024ULL);

    // Moved-from RAII check on DacStreamState
    {
        DacStreamState s_a;
        REQUIRE_EQ(s_a.init(drv, &err), ORBIQ_OK);
        DacStreamState s_b(std::move(s_a));
        EXPECT_FALSE(s_a.is_initialized());
        EXPECT_EQ(s_a.vram_bytes(), 0u);
        EXPECT_TRUE(s_b.is_initialized());
        EXPECT_EQ(s_b.vram_bytes(), state_ptr->vram_bytes());
    }

    // -------------------------------------------------------------------------
    // Transient DacEncoder checks: > 30s rejection, synthetic stereo 16 kHz, error paths, 0 leak
    // -------------------------------------------------------------------------
    drv.ctx_synchronize();
    const uint64_t live_before = drv.live_alloc_bytes();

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

    // > 30s rejection check (31 seconds @ 44.1 kHz -> ORBIQ_ERR_INVALID_ARG, 0 allocs)
    {
        std::vector<float> too_long(31u * 44100u, 0.0f);
        std::vector<int32_t> codes;
        uint32_t frames = 0u;
        const int a0 = n_alloc;
        EXPECT_EQ(codec.encode_wav_transient(zip, &talloc, too_long, codes, frames, nullptr, &err),
                  ORBIQ_ERR_INVALID_ARG);
        EXPECT_EQ(n_alloc, a0);
    }

    // Short 1-frame PCM exercises dedicated >= 16 MiB d_raw_stage without work-slab overflow
    {
        std::vector<float> one_frame(2048u);
        for (size_t i = 0; i < one_frame.size(); ++i) {
            one_frame[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
        }
        std::vector<int32_t> c1, c2;
        uint32_t f1 = 0u, f2 = 0u;
        REQUIRE_EQ(codec.encode_wav_transient(zip, &talloc, one_frame, c1, f1, nullptr, &err), ORBIQ_OK);
        REQUIRE_EQ(codec.encode_wav_transient(zip, &talloc, one_frame, c2, f2, nullptr, &err), ORBIQ_OK);
        EXPECT_EQ(f1, 1u);
        EXPECT_EQ(c1, c2);
        // Transient slab must include dedicated 16 MiB raw stage + 40 MiB weight slab + 3*6 MiB work >= 74 MiB
        EXPECT_GE(codec.encoder().last_transient_peak_bytes(), 74ULL * 1024ULL * 1024ULL);
    }

    // Synthetic stereo 16 kHz WAV -> WavIo downmix & Kaiser resample -> DacEncoder
    std::vector<float> synth_44k1;
    {
        std::vector<float> mono16(16000u);
        for (size_t i = 0; i < mono16.size(); ++i) {
            const double t = static_cast<double>(i) / 16000.0;
            mono16[i] = static_cast<float>(0.35 * std::sin(6.283185307 * 220.0 * t));
        }
        test::SyntheticWavSpec spec{};
        spec.sample_rate = 16000u;
        spec.channels = 2u;
        const auto synth_wav = test::build_synthetic_wav(mono16, spec);
        core::WavInfo synth_info{};
        REQUIRE_EQ(core::WavIo::read_mono_44k1(synth_wav, synth_44k1, &synth_info, &err), ORBIQ_OK);
        EXPECT_EQ(synth_info.sample_rate, 16000u);
        EXPECT_EQ(synth_info.channels, 2u);
        std::vector<int32_t> synth_codes;
        uint32_t synth_frames = 0u;
        REQUIRE_EQ(codec.encode_wav_transient(zip, &talloc, synth_44k1, synth_codes, synth_frames, nullptr, &err),
                   ORBIQ_OK);
        EXPECT_EQ(synth_frames, static_cast<uint32_t>((synth_44k1.size() - 1u) / 2048u + 1u));
    }

    // Real voice reference WAV (if ORBIQ_TEST_SAMPLES_DIR is set)
    const std::string ref_wav_path = test::resolve_sample_file(env, "user_vi_ref.wav");
    if (!ref_wav_path.empty()) {
        std::vector<float> vi_pcm;
        core::WavInfo vi_info{};
        REQUIRE_EQ(core::WavIo::read_mono_44k1(ref_wav_path, vi_pcm, &vi_info, &err), ORBIQ_OK);
        std::vector<int32_t> vi_codes1, vi_codes2;
        uint32_t vi_frames1 = 0u, vi_frames2 = 0u;
        REQUIRE_EQ(codec.encode_wav_transient(zip, &talloc, vi_pcm, vi_codes1, vi_frames1, nullptr, &err), ORBIQ_OK);
        REQUIRE_EQ(codec.encode_wav_transient(zip, &talloc, vi_pcm, vi_codes2, vi_frames2, nullptr, &err), ORBIQ_OK);
        EXPECT_EQ(vi_frames1, vi_frames2);
        EXPECT_EQ(vi_codes1, vi_codes2);
        std::vector<float> vi_recon;
        const uint32_t rt_frames = std::min<uint32_t>(vi_frames1, 16u);
        REQUIRE_EQ(codec.decoder().decode_chunk_to_host(vi_codes1.data(), rt_frames, nullptr, vi_recon, nullptr, &err),
                   ORBIQ_OK);
        EXPECT_GT(rms_f32(vi_recon.data(), vi_recon.size()), 0.005);
    }

    // Error paths: empty PCM, alloc failure, mid-encode missing tensor
    {
        std::vector<int32_t> err_codes;
        uint32_t err_frames = 0u;
        EXPECT_EQ(codec.encode_wav_transient(zip, &talloc, std::span<const float>{}, err_codes, err_frames, nullptr, &err),
                  ORBIQ_ERR_INVALID_ARG);

        force_alloc_fail = true;
        EXPECT_EQ(codec.encode_wav_transient(zip, &talloc, synth_44k1, err_codes, err_frames, nullptr, &err),
                  ORBIQ_ERR_OOM);
        force_alloc_fail = false;

        test::TempDir tmp("dac_empty_zip");
        test::SyntheticTorchZipBuilder zb;
        zb.add_f32("dummy.w", {1}, 0.0f);
        const std::string empty_zip_path = tmp.file("empty.pth");
        REQUIRE_TRUE(zb.write_to_file(empty_zip_path));
        TorchZipReader empty_zip;
        REQUIRE_EQ(empty_zip.open(empty_zip_path, &err), ORBIQ_OK);
        const int a_before = n_alloc, f_before = n_free, b_before = n_begin, e_before = n_end;
        EXPECT_EQ(codec.encode_wav_transient(empty_zip, &talloc, synth_44k1, err_codes, err_frames, nullptr, &err),
                  ORBIQ_ERR_NOT_FOUND);
        EXPECT_EQ(n_begin, b_before + 1);
        EXPECT_EQ(n_end, e_before + 1);
        EXPECT_EQ(n_alloc, a_before + 1);
        EXPECT_EQ(n_free, f_before + 1);
    }

    // Verify transient encoder zero-leak invariants BEFORE optional golden TEST_SKIP
    drv.ctx_synchronize();
    EXPECT_EQ(n_begin, n_end);
    EXPECT_EQ(n_alloc, n_free);
    EXPECT_EQ(drv.live_alloc_bytes(), live_before);

    // PyTorch FP32 Golden Decoder + Encoder Parity (explicit TEST_SKIP if neither golden binary exists)
    const std::string dec_golden_path = test::resolve_golden_file(env, "s2pro_golden_dac_dec.bin");
    const std::string enc_golden_path = test::resolve_golden_file(env, "s2pro_golden_dac_enc.bin");
    if (dec_golden_path.empty() && enc_golden_path.empty()) {
        TEST_SKIP("ORBIQ_TEST_GOLDEN_DIR not set or golden binaries missing; skipping PyTorch DAC golden parity");
    }

    auto verify_decoder_streaming_and_golden = [&](const std::vector<int32_t>& codes_tx10,
                                                   uint32_t total_frames,
                                                   const std::vector<float>& pcm_ref,
                                                   double max_abs_tol) {
        const uint32_t T_frames = std::min<uint32_t>(total_frames, 64u);
        const size_t   n_samp   = static_cast<size_t>(T_frames) * DacDecoder::kHopLength;

        std::vector<float> pcm_offline;
        REQUIRE_EQ(codec.decoder().decode_chunk_to_host(
                       codes_tx10.data(), T_frames, nullptr, pcm_offline, nullptr, &err),
                   ORBIQ_OK);

        CudaStream dac_stream;
        REQUIRE_EQ(dac_stream.create(drv, kCuStreamNonBlocking), ORBIQ_OK);
        state_ptr->reset(dac_stream.handle());

        DeviceBuffer d_codes, d_pcm_chunk;
        REQUIRE_EQ(d_codes.allocate(drv, 16u * 10u * sizeof(int32_t)), ORBIQ_OK);
        REQUIRE_EQ(d_pcm_chunk.allocate(drv, 16u * DacDecoder::kHopLength * sizeof(float)), ORBIQ_OK);
        std::vector<float> pcm_stream_16(n_samp, 0.0f);

        for (uint32_t off = 0u; off < T_frames; off += 16u) {
            const uint32_t cf = std::min<uint32_t>(16u, T_frames - off);
            REQUIRE_EQ(d_codes.copy_from_host_async(
                           codes_tx10.data() + static_cast<size_t>(off) * 10u,
                           static_cast<size_t>(cf) * 10u * sizeof(int32_t),
                           dac_stream.handle()),
                       ORBIQ_OK);
            REQUIRE_EQ(codec.decode_chunk_async(
                           d_codes.ptr(), cf, state_ptr.get(),
                           d_pcm_chunk.ptr(), dac_stream.handle(), &err),
                       ORBIQ_OK);
            REQUIRE_EQ(d_pcm_chunk.copy_to_host_async(
                           pcm_stream_16.data() + static_cast<size_t>(off) * DacDecoder::kHopLength,
                           static_cast<size_t>(cf) * DacDecoder::kHopLength * sizeof(float),
                           dac_stream.handle()),
                       ORBIQ_OK);
        }
        REQUIRE_EQ(dac_stream.synchronize(), ORBIQ_OK);

        state_ptr->reset(nullptr);
        std::vector<float> pcm_stream_uneven(n_samp, 0.0f);
        const uint32_t uneven_sizes[6] = {1u, 3u, 5u, 7u, 11u, 37u};
        uint32_t u_off = 0u;
        for (uint32_t s : uneven_sizes) {
            if (u_off >= T_frames) break;
            const uint32_t cf = std::min<uint32_t>(s, T_frames - u_off);
            std::vector<float> tmp_chunk;
            REQUIRE_EQ(codec.decoder().decode_chunk_to_host(
                           codes_tx10.data() + static_cast<size_t>(u_off) * 10u,
                           cf, dynamic_cast<DacStreamState*>(state_ptr.get()), tmp_chunk, nullptr, &err),
                       ORBIQ_OK);
            std::memcpy(pcm_stream_uneven.data() + static_cast<size_t>(u_off) * DacDecoder::kHopLength,
                        tmp_chunk.data(), tmp_chunk.size() * sizeof(float));
            u_off += cf;
        }

        // Multi-chunk (> 16 frames) single decode_chunk_async call must internally loop in <= 16-frame
        // causal slices and match offline & 16-frame streaming identically.
        EXPECT_EQ(state_ptr->frame_pos(), T_frames);
        if (T_frames > 16u) {
            const uint32_t multi_n = std::min<uint32_t>(T_frames, 37u);
            const size_t   multi_samp = static_cast<size_t>(multi_n) * DacDecoder::kHopLength;
            state_ptr->reset(dac_stream.handle());
            DeviceBuffer d_mc_codes, d_mc_pcm;
            REQUIRE_EQ(d_mc_codes.allocate(drv, static_cast<size_t>(multi_n) * 10u * sizeof(int32_t)), ORBIQ_OK);
            REQUIRE_EQ(d_mc_pcm.allocate(drv, multi_samp * sizeof(float)), ORBIQ_OK);
            REQUIRE_EQ(d_mc_codes.copy_from_host_async(
                           codes_tx10.data(), static_cast<size_t>(multi_n) * 10u * sizeof(int32_t),
                           dac_stream.handle()),
                       ORBIQ_OK);
            REQUIRE_EQ(codec.decode_chunk_async(
                           d_mc_codes.ptr(), multi_n, state_ptr.get(),
                           d_mc_pcm.ptr(), dac_stream.handle(), &err),
                       ORBIQ_OK);
            std::vector<float> pcm_multi_async(multi_samp, 0.0f);
            REQUIRE_EQ(d_mc_pcm.copy_to_host_async(
                           pcm_multi_async.data(), multi_samp * sizeof(float), dac_stream.handle()),
                       ORBIQ_OK);
            REQUIRE_EQ(dac_stream.synchronize(), ORBIQ_OK);
            EXPECT_EQ(state_ptr->frame_pos(), multi_n);
            EXPECT_LE(max_abs_diff(pcm_multi_async.data(), pcm_offline.data(), multi_samp), 1e-4);
        }

        const double dec_cos = cosine_sim(pcm_offline.data(), pcm_ref.data(), n_samp);
        const double dec_max = max_abs_diff(pcm_offline.data(), pcm_ref.data(), n_samp);
        std::printf("[DAC INT8 golden] frames=%u cos=%.6f max_abs=%.6f\n", T_frames, dec_cos, dec_max);
        EXPECT_LE(max_abs_diff(pcm_stream_16.data(), pcm_offline.data(), n_samp), 1e-4);
        EXPECT_LE(max_abs_diff(pcm_stream_uneven.data(), pcm_offline.data(), n_samp), 1e-4);
        EXPECT_LE(dec_max, max_abs_tol);
        EXPECT_GE(dec_cos, 0.9990);
    };

    if (!dec_golden_path.empty()) {
        PyTorchDacGolden golden;
        REQUIRE_TRUE(load_pytorch_dac_golden(dec_golden_path, golden));
        verify_decoder_streaming_and_golden(golden.codes_tx10, golden.T_frames, golden.pcm_ref, 5e-2);
    }

    if (!enc_golden_path.empty()) {
        PyTorchDacEncGolden enc_golden;
        REQUIRE_TRUE(load_pytorch_dac_enc_golden(enc_golden_path, enc_golden));
        // Also verify DacDecoder causal streaming + PyTorch FP32 parity on enc_golden.codes_tx10 -> rec_pcm
        if (dec_golden_path.empty()) {
            verify_decoder_streaming_and_golden(enc_golden.codes_tx10, enc_golden.T_frames, enc_golden.rec_pcm, 5e-2);
        }

        std::vector<int32_t> enc_codes;
        uint32_t enc_frames = 0u;
        REQUIRE_EQ(codec.encode_wav_transient(zip, &talloc, enc_golden.pcm_44k, enc_codes, enc_frames, nullptr, &err),
                   ORBIQ_OK);
        EXPECT_EQ(enc_frames, enc_golden.T_frames);

        size_t cb0_match = 0u;
        for (uint32_t f = 0u; f < enc_frames; ++f) {
            if (enc_codes[f * 10u] == enc_golden.codes_tx10[f * 10u]) ++cb0_match;
        }
        const double cb0_pct = 100.0 * static_cast<double>(cb0_match) / static_cast<double>(enc_frames);
        std::vector<float> rt_pcm;
        REQUIRE_EQ(codec.decoder().decode_chunk_to_host(enc_codes.data(), enc_frames, nullptr, rt_pcm, nullptr, &err),
                   ORBIQ_OK);
        const double rt_cos = cosine_sim(rt_pcm.data(), enc_golden.rec_pcm.data(), enc_golden.rec_pcm.size());
        EXPECT_GE(cb0_pct, 90.0);
        EXPECT_GE(rt_cos, 0.90);
    }

    drv.ctx_synchronize();
    EXPECT_EQ(n_begin, n_end);
    EXPECT_EQ(n_alloc, n_free);
    EXPECT_EQ(drv.live_alloc_bytes(), live_before);
}

ORBIQ_TEST_MAIN("test_dac_gpu")
