#include "audio/dac_encoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace orbiq::audio {

// =============================================================================
// DacEncoder
// =============================================================================

void DacEncoder::reset() noexcept {
    ev_start_.destroy();
    ev_stop_.destroy();
    driver_ = nullptr;
    ready_  = false;

    fn_repack_oik_        = nullptr;
    fn_pad_copy_1ch_      = nullptr;
    fn_pad_copy_          = nullptr;
    fn_snake_pad_         = nullptr;
    fn_snake_             = nullptr;
    fn_conv1_to_64_k7_    = nullptr;
    fn_dwconv_k7_         = nullptr;
    fn_layernorm_         = nullptr;
    fn_gelu_              = nullptr;
    fn_rmsnorm_           = nullptr;
    fn_rope_kv_           = nullptr;
    fn_window_attn_       = nullptr;
    fn_swiglu_            = nullptr;
    fn_gemm_bm16_bn64_    = nullptr;
    fn_gemm_bm64_bn64_    = nullptr;
    fn_conv_k7_bm16_bn64_ = nullptr;
    fn_conv_k7_bm64_bn64_ = nullptr;
    fn_rvq_in_proj_       = nullptr;
    fn_rvq_argmin_        = nullptr;
    fn_rvq_out_proj_sub_  = nullptr;

    last_kernel_ms_            = 0.0f;
    last_transient_peak_bytes_ = 0u;
}

orbiq_status_t DacEncoder::init(
    const cuda::CudaDriver&        driver,
    const cuda::PtxKernelRegistry& registry,
    std::string*                   err_out
) {
    reset();
    if (!driver.is_open()) {
        detail::set_err(err_out, "DacEncoder::init: CudaDriver not open");
        return ORBIQ_ERR_INVALID_ARG;
    }

    auto req = [&](const char* sym, cuda::FunctionHandle& dst) -> bool {
        dst = registry.get_func(sym);
        if (!dst) {
            detail::set_err(err_out, std::string("Missing DAC encoder kernel: ") + sym);
            return false;
        }
        return true;
    };
    if (!req("orbiq_enc_repack_oik_to_oki_f16", fn_repack_oik_) ||
        !req("orbiq_enc_pad_copy_1ch_f32",      fn_pad_copy_1ch_) ||
        !req("orbiq_dac_pad_copy_f32",          fn_pad_copy_) ||
        !req("orbiq_dac_snake_pad_f32",         fn_snake_pad_) ||
        !req("orbiq_dac_snake_f32",             fn_snake_) ||
        !req("orbiq_enc_conv1_to_64_k7_f32",    fn_conv1_to_64_k7_) ||
        !req("orbiq_dac_dwconv_k7_f32",         fn_dwconv_k7_) ||
        !req("orbiq_dac_layernorm_f32",         fn_layernorm_) ||
        !req("orbiq_dac_gelu_f32",              fn_gelu_) ||
        !req("orbiq_dac_rmsnorm_f32",           fn_rmsnorm_) ||
        !req("orbiq_dac_rope_kv_cache_f32",     fn_rope_kv_) ||
        !req("orbiq_dac_window_attn_f32",       fn_window_attn_) ||
        !req("orbiq_dac_swiglu_f32",            fn_swiglu_) ||
        !req("orbiq_enc_gemm_bm16_bn64",        fn_gemm_bm16_bn64_) ||
        !req("orbiq_enc_gemm_bm64_bn64",        fn_gemm_bm64_bn64_) ||
        !req("orbiq_enc_conv1d_k7_bm16_bn64",   fn_conv_k7_bm16_bn64_) ||
        !req("orbiq_enc_conv1d_k7_bm64_bn64",   fn_conv_k7_bm64_bn64_) ||
        !req("orbiq_enc_rvq_in_proj_f32",       fn_rvq_in_proj_) ||
        !req("orbiq_enc_rvq_argmin_f32",        fn_rvq_argmin_) ||
        !req("orbiq_enc_rvq_out_proj_sub_f32",  fn_rvq_out_proj_sub_)) {
        reset();
        return ORBIQ_ERR_NOT_FOUND;
    }

    orbiq_status_t st = ev_start_.create(driver, cuda::kCuEventDefault);
    if (st == ORBIQ_OK) st = ev_stop_.create(driver, cuda::kCuEventDefault);
    if (st != ORBIQ_OK) {
        detail::set_err(err_out, "DacEncoder::init: failed creating timing events");
        reset();
        return st;
    }

    driver_ = &driver;
    ready_  = true;
    return ORBIQ_OK;
}

orbiq_status_t DacEncoder::launch_gemm(
    const cuda::CudaDriver& driver,
    cuda::DevicePtr a_dev, cuda::DevicePtr b_dev, cuda::DevicePtr bias_dev, cuda::DevicePtr gamma_dev,
    cuda::DevicePtr res_dev, cuda::DevicePtr c_dev,
    uint32_t M, uint32_t N, uint32_t K, uint32_t lda, cuda::StreamHandle stream
) const {
    cuda::FunctionHandle fn = (M <= 16u) ? fn_gemm_bm16_bn64_ : fn_gemm_bm64_bn64_;
    uint32_t bm = (M <= 16u) ? 16u : 64u, bn = 64u, threads = (M <= 16u) ? 128u : 256u;
    void* args[10] = { &a_dev, &b_dev, &bias_dev, &gamma_dev, &res_dev, &c_dev, &M, &N, &K, &lda };
    return driver.launch_kernel(fn, (N + bn - 1u) / bn, (M + bm - 1u) / bm, 1u,
                                threads, 1u, 1u, 0u, stream, args);
}

orbiq_status_t DacEncoder::launch_conv_k7(
    const cuda::CudaDriver& driver,
    cuda::DevicePtr a_padded_dev, cuda::DevicePtr w_ckc_dev, cuda::DevicePtr bias_dev, cuda::DevicePtr c_dev,
    uint32_t T, uint32_t C_in, uint32_t C_out, uint32_t dilation, cuda::StreamHandle stream
) const {
    cuda::FunctionHandle fn = (T <= 16u) ? fn_conv_k7_bm16_bn64_ : fn_conv_k7_bm64_bn64_;
    uint32_t bm = (T <= 16u) ? 16u : 64u, bn = 64u, threads = (T <= 16u) ? 128u : 256u;
    void* args[8] = { &a_padded_dev, &w_ckc_dev, &bias_dev, &c_dev, &T, &C_in, &C_out, &dilation };
    return driver.launch_kernel(fn, (C_out + bn - 1u) / bn, (T + bm - 1u) / bm, 1u,
                                threads, 1u, 1u, 0u, stream, args);
}

orbiq_status_t DacEncoder::launch_repack_oik(
    const cuda::CudaDriver& driver,
    cuda::DevicePtr src_dev, cuda::DevicePtr dst_dev, uint32_t C_out, uint32_t C_in, uint32_t K,
    cuda::StreamHandle stream
) const {
    const size_t total = static_cast<size_t>(C_out) * C_in * K;
    void* args[5] = { &src_dev, &dst_dev, &C_out, &C_in, &K };
    return driver.launch_kernel(fn_repack_oik_, static_cast<uint32_t>((total + 255u) / 256u), 1u, 1u,
                                256u, 1u, 1u, 0u, stream, args);
}

orbiq_status_t DacEncoder::encode_wav_transient(
    const format::TorchZipReader& zip_reader,
    const cuda::CudaDriver&       driver,
    const DacTransientAllocator*  transient_alloc,
    std::span<const float>        pcm_44k1_mono,
    std::vector<int32_t>&         out_rvq_codes,
    uint32_t&                     out_frames,
    cuda::StreamHandle            stream,
    std::string*                  err_out
) {
    out_rvq_codes.clear();
    out_frames = 0u;
    if (!ready_ || !driver.is_open() || !zip_reader.is_open() || pcm_44k1_mono.empty()) {
        detail::set_err(err_out, "Invalid arguments to DacEncoder::encode_wav_transient");
        return ORBIQ_ERR_INVALID_ARG;
    }

    const float* pcm_44k1 = pcm_44k1_mono.data();
    const size_t n_samples = pcm_44k1_mono.size();

    constexpr size_t kFrameLen = 2048u;
    constexpr size_t kMaxSamples30s = 30u * 44100u;
    constexpr size_t kMaxFrames = 650u;
    const size_t t_frames_sz = (n_samples - 1u) / kFrameLen + 1u;
    if (t_frames_sz == 0u || t_frames_sz > kMaxFrames || n_samples > kMaxSamples30s) {
        detail::set_err(err_out, "DacEncoder: voice reference exceeds 30s / 650-frame limit");
        return ORBIQ_ERR_INVALID_ARG;
    }
    const uint32_t T_frames       = static_cast<uint32_t>(t_frames_sz);
    const size_t   padded_samples = t_frames_sz * kFrameLen;
    const uint32_t T_enc          = T_frames * 4u;

    const uint32_t s1_max_frames  = std::min<uint32_t>(T_frames, 16u);
    const size_t   s1_max_samples = static_cast<size_t>(s1_max_frames) * 2048u;
    const size_t   work_buf_bytes = detail::align_up_256(std::max({
        (54u + s1_max_samples) * 64u * sizeof(float),
        (54u + s1_max_samples / 8u) * 512u * sizeof(float),
        size_t{6u * 1024u * 1024u}
    }));

    constexpr uint32_t kInC[4]    = {64u, 128u, 256u, 512u};
    constexpr uint32_t kOutC[4]   = {128u, 256u, 512u, 1024u};
    constexpr uint32_t kStride[4] = {2u, 4u, 8u, 8u};
    constexpr uint32_t kDil[3]    = {1u, 3u, 9u};

    size_t hist_bytes = detail::align_up_256(6u * sizeof(float));
    for (uint32_t b = 0u; b < 4u; ++b) {
        for (uint32_t r = 0u; r < 3u; ++r) {
            hist_bytes += detail::align_up_256(static_cast<size_t>(6u * kDil[r]) * kInC[b] * 4u);
        }
        hist_bytes += detail::align_up_256(static_cast<size_t>(kStride[b]) * kInC[b] * 4u);
    }
    hist_bytes += detail::align_up_256(2u * 1024u * 4u) + 2u * detail::align_up_256(6u * 1024u * 4u);

    constexpr size_t kWeightSlabBytes = 40ULL * 1024ULL * 1024ULL;
    constexpr size_t kRawStageBytes   = 16ULL * 1024ULL * 1024ULL;
    const size_t total_transient =
        detail::align_up_256(32u * sizeof(double)) +
        detail::align_up_256(padded_samples * sizeof(float)) +
        detail::align_up_256(static_cast<size_t>(T_enc) * 1024u * sizeof(float)) +
        detail::align_up_256(static_cast<size_t>(T_frames) * 10u * sizeof(int32_t)) +
        detail::align_up_256(static_cast<size_t>(T_frames) * 8u * sizeof(float)) +
        detail::align_up_256(3u * work_buf_bytes) +
        detail::align_up_256(kRawStageBytes) +
        detail::align_up_256(hist_bytes) +
        detail::align_up_256(kWeightSlabBytes);

    // RAII Guard guarantees 100% transient VRAM release & on_end_fn on EVERY return/error path.
    struct TransientGuard {
        const cuda::CudaDriver&      drv;
        const DacTransientAllocator* alloc;
        cuda::StreamHandle           st;
        cuda::DevicePtr              slab  = 0ULL;
        bool                         began = false;
        ~TransientGuard() noexcept {
            if (slab != 0ULL) {
                if (st) (void)drv.stream_synchronize(st);
                else    (void)drv.ctx_synchronize();
                if (alloc && alloc->free_fn) alloc->free_fn(slab);
                else                         (void)drv.mem_free(slab);
            }
            if (began && alloc && alloc->on_end_fn) alloc->on_end_fn();
        }
    } guard{driver, transient_alloc, stream, 0ULL, false};

    if (transient_alloc && transient_alloc->on_begin_fn) {
        transient_alloc->on_begin_fn();
        guard.began = true;
    }
    if (transient_alloc && transient_alloc->alloc_fn) {
        guard.slab = transient_alloc->alloc_fn(total_transient);
    } else {
        cuda::DevicePtr p = 0ULL;
        if (driver.mem_alloc(&p, total_transient) == ORBIQ_OK) guard.slab = p;
    }
    if (guard.slab == 0ULL) {
        detail::set_err(err_out, "Transient VRAM allocation failed for DacEncoder");
        return ORBIQ_ERR_OOM;
    }
    last_transient_peak_bytes_ = total_transient;

    detail::DacSlabAlloc top{guard.slab, total_transient, 0u};
    cuda::DevicePtr d_inv_freq    = top.alloc(32u * sizeof(double));
    cuda::DevicePtr d_pcm         = top.alloc(padded_samples * sizeof(float));
    cuda::DevicePtr d_z_enc       = top.alloc(static_cast<size_t>(T_enc) * 1024u * sizeof(float));
    cuda::DevicePtr d_codes_out   = top.alloc(static_cast<size_t>(T_frames) * 10u * sizeof(int32_t));
    cuda::DevicePtr d_ze          = top.alloc(static_cast<size_t>(T_frames) * 8u * sizeof(float));
    cuda::DevicePtr d_work_slab   = top.alloc(3u * work_buf_bytes);
    cuda::DevicePtr d_raw_stage   = top.alloc(kRawStageBytes);
    cuda::DevicePtr d_hist_slab   = top.alloc(hist_bytes);
    cuda::DevicePtr d_weight_slab = top.alloc(kWeightSlabBytes);

    cuda::DevicePtr d_work_a    = d_work_slab;
    cuda::DevicePtr d_work_b    = d_work_slab + work_buf_bytes;
    cuda::DevicePtr d_work_c    = d_work_slab + 2u * work_buf_bytes;

    cuda::DevicePtr cur_h = d_hist_slab;
    const cuda::DevicePtr hist_b0 = cur_h;
    cur_h += detail::align_up_256(6u * 4u);
    cuda::DevicePtr hist_res[4][3]{}, hist_sc[4]{};
    for (uint32_t b = 0u; b < 4u; ++b) {
        for (uint32_t r = 0u; r < 3u; ++r) {
            hist_res[b][r] = cur_h;
            cur_h += detail::align_up_256(static_cast<size_t>(6u * kDil[r]) * kInC[b] * 4u);
        }
        hist_sc[b] = cur_h;
        cur_h += detail::align_up_256(static_cast<size_t>(kStride[b]) * kInC[b] * 4u);
    }
    const cuda::DevicePtr hist_b6 = cur_h;
    cur_h += detail::align_up_256(2u * 1024u * 4u);
    const cuda::DevicePtr hist_dw[2] = { cur_h, cur_h + detail::align_up_256(6u * 1024u * 4u) };

    auto copy_h2d = [&](cuda::DevicePtr dst, const void* src, size_t bytes) -> orbiq_status_t {
        return stream ? driver.memcpy_htod_async(dst, src, bytes, stream)
                      : driver.memcpy_htod(dst, src, bytes);
    };
    auto copy_d2d = [&](cuda::DevicePtr dst, cuda::DevicePtr src, size_t bytes) -> orbiq_status_t {
        return stream ? driver.memcpy_dtod_async(dst, src, bytes, stream)
                      : driver.memcpy_dtod(dst, src, bytes);
    };
    auto zero_dev = [&](cuda::DevicePtr dst, size_t bytes) -> orbiq_status_t {
        return stream ? driver.memset_d8_async(dst, 0u, bytes, stream)
                      : driver.memset_d8(dst, 0u, bytes);
    };

    double h_inv_freq[32]{};
    for (uint32_t i = 0u; i < 32u; ++i) {
        h_inv_freq[i] = 1.0 / std::pow(10000.0, (2.0 * static_cast<double>(i)) / 64.0);
    }

    orbiq_status_t st = ORBIQ_OK;
    if ((st = copy_h2d(d_inv_freq, h_inv_freq, sizeof(h_inv_freq))) != ORBIQ_OK ||
        (st = copy_h2d(d_pcm, pcm_44k1, n_samples * sizeof(float))) != ORBIQ_OK ||
        (padded_samples > n_samples && (st = zero_dev(d_pcm + n_samples * 4u, (padded_samples - n_samples) * 4u)) != ORBIQ_OK) ||
        (st = zero_dev(d_hist_slab, hist_bytes)) != ORBIQ_OK) {
        detail::set_err(err_out, "Failed staging PCM / zeroing encoder history");
        return st;
    }

    (void)ev_start_.record(stream);
    detail::DacSlabAlloc wslab{d_weight_slab, kWeightSlabBytes, 0u};

    auto stage_repacked = [&](const std::string& key, uint32_t c_out, uint32_t c_in, uint32_t k,
                              cuda::DevicePtr& out_dev) -> orbiq_status_t {
        std::vector<uint16_t> tmp;
        const uint16_t* ptr = nullptr;
        const size_t elems = static_cast<size_t>(c_out) * c_in * k;
        if (elems * 2u > kRawStageBytes) {
            detail::set_err(err_out, "Transient raw stage buffer overflow for " + key);
            return ORBIQ_ERR_OOM;
        }
        orbiq_status_t rs = detail::read_dac_tensor_fp16(zip_reader, key, elems, tmp, ptr, err_out);
        if (rs != ORBIQ_OK) return rs;
        out_dev = wslab.alloc(elems * 2u);
        if (!out_dev) {
            detail::set_err(err_out, "Transient weight slab OOM for " + key);
            return ORBIQ_ERR_OOM;
        }
        if ((rs = copy_h2d(d_raw_stage, ptr, elems * 2u)) != ORBIQ_OK) return rs;
        if (!tmp.empty() && stream != nullptr) {
            if ((rs = driver.stream_synchronize(stream)) != ORBIQ_OK) return rs;
        }
        return launch_repack_oik(driver, d_raw_stage, out_dev, c_out, c_in, k, stream);
    };

    // Stage 1: Causal Convolutional Encoder (encoder.block.0..4.block.4)
    {
        wslab.reset();
        cuda::DevicePtr b0_w = 0ULL, b0_b = 0ULL;
        if ((st = detail::upload_dac_fp32(driver, zip_reader, wslab, "encoder.block.0.conv.bias", 64u, b0_b, stream, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp16(driver, zip_reader, wslab, "encoder.block.0.conv.weight", 64u * 7u, b0_w, stream, err_out)) != ORBIQ_OK) {
            return st;
        }

        struct EncResW { cuda::DevicePtr a1, c1w, c1b, a2, c2w, c2b; uint32_t dil; };
        struct EncBlkW { uint32_t ci, co, s; EncResW res[3]; cuda::DevicePtr a3, cw, cb; } blk_w[4]{};
        for (uint32_t b = 0u; b < 4u; ++b) {
            auto& bw = blk_w[b];
            bw.ci = kInC[b]; bw.co = kOutC[b]; bw.s = kStride[b];
            const std::string bp = "encoder.block." + std::to_string(b + 1u) + ".block";
            for (uint32_t r = 0u; r < 3u; ++r) {
                auto& rw = bw.res[r]; rw.dil = kDil[r];
                const std::string rp = bp + "." + std::to_string(r) + ".block";
                if ((st = detail::upload_dac_fp32(driver, zip_reader, wslab, rp + ".0.alpha",       bw.ci,         rw.a1,  stream, err_out)) != ORBIQ_OK ||
                    (st = detail::upload_dac_fp32(driver, zip_reader, wslab, rp + ".1.conv.bias",   bw.ci,         rw.c1b, stream, err_out)) != ORBIQ_OK ||
                    (st = stage_repacked(rp + ".1.conv.weight", bw.ci, bw.ci, 7u,                                  rw.c1w)) != ORBIQ_OK ||
                    (st = detail::upload_dac_fp32(driver, zip_reader, wslab, rp + ".2.alpha",       bw.ci,         rw.a2,  stream, err_out)) != ORBIQ_OK ||
                    (st = detail::upload_dac_fp16(driver, zip_reader, wslab, rp + ".3.conv.weight", static_cast<size_t>(bw.ci) * bw.ci, rw.c2w, stream, err_out)) != ORBIQ_OK ||
                    (st = detail::upload_dac_fp32(driver, zip_reader, wslab, rp + ".3.conv.bias",   bw.ci,         rw.c2b, stream, err_out)) != ORBIQ_OK) {
                    return st;
                }
            }
            if ((st = detail::upload_dac_fp32(driver, zip_reader, wslab, bp + ".3.alpha",     bw.ci, bw.a3, stream, err_out)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp32(driver, zip_reader, wslab, bp + ".4.conv.bias", bw.co, bw.cb, stream, err_out)) != ORBIQ_OK ||
                (st = stage_repacked(bp + ".4.conv.weight", bw.co, bw.ci, 2u * bw.s, bw.cw)) != ORBIQ_OK) {
                return st;
            }
        }

        uint32_t f_off = 0u;
        while (f_off < T_frames) {
            const uint32_t sf = std::min<uint32_t>(s1_max_frames, T_frames - f_off);
            uint32_t cur_T = sf * 2048u;
            {
                uint32_t P = 6u;
                cuda::DevicePtr psl = d_pcm + static_cast<size_t>(f_off) * 2048u * 4u, hb0 = hist_b0;
                void* pa[5] = { &hb0, &psl, &d_work_b, &cur_T, &P };
                void* ca[5] = { &d_work_b, &b0_w, &b0_b, &d_work_a, &cur_T };
                if ((st = driver.launch_kernel(fn_pad_copy_1ch_, (P + cur_T + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, 0u, stream, pa)) != ORBIQ_OK ||
                    (st = copy_d2d(hb0, d_work_b + static_cast<size_t>(cur_T) * 4u, 6u * 4u)) != ORBIQ_OK ||
                    (st = driver.launch_kernel(fn_conv1_to_64_k7_, (cur_T + 63u) / 64u, 1u, 1u, 256u, 1u, 1u, 0u, stream, ca)) != ORBIQ_OK) {
                    return st;
                }
            }
            for (uint32_t b = 0u; b < 4u; ++b) {
                const auto& bw = blk_w[b];
                uint32_t Ci = bw.ci, Co = bw.co, s = bw.s;
                for (uint32_t r = 0u; r < 3u; ++r) {
                    const auto& rw = bw.res[r];
                    uint32_t P = 6u * rw.dil;
                    cuda::DevicePtr hr = hist_res[b][r], a1 = rw.a1, a2 = rw.a2;
                    void* s1[7] = { &hr, &d_work_a, &a1, &d_work_b, &cur_T, &P, &Ci };
                    void* s2[5] = { &d_work_c, &a2, &d_work_b, &cur_T, &Ci };
                    if ((st = driver.launch_kernel(fn_snake_pad_, (Ci / 4u + 255u) / 256u, P + cur_T, 1u, 256u, 1u, 1u, 0u, stream, s1)) != ORBIQ_OK ||
                        (st = copy_d2d(hr, d_work_b + static_cast<size_t>(cur_T) * Ci * 4u, static_cast<size_t>(P) * Ci * 4u)) != ORBIQ_OK ||
                        (st = launch_conv_k7(driver, d_work_b, rw.c1w, rw.c1b, d_work_c, cur_T, Ci, Ci, rw.dil, stream)) != ORBIQ_OK ||
                        (st = driver.launch_kernel(fn_snake_, (Ci / 4u + 255u) / 256u, cur_T, 1u, 256u, 1u, 1u, 0u, stream, s2)) != ORBIQ_OK ||
                        (st = launch_gemm(driver, d_work_b, rw.c2w, rw.c2b, 0ULL, d_work_a, d_work_a, cur_T, Ci, Ci, Ci, stream)) != ORBIQ_OK) {
                        return st;
                    }
                }
                uint32_t Psc = s;
                cuda::DevicePtr hsc = hist_sc[b], a3 = bw.a3;
                void* sca[7] = { &hsc, &d_work_a, &a3, &d_work_b, &cur_T, &Psc, &Ci };
                if ((st = driver.launch_kernel(fn_snake_pad_, (Ci / 4u + 255u) / 256u, Psc + cur_T, 1u, 256u, 1u, 1u, 0u, stream, sca)) != ORBIQ_OK ||
                    (st = copy_d2d(hsc, d_work_b + static_cast<size_t>(cur_T) * Ci * 4u, static_cast<size_t>(Psc) * Ci * 4u)) != ORBIQ_OK) {
                    return st;
                }
                uint32_t next_T = cur_T / s;
                cuda::DevicePtr dst = (b == 3u) ? (d_z_enc + static_cast<size_t>(f_off) * 4u * 1024u * 4u) : d_work_a;
                if ((st = launch_gemm(driver, d_work_b, bw.cw, bw.cb, 0ULL, 0ULL, dst, next_T, Co, 2u * s * Ci, s * Ci, stream)) != ORBIQ_OK) {
                    return st;
                }
                cur_T = next_T;
            }
            f_off += sf;
        }
    }

    auto run_transformer = [&](const std::string& prefix, uint32_t n_layers, uint32_t wsize, uint32_t rcap,
                               uint32_t seq_len) -> orbiq_status_t {
        uint32_t dim = 1024u, inter = 3072u;
        float eps = 1e-5f;
        const size_t kv_bytes = static_cast<size_t>(2u) * rcap * 16u * 64u * 4u;
        cuda::DevicePtr kr = d_work_a, vr = d_work_a + static_cast<size_t>(rcap) * 16u * 64u * 4u;
        std::vector<uint16_t> tmp16;
        orbiq_status_t rst = ORBIQ_OK;

        for (uint32_t l = 0u; l < n_layers; ++l) {
            wslab.reset();
            const std::string lp = prefix + ".layers." + std::to_string(l);
            DacPostLayerWeights lw{};
            if ((rst = detail::upload_dac_fp16(driver, zip_reader, wslab, lp + ".attention_norm.weight",       1024u,         lw.attn_norm_w, stream, err_out)) != ORBIQ_OK ||
                (rst = detail::upload_dac_fp16(driver, zip_reader, wslab, lp + ".attention.wqkv.weight",       3072u * 1024u, lw.wqkv_w,      stream, err_out)) != ORBIQ_OK ||
                (rst = detail::upload_dac_fp16(driver, zip_reader, wslab, lp + ".attention.wo.weight",         1024u * 1024u, lw.wo_w,        stream, err_out)) != ORBIQ_OK ||
                (rst = detail::upload_dac_fp16(driver, zip_reader, wslab, lp + ".attention_layer_scale.gamma", 1024u,         lw.attn_gamma,  stream, err_out)) != ORBIQ_OK ||
                (rst = detail::upload_dac_fp16(driver, zip_reader, wslab, lp + ".ffn_norm.weight",             1024u,         lw.ffn_norm_w,  stream, err_out)) != ORBIQ_OK ||
                (rst = detail::upload_dac_fp16(driver, zip_reader, wslab, lp + ".feed_forward.w2.weight",      1024u * 3072u, lw.w2_w,        stream, err_out)) != ORBIQ_OK ||
                (rst = detail::upload_dac_fp16(driver, zip_reader, wslab, lp + ".ffn_layer_scale.gamma",       1024u,         lw.ffn_gamma,   stream, err_out)) != ORBIQ_OK) {
                return rst;
            }

            const size_t hb = 3072u * 1024u * 2u;
            lw.w13_w = wslab.alloc(2u * hb);
            const uint16_t* w1p = nullptr;
            const uint16_t* w3p = nullptr;
            if (!lw.w13_w) return ORBIQ_ERR_OOM;
            if ((rst = detail::read_dac_tensor_fp16(zip_reader, lp + ".feed_forward.w1.weight", 3072u * 1024u, tmp16, w1p, err_out)) != ORBIQ_OK ||
                (rst = copy_h2d(lw.w13_w, w1p, hb)) != ORBIQ_OK) return rst;
            if (!tmp16.empty() && stream) {
                if ((rst = driver.stream_synchronize(stream)) != ORBIQ_OK) return rst;
            }
            if ((rst = detail::read_dac_tensor_fp16(zip_reader, lp + ".feed_forward.w3.weight", 3072u * 1024u, tmp16, w3p, err_out)) != ORBIQ_OK ||
                (rst = copy_h2d(lw.w13_w + hb, w3p, hb)) != ORBIQ_OK) return rst;
            if (!tmp16.empty() && stream) {
                if ((rst = driver.stream_synchronize(stream)) != ORBIQ_OK) return rst;
            }
            if ((rst = zero_dev(kr, kv_bytes)) != ORBIQ_OK) return rst;

            for (uint32_t pos = 0u; pos < seq_len; pos += 64u) {
                uint32_t St = std::min<uint32_t>(64u, seq_len - pos);
                cuda::DevicePtr xs = d_z_enc + static_cast<size_t>(pos) * 1024u * 4u;
                cuda::DevicePtr nw = lw.attn_norm_w, fnw = lw.ffn_norm_w;
                void* a1[6] = { &xs, &nw, &d_work_b, &St, &dim, &eps };
                void* a2[8] = { &d_work_c, &d_inv_freq, &d_work_b, &kr, &vr, &St, &pos, &rcap };
                void* a3[8] = { &d_work_b, &kr, &vr, &d_work_c, &St, &pos, &wsize, &rcap };
                void* a4[6] = { &xs, &fnw, &d_work_b, &St, &dim, &eps };
                void* a5[4] = { &d_work_c, &d_work_b, &St, &inter };
                if ((rst = driver.launch_kernel(fn_rmsnorm_, St, 1u, 1u, 256u, 1u, 1u, 0u, stream, a1)) != ORBIQ_OK ||
                    (rst = launch_gemm(driver, d_work_b, lw.wqkv_w, 0ULL, 0ULL, 0ULL, d_work_c, St, 3072u, 1024u, 1024u, stream)) != ORBIQ_OK ||
                    (rst = driver.launch_kernel(fn_rope_kv_, (St + 3u) / 4u, 16u, 1u, 128u, 1u, 1u, 0u, stream, a2)) != ORBIQ_OK ||
                    (rst = driver.launch_kernel(fn_window_attn_, St, 16u, 1u, 32u, 1u, 1u, 0u, stream, a3)) != ORBIQ_OK ||
                    (rst = launch_gemm(driver, d_work_c, lw.wo_w, 0ULL, lw.attn_gamma, xs, xs, St, 1024u, 1024u, 1024u, stream)) != ORBIQ_OK ||
                    (rst = driver.launch_kernel(fn_rmsnorm_, St, 1u, 1u, 256u, 1u, 1u, 0u, stream, a4)) != ORBIQ_OK ||
                    (rst = launch_gemm(driver, d_work_b, lw.w13_w, 0ULL, 0ULL, 0ULL, d_work_c, St, 6144u, 1024u, 1024u, stream)) != ORBIQ_OK ||
                    (rst = driver.launch_kernel(fn_swiglu_, (inter / 4u + 255u) / 256u, St, 1u, 256u, 1u, 1u, 0u, stream, a5)) != ORBIQ_OK ||
                    (rst = launch_gemm(driver, d_work_b, lw.w2_w, 0ULL, lw.ffn_gamma, xs, xs, St, 1024u, 3072u, 3072u, stream)) != ORBIQ_OK) {
                    return rst;
                }
            }
        }
        wslab.reset();
        cuda::DevicePtr nw = 0ULL;
        if ((rst = detail::upload_dac_fp16(driver, zip_reader, wslab, prefix + ".norm.weight", 1024u, nw, stream, err_out)) != ORBIQ_OK) {
            return rst;
        }
        void* af[6] = { &d_z_enc, &nw, &d_z_enc, &seq_len, &dim, &eps };
        return driver.launch_kernel(fn_rmsnorm_, seq_len, 1u, 1u, 256u, 1u, 1u, 0u, stream, af);
    };

    // Stage 2: encoder.block.4.block.5 (4L w=512) + block.5 + block.6
    if ((st = run_transformer("encoder.block.4.block.5", 4u, 512u, 640u, T_enc)) != ORBIQ_OK) return st;
    {
        wslab.reset();
        cuda::DevicePtr a5 = 0ULL, b6w = 0ULL, b6b = 0ULL;
        if ((st = detail::upload_dac_fp32(driver, zip_reader, wslab, "encoder.block.5.alpha",     1024u, a5,  stream, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp32(driver, zip_reader, wslab, "encoder.block.6.conv.bias", 1024u, b6b, stream, err_out)) != ORBIQ_OK ||
            (st = stage_repacked("encoder.block.6.conv.weight", 1024u, 1024u, 3u, b6w)) != ORBIQ_OK) {
            return st;
        }
        for (uint32_t pos = 0u; pos < T_enc; pos += 64u) {
            uint32_t St = std::min<uint32_t>(64u, T_enc - pos), P = 2u, C = 1024u;
            cuda::DevicePtr hb6 = hist_b6, xs = d_z_enc + static_cast<size_t>(pos) * 1024u * 4u;
            void* sa[7] = { &hb6, &xs, &a5, &d_work_a, &St, &P, &C };
            if ((st = driver.launch_kernel(fn_snake_pad_, (C / 4u + 255u) / 256u, P + St, 1u, 256u, 1u, 1u, 0u, stream, sa)) != ORBIQ_OK ||
                (st = copy_d2d(hb6, d_work_a + static_cast<size_t>(St) * C * 4u, 2u * C * 4u)) != ORBIQ_OK ||
                (st = launch_gemm(driver, d_work_a, b6w, b6b, 0ULL, 0ULL, xs, St, 1024u, 3072u, 1024u, stream)) != ORBIQ_OK) {
                return st;
            }
        }
    }

    // Stage 3: quantizer.downsample.{0,1} + pre_module (8L w=128)
    {
        uint32_t cur_len = T_enc;
        for (uint32_t i = 0u; i < 2u; ++i) {
            wslab.reset();
            const std::string dp = "quantizer.downsample." + std::to_string(i);
            cuda::DevicePtr dw0w, dw0b, dww, dwb, lnw, lnb, pw1w, pw1b, pw2w, pw2b, gam;
            if ((st = detail::upload_dac_fp32(driver, zip_reader, wslab, dp + ".0.conv.bias",        1024u,         dw0b, stream, err_out)) != ORBIQ_OK ||
                (st = stage_repacked(dp + ".0.conv.weight", 1024u, 1024u, 2u,                                       dw0w)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp32(driver, zip_reader, wslab, dp + ".1.dwconv.conv.bias", 1024u,         dwb,  stream, err_out)) != ORBIQ_OK ||
                (st = stage_repacked(dp + ".1.dwconv.conv.weight", 1u, 1024u, 7u,                                   dww)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp16(driver, zip_reader, wslab, dp + ".1.norm.weight",      1024u,         lnw,  stream, err_out)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp32(driver, zip_reader, wslab, dp + ".1.norm.bias",        1024u,         lnb,  stream, err_out)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp16(driver, zip_reader, wslab, dp + ".1.pwconv1.weight",   4096u * 1024u, pw1w, stream, err_out)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp32(driver, zip_reader, wslab, dp + ".1.pwconv1.bias",     4096u,         pw1b, stream, err_out)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp16(driver, zip_reader, wslab, dp + ".1.pwconv2.weight",   1024u * 4096u, pw2w, stream, err_out)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp32(driver, zip_reader, wslab, dp + ".1.pwconv2.bias",     1024u,         pw2b, stream, err_out)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp16(driver, zip_reader, wslab, dp + ".1.gamma",            1024u,         gam,  stream, err_out)) != ORBIQ_OK) {
                return st;
            }

            const uint32_t next_len = cur_len / 2u;
            for (uint32_t pos = 0u; pos < next_len; pos += 64u) {
                uint32_t St = std::min<uint32_t>(64u, next_len - pos), P = 6u, C = 1024u;
                float ln_eps = 1e-6f;
                cuda::DevicePtr in_s  = d_z_enc + static_cast<size_t>(pos) * 2u * 1024u * 4u;
                cuda::DevicePtr out_s = d_z_enc + static_cast<size_t>(pos) * 1024u * 4u;
                cuda::DevicePtr hdw   = hist_dw[i];
                if ((st = launch_gemm(driver, in_s, dw0w, dw0b, 0ULL, 0ULL, d_work_b, St, 1024u, 2048u, 2048u, stream)) != ORBIQ_OK) return st;
                void* pa[6] = { &hdw, &d_work_b, &d_work_c, &St, &P, &C };
                void* da[6] = { &d_work_c, &dww, &dwb, &d_work_a, &St, &C };
                void* la[7] = { &d_work_a, &lnw, &lnb, &d_work_a, &St, &C, &ln_eps };
                uint32_t te = St * 4096u;
                void* ga[3] = { &d_work_c, &d_work_c, &te };
                if ((st = driver.launch_kernel(fn_pad_copy_, (C / 4u + 255u) / 256u, P + St, 1u, 256u, 1u, 1u, 0u, stream, pa)) != ORBIQ_OK ||
                    (st = copy_d2d(hdw, d_work_c + static_cast<size_t>(St) * C * 4u, 6u * C * 4u)) != ORBIQ_OK ||
                    (st = driver.launch_kernel(fn_dwconv_k7_, (C / 4u + 255u) / 256u, St, 1u, 256u, 1u, 1u, 0u, stream, da)) != ORBIQ_OK ||
                    (st = driver.launch_kernel(fn_layernorm_, St, 1u, 1u, 256u, 1u, 1u, 0u, stream, la)) != ORBIQ_OK ||
                    (st = launch_gemm(driver, d_work_a, pw1w, pw1b, 0ULL, 0ULL, d_work_c, St, 4096u, 1024u, 1024u, stream)) != ORBIQ_OK ||
                    (st = driver.launch_kernel(fn_gelu_, (te / 4u + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, 0u, stream, ga)) != ORBIQ_OK ||
                    (st = launch_gemm(driver, d_work_c, pw2w, pw2b, gam, d_work_b, out_s, St, 1024u, 4096u, 4096u, stream)) != ORBIQ_OK) {
                    return st;
                }
            }
            cur_len = next_len;
        }
    }
    if ((st = run_transformer("quantizer.pre_module", 8u, 128u, 256u, T_frames)) != ORBIQ_OK) return st;

    // Stage 4: 10-stage L2-normalized RVQ
    for (uint32_t q = 0u; q < 10u; ++q) {
        wslab.reset();
        const std::string p = (q == 0u) ? "quantizer.semantic_quantizer.quantizers.0"
                                        : ("quantizer.quantizer.quantizers." + std::to_string(q - 1u));
        uint32_t V = (q == 0u) ? 4096u : 1024u;
        cuda::DevicePtr inw, inb, cbw, outw, outb;
        if ((st = detail::upload_dac_fp16(driver, zip_reader, wslab, p + ".in_proj.weight",  8u * 1024u, inw,  stream, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp32(driver, zip_reader, wslab, p + ".in_proj.bias",    8u,         inb,  stream, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp16(driver, zip_reader, wslab, p + ".codebook.weight", V * 8u,     cbw,  stream, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp16(driver, zip_reader, wslab, p + ".out_proj.weight", 1024u * 8u, outw, stream, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp32(driver, zip_reader, wslab, p + ".out_proj.bias",   1024u,      outb, stream, err_out)) != ORBIQ_OK) {
            return st;
        }

        uint32_t Tf = T_frames, qv = q;
        void* a1[5] = { &d_z_enc, &inw, &inb, &d_ze, &Tf };
        void* a2[6] = { &d_ze, &cbw, &d_codes_out, &Tf, &qv, &V };
        void* a3[7] = { &d_codes_out, &cbw, &outw, &outb, &d_z_enc, &Tf, &qv };
        if ((st = driver.launch_kernel(fn_rvq_in_proj_,      Tf, 1u, 1u, 256u, 1u, 1u, 0u, stream, a1)) != ORBIQ_OK ||
            (st = driver.launch_kernel(fn_rvq_argmin_,       Tf, 1u, 1u, 256u, 1u, 1u, 0u, stream, a2)) != ORBIQ_OK ||
            (st = driver.launch_kernel(fn_rvq_out_proj_sub_, 4u, Tf, 1u, 256u, 1u, 1u, 0u, stream, a3)) != ORBIQ_OK) {
            return st;
        }
    }

    (void)ev_stop_.record(stream);
    out_rvq_codes.resize(static_cast<size_t>(T_frames) * 10u);
    const size_t codes_bytes = out_rvq_codes.size() * sizeof(int32_t);
    st = stream
        ? driver.memcpy_dtoh_async(out_rvq_codes.data(), d_codes_out, codes_bytes, stream)
        : driver.memcpy_dtoh(out_rvq_codes.data(), d_codes_out, codes_bytes);
    if (st != ORBIQ_OK) {
        out_rvq_codes.clear();
        return st;
    }
    st = stream ? driver.stream_synchronize(stream) : driver.ctx_synchronize();
    if (st != ORBIQ_OK) {
        out_rvq_codes.clear();
        return st;
    }
    (void)cuda::CudaEvent::elapsed_ms(driver, ev_start_, ev_stop_, &last_kernel_ms_);
    out_frames = T_frames;
    return ORBIQ_OK;
}

// =============================================================================
// CausalDacCodec (Layer-4 IAudioCodec Facade)
// =============================================================================

void CausalDacCodec::reset() noexcept {
    decoder_.reset();
    encoder_.reset();
    driver_ = nullptr;
}

orbiq_status_t CausalDacCodec::init(
    const format::TorchZipReader&  zip_reader,
    const cuda::CudaDriver&        driver,
    const cuda::PtxKernelRegistry& registry,
    uint32_t                       max_chunk_frames,
    std::string*                   err_out
) {
    reset();
    orbiq_status_t st = decoder_.load_from_zip(zip_reader, driver, registry, max_chunk_frames, err_out);
    if (st != ORBIQ_OK) return st;
    st = encoder_.init(driver, registry, err_out);
    if (st != ORBIQ_OK) {
        decoder_.reset();
        return st;
    }
    driver_ = &driver;
    return ORBIQ_OK;
}

std::unique_ptr<IAudioStreamState> CausalDacCodec::create_stream_state(std::string* err_out) {
    if (!driver_ || !driver_->is_open()) {
        detail::set_err(err_out, "CausalDacCodec not initialized");
        return nullptr;
    }
    auto st = std::make_unique<DacStreamState>();
    if (st->init(*driver_, err_out) != ORBIQ_OK) return nullptr;
    return st;
}

orbiq_status_t CausalDacCodec::decode_chunk_async(
    cuda::DevicePtr    codes_tx10_dev,
    uint32_t           n_frames,
    IAudioStreamState* state,
    cuda::DevicePtr    pcm_f32_dev_out,
    cuda::StreamHandle dac_stream,
    std::string*       err_out
) {
    DacStreamState* dac_state = nullptr;
    if (state != nullptr) {
        dac_state = dynamic_cast<DacStreamState*>(state);
        if (!dac_state) {
            detail::set_err(err_out, "CausalDacCodec::decode_chunk_async: incompatible IAudioStreamState");
            return ORBIQ_ERR_INVALID_ARG;
        }
    }
    return decoder_.decode_chunk_async(codes_tx10_dev, n_frames, dac_state, pcm_f32_dev_out, dac_stream, err_out);
}

orbiq_status_t CausalDacCodec::encode_wav_transient(
    const format::TorchZipReader& zip_reader,
    const DacTransientAllocator*  transient_alloc,
    std::span<const float>        pcm_44k1_mono,
    std::vector<int32_t>&         out_codes_tx10,
    uint32_t&                     out_frames,
    cuda::StreamHandle            stream,
    std::string*                  err_out
) {
    return encoder_.encode_wav_transient(zip_reader, transient_alloc, pcm_44k1_mono,
                                         out_codes_tx10, out_frames, stream, err_out);
}

} // namespace orbiq::audio
