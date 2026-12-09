#include "audio/dac_decoder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace orbiq::audio {

namespace detail {

uint16_t f32_to_fp16_rne(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp  = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 255u) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u); // qNaN
        return static_cast<uint16_t>(sign | 0x7C00u);                 // Inf
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (unbiased < -24) return static_cast<uint16_t>(sign);
    if (unbiased < -14) {
        // Subnormal with round-to-nearest-even
        const uint32_t full = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased + 13);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem  = full & ((1u << shift) - 1u);
        uint32_t sub = full >> shift;
        if (rem > half || (rem == half && (sub & 1u) != 0u)) ++sub;
        return static_cast<uint16_t>(sign | sub);
    }
    // Normal with round-to-nearest-even
    uint32_t h_exp  = static_cast<uint32_t>(unbiased + 15) << 10u;
    uint32_t h_mant = mant >> 13u;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            h_exp += 0x0400u;
            if (h_exp >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | h_exp | h_mant);
}

float fp16_to_f32_exact(uint16_t h) noexcept {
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
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float bf16_to_f32_exact(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

namespace {

const format::TorchTensorView* find_dac_view(
    const format::TorchZipReader& reader, const std::string& key
) noexcept {
    if (const auto* v = reader.find_tensor(key)) return v;
    return reader.find_tensor("dac." + key);
}

bool read_elem_f64(const format::TorchTensorView& view, size_t idx, double& out) noexcept {
    if (view.dtype == OMOE_DTYPE_FLOAT32) {
        float f = 0.0f;
        std::memcpy(&f, view.data.data + idx * 4u, 4u);
        out = static_cast<double>(f);
        return true;
    }
    if (view.dtype == OMOE_DTYPE_FLOAT16) {
        uint16_t h = 0u;
        std::memcpy(&h, view.data.data + idx * 2u, 2u);
        out = static_cast<double>(fp16_to_f32_exact(h));
        return true;
    }
    if (view.dtype == OMOE_DTYPE_BFLOAT16) {
        uint16_t b = 0u;
        std::memcpy(&b, view.data.data + idx * 2u, 2u);
        out = static_cast<double>(bf16_to_f32_exact(b));
        return true;
    }
    return false;
}

bool validate_view_bounds(const format::TorchTensorView& view, size_t expected_elems, std::string* err) {
    if (!view.is_contiguous) {
        set_err(err, "Non-contiguous tensor in codec.pth: " + view.name);
        return false;
    }
    const size_t n = view.numel();
    if (n != expected_elems) {
        set_err(err, "Element count mismatch for " + view.name +
                     " (got " + std::to_string(n) + ", expected " + std::to_string(expected_elems) + ")");
        return false;
    }
    const size_t eb = format::dtype_element_bytes(view.dtype);
    if (eb == 0u || view.data.empty() || view.data.size < expected_elems * eb) {
        set_err(err, "Truncated or unsupported payload for " + view.name);
        return false;
    }
    return true;
}

bool find_weight_norm_pair(
    const format::TorchZipReader&   reader,
    const std::string&              key,
    const format::TorchTensorView*& out_g,
    const format::TorchTensorView*& out_v
) noexcept {
    out_g = find_dac_view(reader, key + "_g");
    out_v = find_dac_view(reader, key + "_v");
    if (out_g && out_v) return true;

    constexpr std::string_view kWeightSuffix = ".weight";
    if (key.size() > kWeightSuffix.size() &&
        key.compare(key.size() - kWeightSuffix.size(), kWeightSuffix.size(), kWeightSuffix) == 0) {
        const std::string prefix = key.substr(0u, key.size() - kWeightSuffix.size());
        out_g = find_dac_view(reader, prefix + ".parametrizations.weight.original0");
        out_v = find_dac_view(reader, prefix + ".parametrizations.weight.original1");
        if (out_g && out_v) return true;
    }
    out_g = nullptr;
    out_v = nullptr;
    return false;
}

template <typename T, typename ConvFn>
orbiq_status_t read_dac_tensor_impl(
    const format::TorchZipReader& reader,
    const std::string&            key,
    size_t                        expected_elems,
    omoe_dtype_t                  passthrough_dtype,
    std::vector<T>&               out_buf,
    const T*&                     out_ptr,
    ConvFn&&                      from_f64,
    std::string*                  err_out
) {
    out_buf.clear();
    out_ptr = nullptr;
    const format::TorchTensorView* view = find_dac_view(reader, key);
    if (!view) {
        const format::TorchTensorView* vg = nullptr;
        const format::TorchTensorView* vv = nullptr;
        if (!find_weight_norm_pair(reader, key, vg, vv)) {
            set_err(err_out, "Missing DAC tensor in codec.pth: " + key);
            return ORBIQ_ERR_NOT_FOUND;
        }
        const size_t ng = vg->numel();
        const size_t nv = vv->numel();
        if (nv != expected_elems || ng == 0u || (nv % ng) != 0u ||
            !validate_view_bounds(*vg, ng, err_out) ||
            !validate_view_bounds(*vv, nv, err_out)) {
            if (err_out && err_out->empty()) {
                set_err(err_out, "Weight-norm shape mismatch for " + key);
            }
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        const size_t inner = nv / ng;
        out_buf.resize(nv);
        for (size_t o = 0u; o < ng; ++o) {
            double gval = 0.0;
            if (!read_elem_f64(*vg, o, gval)) {
                set_err(err_out, "Unsupported weight_norm g dtype for " + key);
                return ORBIQ_ERR_UNSUPPORTED;
            }
            double sq = 0.0;
            const size_t base = o * inner;
            for (size_t j = 0u; j < inner; ++j) {
                double v = 0.0;
                if (!read_elem_f64(*vv, base + j, v)) {
                    set_err(err_out, "Unsupported weight_norm v dtype for " + key);
                    return ORBIQ_ERR_UNSUPPORTED;
                }
                sq += v * v;
            }
            const double scale = gval / std::max(std::sqrt(sq), 1e-12);
            for (size_t j = 0u; j < inner; ++j) {
                double v = 0.0;
                (void)read_elem_f64(*vv, base + j, v);
                out_buf[base + j] = from_f64(v * scale);
            }
        }
        out_ptr = out_buf.data();
        return ORBIQ_OK;
    }

    if (!validate_view_bounds(*view, expected_elems, err_out)) {
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }
    if (view->dtype == passthrough_dtype) {
        out_ptr = reinterpret_cast<const T*>(view->data.data);
        return ORBIQ_OK;
    }
    if (view->dtype == OMOE_DTYPE_FLOAT32 ||
        view->dtype == OMOE_DTYPE_FLOAT16 ||
        view->dtype == OMOE_DTYPE_BFLOAT16) {
        out_buf.resize(expected_elems);
        for (size_t i = 0u; i < expected_elems; ++i) {
            double v = 0.0;
            (void)read_elem_f64(*view, i, v);
            out_buf[i] = from_f64(v);
        }
        out_ptr = out_buf.data();
        return ORBIQ_OK;
    }
    set_err(err_out, "Unsupported dtype for DAC tensor " + key);
    return ORBIQ_ERR_UNSUPPORTED;
}

} // namespace

orbiq_status_t read_dac_tensor_fp16(
    const format::TorchZipReader& reader,
    const std::string&            key,
    size_t                        expected_elems,
    std::vector<uint16_t>&        out_buf,
    const uint16_t*&              out_ptr,
    std::string*                  err_out
) {
    return read_dac_tensor_impl<uint16_t>(
        reader, key, expected_elems, OMOE_DTYPE_FLOAT16, out_buf, out_ptr,
        [](double v) noexcept { return f32_to_fp16_rne(static_cast<float>(v)); },
        err_out);
}

orbiq_status_t read_dac_tensor_fp32(
    const format::TorchZipReader& reader,
    const std::string&            key,
    size_t                        expected_elems,
    std::vector<float>&           out_buf,
    const float*&                 out_ptr,
    std::string*                  err_out
) {
    return read_dac_tensor_impl<float>(
        reader, key, expected_elems, OMOE_DTYPE_FLOAT32, out_buf, out_ptr,
        [](double v) noexcept { return static_cast<float>(v); },
        err_out);
}

orbiq_status_t upload_dac_fp16(
    const cuda::CudaDriver&       driver,
    const format::TorchZipReader& reader,
    DacSlabAlloc&                 slab,
    const std::string&            key,
    size_t                        elems,
    cuda::DevicePtr&              out_dev,
    cuda::StreamHandle            stream,
    std::string*                  err_out
) {
    std::vector<uint16_t> tmp;
    const uint16_t* ptr = nullptr;
    const orbiq_status_t rs = read_dac_tensor_fp16(reader, key, elems, tmp, ptr, err_out);
    if (rs != ORBIQ_OK) return rs;
    const size_t bytes = elems * sizeof(uint16_t);
    out_dev = slab.alloc(bytes);
    if (!out_dev) {
        set_err(err_out, "DAC slab OOM for FP16 " + key);
        return ORBIQ_ERR_OOM;
    }
    const orbiq_status_t cs = stream
        ? driver.memcpy_htod_async(out_dev, ptr, bytes, stream)
        : driver.memcpy_htod(out_dev, ptr, bytes);
    if (cs != ORBIQ_OK) {
        set_err(err_out, "memcpy_htod failed for " + key);
        return cs;
    }
    if (!tmp.empty() && stream != nullptr) {
        const orbiq_status_t ss = driver.stream_synchronize(stream);
        if (ss != ORBIQ_OK) return ss;
    }
    return ORBIQ_OK;
}

orbiq_status_t upload_dac_fp32(
    const cuda::CudaDriver&       driver,
    const format::TorchZipReader& reader,
    DacSlabAlloc&                 slab,
    const std::string&            key,
    size_t                        elems,
    cuda::DevicePtr&              out_dev,
    cuda::StreamHandle            stream,
    std::string*                  err_out
) {
    std::vector<float> tmp;
    const float* ptr = nullptr;
    const orbiq_status_t rs = read_dac_tensor_fp32(reader, key, elems, tmp, ptr, err_out);
    if (rs != ORBIQ_OK) return rs;
    const size_t bytes = elems * sizeof(float);
    out_dev = slab.alloc(bytes);
    if (!out_dev) {
        set_err(err_out, "DAC slab OOM for FP32 " + key);
        return ORBIQ_ERR_OOM;
    }
    const orbiq_status_t cs = stream
        ? driver.memcpy_htod_async(out_dev, ptr, bytes, stream)
        : driver.memcpy_htod(out_dev, ptr, bytes);
    if (cs != ORBIQ_OK) {
        set_err(err_out, "memcpy_htod failed for " + key);
        return cs;
    }
    if (!tmp.empty() && stream != nullptr) {
        const orbiq_status_t ss = driver.stream_synchronize(stream);
        if (ss != ORBIQ_OK) return ss;
    }
    return ORBIQ_OK;
}

} // namespace detail

namespace {

template <typename T>
void repack_oik_to_oki(
    const T* src, uint32_t c_out, uint32_t c_in, uint32_t k, std::vector<T>& dst
) {
    dst.resize(static_cast<size_t>(c_out) * k * c_in);
    for (uint32_t co = 0u; co < c_out; ++co) {
        for (uint32_t ci = 0u; ci < c_in; ++ci) {
            const T* sp = src + (static_cast<size_t>(co) * c_in + ci) * k;
            for (uint32_t j = 0u; j < k; ++j) {
                dst[(static_cast<size_t>(co) * k + j) * c_in + ci] = sp[j];
            }
        }
    }
}

template <typename T>
void repack_transconv_causal(
    const T* src, uint32_t c_in, uint32_t c_out, uint32_t stride, std::vector<T>& dst
) {
    const uint32_t k = 2u * stride;
    dst.resize(static_cast<size_t>(stride) * c_out * 2u * c_in);
    for (uint32_t r = 0u; r < stride; ++r) {
        for (uint32_t co = 0u; co < c_out; ++co) {
            T* drow = dst.data() + (static_cast<size_t>(r) * c_out + co) * (2u * c_in);
            for (uint32_t ci = 0u; ci < c_in; ++ci) {
                const T* sp = src + (static_cast<size_t>(ci) * c_out + co) * k;
                drow[ci]        = sp[stride + r];
                drow[c_in + ci] = sp[r];
            }
        }
    }
}

template <typename T>
void repack_upsample_transconv(
    const T* src, uint32_t c_in, uint32_t c_out, std::vector<T>& dst
) {
    dst.resize(static_cast<size_t>(2u * c_out) * c_in);
    for (uint32_t r = 0u; r < 2u; ++r) {
        for (uint32_t co = 0u; co < c_out; ++co) {
            T* drow = dst.data() + (static_cast<size_t>(r) * c_out + co) * c_in;
            for (uint32_t ci = 0u; ci < c_in; ++ci) {
                drow[ci] = src[(static_cast<size_t>(ci) * c_out + co) * 2u + r];
            }
        }
    }
}

void quantize_rows_sym_i8(
    const float*         src,
    uint32_t             rows,
    uint32_t             cols,
    std::vector<int8_t>& out_q,
    std::vector<float>&  out_scale
) {
    out_q.resize(static_cast<size_t>(rows) * cols);
    out_scale.resize(rows);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        int8_t*      dst = out_q.data() + static_cast<size_t>(r) * cols;
        float absmax = 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            const float v = row[c];
            if (std::isfinite(v)) {
                absmax = std::max(absmax, std::fabs(v));
            }
        }
        if (absmax <= 0.0f) {
            out_scale[r] = 0.0f;
            std::memset(dst, 0, cols);
            continue;
        }
        const float  scale     = absmax / 127.0f;
        const double inv_scale = 127.0 / static_cast<double>(absmax);
        out_scale[r]           = scale;
        for (uint32_t c = 0u; c < cols; ++c) {
            const float v = std::isfinite(row[c]) ? row[c] : 0.0f;
            long q = std::lround(static_cast<double>(v) * inv_scale);
            if (q > 127L) q = 127L;
            if (q < -127L) q = -127L;
            dst[c] = static_cast<int8_t>(q);
        }
    }
}

orbiq_status_t upload_quantized_i8(
    const cuda::CudaDriver& driver,
    detail::DacSlabAlloc&   slab,
    const float*            src,
    uint32_t                rows,
    uint32_t                cols,
    const std::string&      tag,
    cuda::DevicePtr&        out_q_dev,
    cuda::DevicePtr&        out_scale_dev,
    std::string*            err_out
) {
    std::vector<int8_t> q_buf;
    std::vector<float>  s_buf;
    quantize_rows_sym_i8(src, rows, cols, q_buf, s_buf);

    const size_t q_bytes = q_buf.size() * sizeof(int8_t);
    const size_t s_bytes = s_buf.size() * sizeof(float);
    out_q_dev     = slab.alloc(q_bytes);
    out_scale_dev = slab.alloc(s_bytes);
    if (!out_q_dev || !out_scale_dev) {
        detail::set_err(err_out, "DAC slab OOM for INT8 " + tag);
        return ORBIQ_ERR_OOM;
    }
    orbiq_status_t st = driver.memcpy_htod(out_q_dev, q_buf.data(), q_bytes);
    if (st != ORBIQ_OK) {
        detail::set_err(err_out, "memcpy_htod failed for INT8 " + tag);
        return st;
    }
    st = driver.memcpy_htod(out_scale_dev, s_buf.data(), s_bytes);
    if (st != ORBIQ_OK) {
        detail::set_err(err_out, "memcpy_htod failed for scale " + tag);
        return st;
    }
    return ORBIQ_OK;
}

orbiq_status_t upload_dac_i8(
    const cuda::CudaDriver&       driver,
    const format::TorchZipReader& reader,
    detail::DacSlabAlloc&         slab,
    const std::string&            key,
    uint32_t                      rows,
    uint32_t                      cols,
    cuda::DevicePtr&              out_q_dev,
    cuda::DevicePtr&              out_scale_dev,
    std::string*                  err_out
) {
    std::vector<float> tmp;
    const float* ptr = nullptr;
    const orbiq_status_t rs = detail::read_dac_tensor_fp32(
        reader, key, static_cast<size_t>(rows) * cols, tmp, ptr, err_out);
    if (rs != ORBIQ_OK) return rs;
    return upload_quantized_i8(driver, slab, ptr, rows, cols, key, out_q_dev, out_scale_dev, err_out);
}

orbiq_status_t upload_repacked_fp16(
    const cuda::CudaDriver&      driver,
    detail::DacSlabAlloc&        slab,
    const std::vector<uint16_t>& buf,
    const std::string&           tag,
    cuda::DevicePtr&             out_dev,
    std::string*                 err_out
) {
    const size_t bytes = buf.size() * sizeof(uint16_t);
    out_dev = slab.alloc(bytes);
    if (!out_dev) {
        detail::set_err(err_out, "DAC slab OOM for repacked " + tag);
        return ORBIQ_ERR_OOM;
    }
    const orbiq_status_t st = driver.memcpy_htod(out_dev, buf.data(), bytes);
    if (st != ORBIQ_OK) detail::set_err(err_out, "memcpy_htod failed for repacked " + tag);
    return st;
}

} // namespace

// =============================================================================
// DacStreamState
// =============================================================================

DacStreamState::DacStreamState(DacStreamState&& o) noexcept
    : driver_(o.driver_),
      slab_(std::move(o.slab_)),
      kv_cache_ptr_(o.kv_cache_ptr_),
      dec0_hist_ptr_(o.dec0_hist_ptr_),
      dec6_hist_ptr_(o.dec6_hist_ptr_),
      frame_pos_(o.frame_pos_),
      initialized_(o.initialized_) {
    std::memcpy(up_dw_hist_ptr_, o.up_dw_hist_ptr_, sizeof(up_dw_hist_ptr_));
    std::memcpy(blk_tc_hist_ptr_, o.blk_tc_hist_ptr_, sizeof(blk_tc_hist_ptr_));
    std::memcpy(blk_res_hist_ptr_, o.blk_res_hist_ptr_, sizeof(blk_res_hist_ptr_));
    o.destroy();
}

DacStreamState& DacStreamState::operator=(DacStreamState&& o) noexcept {
    if (this != &o) {
        destroy();
        driver_        = o.driver_;
        slab_          = std::move(o.slab_);
        kv_cache_ptr_  = o.kv_cache_ptr_;
        dec0_hist_ptr_ = o.dec0_hist_ptr_;
        dec6_hist_ptr_ = o.dec6_hist_ptr_;
        frame_pos_     = o.frame_pos_;
        initialized_   = o.initialized_;
        std::memcpy(up_dw_hist_ptr_, o.up_dw_hist_ptr_, sizeof(up_dw_hist_ptr_));
        std::memcpy(blk_tc_hist_ptr_, o.blk_tc_hist_ptr_, sizeof(blk_tc_hist_ptr_));
        std::memcpy(blk_res_hist_ptr_, o.blk_res_hist_ptr_, sizeof(blk_res_hist_ptr_));
        o.destroy();
    }
    return *this;
}

void DacStreamState::destroy() noexcept {
    slab_.free();
    driver_        = nullptr;
    kv_cache_ptr_  = 0ULL;
    std::memset(up_dw_hist_ptr_, 0, sizeof(up_dw_hist_ptr_));
    dec0_hist_ptr_ = 0ULL;
    std::memset(blk_tc_hist_ptr_, 0, sizeof(blk_tc_hist_ptr_));
    std::memset(blk_res_hist_ptr_, 0, sizeof(blk_res_hist_ptr_));
    dec6_hist_ptr_ = 0ULL;
    frame_pos_     = 0u;
    initialized_   = false;
}

orbiq_status_t DacStreamState::init(const cuda::CudaDriver& driver, std::string* err_out) {
    destroy();
    if (!driver.is_open()) {
        detail::set_err(err_out, "DacStreamState::init: CudaDriver not open");
        return ORBIQ_ERR_INVALID_ARG;
    }

    const size_t kv_bytes = detail::align_up_256(
        static_cast<size_t>(kNumPostLayers) * 2u * kKvRingCap * kNumHeads * kHeadDim * sizeof(float));
    const size_t up_dw_bytes = detail::align_up_256(6u * 1024u * sizeof(float));
    const size_t dec0_bytes  = detail::align_up_256(6u * 1024u * sizeof(float));
    constexpr uint32_t kBlkIn[4]  = {1536u, 768u, 384u, 192u};
    constexpr uint32_t kBlkOut[4] = { 768u, 384u, 192u,  96u};
    constexpr uint32_t kDil[3]    = {1u, 3u, 9u};

    size_t total = kv_bytes + 2u * up_dw_bytes + dec0_bytes;
    for (uint32_t b = 0u; b < kNumDecBlocks; ++b) {
        total += detail::align_up_256(static_cast<size_t>(kBlkIn[b]) * sizeof(float));
        for (uint32_t r = 0u; r < kNumResUnits; ++r) {
            total += detail::align_up_256(static_cast<size_t>(6u * kDil[r]) * kBlkOut[b] * sizeof(float));
        }
    }
    total += detail::align_up_256(6u * 96u * sizeof(float));

    const orbiq_status_t ast = slab_.allocate(driver, total);
    if (ast != ORBIQ_OK) {
        detail::set_err(err_out, "Failed allocating DacStreamState VRAM");
        return ast;
    }

    cuda::DevicePtr cur = slab_.ptr();
    kv_cache_ptr_      = cur; cur += kv_bytes;
    up_dw_hist_ptr_[0] = cur; cur += up_dw_bytes;
    up_dw_hist_ptr_[1] = cur; cur += up_dw_bytes;
    dec0_hist_ptr_     = cur; cur += dec0_bytes;
    for (uint32_t b = 0u; b < kNumDecBlocks; ++b) {
        blk_tc_hist_ptr_[b] = cur;
        cur += detail::align_up_256(static_cast<size_t>(kBlkIn[b]) * sizeof(float));
        for (uint32_t r = 0u; r < kNumResUnits; ++r) {
            blk_res_hist_ptr_[b][r] = cur;
            cur += detail::align_up_256(static_cast<size_t>(6u * kDil[r]) * kBlkOut[b] * sizeof(float));
        }
    }
    dec6_hist_ptr_ = cur;

    const orbiq_status_t zst = slab_.zero();
    if (zst != ORBIQ_OK || driver.ctx_synchronize() != ORBIQ_OK) {
        detail::set_err(err_out, "Failed zeroing DacStreamState");
        destroy();
        return ORBIQ_ERR_CUDA;
    }

    driver_      = &driver;
    frame_pos_   = 0u;
    initialized_ = true;
    return ORBIQ_OK;
}

orbiq_status_t DacStreamState::reset(cuda::StreamHandle stream) {
    if (!initialized_ || !driver_ || slab_.empty()) return ORBIQ_ERR_INVALID_ARG;
    const orbiq_status_t st = slab_.zero(stream);
    if (st != ORBIQ_OK) return st;
    frame_pos_ = 0u;
    return ORBIQ_OK;
}

// =============================================================================
// DacDecoder
// =============================================================================

void DacDecoder::reset() noexcept {
    ev_start_.destroy();
    ev_stop_.destroy();
    weight_slab_.free();
    work_slab_.free();
    offline_state_.destroy();

    driver_ = nullptr;
    ready_  = false;
    fn_rvq_lookup_        = nullptr;
    fn_rmsnorm_           = nullptr;
    fn_rope_kv_           = nullptr;
    fn_window_attn_       = nullptr;
    fn_swiglu_            = nullptr;
    fn_pad_copy_          = nullptr;
    fn_snake_pad_         = nullptr;
    fn_snake_             = nullptr;
    fn_dwconv_k7_         = nullptr;
    fn_layernorm_         = nullptr;
    fn_gelu_              = nullptr;
    fn_gemm_bm16_bn64_    = nullptr;
    fn_gemm_bm64_bn64_    = nullptr;
    fn_gemm_bm64_bn32_    = nullptr;
    fn_conv_k7_bm16_bn64_ = nullptr;
    fn_conv_k7_bm64_bn64_ = nullptr;
    fn_conv_k7_bm64_bn32_ = nullptr;
    fn_final_conv96_tanh_ = nullptr;

    resident_vram_bytes_ = 0u;
    max_chunk_frames_    = 0u;
    slice_cap_           = 0u;
    last_kernel_ms_      = 0.0f;

    d_codebooks_    = 0ULL;
    d_out_projs_    = 0ULL;
    d_rvq_bias_sum_ = 0ULL;
    d_inv_freq_     = 0ULL;
    d_post_norm_w_  = 0ULL;
    std::memset(post_layers_, 0, sizeof(post_layers_));
    std::memset(upsample_, 0, sizeof(upsample_));
    d_dec0_w_     = 0ULL;
    d_dec0_scale_ = 0ULL;
    d_dec0_bias_  = 0ULL;
    std::memset(dec_blocks_, 0, sizeof(dec_blocks_));
    d_dec5_alpha_ = 0ULL;
    d_dec6_w_     = 0ULL;
    d_dec6_bias_  = 0ULL;
    d_codes_ = 0ULL;
    d_buf_a_ = 0ULL;
    d_buf_b_ = 0ULL;
    d_buf_c_ = 0ULL;
}

orbiq_status_t DacDecoder::load_from_zip(
    const format::TorchZipReader&  zip_reader,
    const cuda::CudaDriver&        driver,
    const cuda::PtxKernelRegistry& registry,
    uint32_t                       max_chunk_frames,
    std::string*                   err_out
) {
    reset();
    if (!driver.is_open()) {
        detail::set_err(err_out, "DacDecoder::load_from_zip: CudaDriver not open");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (!zip_reader.is_open()) {
        detail::set_err(err_out, "DacDecoder::load_from_zip: TorchZipReader not open");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (max_chunk_frames == 0u || max_chunk_frames > 2048u) {
        detail::set_err(err_out, "DacDecoder::load_from_zip: invalid max_chunk_frames");
        return ORBIQ_ERR_INVALID_ARG;
    }

    auto req = [&](const char* sym, cuda::FunctionHandle& dst) -> bool {
        dst = registry.get_func(sym);
        if (!dst) {
            detail::set_err(err_out, std::string("Missing DAC decoder kernel: ") + sym);
            return false;
        }
        return true;
    };
    if (!req("orbiq_dac_rvq_lookup_f32",        fn_rvq_lookup_) ||
        !req("orbiq_dac_rmsnorm_f32",           fn_rmsnorm_) ||
        !req("orbiq_dac_rope_kv_cache_f32",     fn_rope_kv_) ||
        !req("orbiq_dac_window_attn_f32",       fn_window_attn_) ||
        !req("orbiq_dac_swiglu_f32",            fn_swiglu_) ||
        !req("orbiq_dac_pad_copy_f32",          fn_pad_copy_) ||
        !req("orbiq_dac_snake_pad_f32",         fn_snake_pad_) ||
        !req("orbiq_dac_snake_f32",             fn_snake_) ||
        !req("orbiq_dac_dwconv_k7_f32",         fn_dwconv_k7_) ||
        !req("orbiq_dac_layernorm_f32",         fn_layernorm_) ||
        !req("orbiq_dac_gelu_f32",              fn_gelu_) ||
        !req("orbiq_dac_gemm_i8_bm16_bn64",        fn_gemm_bm16_bn64_) ||
        !req("orbiq_dac_gemm_i8_bm64_bn64",        fn_gemm_bm64_bn64_) ||
        !req("orbiq_dac_gemm_i8_bm64_bn32",        fn_gemm_bm64_bn32_) ||
        !req("orbiq_dac_conv1d_k7_i8_bm16_bn64",   fn_conv_k7_bm16_bn64_) ||
        !req("orbiq_dac_conv1d_k7_i8_bm64_bn64",   fn_conv_k7_bm64_bn64_) ||
        !req("orbiq_dac_conv1d_k7_i8_bm64_bn32",   fn_conv_k7_bm64_bn32_) ||
        !req("orbiq_dac_final_conv96_tanh_f32",    fn_final_conv96_tanh_)) {
        reset();
        return ORBIQ_ERR_NOT_FOUND;
    }

    // Compute exact decoder-only INT8-quantized weight slab capacity (~177 MiB).
    size_t w_cap = 0u;
    w_cap += detail::align_up_256((4096u + 9u * 1024u) * 8u * 2u);
    w_cap += detail::align_up_256(10u * 1024u * 8u * 2u);
    w_cap += detail::align_up_256(1024u * 4u);
    w_cap += detail::align_up_256(32u * 8u);
    for (int l = 0; l < 8; ++l) {
        w_cap += detail::align_up_256(1024u * 2u) * 4u;
        w_cap += detail::align_up_256(3072u * 1024u) + detail::align_up_256(3072u * 4u);
        w_cap += detail::align_up_256(1024u * 1024u) + detail::align_up_256(1024u * 4u);
        w_cap += detail::align_up_256(6144u * 1024u) + detail::align_up_256(6144u * 4u);
        w_cap += detail::align_up_256(1024u * 3072u) + detail::align_up_256(1024u * 4u);
    }
    w_cap += detail::align_up_256(1024u * 2u);
    for (int i = 0; i < 2; ++i) {
        w_cap += detail::align_up_256(2u * 1024u * 1024u) + detail::align_up_256(2048u * 4u);
        w_cap += detail::align_up_256(7u * 1024u * 2u);
        w_cap += detail::align_up_256(1024u * 4u) * 4u + detail::align_up_256(4096u * 4u);
        w_cap += detail::align_up_256(1024u * 2u) * 2u;
        w_cap += detail::align_up_256(4096u * 1024u) + detail::align_up_256(4096u * 4u);
        w_cap += detail::align_up_256(1024u * 4096u) + detail::align_up_256(1024u * 4u);
    }
    w_cap += detail::align_up_256(1536u * 7u * 1024u) + detail::align_up_256(1536u * 4u) * 2u;
    constexpr uint32_t kInC[4]    = {1536u, 768u, 384u, 192u};
    constexpr uint32_t kOutC[4]   = { 768u, 384u, 192u,  96u};
    constexpr uint32_t kStride[4] = {   8u,   8u,   4u,   2u};
    constexpr uint32_t kDil[3]    = {   1u,   3u,   9u};
    for (int b = 0; b < 4; ++b) {
        w_cap += detail::align_up_256(kInC[b] * 4u) + detail::align_up_256(kOutC[b] * 4u);
        w_cap += detail::align_up_256(static_cast<size_t>(kStride[b]) * kOutC[b] * 2u * kInC[b]);
        w_cap += detail::align_up_256(static_cast<size_t>(kStride[b]) * kOutC[b] * 4u);
        for (int r = 0; r < 3; ++r) {
            w_cap += detail::align_up_256(kOutC[b] * 4u) * 4u;
            w_cap += detail::align_up_256(static_cast<size_t>(kOutC[b]) * 7u * kOutC[b]) +
                     detail::align_up_256(kOutC[b] * 4u);
            w_cap += detail::align_up_256(static_cast<size_t>(kOutC[b]) * kOutC[b]) +
                     detail::align_up_256(kOutC[b] * 4u);
        }
    }
    w_cap += detail::align_up_256(96u * 4u) + detail::align_up_256(4u) + detail::align_up_256(7u * 96u * 2u) + 4096u;

    orbiq_status_t st = weight_slab_.allocate(driver, w_cap);
    if (st != ORBIQ_OK) {
        detail::set_err(err_out, "Failed allocating DAC decoder weight slab");
        reset();
        return st;
    }
    detail::DacSlabAlloc wslab{weight_slab_.ptr(), weight_slab_.size(), 0u};

    // 1. RVQ codebooks + out_projs + summed FP32 bias
    {
        d_codebooks_    = wslab.alloc((4096u + 9u * 1024u) * 8u * sizeof(uint16_t));
        d_out_projs_    = wslab.alloc(10u * 1024u * 8u * sizeof(uint16_t));
        d_rvq_bias_sum_ = wslab.alloc(1024u * sizeof(float));
        if (!d_codebooks_ || !d_out_projs_ || !d_rvq_bias_sum_) { reset(); return ORBIQ_ERR_OOM; }

        std::vector<double> bias_acc(1024u, 0.0);
        cuda::DevicePtr cb_dst = d_codebooks_;
        cuda::DevicePtr op_dst = d_out_projs_;
        std::vector<uint16_t> tmp16;
        std::vector<float>    tmp32;

        for (uint32_t q = 0u; q < 10u; ++q) {
            const std::string p = (q == 0u) ? "quantizer.semantic_quantizer.quantizers.0"
                                            : ("quantizer.quantizer.quantizers." + std::to_string(q - 1u));
            const size_t rows = (q == 0u) ? 4096u : 1024u;
            const uint16_t* cb_p = nullptr;
            const uint16_t* ow_p = nullptr;
            const float*    ob_p = nullptr;
            if ((st = detail::read_dac_tensor_fp16(zip_reader, p + ".codebook.weight", rows * 8u, tmp16, cb_p, err_out)) != ORBIQ_OK ||
                (st = driver.memcpy_htod(cb_dst, cb_p, rows * 8u * 2u)) != ORBIQ_OK) { reset(); return st; }
            cb_dst += rows * 8u * 2u;

            if ((st = detail::read_dac_tensor_fp16(zip_reader, p + ".out_proj.weight", 1024u * 8u, tmp16, ow_p, err_out)) != ORBIQ_OK ||
                (st = driver.memcpy_htod(op_dst, ow_p, 1024u * 8u * 2u)) != ORBIQ_OK) { reset(); return st; }
            op_dst += 1024u * 8u * 2u;

            if ((st = detail::read_dac_tensor_fp32(zip_reader, p + ".out_proj.bias", 1024u, tmp32, ob_p, err_out)) != ORBIQ_OK) {
                reset(); return st;
            }
            for (uint32_t c = 0u; c < 1024u; ++c) bias_acc[c] += static_cast<double>(ob_p[c]);
        }
        std::vector<float> bias_sum(1024u);
        for (uint32_t c = 0u; c < 1024u; ++c) bias_sum[c] = static_cast<float>(bias_acc[c]);
        if ((st = driver.memcpy_htod(d_rvq_bias_sum_, bias_sum.data(), 1024u * sizeof(float))) != ORBIQ_OK) {
            reset(); return st;
        }
    }

    // 2. 8-layer WindowLimitedTransformer (post_module)
    {
        double h_inv_freq[32]{};
        for (uint32_t i = 0u; i < 32u; ++i) {
            h_inv_freq[i] = 1.0 / std::pow(10000.0, (2.0 * static_cast<double>(i)) / 64.0);
        }
        d_inv_freq_ = wslab.alloc(sizeof(h_inv_freq));
        if (!d_inv_freq_ || (st = driver.memcpy_htod(d_inv_freq_, h_inv_freq, sizeof(h_inv_freq))) != ORBIQ_OK) {
            reset(); return d_inv_freq_ ? st : ORBIQ_ERR_OOM;
        }

        std::vector<float> tmp32;
        for (uint32_t l = 0u; l < 8u; ++l) {
            const std::string p = "quantizer.post_module.layers." + std::to_string(l);
            DacPostLayerWeights& lw = post_layers_[l];
            if ((st = detail::upload_dac_fp16(driver, zip_reader, wslab, p + ".attention_norm.weight",       1024u,         lw.attn_norm_w, nullptr, err_out)) != ORBIQ_OK ||
                (st = upload_dac_i8(driver, zip_reader, wslab, p + ".attention.wqkv.weight", 3072u, 1024u, lw.wqkv_w, lw.wqkv_scale, err_out)) != ORBIQ_OK ||
                (st = upload_dac_i8(driver, zip_reader, wslab, p + ".attention.wo.weight",   1024u, 1024u, lw.wo_w,   lw.wo_scale,   err_out)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp16(driver, zip_reader, wslab, p + ".attention_layer_scale.gamma", 1024u,         lw.attn_gamma,  nullptr, err_out)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp16(driver, zip_reader, wslab, p + ".ffn_norm.weight",             1024u,         lw.ffn_norm_w,  nullptr, err_out)) != ORBIQ_OK ||
                (st = upload_dac_i8(driver, zip_reader, wslab, p + ".feed_forward.w2.weight", 1024u, 3072u, lw.w2_w, lw.w2_scale, err_out)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp16(driver, zip_reader, wslab, p + ".ffn_layer_scale.gamma",       1024u,         lw.ffn_gamma,   nullptr, err_out)) != ORBIQ_OK) {
                reset(); return st;
            }
            const size_t w13_half_q_bytes = 3072u * 1024u;
            const size_t w13_half_s_bytes = 3072u * sizeof(float);
            lw.w13_w     = wslab.alloc(2u * w13_half_q_bytes);
            lw.w13_scale = wslab.alloc(2u * w13_half_s_bytes);
            const float* w1_p = nullptr;
            const float* w3_p = nullptr;
            if (!lw.w13_w || !lw.w13_scale) { reset(); return ORBIQ_ERR_OOM; }
            std::vector<int8_t> q1, q3;
            std::vector<float>  s1, s3;
            if ((st = detail::read_dac_tensor_fp32(zip_reader, p + ".feed_forward.w1.weight", 3072u * 1024u, tmp32, w1_p, err_out)) != ORBIQ_OK) {
                reset(); return st;
            }
            quantize_rows_sym_i8(w1_p, 3072u, 1024u, q1, s1);
            if ((st = detail::read_dac_tensor_fp32(zip_reader, p + ".feed_forward.w3.weight", 3072u * 1024u, tmp32, w3_p, err_out)) != ORBIQ_OK) {
                reset(); return st;
            }
            quantize_rows_sym_i8(w3_p, 3072u, 1024u, q3, s3);
            if ((st = driver.memcpy_htod(lw.w13_w,                    q1.data(), w13_half_q_bytes)) != ORBIQ_OK ||
                (st = driver.memcpy_htod(lw.w13_w + w13_half_q_bytes, q3.data(), w13_half_q_bytes)) != ORBIQ_OK ||
                (st = driver.memcpy_htod(lw.w13_scale,                    s1.data(), w13_half_s_bytes)) != ORBIQ_OK ||
                (st = driver.memcpy_htod(lw.w13_scale + w13_half_s_bytes, s3.data(), w13_half_s_bytes)) != ORBIQ_OK) {
                reset(); return st;
            }
        }
        if ((st = detail::upload_dac_fp16(driver, zip_reader, wslab, "quantizer.post_module.norm.weight",
                                          1024u, d_post_norm_w_, nullptr, err_out)) != ORBIQ_OK) {
            reset(); return st;
        }
    }

    // 3. 2 upsample stages (CausalTransConv k=2, s=2 + ConvNeXt k=7)
    std::vector<uint16_t> tmp16, repack16_buf;
    std::vector<float>    tmp32, repack32_buf;
    for (uint32_t i = 0u; i < 2u; ++i) {
        const std::string p = "quantizer.upsample." + std::to_string(i);
        DacUpsampleWeights& uw = upsample_[i];
        const float*    up_p = nullptr;
        const uint16_t* dw_p = nullptr;
        if ((st = detail::read_dac_tensor_fp32(zip_reader, p + ".0.conv.weight", 1024u * 1024u * 2u, tmp32, up_p, err_out)) != ORBIQ_OK) {
            reset(); return st;
        }
        repack_upsample_transconv(up_p, 1024u, 1024u, repack32_buf);
        if ((st = upload_quantized_i8(driver, wslab, repack32_buf.data(), 2048u, 1024u, p + ".0.conv.weight",
                                      uw.up_w, uw.up_scale, err_out)) != ORBIQ_OK) {
            reset(); return st;
        }

        if ((st = detail::read_dac_tensor_fp16(zip_reader, p + ".1.dwconv.conv.weight", 1024u * 7u, tmp16, dw_p, err_out)) != ORBIQ_OK) {
            reset(); return st;
        }
        repack16_buf.resize(7u * 1024u);
        for (uint32_t c = 0u; c < 1024u; ++c) {
            for (uint32_t j = 0u; j < 7u; ++j) repack16_buf[j * 1024u + c] = dw_p[c * 7u + j];
        }
        if ((st = upload_repacked_fp16(driver, wslab, repack16_buf, p + ".1.dwconv.conv.weight", uw.dw_w, err_out)) != ORBIQ_OK) {
            reset(); return st;
        }

        if ((st = detail::upload_dac_fp32(driver, zip_reader, wslab, p + ".0.conv.bias",        1024u,         uw.up_bias,  nullptr, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp32(driver, zip_reader, wslab, p + ".1.dwconv.conv.bias", 1024u,         uw.dw_bias,  nullptr, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp16(driver, zip_reader, wslab, p + ".1.norm.weight",      1024u,         uw.ln_w,     nullptr, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp32(driver, zip_reader, wslab, p + ".1.norm.bias",        1024u,         uw.ln_bias,  nullptr, err_out)) != ORBIQ_OK ||
            (st = upload_dac_i8(driver, zip_reader, wslab, p + ".1.pwconv1.weight", 4096u, 1024u, uw.pw1_w, uw.pw1_scale, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp32(driver, zip_reader, wslab, p + ".1.pwconv1.bias",     4096u,         uw.pw1_bias, nullptr, err_out)) != ORBIQ_OK ||
            (st = upload_dac_i8(driver, zip_reader, wslab, p + ".1.pwconv2.weight", 1024u, 4096u, uw.pw2_w, uw.pw2_scale, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp32(driver, zip_reader, wslab, p + ".1.pwconv2.bias",     1024u,         uw.pw2_bias, nullptr, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp16(driver, zip_reader, wslab, p + ".1.gamma",            1024u,         uw.gamma,    nullptr, err_out)) != ORBIQ_OK) {
            reset(); return st;
        }
    }

    // 4. decoder.model.0..6
    {
        const float* d0_p = nullptr;
        if ((st = detail::read_dac_tensor_fp32(zip_reader, "decoder.model.0.conv.weight", 1536u * 1024u * 7u, tmp32, d0_p, err_out)) != ORBIQ_OK) {
            reset(); return st;
        }
        repack_oik_to_oki(d0_p, 1536u, 1024u, 7u, repack32_buf);
        if ((st = upload_quantized_i8(driver, wslab, repack32_buf.data(), 1536u, 7u * 1024u,
                                      "decoder.model.0.conv.weight", d_dec0_w_, d_dec0_scale_, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp32(driver, zip_reader, wslab, "decoder.model.0.conv.bias", 1536u, d_dec0_bias_, nullptr, err_out)) != ORBIQ_OK) {
            reset(); return st;
        }

        for (uint32_t b = 0u; b < 4u; ++b) {
            DacDecoderBlockWeights& bw = dec_blocks_[b];
            bw.in_channels  = kInC[b];
            bw.out_channels = kOutC[b];
            bw.stride       = kStride[b];
            const std::string bp = "decoder.model." + std::to_string(b + 1u) + ".block";
            if ((st = detail::upload_dac_fp32(driver, zip_reader, wslab, bp + ".0.alpha",     bw.in_channels,  bw.alpha_tc, nullptr, err_out)) != ORBIQ_OK ||
                (st = detail::upload_dac_fp32(driver, zip_reader, wslab, bp + ".1.conv.bias", bw.out_channels, bw.tc_bias,  nullptr, err_out)) != ORBIQ_OK) {
                reset(); return st;
            }
            const float* tc_p = nullptr;
            if ((st = detail::read_dac_tensor_fp32(
                     zip_reader, bp + ".1.conv.weight",
                     static_cast<size_t>(bw.in_channels) * bw.out_channels * (2u * bw.stride),
                     tmp32, tc_p, err_out)) != ORBIQ_OK) {
                reset(); return st;
            }
            repack_transconv_causal(tc_p, bw.in_channels, bw.out_channels, bw.stride, repack32_buf);
            if ((st = upload_quantized_i8(driver, wslab, repack32_buf.data(),
                                          bw.stride * bw.out_channels, 2u * bw.in_channels,
                                          bp + ".1.conv.weight", bw.tc_w, bw.tc_scale, err_out)) != ORBIQ_OK) {
                reset(); return st;
            }

            for (uint32_t r = 0u; r < 3u; ++r) {
                DacResUnitWeights& rw = bw.res[r];
                rw.dilation = kDil[r];
                const std::string rp = bp + "." + std::to_string(r + 2u) + ".block";
                const uint32_t co = bw.out_channels;
                if ((st = detail::upload_dac_fp32(driver, zip_reader, wslab, rp + ".0.alpha",       co, rw.alpha1,     nullptr, err_out)) != ORBIQ_OK ||
                    (st = detail::upload_dac_fp32(driver, zip_reader, wslab, rp + ".1.conv.bias",   co, rw.conv1_bias, nullptr, err_out)) != ORBIQ_OK ||
                    (st = detail::upload_dac_fp32(driver, zip_reader, wslab, rp + ".2.alpha",       co, rw.alpha2,     nullptr, err_out)) != ORBIQ_OK ||
                    (st = upload_dac_i8(driver, zip_reader, wslab, rp + ".3.conv.weight", co, co, rw.conv2_w, rw.conv2_scale, err_out)) != ORBIQ_OK ||
                    (st = detail::upload_dac_fp32(driver, zip_reader, wslab, rp + ".3.conv.bias",   co, rw.conv2_bias, nullptr, err_out)) != ORBIQ_OK) {
                    reset(); return st;
                }
                const float* c1_p = nullptr;
                if ((st = detail::read_dac_tensor_fp32(zip_reader, rp + ".1.conv.weight", static_cast<size_t>(co) * co * 7u, tmp32, c1_p, err_out)) != ORBIQ_OK) {
                    reset(); return st;
                }
                repack_oik_to_oki(c1_p, co, co, 7u, repack32_buf);
                if ((st = upload_quantized_i8(driver, wslab, repack32_buf.data(), co, 7u * co,
                                              rp + ".1.conv.weight", rw.conv1_w, rw.conv1_scale, err_out)) != ORBIQ_OK) {
                    reset(); return st;
                }
            }
        }

        if ((st = detail::upload_dac_fp32(driver, zip_reader, wslab, "decoder.model.5.alpha",     96u, d_dec5_alpha_, nullptr, err_out)) != ORBIQ_OK ||
            (st = detail::upload_dac_fp32(driver, zip_reader, wslab, "decoder.model.6.conv.bias", 1u,  d_dec6_bias_,  nullptr, err_out)) != ORBIQ_OK) {
            reset(); return st;
        }
        const uint16_t* d6_p = nullptr;
        if ((st = detail::read_dac_tensor_fp16(zip_reader, "decoder.model.6.conv.weight", 96u * 7u, tmp16, d6_p, err_out)) != ORBIQ_OK) {
            reset(); return st;
        }
        repack16_buf.resize(7u * 96u);
        for (uint32_t ci = 0u; ci < 96u; ++ci) {
            for (uint32_t j = 0u; j < 7u; ++j) repack16_buf[j * 96u + ci] = d6_p[ci * 7u + j];
        }
        if ((st = upload_repacked_fp16(driver, wslab, repack16_buf, "decoder.model.6.conv.weight", d_dec6_w_, err_out)) != ORBIQ_OK) {
            reset(); return st;
        }
    }

    // 5. Bounded scratch workspace (capped at 16-frame causal slices)
    max_chunk_frames_ = max_chunk_frames;
    slice_cap_        = std::min<uint32_t>(max_chunk_frames, 16u);
    const size_t codes_bytes = detail::align_up_256(static_cast<size_t>(max_chunk_frames_) * 10u * sizeof(int32_t));
    const size_t max_s3 = static_cast<size_t>(4u * slice_cap_) * 4096u;
    const size_t max_m3 = (54u + static_cast<size_t>(1024u * slice_cap_)) * 192u;
    const size_t max_m4 = (54u + static_cast<size_t>(2048u * slice_cap_)) * 96u;
    const size_t buf_bytes = detail::align_up_256(std::max({max_s3, max_m3, max_m4}) * sizeof(float));

    if ((st = work_slab_.allocate(driver, codes_bytes + 3u * buf_bytes)) != ORBIQ_OK) {
        detail::set_err(err_out, "Failed allocating DAC decoder workspace");
        reset(); return st;
    }
    d_codes_ = work_slab_.ptr();
    d_buf_a_ = d_codes_ + codes_bytes;
    d_buf_b_ = d_buf_a_ + buf_bytes;
    d_buf_c_ = d_buf_b_ + buf_bytes;

    if ((st = offline_state_.init(driver, err_out)) != ORBIQ_OK) { reset(); return st; }
    if ((st = ev_start_.create(driver, cuda::kCuEventDefault)) != ORBIQ_OK ||
        (st = ev_stop_.create(driver, cuda::kCuEventDefault)) != ORBIQ_OK) {
        detail::set_err(err_out, "Failed creating DAC decoder timing events");
        reset(); return st;
    }

    if ((st = driver.ctx_synchronize()) != ORBIQ_OK) { reset(); return st; }
    driver_              = &driver;
    resident_vram_bytes_ = weight_slab_.size() + work_slab_.size() + offline_state_.vram_bytes();
    ready_               = true;
    return ORBIQ_OK;
}

orbiq_status_t DacDecoder::launch_gemm(
    cuda::DevicePtr a_dev, cuda::DevicePtr b_i8_dev, cuda::DevicePtr b_scale_dev,
    cuda::DevicePtr bias_dev, cuda::DevicePtr gamma_dev,
    cuda::DevicePtr res_dev, cuda::DevicePtr c_dev,
    uint32_t M, uint32_t N, uint32_t K, uint32_t lda, uint32_t bias_mod, cuda::StreamHandle stream
) const {
    cuda::FunctionHandle fn = fn_gemm_bm64_bn64_;
    uint32_t bm = 64u, bn = 64u, threads = 256u;
    if (M <= 16u) { fn = fn_gemm_bm16_bn64_; bm = 16u; bn = 64u; threads = 128u; }
    else if (N <= 192u) { fn = fn_gemm_bm64_bn32_; bm = 64u; bn = 32u; threads = 128u; }
    void* args[12] = { &a_dev, &b_i8_dev, &b_scale_dev, &bias_dev, &gamma_dev, &res_dev, &c_dev, &M, &N, &K, &lda, &bias_mod };
    return driver_->launch_kernel(fn, (N + bn - 1u) / bn, (M + bm - 1u) / bm, 1u,
                                  threads, 1u, 1u, 0u, stream, args);
}

orbiq_status_t DacDecoder::launch_conv_k7(
    cuda::DevicePtr a_padded_dev, cuda::DevicePtr w_ckc_i8_dev, cuda::DevicePtr w_scale_dev,
    cuda::DevicePtr bias_dev, cuda::DevicePtr c_dev,
    uint32_t T, uint32_t C_in, uint32_t C_out, uint32_t dilation, cuda::StreamHandle stream
) const {
    cuda::FunctionHandle fn = fn_conv_k7_bm64_bn64_;
    uint32_t bm = 64u, bn = 64u, threads = 256u;
    if (T <= 16u) { fn = fn_conv_k7_bm16_bn64_; bm = 16u; bn = 64u; threads = 128u; }
    else if (C_out <= 192u) { fn = fn_conv_k7_bm64_bn32_; bm = 64u; bn = 32u; threads = 128u; }
    void* args[9] = { &a_padded_dev, &w_ckc_i8_dev, &w_scale_dev, &bias_dev, &c_dev, &T, &C_in, &C_out, &dilation };
    return driver_->launch_kernel(fn, (C_out + bn - 1u) / bn, (T + bm - 1u) / bm, 1u,
                                  threads, 1u, 1u, 0u, stream, args);
}

orbiq_status_t DacDecoder::decode_slice(
    cuda::DevicePtr slice_codes_dev, uint32_t slice_frames, DacStreamState& active_state,
    cuda::DevicePtr out_pcm_slice_dev, cuda::StreamHandle stream, std::string* err_out
) {
    orbiq_status_t st = ORBIQ_OK;
    auto copy_d2d = [&](cuda::DevicePtr dst, cuda::DevicePtr src, size_t bytes) -> orbiq_status_t {
        return stream ? driver_->memcpy_dtod_async(dst, src, bytes, stream)
                      : driver_->memcpy_dtod(dst, src, bytes);
    };

    uint32_t T = slice_frames;
    {
        uint32_t sv = 4096u, rv = 1024u;
        void* args[8] = { &slice_codes_dev, &d_codebooks_, &d_out_projs_, &d_rvq_bias_sum_, &d_buf_a_, &T, &sv, &rv };
        if ((st = driver_->launch_kernel(fn_rvq_lookup_, 4u, T, 1u, 256u, 1u, 1u, 0u, stream, args)) != ORBIQ_OK) {
            detail::set_err(err_out, "rvq_lookup kernel failed");
            return st;
        }
    }

    // 8-layer causal window-128 transformer
    {
        uint32_t dim = 1024u, inter = 3072u, wsize = DacStreamState::kAttnWindow, rcap = DacStreamState::kKvRingCap;
        float eps = 1e-5f;
        const size_t l_stride = static_cast<size_t>(2u) * rcap * 16u * 64u * sizeof(float);
        const size_t v_off    = static_cast<size_t>(rcap) * 16u * 64u * sizeof(float);
        uint32_t start_pos = active_state.frame_pos_;

        for (uint32_t l = 0u; l < 8u; ++l) {
            const DacPostLayerWeights& lw = post_layers_[l];
            cuda::DevicePtr kl = active_state.kv_cache_ptr_ + static_cast<size_t>(l) * l_stride;
            cuda::DevicePtr vl = kl + v_off;
            cuda::DevicePtr nw = lw.attn_norm_w;
            void* a1[6] = { &d_buf_a_, &nw, &d_buf_b_, &T, &dim, &eps };
            if ((st = driver_->launch_kernel(fn_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, 0u, stream, a1)) != ORBIQ_OK ||
                (st = launch_gemm(d_buf_b_, lw.wqkv_w, lw.wqkv_scale, 0ULL, 0ULL, 0ULL, d_buf_c_, T, 3072u, 1024u, 1024u, 1u, stream)) != ORBIQ_OK) {
                return st;
            }
            void* a2[8] = { &d_buf_c_, &d_inv_freq_, &d_buf_b_, &kl, &vl, &T, &start_pos, &rcap };
            if ((st = driver_->launch_kernel(fn_rope_kv_, (T + 3u) / 4u, 16u, 1u, 128u, 1u, 1u, 0u, stream, a2)) != ORBIQ_OK) {
                return st;
            }
            void* a3[8] = { &d_buf_b_, &kl, &vl, &d_buf_c_, &T, &start_pos, &wsize, &rcap };
            if ((st = driver_->launch_kernel(fn_window_attn_, T, 16u, 1u, 32u, 1u, 1u, 0u, stream, a3)) != ORBIQ_OK ||
                (st = launch_gemm(d_buf_c_, lw.wo_w, lw.wo_scale, 0ULL, lw.attn_gamma, d_buf_a_, d_buf_a_, T, 1024u, 1024u, 1024u, 1u, stream)) != ORBIQ_OK) {
                return st;
            }
            cuda::DevicePtr fnw = lw.ffn_norm_w;
            void* a4[6] = { &d_buf_a_, &fnw, &d_buf_b_, &T, &dim, &eps };
            if ((st = driver_->launch_kernel(fn_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, 0u, stream, a4)) != ORBIQ_OK ||
                (st = launch_gemm(d_buf_b_, lw.w13_w, lw.w13_scale, 0ULL, 0ULL, 0ULL, d_buf_c_, T, 6144u, 1024u, 1024u, 1u, stream)) != ORBIQ_OK) {
                return st;
            }
            void* a5[4] = { &d_buf_c_, &d_buf_b_, &T, &inter };
            if ((st = driver_->launch_kernel(fn_swiglu_, (inter / 4u + 255u) / 256u, T, 1u, 256u, 1u, 1u, 0u, stream, a5)) != ORBIQ_OK ||
                (st = launch_gemm(d_buf_b_, lw.w2_w, lw.w2_scale, 0ULL, lw.ffn_gamma, d_buf_a_, d_buf_a_, T, 1024u, 3072u, 3072u, 1u, stream)) != ORBIQ_OK) {
                return st;
            }
        }
        void* af[6] = { &d_buf_a_, &d_post_norm_w_, &d_buf_a_, &T, &dim, &eps };
        if ((st = driver_->launch_kernel(fn_rmsnorm_, T, 1u, 1u, 256u, 1u, 1u, 0u, stream, af)) != ORBIQ_OK) return st;
    }

    // 2x Upsample ConvNeXt stages
    uint32_t cur_T = T;
    for (uint32_t i = 0u; i < 2u; ++i) {
        const DacUpsampleWeights& uw = upsample_[i];
        uint32_t next_T = cur_T * 2u, P = 6u, C = 1024u;
        if ((st = launch_gemm(d_buf_a_, uw.up_w, uw.up_scale, uw.up_bias, 0ULL, 0ULL, d_buf_b_, cur_T, 2048u, 1024u, 1024u, 1024u, stream)) != ORBIQ_OK) return st;
        cuda::DevicePtr hist = active_state.up_dw_hist_ptr_[i];
        void* pa[6] = { &hist, &d_buf_b_, &d_buf_c_, &next_T, &P, &C };
        if ((st = driver_->launch_kernel(fn_pad_copy_, (C / 4u + 255u) / 256u, P + next_T, 1u, 256u, 1u, 1u, 0u, stream, pa)) != ORBIQ_OK ||
            (st = copy_d2d(hist, d_buf_c_ + static_cast<size_t>(next_T) * 1024u * 4u, 6u * 1024u * 4u)) != ORBIQ_OK) return st;
        cuda::DevicePtr dw_w = uw.dw_w, dw_b = uw.dw_bias, ln_w = uw.ln_w, ln_b = uw.ln_bias;
        void* da[6] = { &d_buf_c_, &dw_w, &dw_b, &d_buf_a_, &next_T, &C };
        float ln_eps = 1e-6f;
        void* la[7] = { &d_buf_a_, &ln_w, &ln_b, &d_buf_a_, &next_T, &C, &ln_eps };
        if ((st = driver_->launch_kernel(fn_dwconv_k7_, (C / 4u + 255u) / 256u, next_T, 1u, 256u, 1u, 1u, 0u, stream, da)) != ORBIQ_OK ||
            (st = driver_->launch_kernel(fn_layernorm_, next_T, 1u, 1u, 256u, 1u, 1u, 0u, stream, la)) != ORBIQ_OK ||
            (st = launch_gemm(d_buf_a_, uw.pw1_w, uw.pw1_scale, uw.pw1_bias, 0ULL, 0ULL, d_buf_c_, next_T, 4096u, 1024u, 1024u, 4096u, stream)) != ORBIQ_OK) return st;
        uint32_t tot_el = next_T * 4096u;
        void* ga[3] = { &d_buf_c_, &d_buf_c_, &tot_el };
        if ((st = driver_->launch_kernel(fn_gelu_, (tot_el / 4u + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, 0u, stream, ga)) != ORBIQ_OK ||
            (st = launch_gemm(d_buf_c_, uw.pw2_w, uw.pw2_scale, uw.pw2_bias, uw.gamma, d_buf_b_, d_buf_a_, next_T, 1024u, 4096u, 4096u, 1024u, stream)) != ORBIQ_OK) return st;
        cur_T = next_T;
    }

    // decoder.model.0
    {
        uint32_t P = 6u, C_in = 1024u;
        cuda::DevicePtr hist = active_state.dec0_hist_ptr_;
        void* pa[6] = { &hist, &d_buf_a_, &d_buf_b_, &cur_T, &P, &C_in };
        if ((st = driver_->launch_kernel(fn_pad_copy_, (C_in / 4u + 255u) / 256u, P + cur_T, 1u, 256u, 1u, 1u, 0u, stream, pa)) != ORBIQ_OK ||
            (st = copy_d2d(hist, d_buf_b_ + static_cast<size_t>(cur_T) * C_in * 4u, 6u * C_in * 4u)) != ORBIQ_OK ||
            (st = launch_conv_k7(d_buf_b_, d_dec0_w_, d_dec0_scale_, d_dec0_bias_, d_buf_a_, cur_T, 1024u, 1536u, 1u, stream)) != ORBIQ_OK) {
            return st;
        }
    }

    // decoder.model.1..4
    for (uint32_t b = 0u; b < 4u; ++b) {
        const DacDecoderBlockWeights& bw = dec_blocks_[b];
        uint32_t C_in = bw.in_channels, C_out = bw.out_channels, s = bw.stride, P1 = 1u;
        cuda::DevicePtr htc = active_state.blk_tc_hist_ptr_[b], atc = bw.alpha_tc;
        void* sa[7] = { &htc, &d_buf_a_, &atc, &d_buf_b_, &cur_T, &P1, &C_in };
        if ((st = driver_->launch_kernel(fn_snake_pad_, (C_in / 4u + 255u) / 256u, 1u + cur_T, 1u, 256u, 1u, 1u, 0u, stream, sa)) != ORBIQ_OK ||
            (st = copy_d2d(htc, d_buf_b_ + static_cast<size_t>(cur_T) * C_in * 4u, static_cast<size_t>(C_in) * 4u)) != ORBIQ_OK ||
            (st = launch_gemm(d_buf_b_, bw.tc_w, bw.tc_scale, bw.tc_bias, 0ULL, 0ULL, d_buf_a_, cur_T, s * C_out, 2u * C_in, C_in, C_out, stream)) != ORBIQ_OK) {
            return st;
        }
        cur_T *= s;

        for (uint32_t r = 0u; r < 3u; ++r) {
            const DacResUnitWeights& rw = bw.res[r];
            uint32_t Pr = 6u * rw.dilation;
            cuda::DevicePtr hr = active_state.blk_res_hist_ptr_[b][r], a1 = rw.alpha1, a2 = rw.alpha2;
            void* s1[7] = { &hr, &d_buf_a_, &a1, &d_buf_b_, &cur_T, &Pr, &C_out };
            void* s2[5] = { &d_buf_c_, &a2, &d_buf_b_, &cur_T, &C_out };
            if ((st = driver_->launch_kernel(fn_snake_pad_, (C_out / 4u + 255u) / 256u, Pr + cur_T, 1u, 256u, 1u, 1u, 0u, stream, s1)) != ORBIQ_OK ||
                (st = copy_d2d(hr, d_buf_b_ + static_cast<size_t>(cur_T) * C_out * 4u, static_cast<size_t>(Pr) * C_out * 4u)) != ORBIQ_OK ||
                (st = launch_conv_k7(d_buf_b_, rw.conv1_w, rw.conv1_scale, rw.conv1_bias, d_buf_c_, cur_T, C_out, C_out, rw.dilation, stream)) != ORBIQ_OK ||
                (st = driver_->launch_kernel(fn_snake_, (C_out / 4u + 255u) / 256u, cur_T, 1u, 256u, 1u, 1u, 0u, stream, s2)) != ORBIQ_OK ||
                (st = launch_gemm(d_buf_b_, rw.conv2_w, rw.conv2_scale, rw.conv2_bias, 0ULL, d_buf_a_, d_buf_a_, cur_T, C_out, C_out, C_out, C_out, stream)) != ORBIQ_OK) {
                return st;
            }
        }
    }

    // decoder.model.5..6 + Tanh
    {
        uint32_t P6 = 6u, C96 = 96u;
        cuda::DevicePtr h6 = active_state.dec6_hist_ptr_;
        void* s5[7] = { &h6, &d_buf_a_, &d_dec5_alpha_, &d_buf_b_, &cur_T, &P6, &C96 };
        void* f6[5] = { &d_buf_b_, &d_dec6_w_, &d_dec6_bias_, &out_pcm_slice_dev, &cur_T };
        if ((st = driver_->launch_kernel(fn_snake_pad_, (C96 / 4u + 255u) / 256u, P6 + cur_T, 1u, 256u, 1u, 1u, 0u, stream, s5)) != ORBIQ_OK ||
            (st = copy_d2d(h6, d_buf_b_ + static_cast<size_t>(cur_T) * C96 * 4u, 6u * C96 * 4u)) != ORBIQ_OK ||
            (st = driver_->launch_kernel(fn_final_conv96_tanh_, (cur_T + 31u) / 32u, 1u, 1u, 128u, 1u, 1u, 0u, stream, f6)) != ORBIQ_OK) {
            return st;
        }
    }

    active_state.frame_pos_ += slice_frames;
    return ORBIQ_OK;
}

orbiq_status_t DacDecoder::decode_chunk_async(
    cuda::DevicePtr codes_tx10_dev, uint32_t n_frames, DacStreamState* state,
    cuda::DevicePtr pcm_f32_dev_out, cuda::StreamHandle dac_stream, std::string* err_out
) {
    if (!ready_ || !codes_tx10_dev || !pcm_f32_dev_out || n_frames == 0u) {
        detail::set_err(err_out, "Invalid arguments to DacDecoder::decode_chunk_async");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (state != nullptr && !state->is_initialized()) {
        detail::set_err(err_out, "DacStreamState not initialized");
        return ORBIQ_ERR_INVALID_ARG;
    }

    DacStreamState* active = state ? state : &offline_state_;
    if (!state) {
        const orbiq_status_t rst = offline_state_.reset(dac_stream);
        if (rst != ORBIQ_OK) return rst;
    }

    if (dac_stream == nullptr) (void)ev_start_.record(dac_stream);
    uint32_t f_off = 0u;
    while (f_off < n_frames) {
        const uint32_t sf = std::min<uint32_t>(slice_cap_, n_frames - f_off);
        const orbiq_status_t st = decode_slice(
            codes_tx10_dev + static_cast<size_t>(f_off) * 10u * sizeof(int32_t),
            sf, *active,
            pcm_f32_dev_out + static_cast<size_t>(f_off) * kHopLength * sizeof(float),
            dac_stream, err_out);
        if (st != ORBIQ_OK) return st;
        f_off += sf;
    }
    if (dac_stream == nullptr) {
        (void)ev_stop_.record(dac_stream);
        (void)ev_stop_.synchronize();
        (void)cuda::CudaEvent::elapsed_ms(*driver_, ev_start_, ev_stop_, &last_kernel_ms_);
    }
    return ORBIQ_OK;
}

orbiq_status_t DacDecoder::decode_chunk_to_host(
    const int32_t* codes_tx10_host, uint32_t n_frames, DacStreamState* state,
    std::vector<float>& out_pcm_44k1, cuda::StreamHandle dac_stream, std::string* err_out
) {
    if (!ready_ || !codes_tx10_host || n_frames == 0u) {
        detail::set_err(err_out, "Invalid arguments to DacDecoder::decode_chunk_to_host");
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (state != nullptr && !state->is_initialized()) {
        detail::set_err(err_out, "DacStreamState not initialized");
        return ORBIQ_ERR_INVALID_ARG;
    }

    DacStreamState* active = state ? state : &offline_state_;
    if (!state) {
        const orbiq_status_t rst = offline_state_.reset(dac_stream);
        if (rst != ORBIQ_OK) return rst;
    }

    const uint32_t chunk_cap = std::min<uint32_t>(max_chunk_frames_, n_frames);
    cuda::DeviceBuffer d_pcm;
    orbiq_status_t st = d_pcm.allocate(*driver_, static_cast<size_t>(chunk_cap) * kHopLength * sizeof(float));
    if (st != ORBIQ_OK) {
        detail::set_err(err_out, "Failed allocating PCM output device buffer");
        return st;
    }

    out_pcm_44k1.resize(static_cast<size_t>(n_frames) * kHopLength);
    float total_ms = 0.0f;
    uint32_t f_off = 0u;
    while (f_off < n_frames) {
        const uint32_t cf = std::min<uint32_t>(chunk_cap, n_frames - f_off);
        const size_t codes_bytes = static_cast<size_t>(cf) * 10u * sizeof(int32_t);
        const int32_t* src_codes = codes_tx10_host + static_cast<size_t>(f_off) * 10u;
        st = dac_stream
            ? driver_->memcpy_htod_async(d_codes_, src_codes, codes_bytes, dac_stream)
            : driver_->memcpy_htod(d_codes_, src_codes, codes_bytes);
        if (st != ORBIQ_OK) {
            detail::set_err(err_out, "Failed staging host RVQ codes to GPU");
            return st;
        }
        st = decode_chunk_async(d_codes_, cf, active, d_pcm.ptr(), dac_stream, err_out);
        if (st != ORBIQ_OK) return st;
        total_ms += last_kernel_ms_;

        const size_t pcm_bytes = static_cast<size_t>(cf) * kHopLength * sizeof(float);
        float* dst_pcm = out_pcm_44k1.data() + static_cast<size_t>(f_off) * kHopLength;
        st = dac_stream
            ? d_pcm.copy_to_host_async(dst_pcm, pcm_bytes, dac_stream)
            : d_pcm.copy_to_host(dst_pcm, pcm_bytes);
        if (st != ORBIQ_OK) return st;
        if (dac_stream != nullptr && (f_off + cf) < n_frames) {
            st = driver_->stream_synchronize(dac_stream);
            if (st != ORBIQ_OK) return st;
        }
        f_off += cf;
    }
    if (dac_stream == nullptr) last_kernel_ms_ = total_ms;
    return dac_stream ? driver_->stream_synchronize(dac_stream) : driver_->ctx_synchronize();
}

} // namespace orbiq::audio
