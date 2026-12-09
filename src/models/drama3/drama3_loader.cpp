#include "models/drama3/drama3_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace orbiq::models::drama3 {

namespace {

inline size_t align_up_256(size_t v) noexcept {
    return (v + 255u) & ~size_t{255u};
}

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

inline uint16_t f32_to_fp16_rne(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp  = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) return static_cast<uint16_t>(sign | (mant ? 0x7E00u : 0x7C00u));
    const int32_t ub = static_cast<int32_t>(exp) - 127;
    if (ub > 15)  return static_cast<uint16_t>(sign | 0x7C00u);
    if (ub < -24) return static_cast<uint16_t>(sign);
    if (ub < -14) {
        const uint32_t full  = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - ub + 13);
        const uint32_t half  = 1u << (shift - 1u);
        const uint32_t rem   = full & ((1u << shift) - 1u);
        uint32_t sub = full >> shift;
        if (rem > half || (rem == half && (sub & 1u) != 0u)) ++sub;
        return static_cast<uint16_t>(sign | sub);
    }
    uint32_t h_exp  = static_cast<uint32_t>(ub + 15) << 10u;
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

inline float fp16_to_f32_exact(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1u; --e; }
            m &= 0x03FFu;
            f_bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        f_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

inline uint64_t splitmix64_cpu(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

void fwht_inplace(float* v, uint32_t n) noexcept {
    for (uint32_t h = 1u; h < n; h <<= 1u) {
        for (uint32_t i = 0u; i < n; i += (h << 1u)) {
            for (uint32_t j = 0u; j < h; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
}

void apply_rht_inverse_cpu(float* v, uint32_t K, uint64_t seed, omoe_rht_mode_t mode) noexcept {
    if (seed == 0ULL || mode == OMOE_RHT_NONE || K < 256u || (K % 256u) != 0u) return;
    const uint32_t n_b256 = K / 256u;
    if (mode == OMOE_RHT_256 || K == 256u) {
        for (uint32_t b = 0u; b < n_b256; ++b) {
            float* blk = v + static_cast<size_t>(b) * 256u;
            fwht_inplace(blk, 256u);
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint64_t mask = splitmix64_cpu(seed ^ ((static_cast<uint64_t>(b) << 2u) | (lane >> 3u)));
                const uint32_t bit0 = (lane & 7u) << 3u;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const float sign = ((mask >> (bit0 + i)) & 1ULL) ? -0.0625f : 0.0625f;
                    blk[lane * 8u + i] *= sign;
                }
            }
        }
        return;
    }
    if (mode == OMOE_RHT_FULL && (K & (K - 1u)) == 0u) {
        fwht_inplace(v, K);
        const float inv_sqrt_k = 1.0f / std::sqrt(static_cast<float>(K));
        for (uint32_t b = 0u; b < n_b256; ++b) {
            float* blk = v + static_cast<size_t>(b) * 256u;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint64_t mask = splitmix64_cpu(seed ^ ((static_cast<uint64_t>(b) << 2u) | (lane >> 3u)));
                const uint32_t bit0 = (lane & 7u) << 3u;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const float sign = ((mask >> (bit0 + i)) & 1ULL) ? -inv_sqrt_k : inv_sqrt_k;
                    blk[lane * 8u + i] *= sign;
                }
            }
        }
    }
}

uint64_t compute_tiled_payload_bytes(omoe_codec_id_t codec, uint32_t M, uint32_t K, uint64_t raw_bytes) noexcept {
    if (codec == OMOE_CODEC_RAW) return raw_bytes;
    if (M == 0u || K == 0u) return raw_bytes;
    const uint64_t m_tiles = (static_cast<uint64_t>(M) + 31ULL) / 32ULL;
    const uint64_t k_words = (codec == OMOE_CODEC_Q4_KWT_L16) ? (K / 8ULL) : (K / 16ULL);
    return m_tiles * 32ULL * k_words * 4ULL;
}

uint64_t compute_tiled_scales_bytes(omoe_codec_id_t codec, uint32_t M, uint32_t K, uint64_t raw_scales) noexcept {
    if (raw_scales == 0ULL) return 0ULL;
    if (codec == OMOE_CODEC_Q4_KWT_L16 && M > 0u && K > 0u) {
        const uint64_t m_tiles = (static_cast<uint64_t>(M) + 31ULL) / 32ULL;
        const uint64_t n_b256  = K / 256ULL;
        return m_tiles * n_b256 * 32ULL * 2ULL;
    }
    if (codec == OMOE_CODEC_Q2_IHT_F12 && M > 0u) {
        const uint64_t m_padded = ((static_cast<uint64_t>(M) + 31ULL) / 32ULL) * 32ULL;
        return std::max<uint64_t>(raw_scales, m_padded * 2ULL);
    }
    return raw_scales;
}

const format::OmoeTensorView* find_any(
    const format::OmoeReader& reader,
    const std::string&        primary,
    const std::string&        fallback
) noexcept {
    if (const auto* tv = reader.find_tensor(primary)) return tv;
    if (!fallback.empty()) return reader.find_tensor(fallback);
    return nullptr;
}

} // namespace

// =============================================================================
// Drama3Weights
// =============================================================================

void Drama3Weights::reset() noexcept {
    slabs_.clear();
    slab_cursor_         = 0u;
    core_vram_bytes_     = 0u;
    i8_unpacked_count_   = 0u;
    i8_extra_vram_bytes_ = 0u;
    mtp_cb_embed_bytes_  = 0u;
    d_lut_q4_.free();
    h_lut_q4_            = nullptr;
    q4_lut_              = cuda::CodecLutDevice{};
    embed_view_          = nullptr;
    lm_head_view_        = nullptr;
    codebook_emb_view_   = nullptr;
    d_sem_embed_f16_     = 0ULL;
    sem_embed_rows_      = 0u;
    sem_embed_start_id_  = 0;
    sem_embed_end_id_    = -1;
    sem_embed_eos_id_    = -1;
    sem_embed_eos_row_   = 0u;
    h_decode_uva_emb_.free();
    d_cb_emb_uva_        = 0ULL;
    cb_emb_uva_start_cb_ = 0u;
    cb_emb_uva_rows_     = 0u;
    embed_gpu_           = Drama3LinearWeight{};
    final_norm_        = Drama3AuxVec{};
    sem_head_          = Drama3LinearWeight{};
    layers_.clear();
    mtp_layers_.clear();
    expert_slot_layout_ = runtime::ExpertSlotLayout{};
    driver_            = nullptr;
    loaded_            = false;
}

cuda::DevicePtr Drama3Weights::alloc_slab(size_t bytes) {
    if (bytes == 0u || !driver_ || !driver_->is_open()) return 0ULL;
    const size_t aligned = align_up_256(bytes);
    if (slabs_.empty() || slab_cursor_ + aligned > slabs_.back().size()) {
        constexpr size_t kChunk = 64ULL * 1024ULL * 1024ULL;
        const size_t alloc_sz = std::max(kChunk, aligned);
        cuda::DeviceBuffer buf;
        if (buf.allocate(*driver_, alloc_sz) != ORBIQ_OK) return 0ULL;
        slabs_.push_back(std::move(buf));
        slab_cursor_ = 0u;
    }
    const cuda::DevicePtr ptr = slabs_.back().ptr() + static_cast<uint64_t>(slab_cursor_);
    slab_cursor_     += aligned;
    core_vram_bytes_ += aligned;
    return ptr;
}

bool Drama3Weights::decode_tensor_row_cpu(
    const format::OmoeTensorView& tv,
    const uint16_t*               q4_lut_h16,
    uint32_t                      row_id,
    float*                        out_f32
) noexcept {
    if (!out_f32 || tv.shape.size() < 2u) return false;
    const uint32_t M = static_cast<uint32_t>(tv.shape[0]);
    const uint32_t K = static_cast<uint32_t>(tv.shape[1]);
    if (row_id >= M || K == 0u || !tv.payload.data) return false;

    if (tv.codec_id == OMOE_CODEC_RAW) {
        if (tv.payload_dtype == OMOE_DTYPE_FLOAT16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.payload.data) +
                                  static_cast<size_t>(row_id) * K;
            for (uint32_t k = 0u; k < K; ++k) out_f32[k] = fp16_to_f32_exact(src[k]);
            return true;
        }
        if (tv.payload_dtype == OMOE_DTYPE_FLOAT32) {
            const float* src = reinterpret_cast<const float*>(tv.payload.data) +
                               static_cast<size_t>(row_id) * K;
            std::memcpy(out_f32, src, static_cast<size_t>(K) * sizeof(float));
            return true;
        }
        return false;
    }

    if (tv.codec_id == OMOE_CODEC_Q4_KWT_L16) {
        if (!q4_lut_h16 || !tv.scales.data || (K % 256u) != 0u) return false;
        const uint32_t n_b256  = K / 256u;
        const uint32_t k_words = K / 8u;
        const uint32_t* w_row  = reinterpret_cast<const uint32_t*>(tv.payload.data) +
                                 static_cast<size_t>(row_id) * k_words;
        const uint16_t* s_row  = reinterpret_cast<const uint16_t*>(tv.scales.data) +
                                 static_cast<size_t>(row_id) * n_b256;
        for (uint32_t b = 0u; b < n_b256; ++b) {
            const float sc = fp16_to_f32_exact(s_row[b]);
            float* blk = out_f32 + static_cast<size_t>(b) * 256u;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t w_idx = b * 32u + lane;
                const uint32_t lo    = w_row[w_idx];
                const uint32_t hi    = (w_idx > 0u) ? w_row[w_idx - 1u] : 0u;
                auto dec = [&](uint32_t code16) noexcept -> float {
                    const uint32_t idx = ((code16 & 0xFFFFu) * 0x9E3779B1u) >> 21u;
                    return fp16_to_f32_exact(q4_lut_h16[idx]) * sc;
                };
                blk[lane * 8u + 0u] = dec((lo >> 28u) | (hi << 4u));
                blk[lane * 8u + 1u] = dec((lo >> 24u) | (hi << 8u));
                blk[lane * 8u + 2u] = dec((lo >> 20u) | (hi << 12u));
                blk[lane * 8u + 3u] = dec(lo >> 16u);
                blk[lane * 8u + 4u] = dec(lo >> 12u);
                blk[lane * 8u + 5u] = dec(lo >>  8u);
                blk[lane * 8u + 6u] = dec(lo >>  4u);
                blk[lane * 8u + 7u] = dec(lo);
            }
        }
        apply_rht_inverse_cpu(out_f32, K, tv.rht_seed, tv.rht_mode);
        return true;
    }

    return false;
}

bool Drama3Weights::decode_embed_row_cpu(uint32_t token_id, float* out_h) const noexcept {
    if (!embed_view_ || !out_h) return false;
    return decode_tensor_row_cpu(*embed_view_, h_lut_q4_, token_id, out_h);
}

bool Drama3Weights::build_backbone_input_row(
    const int64_t*      frame_row,
    uint32_t            frame_cols,
    const Drama3Config& cfg,
    float*              out_h
) const noexcept {
    if (!frame_row || frame_cols == 0u || !out_h) return false;
    const int64_t main_tok = frame_row[0];
    if (main_tok < 0 || static_cast<uint32_t>(main_tok) >= cfg.vocab_size) return false;
    if (!decode_embed_row_cpu(static_cast<uint32_t>(main_tok), out_h)) return false;

    const uint32_t H = cfg.hidden_size;
    const bool is_sem = (main_tok >= cfg.semantic_start_id && main_tok <= cfg.semantic_end_id);
    const uint32_t vq_bb = cfg.mtp.vq_backbone_codebooks;
    if (is_sem && vq_bb > 0u && codebook_emb_view_ && codebook_emb_view_->payload.data &&
        frame_cols >= 2u + vq_bb) {
        const uint16_t* cb_base = reinterpret_cast<const uint16_t*>(codebook_emb_view_->payload.data);
        const int64_t max_rows = (codebook_emb_view_->shape.size() >= 1u) ? codebook_emb_view_->shape[0] : 0;
        const uint32_t stride  = cfg.mtp.codebook_size;
        const float inv_scale  = 1.0f / std::sqrt(static_cast<float>(1u + vq_bb));
        for (uint32_t k = 1u; k <= vq_bb; ++k) {
            const int64_t code = frame_row[1u + k];
            const int64_t ridx = static_cast<int64_t>(k) * stride + code;
            if (ridx >= 0 && ridx < max_rows) {
                const uint16_t* crow = cb_base + static_cast<size_t>(ridx) * H;
                for (uint32_t d = 0u; d < H; ++d) out_h[d] += fp16_to_f32_exact(crow[d]);
            }
        }
        for (uint32_t d = 0u; d < H; ++d) out_h[d] *= inv_scale;
    }
    return true;
}

void Drama3Weights::compute_mtp_unseen_row(
    const int64_t*      prev_frame_row,
    uint32_t            frame_cols,
    const Drama3Config& cfg,
    float*              out_u
) const noexcept {
    const uint32_t H = cfg.hidden_size;
    std::memset(out_u, 0, static_cast<size_t>(H) * sizeof(float));
    if (!prev_frame_row || !codebook_emb_view_ || !codebook_emb_view_->payload.data) return;
    const int64_t main_tok = prev_frame_row[0];
    if (main_tok < cfg.semantic_start_id || main_tok > cfg.semantic_end_id) return;

    const uint32_t first_unseen = 1u + cfg.mtp.vq_backbone_codebooks;
    const uint32_t end_unseen   = cfg.mtp.num_codebooks;
    if (frame_cols < 1u + end_unseen) return;

    const uint16_t* cb_base = reinterpret_cast<const uint16_t*>(codebook_emb_view_->payload.data);
    const int64_t max_rows = (codebook_emb_view_->shape.size() >= 1u) ? codebook_emb_view_->shape[0] : 0;
    const uint32_t stride  = cfg.mtp.codebook_size;
    for (uint32_t cb = first_unseen; cb < end_unseen; ++cb) {
        const int64_t code = prev_frame_row[1u + cb];
        const int64_t ridx = static_cast<int64_t>(cb) * stride + code;
        if (ridx >= 0 && ridx < max_rows) {
            const uint16_t* crow = cb_base + static_cast<size_t>(ridx) * H;
            for (uint32_t d = 0u; d < H; ++d) out_u[d] += fp16_to_f32_exact(crow[d]);
        }
    }
}

bool Drama3Weights::read_mtp_host_emb_row(
    const Drama3MtpLayer& ml,
    int32_t               code_id,
    uint32_t              hidden_size,
    uint16_t*             out_fp16
) const noexcept {
    if (!ml.emb_view || !ml.emb_view->payload.data || ml.emb_vocab_rows == 0u || !out_fp16) return false;
    const int32_t cid = std::clamp<int32_t>(code_id, 0, static_cast<int32_t>(ml.emb_vocab_rows) - 1);
    if (ml.emb_view->payload_dtype == OMOE_DTYPE_FLOAT16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(ml.emb_view->payload.data) +
                              static_cast<size_t>(cid) * hidden_size;
        std::memcpy(out_fp16, src, static_cast<size_t>(hidden_size) * sizeof(uint16_t));
        return true;
    }
    if (ml.emb_view->payload_dtype == OMOE_DTYPE_FLOAT32) {
        const float* src = reinterpret_cast<const float*>(ml.emb_view->payload.data) +
                           static_cast<size_t>(cid) * hidden_size;
        for (uint32_t d = 0u; d < hidden_size; ++d) out_fp16[d] = f32_to_fp16_rne(src[d]);
        return true;
    }
    return false;
}

orbiq_status_t Drama3Weights::upload_aux_vec(
    const format::OmoeReader& reader,
    const std::string&        name,
    const std::string&        fallback_name,
    bool                      required,
    bool                      force_f16,
    Drama3AuxVec&             out,
    cuda::StreamHandle        stream,
    std::string*              err_out
) {
    out = Drama3AuxVec{};
    const auto* tv = find_any(reader, name, fallback_name);
    if (!tv) {
        if (required) {
            set_err(err_out, "Drama3Weights: missing required tensor " + name);
            return ORBIQ_ERR_NOT_FOUND;
        }
        return ORBIQ_OK;
    }
    if (!tv->payload.data || tv->payload.size == 0u) return ORBIQ_OK;
    if (tv->payload_dtype != OMOE_DTYPE_FLOAT32 && tv->payload_dtype != OMOE_DTYPE_FLOAT16) {
        set_err(err_out, "Drama3Weights: unsupported aux vector dtype for " + name + " (expected float16 or float32)");
        return ORBIQ_ERR_UNSUPPORTED;
    }

    const bool src_is_f32 = (tv->payload_dtype == OMOE_DTYPE_FLOAT32);
    const size_t elems = src_is_f32 ? (tv->payload.size / sizeof(float))
                                    : (tv->payload.size / sizeof(uint16_t));
    out.elems  = static_cast<uint32_t>(elems);
    out.is_f32 = src_is_f32 && !force_f16;

    if (src_is_f32 && force_f16) {
        std::vector<uint16_t> tmp(elems);
        const float* src = reinterpret_cast<const float*>(tv->payload.data);
        for (size_t i = 0u; i < elems; ++i) tmp[i] = f32_to_fp16_rne(src[i]);
        const size_t bytes = elems * sizeof(uint16_t);
        out.ptr = alloc_slab(bytes);
        if (!out.ptr) {
            set_err(err_out, "Drama3Weights: VRAM OOM for aux tensor " + name);
            return ORBIQ_ERR_OOM;
        }
        const orbiq_status_t st = driver_->memcpy_htod(out.ptr, tmp.data(), bytes);
        if (st != ORBIQ_OK) set_err(err_out, "Drama3Weights: H2D failed for " + name);
        return st;
    }

    out.ptr = alloc_slab(tv->payload.size);
    if (!out.ptr) {
        set_err(err_out, "Drama3Weights: VRAM OOM for aux tensor " + name);
        return ORBIQ_ERR_OOM;
    }
    const orbiq_status_t st = stream
        ? driver_->memcpy_htod_async(out.ptr, tv->payload.data, tv->payload.size, stream)
        : driver_->memcpy_htod(out.ptr, tv->payload.data, tv->payload.size);
    if (st != ORBIQ_OK) set_err(err_out, "Drama3Weights: H2D failed for " + name);
    return st;
}

orbiq_status_t Drama3Weights::upload_linear_weight(
    const format::OmoeReader& reader,
    const std::string&        name,
    const std::string&        fallback_name,
    bool                      required,
    cuda::CudaCodecBackend&   codec_backend,
    cuda::DeviceBuffer&       staging_raw,
    Drama3LinearWeight&       out,
    cuda::StreamHandle        stream,
    std::string*              err_out,
    bool                      allow_i8_unpack,
    size_t*                   i8_budget_rem,
    DenseUnpackMode           unpack_target
) {
    out = Drama3LinearWeight{};
    const auto* tv = find_any(reader, name, fallback_name);
    if (!tv) {
        if (required) {
            set_err(err_out, "Drama3Weights: missing required linear tensor " + name);
            return ORBIQ_ERR_NOT_FOUND;
        }
        return ORBIQ_OK;
    }
    if (tv->shape.size() < 2u || !tv->payload.data || tv->payload.size == 0u) {
        set_err(err_out, "Drama3Weights: invalid shape/payload for " + name);
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    out.codec_id = tv->codec_id;
    out.rht_mode = tv->rht_mode;
    out.rht_seed = tv->rht_seed;
    out.M        = static_cast<uint32_t>(tv->shape[0]);
    out.K        = static_cast<uint32_t>(tv->shape[1]);

    if (tv->codec_id == OMOE_CODEC_RAW) {
        const size_t elems = static_cast<size_t>(out.M) * out.K;
        const size_t f16_bytes = elems * sizeof(uint16_t);
        out.w_tiles = alloc_slab(f16_bytes);
        if (!out.w_tiles) {
            set_err(err_out, "Drama3Weights: VRAM OOM for RAW linear " + name);
            return ORBIQ_ERR_OOM;
        }
        if (tv->payload_dtype == OMOE_DTYPE_FLOAT16) {
            if (tv->payload.size < f16_bytes) return ORBIQ_ERR_CORRUPT_FORMAT;
            const orbiq_status_t st = stream
                ? driver_->memcpy_htod_async(out.w_tiles, tv->payload.data, f16_bytes, stream)
                : driver_->memcpy_htod(out.w_tiles, tv->payload.data, f16_bytes);
            if (st != ORBIQ_OK) set_err(err_out, "Drama3Weights: H2D failed for " + name);
            return st;
        }
        if (tv->payload_dtype == OMOE_DTYPE_FLOAT32) {
            if (tv->payload.size < elems * sizeof(float)) return ORBIQ_ERR_CORRUPT_FORMAT;
            std::vector<uint16_t> tmp(elems);
            const float* src = reinterpret_cast<const float*>(tv->payload.data);
            for (size_t i = 0u; i < elems; ++i) tmp[i] = f32_to_fp16_rne(src[i]);
            const orbiq_status_t st = driver_->memcpy_htod(out.w_tiles, tmp.data(), f16_bytes);
            if (st != ORBIQ_OK) set_err(err_out, "Drama3Weights: H2D failed for " + name);
            return st;
        }
        set_err(err_out, "Drama3Weights: unsupported RAW dtype for " + name);
        return ORBIQ_ERR_UNSUPPORTED;
    }

    // Quantized Q4_KWT_L16 / Q2_IHT_F12: upload raw & GPU warp-tile repack.
    if (tv->codec_id == OMOE_CODEC_Q4_KWT_L16) {
        out.lut = q4_lut_;
        out.lut.gamma = tv->gamma;
    } else if (tv->codec_id == OMOE_CODEC_Q2_IHT_F12) {
        out.lut = cuda::CodecLutDevice::for_alu_f12(
            tv->gamma, tv->metadata.trellis_l ? tv->metadata.trellis_l : 16u,
            tv->metadata.fold_sh ? tv->metadata.fold_sh : 5u);
    } else {
        set_err(err_out, "Drama3Weights: unsupported linear codec for " + name);
        return ORBIQ_ERR_UNSUPPORTED;
    }

    const size_t tiled_w_bytes = static_cast<size_t>(
        compute_tiled_payload_bytes(tv->codec_id, out.M, out.K, tv->payload.size));
    const size_t tiled_s_bytes = static_cast<size_t>(
        compute_tiled_scales_bytes(tv->codec_id, out.M, out.K, tv->scales.size));

    // Optional load-time GPU unpack: `Q4_KWT_L16` -> `U4_b64` (4.50 bpw), `U6_b256` (6.125 bpw), or `I8_b256` (8.06 bpw).
    // Keep sensitive attention (`self_attn.*`) and dense `shared_expert.*` projections on `U6_b256`
    // while unpacking `linear_attn.*` and MTP layers to `U4_b64` (+380 MiB saved vs all-U6, 40L cos >= 0.9982).
    // Keep sensitive projections (`self_attn.*`, `shared_expert.*`, `linear_attn.out_proj.*`) on `U6_b256`
    // while unpacking `linear_attn.in_proj_{qkv,z}` and MTP layers to `U4_b64` (+331.3 MiB saved vs all-U6, 40L cos >= 0.9980).
    if (unpack_target == DenseUnpackMode::U4_b64) {
        const bool keep_u6 =
            (name.find(".self_attn.") != std::string::npos) ||
            (name.find(".shared_expert.") != std::string::npos) ||
            (name.find(".linear_attn.out_proj.") != std::string::npos);
        if (keep_u6) {
            unpack_target = DenseUnpackMode::U6_b256;
        }
    }
    if (allow_i8_unpack && i8_budget_rem != nullptr && unpack_target != DenseUnpackMode::None &&
        tv->codec_id == OMOE_CODEC_Q4_KWT_L16 &&
        out.K >= 256u && (out.K % 256u) == 0u &&
        tv->scales.data && tv->scales.size > 0u) {
        const size_t n_b256 = static_cast<size_t>(out.K >> 8u);
        const size_t n_g64  = static_cast<size_t>(out.K >> 6u);
        const size_t mt_cnt = static_cast<size_t>((out.M + 31u) >> 5u);
        const bool want_u4  = (unpack_target == DenseUnpackMode::U4_b64);
        const bool want_u6  = (unpack_target == DenseUnpackMode::U6_b256);
        size_t u_w_bytes = 0u;
        size_t u_s_bytes = 0u;
        if (want_u4) {
            u_w_bytes = mt_cnt * n_g64 * 64u * 16u;
            u_s_bytes = mt_cnt * n_g64 * 32u * sizeof(uint32_t);
        } else if (want_u6) {
            u_w_bytes = static_cast<size_t>(out.M) * n_b256 * 192u;
            u_s_bytes = static_cast<size_t>(out.M) * n_b256 * sizeof(uint32_t);
        } else {
            u_w_bytes = static_cast<size_t>(out.M) * static_cast<size_t>(out.K);
            u_s_bytes = static_cast<size_t>(out.M) * n_b256 * sizeof(uint16_t);
        }
        const size_t q4_total = tiled_w_bytes + tiled_s_bytes;
        const size_t u_total  = u_w_bytes + u_s_bytes;
        const size_t extra    = (u_total > q4_total) ? (u_total - q4_total) : 0u;
        if (*i8_budget_rem >= extra) {
            const size_t s_off = align_up_256(tv->payload.size);
            const size_t need_stage = s_off + tv->scales.size;
            if (staging_raw.size() < need_stage) {
                if (stream) (void)driver_->stream_synchronize(stream);
                const orbiq_status_t ast = staging_raw.allocate(*driver_, align_up_256(need_stage));
                if (ast != ORBIQ_OK) {
                    set_err(err_out, "Drama3Weights: staging VRAM OOM for dense unpack " + name);
                    return ast;
                }
            }
            out.w_tiles = alloc_slab(u_w_bytes);
            out.scales  = alloc_slab(u_s_bytes);
            if (!out.w_tiles || !out.scales) {
                set_err(err_out, "Drama3Weights: VRAM OOM for dense unpacked " + name);
                return ORBIQ_ERR_OOM;
            }
            orbiq_status_t st = stream
                ? driver_->memcpy_htod_async(staging_raw.ptr(), tv->payload.data, tv->payload.size, stream)
                : driver_->memcpy_htod(staging_raw.ptr(), tv->payload.data, tv->payload.size);
            if (st != ORBIQ_OK) return st;
            st = stream
                ? driver_->memcpy_htod_async(staging_raw.ptr() + s_off, tv->scales.data, tv->scales.size, stream)
                : driver_->memcpy_htod(staging_raw.ptr() + s_off, tv->scales.data, tv->scales.size);
            if (st != ORBIQ_OK) return st;

            if (want_u4) {
                st = codec_backend.unpack_q4_to_u4_b64(
                    staging_raw.ptr(), staging_raw.ptr() + s_off, out.lut,
                    out.w_tiles, out.scales, out.M, out.K, stream);
            } else if (want_u6) {
                st = codec_backend.unpack_q4_to_u6_b256(
                    staging_raw.ptr(), staging_raw.ptr() + s_off, out.lut,
                    out.w_tiles, out.scales, out.M, out.K, stream);
                out.is_tiled32 = false;
            } else {
                st = codec_backend.unpack_q4_to_i8_b256(
                    staging_raw.ptr(), staging_raw.ptr() + s_off, out.lut,
                    out.w_tiles, out.scales, out.M, out.K, stream);
            }
            if (st != ORBIQ_OK) {
                set_err(err_out, "Drama3Weights: dense unpack failed for " + name + ": " + codec_backend.last_error());
                return st;
            }
            out.unpack_mode = unpack_target;
            *i8_budget_rem -= extra;
            ++i8_unpacked_count_;
            i8_extra_vram_bytes_ += extra;
            return ORBIQ_OK;
        }
    }

    const size_t need_stage = std::max(tv->payload.size, tv->scales.size);
    if (staging_raw.size() < need_stage) {
        if (stream) (void)driver_->stream_synchronize(stream);
        const orbiq_status_t ast = staging_raw.allocate(*driver_, align_up_256(need_stage));
        if (ast != ORBIQ_OK) {
            set_err(err_out, "Drama3Weights: staging VRAM OOM for " + name);
            return ast;
        }
    }

    out.w_tiles = alloc_slab(tiled_w_bytes);
    if (!out.w_tiles) {
        set_err(err_out, "Drama3Weights: VRAM OOM for tiled payload " + name);
        return ORBIQ_ERR_OOM;
    }
    orbiq_status_t st = stream
        ? driver_->memcpy_htod_async(staging_raw.ptr(), tv->payload.data, tv->payload.size, stream)
        : driver_->memcpy_htod(staging_raw.ptr(), tv->payload.data, tv->payload.size);
    if (st != ORBIQ_OK) return st;

    st = codec_backend.repack_tiles(tv->codec_id, staging_raw.ptr(), out.w_tiles, out.M, out.K, stream);
    if (st != ORBIQ_OK) {
        set_err(err_out, "Drama3Weights: repack_tiles failed for " + name + ": " + codec_backend.last_error());
        return st;
    }

    if (tv->scales.data && tv->scales.size > 0u) {
        out.scales = alloc_slab(tiled_s_bytes);
        if (!out.scales) {
            set_err(err_out, "Drama3Weights: VRAM OOM for scales " + name);
            return ORBIQ_ERR_OOM;
        }
        if (tv->codec_id == OMOE_CODEC_Q4_KWT_L16) {
            st = stream
                ? driver_->memcpy_htod_async(staging_raw.ptr(), tv->scales.data, tv->scales.size, stream)
                : driver_->memcpy_htod(staging_raw.ptr(), tv->scales.data, tv->scales.size);
            if (st != ORBIQ_OK) return st;
            st = codec_backend.repack_q4_scales(staging_raw.ptr(), out.scales, out.M, out.K, stream);
            if (st != ORBIQ_OK) {
                set_err(err_out, "Drama3Weights: repack_q4_scales failed for " + name);
                return st;
            }
        } else {
            st = stream
                ? driver_->memcpy_htod_async(out.scales, tv->scales.data, tv->scales.size, stream)
                : driver_->memcpy_htod(out.scales, tv->scales.data, tv->scales.size);
            if (st != ORBIQ_OK) return st;
            if (tiled_s_bytes > tv->scales.size) {
                const size_t pad = tiled_s_bytes - tv->scales.size;
                st = stream
                    ? driver_->memset_d8_async(out.scales + tv->scales.size, 0u, pad, stream)
                    : driver_->memset_d8(out.scales + tv->scales.size, 0u, pad);
                if (st != ORBIQ_OK) return st;
            }
        }
    }
    return ORBIQ_OK;
}

orbiq_status_t Drama3Weights::build_semantic_head(
    const format::OmoeReader& reader,
    const Drama3Config&       cfg,
    cuda::StreamHandle        stream,
    std::vector<uint16_t>&    out_h_sem_embed_f16,
    std::string*              err_out
) {
    lm_head_view_ = find_any(reader, "lm_head.weight", "model.language_model.lm_head.weight");
    if (!lm_head_view_ && cfg.tie_word_embeddings) lm_head_view_ = embed_view_;
    if (!lm_head_view_) {
        set_err(err_out, "Drama3Weights: missing lm_head.weight");
        return ORBIQ_ERR_NOT_FOUND;
    }
    if (lm_head_view_->shape.size() != 2u ||
        static_cast<uint64_t>(lm_head_view_->shape[1]) != static_cast<uint64_t>(cfg.hidden_size)) {
        set_err(err_out, "Drama3Weights: lm_head.weight shape[1] != hidden_size");
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    const uint32_t H = cfg.hidden_size;
    const uint32_t sem_rows = cfg.semantic_head_rows();
    std::vector<uint32_t> row_ids;
    row_ids.reserve(sem_rows);
    row_ids.push_back(static_cast<uint32_t>(std::max(0, cfg.eos_token_id)));
    for (int32_t tid = cfg.semantic_start_id; tid <= cfg.semantic_end_id; ++tid) {
        row_ids.push_back(static_cast<uint32_t>(std::max(0, tid)));
    }

    std::vector<float>    row_f32(H, 0.0f);
    std::vector<uint16_t> h_sem_f16(static_cast<size_t>(sem_rows) * H, 0u);
    for (uint32_t r = 0u; r < sem_rows; ++r) {
        if (!decode_tensor_row_cpu(*lm_head_view_, h_lut_q4_, row_ids[r], row_f32.data())) {
            set_err(err_out, "Drama3Weights: failed decoding lm_head semantic row " + std::to_string(row_ids[r]));
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        uint16_t* dst = h_sem_f16.data() + static_cast<size_t>(r) * H;
        for (uint32_t d = 0u; d < H; ++d) dst[d] = f32_to_fp16_rne(row_f32[d]);
    }

    const size_t bytes = h_sem_f16.size() * sizeof(uint16_t);
    sem_head_ = Drama3LinearWeight{};
    sem_head_.codec_id = OMOE_CODEC_RAW;
    sem_head_.M        = sem_rows;
    sem_head_.K        = H;
    sem_head_.w_tiles  = alloc_slab(bytes);
    if (!sem_head_.w_tiles) {
        set_err(err_out, "Drama3Weights: VRAM OOM for semantic LM head");
        return ORBIQ_ERR_OOM;
    }
    orbiq_status_t st = driver_->memcpy_htod(sem_head_.w_tiles, h_sem_f16.data(), bytes);
    if (st != ORBIQ_OK) {
        set_err(err_out, "Drama3Weights: H2D failed for semantic LM head");
        return st;
    }

    // Upload GPU-resident semantic + EOS decode embeddings (`[semantic_start_id..semantic_end_id, eos_token_id]`, ~16 MiB)
    out_h_sem_embed_f16.clear();
    const uint64_t emb_vocab = (embed_view_ && embed_view_->shape.size() >= 2u &&
                                static_cast<uint64_t>(embed_view_->shape[1]) == H)
        ? static_cast<uint64_t>(embed_view_->shape[0])
        : 0ULL;
    const int32_t eos_id = cfg.eos_token_id;
    if (cfg.semantic_start_id >= 0 && cfg.semantic_end_id >= cfg.semantic_start_id && eos_id >= 0 &&
        static_cast<uint64_t>(cfg.semantic_end_id) < emb_vocab &&
        static_cast<uint64_t>(eos_id) < emb_vocab) {
        const uint32_t sem_count = static_cast<uint32_t>(cfg.semantic_end_id - cfg.semantic_start_id + 1);
        const uint32_t tot_rows  = sem_count + 1u;
        const size_t emb_bytes   = static_cast<size_t>(tot_rows) * H * sizeof(uint16_t);
        out_h_sem_embed_f16.resize(static_cast<size_t>(tot_rows) * H);

        if (embed_view_ == lm_head_view_ && sem_rows == tot_rows) {
            std::memcpy(out_h_sem_embed_f16.data(), h_sem_f16.data() + H,
                        static_cast<size_t>(sem_count) * H * sizeof(uint16_t));
            std::memcpy(out_h_sem_embed_f16.data() + static_cast<size_t>(sem_count) * H,
                        h_sem_f16.data(), static_cast<size_t>(H) * sizeof(uint16_t));
        } else {
            for (uint32_t r = 0u; r < sem_count; ++r) {
                const uint32_t tid = static_cast<uint32_t>(cfg.semantic_start_id + static_cast<int32_t>(r));
                if (!decode_tensor_row_cpu(*embed_view_, h_lut_q4_, tid, row_f32.data())) {
                    set_err(err_out, "Drama3Weights: failed decoding semantic embed row " + std::to_string(tid));
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
                uint16_t* dst = out_h_sem_embed_f16.data() + static_cast<size_t>(r) * H;
                for (uint32_t d = 0u; d < H; ++d) dst[d] = f32_to_fp16_rne(row_f32[d]);
            }
            if (!decode_tensor_row_cpu(*embed_view_, h_lut_q4_, static_cast<uint32_t>(eos_id), row_f32.data())) {
                set_err(err_out, "Drama3Weights: failed decoding EOS embed row " + std::to_string(eos_id));
                return ORBIQ_ERR_CORRUPT_FORMAT;
            }
            uint16_t* dst_eos = out_h_sem_embed_f16.data() + static_cast<size_t>(sem_count) * H;
            for (uint32_t d = 0u; d < H; ++d) dst_eos[d] = f32_to_fp16_rne(row_f32[d]);
        }

        d_sem_embed_f16_ = alloc_slab(emb_bytes);
        if (!d_sem_embed_f16_) {
            set_err(err_out, "Drama3Weights: VRAM OOM for GPU decode semantic embeddings");
            return ORBIQ_ERR_OOM;
        }
        st = stream
            ? driver_->memcpy_htod_async(d_sem_embed_f16_, out_h_sem_embed_f16.data(), emb_bytes, stream)
            : driver_->memcpy_htod(d_sem_embed_f16_, out_h_sem_embed_f16.data(), emb_bytes);
        if (st != ORBIQ_OK) {
            set_err(err_out, "Drama3Weights: H2D failed for GPU decode semantic embeddings");
            return st;
        }
        sem_embed_rows_     = tot_rows;
        sem_embed_start_id_ = cfg.semantic_start_id;
        sem_embed_end_id_   = cfg.semantic_end_id;
        sem_embed_eos_id_   = eos_id;
        sem_embed_eos_row_  = sem_count;
    }
    return ORBIQ_OK;
}

orbiq_status_t Drama3Weights::load(
    const format::OmoeReader&    reader,
    const Drama3Config&          cfg,
    const cuda::CudaDriver&      driver,
    cuda::CudaCodecBackend&      codec_backend,
    bool                         upload_embed_to_gpu,
    runtime::PinnedExpertStore&  out_expert_store,
    cuda::StreamHandle           stream,
    std::string*                 err_out,
    size_t                       i8_dense_extra_budget_bytes,
    DenseUnpackMode              dense_unpack_mode
) {
    reset();
    if (!reader.is_open() || !driver.is_open()) {
        set_err(err_out, "Drama3Weights::load requires open OmoeReader and CudaDriver");
        return ORBIQ_ERR_INVALID_ARG;
    }
    driver_ = &driver;
    size_t i8_budget_rem = i8_dense_extra_budget_bytes;
    const DenseUnpackMode umode = (i8_dense_extra_budget_bytes > 0u) ? dense_unpack_mode : DenseUnpackMode::None;

    // 1. Upload universal codec LUT tables from `.omoe`
    for (const auto& ct : reader.codec_tables()) {
        if (ct.codec_id == OMOE_CODEC_Q4_KWT_L16 && ct.data.data && ct.data.size > 0u) {
            if (d_lut_q4_.allocate(driver, ct.data.size) != ORBIQ_OK ||
                d_lut_q4_.copy_from_host(ct.data.data, ct.data.size) != ORBIQ_OK) {
                set_err(err_out, "Drama3Weights: failed uploading Q4_KWT_L16 LUT");
                reset();
                return ORBIQ_ERR_CUDA;
            }
            h_lut_q4_ = reinterpret_cast<const uint16_t*>(ct.data.data);
            q4_lut_   = cuda::CodecLutDevice::for_q4_l16(
                d_lut_q4_.ptr(), static_cast<uint32_t>(d_lut_q4_.size()), 1.0f);
        }
    }

    // 2. Locate embeddings & codebook embeddings (zero-copy mmap views)
    embed_view_ = find_any(reader, "model.language_model.embed_tokens.weight", "model.embed_tokens.weight");
    if (!embed_view_) {
        set_err(err_out, "Drama3Weights: missing model.language_model.embed_tokens.weight");
        reset();
        return ORBIQ_ERR_NOT_FOUND;
    }
    codebook_emb_view_ = reader.find_tensor("audio_decoder.codebook_embeddings.weight");
    if (codebook_emb_view_) {
        if (codebook_emb_view_->codec_id != OMOE_CODEC_RAW ||
            codebook_emb_view_->payload_dtype != OMOE_DTYPE_FLOAT16 ||
            codebook_emb_view_->shape.size() != 2u ||
            static_cast<uint64_t>(codebook_emb_view_->shape[1]) != static_cast<uint64_t>(cfg.hidden_size)) {
            set_err(err_out, "Drama3Weights: codebook_embeddings.weight must be RAW float16 [*, hidden_size]");
            reset();
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
    }

    // Single reusable staging buffer for GPU warp-tile repacking (freed when load() returns!)
    cuda::DeviceBuffer staging_raw;

    if (upload_embed_to_gpu) {
        const orbiq_status_t st = upload_linear_weight(
            reader, embed_view_->name, "", true, codec_backend, staging_raw, embed_gpu_, stream, err_out);
        if (st != ORBIQ_OK) { reset(); return st; }
    }

    // 3. Final norm, semantic LM head slice (`4097 x H` FP16 = 16 MiB), and GPU semantic decode embeddings
    std::vector<uint16_t> h_sem_embed_f16;
    orbiq_status_t st = upload_aux_vec(
        reader, "model.language_model.norm.weight", "model.norm.weight", true, false, final_norm_, stream, err_out);
    if (st != ORBIQ_OK) { reset(); return st; }

    st = build_semantic_head(reader, cfg, stream, h_sem_embed_f16, err_out);
    if (st != ORBIQ_OK) { reset(); return st; }

    // 4. Load all 40 backbone layers (Gated DeltaNet / Full Attention + Shared Expert + Router)
    layers_.resize(cfg.num_layers);
    for (uint32_t L = 0u; L < cfg.num_layers; ++L) {
        auto& ly = layers_[L];
        ly.is_full_attn  = (cfg.layer_is_full_attn[L] != 0u);
        ly.kv_layer_idx  = cfg.kv_layer_index[L];
        ly.gdn_layer_idx = cfg.gdn_layer_index[L];

        const std::string lm_pfx  = "model.language_model.layers." + std::to_string(L) + ".";
        const std::string mlp_pfx = "layers." + std::to_string(L) + ".";

        if ((st = upload_aux_vec(reader, lm_pfx + "input_layernorm.weight", mlp_pfx + "input_layernorm.weight",
                                 true, false, ly.input_norm, stream, err_out)) != ORBIQ_OK ||
            (st = upload_aux_vec(reader, mlp_pfx + "post_attention_layernorm.weight",
                                 lm_pfx + "post_attention_layernorm.weight",
                                 true, false, ly.post_norm, stream, err_out)) != ORBIQ_OK) {
            reset();
            return st;
        }

        if (!ly.is_full_attn) {
            if ((st = upload_linear_weight(reader, lm_pfx + "linear_attn.in_proj_qkv.weight", "", true,
                                           codec_backend, staging_raw, ly.gdn_in_qkv, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, lm_pfx + "linear_attn.in_proj_z.weight", "", true,
                                           codec_backend, staging_raw, ly.gdn_in_z, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, lm_pfx + "linear_attn.in_proj_a.weight", "", true,
                                           codec_backend, staging_raw, ly.gdn_in_a, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, lm_pfx + "linear_attn.in_proj_b.weight", "", true,
                                           codec_backend, staging_raw, ly.gdn_in_b, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, lm_pfx + "linear_attn.out_proj.weight", "", true,
                                           codec_backend, staging_raw, ly.gdn_out, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, lm_pfx + "linear_attn.conv1d.weight", "", true, false,
                                     ly.gdn_conv_w, stream, err_out)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, lm_pfx + "linear_attn.A_log", "", true, false,
                                     ly.gdn_a_log, stream, err_out)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, lm_pfx + "linear_attn.dt_bias", "", true, false,
                                     ly.gdn_dt_bias, stream, err_out)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, lm_pfx + "linear_attn.norm.weight", "", true, false,
                                     ly.gdn_norm, stream, err_out)) != ORBIQ_OK) {
                reset();
                return st;
            }
        } else {
            if ((st = upload_linear_weight(reader, lm_pfx + "self_attn.q_proj.weight", "", true,
                                           codec_backend, staging_raw, ly.attn_q, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, lm_pfx + "self_attn.k_proj.weight", "", true,
                                           codec_backend, staging_raw, ly.attn_k, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, lm_pfx + "self_attn.v_proj.weight", "", true,
                                           codec_backend, staging_raw, ly.attn_v, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, lm_pfx + "self_attn.o_proj.weight", "", true,
                                           codec_backend, staging_raw, ly.attn_o, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, lm_pfx + "self_attn.q_norm.weight", "", false, false,
                                     ly.attn_q_norm, stream, err_out)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, lm_pfx + "self_attn.k_norm.weight", "", false, false,
                                     ly.attn_k_norm, stream, err_out)) != ORBIQ_OK) {
                reset();
                return st;
            }
        }

        // MoE router + shared expert
        if ((st = upload_linear_weight(reader, mlp_pfx + "mlp.router.weight", lm_pfx + "mlp.gate.weight", true,
                                       codec_backend, staging_raw, ly.moe_router, stream, err_out)) != ORBIQ_OK ||
            (st = upload_aux_vec(reader, mlp_pfx + "mlp.shared_expert_gate.weight",
                                 lm_pfx + "mlp.shared_expert_gate.weight",
                                 false, true, ly.moe_shared_gate, stream, err_out)) != ORBIQ_OK ||
            (st = upload_linear_weight(reader, mlp_pfx + "mlp.shared_expert.gate_proj",
                                       lm_pfx + "mlp.shared_expert.gate_proj.weight", true,
                                       codec_backend, staging_raw, ly.moe_shared_w1, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
            (st = upload_linear_weight(reader, mlp_pfx + "mlp.shared_expert.up_proj",
                                       lm_pfx + "mlp.shared_expert.up_proj.weight", true,
                                       codec_backend, staging_raw, ly.moe_shared_w3, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
            (st = upload_linear_weight(reader, mlp_pfx + "mlp.shared_expert.down_proj",
                                       lm_pfx + "mlp.shared_expert.down_proj.weight", true,
                                       codec_backend, staging_raw, ly.moe_shared_w2, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK) {
            reset();
            return st;
        }

        // Capture layer-level routed MoE codec, RHT seeds, and LUT metadata from expert 0
        const auto* e0_g = reader.find_tensor(mlp_pfx + "mlp.experts.0.gate_proj");
        const auto* e0_d = reader.find_tensor(mlp_pfx + "mlp.experts.0.down_proj");
        if (e0_g && e0_d) {
            ly.has_routed_moe   = true;
            ly.routed_codec     = e0_g->codec_id;
            ly.routed_rht_mode  = e0_g->rht_mode;
            ly.routed_in_seed   = e0_g->rht_seed;
            ly.routed_down_seed = e0_d->rht_seed;
            if (ly.routed_codec == OMOE_CODEC_Q2_IHT_F12) {
                ly.routed_lut = cuda::CodecLutDevice::for_alu_f12(
                    e0_g->gamma,
                    e0_g->metadata.trellis_l ? e0_g->metadata.trellis_l : 16u,
                    e0_g->metadata.fold_sh ? e0_g->metadata.fold_sh : 5u);
            } else if (ly.routed_codec == OMOE_CODEC_Q4_KWT_L16) {
                ly.routed_lut = q4_lut_;
                ly.routed_lut.gamma = e0_g->gamma;
            }
        }
    }

    // 5. Load 13-layer Codebook-MTP (4 shared enrichment + 9 residual acoustic layers)
    if (cfg.mtp.enabled) {
        const uint32_t n_sh  = cfg.mtp.shared_enrichment_layers;
        const uint32_t n_res = cfg.mtp.residual_layers;
        const uint32_t H     = cfg.hidden_size;
        const uint32_t rv    = std::max<uint32_t>(1u, cfg.mtp.residual_vocab_size);
        mtp_layers_.resize(n_sh + n_res);

        for (uint32_t idx = 0u; idx < n_sh + n_res; ++idx) {
            auto& ml = mtp_layers_[idx];
            ml.is_shared    = (idx < n_sh);
            ml.local_idx    = ml.is_shared ? idx : (idx - n_sh);
            ml.kv_layer_idx = cfg.num_full_attn_layers + idx;

            const std::string pfx = ml.is_shared
                ? ("audio_decoder_mtp_shared.layers." + std::to_string(ml.local_idx) + ".")
                : ("audio_decoder_mtp.layers." + std::to_string(ml.local_idx) + ".");

            const std::string emb_key = pfx + (ml.is_shared ? "semantic_embedding.weight" : "codebook_embedding.weight");
            ml.emb_view = reader.find_tensor(emb_key);
            if (!ml.emb_view || ml.emb_view->shape.size() != 2u || !ml.emb_view->payload.data ||
                ml.emb_view->codec_id != OMOE_CODEC_RAW ||
                (ml.emb_view->payload_dtype != OMOE_DTYPE_FLOAT16 &&
                 ml.emb_view->payload_dtype != OMOE_DTYPE_FLOAT32) ||
                static_cast<uint64_t>(ml.emb_view->shape[1]) != static_cast<uint64_t>(H)) {
                set_err(err_out, "Drama3Weights: invalid or missing MTP embedding " + emb_key);
                reset();
                return ORBIQ_ERR_CORRUPT_FORMAT;
            }
            ml.emb_vocab_rows = static_cast<uint32_t>(ml.emb_view->shape[0]);

            // Keep 4096-row semantic embeddings (shared 0..3 & res 0) on host mmap (saves 80 MiB VRAM);
            // keep <= 32 MiB of residual codebook embeddings (res 1..8) resident in VRAM for 0-sync GPU MTP!
            constexpr size_t kMtpCbEmbedBudgetBytes = 32ULL * 1024ULL * 1024ULL;
            if (ml.is_shared || ml.local_idx == 0u) {
                ml.emb_on_host = true;
            } else {
                const uint32_t rows = std::min<uint32_t>(rv, ml.emb_vocab_rows);
                ml.emb_vocab_rows = rows;
                const size_t bytes = static_cast<size_t>(rows) * H * sizeof(uint16_t);
                if (mtp_cb_embed_bytes_ + bytes <= kMtpCbEmbedBudgetBytes) {
                    ml.emb_on_host = false;
                    ml.d_emb_f16 = alloc_slab(bytes);
                    if (!ml.d_emb_f16) {
                        set_err(err_out, "Drama3Weights: VRAM OOM for MTP residual embedding");
                        reset();
                        return ORBIQ_ERR_OOM;
                    }
                    if (ml.emb_view->payload_dtype == OMOE_DTYPE_FLOAT16) {
                        st = stream
                            ? driver.memcpy_htod_async(ml.d_emb_f16, ml.emb_view->payload.data, bytes, stream)
                            : driver.memcpy_htod(ml.d_emb_f16, ml.emb_view->payload.data, bytes);
                    } else {
                        std::vector<uint16_t> tmp(static_cast<size_t>(rows) * H);
                        const float* src = reinterpret_cast<const float*>(ml.emb_view->payload.data);
                        for (size_t i = 0u; i < tmp.size(); ++i) tmp[i] = f32_to_fp16_rne(src[i]);
                        st = driver.memcpy_htod(ml.d_emb_f16, tmp.data(), bytes);
                    }
                    if (st != ORBIQ_OK) { reset(); return st; }
                    mtp_cb_embed_bytes_ += bytes;
                } else {
                    ml.emb_on_host = true;
                }
            }

            if ((st = upload_aux_vec(reader, pfx + "enorm.weight", "", true, false, ml.enorm, stream, err_out)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, pfx + "hnorm.weight", "", true, false, ml.hnorm, stream, err_out)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, pfx + "final_layernorm.weight", "", true, false, ml.final_norm, stream, err_out)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, pfx + "transformer_layer.attention_norm.weight", "", true, false, ml.attn_norm, stream, err_out)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, pfx + "transformer_layer.ffn_norm.weight", "", true, false, ml.ffn_norm, stream, err_out)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, pfx + "transformer_layer.attention.q_norm.weight", "", false, false, ml.q_norm, stream, err_out)) != ORBIQ_OK ||
                (st = upload_aux_vec(reader, pfx + "transformer_layer.attention.k_norm.weight", "", false, false, ml.k_norm, stream, err_out)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, pfx + "eh_proj.weight", "", true, codec_backend, staging_raw, ml.eh_proj, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, pfx + "transformer_layer.attention.wqkv.weight", "", true, codec_backend, staging_raw, ml.wqkv, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, pfx + "transformer_layer.attention.wo.weight", "", true, codec_backend, staging_raw, ml.wo, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, pfx + "transformer_layer.feed_forward.w1.weight", "", true, codec_backend, staging_raw, ml.w1, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, pfx + "transformer_layer.feed_forward.w2.weight", "", true, codec_backend, staging_raw, ml.w2, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK ||
                (st = upload_linear_weight(reader, pfx + "transformer_layer.feed_forward.w3.weight", "", true, codec_backend, staging_raw, ml.w3, stream, err_out, true, &i8_budget_rem, umode)) != ORBIQ_OK) {
                reset();
                return st;
            }

            // Upload truncated [residual_vocab_size=1024, H] acoustic head quantized to I8_b256 DP4A (halves VRAM!)
            if (!ml.is_shared) {
                const std::string hkey = "audio_decoder_mtp.heads." + std::to_string(ml.local_idx) + ".weight";
                const auto* htv = reader.find_tensor(hkey);
                if (!htv || htv->shape.size() < 2u || !htv->payload.data) {
                    set_err(err_out, "Drama3Weights: missing MTP acoustic head " + hkey);
                    reset();
                    return ORBIQ_ERR_NOT_FOUND;
                }
                const uint32_t h_rows = std::min<uint32_t>(rv, static_cast<uint32_t>(htv->shape[0]));
                const size_t h_bytes = static_cast<size_t>(h_rows) * H * sizeof(uint16_t);
                ml.head_res = Drama3LinearWeight{};
                ml.head_res.codec_id = OMOE_CODEC_RAW;
                ml.head_res.rht_mode = OMOE_RHT_NONE;
                ml.head_res.rht_seed = 0ULL;
                ml.head_res.M        = h_rows;
                ml.head_res.K        = H;

                if (H >= 256u && (H % 256u) == 0u) {
                    const size_t n_b256   = static_cast<size_t>(H >> 8u);
                    const size_t i8_bytes = static_cast<size_t>(h_rows) * H;
                    const size_t sc_bytes = static_cast<size_t>(h_rows) * n_b256 * sizeof(uint16_t);
                    if (staging_raw.size() < h_bytes) {
                        if (stream) (void)driver.stream_synchronize(stream);
                        const orbiq_status_t ast = staging_raw.allocate(driver, align_up_256(h_bytes));
                        if (ast != ORBIQ_OK) {
                            set_err(err_out, "Drama3Weights: staging VRAM OOM for MTP head " + hkey);
                            reset();
                            return ast;
                        }
                    }
                    ml.head_res.w_tiles = alloc_slab(i8_bytes);
                    ml.head_res.scales  = alloc_slab(sc_bytes);
                    if (!ml.head_res.w_tiles || !ml.head_res.scales) {
                        set_err(err_out, "Drama3Weights: VRAM OOM for I8 MTP head " + hkey);
                        reset();
                        return ORBIQ_ERR_OOM;
                    }
                    if (htv->codec_id == OMOE_CODEC_RAW && htv->payload_dtype == OMOE_DTYPE_FLOAT16) {
                        st = stream
                            ? driver.memcpy_htod_async(staging_raw.ptr(), htv->payload.data, h_bytes, stream)
                            : driver.memcpy_htod(staging_raw.ptr(), htv->payload.data, h_bytes);
                    } else {
                        std::vector<float> rf(H);
                        std::vector<uint16_t> hf(static_cast<size_t>(h_rows) * H);
                        for (uint32_t r = 0u; r < h_rows; ++r) {
                            if (!decode_tensor_row_cpu(*htv, h_lut_q4_, r, rf.data())) {
                                set_err(err_out, "Drama3Weights: failed decoding MTP head " + hkey);
                                reset();
                                return ORBIQ_ERR_CORRUPT_FORMAT;
                            }
                            for (uint32_t d = 0u; d < H; ++d) hf[static_cast<size_t>(r) * H + d] = f32_to_fp16_rne(rf[d]);
                        }
                        st = driver.memcpy_htod(staging_raw.ptr(), hf.data(), h_bytes);
                    }
                    if (st != ORBIQ_OK) { reset(); return st; }
                    st = codec_backend.pack_f16_to_i8_b256(
                        staging_raw.ptr(), ml.head_res.w_tiles, ml.head_res.scales, h_rows, H, stream);
                    if (st != ORBIQ_OK) {
                        set_err(err_out, "Drama3Weights: pack_f16_to_i8_b256 failed for " + hkey + ": " + codec_backend.last_error());
                        reset();
                        return st;
                    }
                    ml.head_res.unpack_mode = DenseUnpackMode::I8_b256;
                } else {
                    ml.head_res.w_tiles = alloc_slab(h_bytes);
                    if (!ml.head_res.w_tiles) {
                        set_err(err_out, "Drama3Weights: VRAM OOM for MTP head " + hkey);
                        reset();
                        return ORBIQ_ERR_OOM;
                    }
                    if (htv->codec_id == OMOE_CODEC_RAW && htv->payload_dtype == OMOE_DTYPE_FLOAT16) {
                        st = stream
                            ? driver.memcpy_htod_async(ml.head_res.w_tiles, htv->payload.data, h_bytes, stream)
                            : driver.memcpy_htod(ml.head_res.w_tiles, htv->payload.data, h_bytes);
                    } else {
                        std::vector<float> rf(H);
                        std::vector<uint16_t> hf(static_cast<size_t>(h_rows) * H);
                        for (uint32_t r = 0u; r < h_rows; ++r) {
                            if (!decode_tensor_row_cpu(*htv, h_lut_q4_, r, rf.data())) {
                                set_err(err_out, "Drama3Weights: failed decoding MTP head " + hkey);
                                reset();
                                return ORBIQ_ERR_CORRUPT_FORMAT;
                            }
                            for (uint32_t d = 0u; d < H; ++d) hf[static_cast<size_t>(r) * H + d] = f32_to_fp16_rne(rf[d]);
                        }
                        st = driver.memcpy_htod(ml.head_res.w_tiles, hf.data(), h_bytes);
                    }
                    if (st != ORBIQ_OK) { reset(); return st; }
                }
            }
        }
    }

    // 5B. Optional Zero-VRAM Pinned Host UVA Decode Embeddings (codebook_embeddings + host MTP embeddings)
    // Enables 100% GPU-side Zero-Sync Single-Graph Decode without spending any precious Tier-H VRAM!
    if (driver.device_info().can_map_host_memory != 0 && std::getenv("ORBIQ_DISABLE_UVA") == nullptr) {
        const uint32_t H_dim = cfg.hidden_size;
        size_t total_uva_bytes = 0u;
        size_t cb_off = 0u, cb_copy_bytes = 0u, cb_src_byte_off = 0u;
        uint32_t cb_start = 0u, cb_rows = 0u;
        if (codebook_emb_view_ && codebook_emb_view_->payload.data && codebook_emb_view_->shape.size() >= 1u &&
            codebook_emb_view_->shape[0] > 0) {
            const uint32_t tot_cb_rows = static_cast<uint32_t>(codebook_emb_view_->shape[0]);
            const uint32_t stride = cfg.mtp.codebook_size;
            cb_start = (cfg.mtp.vq_backbone_codebooks > 0u && stride > 0u && tot_cb_rows > stride) ? 1u : 0u;
            cb_rows = tot_cb_rows - cb_start * stride;
            cb_src_byte_off = static_cast<size_t>(cb_start) * stride * H_dim * sizeof(uint16_t);
            cb_copy_bytes = static_cast<size_t>(cb_rows) * H_dim * sizeof(uint16_t);
            if (cb_src_byte_off + cb_copy_bytes <= codebook_emb_view_->payload.size) {
                cb_off = total_uva_bytes;
                total_uva_bytes += align_up_256(cb_copy_bytes);
            } else {
                cb_rows = 0u;
                cb_copy_bytes = 0u;
            }
        }

        std::vector<size_t> mtp_uva_offs(mtp_layers_.size(), 0u);
        std::vector<size_t> mtp_uva_bytes(mtp_layers_.size(), 0u);
        for (size_t idx = 0u; idx < mtp_layers_.size(); ++idx) {
            const auto& ml = mtp_layers_[idx];
            if (!ml.emb_on_host || !ml.emb_view || !ml.emb_view->payload.data || ml.emb_vocab_rows == 0u) continue;
            const size_t bytes = static_cast<size_t>(ml.emb_vocab_rows) * H_dim * sizeof(uint16_t);
            mtp_uva_offs[idx] = total_uva_bytes;
            mtp_uva_bytes[idx] = bytes;
            total_uva_bytes += align_up_256(bytes);
        }

        if (total_uva_bytes > 0u &&
            h_decode_uva_emb_.allocate(
                driver, total_uva_bytes,
                cuda::kCuMemHostAllocPortable | cuda::kCuMemHostAllocDevicemap) == ORBIQ_OK &&
            h_decode_uva_emb_.host_ptr() != nullptr && h_decode_uva_emb_.device_ptr() != 0ULL) {
            uint8_t* h_base = static_cast<uint8_t*>(h_decode_uva_emb_.host_ptr());
            const cuda::DevicePtr d_base = h_decode_uva_emb_.device_ptr();
            if (cb_copy_bytes > 0u) {
                std::memcpy(h_base + cb_off,
                            codebook_emb_view_->payload.data + cb_src_byte_off,
                            cb_copy_bytes);
                d_cb_emb_uva_        = d_base + cb_off;
                cb_emb_uva_start_cb_ = cb_start;
                cb_emb_uva_rows_     = cb_rows;
            }
            for (size_t idx = 0u; idx < mtp_layers_.size(); ++idx) {
                if (mtp_uva_bytes[idx] == 0u) continue;
                auto& ml = mtp_layers_[idx];
                uint16_t* dst = reinterpret_cast<uint16_t*>(h_base + mtp_uva_offs[idx]);
                if (ml.emb_view->payload_dtype == OMOE_DTYPE_FLOAT16) {
                    std::memcpy(dst, ml.emb_view->payload.data, mtp_uva_bytes[idx]);
                } else if (ml.emb_view->payload_dtype == OMOE_DTYPE_FLOAT32) {
                    const float* src = reinterpret_cast<const float*>(ml.emb_view->payload.data);
                    const size_t elems = static_cast<size_t>(ml.emb_vocab_rows) * H_dim;
                    for (size_t i = 0u; i < elems; ++i) dst[i] = f32_to_fp16_rne(src[i]);
                }
                ml.d_emb_uva_f16 = d_base + mtp_uva_offs[idx];
            }
        } else {
            h_decode_uva_emb_.free();
        }
    }

    // 6. Index all routed MoE experts into PinnedExpertStore & compute exact tiled ExpertSlotLayout
    st = out_expert_store.init_from_omoe(reader, cfg.num_layers, cfg.num_experts, err_out);
    if (st != ORBIQ_OK) { reset(); return st; }

    uint64_t max_gw = 0ULL, max_gs = 0ULL;
    uint64_t max_uw = 0ULL, max_us = 0ULL;
    uint64_t max_dw = 0ULL, max_ds = 0ULL;
    for (uint32_t L = 0u; L < cfg.num_layers; ++L) {
        for (uint32_t E = 0u; E < cfg.num_experts; ++E) {
            const auto* ed = out_expert_store.find(L, E);
            if (!ed) continue;
            max_gw = std::max(max_gw, compute_tiled_payload_bytes(ed->codec_id, ed->n_active, ed->k_hidden, ed->gw_bytes));
            max_gs = std::max(max_gs, compute_tiled_scales_bytes(ed->codec_id, ed->n_active, ed->k_hidden, ed->gs_bytes));
            max_uw = std::max(max_uw, compute_tiled_payload_bytes(ed->codec_id, ed->n_active, ed->k_hidden, ed->uw_bytes));
            max_us = std::max(max_us, compute_tiled_scales_bytes(ed->codec_id, ed->n_active, ed->k_hidden, ed->us_bytes));
            max_dw = std::max(max_dw, compute_tiled_payload_bytes(ed->codec_id, ed->k_hidden, ed->down_padded_k, ed->dw_bytes));
            max_ds = std::max(max_ds, compute_tiled_scales_bytes(ed->codec_id, ed->k_hidden, ed->down_padded_k, ed->ds_bytes));
        }
    }
    expert_slot_layout_ = runtime::ExpertSlotLayout::compute(max_gw, max_gs, max_uw, max_us, max_dw, max_ds);

    if (stream) {
        st = driver.stream_synchronize(stream);
        if (st != ORBIQ_OK) { reset(); return st; }
    } else {
        st = driver.ctx_synchronize();
        if (st != ORBIQ_OK) { reset(); return st; }
    }

    loaded_ = true;
    return ORBIQ_OK;
}

} // namespace orbiq::models::drama3
