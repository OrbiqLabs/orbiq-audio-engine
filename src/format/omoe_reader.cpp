#include "format/omoe_reader.h"

#include "core/crc32.h"
#include "core/sha256.h"

#include <cstring>
#include <limits>
#include <unordered_set>

namespace orbiq::format {
namespace {

uint32_t rd_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t rd_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(rd_u32_le(p)) |
           (static_cast<uint64_t>(rd_u32_le(p + 4u)) << 32u);
}

bool parse_int64_array(core::JsonCursor& cur, std::vector<int64_t>& out, std::string* err_out) {
    out.clear();
    if (!cur.consume('[')) {
        if (err_out) *err_out = "OmoeReader: expected '[' for int array";
        return false;
    }
    if (cur.consume(']')) return true;
    while (true) {
        int64_t v = 0;
        if (!cur.parse_int64(v, err_out)) return false;
        out.push_back(v);
        if (cur.consume(',')) continue;
        if (cur.consume(']')) return true;
        if (err_out) *err_out = "OmoeReader: expected ',' or ']' in int array";
        return false;
    }
}

bool parse_codec_table_entry(core::JsonCursor& cur, OmoeCodecTableView& out, std::string* err_out) {
    out = OmoeCodecTableView{};
    if (!cur.consume('{')) {
        if (err_out) *err_out = "OmoeReader: expected '{' in codec_tables";
        return false;
    }
    if (cur.consume('}')) return true;
    std::string k;
    while (true) {
        if (!cur.parse_string(k, err_out)) return false;
        if (!cur.consume(':')) {
            if (err_out) *err_out = "OmoeReader: expected ':' in codec_table";
            return false;
        }
        if (k == "codec_id") {
            if (!cur.parse_string(out.codec_id_str, err_out)) return false;
            out.codec_id = parse_omoe_codec_id(out.codec_id_str);
        } else if (k == "variant") {
            if (!cur.parse_string(out.variant, err_out)) return false;
        } else if (k == "offset") {
            if (!cur.parse_uint64(out.offset, err_out)) return false;
        } else if (k == "nbytes") {
            if (!cur.parse_uint64(out.nbytes, err_out)) return false;
        } else if (k == "gamma") {
            if (!cur.parse_double(out.gamma, err_out)) return false;
        } else if (k == "dtype") {
            if (!cur.parse_string(out.dtype_str, err_out)) return false;
            out.dtype = parse_omoe_dtype(out.dtype_str);
        } else if (k == "shape") {
            if (!parse_int64_array(cur, out.shape, err_out)) return false;
        } else if (k == "sha256") {
            if (!cur.parse_string(out.sha256, err_out)) return false;
        } else {
            if (!cur.skip_value(err_out)) return false;
        }
        if (cur.consume(',')) continue;
        if (cur.consume('}')) return true;
        if (err_out) *err_out = "OmoeReader: expected ',' or '}' in codec_table";
        return false;
    }
}

bool parse_tensor_metadata(core::JsonCursor& cur, OmoeTensorMetadata& md, std::string* err_out) {
    md = OmoeTensorMetadata{};
    if (!cur.consume('{')) {
        if (err_out) *err_out = "OmoeReader: expected '{' for tensor metadata";
        return false;
    }
    if (cur.consume('}')) return true;
    std::string k;
    while (true) {
        if (!cur.parse_string(k, err_out)) return false;
        if (!cur.consume(':')) {
            if (err_out) *err_out = "OmoeReader: expected ':' in tensor metadata";
            return false;
        }
        auto read_u32 = [&](uint32_t& dst) -> bool {
            uint64_t tmp = 0ULL;
            if (!cur.parse_uint64(tmp, err_out)) return false;
            if (tmp > std::numeric_limits<uint32_t>::max()) {
                if (err_out) *err_out = "OmoeReader: metadata uint32 value overflows 32 bits";
                return false;
            }
            dst = static_cast<uint32_t>(tmp);
            return true;
        };
        if (k == "zero_skip") {
            if (!cur.parse_bool(md.zero_skip, err_out)) return false;
        } else if (k == "n_active") {
            if (!read_u32(md.n_active)) return false;
        } else if (k == "n_zero") {
            if (!read_u32(md.n_zero)) return false;
        } else if (k == "orig_inter") {
            if (!read_u32(md.orig_inter)) return false;
        } else if (k == "down_padded_k") {
            if (!read_u32(md.down_padded_k)) return false;
        } else if (k == "n_states") {
            if (!read_u32(md.n_states)) return false;
        } else if (k == "tr_mask") {
            if (!read_u32(md.tr_mask)) return false;
        } else if (k == "w_shift") {
            if (!read_u32(md.w_shift)) return false;
        } else if (k == "smem_lut_bytes") {
            if (!read_u32(md.smem_lut_bytes)) return false;
        } else if (k == "trellis_l") {
            if (!read_u32(md.trellis_l)) return false;
        } else if (k == "f_sh" || k == "fold_sh") {
            if (!read_u32(md.fold_sh)) return false;
        } else if (k == "bias") {
            if (!read_u32(md.bias)) return false;
        } else if (k == "rms_alpha") {
            if (!cur.parse_double(md.rms_alpha, err_out)) return false;
        } else if (k == "mask_tensor") {
            if (!cur.parse_string(md.mask_tensor, err_out)) return false;
        } else {
            if (!cur.skip_value(err_out)) return false;
        }
        if (cur.consume(',')) continue;
        if (cur.consume('}')) return true;
        if (err_out) *err_out = "OmoeReader: expected ',' or '}' in tensor metadata";
        return false;
    }
}

bool parse_tensor_entry(core::JsonCursor& cur, OmoeTensorView& out, std::string* err_out) {
    out = OmoeTensorView{};
    if (!cur.consume('{')) {
        if (err_out) *err_out = "OmoeReader: expected '{' in tensors array";
        return false;
    }
    if (cur.consume('}')) return true;
    std::string k;
    while (true) {
        if (!cur.parse_string(k, err_out)) return false;
        if (!cur.consume(':')) {
            if (err_out) *err_out = "OmoeReader: expected ':' in tensor entry";
            return false;
        }
        if (k == "name") {
            if (!cur.parse_string(out.name, err_out)) return false;
        } else if (k == "role") {
            if (!cur.parse_string(out.role_str, err_out)) return false;
            out.role = parse_omoe_role(out.role_str);
        } else if (k == "codec_id") {
            if (!cur.parse_string(out.codec_id_str, err_out)) return false;
            out.codec_id = parse_omoe_codec_id(out.codec_id_str);
        } else if (k == "variant") {
            if (!cur.parse_string(out.variant, err_out)) return false;
        } else if (k == "shape") {
            if (!parse_int64_array(cur, out.shape, err_out)) return false;
        } else if (k == "orig_shape") {
            if (!parse_int64_array(cur, out.orig_shape, err_out)) return false;
        } else if (k == "rht_seed") {
            if (!cur.parse_uint64(out.rht_seed, err_out)) return false;
        } else if (k == "rht_mode") {
            if (!cur.parse_string(out.rht_mode_str, err_out)) return false;
            out.rht_mode = parse_omoe_rht_mode(out.rht_mode_str);
        } else if (k == "gamma") {
            if (!cur.parse_double(out.gamma, err_out)) return false;
        } else if (k == "bpw_linear") {
            if (!cur.parse_double(out.bpw_linear, err_out)) return false;
        } else if (k == "payload_offset") {
            if (!cur.parse_uint64(out.payload_offset, err_out)) return false;
        } else if (k == "payload_nbytes") {
            if (!cur.parse_uint64(out.payload_nbytes, err_out)) return false;
        } else if (k == "payload_dtype") {
            if (!cur.parse_string(out.payload_dtype_str, err_out)) return false;
            out.payload_dtype = parse_omoe_dtype(out.payload_dtype_str);
        } else if (k == "payload_shape") {
            if (!parse_int64_array(cur, out.payload_shape, err_out)) return false;
        } else if (k == "scales_offset") {
            if (!cur.parse_uint64(out.scales_offset, err_out)) return false;
        } else if (k == "scales_nbytes") {
            if (!cur.parse_uint64(out.scales_nbytes, err_out)) return false;
        } else if (k == "scales_dtype") {
            if (!cur.parse_string(out.scales_dtype_str, err_out)) return false;
            out.scales_dtype = parse_omoe_dtype(out.scales_dtype_str);
        } else if (k == "scales_shape") {
            if (!parse_int64_array(cur, out.scales_shape, err_out)) return false;
        } else if (k == "extra_offset") {
            if (!cur.parse_uint64(out.extra_offset, err_out)) return false;
        } else if (k == "extra_nbytes") {
            if (!cur.parse_uint64(out.extra_nbytes, err_out)) return false;
        } else if (k == "sha256") {
            if (!cur.parse_string(out.sha256, err_out)) return false;
        } else if (k == "metadata") {
            if (!parse_tensor_metadata(cur, out.metadata, err_out)) return false;
        } else {
            if (!cur.skip_value(err_out)) return false;
        }
        if (cur.consume(',')) continue;
        if (cur.consume('}')) return true;
        if (err_out) *err_out = "OmoeReader: expected ',' or '}' in tensor entry";
        return false;
    }
}

bool validate_chunk_bounds(
    const core::MmapFile& mmap,
    uint64_t              payload_offset,
    uint64_t              offset,
    uint64_t              nbytes,
    TensorSpan&           out_span,
    std::string*          err_out,
    const char*           label
) {
    out_span = TensorSpan{};
    if (nbytes == 0u) return true;
    const uint64_t fsz = static_cast<uint64_t>(mmap.size());
    if (offset < payload_offset || (offset % OMOE_ALIGNMENT) != 0u) {
        if (err_out) {
            *err_out = std::string("OmoeReader: misaligned or pre-payload chunk offset for ") + label;
        }
        return false;
    }
    if (offset > fsz || nbytes > fsz - offset) {
        if (err_out) {
            *err_out = std::string("OmoeReader: out-of-bounds chunk slice for ") + label;
        }
        return false;
    }
    const auto sp = mmap.slice(offset, nbytes);
    if (sp.size() != static_cast<size_t>(nbytes)) {
        if (err_out) {
            *err_out = std::string("OmoeReader: failed slicing mmap region for ") + label;
        }
        return false;
    }
    out_span = TensorSpan{sp.data(), sp.size()};
    return true;
}

bool validate_tensor_byte_sizes(const OmoeTensorView& tv, std::string* err_out) {
    for (int64_t d : tv.shape) {
        if (d < 0) {
            if (err_out) *err_out = "OmoeReader: negative shape dim for " + tv.name;
            return false;
        }
    }
    for (int64_t d : tv.orig_shape) {
        if (d < 0) {
            if (err_out) *err_out = "OmoeReader: negative orig_shape dim for " + tv.name;
            return false;
        }
    }

    if (tv.codec_id == OMOE_CODEC_RAW) {
        if (tv.shape.empty()) return true;
        uint64_t numel = 1ULL;
        for (int64_t d : tv.shape) {
            const uint64_t ud = static_cast<uint64_t>(d);
            if (ud == 0ULL) {
                numel = 0ULL;
                break;
            }
            if (numel > UINT64_MAX / ud) {
                if (err_out) *err_out = "OmoeReader: RAW tensor shape overflow for " + tv.name;
                return false;
            }
            numel *= ud;
        }
        if (numel > 0ULL) {
            const uint64_t eb = static_cast<uint64_t>(dtype_element_bytes(tv.payload_dtype));
            if (eb == 0ULL) {
                if (err_out) *err_out = "OmoeReader: unknown RAW payload_dtype for " + tv.name;
                return false;
            }
            if (numel > UINT64_MAX / eb || tv.payload_nbytes < numel * eb) {
                if (err_out) {
                    *err_out = "OmoeReader: RAW payload_nbytes smaller than declared shape*dtype for " + tv.name;
                }
                return false;
            }
        }
        return true;
    }

    if (tv.codec_id == OMOE_CODEC_Q2_IHT_F12) {
        if (tv.shape.size() != 2u) {
            if (err_out) *err_out = "OmoeReader: Q2_IHT_F12 tensor must be 2D: " + tv.name;
            return false;
        }
        const uint64_t M = static_cast<uint64_t>(tv.shape[0]);
        const uint64_t K = static_cast<uint64_t>(tv.shape[1]);
        if (M == 0ULL || K == 0ULL) return true;
        if ((K % 16ULL) != 0ULL) {
            if (err_out) *err_out = "OmoeReader: Q2_IHT_F12 K not divisible by 16 for " + tv.name;
            return false;
        }
        const uint64_t row_bytes = (K / 16ULL) * 4ULL;
        if (M > UINT64_MAX / row_bytes || tv.payload_nbytes < M * row_bytes) {
            if (err_out) *err_out = "OmoeReader: Q2_IHT_F12 payload_nbytes too small for " + tv.name;
            return false;
        }
        if (M > UINT64_MAX / 2ULL || tv.scales_nbytes < M * 2ULL) {
            if (err_out) *err_out = "OmoeReader: Q2_IHT_F12 scales_nbytes too small for " + tv.name;
            return false;
        }
        return true;
    }

    if (tv.codec_id == OMOE_CODEC_Q4_KWT_L16) {
        if (tv.shape.size() != 2u) {
            if (err_out) *err_out = "OmoeReader: Q4_KWT_L16 tensor must be 2D: " + tv.name;
            return false;
        }
        const uint64_t M = static_cast<uint64_t>(tv.shape[0]);
        const uint64_t K = static_cast<uint64_t>(tv.shape[1]);
        if (M == 0ULL || K == 0ULL) return true;
        if ((K % 256ULL) != 0ULL) {
            if (err_out) *err_out = "OmoeReader: Q4_KWT_L16 K not divisible by 256 for " + tv.name;
            return false;
        }
        const uint64_t row_bytes = (K / 8ULL) * 4ULL;
        const uint64_t sc_row_bytes = (K / 256ULL) * 2ULL;
        if (M > UINT64_MAX / row_bytes || tv.payload_nbytes < M * row_bytes) {
            if (err_out) *err_out = "OmoeReader: Q4_KWT_L16 payload_nbytes too small for " + tv.name;
            return false;
        }
        if (M > UINT64_MAX / sc_row_bytes || tv.scales_nbytes < M * sc_row_bytes) {
            if (err_out) *err_out = "OmoeReader: Q4_KWT_L16 scales_nbytes too small for " + tv.name;
            return false;
        }
        return true;
    }

    return true;
}

} // namespace

void OmoeReader::close() noexcept {
    name_index_.clear();
    tensors_.clear();
    codec_tables_.clear();
    header_ = OmoeHeaderInfo{};
    mmap_.close();
    open_ = false;
}

OmoeReader::OmoeReader(OmoeReader&& other)
    : open_(other.open_),
      mmap_(std::move(other.mmap_)),
      header_(std::move(other.header_)),
      codec_tables_(std::move(other.codec_tables_)),
      tensors_(std::move(other.tensors_)),
      name_index_(std::move(other.name_index_)) {
    other.open_ = false;
    other.header_ = OmoeHeaderInfo{};
    other.codec_tables_.clear();
    other.tensors_.clear();
    other.name_index_.clear();
}

OmoeReader& OmoeReader::operator=(OmoeReader&& other) {
    if (this != &other) {
        close();
        open_         = other.open_;
        mmap_         = std::move(other.mmap_);
        header_       = std::move(other.header_);
        codec_tables_ = std::move(other.codec_tables_);
        tensors_      = std::move(other.tensors_);
        name_index_   = std::move(other.name_index_);
        other.open_   = false;
        other.header_ = OmoeHeaderInfo{};
        other.codec_tables_.clear();
        other.tensors_.clear();
        other.name_index_.clear();
    }
    return *this;
}

orbiq_status_t OmoeReader::open(const std::string& path_utf8, std::string* err_out) {
    close();

    const orbiq_status_t io_st = core::MmapFile::open_readonly(path_utf8, mmap_, err_out);
    if (io_st != ORBIQ_OK) return io_st;

    const uint64_t file_sz = static_cast<uint64_t>(mmap_.size());
    if (file_sz < OMOE_PREAMBLE_SIZE) {
        close();
        if (err_out) *err_out = "OmoeReader: file smaller than 32-byte .omoe preamble";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    const uint8_t* base = mmap_.data();
    if (std::memcmp(base, OMOE_MAGIC, OMOE_MAGIC_LEN) != 0) {
        close();
        if (err_out) *err_out = "OmoeReader: invalid magic bytes (expected OMOE0001)";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    const uint32_t version        = rd_u32_le(base + 8u);
    const uint32_t flags          = rd_u32_le(base + 12u);
    const uint32_t header_len     = rd_u32_le(base + 16u);
    const uint32_t header_crc32   = rd_u32_le(base + 20u);
    const uint64_t payload_offset = rd_u64_le(base + 24u);

    if (version != OMOE_VERSION) {
        close();
        if (err_out) *err_out = "OmoeReader: unsupported .omoe version";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }
    constexpr uint32_t kMaxOmoeHeaderBytes = 256u * 1024u * 1024u;
    if (header_len == 0u || header_len > kMaxOmoeHeaderBytes) {
        close();
        if (err_out) *err_out = "OmoeReader: invalid header_len (must be in 1..256 MiB)";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }
    const uint64_t header_end = static_cast<uint64_t>(OMOE_PREAMBLE_SIZE) + header_len;
    const uint64_t expected_poff = omoe_align_up(header_end, OMOE_ALIGNMENT);
    if ((payload_offset % OMOE_ALIGNMENT) != 0u ||
        payload_offset != expected_poff ||
        header_end > payload_offset ||
        header_end > file_sz ||
        payload_offset > file_sz) {
        close();
        if (err_out) *err_out = "OmoeReader: invalid or truncated header/payload_offset bounds";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    const auto header_span = mmap_.slice(OMOE_PREAMBLE_SIZE, header_len);
    const uint32_t actual_crc = core::crc32_ieee(header_span);
    if (actual_crc != header_crc32) {
        close();
        if (err_out) *err_out = "OmoeReader: header CRC32 mismatch";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    header_.format_version = version;
    header_.flags          = flags;
    header_.header_len     = header_len;
    header_.header_crc32   = header_crc32;
    header_.payload_offset = payload_offset;

    const std::string_view header_sv(
        reinterpret_cast<const char*>(header_span.data()), header_span.size());
    core::JsonCursor cur(header_sv);
    if (!cur.consume('{')) {
        close();
        if (err_out) *err_out = "OmoeReader: JSON header must begin with '{'";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    uint64_t json_format_ver = 0ULL;
    bool has_format_ver = false;
    std::string key;
    if (!cur.consume('}')) {
        while (true) {
            if (!cur.parse_string(key, err_out) || !cur.consume(':')) {
                close();
                return ORBIQ_ERR_CORRUPT_FORMAT;
            }
            if (key == "format_version") {
                if (!cur.parse_uint64(json_format_ver, err_out)) {
                    close();
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
                has_format_ver = true;
            } else if (key == "created_by") {
                if (!cur.parse_string(header_.created_by, err_out)) {
                    close();
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
            } else if (key == "default_moe_codec") {
                if (!cur.parse_string(header_.default_moe_codec, err_out)) {
                    close();
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
            } else if (key == "shared_expert_codec") {
                if (!cur.parse_string(header_.shared_expert_codec, err_out)) {
                    close();
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
            } else if (key == "rht_mode") {
                if (!cur.parse_string(header_.rht_mode, err_out)) {
                    close();
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
            } else if (key == "rms_alpha") {
                if (!cur.parse_double(header_.rms_alpha, err_out)) {
                    close();
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
            } else if (key == "zero_calib") {
                if (!cur.parse_bool(header_.zero_calib, err_out)) {
                    close();
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
            } else if (key == "zero_pruning") {
                if (!cur.parse_bool(header_.zero_pruning, err_out)) {
                    close();
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
            } else if (key == "model_metadata") {
                if (!core::JsonValue::parse_from_cursor(cur, header_.model_metadata, err_out)) {
                    close();
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
            } else if (key == "codec_tables") {
                if (!cur.consume('[')) {
                    close();
                    if (err_out) *err_out = "OmoeReader: expected '[' for codec_tables";
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
                if (!cur.consume(']')) {
                    while (true) {
                        OmoeCodecTableView tbl;
                        if (!parse_codec_table_entry(cur, tbl, err_out)) {
                            close();
                            return ORBIQ_ERR_CORRUPT_FORMAT;
                        }
                        codec_tables_.push_back(std::move(tbl));
                        if (cur.consume(',')) continue;
                        if (cur.consume(']')) break;
                        close();
                        if (err_out) *err_out = "OmoeReader: malformed codec_tables array";
                        return ORBIQ_ERR_CORRUPT_FORMAT;
                    }
                }
            } else if (key == "tensors") {
                if (!cur.consume('[')) {
                    close();
                    if (err_out) *err_out = "OmoeReader: expected '[' for tensors";
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
                if (!cur.consume(']')) {
                    tensors_.reserve(1024u);
                    while (true) {
                        OmoeTensorView tv;
                        if (!parse_tensor_entry(cur, tv, err_out)) {
                            close();
                            return ORBIQ_ERR_CORRUPT_FORMAT;
                        }
                        tensors_.push_back(std::move(tv));
                        if (cur.consume(',')) continue;
                        if (cur.consume(']')) break;
                        close();
                        if (err_out) *err_out = "OmoeReader: malformed tensors array";
                        return ORBIQ_ERR_CORRUPT_FORMAT;
                    }
                }
            } else {
                if (!cur.skip_value(err_out)) {
                    close();
                    return ORBIQ_ERR_CORRUPT_FORMAT;
                }
            }
            if (cur.consume(',')) continue;
            if (cur.consume('}')) break;
            close();
            if (err_out) *err_out = "OmoeReader: malformed top-level JSON header";
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
    }

    if (!cur.eof() || !has_format_ver || json_format_ver != OMOE_VERSION) {
        close();
        if (err_out) *err_out = "OmoeReader: invalid JSON header format_version or trailing bytes";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    // Validate all codec table bounds and wire zero-copy spans.
    for (auto& tbl : codec_tables_) {
        if (!validate_chunk_bounds(
                mmap_, payload_offset, tbl.offset, tbl.nbytes, tbl.data, err_out, "codec_table")) {
            close();
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
    }

    // Validate tensor names (non-empty, unique) and all payload/scales/extra bounds.
    name_index_.reserve(tensors_.size() * 2u + 1u);
    for (size_t i = 0u; i < tensors_.size(); ++i) {
        auto& tv = tensors_[i];
        if (tv.name.empty()) {
            close();
            if (err_out) *err_out = "OmoeReader: tensor with empty name";
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        if (!validate_chunk_bounds(mmap_, payload_offset, tv.payload_offset, tv.payload_nbytes,
                                   tv.payload, err_out, tv.name.c_str()) ||
            !validate_chunk_bounds(mmap_, payload_offset, tv.scales_offset, tv.scales_nbytes,
                                   tv.scales, err_out, tv.name.c_str()) ||
            !validate_chunk_bounds(mmap_, payload_offset, tv.extra_offset, tv.extra_nbytes,
                                   tv.extra, err_out, tv.name.c_str()) ||
            !validate_tensor_byte_sizes(tv, err_out)) {
            close();
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        auto [it, inserted] = name_index_.emplace(std::string_view(tv.name), i);
        if (!inserted) {
            close();
            if (err_out) *err_out = "OmoeReader: duplicate tensor name: " + tv.name;
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
    }

    open_ = true;
    return ORBIQ_OK;
}

bool OmoeReader::has_tensor(std::string_view name) const noexcept {
    return name_index_.find(name) != name_index_.end();
}

TensorSpan OmoeReader::raw_slice(uint64_t offset, uint64_t nbytes) const noexcept {
    if (!open_ || nbytes == 0u) return {};
    const auto sp = mmap_.slice(offset, nbytes);
    return TensorSpan{sp.data(), sp.size()};
}

const OmoeTensorView* OmoeReader::find_tensor(std::string_view name) const noexcept {
    const auto it = name_index_.find(name);
    if (it == name_index_.end()) return nullptr;
    return &tensors_[it->second];
}

const OmoeCodecTableView* OmoeReader::codec_table(
    omoe_codec_id_t  codec_id,
    std::string_view variant
) const noexcept {
    for (const auto& tbl : codec_tables_) {
        if (tbl.codec_id == codec_id && (variant.empty() || tbl.variant == variant)) {
            return &tbl;
        }
    }
    return nullptr;
}

const OmoeCodecTableView* OmoeReader::codec_table(
    std::string_view codec_id_str,
    std::string_view variant
) const noexcept {
    for (const auto& tbl : codec_tables_) {
        if (tbl.codec_id_str == codec_id_str && (variant.empty() || tbl.variant == variant)) {
            return &tbl;
        }
    }
    return nullptr;
}

orbiq_status_t OmoeReader::verify_header(std::string* err_out) const {
    if (!open_) {
        if (err_out) *err_out = "OmoeReader: container is not open";
        return ORBIQ_ERR_INVALID_ARG;
    }
    const auto header_span = mmap_.slice(OMOE_PREAMBLE_SIZE, header_.header_len);
    if (header_span.size() != header_.header_len) {
        if (err_out) *err_out = "OmoeReader: header slice truncated";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }
    if (core::crc32_ieee(header_span) != header_.header_crc32) {
        if (err_out) *err_out = "OmoeReader: header CRC32 mismatch";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }
    return ORBIQ_OK;
}

orbiq_status_t OmoeReader::verify_codec_tables_sha256(std::string* err_out) const {
    if (!open_) {
        if (err_out) *err_out = "OmoeReader: container is not open";
        return ORBIQ_ERR_INVALID_ARG;
    }
    for (const auto& tbl : codec_tables_) {
        if (tbl.sha256.empty()) {
            if (tbl.nbytes == 0u) continue;
            if (err_out) {
                *err_out = "OmoeReader: missing SHA-256 digest for non-empty codec_table " +
                           tbl.codec_id_str + ":" + tbl.variant;
            }
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        const std::string got = core::Sha256::hex(tbl.data.as_span());
        if (got != tbl.sha256) {
            if (err_out) {
                *err_out = "OmoeReader: codec_table SHA-256 mismatch for " + tbl.codec_id_str +
                           ":" + tbl.variant;
            }
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
    }
    return ORBIQ_OK;
}

orbiq_status_t OmoeReader::verify_tensor_sha256(
    const OmoeTensorView& tensor,
    std::string*          err_out
) const {
    if (!open_) {
        if (err_out) *err_out = "OmoeReader: container is not open";
        return ORBIQ_ERR_INVALID_ARG;
    }
    core::Sha256 sha;
    if (!tensor.payload.empty()) sha.update(tensor.payload.as_span());
    if (!tensor.scales.empty())  sha.update(tensor.scales.as_span());
    if (!tensor.extra.empty())   sha.update(tensor.extra.as_span());
    const std::string got = sha.finalize_hex();
    if (got != tensor.sha256) {
        if (err_out) {
            *err_out = "OmoeReader: SHA-256 mismatch for tensor " + tensor.name +
                       " (expected " + tensor.sha256 + ", got " + got + ")";
        }
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }
    return ORBIQ_OK;
}

orbiq_status_t OmoeReader::verify_all_sha256(std::string* err_out) const {
    orbiq_status_t st = verify_header(err_out);
    if (st != ORBIQ_OK) return st;
    st = verify_codec_tables_sha256(err_out);
    if (st != ORBIQ_OK) return st;
    for (const auto& tv : tensors_) {
        st = verify_tensor_sha256(tv, err_out);
        if (st != ORBIQ_OK) return st;
    }
    return ORBIQ_OK;
}

orbiq_status_t OmoeReader::verify_integrity(bool full_sha256, std::string* err_out) const {
    if (full_sha256) return verify_all_sha256(err_out);
    orbiq_status_t st = verify_header(err_out);
    if (st != ORBIQ_OK) return st;
    return verify_codec_tables_sha256(err_out);
}

} // namespace orbiq::format
