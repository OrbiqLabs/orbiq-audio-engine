#include "tests/common/synthetic_fixtures.h"

#include "core/crc32.h"
#include "core/sha256.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace orbiq::test {
namespace {

void push_u16_le(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void push_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void push_u64_le(std::vector<uint8_t>& out, uint64_t v) {
    push_u32_le(out, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    push_u32_le(out, static_cast<uint32_t>((v >> 32u) & 0xFFFFFFFFULL));
}

void pad_to_alignment(std::vector<uint8_t>& buf, uint64_t align) {
    const uint64_t target = omoe_align_up(static_cast<uint64_t>(buf.size()), align);
    if (target > buf.size()) {
        buf.resize(static_cast<size_t>(target), 0u);
    }
}

std::string json_int_array(const std::vector<int64_t>& v) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) oss << ",";
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

bool write_binary_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(ofs);
}

} // namespace

// =============================================================================
// 1. SyntheticOmoeBuilder
// =============================================================================

void SyntheticOmoeBuilder::add_default_q4_lut() {
    SyntheticOmoeCodecTable tbl;
    tbl.codec_id_str = "Q4_KWT_L16";
    tbl.variant      = "V1_L16_WEYL_EM";
    tbl.dtype_str    = "float32";
    tbl.shape        = {1024};
    tbl.gamma        = 1.0;
    tbl.data.resize(1024u * sizeof(float));
    for (uint32_t i = 0; i < 1024u; ++i) {
        const float val = (static_cast<float>(i % 32u) - 15.5f) * 0.05f;
        std::memcpy(tbl.data.data() + i * sizeof(float), &val, sizeof(float));
    }
    codec_tables.push_back(std::move(tbl));
}

void SyntheticOmoeBuilder::add_raw_f16(
    const std::string&   name,
    std::vector<int64_t> shape,
    const std::string&   role,
    uint16_t             fill_u16
) {
    size_t numel = 1u;
    for (int64_t d : shape) numel *= static_cast<size_t>(d);
    SyntheticOmoeTensor t;
    t.name              = name;
    t.role_str          = role;
    t.codec_id_str      = "RAW";
    t.shape             = shape;
    t.orig_shape        = std::move(shape);
    t.payload_dtype_str = "float16";
    t.payload.resize(numel * 2u);
    for (size_t i = 0; i < numel; ++i) {
        t.payload[2u * i]      = static_cast<uint8_t>(fill_u16 & 0xFFu);
        t.payload[2u * i + 1u] = static_cast<uint8_t>((fill_u16 >> 8u) & 0xFFu);
    }
    tensors.push_back(std::move(t));
}

void SyntheticOmoeBuilder::add_raw_f32(
    const std::string&   name,
    std::vector<int64_t> shape,
    const std::string&   role,
    float                fill_f32
) {
    size_t numel = 1u;
    for (int64_t d : shape) numel *= static_cast<size_t>(d);
    SyntheticOmoeTensor t;
    t.name              = name;
    t.role_str          = role;
    t.codec_id_str      = "RAW";
    t.shape             = shape;
    t.orig_shape        = std::move(shape);
    t.payload_dtype_str = "float32";
    t.payload.resize(numel * 4u);
    for (size_t i = 0; i < numel; ++i) {
        std::memcpy(t.payload.data() + i * 4u, &fill_f32, sizeof(float));
    }
    tensors.push_back(std::move(t));
}

void SyntheticOmoeBuilder::add_q2_expert_proj(
    const std::string& name,
    const std::string& role,
    int64_t            out_rows,
    int64_t            in_cols,
    bool               zero_skip,
    uint32_t           n_active,
    uint32_t           orig_inter,
    uint32_t           down_padded_k
) {
    SyntheticOmoeTensor t;
    t.name              = name;
    t.role_str          = role;
    t.codec_id_str      = "Q2_IHT_F12";
    t.variant           = "L16_FSH5";
    t.shape             = {out_rows, in_cols};
    t.orig_shape        = {orig_inter > 0u ? static_cast<int64_t>(orig_inter) : out_rows, in_cols};
    t.rht_mode_str      = "rht_256";
    t.payload_dtype_str = "uint8";
    t.scales_dtype_str  = "float16";
    t.zero_skip         = zero_skip;
    t.n_active          = n_active > 0u ? n_active : static_cast<uint32_t>(out_rows);
    t.orig_inter        = orig_inter > 0u ? orig_inter : static_cast<uint32_t>(out_rows);
    t.n_zero            = (t.orig_inter > t.n_active) ? (t.orig_inter - t.n_active) : 0u;
    t.down_padded_k     = down_padded_k;
    // 2 bits per weight = (out_rows * in_cols) / 4 bytes; 1 FP16 scale per row.
    const size_t payload_bytes = static_cast<size_t>((out_rows * in_cols + 3) / 4);
    const size_t scales_bytes  = static_cast<size_t>(out_rows) * 2u;
    t.payload.assign(payload_bytes, 0x5Au);
    t.scales.resize(scales_bytes);
    for (int64_t r = 0; r < out_rows; ++r) {
        t.scales[static_cast<size_t>(r) * 2u]      = 0x00u;
        t.scales[static_cast<size_t>(r) * 2u + 1u] = 0x3Cu; // 1.0 in FP16
    }
    tensors.push_back(std::move(t));
}

void SyntheticOmoeBuilder::add_q4_matrix(
    const std::string& name,
    const std::string& role,
    int64_t            out_rows,
    int64_t            in_cols
) {
    SyntheticOmoeTensor t;
    t.name              = name;
    t.role_str          = role;
    t.codec_id_str      = "Q4_KWT_L16";
    t.variant           = "V1_L16_WEYL_EM";
    t.shape             = {out_rows, in_cols};
    t.orig_shape        = {out_rows, in_cols};
    t.rht_mode_str      = "rht_256";
    t.payload_dtype_str = "uint8";
    t.scales_dtype_str  = "float16";
    // 4 bits per weight = (out_rows * in_cols) / 2 bytes; 1 FP16 scale per 256-group per row.
    const int64_t n_groups     = std::max<int64_t>(1, (in_cols + 255) / 256);
    const size_t payload_bytes = static_cast<size_t>((out_rows * in_cols + 1) / 2);
    const size_t scales_bytes  = static_cast<size_t>(out_rows * n_groups) * 2u;
    t.payload.assign(payload_bytes, 0x33u);
    t.scales.resize(scales_bytes);
    for (size_t i = 0; i < scales_bytes / 2u; ++i) {
        t.scales[2u * i]      = 0x00u;
        t.scales[2u * i + 1u] = 0x3Cu;
    }
    tensors.push_back(std::move(t));
}

std::vector<uint8_t> SyntheticOmoeBuilder::build_bytes(const SyntheticOmoeMutators& mut) const {
    // First compute relative offsets inside the payload section (all 64B aligned).
    struct TableLoc { uint64_t rel_off = 0ULL; std::string sha; };
    struct TensorLoc {
        uint64_t    p_rel = 0ULL, s_rel = 0ULL, e_rel = 0ULL;
        uint64_t    p_nbytes = 0ULL;
        std::string sha;
    };

    std::vector<uint8_t> payload_blob;
    std::vector<TableLoc> table_locs(codec_tables.size());
    for (size_t i = 0; i < codec_tables.size(); ++i) {
        pad_to_alignment(payload_blob, OMOE_ALIGNMENT);
        table_locs[i].rel_off = static_cast<uint64_t>(payload_blob.size());
        payload_blob.insert(payload_blob.end(), codec_tables[i].data.begin(), codec_tables[i].data.end());
        if (!codec_tables[i].omit_sha256) {
            table_locs[i].sha = core::Sha256::hex(
                std::span<const uint8_t>(codec_tables[i].data.data(), codec_tables[i].data.size()));
            if (codec_tables[i].corrupt_sha && !table_locs[i].sha.empty()) {
                table_locs[i].sha[0] = (table_locs[i].sha[0] == '0') ? '1' : '0';
            }
        }
    }

    std::vector<TensorLoc> tensor_locs(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        core::Sha256 sha;
        if (!t.payload.empty()) {
            pad_to_alignment(payload_blob, OMOE_ALIGNMENT);
            tensor_locs[i].p_rel = static_cast<uint64_t>(payload_blob.size());
            payload_blob.insert(payload_blob.end(), t.payload.begin(), t.payload.end());
            sha.update(std::span<const uint8_t>(t.payload.data(), t.payload.size()));
        }
        tensor_locs[i].p_nbytes = t.override_payload_nbytes
            ? t.forced_payload_nbytes
            : static_cast<uint64_t>(t.payload.size());
        if (!t.scales.empty()) {
            pad_to_alignment(payload_blob, OMOE_ALIGNMENT);
            tensor_locs[i].s_rel = static_cast<uint64_t>(payload_blob.size());
            payload_blob.insert(payload_blob.end(), t.scales.begin(), t.scales.end());
            sha.update(std::span<const uint8_t>(t.scales.data(), t.scales.size()));
        }
        if (!t.extra.empty()) {
            pad_to_alignment(payload_blob, OMOE_ALIGNMENT);
            tensor_locs[i].e_rel = static_cast<uint64_t>(payload_blob.size());
            payload_blob.insert(payload_blob.end(), t.extra.begin(), t.extra.end());
            sha.update(std::span<const uint8_t>(t.extra.data(), t.extra.size()));
        }
        tensor_locs[i].sha = sha.finalize_hex();
        if (t.corrupt_sha && !tensor_locs[i].sha.empty()) {
            tensor_locs[i].sha[0] = (tensor_locs[i].sha[0] == '0') ? '1' : '0';
        }
    }

    // Iterate twice so absolute offsets converge after JSON length stabilizes.
    uint64_t payload_offset = 64ULL;
    std::string header_json;
    for (int iter = 0; iter < 4; ++iter) {
        std::ostringstream oss;
        oss << "{\"format_version\":1,\"created_by\":\"synthetic_fixtures\","
            << "\"default_moe_codec\":\"" << json_escape_str(default_moe_codec) << "\","
            << "\"shared_expert_codec\":\"" << json_escape_str(shared_expert_codec) << "\","
            << "\"rht_mode\":\"" << json_escape_str(rht_mode) << "\","
            << "\"rms_alpha\":1.0,\"zero_calib\":false,\"zero_pruning\":true,"
            << "\"model_metadata\":" << model_metadata_json << ","
            << "\"codec_tables\":[";
        for (size_t i = 0; i < codec_tables.size(); ++i) {
            const auto& ct = codec_tables[i];
            if (i > 0) oss << ",";
            oss << "{\"codec_id\":\"" << json_escape_str(ct.codec_id_str) << "\","
                << "\"variant\":\"" << json_escape_str(ct.variant) << "\","
                << "\"offset\":" << (ct.data.empty() ? 0ULL : (payload_offset + table_locs[i].rel_off)) << ","
                << "\"nbytes\":" << ct.data.size() << ","
                << "\"gamma\":" << ct.gamma << ","
                << "\"dtype\":\"" << json_escape_str(ct.dtype_str) << "\","
                << "\"shape\":" << json_int_array(ct.shape);
            if (!ct.omit_sha256) {
                oss << ",\"sha256\":\"" << table_locs[i].sha << "\"";
            }
            oss << "}";
        }
        oss << "],\"tensors\":[";
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            if (i > 0) oss << ",";
            oss << "{\"name\":\"" << json_escape_str(t.name) << "\","
                << "\"role\":\"" << json_escape_str(t.role_str) << "\","
                << "\"codec_id\":\"" << json_escape_str(t.codec_id_str) << "\","
                << "\"variant\":\"" << json_escape_str(t.variant) << "\","
                << "\"shape\":" << json_int_array(t.shape) << ","
                << "\"orig_shape\":" << json_int_array(t.orig_shape.empty() ? t.shape : t.orig_shape) << ","
                << "\"rht_seed\":" << t.rht_seed << ","
                << "\"rht_mode\":\"" << json_escape_str(t.rht_mode_str) << "\","
                << "\"gamma\":" << t.gamma << ","
                << "\"payload_offset\":" << (tensor_locs[i].p_nbytes == 0ULL ? 0ULL : (payload_offset + tensor_locs[i].p_rel)) << ","
                << "\"payload_nbytes\":" << tensor_locs[i].p_nbytes << ","
                << "\"payload_dtype\":\"" << json_escape_str(t.payload_dtype_str) << "\","
                << "\"scales_offset\":" << (t.scales.empty() ? 0ULL : (payload_offset + tensor_locs[i].s_rel)) << ","
                << "\"scales_nbytes\":" << t.scales.size() << ","
                << "\"scales_dtype\":\"" << json_escape_str(t.scales_dtype_str) << "\","
                << "\"extra_offset\":" << (t.extra.empty() ? 0ULL : (payload_offset + tensor_locs[i].e_rel)) << ","
                << "\"extra_nbytes\":" << t.extra.size() << ","
                << "\"sha256\":\"" << tensor_locs[i].sha << "\","
                << "\"metadata\":{\"zero_skip\":" << (t.zero_skip ? "true" : "false")
                << ",\"n_active\":" << t.n_active
                << ",\"n_zero\":" << t.n_zero
                << ",\"orig_inter\":" << t.orig_inter
                << ",\"down_padded_k\":" << t.down_padded_k
                << "}}";
        }
        oss << "]}";
        header_json = oss.str();
        const uint64_t next_off = omoe_align_up(
            static_cast<uint64_t>(OMOE_PREAMBLE_SIZE) + header_json.size(), OMOE_ALIGNMENT);
        if (next_off == payload_offset) break;
        payload_offset = next_off;
    }

    uint32_t hdr_crc = core::crc32_ieee(
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(header_json.data()),
                                 header_json.size()));
    if (mut.bad_crc32) hdr_crc ^= 0x12345678u;

    const uint32_t written_hdr_len = mut.huge_header_len
        ? (mut.forced_header_len > 0u ? mut.forced_header_len : (300u * 1024u * 1024u))
        : static_cast<uint32_t>(header_json.size());

    std::vector<uint8_t> file;
    file.reserve(static_cast<size_t>(payload_offset) + payload_blob.size());
    const char* magic = mut.bad_magic ? "BADMAGIC" : OMOE_MAGIC;
    file.insert(file.end(), magic, magic + 8);
    push_u32_le(file, OMOE_VERSION);
    push_u32_le(file, flags);
    push_u32_le(file, written_hdr_len);
    push_u32_le(file, hdr_crc);
    push_u64_le(file, mut.huge_header_len
                    ? omoe_align_up(static_cast<uint64_t>(OMOE_PREAMBLE_SIZE) + written_hdr_len,
                                    OMOE_ALIGNMENT)
                    : payload_offset);
    file.insert(file.end(), header_json.begin(), header_json.end());
    pad_to_alignment(file, OMOE_ALIGNMENT);
    file.insert(file.end(), payload_blob.begin(), payload_blob.end());
    if (mut.truncate_payload && file.size() > payload_offset + 8u) {
        file.resize(static_cast<size_t>(payload_offset) + 4u);
    }
    return file;
}

bool SyntheticOmoeBuilder::write_to_file(
    const std::string&           path,
    const SyntheticOmoeMutators& mut
) const {
    return write_binary_file(path, build_bytes(mut));
}

// =============================================================================
// 2. SyntheticTorchZipBuilder
// =============================================================================

void SyntheticTorchZipBuilder::add_f32(
    const std::string&   name,
    std::vector<int64_t> shape,
    float                val
) {
    size_t numel = 1u;
    for (int64_t d : shape) numel *= static_cast<size_t>(d);
    SyntheticTorchTensor t;
    t.name         = name;
    t.storage_type = "FloatStorage";
    t.shape        = std::move(shape);
    t.raw_bytes.resize(numel * sizeof(float));
    for (size_t i = 0; i < numel; ++i) {
        std::memcpy(t.raw_bytes.data() + i * sizeof(float), &val, sizeof(float));
    }
    tensors.push_back(std::move(t));
}

void SyntheticTorchZipBuilder::add_f16(
    const std::string&   name,
    std::vector<int64_t> shape,
    uint16_t             bits
) {
    size_t numel = 1u;
    for (int64_t d : shape) numel *= static_cast<size_t>(d);
    SyntheticTorchTensor t;
    t.name         = name;
    t.storage_type = "HalfStorage";
    t.shape        = std::move(shape);
    t.raw_bytes.resize(numel * 2u);
    for (size_t i = 0; i < numel; ++i) {
        t.raw_bytes[2u * i]      = static_cast<uint8_t>(bits & 0xFFu);
        t.raw_bytes[2u * i + 1u] = static_cast<uint8_t>((bits >> 8u) & 0xFFu);
    }
    tensors.push_back(std::move(t));
}

namespace {

void pkl_push_str(std::vector<uint8_t>& p, const std::string& s) {
    if (s.size() < 256u) {
        p.push_back(0x8Cu); // SHORT_BINUNICODE
        p.push_back(static_cast<uint8_t>(s.size()));
    } else {
        p.push_back('X'); // BINUNICODE
        push_u32_le(p, static_cast<uint32_t>(s.size()));
    }
    p.insert(p.end(), s.begin(), s.end());
}

void pkl_push_int(std::vector<uint8_t>& p, int64_t v) {
    if (v >= 0 && v <= 255) {
        p.push_back('K');
        p.push_back(static_cast<uint8_t>(v));
    } else if (v >= 0 && v <= 65535) {
        p.push_back('M');
        push_u16_le(p, static_cast<uint16_t>(v));
    } else {
        p.push_back('J');
        push_u32_le(p, static_cast<uint32_t>(static_cast<int32_t>(v)));
    }
}

void pkl_push_global(std::vector<uint8_t>& p, const std::string& mod, const std::string& name) {
    p.push_back('c');
    p.insert(p.end(), mod.begin(), mod.end());
    p.push_back('\n');
    p.insert(p.end(), name.begin(), name.end());
    p.push_back('\n');
}

void pkl_push_int_tuple(std::vector<uint8_t>& p, const std::vector<int64_t>& vals) {
    if (vals.empty()) {
        p.push_back(')');
        return;
    }
    p.push_back('(');
    for (int64_t v : vals) pkl_push_int(p, v);
    p.push_back('t');
}

std::vector<int64_t> default_contiguous_strides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> st(shape.size(), 1);
    int64_t acc = 1;
    for (size_t i = shape.size(); i > 0u; --i) {
        st[i - 1u] = acc;
        acc *= std::max<int64_t>(shape[i - 1u], 1);
    }
    return st;
}

} // namespace

std::vector<uint8_t> SyntheticTorchZipBuilder::build_bytes(
    const SyntheticTorchZipMutators& mut
) const {
    struct EntryInput {
        std::string          name;
        std::vector<uint8_t> data;
    };
    std::vector<EntryInput> entries;

    // 1. byteorder file
    const std::string bo = mut.big_endian_byteorder ? "big" : "little";
    entries.push_back(EntryInput{
        "archive/byteorder",
        std::vector<uint8_t>(bo.begin(), bo.end()),
    });

    // 2. data.pkl (Protocol 2)
    std::vector<uint8_t> pkl;
    pkl.push_back(0x80u);
    pkl.push_back(2u); // PROTO 2
    if (mut.cyclic_pickle_dict) {
        // Root dict memoized at id 0, then inserts key "self" -> BINGET 0!
        pkl.push_back('}'); // EMPTY_DICT
        pkl.push_back('q'); // BINPUT 0
        pkl.push_back(0u);
        pkl_push_str(pkl, "self");
        pkl.push_back('h'); // BINGET 0
        pkl.push_back(0u);
        pkl.push_back('s'); // SETITEM
        pkl.push_back('.'); // STOP
    } else {
        pkl.push_back('}'); // EMPTY_DICT
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            const std::string key = std::to_string(i);
            const std::string tname = (mut.duplicate_tensor_name && i > 0) ? tensors[0].name : t.name;
            size_t numel = 1u;
            for (int64_t d : t.shape) numel *= static_cast<size_t>(std::max<int64_t>(d, 0));
            const std::vector<int64_t> strides = t.strides.empty()
                ? default_contiguous_strides(t.shape)
                : t.strides;

            pkl_push_str(pkl, tname);
            pkl_push_global(pkl, "torch._utils", "_rebuild_tensor_v2");
            pkl.push_back('('); // MARK for args tuple
            // Arg 0: BINPERSID(('storage', torch.<StorageType>, key, 'cpu', numel))
            pkl.push_back('(');
            pkl_push_str(pkl, "storage");
            pkl_push_global(pkl, "torch", t.storage_type);
            pkl_push_str(pkl, key);
            pkl_push_str(pkl, "cpu");
            pkl_push_int(pkl, static_cast<int64_t>(numel));
            pkl.push_back('t');
            pkl.push_back('Q'); // BINPERSID
            // Arg 1: storage_offset
            pkl_push_int(pkl, 0);
            // Arg 2: shape tuple
            pkl_push_int_tuple(pkl, t.shape);
            // Arg 3: strides tuple
            pkl_push_int_tuple(pkl, strides);
            // Arg 4: requires_grad
            pkl.push_back(0x89u); // NEWFALSE
            pkl.push_back('t');   // args tuple
            pkl.push_back('R');   // REDUCE
            pkl.push_back('s');   // SETITEM

            entries.push_back(EntryInput{"archive/data/" + key, t.raw_bytes});
        }
        pkl.push_back('.'); // STOP
    }
    entries.insert(entries.begin(), EntryInput{"archive/data.pkl", std::move(pkl)});

    // Emit ZIP_STORED local file headers + data, then central directory + EOCD.
    struct CdRec {
        std::string name;
        uint32_t    crc32     = 0u;
        uint32_t    size      = 0u;
        uint32_t    local_off = 0u;
        uint32_t    data_off  = 0u;
    };
    std::vector<uint8_t> zip;
    std::vector<CdRec> cds;
    cds.reserve(entries.size());

    for (const auto& e : entries) {
        const uint32_t crc = core::crc32_ieee(
            std::span<const uint8_t>(e.data.data(), e.data.size()));
        const uint32_t local_off = static_cast<uint32_t>(zip.size());
        push_u32_le(zip, 0x04034b50u); // local file header sig
        push_u16_le(zip, 20u);         // version needed
        push_u16_le(zip, 0u);          // flags
        push_u16_le(zip, 0u);          // method = ZIP_STORED
        push_u16_le(zip, 0u);          // mod time
        push_u16_le(zip, 0u);          // mod date
        push_u32_le(zip, crc);
        push_u32_le(zip, static_cast<uint32_t>(e.data.size()));
        push_u32_le(zip, static_cast<uint32_t>(e.data.size()));
        push_u16_le(zip, static_cast<uint16_t>(e.name.size()));
        push_u16_le(zip, 0u);          // extra len
        zip.insert(zip.end(), e.name.begin(), e.name.end());
        const uint32_t data_off = static_cast<uint32_t>(zip.size());
        zip.insert(zip.end(), e.data.begin(), e.data.end());
        cds.push_back(CdRec{e.name, crc, static_cast<uint32_t>(e.data.size()), local_off, data_off});
    }

    if (mut.flip_payload_byte && cds.size() >= 3u && cds.back().size > 0u) {
        zip[cds.back().data_off] ^= 0xFFu;
    }

    const uint32_t cd_off = static_cast<uint32_t>(zip.size());
    for (const auto& cd : cds) {
        push_u32_le(zip, 0x02014b50u); // central dir header sig
        push_u16_le(zip, 20u);         // version made by
        push_u16_le(zip, 20u);         // version needed
        push_u16_le(zip, 0u);          // flags
        push_u16_le(zip, 0u);          // method = ZIP_STORED
        push_u16_le(zip, 0u);          // time
        push_u16_le(zip, 0u);          // date
        push_u32_le(zip, cd.crc32);
        push_u32_le(zip, cd.size);
        push_u32_le(zip, cd.size);
        push_u16_le(zip, static_cast<uint16_t>(cd.name.size()));
        push_u16_le(zip, 0u);          // extra
        push_u16_le(zip, 0u);          // comment
        push_u16_le(zip, 0u);          // disk start
        push_u16_le(zip, 0u);          // internal attr
        push_u32_le(zip, 0u);          // external attr
        push_u32_le(zip, cd.local_off);
        zip.insert(zip.end(), cd.name.begin(), cd.name.end());
    }
    const uint32_t cd_size = static_cast<uint32_t>(zip.size()) - cd_off;

    if (mut.zip64_wraparound_offset) {
        // Inject a ZIP64 EOCD locator whose relative offset is UINT64_MAX - 16 so
        // naive `z64_off + 56 <= fsz` wraps around in uint64!
        push_u32_le(zip, 0x07064b50u); // ZIP64 EOCD locator sig
        push_u32_le(zip, 0u);          // disk number
        push_u64_le(zip, UINT64_MAX - 16ULL);
        push_u32_le(zip, 1u);          // total disks
    }

    // EOCD
    push_u32_le(zip, 0x06054b50u);
    push_u16_le(zip, 0u);
    push_u16_le(zip, 0u);
    push_u16_le(zip, static_cast<uint16_t>(cds.size()));
    push_u16_le(zip, static_cast<uint16_t>(cds.size()));
    push_u32_le(zip, cd_size);
    push_u32_le(zip, cd_off);
    push_u16_le(zip, 0u);
    return zip;
}

bool SyntheticTorchZipBuilder::write_to_file(
    const std::string&               path,
    const SyntheticTorchZipMutators& mut
) const {
    return write_binary_file(path, build_bytes(mut));
}

// =============================================================================
// 3. Synthetic BPE `tokenizer.json`
// =============================================================================

std::string build_synthetic_tokenizer_json(const SyntheticTokenizerOptions& opts) {
    // Build canonical GPT-2 byte-to-unicode mapping so all 256 byte tokens exist.
    std::vector<int> bs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    auto encode_cp_utf8 = [](uint32_t cp) -> std::string {
        std::string s;
        if (cp < 0x80u) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            s.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        return s;
    };

    std::string byte_tok[256];
    for (size_t i = 0; i < bs.size(); ++i) {
        byte_tok[bs[i]] = encode_cp_utf8(static_cast<uint32_t>(cs[i]));
    }

    std::ostringstream oss;
    oss << "{\"version\":\"1.0\",\"added_tokens\":[";
    struct SpecTok { int id; const char* content; };
    const SpecTok specials[] = {
        {300, "<|im_start|>"},
        {301, "<|im_end|>"},
        {302, "<|voice|>"},
        {303, "<|audio_start|>"},
        {304, "<|audio_end|>"},
        {305, "<|speaker:0|>"},
        {306, "<|speaker:1|>"},
        {307, "<|semantic:0|>"},
    };
    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"id\":" << specials[i].id
            << ",\"content\":\"" << specials[i].content << "\",\"special\":true}";
    }
    oss << "],\"model\":{\"type\":\"BPE\",\"vocab\":{";
    for (int b = 0; b < 256; ++b) {
        if (b > 0) oss << ",";
        oss << "\"" << json_escape_str(byte_tok[b]) << "\":" << b;
    }
    if (opts.include_extra_merges) {
        oss << ",\"aa\":256,\"aaaa\":257,\"he\":258,\"ll\":259,\"hell\":260,\"hello\":261";
    }
    if (opts.corrupt_huge_max_id) {
        oss << ",\"boom\":" << opts.forced_max_id;
    }
    oss << "},\"merges\":[";
    if (opts.include_extra_merges) {
        oss << "\"a a\",\"aa aa\",\"h e\",\"l l\",\"he ll\",\"hell o\"";
    }
    oss << "]}}";
    return oss.str();
}

// =============================================================================
// 4. Synthetic WAV Builder
// =============================================================================

std::vector<uint8_t> build_synthetic_wav(
    std::span<const float>  mono_samples,
    const SyntheticWavSpec& spec
) {
    const uint16_t ch  = std::max<uint16_t>(spec.channels, 1u);
    const uint16_t bps = spec.bits_per_sample;
    const uint16_t bytes_per_sample = static_cast<uint16_t>(bps / 8u);
    const uint16_t block_align = static_cast<uint16_t>(ch * bytes_per_sample);
    const uint32_t data_bytes = static_cast<uint32_t>(mono_samples.size() * block_align);
    const uint32_t header_data_sz = spec.streaming_riff ? 0xFFFFFFFFu : data_bytes;
    const uint32_t riff_sz = spec.streaming_riff ? 0xFFFFFFFFu : (36u + data_bytes);

    std::vector<uint8_t> out;
    out.reserve(44u + data_bytes);
    out.insert(out.end(), {'R', 'I', 'F', 'F'});
    push_u32_le(out, riff_sz);
    out.insert(out.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
    push_u32_le(out, 16u);
    push_u16_le(out, spec.audio_format);
    push_u16_le(out, ch);
    push_u32_le(out, spec.sample_rate);
    push_u32_le(out, spec.sample_rate * block_align);
    push_u16_le(out, block_align);
    push_u16_le(out, bps);
    out.insert(out.end(), {'d', 'a', 't', 'a'});
    push_u32_le(out, header_data_sz);

    for (float s : mono_samples) {
        const float clamped = std::max(-1.0f, std::min(1.0f, s));
        for (uint16_t c = 0; c < ch; ++c) {
            if (spec.audio_format == 3u && bps == 32u) {
                uint32_t bits = 0u;
                std::memcpy(&bits, &s, sizeof(float));
                push_u32_le(out, bits);
            } else if (spec.audio_format == 3u && bps == 64u) {
                const double d = static_cast<double>(s);
                uint64_t bits = 0ULL;
                std::memcpy(&bits, &d, sizeof(double));
                push_u64_le(out, bits);
            } else if (spec.audio_format == 1u && bps == 8u) {
                const int v = static_cast<int>(std::lrint((clamped + 1.0f) * 127.5f));
                out.push_back(static_cast<uint8_t>(std::max(0, std::min(255, v))));
            } else if (spec.audio_format == 1u && bps == 16u) {
                const int16_t v = static_cast<int16_t>(std::lrint(clamped * 32767.0f));
                push_u16_le(out, static_cast<uint16_t>(v));
            } else if (spec.audio_format == 1u && bps == 24u) {
                const int32_t v = static_cast<int32_t>(std::lrint(clamped * 8388607.0f));
                out.push_back(static_cast<uint8_t>(v & 0xFF));
                out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
                out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
            } else {
                const int32_t v = static_cast<int32_t>(std::llrint(static_cast<double>(clamped) * 2147483647.0));
                push_u32_le(out, static_cast<uint32_t>(v));
            }
        }
    }
    return out;
}

} // namespace orbiq::test
