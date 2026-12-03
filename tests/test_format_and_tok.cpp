#include "core/crc32.h"
#include "core/sha256.h"
#include "format/omoe_reader.h"
#include "format/torch_zip_reader.h"
#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"
#include "tokenizer/bpe_tokenizer.h"
#include "tokenizer/drama3_prompt.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

constexpr const char* kQ2FastOmoe = "E:/orbiq-moe-builds/release_drama3_q2_fast/model.omoe";
constexpr const char* kQ2ProOmoe  = "E:/orbiq-moe-builds/release_drama3_q2_pro/model.omoe";
constexpr const char* kCodecPth   = "E:/orbiq-moe-builds/release_drama3_q2_fast/codec.pth";
constexpr const char* kTokJson    = "E:/orbiq-moe-builds/release_drama3_q2_fast/tokenizer.json";

void write_bytes_file(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
}

std::vector<uint8_t> build_synthetic_valid_omoe(std::vector<uint8_t> payload_bytes) {
    // 1-tensor valid .omoe v1 file for corruption testing.
    const std::string payload_sha = orbiq::core::Sha256::hex(payload_bytes);
    // Construct JSON header with fixed 64B-aligned payload_offset.
    // First compute header with placeholder offset, then compute exact aligned offset.
    auto make_hdr = [&](uint64_t poff) {
        return std::string(
            "{\"format_version\":1,\"created_by\":\"test\",\"default_moe_codec\":\"RAW\","
            "\"shared_expert_codec\":\"RAW\",\"rht_mode\":\"none\",\"rms_alpha\":0.15,"
            "\"zero_calib\":true,\"zero_pruning\":true,\"model_metadata\":{},"
            "\"codec_tables\":[],\"tensors\":[{\"name\":\"w0\",\"role\":\"raw\","
            "\"codec_id\":\"RAW\",\"variant\":\"RAW\",\"shape\":[16],\"orig_shape\":[16],"
            "\"rht_seed\":1,\"rht_mode\":\"none\",\"gamma\":1.0,\"payload_offset\":") +
            std::to_string(poff) +
            ",\"payload_nbytes\":" + std::to_string(payload_bytes.size()) +
            ",\"payload_dtype\":\"float32\",\"payload_shape\":[16],"
            "\"scales_offset\":0,\"scales_nbytes\":0,\"scales_dtype\":\"float16\",\"scales_shape\":[],"
            "\"extra_offset\":0,\"extra_nbytes\":0,\"sha256\":\"" + payload_sha +
            "\",\"bpw_linear\":32.0,\"metadata\":{}}]}";
    };

    uint64_t poff = 512u;
    std::string hdr = make_hdr(poff);
    poff = omoe_align_up(OMOE_PREAMBLE_SIZE + hdr.size(), OMOE_ALIGNMENT);
    hdr = make_hdr(poff);
    const uint64_t poff2 = omoe_align_up(OMOE_PREAMBLE_SIZE + hdr.size(), OMOE_ALIGNMENT);
    if (poff2 != poff) {
        poff = poff2;
        hdr = make_hdr(poff);
    }

    omoe_preamble_t pre{};
    std::memcpy(pre.magic, OMOE_MAGIC, OMOE_MAGIC_LEN);
    pre.version        = OMOE_VERSION;
    pre.flags          = 0u;
    pre.header_len     = static_cast<uint32_t>(hdr.size());
    pre.header_crc32   = orbiq::core::crc32_ieee(hdr);
    pre.payload_offset = poff;

    std::vector<uint8_t> out(static_cast<size_t>(poff) + payload_bytes.size(), 0u);
    std::memcpy(out.data(), &pre, sizeof(pre));
    std::memcpy(out.data() + OMOE_PREAMBLE_SIZE, hdr.data(), hdr.size());
    std::memcpy(out.data() + static_cast<size_t>(poff), payload_bytes.data(), payload_bytes.size());
    return out;
}

void test_real_omoe_q2_fast_and_pro() {
    using orbiq::format::OmoeReader;

    // 1. Real q2-fast bundle (31,525 tensors, 2 LUTs 4096 B each, L0 zero_skip=true)
    OmoeReader fast;
    std::string err;
    CHECK(fast.open(kQ2FastOmoe, &err) == ORBIQ_OK);
    CHECK(fast.is_open());
    CHECK(fast.tensor_count() == 31525u);
    CHECK(fast.header().format_version == 1u);
    CHECK((fast.header().flags & OMOE_FLAG_HAS_ZERO_MASK) != 0u);
    CHECK(fast.header().default_moe_codec == "Q2_KWT_V4_W3");
    CHECK(fast.header().shared_expert_codec == "Q4_KWT_L16");
    CHECK(fast.verify_header(&err) == ORBIQ_OK);

    CHECK(fast.codec_tables().size() == 2u);
    const auto* v4_lut = fast.codec_table(OMOE_CODEC_Q2_KWT_V4_W3, "S1024");
    const auto* q4_lut = fast.codec_table(OMOE_CODEC_Q4_KWT_L16, "V1_L16_WEYL_EM");
    CHECK(v4_lut != nullptr && v4_lut->nbytes == 4096u && v4_lut->data.size == 4096u);
    CHECK(q4_lut != nullptr && q4_lut->nbytes == 4096u && q4_lut->data.size == 4096u);
    CHECK(fast.verify_codec_tables_sha256(&err) == ORBIQ_OK);

    const auto* l0e0_gate = fast.find_tensor("layers.0.mlp.experts.0.gate_proj");
    CHECK(l0e0_gate != nullptr);
    if (l0e0_gate) {
        CHECK(l0e0_gate->codec_id == OMOE_CODEC_Q2_KWT_V4_W3);
        CHECK(l0e0_gate->metadata.zero_skip == true);
        CHECK(l0e0_gate->metadata.n_active == 232u);
        CHECK(l0e0_gate->metadata.down_padded_k == 256u);
        CHECK(l0e0_gate->metadata.n_states == 1024u);
        CHECK(l0e0_gate->metadata.tr_mask == 32767u);
        CHECK(l0e0_gate->metadata.w_shift == 5u);
        CHECK(l0e0_gate->extra_nbytes == 64u && l0e0_gate->extra.size == 64u);
        CHECK(l0e0_gate->rht_seed == 6741819538770190798ULL);
        CHECK(fast.verify_tensor_sha256(*l0e0_gate, &err) == ORBIQ_OK);
    }

    // Spot-check SHA-256 across first, middle, and last tensors in q2-fast.
    CHECK(fast.verify_tensor_sha256(fast.tensors().front(), &err) == ORBIQ_OK);
    CHECK(fast.verify_tensor_sha256(fast.tensors()[fast.tensor_count() / 2u], &err) == ORBIQ_OK);
    CHECK(fast.verify_tensor_sha256(fast.tensors().back(), &err) == ORBIQ_OK);

    // 2. Real q2-pro bundle (31,525 tensors, Q2_KWT_ALU_F12 0 B LUT + Q4_KWT_L16 4096 B LUT)
    OmoeReader pro;
    CHECK(pro.open(kQ2ProOmoe, &err) == ORBIQ_OK);
    CHECK(pro.is_open());
    CHECK(pro.tensor_count() == 31525u);
    CHECK(pro.header().default_moe_codec == "Q2_KWT_ALU_F12");
    CHECK(pro.verify_header(&err) == ORBIQ_OK);
    CHECK(pro.verify_codec_tables_sha256(&err) == ORBIQ_OK);

    const auto* alu_lut = pro.codec_table(OMOE_CODEC_Q2_KWT_ALU_F12, "L16_FSH5");
    CHECK(alu_lut != nullptr && alu_lut->nbytes == 0u && alu_lut->data.empty());
    const auto* pro_l0e0 = pro.find_tensor("layers.0.mlp.experts.0.gate_proj");
    CHECK(pro_l0e0 != nullptr);
    if (pro_l0e0) {
        CHECK(pro_l0e0->codec_id == OMOE_CODEC_Q2_KWT_ALU_F12);
        CHECK(pro_l0e0->metadata.zero_skip == true);
        CHECK(pro_l0e0->metadata.trellis_l == 16u);
        CHECK(pro_l0e0->metadata.fold_sh == 5u);
        CHECK(pro_l0e0->metadata.bias == 30u);
        CHECK(pro.verify_tensor_sha256(*pro_l0e0, &err) == ORBIQ_OK);
    }
    // Verify move semantics leave moved-from OmoeReader cleanly closed & empty.
    OmoeReader pro_moved = std::move(pro);
    CHECK(!pro.is_open());
    CHECK(pro.tensor_count() == 0u);
    CHECK(pro.file_size_bytes() == 0u);
    CHECK(pro.header().format_version == 0u);
    CHECK(pro.find_tensor("layers.0.mlp.experts.0.gate_proj") == nullptr);
    CHECK(pro_moved.is_open());
    CHECK(pro_moved.tensor_count() == 31525u);
    CHECK(pro_moved.verify_tensor_sha256(pro_moved.tensors().back(), &err) == ORBIQ_OK);
}

void test_review_focus_1_corrupt_and_missing() {
    using orbiq::format::OmoeReader;
    using orbiq::format::TorchZipReader;

    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / "orbiq_engine_test_rf1";
    std::filesystem::create_directories(tmp);

    std::vector<uint8_t> payload(64u);
    for (size_t i = 0u; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>(i * 7u + 3u);
    const std::vector<uint8_t> valid = build_synthetic_valid_omoe(payload);

    // Baseline valid synthetic .omoe passes open + full SHA-256 verification.
    const auto p_valid = tmp / "valid.omoe";
    write_bytes_file(p_valid, valid);
    OmoeReader r;
    std::string err;
    CHECK(r.open(p_valid.string(), &err) == ORBIQ_OK);
    CHECK(r.verify_all_sha256(&err) == ORBIQ_OK);
    r.close();

    // 1. Corrupt magic -> ORBIQ_ERR_CORRUPT_FORMAT
    auto bad_magic = valid;
    bad_magic[0] = 'X';
    const auto p_magic = tmp / "bad_magic.omoe";
    write_bytes_file(p_magic, bad_magic);
    CHECK(r.open(p_magic.string(), &err) == ORBIQ_ERR_CORRUPT_FORMAT);
    CHECK(!r.is_open());

    // 2. Corrupt header CRC32 -> ORBIQ_ERR_CORRUPT_FORMAT
    auto bad_crc = valid;
    bad_crc[20] ^= 0xFFu;
    const auto p_crc = tmp / "bad_crc.omoe";
    write_bytes_file(p_crc, bad_crc);
    CHECK(r.open(p_crc.string(), &err) == ORBIQ_ERR_CORRUPT_FORMAT);
    CHECK(!r.is_open());

    // 3. Truncated payload (tensor slice past EOF) -> ORBIQ_ERR_CORRUPT_FORMAT without OOB
    auto trunc = valid;
    trunc.resize(trunc.size() - 16u);
    const auto p_trunc = tmp / "trunc.omoe";
    write_bytes_file(p_trunc, trunc);
    CHECK(r.open(p_trunc.string(), &err) == ORBIQ_ERR_CORRUPT_FORMAT);
    CHECK(!r.is_open());

    // 4. Truncated file smaller than 32 B preamble -> ORBIQ_ERR_CORRUPT_FORMAT
    std::vector<uint8_t> tiny(12u, 0u);
    const auto p_tiny = tmp / "tiny.omoe";
    write_bytes_file(p_tiny, tiny);
    CHECK(r.open(p_tiny.string(), &err) == ORBIQ_ERR_CORRUPT_FORMAT);

    // 5. Tampered payload byte -> open succeeds, verify_all_sha256 returns ORBIQ_ERR_CORRUPT_FORMAT
    auto tampered = valid;
    tampered.back() ^= 0x01u;
    const auto p_tampered = tmp / "tampered.omoe";
    write_bytes_file(p_tampered, tampered);
    CHECK(r.open(p_tampered.string(), &err) == ORBIQ_OK);
    CHECK(r.verify_all_sha256(&err) == ORBIQ_ERR_CORRUPT_FORMAT);
    r.close();

    // 6. Missing .omoe and missing codec.pth -> ORBIQ_ERR_IO
    CHECK(r.open((tmp / "missing.omoe").string(), &err) == ORBIQ_ERR_IO);
    TorchZipReader zr;
    CHECK(zr.open((tmp / "missing_codec.pth").string(), &err) == ORBIQ_ERR_IO);

    // 7. Corrupt codec.pth -> ORBIQ_ERR_CORRUPT_FORMAT
    const auto p_badzip = tmp / "bad_codec.pth";
    write_bytes_file(p_badzip, {'N', 'O', 'T', '_', 'A', '_', 'Z', 'I', 'P', '!'});
    CHECK(zr.open(p_badzip.string(), &err) == ORBIQ_ERR_CORRUPT_FORMAT);
    CHECK(!zr.is_open());

    // 8. Synthetic TorchZipReader ZIP_STORED mismatch & malicious pickle bounds tests
    auto build_zip = [](const std::vector<std::pair<std::string, std::vector<uint8_t>>>& files,
                        int mismatch_idx = -1,
                        uint32_t bogus_uncomp = 0u) {
        std::vector<uint8_t> z;
        auto pu16 = [&](uint16_t v) {
            z.push_back(static_cast<uint8_t>(v & 0xFFu));
            z.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        };
        auto pu32 = [&](uint32_t v) {
            z.push_back(static_cast<uint8_t>(v & 0xFFu));
            z.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            z.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            z.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        };
        std::vector<uint32_t> local_offs;
        for (size_t i = 0u; i < files.size(); ++i) {
            const auto& [name, body] = files[i];
            local_offs.push_back(static_cast<uint32_t>(z.size()));
            const uint32_t csz = static_cast<uint32_t>(body.size());
            const uint32_t usz = (static_cast<int>(i) == mismatch_idx) ? bogus_uncomp : csz;
            pu32(0x04034b50u);
            pu16(20u); pu16(0u); pu16(0u); pu16(0u); pu16(0u);
            pu32(0u); pu32(csz); pu32(usz);
            pu16(static_cast<uint16_t>(name.size())); pu16(0u);
            z.insert(z.end(), name.begin(), name.end());
            z.insert(z.end(), body.begin(), body.end());
        }
        const uint32_t cd_off = static_cast<uint32_t>(z.size());
        for (size_t i = 0u; i < files.size(); ++i) {
            const auto& [name, body] = files[i];
            const uint32_t csz = static_cast<uint32_t>(body.size());
            const uint32_t usz = (static_cast<int>(i) == mismatch_idx) ? bogus_uncomp : csz;
            pu32(0x02014b50u);
            pu16(20u); pu16(20u); pu16(0u); pu16(0u); pu16(0u); pu16(0u);
            pu32(0u); pu32(csz); pu32(usz);
            pu16(static_cast<uint16_t>(name.size())); pu16(0u); pu16(0u);
            pu16(0u); pu16(0u); pu32(0u);
            pu32(local_offs[i]);
            z.insert(z.end(), name.begin(), name.end());
        }
        const uint32_t cd_sz = static_cast<uint32_t>(z.size()) - cd_off;
        pu32(0x06054b50u);
        pu16(0u); pu16(0u);
        pu16(static_cast<uint16_t>(files.size()));
        pu16(static_cast<uint16_t>(files.size()));
        pu32(cd_sz); pu32(cd_off); pu16(0u);
        return z;
    };

    auto build_tensor_pkl = [](int32_t storage_numel, int32_t storage_off,
                               const std::vector<int32_t>& shape,
                               const std::vector<int32_t>& strides) {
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
            pk.push_back(static_cast<uint8_t>((u >> 8) & 0xFFu));
            pk.push_back(static_cast<uint8_t>((u >> 16) & 0xFFu));
            pk.push_back(static_cast<uint8_t>((u >> 24) & 0xFFu));
        };
        auto push_tuple = [&](const std::vector<int32_t>& vals) {
            pk.push_back('(');
            for (int32_t v : vals) push_i32(v);
            pk.push_back('t');
        };
        pk.push_back(0x80u); pk.push_back(2u); // PROTO 2
        pk.push_back('}');                     // EMPTY_DICT
        push_str("w");
        push_global("torch._utils", "_rebuild_tensor_v2");
        pk.push_back('(');
        pk.push_back('(');
        push_str("storage");
        push_global("torch", "FloatStorage");
        push_str("0");
        push_str("cpu");
        push_i32(storage_numel);
        pk.push_back('t');
        pk.push_back('Q'); // BINPERSID
        push_i32(storage_off);
        push_tuple(shape);
        push_tuple(strides);
        pk.push_back(0x89u); // NEWFALSE
        pk.push_back('}');   // empty hooks
        pk.push_back('t');
        pk.push_back('R');   // REDUCE
        pk.push_back('s');   // SETITEM
        pk.push_back('.');   // STOP
        return pk;
    };

    const std::vector<uint8_t> blob16(16u, 0u);
    const auto good_pkl = build_tensor_pkl(4, 0, {4}, {1});

    // 8a. Valid synthetic TorchZip opens cleanly
    const auto p_zgood = tmp / "z_good.pth";
    write_bytes_file(p_zgood, build_zip({{"m/data.pkl", good_pkl}, {"m/data/0", blob16}}));
    CHECK(zr.open(p_zgood.string(), &err) == ORBIQ_OK);
    CHECK(zr.tensor_count() == 1u);
    zr.close();

    // 8b. ZIP_STORED comp_size != uncomp_size -> ORBIQ_ERR_CORRUPT_FORMAT
    const auto p_zmismatch = tmp / "z_mismatch.pth";
    write_bytes_file(p_zmismatch,
                     build_zip({{"m/data.pkl", good_pkl}, {"m/data/0", blob16}}, 1, 64u));
    CHECK(zr.open(p_zmismatch.string(), &err) == ORBIQ_ERR_CORRUPT_FORMAT);

    // 8c. Negative storage_offset -> ORBIQ_ERR_CORRUPT_FORMAT
    const auto p_znegoff = tmp / "z_negoff.pth";
    write_bytes_file(p_znegoff,
                     build_zip({{"m/data.pkl", build_tensor_pkl(4, -1, {4}, {1})},
                                {"m/data/0", blob16}}));
    CHECK(zr.open(p_znegoff.string(), &err) == ORBIQ_ERR_CORRUPT_FORMAT);

    // 8d. Negative storage numel -> ORBIQ_ERR_CORRUPT_FORMAT
    const auto p_znegstor = tmp / "z_negstor.pth";
    write_bytes_file(p_znegstor,
                     build_zip({{"m/data.pkl", build_tensor_pkl(-4, 0, {4}, {1})},
                                {"m/data/0", blob16}}));
    CHECK(zr.open(p_znegstor.string(), &err) == ORBIQ_ERR_CORRUPT_FORMAT);

    // 8e. Negative shape dimension -> ORBIQ_ERR_CORRUPT_FORMAT
    const auto p_znegdim = tmp / "z_negdim.pth";
    write_bytes_file(p_znegdim,
                     build_zip({{"m/data.pkl", build_tensor_pkl(4, 0, {-4}, {1})},
                                {"m/data/0", blob16}}));
    CHECK(zr.open(p_znegdim.string(), &err) == ORBIQ_ERR_CORRUPT_FORMAT);

    // 8f. Overflowing shape product -> ORBIQ_ERR_CORRUPT_FORMAT
    const auto p_zovf = tmp / "z_ovf.pth";
    write_bytes_file(p_zovf,
                     build_zip({{"m/data.pkl",
                                 build_tensor_pkl(4, 0, {1000000000, 1000000000, 1000000000}, {1, 1, 1})},
                                {"m/data/0", blob16}}));
    CHECK(zr.open(p_zovf.string(), &err) == ORBIQ_ERR_CORRUPT_FORMAT);

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
}

void test_real_codec_pth_torch_zip() {
    using orbiq::core::Sha256;
    using orbiq::format::TorchZipReader;

    TorchZipReader zr;
    std::string err;
    CHECK(zr.open(kCodecPth, &err) == ORBIQ_OK);
    CHECK(zr.is_open());
    CHECK(zr.tensor_count() == 541u);
    CHECK(!zr.is_big_endian());
    CHECK(zr.verify_integrity(false, &err) == ORBIQ_OK);

    // Count dtypes and verify exact match to PyTorch reference:
    // 535 float32, 3 bfloat16, 3 bool.
    size_t n_f32 = 0u, n_bf16 = 0u, n_bool = 0u;
    for (const auto& t : zr.tensors()) {
        if (t.dtype == OMOE_DTYPE_FLOAT32)       ++n_f32;
        else if (t.dtype == OMOE_DTYPE_BFLOAT16) ++n_bf16;
        else if (t.dtype == OMOE_DTYPE_BOOL)     ++n_bool;
        CHECK(!t.data.empty());
    }
    CHECK(n_f32 == 535u && n_bf16 == 3u && n_bool == 3u);

    // Bit-exact SHA-256 match against PyTorch `torch.load` on 5 sampled tensors.
    struct SampleRef {
        const char*          name;
        omoe_dtype_t         dtype;
        std::vector<int64_t> shape;
        size_t               nbytes;
        const char*          sha256;
    };
    const SampleRef refs[] = {
        {"encoder.block.0.conv.bias", OMOE_DTYPE_FLOAT32, {64}, 256u,
         "b3535fbad1661fd65a7d297717e17ffedd201c14a3d1d6c502572b23da71dd96"},
        {"encoder.block.0.conv.parametrizations.weight.original0", OMOE_DTYPE_FLOAT32, {64, 1, 1}, 256u,
         "bb751fa5d0674c3a754059afb57a9d70dd396d256f85c9700641bc3fd761c96c"},
        {"encoder.block.4.block.5.layers.2.attention.wqkv.weight", OMOE_DTYPE_FLOAT32, {3072, 1024}, 12582912u,
         "d96c77c29d9a56425267506861706d5ad20e73aa473f3a049bedd58bf66e831c"},
        {"quantizer.upsample.1.1.pwconv2.weight", OMOE_DTYPE_FLOAT32, {1024, 4096}, 16777216u,
         "359136a42662fbe466323fc80635e73db732dd59652bb42b442bc5d8d41b292c"},
        {"decoder.model.6.conv.parametrizations.weight.original1", OMOE_DTYPE_FLOAT32, {1, 96, 7}, 2688u,
         "4514c182c697a06bf486bcab1b79c32dc4fb6c1e899dca454ea7ecee22a52c24"},
    };

    for (const auto& s : refs) {
        const auto* tv = zr.find_tensor(s.name);
        CHECK(tv != nullptr);
        if (tv) {
            CHECK(tv->dtype == s.dtype);
            CHECK(tv->shape == s.shape);
            CHECK(tv->data.size == s.nbytes);
            CHECK(Sha256::hex(tv->data.as_span()) == s.sha256);
        }
    }

    // Verify move semantics leave moved-from TorchZipReader cleanly closed & empty.
    TorchZipReader zr_moved = std::move(zr);
    CHECK(!zr.is_open());
    CHECK(zr.tensor_count() == 0u);
    CHECK(zr.file_size_bytes() == 0u);
    CHECK(zr.find_tensor("encoder.block.0.conv.bias") == nullptr);
    CHECK(zr_moved.is_open());
    CHECK(zr_moved.tensor_count() == 541u);
    CHECK(zr_moved.find_tensor("encoder.block.0.conv.bias") != nullptr);
}

void test_review_focus_5_bpe_and_drama3_prompt() {
    using orbiq::tokenizer::BpeTokenizer;
    using orbiq::tokenizer::Drama3PromptBuilder;
    using orbiq::tokenizer::Drama3PromptMatrix;
    using orbiq::tokenizer::Drama3Reference;

    BpeTokenizer tok;
    std::string err;
    CHECK(tok.load(kTokJson, &err) == ORBIQ_OK);
    CHECK(tok.is_loaded());
    CHECK(tok.has_nfc_normalizer());
    CHECK(tok.vocab_size() >= 252195u);
    CHECK(tok.token_to_id("<|im_start|>") == 248045);
    CHECK(tok.token_to_id("<|im_end|>") == 248046);
    CHECK(tok.token_to_id("<|voice|>") == 248081);
    CHECK(tok.token_to_id("<|speaker:0|>") == 248083);
    CHECK(tok.token_to_id("<|semantic:0|>") == 248099);

    struct TokCase {
        const char*          text;
        std::vector<int32_t> expected_ids;
    };
    const TokCase cases[] = {
        {"Hello, world!", {9419, 11, 1814, 0}},
        {"I'm testing contractions: don't, we're, they've, I'll, he'd, it's.",
         {40, 2688, 7262, 5838, 3885, 25, 1459, 914, 11, 567, 2224, 11, 781, 2908,
          11, 353, 3172, 11, 551, 4035, 11, 424, 579, 13}},
        {"Xin chào thế giới! Tiếng Việt có dấu: ă, â, đ, ê, ô, ơ, ư, tiếng Việt rất đẹp.",
         {55, 258, 176277, 169942, 170085, 0, 176668, 169932, 27834, 171943, 25, 220,
          6495, 11, 26999, 11, 14424, 11, 19010, 11, 151402, 11, 220, 37433, 11, 220,
          18363, 11, 170233, 169932, 169937, 170159, 13}},
        {"<|speaker:0|> Xin chào, tôi là trợ lý giọng nói tiếng Việt 2026!",
         {248083, 67301, 176277, 11, 169949, 36663, 170230, 169950, 180034, 170036,
          170233, 169932, 220, 17, 15, 17, 21, 0}},
        {"<|im_start|>system\nconvert the provided text to speech<|im_end|>\n"
         "<|im_start|>user\n<|speaker:0|> Hello!  \n\nNew line... 12345<|im_end|>\n"
         "<|im_start|>assistant\n<|voice|>",
         {248045, 8678, 198, 13761, 279, 3766, 1414, 310, 8540, 248046, 198, 248045,
          846, 198, 248083, 21251, 0, 18050, 3446, 1500, 1076, 220, 16, 17, 18, 19,
          20, 248046, 198, 248045, 74455, 198, 248081}},
        {"   multiple   spaces  !  ?  \r\n\n  tabs\there",
         {256, 5081, 256, 12258, 220, 729, 220, 907, 256, 78035, 220, 21700, 197, 6527}},
        {"", {}},
    };

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto got = tok.encode(cases[ci].text, true);
        if (got != cases[ci].expected_ids) {
            std::fprintf(stderr, "FAIL: BPE parity mismatch on case %zu (%s)\n  got:", ci, cases[ci].text);
            for (int32_t id : got) std::fprintf(stderr, " %d", id);
            std::fprintf(stderr, "\n  exp:");
            for (int32_t id : cases[ci].expected_ids) std::fprintf(stderr, " %d", id);
            std::fprintf(stderr, "\n");
            ++g_failures;
        }
        const std::string dec = tok.decode(got, false);
        CHECK(dec == cases[ci].text);
    }

    // NFD Vietnamese + canonical combining order NFC parity vs HuggingFace `tokenizers`:
    struct NfcCase {
        const char*          nfd_input;
        const char*          expected_nfc_decoded;
        std::vector<int32_t> expected_ids;
    };
    const NfcCase nfc_cases[] = {
        // "Tiếng Việt" in NFD (e + circumflex + acute, e + circumflex + dot below)
        {"Tie\xCC\x82\xCC\x81ng Vie\xCC\x82\xCC\xA3t",
         "Ti\xE1\xBA\xBFng Vi\xE1\xBB\x87t",
         {43838, 151422, 169932}},
        // Out-of-order combining marks: e + dot_below(220) + circumflex(230) -> ệ
        {"e\xCC\xA3\xCC\x82", "\xE1\xBB\x87", {24431}},
        // o + acute(230) + horn(216) -> canonical reorder -> ớ
        {"o\xCC\x81\xCC\x9B", "\xE1\xBB\x9B", {42454}},
        // u + hook(230) + horn(216) -> canonical reorder -> ử
        {"u\xCC\x89\xCC\x9B", "\xE1\xBB\xAD", {48969}},
        // Speaker tag + NFD Vietnamese sentence
        {"<|speaker:0|> Tie\xCC\x82\xCC\x81ng Vie\xCC\xA3\xCC\x82t gio\xCC\xA3ng Ha\xCC\x80 No\xCC\xA3\xCC\x82i, Sa\xCC\x80i Go\xCC\x80n, \xC4\x90" "a\xCC\x80 Na\xCC\x86\xCC\x83ng!",
         "<|speaker:0|> Ti\xE1\xBA\xBFng Vi\xE1\xBB\x87t gi\xE1\xBB\x8Dng H\xC3\xA0 N\xE1\xBB\x99i, S\xC3\xA0i G\xC3\xB2n, \xC4\x90\xC3\xA0 N\xE1\xBA\xB5ng!",
         {248083, 176668, 169932, 180034, 170115, 170191, 11, 175228, 175514, 11, 171819, 172982, 0}},
        // French NFD accents: "café naïve"
        {"cafe\xCC\x81 nai\xCC\x88ve", "caf\xC3\xA9 na\xC3\xAFve", {895, 56868, 91603, 571}},
    };
    for (size_t ci = 0u; ci < sizeof(nfc_cases) / sizeof(nfc_cases[0]); ++ci) {
        const auto got = tok.encode(nfc_cases[ci].nfd_input, true);
        if (got != nfc_cases[ci].expected_ids) {
            std::fprintf(stderr, "FAIL: NFC BPE parity mismatch on nfc_case %zu\n  got:", ci);
            for (int32_t id : got) std::fprintf(stderr, " %d", id);
            std::fprintf(stderr, "\n  exp:");
            for (int32_t id : nfc_cases[ci].expected_ids) std::fprintf(stderr, " %d", id);
            std::fprintf(stderr, "\n");
            ++g_failures;
        }
        CHECK(tok.decode(got, false) == nfc_cases[ci].expected_nfc_decoded);
    }

    // Non-special added token (`<|fim_prefix|>`, special=false) must decode literally!
    const int32_t fim_id = tok.token_to_id("<|fim_prefix|>");
    CHECK(fim_id == 248060);
    CHECK(!tok.is_special_token(fim_id));
    const auto fim_ids = tok.encode("<|fim_prefix|>hello", true);
    CHECK(fim_ids.size() == 2u && fim_ids[0] == fim_id);
    CHECK(tok.decode(fim_ids, true) == "<|fim_prefix|>hello");
    CHECK(tok.decode(fim_ids, false) == "<|fim_prefix|>hello");

    // Drama3PromptBuilder: empty / whitespace prompt rejected with ORBIQ_ERR_INVALID_ARG.
    Drama3PromptMatrix pm;
    CHECK(Drama3PromptBuilder::build(tok, "", {}, pm, 248099, 10u, 8192u, &err) ==
          ORBIQ_ERR_INVALID_ARG);
    CHECK(Drama3PromptBuilder::build(tok, "   \t\n  ", {}, pm, 248099, 10u, 8192u, &err) ==
          ORBIQ_ERR_INVALID_ARG);

    // Zero-reference prompt matrix (`[rows, 11]`)
    CHECK(Drama3PromptBuilder::build(tok, "Xin chào thế giới!", {}, pm, 248099, 10u, 8192u, &err) ==
          ORBIQ_OK);
    CHECK(pm.cols == 11u);
    CHECK(pm.rows > 15u);
    CHECK(pm.prefix_rows > 0u && pm.prefix_rows < pm.rows);
    CHECK(pm.data.size() == static_cast<size_t>(pm.rows) * pm.cols);
    CHECK(pm.is_vq_row.size() == pm.rows);
    for (uint8_t v : pm.is_vq_row) CHECK(v == 0u);
    CHECK(pm.data[0] == 248045); // <|im_start|>
    CHECK(pm.data[static_cast<size_t>(pm.rows - 1u) * pm.cols] == 248081); // <|voice|>

    // Reference voice-cloning prompt matrix with 3 VQ frames
    std::vector<int32_t> ref_codes(3u * 10u);
    for (int t = 0; t < 3; ++t) {
        for (int c = 0; c < 10; ++c) {
            ref_codes[static_cast<size_t>(t * 10 + c)] = t * 100 + c + 1;
        }
    }
    Drama3PromptMatrix pm_ref;
    CHECK(Drama3PromptBuilder::build(
              tok,
              "<|speaker:0|> Xin chào!",
              std::span<const int32_t>(ref_codes),
              std::string_view("Đây là giọng mẫu."),
              pm_ref,
              248099, 10u, 8192u, &err) == ORBIQ_OK);
    size_t vq_count = 0u;
    size_t first_vq = 0u;
    for (size_t r = 0u; r < pm_ref.rows; ++r) {
        if (pm_ref.is_vq_row[r]) {
            if (vq_count == 0u) first_vq = r;
            ++vq_count;
        }
    }
    CHECK(vq_count == 3u);
    CHECK(pm_ref.prefix_rows > first_vq + 3u && pm_ref.prefix_rows < pm_ref.rows);
    for (size_t t = 0u; t < 3u; ++t) {
        const int64_t* row = pm_ref.data.data() + (first_vq + t) * pm_ref.cols;
        CHECK(row[0] == static_cast<int64_t>(ref_codes[t * 10u]) + 248099);
        for (size_t c = 0u; c < 10u; ++c) {
            CHECK(row[1u + c] == static_cast<int64_t>(ref_codes[t * 10u + c]));
        }
    }
}

} // namespace

int main() {
    test_real_omoe_q2_fast_and_pro();
    test_review_focus_1_corrupt_and_missing();
    test_real_codec_pth_torch_zip();
    test_review_focus_5_bpe_and_drama3_prompt();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d assertions failed in test_format_and_tok\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_format_and_tok (G1-FORMAT green: q2-fast, q2-pro, codec.pth, HF BPE parity)\n");
    return 0;
}
