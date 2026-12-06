#include "format/omoe_reader.h"
#include "format/torch_zip_reader.h"
#include "tokenizer/bpe_tokenizer.h"
#include "tokenizer/drama3_prompt.h"
#include "tests/common/synthetic_fixtures.h"
#include "tests/common/test_env.h"
#include "tests/common/test_harness.h"

#include <string>

ORBIQ_TEST(FormatAndTokUnit, SyntheticOmoeValidRoundtrip) {
    orbiq::test::TempDir tmp("fmt_omoe");
    orbiq::test::SyntheticOmoeBuilder b;
    b.add_default_q4_lut();
    b.add_raw_f16("model.embed_tokens.weight", {16, 32}, "embedding");
    b.add_q4_matrix("model.layers.0.self_attn.q_proj.weight", "dense", 32, 256);
    b.add_q2_expert_proj("model.layers.0.mlp.experts.0.gate_proj.weight", "routed_expert_gate",
                         32, 256, true, 32u, 64u, 0u);
    const std::string path = tmp.file("valid.omoe");
    REQUIRE_TRUE(b.write_to_file(path));

    orbiq::format::OmoeReader r;
    std::string err;
    REQUIRE_EQ(r.open(path, &err), ORBIQ_OK);
    EXPECT_EQ(r.tensor_count(), 3u);
    EXPECT_EQ(r.codec_tables().size(), 1u);
    EXPECT_EQ(r.verify_integrity(true, &err), ORBIQ_OK);
    const auto* exp = r.find_tensor("model.layers.0.mlp.experts.0.gate_proj.weight");
    REQUIRE_TRUE(exp != nullptr);
    EXPECT_TRUE(exp->metadata.zero_skip);
    EXPECT_EQ(exp->metadata.n_active, 32u);
    EXPECT_EQ(exp->metadata.orig_inter, 64u);
}

ORBIQ_TEST(FormatAndTokUnit, SyntheticTorchZipValidRoundtrip) {
    orbiq::test::TempDir tmp("fmt_pth");
    orbiq::test::SyntheticTorchZipBuilder b;
    b.add_f32("decoder.weight", {4, 8}, 0.5f);
    b.add_f16("encoder.bias", {8}, 0x3C00u);
    const std::string path = tmp.file("valid.pth");
    REQUIRE_TRUE(b.write_to_file(path));

    orbiq::format::TorchZipReader r;
    std::string err;
    REQUIRE_EQ(r.open(path, &err), ORBIQ_OK);
    EXPECT_EQ(r.tensor_count(), 2u);
    EXPECT_EQ(r.verify_integrity(true, &err), ORBIQ_OK);
    const auto* w = r.find_tensor("decoder.weight");
    REQUIRE_TRUE(w != nullptr);
    EXPECT_EQ(w->numel(), 32u);
    EXPECT_EQ(w->data.size, 128u);
}

ORBIQ_TEST(FormatAndTokUnit, SyntheticTokenizerRoundtrip) {
    orbiq::tokenizer::BpeTokenizer tok;
    std::string err;
    const std::string json = orbiq::test::build_synthetic_tokenizer_json();
    REQUIRE_EQ(tok.load_from_json(json, &err), ORBIQ_OK);
    const auto ids = tok.encode("hello", false);
    REQUIRE_FALSE(ids.empty());
    EXPECT_EQ(tok.decode(ids, false), std::string("hello"));
    EXPECT_EQ(tok.token_to_id("<|speaker:0|>"), 305);
}

ORBIQ_TEST(FormatAndTokUnit, OmoeHardeningCorruptAndBounds) {
    orbiq::test::TempDir tmp("fmt_omoe_hard");
    orbiq::format::OmoeReader r;
    std::string err;

    // 1. header_len > 256 MiB rejected cleanly
    {
        orbiq::test::SyntheticOmoeBuilder b;
        b.add_raw_f16("w0", {4, 4});
        orbiq::test::SyntheticOmoeMutators mut;
        mut.huge_header_len   = true;
        mut.forced_header_len = 260u * 1024u * 1024u;
        const std::string p = tmp.file("huge_hdr.omoe");
        REQUIRE_TRUE(b.write_to_file(p, mut));
        EXPECT_EQ(r.open(p, &err), ORBIQ_ERR_CORRUPT_FORMAT);
        EXPECT_FALSE(r.is_open());
    }

    // 2. payload_nbytes smaller than declared shape * dtype rejected on open()
    {
        orbiq::test::SyntheticOmoeBuilder b;
        b.add_raw_f16("w_short", {16, 32}); // needs 1024 B
        b.tensors.back().override_payload_nbytes = true;
        b.tensors.back().forced_payload_nbytes   = 64u;
        const std::string p = tmp.file("short_payload.omoe");
        REQUIRE_TRUE(b.write_to_file(p));
        EXPECT_EQ(r.open(p, &err), ORBIQ_ERR_CORRUPT_FORMAT);
        EXPECT_FALSE(r.is_open());
    }

    // 3. Q4 tensor with truncated payload_nbytes rejected on open()
    {
        orbiq::test::SyntheticOmoeBuilder b;
        b.add_default_q4_lut();
        b.add_q4_matrix("q4_short", "dense", 32, 256); // needs 4096 B
        b.tensors.back().override_payload_nbytes = true;
        b.tensors.back().forced_payload_nbytes   = 128u;
        const std::string p = tmp.file("short_q4.omoe");
        REQUIRE_TRUE(b.write_to_file(p));
        EXPECT_EQ(r.open(p, &err), ORBIQ_ERR_CORRUPT_FORMAT);
    }

    // 4. Empty sha256 on non-empty codec_table must fail verify_all_sha256() / verify_codec_tables_sha256()
    {
        orbiq::test::SyntheticOmoeBuilder b;
        b.add_default_q4_lut();
        b.codec_tables.back().omit_sha256 = true;
        b.add_raw_f16("w0", {4, 4});
        const std::string p = tmp.file("empty_ct_sha.omoe");
        REQUIRE_TRUE(b.write_to_file(p));
        REQUIRE_EQ(r.open(p, &err), ORBIQ_OK);
        EXPECT_EQ(r.verify_codec_tables_sha256(&err), ORBIQ_ERR_CORRUPT_FORMAT);
        EXPECT_EQ(r.verify_all_sha256(&err), ORBIQ_ERR_CORRUPT_FORMAT);
        r.close();
    }

    // 5. 0-byte codec_table (e.g. Q2_IHT_F12 ALU LUT) with empty sha256 stays valid
    {
        orbiq::test::SyntheticOmoeBuilder b;
        orbiq::test::SyntheticOmoeCodecTable alu;
        alu.codec_id_str = "Q2_IHT_F12";
        alu.variant      = "L16_FSH5";
        alu.dtype_str    = "none";
        alu.shape        = {};
        alu.gamma        = 0.11038961;
        alu.omit_sha256  = true;
        b.codec_tables.push_back(std::move(alu));
        b.add_raw_f16("w0", {4, 4});
        const std::string p = tmp.file("zero_ct_sha.omoe");
        REQUIRE_TRUE(b.write_to_file(p));
        REQUIRE_EQ(r.open(p, &err), ORBIQ_OK);
        EXPECT_EQ(r.verify_all_sha256(&err), ORBIQ_OK);
        r.close();
    }
}

ORBIQ_TEST(FormatAndTokUnit, TorchZipHardeningCorruptAndIntegrity) {
    orbiq::test::TempDir tmp("fmt_pth_hard");
    orbiq::format::TorchZipReader r;
    std::string err;

    // 1. ZIP64 wraparound offset (z64_off = UINT64_MAX - 10) must fail cleanly, no SIGSEGV
    {
        orbiq::test::SyntheticTorchZipBuilder b;
        b.add_f32("w", {4});
        orbiq::test::SyntheticTorchZipMutators mut;
        mut.zip64_wraparound_offset = true;
        const std::string p = tmp.file("zip64_wrap.pth");
        REQUIRE_TRUE(b.write_to_file(p, mut));
        EXPECT_EQ(r.open(p, &err), ORBIQ_ERR_CORRUPT_FORMAT);
        EXPECT_FALSE(r.is_open());
    }

    // 2. Cyclic pickle dict (MEMOIZE + BINGET self-ref) must fail cleanly without stack overflow or leak
    {
        orbiq::test::SyntheticTorchZipBuilder b;
        b.add_f32("w", {4});
        orbiq::test::SyntheticTorchZipMutators mut;
        mut.cyclic_pickle_dict = true;
        const std::string p = tmp.file("cyclic.pth");
        REQUIRE_TRUE(b.write_to_file(p, mut));
        EXPECT_EQ(r.open(p, &err), ORBIQ_ERR_CORRUPT_FORMAT);
        EXPECT_FALSE(r.is_open());
    }

    // 3. Non-contiguous tensor rejected explicitly with ORBIQ_ERR_UNSUPPORTED
    {
        orbiq::test::SyntheticTorchZipBuilder b;
        b.add_f32("noncontig", {2, 4});
        b.tensors.back().strides = {1, 2}; // transposed / non-contiguous
        const std::string p = tmp.file("noncontig.pth");
        REQUIRE_TRUE(b.write_to_file(p));
        EXPECT_EQ(r.open(p, &err), ORBIQ_ERR_UNSUPPORTED);
        EXPECT_FALSE(r.is_open());
    }

    // 4. Big-endian byteorder rejected explicitly with ORBIQ_ERR_UNSUPPORTED
    {
        orbiq::test::SyntheticTorchZipBuilder b;
        b.add_f32("w", {4});
        orbiq::test::SyntheticTorchZipMutators mut;
        mut.big_endian_byteorder = true;
        const std::string p = tmp.file("big_endian.pth");
        REQUIRE_TRUE(b.write_to_file(p, mut));
        EXPECT_EQ(r.open(p, &err), ORBIQ_ERR_UNSUPPORTED);
        EXPECT_FALSE(r.is_open());
    }

    // 5. Duplicate tensor name rejected cleanly with ORBIQ_ERR_CORRUPT_FORMAT
    {
        orbiq::test::SyntheticTorchZipBuilder b;
        b.add_f32("dup.weight", {4});
        b.add_f32("other.weight", {4});
        orbiq::test::SyntheticTorchZipMutators mut;
        mut.duplicate_tensor_name = true;
        const std::string p = tmp.file("dup_name.pth");
        REQUIRE_TRUE(b.write_to_file(p, mut));
        EXPECT_EQ(r.open(p, &err), ORBIQ_ERR_CORRUPT_FORMAT);
        EXPECT_FALSE(r.is_open());
    }

    // 6. 1-byte payload flip caught by verify_integrity(true) via ZIP CRC32 verification
    {
        orbiq::test::SyntheticTorchZipBuilder b;
        b.add_f32("w", {8}, 1.25f);
        orbiq::test::SyntheticTorchZipMutators mut;
        mut.flip_payload_byte = true;
        const std::string p = tmp.file("flipped.pth");
        REQUIRE_TRUE(b.write_to_file(p, mut));
        REQUIRE_EQ(r.open(p, &err), ORBIQ_OK);
        EXPECT_EQ(r.verify_integrity(true, &err), ORBIQ_ERR_CORRUPT_FORMAT);
        r.close();
    }
}

ORBIQ_TEST_MAIN("test_format_and_tok_unit")
