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

ORBIQ_TEST_MAIN("test_format_and_tok_unit")
