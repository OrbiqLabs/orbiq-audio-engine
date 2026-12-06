#ifndef ORBIQ_TESTS_COMMON_SYNTHETIC_FIXTURES_H
#define ORBIQ_TESTS_COMMON_SYNTHETIC_FIXTURES_H

#include "orbiq/omoe_format.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace orbiq::test {

// =============================================================================
// 1. Synthetic `.omoe` v1 Container Builder
// =============================================================================

struct SyntheticOmoeCodecTable {
    std::string          codec_id_str = "Q4_KWT_L16";
    std::string          variant      = "V1_L16_WEYL_EM";
    std::string          dtype_str    = "float32";
    std::vector<int64_t> shape        = {1024};
    double               gamma        = 1.0;
    std::vector<uint8_t> data;
    bool                 omit_sha256  = false;
    bool                 corrupt_sha  = false;
};

struct SyntheticOmoeTensor {
    std::string          name;
    std::string          role_str          = "dense";
    std::string          codec_id_str      = "RAW";
    std::string          variant;
    std::vector<int64_t> shape;
    std::vector<int64_t> orig_shape;
    uint64_t             rht_seed          = 0ULL;
    std::string          rht_mode_str      = "none";
    double               gamma             = 1.0;
    std::string          payload_dtype_str = "float16";
    std::vector<uint8_t> payload;
    std::string          scales_dtype_str;
    std::vector<uint8_t> scales;
    std::vector<uint8_t> extra;
    bool                 zero_skip         = false;
    uint32_t             n_active          = 0u;
    uint32_t             n_zero            = 0u;
    uint32_t             orig_inter        = 0u;
    uint32_t             down_padded_k     = 0u;
    bool                 corrupt_sha       = false;
    // Optional override to inject payload_nbytes smaller than declared shape
    bool                 override_payload_nbytes = false;
    uint64_t             forced_payload_nbytes   = 0ULL;
};

struct SyntheticOmoeMutators {
    bool     bad_magic              = false;
    bool     bad_crc32              = false;
    bool     truncate_payload       = false;
    bool     huge_header_len        = false;
    uint32_t forced_header_len      = 0u;
};

class SyntheticOmoeBuilder {
public:
    std::string default_moe_codec   = "Q2_IHT_F12";
    std::string shared_expert_codec = "Q4_KWT_L16";
    std::string rht_mode            = "rht_256";
    uint32_t    flags               = OMOE_FLAG_HAS_ZERO_MASK;
    std::string model_metadata_json =
        "{\"architecture\":\"drama3\",\"num_layers\":2,\"hidden_size\":256,"
        "\"moe_intermediate_size\":64,\"vocab_size\":512,\"num_experts\":4,\"top_k\":2}";

    std::vector<SyntheticOmoeCodecTable> codec_tables;
    std::vector<SyntheticOmoeTensor>     tensors;

    void add_default_q4_lut();
    void add_raw_f16(const std::string& name, std::vector<int64_t> shape,
                     const std::string& role = "dense", uint16_t fill_u16 = 0x3C00u);
    void add_raw_f32(const std::string& name, std::vector<int64_t> shape,
                     const std::string& role = "norm", float fill_f32 = 1.0f);
    void add_q2_expert_proj(const std::string& name, const std::string& role,
                            int64_t out_rows, int64_t in_cols,
                            bool zero_skip = false, uint32_t n_active = 0u,
                            uint32_t orig_inter = 0u, uint32_t down_padded_k = 0u);
    void add_q4_matrix(const std::string& name, const std::string& role,
                       int64_t out_rows, int64_t in_cols);

    std::vector<uint8_t> build_bytes(const SyntheticOmoeMutators& mut = {}) const;
    bool write_to_file(const std::string& path, const SyntheticOmoeMutators& mut = {}) const;
};

// =============================================================================
// 2. Synthetic PyTorch ZIP_STORED (`codec.pth`) Builder
// =============================================================================

struct SyntheticTorchTensor {
    std::string          name;
    std::string          storage_type = "FloatStorage"; // FloatStorage / HalfStorage / LongStorage
    std::vector<int64_t> shape;
    std::vector<int64_t> strides; // empty => auto contiguous
    std::vector<uint8_t> raw_bytes;
};

struct SyntheticTorchZipMutators {
    bool zip64_wraparound_offset = false;
    bool cyclic_pickle_dict      = false;
    bool big_endian_byteorder    = false;
    bool duplicate_tensor_name   = false;
    bool flip_payload_byte       = false;
};

class SyntheticTorchZipBuilder {
public:
    std::vector<SyntheticTorchTensor> tensors;

    void add_f32(const std::string& name, std::vector<int64_t> shape, float val = 0.25f);
    void add_f16(const std::string& name, std::vector<int64_t> shape, uint16_t bits = 0x3C00u);

    std::vector<uint8_t> build_bytes(const SyntheticTorchZipMutators& mut = {}) const;
    bool write_to_file(const std::string& path, const SyntheticTorchZipMutators& mut = {}) const;
};

// =============================================================================
// 3. Synthetic BPE `tokenizer.json` Builder
// =============================================================================

struct SyntheticTokenizerOptions {
    bool     corrupt_huge_max_id = false;
    uint64_t forced_max_id       = 10000000ULL;
    bool     include_extra_merges = true;
};

std::string build_synthetic_tokenizer_json(const SyntheticTokenizerOptions& opts = {});

// =============================================================================
// 4. Synthetic WAV Builder
// =============================================================================

struct SyntheticWavSpec {
    uint32_t sample_rate      = 44100u;
    uint16_t channels         = 1u;
    uint16_t bits_per_sample  = 16u;
    uint16_t audio_format     = 1u; // 1 = PCM, 3 = IEEE float
    bool     streaming_riff   = false; // sets data chunk size to 0xFFFFFFFF
};

std::vector<uint8_t> build_synthetic_wav(
    std::span<const float> mono_samples,
    const SyntheticWavSpec& spec = {}
);

} // namespace orbiq::test

#endif // ORBIQ_TESTS_COMMON_SYNTHETIC_FIXTURES_H
