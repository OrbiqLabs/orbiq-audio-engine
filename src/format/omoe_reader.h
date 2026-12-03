#ifndef ORBIQ_FORMAT_OMOE_READER_H
#define ORBIQ_FORMAT_OMOE_READER_H

#include "core/json_reader.h"
#include "core/mmap_file.h"
#include "format/weight_store.h"
#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace orbiq::format {

struct OmoeCodecTableView {
    std::string          codec_id_str;
    omoe_codec_id_t      codec_id = OMOE_CODEC_UNKNOWN;
    std::string          variant;
    uint64_t             offset = 0ULL;
    uint64_t             nbytes = 0ULL;
    double               gamma  = 1.0;
    std::string          dtype_str;
    omoe_dtype_t         dtype = OMOE_DTYPE_NONE;
    std::vector<int64_t> shape;
    std::string          sha256;
    TensorSpan           data{};
};

struct OmoeTensorMetadata {
    bool        zero_skip      = false;
    uint32_t    n_active       = 0u;
    uint32_t    n_zero         = 0u;
    uint32_t    orig_inter     = 0u;
    uint32_t    down_padded_k  = 0u;
    uint32_t    n_states       = 0u;
    uint32_t    tr_mask        = 0u;
    uint32_t    w_shift        = 0u;
    uint32_t    smem_lut_bytes = 0u;
    uint32_t    trellis_l      = 0u;
    uint32_t    fold_sh        = 0u;
    uint32_t    bias           = 0u;
    double      rms_alpha      = 0.0;
    std::string mask_tensor;
};

struct OmoeTensorView {
    std::string          name;
    std::string          role_str;
    omoe_tensor_role_t   role = OMOE_ROLE_UNKNOWN;
    std::string          codec_id_str;
    omoe_codec_id_t      codec_id = OMOE_CODEC_UNKNOWN;
    std::string          variant;
    std::vector<int64_t> shape;
    std::vector<int64_t> orig_shape;
    uint64_t             rht_seed = 0ULL;
    std::string          rht_mode_str;
    omoe_rht_mode_t      rht_mode   = OMOE_RHT_NONE;
    double               gamma      = 1.0;
    double               bpw_linear = 0.0;

    uint64_t             payload_offset = 0ULL;
    uint64_t             payload_nbytes = 0ULL;
    std::string          payload_dtype_str;
    omoe_dtype_t         payload_dtype = OMOE_DTYPE_NONE;
    std::vector<int64_t> payload_shape;

    uint64_t             scales_offset = 0ULL;
    uint64_t             scales_nbytes = 0ULL;
    std::string          scales_dtype_str;
    omoe_dtype_t         scales_dtype = OMOE_DTYPE_NONE;
    std::vector<int64_t> scales_shape;

    uint64_t             extra_offset = 0ULL;
    uint64_t             extra_nbytes = 0ULL;
    std::string          sha256;

    OmoeTensorMetadata   metadata{};

    // Bounds-verified zero-copy mmap spans populated during `open()`.
    TensorSpan           payload{};
    TensorSpan           scales{};
    TensorSpan           extra{};

    uint64_t total_nbytes() const noexcept {
        return payload_nbytes + scales_nbytes + extra_nbytes;
    }
};

struct OmoeHeaderInfo {
    uint32_t        format_version = 0u;
    uint32_t        flags          = 0u;
    uint32_t        header_len     = 0u;
    uint32_t        header_crc32   = 0u;
    uint64_t        payload_offset = 0ULL;
    std::string     created_by;
    std::string     default_moe_codec;
    std::string     shared_expert_codec;
    std::string     rht_mode;
    double          rms_alpha    = 0.0;
    bool            zero_calib   = false;
    bool            zero_pruning = false;
    core::JsonValue model_metadata;
};

// Zero-copy 64-byte-aligned `.omoe` v1 container reader (`OMOE_V1_SPEC.md`).
class OmoeReader final : public IWeightStore {
public:
    OmoeReader() = default;
    ~OmoeReader() override { close(); }

    OmoeReader(const OmoeReader&) = delete;
    OmoeReader& operator=(const OmoeReader&) = delete;
    OmoeReader(OmoeReader&&) noexcept = default;
    OmoeReader& operator=(OmoeReader&&) noexcept = default;

    orbiq_status_t open(const std::string& path_utf8, std::string* err_out = nullptr);
    void           close() noexcept;

    // `IWeightStore` implementation
    bool           is_open() const noexcept override { return open_; }
    size_t         tensor_count() const noexcept override { return tensors_.size(); }
    bool           has_tensor(std::string_view name) const noexcept override;
    uint64_t       file_size_bytes() const noexcept override {
        return static_cast<uint64_t>(mmap_.size());
    }
    TensorSpan     raw_slice(uint64_t offset, uint64_t nbytes) const noexcept override;
    orbiq_status_t verify_integrity(bool full_sha256,
                                    std::string* err_out = nullptr) const override;

    // `.omoe` v1 specific queries & verification
    TensorSpan slice(uint64_t offset, uint64_t nbytes) const noexcept {
        return raw_slice(offset, nbytes);
    }

    orbiq_status_t verify_header(std::string* err_out = nullptr) const;
    orbiq_status_t verify_codec_tables_sha256(std::string* err_out = nullptr) const;
    orbiq_status_t verify_tensor_sha256(const OmoeTensorView& tensor,
                                        std::string* err_out = nullptr) const;
    orbiq_status_t verify_all_sha256(std::string* err_out = nullptr) const;

    const OmoeTensorView*     find_tensor(std::string_view name) const noexcept;
    const OmoeCodecTableView* codec_table(omoe_codec_id_t codec_id,
                                          std::string_view variant = {}) const noexcept;
    const OmoeCodecTableView* codec_table(std::string_view codec_id_str,
                                          std::string_view variant = {}) const noexcept;

    const OmoeHeaderInfo&                  header() const noexcept { return header_; }
    const std::vector<OmoeTensorView>&     tensors() const noexcept { return tensors_; }
    const std::vector<OmoeCodecTableView>& codec_tables() const noexcept { return codec_tables_; }

private:
    bool                                    open_ = false;
    core::MmapFile                          mmap_;
    OmoeHeaderInfo                          header_{};
    std::vector<OmoeCodecTableView>         codec_tables_;
    std::vector<OmoeTensorView>             tensors_;
    std::unordered_map<std::string_view, size_t> name_index_;
};

} // namespace orbiq::format

#endif // ORBIQ_FORMAT_OMOE_READER_H
