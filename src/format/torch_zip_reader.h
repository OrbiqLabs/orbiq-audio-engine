#ifndef ORBIQ_FORMAT_TORCH_ZIP_READER_H
#define ORBIQ_FORMAT_TORCH_ZIP_READER_H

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

struct TorchTensorView {
    std::string          name;
    std::string          storage_key;
    omoe_dtype_t         dtype                = OMOE_DTYPE_NONE;
    uint64_t             storage_offset_elems = 0ULL;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    bool                 is_contiguous = true;
    uint64_t             file_offset   = 0ULL;
    TensorSpan           data{};

    size_t numel() const noexcept {
        if (shape.empty()) return 1u;
        size_t n = 1u;
        for (int64_t d : shape) {
            if (d <= 0) return 0u;
            n *= static_cast<size_t>(d);
        }
        return n;
    }
};

// Zero-PyTorch, zero-copy mmap reader for PyTorch ZIP_STORED archives (`codec.pth`).
// Parses the ZIP32/ZIP64 central directory and evaluates `data.pkl` to expose
// direct mmap spans into `data/<storage_key>` without copying weight payloads.
class TorchZipReader final : public IWeightStore {
public:
    TorchZipReader() = default;
    ~TorchZipReader() override { close(); }

    TorchZipReader(const TorchZipReader&) = delete;
    TorchZipReader& operator=(const TorchZipReader&) = delete;
    TorchZipReader(TorchZipReader&&) noexcept = default;
    TorchZipReader& operator=(TorchZipReader&&) noexcept = default;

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

    const TorchTensorView*              find_tensor(std::string_view name) const noexcept;
    const std::vector<TorchTensorView>& tensors() const noexcept { return tensors_; }
    bool                                is_big_endian() const noexcept { return big_endian_; }

private:
    bool                                         open_       = false;
    bool                                         big_endian_ = false;
    core::MmapFile                               mmap_;
    std::vector<TorchTensorView>                 tensors_;
    std::unordered_map<std::string_view, size_t> name_index_;
};

} // namespace orbiq::format

#endif // ORBIQ_FORMAT_TORCH_ZIP_READER_H
