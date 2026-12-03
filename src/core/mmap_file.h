#ifndef ORBIQ_CORE_MMAP_FILE_H
#define ORBIQ_CORE_MMAP_FILE_H

#include "orbiq/engine.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace orbiq::core {

// RAII read-only memory-mapped file (Win32 UTF-8 CreateFileW / POSIX mmap).
// All slice accesses are overflow- and bounds-checked.
class MmapFile {
public:
    MmapFile() noexcept = default;
    ~MmapFile() noexcept { close(); }

    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    MmapFile(MmapFile&& other) noexcept;
    MmapFile& operator=(MmapFile&& other) noexcept;

    static orbiq_status_t open_readonly(
        const std::string& path_utf8,
        MmapFile&          out,
        std::string*       err_out = nullptr
    );

    void close() noexcept;

    bool           is_open() const noexcept { return open_; }
    const uint8_t* data() const noexcept { return data_; }
    size_t         size() const noexcept { return size_; }

    std::span<const uint8_t> bytes() const noexcept {
        return {data_, size_};
    }

    // Returns empty span if [offset, offset + nbytes) is out of bounds or overflows.
    std::span<const uint8_t> slice(uint64_t offset, uint64_t nbytes) const noexcept {
        if (!open_ || nbytes == 0u) return {};
        if (offset > static_cast<uint64_t>(size_) ||
            nbytes > static_cast<uint64_t>(size_) - offset) {
            return {};
        }
        return {data_ + static_cast<size_t>(offset), static_cast<size_t>(nbytes)};
    }

private:
    bool           open_ = false;
    const uint8_t* data_ = nullptr;
    size_t         size_ = 0u;
#if defined(_WIN32)
    void* file_handle_ = nullptr;
    void* map_handle_  = nullptr;
#else
    int   fd_          = -1;
#endif
};

} // namespace orbiq::core

#endif // ORBIQ_CORE_MMAP_FILE_H
