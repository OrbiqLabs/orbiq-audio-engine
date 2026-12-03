#include "core/mmap_file.h"

#include <utility>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace orbiq::core {

MmapFile::MmapFile(MmapFile&& other) noexcept
    : open_(other.open_),
      data_(other.data_),
      size_(other.size_)
#if defined(_WIN32)
      , file_handle_(other.file_handle_),
      map_handle_(other.map_handle_)
#else
      , fd_(other.fd_)
#endif
{
    other.open_ = false;
    other.data_ = nullptr;
    other.size_ = 0u;
#if defined(_WIN32)
    other.file_handle_ = nullptr;
    other.map_handle_  = nullptr;
#else
    other.fd_ = -1;
#endif
}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
    if (this != &other) {
        close();
        open_ = other.open_;
        data_ = other.data_;
        size_ = other.size_;
#if defined(_WIN32)
        file_handle_       = other.file_handle_;
        map_handle_        = other.map_handle_;
        other.file_handle_ = nullptr;
        other.map_handle_  = nullptr;
#else
        fd_       = other.fd_;
        other.fd_ = -1;
#endif
        other.open_ = false;
        other.data_ = nullptr;
        other.size_ = 0u;
    }
    return *this;
}

void MmapFile::close() noexcept {
#if defined(_WIN32)
    if (data_ != nullptr) {
        UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    if (map_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (data_ != nullptr && size_ > 0u) {
        munmap(const_cast<uint8_t*>(data_), size_);
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    size_ = 0u;
    open_ = false;
}

orbiq_status_t MmapFile::open_readonly(
    const std::string& path_utf8,
    MmapFile&          out,
    std::string*       err_out
) {
    out.close();
    if (path_utf8.empty()) {
        if (err_out) *err_out = "MmapFile: empty file path";
        return ORBIQ_ERR_INVALID_ARG;
    }

#if defined(_WIN32)
    const int wlen = MultiByteToWideChar(
        CP_UTF8, 0, path_utf8.data(), static_cast<int>(path_utf8.size()), nullptr, 0);
    if (wlen <= 0) {
        if (err_out) *err_out = "MmapFile: invalid UTF-8 file path";
        return ORBIQ_ERR_INVALID_ARG;
    }
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(
        CP_UTF8, 0, path_utf8.data(), static_cast<int>(path_utf8.size()), wpath.data(), wlen);

    HANDLE hf = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr
    );
    if (hf == INVALID_HANDLE_VALUE) {
        if (err_out) *err_out = "MmapFile: failed opening file: " + path_utf8;
        return ORBIQ_ERR_IO;
    }

    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hf, &li) || li.QuadPart < 0) {
        CloseHandle(hf);
        if (err_out) *err_out = "MmapFile: GetFileSizeEx failed: " + path_utf8;
        return ORBIQ_ERR_IO;
    }

    out.file_handle_ = hf;
    out.size_        = static_cast<size_t>(li.QuadPart);
    if (out.size_ == 0u) {
        out.data_ = nullptr;
        out.open_ = true;
        return ORBIQ_OK;
    }

    HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
    if (hm == nullptr) {
        out.close();
        if (err_out) *err_out = "MmapFile: CreateFileMappingW failed: " + path_utf8;
        return ORBIQ_ERR_IO;
    }
    out.map_handle_ = hm;

    const void* view = MapViewOfFile(hm, FILE_MAP_READ, 0u, 0u, 0u);
    if (view == nullptr) {
        out.close();
        if (err_out) *err_out = "MmapFile: MapViewOfFile failed: " + path_utf8;
        return ORBIQ_ERR_IO;
    }
    out.data_ = static_cast<const uint8_t*>(view);
    out.open_ = true;
    return ORBIQ_OK;
#else
    const int fd = ::open(path_utf8.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_out) *err_out = "MmapFile: failed opening file: " + path_utf8;
        return ORBIQ_ERR_IO;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        if (err_out) *err_out = "MmapFile: fstat failed: " + path_utf8;
        return ORBIQ_ERR_IO;
    }
    out.fd_   = fd;
    out.size_ = static_cast<size_t>(st.st_size);
    if (out.size_ == 0u) {
        out.data_ = nullptr;
        out.open_ = true;
        return ORBIQ_OK;
    }
    void* view = ::mmap(nullptr, out.size_, PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        out.close();
        if (err_out) *err_out = "MmapFile: mmap failed: " + path_utf8;
        return ORBIQ_ERR_IO;
    }
    out.data_ = static_cast<const uint8_t*>(view);
    out.open_ = true;
    return ORBIQ_OK;
#endif
}

} // namespace orbiq::core
