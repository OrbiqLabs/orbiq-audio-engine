#ifndef ORBIQ_BACKEND_CUDA_PTX_REGISTRY_H
#define ORBIQ_BACKEND_CUDA_PTX_REGISTRY_H

#include "backend/cuda/cuda_driver.h"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace orbiq::cuda {

struct TransparentStringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
    size_t operator()(const std::string& s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
    size_t operator()(const char* s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

struct KernelAttributes {
    std::string name;
    std::string module_name;
    std::string arch;
    int32_t     local_bytes           = 0;
    int32_t     num_regs              = 0;
    int32_t     shared_bytes          = 0;
    int32_t     const_bytes           = 0;
    int32_t     max_threads_per_block = 0;
};

// Loads embedded AOT PTX modules into the active CUDA context via `cuModuleLoadDataEx`,
// forward-JIT compiled by the NVIDIA driver (zero runtime NVRTC / CUDA Toolkit dependency),
// and mechanically enforces `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0` (`loc = 0 B`).
class PtxKernelRegistry {
public:
    PtxKernelRegistry() = default;
    ~PtxKernelRegistry();

    PtxKernelRegistry(const PtxKernelRegistry&) = delete;
    PtxKernelRegistry& operator=(const PtxKernelRegistry&) = delete;
    PtxKernelRegistry(PtxKernelRegistry&& other);
    PtxKernelRegistry& operator=(PtxKernelRegistry&& other);

    // Loads every embedded AOT PTX module matching the live device CC (highest arch <= device CC).
    // When `enforce_zero_local == true`, any kernel with `local_bytes > 0` fails immediately.
    orbiq_status_t load_all(
        const CudaDriver& driver,
        bool              enforce_zero_local = true,
        std::string*      err_out            = nullptr
    );

    // Loads a single PTX module (null-terminated PTX string) and audits every named kernel.
    orbiq_status_t load_module_ptx(
        const CudaDriver&               driver,
        std::string_view                module_name,
        std::string_view                arch,
        const char*                     ptx_null_terminated,
        const std::vector<std::string>& kernel_names,
        bool                            enforce_zero_local = true,
        std::string*                    err_out            = nullptr
    );

    void unload_all() noexcept;

    FunctionHandle          get_func(std::string_view name) const noexcept;
    bool                    has_func(std::string_view name) const noexcept;
    const KernelAttributes* get_attributes(std::string_view name) const noexcept;
    const std::vector<KernelAttributes>& all_attributes() const noexcept { return attrs_; }
    size_t                  kernel_count() const noexcept { return funcs_.size(); }
    size_t                  module_count() const noexcept { return modules_.size(); }

    orbiq_status_t set_max_dynamic_shared_mem(
        const CudaDriver& driver,
        std::string_view  kernel_name,
        uint32_t          nbytes
    ) const;

private:
    const CudaDriver* driver_ = nullptr;
    std::vector<ModuleHandle> modules_;
    std::unordered_map<std::string, FunctionHandle, TransparentStringHash, std::equal_to<>> funcs_;
    std::unordered_map<std::string, size_t, TransparentStringHash, std::equal_to<>>         attr_index_;
    std::vector<KernelAttributes> attrs_;
};

} // namespace orbiq::cuda

#endif // ORBIQ_BACKEND_CUDA_PTX_REGISTRY_H
