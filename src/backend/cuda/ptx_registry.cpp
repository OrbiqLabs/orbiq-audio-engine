#include "backend/cuda/ptx_registry.h"

#include "orbiq_aot_ptx.inc"

#include <map>
#include <utility>

namespace orbiq::cuda {

PtxKernelRegistry::~PtxKernelRegistry() {
    unload_all();
}

PtxKernelRegistry::PtxKernelRegistry(PtxKernelRegistry&& other)
    : driver_(other.driver_),
      modules_(std::move(other.modules_)),
      funcs_(std::move(other.funcs_)),
      attr_index_(std::move(other.attr_index_)),
      attrs_(std::move(other.attrs_)) {
    other.driver_ = nullptr;
    other.modules_.clear();
    other.funcs_.clear();
    other.attr_index_.clear();
    other.attrs_.clear();
}

PtxKernelRegistry& PtxKernelRegistry::operator=(PtxKernelRegistry&& other) {
    if (this != &other) {
        unload_all();
        driver_       = other.driver_;
        modules_      = std::move(other.modules_);
        funcs_        = std::move(other.funcs_);
        attr_index_   = std::move(other.attr_index_);
        attrs_        = std::move(other.attrs_);
        other.driver_ = nullptr;
        other.modules_.clear();
        other.funcs_.clear();
        other.attr_index_.clear();
        other.attrs_.clear();
    }
    return *this;
}

void PtxKernelRegistry::unload_all() noexcept {
    if (driver_) {
        for (ModuleHandle mod : modules_) {
            driver_->module_unload(mod);
        }
    }
    modules_.clear();
    funcs_.clear();
    attr_index_.clear();
    attrs_.clear();
    driver_ = nullptr;
}

orbiq_status_t PtxKernelRegistry::load_module_ptx(
    const CudaDriver&               driver,
    std::string_view                module_name,
    std::string_view                arch,
    const char*                     ptx_null_terminated,
    const std::vector<std::string>& kernel_names,
    bool                            enforce_zero_local,
    std::string*                    err_out
) {
    if (!driver.is_open() || !ptx_null_terminated) {
        if (err_out) *err_out = "Invalid CUDA driver or null PTX payload";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (driver_ != nullptr && driver_ != &driver) {
        if (err_out) *err_out = "PtxKernelRegistry already bound to a different CudaDriver";
        return ORBIQ_ERR_INVALID_ARG;
    }

    ModuleHandle mod = nullptr;
    std::string jit_info;
    std::string jit_err;
    orbiq_status_t st = driver.module_load_ptx(&mod, ptx_null_terminated, &jit_info, &jit_err);
    if (st != ORBIQ_OK) {
        if (err_out) {
            *err_out = "Failed loading PTX module '" + std::string(module_name) +
                       "' (" + std::string(arch) + "): " + jit_err;
        }
        return st;
    }

    std::vector<std::pair<std::string, FunctionHandle>> loaded_funcs;
    std::vector<KernelAttributes> loaded_attrs;
    loaded_funcs.reserve(kernel_names.size());
    loaded_attrs.reserve(kernel_names.size());

    for (const std::string& kname : kernel_names) {
        FunctionHandle fn = nullptr;
        st = driver.module_get_function(&fn, mod, kname.c_str());
        if (st != ORBIQ_OK) {
            driver.module_unload(mod);
            if (err_out) {
                *err_out = "Kernel '" + kname + "' not found in module '" +
                           std::string(module_name) + "': " + driver.last_error();
            }
            return st;
        }

        FuncResourceInfo res{};
        st = driver.func_query_resources(fn, &res);
        if (st != ORBIQ_OK) {
            driver.module_unload(mod);
            if (err_out) {
                *err_out = "Failed querying CUDA function attributes for '" + kname +
                           "': " + driver.last_error();
            }
            return st;
        }

        if (enforce_zero_local && res.local_bytes > 0) {
            driver.module_unload(mod);
            if (err_out) {
                *err_out = "Register spill violation in CUDA kernel '" + kname +
                           "' (module '" + std::string(module_name) + "', arch " +
                           std::string(arch) + "): CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = " +
                           std::to_string(res.local_bytes) + " B > 0 B (regs=" +
                           std::to_string(res.num_regs) + ", smem=" +
                           std::to_string(res.shared_bytes) + " B)";
            }
            return ORBIQ_ERR_CUDA;
        }

        KernelAttributes ka{};
        ka.name                  = kname;
        ka.module_name           = std::string(module_name);
        ka.arch                  = std::string(arch);
        ka.local_bytes           = res.local_bytes;
        ka.num_regs              = res.num_regs;
        ka.shared_bytes          = res.shared_bytes;
        ka.const_bytes           = res.const_bytes;
        ka.max_threads_per_block = res.max_threads_per_block;

        loaded_funcs.emplace_back(kname, fn);
        loaded_attrs.push_back(std::move(ka));
    }

    driver_ = &driver;
    modules_.push_back(mod);
    for (size_t i = 0; i < loaded_funcs.size(); ++i) {
        const std::string& kname = loaded_funcs[i].first;
        funcs_[kname] = loaded_funcs[i].second;
        attr_index_[kname] = attrs_.size();
        attrs_.push_back(std::move(loaded_attrs[i]));
    }
    return ORBIQ_OK;
}

orbiq_status_t PtxKernelRegistry::load_all(
    const CudaDriver& driver,
    bool              enforce_zero_local,
    std::string*      err_out
) {
    unload_all();
    if (!driver.is_open()) {
        if (err_out) *err_out = "CudaDriver is not open";
        return ORBIQ_ERR_INVALID_ARG;
    }

    const auto& dev_info = driver.device_info();
    const uint32_t dev_cc = static_cast<uint32_t>(dev_info.cc_major) * 10u +
                            static_cast<uint32_t>(dev_info.cc_minor);
    if (dev_cc < 75u) {
        if (err_out) {
            *err_out = "Orbiq Engine requires NVIDIA GPU sm_75+ (detected sm_" +
                       std::to_string(dev_cc) + ")";
        }
        return ORBIQ_ERR_UNSUPPORTED;
    }

    // Group embedded PTX blobs by module_name and select highest arch CC <= device CC.
    std::map<std::string_view, const aot::EmbeddedPtxModule*> best_by_module;
    for (size_t i = 0; i < aot::kEmbeddedPtxModuleCount; ++i) {
        const auto& entry = aot::kEmbeddedPtxModules[i];
        const uint32_t entry_cc = entry.cc_major * 10u + entry.cc_minor;
        if (entry_cc > dev_cc) continue;
        auto it = best_by_module.find(entry.module_name);
        if (it == best_by_module.end()) {
            best_by_module.emplace(entry.module_name, &entry);
        } else {
            const uint32_t cur_cc = it->second->cc_major * 10u + it->second->cc_minor;
            if (entry_cc > cur_cc) {
                it->second = &entry;
            }
        }
    }

    if (best_by_module.empty()) {
        if (err_out) *err_out = "No compatible embedded AOT PTX modules found for device CC";
        return ORBIQ_ERR_UNSUPPORTED;
    }

    for (const auto& [mod_name, entry] : best_by_module) {
        std::vector<std::string> knames;
        knames.reserve(entry->kernel_count);
        for (size_t k = 0; k < entry->kernel_count; ++k) {
            knames.emplace_back(entry->kernel_names[k]);
        }
        orbiq_status_t st = load_module_ptx(
            driver,
            mod_name,
            entry->arch,
            reinterpret_cast<const char*>(entry->ptx_data),
            knames,
            enforce_zero_local,
            err_out
        );
        if (st != ORBIQ_OK) {
            unload_all();
            return st;
        }
    }
    return ORBIQ_OK;
}

FunctionHandle PtxKernelRegistry::get_func(std::string_view name) const noexcept {
    auto it = funcs_.find(std::string(name));
    return (it == funcs_.end()) ? nullptr : it->second;
}

bool PtxKernelRegistry::has_func(std::string_view name) const noexcept {
    return get_func(name) != nullptr;
}

const KernelAttributes* PtxKernelRegistry::get_attributes(std::string_view name) const noexcept {
    auto it = attr_index_.find(std::string(name));
    if (it == attr_index_.end()) return nullptr;
    return &attrs_[it->second];
}

orbiq_status_t PtxKernelRegistry::set_max_dynamic_shared_mem(
    const CudaDriver& driver,
    std::string_view  kernel_name,
    uint32_t          nbytes
) const {
    FunctionHandle fn = get_func(kernel_name);
    if (!fn) return ORBIQ_ERR_NOT_FOUND;
    return driver.func_set_attribute(fn, kCuFuncAttrMaxDynamicSharedBytes, static_cast<int32_t>(nbytes));
}

} // namespace orbiq::cuda
