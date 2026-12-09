#include "backend/cuda/cuda_driver.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace orbiq::cuda {

namespace {

#ifdef _WIN32
#  define ORBIQ_CUDAAPI __stdcall
#else
#  define ORBIQ_CUDAAPI
#endif

using CUresult    = int32_t;
using CUdevice    = int32_t;
using CUcontext   = void*;
using CUmodule    = void*;
using CUfunction  = void*;
using CUstream    = void*;
using CUevent     = void*;
using CUgraph     = void*;
using CUgraphExec = void*;
using CUdeviceptr = uint64_t;

using PFN_cuInit                       = CUresult(ORBIQ_CUDAAPI*)(uint32_t);
using PFN_cuDeviceGetCount             = CUresult(ORBIQ_CUDAAPI*)(int32_t*);
using PFN_cuDeviceGet                  = CUresult(ORBIQ_CUDAAPI*)(CUdevice*, int32_t);
using PFN_cuDeviceGetName              = CUresult(ORBIQ_CUDAAPI*)(char*, int32_t, CUdevice);
using PFN_cuDeviceGetAttribute         = CUresult(ORBIQ_CUDAAPI*)(int32_t*, int32_t, CUdevice);
using PFN_cuDeviceTotalMem             = CUresult(ORBIQ_CUDAAPI*)(size_t*, CUdevice);
using PFN_cuDevicePrimaryCtxRetain     = CUresult(ORBIQ_CUDAAPI*)(CUcontext*, CUdevice);
using PFN_cuDevicePrimaryCtxRelease    = CUresult(ORBIQ_CUDAAPI*)(CUdevice);
using PFN_cuCtxSetCurrent              = CUresult(ORBIQ_CUDAAPI*)(CUcontext);
using PFN_cuCtxSynchronize             = CUresult(ORBIQ_CUDAAPI*)(void);
using PFN_cuMemGetInfo                 = CUresult(ORBIQ_CUDAAPI*)(size_t*, size_t*);
using PFN_cuMemAlloc                   = CUresult(ORBIQ_CUDAAPI*)(CUdeviceptr*, size_t);
using PFN_cuMemFree                    = CUresult(ORBIQ_CUDAAPI*)(CUdeviceptr);
using PFN_cuMemsetD8                   = CUresult(ORBIQ_CUDAAPI*)(CUdeviceptr, uint8_t, size_t);
using PFN_cuMemsetD8Async              = CUresult(ORBIQ_CUDAAPI*)(CUdeviceptr, uint8_t, size_t, CUstream);
using PFN_cuMemsetD32                  = CUresult(ORBIQ_CUDAAPI*)(CUdeviceptr, uint32_t, size_t);
using PFN_cuMemsetD32Async             = CUresult(ORBIQ_CUDAAPI*)(CUdeviceptr, uint32_t, size_t, CUstream);
using PFN_cuMemcpyHtoD                 = CUresult(ORBIQ_CUDAAPI*)(CUdeviceptr, const void*, size_t);
using PFN_cuMemcpyDtoH                 = CUresult(ORBIQ_CUDAAPI*)(void*, CUdeviceptr, size_t);
using PFN_cuMemcpyDtoD                 = CUresult(ORBIQ_CUDAAPI*)(CUdeviceptr, CUdeviceptr, size_t);
using PFN_cuMemcpyHtoDAsync            = CUresult(ORBIQ_CUDAAPI*)(CUdeviceptr, const void*, size_t, CUstream);
using PFN_cuMemcpyDtoHAsync            = CUresult(ORBIQ_CUDAAPI*)(void*, CUdeviceptr, size_t, CUstream);
using PFN_cuMemcpyDtoDAsync            = CUresult(ORBIQ_CUDAAPI*)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
using PFN_cuMemHostAlloc               = CUresult(ORBIQ_CUDAAPI*)(void**, size_t, uint32_t);
using PFN_cuMemFreeHost                = CUresult(ORBIQ_CUDAAPI*)(void*);
using PFN_cuMemHostRegister            = CUresult(ORBIQ_CUDAAPI*)(void*, size_t, uint32_t);
using PFN_cuMemHostUnregister          = CUresult(ORBIQ_CUDAAPI*)(void*);
using PFN_cuMemHostGetDevicePointer    = CUresult(ORBIQ_CUDAAPI*)(CUdeviceptr*, void*, uint32_t);
using PFN_cuStreamCreate               = CUresult(ORBIQ_CUDAAPI*)(CUstream*, uint32_t);
using PFN_cuStreamDestroy              = CUresult(ORBIQ_CUDAAPI*)(CUstream);
using PFN_cuStreamSynchronize          = CUresult(ORBIQ_CUDAAPI*)(CUstream);
using PFN_cuStreamWaitEvent            = CUresult(ORBIQ_CUDAAPI*)(CUstream, CUevent, uint32_t);
using PFN_cuStreamQuery                = CUresult(ORBIQ_CUDAAPI*)(CUstream);
using PFN_cuStreamIsCapturing          = CUresult(ORBIQ_CUDAAPI*)(CUstream, int32_t*);
using PFN_cuEventCreate                = CUresult(ORBIQ_CUDAAPI*)(CUevent*, uint32_t);
using PFN_cuEventDestroy               = CUresult(ORBIQ_CUDAAPI*)(CUevent);
using PFN_cuEventRecord                = CUresult(ORBIQ_CUDAAPI*)(CUevent, CUstream);
using PFN_cuEventRecordWithFlags       = CUresult(ORBIQ_CUDAAPI*)(CUevent, CUstream, uint32_t);
using PFN_cuEventSynchronize           = CUresult(ORBIQ_CUDAAPI*)(CUevent);
using PFN_cuEventElapsedTime           = CUresult(ORBIQ_CUDAAPI*)(float*, CUevent, CUevent);
using PFN_cuEventQuery                 = CUresult(ORBIQ_CUDAAPI*)(CUevent);
using PFN_cuModuleLoadDataEx           = CUresult(ORBIQ_CUDAAPI*)(CUmodule*, const void*, uint32_t, int32_t*, void**);
using PFN_cuModuleUnload               = CUresult(ORBIQ_CUDAAPI*)(CUmodule);
using PFN_cuModuleGetFunction          = CUresult(ORBIQ_CUDAAPI*)(CUfunction*, CUmodule, const char*);
using PFN_cuFuncGetAttribute           = CUresult(ORBIQ_CUDAAPI*)(int32_t*, int32_t, CUfunction);
using PFN_cuFuncSetAttribute           = CUresult(ORBIQ_CUDAAPI*)(CUfunction, int32_t, int32_t);
using PFN_cuLaunchKernel               = CUresult(ORBIQ_CUDAAPI*)(
    CUfunction, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, CUstream, void**, void**);
using PFN_cuStreamBeginCapture         = CUresult(ORBIQ_CUDAAPI*)(CUstream, int32_t);
using PFN_cuStreamEndCapture           = CUresult(ORBIQ_CUDAAPI*)(CUstream, CUgraph*);
using PFN_cuGraphInstantiateWithFlags  = CUresult(ORBIQ_CUDAAPI*)(CUgraphExec*, CUgraph, uint64_t);
using PFN_cuGraphInstantiateV2         = CUresult(ORBIQ_CUDAAPI*)(CUgraphExec*, CUgraph, void**, char*, size_t);
using PFN_cuGraphLaunch                = CUresult(ORBIQ_CUDAAPI*)(CUgraphExec, CUstream);
using PFN_cuGraphExecDestroy           = CUresult(ORBIQ_CUDAAPI*)(CUgraphExec);
using PFN_cuGraphDestroy               = CUresult(ORBIQ_CUDAAPI*)(CUgraph);
using PFN_cuGetErrorName               = CUresult(ORBIQ_CUDAAPI*)(CUresult, const char**);
using PFN_cuGetErrorString             = CUresult(ORBIQ_CUDAAPI*)(CUresult, const char**);

// Optional NVML telemetry types
using nvmlReturn_t = int32_t;
using nvmlDevice_t = void*;
using PFN_nvmlInit                     = nvmlReturn_t(*)(void);
using PFN_nvmlShutdown                 = nvmlReturn_t(*)(void);
using PFN_nvmlDeviceGetHandleByIndex   = nvmlReturn_t(*)(uint32_t, nvmlDevice_t*);
using PFN_nvmlDeviceGetClockInfo       = nvmlReturn_t(*)(nvmlDevice_t, int32_t, uint32_t*);
using PFN_nvmlDeviceGetTemperature     = nvmlReturn_t(*)(nvmlDevice_t, int32_t, uint32_t*);
using PFN_nvmlDeviceGetPowerUsage      = nvmlReturn_t(*)(nvmlDevice_t, uint32_t*);

void* open_shared_lib(const char* name) noexcept {
#ifdef _WIN32
    return static_cast<void*>(LoadLibraryA(name));
#else
    return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}

void close_shared_lib(void* h) noexcept {
    if (!h) return;
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(h));
#else
    dlclose(h);
#endif
}

template <typename Fn>
bool load_sym_opt(void* lib, const char* name, Fn& out) noexcept {
    out = nullptr;
    if (!lib) return false;
#ifdef _WIN32
    FARPROC p = GetProcAddress(static_cast<HMODULE>(lib), name);
    if (!p) return false;
    std::memcpy(&out, &p, sizeof(out));
    return true;
#else
    void* p = dlsym(lib, name);
    if (!p) return false;
    std::memcpy(&out, &p, sizeof(out));
    return true;
#endif
}

template <typename Fn>
bool load_sym_pair(void* lib, const char* primary, const char* fallback, Fn& out) noexcept {
    if (load_sym_opt(lib, primary, out)) return true;
    if (fallback != nullptr && load_sym_opt(lib, fallback, out)) return true;
    return false;
}

constexpr int32_t kCudaErrorNotReady = 600;

} // namespace

struct CudaDriver::Impl {
    void* cuda_lib = nullptr;
    void* nvml_lib = nullptr;
    bool  nvml_initialized = false;
    nvmlDevice_t nvml_dev = nullptr;

    PFN_cuInit                      cuInit = nullptr;
    PFN_cuDeviceGetCount            cuDeviceGetCount = nullptr;
    PFN_cuDeviceGet                 cuDeviceGet = nullptr;
    PFN_cuDeviceGetName             cuDeviceGetName = nullptr;
    PFN_cuDeviceGetAttribute        cuDeviceGetAttribute = nullptr;
    PFN_cuDeviceTotalMem            cuDeviceTotalMem = nullptr;
    PFN_cuDevicePrimaryCtxRetain    cuDevicePrimaryCtxRetain = nullptr;
    PFN_cuDevicePrimaryCtxRelease   cuDevicePrimaryCtxRelease = nullptr;
    PFN_cuCtxSetCurrent             cuCtxSetCurrent = nullptr;
    PFN_cuCtxSynchronize            cuCtxSynchronize = nullptr;
    PFN_cuMemGetInfo                cuMemGetInfo = nullptr;
    PFN_cuMemAlloc                  cuMemAlloc = nullptr;
    PFN_cuMemFree                   cuMemFree = nullptr;
    PFN_cuMemsetD8                  cuMemsetD8 = nullptr;
    PFN_cuMemsetD8Async             cuMemsetD8Async = nullptr;
    PFN_cuMemsetD32                 cuMemsetD32 = nullptr;
    PFN_cuMemsetD32Async            cuMemsetD32Async = nullptr;
    PFN_cuMemcpyHtoD                cuMemcpyHtoD = nullptr;
    PFN_cuMemcpyDtoH                cuMemcpyDtoH = nullptr;
    PFN_cuMemcpyDtoD                cuMemcpyDtoD = nullptr;
    PFN_cuMemcpyHtoDAsync           cuMemcpyHtoDAsync = nullptr;
    PFN_cuMemcpyDtoHAsync           cuMemcpyDtoHAsync = nullptr;
    PFN_cuMemcpyDtoDAsync           cuMemcpyDtoDAsync = nullptr;
    PFN_cuMemHostAlloc              cuMemHostAlloc = nullptr;
    PFN_cuMemFreeHost               cuMemFreeHost = nullptr;
    PFN_cuMemHostRegister           cuMemHostRegister = nullptr;
    PFN_cuMemHostUnregister         cuMemHostUnregister = nullptr;
    PFN_cuMemHostGetDevicePointer   cuMemHostGetDevicePointer = nullptr;
    PFN_cuStreamCreate              cuStreamCreate = nullptr;
    PFN_cuStreamDestroy             cuStreamDestroy = nullptr;
    PFN_cuStreamSynchronize         cuStreamSynchronize = nullptr;
    PFN_cuStreamWaitEvent           cuStreamWaitEvent = nullptr;
    PFN_cuStreamQuery               cuStreamQuery = nullptr;
    PFN_cuStreamIsCapturing         cuStreamIsCapturing = nullptr;
    PFN_cuEventCreate               cuEventCreate = nullptr;
    PFN_cuEventDestroy              cuEventDestroy = nullptr;
    PFN_cuEventRecord               cuEventRecord = nullptr;
    PFN_cuEventRecordWithFlags      cuEventRecordWithFlags = nullptr;
    PFN_cuEventSynchronize          cuEventSynchronize = nullptr;
    PFN_cuEventElapsedTime          cuEventElapsedTime = nullptr;
    PFN_cuEventQuery                cuEventQuery = nullptr;
    PFN_cuModuleLoadDataEx          cuModuleLoadDataEx = nullptr;
    PFN_cuModuleUnload              cuModuleUnload = nullptr;
    PFN_cuModuleGetFunction         cuModuleGetFunction = nullptr;
    PFN_cuFuncGetAttribute          cuFuncGetAttribute = nullptr;
    PFN_cuFuncSetAttribute          cuFuncSetAttribute = nullptr;
    PFN_cuLaunchKernel              cuLaunchKernel = nullptr;
    PFN_cuStreamBeginCapture        cuStreamBeginCapture = nullptr;
    PFN_cuStreamEndCapture          cuStreamEndCapture = nullptr;
    PFN_cuGraphInstantiateWithFlags cuGraphInstantiateWithFlags = nullptr;
    PFN_cuGraphInstantiateV2        cuGraphInstantiateV2 = nullptr;
    PFN_cuGraphLaunch               cuGraphLaunch = nullptr;
    PFN_cuGraphExecDestroy          cuGraphExecDestroy = nullptr;
    PFN_cuGraphDestroy              cuGraphDestroy = nullptr;
    PFN_cuGetErrorName              cuGetErrorName = nullptr;
    PFN_cuGetErrorString            cuGetErrorString = nullptr;

    PFN_nvmlInit                    nvmlInit = nullptr;
    PFN_nvmlShutdown                nvmlShutdown = nullptr;
    PFN_nvmlDeviceGetHandleByIndex  nvmlDeviceGetHandleByIndex = nullptr;
    PFN_nvmlDeviceGetClockInfo      nvmlDeviceGetClockInfo = nullptr;
    PFN_nvmlDeviceGetTemperature    nvmlDeviceGetTemperature = nullptr;
    PFN_nvmlDeviceGetPowerUsage     nvmlDeviceGetPowerUsage = nullptr;

    mutable std::mutex                      alloc_mu;
    std::unordered_map<DevicePtr, size_t>   live_allocs;
    std::unordered_set<GraphExecHandle>     live_graph_execs;
    std::atomic<uint64_t>                   live_alloc_bytes{0ULL};
    std::atomic<uint64_t>                   peak_alloc_bytes{0ULL};
    std::atomic<uint64_t>                   live_alloc_count{0ULL};
    std::atomic<uint64_t>                   live_graph_exec_count{0ULL};

    ~Impl() {
        if (nvml_initialized && nvmlShutdown) {
            nvmlShutdown();
        }
        close_shared_lib(nvml_lib);
        close_shared_lib(cuda_lib);
    }

    void try_init_nvml(uint32_t device_idx) noexcept {
#ifdef _WIN32
        nvml_lib = open_shared_lib("nvml.dll");
#else
        nvml_lib = open_shared_lib("libnvidia-ml.so.1");
        if (!nvml_lib) nvml_lib = open_shared_lib("libnvidia-ml.so");
#endif
        if (!nvml_lib) return;
        const bool ok =
            load_sym_pair(nvml_lib, "nvmlInit_v2", "nvmlInit", nvmlInit) &&
            load_sym_opt(nvml_lib, "nvmlShutdown", nvmlShutdown) &&
            load_sym_pair(nvml_lib, "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex",
                          nvmlDeviceGetHandleByIndex) &&
            load_sym_opt(nvml_lib, "nvmlDeviceGetClockInfo", nvmlDeviceGetClockInfo) &&
            load_sym_opt(nvml_lib, "nvmlDeviceGetTemperature", nvmlDeviceGetTemperature) &&
            load_sym_opt(nvml_lib, "nvmlDeviceGetPowerUsage", nvmlDeviceGetPowerUsage);
        if (!ok) return;
        if (nvmlInit() != 0) return;
        nvml_initialized = true;
        if (nvmlDeviceGetHandleByIndex(device_idx, &nvml_dev) != 0) {
            nvml_dev = nullptr;
        }
    }
};

CudaDriver::~CudaDriver() {
    close();
}

CudaDriver::CudaDriver(CudaDriver&& other) noexcept
    : impl_(other.impl_),
      ctx_(other.ctx_),
      dev_(other.dev_),
      dev_info_(std::move(other.dev_info_)),
      last_error_(std::move(other.last_error_)) {
    other.impl_ = nullptr;
    other.ctx_  = nullptr;
    other.dev_  = 0;
}

CudaDriver& CudaDriver::operator=(CudaDriver&& other) noexcept {
    if (this != &other) {
        close();
        impl_       = other.impl_;
        ctx_        = other.ctx_;
        dev_        = other.dev_;
        dev_info_   = std::move(other.dev_info_);
        last_error_ = std::move(other.last_error_);
        other.impl_ = nullptr;
        other.ctx_  = nullptr;
        other.dev_  = 0;
    }
    return *this;
}

void CudaDriver::close() noexcept {
    if (impl_ && ctx_ && impl_->cuDevicePrimaryCtxRelease) {
        impl_->cuDevicePrimaryCtxRelease(dev_);
    }
    ctx_ = nullptr;
    delete impl_;
    impl_ = nullptr;
    dev_  = 0;
    dev_info_ = {};
}

std::string CudaDriver::format_cu_error(int32_t rc, const char* op) const {
    const char* ename = nullptr;
    const char* estr  = nullptr;
    if (impl_ && impl_->cuGetErrorName) impl_->cuGetErrorName(rc, &ename);
    if (impl_ && impl_->cuGetErrorString) impl_->cuGetErrorString(rc, &estr);
    std::string msg = std::string(op ? op : "CUDA") + " failed (CUresult=" + std::to_string(rc);
    if (ename) {
        msg += ", ";
        msg += ename;
    }
    msg += ")";
    if (estr) {
        msg += ": ";
        msg += estr;
    }
    return msg;
}

orbiq_status_t CudaDriver::record_err(int32_t rc, const char* op, std::string* err_out) const {
    if (rc == kCudaSuccess) return ORBIQ_OK;
    last_error_ = format_cu_error(rc, op);
    if (err_out) *err_out = last_error_;
    if (rc == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) return ORBIQ_ERR_OOM;
    return ORBIQ_ERR_CUDA;
}

orbiq_status_t CudaDriver::open(int32_t device_id, std::string* err_out) {
    close();
    if (device_id < 0) {
        last_error_ = "Invalid CUDA device_id < 0";
        if (err_out) *err_out = last_error_;
        return ORBIQ_ERR_INVALID_ARG;
    }

    auto* impl = new Impl();
#ifdef _WIN32
    impl->cuda_lib = open_shared_lib("nvcuda.dll");
#else
    impl->cuda_lib = open_shared_lib("libcuda.so.1");
    if (!impl->cuda_lib) impl->cuda_lib = open_shared_lib("libcuda.so");
#endif
    if (!impl->cuda_lib) {
        delete impl;
        last_error_ = "Failed to load NVIDIA CUDA Driver library (nvcuda.dll / libcuda.so.1)";
        if (err_out) *err_out = last_error_;
        return ORBIQ_ERR_CUDA;
    }

    auto fail_sym = [&](const char* sym) -> orbiq_status_t {
        delete impl;
        last_error_ = std::string("Missing CUDA Driver symbol: ") + sym;
        if (err_out) *err_out = last_error_;
        return ORBIQ_ERR_CUDA;
    };

    void* lib = impl->cuda_lib;
    if (!load_sym_opt(lib, "cuInit", impl->cuInit)) return fail_sym("cuInit");
    if (!load_sym_opt(lib, "cuDeviceGetCount", impl->cuDeviceGetCount)) return fail_sym("cuDeviceGetCount");
    if (!load_sym_opt(lib, "cuDeviceGet", impl->cuDeviceGet)) return fail_sym("cuDeviceGet");
    if (!load_sym_opt(lib, "cuDeviceGetName", impl->cuDeviceGetName)) return fail_sym("cuDeviceGetName");
    if (!load_sym_opt(lib, "cuDeviceGetAttribute", impl->cuDeviceGetAttribute)) return fail_sym("cuDeviceGetAttribute");
    if (!load_sym_pair(lib, "cuDeviceTotalMem_v2", "cuDeviceTotalMem", impl->cuDeviceTotalMem)) return fail_sym("cuDeviceTotalMem");
    if (!load_sym_opt(lib, "cuDevicePrimaryCtxRetain", impl->cuDevicePrimaryCtxRetain)) return fail_sym("cuDevicePrimaryCtxRetain");
    if (!load_sym_pair(lib, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease", impl->cuDevicePrimaryCtxRelease)) return fail_sym("cuDevicePrimaryCtxRelease");
    if (!load_sym_opt(lib, "cuCtxSetCurrent", impl->cuCtxSetCurrent)) return fail_sym("cuCtxSetCurrent");
    if (!load_sym_opt(lib, "cuCtxSynchronize", impl->cuCtxSynchronize)) return fail_sym("cuCtxSynchronize");
    if (!load_sym_pair(lib, "cuMemGetInfo_v2", "cuMemGetInfo", impl->cuMemGetInfo)) return fail_sym("cuMemGetInfo");
    if (!load_sym_pair(lib, "cuMemAlloc_v2", "cuMemAlloc", impl->cuMemAlloc)) return fail_sym("cuMemAlloc");
    if (!load_sym_pair(lib, "cuMemFree_v2", "cuMemFree", impl->cuMemFree)) return fail_sym("cuMemFree");
    if (!load_sym_pair(lib, "cuMemsetD8_v2", "cuMemsetD8", impl->cuMemsetD8)) return fail_sym("cuMemsetD8");
    if (!load_sym_opt(lib, "cuMemsetD8Async", impl->cuMemsetD8Async)) return fail_sym("cuMemsetD8Async");
    if (!load_sym_pair(lib, "cuMemsetD32_v2", "cuMemsetD32", impl->cuMemsetD32)) return fail_sym("cuMemsetD32");
    if (!load_sym_opt(lib, "cuMemsetD32Async", impl->cuMemsetD32Async)) return fail_sym("cuMemsetD32Async");
    if (!load_sym_pair(lib, "cuMemcpyHtoD_v2", "cuMemcpyHtoD", impl->cuMemcpyHtoD)) return fail_sym("cuMemcpyHtoD");
    if (!load_sym_pair(lib, "cuMemcpyDtoH_v2", "cuMemcpyDtoH", impl->cuMemcpyDtoH)) return fail_sym("cuMemcpyDtoH");
    if (!load_sym_pair(lib, "cuMemcpyDtoD_v2", "cuMemcpyDtoD", impl->cuMemcpyDtoD)) return fail_sym("cuMemcpyDtoD");
    if (!load_sym_pair(lib, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync", impl->cuMemcpyHtoDAsync)) return fail_sym("cuMemcpyHtoDAsync");
    if (!load_sym_pair(lib, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync", impl->cuMemcpyDtoHAsync)) return fail_sym("cuMemcpyDtoHAsync");
    if (!load_sym_pair(lib, "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync", impl->cuMemcpyDtoDAsync)) return fail_sym("cuMemcpyDtoDAsync");
    if (!load_sym_opt(lib, "cuMemHostAlloc", impl->cuMemHostAlloc)) return fail_sym("cuMemHostAlloc");
    if (!load_sym_opt(lib, "cuMemFreeHost", impl->cuMemFreeHost)) return fail_sym("cuMemFreeHost");
    if (!load_sym_pair(lib, "cuMemHostRegister_v2", "cuMemHostRegister", impl->cuMemHostRegister)) return fail_sym("cuMemHostRegister");
    if (!load_sym_opt(lib, "cuMemHostUnregister", impl->cuMemHostUnregister)) return fail_sym("cuMemHostUnregister");
    if (!load_sym_pair(lib, "cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer", impl->cuMemHostGetDevicePointer)) return fail_sym("cuMemHostGetDevicePointer");
    if (!load_sym_opt(lib, "cuStreamCreate", impl->cuStreamCreate)) return fail_sym("cuStreamCreate");
    if (!load_sym_pair(lib, "cuStreamDestroy_v2", "cuStreamDestroy", impl->cuStreamDestroy)) return fail_sym("cuStreamDestroy");
    if (!load_sym_opt(lib, "cuStreamSynchronize", impl->cuStreamSynchronize)) return fail_sym("cuStreamSynchronize");
    if (!load_sym_opt(lib, "cuStreamWaitEvent", impl->cuStreamWaitEvent)) return fail_sym("cuStreamWaitEvent");
    if (!load_sym_opt(lib, "cuStreamQuery", impl->cuStreamQuery)) return fail_sym("cuStreamQuery");
    load_sym_pair(lib, "cuStreamIsCapturing_v2", "cuStreamIsCapturing", impl->cuStreamIsCapturing);
    if (!load_sym_opt(lib, "cuEventCreate", impl->cuEventCreate)) return fail_sym("cuEventCreate");
    if (!load_sym_pair(lib, "cuEventDestroy_v2", "cuEventDestroy", impl->cuEventDestroy)) return fail_sym("cuEventDestroy");
    if (!load_sym_opt(lib, "cuEventRecord", impl->cuEventRecord)) return fail_sym("cuEventRecord");
    load_sym_opt(lib, "cuEventRecordWithFlags", impl->cuEventRecordWithFlags);
    if (!load_sym_opt(lib, "cuEventSynchronize", impl->cuEventSynchronize)) return fail_sym("cuEventSynchronize");
    if (!load_sym_opt(lib, "cuEventElapsedTime", impl->cuEventElapsedTime)) return fail_sym("cuEventElapsedTime");
    if (!load_sym_opt(lib, "cuEventQuery", impl->cuEventQuery)) return fail_sym("cuEventQuery");
    if (!load_sym_opt(lib, "cuModuleLoadDataEx", impl->cuModuleLoadDataEx)) return fail_sym("cuModuleLoadDataEx");
    if (!load_sym_opt(lib, "cuModuleUnload", impl->cuModuleUnload)) return fail_sym("cuModuleUnload");
    if (!load_sym_opt(lib, "cuModuleGetFunction", impl->cuModuleGetFunction)) return fail_sym("cuModuleGetFunction");
    if (!load_sym_opt(lib, "cuFuncGetAttribute", impl->cuFuncGetAttribute)) return fail_sym("cuFuncGetAttribute");
    if (!load_sym_opt(lib, "cuFuncSetAttribute", impl->cuFuncSetAttribute)) return fail_sym("cuFuncSetAttribute");
    if (!load_sym_opt(lib, "cuLaunchKernel", impl->cuLaunchKernel)) return fail_sym("cuLaunchKernel");
    if (!load_sym_pair(lib, "cuStreamBeginCapture_v2", "cuStreamBeginCapture", impl->cuStreamBeginCapture)) return fail_sym("cuStreamBeginCapture");
    if (!load_sym_opt(lib, "cuStreamEndCapture", impl->cuStreamEndCapture)) return fail_sym("cuStreamEndCapture");
    load_sym_opt(lib, "cuGraphInstantiateWithFlags", impl->cuGraphInstantiateWithFlags);
    load_sym_opt(lib, "cuGraphInstantiate_v2", impl->cuGraphInstantiateV2);
    if (!impl->cuGraphInstantiateWithFlags && !impl->cuGraphInstantiateV2) {
        return fail_sym("cuGraphInstantiateWithFlags");
    }
    if (!load_sym_opt(lib, "cuGraphLaunch", impl->cuGraphLaunch)) return fail_sym("cuGraphLaunch");
    if (!load_sym_opt(lib, "cuGraphExecDestroy", impl->cuGraphExecDestroy)) return fail_sym("cuGraphExecDestroy");
    if (!load_sym_opt(lib, "cuGraphDestroy", impl->cuGraphDestroy)) return fail_sym("cuGraphDestroy");
    load_sym_opt(lib, "cuGetErrorName", impl->cuGetErrorName);
    load_sym_opt(lib, "cuGetErrorString", impl->cuGetErrorString);

    impl_ = impl;

    CUresult rc = impl_->cuInit(0u);
    if (rc != kCudaSuccess) {
        const auto st = record_err(rc, "cuInit", err_out);
        close();
        return st;
    }

    int32_t count = 0;
    rc = impl_->cuDeviceGetCount(&count);
    if (rc != kCudaSuccess || count <= 0) {
        const auto st = record_err(rc != kCudaSuccess ? rc : 100, "cuDeviceGetCount", err_out);
        close();
        return st;
    }
    if (device_id >= count) {
        last_error_ = "CUDA device_id out of range (" + std::to_string(device_id) +
                      " >= " + std::to_string(count) + ")";
        if (err_out) *err_out = last_error_;
        close();
        return ORBIQ_ERR_INVALID_ARG;
    }

    rc = impl_->cuDeviceGet(&dev_, device_id);
    if (rc != kCudaSuccess) {
        const auto st = record_err(rc, "cuDeviceGet", err_out);
        close();
        return st;
    }

    rc = impl_->cuDevicePrimaryCtxRetain(&ctx_, dev_);
    if (rc != kCudaSuccess) {
        const auto st = record_err(rc, "cuDevicePrimaryCtxRetain", err_out);
        close();
        return st;
    }

    rc = impl_->cuCtxSetCurrent(ctx_);
    if (rc != kCudaSuccess) {
        const auto st = record_err(rc, "cuCtxSetCurrent", err_out);
        close();
        return st;
    }

    // Populate device properties
    dev_info_.device_id = device_id;
    char name_buf[256] = {};
    if (impl_->cuDeviceGetName(name_buf, static_cast<int32_t>(sizeof(name_buf) - 1), dev_) == kCudaSuccess) {
        dev_info_.name = name_buf;
    }
    size_t total_mem = 0;
    if (impl_->cuDeviceTotalMem(&total_mem, dev_) == kCudaSuccess) {
        dev_info_.total_vram_bytes = static_cast<uint64_t>(total_mem);
    }
    impl_->cuDeviceGetAttribute(&dev_info_.cc_major, kCuDevAttrComputeCapabilityMajor, dev_);
    impl_->cuDeviceGetAttribute(&dev_info_.cc_minor, kCuDevAttrComputeCapabilityMinor, dev_);
    impl_->cuDeviceGetAttribute(&dev_info_.multiprocessor_count, kCuDevAttrMultiprocessorCount, dev_);
    impl_->cuDeviceGetAttribute(&dev_info_.warp_size, kCuDevAttrWarpSize, dev_);
    impl_->cuDeviceGetAttribute(&dev_info_.max_shared_mem_bytes, kCuDevAttrMaxSharedMemoryPerBlock, dev_);
    impl_->cuDeviceGetAttribute(&dev_info_.max_shared_mem_optin, kCuDevAttrMaxSharedMemoryPerBlockOptin, dev_);
    int32_t uva = 0, map_host = 0;
    impl_->cuDeviceGetAttribute(&uva, kCuDevAttrUnifiedAddressing, dev_);
    impl_->cuDeviceGetAttribute(&map_host, kCuDevAttrCanMapHostMemory, dev_);
    dev_info_.unified_addressing  = (uva != 0);
    dev_info_.can_map_host_memory = (map_host != 0);

    impl_->try_init_nvml(static_cast<uint32_t>(device_id));
    return ORBIQ_OK;
}

orbiq_status_t CudaDriver::ensure_current() const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    return record_err(impl_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
}

orbiq_status_t CudaDriver::ctx_synchronize() const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    return record_err(impl_->cuCtxSynchronize(), "cuCtxSynchronize");
}

orbiq_status_t CudaDriver::mem_get_info(uint64_t* free_bytes, uint64_t* total_bytes) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    size_t f = 0, t = 0;
    const CUresult rc = impl_->cuMemGetInfo(&f, &t);
    if (rc != kCudaSuccess) return record_err(rc, "cuMemGetInfo");
    if (free_bytes)  *free_bytes  = static_cast<uint64_t>(f);
    if (total_bytes) *total_bytes = static_cast<uint64_t>(t);
    return ORBIQ_OK;
}

orbiq_status_t CudaDriver::device_get_attribute(int32_t* out_value, int32_t attr) const {
    if (!is_open() || !out_value) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuDeviceGetAttribute(out_value, attr, dev_), "cuDeviceGetAttribute");
}

orbiq_status_t CudaDriver::mem_alloc(DevicePtr* out_ptr, size_t nbytes) const {
    if (!is_open() || !out_ptr) return ORBIQ_ERR_INVALID_ARG;
    if (nbytes == 0u) {
        *out_ptr = 0ULL;
        return ORBIQ_OK;
    }
    DevicePtr ptr = 0ULL;
    const CUresult rc = impl_->cuMemAlloc(&ptr, nbytes);
    if (rc != kCudaSuccess) return record_err(rc, "cuMemAlloc");
    *out_ptr = ptr;
    if (ptr != 0ULL) {
        std::lock_guard<std::mutex> lk(impl_->alloc_mu);
        auto [it, inserted] = impl_->live_allocs.emplace(ptr, nbytes);
        if (inserted) {
            const uint64_t now_bytes = impl_->live_alloc_bytes.fetch_add(nbytes, std::memory_order_relaxed) + nbytes;
            impl_->live_alloc_count.fetch_add(1ULL, std::memory_order_relaxed);
            uint64_t prev_peak = impl_->peak_alloc_bytes.load(std::memory_order_relaxed);
            if (now_bytes > prev_peak) {
                impl_->peak_alloc_bytes.store(now_bytes, std::memory_order_relaxed);
            }
        } else {
            const size_t old = it->second;
            it->second = nbytes;
            const uint64_t now_bytes =
                impl_->live_alloc_bytes.load(std::memory_order_relaxed) - old + nbytes;
            impl_->live_alloc_bytes.store(now_bytes, std::memory_order_relaxed);
            if (now_bytes > impl_->peak_alloc_bytes.load(std::memory_order_relaxed)) {
                impl_->peak_alloc_bytes.store(now_bytes, std::memory_order_relaxed);
            }
        }
    }
    return ORBIQ_OK;
}

orbiq_status_t CudaDriver::mem_free(DevicePtr ptr) const noexcept {
    if (!is_open() || ptr == 0ULL) return ORBIQ_OK;
    const CUresult rc = impl_->cuMemFree(ptr);
    if (rc == kCudaSuccess) {
        std::lock_guard<std::mutex> lk(impl_->alloc_mu);
        const auto it = impl_->live_allocs.find(ptr);
        if (it != impl_->live_allocs.end()) {
            const uint64_t sz = it->second;
            impl_->live_allocs.erase(it);
            const uint64_t cur = impl_->live_alloc_bytes.load(std::memory_order_relaxed);
            impl_->live_alloc_bytes.store((cur >= sz) ? (cur - sz) : 0ULL, std::memory_order_relaxed);
            const uint64_t cnt = impl_->live_alloc_count.load(std::memory_order_relaxed);
            impl_->live_alloc_count.store((cnt > 0ULL) ? (cnt - 1ULL) : 0ULL, std::memory_order_relaxed);
        }
        return ORBIQ_OK;
    }
    return ORBIQ_ERR_CUDA;
}

orbiq_status_t CudaDriver::memset_d8(DevicePtr dst, uint8_t value, size_t nbytes) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    if (nbytes == 0u) return ORBIQ_OK;
    return record_err(impl_->cuMemsetD8(dst, value, nbytes), "cuMemsetD8");
}

orbiq_status_t CudaDriver::memset_d8_async(DevicePtr dst, uint8_t value, size_t nbytes, StreamHandle stream) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    if (nbytes == 0u) return ORBIQ_OK;
    return record_err(impl_->cuMemsetD8Async(dst, value, nbytes, stream), "cuMemsetD8Async");
}

orbiq_status_t CudaDriver::memset_d32(DevicePtr dst, uint32_t value, size_t count) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    if (count == 0u) return ORBIQ_OK;
    return record_err(impl_->cuMemsetD32(dst, value, count), "cuMemsetD32");
}

orbiq_status_t CudaDriver::memset_d32_async(DevicePtr dst, uint32_t value, size_t count, StreamHandle stream) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    if (count == 0u) return ORBIQ_OK;
    return record_err(impl_->cuMemsetD32Async(dst, value, count, stream), "cuMemsetD32Async");
}

orbiq_status_t CudaDriver::memcpy_htod(DevicePtr dst, const void* src, size_t nbytes) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    if (nbytes == 0u) return ORBIQ_OK;
    return record_err(impl_->cuMemcpyHtoD(dst, src, nbytes), "cuMemcpyHtoD");
}

orbiq_status_t CudaDriver::memcpy_dtoh(void* dst, DevicePtr src, size_t nbytes) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    if (nbytes == 0u) return ORBIQ_OK;
    return record_err(impl_->cuMemcpyDtoH(dst, src, nbytes), "cuMemcpyDtoH");
}

orbiq_status_t CudaDriver::memcpy_dtod(DevicePtr dst, DevicePtr src, size_t nbytes) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    if (nbytes == 0u) return ORBIQ_OK;
    return record_err(impl_->cuMemcpyDtoD(dst, src, nbytes), "cuMemcpyDtoD");
}

orbiq_status_t CudaDriver::memcpy_htod_async(DevicePtr dst, const void* src, size_t nbytes, StreamHandle stream) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    if (nbytes == 0u) return ORBIQ_OK;
    return record_err(impl_->cuMemcpyHtoDAsync(dst, src, nbytes, stream), "cuMemcpyHtoDAsync");
}

orbiq_status_t CudaDriver::memcpy_dtoh_async(void* dst, DevicePtr src, size_t nbytes, StreamHandle stream) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    if (nbytes == 0u) return ORBIQ_OK;
    return record_err(impl_->cuMemcpyDtoHAsync(dst, src, nbytes, stream), "cuMemcpyDtoHAsync");
}

orbiq_status_t CudaDriver::memcpy_dtod_async(DevicePtr dst, DevicePtr src, size_t nbytes, StreamHandle stream) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    if (nbytes == 0u) return ORBIQ_OK;
    return record_err(impl_->cuMemcpyDtoDAsync(dst, src, nbytes, stream), "cuMemcpyDtoDAsync");
}

orbiq_status_t CudaDriver::mem_host_alloc(void** out_ptr, size_t nbytes, uint32_t flags) const {
    if (!is_open() || !out_ptr) return ORBIQ_ERR_INVALID_ARG;
    if (nbytes == 0u) {
        *out_ptr = nullptr;
        return ORBIQ_OK;
    }
    return record_err(impl_->cuMemHostAlloc(out_ptr, nbytes, flags), "cuMemHostAlloc");
}

orbiq_status_t CudaDriver::mem_free_host(void* ptr) const noexcept {
    if (!is_open() || !ptr) return ORBIQ_OK;
    return (impl_->cuMemFreeHost(ptr) == kCudaSuccess) ? ORBIQ_OK : ORBIQ_ERR_CUDA;
}

orbiq_status_t CudaDriver::mem_host_register(void* ptr, size_t nbytes, uint32_t flags) const {
    if (!is_open() || !ptr || nbytes == 0u) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuMemHostRegister(ptr, nbytes, flags), "cuMemHostRegister");
}

orbiq_status_t CudaDriver::mem_host_unregister(void* ptr) const noexcept {
    if (!is_open() || !ptr) return ORBIQ_OK;
    return (impl_->cuMemHostUnregister(ptr) == kCudaSuccess) ? ORBIQ_OK : ORBIQ_ERR_CUDA;
}

orbiq_status_t CudaDriver::mem_host_get_device_pointer(DevicePtr* out_dev_ptr, void* host_ptr) const {
    if (!is_open() || !out_dev_ptr || !host_ptr) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuMemHostGetDevicePointer(out_dev_ptr, host_ptr, 0u), "cuMemHostGetDevicePointer");
}

orbiq_status_t CudaDriver::stream_create(StreamHandle* out_stream, uint32_t flags) const {
    if (!is_open() || !out_stream) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuStreamCreate(out_stream, flags), "cuStreamCreate");
}

orbiq_status_t CudaDriver::stream_destroy(StreamHandle stream) const noexcept {
    if (!is_open() || !stream) return ORBIQ_OK;
    return (impl_->cuStreamDestroy(stream) == kCudaSuccess) ? ORBIQ_OK : ORBIQ_ERR_CUDA;
}

orbiq_status_t CudaDriver::stream_synchronize(StreamHandle stream) const {
    if (!is_open()) return ORBIQ_ERR_CUDA;
    return record_err(impl_->cuStreamSynchronize(stream), "cuStreamSynchronize");
}

orbiq_status_t CudaDriver::stream_wait_event(StreamHandle stream, EventHandle event) const {
    if (!is_open() || !event) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuStreamWaitEvent(stream, event, 0u), "cuStreamWaitEvent");
}

orbiq_status_t CudaDriver::stream_query(StreamHandle stream, bool* is_complete) const {
    if (!is_open() || !is_complete) return ORBIQ_ERR_INVALID_ARG;
    const CUresult rc = impl_->cuStreamQuery(stream);
    if (rc == kCudaSuccess) {
        *is_complete = true;
        return ORBIQ_OK;
    }
    if (rc == kCudaErrorNotReady) {
        *is_complete = false;
        return ORBIQ_OK;
    }
    return record_err(rc, "cuStreamQuery");
}

orbiq_status_t CudaDriver::event_create(EventHandle* out_event, uint32_t flags) const {
    if (!is_open() || !out_event) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuEventCreate(out_event, flags), "cuEventCreate");
}

orbiq_status_t CudaDriver::event_destroy(EventHandle event) const noexcept {
    if (!is_open() || !event) return ORBIQ_OK;
    return (impl_->cuEventDestroy(event) == kCudaSuccess) ? ORBIQ_OK : ORBIQ_ERR_CUDA;
}

orbiq_status_t CudaDriver::event_record(EventHandle event, StreamHandle stream) const {
    if (!is_open() || !event) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuEventRecord(event, stream), "cuEventRecord");
}

orbiq_status_t CudaDriver::stream_is_capturing(StreamHandle stream, bool* out_capturing) const {
    if (!is_open() || !out_capturing) return ORBIQ_ERR_INVALID_ARG;
    *out_capturing = false;
    if (!impl_->cuStreamIsCapturing) return ORBIQ_OK;
    int32_t status = 0;
    const CUresult rc = impl_->cuStreamIsCapturing(stream, &status);
    if (rc != kCudaSuccess) return record_err(rc, "cuStreamIsCapturing");
    *out_capturing = (status == 1);
    return ORBIQ_OK;
}

orbiq_status_t CudaDriver::event_record_external(EventHandle event, StreamHandle stream) const {
    if (!is_open() || !event) return ORBIQ_ERR_INVALID_ARG;
    if (!impl_->cuEventRecordWithFlags) return ORBIQ_ERR_UNSUPPORTED;
    return record_err(impl_->cuEventRecordWithFlags(event, stream, kCuEventRecordExternal), "cuEventRecordWithFlags");
}

orbiq_status_t CudaDriver::event_synchronize(EventHandle event) const {
    if (!is_open() || !event) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuEventSynchronize(event), "cuEventSynchronize");
}

orbiq_status_t CudaDriver::event_elapsed_ms(float* out_ms, EventHandle start, EventHandle end) const {
    if (!is_open() || !out_ms || !start || !end) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuEventElapsedTime(out_ms, start, end), "cuEventElapsedTime");
}

orbiq_status_t CudaDriver::event_query(EventHandle event, bool* is_complete) const {
    if (!is_open() || !event || !is_complete) return ORBIQ_ERR_INVALID_ARG;
    const CUresult rc = impl_->cuEventQuery(event);
    if (rc == kCudaSuccess) {
        *is_complete = true;
        return ORBIQ_OK;
    }
    if (rc == kCudaErrorNotReady) {
        *is_complete = false;
        return ORBIQ_OK;
    }
    return record_err(rc, "cuEventQuery");
}

orbiq_status_t CudaDriver::module_load_ptx(
    ModuleHandle* out_mod,
    const void*   ptx_null_terminated,
    std::string*  info_log_out,
    std::string*  err_log_out
) const {
    if (!is_open() || !out_mod || !ptx_null_terminated) return ORBIQ_ERR_INVALID_ARG;
    std::vector<char> info_buf(65536u, '\0');
    std::vector<char> err_buf(16384u, '\0');

    int32_t opts[5] = {
        kCuJitInfoLogBuffer,
        kCuJitInfoLogBufferSizeBytes,
        kCuJitErrorLogBuffer,
        kCuJitErrorLogBufferSizeBytes,
        kCuJitLogVerbose,
    };
    void* vals[5] = {
        info_buf.data(),
        reinterpret_cast<void*>(static_cast<uintptr_t>(info_buf.size())),
        err_buf.data(),
        reinterpret_cast<void*>(static_cast<uintptr_t>(err_buf.size())),
        reinterpret_cast<void*>(static_cast<uintptr_t>(1u)),
    };

    CUmodule mod = nullptr;
    const CUresult rc = impl_->cuModuleLoadDataEx(&mod, ptx_null_terminated, 5u, opts, vals);
    if (info_log_out) {
        info_buf.back() = '\0';
        *info_log_out = info_buf.data();
    }
    if (rc != kCudaSuccess) {
        err_buf.back() = '\0';
        last_error_ = format_cu_error(rc, "cuModuleLoadDataEx");
        if (err_buf[0] != '\0') {
            last_error_ += " | JIT log: ";
            last_error_ += err_buf.data();
        }
        if (err_log_out) *err_log_out = last_error_;
        return ORBIQ_ERR_CUDA;
    }
    *out_mod = mod;
    return ORBIQ_OK;
}

orbiq_status_t CudaDriver::module_unload(ModuleHandle mod) const noexcept {
    if (!is_open() || !mod) return ORBIQ_OK;
    return (impl_->cuModuleUnload(mod) == kCudaSuccess) ? ORBIQ_OK : ORBIQ_ERR_CUDA;
}

orbiq_status_t CudaDriver::module_get_function(FunctionHandle* out_fn, ModuleHandle mod, const char* name) const {
    if (!is_open() || !out_fn || !mod || !name) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuModuleGetFunction(out_fn, mod, name), "cuModuleGetFunction");
}

orbiq_status_t CudaDriver::func_get_attribute(int32_t* out_val, int32_t attr, FunctionHandle fn) const {
    if (!is_open() || !out_val || !fn) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuFuncGetAttribute(out_val, attr, fn), "cuFuncGetAttribute");
}

orbiq_status_t CudaDriver::func_set_attribute(FunctionHandle fn, int32_t attr, int32_t val) const {
    if (!is_open() || !fn) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuFuncSetAttribute(fn, attr, val), "cuFuncSetAttribute");
}

orbiq_status_t CudaDriver::func_query_resources(FunctionHandle fn, FuncResourceInfo* out_info) const {
    if (!is_open() || !fn || !out_info) return ORBIQ_ERR_INVALID_ARG;
    FuncResourceInfo info{};
    orbiq_status_t st = func_get_attribute(&info.local_bytes, kCuFuncAttrLocalSizeBytes, fn);
    if (st != ORBIQ_OK) return st;
    st = func_get_attribute(&info.num_regs, kCuFuncAttrNumRegs, fn);
    if (st != ORBIQ_OK) return st;
    st = func_get_attribute(&info.shared_bytes, kCuFuncAttrSharedSizeBytes, fn);
    if (st != ORBIQ_OK) return st;
    st = func_get_attribute(&info.const_bytes, kCuFuncAttrConstSizeBytes, fn);
    if (st != ORBIQ_OK) return st;
    st = func_get_attribute(&info.max_threads_per_block, kCuFuncAttrMaxThreadsPerBlock, fn);
    if (st != ORBIQ_OK) return st;
    *out_info = info;
    return ORBIQ_OK;
}

orbiq_status_t CudaDriver::launch_kernel(
    FunctionHandle fn,
    uint32_t       grid_x,
    uint32_t       grid_y,
    uint32_t       grid_z,
    uint32_t       block_x,
    uint32_t       block_y,
    uint32_t       block_z,
    uint32_t       shared_mem_bytes,
    StreamHandle   stream,
    void**         kernel_params
) const {
    if (!is_open() || !fn) return ORBIQ_ERR_INVALID_ARG;
    if (grid_x == 0u || grid_y == 0u || grid_z == 0u ||
        block_x == 0u || block_y == 0u || block_z == 0u) {
        last_error_ = "cuLaunchKernel rejected zero grid or block dimension";
        return ORBIQ_ERR_INVALID_ARG;
    }
    return record_err(
        impl_->cuLaunchKernel(
            fn, grid_x, grid_y, grid_z, block_x, block_y, block_z,
            shared_mem_bytes, stream, kernel_params, nullptr),
        "cuLaunchKernel");
}

orbiq_status_t CudaDriver::stream_begin_capture(StreamHandle stream, int32_t mode) const {
    if (!is_open() || !stream) return ORBIQ_ERR_INVALID_ARG;
    const orbiq_status_t cst = ensure_current();
    if (cst != ORBIQ_OK) return cst;
    return record_err(impl_->cuStreamBeginCapture(stream, mode), "cuStreamBeginCapture");
}

orbiq_status_t CudaDriver::stream_end_capture(StreamHandle stream, GraphHandle* out_graph) const {
    if (!is_open() || !stream || !out_graph) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuStreamEndCapture(stream, out_graph), "cuStreamEndCapture");
}

orbiq_status_t CudaDriver::graph_instantiate(GraphExecHandle* out_exec, GraphHandle graph, uint64_t flags) const {
    if (!is_open() || !out_exec || !graph) return ORBIQ_ERR_INVALID_ARG;
    const orbiq_status_t cst = ensure_current();
    if (cst != ORBIQ_OK) return cst;
    GraphExecHandle h = nullptr;
    CUresult rc = kCudaSuccess;
    if (impl_->cuGraphInstantiateWithFlags) {
        rc = impl_->cuGraphInstantiateWithFlags(&h, graph, flags);
        if (rc != kCudaSuccess) return record_err(rc, "cuGraphInstantiateWithFlags");
    } else {
        rc = impl_->cuGraphInstantiateV2(&h, graph, nullptr, nullptr, 0u);
        if (rc != kCudaSuccess) return record_err(rc, "cuGraphInstantiate_v2");
    }
    *out_exec = h;
    if (h != nullptr) {
        std::lock_guard<std::mutex> lk(impl_->alloc_mu);
        if (impl_->live_graph_execs.insert(h).second) {
            impl_->live_graph_exec_count.store(
                static_cast<uint64_t>(impl_->live_graph_execs.size()),
                std::memory_order_relaxed);
        }
    }
    return ORBIQ_OK;
}

orbiq_status_t CudaDriver::graph_launch(GraphExecHandle exec, StreamHandle stream) const {
    if (!is_open() || !exec) return ORBIQ_ERR_INVALID_ARG;
    return record_err(impl_->cuGraphLaunch(exec, stream), "cuGraphLaunch");
}

orbiq_status_t CudaDriver::graph_exec_destroy(GraphExecHandle exec) const noexcept {
    if (!is_open() || !exec) return ORBIQ_OK;
    const CUresult rc = impl_->cuGraphExecDestroy(exec);
    if (rc == kCudaSuccess) {
        std::lock_guard<std::mutex> lk(impl_->alloc_mu);
        if (impl_->live_graph_execs.erase(exec) > 0u) {
            impl_->live_graph_exec_count.store(
                static_cast<uint64_t>(impl_->live_graph_execs.size()),
                std::memory_order_relaxed);
        }
        return ORBIQ_OK;
    }
    return ORBIQ_ERR_CUDA;
}

uint64_t CudaDriver::live_alloc_bytes() const noexcept {
    return impl_ ? impl_->live_alloc_bytes.load(std::memory_order_relaxed) : 0ULL;
}

uint64_t CudaDriver::peak_alloc_bytes() const noexcept {
    return impl_ ? impl_->peak_alloc_bytes.load(std::memory_order_relaxed) : 0ULL;
}

uint64_t CudaDriver::live_alloc_count() const noexcept {
    return impl_ ? impl_->live_alloc_count.load(std::memory_order_relaxed) : 0ULL;
}

uint64_t CudaDriver::live_graph_exec_count() const noexcept {
    return impl_ ? impl_->live_graph_exec_count.load(std::memory_order_relaxed) : 0ULL;
}

void CudaDriver::reset_peak_alloc_bytes() const noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->alloc_mu);
    impl_->peak_alloc_bytes.store(
        impl_->live_alloc_bytes.load(std::memory_order_relaxed),
        std::memory_order_relaxed);
}

orbiq_status_t CudaDriver::graph_destroy(GraphHandle graph) const noexcept {
    if (!is_open() || !graph) return ORBIQ_OK;
    return (impl_->cuGraphDestroy(graph) == kCudaSuccess) ? ORBIQ_OK : ORBIQ_ERR_CUDA;
}

GpuTelemetryInfo CudaDriver::query_telemetry() const noexcept {
    GpuTelemetryInfo info{};
    if (!impl_ || !impl_->nvml_dev) return info;
    uint32_t sm_mhz = 0u, mem_mhz = 0u, temp = 0u, power = 0u;
    // NVML_CLOCK_SM = 1, NVML_CLOCK_MEM = 2, NVML_TEMPERATURE_GPU = 0
    const bool ok_sm   = (impl_->nvmlDeviceGetClockInfo(impl_->nvml_dev, 1, &sm_mhz) == 0);
    const bool ok_mem  = (impl_->nvmlDeviceGetClockInfo(impl_->nvml_dev, 2, &mem_mhz) == 0);
    const bool ok_temp = (impl_->nvmlDeviceGetTemperature(impl_->nvml_dev, 0, &temp) == 0);
    const bool ok_pwr  = (impl_->nvmlDeviceGetPowerUsage(impl_->nvml_dev, &power) == 0);
    info.sm_clock_mhz  = ok_sm ? sm_mhz : 0u;
    info.mem_clock_mhz = ok_mem ? mem_mhz : 0u;
    info.temp_c        = ok_temp ? temp : 0u;
    info.power_mw      = ok_pwr ? power : 0u;
    info.nvml_ok       = ok_sm || ok_temp;
    return info;
}

// =============================================================================
// RAII Wrappers Implementation
// =============================================================================

CudaStream::~CudaStream() { destroy(); }

CudaStream::CudaStream(CudaStream&& other) noexcept
    : driver_(other.driver_), handle_(other.handle_) {
    other.driver_ = nullptr;
    other.handle_ = nullptr;
}

CudaStream& CudaStream::operator=(CudaStream&& other) noexcept {
    if (this != &other) {
        destroy();
        driver_       = other.driver_;
        handle_       = other.handle_;
        other.driver_ = nullptr;
        other.handle_ = nullptr;
    }
    return *this;
}

orbiq_status_t CudaStream::create(const CudaDriver& driver, uint32_t flags) {
    destroy();
    StreamHandle h = nullptr;
    const orbiq_status_t st = driver.stream_create(&h, flags);
    if (st != ORBIQ_OK) return st;
    driver_ = &driver;
    handle_ = h;
    return ORBIQ_OK;
}

void CudaStream::destroy() noexcept {
    if (driver_ && handle_) {
        driver_->stream_destroy(handle_);
    }
    driver_ = nullptr;
    handle_ = nullptr;
}

orbiq_status_t CudaStream::synchronize() const {
    if (!driver_ || !handle_) return ORBIQ_ERR_INVALID_ARG;
    return driver_->stream_synchronize(handle_);
}

orbiq_status_t CudaStream::wait_event(EventHandle ev) const {
    if (!driver_ || !handle_) return ORBIQ_ERR_INVALID_ARG;
    return driver_->stream_wait_event(handle_, ev);
}

CudaEvent::~CudaEvent() { destroy(); }

CudaEvent::CudaEvent(CudaEvent&& other) noexcept
    : driver_(other.driver_), handle_(other.handle_), external_in_capture_(other.external_in_capture_) {
    other.driver_ = nullptr;
    other.handle_ = nullptr;
    other.external_in_capture_ = false;
}

CudaEvent& CudaEvent::operator=(CudaEvent&& other) noexcept {
    if (this != &other) {
        destroy();
        driver_       = other.driver_;
        handle_       = other.handle_;
        external_in_capture_ = other.external_in_capture_;
        other.driver_ = nullptr;
        other.handle_ = nullptr;
        other.external_in_capture_ = false;
    }
    return *this;
}

orbiq_status_t CudaEvent::create(const CudaDriver& driver, uint32_t flags) {
    destroy();
    EventHandle h = nullptr;
    const orbiq_status_t st = driver.event_create(&h, flags);
    if (st != ORBIQ_OK) return st;
    driver_ = &driver;
    handle_ = h;
    return ORBIQ_OK;
}

void CudaEvent::destroy() noexcept {
    if (driver_ && handle_) {
        driver_->event_destroy(handle_);
    }
    driver_ = nullptr;
    handle_ = nullptr;
}

orbiq_status_t CudaEvent::record(StreamHandle stream) const {
    if (!driver_ || !handle_) return ORBIQ_ERR_INVALID_ARG;
    if (external_in_capture_) {
        bool cap = false;
        if (driver_->stream_is_capturing(stream, &cap) == ORBIQ_OK && cap) {
            return driver_->event_record_external(handle_, stream);
        }
    }
    return driver_->event_record(handle_, stream);
}

orbiq_status_t CudaEvent::record_external(StreamHandle stream) const {
    if (!driver_ || !handle_) return ORBIQ_ERR_INVALID_ARG;
    return driver_->event_record_external(handle_, stream);
}

orbiq_status_t CudaEvent::synchronize() const {
    if (!driver_ || !handle_) return ORBIQ_ERR_INVALID_ARG;
    return driver_->event_synchronize(handle_);
}

orbiq_status_t CudaEvent::elapsed_ms(const CudaDriver& driver, const CudaEvent& start,
                                     const CudaEvent& end, float* out_ms) {
    return driver.event_elapsed_ms(out_ms, start.handle(), end.handle());
}

DeviceBuffer::~DeviceBuffer() { free(); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : driver_(other.driver_), ptr_(other.ptr_), size_(other.size_) {
    other.driver_ = nullptr;
    other.ptr_    = 0ULL;
    other.size_   = 0u;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        free();
        driver_       = other.driver_;
        ptr_          = other.ptr_;
        size_         = other.size_;
        other.driver_ = nullptr;
        other.ptr_    = 0ULL;
        other.size_   = 0u;
    }
    return *this;
}

orbiq_status_t DeviceBuffer::allocate(const CudaDriver& driver, size_t nbytes) {
    free();
    if (nbytes == 0u) {
        driver_ = &driver;
        ptr_    = 0ULL;
        size_   = 0u;
        return ORBIQ_OK;
    }
    DevicePtr p = 0ULL;
    const orbiq_status_t st = driver.mem_alloc(&p, nbytes);
    if (st != ORBIQ_OK) return st;
    driver_ = &driver;
    ptr_    = p;
    size_   = nbytes;
    return ORBIQ_OK;
}

void DeviceBuffer::free() noexcept {
    if (driver_ && ptr_ != 0ULL) {
        driver_->mem_free(ptr_);
    }
    driver_ = nullptr;
    ptr_    = 0ULL;
    size_   = 0u;
}

orbiq_status_t DeviceBuffer::zero(StreamHandle stream) const {
    if (!driver_) return ORBIQ_ERR_INVALID_ARG;
    if (size_ == 0u) return ORBIQ_OK;
    if (stream) {
        return driver_->memset_d8_async(ptr_, 0u, size_, stream);
    }
    const orbiq_status_t st = driver_->memset_d8(ptr_, 0u, size_);
    if (st != ORBIQ_OK) return st;
    return driver_->stream_synchronize(nullptr);
}

orbiq_status_t DeviceBuffer::copy_from_host(const void* src, size_t nbytes) const {
    if (!driver_ || nbytes > size_) return ORBIQ_ERR_INVALID_ARG;
    const orbiq_status_t st = driver_->memcpy_htod(ptr_, src, nbytes);
    if (st != ORBIQ_OK) return st;
    // Ensure pageable H2D (>64 KB) is fully visible to CU_STREAM_NON_BLOCKING streams.
    return driver_->stream_synchronize(nullptr);
}

orbiq_status_t DeviceBuffer::copy_to_host(void* dst, size_t nbytes) const {
    if (!driver_ || nbytes > size_) return ORBIQ_ERR_INVALID_ARG;
    return driver_->memcpy_dtoh(dst, ptr_, nbytes);
}

orbiq_status_t DeviceBuffer::copy_from_host_async(const void* src, size_t nbytes, StreamHandle stream) const {
    if (!driver_ || nbytes > size_) return ORBIQ_ERR_INVALID_ARG;
    return driver_->memcpy_htod_async(ptr_, src, nbytes, stream);
}

orbiq_status_t DeviceBuffer::copy_to_host_async(void* dst, size_t nbytes, StreamHandle stream) const {
    if (!driver_ || nbytes > size_) return ORBIQ_ERR_INVALID_ARG;
    return driver_->memcpy_dtoh_async(dst, ptr_, nbytes, stream);
}

PinnedBuffer::~PinnedBuffer() { free(); }

PinnedBuffer::PinnedBuffer(PinnedBuffer&& other) noexcept
    : driver_(other.driver_), host_ptr_(other.host_ptr_), dev_ptr_(other.dev_ptr_), size_(other.size_) {
    other.driver_   = nullptr;
    other.host_ptr_ = nullptr;
    other.dev_ptr_  = 0ULL;
    other.size_     = 0u;
}

PinnedBuffer& PinnedBuffer::operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
        free();
        driver_         = other.driver_;
        host_ptr_       = other.host_ptr_;
        dev_ptr_        = other.dev_ptr_;
        size_           = other.size_;
        other.driver_   = nullptr;
        other.host_ptr_ = nullptr;
        other.dev_ptr_  = 0ULL;
        other.size_     = 0u;
    }
    return *this;
}

orbiq_status_t PinnedBuffer::allocate(const CudaDriver& driver, size_t nbytes, uint32_t flags) {
    free();
    if (nbytes == 0u) {
        driver_ = &driver;
        return ORBIQ_OK;
    }
    void* hp = nullptr;
    orbiq_status_t st = driver.mem_host_alloc(&hp, nbytes, flags);
    if (st != ORBIQ_OK) return st;
    DevicePtr dp = 0ULL;
    if ((flags & kCuMemHostAllocDevicemap) != 0u) {
        const orbiq_status_t gp_st = driver.mem_host_get_device_pointer(&dp, hp);
        if (gp_st != ORBIQ_OK || dp == 0ULL) {
            (void)driver.mem_free_host(hp);
            return (gp_st != ORBIQ_OK) ? gp_st : ORBIQ_ERR_CUDA;
        }
    }
    driver_   = &driver;
    host_ptr_ = hp;
    dev_ptr_  = dp;
    size_     = nbytes;
    return ORBIQ_OK;
}

void PinnedBuffer::free() noexcept {
    if (driver_ && host_ptr_) {
        driver_->mem_free_host(host_ptr_);
    }
    driver_   = nullptr;
    host_ptr_ = nullptr;
    dev_ptr_  = 0ULL;
    size_     = 0u;
}

RegisteredHostRegion::~RegisteredHostRegion() { unregister(); }

RegisteredHostRegion::RegisteredHostRegion(RegisteredHostRegion&& other) noexcept
    : driver_(other.driver_), host_ptr_(other.host_ptr_), dev_ptr_(other.dev_ptr_), size_(other.size_) {
    other.driver_   = nullptr;
    other.host_ptr_ = nullptr;
    other.dev_ptr_  = 0ULL;
    other.size_     = 0u;
}

RegisteredHostRegion& RegisteredHostRegion::operator=(RegisteredHostRegion&& other) noexcept {
    if (this != &other) {
        unregister();
        driver_         = other.driver_;
        host_ptr_       = other.host_ptr_;
        dev_ptr_        = other.dev_ptr_;
        size_           = other.size_;
        other.driver_   = nullptr;
        other.host_ptr_ = nullptr;
        other.dev_ptr_  = 0ULL;
        other.size_     = 0u;
    }
    return *this;
}

orbiq_status_t RegisteredHostRegion::register_range(
    const CudaDriver& driver,
    void*             host_ptr,
    size_t            nbytes,
    uint32_t          flags
) {
    unregister();
    orbiq_status_t st = driver.mem_host_register(host_ptr, nbytes, flags);
    if (st != ORBIQ_OK) return st;
    DevicePtr dp = 0ULL;
    if ((flags & kCuMemHostRegisterDevicemap) != 0u) {
        const orbiq_status_t gp_st = driver.mem_host_get_device_pointer(&dp, host_ptr);
        if (gp_st != ORBIQ_OK || dp == 0ULL) {
            (void)driver.mem_host_unregister(host_ptr);
            return (gp_st != ORBIQ_OK) ? gp_st : ORBIQ_ERR_CUDA;
        }
    }
    driver_   = &driver;
    host_ptr_ = host_ptr;
    dev_ptr_  = dp;
    size_     = nbytes;
    return ORBIQ_OK;
}

void RegisteredHostRegion::unregister() noexcept {
    if (driver_ && host_ptr_) {
        driver_->mem_host_unregister(host_ptr_);
    }
    driver_   = nullptr;
    host_ptr_ = nullptr;
    dev_ptr_  = 0ULL;
    size_     = 0u;
}

CudaGraphExec::~CudaGraphExec() { destroy(); }

CudaGraphExec::CudaGraphExec(CudaGraphExec&& other) noexcept
    : driver_(other.driver_), handle_(other.handle_) {
    other.driver_ = nullptr;
    other.handle_ = nullptr;
}

CudaGraphExec& CudaGraphExec::operator=(CudaGraphExec&& other) noexcept {
    if (this != &other) {
        destroy();
        driver_       = other.driver_;
        handle_       = other.handle_;
        other.driver_ = nullptr;
        other.handle_ = nullptr;
    }
    return *this;
}

orbiq_status_t CudaGraphExec::instantiate(const CudaDriver& driver, GraphHandle graph, uint64_t flags) {
    destroy();
    GraphExecHandle h = nullptr;
    const orbiq_status_t st = driver.graph_instantiate(&h, graph, flags);
    if (st != ORBIQ_OK) return st;
    driver_ = &driver;
    handle_ = h;
    return ORBIQ_OK;
}

void CudaGraphExec::destroy() noexcept {
    if (driver_ && handle_) {
        driver_->graph_exec_destroy(handle_);
    }
    driver_ = nullptr;
    handle_ = nullptr;
}

orbiq_status_t CudaGraphExec::launch(StreamHandle stream) const {
    if (!driver_ || !handle_) return ORBIQ_ERR_INVALID_ARG;
    return driver_->graph_launch(handle_, stream);
}

CudaGraph::~CudaGraph() { destroy(); }

CudaGraph::CudaGraph(CudaGraph&& other) noexcept
    : driver_(other.driver_), handle_(other.handle_) {
    other.driver_ = nullptr;
    other.handle_ = nullptr;
}

CudaGraph& CudaGraph::operator=(CudaGraph&& other) noexcept {
    if (this != &other) {
        destroy();
        driver_       = other.driver_;
        handle_       = other.handle_;
        other.driver_ = nullptr;
        other.handle_ = nullptr;
    }
    return *this;
}

orbiq_status_t CudaGraph::end_capture(const CudaDriver& driver, StreamHandle stream) {
    destroy();
    GraphHandle h = nullptr;
    const orbiq_status_t st = driver.stream_end_capture(stream, &h);
    if (st != ORBIQ_OK) return st;
    driver_ = &driver;
    handle_ = h;
    return ORBIQ_OK;
}

void CudaGraph::destroy() noexcept {
    if (driver_ && handle_) {
        driver_->graph_destroy(handle_);
    }
    driver_ = nullptr;
    handle_ = nullptr;
}

orbiq_status_t CudaGraph::instantiate(CudaGraphExec* out_exec, uint64_t flags) const {
    if (!driver_ || !handle_ || !out_exec) return ORBIQ_ERR_INVALID_ARG;
    return out_exec->instantiate(*driver_, handle_, flags);
}

} // namespace orbiq::cuda
