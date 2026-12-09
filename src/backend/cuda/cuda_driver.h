#ifndef ORBIQ_BACKEND_CUDA_CUDA_DRIVER_H
#define ORBIQ_BACKEND_CUDA_CUDA_DRIVER_H

#include "backend/cuda/codec_backend.h"
#include "orbiq/engine.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace orbiq::cuda {

// CUDA Driver API ABI constants (zero CUDA Toolkit header dependency).
constexpr int kCudaSuccess = 0;

constexpr int kCuDevAttrMaxSharedMemoryPerBlock      = 8;
constexpr int kCuDevAttrTotalConstantMemory          = 9;
constexpr int kCuDevAttrWarpSize                     = 10;
constexpr int kCuDevAttrMultiprocessorCount          = 16;
constexpr int kCuDevAttrCanMapHostMemory             = 19;
constexpr int kCuDevAttrUnifiedAddressing            = 41;
constexpr int kCuDevAttrComputeCapabilityMajor       = 75;
constexpr int kCuDevAttrComputeCapabilityMinor       = 76;
constexpr int kCuDevAttrMaxSharedMemoryPerBlockOptin = 97;

constexpr int kCuFuncAttrMaxThreadsPerBlock     = 0;
constexpr int kCuFuncAttrSharedSizeBytes        = 1;
constexpr int kCuFuncAttrConstSizeBytes         = 2;
constexpr int kCuFuncAttrLocalSizeBytes         = 3;
constexpr int kCuFuncAttrNumRegs                = 4;
constexpr int kCuFuncAttrMaxDynamicSharedBytes  = 8;

constexpr int kCuJitInfoLogBuffer           = 3;
constexpr int kCuJitInfoLogBufferSizeBytes  = 4;
constexpr int kCuJitErrorLogBuffer          = 5;
constexpr int kCuJitErrorLogBufferSizeBytes = 6;
constexpr int kCuJitLogVerbose              = 12;

constexpr uint32_t kCuStreamDefault     = 0u;
constexpr uint32_t kCuStreamNonBlocking = 1u;

constexpr uint32_t kCuEventDefault        = 0u;
constexpr uint32_t kCuEventDisableTiming  = 2u;
constexpr uint32_t kCuEventRecordExternal = 1u;

constexpr uint32_t kCuMemHostAllocPortable      = 1u;
constexpr uint32_t kCuMemHostAllocDevicemap     = 2u;
constexpr uint32_t kCuMemHostAllocWriteCombined = 4u;

constexpr uint32_t kCuMemHostRegisterPortable  = 1u;
constexpr uint32_t kCuMemHostRegisterDevicemap = 2u;

constexpr int kCuStreamCaptureModeGlobal      = 0;
constexpr int kCuStreamCaptureModeThreadLocal = 1;
constexpr int kCuStreamCaptureModeRelaxed     = 2;

struct GpuDeviceInfo {
    int32_t     device_id             = 0;
    std::string name;
    int32_t     cc_major              = 0;
    int32_t     cc_minor              = 0;
    int32_t     multiprocessor_count  = 0;
    int32_t     warp_size             = 32;
    int32_t     max_shared_mem_bytes  = 0;
    int32_t     max_shared_mem_optin  = 0;
    bool        unified_addressing    = false;
    bool        can_map_host_memory   = false;
    uint64_t    total_vram_bytes      = 0ULL;
};

struct GpuTelemetryInfo {
    uint32_t sm_clock_mhz  = 0u;
    uint32_t mem_clock_mhz = 0u;
    uint32_t temp_c        = 0u;
    uint32_t power_mw      = 0u;
    bool     nvml_ok       = false;
};

struct FuncResourceInfo {
    int32_t max_threads_per_block = 0;
    int32_t shared_bytes          = 0;
    int32_t const_bytes           = 0;
    int32_t local_bytes           = 0;
    int32_t num_regs              = 0;
};

// Dynamic CUDA Driver API wrapper (`nvcuda.dll` / `libcuda.so.1`) with optional NVML telemetry.
// Move-only; retains the target device's primary CUDA context cleanly via RAII.
class CudaDriver {
public:
    CudaDriver() = default;
    ~CudaDriver();

    CudaDriver(const CudaDriver&) = delete;
    CudaDriver& operator=(const CudaDriver&) = delete;
    CudaDriver(CudaDriver&& other) noexcept;
    CudaDriver& operator=(CudaDriver&& other) noexcept;

    orbiq_status_t open(int32_t device_id = 0, std::string* err_out = nullptr);
    void           close() noexcept;

    bool                 is_open() const noexcept { return ctx_ != nullptr; }
    const GpuDeviceInfo& device_info() const noexcept { return dev_info_; }
    const std::string&   last_error() const noexcept { return last_error_; }

    orbiq_status_t ensure_current() const;
    orbiq_status_t ctx_synchronize() const;
    orbiq_status_t mem_get_info(uint64_t* free_bytes, uint64_t* total_bytes) const;
    orbiq_status_t device_get_attribute(int32_t* out_value, int32_t attr) const;

    // Device memory
    orbiq_status_t mem_alloc(DevicePtr* out_ptr, size_t nbytes) const;
    orbiq_status_t mem_free(DevicePtr ptr) const noexcept;
    orbiq_status_t memset_d8(DevicePtr dst, uint8_t value, size_t nbytes) const;
    orbiq_status_t memset_d8_async(DevicePtr dst, uint8_t value, size_t nbytes, StreamHandle stream) const;
    orbiq_status_t memset_d32(DevicePtr dst, uint32_t value, size_t count) const;
    orbiq_status_t memset_d32_async(DevicePtr dst, uint32_t value, size_t count, StreamHandle stream) const;

    // Host/Device copies
    orbiq_status_t memcpy_htod(DevicePtr dst, const void* src, size_t nbytes) const;
    orbiq_status_t memcpy_dtoh(void* dst, DevicePtr src, size_t nbytes) const;
    orbiq_status_t memcpy_dtod(DevicePtr dst, DevicePtr src, size_t nbytes) const;
    orbiq_status_t memcpy_htod_async(DevicePtr dst, const void* src, size_t nbytes, StreamHandle stream) const;
    orbiq_status_t memcpy_dtoh_async(void* dst, DevicePtr src, size_t nbytes, StreamHandle stream) const;
    orbiq_status_t memcpy_dtod_async(DevicePtr dst, DevicePtr src, size_t nbytes, StreamHandle stream) const;

    // Pinned / UVA host memory
    orbiq_status_t mem_host_alloc(void** out_ptr, size_t nbytes, uint32_t flags) const;
    orbiq_status_t mem_free_host(void* ptr) const noexcept;
    orbiq_status_t mem_host_register(void* ptr, size_t nbytes, uint32_t flags) const;
    orbiq_status_t mem_host_unregister(void* ptr) const noexcept;
    orbiq_status_t mem_host_get_device_pointer(DevicePtr* out_dev_ptr, void* host_ptr) const;

    // Streams & events
    orbiq_status_t stream_create(StreamHandle* out_stream, uint32_t flags = kCuStreamNonBlocking) const;
    orbiq_status_t stream_destroy(StreamHandle stream) const noexcept;
    orbiq_status_t stream_synchronize(StreamHandle stream) const;
    orbiq_status_t stream_wait_event(StreamHandle stream, EventHandle event) const;
    orbiq_status_t stream_query(StreamHandle stream, bool* is_complete) const;
    orbiq_status_t stream_is_capturing(StreamHandle stream, bool* out_capturing) const;

    orbiq_status_t event_create(EventHandle* out_event, uint32_t flags = kCuEventDefault) const;
    orbiq_status_t event_destroy(EventHandle event) const noexcept;
    orbiq_status_t event_record(EventHandle event, StreamHandle stream) const;
    orbiq_status_t event_record_external(EventHandle event, StreamHandle stream) const;
    orbiq_status_t event_synchronize(EventHandle event) const;
    orbiq_status_t event_elapsed_ms(float* out_ms, EventHandle start, EventHandle end) const;
    orbiq_status_t event_query(EventHandle event, bool* is_complete) const;

    // Modules, functions & kernel launches
    orbiq_status_t module_load_ptx(
        ModuleHandle* out_mod,
        const void*   ptx_null_terminated,
        std::string*  info_log_out = nullptr,
        std::string*  err_log_out  = nullptr
    ) const;
    orbiq_status_t module_unload(ModuleHandle mod) const noexcept;
    orbiq_status_t module_get_function(FunctionHandle* out_fn, ModuleHandle mod, const char* name) const;
    orbiq_status_t func_get_attribute(int32_t* out_val, int32_t attr, FunctionHandle fn) const;
    orbiq_status_t func_set_attribute(FunctionHandle fn, int32_t attr, int32_t val) const;
    orbiq_status_t func_query_resources(FunctionHandle fn, FuncResourceInfo* out_info) const;

    orbiq_status_t launch_kernel(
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
    ) const;

    // CUDA Graph capture & replay
    orbiq_status_t stream_begin_capture(StreamHandle stream, int32_t mode = kCuStreamCaptureModeThreadLocal) const;
    orbiq_status_t stream_end_capture(StreamHandle stream, GraphHandle* out_graph) const;
    orbiq_status_t graph_instantiate(GraphExecHandle* out_exec, GraphHandle graph, uint64_t flags = 0ULL) const;
    orbiq_status_t graph_launch(GraphExecHandle exec, StreamHandle stream) const;
    orbiq_status_t graph_exec_destroy(GraphExecHandle exec) const noexcept;
    orbiq_status_t graph_destroy(GraphHandle graph) const noexcept;

    // Live NVML telemetry (optional; never fails if NVML is absent).
    GpuTelemetryInfo query_telemetry() const noexcept;

    // Exact driver-level allocation & CUDA Graph exec tracking (WDDM-deterministic).
    uint64_t live_alloc_bytes() const noexcept;
    uint64_t peak_alloc_bytes() const noexcept;
    uint64_t live_alloc_count() const noexcept;
    uint64_t live_graph_exec_count() const noexcept;
    void     reset_peak_alloc_bytes() const noexcept;

    std::string format_cu_error(int32_t rc, const char* op) const;

private:
    struct Impl;
    Impl*         impl_ = nullptr;
    void*         ctx_  = nullptr;
    int32_t       dev_  = 0;
    GpuDeviceInfo dev_info_{};
    mutable std::string last_error_;

    orbiq_status_t record_err(int32_t rc, const char* op, std::string* err_out = nullptr) const;
};

// =============================================================================
// RAII Wrappers (Streams, Events, Device/Pinned Buffers, Graphs)
// =============================================================================

class CudaStream {
public:
    CudaStream() = default;
    ~CudaStream();
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    CudaStream(CudaStream&& other) noexcept;
    CudaStream& operator=(CudaStream&& other) noexcept;

    orbiq_status_t create(const CudaDriver& driver, uint32_t flags = kCuStreamNonBlocking);
    void           destroy() noexcept;

    StreamHandle   handle() const noexcept { return handle_; }
    bool           valid() const noexcept { return handle_ != nullptr; }
    orbiq_status_t synchronize() const;
    orbiq_status_t wait_event(EventHandle ev) const;

private:
    const CudaDriver* driver_ = nullptr;
    StreamHandle      handle_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() = default;
    ~CudaEvent();
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    CudaEvent(CudaEvent&& other) noexcept;
    CudaEvent& operator=(CudaEvent&& other) noexcept;

    orbiq_status_t create(const CudaDriver& driver, uint32_t flags = kCuEventDefault);
    void           destroy() noexcept;

    EventHandle    handle() const noexcept { return handle_; }
    bool           valid() const noexcept { return handle_ != nullptr; }
    void           set_external_in_capture(bool v) noexcept { external_in_capture_ = v; }
    orbiq_status_t record(StreamHandle stream = nullptr) const;
    orbiq_status_t record_external(StreamHandle stream = nullptr) const;
    orbiq_status_t synchronize() const;

    static orbiq_status_t elapsed_ms(const CudaDriver& driver, const CudaEvent& start,
                                     const CudaEvent& end, float* out_ms);

private:
    const CudaDriver* driver_              = nullptr;
    EventHandle       handle_              = nullptr;
    bool              external_in_capture_ = false;
};

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    orbiq_status_t allocate(const CudaDriver& driver, size_t nbytes);
    void           free() noexcept;

    DevicePtr      ptr() const noexcept { return ptr_; }
    size_t         size() const noexcept { return size_; }
    bool           empty() const noexcept { return ptr_ == 0ULL || size_ == 0u; }

    orbiq_status_t zero(StreamHandle stream = nullptr) const;
    orbiq_status_t copy_from_host(const void* src, size_t nbytes) const;
    orbiq_status_t copy_to_host(void* dst, size_t nbytes) const;
    orbiq_status_t copy_from_host_async(const void* src, size_t nbytes, StreamHandle stream) const;
    orbiq_status_t copy_to_host_async(void* dst, size_t nbytes, StreamHandle stream) const;

private:
    const CudaDriver* driver_ = nullptr;
    DevicePtr         ptr_    = 0ULL;
    size_t            size_   = 0u;
};

class PinnedBuffer {
public:
    PinnedBuffer() = default;
    ~PinnedBuffer();
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&& other) noexcept;
    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept;

    orbiq_status_t allocate(const CudaDriver& driver, size_t nbytes,
                            uint32_t flags = kCuMemHostAllocPortable | kCuMemHostAllocDevicemap);
    void           free() noexcept;

    void*          host_ptr() const noexcept { return host_ptr_; }
    DevicePtr      device_ptr() const noexcept { return dev_ptr_; }
    size_t         size() const noexcept { return size_; }
    bool           empty() const noexcept { return host_ptr_ == nullptr || size_ == 0u; }

private:
    const CudaDriver* driver_   = nullptr;
    void*             host_ptr_ = nullptr;
    DevicePtr         dev_ptr_  = 0ULL;
    size_t            size_     = 0u;
};

class RegisteredHostRegion {
public:
    RegisteredHostRegion() = default;
    ~RegisteredHostRegion();
    RegisteredHostRegion(const RegisteredHostRegion&) = delete;
    RegisteredHostRegion& operator=(const RegisteredHostRegion&) = delete;
    RegisteredHostRegion(RegisteredHostRegion&& other) noexcept;
    RegisteredHostRegion& operator=(RegisteredHostRegion&& other) noexcept;

    orbiq_status_t register_range(
        const CudaDriver& driver,
        void*             host_ptr,
        size_t            nbytes,
        uint32_t          flags = kCuMemHostRegisterPortable | kCuMemHostRegisterDevicemap
    );
    void           unregister() noexcept;

    void*          host_ptr() const noexcept { return host_ptr_; }
    DevicePtr      device_ptr() const noexcept { return dev_ptr_; }
    size_t         size() const noexcept { return size_; }

private:
    const CudaDriver* driver_   = nullptr;
    void*             host_ptr_ = nullptr;
    DevicePtr         dev_ptr_  = 0ULL;
    size_t            size_     = 0u;
};

class CudaGraphExec {
public:
    CudaGraphExec() = default;
    ~CudaGraphExec();
    CudaGraphExec(const CudaGraphExec&) = delete;
    CudaGraphExec& operator=(const CudaGraphExec&) = delete;
    CudaGraphExec(CudaGraphExec&& other) noexcept;
    CudaGraphExec& operator=(CudaGraphExec&& other) noexcept;

    orbiq_status_t instantiate(const CudaDriver& driver, GraphHandle graph, uint64_t flags = 0ULL);
    void           destroy() noexcept;

    orbiq_status_t  launch(StreamHandle stream) const;
    GraphExecHandle handle() const noexcept { return handle_; }
    bool            valid() const noexcept { return handle_ != nullptr; }

private:
    const CudaDriver* driver_ = nullptr;
    GraphExecHandle   handle_ = nullptr;
};

class CudaGraph {
public:
    CudaGraph() = default;
    ~CudaGraph();
    CudaGraph(const CudaGraph&) = delete;
    CudaGraph& operator=(const CudaGraph&) = delete;
    CudaGraph(CudaGraph&& other) noexcept;
    CudaGraph& operator=(CudaGraph&& other) noexcept;

    orbiq_status_t end_capture(const CudaDriver& driver, StreamHandle stream);
    void           destroy() noexcept;

    orbiq_status_t instantiate(CudaGraphExec* out_exec, uint64_t flags = 0ULL) const;
    GraphHandle    handle() const noexcept { return handle_; }
    bool           valid() const noexcept { return handle_ != nullptr; }

private:
    const CudaDriver* driver_ = nullptr;
    GraphHandle       handle_ = nullptr;
};

} // namespace orbiq::cuda

#endif // ORBIQ_BACKEND_CUDA_CUDA_DRIVER_H
