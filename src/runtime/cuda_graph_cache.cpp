#include "runtime/cuda_graph_cache.h"

#include <cstddef>
#include <cstring>

namespace orbiq::runtime {

uint32_t CudaGraphCache::bucket_for_batch(uint32_t batch_size) noexcept {
    if (batch_size <= 1u) return 1u;
    if (batch_size <= 2u) return 2u;
    if (batch_size <= 4u) return 4u;
    return 8u;
}

orbiq_status_t CudaGraphCache::init(const cuda::CudaDriver& driver, std::string* err_out) {
    shutdown();
    if (!driver.is_open()) {
        if (err_out) *err_out = "CudaGraphCache::init: CudaDriver not open";
        return ORBIQ_ERR_INVALID_ARG;
    }

    driver_ = &driver;
    orbiq_status_t st = d_scalars_.allocate(driver, sizeof(GraphStepScalars));
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "CudaGraphCache: failed allocating device step scalars";
        shutdown();
        return st;
    }
    st = d_scalars_.zero(nullptr);
    if (st != ORBIQ_OK) {
        shutdown();
        return st;
    }

    const size_t ring_bytes = static_cast<size_t>(kScalarRingSlots) * sizeof(GraphStepScalars);
    st = h_scalars_pinned_.allocate(driver, ring_bytes, cuda::kCuMemHostAllocPortable);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "CudaGraphCache: failed allocating pinned host step scalars ring";
        shutdown();
        return st;
    }
    std::memset(h_scalars_pinned_.host_ptr(), 0, ring_bytes);
    scalar_ring_cursor_ = 0u;

    captures_    = 0ULL;
    replays_     = 0ULL;
    initialized_ = true;
    return ORBIQ_OK;
}

void CudaGraphCache::invalidate_all() noexcept {
    graphs_.clear();
}

void CudaGraphCache::shutdown() noexcept {
    graphs_.clear();
    h_scalars_pinned_.free();
    d_scalars_.free();
    driver_      = nullptr;
    initialized_ = false;
}

cuda::DevicePtr CudaGraphCache::device_token_ids() const noexcept {
    return initialized_ ? (d_scalars_.ptr() + offsetof(GraphStepScalars, token_ids)) : 0ULL;
}

cuda::DevicePtr CudaGraphCache::device_slot_ids() const noexcept {
    return initialized_ ? (d_scalars_.ptr() + offsetof(GraphStepScalars, slot_ids)) : 0ULL;
}

cuda::DevicePtr CudaGraphCache::device_seq_lens() const noexcept {
    return initialized_ ? (d_scalars_.ptr() + offsetof(GraphStepScalars, seq_lens)) : 0ULL;
}

cuda::DevicePtr CudaGraphCache::device_positions() const noexcept {
    return initialized_ ? (d_scalars_.ptr() + offsetof(GraphStepScalars, positions)) : 0ULL;
}

orbiq_status_t CudaGraphCache::update_step_scalars_async(
    const GraphStepScalars& scalars,
    cuda::StreamHandle      stream
) {
    if (!initialized_) return ORBIQ_ERR_INVALID_ARG;
    const uint32_t slot = scalar_ring_cursor_++ % kScalarRingSlots;
    uint8_t* h_slot =
        static_cast<uint8_t*>(h_scalars_pinned_.host_ptr()) +
        static_cast<size_t>(slot) * sizeof(GraphStepScalars);
    std::memcpy(h_slot, &scalars, sizeof(GraphStepScalars));
    return stream
        ? driver_->memcpy_htod_async(d_scalars_.ptr(), h_slot, sizeof(GraphStepScalars), stream)
        : driver_->memcpy_htod(d_scalars_.ptr(), h_slot, sizeof(GraphStepScalars));
}

bool CudaGraphCache::has_graph(GraphCacheKey key) const noexcept {
    return graphs_.find(key) != graphs_.end();
}

orbiq_status_t CudaGraphCache::capture_or_replay(
    GraphCacheKey                                            key,
    cuda::StreamHandle                                       stream,
    const std::function<orbiq_status_t(cuda::StreamHandle)>& capture_fn,
    bool*                                                    out_was_captured,
    std::string*                                             err_out
) {
    if (out_was_captured) *out_was_captured = false;
    if (!initialized_ || !stream) {
        if (err_out) *err_out = "CudaGraphCache::capture_or_replay requires non-null stream";
        return ORBIQ_ERR_INVALID_ARG;
    }

    auto it = graphs_.find(key);
    if (it != graphs_.end()) {
        const orbiq_status_t st = it->second.launch(stream);
        if (st != ORBIQ_OK) {
            if (err_out) *err_out = "CudaGraphCache: cuGraphLaunch failed: " + driver_->last_error();
            return st;
        }
        ++replays_;
        return ORBIQ_OK;
    }

    if (!capture_fn) {
        if (err_out) *err_out = "CudaGraphCache: missing capture_fn for uncached bucket";
        return ORBIQ_ERR_INVALID_ARG;
    }

    // Begin thread-local stream capture.
    orbiq_status_t st = driver_->stream_begin_capture(stream, cuda::kCuStreamCaptureModeThreadLocal);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "CudaGraphCache: stream_begin_capture failed: " + driver_->last_error();
        return st;
    }

    const orbiq_status_t fn_st = capture_fn(stream);

    cuda::GraphHandle raw_graph = nullptr;
    const orbiq_status_t end_st = driver_->stream_end_capture(stream, &raw_graph);
    if (fn_st != ORBIQ_OK) {
        if (raw_graph) (void)driver_->graph_destroy(raw_graph);
        if (err_out && err_out->empty()) *err_out = "CudaGraphCache: capture body returned error";
        return fn_st;
    }
    if (end_st != ORBIQ_OK || raw_graph == nullptr) {
        if (raw_graph) (void)driver_->graph_destroy(raw_graph);
        if (err_out) *err_out = "CudaGraphCache: stream_end_capture failed: " + driver_->last_error();
        return (end_st != ORBIQ_OK) ? end_st : ORBIQ_ERR_CUDA;
    }

    cuda::CudaGraphExec exec;
    st = exec.instantiate(*driver_, raw_graph, 0ULL);
    (void)driver_->graph_destroy(raw_graph);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "CudaGraphCache: graph_instantiate failed: " + driver_->last_error();
        return st;
    }

    auto [ins_it, ok] = graphs_.emplace(key, std::move(exec));
    ++captures_;
    if (out_was_captured) *out_was_captured = true;

    st = ins_it->second.launch(stream);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "CudaGraphCache: initial graph launch failed: " + driver_->last_error();
        return st;
    }
    ++replays_;
    return ORBIQ_OK;
}

GraphCacheStats CudaGraphCache::stats() const noexcept {
    return GraphCacheStats{captures_, replays_, graphs_.size()};
}

} // namespace orbiq::runtime
