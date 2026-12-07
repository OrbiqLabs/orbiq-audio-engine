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
    scalar_ring_used_.fill(false);

    constexpr size_t kParamsEntryBytes =
        static_cast<size_t>(GraphStepScalars::kMaxBucketBatch) * sizeof(cuda::DeviceSampleParams);
    st = d_sample_params_.allocate(driver, kParamsEntryBytes);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "CudaGraphCache: failed allocating device sample params";
        shutdown();
        return st;
    }
    st = d_sample_params_.zero(nullptr);
    if (st != ORBIQ_OK) {
        shutdown();
        return st;
    }

    const size_t sp_ring_bytes = static_cast<size_t>(kScalarRingSlots) * kParamsEntryBytes;
    st = h_sample_params_pinned_.allocate(driver, sp_ring_bytes, cuda::kCuMemHostAllocPortable);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "CudaGraphCache: failed allocating pinned host sample params ring";
        shutdown();
        return st;
    }
    std::memset(h_sample_params_pinned_.host_ptr(), 0, sp_ring_bytes);
    sample_ring_cursor_ = 0u;
    sample_ring_used_.fill(false);

    for (uint32_t i = 0u; i < kScalarRingSlots; ++i) {
        if ((st = scalar_ring_events_[i].create(driver, cuda::kCuEventDisableTiming)) != ORBIQ_OK ||
            (st = sample_ring_events_[i].create(driver, cuda::kCuEventDisableTiming)) != ORBIQ_OK) {
            if (err_out) *err_out = "CudaGraphCache: failed creating ring fence events";
            shutdown();
            return st;
        }
    }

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
    for (uint32_t i = 0u; i < kScalarRingSlots; ++i) {
        if (scalar_ring_used_[i] && scalar_ring_events_[i].valid()) {
            (void)scalar_ring_events_[i].synchronize();
        }
        if (sample_ring_used_[i] && sample_ring_events_[i].valid()) {
            (void)sample_ring_events_[i].synchronize();
        }
        scalar_ring_events_[i].destroy();
        sample_ring_events_[i].destroy();
        scalar_ring_used_[i] = false;
        sample_ring_used_[i] = false;
    }
    h_sample_params_pinned_.free();
    d_sample_params_.free();
    h_scalars_pinned_.free();
    d_scalars_.free();
    scalar_ring_cursor_ = 0u;
    sample_ring_cursor_ = 0u;
    driver_             = nullptr;
    initialized_        = false;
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

cuda::DevicePtr CudaGraphCache::device_active_batch() const noexcept {
    return initialized_ ? (d_scalars_.ptr() + offsetof(GraphStepScalars, active_batch)) : 0ULL;
}

cuda::DevicePtr CudaGraphCache::device_sample_params() const noexcept {
    return initialized_ ? d_sample_params_.ptr() : 0ULL;
}

namespace {

template <size_t N>
orbiq_status_t upload_ring_slot_async(
    const cuda::CudaDriver&        driver,
    cuda::DevicePtr                dst_dev,
    void*                          ring_host_base,
    size_t                         entry_stride_bytes,
    const void*                    src_host,
    size_t                         copy_bytes,
    size_t                         zero_tail_bytes,
    uint32_t&                      cursor,
    std::array<cuda::CudaEvent, N>& events,
    std::array<bool, N>&           used,
    cuda::StreamHandle             stream
) {
    const uint32_t slot = cursor++ % static_cast<uint32_t>(N);
    if (used[slot] && events[slot].valid()) {
        const orbiq_status_t wst = events[slot].synchronize();
        if (wst != ORBIQ_OK) return wst;
        used[slot] = false;
    }
    uint8_t* h_slot =
        static_cast<uint8_t*>(ring_host_base) + static_cast<size_t>(slot) * entry_stride_bytes;
    if (copy_bytes > 0u && src_host != nullptr) {
        std::memcpy(h_slot, src_host, copy_bytes);
    }
    if (zero_tail_bytes > 0u) {
        std::memset(h_slot + copy_bytes, 0, zero_tail_bytes);
    }
    const size_t xfer_bytes = copy_bytes + zero_tail_bytes;
    if (stream) {
        orbiq_status_t st = driver.memcpy_htod_async(dst_dev, h_slot, xfer_bytes, stream);
        if (st != ORBIQ_OK) return st;
        st = events[slot].record(stream);
        if (st != ORBIQ_OK) return st;
        used[slot] = true;
        return ORBIQ_OK;
    }
    return driver.memcpy_htod(dst_dev, h_slot, xfer_bytes);
}

} // namespace

orbiq_status_t CudaGraphCache::update_step_scalars_async(
    const GraphStepScalars& scalars,
    cuda::StreamHandle      stream
) {
    if (!initialized_) return ORBIQ_ERR_INVALID_ARG;
    return upload_ring_slot_async(
        *driver_, d_scalars_.ptr(), h_scalars_pinned_.host_ptr(), sizeof(GraphStepScalars),
        &scalars, sizeof(GraphStepScalars), 0u,
        scalar_ring_cursor_, scalar_ring_events_, scalar_ring_used_, stream);
}

orbiq_status_t CudaGraphCache::update_sample_params_async(
    const cuda::DeviceSampleParams& params,
    cuda::StreamHandle              stream
) {
    return update_sample_params_batch_async(&params, 1u, stream);
}

orbiq_status_t CudaGraphCache::update_sample_params_batch_async(
    const cuda::DeviceSampleParams* params,
    uint32_t                        count,
    cuda::StreamHandle              stream
) {
    if (!initialized_ || count > GraphStepScalars::kMaxBucketBatch ||
        (count > 0u && params == nullptr)) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (count == 0u) return ORBIQ_OK;
    constexpr size_t kEntryBytes =
        static_cast<size_t>(GraphStepScalars::kMaxBucketBatch) * sizeof(cuda::DeviceSampleParams);
    const size_t copy_bytes = static_cast<size_t>(count) * sizeof(cuda::DeviceSampleParams);
    const size_t tail_bytes = (count == 1u) ? 0u : (kEntryBytes - copy_bytes);
    return upload_ring_slot_async(
        *driver_, d_sample_params_.ptr(), h_sample_params_pinned_.host_ptr(), kEntryBytes,
        params, copy_bytes, tail_bytes,
        sample_ring_cursor_, sample_ring_events_, sample_ring_used_, stream);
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

    // Launch BEFORE inserting into `graphs_` so a failed initial launch never leaves a broken
    // `CUgraphExec` cached (or leaks it on destruction).
    st = exec.launch(stream);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "CudaGraphCache: initial graph launch failed: " + driver_->last_error();
        return st;
    }

    graphs_.emplace(key, std::move(exec));
    ++captures_;
    ++replays_;
    if (out_was_captured) *out_was_captured = true;
    return ORBIQ_OK;
}

GraphCacheStats CudaGraphCache::stats() const noexcept {
    return GraphCacheStats{captures_, replays_, graphs_.size()};
}

} // namespace orbiq::runtime
