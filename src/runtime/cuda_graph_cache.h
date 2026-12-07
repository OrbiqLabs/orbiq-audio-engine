#ifndef ORBIQ_RUNTIME_CUDA_GRAPH_CACHE_H
#define ORBIQ_RUNTIME_CUDA_GRAPH_CACHE_H

#include "backend/cuda/codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ops_dispatcher.h"
#include "orbiq/engine.h"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <unordered_map>

namespace orbiq::runtime {

// Fixed-size device-scalar step arguments updated via async H2D prior to graph replay
// (zero host syncs during CUDA Graph execution on Tier S/M).
struct GraphStepScalars {
    static constexpr uint32_t kMaxBucketBatch = 8u;

    int32_t  token_ids[kMaxBucketBatch]{};
    int32_t  slot_ids[kMaxBucketBatch]{};
    int32_t  seq_lens[kMaxBucketBatch]{};
    int32_t  positions[kMaxBucketBatch]{};
    uint32_t active_batch = 0u;
    uint32_t step_index   = 0u;
};

struct GraphCacheKey {
    uint32_t batch_bucket = 1u; // {1, 2, 4, 8}
    uint32_t variant_tag  = 0u; // caller-defined variant (e.g. decode vs MTP)

    bool operator==(const GraphCacheKey& o) const noexcept {
        return batch_bucket == o.batch_bucket && variant_tag == o.variant_tag;
    }
};

struct GraphCacheKeyHash {
    size_t operator()(const GraphCacheKey& k) const noexcept {
        return (static_cast<size_t>(k.batch_bucket) << 32) ^ static_cast<size_t>(k.variant_tag);
    }
};

struct GraphCacheStats {
    uint64_t captures     = 0ULL;
    uint64_t replays      = 0ULL;
    size_t   cached_count = 0u;
};

// Captures & replays full-step CUDA Graphs per batch bucket `B in {1, 2, 4, 8}` on Tier S/M.
// Owns device-resident step scalar buffers + pinned host staging for zero-sync graph updates.
class CudaGraphCache {
public:
    CudaGraphCache() = default;
    ~CudaGraphCache() noexcept { shutdown(); }

    CudaGraphCache(const CudaGraphCache&) = delete;
    CudaGraphCache& operator=(const CudaGraphCache&) = delete;

    static constexpr uint32_t kScalarRingSlots = 64u;

    static uint32_t bucket_for_batch(uint32_t batch_size) noexcept;

    orbiq_status_t init(const cuda::CudaDriver& driver, std::string* err_out = nullptr);
    void           shutdown() noexcept;
    void           invalidate_all() noexcept;

    bool is_initialized() const noexcept { return initialized_; }

    // Device pointers to fixed step scalar arrays (bound during graph capture).
    cuda::DevicePtr device_token_ids() const noexcept;
    cuda::DevicePtr device_slot_ids() const noexcept;
    cuda::DevicePtr device_seq_lens() const noexcept;
    cuda::DevicePtr device_positions() const noexcept;
    cuda::DevicePtr device_active_batch() const noexcept;
    cuda::DevicePtr device_sample_params() const noexcept;

    // Async H2D update of device step scalars on `stream` (event-fenced pinned ring, zero host sync unless wrapping).
    orbiq_status_t update_step_scalars_async(
        const GraphStepScalars& scalars,
        cuda::StreamHandle      stream
    );

    // Async H2D update of device sampling params on `stream` for single-graph MTP replay
    // across arbitrary `(temperature, top_p, top_k)` without recompiling or caching new graphs.
    orbiq_status_t update_sample_params_async(
        const cuda::DeviceSampleParams& params,
        cuda::StreamHandle              stream
    );

    // Async H2D update of per-lane `DeviceSampleParams[count]` (`count <= kMaxBucketBatch`)
    // for batched `{1, 2, 4, 8}` bucket graph capture/replay via the event-fenced pinned ring.
    orbiq_status_t update_sample_params_batch_async(
        const cuda::DeviceSampleParams* params,
        uint32_t                        count,
        cuda::StreamHandle              stream
    );

    orbiq_status_t update_sample_params_batch_async(
        std::span<const cuda::DeviceSampleParams> params,
        cuda::StreamHandle                        stream
    ) {
        return update_sample_params_batch_async(
            params.data(), static_cast<uint32_t>(params.size()), stream);
    }

    orbiq_status_t upload_scalars_async(
        const GraphStepScalars& scalars,
        cuda::StreamHandle      stream
    ) {
        return update_step_scalars_async(scalars, stream);
    }

    bool has_graph(GraphCacheKey key) const noexcept;

    // Captures `capture_fn(stream)` into a CUDA Graph on first call for `key`, then replays
    // on `stream`. Subsequent calls replay directly via `cuGraphLaunch` with zero host syncs.
    orbiq_status_t capture_or_replay(
        GraphCacheKey                                     key,
        cuda::StreamHandle                                stream,
        const std::function<orbiq_status_t(cuda::StreamHandle)>& capture_fn,
        bool*                                             out_was_captured = nullptr,
        std::string*                                      err_out          = nullptr
    );

    GraphCacheStats stats() const noexcept;

private:
    const cuda::CudaDriver* driver_      = nullptr;
    bool                    initialized_ = false;
    cuda::DeviceBuffer      d_scalars_;
    cuda::PinnedBuffer      h_scalars_pinned_; // kScalarRingSlots * sizeof(GraphStepScalars)
    uint32_t                scalar_ring_cursor_ = 0u;
    std::array<cuda::CudaEvent, kScalarRingSlots> scalar_ring_events_{};
    std::array<bool, kScalarRingSlots>            scalar_ring_used_{};

    cuda::DeviceBuffer      d_sample_params_;        // [kMaxBucketBatch] DeviceSampleParams
    cuda::PinnedBuffer      h_sample_params_pinned_; // kScalarRingSlots * kMaxBucketBatch * sizeof(DeviceSampleParams)
    uint32_t                sample_ring_cursor_ = 0u;
    std::array<cuda::CudaEvent, kScalarRingSlots> sample_ring_events_{};
    std::array<bool, kScalarRingSlots>            sample_ring_used_{};

    std::unordered_map<GraphCacheKey, cuda::CudaGraphExec, GraphCacheKeyHash> graphs_;
    uint64_t captures_ = 0ULL;
    uint64_t replays_  = 0ULL;
};

} // namespace orbiq::runtime

#endif // ORBIQ_RUNTIME_CUDA_GRAPH_CACHE_H
