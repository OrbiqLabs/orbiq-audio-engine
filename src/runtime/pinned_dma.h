#ifndef ORBIQ_RUNTIME_PINNED_DMA_H
#define ORBIQ_RUNTIME_PINNED_DMA_H

#include "backend/cuda/codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "format/omoe_reader.h"
#include "models/model_registry.h"
#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"
#include "runtime/expert_lru_cache.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace orbiq::runtime {

// Host-side descriptor of one routed MoE expert (gate, up, down payloads & scales).
struct ExpertHostDesc {
    uint32_t        layer_idx     = 0u;
    uint32_t        expert_idx    = 0u;
    omoe_codec_id_t codec_id      = OMOE_CODEC_Q2_IHT_F12;
    uint32_t        m_inter       = 0u;
    uint32_t        k_hidden      = 0u;
    uint32_t        n_active      = 0u;
    uint32_t        down_padded_k = 0u;

    const uint8_t*  gw_ptr        = nullptr;
    size_t          gw_bytes      = 0u;
    const uint8_t*  gs_ptr        = nullptr;
    size_t          gs_bytes      = 0u;

    const uint8_t*  uw_ptr        = nullptr;
    size_t          uw_bytes      = 0u;
    const uint8_t*  us_ptr        = nullptr;
    size_t          us_bytes      = 0u;

    const uint8_t*  dw_ptr        = nullptr;
    size_t          dw_bytes      = 0u;
    const uint8_t*  ds_ptr        = nullptr;
    size_t          ds_bytes      = 0u;

    // True when payloads/Q4 scales are already 32-row warp-tiled (`cuda/repack.cu` layout).
    bool            is_tiled      = false;

    // Optional pre-tiled UVA device pointers (populated when UVA zero-copy is enabled).
    cuda::DeviceExpertSlot uva_slot{};
    // When materialized with an `ExpertSlotLayout`, points to the contiguous `slot_bytes`
    // pinned host block matching the GPU LRU slot layout byte-for-byte (1-shot H2D DMA!).
    const uint8_t*  uva_slot_host_ptr = nullptr;
    size_t          uva_slot_bytes    = 0u;

    bool is_empty_expert() const noexcept { return n_active == 0u; }
    size_t total_bytes() const noexcept {
        return gw_bytes + gs_bytes + uw_bytes + us_bytes + dw_bytes + ds_bytes;
    }
};

// Host-side repository of routed expert byte views, optionally backed by pinned/UVA
// host memory (`cuMemHostAlloc` / `cuMemHostRegister`) or mmap-backed staging.
class PinnedExpertStore {
public:
    PinnedExpertStore() = default;
    ~PinnedExpertStore() noexcept { clear(); }

    PinnedExpertStore(const PinnedExpertStore&) = delete;
    PinnedExpertStore& operator=(const PinnedExpertStore&) = delete;

    orbiq_status_t init(
        uint32_t num_layers,
        uint32_t experts_per_layer,
        std::string* err_out = nullptr
    );

    // Populate from an `.omoe` v1 container using Drama-3 default `ExpertNamingSpec`.
    orbiq_status_t init_from_omoe(
        const format::OmoeReader& reader,
        uint32_t                  num_layers,
        uint32_t                  experts_per_layer,
        std::string*              err_out = nullptr
    );

    // Populate from an `.omoe` v1 container using an architecture-specific `ExpertNamingSpec`
    // (supports non-uniform dense leading layers and custom tensor names such as `w1/w2/w3`).
    orbiq_status_t init_from_omoe(
        const format::OmoeReader&       reader,
        uint32_t                        num_layers,
        uint32_t                        experts_per_layer,
        const models::ExpertNamingSpec& naming,
        std::string*                    err_out = nullptr
    );

    // Register or update an individual expert descriptor (used by tests & custom loaders).
    orbiq_status_t set_expert(const ExpertHostDesc& desc);

    // Optionally copies experts into pinned host memory (`cuMemHostAlloc` with `Devicemap`)
    // for maximum PCIe DMA bandwidth and optional UVA zero-copy reads.
    // When `slot_layout` is provided, every non-empty expert is laid out identically to a
    // GPU LRU slot (`slot_layout->slot_bytes`) for single-DMA promotion with zero repack.
    orbiq_status_t materialize_pinned_uva(
        const cuda::CudaDriver& driver,
        std::string*            err_out     = nullptr,
        const ExpertSlotLayout* slot_layout = nullptr
    );

    // Collects all `num_layers * experts_per_layer` UVA fallback `DeviceExpertSlot` entries.
    std::vector<cuda::DeviceExpertSlot> collect_uva_slots() const;

    // Releases any materialized pinned UVA backing buffer and restores original
    // mmap-backed `ExpertHostDesc` pointers so DMA fallback remains valid with zero leaked RAM.
    void release_pinned_uva() noexcept;

    void clear() noexcept;

    const ExpertHostDesc* find(uint32_t layer_idx, uint32_t expert_idx) const noexcept;
    uint32_t              num_layers() const noexcept { return num_layers_; }
    uint32_t              experts_per_layer() const noexcept { return experts_per_layer_; }
    bool                  is_moe_layer(uint32_t layer_idx) const noexcept;
    uint32_t              moe_layer_count() const noexcept;
    bool                  has_pinned_uva() const noexcept { return !pinned_chunks_.empty(); }
    bool                  uses_slot_layout() const noexcept { return uses_slot_layout_; }

private:
    uint32_t                       num_layers_        = 0u;
    uint32_t                       experts_per_layer_ = 0u;
    bool                           uses_slot_layout_  = false;
    std::vector<uint8_t>           layer_has_moe_;
    std::vector<ExpertHostDesc>    experts_;
    std::vector<ExpertHostDesc>    orig_experts_;
    std::vector<cuda::PinnedBuffer> pinned_chunks_;
};

// Classification result for one layer's active top-k expert set on `Tier H`.
struct LayerMissPlan {
    std::vector<uint32_t> hit_experts;
    std::vector<uint32_t> miss_experts;
    bool                  dma_launched = false;
    bool                  used_uva     = false;
};

// Dedicated async copy engine (`copy_stream`) overlapping cache-miss expert H2D DMA +
// GPU warp-tile repack with `shared_expert` and cache-hit compute on `compute_stream`.
class AsyncExpertDma {
public:
    AsyncExpertDma() = default;
    ~AsyncExpertDma() noexcept { shutdown(); }

    AsyncExpertDma(const AsyncExpertDma&) = delete;
    AsyncExpertDma& operator=(const AsyncExpertDma&) = delete;

    orbiq_status_t init(
        const cuda::CudaDriver& driver,
        const ExpertSlotLayout& layout,
        uint32_t                max_inflight_misses = 16u,
        bool                    enable_uva_zero_copy = false,
        cuda::ICodecBackend*    codec_backend        = nullptr,
        std::string*            err_out              = nullptr
    );

    void shutdown() noexcept;
    bool is_initialized() const noexcept { return initialized_; }
    void set_uva_zero_copy(bool enabled) noexcept { enable_uva_zero_copy_ = enabled; }

    cuda::StreamHandle copy_stream() const noexcept { return copy_stream_.handle(); }
    cuda::EventHandle  copy_done_event() const noexcept { return copy_done_ev_.handle(); }

    // Synchronously upload one expert into a cache slot (used for Tier S/M full preload or warmup).
    orbiq_status_t upload_expert_sync(
        const ExpertHostDesc& desc,
        ExpertLruCache&       cache,
        cuda::StreamHandle    stream,
        std::string*          err_out = nullptr
    );

    // Frequency-gated async promotion from pre-tiled UVA host slot into GPU LRU slab
    // (1 single `cuMemcpyHtoDAsync` when `desc.uva_slot_host_ptr` is slot-aligned, 0 host sync).
    orbiq_status_t promote_expert_lfu_async(
        const ExpertHostDesc& desc,
        ExpertLruCache&       cache,
        uint32_t              candidate_freq,
        cuda::StreamHandle    stream,
        bool*                 out_promoted = nullptr,
        std::string*          err_out      = nullptr
    );

    // Quarantined staged promotion for 1-step pipelined CUDA Graph execution:
    // transfers payload into an unreferenced free slot on `stream`, leaving `d_table_` updates
    // staged in `cache` and returning `*out_evicted_slot_idx` (if evicted) for delayed retirement.
    orbiq_status_t promote_expert_lfu_staged_async(
        const ExpertHostDesc& desc,
        ExpertLruCache&       cache,
        uint32_t              candidate_freq,
        cuda::StreamHandle    stream,
        uint32_t*             out_evicted_slot_idx = nullptr,
        bool*                 out_promoted         = nullptr,
        std::string*          err_out              = nullptr
    );

    // Split `requested_experts` into hits vs misses, immediately launch async H2D + optional
    // GPU warp-tile repack for misses on `copy_stream` (or bind UVA device pointers when
    // `--uva-zero-copy` is enabled), and record `copy_done_event` without blocking the CPU.
    orbiq_status_t prepare_layer_misses_async(
        uint32_t                  layer_idx,
        std::span<const uint32_t> requested_experts,
        const PinnedExpertStore&  store,
        ExpertLruCache&           cache,
        cuda::StreamHandle        compute_stream,
        LayerMissPlan&            out_plan,
        std::string*              err_out = nullptr
    );

    // Enqueues GPU-side `cuStreamWaitEvent(compute_stream, copy_done_event)` (zero host sync).
    orbiq_status_t wait_misses_on_compute_stream(cuda::StreamHandle compute_stream) const;

    uint64_t total_dma_experts() const noexcept { return total_dma_experts_; }
    uint64_t total_dma_bytes() const noexcept { return total_dma_bytes_; }
    uint64_t total_uva_misses() const noexcept { return total_uva_misses_; }

private:
    orbiq_status_t transfer_expert_to_slot_async(
        const ExpertHostDesc&         desc,
        const cuda::DeviceExpertSlot& dst_slot,
        uint32_t                      stage_idx,
        cuda::StreamHandle            stream,
        std::string*                  err_out
    );

    const cuda::CudaDriver* driver_               = nullptr;
    cuda::ICodecBackend*    codec_backend_        = nullptr;
    bool                    initialized_          = false;
    bool                    enable_uva_zero_copy_ = false;
    ExpertSlotLayout        layout_{};
    uint32_t                max_inflight_         = 0u;
    uint32_t                stage_cursor_         = 0u;

    cuda::CudaStream        copy_stream_;
    cuda::CudaEvent         copy_done_ev_;
    cuda::CudaEvent         compute_ready_ev_;
    cuda::PinnedBuffer      staging_pinned_; // max_inflight_ * layout_.slot_bytes
    cuda::DeviceBuffer      repack_scratch_; // 1 raw payload scratch buffer for GPU tile repack

    uint64_t                total_dma_experts_    = 0ULL;
    uint64_t                total_dma_bytes_      = 0ULL;
    uint64_t                total_uva_misses_     = 0ULL;
};

} // namespace orbiq::runtime

#endif // ORBIQ_RUNTIME_PINNED_DMA_H
