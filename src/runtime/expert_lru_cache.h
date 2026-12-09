#ifndef ORBIQ_RUNTIME_EXPERT_LRU_CACHE_H
#define ORBIQ_RUNTIME_EXPERT_LRU_CACHE_H

#include "audio/audio_codec.h"
#include "backend/cuda/codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "orbiq/engine.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace orbiq::runtime {

// Fixed-stride byte layout inside a single GPU LRU expert slab slot (256 B aligned).
struct ExpertSlotLayout {
    uint64_t gw_offset   = 0ULL;
    uint64_t gs_offset   = 0ULL;
    uint64_t uw_offset   = 0ULL;
    uint64_t us_offset   = 0ULL;
    uint64_t dw_offset   = 0ULL;
    uint64_t ds_offset   = 0ULL;
    uint64_t slot_bytes  = 0ULL;

    static ExpertSlotLayout compute(
        uint64_t max_gw_bytes,
        uint64_t max_gs_bytes,
        uint64_t max_uw_bytes,
        uint64_t max_us_bytes,
        uint64_t max_dw_bytes,
        uint64_t max_ds_bytes
    ) noexcept;
};

struct ExpertCacheStats {
    uint64_t hits              = 0ULL;
    uint64_t misses            = 0ULL;
    uint64_t evictions         = 0ULL;
    uint64_t transient_borrows = 0ULL;
    uint32_t resident_count    = 0u;
    uint32_t capacity_slots    = 0u;
    uint32_t usable_slots      = 0u;
};

struct EvictedExpert {
    uint32_t layer_idx  = 0u;
    uint32_t expert_idx = 0u;
};

// O(1) lookup/evict fixed-slot GPU MoE Expert LRU Cache with:
//   - Zero-fragmentation single contiguous GPU slab (`capacity_slots * slot_bytes`)
//   - Intrusive doubly-linked LRU list (zero heap allocations in hot path)
//   - Generation-tagged slot protection (in-flight layer/frame experts are never evicted)
//   - Device-resident pointer table `d_expert_ptrs[L][E]` (`cuda::DeviceExpertSlot`)
//   - `make_dac_borrow_allocator()` RAII VRAM borrow/return hooks for transient `DacEncoder`
class ExpertLruCache {
public:
    static constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;

    ExpertLruCache() = default;
    ~ExpertLruCache() noexcept { shutdown(); }

    ExpertLruCache(const ExpertLruCache&) = delete;
    ExpertLruCache& operator=(const ExpertLruCache&) = delete;

    orbiq_status_t init(
        const cuda::CudaDriver& driver,
        uint32_t                num_layers,
        uint32_t                experts_per_layer,
        uint32_t                slot_count,
        const ExpertSlotLayout& layout,
        std::string*            err_out = nullptr
    );

    void shutdown() noexcept;

    bool is_initialized() const noexcept { return initialized_; }
    bool is_borrow_active() const noexcept { return borrow_active_; }

    uint32_t                num_layers() const noexcept { return num_layers_; }
    uint32_t                experts_per_layer() const noexcept { return experts_per_layer_; }
    uint32_t                capacity_slots() const noexcept { return capacity_slots_; }
    uint32_t                usable_slots() const noexcept { return usable_slots_; }
    const ExpertSlotLayout& slot_layout() const noexcept { return layout_; }
    size_t                  slab_vram_bytes() const noexcept { return slab_.size(); }
    cuda::DevicePtr         slab_vram_base() const noexcept { return slab_.ptr(); }
    size_t                  table_vram_bytes() const noexcept { return d_table_.size(); }
    size_t                  total_vram_bytes() const noexcept {
        return slab_.size() + d_table_.size();
    }

    // Device pointer to `DeviceExpertSlot[experts_per_layer]` for layer `L`.
    cuda::DevicePtr device_layer_table(uint32_t layer_idx) const noexcept;
    // Base device pointer to contiguous `DeviceExpertSlot[num_layers * experts_per_layer]`.
    cuda::DevicePtr device_table_base() const noexcept { return d_table_.ptr(); }

    // Advance layer generation fence (protects all slots touched/acquired in this layer).
    uint64_t begin_layer_epoch() noexcept { return ++current_epoch_; }
    uint64_t current_epoch() const noexcept { return current_epoch_; }

    // O(1) resident lookup + LRU touch (records hit/miss in stats).
    bool lookup_and_touch(
        uint32_t                layer_idx,
        uint32_t                expert_idx,
        cuda::DeviceExpertSlot* out_slot  = nullptr,
        uint32_t*               out_index = nullptr
    ) noexcept;

    // Read-only resident check without mutating LRU order or stats.
    bool lookup_readonly(
        uint32_t                layer_idx,
        uint32_t                expert_idx,
        cuda::DeviceExpertSlot* out_slot  = nullptr,
        uint32_t*               out_index = nullptr
    ) const noexcept;

    // Allocate or evict an LRU slot for `(layer_idx, expert_idx)`, bind its pointers &
    // active-neuron compaction dims, and update `d_expert_ptrs[layer][expert]` on `stream`.
    orbiq_status_t acquire_slot_for_expert(
        uint32_t                layer_idx,
        uint32_t                expert_idx,
        uint32_t                n_active,
        uint32_t                down_padded_k,
        cuda::StreamHandle      stream,
        cuda::DeviceExpertSlot* out_slot,
        uint32_t*               out_slot_idx = nullptr,
        std::string*            err_out      = nullptr
    );

    // Override a specific `(layer, expert)` device table entry (e.g., for UVA zero-copy misses
    // or full-resident Tier S/M static pointers without consuming an LRU slot).
    orbiq_status_t write_device_slot(
        uint32_t                      layer_idx,
        uint32_t                      expert_idx,
        const cuda::DeviceExpertSlot& slot,
        cuda::StreamHandle            stream
    );

    // Synchronizes entire host shadow table to device (used once after bulk Tier S/M preload).
    orbiq_status_t flush_device_table(cuda::StreamHandle stream);

    // Installs universal pre-tiled UVA fallback pointers for all `num_layers * experts_per_layer`
    // experts so every non-resident / evicted / DAC-borrowed slot stays 100% valid on device
    // with zero per-layer host synchronization (enables Tier-H CUDA Graph capture).
    orbiq_status_t install_uva_fallback(
        std::span<const cuda::DeviceExpertSlot> uva_slots,
        cuda::StreamHandle                      stream
    );
    bool has_uva_fallback() const noexcept { return has_uva_fallback_; }

    uint32_t free_slot_count() const noexcept {
        const uint32_t used = resident_count_ + quarantined_count_;
        return (usable_slots_ > used) ? (usable_slots_ - used) : 0u;
    }

    // Configures dedicated swap reserve slots kept off `free_list_` evictions during
    // 1-step pipelined CUDA Graph execution so `copy_stream` always writes to unused slots.
    void set_quarantine_reserve(uint32_t reserve_slots) noexcept { quarantine_reserve_ = reserve_slots; }
    uint32_t quarantine_reserve() const noexcept { return quarantine_reserve_; }

    struct StagedPatch {
        uint32_t               flat_idx = 0u;
        uint32_t               pad      = 0u;
        cuda::DeviceExpertSlot slot{};
    };
    static_assert(sizeof(StagedPatch) == 64u, "StagedPatch must be 64 bytes (16 u32s)");

    // Acquires a clean unreferenced free slot for `copy_stream` weight transfer WITHOUT
    // mutating `d_table_` yet. If resident cache has reached capacity (`usable - reserve`),
    // unlinks a colder LFU victim whose slot index is returned in `*out_evicted_slot`
    // (held quarantined until caller calls `retire_slot(idx)` after prior GPU graph finishes).
    orbiq_status_t acquire_slot_staged_lfu(
        uint32_t                layer_idx,
        uint32_t                expert_idx,
        uint32_t                n_active,
        uint32_t                down_padded_k,
        uint32_t                candidate_freq,
        cuda::DeviceExpertSlot* out_dst_slot,
        uint32_t*               out_dst_slot_idx,
        uint32_t*               out_evicted_slot_idx,
        bool*                   out_acquired,
        std::string*            err_out = nullptr
    );

    // Rolls back a staged promotion before table patching (returns dst slot to free_list).
    void rollback_staged_slot(uint32_t layer_idx, uint32_t expert_idx, uint32_t dst_slot_idx) noexcept;

    // Retires a previously quarantined victim slot back to `free_list_` after GPU fence.
    void retire_slot(uint32_t slot_idx) noexcept;
    void retire_all_quarantined() noexcept;

    uint32_t staged_patch_count() const noexcept { return static_cast<uint32_t>(staged_patches_.size()); }

    // Stages pending `staged_patches_` into pinned/device buffers via async H2D on `stream`
    // so caller can launch `patch_expert_table_slots` on `compute_stream`.
    orbiq_status_t prepare_staged_patches_h2d_async(
        cuda::StreamHandle stream,
        cuda::DevicePtr*   out_d_patches,
        uint32_t*          out_count,
        std::string*       err_out = nullptr
    );

    // Records an expert access observed via device-logged top-k IDs (no per-layer host sync):
    // touches LRU & bumps slot frequency if resident; increments miss count if served via UVA.
    bool record_external_access(uint32_t layer_idx, uint32_t expert_idx) noexcept;

    // Populates `[num_layers * experts_per_layer]` with 1 if resident in GPU VRAM slab, 0 otherwise.
    void copy_resident_mask(std::vector<uint8_t>& out_mask) const;

    // Halves resident slot frequency counters periodically so cache adapts cleanly to new voices.
    void decay_frequencies() noexcept;

    // Frequency-gated slot acquisition (TinyLFU over LRU tail): uses a free slot if available,
    // otherwise evicts the coldest LRU-tail slot ONLY if its frequency < `candidate_freq`.
    // Sets `*out_acquired = false` (no thrashing) if all resident tail slots are hotter.
    orbiq_status_t acquire_slot_for_lfu(
        uint32_t                layer_idx,
        uint32_t                expert_idx,
        uint32_t                n_active,
        uint32_t                down_padded_k,
        uint32_t                candidate_freq,
        cuda::StreamHandle      stream,
        cuda::DeviceExpertSlot* out_slot,
        bool*                   out_acquired,
        std::string*            err_out = nullptr
    );

    // Rolls back / releases a resident expert slot back to the free list (used on DMA error).
    void release_expert_slot(
        uint32_t           layer_idx,
        uint32_t           expert_idx,
        cuda::StreamHandle stream = nullptr
    ) noexcept;

    // Returns RAII borrow/return allocator hooks allowing transient `DacEncoder` to borrow
    // contiguous VRAM from the tail of the LRU slab at frame boundaries and restore 100% on exit.
    // When `out_evicted` is non-null, appends every `(layer_idx, expert_idx)` evicted during borrow.
    audio::DacTransientAllocator make_dac_borrow_allocator(
        std::vector<EvictedExpert>* out_evicted = nullptr
    );

    ExpertCacheStats stats() const noexcept;
    void             reset_stats() noexcept;
    uint32_t         min_victim_freq() const noexcept;

private:
    static constexpr uint32_t kNumFreqBuckets  = 128u;
    static constexpr uint32_t kPatchRingSlots  = 4u;

    struct SlotMeta {
        bool     occupied     = false;
        bool     quarantined  = false;
        uint32_t layer_idx    = 0u;
        uint32_t expert_idx   = 0u;
        uint32_t freq         = 0u;
        uint64_t last_epoch   = 0ULL;
        uint32_t lru_prev     = kInvalidSlot;
        uint32_t lru_next     = kInvalidSlot;
        uint32_t freq_bucket  = 0u;
        uint32_t freq_prev    = kInvalidSlot;
        uint32_t freq_next    = kInvalidSlot;
    };

    struct BorrowRecord {
        cuda::DevicePtr ptr         = 0ULL;
        size_t          bytes       = 0u;
        bool            from_slab   = false;
    };

    static uint32_t bucket_for_freq(uint32_t f) noexcept;
    size_t   flat_index(uint32_t layer_idx, uint32_t expert_idx) const noexcept;
    void     lru_unlink(uint32_t slot_idx) noexcept;
    void     lru_push_front(uint32_t slot_idx) noexcept;
    void     freq_unlink(uint32_t slot_idx) noexcept;
    void     freq_push_front(uint32_t slot_idx, uint32_t bucket) noexcept;
    uint32_t pick_victim_slot() const noexcept;
    uint32_t pick_lfu_victim_slot(uint32_t candidate_freq) const noexcept;
    void     evict_slot_internal(uint32_t slot_idx, cuda::StreamHandle stream);
    void     push_staged_patch(uint32_t flat_idx, const cuda::DeviceExpertSlot& slot);
    cuda::DeviceExpertSlot make_slot_ptrs(uint32_t slot_idx, uint32_t n_active,
                                          uint32_t down_padded_k) const noexcept;

    const cuda::CudaDriver* driver_            = nullptr;
    bool                    initialized_       = false;
    uint32_t                num_layers_        = 0u;
    uint32_t                experts_per_layer_ = 0u;
    uint32_t                capacity_slots_    = 0u;
    uint32_t                usable_slots_      = 0u;
    ExpertSlotLayout        layout_{};

    cuda::DeviceBuffer      slab_;
    cuda::DeviceBuffer      d_table_;
    cuda::PinnedBuffer      h_table_pinned_;
    cuda::DeviceExpertSlot* h_table_           = nullptr;

    std::vector<uint32_t>               expert_to_slot_; // [num_layers * experts_per_layer] -> slot_idx or kInvalidSlot
    std::vector<cuda::DeviceExpertSlot> uva_fallback_;   // optional universal pre-tiled UVA fallback slots
    bool                                has_uva_fallback_ = false;
    std::vector<SlotMeta>               slots_;
    std::vector<uint32_t>   free_list_;
    uint32_t                lru_head_          = kInvalidSlot;
    uint32_t                lru_tail_          = kInvalidSlot;
    uint32_t                resident_count_    = 0u;
    uint32_t                quarantined_count_ = 0u;
    uint32_t                quarantine_reserve_ = 0u;
    uint64_t                current_epoch_     = 1ULL;

    std::array<uint32_t, kNumFreqBuckets> freq_heads_{};
    std::array<uint32_t, kNumFreqBuckets> freq_tails_{};

    std::vector<StagedPatch> staged_patches_;
    cuda::PinnedBuffer       h_patch_ring_[kPatchRingSlots];
    cuda::DeviceBuffer       d_patch_ring_[kPatchRingSlots];
    uint32_t                 patch_ring_cursor_ = 0u;

    // Transient DAC borrow state
    bool                      borrow_active_   = false;
    size_t                    borrow_tail_end_ = 0u; // byte offset from slab start
    std::vector<BorrowRecord> active_borrows_;

    // Telemetry counters
    uint64_t hits_              = 0ULL;
    uint64_t misses_            = 0ULL;
    uint64_t evictions_         = 0ULL;
    uint64_t transient_borrows_ = 0ULL;
};

} // namespace orbiq::runtime

#endif // ORBIQ_RUNTIME_EXPERT_LRU_CACHE_H
