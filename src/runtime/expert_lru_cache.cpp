#include "runtime/expert_lru_cache.h"

#include <algorithm>
#include <cstring>

namespace orbiq::runtime {
namespace {

uint64_t align_up_256(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

} // namespace

ExpertSlotLayout ExpertSlotLayout::compute(
    uint64_t max_gw_bytes,
    uint64_t max_gs_bytes,
    uint64_t max_uw_bytes,
    uint64_t max_us_bytes,
    uint64_t max_dw_bytes,
    uint64_t max_ds_bytes
) noexcept {
    ExpertSlotLayout l{};
    uint64_t off = 0ULL;
    l.gw_offset = off; off += align_up_256(max_gw_bytes);
    l.gs_offset = off; off += align_up_256(max_gs_bytes);
    l.uw_offset = off; off += align_up_256(max_uw_bytes);
    l.us_offset = off; off += align_up_256(max_us_bytes);
    l.dw_offset = off; off += align_up_256(max_dw_bytes);
    l.ds_offset = off; off += align_up_256(max_ds_bytes);
    l.slot_bytes = std::max<uint64_t>(off, 256ULL);
    return l;
}

orbiq_status_t ExpertLruCache::init(
    const cuda::CudaDriver& driver,
    uint32_t                num_layers,
    uint32_t                experts_per_layer,
    uint32_t                slot_count,
    const ExpertSlotLayout& layout,
    std::string*            err_out
) {
    shutdown();
    if (!driver.is_open() || num_layers == 0u || experts_per_layer == 0u ||
        slot_count == 0u || layout.slot_bytes == 0ULL) {
        if (err_out) *err_out = "ExpertLruCache::init invalid arguments";
        return ORBIQ_ERR_INVALID_ARG;
    }

    driver_            = &driver;
    num_layers_        = num_layers;
    experts_per_layer_ = experts_per_layer;
    capacity_slots_    = slot_count;
    usable_slots_      = slot_count;
    layout_            = layout;

    const size_t total_experts = static_cast<size_t>(num_layers) * experts_per_layer;
    const size_t table_bytes   = total_experts * sizeof(cuda::DeviceExpertSlot);
    const size_t slab_bytes    = static_cast<size_t>(slot_count) * static_cast<size_t>(layout.slot_bytes);

    orbiq_status_t st = slab_.allocate(driver, slab_bytes);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "ExpertLruCache: failed allocating GPU expert slab: " + driver.last_error();
        shutdown();
        return st;
    }

    st = d_table_.allocate(driver, table_bytes);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "ExpertLruCache: failed allocating device pointer table: " + driver.last_error();
        shutdown();
        return st;
    }
    st = d_table_.zero(nullptr);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "ExpertLruCache: failed zeroing device pointer table";
        shutdown();
        return st;
    }

    st = h_table_pinned_.allocate(driver, table_bytes, cuda::kCuMemHostAllocPortable);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "ExpertLruCache: failed allocating pinned host shadow table";
        shutdown();
        return st;
    }
    h_table_ = static_cast<cuda::DeviceExpertSlot*>(h_table_pinned_.host_ptr());
    std::memset(static_cast<void*>(h_table_), 0, table_bytes);

    expert_to_slot_.assign(total_experts, kInvalidSlot);
    uva_fallback_.clear();
    has_uva_fallback_ = false;
    slots_.assign(slot_count, SlotMeta{});
    free_list_.clear();
    free_list_.reserve(slot_count);
    // Push in reverse order so slot 0..N-1 are allocated first, leaving tail slots free longest
    // for transient DAC borrowing!
    for (uint32_t i = slot_count; i > 0u; --i) {
        free_list_.push_back(i - 1u);
    }

    lru_head_           = kInvalidSlot;
    lru_tail_           = kInvalidSlot;
    freq_heads_.fill(kInvalidSlot);
    freq_tails_.fill(kInvalidSlot);
    resident_count_     = 0u;
    quarantined_count_  = 0u;
    quarantine_reserve_ = 0u;
    staged_patches_.clear();
    current_epoch_      = 1ULL;
    borrow_active_     = false;
    borrow_tail_end_   = slab_bytes;
    active_borrows_.clear();
    patch_ring_cursor_ = 0u;
    for (uint32_t r = 0u; r < kPatchRingSlots; ++r) {
        constexpr size_t kPatchSlotBytes = 256u * sizeof(StagedPatch);
        if ((st = h_patch_ring_[r].allocate(driver, kPatchSlotBytes, cuda::kCuMemHostAllocPortable)) != ORBIQ_OK ||
            (st = d_patch_ring_[r].allocate(driver, kPatchSlotBytes)) != ORBIQ_OK) {
            if (err_out) *err_out = "ExpertLruCache: failed allocating patch ring buffers";
            shutdown();
            return st;
        }
    }
    reset_stats();

    initialized_ = true;
    return ORBIQ_OK;
}

void ExpertLruCache::shutdown() noexcept {
    if (driver_) {
        for (const auto& rec : active_borrows_) {
            if (!rec.from_slab && rec.ptr != 0ULL) {
                driver_->mem_free(rec.ptr);
            }
        }
    }
    active_borrows_.clear();
    borrow_active_ = false;
    staged_patches_.clear();
    for (uint32_t r = 0u; r < kPatchRingSlots; ++r) {
        d_patch_ring_[r].free();
        h_patch_ring_[r].free();
    }
    patch_ring_cursor_ = 0u;
    h_table_       = nullptr;
    h_table_pinned_.free();
    d_table_.free();
    slab_.free();
    expert_to_slot_.clear();
    uva_fallback_.clear();
    has_uva_fallback_ = false;
    slots_.clear();
    free_list_.clear();
    driver_             = nullptr;
    initialized_        = false;
    num_layers_         = 0u;
    experts_per_layer_  = 0u;
    capacity_slots_     = 0u;
    usable_slots_       = 0u;
    resident_count_     = 0u;
    quarantined_count_  = 0u;
    quarantine_reserve_ = 0u;
    lru_head_           = kInvalidSlot;
    lru_tail_           = kInvalidSlot;
    freq_heads_.fill(kInvalidSlot);
    freq_tails_.fill(kInvalidSlot);
}

uint32_t ExpertLruCache::bucket_for_freq(uint32_t f) noexcept {
    if (f < 64u) return f;
    return 64u + std::min<uint32_t>((f - 64u) >> 2u, 63u);
}

size_t ExpertLruCache::flat_index(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
    return static_cast<size_t>(layer_idx) * experts_per_layer_ + expert_idx;
}

cuda::DevicePtr ExpertLruCache::device_layer_table(uint32_t layer_idx) const noexcept {
    if (!initialized_ || layer_idx >= num_layers_) return 0ULL;
    return d_table_.ptr() +
           static_cast<size_t>(layer_idx) * experts_per_layer_ * sizeof(cuda::DeviceExpertSlot);
}

cuda::DeviceExpertSlot ExpertLruCache::make_slot_ptrs(
    uint32_t slot_idx,
    uint32_t n_active,
    uint32_t down_padded_k
) const noexcept {
    const cuda::DevicePtr base = slab_.ptr() + static_cast<uint64_t>(slot_idx) * layout_.slot_bytes;
    cuda::DeviceExpertSlot s{};
    s.gw            = base + layout_.gw_offset;
    s.gs            = base + layout_.gs_offset;
    s.uw            = base + layout_.uw_offset;
    s.us            = base + layout_.us_offset;
    s.dw            = base + layout_.dw_offset;
    s.ds            = base + layout_.ds_offset;
    s.n_active      = n_active;
    s.down_padded_k = down_padded_k;
    return s;
}

void ExpertLruCache::lru_unlink(uint32_t idx) noexcept {
    SlotMeta& m = slots_[idx];
    if (m.lru_prev != kInvalidSlot) {
        slots_[m.lru_prev].lru_next = m.lru_next;
    } else if (lru_head_ == idx) {
        lru_head_ = m.lru_next;
    }
    if (m.lru_next != kInvalidSlot) {
        slots_[m.lru_next].lru_prev = m.lru_prev;
    } else if (lru_tail_ == idx) {
        lru_tail_ = m.lru_prev;
    }
    m.lru_prev = kInvalidSlot;
    m.lru_next = kInvalidSlot;
}

void ExpertLruCache::lru_push_front(uint32_t idx) noexcept {
    SlotMeta& m = slots_[idx];
    m.lru_prev = kInvalidSlot;
    m.lru_next = lru_head_;
    if (lru_head_ != kInvalidSlot) {
        slots_[lru_head_].lru_prev = idx;
    } else {
        lru_tail_ = idx;
    }
    lru_head_ = idx;
}

void ExpertLruCache::freq_unlink(uint32_t idx) noexcept {
    SlotMeta& m = slots_[idx];
    const uint32_t b = m.freq_bucket;
    if (b < kNumFreqBuckets) {
        if (m.freq_prev != kInvalidSlot) {
            slots_[m.freq_prev].freq_next = m.freq_next;
        } else if (freq_heads_[b] == idx) {
            freq_heads_[b] = m.freq_next;
        }
        if (m.freq_next != kInvalidSlot) {
            slots_[m.freq_next].freq_prev = m.freq_prev;
        } else if (freq_tails_[b] == idx) {
            freq_tails_[b] = m.freq_prev;
        }
    }
    m.freq_prev = kInvalidSlot;
    m.freq_next = kInvalidSlot;
}

void ExpertLruCache::freq_push_front(uint32_t idx, uint32_t bucket) noexcept {
    if (bucket >= kNumFreqBuckets) bucket = kNumFreqBuckets - 1u;
    SlotMeta& m = slots_[idx];
    m.freq_bucket = bucket;
    m.freq_prev   = kInvalidSlot;
    m.freq_next   = freq_heads_[bucket];
    if (freq_heads_[bucket] != kInvalidSlot) {
        slots_[freq_heads_[bucket]].freq_prev = idx;
    } else {
        freq_tails_[bucket] = idx;
    }
    freq_heads_[bucket] = idx;
}

uint32_t ExpertLruCache::pick_victim_slot() const noexcept {
    // Walk from LRU tail toward head, strictly refusing to evict any slot touched in the
    // current layer epoch (`last_epoch >= current_epoch_`) or borrowed by DAC.
    for (uint32_t cur = lru_tail_; cur != kInvalidSlot; cur = slots_[cur].lru_prev) {
        if (cur >= usable_slots_) continue;
        if (slots_[cur].last_epoch < current_epoch_) return cur;
    }
    return kInvalidSlot;
}

uint32_t ExpertLruCache::pick_lfu_victim_slot(uint32_t candidate_freq) const noexcept {
    // O(1) bucketed Decayed-LFU + LRU tie-break: scan lowest non-empty frequency buckets
    // up to `bucket_for_freq(candidate_freq)` from each bucket's LRU tail.
    const uint32_t cand_b = bucket_for_freq(candidate_freq);
    for (uint32_t b = 0u; b < cand_b; ++b) {
        for (uint32_t cur = freq_tails_[b]; cur != kInvalidSlot; cur = slots_[cur].freq_prev) {
            if (cur >= usable_slots_ || !slots_[cur].occupied) continue;
            if (slots_[cur].last_epoch >= current_epoch_) continue;
            if (slots_[cur].freq < candidate_freq) return cur;
        }
    }
    uint32_t best_slot = kInvalidSlot;
    uint32_t best_freq = candidate_freq;
    uint32_t scanned   = 0u;
    for (uint32_t cur = freq_tails_[cand_b]; cur != kInvalidSlot && scanned < 64u;
         cur = slots_[cur].freq_prev, ++scanned) {
        if (cur >= usable_slots_ || !slots_[cur].occupied) continue;
        if (slots_[cur].last_epoch >= current_epoch_) continue;
        const uint64_t age = current_epoch_ - slots_[cur].last_epoch;
        const uint32_t eff_f = (age > 1024ULL)
            ? 1u
            : ((age > 64ULL) ? std::max<uint32_t>(1u, slots_[cur].freq >> 1u) : slots_[cur].freq);
        if (eff_f < best_freq) {
            best_freq = eff_f;
            best_slot = cur;
        } else if (best_slot == kInvalidSlot && candidate_freq >= 2u &&
                   eff_f == candidate_freq &&
                   slots_[cur].last_epoch + 64ULL < current_epoch_) {
            // Replace stale equal-frequency resident untouched for >= 256 epochs
            best_slot = cur;
        }
    }
    return best_slot;
}

void ExpertLruCache::evict_slot_internal(uint32_t slot_idx, cuda::StreamHandle stream) {
    SlotMeta& m = slots_[slot_idx];
    if (!m.occupied) return;
    lru_unlink(slot_idx);
    freq_unlink(slot_idx);
    const size_t fi = flat_index(m.layer_idx, m.expert_idx);
    if (expert_to_slot_[fi] == slot_idx) {
        expert_to_slot_[fi] = kInvalidSlot;
        h_table_[fi] = (has_uva_fallback_ && fi < uva_fallback_.size())
            ? uva_fallback_[fi]
            : cuda::DeviceExpertSlot{};
        const cuda::DevicePtr dst = d_table_.ptr() + fi * sizeof(cuda::DeviceExpertSlot);
        if (stream) {
            (void)driver_->memcpy_htod_async(dst, &h_table_[fi], sizeof(cuda::DeviceExpertSlot), stream);
        } else {
            (void)driver_->memcpy_htod(dst, &h_table_[fi], sizeof(cuda::DeviceExpertSlot));
        }
    }
    m.occupied   = false;
    m.freq       = 0u;
    m.last_epoch = 0ULL;
    if (resident_count_ > 0u) --resident_count_;
    ++evictions_;
}

bool ExpertLruCache::lookup_readonly(
    uint32_t                layer_idx,
    uint32_t                expert_idx,
    cuda::DeviceExpertSlot* out_slot,
    uint32_t*               out_index
) const noexcept {
    if (!initialized_ || layer_idx >= num_layers_ || expert_idx >= experts_per_layer_) {
        return false;
    }
    const size_t fi = flat_index(layer_idx, expert_idx);
    const uint32_t sidx = expert_to_slot_[fi];
    if (sidx == kInvalidSlot || sidx >= usable_slots_ || !slots_[sidx].occupied) return false;
    if (out_slot)  *out_slot  = h_table_[fi];
    if (out_index) *out_index = sidx;
    return true;
}

bool ExpertLruCache::lookup_and_touch(
    uint32_t                layer_idx,
    uint32_t                expert_idx,
    cuda::DeviceExpertSlot* out_slot,
    uint32_t*               out_index
) noexcept {
    if (!initialized_ || layer_idx >= num_layers_ || expert_idx >= experts_per_layer_) {
        return false;
    }
    const size_t fi = flat_index(layer_idx, expert_idx);
    const uint32_t sidx = expert_to_slot_[fi];
    if (sidx == kInvalidSlot || sidx >= usable_slots_ || !slots_[sidx].occupied) {
        ++misses_;
        return false;
    }
    ++hits_;
    slots_[sidx].last_epoch = current_epoch_;
    if (lru_head_ != sidx) {
        lru_unlink(sidx);
        lru_push_front(sidx);
    }
    if (out_slot)  *out_slot  = h_table_[fi];
    if (out_index) *out_index = sidx;
    return true;
}

orbiq_status_t ExpertLruCache::acquire_slot_for_expert(
    uint32_t                layer_idx,
    uint32_t                expert_idx,
    uint32_t                n_active,
    uint32_t                down_padded_k,
    cuda::StreamHandle      stream,
    cuda::DeviceExpertSlot* out_slot,
    uint32_t*               out_slot_idx,
    std::string*            err_out
) {
    if (!initialized_ || layer_idx >= num_layers_ || expert_idx >= experts_per_layer_ || !out_slot) {
        if (err_out) *err_out = "ExpertLruCache::acquire_slot_for_expert invalid arg";
        return ORBIQ_ERR_INVALID_ARG;
    }

    const size_t fi = flat_index(layer_idx, expert_idx);
    uint32_t sidx = expert_to_slot_[fi];
    if (sidx != kInvalidSlot && sidx < usable_slots_ && slots_[sidx].occupied) {
        slots_[sidx].last_epoch = current_epoch_;
        if (lru_head_ != sidx) {
            lru_unlink(sidx);
            lru_push_front(sidx);
        }
        *out_slot = h_table_[fi];
        if (out_slot_idx) *out_slot_idx = sidx;
        return ORBIQ_OK;
    }

    // Pull a usable free slot if available.
    sidx = kInvalidSlot;
    while (!free_list_.empty()) {
        const uint32_t cand = free_list_.back();
        free_list_.pop_back();
        if (cand < usable_slots_ && !slots_[cand].occupied && !slots_[cand].quarantined) {
            sidx = cand;
            break;
        }
    }

    if (sidx == kInvalidSlot) {
        sidx = pick_victim_slot();
        if (sidx == kInvalidSlot) {
            if (err_out) *err_out = "ExpertLruCache: no evictable slot available";
            return ORBIQ_ERR_OOM;
        }
        evict_slot_internal(sidx, stream);
    }

    SlotMeta& m   = slots_[sidx];
    m.occupied    = true;
    m.layer_idx   = layer_idx;
    m.expert_idx  = expert_idx;
    m.freq        = std::max<uint32_t>(m.freq, 1u);
    m.last_epoch  = current_epoch_;
    lru_push_front(sidx);
    freq_push_front(sidx, bucket_for_freq(m.freq));
    expert_to_slot_[fi] = sidx;
    ++resident_count_;

    const cuda::DeviceExpertSlot dev_slot = make_slot_ptrs(sidx, n_active, down_padded_k);
    const orbiq_status_t st = write_device_slot(layer_idx, expert_idx, dev_slot, stream);
    if (st != ORBIQ_OK) {
        lru_unlink(sidx);
        freq_unlink(sidx);
        m.occupied   = false;
        m.freq       = 0u;
        m.last_epoch = 0ULL;
        expert_to_slot_[fi] = kInvalidSlot;
        h_table_[fi] = (has_uva_fallback_ && fi < uva_fallback_.size())
            ? uva_fallback_[fi]
            : cuda::DeviceExpertSlot{};
        if (resident_count_ > 0u) --resident_count_;
        free_list_.push_back(sidx);
        if (err_out) *err_out = "ExpertLruCache: failed updating device slot table";
        return st;
    }

    *out_slot = dev_slot;
    if (out_slot_idx) *out_slot_idx = sidx;
    return ORBIQ_OK;
}

orbiq_status_t ExpertLruCache::write_device_slot(
    uint32_t                      layer_idx,
    uint32_t                      expert_idx,
    const cuda::DeviceExpertSlot& slot,
    cuda::StreamHandle            stream
) {
    if (!initialized_ || layer_idx >= num_layers_ || expert_idx >= experts_per_layer_) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    const size_t fi = flat_index(layer_idx, expert_idx);
    h_table_[fi] = slot;
    const cuda::DevicePtr dst = d_table_.ptr() + fi * sizeof(cuda::DeviceExpertSlot);
    return stream
        ? driver_->memcpy_htod_async(dst, &h_table_[fi], sizeof(cuda::DeviceExpertSlot), stream)
        : driver_->memcpy_htod(dst, &h_table_[fi], sizeof(cuda::DeviceExpertSlot));
}

orbiq_status_t ExpertLruCache::flush_device_table(cuda::StreamHandle stream) {
    if (!initialized_) return ORBIQ_ERR_INVALID_ARG;
    return stream
        ? driver_->memcpy_htod_async(d_table_.ptr(), h_table_, d_table_.size(), stream)
        : driver_->memcpy_htod(d_table_.ptr(), h_table_, d_table_.size());
}

orbiq_status_t ExpertLruCache::install_uva_fallback(
    std::span<const cuda::DeviceExpertSlot> uva_slots,
    cuda::StreamHandle                      stream
) {
    if (!initialized_) return ORBIQ_ERR_INVALID_ARG;
    const size_t total = static_cast<size_t>(num_layers_) * experts_per_layer_;
    if (uva_slots.size() != total) return ORBIQ_ERR_INVALID_ARG;

    uva_fallback_.assign(uva_slots.begin(), uva_slots.end());
    has_uva_fallback_ = true;
    for (size_t fi = 0u; fi < total; ++fi) {
        if (expert_to_slot_[fi] == kInvalidSlot) {
            h_table_[fi] = uva_fallback_[fi];
        }
    }
    return flush_device_table(stream);
}

bool ExpertLruCache::record_external_access(uint32_t layer_idx, uint32_t expert_idx) noexcept {
    if (!initialized_ || layer_idx >= num_layers_ || expert_idx >= experts_per_layer_) {
        return false;
    }
    const size_t fi = flat_index(layer_idx, expert_idx);
    const uint32_t sidx = expert_to_slot_[fi];
    if (sidx == kInvalidSlot || sidx >= usable_slots_ || !slots_[sidx].occupied) {
        ++misses_;
        return false;
    }
    ++hits_;
    SlotMeta& m = slots_[sidx];
    m.last_epoch = current_epoch_;
    if (m.freq < 255u) ++m.freq;
    const uint32_t nb = bucket_for_freq(m.freq);
    if (nb != m.freq_bucket || freq_heads_[nb] != sidx) {
        freq_unlink(sidx);
        freq_push_front(sidx, nb);
    }
    if (lru_head_ != sidx) {
        lru_unlink(sidx);
        lru_push_front(sidx);
    }
    return true;
}

void ExpertLruCache::decay_frequencies() noexcept {
    for (uint32_t sidx = 0u; sidx < usable_slots_; ++sidx) {
        SlotMeta& m = slots_[sidx];
        if (!m.occupied || m.freq <= 1u) continue;
        m.freq = std::max<uint32_t>(1u, m.freq >> 1u);
        const uint32_t nb = bucket_for_freq(m.freq);
        if (nb != m.freq_bucket) {
            freq_unlink(sidx);
            freq_push_front(sidx, nb);
        }
    }
}

orbiq_status_t ExpertLruCache::acquire_slot_for_lfu(
    uint32_t                layer_idx,
    uint32_t                expert_idx,
    uint32_t                n_active,
    uint32_t                down_padded_k,
    uint32_t                candidate_freq,
    cuda::StreamHandle      stream,
    cuda::DeviceExpertSlot* out_slot,
    bool*                   out_acquired,
    std::string*            err_out
) {
    if (out_acquired) *out_acquired = false;
    if (!initialized_ || layer_idx >= num_layers_ || expert_idx >= experts_per_layer_ || !out_slot) {
        if (err_out) *err_out = "ExpertLruCache::acquire_slot_for_lfu invalid arg";
        return ORBIQ_ERR_INVALID_ARG;
    }

    const size_t fi = flat_index(layer_idx, expert_idx);
    uint32_t sidx = expert_to_slot_[fi];
    if (sidx != kInvalidSlot && sidx < usable_slots_ && slots_[sidx].occupied) {
        slots_[sidx].last_epoch = current_epoch_;
        slots_[sidx].freq       = std::min<uint32_t>(255u, std::max(slots_[sidx].freq, candidate_freq));
        const uint32_t nb       = bucket_for_freq(slots_[sidx].freq);
        if (nb != slots_[sidx].freq_bucket || freq_heads_[nb] != sidx) {
            freq_unlink(sidx);
            freq_push_front(sidx, nb);
        }
        if (lru_head_ != sidx) {
            lru_unlink(sidx);
            lru_push_front(sidx);
        }
        *out_slot = h_table_[fi];
        return ORBIQ_OK;
    }

    // Pull a usable free slot first ONLY above quarantine_reserve_ so staged decode promotions
    // never find `free_list_` starved after bulk prefill promotions.
    sidx = kInvalidSlot;
    while (free_list_.size() > static_cast<size_t>(quarantine_reserve_)) {
        const uint32_t cand = free_list_.back();
        free_list_.pop_back();
        if (cand < usable_slots_ && !slots_[cand].occupied && !slots_[cand].quarantined) {
            sidx = cand;
            break;
        }
    }

    if (sidx == kInvalidSlot) {
        sidx = pick_lfu_victim_slot(candidate_freq);
        if (sidx == kInvalidSlot) {
            // Candidate is not hotter than the LRU tail; keep serving via UVA (zero thrashing).
            return ORBIQ_OK;
        }
        evict_slot_internal(sidx, stream);
    }

    SlotMeta& m   = slots_[sidx];
    m.occupied    = true;
    m.layer_idx   = layer_idx;
    m.expert_idx  = expert_idx;
    m.freq        = std::min<uint32_t>(255u, std::max<uint32_t>(candidate_freq, 1u));
    m.last_epoch  = current_epoch_;
    lru_push_front(sidx);
    freq_push_front(sidx, bucket_for_freq(m.freq));
    expert_to_slot_[fi] = sidx;
    ++resident_count_;

    const cuda::DeviceExpertSlot dev_slot = make_slot_ptrs(sidx, n_active, down_padded_k);
    const orbiq_status_t st = write_device_slot(layer_idx, expert_idx, dev_slot, stream);
    if (st != ORBIQ_OK) {
        lru_unlink(sidx);
        freq_unlink(sidx);
        m.occupied   = false;
        m.freq       = 0u;
        m.last_epoch = 0ULL;
        expert_to_slot_[fi] = kInvalidSlot;
        h_table_[fi] = (has_uva_fallback_ && fi < uva_fallback_.size())
            ? uva_fallback_[fi]
            : cuda::DeviceExpertSlot{};
        if (resident_count_ > 0u) --resident_count_;
        free_list_.push_back(sidx);
        if (err_out) *err_out = "ExpertLruCache: failed updating device slot table";
        return st;
    }

    *out_slot = dev_slot;
    if (out_acquired) *out_acquired = true;
    return ORBIQ_OK;
}

orbiq_status_t ExpertLruCache::acquire_slot_staged_lfu(
    uint32_t                layer_idx,
    uint32_t                expert_idx,
    uint32_t                n_active,
    uint32_t                down_padded_k,
    uint32_t                candidate_freq,
    cuda::DeviceExpertSlot* out_dst_slot,
    uint32_t*               out_dst_slot_idx,
    uint32_t*               out_evicted_slot_idx,
    bool*                   out_acquired,
    std::string*            err_out
) {
    if (out_acquired) *out_acquired = false;
    if (out_dst_slot_idx) *out_dst_slot_idx = kInvalidSlot;
    if (out_evicted_slot_idx) *out_evicted_slot_idx = kInvalidSlot;
    if (!initialized_ || layer_idx >= num_layers_ || expert_idx >= experts_per_layer_ || !out_dst_slot) {
        if (err_out) *err_out = "ExpertLruCache::acquire_slot_staged_lfu invalid arg";
        return ORBIQ_ERR_INVALID_ARG;
    }

    const size_t fi = flat_index(layer_idx, expert_idx);
    const uint32_t cur_sidx = expert_to_slot_[fi];
    if (cur_sidx != kInvalidSlot && cur_sidx < usable_slots_ && slots_[cur_sidx].occupied) {
        slots_[cur_sidx].last_epoch = current_epoch_;
        slots_[cur_sidx].freq       = std::min<uint32_t>(255u, std::max(slots_[cur_sidx].freq, candidate_freq));
        const uint32_t nb = bucket_for_freq(slots_[cur_sidx].freq);
        if (nb != slots_[cur_sidx].freq_bucket || freq_heads_[nb] != cur_sidx) {
            freq_unlink(cur_sidx);
            freq_push_front(cur_sidx, nb);
        }
        *out_dst_slot = h_table_[fi];
        return ORBIQ_OK;
    }

    // Must always keep at least one clean free slot off `d_table_` for zero-race copy_stream writes!
    uint32_t dst_sidx = kInvalidSlot;
    while (!free_list_.empty()) {
        const uint32_t cand = free_list_.back();
        if (cand < usable_slots_ && !slots_[cand].occupied && !slots_[cand].quarantined) {
            dst_sidx = cand;
            break;
        }
        free_list_.pop_back();
    }
    if (dst_sidx == kInvalidSlot) {
        // All reserve swap slots currently busy in flight; skip without risking race.
        return ORBIQ_OK;
    }

    // Check if we must evict a resident cold victim so total resident <= usable - quarantine_reserve_
    uint32_t evicted_sidx = kInvalidSlot;
    if (free_list_.size() <= static_cast<size_t>(quarantine_reserve_)) {
        evicted_sidx = pick_lfu_victim_slot(candidate_freq);
        if (evicted_sidx == kInvalidSlot) {
            return ORBIQ_OK;
        }
    }
    free_list_.pop_back();

    if (evicted_sidx != kInvalidSlot) {
        SlotMeta& vm = slots_[evicted_sidx];
        lru_unlink(evicted_sidx);
        freq_unlink(evicted_sidx);
        const size_t vfi = flat_index(vm.layer_idx, vm.expert_idx);
        if (expert_to_slot_[vfi] == evicted_sidx) {
            expert_to_slot_[vfi] = kInvalidSlot;
            h_table_[vfi] = (has_uva_fallback_ && vfi < uva_fallback_.size())
                ? uva_fallback_[vfi]
                : cuda::DeviceExpertSlot{};
            push_staged_patch(static_cast<uint32_t>(vfi), h_table_[vfi]);
        }
        vm.occupied    = false;
        vm.quarantined = true;
        vm.freq        = 0u;
        vm.last_epoch  = 0ULL;
        if (resident_count_ > 0u) --resident_count_;
        ++quarantined_count_;
        ++evictions_;
    }

    SlotMeta& m   = slots_[dst_sidx];
    m.occupied    = true;
    m.layer_idx   = layer_idx;
    m.expert_idx  = expert_idx;
    m.freq        = std::min<uint32_t>(255u, std::max<uint32_t>(candidate_freq, 1u));
    m.last_epoch  = current_epoch_;
    lru_push_front(dst_sidx);
    freq_push_front(dst_sidx, bucket_for_freq(m.freq));
    expert_to_slot_[fi] = dst_sidx;
    ++resident_count_;

    const cuda::DeviceExpertSlot dev_slot = make_slot_ptrs(dst_sidx, n_active, down_padded_k);
    h_table_[fi] = dev_slot;
    push_staged_patch(static_cast<uint32_t>(fi), dev_slot);

    *out_dst_slot = dev_slot;
    if (out_dst_slot_idx) *out_dst_slot_idx = dst_sidx;
    if (out_evicted_slot_idx) *out_evicted_slot_idx = evicted_sidx;
    if (out_acquired) *out_acquired = true;
    return ORBIQ_OK;
}

void ExpertLruCache::push_staged_patch(uint32_t flat_idx, const cuda::DeviceExpertSlot& slot) {
    for (StagedPatch& p : staged_patches_) {
        if (p.flat_idx == flat_idx) {
            p.slot = slot;
            return;
        }
    }
    staged_patches_.push_back(StagedPatch{flat_idx, 0u, slot});
}

void ExpertLruCache::rollback_staged_slot(uint32_t layer_idx, uint32_t expert_idx, uint32_t dst_slot_idx) noexcept {
    if (!initialized_ || dst_slot_idx >= usable_slots_) return;
    const size_t fi = flat_index(layer_idx, expert_idx);
    SlotMeta& m = slots_[dst_slot_idx];
    if (m.occupied && m.layer_idx == layer_idx && m.expert_idx == expert_idx) {
        lru_unlink(dst_slot_idx);
        freq_unlink(dst_slot_idx);
        m.occupied   = false;
        m.freq       = 0u;
        m.last_epoch = 0ULL;
        if (expert_to_slot_[fi] == dst_slot_idx) expert_to_slot_[fi] = kInvalidSlot;
        h_table_[fi] = (has_uva_fallback_ && fi < uva_fallback_.size())
            ? uva_fallback_[fi]
            : cuda::DeviceExpertSlot{};
        if (resident_count_ > 0u) --resident_count_;
        free_list_.push_back(dst_slot_idx);
        push_staged_patch(static_cast<uint32_t>(fi), h_table_[fi]);
    }
}

void ExpertLruCache::retire_slot(uint32_t slot_idx) noexcept {
    if (!initialized_ || slot_idx >= capacity_slots_) return;
    SlotMeta& m = slots_[slot_idx];
    if (!m.quarantined) return;
    m.quarantined = false;
    if (quarantined_count_ > 0u) --quarantined_count_;
    if (slot_idx < usable_slots_ && !m.occupied) {
        free_list_.push_back(slot_idx);
    }
}

void ExpertLruCache::retire_all_quarantined() noexcept {
    if (!initialized_) return;
    for (uint32_t s = 0u; s < capacity_slots_; ++s) {
        if (slots_[s].quarantined) {
            slots_[s].quarantined = false;
            if (s < usable_slots_ && !slots_[s].occupied) {
                free_list_.push_back(s);
            }
        }
    }
    quarantined_count_ = 0u;
    staged_patches_.clear();
}

orbiq_status_t ExpertLruCache::prepare_staged_patches_h2d_async(
    cuda::StreamHandle stream,
    cuda::DevicePtr*   out_d_patches,
    uint32_t*          out_count,
    std::string*       err_out
) {
    if (out_d_patches) *out_d_patches = 0ULL;
    if (out_count) *out_count = 0u;
    if (!initialized_ || !driver_) return ORBIQ_ERR_INVALID_ARG;
    if (staged_patches_.empty()) return ORBIQ_OK;

    const uint32_t count = static_cast<uint32_t>(staged_patches_.size());
    const size_t bytes = staged_patches_.size() * sizeof(StagedPatch);
    const uint32_t rslot = patch_ring_cursor_;
    patch_ring_cursor_ = (patch_ring_cursor_ + 1u) % kPatchRingSlots;
    cuda::PinnedBuffer& hp = h_patch_ring_[rslot];
    cuda::DeviceBuffer& dp = d_patch_ring_[rslot];
    if (hp.size() < bytes || dp.size() < bytes) {
        if (stream) (void)driver_->stream_synchronize(stream);
        const size_t cap = std::max<size_t>(bytes, 256u * sizeof(StagedPatch));
        orbiq_status_t st = hp.allocate(*driver_, cap, cuda::kCuMemHostAllocPortable);
        if (st != ORBIQ_OK) {
            if (err_out) *err_out = "ExpertLruCache: failed allocating pinned patch buffer";
            return st;
        }
        st = dp.allocate(*driver_, cap);
        if (st != ORBIQ_OK) {
            if (err_out) *err_out = "ExpertLruCache: failed allocating device patch buffer";
            return st;
        }
    }
    std::memcpy(hp.host_ptr(), staged_patches_.data(), bytes);
    staged_patches_.clear();
    const orbiq_status_t st = driver_->memcpy_htod_async(dp.ptr(), hp.host_ptr(), bytes, stream);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "ExpertLruCache: failed copying staged table patches";
        return st;
    }
    if (out_d_patches) *out_d_patches = dp.ptr();
    if (out_count) *out_count = count;
    return ORBIQ_OK;
}

void ExpertLruCache::release_expert_slot(
    uint32_t           layer_idx,
    uint32_t           expert_idx,
    cuda::StreamHandle stream
) noexcept {
    if (!initialized_ || layer_idx >= num_layers_ || expert_idx >= experts_per_layer_) return;
    const size_t fi = flat_index(layer_idx, expert_idx);
    const uint32_t sidx = expert_to_slot_[fi];
    if (sidx == kInvalidSlot || sidx >= capacity_slots_ || !slots_[sidx].occupied) return;

    lru_unlink(sidx);
    freq_unlink(sidx);
    slots_[sidx].occupied   = false;
    slots_[sidx].freq       = 0u;
    slots_[sidx].last_epoch = 0ULL;
    expert_to_slot_[fi]     = kInvalidSlot;
    h_table_[fi] = (has_uva_fallback_ && fi < uva_fallback_.size())
        ? uva_fallback_[fi]
        : cuda::DeviceExpertSlot{};
    if (driver_) {
        const cuda::DevicePtr dst = d_table_.ptr() + fi * sizeof(cuda::DeviceExpertSlot);
        if (stream) {
            (void)driver_->memcpy_htod_async(dst, &h_table_[fi], sizeof(cuda::DeviceExpertSlot), stream);
        } else {
            (void)driver_->memcpy_htod(dst, &h_table_[fi], sizeof(cuda::DeviceExpertSlot));
        }
    }
    if (resident_count_ > 0u) --resident_count_;
    if (sidx < usable_slots_) {
        free_list_.push_back(sidx);
    }
}

audio::DacTransientAllocator ExpertLruCache::make_dac_borrow_allocator(
    std::vector<EvictedExpert>* out_evicted
) {
    audio::DacTransientAllocator alloc{};

    alloc.on_begin_fn = [this]() {
        if (!initialized_ || !driver_) return;
        // Synchronize device at frame boundary so zero MoE kernels reference borrowed tail slots.
        (void)driver_->ctx_synchronize();
        borrow_active_   = true;
        borrow_tail_end_ = slab_.size();
        ++transient_borrows_;
    };

    alloc.alloc_fn = [this, out_evicted](size_t bytes) -> cuda::DevicePtr {
        if (!initialized_ || !driver_ || bytes == 0u) return 0ULL;
        const size_t aligned = static_cast<size_t>(align_up_256(bytes));
        if (borrow_active_ && aligned <= borrow_tail_end_) {
            const size_t new_tail_end = borrow_tail_end_ - aligned;
            const uint32_t new_usable = static_cast<uint32_t>(new_tail_end / layout_.slot_bytes);
            // Evict any resident experts in borrowed tail slots [new_usable .. usable_slots_).
            for (uint32_t s = new_usable; s < usable_slots_; ++s) {
                if (slots_[s].occupied) {
                    if (out_evicted) {
                        out_evicted->push_back(EvictedExpert{slots_[s].layer_idx, slots_[s].expert_idx});
                    }
                    evict_slot_internal(s, nullptr);
                }
            }
            usable_slots_    = std::min(usable_slots_, new_usable);
            borrow_tail_end_ = new_tail_end;
            const cuda::DevicePtr ptr = slab_.ptr() + new_tail_end;
            active_borrows_.push_back(BorrowRecord{ptr, aligned, true});
            return ptr;
        }
        // Fallback: request exceeds remaining slab space -> allocate directly & track for guaranteed free.
        cuda::DevicePtr fb = 0ULL;
        if (driver_->mem_alloc(&fb, aligned) != ORBIQ_OK) return 0ULL;
        active_borrows_.push_back(BorrowRecord{fb, aligned, false});
        return fb;
    };

    alloc.free_fn = [this](cuda::DevicePtr ptr) {
        if (!initialized_ || !driver_ || ptr == 0ULL) return;
        for (size_t i = active_borrows_.size(); i > 0u; --i) {
            const auto& rec = active_borrows_[i - 1u];
            if (rec.ptr == ptr) {
                const bool was_slab = rec.from_slab;
                if (!was_slab) {
                    (void)driver_->mem_free(rec.ptr);
                }
                active_borrows_.erase(active_borrows_.begin() + static_cast<std::ptrdiff_t>(i - 1u));
                if (was_slab && borrow_active_) {
                    size_t min_off = slab_.size();
                    for (const auto& rem : active_borrows_) {
                        if (rem.from_slab && rem.ptr >= slab_.ptr()) {
                            const size_t off = static_cast<size_t>(rem.ptr - slab_.ptr());
                            if (off < min_off) min_off = off;
                        }
                    }
                    const uint32_t prev_usable = usable_slots_;
                    borrow_tail_end_ = min_off;
                    usable_slots_ = std::min(
                        capacity_slots_,
                        static_cast<uint32_t>(borrow_tail_end_ / layout_.slot_bytes));
                    if (usable_slots_ > prev_usable) {
                        free_list_.clear();
                        free_list_.reserve(usable_slots_);
                        for (uint32_t s = usable_slots_; s > 0u; --s) {
                            const uint32_t idx = s - 1u;
                            if (!slots_[idx].occupied && !slots_[idx].quarantined) {
                                free_list_.push_back(idx);
                            }
                        }
                    }
                }
                return;
            }
        }
    };

    alloc.on_end_fn = [this]() {
        if (!initialized_ || !driver_) return;
        (void)driver_->ctx_synchronize();
        // Guarantee zero leaked fallback VRAM even if caller exited via an early error path!
        for (const auto& rec : active_borrows_) {
            if (!rec.from_slab && rec.ptr != 0ULL) {
                (void)driver_->mem_free(rec.ptr);
            }
        }
        active_borrows_.clear();
        // Reclaim all borrowed tail slots & rebuild free_list cleanly (zero duplicates).
        usable_slots_    = capacity_slots_;
        borrow_tail_end_ = slab_.size();
        borrow_active_   = false;
        free_list_.clear();
        free_list_.reserve(capacity_slots_);
        for (uint32_t s = capacity_slots_; s > 0u; --s) {
            const uint32_t idx = s - 1u;
            if (!slots_[idx].occupied && !slots_[idx].quarantined) {
                free_list_.push_back(idx);
            }
        }
    };

    return alloc;
}

ExpertCacheStats ExpertLruCache::stats() const noexcept {
    ExpertCacheStats s{};
    s.hits              = hits_;
    s.misses            = misses_;
    s.evictions         = evictions_;
    s.transient_borrows = transient_borrows_;
    s.resident_count    = resident_count_;
    s.capacity_slots    = capacity_slots_;
    s.usable_slots      = usable_slots_;
    return s;
}

uint32_t ExpertLruCache::min_victim_freq() const noexcept {
    if (!initialized_) return 0u;
    for (uint32_t b = 0u; b < kNumFreqBuckets; ++b) {
        uint32_t scanned = 0u;
        for (uint32_t cur = freq_tails_[b]; cur != kInvalidSlot && scanned < 32u;
             cur = slots_[cur].freq_prev, ++scanned) {
            if (cur >= usable_slots_ || !slots_[cur].occupied) continue;
            if (slots_[cur].last_epoch >= current_epoch_) continue;
            return slots_[cur].freq;
        }
    }
    return 0u;
}

void ExpertLruCache::reset_stats() noexcept {
    hits_              = 0ULL;
    misses_            = 0ULL;
    evictions_         = 0ULL;
    transient_borrows_ = 0ULL;
}

void ExpertLruCache::copy_resident_mask(std::vector<uint8_t>& out_mask) const {
    const size_t total = static_cast<size_t>(num_layers_) * experts_per_layer_;
    out_mask.assign(total, 0u);
    if (!initialized_) return;
    for (size_t fi = 0u; fi < total && fi < expert_to_slot_.size(); ++fi) {
        const uint32_t s = expert_to_slot_[fi];
        if (s != kInvalidSlot && s < usable_slots_ && slots_[s].occupied) {
            out_mask[fi] = 1u;
        }
    }
}

} // namespace orbiq::runtime
