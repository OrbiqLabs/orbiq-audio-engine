#include "runtime/kv_gdn_pool.h"

#include <algorithm>
#include <cstring>

namespace orbiq::runtime {

uint64_t KvGdnPool::estimate_vram_bytes(const KvGdnPoolConfig& cfg) noexcept {
    if (cfg.max_batch_size == 0u || cfg.page_size == 0u) return 0ULL;
    const uint32_t max_pages_seq = (cfg.max_seq_len + cfg.page_size - 1u) / cfg.page_size;
    const uint32_t total_pages = (cfg.total_kv_pages > 0u)
        ? cfg.total_kv_pages
        : (cfg.max_batch_size * max_pages_seq);

    // Paged FP16 KV: [num_pages, 2, n_kv, page_size, kv_head_dim] u16
    const uint64_t page_bytes =
        2ULL * cfg.num_kv_heads * cfg.page_size * cfg.kv_head_dim * sizeof(uint16_t);
    const uint64_t kv_bytes = static_cast<uint64_t>(cfg.num_kv_layers) * total_pages * page_bytes;

    // FP16 DeltaNet recurrent state: [max_batch_size, n_v, dh, dh] u16
    const uint64_t ssm_slot =
        static_cast<uint64_t>(cfg.deltanet_v_heads) * cfg.deltanet_head_dim *
        cfg.deltanet_head_dim * sizeof(uint16_t);
    const uint64_t ssm_bytes =
        static_cast<uint64_t>(cfg.num_deltanet_layers) * cfg.max_batch_size * ssm_slot;

    // FP32 DeltaNet conv1d state: [max_batch_size, conv_dim, conv_hist] f32
    const uint64_t conv_slot =
        static_cast<uint64_t>(cfg.deltanet_conv_dim) * cfg.deltanet_conv_hist * sizeof(float);
    const uint64_t conv_bytes =
        static_cast<uint64_t>(cfg.num_deltanet_layers) * cfg.max_batch_size * conv_slot;

    const uint64_t meta_bytes =
        static_cast<uint64_t>(cfg.max_batch_size) * max_pages_seq * sizeof(int32_t) +
        static_cast<uint64_t>(cfg.max_batch_size) * sizeof(int32_t);

    return kv_bytes + ssm_bytes + conv_bytes + meta_bytes;
}

orbiq_status_t KvGdnPool::init(
    const cuda::CudaDriver& driver,
    const KvGdnPoolConfig&  cfg,
    std::string*            err_out
) {
    shutdown();
    if (!driver.is_open() || cfg.max_batch_size == 0u || cfg.max_seq_len == 0u ||
        cfg.page_size == 0u) {
        if (err_out) *err_out = "KvGdnPool::init invalid arguments";
        return ORBIQ_ERR_INVALID_ARG;
    }

    driver_            = &driver;
    cfg_               = cfg;
    max_pages_per_seq_ = (cfg.max_seq_len + cfg.page_size - 1u) / cfg.page_size;
    total_pages_       = (cfg.total_kv_pages > 0u)
        ? cfg.total_kv_pages
        : (cfg.max_batch_size * max_pages_per_seq_);

    kv_page_bytes_  = 2ULL * cfg.num_kv_heads * cfg.page_size * cfg.kv_head_dim * sizeof(uint16_t);
    kv_layer_bytes_ = static_cast<uint64_t>(total_pages_) * kv_page_bytes_;

    gdn_ssm_slot_bytes_ =
        static_cast<uint64_t>(cfg.deltanet_v_heads) * cfg.deltanet_head_dim *
        cfg.deltanet_head_dim * sizeof(uint16_t);
    gdn_ssm_layer_bytes_ = static_cast<uint64_t>(cfg.max_batch_size) * gdn_ssm_slot_bytes_;

    gdn_conv_slot_bytes_ =
        static_cast<uint64_t>(cfg.deltanet_conv_dim) * cfg.deltanet_conv_hist * sizeof(float);
    gdn_conv_layer_bytes_ = static_cast<uint64_t>(cfg.max_batch_size) * gdn_conv_slot_bytes_;

    orbiq_status_t st = ORBIQ_OK;
    if (cfg.num_kv_layers > 0u && kv_layer_bytes_ > 0ULL) {
        st = kv_slab_.allocate(driver, static_cast<size_t>(cfg.num_kv_layers * kv_layer_bytes_));
        if (st != ORBIQ_OK) {
            if (err_out) *err_out = "KvGdnPool: failed allocating paged KV slab";
            shutdown();
            return st;
        }
        st = kv_slab_.zero(nullptr);
        if (st != ORBIQ_OK) { shutdown(); return st; }
    }

    if (cfg.num_deltanet_layers > 0u && gdn_ssm_layer_bytes_ > 0ULL) {
        st = gdn_ssm_slab_.allocate(
            driver, static_cast<size_t>(cfg.num_deltanet_layers * gdn_ssm_layer_bytes_));
        if (st != ORBIQ_OK) {
            if (err_out) *err_out = "KvGdnPool: failed allocating DeltaNet SSM slab";
            shutdown();
            return st;
        }
        st = gdn_ssm_slab_.zero(nullptr);
        if (st != ORBIQ_OK) { shutdown(); return st; }
    }

    if (cfg.num_deltanet_layers > 0u && gdn_conv_layer_bytes_ > 0ULL) {
        st = gdn_conv_slab_.allocate(
            driver, static_cast<size_t>(cfg.num_deltanet_layers * gdn_conv_layer_bytes_));
        if (st != ORBIQ_OK) {
            if (err_out) *err_out = "KvGdnPool: failed allocating DeltaNet conv slab";
            shutdown();
            return st;
        }
        st = gdn_conv_slab_.zero(nullptr);
        if (st != ORBIQ_OK) { shutdown(); return st; }
    }

    const size_t bt_count = static_cast<size_t>(cfg.max_batch_size) * max_pages_per_seq_;
    const size_t bt_bytes = bt_count * sizeof(int32_t);
    const size_t sl_bytes = static_cast<size_t>(cfg.max_batch_size) * sizeof(int32_t);
    st = d_block_tables_.allocate(driver, bt_bytes);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "KvGdnPool: failed allocating device block table";
        shutdown();
        return st;
    }
    st = d_seq_lens_.allocate(driver, sl_bytes);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "KvGdnPool: failed allocating device seq_lens";
        shutdown();
        return st;
    }

    st = h_block_tables_pinned_.allocate(driver, bt_bytes, cuda::kCuMemHostAllocPortable);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "KvGdnPool: failed allocating pinned host block table";
        shutdown();
        return st;
    }
    st = h_seq_lens_pinned_.allocate(driver, sl_bytes, cuda::kCuMemHostAllocPortable);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "KvGdnPool: failed allocating pinned host seq_lens";
        shutdown();
        return st;
    }
    h_block_tables_ = static_cast<int32_t*>(h_block_tables_pinned_.host_ptr());
    h_seq_lens_     = static_cast<int32_t*>(h_seq_lens_pinned_.host_ptr());
    std::fill_n(h_block_tables_, bt_count, -1);
    std::fill_n(h_seq_lens_, cfg.max_batch_size, 0);
    slot_pages_.assign(cfg.max_batch_size, {});

    free_pages_.clear();
    free_pages_.reserve(total_pages_);
    for (uint32_t p = total_pages_; p > 0u; --p) {
        free_pages_.push_back(static_cast<int32_t>(p - 1u));
    }

    st = d_block_tables_.copy_from_host(h_block_tables_, d_block_tables_.size());
    if (st != ORBIQ_OK) { shutdown(); return st; }
    st = d_seq_lens_.copy_from_host(h_seq_lens_, d_seq_lens_.size());
    if (st != ORBIQ_OK) { shutdown(); return st; }

    initialized_ = true;
    return ORBIQ_OK;
}

void KvGdnPool::shutdown() noexcept {
    d_seq_lens_.free();
    d_block_tables_.free();
    gdn_conv_slab_.free();
    gdn_ssm_slab_.free();
    kv_slab_.free();
    free_pages_.clear();
    slot_pages_.clear();
    h_block_tables_ = nullptr;
    h_seq_lens_     = nullptr;
    h_block_tables_pinned_.free();
    h_seq_lens_pinned_.free();
    driver_            = nullptr;
    initialized_       = false;
    max_pages_per_seq_ = 0u;
    total_pages_       = 0u;
}

cuda::DevicePtr KvGdnPool::kv_pages_layer(uint32_t kv_layer_idx) const noexcept {
    if (!initialized_ || kv_layer_idx >= cfg_.num_kv_layers || kv_slab_.empty()) return 0ULL;
    return kv_slab_.ptr() + static_cast<uint64_t>(kv_layer_idx) * kv_layer_bytes_;
}

cuda::DevicePtr KvGdnPool::gdn_ssm_layer(uint32_t gdn_layer_idx) const noexcept {
    if (!initialized_ || gdn_layer_idx >= cfg_.num_deltanet_layers || gdn_ssm_slab_.empty()) {
        return 0ULL;
    }
    return gdn_ssm_slab_.ptr() + static_cast<uint64_t>(gdn_layer_idx) * gdn_ssm_layer_bytes_;
}

cuda::DevicePtr KvGdnPool::gdn_conv_layer(uint32_t gdn_layer_idx) const noexcept {
    if (!initialized_ || gdn_layer_idx >= cfg_.num_deltanet_layers || gdn_conv_slab_.empty()) {
        return 0ULL;
    }
    return gdn_conv_slab_.ptr() + static_cast<uint64_t>(gdn_layer_idx) * gdn_conv_layer_bytes_;
}

cuda::DevicePtr KvGdnPool::gdn_ssm_slot(uint32_t gdn_layer_idx, uint32_t slot_idx) const noexcept {
    if (!initialized_ || slot_idx >= cfg_.max_batch_size) return 0ULL;
    const cuda::DevicePtr base = gdn_ssm_layer(gdn_layer_idx);
    return (base != 0ULL) ? (base + static_cast<uint64_t>(slot_idx) * gdn_ssm_slot_bytes_) : 0ULL;
}

cuda::DevicePtr KvGdnPool::gdn_conv_slot(uint32_t gdn_layer_idx, uint32_t slot_idx) const noexcept {
    if (!initialized_ || slot_idx >= cfg_.max_batch_size) return 0ULL;
    const cuda::DevicePtr base = gdn_conv_layer(gdn_layer_idx);
    return (base != 0ULL) ? (base + static_cast<uint64_t>(slot_idx) * gdn_conv_slot_bytes_) : 0ULL;
}

cuda::DevicePtr KvGdnPool::device_block_table_slot(uint32_t slot_idx) const noexcept {
    if (!initialized_ || slot_idx >= cfg_.max_batch_size) return 0ULL;
    return d_block_tables_.ptr() +
           static_cast<uint64_t>(slot_idx) * max_pages_per_seq_ * sizeof(int32_t);
}

orbiq_status_t KvGdnPool::sync_slot_block_table_async(
    uint32_t           slot_idx,
    cuda::StreamHandle stream
) {
    const size_t off_elems = static_cast<size_t>(slot_idx) * max_pages_per_seq_;
    const size_t bytes     = static_cast<size_t>(max_pages_per_seq_) * sizeof(int32_t);
    const cuda::DevicePtr dst = device_block_table_slot(slot_idx);
    return stream
        ? driver_->memcpy_htod_async(dst, h_block_tables_ + off_elems, bytes, stream)
        : driver_->memcpy_htod(dst, h_block_tables_ + off_elems, bytes);
}

orbiq_status_t KvGdnPool::ensure_slot_pages(
    uint32_t           slot_idx,
    uint32_t           required_tokens,
    cuda::StreamHandle stream,
    std::string*       err_out
) {
    if (!initialized_ || slot_idx >= cfg_.max_batch_size) {
        if (err_out) *err_out = "KvGdnPool::ensure_slot_pages invalid slot";
        return ORBIQ_ERR_INVALID_ARG;
    }
    const uint64_t need_pages64 =
        (static_cast<uint64_t>(required_tokens) + cfg_.page_size - 1ULL) / cfg_.page_size;
    if (need_pages64 > max_pages_per_seq_) {
        if (err_out) *err_out = "KvGdnPool: required_tokens exceeds max_seq_len";
        return ORBIQ_ERR_INVALID_ARG;
    }
    const uint32_t need_pages = static_cast<uint32_t>(need_pages64);
    auto& pages = slot_pages_[slot_idx];
    if (pages.size() >= need_pages) return ORBIQ_OK;

    const size_t old_count = pages.size();
    const size_t add_count = need_pages - old_count;
    if (free_pages_.size() < add_count) {
        if (err_out) *err_out = "KvGdnPool: out of free KV pages";
        return ORBIQ_ERR_OOM;
    }

    const size_t row_off = static_cast<size_t>(slot_idx) * max_pages_per_seq_;
    for (size_t i = 0u; i < add_count; ++i) {
        const int32_t pid = free_pages_.back();
        free_pages_.pop_back();
        const size_t logical = pages.size();
        pages.push_back(pid);
        h_block_tables_[row_off + logical] = pid;
    }
    const orbiq_status_t st = sync_slot_block_table_async(slot_idx, stream);
    if (st != ORBIQ_OK) {
        // Atomic rollback on H2D error so no KV pages are leaked.
        while (pages.size() > old_count) {
            const size_t logical = pages.size() - 1u;
            const int32_t pid = pages.back();
            pages.pop_back();
            h_block_tables_[row_off + logical] = -1;
            free_pages_.push_back(pid);
        }
        return st;
    }
    return ORBIQ_OK;
}

orbiq_status_t KvGdnPool::set_slot_seq_len(
    uint32_t           slot_idx,
    uint32_t           seq_len,
    cuda::StreamHandle stream
) {
    if (!initialized_ || slot_idx >= cfg_.max_batch_size) return ORBIQ_ERR_INVALID_ARG;
    h_seq_lens_[slot_idx] = static_cast<int32_t>(seq_len);
    const cuda::DevicePtr dst = d_seq_lens_.ptr() + static_cast<uint64_t>(slot_idx) * sizeof(int32_t);
    return stream
        ? driver_->memcpy_htod_async(dst, &h_seq_lens_[slot_idx], sizeof(int32_t), stream)
        : driver_->memcpy_htod(dst, &h_seq_lens_[slot_idx], sizeof(int32_t));
}

orbiq_status_t KvGdnPool::reset_slot(uint32_t slot_idx, cuda::StreamHandle stream) {
    if (!initialized_ || slot_idx >= cfg_.max_batch_size) return ORBIQ_ERR_INVALID_ARG;

    // Return all allocated KV pages for this slot back to the free list.
    auto& pages = slot_pages_[slot_idx];
    for (int32_t pid : pages) {
        free_pages_.push_back(pid);
    }
    pages.clear();

    const size_t row_off = static_cast<size_t>(slot_idx) * max_pages_per_seq_;
    std::fill_n(h_block_tables_ + row_off, max_pages_per_seq_, -1);
    orbiq_status_t st = sync_slot_block_table_async(slot_idx, stream);
    if (st != ORBIQ_OK) return st;

    st = set_slot_seq_len(slot_idx, 0u, stream);
    if (st != ORBIQ_OK) return st;

    // Zero per-slot DeltaNet SSM + conv1d states across all linear-attention layers.
    for (uint32_t L = 0u; L < cfg_.num_deltanet_layers; ++L) {
        const cuda::DevicePtr ssm_p = gdn_ssm_slot(L, slot_idx);
        if (ssm_p != 0ULL && gdn_ssm_slot_bytes_ > 0ULL) {
            st = stream
                ? driver_->memset_d8_async(ssm_p, 0u, static_cast<size_t>(gdn_ssm_slot_bytes_), stream)
                : driver_->memset_d8(ssm_p, 0u, static_cast<size_t>(gdn_ssm_slot_bytes_));
            if (st != ORBIQ_OK) return st;
        }
        const cuda::DevicePtr conv_p = gdn_conv_slot(L, slot_idx);
        if (conv_p != 0ULL && gdn_conv_slot_bytes_ > 0ULL) {
            st = stream
                ? driver_->memset_d8_async(conv_p, 0u, static_cast<size_t>(gdn_conv_slot_bytes_), stream)
                : driver_->memset_d8(conv_p, 0u, static_cast<size_t>(gdn_conv_slot_bytes_));
            if (st != ORBIQ_OK) return st;
        }
    }
    return ORBIQ_OK;
}

uint32_t KvGdnPool::slot_allocated_pages(uint32_t slot_idx) const noexcept {
    if (!initialized_ || slot_idx >= cfg_.max_batch_size) return 0u;
    return static_cast<uint32_t>(slot_pages_[slot_idx].size());
}

uint32_t KvGdnPool::slot_seq_len(uint32_t slot_idx) const noexcept {
    if (!initialized_ || slot_idx >= cfg_.max_batch_size) return 0u;
    return static_cast<uint32_t>(std::max(0, h_seq_lens_[slot_idx]));
}

orbiq_status_t KvGdnPool::capture_slot_snapshot(
    uint32_t           slot_idx,
    uint32_t           valid_tokens,
    SlotStateSnapshot& out_snap,
    cuda::StreamHandle stream,
    std::string*       err_out
) const {
    out_snap = SlotStateSnapshot{};
    if (!initialized_ || slot_idx >= cfg_.max_batch_size) {
        if (err_out) *err_out = "KvGdnPool::capture_slot_snapshot invalid slot";
        return ORBIQ_ERR_INVALID_ARG;
    }

    const uint64_t pages_needed64 =
        (static_cast<uint64_t>(valid_tokens) + cfg_.page_size - 1ULL) / cfg_.page_size;
    if (pages_needed64 > slot_pages_[slot_idx].size()) {
        if (err_out) *err_out = "KvGdnPool: valid_tokens exceeds slot allocated KV pages";
        return ORBIQ_ERR_INVALID_ARG;
    }
    const uint32_t pages_needed = static_cast<uint32_t>(pages_needed64);

    out_snap.valid_tokens        = valid_tokens;
    out_snap.num_pages_saved     = pages_needed;
    out_snap.num_kv_layers       = cfg_.num_kv_layers;
    out_snap.num_deltanet_layers = cfg_.num_deltanet_layers;
    out_snap.page_size           = cfg_.page_size;
    out_snap.num_kv_heads        = cfg_.num_kv_heads;
    out_snap.kv_head_dim         = cfg_.kv_head_dim;

    if (cfg_.num_kv_layers > 0u && pages_needed > 0u) {
        const uint64_t total_kv_bytes =
            static_cast<uint64_t>(cfg_.num_kv_layers) * pages_needed * kv_page_bytes_;
        out_snap.kv_pages_raw.resize(static_cast<size_t>(total_kv_bytes));
        uint64_t dst_off = 0ULL;
        for (uint32_t L = 0u; L < cfg_.num_kv_layers; ++L) {
            const cuda::DevicePtr layer_base = kv_pages_layer(L);
            for (uint32_t lp = 0u; lp < pages_needed; ++lp) {
                const int32_t phys = slot_pages_[slot_idx][lp];
                const cuda::DevicePtr src = layer_base + static_cast<uint64_t>(phys) * kv_page_bytes_;
                const orbiq_status_t st = stream
                    ? driver_->memcpy_dtoh_async(
                          out_snap.kv_pages_raw.data() + dst_off, src,
                          static_cast<size_t>(kv_page_bytes_), stream)
                    : driver_->memcpy_dtoh(
                          out_snap.kv_pages_raw.data() + dst_off, src,
                          static_cast<size_t>(kv_page_bytes_));
                if (st != ORBIQ_OK) return st;
                dst_off += kv_page_bytes_;
            }
        }
    }

    if (cfg_.num_deltanet_layers > 0u) {
        out_snap.gdn_ssm_raw.resize(static_cast<size_t>(
            static_cast<uint64_t>(cfg_.num_deltanet_layers) * gdn_ssm_slot_bytes_));
        out_snap.gdn_conv_raw.resize(static_cast<size_t>(
            static_cast<uint64_t>(cfg_.num_deltanet_layers) * gdn_conv_slot_bytes_));
        for (uint32_t L = 0u; L < cfg_.num_deltanet_layers; ++L) {
            const uint64_t ssm_off  = static_cast<uint64_t>(L) * gdn_ssm_slot_bytes_;
            const uint64_t conv_off = static_cast<uint64_t>(L) * gdn_conv_slot_bytes_;
            const orbiq_status_t s1 = stream
                ? driver_->memcpy_dtoh_async(
                      out_snap.gdn_ssm_raw.data() + ssm_off,
                      gdn_ssm_slot(L, slot_idx), static_cast<size_t>(gdn_ssm_slot_bytes_), stream)
                : driver_->memcpy_dtoh(
                      out_snap.gdn_ssm_raw.data() + ssm_off,
                      gdn_ssm_slot(L, slot_idx), static_cast<size_t>(gdn_ssm_slot_bytes_));
            if (s1 != ORBIQ_OK) return s1;

            const orbiq_status_t s2 = stream
                ? driver_->memcpy_dtoh_async(
                      out_snap.gdn_conv_raw.data() + conv_off,
                      gdn_conv_slot(L, slot_idx), static_cast<size_t>(gdn_conv_slot_bytes_), stream)
                : driver_->memcpy_dtoh(
                      out_snap.gdn_conv_raw.data() + conv_off,
                      gdn_conv_slot(L, slot_idx), static_cast<size_t>(gdn_conv_slot_bytes_));
            if (s2 != ORBIQ_OK) return s2;
        }
    }

    return stream ? driver_->stream_synchronize(stream) : ORBIQ_OK;
}

orbiq_status_t KvGdnPool::restore_slot_snapshot(
    uint32_t                 slot_idx,
    const SlotStateSnapshot& snap,
    cuda::StreamHandle       stream,
    std::string*             err_out
) {
    if (!initialized_ || slot_idx >= cfg_.max_batch_size ||
        snap.num_kv_layers != cfg_.num_kv_layers ||
        snap.num_deltanet_layers != cfg_.num_deltanet_layers ||
        snap.page_size != cfg_.page_size ||
        snap.num_kv_heads != cfg_.num_kv_heads ||
        snap.kv_head_dim != cfg_.kv_head_dim) {
        if (err_out) *err_out = "KvGdnPool::restore_slot_snapshot mismatched config or slot";
        return ORBIQ_ERR_INVALID_ARG;
    }

    const uint64_t expected_pages64 =
        (static_cast<uint64_t>(snap.valid_tokens) + cfg_.page_size - 1ULL) / cfg_.page_size;
    if (expected_pages64 > max_pages_per_seq_ ||
        static_cast<uint64_t>(snap.num_pages_saved) != expected_pages64) {
        if (err_out) *err_out = "KvGdnPool::restore_slot_snapshot invalid num_pages_saved";
        return ORBIQ_ERR_INVALID_ARG;
    }

    if (cfg_.num_kv_layers > 0u && snap.num_pages_saved > 0u) {
        const uint64_t expected_kv =
            static_cast<uint64_t>(cfg_.num_kv_layers) * snap.num_pages_saved * kv_page_bytes_;
        if (snap.kv_pages_raw.size() != expected_kv) {
            if (err_out) *err_out = "KvGdnPool: snapshot kv_pages_raw size mismatch";
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
    }
    if (cfg_.num_deltanet_layers > 0u) {
        const uint64_t exp_ssm  = static_cast<uint64_t>(cfg_.num_deltanet_layers) * gdn_ssm_slot_bytes_;
        const uint64_t exp_conv = static_cast<uint64_t>(cfg_.num_deltanet_layers) * gdn_conv_slot_bytes_;
        if (snap.gdn_ssm_raw.size() != exp_ssm || snap.gdn_conv_raw.size() != exp_conv) {
            if (err_out) *err_out = "KvGdnPool: snapshot DeltaNet state size mismatch";
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
    }

    orbiq_status_t st = reset_slot(slot_idx, stream);
    if (st != ORBIQ_OK) return st;

    st = ensure_slot_pages(slot_idx, snap.valid_tokens, stream, err_out);
    if (st != ORBIQ_OK) return st;

    if (snap.num_pages_saved > slot_pages_[slot_idx].size()) {
        (void)reset_slot(slot_idx, stream);
        if (err_out) *err_out = "KvGdnPool: snapshot num_pages_saved exceeds allocated slot pages";
        return ORBIQ_ERR_INVALID_ARG;
    }

    st = set_slot_seq_len(slot_idx, snap.valid_tokens, stream);
    if (st != ORBIQ_OK) {
        (void)reset_slot(slot_idx, stream);
        return st;
    }

    if (cfg_.num_kv_layers > 0u && snap.num_pages_saved > 0u) {
        uint64_t src_off = 0ULL;
        for (uint32_t L = 0u; L < cfg_.num_kv_layers; ++L) {
            const cuda::DevicePtr layer_base = kv_pages_layer(L);
            for (uint32_t lp = 0u; lp < snap.num_pages_saved; ++lp) {
                const int32_t phys = slot_pages_[slot_idx][lp];
                const cuda::DevicePtr dst = layer_base + static_cast<uint64_t>(phys) * kv_page_bytes_;
                st = stream
                    ? driver_->memcpy_htod_async(
                          dst, snap.kv_pages_raw.data() + src_off,
                          static_cast<size_t>(kv_page_bytes_), stream)
                    : driver_->memcpy_htod(
                          dst, snap.kv_pages_raw.data() + src_off,
                          static_cast<size_t>(kv_page_bytes_));
                if (st != ORBIQ_OK) {
                    (void)reset_slot(slot_idx, stream);
                    return st;
                }
                src_off += kv_page_bytes_;
            }
        }
    }

    if (cfg_.num_deltanet_layers > 0u) {
        for (uint32_t L = 0u; L < cfg_.num_deltanet_layers; ++L) {
            const uint64_t ssm_off  = static_cast<uint64_t>(L) * gdn_ssm_slot_bytes_;
            const uint64_t conv_off = static_cast<uint64_t>(L) * gdn_conv_slot_bytes_;
            st = stream
                ? driver_->memcpy_htod_async(
                      gdn_ssm_slot(L, slot_idx),
                      snap.gdn_ssm_raw.data() + ssm_off,
                      static_cast<size_t>(gdn_ssm_slot_bytes_), stream)
                : driver_->memcpy_htod(
                      gdn_ssm_slot(L, slot_idx),
                      snap.gdn_ssm_raw.data() + ssm_off,
                      static_cast<size_t>(gdn_ssm_slot_bytes_));
            if (st != ORBIQ_OK) {
                (void)reset_slot(slot_idx, stream);
                return st;
            }

            st = stream
                ? driver_->memcpy_htod_async(
                      gdn_conv_slot(L, slot_idx),
                      snap.gdn_conv_raw.data() + conv_off,
                      static_cast<size_t>(gdn_conv_slot_bytes_), stream)
                : driver_->memcpy_htod(
                      gdn_conv_slot(L, slot_idx),
                      snap.gdn_conv_raw.data() + conv_off,
                      static_cast<size_t>(gdn_conv_slot_bytes_));
            if (st != ORBIQ_OK) {
                (void)reset_slot(slot_idx, stream);
                return st;
            }
        }
    }

    // Synchronize stream before returning so pageable host `snap` vectors are safe to drop/mutate.
    if (stream) {
        st = driver_->stream_synchronize(stream);
        if (st != ORBIQ_OK) {
            (void)reset_slot(slot_idx, nullptr);
            return st;
        }
    }
    return ORBIQ_OK;
}

} // namespace orbiq::runtime
