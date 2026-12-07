#include "runtime/ref_prefix_cache.h"

#include <functional>
#include <utility>

namespace orbiq::runtime {

namespace {

template <typename T>
void hash_combine(size_t& seed, const T& val) noexcept {
    constexpr size_t kPhi = (sizeof(size_t) >= 8u)
        ? static_cast<size_t>(0x9e3779b97f4a7c15ULL)
        : static_cast<size_t>(0x9e3779b9U);
    seed ^= std::hash<T>{}(val) + kPhi + (seed << 6u) + (seed >> 2u);
}

} // namespace

bool RefPrefixCacheKey::operator==(const RefPrefixCacheKey& o) const noexcept {
    if (using_bytes != o.using_bytes || ref_text != o.ref_text) {
        return false;
    }
    if (using_bytes) {
        return bytes_len == o.bytes_len && bytes_sha256 == o.bytes_sha256;
    }
    return wav_path == o.wav_path &&
           wav_file_size == o.wav_file_size &&
           wav_mtime_ns == o.wav_mtime_ns;
}

size_t RefPrefixCacheKeyHash::operator()(const RefPrefixCacheKey& k) const noexcept {
    size_t h = 0u;
    hash_combine(h, k.using_bytes);
    hash_combine(h, k.ref_text);
    if (k.using_bytes) {
        hash_combine(h, k.bytes_len);
        hash_combine(h, k.bytes_sha256);
    } else {
        hash_combine(h, k.wav_path);
        hash_combine(h, k.wav_file_size);
        hash_combine(h, k.wav_mtime_ns);
    }
    return h;
}

size_t RefPrefixCacheEntry::ram_bytes() const noexcept {
    size_t bytes = 0u;
    bytes += encoded_ref.text.size();
    bytes += encoded_ref.codes_row_major.size() * sizeof(int32_t);
    bytes += snapshot.kv_pages_raw.size();
    bytes += snapshot.gdn_ssm_raw.size();
    bytes += snapshot.gdn_conv_raw.size();
    bytes += last_prefix_h_final.size() * sizeof(float);
    return bytes;
}

RefPrefixCache::RefPrefixCache(RefPrefixCacheConfig cfg) : cfg_(cfg) {}

RefPrefixCache::RefPrefixCache(size_t max_entries, size_t max_ram_bytes)
    : cfg_(RefPrefixCacheConfig{max_entries, max_ram_bytes}) {}

void RefPrefixCache::configure(const RefPrefixCacheConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    if (cfg_.max_entries == 0u) {
        lru_list_.clear();
        index_.clear();
        total_ram_bytes_ = 0u;
        return;
    }
    evict_to_limits_locked();
}

bool RefPrefixCache::lookup(const RefPrefixCacheKey& key, RefPrefixCacheEntry& out_entry) {
    return lookup(key, &out_entry);
}

bool RefPrefixCache::lookup(const RefPrefixCacheKey& key, RefPrefixCacheEntry* out_entry) {
    std::lock_guard<std::mutex> lk(mu_);
    if (cfg_.max_entries == 0u) {
        ++misses_;
        return false;
    }
    const auto it = index_.find(key);
    if (it == index_.end()) {
        ++misses_;
        return false;
    }
    lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
    if (out_entry) {
        *out_entry = it->second->entry;
    }
    ++hits_;
    return true;
}

void RefPrefixCache::put(const RefPrefixCacheKey& key, RefPrefixCacheEntry entry) {
    std::lock_guard<std::mutex> lk(mu_);
    if (cfg_.max_entries == 0u) {
        return;
    }

    const size_t entry_bytes = entry.ram_bytes();
    const auto existing = index_.find(key);

    // Reject entries that individually exceed the host-RAM cap without evicting valid neighbors.
    if (cfg_.max_ram_bytes > 0u && entry_bytes > cfg_.max_ram_bytes) {
        if (existing != index_.end()) {
            total_ram_bytes_ -= existing->second->bytes;
            lru_list_.erase(existing->second);
            index_.erase(existing);
        }
        return;
    }

    if (existing != index_.end()) {
        total_ram_bytes_ -= existing->second->bytes;
        existing->second->entry = std::move(entry);
        existing->second->bytes = entry_bytes;
        total_ram_bytes_ += entry_bytes;
        lru_list_.splice(lru_list_.begin(), lru_list_, existing->second);
        evict_to_limits_locked();
        return;
    }

    lru_list_.push_front(Node{key, std::move(entry), entry_bytes});
    try {
        index_.emplace(lru_list_.front().key, lru_list_.begin());
    } catch (...) {
        lru_list_.pop_front();
        throw;
    }
    total_ram_bytes_ += entry_bytes;
    evict_to_limits_locked();
}

void RefPrefixCache::evict_to_limits_locked() noexcept {
    while (!lru_list_.empty() &&
           (lru_list_.size() > cfg_.max_entries ||
            (cfg_.max_ram_bytes > 0u && total_ram_bytes_ > cfg_.max_ram_bytes))) {
        const Node& victim = lru_list_.back();
        total_ram_bytes_ -= victim.bytes;
        index_.erase(victim.key);
        lru_list_.pop_back();
        ++evictions_;
    }
}

void RefPrefixCache::invalidate_all() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    lru_list_.clear();
    index_.clear();
    total_ram_bytes_ = 0u;
}

void RefPrefixCache::reset_stats() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    hits_      = 0ULL;
    misses_    = 0ULL;
    evictions_ = 0ULL;
}

size_t RefPrefixCache::size() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_list_.size();
}

size_t RefPrefixCache::ram_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return total_ram_bytes_;
}

size_t RefPrefixCache::max_entries() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_.max_entries;
}

size_t RefPrefixCache::max_ram_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_.max_ram_bytes;
}

uint64_t RefPrefixCache::hits() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return hits_;
}

uint64_t RefPrefixCache::misses() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return misses_;
}

uint64_t RefPrefixCache::evictions() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return evictions_;
}

} // namespace orbiq::runtime
