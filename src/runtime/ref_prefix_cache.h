#ifndef ORBIQ_RUNTIME_REF_PREFIX_CACHE_H
#define ORBIQ_RUNTIME_REF_PREFIX_CACHE_H

#include "runtime/kv_gdn_pool.h"
#include "tokenizer/drama3_prompt.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace orbiq::runtime {

using KvGdnSlotSnapshot = SlotStateSnapshot;

// Cache key identifying a voice reference audio input + optional transcript.
// When `using_bytes == true`, identity is `(bytes_len, bytes_sha256, ref_text)`.
// When `using_bytes == false`, identity is `(wav_path, wav_file_size, wav_mtime_ns, ref_text)`.
struct RefPrefixCacheKey {
    bool        using_bytes   = false;
    std::string wav_path;
    uint64_t    wav_file_size = 0ULL;
    int64_t     wav_mtime_ns  = 0LL;
    std::string bytes_sha256;
    size_t      bytes_len     = 0u;
    std::string ref_text;

    bool operator==(const RefPrefixCacheKey& o) const noexcept;
};

struct RefPrefixCacheKeyHash {
    size_t operator()(const RefPrefixCacheKey& k) const noexcept;
};

// Cached encoded voice reference and prefilled KV/DeltaNet prefix state.
struct RefPrefixCacheEntry {
    tokenizer::Drama3Reference encoded_ref;
    uint32_t                   prefix_rows = 0u;
    KvGdnSlotSnapshot          snapshot;
    std::vector<float>         last_prefix_h_final;

    size_t ram_bytes() const noexcept;
};

struct RefPrefixCacheConfig {
    // `max_entries == 0` disables caching completely.
    size_t max_entries   = 4u;
    // `max_ram_bytes == 0` means no host-RAM cap (bounded only by `max_entries`).
    size_t max_ram_bytes = 512ULL * 1024ULL * 1024ULL;
};

// Thread-safe, bounded host-RAM LRU cache for multi-voice reference prefixes (`B > 1`).
class RefPrefixCache {
public:
    explicit RefPrefixCache(RefPrefixCacheConfig cfg = {});
    explicit RefPrefixCache(size_t max_entries, size_t max_ram_bytes = 512ULL * 1024ULL * 1024ULL);

    RefPrefixCache(const RefPrefixCache&)            = delete;
    RefPrefixCache& operator=(const RefPrefixCache&) = delete;

    void configure(const RefPrefixCacheConfig& cfg);

    // Looks up `key`; on hit, promotes entry to MRU, writes `*out_entry` (if non-null), and returns true.
    bool lookup(const RefPrefixCacheKey& key, RefPrefixCacheEntry& out_entry);
    bool lookup(const RefPrefixCacheKey& key, RefPrefixCacheEntry* out_entry);

    // Inserts or updates `key` at MRU front and evicts LRU entries until within `max_entries` & `max_ram_bytes`.
    void put(const RefPrefixCacheKey& key, RefPrefixCacheEntry entry);

    void invalidate_all() noexcept;
    void reset_stats() noexcept;

    size_t   size() const noexcept;
    size_t   ram_bytes() const noexcept;
    size_t   max_entries() const noexcept;
    size_t   max_ram_bytes() const noexcept;
    uint64_t hits() const noexcept;
    uint64_t misses() const noexcept;
    uint64_t evictions() const noexcept;

private:
    struct Node {
        RefPrefixCacheKey   key;
        RefPrefixCacheEntry entry;
        size_t              bytes = 0u;
    };

    void evict_to_limits_locked() noexcept;

    mutable std::mutex                                                  mu_;
    RefPrefixCacheConfig                                                cfg_{};
    std::list<Node>                                                     lru_list_;
    std::unordered_map<RefPrefixCacheKey, std::list<Node>::iterator,
                       RefPrefixCacheKeyHash>                           index_;
    size_t                                                              total_ram_bytes_ = 0u;
    uint64_t                                                            hits_            = 0ULL;
    uint64_t                                                            misses_          = 0ULL;
    uint64_t                                                            evictions_       = 0ULL;
};

} // namespace orbiq::runtime

#endif // ORBIQ_RUNTIME_REF_PREFIX_CACHE_H
