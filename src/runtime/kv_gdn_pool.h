#ifndef ORBIQ_RUNTIME_KV_GDN_POOL_H
#define ORBIQ_RUNTIME_KV_GDN_POOL_H

#include "backend/cuda/codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "orbiq/engine.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace orbiq::runtime {

// Configuration for paged FP16 KV cache (10 full-attn layers) + per-slot FP16 DeltaNet
// recurrent state and FP32 causal conv1d ring buffers (30 linear-attention layers).
// Exact memory layout matches `cuda/ops_attention.cu` and `cuda/ops_deltanet.cu`:
//   - `kv_pages[layer]`: [num_pages, 2 (K=0,V=1), n_kv, page_size, head_dim] FP16 (u16)
//   - `gdn_ssm[layer]`:  [max_batch_size, n_v, gdn_head_dim, gdn_head_dim] FP16 (u16)
//   - `gdn_conv[layer]`: [max_batch_size, gdn_conv_dim, conv_hist=3] FP32
struct KvGdnPoolConfig {
    uint32_t max_batch_size      = 1u;
    uint32_t max_seq_len         = 2048u;
    uint32_t page_size           = 16u;
    uint32_t total_kv_pages      = 0u;    // 0 => auto = max_batch_size * ceil(max_seq_len / page_size)
    uint32_t num_kv_layers       = 10u;
    uint32_t num_kv_heads        = 2u;
    uint32_t kv_head_dim         = 256u;
    uint32_t num_deltanet_layers = 30u;
    uint32_t deltanet_v_heads    = 32u;
    uint32_t deltanet_head_dim   = 128u;
    uint32_t deltanet_conv_dim   = 8192u; // 2 * 16 * 128 + 32 * 128
    uint32_t deltanet_conv_hist  = 3u;    // k - 1 for k = 4 causal conv1d
};

// Host-RAM prefix snapshot for zero-VRAM-overhead `RefPrefixCache` reuse (Task 8).
struct SlotStateSnapshot {
    uint32_t             valid_tokens        = 0u;
    uint32_t             num_pages_saved     = 0u;
    uint32_t             num_kv_layers       = 0u;
    uint32_t             num_deltanet_layers = 0u;
    uint32_t             page_size           = 0u;
    uint32_t             num_kv_heads        = 0u;
    uint32_t             kv_head_dim         = 0u;
    std::vector<uint8_t> kv_pages_raw;   // [num_kv_layers, num_pages_saved, page_bytes]
    std::vector<uint8_t> gdn_ssm_raw;    // [num_deltanet_layers, ssm_slot_bytes]
    std::vector<uint8_t> gdn_conv_raw;   // [num_deltanet_layers, conv_slot_bytes]
};

class KvGdnPool {
public:
    KvGdnPool() = default;
    ~KvGdnPool() noexcept { shutdown(); }

    KvGdnPool(const KvGdnPool&) = delete;
    KvGdnPool& operator=(const KvGdnPool&) = delete;

    static uint64_t estimate_vram_bytes(const KvGdnPoolConfig& cfg) noexcept;

    orbiq_status_t init(
        const cuda::CudaDriver& driver,
        const KvGdnPoolConfig&  cfg,
        std::string*            err_out = nullptr
    );

    void shutdown() noexcept;

    bool                   is_initialized() const noexcept { return initialized_; }
    const KvGdnPoolConfig& config() const noexcept { return cfg_; }
    uint32_t               max_pages_per_seq() const noexcept { return max_pages_per_seq_; }
    uint32_t               total_kv_pages() const noexcept { return total_pages_; }
    uint32_t               free_kv_pages() const noexcept {
        return static_cast<uint32_t>(free_pages_.size());
    }
    size_t                 total_vram_bytes() const noexcept {
        return kv_slab_.size() + gdn_ssm_slab_.size() + gdn_conv_slab_.size() +
               d_block_tables_.size() + d_seq_lens_.size();
    }

    // Per-layer device pointers for kernel dispatch
    cuda::DevicePtr kv_pages_layer(uint32_t kv_layer_idx) const noexcept;
    cuda::DevicePtr gdn_ssm_layer(uint32_t gdn_layer_idx) const noexcept;
    cuda::DevicePtr gdn_conv_layer(uint32_t gdn_layer_idx) const noexcept;
    cuda::DevicePtr gdn_ssm_slot(uint32_t gdn_layer_idx, uint32_t slot_idx) const noexcept;
    cuda::DevicePtr gdn_conv_slot(uint32_t gdn_layer_idx, uint32_t slot_idx) const noexcept;

    cuda::DevicePtr device_block_table_all() const noexcept { return d_block_tables_.ptr(); }
    cuda::DevicePtr device_block_table_slot(uint32_t slot_idx) const noexcept;
    cuda::DevicePtr device_seq_lens() const noexcept { return d_seq_lens_.ptr(); }

    // Page & slot lifecycle
    orbiq_status_t ensure_slot_pages(
        uint32_t           slot_idx,
        uint32_t           required_tokens,
        cuda::StreamHandle stream,
        std::string*       err_out = nullptr
    );

    orbiq_status_t set_slot_seq_len(
        uint32_t           slot_idx,
        uint32_t           seq_len,
        cuda::StreamHandle stream
    );

    orbiq_status_t reset_slot(uint32_t slot_idx, cuda::StreamHandle stream);
    uint32_t       slot_allocated_pages(uint32_t slot_idx) const noexcept;
    uint32_t       slot_seq_len(uint32_t slot_idx) const noexcept;

    // Prefix cache snapshot capture/restore
    orbiq_status_t capture_slot_snapshot(
        uint32_t           slot_idx,
        uint32_t           valid_tokens,
        SlotStateSnapshot& out_snap,
        cuda::StreamHandle stream,
        std::string*       err_out = nullptr
    ) const;

    orbiq_status_t restore_slot_snapshot(
        uint32_t                 slot_idx,
        const SlotStateSnapshot& snap,
        cuda::StreamHandle       stream,
        std::string*             err_out = nullptr
    );

private:
    orbiq_status_t sync_slot_block_table_async(uint32_t slot_idx, cuda::StreamHandle stream);

    const cuda::CudaDriver* driver_            = nullptr;
    bool                    initialized_       = false;
    KvGdnPoolConfig         cfg_{};
    uint32_t                max_pages_per_seq_ = 0u;
    uint32_t                total_pages_       = 0u;
    uint64_t                kv_page_bytes_     = 0ULL;
    uint64_t                kv_layer_bytes_    = 0ULL;
    uint64_t                gdn_ssm_slot_bytes_  = 0ULL;
    uint64_t                gdn_ssm_layer_bytes_ = 0ULL;
    uint64_t                gdn_conv_slot_bytes_ = 0ULL;
    uint64_t                gdn_conv_layer_bytes_= 0ULL;

    cuda::DeviceBuffer      kv_slab_;
    cuda::DeviceBuffer      gdn_ssm_slab_;
    cuda::DeviceBuffer      gdn_conv_slab_;
    cuda::DeviceBuffer      d_block_tables_; // [max_batch_size, max_pages_per_seq] int32
    cuda::DeviceBuffer      d_seq_lens_;     // [max_batch_size] int32

    std::vector<int32_t>               free_pages_;
    std::vector<std::vector<int32_t>>  slot_pages_;
    cuda::PinnedBuffer                 h_block_tables_pinned_;
    cuda::PinnedBuffer                 h_seq_lens_pinned_;
    int32_t*                           h_block_tables_ = nullptr;
    int32_t*                           h_seq_lens_     = nullptr;
};

} // namespace orbiq::runtime

#endif // ORBIQ_RUNTIME_KV_GDN_POOL_H
