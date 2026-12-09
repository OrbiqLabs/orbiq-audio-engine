#include "runtime/pinned_dma.h"

#include <algorithm>
#include <cstring>
#include <thread>

namespace orbiq::runtime {
namespace {

uint64_t align_up_256(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

bool is_q2_codec(omoe_codec_id_t c) noexcept {
    return c == OMOE_CODEC_Q2_IHT_F12;
}

size_t compute_tiled_w_bytes(omoe_codec_id_t codec, uint32_t M, uint32_t K, size_t raw_bytes) noexcept {
    if (codec == OMOE_CODEC_RAW || M == 0u || K == 0u) return raw_bytes;
    const size_t mt_cnt = (static_cast<size_t>(M) + 31u) >> 5u;
    const size_t n_b256 = static_cast<size_t>(K) >> 8u;
    if (is_q2_codec(codec)) {
        return mt_cnt * n_b256 * 128u * 16u; // [mt_cnt, n_b256, 4, 32] uint4
    }
    if (codec == OMOE_CODEC_Q4_KWT_L16) {
        return mt_cnt * n_b256 * 256u * 16u; // [mt_cnt, n_b256, 8, 32] uint4
    }
    return raw_bytes;
}

size_t compute_tiled_s_bytes(omoe_codec_id_t codec, uint32_t M, uint32_t K, size_t raw_bytes) noexcept {
    if (raw_bytes == 0u || codec == OMOE_CODEC_RAW || M == 0u) return raw_bytes;
    const size_t mt_cnt = (static_cast<size_t>(M) + 31u) >> 5u;
    if (is_q2_codec(codec)) {
        return mt_cnt * 32u * sizeof(uint16_t); // zero-padded [mt_cnt * 32] fp16
    }
    if (codec == OMOE_CODEC_Q4_KWT_L16 && K > 0u) {
        const size_t n_b256 = static_cast<size_t>(K) >> 8u;
        return mt_cnt * n_b256 * 32u * sizeof(uint16_t); // [mt_cnt, n_b256, 32] fp16
    }
    return raw_bytes;
}

// Exact bit-for-bit CPU counterparts of `cuda/repack.cu` (`repack_q2_tiles_u32`,
// `repack_q4_tiles_u32`, `repack_q4_scales_u16`) with zero-padded tail rows `row >= M`.
// Uses `std::memcpy` for strict-aliasing and alignment safety on any source buffer.
void cpu_repack_q2_tiles(const uint8_t* src, uint8_t* dst, uint32_t M, uint32_t K) noexcept {
    const uint32_t mt_cnt  = (M + 31u) >> 5u;
    const uint32_t n_b256  = K >> 8u;
    const size_t   row_str = static_cast<size_t>(K >> 2u); // K/4 bytes per row
    std::memset(dst, 0, static_cast<size_t>(mt_cnt) * n_b256 * 128u * 16u);
    for (uint32_t mt = 0u; mt < mt_cnt; ++mt) {
        for (uint32_t b = 0u; b < n_b256; ++b) {
            const size_t tile_idx = static_cast<size_t>(mt) * n_b256 + b;
            for (uint32_t q = 0u; q < 4u; ++q) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t row = mt * 32u + lane;
                    if (row >= M) continue;
                    const size_t s_off = static_cast<size_t>(row) * row_str +
                                         (static_cast<size_t>(b) << 6u) +
                                         (static_cast<size_t>(q) << 4u);
                    const size_t d_off = (tile_idx * 128u + q * 32u + lane) * 16u;
                    std::memcpy(dst + d_off, src + s_off, 16u);
                }
            }
        }
    }
}

void cpu_repack_q4_tiles(const uint8_t* src, uint8_t* dst, uint32_t M, uint32_t K) noexcept {
    const uint32_t mt_cnt  = (M + 31u) >> 5u;
    const uint32_t n_b256  = K >> 8u;
    const size_t   row_str = static_cast<size_t>(K >> 1u); // K/2 bytes per row
    std::memset(dst, 0, static_cast<size_t>(mt_cnt) * n_b256 * 256u * 16u);
    for (uint32_t mt = 0u; mt < mt_cnt; ++mt) {
        for (uint32_t b = 0u; b < n_b256; ++b) {
            const size_t tile_idx = static_cast<size_t>(mt) * n_b256 + b;
            for (uint32_t c = 0u; c < 8u; ++c) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t row = mt * 32u + lane;
                    if (row >= M) continue;
                    const size_t s_off = static_cast<size_t>(row) * row_str +
                                         (static_cast<size_t>(b) << 7u) +
                                         (static_cast<size_t>(c) << 4u);
                    const size_t d_off = (tile_idx * 256u + c * 32u + lane) * 16u;
                    std::memcpy(dst + d_off, src + s_off, 16u);
                }
            }
        }
    }
}

void cpu_repack_q4_scales(const uint8_t* src, uint8_t* dst, uint32_t M, uint32_t K) noexcept {
    const uint32_t mt_cnt = (M + 31u) >> 5u;
    const uint32_t n_b256 = K >> 8u;
    std::memset(dst, 0, static_cast<size_t>(mt_cnt) * n_b256 * 32u * sizeof(uint16_t));
    for (uint32_t mt = 0u; mt < mt_cnt; ++mt) {
        for (uint32_t b = 0u; b < n_b256; ++b) {
            const size_t ti = static_cast<size_t>(mt) * n_b256 + b;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t row = mt * 32u + lane;
                if (row >= M) continue;
                const size_t s_off = (static_cast<size_t>(row) * n_b256 + b) * sizeof(uint16_t);
                const size_t d_off = (ti * 32u + lane) * sizeof(uint16_t);
                std::memcpy(dst + d_off, src + s_off, sizeof(uint16_t));
            }
        }
    }
}

bool validate_raw_repack_bounds(
    omoe_codec_id_t codec,
    bool            already_tiled,
    const uint8_t*  w_ptr,
    size_t          w_bytes,
    const uint8_t*  s_ptr,
    size_t          s_bytes,
    uint32_t        M,
    uint32_t        K
) noexcept {
    if (already_tiled || codec == OMOE_CODEC_RAW) return true;
    if (w_ptr && w_bytes > 0u) {
        if (M == 0u || K == 0u || (K & 255u) != 0u) return false;
        const size_t req_w = is_q2_codec(codec)
            ? static_cast<size_t>(M) * (static_cast<size_t>(K) >> 2u)
            : (codec == OMOE_CODEC_Q4_KWT_L16
                   ? static_cast<size_t>(M) * (static_cast<size_t>(K) >> 1u)
                   : 0u);
        if (w_bytes < req_w) return false;
    }
    if (s_ptr && s_bytes > 0u && codec == OMOE_CODEC_Q4_KWT_L16) {
        if (M == 0u || K == 0u || (K & 255u) != 0u) return false;
        const size_t req_s =
            static_cast<size_t>(M) * (static_cast<size_t>(K) >> 8u) * sizeof(uint16_t);
        if (s_bytes < req_s) return false;
    }
    return true;
}

} // namespace

// =============================================================================
// PinnedExpertStore
// =============================================================================

orbiq_status_t PinnedExpertStore::init(
    uint32_t     num_layers,
    uint32_t     experts_per_layer,
    std::string* err_out
) {
    clear();
    if (num_layers == 0u || experts_per_layer == 0u) {
        if (err_out) *err_out = "PinnedExpertStore::init requires num_layers > 0 and experts_per_layer > 0";
        return ORBIQ_ERR_INVALID_ARG;
    }
    num_layers_        = num_layers;
    experts_per_layer_ = experts_per_layer;
    layer_has_moe_.assign(num_layers, 1u);
    experts_.resize(static_cast<size_t>(num_layers) * experts_per_layer);
    for (uint32_t L = 0u; L < num_layers; ++L) {
        for (uint32_t E = 0u; E < experts_per_layer; ++E) {
            auto& d = experts_[static_cast<size_t>(L) * experts_per_layer + E];
            d.layer_idx  = L;
            d.expert_idx = E;
        }
    }
    return ORBIQ_OK;
}

orbiq_status_t PinnedExpertStore::init_from_omoe(
    const format::OmoeReader& reader,
    uint32_t                  num_layers,
    uint32_t                  experts_per_layer,
    std::string*              err_out
) {
    return init_from_omoe(
        reader, num_layers, experts_per_layer, models::ExpertNamingSpec::drama3(), err_out);
}

orbiq_status_t PinnedExpertStore::init_from_omoe(
    const format::OmoeReader&       reader,
    uint32_t                        num_layers,
    uint32_t                        experts_per_layer,
    const models::ExpertNamingSpec& naming,
    std::string*                    err_out
) {
    if (!reader.is_open()) {
        if (err_out) *err_out = "PinnedExpertStore::init_from_omoe: OmoeReader not open";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (num_layers == 0u) {
        if (err_out) *err_out = "PinnedExpertStore::init_from_omoe requires num_layers > 0";
        return ORBIQ_ERR_INVALID_ARG;
    }

    bool any_moe_layer = false;
    for (uint32_t L = 0u; L < num_layers; ++L) {
        if (naming.is_moe_layer(L)) {
            any_moe_layer = true;
            break;
        }
    }

    if (experts_per_layer == 0u) {
        if (any_moe_layer) {
            if (err_out) *err_out = "PinnedExpertStore::init_from_omoe requires experts_per_layer > 0 when MoE layers exist";
            return ORBIQ_ERR_INVALID_ARG;
        }
        clear();
        num_layers_        = num_layers;
        experts_per_layer_ = 0u;
        layer_has_moe_.assign(num_layers, 0u);
        return ORBIQ_OK;
    }

    const orbiq_status_t st = init(num_layers, experts_per_layer, err_out);
    if (st != ORBIQ_OK) return st;

    for (uint32_t L = 0u; L < num_layers; ++L) {
        const bool is_moe = naming.is_moe_layer(L);
        layer_has_moe_[L] = is_moe ? 1u : 0u;
        if (!is_moe) continue; // Dense leading/intermediate layer has no routed experts.

        for (uint32_t E = 0u; E < experts_per_layer; ++E) {
            const std::string g_name = naming.format_tensor_name(L, E, naming.gate_proj_name);
            const std::string u_name = naming.format_tensor_name(L, E, naming.up_proj_name);
            const std::string d_name = naming.format_tensor_name(L, E, naming.down_proj_name);
            const auto* tg = reader.find_tensor(g_name);
            const auto* tu = reader.find_tensor(u_name);
            const auto* td = reader.find_tensor(d_name);
            if (!tg || !tu || !td) {
                if (err_out) {
                    *err_out = "PinnedExpertStore: missing routed expert tensors for " +
                               naming.format_prefix(L, E) + " (" +
                               g_name + ", " + u_name + ", " + d_name + ")";
                }
                clear();
                return ORBIQ_ERR_NOT_FOUND;
            }
            ExpertHostDesc d{};
            d.layer_idx  = L;
            d.expert_idx = E;
            d.codec_id   = tg->codec_id;
            if (tg->orig_shape.size() >= 2u) {
                d.m_inter  = static_cast<uint32_t>(tg->orig_shape[0]);
                d.k_hidden = static_cast<uint32_t>(tg->orig_shape[1]);
            } else if (tg->shape.size() >= 2u) {
                d.m_inter  = static_cast<uint32_t>(tg->shape[0]);
                d.k_hidden = static_cast<uint32_t>(tg->shape[1]);
            }
            d.n_active = tg->metadata.zero_skip
                ? tg->metadata.n_active
                : ((tg->shape.size() >= 1u) ? static_cast<uint32_t>(tg->shape[0]) : d.m_inter);
            d.down_padded_k = tg->metadata.zero_skip
                ? tg->metadata.down_padded_k
                : ((td->shape.size() >= 2u) ? static_cast<uint32_t>(td->shape[1]) : d.m_inter);

            d.gw_ptr = tg->payload.data; d.gw_bytes = tg->payload.size;
            d.gs_ptr = tg->scales.data;  d.gs_bytes = tg->scales.size;
            d.uw_ptr = tu->payload.data; d.uw_bytes = tu->payload.size;
            d.us_ptr = tu->scales.data;  d.us_bytes = tu->scales.size;
            d.dw_ptr = td->payload.data; d.dw_bytes = td->payload.size;
            d.ds_ptr = td->scales.data;  d.ds_bytes = td->scales.size;
            experts_[static_cast<size_t>(L) * experts_per_layer + E] = d;
        }
    }
    return ORBIQ_OK;
}

orbiq_status_t PinnedExpertStore::set_expert(const ExpertHostDesc& desc) {
    if (desc.layer_idx >= num_layers_ || desc.expert_idx >= experts_per_layer_) {
        return ORBIQ_ERR_INVALID_ARG;
    }
    experts_[static_cast<size_t>(desc.layer_idx) * experts_per_layer_ + desc.expert_idx] = desc;
    return ORBIQ_OK;
}

orbiq_status_t PinnedExpertStore::materialize_pinned_uva(
    const cuda::CudaDriver& driver,
    std::string*            err_out,
    const ExpertSlotLayout* slot_layout
) {
    if (!driver.is_open() || experts_.empty()) {
        if (err_out) *err_out = "PinnedExpertStore::materialize_pinned_uva invalid state";
        return ORBIQ_ERR_INVALID_ARG;
    }

    const bool use_slot_layout = (slot_layout != nullptr && slot_layout->slot_bytes > 0ULL);
    constexpr size_t kMaxPinnedChunkBytes = 128ULL * 1024ULL * 1024ULL;
    std::vector<size_t> expert_chunk_idx(experts_.size(), 0u);
    std::vector<size_t> expert_chunk_off(experts_.size(), 0u);
    std::vector<size_t> chunk_sizes;
    size_t total_bytes = 0u;

    for (size_t idx = 0u; idx < experts_.size(); ++idx) {
        const auto& e = experts_[idx];
        if (e.is_empty_expert()) continue;
        if (!validate_raw_repack_bounds(e.codec_id, e.is_tiled, e.gw_ptr, e.gw_bytes,
                                        e.gs_ptr, e.gs_bytes, e.n_active, e.k_hidden) ||
            !validate_raw_repack_bounds(e.codec_id, e.is_tiled, e.uw_ptr, e.uw_bytes,
                                        e.us_ptr, e.us_bytes, e.n_active, e.k_hidden) ||
            !validate_raw_repack_bounds(e.codec_id, e.is_tiled, e.dw_ptr, e.dw_bytes,
                                        e.ds_ptr, e.ds_bytes, e.k_hidden, e.down_padded_k)) {
            if (err_out) *err_out = "PinnedExpertStore: malformed or truncated expert tensor dimensions for CPU repack";
            return ORBIQ_ERR_INVALID_ARG;
        }
        const size_t gw_sz = e.is_tiled ? e.gw_bytes : compute_tiled_w_bytes(e.codec_id, e.n_active, e.k_hidden, e.gw_bytes);
        const size_t gs_sz = e.is_tiled ? e.gs_bytes : compute_tiled_s_bytes(e.codec_id, e.n_active, e.k_hidden, e.gs_bytes);
        const size_t uw_sz = e.is_tiled ? e.uw_bytes : compute_tiled_w_bytes(e.codec_id, e.n_active, e.k_hidden, e.uw_bytes);
        const size_t us_sz = e.is_tiled ? e.us_bytes : compute_tiled_s_bytes(e.codec_id, e.n_active, e.k_hidden, e.us_bytes);
        const size_t dw_sz = e.is_tiled ? e.dw_bytes : compute_tiled_w_bytes(e.codec_id, e.k_hidden, e.down_padded_k, e.dw_bytes);
        const size_t ds_sz = e.is_tiled ? e.ds_bytes : compute_tiled_s_bytes(e.codec_id, e.k_hidden, e.down_padded_k, e.ds_bytes);

        size_t item_bytes = 0u;
        if (use_slot_layout) {
            const uint64_t gw_cap = (slot_layout->gs_offset >= slot_layout->gw_offset) ? (slot_layout->gs_offset - slot_layout->gw_offset) : 0ULL;
            const uint64_t gs_cap = (slot_layout->uw_offset >= slot_layout->gs_offset) ? (slot_layout->uw_offset - slot_layout->gs_offset) : 0ULL;
            const uint64_t uw_cap = (slot_layout->us_offset >= slot_layout->uw_offset) ? (slot_layout->us_offset - slot_layout->uw_offset) : 0ULL;
            const uint64_t us_cap = (slot_layout->dw_offset >= slot_layout->us_offset) ? (slot_layout->dw_offset - slot_layout->us_offset) : 0ULL;
            const uint64_t dw_cap = (slot_layout->ds_offset >= slot_layout->dw_offset) ? (slot_layout->ds_offset - slot_layout->dw_offset) : 0ULL;
            const uint64_t ds_cap = (slot_layout->slot_bytes >= slot_layout->ds_offset) ? (slot_layout->slot_bytes - slot_layout->ds_offset) : 0ULL;
            if (gw_sz > gw_cap || gs_sz > gs_cap || uw_sz > uw_cap ||
                us_sz > us_cap || dw_sz > dw_cap || ds_sz > ds_cap) {
                if (err_out) *err_out = "PinnedExpertStore: expert field exceeds ExpertSlotLayout sub-slot limit";
                return ORBIQ_ERR_INVALID_ARG;
            }
            item_bytes = static_cast<size_t>(slot_layout->slot_bytes);
        } else {
            item_bytes = static_cast<size_t>(align_up_256(gw_sz) + align_up_256(gs_sz) +
                                             align_up_256(uw_sz) + align_up_256(us_sz) +
                                             align_up_256(dw_sz) + align_up_256(ds_sz));
        }

        if (chunk_sizes.empty() ||
            (chunk_sizes.back() > 0u && chunk_sizes.back() + item_bytes > kMaxPinnedChunkBytes)) {
            chunk_sizes.push_back(0u);
        }
        expert_chunk_idx[idx] = chunk_sizes.size() - 1u;
        expert_chunk_off[idx] = chunk_sizes.back();
        chunk_sizes.back() += item_bytes;
        total_bytes += item_bytes;
    }
    if (total_bytes == 0u || chunk_sizes.empty()) return ORBIQ_OK;

    // Allocate into chunked pinned backing buffers (`<= 128 MiB` per chunk) before touching
    // `experts_` so Windows WDDM contiguous lock limits are avoided and failures remain atomic.
    std::vector<cuda::PinnedBuffer> new_chunks(chunk_sizes.size());
    std::vector<uint8_t*>           chunk_host(chunk_sizes.size(), nullptr);
    std::vector<cuda::DevicePtr>    chunk_dev(chunk_sizes.size(), 0ULL);
    size_t alloc_ok_bytes = 0u;
    for (size_t c = 0u; c < chunk_sizes.size(); ++c) {
        const orbiq_status_t st = new_chunks[c].allocate(
            driver, chunk_sizes[c],
            cuda::kCuMemHostAllocPortable | cuda::kCuMemHostAllocDevicemap);
        if (st != ORBIQ_OK) {
            if (err_out) {
                *err_out = "PinnedExpertStore: cuMemHostAlloc failed (" +
                           std::to_string(c + 1u) + "/" + std::to_string(chunk_sizes.size()) +
                           ", alloc_mib=" + std::to_string(alloc_ok_bytes / (1024u * 1024u)) +
                           "/" + std::to_string(total_bytes / (1024u * 1024u)) +
                           "): " + driver.last_error();
            }
            return st;
        }
        chunk_host[c] = static_cast<uint8_t*>(new_chunks[c].host_ptr());
        chunk_dev[c]  = new_chunks[c].device_ptr();
        if (!chunk_host[c] || chunk_dev[c] == 0ULL) {
            if (err_out) *err_out = "PinnedExpertStore: device-mapped UVA pointer is null";
            return ORBIQ_ERR_CUDA;
        }
        alloc_ok_bytes += chunk_sizes[c];
    }

    // Snapshot original mmap-backed descriptors before first mutation so `release_pinned_uva()`
    // can cleanly restore them without dangling pointers.
    if (orig_experts_.empty()) {
        orig_experts_ = experts_;
    }

    auto process_range = [&](size_t idx_begin, size_t idx_end) {
        for (size_t idx = idx_begin; idx < idx_end; ++idx) {
            auto& e = experts_[idx];
            cuda::DeviceExpertSlot us{};
            if (!e.is_empty_expert()) {
                const bool already_tiled = e.is_tiled;
                const size_t c_idx = expert_chunk_idx[idx];
                const size_t base_off = expert_chunk_off[idx];
                uint8_t* const h_base = chunk_host[c_idx];
                const cuda::DevicePtr d_base = chunk_dev[c_idx];
                size_t cur_off = base_off;

                auto emit_w = [&](const uint8_t*& src, size_t& nbytes, uint32_t M, uint32_t K,
                                  uint64_t fixed_sub_off, uint64_t& dev_out) {
                    if (!src || nbytes == 0u || M == 0u) { dev_out = 0ULL; return; }
                    const size_t dst_sz = already_tiled ? nbytes : compute_tiled_w_bytes(e.codec_id, M, K, nbytes);
                    const size_t off = use_slot_layout ? (base_off + static_cast<size_t>(fixed_sub_off)) : cur_off;
                    uint8_t* dst = h_base + off;
                    if (already_tiled || e.codec_id == OMOE_CODEC_RAW) {
                        std::memcpy(dst, src, dst_sz);
                    } else if (is_q2_codec(e.codec_id)) {
                        cpu_repack_q2_tiles(src, dst, M, K);
                    } else if (e.codec_id == OMOE_CODEC_Q4_KWT_L16) {
                        cpu_repack_q4_tiles(src, dst, M, K);
                    } else {
                        std::memcpy(dst, src, dst_sz);
                    }
                    src     = dst;
                    nbytes  = dst_sz;
                    dev_out = d_base + off;
                    if (!use_slot_layout) cur_off += static_cast<size_t>(align_up_256(dst_sz));
                };

                auto emit_s = [&](const uint8_t*& src, size_t& nbytes, uint32_t M, uint32_t K,
                                  uint64_t fixed_sub_off, uint64_t& dev_out) {
                    if (!src || nbytes == 0u || M == 0u) { dev_out = 0ULL; return; }
                    const size_t dst_sz = already_tiled ? nbytes : compute_tiled_s_bytes(e.codec_id, M, K, nbytes);
                    const size_t off = use_slot_layout ? (base_off + static_cast<size_t>(fixed_sub_off)) : cur_off;
                    uint8_t* dst = h_base + off;
                    if (already_tiled || e.codec_id == OMOE_CODEC_RAW) {
                        std::memcpy(dst, src, dst_sz);
                    } else if (e.codec_id == OMOE_CODEC_Q4_KWT_L16) {
                        cpu_repack_q4_scales(src, dst, M, K);
                    } else if (is_q2_codec(e.codec_id)) {
                        std::memset(dst, 0, dst_sz);
                        std::memcpy(dst, src, std::min(nbytes, dst_sz));
                    } else {
                        std::memcpy(dst, src, dst_sz);
                    }
                    src     = dst;
                    nbytes  = dst_sz;
                    dev_out = d_base + off;
                    if (!use_slot_layout) cur_off += static_cast<size_t>(align_up_256(dst_sz));
                };

                const uint64_t go = use_slot_layout ? slot_layout->gw_offset : 0ULL;
                const uint64_t gso = use_slot_layout ? slot_layout->gs_offset : 0ULL;
                const uint64_t uo = use_slot_layout ? slot_layout->uw_offset : 0ULL;
                const uint64_t uso = use_slot_layout ? slot_layout->us_offset : 0ULL;
                const uint64_t doff = use_slot_layout ? slot_layout->dw_offset : 0ULL;
                const uint64_t dso = use_slot_layout ? slot_layout->ds_offset : 0ULL;

                emit_w(e.gw_ptr, e.gw_bytes, e.n_active, e.k_hidden,      go,   us.gw);
                emit_s(e.gs_ptr, e.gs_bytes, e.n_active, e.k_hidden,      gso,  us.gs);
                emit_w(e.uw_ptr, e.uw_bytes, e.n_active, e.k_hidden,      uo,   us.uw);
                emit_s(e.us_ptr, e.us_bytes, e.n_active, e.k_hidden,      uso,  us.us);
                emit_w(e.dw_ptr, e.dw_bytes, e.k_hidden, e.down_padded_k, doff, us.dw);
                emit_s(e.ds_ptr, e.ds_bytes, e.k_hidden, e.down_padded_k, dso,  us.ds);
                if (e.codec_id != OMOE_CODEC_RAW) e.is_tiled = true;

                if (use_slot_layout) {
                    e.uva_slot_host_ptr = h_base + base_off;
                    e.uva_slot_bytes    = static_cast<size_t>(slot_layout->slot_bytes);
                } else {
                    e.uva_slot_host_ptr = nullptr;
                    e.uva_slot_bytes    = 0u;
                }
            }
            us.n_active      = e.n_active;
            us.down_padded_k = e.down_padded_k;
            e.uva_slot       = us;
        }
    };

    const unsigned hw = std::thread::hardware_concurrency();
    const size_t n_threads = (experts_.size() >= 64u && hw > 1u)
        ? std::min<size_t>(static_cast<size_t>(hw), 8u)
        : 1u;
    if (n_threads <= 1u) {
        process_range(0u, experts_.size());
    } else {
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        struct ThreadJoiner {
            std::vector<std::thread>& threads;
            ~ThreadJoiner() noexcept {
                for (auto& w : threads) {
                    if (w.joinable()) w.join();
                }
            }
        } joiner{workers};
        const size_t chunk = (experts_.size() + n_threads - 1u) / n_threads;
        for (size_t t = 0u; t < n_threads; ++t) {
            const size_t b = t * chunk;
            const size_t e = std::min(experts_.size(), b + chunk);
            if (b < e) workers.emplace_back(process_range, b, e);
        }
    }

    for (auto& c : pinned_chunks_) c.free();
    pinned_chunks_    = std::move(new_chunks);
    uses_slot_layout_ = use_slot_layout;
    return ORBIQ_OK;
}

std::vector<cuda::DeviceExpertSlot> PinnedExpertStore::collect_uva_slots() const {
    std::vector<cuda::DeviceExpertSlot> out;
    out.reserve(experts_.size());
    for (const auto& e : experts_) out.push_back(e.uva_slot);
    return out;
}

void PinnedExpertStore::release_pinned_uva() noexcept {
    if (!orig_experts_.empty()) {
        experts_ = std::move(orig_experts_);
        orig_experts_.clear();
    } else {
        for (auto& e : experts_) {
            e.uva_slot          = cuda::DeviceExpertSlot{};
            e.uva_slot_host_ptr = nullptr;
            e.uva_slot_bytes    = 0u;
        }
    }
    for (auto& c : pinned_chunks_) c.free();
    pinned_chunks_.clear();
    uses_slot_layout_ = false;
}

void PinnedExpertStore::clear() noexcept {
    for (auto& c : pinned_chunks_) c.free();
    pinned_chunks_.clear();
    orig_experts_.clear();
    experts_.clear();
    layer_has_moe_.clear();
    num_layers_        = 0u;
    experts_per_layer_ = 0u;
    uses_slot_layout_  = false;
}

bool PinnedExpertStore::is_moe_layer(uint32_t layer_idx) const noexcept {
    return layer_idx < layer_has_moe_.size() && layer_has_moe_[layer_idx] != 0u;
}

uint32_t PinnedExpertStore::moe_layer_count() const noexcept {
    uint32_t count = 0u;
    for (uint8_t v : layer_has_moe_) {
        if (v != 0u) ++count;
    }
    return count;
}

const ExpertHostDesc* PinnedExpertStore::find(
    uint32_t layer_idx,
    uint32_t expert_idx
) const noexcept {
    if (layer_idx >= num_layers_ || expert_idx >= experts_per_layer_) return nullptr;
    return &experts_[static_cast<size_t>(layer_idx) * experts_per_layer_ + expert_idx];
}

// =============================================================================
// AsyncExpertDma
// =============================================================================

orbiq_status_t AsyncExpertDma::init(
    const cuda::CudaDriver& driver,
    const ExpertSlotLayout& layout,
    uint32_t                max_inflight_misses,
    bool                    enable_uva_zero_copy,
    cuda::ICodecBackend*    codec_backend,
    std::string*            err_out
) {
    shutdown();
    if (!driver.is_open() || layout.slot_bytes == 0ULL || max_inflight_misses == 0u) {
        if (err_out) *err_out = "AsyncExpertDma::init invalid arguments";
        return ORBIQ_ERR_INVALID_ARG;
    }

    driver_               = &driver;
    codec_backend_        = codec_backend;
    layout_               = layout;
    max_inflight_         = max_inflight_misses;
    enable_uva_zero_copy_ = enable_uva_zero_copy;

    orbiq_status_t st = copy_stream_.create(driver, cuda::kCuStreamNonBlocking);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "AsyncExpertDma: failed creating copy_stream";
        shutdown();
        return st;
    }
    st = copy_done_ev_.create(driver, cuda::kCuEventDisableTiming);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "AsyncExpertDma: failed creating copy_done_event";
        shutdown();
        return st;
    }
    st = compute_ready_ev_.create(driver, cuda::kCuEventDisableTiming);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "AsyncExpertDma: failed creating compute_ready_event";
        shutdown();
        return st;
    }

    const size_t staging_bytes =
        static_cast<size_t>(max_inflight_misses) * static_cast<size_t>(layout.slot_bytes);
    st = staging_pinned_.allocate(driver, staging_bytes, cuda::kCuMemHostAllocPortable);
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "AsyncExpertDma: failed allocating pinned staging buffer";
        shutdown();
        return st;
    }

    if (codec_backend_ != nullptr) {
        st = repack_scratch_.allocate(driver, static_cast<size_t>(layout.slot_bytes));
        if (st != ORBIQ_OK) {
            if (err_out) *err_out = "AsyncExpertDma: failed allocating GPU repack scratch buffer";
            shutdown();
            return st;
        }
    }

    total_dma_experts_ = 0ULL;
    total_dma_bytes_   = 0ULL;
    total_uva_misses_  = 0ULL;
    stage_cursor_      = 0u;
    initialized_       = true;
    return ORBIQ_OK;
}

void AsyncExpertDma::shutdown() noexcept {
    if (driver_ && copy_stream_.valid()) {
        (void)copy_stream_.synchronize();
    }
    repack_scratch_.free();
    staging_pinned_.free();
    compute_ready_ev_.destroy();
    copy_done_ev_.destroy();
    copy_stream_.destroy();
    driver_               = nullptr;
    codec_backend_        = nullptr;
    initialized_          = false;
    enable_uva_zero_copy_ = false;
    max_inflight_         = 0u;
    stage_cursor_         = 0u;
}

orbiq_status_t AsyncExpertDma::transfer_expert_to_slot_async(
    const ExpertHostDesc&         desc,
    const cuda::DeviceExpertSlot& dst_slot,
    uint32_t                      stage_idx,
    cuda::StreamHandle            stream,
    std::string*                  err_out
) {
    if (desc.is_empty_expert() || desc.total_bytes() == 0u) return ORBIQ_OK;

    // Fast 1-shot DMA path: expert is already pre-tiled in pinned host RAM in exact
    // `ExpertSlotLayout` byte layout -> 1 single `cuMemcpyHtoDAsync`, 0 CPU memcpy, 0 repack!
    if (desc.is_tiled && desc.uva_slot_host_ptr != nullptr && desc.uva_slot_bytes == layout_.slot_bytes &&
        dst_slot.gw >= layout_.gw_offset) {
        const cuda::DevicePtr dst_base = dst_slot.gw - layout_.gw_offset;
        const orbiq_status_t st = driver_->memcpy_htod_async(
            dst_base, desc.uva_slot_host_ptr, static_cast<size_t>(layout_.slot_bytes), stream);
        if (st != ORBIQ_OK) {
            if (err_out) *err_out = "AsyncExpertDma: 1-shot slot H2D failed: " + driver_->last_error();
            return st;
        }
        ++total_dma_experts_;
        total_dma_bytes_ += static_cast<size_t>(layout_.slot_bytes);
        return ORBIQ_OK;
    }

    const size_t stage_off =
        static_cast<size_t>(stage_idx % max_inflight_) * static_cast<size_t>(layout_.slot_bytes);
    uint8_t* stage_base = static_cast<uint8_t*>(staging_pinned_.host_ptr()) + stage_off;

    const bool need_repack =
        (!desc.is_tiled && codec_backend_ != nullptr && desc.codec_id != OMOE_CODEC_RAW);

    auto copy_blob = [&](const uint8_t* src, size_t nbytes, uint64_t slot_off, uint64_t sub_limit,
                         cuda::DevicePtr dst_dev, bool repack_w, bool repack_q4_sc,
                         uint32_t M, uint32_t K) -> orbiq_status_t {
        if (!src || nbytes == 0u) return ORBIQ_OK;
        if (slot_off > layout_.slot_bytes || nbytes > sub_limit || nbytes > layout_.slot_bytes - slot_off) {
            return ORBIQ_ERR_INVALID_ARG;
        }
        std::memcpy(stage_base + slot_off, src, nbytes);
        if (need_repack && repack_w) {
            orbiq_status_t s = driver_->memcpy_htod_async(
                repack_scratch_.ptr(), stage_base + slot_off, nbytes, stream);
            if (s != ORBIQ_OK) return s;
            return codec_backend_->repack_tiles(
                desc.codec_id, repack_scratch_.ptr(), dst_dev, M, K, stream);
        }
        if (need_repack && repack_q4_sc && desc.codec_id == OMOE_CODEC_Q4_KWT_L16) {
            orbiq_status_t s = driver_->memcpy_htod_async(
                repack_scratch_.ptr(), stage_base + slot_off, nbytes, stream);
            if (s != ORBIQ_OK) return s;
            return codec_backend_->repack_q4_scales(repack_scratch_.ptr(), dst_dev, M, K, stream);
        }
        return driver_->memcpy_htod_async(dst_dev, stage_base + slot_off, nbytes, stream);
    };

    const uint64_t gw_lim = (layout_.gs_offset >= layout_.gw_offset) ? (layout_.gs_offset - layout_.gw_offset) : 0ULL;
    const uint64_t gs_lim = (layout_.uw_offset >= layout_.gs_offset) ? (layout_.uw_offset - layout_.gs_offset) : 0ULL;
    const uint64_t uw_lim = (layout_.us_offset >= layout_.uw_offset) ? (layout_.us_offset - layout_.uw_offset) : 0ULL;
    const uint64_t us_lim = (layout_.dw_offset >= layout_.us_offset) ? (layout_.dw_offset - layout_.us_offset) : 0ULL;
    const uint64_t dw_lim = (layout_.ds_offset >= layout_.dw_offset) ? (layout_.ds_offset - layout_.dw_offset) : 0ULL;
    const uint64_t ds_lim = (layout_.slot_bytes >= layout_.ds_offset) ? (layout_.slot_bytes - layout_.ds_offset) : 0ULL;

    const uint32_t m_gu = desc.n_active;
    const uint32_t k_gu = desc.k_hidden;
    const uint32_t m_dn = desc.k_hidden;
    const uint32_t k_dn = desc.down_padded_k;

    orbiq_status_t st = copy_blob(
        desc.gw_ptr, desc.gw_bytes, layout_.gw_offset, gw_lim, dst_slot.gw, true, false, m_gu, k_gu);
    if (st == ORBIQ_OK) {
        st = copy_blob(desc.gs_ptr, desc.gs_bytes, layout_.gs_offset, gs_lim, dst_slot.gs, false, true, m_gu, k_gu);
    }
    if (st == ORBIQ_OK) {
        st = copy_blob(desc.uw_ptr, desc.uw_bytes, layout_.uw_offset, uw_lim, dst_slot.uw, true, false, m_gu, k_gu);
    }
    if (st == ORBIQ_OK) {
        st = copy_blob(desc.us_ptr, desc.us_bytes, layout_.us_offset, us_lim, dst_slot.us, false, true, m_gu, k_gu);
    }
    if (st == ORBIQ_OK) {
        st = copy_blob(desc.dw_ptr, desc.dw_bytes, layout_.dw_offset, dw_lim, dst_slot.dw, true, false, m_dn, k_dn);
    }
    if (st == ORBIQ_OK) {
        st = copy_blob(desc.ds_ptr, desc.ds_bytes, layout_.ds_offset, ds_lim, dst_slot.ds, false, true, m_dn, k_dn);
    }
    if (st != ORBIQ_OK) {
        if (err_out) *err_out = "AsyncExpertDma: H2D/repack failed or field exceeded sub-slot bounds";
        return st;
    }

    ++total_dma_experts_;
    total_dma_bytes_ += desc.total_bytes();
    return ORBIQ_OK;
}

orbiq_status_t AsyncExpertDma::upload_expert_sync(
    const ExpertHostDesc& desc,
    ExpertLruCache&       cache,
    cuda::StreamHandle    stream,
    std::string*          err_out
) {
    if (!initialized_) {
        if (err_out) *err_out = "AsyncExpertDma not initialized";
        return ORBIQ_ERR_INVALID_ARG;
    }
    cuda::DeviceExpertSlot dst_slot{};
    orbiq_status_t st = cache.acquire_slot_for_expert(
        desc.layer_idx, desc.expert_idx, desc.n_active, desc.down_padded_k,
        stream, &dst_slot, nullptr, err_out);
    if (st != ORBIQ_OK) return st;

    st = transfer_expert_to_slot_async(desc, dst_slot, 0u, stream, err_out);
    if (st != ORBIQ_OK) {
        cache.release_expert_slot(desc.layer_idx, desc.expert_idx, stream);
        return st;
    }
    return stream ? driver_->stream_synchronize(stream) : driver_->ctx_synchronize();
}

orbiq_status_t AsyncExpertDma::promote_expert_lfu_async(
    const ExpertHostDesc& desc,
    ExpertLruCache&       cache,
    uint32_t              candidate_freq,
    cuda::StreamHandle    stream,
    bool*                 out_promoted,
    std::string*          err_out
) {
    if (out_promoted) *out_promoted = false;
    if (!initialized_) {
        if (err_out) *err_out = "AsyncExpertDma not initialized";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (desc.is_empty_expert() || desc.total_bytes() == 0u) return ORBIQ_OK;

    cuda::DeviceExpertSlot dst_slot{};
    bool acquired = false;
    orbiq_status_t st = cache.acquire_slot_for_lfu(
        desc.layer_idx, desc.expert_idx, desc.n_active, desc.down_padded_k,
        candidate_freq, stream, &dst_slot, &acquired, err_out);
    if (st != ORBIQ_OK || !acquired) return st;

    const bool uses_fast_uva_1shot =
        (desc.is_tiled && desc.uva_slot_host_ptr != nullptr &&
         desc.uva_slot_bytes == layout_.slot_bytes && dst_slot.gw >= layout_.gw_offset);

    uint32_t sidx = 0u;
    if (!uses_fast_uva_1shot) {
        if (stage_cursor_ > 0u && (stage_cursor_ % max_inflight_) == 0u) {
            st = stream ? driver_->stream_synchronize(stream) : copy_stream_.synchronize();
            if (st != ORBIQ_OK) {
                cache.release_expert_slot(desc.layer_idx, desc.expert_idx, stream);
                return st;
            }
        }
        sidx = stage_cursor_++;
    }

    st = transfer_expert_to_slot_async(desc, dst_slot, sidx, stream, err_out);
    if (st != ORBIQ_OK) {
        cache.release_expert_slot(desc.layer_idx, desc.expert_idx, stream);
        return st;
    }
    if (out_promoted) *out_promoted = true;
    return ORBIQ_OK;
}

orbiq_status_t AsyncExpertDma::promote_expert_lfu_staged_async(
    const ExpertHostDesc& desc,
    ExpertLruCache&       cache,
    uint32_t              candidate_freq,
    cuda::StreamHandle    stream,
    uint32_t*             out_evicted_slot_idx,
    bool*                 out_promoted,
    std::string*          err_out
) {
    if (out_promoted) *out_promoted = false;
    if (out_evicted_slot_idx) *out_evicted_slot_idx = ExpertLruCache::kInvalidSlot;
    if (!initialized_) {
        if (err_out) *err_out = "AsyncExpertDma not initialized";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (desc.is_empty_expert() || desc.total_bytes() == 0u) return ORBIQ_OK;

    cuda::DeviceExpertSlot dst_slot{};
    uint32_t dst_slot_idx     = ExpertLruCache::kInvalidSlot;
    uint32_t evicted_slot_idx = ExpertLruCache::kInvalidSlot;
    bool     acquired         = false;
    orbiq_status_t st = cache.acquire_slot_staged_lfu(
        desc.layer_idx, desc.expert_idx, desc.n_active, desc.down_padded_k,
        candidate_freq, &dst_slot, &dst_slot_idx, &evicted_slot_idx, &acquired, err_out);
    if (st != ORBIQ_OK || !acquired) return st;
    if (out_evicted_slot_idx) *out_evicted_slot_idx = evicted_slot_idx;

    const bool uses_fast_uva_1shot =
        (desc.is_tiled && desc.uva_slot_host_ptr != nullptr &&
         desc.uva_slot_bytes == layout_.slot_bytes && dst_slot.gw >= layout_.gw_offset);

    uint32_t sidx = 0u;
    if (!uses_fast_uva_1shot) {
        if (stage_cursor_ > 0u && (stage_cursor_ % max_inflight_) == 0u) {
            st = stream ? driver_->stream_synchronize(stream) : copy_stream_.synchronize();
            if (st != ORBIQ_OK) {
                cache.rollback_staged_slot(desc.layer_idx, desc.expert_idx, dst_slot_idx);
                return st;
            }
        }
        sidx = stage_cursor_++;
    }

    st = transfer_expert_to_slot_async(desc, dst_slot, sidx, stream, err_out);
    if (st != ORBIQ_OK) {
        cache.rollback_staged_slot(desc.layer_idx, desc.expert_idx, dst_slot_idx);
        return st;
    }
    if (out_evicted_slot_idx) *out_evicted_slot_idx = evicted_slot_idx;
    if (out_promoted) *out_promoted = true;
    return ORBIQ_OK;
}

orbiq_status_t AsyncExpertDma::prepare_layer_misses_async(
    uint32_t                  layer_idx,
    std::span<const uint32_t> requested_experts,
    const PinnedExpertStore&  store,
    ExpertLruCache&           cache,
    cuda::StreamHandle        compute_stream,
    LayerMissPlan&            out_plan,
    std::string*              err_out
) {
    out_plan.hit_experts.clear();
    out_plan.miss_experts.clear();
    out_plan.dma_launched = false;
    out_plan.used_uva     = false;

    if (!initialized_) {
        if (err_out) *err_out = "AsyncExpertDma not initialized";
        return ORBIQ_ERR_INVALID_ARG;
    }

    // Deduplicate requested experts while splitting hits vs misses and pinning hits in current epoch.
    std::vector<uint32_t> unique_req;
    unique_req.reserve(requested_experts.size());
    for (uint32_t e : requested_experts) {
        if (std::find(unique_req.begin(), unique_req.end(), e) == unique_req.end()) {
            unique_req.push_back(e);
        }
    }

    for (uint32_t e : unique_req) {
        if (cache.lookup_and_touch(layer_idx, e)) {
            out_plan.hit_experts.push_back(e);
        } else {
            out_plan.miss_experts.push_back(e);
        }
    }

    if (out_plan.miss_experts.empty()) return ORBIQ_OK;

    // Optional UVA zero-copy miss path: bind device-mapped pinned host pointers directly.
    if (enable_uva_zero_copy_ && store.has_pinned_uva()) {
        for (uint32_t e : out_plan.miss_experts) {
            const ExpertHostDesc* desc = store.find(layer_idx, e);
            if (!desc) {
                if (err_out) *err_out = "AsyncExpertDma: missing expert descriptor in store";
                return ORBIQ_ERR_NOT_FOUND;
            }
            const orbiq_status_t st = cache.write_device_slot(
                layer_idx, e, desc->uva_slot, compute_stream);
            if (st != ORBIQ_OK) return st;
            ++total_uva_misses_;
        }
        out_plan.used_uva = true;
        return ORBIQ_OK;
    }

    // Drain only prior copy_stream staging transfers (never blocks on current compute_stream)
    // before reusing host staging memory, then fence copy_stream on compute_stream GPU-side.
    orbiq_status_t st = copy_stream_.synchronize();
    if (st != ORBIQ_OK) return st;

    if (compute_stream) {
        st = compute_ready_ev_.record(compute_stream);
        if (st != ORBIQ_OK) return st;
        st = copy_stream_.wait_event(compute_ready_ev_.handle());
        if (st != ORBIQ_OK) return st;
    }

    uint32_t stage_idx = 0u;
    for (uint32_t e : out_plan.miss_experts) {
        const ExpertHostDesc* desc = store.find(layer_idx, e);
        if (!desc) {
            if (err_out) *err_out = "AsyncExpertDma: missing expert descriptor in store";
            return ORBIQ_ERR_NOT_FOUND;
        }
        cuda::DeviceExpertSlot dst_slot{};
        st = cache.acquire_slot_for_expert(
            layer_idx, e, desc->n_active, desc->down_padded_k,
            copy_stream_.handle(), &dst_slot, nullptr, err_out);
        if (st != ORBIQ_OK) return st;

        // If batch misses exceed staging ring depth, flush copy_stream before wrapping stage_idx.
        if (stage_idx > 0u && (stage_idx % max_inflight_) == 0u) {
            st = copy_stream_.synchronize();
            if (st != ORBIQ_OK) return st;
        }
        st = transfer_expert_to_slot_async(*desc, dst_slot, stage_idx++, copy_stream_.handle(), err_out);
        if (st != ORBIQ_OK) {
            cache.release_expert_slot(layer_idx, e, copy_stream_.handle());
            return st;
        }
    }

    st = copy_done_ev_.record(copy_stream_.handle());
    if (st != ORBIQ_OK) return st;
    out_plan.dma_launched = true;
    return ORBIQ_OK;
}

orbiq_status_t AsyncExpertDma::wait_misses_on_compute_stream(
    cuda::StreamHandle compute_stream
) const {
    if (!initialized_) return ORBIQ_ERR_INVALID_ARG;
    return driver_->stream_wait_event(compute_stream, copy_done_ev_.handle());
}

} // namespace orbiq::runtime
