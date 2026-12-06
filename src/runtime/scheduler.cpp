#include "runtime/scheduler.h"

#include "runtime/cuda_graph_cache.h"

#include <algorithm>

namespace orbiq::runtime {

orbiq_status_t ContinuousBatchScheduler::init(
    const SchedulerConfig& cfg,
    KvGdnPool*             kv_pool,
    std::string*           err_out
) {
    std::lock_guard<std::mutex> lk(mu_);
    initialized_ = false;
    kv_pool_     = nullptr;
    slot_in_use_.clear();
    slot_dirty_.clear();
    active_req_ids_.clear();
    queued_req_ids_.clear();
    finished_order_.clear();
    requests_.clear();

    if (cfg.max_batch_size == 0u || cfg.max_seq_len == 0u || cfg.prefill_chunk_size == 0u) {
        if (err_out) *err_out = "ContinuousBatchScheduler::init invalid config";
        return ORBIQ_ERR_INVALID_ARG;
    }
    cfg_     = cfg;
    kv_pool_ = kv_pool;
    slot_in_use_.assign(cfg.max_batch_size, false);
    slot_dirty_.assign(cfg.max_batch_size, true);
    next_req_id_     = 1ULL;
    prefer_prefill_  = true;
    total_admitted_  = 0ULL;
    total_completed_ = 0ULL;
    total_cancelled_ = 0ULL;
    prefill_steps_   = 0ULL;
    decode_steps_    = 0ULL;
    initialized_     = true;
    return ORBIQ_OK;
}

void ContinuousBatchScheduler::reset() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    initialized_ = false;
    kv_pool_     = nullptr;
    slot_in_use_.clear();
    slot_dirty_.clear();
    active_req_ids_.clear();
    queued_req_ids_.clear();
    finished_order_.clear();
    requests_.clear();
}

bool ContinuousBatchScheduler::is_initialized() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return initialized_;
}

size_t ContinuousBatchScheduler::tracked_request_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return requests_.size();
}

bool ContinuousBatchScheduler::get_request_snapshot(uint64_t req_id, SequenceRequest& out) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = requests_.find(req_id);
    if (it == requests_.end()) return false;
    out = it->second;
    return true;
}

void ContinuousBatchScheduler::record_terminal_locked(uint64_t req_id) {
    finished_order_.push_back(req_id);
    while (finished_order_.size() > kMaxCompletedHistory) {
        const uint64_t old_id = finished_order_.front();
        finished_order_.pop_front();
        const auto it = requests_.find(old_id);
        if (it != requests_.end() &&
            (it->second.state == RequestState::Finished ||
             it->second.state == RequestState::Cancelled)) {
            requests_.erase(it);
        }
    }
}

void ContinuousBatchScheduler::admit_queued_locked(cuda::StreamHandle stream) {
    while (!queued_req_ids_.empty()) {
        uint32_t free_slot = cfg_.max_batch_size;
        for (uint32_t s = 0u; s < cfg_.max_batch_size; ++s) {
            if (!slot_in_use_[s]) {
                free_slot = s;
                break;
            }
        }
        if (free_slot >= cfg_.max_batch_size) break;

        const uint64_t rid = queued_req_ids_.front();
        auto it = requests_.find(rid);
        if (it == requests_.end() || it->second.state != RequestState::Queued) {
            queued_req_ids_.pop_front();
            continue;
        }

        // Enforce KV-page capacity before admitting so OOM never mutates scheduler state.
        if (kv_pool_ && kv_pool_->is_initialized()) {
            const uint32_t ps = std::max<uint32_t>(1u, kv_pool_->config().page_size);
            const uint32_t first_chunk = std::min(it->second.prompt_tokens, cfg_.prefill_chunk_size);
            const uint32_t need_pages = (first_chunk + ps - 1u) / ps;
            if (kv_pool_->free_kv_pages() < need_pages) {
                break;
            }
        }

        queued_req_ids_.pop_front();
        slot_in_use_[free_slot] = true;
        it->second.slot_idx     = free_slot;
        it->second.state        = (it->second.prompt_tokens > 0u)
            ? RequestState::Prefilling
            : RequestState::Decoding;
        active_req_ids_.push_back(rid);

        // Reset KV/GDN state only when slot hasn't already been reset on release.
        if (kv_pool_ && kv_pool_->is_initialized() && slot_dirty_[free_slot]) {
            (void)kv_pool_->reset_slot(free_slot, stream);
            slot_dirty_[free_slot] = false;
        }
    }
}

void ContinuousBatchScheduler::release_slot_locked(uint32_t slot_idx, cuda::StreamHandle stream) {
    if (slot_idx < slot_in_use_.size() && slot_in_use_[slot_idx]) {
        slot_in_use_[slot_idx] = false;
        if (kv_pool_ && kv_pool_->is_initialized()) {
            (void)kv_pool_->reset_slot(slot_idx, stream);
            slot_dirty_[slot_idx] = false;
        } else {
            slot_dirty_[slot_idx] = true;
        }
    }
}

orbiq_status_t ContinuousBatchScheduler::submit_request(
    uint32_t           prompt_tokens,
    uint32_t           max_new_tokens,
    uint64_t&          out_req_id,
    cuda::StreamHandle stream,
    std::string*       err_out
) {
    std::lock_guard<std::mutex> lk(mu_);
    out_req_id = 0ULL;
    if (!initialized_) {
        if (err_out) *err_out = "ContinuousBatchScheduler not initialized";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (prompt_tokens == 0u || prompt_tokens > cfg_.max_seq_len) {
        if (err_out) *err_out = "ContinuousBatchScheduler: invalid prompt_tokens length";
        return ORBIQ_ERR_INVALID_ARG;
    }

    SequenceRequest req{};
    req.req_id         = next_req_id_++;
    req.prompt_tokens  = prompt_tokens;
    req.max_new_tokens = max_new_tokens;
    req.state          = RequestState::Queued;

    const uint64_t rid = req.req_id;
    requests_.emplace(rid, req);
    queued_req_ids_.push_back(rid);
    ++total_admitted_;

    admit_queued_locked(stream);
    out_req_id = rid;
    return ORBIQ_OK;
}

orbiq_status_t ContinuousBatchScheduler::next_step(
    ScheduledStep&     out_step,
    cuda::StreamHandle stream,
    std::string*       err_out
) {
    std::lock_guard<std::mutex> lk(mu_);
    out_step = ScheduledStep{};
    if (!initialized_) {
        if (err_out) *err_out = "ContinuousBatchScheduler not initialized";
        return ORBIQ_ERR_INVALID_ARG;
    }

    admit_queued_locked(stream);

    SequenceRequest* prefill_cand = nullptr;
    std::vector<SequenceRequest*> decode_cands;
    decode_cands.reserve(active_req_ids_.size());

    for (uint64_t rid : active_req_ids_) {
        auto it = requests_.find(rid);
        if (it == requests_.end()) continue;
        SequenceRequest& r = it->second;
        if (r.state == RequestState::Prefilling) {
            if (!prefill_cand) prefill_cand = &r;
        } else if (r.state == RequestState::Decoding) {
            decode_cands.push_back(&r);
        }
    }

    const bool can_prefill = (prefill_cand != nullptr);
    const bool can_decode  = !decode_cands.empty();
    if (!can_prefill && !can_decode) {
        out_step.kind = ScheduledStepKind::Idle;
        return ORBIQ_OK;
    }

    const bool do_prefill = (can_prefill && !can_decode) ||
                            (can_prefill && can_decode && prefer_prefill_);
    if (can_prefill && can_decode) {
        prefer_prefill_ = !do_prefill;
    }

    if (do_prefill) {
        const uint32_t remaining = prefill_cand->prompt_tokens - prefill_cand->prefilled_tokens;
        const uint32_t chunk     = std::min(remaining, cfg_.prefill_chunk_size);
        if (kv_pool_ && kv_pool_->is_initialized()) {
            const uint32_t ps = std::max<uint32_t>(1u, kv_pool_->config().page_size);
            const uint32_t need_pages = (prefill_cand->prefilled_tokens + chunk + ps - 1u) / ps;
            const uint32_t have_pages = kv_pool_->slot_allocated_pages(prefill_cand->slot_idx);
            const uint32_t extra = (need_pages > have_pages) ? (need_pages - have_pages) : 0u;
            if (extra > kv_pool_->free_kv_pages()) {
                if (err_out) *err_out = "ContinuousBatchScheduler: insufficient KV pages for prefill chunk";
                return ORBIQ_ERR_OOM;
            }
            const orbiq_status_t st = kv_pool_->ensure_slot_pages(
                prefill_cand->slot_idx,
                prefill_cand->prefilled_tokens + chunk,
                stream, err_out);
            if (st != ORBIQ_OK) return st;
        }
        out_step.kind             = ScheduledStepKind::ChunkedPrefill;
        out_step.prefill_req_id   = prefill_cand->req_id;
        out_step.prefill_slot_idx = prefill_cand->slot_idx;
        out_step.prefill_start    = prefill_cand->prefilled_tokens;
        out_step.prefill_len      = chunk;
        return ORBIQ_OK;
    }

    // Pre-check aggregate KV page availability across all decode candidates before mutating any slot.
    if (kv_pool_ && kv_pool_->is_initialized()) {
        const uint32_t ps = std::max<uint32_t>(1u, kv_pool_->config().page_size);
        uint32_t total_extra = 0u;
        for (SequenceRequest* r : decode_cands) {
            const uint32_t next_len = r->prefilled_tokens + r->generated_tokens + 1u;
            const uint32_t need_pages = (next_len + ps - 1u) / ps;
            const uint32_t have_pages = kv_pool_->slot_allocated_pages(r->slot_idx);
            if (need_pages > have_pages) total_extra += (need_pages - have_pages);
        }
        if (total_extra > kv_pool_->free_kv_pages()) {
            if (err_out) *err_out = "ContinuousBatchScheduler: insufficient KV pages for decode step";
            return ORBIQ_ERR_OOM;
        }
    }

    out_step.kind = ScheduledStepKind::BatchedDecode;
    out_step.decode_items.reserve(decode_cands.size());
    for (SequenceRequest* r : decode_cands) {
        const uint32_t cur_pos = r->prefilled_tokens + r->generated_tokens;
        if (kv_pool_ && kv_pool_->is_initialized()) {
            const orbiq_status_t st = kv_pool_->ensure_slot_pages(
                r->slot_idx, cur_pos + 1u, stream, err_out);
            if (st != ORBIQ_OK) return st;
            (void)kv_pool_->set_slot_seq_len(r->slot_idx, cur_pos + 1u, stream);
        }
        out_step.decode_items.push_back(DecodeBatchItem{r->req_id, r->slot_idx, cur_pos});
    }
    out_step.graph_bucket = CudaGraphCache::bucket_for_batch(
        static_cast<uint32_t>(out_step.decode_items.size()));
    return ORBIQ_OK;
}

orbiq_status_t ContinuousBatchScheduler::commit_step(
    const ScheduledStep&     step,
    const std::vector<bool>& eos_flags,
    cuda::StreamHandle       stream,
    std::string*             err_out
) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) {
        if (err_out) *err_out = "ContinuousBatchScheduler not initialized";
        return ORBIQ_ERR_INVALID_ARG;
    }

    auto finish_request = [&](SequenceRequest& r) {
        const uint64_t rid = r.req_id;
        r.state = RequestState::Finished;
        ++total_completed_;
        release_slot_locked(r.slot_idx, stream);
        active_req_ids_.erase(
            std::remove(active_req_ids_.begin(), active_req_ids_.end(), rid),
            active_req_ids_.end());
        record_terminal_locked(rid);
    };

    if (step.kind == ScheduledStepKind::ChunkedPrefill) {
        ++prefill_steps_;
        auto it = requests_.find(step.prefill_req_id);
        if (it != requests_.end() && it->second.state == RequestState::Prefilling) {
            SequenceRequest& r = it->second;
            r.prefilled_tokens = std::min(r.prompt_tokens, r.prefilled_tokens + step.prefill_len);
            if (kv_pool_ && kv_pool_->is_initialized()) {
                (void)kv_pool_->set_slot_seq_len(r.slot_idx, r.prefilled_tokens, stream);
            }
            if (r.prefilled_tokens >= r.prompt_tokens) {
                if (r.max_new_tokens == 0u || r.prefilled_tokens >= cfg_.max_seq_len) {
                    finish_request(r);
                } else {
                    r.state = RequestState::Decoding;
                }
            }
        }
        admit_queued_locked(stream);
        return ORBIQ_OK;
    }

    if (step.kind == ScheduledStepKind::BatchedDecode) {
        ++decode_steps_;
        for (size_t i = 0u; i < step.decode_items.size(); ++i) {
            const auto& item = step.decode_items[i];
            auto it = requests_.find(item.req_id);
            if (it == requests_.end() || it->second.state != RequestState::Decoding) continue;
            SequenceRequest& r = it->second;
            ++r.generated_tokens;
            const bool hit_eos = (i < eos_flags.size()) && eos_flags[i];
            const uint32_t total_len = r.prefilled_tokens + r.generated_tokens;
            if (hit_eos || r.generated_tokens >= r.max_new_tokens || total_len >= cfg_.max_seq_len) {
                finish_request(r);
            }
        }
        admit_queued_locked(stream);
        return ORBIQ_OK;
    }

    return ORBIQ_OK;
}

orbiq_status_t ContinuousBatchScheduler::cancel_request(
    uint64_t           req_id,
    cuda::StreamHandle stream
) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) return ORBIQ_ERR_INVALID_ARG;
    auto it = requests_.find(req_id);
    if (it == requests_.end()) return ORBIQ_ERR_NOT_FOUND;

    SequenceRequest& r = it->second;
    if (r.state == RequestState::Finished || r.state == RequestState::Cancelled) {
        return ORBIQ_OK;
    }

    const bool was_active = (r.state == RequestState::Prefilling || r.state == RequestState::Decoding);
    r.state = RequestState::Cancelled;
    ++total_cancelled_;

    if (was_active) {
        release_slot_locked(r.slot_idx, stream);
        active_req_ids_.erase(
            std::remove(active_req_ids_.begin(), active_req_ids_.end(), req_id),
            active_req_ids_.end());
        record_terminal_locked(req_id);
        admit_queued_locked(stream);
    } else {
        queued_req_ids_.erase(
            std::remove(queued_req_ids_.begin(), queued_req_ids_.end(), req_id),
            queued_req_ids_.end());
        record_terminal_locked(req_id);
    }
    return ORBIQ_OK;
}

const SequenceRequest* ContinuousBatchScheduler::find_request(uint64_t req_id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = requests_.find(req_id);
    return (it != requests_.end()) ? &it->second : nullptr;
}

bool ContinuousBatchScheduler::has_pending_work() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return !active_req_ids_.empty() || !queued_req_ids_.empty();
}

SchedulerStats ContinuousBatchScheduler::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    SchedulerStats s{};
    s.active_slots    = static_cast<uint32_t>(active_req_ids_.size());
    s.free_slots      = (cfg_.max_batch_size > s.active_slots)
        ? (cfg_.max_batch_size - s.active_slots) : 0u;
    s.queued_count    = static_cast<uint32_t>(queued_req_ids_.size());
    s.total_admitted  = total_admitted_;
    s.total_completed = total_completed_;
    s.total_cancelled = total_cancelled_;
    s.prefill_steps   = prefill_steps_;
    s.decode_steps    = decode_steps_;
    return s;
}

} // namespace orbiq::runtime
