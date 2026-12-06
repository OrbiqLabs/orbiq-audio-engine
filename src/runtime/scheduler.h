#ifndef ORBIQ_RUNTIME_SCHEDULER_H
#define ORBIQ_RUNTIME_SCHEDULER_H

#include "orbiq/engine.h"
#include "runtime/kv_gdn_pool.h"

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace orbiq::runtime {

enum class RequestState : uint8_t {
    Queued     = 0,
    Prefilling = 1,
    Decoding   = 2,
    Finished   = 3,
    Cancelled  = 4,
};

struct SequenceRequest {
    uint64_t     req_id             = 0ULL;
    uint32_t     slot_idx           = 0u;
    uint32_t     prompt_tokens      = 0u;
    uint32_t     prefilled_tokens   = 0u;
    uint32_t     max_new_tokens     = 0u;
    uint32_t     generated_tokens   = 0u;
    RequestState state              = RequestState::Queued;
};

enum class ScheduledStepKind : uint8_t {
    Idle           = 0,
    ChunkedPrefill = 1,
    BatchedDecode  = 2,
};

struct DecodeBatchItem {
    uint64_t req_id   = 0ULL;
    uint32_t slot_idx = 0u;
    uint32_t pos      = 0u; // Current token position (0-based)
};

struct ScheduledStep {
    ScheduledStepKind            kind          = ScheduledStepKind::Idle;
    // Valid when kind == ChunkedPrefill
    uint64_t                     prefill_req_id   = 0ULL;
    uint32_t                     prefill_slot_idx = 0u;
    uint32_t                     prefill_start    = 0u;
    uint32_t                     prefill_len      = 0u;
    // Valid when kind == BatchedDecode
    std::vector<DecodeBatchItem> decode_items;
    uint32_t                     graph_bucket  = 1u;
};

struct SchedulerConfig {
    uint32_t max_batch_size     = 1u;
    uint32_t max_seq_len        = 2048u;
    uint32_t prefill_chunk_size = 64u; // Bounded 32..64 token prefill chunk
};

struct SchedulerStats {
    uint32_t active_slots     = 0u;
    uint32_t free_slots       = 0u;
    uint32_t queued_count     = 0u;
    uint64_t total_admitted   = 0ULL;
    uint64_t total_completed  = 0ULL;
    uint64_t total_cancelled  = 0ULL;
    uint64_t prefill_steps    = 0ULL;
    uint64_t decode_steps     = 0ULL;
};

// Continuous Batching Scheduler (`P5`):
// Alternates bounded chunked-prefill steps (32..64 tokens) cleanly between batched-decode
// steps across up to `max_batch_size` concurrent slots, bounding active TTS jitter.
class ContinuousBatchScheduler {
public:
    ContinuousBatchScheduler() = default;

    orbiq_status_t init(
        const SchedulerConfig& cfg,
        KvGdnPool*             kv_pool = nullptr,
        std::string*           err_out = nullptr
    );

    void reset() noexcept;

    bool                   is_initialized() const noexcept;
    const SchedulerConfig& config() const noexcept { return cfg_; }
    size_t                 tracked_request_count() const noexcept;
    bool                   get_request_snapshot(uint64_t req_id, SequenceRequest& out) const noexcept;

    // Enqueue a new request (immediately admitted to a free slot if available).
    orbiq_status_t submit_request(
        uint32_t           prompt_tokens,
        uint32_t           max_new_tokens,
        uint64_t&          out_req_id,
        cuda::StreamHandle stream  = nullptr,
        std::string*       err_out = nullptr
    );

    // Select next step: alternates ChunkedPrefill and BatchedDecode when both are runnable.
    orbiq_status_t next_step(
        ScheduledStep&     out_step,
        cuda::StreamHandle stream  = nullptr,
        std::string*       err_out = nullptr
    );

    // Commit step completion. For `BatchedDecode`, `eos_flags` (optional, size == decode_items.size())
    // marks requests that emitted EOS. Finished requests immediately release their slot & KV pages.
    orbiq_status_t commit_step(
        const ScheduledStep&    step,
        const std::vector<bool>& eos_flags = {},
        cuda::StreamHandle      stream     = nullptr,
        std::string*            err_out    = nullptr
    );

    // Cancel a queued or active request and immediately reclaim its slot & KV pages.
    orbiq_status_t cancel_request(
        uint64_t           req_id,
        cuda::StreamHandle stream = nullptr
    );

    // Single-threaded / test-only inspector; concurrent callers must use `get_request_snapshot()`.
    const SequenceRequest* find_request(uint64_t req_id) const noexcept;
    bool                   has_pending_work() const noexcept;
    SchedulerStats         stats() const noexcept;

private:
    static constexpr size_t kMaxCompletedHistory = 32u;

    void admit_queued_locked(cuda::StreamHandle stream);
    void release_slot_locked(uint32_t slot_idx, cuda::StreamHandle stream);
    void record_terminal_locked(uint64_t req_id);

    mutable std::mutex                          mu_;
    bool                                        initialized_      = false;
    SchedulerConfig                             cfg_{};
    KvGdnPool*                                  kv_pool_          = nullptr;
    uint64_t                                    next_req_id_      = 1ULL;
    bool                                        prefer_prefill_   = true;
    std::vector<bool>                           slot_in_use_;
    std::vector<bool>                           slot_dirty_;
    std::vector<uint64_t>                       active_req_ids_;
    std::deque<uint64_t>                        queued_req_ids_;
    std::deque<uint64_t>                        finished_order_;
    std::unordered_map<uint64_t, SequenceRequest> requests_;

    uint64_t total_admitted_  = 0ULL;
    uint64_t total_completed_ = 0ULL;
    uint64_t total_cancelled_ = 0ULL;
    uint64_t prefill_steps_   = 0ULL;
    uint64_t decode_steps_    = 0ULL;
};

} // namespace orbiq::runtime

#endif // ORBIQ_RUNTIME_SCHEDULER_H
