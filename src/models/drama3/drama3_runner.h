#ifndef ORBIQ_MODELS_DRAMA3_DRAMA3_RUNNER_H
#define ORBIQ_MODELS_DRAMA3_DRAMA3_RUNNER_H

#include "audio/dac_decoder.h"
#include "audio/dac_encoder.h"
#include "backend/cuda/cuda_codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ops_dispatcher.h"
#include "backend/cuda/ptx_registry.h"
#include "format/omoe_reader.h"
#include "format/torch_zip_reader.h"
#include "models/drama3/drama3_config.h"
#include "models/drama3/drama3_loader.h"
#include "models/drama3/drama3_prefill.h"
#include "models/model_runner.h"
#include "runtime/cuda_graph_cache.h"
#include "runtime/expert_lru_cache.h"
#include "runtime/kv_gdn_pool.h"
#include "runtime/memory_planner.h"
#include "runtime/pinned_dma.h"
#include "runtime/ref_prefix_cache.h"
#include "runtime/scheduler.h"
#include "tokenizer/bpe_tokenizer.h"
#include "tokenizer/drama3_prompt.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace orbiq::models {

namespace drama3 { class DecodeGuard; }

// Concrete Layer-4 `IModelRunner` for Fish Drama-3-35B (`OQ2_M`, `OQ4_L`):
//   - 40-layer Hybrid 3:1 Gated DeltaNet + Full Attention + 256-expert Sparse MoE
//   - 13-layer Codebook-MTP (4 shared enrichment + 9 acoustic residual heads)
//   - Strictly causal 44.1 kHz Modded-DAC Decoder + Transient RAII `DacEncoder` voice cloning
//   - `Tier S/M` full-resident CUDA Graph execution & `Tier H` (<= 4,900 MiB) async LRU/DMA
class Drama3Runner final : public IModelRunner {
public:
    Drama3Runner() = default;
    ~Drama3Runner() noexcept override { close(); }

    Drama3Runner(const Drama3Runner&) = delete;
    Drama3Runner& operator=(const Drama3Runner&) = delete;

    // `IModelRunner` overrides
    orbiq_status_t load(
        const std::string&          bundle_or_omoe_path,
        const orbiq_open_options_t& opts,
        std::string*                err_out = nullptr
    ) override;

    void close() noexcept override;
    bool is_loaded() const noexcept override { return loaded_.load(std::memory_order_acquire); }

    ModelCapabilities  capabilities() const noexcept override;
    orbiq_model_info_t model_info() const noexcept override;
    orbiq_telemetry_t  last_telemetry() const noexcept override;

    orbiq_status_t verify_weights(
        bool         full_sha256,
        std::string* err_out = nullptr
    ) const override;

    orbiq_status_t synthesize_tts(
        const TtsRequest&    req,
        orbiq_pcm_callback_t pcm_cb,
        void*                user_data,
        orbiq_telemetry_t*   out_telemetry,
        std::string*         err_out = nullptr
    ) override;

    orbiq_status_t synthesize_tts_cancellable(
        const TtsRequest&    req,
        orbiq_pcm_callback_t pcm_cb,
        void*                user_data,
        std::atomic<bool>*   cancel_flag,
        orbiq_telemetry_t*   out_telemetry,
        std::string*         err_out = nullptr
    ) override;

    orbiq_status_t generate_text(
        const TextGenRequest&  req,
        orbiq_token_callback_t tok_cb,
        void*                  user_data,
        orbiq_telemetry_t*     out_telemetry,
        std::string*           err_out = nullptr
    ) override;

    // Inspection & verification helpers (used by `test_drama3_runner` and `orbiq-bench`)
    const drama3::Drama3Config&     config() const noexcept { return cfg_; }
    const runtime::TierPlan&        tier_plan() const noexcept { return plan_; }
    const runtime::ExpertLruCache&  expert_cache() const noexcept { return expert_cache_; }
    const runtime::KvGdnPool&       kv_pool() const noexcept { return kv_pool_; }
    const runtime::RefPrefixCache&  ref_prefix_cache() const noexcept { return ref_prefix_cache_; }
    runtime::SchedulerStats         scheduler_stats() const noexcept { return scheduler_.stats(); }
    const tokenizer::BpeTokenizer&  tokenizer() const noexcept { return tokenizer_; }
    uint64_t                        peak_vram_bytes() const noexcept { return peak_vram_bytes_.load(std::memory_order_acquire); }
    uint64_t                        vram_used_bytes() const noexcept { return vram_used_bytes_.load(std::memory_order_acquire); }
    uint32_t                        max_observed_batch_size() const noexcept { return max_observed_batch_size_.load(std::memory_order_acquire); }
    uint64_t                        batched_decode_steps() const noexcept { return batched_decode_steps_.load(std::memory_order_acquire); }

    // Evaluates next-token semantic+EOS logits (`[4097]`) over a prompt token sequence.
    // Supports `force_sequential = true` (chunk=1) vs `false` (batched chunk=32) for prefill parity testing.
    // `max_layers == 0` runs all 40 layers; `max_layers > 0` runs the first `max_layers` layers.
    orbiq_status_t eval_next_semantic_logits(
        std::span<const int32_t> token_ids,
        bool                     force_sequential,
        std::vector<float>&      out_logits,
        std::string*             err_out    = nullptr,
        uint32_t                 max_layers = 0u
    );

    // Encodes mono 44.1 kHz PCM float32 into `[out_frames, 10]` RVQ codes using transient `DacEncoder`
    // borrowing VRAM from `ExpertLruCache::make_dac_borrow_allocator()` (0 B VRAM leak).
    orbiq_status_t encode_reference_pcm(
        std::span<const float> pcm_44k1_mono,
        std::vector<int32_t>&  out_codes_tx10,
        uint32_t&              out_frames,
        std::string*           err_out = nullptr
    );

    // Same as `synthesize_tts()` while also capturing every emitted `[T, num_codebooks]` RVQ frame
    // into `out_codes_tx10` for bit-exact determinism & semantic entropy verification.
    orbiq_status_t synthesize_tts_with_codes(
        const TtsRequest&      req,
        std::vector<int32_t>&  out_codes_tx10,
        orbiq_pcm_callback_t   pcm_cb,
        void*                  user_data,
        orbiq_telemetry_t*     out_telemetry,
        std::string*           err_out = nullptr
    );

private:
    struct MissCand {
        uint32_t freq = 0u;
        uint32_t L    = 0u;
        uint32_t E    = 0u;
    };

    struct ResolvedRefContext {
        bool                                    has_any_ref      = false;
        bool                                    using_bytes      = false;
        bool                                    prefix_cache_hit = false;
        std::string                             wav_path;
        uint64_t                                file_size        = 0ULL;
        int64_t                                 mtime_ns         = 0LL;
        std::string                             bytes_sha256;
        size_t                                  bytes_len        = 0u;
        std::string                             ref_text;
        runtime::RefPrefixCacheKey              cache_key{};
        runtime::RefPrefixCacheEntry            cached_entry{};
        std::vector<tokenizer::Drama3Reference> refs;
    };

    struct BatchJob;

    orbiq_status_t build_ref_cache_key(
        const orbiq_tts_params_t& params,
        ResolvedRefContext&       out,
        std::string*              err_out
    );

    orbiq_status_t resolve_tts_reference(
        const orbiq_tts_params_t& params,
        ResolvedRefContext&       out,
        std::string*              err_out
    );

    orbiq_status_t encode_reference_pcm_direct(
        std::span<const float> pcm_44k1_mono,
        std::vector<int32_t>&  out_codes_tx10,
        uint32_t&              out_frames,
        std::string*           err_out
    );

    orbiq_status_t eval_next_semantic_logits_direct(
        std::span<const int32_t> token_ids,
        bool                     force_sequential,
        std::vector<float>&      out_logits,
        std::string*             err_out,
        uint32_t                 max_layers
    );

    orbiq_status_t bridge_mtp_after_prefix(
        drama3::Drama3ExecContext&          ctx,
        uint32_t                            slot_idx,
        const tokenizer::Drama3PromptMatrix& pm,
        cuda::StreamHandle                  stream,
        std::string*                        err_out
    );

    void capture_ref_prefix_snapshot(
        uint32_t                       slot_idx,
        uint32_t                       prefix_rows,
        const ResolvedRefContext&      base_ref_ctx,
        const tokenizer::Drama3Reference& ref0,
        cuda::StreamHandle             stream
    );

    orbiq_status_t synthesize_tts_single_pass(
        std::string_view                           text_utf8,
        const orbiq_tts_params_t&                  params,
        std::span<const tokenizer::Drama3Reference> refs,
        const ResolvedRefContext&                  base_ref_ctx,
        std::vector<int32_t>*                      out_codes_tx10,
        std::vector<float>*                        out_pcm,
        orbiq_pcm_callback_t                       pcm_cb,
        void*                                      user_data,
        std::atomic<bool>*                         cancel_flag,
        orbiq_telemetry_t*                         out_telemetry,
        drama3::DecodeGuard*                       guard_opt,
        std::string*                               err_out
    );

    orbiq_status_t synthesize_tts_impl(
        const TtsRequest&     req,
        std::vector<int32_t>* out_codes_tx10,
        orbiq_pcm_callback_t  pcm_cb,
        void*                 user_data,
        std::atomic<bool>*    cancel_flag,
        orbiq_telemetry_t*    out_telemetry,
        std::string*          err_out
    );

    orbiq_status_t submit_batch_job(std::shared_ptr<BatchJob> job);
    void           batch_worker_loop() noexcept;
    void           stop_batch_worker() noexcept;

    drama3::Drama3ExecContext make_exec_ctx() noexcept;
    void track_vram_peak() noexcept;
    void record_last_telemetry(const orbiq_telemetry_t& tel) noexcept;
    orbiq_status_t bulk_promote_hot_experts(cuda::StreamHandle stream, uint32_t max_swaps, std::string* err_out);
    orbiq_status_t process_step_topk_and_promote(
        cuda::StreamHandle stream, uint32_t batch_lanes,
        drama3::Drama3ProfileStats* prof, uint32_t* out_promoted, std::string* err_out);
    orbiq_status_t process_step_topk_and_promote_staged(
        cuda::StreamHandle stream, const int32_t* topk_ids_host, uint32_t batch_lanes,
        drama3::Drama3ProfileStats* prof, std::vector<uint32_t>* out_evicted_slots,
        uint32_t* out_promoted, std::string* err_out);
    orbiq_status_t process_step_topk_internal(
        cuda::StreamHandle stream, const int32_t* topk_ids_host, uint32_t batch_lanes,
        drama3::Drama3ProfileStats* prof, bool staged, std::vector<uint32_t>* out_evicted_slots,
        uint32_t* out_promoted, std::string* err_out);
    std::atomic<bool>            loaded_{false};
    bool                         uva_zero_sync_mode_     = false;
    std::vector<uint32_t>        expert_freq_;
    std::vector<MissCand>        scratch_misses_;
    uint64_t                     decode_token_counter_ = 0ULL;
    orbiq_open_options_t         opts_{};
    drama3::Drama3Config         cfg_{};
    runtime::TierPlan            plan_{};

    format::OmoeReader           omoe_reader_;
    format::TorchZipReader       codec_zip_;
    tokenizer::BpeTokenizer      tokenizer_;

    cuda::CudaDriver             driver_;
    cuda::PtxKernelRegistry      ptx_registry_;
    std::unique_ptr<cuda::CudaCodecBackend> codec_backend_;
    cuda::CudaOpsDispatcher      ops_;

    drama3::Drama3Weights        weights_;
    drama3::Drama3Workspace      ws_;

    runtime::PinnedExpertStore   expert_store_;
    runtime::ExpertLruCache      expert_cache_;
    runtime::AsyncExpertDma      async_dma_;
    runtime::KvGdnPool           kv_pool_;
    runtime::CudaGraphCache      graph_cache_;
    runtime::ContinuousBatchScheduler scheduler_;

    audio::CausalDacCodec        dac_codec_;
    std::vector<std::unique_ptr<audio::IAudioStreamState>> dac_states_;
    bool                         has_dac_         = false;
    uint32_t                     dac_chunk_frames_ = 16u;
    cuda::DeviceBuffer           d_dac_codes_;
    cuda::DeviceBuffer           d_dac_pcm_;
    cuda::PinnedBuffer           h_dac_pcm_;
    cuda::DeviceBuffer           d_slot_last_h_final_;

    cuda::CudaStream             compute_stream_;
    cuda::CudaStream             dac_stream_;
    cuda::CudaEvent              dac_done_ev_;

    runtime::RefPrefixCache      ref_prefix_cache_;

    std::mutex                   batch_mu_;
    std::condition_variable      batch_cv_;
    std::deque<std::shared_ptr<BatchJob>> batch_queue_;
    std::atomic<bool>            batch_stop_{false};
    std::thread                  batch_worker_thread_;

    std::atomic<uint64_t>        vram_free_at_open_{0ULL};
    std::atomic<uint64_t>        vram_total_at_open_{0ULL};
    std::atomic<uint64_t>        vram_used_bytes_{0ULL};
    std::atomic<uint64_t>        peak_vram_bytes_{0ULL};
    std::atomic<uint32_t>        max_observed_batch_size_{0u};
    std::atomic<uint64_t>        batched_decode_steps_{0ULL};
    mutable std::mutex           telemetry_mu_;
    orbiq_telemetry_t            last_telemetry_{};
};

// Locked factory function for Layer 5 (`src/api/engine_impl.cpp`) -> Layer 4 (`Drama3Runner`).
std::unique_ptr<IModelRunner> create_drama3_runner();

} // namespace orbiq::models

#endif // ORBIQ_MODELS_DRAMA3_DRAMA3_RUNNER_H
