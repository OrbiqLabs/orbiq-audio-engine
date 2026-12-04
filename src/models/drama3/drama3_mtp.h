#ifndef ORBIQ_MODELS_DRAMA3_DRAMA3_MTP_H
#define ORBIQ_MODELS_DRAMA3_DRAMA3_MTP_H

#include "models/drama3/drama3_prefill.h"
#include "runtime/cuda_graph_cache.h"

#include <cstdint>
#include <string>

namespace orbiq::models::drama3 {

// Batched MTP teacher-forcing prefill for `n_mtp` rows starting at `start_pos` (`[start_pos, start_pos + n_mtp)`).
// Reads backbone final hidden states from `ws.d_h_final[0..n_mtp-1]` and appends to MTP KV cache layers `10..22`.
orbiq_status_t run_mtp_prefill_chunk(
    Drama3ExecContext& ctx,
    uint32_t           slot_idx,
    uint32_t           start_pos,
    uint32_t           n_mtp,
    const int64_t*     pm_data,
    uint32_t           pm_cols,
    cuda::StreamHandle stream,
    std::string*       err_out = nullptr
);

// Single-frame 13-layer Codebook-MTP decode step at `pos` (`seq_len = pos + 1`).
// - `h_normed_f32`: backbone final RMS-normalized hidden state `[H]` on GPU.
// - `c0`: semantic codebook-0 index (`0..4095`), `is_sem`: true for audio frames, false for pure-text bridge.
// - `unseen_host_or_null`: optional host `[H]` FP32 sum of unseen codebooks `2..9` from previous semantic frame.
// - If `teacher_c_res != nullptr`: teacher-forces residual codebooks `1..9` without sampling (for prefix-cache bridge).
// - If `teacher_c_res == nullptr`: samples all 9 residual codebooks `1..9` on GPU (zero intermediate host sync!)
//   and writes clamped `[0..res_vocab-1]` codes into `out_c_res[0..n_res-1]`.
orbiq_status_t run_mtp_decode_step(
    Drama3ExecContext& ctx,
    uint32_t           slot_idx,
    uint32_t           pos,
    cuda::DevicePtr    h_normed_f32,
    int32_t            c0,
    bool               is_sem,
    const float*       unseen_host_or_null,
    float              temperature,
    int32_t            top_k,
    float              top_p,
    int32_t*                 out_c_res,
    const int32_t*           teacher_c_res,
    cuda::StreamHandle       stream,
    std::string*             err_out     = nullptr,
    runtime::CudaGraphCache* graph_cache = nullptr
);

} // namespace orbiq::models::drama3

#endif // ORBIQ_MODELS_DRAMA3_DRAMA3_MTP_H
