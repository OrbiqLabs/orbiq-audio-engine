#ifndef ORBIQ_TOKENIZER_DRAMA3_PROMPT_H
#define ORBIQ_TOKENIZER_DRAMA3_PROMPT_H

#include "orbiq/engine.h"
#include "tokenizer/bpe_tokenizer.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace orbiq::tokenizer {

// Voice-cloning reference audio RVQ codes (`[n_frames, n_codebooks]`) + optional transcript.
struct Drama3Reference {
    std::string          text;
    std::vector<int32_t> codes_row_major;
    uint32_t             n_frames    = 0u;
    uint32_t             n_codebooks = 10u;
};

// Drama-3 `reference-bracket-v1` multimodal prompt matrix (`[rows, 1 + num_codebooks]`):
//   Col 0     : main token ID (`codes[t, 0] + semantic_start_id` for VQ rows)
//   Cols 1..C : `codes[t, 0..C-1]` for VQ rows, `0` for pure text rows
struct Drama3PromptMatrix {
    uint32_t             rows        = 0u;
    uint32_t             cols        = 11u;
    uint32_t             prefix_rows = 0u; // Row index immediately before user text (RefPrefixCache)
    std::vector<int64_t> data;
    std::vector<uint8_t> is_vq_row;
};

class Drama3PromptBuilder {
public:
    static constexpr int32_t  kDefaultSemanticStartId = 248099;
    static constexpr uint32_t kDefaultNumCodebooks    = 10u;
    static constexpr uint32_t kDefaultMaxSeqLen       = 8192u;

    static orbiq_status_t build(
        const BpeTokenizer&              tok,
        std::string_view                 text_utf8,
        std::span<const Drama3Reference> references,
        Drama3PromptMatrix&              out,
        int32_t                          semantic_start_id = kDefaultSemanticStartId,
        uint32_t                         num_codebooks     = kDefaultNumCodebooks,
        uint32_t                         max_seq_len       = kDefaultMaxSeqLen,
        std::string*                     err_out           = nullptr
    );

    static orbiq_status_t build(
        const BpeTokenizer&                     tok,
        std::string_view                        text_utf8,
        std::optional<std::span<const int32_t>> ref_codes_opt,
        std::optional<std::string_view>         ref_text_opt,
        Drama3PromptMatrix&                     out,
        int32_t                                 semantic_start_id = kDefaultSemanticStartId,
        uint32_t                                num_codebooks     = kDefaultNumCodebooks,
        uint32_t                                max_seq_len       = kDefaultMaxSeqLen,
        std::string*                            err_out           = nullptr
    );
};

} // namespace orbiq::tokenizer

#endif // ORBIQ_TOKENIZER_DRAMA3_PROMPT_H
