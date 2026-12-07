#ifndef ORBIQ_TOKENIZER_TEXT_CHUNKER_H
#define ORBIQ_TOKENIZER_TEXT_CHUNKER_H

#include "tokenizer/bpe_tokenizer.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace orbiq::tokenizer {

struct ChunkerConfig {
    uint32_t target_min_chars      = 140u;
    uint32_t target_max_chars      = 240u;
    uint32_t max_chunk_tokens      = 100u; // Enforced when `tok != nullptr && tok->is_loaded()` (0 = disabled)
    uint32_t paragraph_pause_ms    = 450u;
    uint32_t sentence_pause_ms     = 280u;
    uint32_t clause_pause_ms       = 140u;
    uint32_t word_pause_ms         = 0u;
    bool     preserve_speaker_tags = true;
};

struct TextChunk {
    std::string text;
    uint32_t    pause_after_ms      = 0u;
    bool        is_paragraph_end    = false;
    uint32_t    estimated_syllables = 0u;
};

// Smart UTF-8 VI/EN speech text chunker:
//   - Priority boundaries: paragraph (`\n\n`) > sentence (`.`, `?`, `!`, `…`) > clause (`;`, `:`, `,`) > word
//   - Protects abbreviations (`Mr.`, `Mrs.`, `Dr.`, `TP.HCM`, `ThS.`, `e.g.`), decimals (`3.14`, `v0.1.1`),
//     and ellipses (`...`)
//   - Tracks active `<|speaker:N|>` tags across mid-turn splits while strictly rejecting non-speaker special tags
//   - Never splits mid-word or mid-UTF-8 codepoint
class TextChunker {
public:
    static std::vector<TextChunk> chunk(
        std::string_view     utf8_text,
        const ChunkerConfig& cfg = {},
        const BpeTokenizer*  tok = nullptr
    );

    static uint32_t estimate_syllables(std::string_view utf8_text) noexcept;
};

} // namespace orbiq::tokenizer

#endif // ORBIQ_TOKENIZER_TEXT_CHUNKER_H
