#ifndef ORBIQ_TOKENIZER_BPE_TOKENIZER_H
#define ORBIQ_TOKENIZER_BPE_TOKENIZER_H

#include "orbiq/engine.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace orbiq::tokenizer {

// Pure C++20 zero-dependency HuggingFace Byte-Level BPE tokenizer (`tokenizer.json`).
// Matches HuggingFace `tokenizers` bit-for-bit on UTF-8 English/Vietnamese diacritics
// and Drama-3 special/speaker control tags (`<|speaker:0|>`, `<|im_start|>`, `<|voice|>`).
class BpeTokenizer {
public:
    BpeTokenizer() = default;

    orbiq_status_t load(const std::string& tokenizer_json_path, std::string* err_out = nullptr);
    orbiq_status_t load_from_json(std::string_view json_bytes, std::string* err_out = nullptr);

    bool     is_loaded() const noexcept { return loaded_; }
    bool     has_nfc_normalizer() const noexcept { return normalize_nfc_; }
    uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(id_to_token_.size()); }

    std::vector<int32_t> encode(std::string_view utf8_text, bool allow_special = true) const;
    std::string          decode(std::span<const int32_t> ids, bool skip_special = false) const;

    int32_t          token_to_id(std::string_view tok) const noexcept;
    std::string_view id_to_token(int32_t id) const noexcept;
    bool             is_special_token(int32_t id) const noexcept;

private:
    struct StringViewHash {
        using is_transparent = void;
        size_t operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
        size_t operator()(const std::string& s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };

    struct StringViewEq {
        using is_transparent = void;
        bool operator()(std::string_view a, std::string_view b) const noexcept {
            return a == b;
        }
    };

    struct MergeVal {
        uint32_t rank      = 0u;
        int32_t  merged_id = -1;
    };

    struct TrieNode {
        std::vector<std::pair<uint8_t, uint32_t>> children;
        int32_t                                   token_id = -1;
    };

    void init_byte_tables();
    void insert_added_trie(std::string_view content, int32_t id);
    bool match_added_longest(std::string_view text, size_t pos,
                             int32_t& out_id, size_t& out_len) const noexcept;
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;
    void pretokenize_and_encode(std::string_view plain, std::vector<int32_t>& out) const;

    bool                                  loaded_        = false;
    bool                                  normalize_nfc_ = false;
    std::array<std::string, 256>          byte_to_utf8_{};
    std::array<int32_t, 256>              byte_to_id_{};
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    std::unordered_map<std::string, int32_t, StringViewHash, StringViewEq> token_to_id_;
    std::vector<std::string>                                               id_to_token_;
    std::unordered_map<uint64_t, MergeVal>                                 merges_;

    std::vector<TrieNode>       added_trie_;
    std::unordered_set<int32_t> added_ids_;
    std::unordered_set<int32_t> special_ids_;
};

} // namespace orbiq::tokenizer

#endif // ORBIQ_TOKENIZER_BPE_TOKENIZER_H
