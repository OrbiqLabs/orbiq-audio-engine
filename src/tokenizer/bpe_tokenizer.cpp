#include "tokenizer/bpe_tokenizer.h"

#include "core/json_reader.h"
#include "core/mmap_file.h"

#include <algorithm>
#include <cctype>
#include <limits>

namespace orbiq::tokenizer {
namespace {

uint32_t decode_utf8(std::string_view s, size_t& pos) noexcept {
    if (pos >= s.size()) return 0u;
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < s.size()) {
        const uint32_t cp =
            ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) |
            (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1u]) & 0x3Fu));
        pos += 2u;
        return cp;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2u < s.size()) {
        const uint32_t cp =
            ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
            ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1u]) & 0x3Fu)) << 6) |
            (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2u]) & 0x3Fu));
        pos += 3u;
        return cp;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3u < s.size()) {
        const uint32_t cp =
            ((static_cast<uint32_t>(b0 & 0x07u)) << 18) |
            ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1u]) & 0x3Fu)) << 12) |
            ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2u]) & 0x3Fu)) << 6) |
            (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 3u]) & 0x3Fu));
        pos += 4u;
        return cp;
    }
    ++pos;
    return b0;
}

void append_utf8(std::string& dst, uint32_t cp) {
    if (cp <= 0x7Fu) {
        dst.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool is_unicode_mark(uint32_t cp) noexcept {
    return (cp >= 0x0300u && cp <= 0x036Fu) ||
           (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
           (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

bool is_unicode_letter(uint32_t cp) noexcept {
    if (cp < 0x80u) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    }
    if (cp == 0xAAu || cp == 0xB5u || cp == 0xBAu) return true;
    if (cp >= 0xC0u && cp <= 0x02AFu) return (cp != 0xD7u && cp != 0xF7u);
    if (cp >= 0x0370u && cp <= 0x052Fu) {
        return (cp != 0x037Eu && cp != 0x0387u);
    }
    if (cp >= 0x0531u && cp <= 0x1DFFu) {
        return !is_unicode_mark(cp) && cp != 0x060Cu && cp != 0x061Bu && cp != 0x061Fu;
    }
    // Latin Extended Additional (Vietnamese precomposed accented vowels U+1E00..U+1EFF)
    if (cp >= 0x1E00u && cp <= 0x1FFFu) return true;
    // CJK, Hiragana, Katakana, Hangul
    if (cp >= 0x3040u && cp <= 0x30FFu) return true;
    if (cp >= 0x3400u && cp <= 0x4DBFu) return true;
    if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;
    if (cp >= 0xAC00u && cp <= 0xD7AFu) return true;
    if (cp >= 0xF900u && cp <= 0xFAFFu) return true;
    if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au)) return true;
    return false;
}

bool is_unicode_letter_or_mark(uint32_t cp) noexcept {
    return is_unicode_letter(cp) || is_unicode_mark(cp);
}

bool is_unicode_number(uint32_t cp) noexcept {
    if (cp >= '0' && cp <= '9') return true;
    if (cp >= 0xFF10u && cp <= 0xFF19u) return true;
    if (cp == 0xB2u || cp == 0xB3u || cp == 0xB9u || (cp >= 0xBCu && cp <= 0xBEu)) return true;
    return false;
}

bool is_unicode_ws(uint32_t cp) noexcept {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') {
        return true;
    }
    return cp == 0x85u || cp == 0xA0u || cp == 0x1680u ||
           (cp >= 0x2000u && cp <= 0x200Au) ||
           cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

bool is_newline(uint32_t cp) noexcept {
    return cp == '\r' || cp == '\n';
}

bool is_non_ws_letter_mark_num(uint32_t cp) noexcept {
    return !is_unicode_ws(cp) && !is_unicode_letter_or_mark(cp) && !is_unicode_number(cp);
}

} // namespace

void BpeTokenizer::init_byte_tables() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b)  direct[static_cast<size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;

    cp_to_byte_.clear();
    uint32_t extra = 0u;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[static_cast<size_t>(b)]
            ? static_cast<uint32_t>(b)
            : (256u + extra++);
        std::string u;
        append_utf8(u, cp);
        byte_to_utf8_[static_cast<size_t>(b)] = std::move(u);
        cp_to_byte_[cp]                       = static_cast<uint8_t>(b);
        byte_to_id_[static_cast<size_t>(b)]   = -1;
    }
}

void BpeTokenizer::insert_added_trie(std::string_view content, int32_t id) {
    if (content.empty()) return;
    if (added_trie_.empty()) added_trie_.emplace_back();
    uint32_t node = 0u;
    for (char ch : content) {
        const uint8_t b = static_cast<uint8_t>(ch);
        uint32_t next = 0u;
        bool found = false;
        for (const auto& [edge, target] : added_trie_[node].children) {
            if (edge == b) {
                next = target;
                found = true;
                break;
            }
        }
        if (!found) {
            next = static_cast<uint32_t>(added_trie_.size());
            added_trie_[node].children.emplace_back(b, next);
            added_trie_.emplace_back();
        }
        node = next;
    }
    added_trie_[node].token_id = id;
}

bool BpeTokenizer::match_added_longest(
    std::string_view text,
    size_t           pos,
    int32_t&         out_id,
    size_t&          out_len
) const noexcept {
    if (added_trie_.empty() || pos >= text.size()) return false;
    uint32_t node = 0u;
    int32_t best_id = -1;
    size_t  best_len = 0u;
    size_t  p = pos;
    while (p < text.size()) {
        const uint8_t b = static_cast<uint8_t>(text[p]);
        bool found = false;
        for (const auto& [edge, target] : added_trie_[node].children) {
            if (edge == b) {
                node = target;
                found = true;
                break;
            }
        }
        if (!found) break;
        ++p;
        if (added_trie_[node].token_id >= 0) {
            best_id  = added_trie_[node].token_id;
            best_len = p - pos;
        }
    }
    if (best_id >= 0) {
        out_id  = best_id;
        out_len = best_len;
        return true;
    }
    return false;
}

orbiq_status_t BpeTokenizer::load_from_json(std::string_view json_bytes, std::string* err_out) {
    loaded_ = false;
    token_to_id_.clear();
    id_to_token_.clear();
    merges_.clear();
    added_trie_.clear();
    special_ids_.clear();
    init_byte_tables();

    core::JsonCursor cur(json_bytes);
    if (!cur.consume('{')) {
        if (err_out) *err_out = "BpeTokenizer: expected '{' at root of tokenizer.json";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    std::vector<std::pair<std::string, std::string>> raw_merges;
    int32_t max_id = -1;

    auto parse_vocab = [&]() -> bool {
        if (!cur.consume('{')) return false;
        if (cur.consume('}')) return true;
        token_to_id_.reserve(262144u);
        std::string tok;
        while (true) {
            if (!cur.parse_string(tok, err_out)) return false;
            if (!cur.consume(':')) return false;
            int64_t id = -1;
            if (!cur.parse_int64(id, err_out)) return false;
            if (id >= 0) {
                const int32_t iid = static_cast<int32_t>(id);
                token_to_id_.emplace(std::move(tok), iid);
                if (iid > max_id) max_id = iid;
            }
            if (cur.consume(',')) continue;
            if (cur.consume('}')) return true;
            return false;
        }
    };

    auto parse_merges = [&]() -> bool {
        if (!cur.consume('[')) return false;
        if (cur.consume(']')) return true;
        raw_merges.reserve(262144u);
        std::string a, b;
        while (true) {
            if (cur.peek() == '[') {
                cur.consume('[');
                if (!cur.parse_string(a, err_out)) return false;
                if (!cur.consume(',')) return false;
                if (!cur.parse_string(b, err_out)) return false;
                if (!cur.consume(']')) return false;
                raw_merges.emplace_back(std::move(a), std::move(b));
            } else {
                if (!cur.parse_string(a, err_out)) return false;
                const size_t sp = a.find(' ');
                if (sp != std::string::npos) {
                    raw_merges.emplace_back(a.substr(0u, sp), a.substr(sp + 1u));
                }
            }
            if (cur.consume(',')) continue;
            if (cur.consume(']')) return true;
            return false;
        }
    };

    auto parse_added = [&]() -> bool {
        if (!cur.consume('[')) return false;
        if (cur.consume(']')) return true;
        while (true) {
            if (!cur.consume('{')) return false;
            int32_t     at_id = -1;
            std::string at_content;
            bool        at_special = false;
            if (!cur.consume('}')) {
                std::string k;
                while (true) {
                    if (!cur.parse_string(k, err_out)) return false;
                    if (!cur.consume(':')) return false;
                    if (k == "id") {
                        int64_t id = -1;
                        if (!cur.parse_int64(id, err_out)) return false;
                        at_id = static_cast<int32_t>(id);
                    } else if (k == "content") {
                        if (!cur.parse_string(at_content, err_out)) return false;
                    } else if (k == "special") {
                        if (!cur.parse_bool(at_special, err_out)) return false;
                    } else {
                        if (!cur.skip_value(err_out)) return false;
                    }
                    if (cur.consume(',')) continue;
                    if (cur.consume('}')) break;
                    return false;
                }
            }
            if (at_id >= 0 && !at_content.empty()) {
                token_to_id_[at_content] = at_id;
                if (at_id > max_id) max_id = at_id;
                if (at_special) special_ids_.insert(at_id);
                insert_added_trie(at_content, at_id);
            }
            if (cur.consume(',')) continue;
            if (cur.consume(']')) return true;
            return false;
        }
    };

    std::string key;
    if (!cur.consume('}')) {
        while (true) {
            if (!cur.parse_string(key, err_out) || !cur.consume(':')) {
                return ORBIQ_ERR_CORRUPT_FORMAT;
            }
            if (key == "added_tokens") {
                if (!parse_added()) return ORBIQ_ERR_CORRUPT_FORMAT;
            } else if (key == "model") {
                if (!cur.consume('{')) return ORBIQ_ERR_CORRUPT_FORMAT;
                if (!cur.consume('}')) {
                    std::string mk;
                    while (true) {
                        if (!cur.parse_string(mk, err_out) || !cur.consume(':')) {
                            return ORBIQ_ERR_CORRUPT_FORMAT;
                        }
                        if (mk == "vocab") {
                            if (!parse_vocab()) return ORBIQ_ERR_CORRUPT_FORMAT;
                        } else if (mk == "merges") {
                            if (!parse_merges()) return ORBIQ_ERR_CORRUPT_FORMAT;
                        } else {
                            if (!cur.skip_value(err_out)) return ORBIQ_ERR_CORRUPT_FORMAT;
                        }
                        if (cur.consume(',')) continue;
                        if (cur.consume('}')) break;
                        return ORBIQ_ERR_CORRUPT_FORMAT;
                    }
                }
            } else {
                if (!cur.skip_value(err_out)) return ORBIQ_ERR_CORRUPT_FORMAT;
            }
            if (cur.consume(',')) continue;
            if (cur.consume('}')) break;
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
    }

    if (max_id < 0 || token_to_id_.empty()) {
        if (err_out) *err_out = "BpeTokenizer: empty vocabulary in tokenizer.json";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    id_to_token_.resize(static_cast<size_t>(max_id) + 1u);
    for (const auto& [tok, id] : token_to_id_) {
        if (id >= 0 && static_cast<size_t>(id) < id_to_token_.size()) {
            id_to_token_[static_cast<size_t>(id)] = tok;
        }
    }
    for (int b = 0; b < 256; ++b) {
        const auto it = token_to_id_.find(byte_to_utf8_[static_cast<size_t>(b)]);
        if (it != token_to_id_.end()) byte_to_id_[static_cast<size_t>(b)] = it->second;
    }

    merges_.reserve(raw_merges.size() * 2u + 1u);
    uint32_t rank = 0u;
    for (const auto& [lhs, rhs] : raw_merges) {
        const auto ita = token_to_id_.find(lhs);
        const auto itb = token_to_id_.find(rhs);
        const auto itm = token_to_id_.find(lhs + rhs);
        if (ita != token_to_id_.end() && itb != token_to_id_.end() && itm != token_to_id_.end()) {
            const uint64_t mk =
                (static_cast<uint64_t>(static_cast<uint32_t>(ita->second)) << 32) |
                static_cast<uint32_t>(itb->second);
            merges_.emplace(mk, MergeVal{rank, itm->second});
        }
        ++rank;
    }

    loaded_ = true;
    return ORBIQ_OK;
}

orbiq_status_t BpeTokenizer::load(const std::string& tokenizer_json_path, std::string* err_out) {
    core::MmapFile mf;
    const orbiq_status_t st = core::MmapFile::open_readonly(tokenizer_json_path, mf, err_out);
    if (st != ORBIQ_OK) return st;
    const std::string_view sv(reinterpret_cast<const char*>(mf.data()), mf.size());
    return load_from_json(sv, err_out);
}

int32_t BpeTokenizer::token_to_id(std::string_view tok) const noexcept {
    const auto it = token_to_id_.find(std::string(tok));
    return (it != token_to_id_.end()) ? it->second : -1;
}

std::string_view BpeTokenizer::id_to_token(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
    return id_to_token_[static_cast<size_t>(id)];
}

bool BpeTokenizer::is_special_token(int32_t id) const noexcept {
    return special_ids_.count(id) > 0u;
}

void BpeTokenizer::bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    std::vector<int32_t> syms;
    syms.reserve(piece.size());
    for (char ch : piece) {
        const int32_t bid = byte_to_id_[static_cast<uint8_t>(ch)];
        if (bid >= 0) syms.push_back(bid);
    }
    while (syms.size() >= 2u) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t   best_pos  = 0u;
        int32_t  best_id   = -1;
        for (size_t i = 0u; i + 1u < syms.size(); ++i) {
            const uint64_t k =
                (static_cast<uint64_t>(static_cast<uint32_t>(syms[i])) << 32) |
                static_cast<uint32_t>(syms[i + 1u]);
            const auto it = merges_.find(k);
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_pos  = i;
                best_id   = it->second.merged_id;
            }
        }
        if (best_id < 0) break;
        syms[best_pos] = best_id;
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_pos + 1u));
    }
    out.insert(out.end(), syms.begin(), syms.end());
}

// Exact 7-branch HuggingFace GPT-4 / Qwen / Drama-3 pretokenizer regex:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//   | \p{N}
//   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   | \s*[\r\n]+
//   | \s+(?!\S)
//   | \s+
void BpeTokenizer::pretokenize_and_encode(std::string_view plain, std::vector<int32_t>& out) const {
    size_t i = 0u;
    const size_t n = plain.size();
    while (i < n) {
        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (plain[i] == '\'' && i + 1u < n) {
            const char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(plain[i + 1u])));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                bpe_encode_piece(plain.substr(i, 2u), out);
                i += 2u;
                continue;
            }
            if (i + 2u < n) {
                const char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(plain[i + 2u])));
                if ((c1 == 'r' && c2 == 'e') ||
                    (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    bpe_encode_piece(plain.substr(i, 3u), out);
                    i += 3u;
                    continue;
                }
            }
        }

        const size_t start = i;
        size_t p = i;
        const uint32_t cp0 = decode_utf8(plain, p);

        // Branch 2a: [\p{L}\p{M}]+
        if (is_unicode_letter_or_mark(cp0)) {
            while (p < n) {
                size_t nxt = p;
                if (!is_unicode_letter_or_mark(decode_utf8(plain, nxt))) break;
                p = nxt;
            }
            bpe_encode_piece(plain.substr(start, p - start), out);
            i = p;
            continue;
        }

        // Branch 2b: [^\r\n\p{L}\p{N}][\p{L}\p{M}]+
        if (!is_newline(cp0) && !is_unicode_letter(cp0) && !is_unicode_number(cp0) && p < n) {
            size_t nxt = p;
            if (is_unicode_letter_or_mark(decode_utf8(plain, nxt))) {
                p = nxt;
                while (p < n) {
                    size_t n2 = p;
                    if (!is_unicode_letter_or_mark(decode_utf8(plain, n2))) break;
                    p = n2;
                }
                bpe_encode_piece(plain.substr(start, p - start), out);
                i = p;
                continue;
            }
        }

        // Branch 3: \p{N}
        if (is_unicode_number(cp0)) {
            bpe_encode_piece(plain.substr(start, p - start), out);
            i = p;
            continue;
        }

        // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (is_non_ws_letter_mark_num(cp0)) {
            while (p < n) {
                size_t nxt = p;
                if (!is_non_ws_letter_mark_num(decode_utf8(plain, nxt))) break;
                p = nxt;
            }
            while (p < n) {
                size_t nxt = p;
                if (!is_newline(decode_utf8(plain, nxt))) break;
                p = nxt;
            }
            bpe_encode_piece(plain.substr(start, p - start), out);
            i = p;
            continue;
        }
        if (cp0 == ' ' && p < n) {
            size_t nxt = p;
            if (is_non_ws_letter_mark_num(decode_utf8(plain, nxt))) {
                p = nxt;
                while (p < n) {
                    size_t n2 = p;
                    if (!is_non_ws_letter_mark_num(decode_utf8(plain, n2))) break;
                    p = n2;
                }
                while (p < n) {
                    size_t n2 = p;
                    if (!is_newline(decode_utf8(plain, n2))) break;
                    p = n2;
                }
                bpe_encode_piece(plain.substr(start, p - start), out);
                i = p;
                continue;
            }
        }

        // Branches 5, 6, 7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if (is_unicode_ws(cp0)) {
            // Scan maximal contiguous whitespace run and track the last newline end.
            size_t ws_end = p;
            size_t last_nl_end = is_newline(cp0) ? p : 0u;
            size_t prev_ws_end = start;
            while (ws_end < n) {
                size_t nxt = ws_end;
                const uint32_t c2 = decode_utf8(plain, nxt);
                if (!is_unicode_ws(c2)) break;
                prev_ws_end = ws_end;
                ws_end = nxt;
                if (is_newline(c2)) last_nl_end = ws_end;
            }

            // Branch 5: \s*[\r\n]+
            if (last_nl_end > start) {
                bpe_encode_piece(plain.substr(start, last_nl_end - start), out);
                i = last_nl_end;
                continue;
            }

            // Branch 6: \s+(?!\S)
            if (ws_end == n) {
                bpe_encode_piece(plain.substr(start, ws_end - start), out);
                i = ws_end;
                continue;
            }
            if (prev_ws_end > start) {
                // At least 2 whitespace codepoints followed by \S -> emit all but last ws.
                bpe_encode_piece(plain.substr(start, prev_ws_end - start), out);
                i = prev_ws_end;
                continue;
            }

            // Branch 7: single \s followed by \S (e.g. ' ' before a digit)
            bpe_encode_piece(plain.substr(start, ws_end - start), out);
            i = ws_end;
            continue;
        }

        // Fallback: single codepoint (should never be hit since branches cover all codepoints).
        bpe_encode_piece(plain.substr(start, p - start), out);
        i = p;
    }
}

std::vector<int32_t> BpeTokenizer::encode(std::string_view utf8_text, bool allow_special) const {
    std::vector<int32_t> out;
    if (!loaded_ || utf8_text.empty()) return out;

    if (!allow_special || added_trie_.empty()) {
        pretokenize_and_encode(utf8_text, out);
        return out;
    }

    size_t pos = 0u;
    size_t seg_start = 0u;
    while (pos < utf8_text.size()) {
        int32_t matched_id = -1;
        size_t  matched_len = 0u;
        if (match_added_longest(utf8_text, pos, matched_id, matched_len)) {
            if (pos > seg_start) {
                pretokenize_and_encode(utf8_text.substr(seg_start, pos - seg_start), out);
            }
            out.push_back(matched_id);
            pos += matched_len;
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (seg_start < utf8_text.size()) {
        pretokenize_and_encode(utf8_text.substr(seg_start), out);
    }
    return out;
}

std::string BpeTokenizer::decode(std::span<const int32_t> ids, bool skip_special) const {
    std::string out;
    if (!loaded_ || ids.empty()) return out;

    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) continue;
        if (skip_special && is_special_token(id)) continue;
        const std::string& tok = id_to_token_[static_cast<size_t>(id)];
        if (is_special_token(id)) {
            out.append(tok);
            continue;
        }
        size_t p = 0u;
        while (p < tok.size()) {
            const size_t before = p;
            const uint32_t cp = decode_utf8(tok, p);
            const auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out.append(tok.data() + before, p - before);
            }
        }
    }
    return out;
}

} // namespace orbiq::tokenizer
