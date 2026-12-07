#include "tokenizer/text_chunker.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstring>

namespace orbiq::tokenizer {
namespace {

bool is_ascii_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

std::string_view trim_ascii_ws(std::string_view sv) noexcept {
    size_t b = 0u;
    while (b < sv.size() && is_ascii_ws(sv[b])) ++b;
    size_t e = sv.size();
    while (e > b && is_ascii_ws(sv[e - 1u])) --e;
    return sv.substr(b, e - b);
}

// Decodes one UTF-8 codepoint and advances `pos` across valid UTF-8 byte sequences (or 1 byte on invalid).
uint32_t decode_utf8_cp(std::string_view s, size_t& pos) noexcept {
    if (pos >= s.size()) return 0u;
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        ++pos;
        return b0;
    }
    auto is_cont = [](uint8_t b) noexcept { return (b & 0xC0u) == 0x80u; };
    if (b0 >= 0xC2u && b0 <= 0xDFu && pos + 1u < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        if (is_cont(b1)) {
            pos += 2u;
            return (static_cast<uint32_t>(b0 & 0x1Fu) << 6) | static_cast<uint32_t>(b1 & 0x3Fu);
        }
    } else if (b0 >= 0xE0u && b0 <= 0xEFu && pos + 2u < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
        if (is_cont(b1) && is_cont(b2)) {
            const uint32_t cp =
                (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                static_cast<uint32_t>(b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                pos += 3u;
                return cp;
            }
        }
    } else if (b0 >= 0xF0u && b0 <= 0xF4u && pos + 3u < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3u]);
        if (is_cont(b1) && is_cont(b2) && is_cont(b3)) {
            const uint32_t cp =
                (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                static_cast<uint32_t>(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                pos += 4u;
                return cp;
            }
        }
    }
    ++pos;
    return 0xFFFDu;
}

uint32_t count_utf8_codepoints(std::string_view s) noexcept {
    uint32_t n = 0u;
    size_t pos = 0u;
    while (pos < s.size()) {
        (void)decode_utf8_cp(s, pos);
        ++n;
    }
    return n;
}

// Strict `<|speaker:<digits>|>` matcher; rejects all other `<|...|>` control tags.
bool match_speaker_tag_strict(
    std::string_view    s,
    size_t              pos,
    const BpeTokenizer* tok,
    size_t&             out_len
) noexcept {
    constexpr std::string_view kPrefix = "<|speaker:";
    if (pos + kPrefix.size() + 3u > s.size()) return false;
    if (s.compare(pos, kPrefix.size(), kPrefix) != 0) return false;
    size_t p = pos + kPrefix.size();
    const size_t digits_start = p;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
        ++p;
    }
    if (p == digits_start || (p - digits_start) > 4u || p + 1u >= s.size()) return false;
    if (s[p] != '|' || s[p + 1u] != '>') return false;
    const size_t len = (p + 2u) - pos;
    if (tok != nullptr && tok->is_loaded()) {
        if (tok->token_to_id(s.substr(pos, len)) < 0) return false;
    }
    out_len = len;
    return true;
}

// Matches any `<|...|>` token span up to 48 bytes so we never split inside a tag.
bool match_any_angle_tag(std::string_view s, size_t pos, size_t& out_len) noexcept {
    if (pos + 4u > s.size() || s[pos] != '<' || s[pos + 1u] != '|') return false;
    const size_t max_end = std::min(s.size(), pos + 48u);
    for (size_t p = pos + 2u; p + 1u < max_end; ++p) {
        if (is_ascii_ws(s[p])) return false;
        if (s[p] == '|' && s[p + 1u] == '>') {
            out_len = (p + 2u) - pos;
            return true;
        }
    }
    return false;
}

bool starts_with_speaker_tag(std::string_view s, const BpeTokenizer* tok) noexcept {
    const std::string_view t = trim_ascii_ws(s);
    size_t len = 0u;
    return match_speaker_tag_strict(t, 0u, tok, len);
}

bool is_only_speaker_tags_and_ws(std::string_view s, const BpeTokenizer* tok) noexcept {
    size_t pos = 0u;
    while (pos < s.size()) {
        if (is_ascii_ws(s[pos])) {
            ++pos;
            continue;
        }
        size_t len = 0u;
        if (match_speaker_tag_strict(s, pos, tok, len)) {
            pos += len;
            continue;
        }
        return false;
    }
    return true;
}

std::string track_last_speaker_tag(
    std::string_view    s,
    std::string_view    current_tag,
    const BpeTokenizer* tok
) {
    std::string active(current_tag);
    for (size_t pos = 0u; pos < s.size();) {
        size_t len = 0u;
        if (s[pos] == '<' && match_speaker_tag_strict(s, pos, tok, len)) {
            active.assign(s.substr(pos, len));
            pos += len;
        } else {
            ++pos;
        }
    }
    return active;
}

bool is_closing_quote_or_paren_ascii(char c) noexcept {
    return c == '"' || c == '\'' || c == ')' || c == ']';
}

// Consumes trailing closing quotes/parens (ASCII or UTF-8 `”`, `’`, `»`, `」`, `』`) right after sentence punctuation.
size_t advance_closing_quotes(std::string_view s, size_t pos) noexcept {
    while (pos < s.size()) {
        if (is_closing_quote_or_paren_ascii(s[pos])) {
            ++pos;
            continue;
        }
        size_t next = pos;
        const uint32_t cp = decode_utf8_cp(s, next);
        if (cp == 0x201Du || cp == 0x2019u || cp == 0x00BBu || cp == 0x300Du || cp == 0x300Fu) {
            pos = next;
            continue;
        }
        break;
    }
    return pos;
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return true;
}

bool is_protected_abbreviation_before_dot(std::string_view s, size_t dot_pos) noexcept {
    // Extract the contiguous token immediately before `dot_pos` (stopping at whitespace or opening quote/paren).
    size_t tok_start = dot_pos;
    while (tok_start > 0u) {
        const char ch = s[tok_start - 1u];
        if (is_ascii_ws(ch) || ch == '(' || ch == '[' || ch == '"' || ch == '\'' ||
            ch == ',' || ch == ';' || ch == ':') {
            break;
        }
        --tok_start;
    }
    if (tok_start == dot_pos) return false;
    const std::string_view word = s.substr(tok_start, dot_pos - tok_start);

    // Single ASCII letter initial (e.g., `J. K. Rowling`, `Q. 1`, `P. 2`)
    if (word.size() == 1u && std::isalpha(static_cast<unsigned char>(word[0]))) {
        return true;
    }

    // Multi-dot acronyms/abbreviations without spaces: only protect single-letter dotted
    // segments (`e.g.`, `i.e.`, `U.S.A.`, `a.m.`, `p.m.`), so sentence endings after
    // `TP.HCM.`, `v0.1.1.`, and `3.14.` split cleanly.
    if (word.find('.') != std::string_view::npos) {
        bool all_single_alpha_segments = true;
        size_t seg_len = 0u;
        for (size_t i = 0u; i < word.size(); ++i) {
            const unsigned char ch = static_cast<unsigned char>(word[i]);
            if (ch == '.') {
                if (seg_len != 1u) {
                    all_single_alpha_segments = false;
                    break;
                }
                seg_len = 0u;
            } else if (std::isalpha(ch)) {
                ++seg_len;
                if (seg_len > 1u) {
                    all_single_alpha_segments = false;
                    break;
                }
            } else {
                all_single_alpha_segments = false;
                break;
            }
        }
        return all_single_alpha_segments && seg_len == 1u;
    }

    // Protect `"No."` only when capitalized or followed by whitespace + digit (never lowercase `"I said no."`)
    if (ascii_iequals(word, "no")) {
        if (word[0] == 'N') return true;
        size_t p = dot_pos + 1u;
        while (p < s.size() && is_ascii_ws(s[p])) ++p;
        return (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p])) != 0);
    }

    static constexpr std::array<std::string_view, 50> kAbbrevs = {
        // English titles & abbreviations
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "rev",
        "gen", "col", "lt", "sgt", "capt", "vs", "etc", "eg", "ie", "fig",
        "eq", "vol", "approx", "est", "inc", "ltd", "co", "corp",
        "jan", "feb", "mar", "apr", "aug", "sept", "sep", "oct", "nov", "dec",
        // Vietnamese titles & administrative abbreviations
        "ths", "ts", "gs", "pgs", "bs", "ks", "cn", "tp", "tt", "tx",
        "vd", "tr"
    };
    for (std::string_view ab : kAbbrevs) {
        if (ascii_iequals(word, ab)) return true;
    }
    return false;
}

bool is_protected_dot(std::string_view s, size_t dot_pos) noexcept {
    // 1. Ellipsis (`...`): never split mid-ellipsis; the final `.` before whitespace acts as Sentence end.
    if (dot_pos + 1u < s.size() && s[dot_pos + 1u] == '.') {
        return true;
    }

    // 2. Digit `.` digit (decimals / version strings like `3.14`, `v0.1.1`) or non-space right after dot (`TP.HCM`)
    if (dot_pos + 1u < s.size()) {
        const unsigned char next_ch = static_cast<unsigned char>(s[dot_pos + 1u]);
        if (!is_ascii_ws(static_cast<char>(next_ch)) &&
            !is_closing_quote_or_paren_ascii(static_cast<char>(next_ch))) {
            // Check for UTF-8 closing quote right after dot (`."` / `.”`)
            size_t tmp = dot_pos + 1u;
            const uint32_t ncp = decode_utf8_cp(s, tmp);
            if (ncp != 0x201Du && ncp != 0x2019u && ncp != 0x00BBu &&
                ncp != 0x300Du && ncp != 0x300Fu) {
                return true;
            }
        }
    }

    // 3. Common EN/VI abbreviations (`Mr.`, `Mrs.`, `Dr.`, `ThS.`, `e.g.`)
    if (is_protected_abbreviation_before_dot(s, dot_pos)) {
        return true;
    }

    return false;
}

enum class BoundaryKind : uint8_t {
    Word     = 1,
    Clause   = 2,
    Sentence = 3
};

struct SplitCandidate {
    size_t       end_pos    = 0u; // End of left chunk (before trailing whitespace)
    size_t       next_start = 0u; // Start of right chunk (after whitespace)
    BoundaryKind kind       = BoundaryKind::Word;
    uint32_t     codepoints = 0u; // UTF-8 codepoints in [0, end_pos)
};

std::vector<SplitCandidate> collect_boundaries(
    std::string_view    s,
    const BpeTokenizer* tok
) {
    std::vector<SplitCandidate> out;
    size_t pos = 0u;
    uint32_t cp_count = 0u;

    while (pos < s.size()) {
        // Never split inside `<|...|>` tags
        if (s[pos] == '<' && pos + 1u < s.size() && s[pos + 1u] == '|') {
            size_t tag_len = 0u;
            if (match_speaker_tag_strict(s, pos, tok, tag_len) ||
                match_any_angle_tag(s, pos, tag_len)) {
                cp_count += count_utf8_codepoints(s.substr(pos, tag_len));
                pos += tag_len;
                continue;
            }
        }

        if (is_ascii_ws(s[pos])) {
            const size_t ws_start = pos;
            const uint32_t ws_cp = cp_count;
            while (pos < s.size() && is_ascii_ws(s[pos])) {
                ++pos;
                ++cp_count;
            }
            if (ws_start > 0u && pos < s.size()) {
                out.push_back(SplitCandidate{ws_start, pos, BoundaryKind::Word, ws_cp});
            }
            continue;
        }

        const size_t cur = pos;
        const uint32_t cp = decode_utf8_cp(s, pos);
        ++cp_count;

        bool is_sentence = false;
        bool is_clause   = false;

        if (cp == '?' || cp == '!' || cp == 0x2026u /* … */) {
            is_sentence = true;
        } else if (cp == '.') {
            if (!is_protected_dot(s, cur)) {
                is_sentence = true;
            }
        } else if (cp == ';' || cp == ':' || cp == ',' || cp == 0x2014u /* — */ || cp == 0x2013u /* – */) {
            // Protect commas inside numbers (`1,000,000`)
            if (cp == ',' && cur > 0u && pos < s.size() &&
                std::isdigit(static_cast<unsigned char>(s[cur - 1u])) &&
                std::isdigit(static_cast<unsigned char>(s[pos]))) {
                is_clause = false;
            } else {
                is_clause = true;
            }
        }

        if (is_sentence || is_clause) {
            const size_t after_q = advance_closing_quotes(s, pos);
            if (after_q > pos) {
                cp_count += count_utf8_codepoints(s.substr(pos, after_q - pos));
                pos = after_q;
            }
            // Only record boundary if followed by whitespace or end-of-string
            if (pos >= s.size() || is_ascii_ws(s[pos])) {
                size_t next_s = pos;
                uint32_t next_cp = cp_count;
                while (next_s < s.size() && is_ascii_ws(s[next_s])) {
                    ++next_s;
                    ++next_cp;
                }
                if (next_s < s.size()) {
                    out.push_back(SplitCandidate{
                        pos,
                        next_s,
                        is_sentence ? BoundaryKind::Sentence : BoundaryKind::Clause,
                        cp_count
                    });
                }
                pos = next_s;
                cp_count = next_cp;
            }
        }
    }

    return out;
}

uint32_t count_tokens_for_chunk(
    const BpeTokenizer* tok,
    std::string_view    speaker_prefix,
    std::string_view    body
) {
    if (tok == nullptr || !tok->is_loaded()) return 0u;
    const uint32_t body_tokens = static_cast<uint32_t>(tok->encode(body, false).size());
    return body_tokens + (speaker_prefix.empty() ? 0u : 1u);
}

bool chunk_fits_budget(
    std::string_view     body,
    std::string_view     speaker_prefix,
    const ChunkerConfig& cfg,
    const BpeTokenizer*  tok
) {
    const uint32_t n_cp = count_utf8_codepoints(body);
    if (n_cp > cfg.target_max_chars) return false;
    if (tok != nullptr && tok->is_loaded() && cfg.max_chunk_tokens > 0u) {
        if (count_tokens_for_chunk(tok, speaker_prefix, body) > cfg.max_chunk_tokens) {
            return false;
        }
    }
    return true;
}

// Finds largest safe UTF-8 codepoint boundary <= max_chars (never splitting inside a UTF-8 codepoint or `<|...|>` tag).
size_t find_safe_cp_limit(std::string_view s, uint32_t max_chars) noexcept {
    size_t pos = 0u;
    uint32_t cps = 0u;
    size_t last_safe = 0u;
    while (pos < s.size()) {
        if (s[pos] == '<' && pos + 1u < s.size() && s[pos + 1u] == '|') {
            size_t tag_len = 0u;
            if (match_any_angle_tag(s, pos, tag_len)) {
                const uint32_t tag_cps = count_utf8_codepoints(s.substr(pos, tag_len));
                if (cps + tag_cps > max_chars && last_safe > 0u) break;
                pos += tag_len;
                cps += tag_cps;
                last_safe = pos;
                if (cps >= max_chars) break;
                continue;
            }
        }
        size_t next = pos;
        (void)decode_utf8_cp(s, next);
        if (cps + 1u > max_chars && last_safe > 0u) break;
        pos = next;
        ++cps;
        last_safe = pos;
        if (cps >= max_chars) break;
    }
    return (last_safe > 0u) ? last_safe : pos;
}

std::vector<std::string> split_paragraphs(std::string_view normalized) {
    std::vector<std::string> paras;
    size_t start = 0u;
    size_t pos = 0u;
    while (pos < normalized.size()) {
        if (normalized[pos] == '\n') {
            // Check for `\n[spaces/tabs]*\n`
            size_t p = pos + 1u;
            while (p < normalized.size() && (normalized[p] == ' ' || normalized[p] == '\t')) {
                ++p;
            }
            if (p < normalized.size() && normalized[p] == '\n') {
                while (p < normalized.size() &&
                       (normalized[p] == '\n' || normalized[p] == ' ' || normalized[p] == '\t')) {
                    ++p;
                }
                const std::string_view seg = trim_ascii_ws(normalized.substr(start, pos - start));
                if (!seg.empty()) paras.emplace_back(seg);
                start = p;
                pos = p;
                continue;
            }
        }
        ++pos;
    }
    if (start < normalized.size()) {
        const std::string_view seg = trim_ascii_ws(normalized.substr(start));
        if (!seg.empty()) paras.emplace_back(seg);
    }
    return paras;
}

bool is_vowel_cp(uint32_t cp) noexcept {
    // ASCII vowels (including 'y' for English words like "my", "happy", "rhythm")
    if (cp < 0x80u) {
        const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(cp)));
        return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
    }
    // Latin-1 / Latin Extended-A / Latin Extended Additional Vietnamese vowels
    static constexpr std::array<uint32_t, 134> kViVowels = {
        0x00C0u, 0x00C1u, 0x00C2u, 0x00C3u, 0x00C8u, 0x00C9u, 0x00CAu, 0x00CCu, 0x00CDu, 0x00D2u,
        0x00D3u, 0x00D4u, 0x00D5u, 0x00D9u, 0x00DAu, 0x00DDu, 0x00E0u, 0x00E1u, 0x00E2u, 0x00E3u,
        0x00E8u, 0x00E9u, 0x00EAu, 0x00ECu, 0x00EDu, 0x00F2u, 0x00F3u, 0x00F4u, 0x00F5u, 0x00F9u,
        0x00FAu, 0x00FDu, 0x0102u, 0x0103u, 0x0128u, 0x0129u, 0x0168u, 0x0169u, 0x01A0u, 0x01A1u,
        0x01AFu, 0x01B0u,
        // U+1EA0 .. U+1EF9 (Vietnamese precomposed vowels with tone marks)
        0x1EA0u, 0x1EA1u, 0x1EA2u, 0x1EA3u, 0x1EA4u, 0x1EA5u, 0x1EA6u, 0x1EA7u, 0x1EA8u, 0x1EA9u,
        0x1EAAu, 0x1EABu, 0x1EACu, 0x1EADu, 0x1EAEu, 0x1EAFu, 0x1EB0u, 0x1EB1u, 0x1EB2u, 0x1EB3u,
        0x1EB4u, 0x1EB5u, 0x1EB6u, 0x1EB7u, 0x1EB8u, 0x1EB9u, 0x1EBAu, 0x1EBBu, 0x1EBCu, 0x1EBDu,
        0x1EBEu, 0x1EBFu, 0x1EC0u, 0x1EC1u, 0x1EC2u, 0x1EC3u, 0x1EC4u, 0x1EC5u, 0x1EC6u, 0x1EC7u,
        0x1EC8u, 0x1EC9u, 0x1ECAu, 0x1ECBu, 0x1ECCu, 0x1ECDu, 0x1ECEu, 0x1ECFu, 0x1ED0u, 0x1ED1u,
        0x1ED2u, 0x1ED3u, 0x1ED4u, 0x1ED5u, 0x1ED6u, 0x1ED7u, 0x1ED8u, 0x1ED9u, 0x1EDAu, 0x1EDBu,
        0x1EDCu, 0x1EDDu, 0x1EDEu, 0x1EDFu, 0x1EE0u, 0x1EE1u, 0x1EE2u, 0x1EE3u, 0x1EE4u, 0x1EE5u,
        0x1EE6u, 0x1EE7u, 0x1EE8u, 0x1EE9u, 0x1EEAu, 0x1EEBu, 0x1EECu, 0x1EEDu, 0x1EEEu, 0x1EEFu,
        0x1EF0u, 0x1EF1u, 0x1EF2u, 0x1EF3u, 0x1EF4u, 0x1EF5u, 0x1EF6u, 0x1EF7u, 0x1EF8u, 0x1EF9u
    };
    for (uint32_t v : kViVowels) {
        if (cp == v) return true;
    }
    return false;
}

bool is_alnum_cp(uint32_t cp) noexcept {
    if (cp < 0x80u) {
        return std::isalnum(static_cast<unsigned char>(cp)) != 0;
    }
    // Non-ASCII letters (Vietnamese diacritics / Unicode letters outside punctuation/symbols)
    return cp >= 0x00C0u && cp != 0x2013u && cp != 0x2014u && cp != 0x2019u &&
           cp != 0x201Cu && cp != 0x201Du && cp != 0x2026u && cp != 0xFFFDu;
}

} // namespace

uint32_t TextChunker::estimate_syllables(std::string_view utf8_text) noexcept {
    uint32_t total = 0u;
    size_t pos = 0u;

    while (pos < utf8_text.size()) {
        // Skip `<|...|>` control tags completely so they do not inflate syllable estimates
        if (utf8_text[pos] == '<' && pos + 1u < utf8_text.size() && utf8_text[pos + 1u] == '|') {
            size_t tag_len = 0u;
            if (match_any_angle_tag(utf8_text, pos, tag_len)) {
                pos += tag_len;
                continue;
            }
        }
        if (is_ascii_ws(utf8_text[pos])) {
            ++pos;
            continue;
        }

        // Scan one whitespace-delimited token
        bool has_alnum = false;
        bool in_vowel  = false;
        uint32_t vowel_groups = 0u;
        uint32_t digit_count  = 0u;
        uint32_t alpha_count  = 0u;
        uint32_t last_cp      = 0u;
        bool     has_non_ascii = false;

        while (pos < utf8_text.size() && !is_ascii_ws(utf8_text[pos])) {
            if (utf8_text[pos] == '<' && pos + 1u < utf8_text.size() && utf8_text[pos + 1u] == '|') {
                size_t tag_len = 0u;
                if (match_any_angle_tag(utf8_text, pos, tag_len)) {
                    break;
                }
            }
            const uint32_t cp = decode_utf8_cp(utf8_text, pos);
            if (!is_alnum_cp(cp)) {
                // Punctuation inside token (e.g. hyphenated word or decimal `3.14`) breaks vowel run
                in_vowel = false;
                continue;
            }
            has_alnum = true;
            last_cp = cp;
            if (cp >= 0x80u) has_non_ascii = true;
            if (cp >= '0' && cp <= '9') {
                ++digit_count;
                in_vowel = false;
            } else {
                ++alpha_count;
                if (is_vowel_cp(cp)) {
                    if (!in_vowel) {
                        ++vowel_groups;
                        in_vowel = true;
                    }
                } else {
                    in_vowel = false;
                }
            }
        }

        if (!has_alnum) continue;

        uint32_t word_syl = vowel_groups;
        // English silent trailing 'e' heuristic (only for pure ASCII multi-vowel words like "make", "engine")
        if (!has_non_ascii && word_syl > 1u && alpha_count >= 3u &&
            (last_cp == 'e' || last_cp == 'E')) {
            --word_syl;
        }
        if (digit_count > 0u) {
            word_syl += std::max(1u, (digit_count + 1u) / 2u);
        }
        total += std::max(1u, word_syl);
    }

    return total;
}

std::vector<TextChunk> TextChunker::chunk(
    std::string_view     utf8_text,
    const ChunkerConfig& cfg,
    const BpeTokenizer*  tok
) {
    ChunkerConfig eff = cfg;
    if (eff.target_max_chars < 32u) eff.target_max_chars = 32u;
    if (eff.target_min_chars > eff.target_max_chars) {
        eff.target_min_chars = eff.target_max_chars / 2u;
    }

    // Normalize `\r\n` / `\r` -> `\n`
    std::string norm;
    norm.reserve(utf8_text.size());
    for (size_t i = 0u; i < utf8_text.size(); ++i) {
        if (utf8_text[i] == '\r') {
            if (i + 1u < utf8_text.size() && utf8_text[i + 1u] == '\n') ++i;
            norm.push_back('\n');
        } else {
            norm.push_back(utf8_text[i]);
        }
    }

    const std::string_view trimmed = trim_ascii_ws(norm);
    if (trimmed.empty()) return {};

    const std::vector<std::string> paragraphs = split_paragraphs(trimmed);
    if (paragraphs.empty()) return {};

    std::vector<TextChunk> out;
    std::string active_speaker;

    for (size_t pi = 0u; pi < paragraphs.size(); ++pi) {
        const std::string_view para = paragraphs[pi];
        if (eff.preserve_speaker_tags && is_only_speaker_tags_and_ws(para, tok)) {
            active_speaker = track_last_speaker_tag(para, active_speaker, tok);
            continue;
        }

        size_t start = 0u;
        while (start < para.size()) {
            const std::string_view rem = trim_ascii_ws(para.substr(start));
            if (rem.empty()) break;

            const bool need_prefix =
                eff.preserve_speaker_tags && !active_speaker.empty() && !starts_with_speaker_tag(rem, tok);
            const std::string_view prefix_sv = need_prefix ? std::string_view(active_speaker) : std::string_view{};

            // Fast check: does the entire remaining paragraph fit in one chunk?
            if (chunk_fits_budget(rem, prefix_sv, eff, tok)) {
                TextChunk c{};
                if (need_prefix) {
                    c.text.reserve(active_speaker.size() + 1u + rem.size());
                    c.text.append(active_speaker);
                    c.text.push_back(' ');
                    c.text.append(rem);
                } else {
                    c.text.assign(rem);
                }
                c.is_paragraph_end    = true;
                c.pause_after_ms      = eff.paragraph_pause_ms;
                c.estimated_syllables = estimate_syllables(c.text);
                if (eff.preserve_speaker_tags) {
                    active_speaker = track_last_speaker_tag(rem, active_speaker, tok);
                }
                out.push_back(std::move(c));
                break;
            }

            // Collect valid structural boundaries in `rem`
            const std::vector<SplitCandidate> cands = collect_boundaries(rem, tok);
            const uint32_t rem_cps = count_utf8_codepoints(rem);
            const uint32_t min_sent_cps = std::min<uint32_t>(eff.target_min_chars / 2u, 40u);
            const uint32_t min_clause_cps = std::max<uint32_t>(eff.target_min_chars / 2u, 40u);

            // Pick best candidate index that fits budget
            int chosen_idx = -1;
            auto pick_best = [&](BoundaryKind kind, uint32_t min_cps, uint32_t max_cps) -> int {
                int best = -1;
                for (int i = 0; i < static_cast<int>(cands.size()); ++i) {
                    const auto& cd = cands[static_cast<size_t>(i)];
                    if (cd.kind != kind) continue;
                    if (cd.codepoints < min_cps || cd.codepoints > max_cps) continue;
                    if (!chunk_fits_budget(rem.substr(0u, cd.end_pos), prefix_sv, eff, tok)) break;
                    best = i;
                }
                return best;
            };

            // Priority 1: Sentence boundary >= target_min_chars
            chosen_idx = pick_best(BoundaryKind::Sentence, eff.target_min_chars, eff.target_max_chars);
            // Priority 2: Sentence boundary >= min_sent_cps (prefer clean sentence break over splitting next sentence)
            if (chosen_idx < 0) {
                chosen_idx = pick_best(BoundaryKind::Sentence, min_sent_cps, eff.target_max_chars);
            }
            // Priority 3: Clause boundary >= min_clause_cps (avoid leaving tiny < 35-char orphan if balancing helps)
            if (chosen_idx < 0) {
                chosen_idx = pick_best(BoundaryKind::Clause, min_clause_cps, eff.target_max_chars);
                if (chosen_idx >= 0 && rem_cps > cands[static_cast<size_t>(chosen_idx)].codepoints &&
                    (rem_cps - cands[static_cast<size_t>(chosen_idx)].codepoints) < 35u) {
                    const uint32_t mid = rem_cps / 2u;
                    const int bal = pick_best(BoundaryKind::Clause, std::min(mid, 40u), mid + 30u);
                    if (bal >= 0) chosen_idx = bal;
                }
            }
            // Priority 4: Any sentence or clause boundary within budget
            if (chosen_idx < 0) {
                chosen_idx = pick_best(BoundaryKind::Sentence, 1u, eff.target_max_chars);
            }
            if (chosen_idx < 0) {
                chosen_idx = pick_best(BoundaryKind::Clause, 1u, eff.target_max_chars);
            }
            // Priority 5: Word boundary (prefer balanced split when close to end)
            if (chosen_idx < 0) {
                chosen_idx = pick_best(BoundaryKind::Word, 1u, eff.target_max_chars);
                if (chosen_idx >= 0 && rem_cps > cands[static_cast<size_t>(chosen_idx)].codepoints &&
                    (rem_cps - cands[static_cast<size_t>(chosen_idx)].codepoints) < 35u) {
                    const uint32_t mid = rem_cps / 2u;
                    const int bal = pick_best(BoundaryKind::Word, std::min(mid, 40u), mid + 30u);
                    if (bal >= 0) chosen_idx = bal;
                }
            }

            size_t piece_end = 0u;
            size_t next_off  = 0u;
            uint32_t pause_ms = eff.word_pause_ms;

            if (chosen_idx >= 0) {
                const auto& cd = cands[static_cast<size_t>(chosen_idx)];
                piece_end = cd.end_pos;
                next_off  = cd.next_start;
                if (cd.kind == BoundaryKind::Sentence) pause_ms = eff.sentence_pause_ms;
                else if (cd.kind == BoundaryKind::Clause) pause_ms = eff.clause_pause_ms;
                else pause_ms = eff.word_pause_ms;
            } else {
                // Pathological single token > target_max_chars with no spaces: split strictly on UTF-8 codepoint boundary
                piece_end = find_safe_cp_limit(rem, eff.target_max_chars);
                while (piece_end > 1u &&
                       !chunk_fits_budget(rem.substr(0u, piece_end), prefix_sv, eff, tok)) {
                    const uint32_t cur_cps = count_utf8_codepoints(rem.substr(0u, piece_end));
                    if (cur_cps <= 1u) break;
                    piece_end = find_safe_cp_limit(rem, cur_cps - std::max(1u, cur_cps / 8u));
                }
                next_off = piece_end;
                pause_ms = eff.word_pause_ms;
            }

            const std::string_view piece = trim_ascii_ws(rem.substr(0u, piece_end));
            if (!piece.empty() && !(eff.preserve_speaker_tags && is_only_speaker_tags_and_ws(piece, tok))) {
                TextChunk c{};
                if (need_prefix) {
                    c.text.reserve(active_speaker.size() + 1u + piece.size());
                    c.text.append(active_speaker);
                    c.text.push_back(' ');
                    c.text.append(piece);
                } else {
                    c.text.assign(piece);
                }
                c.is_paragraph_end    = false;
                c.pause_after_ms      = pause_ms;
                c.estimated_syllables = estimate_syllables(c.text);
                out.push_back(std::move(c));
            }

            if (eff.preserve_speaker_tags) {
                active_speaker = track_last_speaker_tag(rem.substr(0u, piece_end), active_speaker, tok);
            }

            // Advance `start` relative to `para` (`rem` starts inside `para` at `para.size() - rem.size()` or trimmed offset)
            const size_t rem_offset_in_para = static_cast<size_t>(rem.data() - para.data());
            start = rem_offset_in_para + next_off;
        }
    }

    if (!out.empty()) {
        out.back().pause_after_ms   = 0u;
        out.back().is_paragraph_end = true;
    }

    return out;
}

} // namespace orbiq::tokenizer
