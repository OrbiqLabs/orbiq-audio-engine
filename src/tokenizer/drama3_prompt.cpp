#include "tokenizer/drama3_prompt.h"

#include <algorithm>
#include <cctype>

namespace orbiq::tokenizer {
namespace {

bool is_blank_utf8(std::string_view s) noexcept {
    for (unsigned char c : s) {
        if (c > 0x20u) return false;
    }
    return true;
}

bool match_speaker_tag(
    const BpeTokenizer& tok,
    std::string_view    s,
    size_t              pos,
    int32_t&            out_id,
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
    if (p == digits_start || p + 1u >= s.size()) return false;
    if (s[p] != '|' || s[p + 1u] != '>') return false;
    const size_t len = (p + 2u) - pos;
    const int32_t id = tok.token_to_id(s.substr(pos, len));
    if (id < 0) return false;
    out_id  = id;
    out_len = len;
    return true;
}

bool has_valid_speaker_tag(const BpeTokenizer& tok, std::string_view s) noexcept {
    for (size_t pos = 0u; pos < s.size(); ++pos) {
        if (s[pos] == '<') {
            int32_t id = -1;
            size_t len = 0u;
            if (match_speaker_tag(tok, s, pos, id, len)) return true;
        }
    }
    return false;
}

std::string with_speaker0_prefix(const BpeTokenizer& tok, std::string_view s) {
    if (has_valid_speaker_tag(tok, s)) return std::string(s);
    std::string out;
    out.reserve(14u + s.size());
    out.append("<|speaker:0|> ");
    out.append(s);
    return out;
}

std::vector<int32_t> encode_user_text_allow_speakers(
    const BpeTokenizer& tok,
    std::string_view    text
) {
    std::vector<int32_t> out;
    size_t pos = 0u;
    size_t seg_start = 0u;
    while (pos < text.size()) {
        int32_t spk_id = -1;
        size_t  spk_len = 0u;
        if (text[pos] == '<' && match_speaker_tag(tok, text, pos, spk_id, spk_len)) {
            if (pos > seg_start) {
                const auto seg = tok.encode(text.substr(seg_start, pos - seg_start), false);
                out.insert(out.end(), seg.begin(), seg.end());
            }
            out.push_back(spk_id);
            pos += spk_len;
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (seg_start < text.size()) {
        const auto seg = tok.encode(text.substr(seg_start), false);
        out.insert(out.end(), seg.begin(), seg.end());
    }
    return out;
}

} // namespace

orbiq_status_t Drama3PromptBuilder::build(
    const BpeTokenizer&              tok,
    std::string_view                 text_utf8,
    std::span<const Drama3Reference> references,
    Drama3PromptMatrix&              out,
    int32_t                          semantic_start_id,
    uint32_t                         num_codebooks,
    uint32_t                         max_seq_len,
    std::string*                     err_out
) {
    out = Drama3PromptMatrix{};
    out.cols = 1u + num_codebooks;

    if (!tok.is_loaded()) {
        if (err_out) *err_out = "Drama3PromptBuilder: tokenizer is not loaded";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (is_blank_utf8(text_utf8)) {
        if (err_out) *err_out = "Drama3PromptBuilder: prompt text must not be empty";
        return ORBIQ_ERR_INVALID_ARG;
    }
    if (num_codebooks == 0u || max_seq_len == 0u) {
        if (err_out) *err_out = "Drama3PromptBuilder: num_codebooks and max_seq_len must be > 0";
        return ORBIQ_ERR_INVALID_ARG;
    }

    auto append_ids = [&](const std::vector<int32_t>& ids) -> orbiq_status_t {
        if (static_cast<uint64_t>(out.rows) + ids.size() > max_seq_len) {
            if (err_out) *err_out = "Drama3PromptBuilder: prompt exceeds max_seq_len";
            return ORBIQ_ERR_INVALID_ARG;
        }
        const size_t old_r = out.rows;
        const size_t new_r = old_r + ids.size();
        out.is_vq_row.resize(new_r, 0u);
        out.data.resize(new_r * out.cols, 0);
        for (size_t i = 0u; i < ids.size(); ++i) {
            out.data[(old_r + i) * out.cols] = static_cast<int64_t>(ids[i]);
        }
        out.rows = static_cast<uint32_t>(new_r);
        return ORBIQ_OK;
    };

    auto append_vq = [&](const Drama3Reference& ref) -> orbiq_status_t {
        if (ref.n_frames == 0u) return ORBIQ_OK;
        if (ref.n_codebooks == 0u ||
            ref.codes_row_major.size() < static_cast<size_t>(ref.n_frames) * ref.n_codebooks) {
            if (err_out) *err_out = "Drama3PromptBuilder: malformed reference RVQ codes buffer";
            return ORBIQ_ERR_INVALID_ARG;
        }
        if (static_cast<uint64_t>(out.rows) + ref.n_frames > max_seq_len) {
            if (err_out) *err_out = "Drama3PromptBuilder: reference audio prompt exceeds max_seq_len";
            return ORBIQ_ERR_INVALID_ARG;
        }
        const size_t old_r = out.rows;
        const size_t new_r = old_r + ref.n_frames;
        out.is_vq_row.resize(new_r, 1u);
        out.data.resize(new_r * out.cols, 0);
        const uint32_t copy_cb = std::min(num_codebooks, ref.n_codebooks);
        for (uint32_t t = 0u; t < ref.n_frames; ++t) {
            const int32_t* src = ref.codes_row_major.data() + static_cast<size_t>(t) * ref.n_codebooks;
            int64_t* dst = out.data.data() + (old_r + t) * out.cols;
            dst[0] = static_cast<int64_t>(src[0]) + static_cast<int64_t>(semantic_start_id);
            for (uint32_t c = 0u; c < copy_cb; ++c) {
                dst[1u + c] = static_cast<int64_t>(src[c]);
            }
        }
        out.rows = static_cast<uint32_t>(new_r);
        return ORBIQ_OK;
    };

    orbiq_status_t st = append_ids(tok.encode("<|im_start|>system\n", true));
    if (st != ORBIQ_OK) return st;

    if (references.empty()) {
        st = append_ids(tok.encode("convert the provided text to speech", false));
        if (st != ORBIQ_OK) return st;
    } else {
        st = append_ids(tok.encode(
            "convert the provided text to speech reference to the following:", false));
        if (st != ORBIQ_OK) return st;

        for (size_t i = 0u; i < references.size(); ++i) {
            std::string seg =
                "\n\n[Reference " + std::to_string(i + 1u) + "]\nText: ";
            if (references[i].text.empty()) {
                seg.append("<|speaker:0|>\nSpeech: ");
            } else {
                seg.append(with_speaker0_prefix(tok, references[i].text));
                seg.append("\nSpeech: ");
            }
            st = append_ids(encode_user_text_allow_speakers(tok, seg));
            if (st != ORBIQ_OK) return st;
            st = append_vq(references[i]);
            if (st != ORBIQ_OK) return st;
        }
    }

    st = append_ids(tok.encode("<|im_end|>\n", true));
    if (st != ORBIQ_OK) return st;
    st = append_ids(tok.encode("<|im_start|>user\n", true));
    if (st != ORBIQ_OK) return st;

    out.prefix_rows = out.rows;

    st = append_ids(encode_user_text_allow_speakers(tok, with_speaker0_prefix(tok, text_utf8)));
    if (st != ORBIQ_OK) return st;
    st = append_ids(tok.encode("<|im_end|>\n", true));
    if (st != ORBIQ_OK) return st;
    st = append_ids(tok.encode("<|im_start|>assistant\n<|voice|>", true));
    return st;
}

orbiq_status_t Drama3PromptBuilder::build(
    const BpeTokenizer&                     tok,
    std::string_view                        text_utf8,
    std::optional<std::span<const int32_t>> ref_codes_opt,
    std::optional<std::string_view>         ref_text_opt,
    Drama3PromptMatrix&                     out,
    int32_t                                 semantic_start_id,
    uint32_t                                num_codebooks,
    uint32_t                                max_seq_len,
    std::string*                            err_out
) {
    std::vector<Drama3Reference> refs;
    if (ref_codes_opt.has_value() && !ref_codes_opt->empty()) {
        if (num_codebooks == 0u || (ref_codes_opt->size() % num_codebooks) != 0u) {
            if (err_out) {
                *err_out = "Drama3PromptBuilder: ref_codes length must be a multiple of num_codebooks";
            }
            return ORBIQ_ERR_INVALID_ARG;
        }
        Drama3Reference r{};
        if (ref_text_opt.has_value() && !ref_text_opt->empty()) {
            r.text = std::string(*ref_text_opt);
        }
        r.n_codebooks = num_codebooks;
        r.n_frames = static_cast<uint32_t>(ref_codes_opt->size() / num_codebooks);
        r.codes_row_major.assign(ref_codes_opt->begin(), ref_codes_opt->end());
        refs.push_back(std::move(r));
    }
    return build(tok, text_utf8, refs, out, semantic_start_id, num_codebooks, max_seq_len, err_out);
}

} // namespace orbiq::tokenizer
