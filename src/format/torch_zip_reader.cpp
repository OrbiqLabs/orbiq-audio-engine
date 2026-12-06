#include "format/torch_zip_reader.h"

#include "core/crc32.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <unordered_set>
#include <utility>

namespace orbiq::format {
namespace {

uint16_t rd_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

uint32_t rd_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t rd_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(rd_u32_le(p)) |
           (static_cast<uint64_t>(rd_u32_le(p + 4u)) << 32u);
}

struct ZipEntry {
    std::string name;
    uint16_t    method      = 0u;
    uint32_t    crc32       = 0u;
    uint64_t    data_offset = 0ULL;
    uint64_t    uncomp_size = 0ULL;
    uint64_t    comp_size   = 0ULL;
};

bool parse_zip_central_directory(
    const core::MmapFile&               mmap,
    std::vector<ZipEntry>&              out_entries,
    std::string*                        err_out
) {
    out_entries.clear();
    const uint8_t* base = mmap.data();
    const uint64_t fsz  = static_cast<uint64_t>(mmap.size());
    if (!base || fsz < 22u) {
        if (err_out) *err_out = "TorchZipReader: file too small to be a ZIP archive";
        return false;
    }

    // Locate EOCD signature 0x06054b50 searching backwards within max comment window.
    const uint64_t search_max = std::min<uint64_t>(fsz, 22u + 65535u);
    uint64_t eocd_off = UINT64_MAX;
    for (uint64_t back = 22u; back <= search_max; ++back) {
        const uint64_t pos = fsz - back;
        if (rd_u32_le(base + pos) == 0x06054b50u) {
            const uint16_t comment_len = rd_u16_le(base + pos + 20u);
            if (pos + 22u + comment_len == fsz) {
                eocd_off = pos;
                break;
            }
        }
    }
    if (eocd_off == UINT64_MAX) {
        if (err_out) *err_out = "TorchZipReader: ZIP End-of-Central-Directory not found";
        return false;
    }

    uint64_t cd_entries = rd_u16_le(base + eocd_off + 10u);
    uint64_t cd_size    = rd_u32_le(base + eocd_off + 12u);
    uint64_t cd_offset  = rd_u32_le(base + eocd_off + 16u);

    // Check optional ZIP64 EOCD locator right before EOCD.
    if (eocd_off >= 20u && rd_u32_le(base + eocd_off - 20u) == 0x07064b50u) {
        const uint64_t z64_off = rd_u64_le(base + eocd_off - 20u + 8u);
        if (z64_off > fsz || fsz - z64_off < 56u || rd_u32_le(base + z64_off) != 0x06064b50u) {
            if (err_out) *err_out = "TorchZipReader: invalid or out-of-bounds ZIP64 EOCD record";
            return false;
        }
        cd_entries = rd_u64_le(base + z64_off + 32u);
        cd_size    = rd_u64_le(base + z64_off + 40u);
        cd_offset  = rd_u64_le(base + z64_off + 48u);
    }

    if (cd_offset > fsz || cd_size > fsz - cd_offset) {
        if (err_out) *err_out = "TorchZipReader: central directory out of bounds";
        return false;
    }

    out_entries.reserve(static_cast<size_t>(std::min<uint64_t>(cd_entries, 100000u)));
    uint64_t p = cd_offset;
    const uint64_t cd_end = cd_offset + cd_size;

    for (uint64_t i = 0u; i < cd_entries; ++i) {
        if (p + 46u > cd_end || rd_u32_le(base + p) != 0x02014b50u) {
            if (err_out) *err_out = "TorchZipReader: corrupt central directory entry";
            return false;
        }
        const uint16_t method      = rd_u16_le(base + p + 10u);
        const uint32_t crc32       = rd_u32_le(base + p + 16u);
        uint64_t       comp_size   = rd_u32_le(base + p + 20u);
        uint64_t       uncomp_size = rd_u32_le(base + p + 24u);
        const uint16_t fname_len   = rd_u16_le(base + p + 28u);
        const uint16_t extra_len   = rd_u16_le(base + p + 30u);
        const uint16_t comment_len = rd_u16_le(base + p + 32u);
        uint64_t       local_off   = rd_u32_le(base + p + 42u);

        const uint64_t rec_len = 46u + static_cast<uint64_t>(fname_len) +
                                 static_cast<uint64_t>(extra_len) +
                                 static_cast<uint64_t>(comment_len);
        if (p + rec_len > cd_end) {
            if (err_out) *err_out = "TorchZipReader: truncated central directory record";
            return false;
        }

        std::string fname(reinterpret_cast<const char*>(base + p + 46u), fname_len);

        // Parse ZIP64 extended information extra field (header ID 0x0001) if needed.
        const uint8_t* ex = base + p + 46u + fname_len;
        size_t ex_pos = 0u;
        while (ex_pos + 4u <= extra_len) {
            const uint16_t tag = rd_u16_le(ex + ex_pos);
            const uint16_t sz  = rd_u16_le(ex + ex_pos + 2u);
            ex_pos += 4u;
            if (ex_pos + sz > extra_len) break;
            if (tag == 0x0001u) {
                size_t k = 0u;
                if (uncomp_size == 0xFFFFFFFFu && k + 8u <= sz) {
                    uncomp_size = rd_u64_le(ex + ex_pos + k);
                    k += 8u;
                }
                if (comp_size == 0xFFFFFFFFu && k + 8u <= sz) {
                    comp_size = rd_u64_le(ex + ex_pos + k);
                    k += 8u;
                }
                if (local_off == 0xFFFFFFFFu && k + 8u <= sz) {
                    local_off = rd_u64_le(ex + ex_pos + k);
                    k += 8u;
                }
            }
            ex_pos += sz;
        }

        // Validate local file header (`PK\x03\x04`) and compute exact data offset.
        if (local_off > fsz || 30u > fsz - local_off ||
            rd_u32_le(base + local_off) != 0x04034b50u) {
            if (err_out) *err_out = "TorchZipReader: corrupt local file header for " + fname;
            return false;
        }
        const uint16_t l_fname_len = rd_u16_le(base + local_off + 26u);
        const uint16_t l_extra_len = rd_u16_le(base + local_off + 28u);
        const uint64_t hdr_total = 30u + static_cast<uint64_t>(l_fname_len) +
                                   static_cast<uint64_t>(l_extra_len);
        if (hdr_total > fsz - local_off) {
            if (err_out) *err_out = "TorchZipReader: local file header out of bounds for " + fname;
            return false;
        }
        const uint64_t data_off = local_off + hdr_total;
        if (method == 0u && comp_size != uncomp_size) {
            if (err_out) {
                *err_out = "TorchZipReader: ZIP_STORED comp_size != uncomp_size for " + fname;
            }
            return false;
        }
        if (comp_size > fsz - data_off || (method == 0u && uncomp_size > fsz - data_off)) {
            if (err_out) *err_out = "TorchZipReader: ZIP entry payload out of bounds for " + fname;
            return false;
        }

        out_entries.push_back(ZipEntry{
            std::move(fname),
            method,
            crc32,
            data_off,
            uncomp_size,
            comp_size,
        });
        p += rec_len;
    }
    return true;
}

// =============================================================================
// Minimal Hardened Python Pickle VM (Protocols 2..5) for PyTorch `data.pkl`
// =============================================================================

struct PickleVal;
using PicklePtr = std::shared_ptr<PickleVal>;

struct PickleStorage {
    omoe_dtype_t dtype = OMOE_DTYPE_NONE;
    std::string  key;
    uint64_t     numel = 0ULL;
};

struct PickleTensor {
    PickleStorage        storage;
    uint64_t             storage_offset = 0ULL;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
};

struct PickleVal {
    enum class Kind {
        None,
        Mark,
        Bool,
        Int,
        Float,
        String,
        Global,
        Tuple,
        List,
        Dict,
        Storage,
        Tensor
    };

    Kind kind = Kind::None;
    bool b = false;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::string s2; // Global attr name
    std::vector<PicklePtr> items;
    std::vector<std::pair<std::string, PicklePtr>> dict;
    PickleStorage storage{};
    PickleTensor  tensor{};

    static PicklePtr make(Kind k) {
        auto p = std::make_shared<PickleVal>();
        p->kind = k;
        return p;
    }
};

struct PickleArena {
    std::vector<PicklePtr> nodes;

    PicklePtr make(PickleVal::Kind k) {
        auto p = std::make_shared<PickleVal>();
        p->kind = k;
        nodes.push_back(p);
        return p;
    }

    ~PickleArena() {
        for (auto& n : nodes) {
            if (n) {
                n->items.clear();
                n->dict.clear();
            }
        }
    }
};

bool eval_torch_pickle(
    std::span<const uint8_t> pkl,
    PickleArena&             arena,
    PicklePtr&               out_root,
    std::string*             err_out
) {
    const uint8_t* data = pkl.data();
    const size_t   len  = pkl.size();
    size_t         p    = 0u;

    auto make_val = [&](PickleVal::Kind k) -> PicklePtr {
        return arena.make(k);
    };

    std::vector<PicklePtr> stack;
    stack.reserve(256u);
    std::unordered_map<uint32_t, PicklePtr> memo;
    memo.reserve(4096u);
    uint32_t next_memo_id = 0u;

    auto need = [&](size_t n) -> bool {
        if (n > len - p) {
            if (err_out) *err_out = "TorchZipReader: unexpected EOF in data.pkl";
            return false;
        }
        return true;
    };

    auto pop = [&](PicklePtr& out) -> bool {
        if (stack.empty()) {
            if (err_out) *err_out = "TorchZipReader: pickle stack underflow";
            return false;
        }
        out = std::move(stack.back());
        stack.pop_back();
        return true;
    };

    auto pop_mark_items = [&](std::vector<PicklePtr>& out_items) -> bool {
        size_t m = stack.size();
        while (m > 0u && stack[m - 1u]->kind != PickleVal::Kind::Mark) --m;
        if (m == 0u) {
            if (err_out) *err_out = "TorchZipReader: pickle MARK not found";
            return false;
        }
        out_items.assign(
            std::make_move_iterator(stack.begin() + static_cast<std::ptrdiff_t>(m)),
            std::make_move_iterator(stack.end()));
        stack.resize(m - 1u); // Pop MARK as well
        return true;
    };

    auto read_line = [&](std::string& out) -> bool {
        const size_t start = p;
        while (p < len && data[p] != '\n') ++p;
        if (p >= len) {
            if (err_out) *err_out = "TorchZipReader: unterminated line in data.pkl";
            return false;
        }
        size_t end = p;
        if (end > start && data[end - 1u] == '\r') --end;
        out.assign(reinterpret_cast<const char*>(data + start), end - start);
        ++p; // consume '\n'
        return true;
    };

    auto extract_int_tuple = [](const PicklePtr& v, std::vector<int64_t>& dst) -> bool {
        dst.clear();
        if (!v || (v->kind != PickleVal::Kind::Tuple && v->kind != PickleVal::Kind::List)) {
            return false;
        }
        dst.reserve(v->items.size());
        for (const auto& it : v->items) {
            if (!it || it->kind != PickleVal::Kind::Int) return false;
            dst.push_back(it->i);
        }
        return true;
    };

    auto set_dict_item = [](PickleVal& d, const PicklePtr& k, const PicklePtr& v) {
        if (d.kind == PickleVal::Kind::Dict && k && k->kind == PickleVal::Kind::String) {
            d.dict.emplace_back(k->s, v);
        }
    };

    while (p < len) {
        const uint8_t op = data[p++];
        switch (op) {
            case 0x80: { // PROTO
                if (!need(1u)) return false;
                ++p;
                break;
            }
            case 0x95: { // FRAME (protocol 4+)
                if (!need(8u)) return false;
                p += 8u;
                break;
            }
            case '.': { // STOP
                if (stack.empty()) {
                    if (err_out) *err_out = "TorchZipReader: empty stack at pickle STOP";
                    return false;
                }
                out_root = stack.back();
                return true;
            }
            case '(': { // MARK
                stack.push_back(make_val(PickleVal::Kind::Mark));
                break;
            }
            case '0': { // POP
                PicklePtr dummy;
                if (!pop(dummy)) return false;
                break;
            }
            case '1': { // POP_MARK
                std::vector<PicklePtr> dummy;
                if (!pop_mark_items(dummy)) return false;
                break;
            }
            case '2': { // DUP
                if (stack.empty()) return false;
                stack.push_back(stack.back());
                break;
            }
            case 'N': { // NONE
                stack.push_back(make_val(PickleVal::Kind::None));
                break;
            }
            case 0x88: { // NEWTRUE
                auto v = make_val(PickleVal::Kind::Bool);
                v->b = true;
                stack.push_back(std::move(v));
                break;
            }
            case 0x89: { // NEWFALSE
                auto v = make_val(PickleVal::Kind::Bool);
                v->b = false;
                stack.push_back(std::move(v));
                break;
            }
            case 'K': { // BININT1
                if (!need(1u)) return false;
                auto v = make_val(PickleVal::Kind::Int);
                v->i = static_cast<int64_t>(data[p++]);
                stack.push_back(std::move(v));
                break;
            }
            case 'M': { // BININT2
                if (!need(2u)) return false;
                auto v = make_val(PickleVal::Kind::Int);
                v->i = static_cast<int64_t>(rd_u16_le(data + p));
                p += 2u;
                stack.push_back(std::move(v));
                break;
            }
            case 'J': { // BININT (signed 32-bit LE)
                if (!need(4u)) return false;
                auto v = make_val(PickleVal::Kind::Int);
                v->i = static_cast<int64_t>(static_cast<int32_t>(rd_u32_le(data + p)));
                p += 4u;
                stack.push_back(std::move(v));
                break;
            }
            case 0x8A: // LONG1
            case 0x8B: { // LONG4
                uint32_t nb = 0u;
                if (op == 0x8A) {
                    if (!need(1u)) return false;
                    nb = data[p++];
                } else {
                    if (!need(4u)) return false;
                    nb = rd_u32_le(data + p);
                    p += 4u;
                }
                if (!need(nb)) return false;
                uint64_t uval = 0ULL;
                const uint32_t take = std::min<uint32_t>(nb, 8u);
                for (uint32_t k = 0u; k < take; ++k) {
                    uval |= (static_cast<uint64_t>(data[p + k]) << (8u * k));
                }
                if (nb > 0u && nb < 8u && (data[p + nb - 1u] & 0x80u)) {
                    uval |= (~0ULL) << (8u * nb);
                }
                p += nb;
                auto v = make_val(PickleVal::Kind::Int);
                v->i = static_cast<int64_t>(uval);
                stack.push_back(std::move(v));
                break;
            }
            case 'G': { // BINFLOAT (big-endian IEEE754 double)
                if (!need(8u)) return false;
                uint64_t bits = 0ULL;
                for (int k = 0; k < 8; ++k) bits = (bits << 8) | data[p + static_cast<size_t>(k)];
                p += 8u;
                auto v = make_val(PickleVal::Kind::Float);
                std::memcpy(&v->f, &bits, sizeof(double));
                stack.push_back(std::move(v));
                break;
            }
            case 'X': // BINUNICODE (u32 len)
            case 'T': // BINSTRING (u32 len)
            case 'B': { // BINBYTES (u32 len)
                if (!need(4u)) return false;
                const uint32_t slen = rd_u32_le(data + p);
                p += 4u;
                if (!need(slen)) return false;
                auto v = make_val(PickleVal::Kind::String);
                v->s.assign(reinterpret_cast<const char*>(data + p), slen);
                p += slen;
                stack.push_back(std::move(v));
                break;
            }
            case 0x8C: // SHORT_BINUNICODE (u8 len)
            case 'U':  // SHORT_BINSTRING (u8 len)
            case 'C': { // SHORT_BINBYTES (u8 len)
                if (!need(1u)) return false;
                const uint8_t slen = data[p++];
                if (!need(slen)) return false;
                auto v = make_val(PickleVal::Kind::String);
                v->s.assign(reinterpret_cast<const char*>(data + p), slen);
                p += slen;
                stack.push_back(std::move(v));
                break;
            }
            case 0x8D: // BINUNICODE8
            case 0x8E: { // BINBYTES8
                if (!need(8u)) return false;
                const uint64_t slen = rd_u64_le(data + p);
                p += 8u;
                if (slen > len - p) {
                    if (err_out) *err_out = "TorchZipReader: oversized string in data.pkl";
                    return false;
                }
                auto v = make_val(PickleVal::Kind::String);
                v->s.assign(reinterpret_cast<const char*>(data + p), static_cast<size_t>(slen));
                p += static_cast<size_t>(slen);
                stack.push_back(std::move(v));
                break;
            }
            case 'c': { // GLOBAL "module\nname\n"
                std::string mod, name;
                if (!read_line(mod) || !read_line(name)) return false;
                auto v = make_val(PickleVal::Kind::Global);
                v->s  = std::move(mod);
                v->s2 = std::move(name);
                stack.push_back(std::move(v));
                break;
            }
            case 0x93: { // STACK_GLOBAL
                PicklePtr name_v, mod_v;
                if (!pop(name_v) || !pop(mod_v)) return false;
                auto v = make_val(PickleVal::Kind::Global);
                if (mod_v && mod_v->kind == PickleVal::Kind::String)   v->s  = mod_v->s;
                if (name_v && name_v->kind == PickleVal::Kind::String) v->s2 = name_v->s;
                stack.push_back(std::move(v));
                break;
            }
            case 'q': { // BINPUT
                if (!need(1u) || stack.empty()) return false;
                const uint32_t mid = data[p++];
                memo[mid] = stack.back();
                if (mid >= next_memo_id) next_memo_id = mid + 1u;
                break;
            }
            case 'r': { // LONG_BINPUT
                if (!need(4u) || stack.empty()) return false;
                const uint32_t mid = rd_u32_le(data + p);
                p += 4u;
                memo[mid] = stack.back();
                if (mid >= next_memo_id) next_memo_id = mid + 1u;
                break;
            }
            case 0x94: { // MEMOIZE
                if (stack.empty()) return false;
                memo[next_memo_id++] = stack.back();
                break;
            }
            case 'h': { // BINGET
                if (!need(1u)) return false;
                const uint32_t mid = data[p++];
                auto it = memo.find(mid);
                if (it == memo.end()) {
                    if (err_out) *err_out = "TorchZipReader: missing memo id in BINGET";
                    return false;
                }
                stack.push_back(it->second);
                break;
            }
            case 'j': { // LONG_BINGET
                if (!need(4u)) return false;
                const uint32_t mid = rd_u32_le(data + p);
                p += 4u;
                auto it = memo.find(mid);
                if (it == memo.end()) {
                    if (err_out) *err_out = "TorchZipReader: missing memo id in LONG_BINGET";
                    return false;
                }
                stack.push_back(it->second);
                break;
            }
            case ')': { // EMPTY_TUPLE
                stack.push_back(make_val(PickleVal::Kind::Tuple));
                break;
            }
            case 0x85: { // TUPLE1
                PicklePtr a;
                if (!pop(a)) return false;
                auto v = make_val(PickleVal::Kind::Tuple);
                v->items.push_back(std::move(a));
                stack.push_back(std::move(v));
                break;
            }
            case 0x86: { // TUPLE2
                PicklePtr b, a;
                if (!pop(b) || !pop(a)) return false;
                auto v = make_val(PickleVal::Kind::Tuple);
                v->items.push_back(std::move(a));
                v->items.push_back(std::move(b));
                stack.push_back(std::move(v));
                break;
            }
            case 0x87: { // TUPLE3
                PicklePtr c, b, a;
                if (!pop(c) || !pop(b) || !pop(a)) return false;
                auto v = make_val(PickleVal::Kind::Tuple);
                v->items.push_back(std::move(a));
                v->items.push_back(std::move(b));
                v->items.push_back(std::move(c));
                stack.push_back(std::move(v));
                break;
            }
            case 't': { // TUPLE
                auto v = make_val(PickleVal::Kind::Tuple);
                if (!pop_mark_items(v->items)) return false;
                stack.push_back(std::move(v));
                break;
            }
            case ']': { // EMPTY_LIST
                stack.push_back(make_val(PickleVal::Kind::List));
                break;
            }
            case 'a': { // APPEND
                PicklePtr elem;
                if (!pop(elem) || stack.empty()) return false;
                if (stack.back()->kind == PickleVal::Kind::List) {
                    stack.back()->items.push_back(std::move(elem));
                }
                break;
            }
            case 'e': { // APPENDS
                std::vector<PicklePtr> elems;
                if (!pop_mark_items(elems) || stack.empty()) return false;
                if (stack.back()->kind == PickleVal::Kind::List) {
                    auto& dst = stack.back()->items;
                    dst.insert(dst.end(),
                               std::make_move_iterator(elems.begin()),
                               std::make_move_iterator(elems.end()));
                }
                break;
            }
            case '}': { // EMPTY_DICT
                stack.push_back(make_val(PickleVal::Kind::Dict));
                break;
            }
            case 's': { // SETITEM
                PicklePtr val, key;
                if (!pop(val) || !pop(key) || stack.empty()) return false;
                set_dict_item(*stack.back(), key, val);
                break;
            }
            case 'u': { // SETITEMS
                std::vector<PicklePtr> pairs;
                if (!pop_mark_items(pairs) || stack.empty()) return false;
                auto& d = *stack.back();
                for (size_t i = 0u; i + 1u < pairs.size(); i += 2u) {
                    set_dict_item(d, pairs[i], pairs[i + 1u]);
                }
                break;
            }
            case 'Q': { // BINPERSID
                PicklePtr pid;
                if (!pop(pid)) return false;
                if (pid && pid->kind == PickleVal::Kind::Tuple && pid->items.size() >= 5u &&
                    pid->items[0]->kind == PickleVal::Kind::String &&
                    pid->items[0]->s == "storage" &&
                    pid->items[1]->kind == PickleVal::Kind::Global &&
                    pid->items[2]->kind == PickleVal::Kind::String &&
                    pid->items[4]->kind == PickleVal::Kind::Int) {
                    if (pid->items[4]->i < 0) {
                        if (err_out) *err_out = "TorchZipReader: negative storage numel in data.pkl";
                        return false;
                    }
                    auto sv = make_val(PickleVal::Kind::Storage);
                    sv->storage.dtype = parse_omoe_dtype(pid->items[1]->s2);
                    sv->storage.key   = pid->items[2]->s;
                    sv->storage.numel = static_cast<uint64_t>(pid->items[4]->i);
                    stack.push_back(std::move(sv));
                } else {
                    stack.push_back(make_val(PickleVal::Kind::None));
                }
                break;
            }
            case 'R': { // REDUCE
                PicklePtr args, func;
                if (!pop(args) || !pop(func)) return false;
                if (func && func->kind == PickleVal::Kind::Global) {
                    if (func->s == "collections" && func->s2 == "OrderedDict") {
                        auto d = make_val(PickleVal::Kind::Dict);
                        if (args && args->kind == PickleVal::Kind::Tuple &&
                            args->items.size() == 1u &&
                            args->items[0]->kind == PickleVal::Kind::List) {
                            for (const auto& pair_item : args->items[0]->items) {
                                if (pair_item && pair_item->kind == PickleVal::Kind::Tuple &&
                                    pair_item->items.size() == 2u) {
                                    set_dict_item(*d, pair_item->items[0], pair_item->items[1]);
                                }
                            }
                        }
                        stack.push_back(std::move(d));
                    } else if (func->s == "torch._utils" &&
                               (func->s2 == "_rebuild_tensor_v2" || func->s2 == "_rebuild_tensor") &&
                               args && args->kind == PickleVal::Kind::Tuple &&
                               args->items.size() >= 4u &&
                               args->items[0]->kind == PickleVal::Kind::Storage &&
                               args->items[1]->kind == PickleVal::Kind::Int) {
                        if (args->items[1]->i < 0) {
                            if (err_out) *err_out = "TorchZipReader: negative tensor storage_offset in data.pkl";
                            return false;
                        }
                        auto tv = make_val(PickleVal::Kind::Tensor);
                        tv->tensor.storage        = args->items[0]->storage;
                        tv->tensor.storage_offset = static_cast<uint64_t>(args->items[1]->i);
                        if (!extract_int_tuple(args->items[2], tv->tensor.shape) ||
                            !extract_int_tuple(args->items[3], tv->tensor.strides)) {
                            if (err_out) *err_out = "TorchZipReader: malformed tensor shape/strides in data.pkl";
                            return false;
                        }
                        for (int64_t d : tv->tensor.shape) {
                            if (d < 0) {
                                if (err_out) *err_out = "TorchZipReader: negative dimension in tensor shape";
                                return false;
                            }
                        }
                        for (int64_t st : tv->tensor.strides) {
                            if (st < 0) {
                                if (err_out) *err_out = "TorchZipReader: negative stride in tensor strides";
                                return false;
                            }
                        }
                        stack.push_back(std::move(tv));
                    } else {
                        stack.push_back(make_val(PickleVal::Kind::None));
                    }
                } else {
                    stack.push_back(make_val(PickleVal::Kind::None));
                }
                break;
            }
            case 'b': { // BUILD
                PicklePtr state;
                if (!pop(state) || stack.empty()) return false;
                // Preserve target object (`OrderedDict` / container) on stack.
                break;
            }
            default: {
                if (err_out) {
                    *err_out = "TorchZipReader: unsupported pickle opcode " +
                               std::to_string(static_cast<unsigned>(op));
                }
                return false;
            }
        }
    }
    if (err_out) *err_out = "TorchZipReader: missing STOP opcode in data.pkl";
    return false;
}

bool check_contiguous(const std::vector<int64_t>& shape, const std::vector<int64_t>& strides) noexcept {
    if (shape.size() != strides.size()) return false;
    for (int64_t d : shape) {
        if (d < 0) return false;
        if (d == 0) return true; // PyTorch empty-tensor convention
    }
    uint64_t expected = 1ULL;
    for (size_t i = shape.size(); i > 0u; --i) {
        const size_t idx = i - 1u;
        const uint64_t ud = static_cast<uint64_t>(shape[idx]);
        if (ud > 1ULL) {
            if (strides[idx] < 0 || static_cast<uint64_t>(strides[idx]) != expected) return false;
        }
        if (ud > 1ULL) {
            if (expected > UINT64_MAX / ud) return false;
            expected *= ud;
        }
    }
    return true;
}

constexpr size_t kMaxPickleDictDepth = 64u;

bool collect_tensors_from_dict(
    const PickleVal&                                   dict_val,
    const std::string&                                 prefix,
    size_t                                             depth,
    std::unordered_set<const PickleVal*>&              visited,
    std::vector<std::pair<std::string, PickleTensor>>& out,
    std::string*                                       err_out
) {
    if (dict_val.kind != PickleVal::Kind::Dict) return true;
    if (depth > kMaxPickleDictDepth) {
        if (err_out) *err_out = "TorchZipReader: pickle dict nesting exceeds maximum depth (64)";
        return false;
    }
    if (!visited.insert(&dict_val).second) {
        if (err_out) *err_out = "TorchZipReader: cyclic pickle dictionary reference detected";
        return false;
    }
    for (const auto& [k, v] : dict_val.dict) {
        if (!v) continue;
        if (v->kind == PickleVal::Kind::Tensor) {
            out.emplace_back(prefix.empty() ? k : (prefix + "." + k), v->tensor);
        }
    }
    // Check nested dicts if no direct tensors were found (e.g., {"state_dict": ...}) or detect cycles.
    if (out.empty()) {
        for (const auto& [k, v] : dict_val.dict) {
            if (v && v->kind == PickleVal::Kind::Dict && k != "_metadata") {
                if (!collect_tensors_from_dict(*v, "", depth + 1u, visited, out, err_out)) {
                    visited.erase(&dict_val);
                    return false;
                }
                if (!out.empty()) break;
            }
        }
    } else {
        // Still detect cyclic nested dicts even if tensors also exist at root.
        for (const auto& [k, v] : dict_val.dict) {
            if (v && v->kind == PickleVal::Kind::Dict && k != "_metadata") {
                if (visited.find(v.get()) != visited.end()) {
                    if (err_out) *err_out = "TorchZipReader: cyclic pickle dictionary reference detected";
                    visited.erase(&dict_val);
                    return false;
                }
            }
        }
    }
    visited.erase(&dict_val);
    return true;
}

} // namespace

void TorchZipReader::close() noexcept {
    name_index_.clear();
    tensors_.clear();
    zip_entries_.clear();
    mmap_.close();
    big_endian_ = false;
    open_ = false;
}

TorchZipReader::TorchZipReader(TorchZipReader&& other)
    : open_(other.open_),
      big_endian_(other.big_endian_),
      mmap_(std::move(other.mmap_)),
      zip_entries_(std::move(other.zip_entries_)),
      tensors_(std::move(other.tensors_)),
      name_index_(std::move(other.name_index_)) {
    other.open_       = false;
    other.big_endian_ = false;
    other.zip_entries_.clear();
    other.tensors_.clear();
    other.name_index_.clear();
}

TorchZipReader& TorchZipReader::operator=(TorchZipReader&& other) {
    if (this != &other) {
        close();
        open_             = other.open_;
        big_endian_       = other.big_endian_;
        mmap_             = std::move(other.mmap_);
        zip_entries_      = std::move(other.zip_entries_);
        tensors_          = std::move(other.tensors_);
        name_index_       = std::move(other.name_index_);
        other.open_       = false;
        other.big_endian_ = false;
        other.zip_entries_.clear();
        other.tensors_.clear();
        other.name_index_.clear();
    }
    return *this;
}

orbiq_status_t TorchZipReader::open(const std::string& path_utf8, std::string* err_out) {
    close();

    const orbiq_status_t io_st = core::MmapFile::open_readonly(path_utf8, mmap_, err_out);
    if (io_st != ORBIQ_OK) return io_st;

    std::vector<ZipEntry> entries;
    if (!parse_zip_central_directory(mmap_, entries, err_out)) {
        close();
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    const ZipEntry* pkl_entry = nullptr;
    const ZipEntry* bo_entry  = nullptr;
    std::string archive_prefix;
    std::unordered_map<std::string, const ZipEntry*> data_blobs;
    data_blobs.reserve(entries.size() * 2u + 1u);

    for (const auto& e : entries) {
        if (e.name == "data.pkl" ||
            (e.name.size() > 9u && e.name.compare(e.name.size() - 9u, 9u, "/data.pkl") == 0)) {
            pkl_entry = &e;
            archive_prefix = (e.name.size() > 8u) ? e.name.substr(0u, e.name.size() - 8u) : "";
        } else if (e.name == "byteorder" ||
                   (e.name.size() > 10u &&
                    e.name.compare(e.name.size() - 10u, 10u, "/byteorder") == 0)) {
            bo_entry = &e;
        }
    }

    if (!pkl_entry) {
        close();
        if (err_out) *err_out = "TorchZipReader: archive missing data.pkl";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }
    if (pkl_entry->method != 0u) {
        close();
        if (err_out) *err_out = "TorchZipReader: compressed data.pkl is unsupported (expected ZIP_STORED)";
        return ORBIQ_ERR_UNSUPPORTED;
    }

    if (bo_entry && bo_entry->method == 0u) {
        const auto bo_sp = mmap_.slice(bo_entry->data_offset, bo_entry->uncomp_size);
        const std::string_view bo_sv(reinterpret_cast<const char*>(bo_sp.data()), bo_sp.size());
        big_endian_ = (bo_sv.find("big") != std::string_view::npos);
        if (big_endian_) {
            close();
            if (err_out) *err_out = "TorchZipReader: big-endian PyTorch archives are unsupported";
            return ORBIQ_ERR_UNSUPPORTED;
        }
    }

    zip_entries_.reserve(entries.size());
    for (const auto& e : entries) {
        zip_entries_.push_back(ZipEntryRecord{e.name, e.data_offset, e.uncomp_size, e.crc32, e.method});
    }

    const std::string data_dir = archive_prefix + "data/";
    for (const auto& e : entries) {
        if (e.name.size() > data_dir.size() && e.name.compare(0u, data_dir.size(), data_dir) == 0) {
            data_blobs.emplace(e.name.substr(data_dir.size()), &e);
        }
    }

    const auto pkl_span = mmap_.slice(pkl_entry->data_offset, pkl_entry->uncomp_size);
    if (pkl_span.empty()) {
        close();
        if (err_out) *err_out = "TorchZipReader: empty or out-of-bounds data.pkl";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    PickleArena arena;
    PicklePtr root;
    if (!eval_torch_pickle(pkl_span, arena, root, err_out) || !root ||
        root->kind != PickleVal::Kind::Dict) {
        close();
        if (err_out && err_out->empty()) {
            *err_out = "TorchZipReader: data.pkl root is not a tensor state_dict";
        }
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    std::vector<std::pair<std::string, PickleTensor>> raw_tensors;
    std::unordered_set<const PickleVal*> visited;
    if (!collect_tensors_from_dict(*root, "", 0u, visited, raw_tensors, err_out)) {
        close();
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }
    if (raw_tensors.empty()) {
        close();
        if (err_out) *err_out = "TorchZipReader: no tensors discovered in data.pkl";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    tensors_.reserve(raw_tensors.size());
    name_index_.reserve(raw_tensors.size() * 2u + 1u);

    for (auto& [tname, pt] : raw_tensors) {
        const size_t elem_bytes = dtype_element_bytes(pt.storage.dtype);
        if (elem_bytes == 0u) {
            close();
            if (err_out) *err_out = "TorchZipReader: unsupported storage dtype for " + tname;
            return ORBIQ_ERR_UNSUPPORTED;
        }
        const auto it = data_blobs.find(pt.storage.key);
        if (it == data_blobs.end()) {
            close();
            if (err_out) {
                *err_out = "TorchZipReader: missing storage blob data/" + pt.storage.key +
                           " for tensor " + tname;
            }
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        const ZipEntry* blob = it->second;
        if (blob->method != 0u) {
            close();
            if (err_out) {
                *err_out = "TorchZipReader: tensor storage data/" + pt.storage.key +
                           " is compressed (expected ZIP_STORED for zero-copy mmap)";
            }
            return ORBIQ_ERR_UNSUPPORTED;
        }

        TorchTensorView tv;
        tv.name                 = std::move(tname);
        tv.storage_key          = pt.storage.key;
        tv.dtype                = pt.storage.dtype;
        tv.storage_offset_elems = pt.storage_offset;
        tv.shape                = std::move(pt.shape);
        tv.strides              = std::move(pt.strides);

        // Validate shape/numel BEFORE check_contiguous to prevent signed int64 overflow UB.
        uint64_t numel = 0ULL;
        if (!tv.checked_numel(numel)) {
            close();
            if (err_out) {
                *err_out = "TorchZipReader: invalid or overflowing tensor shape for " + tv.name;
            }
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        tv.is_contiguous = check_contiguous(tv.shape, tv.strides);
        if (!tv.is_contiguous) {
            close();
            if (err_out) {
                *err_out = "TorchZipReader: non-contiguous tensor is unsupported for zero-copy mmap: " + tv.name;
            }
            return ORBIQ_ERR_UNSUPPORTED;
        }
        if (name_index_.find(tv.name) != name_index_.end()) {
            close();
            if (err_out) {
                *err_out = "TorchZipReader: duplicate tensor name in archive: " + tv.name;
            }
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        if (tv.storage_offset_elems > pt.storage.numel ||
            numel > pt.storage.numel - tv.storage_offset_elems) {
            close();
            if (err_out) {
                *err_out = "TorchZipReader: tensor exceeds declared storage numel for " + tv.name;
            }
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        const uint64_t eb = static_cast<uint64_t>(elem_bytes);
        if (tv.storage_offset_elems > UINT64_MAX / eb || numel > UINT64_MAX / eb) {
            close();
            if (err_out) {
                *err_out = "TorchZipReader: tensor byte offset/length overflow for " + tv.name;
            }
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        const uint64_t byte_off = tv.storage_offset_elems * eb;
        const uint64_t byte_len = numel * eb;
        if (byte_off > blob->uncomp_size || byte_len > blob->uncomp_size - byte_off) {
            close();
            if (err_out) {
                *err_out = "TorchZipReader: tensor byte span exceeds storage blob size for " + tv.name;
            }
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }

        tv.file_offset = blob->data_offset + byte_off;
        if (byte_len > 0u) {
            const auto sp = mmap_.slice(tv.file_offset, byte_len);
            if (sp.size() != static_cast<size_t>(byte_len)) {
                close();
                if (err_out) {
                    *err_out = "TorchZipReader: out-of-bounds mmap slice for " + tv.name;
                }
                return ORBIQ_ERR_CORRUPT_FORMAT;
            }
            tv.data = TensorSpan{sp.data(), sp.size()};
        }

        const size_t idx = tensors_.size();
        tensors_.push_back(std::move(tv));
        name_index_[std::string_view(tensors_[idx].name)] = idx;
    }

    open_ = true;
    return ORBIQ_OK;
}

bool TorchZipReader::has_tensor(std::string_view name) const noexcept {
    return name_index_.find(name) != name_index_.end();
}

TensorSpan TorchZipReader::raw_slice(uint64_t offset, uint64_t nbytes) const noexcept {
    if (!open_ || nbytes == 0u) return {};
    const auto sp = mmap_.slice(offset, nbytes);
    return TensorSpan{sp.data(), sp.size()};
}

const TorchTensorView* TorchZipReader::find_tensor(std::string_view name) const noexcept {
    const auto it = name_index_.find(name);
    if (it == name_index_.end()) return nullptr;
    return &tensors_[it->second];
}

orbiq_status_t TorchZipReader::verify_integrity(bool full_sha256, std::string* err_out) const {
    if (!open_) {
        if (err_out) *err_out = "TorchZipReader: archive is not open";
        return ORBIQ_ERR_INVALID_ARG;
    }
    const uint64_t fsz = static_cast<uint64_t>(mmap_.size());
    for (const auto& t : tensors_) {
        if (t.data.size > 0u) {
            if (t.file_offset > fsz || t.data.size > fsz - t.file_offset) {
                if (err_out) *err_out = "TorchZipReader: corrupt span for " + t.name;
                return ORBIQ_ERR_CORRUPT_FORMAT;
            }
        }
    }
    if (full_sha256) {
        for (const auto& e : zip_entries_) {
            if (e.method != 0u) continue;
            if (e.data_offset > fsz || e.uncomp_size > fsz - e.data_offset) {
                if (err_out) *err_out = "TorchZipReader: out-of-bounds ZIP entry " + e.name;
                return ORBIQ_ERR_CORRUPT_FORMAT;
            }
            const auto sp = mmap_.slice(e.data_offset, e.uncomp_size);
            if (sp.size() != static_cast<size_t>(e.uncomp_size)) {
                if (err_out) *err_out = "TorchZipReader: failed slicing ZIP entry " + e.name;
                return ORBIQ_ERR_CORRUPT_FORMAT;
            }
            const uint32_t actual_crc = core::crc32_ieee(sp);
            if (actual_crc != e.crc32) {
                if (err_out) {
                    *err_out = "TorchZipReader: CRC32 mismatch for ZIP entry " + e.name;
                }
                return ORBIQ_ERR_CORRUPT_FORMAT;
            }
        }
    }
    return ORBIQ_OK;
}

} // namespace orbiq::format
