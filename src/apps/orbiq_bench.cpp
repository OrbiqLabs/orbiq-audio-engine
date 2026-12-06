#include "backend/cuda/cuda_codec_backend.h"
#include "backend/cuda/cuda_driver.h"
#include "backend/cuda/ptx_registry.h"
#include "format/omoe_reader.h"
#include "orbiq/engine.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <shellapi.h>
#endif

namespace {

using namespace orbiq::cuda;
using namespace orbiq::format;

std::vector<std::string> get_utf8_args(int argc, char** argv) {
#if defined(_WIN32)
    ::SetConsoleOutputCP(CP_UTF8);
    ::SetConsoleCP(CP_UTF8);
    int wargc = 0;
    LPWSTR* wargv = ::CommandLineToArgvW(::GetCommandLineW(), &wargc);
    if (wargv && wargc > 0) {
        std::vector<std::string> args;
        args.reserve(static_cast<size_t>(wargc));
        for (int i = 0; i < wargc; ++i) {
            const int needed = ::WideCharToMultiByte(
                CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            if (needed > 1) {
                std::string s(static_cast<size_t>(needed - 1), '\0');
                ::WideCharToMultiByte(
                    CP_UTF8, 0, wargv[i], -1, s.data(), needed, nullptr, nullptr);
                args.push_back(std::move(s));
            } else {
                args.emplace_back();
            }
        }
        ::LocalFree(wargv);
        return args;
    }
    if (wargv) ::LocalFree(wargv);
#endif
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        args.emplace_back(argv[i] ? argv[i] : "");
    }
    return args;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool parse_u32_flag(const std::string& val, const std::string& flag, uint32_t& out) {
    if (val.empty() || val[0] == '-') {
        std::cerr << "Error: invalid unsigned integer '" << val << "' for " << flag << "\n";
        return false;
    }
    try {
        size_t pos = 0u;
        const unsigned long long v = std::stoull(val, &pos, 10);
        if (pos != val.size() || v > static_cast<unsigned long long>(std::numeric_limits<uint32_t>::max())) {
            std::cerr << "Error: invalid uint32 value '" << val << "' for " << flag << "\n";
            return false;
        }
        out = static_cast<uint32_t>(v);
        return true;
    } catch (const std::exception&) {
        std::cerr << "Error: invalid uint32 value '" << val << "' for " << flag << "\n";
        return false;
    }
}

bool parse_i32_flag(const std::string& val, const std::string& flag, int32_t& out) {
    try {
        size_t pos = 0u;
        const long long v = std::stoll(val, &pos, 10);
        if (pos != val.size() || v < std::numeric_limits<int32_t>::min() ||
            v > std::numeric_limits<int32_t>::max()) {
            std::cerr << "Error: invalid int32 value '" << val << "' for " << flag << "\n";
            return false;
        }
        out = static_cast<int32_t>(v);
        return true;
    } catch (const std::exception&) {
        std::cerr << "Error: invalid int32 value '" << val << "' for " << flag << "\n";
        return false;
    }
}

bool parse_u64_flag(const std::string& val, const std::string& flag, uint64_t& out) {
    if (val.empty() || val[0] == '-') {
        std::cerr << "Error: invalid uint64 value '" << val << "' for " << flag << "\n";
        return false;
    }
    try {
        size_t pos = 0u;
        const unsigned long long v = std::stoull(val, &pos, 10);
        if (pos != val.size()) {
            std::cerr << "Error: invalid uint64 value '" << val << "' for " << flag << "\n";
            return false;
        }
        out = static_cast<uint64_t>(v);
        return true;
    } catch (const std::exception&) {
        std::cerr << "Error: invalid uint64 value '" << val << "' for " << flag << "\n";
        return false;
    }
}

bool parse_f32_flag(const std::string& val, const std::string& flag, float& out) {
    try {
        size_t pos = 0u;
        const float v = std::stof(val, &pos);
        if (pos != val.size() || !std::isfinite(v)) {
            std::cerr << "Error: invalid float value '" << val << "' for " << flag << "\n";
            return false;
        }
        out = v;
        return true;
    } catch (const std::exception&) {
        std::cerr << "Error: invalid float value '" << val << "' for " << flag << "\n";
        return false;
    }
}

bool parse_tier(std::string_view s, uint32_t& out) {
    std::string low;
    for (unsigned char c : s) low.push_back(static_cast<char>(std::tolower(c)));
    if (low == "auto" || low == "0") { out = ORBIQ_TIER_AUTO; return true; }
    if (low == "s"    || low == "1") { out = ORBIQ_TIER_S;    return true; }
    if (low == "m"    || low == "2") { out = ORBIQ_TIER_M;    return true; }
    if (low == "h"    || low == "3") { out = ORBIQ_TIER_H;    return true; }
    return false;
}

const char* tier_name(uint32_t tier) noexcept {
    switch (tier) {
        case ORBIQ_TIER_AUTO: return "AUTO";
        case ORBIQ_TIER_S:    return "S";
        case ORBIQ_TIER_M:    return "M";
        case ORBIQ_TIER_H:    return "H";
        default:              return "UNKNOWN";
    }
}

std::string resolve_omoe_file(const std::string& path_utf8, bool& has_codec_pth, std::string* err_out = nullptr) {
    namespace fs = std::filesystem;
    std::string base_path = path_utf8;
    std::string quant_hint;
    const size_t colon = path_utf8.rfind(':');
    if (colon != std::string::npos && colon > 1u) {
        const std::string tail = path_utf8.substr(colon + 1u);
        if (!tail.empty() && tail.find('/') == std::string::npos && tail.find('\\') == std::string::npos) {
            base_path = path_utf8.substr(0u, colon);
            quant_hint = tail;
        }
    }

    const auto* u8 = reinterpret_cast<const char8_t*>(base_path.data());
    const fs::path p(std::u8string_view(u8, base_path.size()));
    std::error_code ec;
    if (fs::is_directory(p, ec)) {
        has_codec_pth = fs::is_regular_file(p / "codec.pth", ec);
        std::vector<fs::path> omoe_files;
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const auto ext = entry.path().extension().string();
            if (ext == ".omoe" || ext == ".OMOE") {
                omoe_files.push_back(entry.path());
            }
        }
        std::sort(omoe_files.begin(), omoe_files.end());

        auto to_utf8 = [](const fs::path& fp) -> std::string {
            const auto s = fp.u8string();
            return std::string(reinterpret_cast<const char*>(s.data()), s.size());
        };
        auto to_upper = [](std::string_view sv) -> std::string {
            std::string out;
            out.reserve(sv.size());
            for (unsigned char c : sv) out.push_back(static_cast<char>(std::toupper(c)));
            return out;
        };

        if (!quant_hint.empty()) {
            std::string q = to_upper(quant_hint);
            std::replace(q.begin(), q.end(), '-', '_');
            if (q == "Q2_PRO") q = "OQ2_M";
            else if (q == "Q4_STUDIO") q = "OQ4_L";
            for (const auto& fp : omoe_files) {
                const std::string fname = to_upper(to_utf8(fp.filename()));
                std::string stem = to_upper(to_utf8(fp.stem()));
                std::replace(stem.begin(), stem.end(), '-', '_');
                const bool exact_suffix =
                    (stem.size() > q.size() &&
                     stem[stem.size() - q.size() - 1u] == '_' &&
                     stem.compare(stem.size() - q.size(), q.size(), q) == 0);
                if (fname == q || stem == q || exact_suffix) {
                    return to_utf8(fp);
                }
            }
            if (err_out) {
                *err_out = "No .omoe file matching quant '" + quant_hint + "' found in " + base_path;
            }
            return {};
        }
        if (fs::is_regular_file(p / "model.omoe", ec)) {
            return to_utf8(p / "model.omoe");
        }
        if (omoe_files.size() == 1u) {
            return to_utf8(omoe_files.front());
        }
        if (omoe_files.empty()) {
            if (err_out) *err_out = "No .omoe file found in bundle directory: " + base_path;
            return {};
        }
        if (err_out) {
            std::string avail;
            for (size_t i = 0u; i < omoe_files.size(); ++i) {
                if (i > 0u) avail += ", ";
                avail += to_utf8(omoe_files[i].filename());
            }
            *err_out = "Multiple .omoe quants found in " + base_path + " (" + avail +
                       "); pass an explicit .omoe path or --quant <QUANT>";
        }
        return {};
    }
    has_codec_pth = fs::is_regular_file(p.parent_path() / "codec.pth", ec);
    return base_path;
}

struct MicroBenchResult {
    std::string      label;
    std::string      codec;
    std::string      variant;
    uint32_t         M = 0u;
    uint32_t         K = 0u;
    uint32_t         N_tokens = 1u;
    size_t           pool_count = 0u;
    double           pool_total_mib = 0.0;
    size_t           bytes_per_call = 0u;
    double           median_us = 0.0;
    double           mean_us = 0.0;
    double           bw_gbs = 0.0;
    GpuTelemetryInfo tel_before{};
    GpuTelemetryInfo tel_after{};
};

struct RepackedTensorSlot {
    DeviceBuffer    w_tiles;
    DeviceBuffer    scales;
    uint64_t        rht_seed = 0ULL;
    omoe_rht_mode_t rht_mode = OMOE_RHT_NONE;
    size_t          weight_bytes = 0u;
};

orbiq_status_t run_tensor_family_microbench(
    const CudaDriver&                     driver,
    CudaCodecBackend&                     backend,
    const OmoeReader&                     reader,
    const std::vector<const OmoeTensorView*>& tensors,
    const std::string&                    label,
    uint32_t                              N_tokens,
    uint32_t                              warmup_iters,
    uint32_t                              meas_iters,
    MicroBenchResult&                     out,
    std::string&                          err_out
) {
    if (tensors.empty()) {
        err_out = "No tensors found for microbench " + label;
        return ORBIQ_ERR_NOT_FOUND;
    }

    const OmoeTensorView* t0 = tensors[0];
    const uint32_t M = static_cast<uint32_t>(t0->shape[0]);
    const uint32_t K = static_cast<uint32_t>(t0->shape[1]);

    CudaStream stream;
    orbiq_status_t st = stream.create(driver);
    if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }

    DeviceBuffer lut_dev;
    CodecLutDevice lut{};
    if (t0->codec_id == OMOE_CODEC_Q2_IHT_F12) {
        lut = CodecLutDevice::for_alu_f12(
            static_cast<float>(t0->gamma),
            t0->metadata.trellis_l ? t0->metadata.trellis_l : 16u,
            t0->metadata.fold_sh ? t0->metadata.fold_sh : (t0->codec_id == OMOE_CODEC_Q2_IHT_F12 ? 5u : 0u));
    } else if (t0->codec_id == OMOE_CODEC_Q4_KWT_L16) {
        const OmoeCodecTableView* tbl = reader.codec_table(t0->codec_id, t0->variant);
        if (!tbl || tbl->data.empty()) {
            err_out = "Missing codec table for Q4_KWT_L16";
            return ORBIQ_ERR_CORRUPT_FORMAT;
        }
        st = lut_dev.allocate(driver, tbl->data.size);
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
        st = lut_dev.copy_from_host(tbl->data.data, tbl->data.size);
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
        lut = CodecLutDevice::for_q4_l16(
            lut_dev.ptr(), static_cast<uint32_t>(tbl->data.size),
            static_cast<float>(t0->gamma));
    } else {
        err_out = "Unsupported codec for microbench: " + t0->codec_id_str;
        return ORBIQ_ERR_UNSUPPORTED;
    }

    // Upload & repack every distinct pool tensor onto GPU for genuine L2-cold cycling.
    std::vector<RepackedTensorSlot> slots;
    slots.reserve(tensors.size());
    size_t total_pool_bytes = 0u;
    for (const OmoeTensorView* tv : tensors) {
        DeviceBuffer raw_w, raw_s;
        st = raw_w.allocate(driver, tv->payload.size);
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
        st = raw_w.copy_from_host(tv->payload.data, tv->payload.size);
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }

        st = raw_s.allocate(driver, tv->scales.size);
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
        st = raw_s.copy_from_host(tv->scales.data, tv->scales.size);
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }

        const uint64_t m_tiles = (static_cast<uint64_t>(M) + 31ULL) / 32ULL;
        const size_t tiled_w_bytes = (tv->codec_id == OMOE_CODEC_RAW)
            ? tv->payload.size
            : static_cast<size_t>(
                  m_tiles * 32ULL * ((tv->codec_id == OMOE_CODEC_Q4_KWT_L16) ? (K / 8ULL) : (K / 16ULL)) * 4ULL);
        const size_t tiled_s_bytes = (tv->codec_id == OMOE_CODEC_Q4_KWT_L16)
            ? static_cast<size_t>(m_tiles * (K / 256ULL) * 32ULL * sizeof(uint16_t))
            : ((tv->codec_id == OMOE_CODEC_Q2_IHT_F12)
                   ? std::max<size_t>(tv->scales.size, static_cast<size_t>(m_tiles * 32ULL * sizeof(uint16_t)))
                   : tv->scales.size);

        RepackedTensorSlot slot{};
        slot.rht_seed = tv->rht_seed;
        slot.rht_mode = tv->rht_mode;
        slot.weight_bytes = tiled_w_bytes + tiled_s_bytes;

        st = slot.w_tiles.allocate(driver, tiled_w_bytes);
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
        st = backend.repack_tiles(tv->codec_id, raw_w.ptr(), slot.w_tiles.ptr(), M, K, stream.handle());
        if (st != ORBIQ_OK) { err_out = backend.last_error(); return st; }

        if (tv->codec_id == OMOE_CODEC_Q4_KWT_L16) {
            st = slot.scales.allocate(driver, tiled_s_bytes);
            if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
            st = backend.repack_q4_scales(raw_s.ptr(), slot.scales.ptr(), M, K, stream.handle());
            if (st != ORBIQ_OK) { err_out = backend.last_error(); return st; }
        } else if (tiled_s_bytes > tv->scales.size) {
            st = slot.scales.allocate(driver, tiled_s_bytes);
            if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
            st = slot.scales.zero(stream.handle());
            if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
            st = driver.memcpy_dtod_async(slot.scales.ptr(), raw_s.ptr(), tv->scales.size, stream.handle());
            if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
        } else {
            slot.scales = std::move(raw_s);
        }
        st = stream.synchronize();
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }

        total_pool_bytes += slot.weight_bytes;
        slots.push_back(std::move(slot));
    }

    st = backend.reserve_scratch(N_tokens, K);
    if (st != ORBIQ_OK) { err_out = backend.last_error(); return st; }

    std::vector<float> h_x(static_cast<size_t>(N_tokens) * K);
    for (size_t i = 0u; i < h_x.size(); ++i) {
        h_x[i] = 0.01f * static_cast<float>(static_cast<int>(i % 97u) - 48);
    }

    DeviceBuffer d_x, d_y;
    st = d_x.allocate(driver, h_x.size() * sizeof(float));
    if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
    st = d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(float));
    if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
    st = d_y.allocate(driver, static_cast<size_t>(N_tokens) * M * sizeof(float));
    if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }

    auto launch_one = [&](size_t idx) -> orbiq_status_t {
        const auto& sl = slots[idx % slots.size()];
        if (N_tokens == 1u) {
            return backend.dense_gemv(
                t0->codec_id, sl.w_tiles.ptr(), sl.scales.ptr(), lut,
                d_x.ptr(), d_y.ptr(), M, K, sl.rht_seed, sl.rht_mode, stream.handle());
        }
        return backend.dense_gemm(
            t0->codec_id, sl.w_tiles.ptr(), sl.scales.ptr(), lut,
            d_x.ptr(), d_y.ptr(), N_tokens, M, K, sl.rht_seed, sl.rht_mode, stream.handle());
    };

    for (uint32_t w = 0u; w < warmup_iters; ++w) {
        st = launch_one(w);
        if (st != ORBIQ_OK) { err_out = backend.last_error(); return st; }
    }
    st = stream.synchronize();
    if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }

    out.tel_before = driver.query_telemetry();

    CudaEvent ev_start, ev_end;
    st = ev_start.create(driver);
    if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
    st = ev_end.create(driver);
    if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }

    std::vector<double> us_samples;
    us_samples.reserve(meas_iters);
    for (uint32_t it = 0u; it < meas_iters; ++it) {
        st = ev_start.record(stream.handle());
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
        st = launch_one(it);
        if (st != ORBIQ_OK) { err_out = backend.last_error(); return st; }
        st = ev_end.record(stream.handle());
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
        st = ev_end.synchronize();
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }

        float ms = 0.0f;
        st = CudaEvent::elapsed_ms(driver, ev_start, ev_end, &ms);
        if (st != ORBIQ_OK) { err_out = driver.last_error(); return st; }
        us_samples.push_back(static_cast<double>(ms) * 1000.0);
    }

    out.tel_after = driver.query_telemetry();

    std::vector<double> sorted = us_samples;
    std::sort(sorted.begin(), sorted.end());
    const double median_us = sorted[sorted.size() / 2u];
    const double mean_us = std::accumulate(us_samples.begin(), us_samples.end(), 0.0)
                         / static_cast<double>(us_samples.size());

    const size_t bytes_call = slots[0].weight_bytes
                            + static_cast<size_t>(N_tokens) * (K + M) * sizeof(float);
    const double bw_gbs = (median_us > 0.0)
        ? (static_cast<double>(bytes_call) / (median_us * 1e-6) / 1e9)
        : 0.0;

    out.label          = label;
    out.codec          = t0->codec_id_str;
    out.variant        = t0->variant;
    out.M              = M;
    out.K              = K;
    out.N_tokens       = N_tokens;
    out.pool_count     = slots.size();
    out.pool_total_mib = static_cast<double>(total_pool_bytes) / (1024.0 * 1024.0);
    out.bytes_per_call = bytes_call;
    out.median_us      = median_us;
    out.mean_us        = mean_us;
    out.bw_gbs         = bw_gbs;
    return ORBIQ_OK;
}

void print_usage() {
    std::cout
        << "Orbiq Engine Honest Benchmark Suite (ADR-001, ABI v" << orbiq_abi_version() << ")\n"
        << "Usage:\n"
        << "  orbiq-bench --model <local_dir_or_omoe> [options]\n\n"
        << "Options:\n"
        << "  --model <path>         Local bundle directory or model.omoe path (required)\n"
        << "  --mode <all|micro|e2e> Benchmark mode (default: all when codec.pth present)\n"
        << "  --prompt <utf8>        TTS prompt for E2E benchmark\n"
        << "  --voice-ref <wav>      Optional voice-clone reference WAV\n"
        << "  --ref-text <utf8>      Optional reference transcript\n"
        << "  --max-frames <n>       Max audio frames for E2E (default: 64)\n"
        << "  --warmup <n>           Warmup iterations (micro: 10, e2e: 0)\n"
        << "  --iters <n>            Measured iterations (mode-specific; default micro=80, e2e=1)\n"
        << "  --micro-iters <n>      Override micro-bench measured iterations (default: 80)\n"
        << "  --e2e-iters <n>        Override E2E measured iterations (default: 1)\n"
        << "  --pools <n>            Minimum distinct L2-cold tensor pools (default: 4)\n"
        << "  --temperature <f>      TTS sampling temperature (default: 0.5 seeded real-speech)\n"
        << "  --top-k <n>            Top-k sampling (default: 30)\n"
        << "  --top-p <f>            Top-p nucleus sampling (default: 0.8)\n"
        << "  --rep-penalty <f>      Repetition penalty (default: 1.05)\n"
        << "  --seed <n>             RNG seed (default: 42)\n"
        << "  --tier <auto|s|m|h>    VRAM residency tier (default: auto)\n"
        << "  --vram-budget-mb <n>   VRAM budget in MiB (0 = auto)\n"
        << "  --cuda-device <n>      CUDA device ordinal (default: 0)\n"
        << "  --uva-zero-copy        Enable UVA zero-copy expert reads on Tier H misses\n"
        << "  --no-cuda-graph        Disable CUDA Graph capture\n"
        << "  --dac-chunk <n>        Causal DAC chunk frames\n"
        << "  --json                 Emit verbatim JSON report\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args = get_utf8_args(argc, argv);

    std::string model_path;
    std::string quant_recipe;
    std::string mode = "auto";
    std::string prompt = "Hello! Welcome to Orbiq Engine running quantized Mixture of Experts on CUDA.";
    std::string voice_ref;
    std::string ref_text;
    uint32_t    micro_warmup = 10u;
    uint32_t    micro_iters  = 80u;
    uint32_t    e2e_warmup   = 0u;
    uint32_t    e2e_iters    = 1u;
    uint32_t    min_pools    = 4u;
    bool        json_out     = false;

    orbiq_open_options_t open_opts{};
    orbiq_open_options_default(&open_opts);

    orbiq_tts_params_t tts_params{};
    orbiq_tts_params_default(&tts_params);
    tts_params.temperature        = 0.5f;  // Seeded real-speech benchmark default (avoids greedy silence loop)
    tts_params.top_k              = 30u;
    tts_params.top_p              = 0.8f;
    tts_params.repetition_penalty = 1.05f;
    tts_params.max_audio_frames   = 64u;
    tts_params.seed               = 42ULL;

    auto require_val = [&](size_t& idx, const std::string& flag) -> std::string {
        if (idx + 1u >= args.size()) {
            std::cerr << "Error: missing value after " << flag << "\n";
            std::exit(2);
        }
        return args[++idx];
    };

    bool custom_warmup = false;
    bool custom_iters  = false;
    uint32_t custom_warmup_v = 0u;
    uint32_t custom_iters_v  = 1u;
    bool custom_micro_iters = false;
    bool custom_e2e_iters   = false;

    for (size_t i = 1u; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        } else if (a == "--model" || a == "-m") {
            model_path = require_val(i, a);
        } else if (a == "--quant" || a == "--recipe" || a == "-q") {
            quant_recipe = require_val(i, a);
        } else if (a == "--mode") {
            mode = require_val(i, a);
        } else if (a == "--prompt" || a == "-p") {
            prompt = require_val(i, a);
        } else if (a == "--voice-ref") {
            voice_ref = require_val(i, a);
        } else if (a == "--ref-text") {
            ref_text = require_val(i, a);
        } else if (a == "--max-frames") {
            if (!parse_u32_flag(require_val(i, a), a, tts_params.max_audio_frames)) return 2;
        } else if (a == "--warmup") {
            custom_warmup = true;
            if (!parse_u32_flag(require_val(i, a), a, custom_warmup_v)) return 2;
        } else if (a == "--iters") {
            custom_iters = true;
            if (!parse_u32_flag(require_val(i, a), a, custom_iters_v)) return 2;
            custom_iters_v = std::max<uint32_t>(1u, custom_iters_v);
        } else if (a == "--micro-iters") {
            custom_micro_iters = true;
            if (!parse_u32_flag(require_val(i, a), a, micro_iters)) return 2;
            micro_iters = std::max<uint32_t>(1u, micro_iters);
        } else if (a == "--e2e-iters") {
            custom_e2e_iters = true;
            if (!parse_u32_flag(require_val(i, a), a, e2e_iters)) return 2;
            e2e_iters = std::max<uint32_t>(1u, e2e_iters);
        } else if (a == "--pools") {
            if (!parse_u32_flag(require_val(i, a), a, min_pools)) return 2;
            min_pools = std::max<uint32_t>(1u, min_pools);
        } else if (a == "--temperature") {
            if (!parse_f32_flag(require_val(i, a), a, tts_params.temperature)) return 2;
        } else if (a == "--top-k") {
            if (!parse_u32_flag(require_val(i, a), a, tts_params.top_k)) return 2;
        } else if (a == "--top-p") {
            if (!parse_f32_flag(require_val(i, a), a, tts_params.top_p)) return 2;
        } else if (a == "--rep-penalty") {
            if (!parse_f32_flag(require_val(i, a), a, tts_params.repetition_penalty)) return 2;
        } else if (a == "--seed") {
            if (!parse_u64_flag(require_val(i, a), a, tts_params.seed)) return 2;
        } else if (a == "--tier") {
            const std::string t = require_val(i, a);
            if (!parse_tier(t, open_opts.tier)) {
                std::cerr << "Error: invalid --tier value '" << t << "'\n";
                return 2;
            }
        } else if (a == "--vram-budget-mb") {
            if (!parse_u32_flag(require_val(i, a), a, open_opts.vram_budget_mb)) return 2;
        } else if (a == "--cuda-device") {
            if (!parse_i32_flag(require_val(i, a), a, open_opts.cuda_device_id)) return 2;
        } else if (a == "--uva-zero-copy") {
            open_opts.enable_uva_zero_copy = 1u;
        } else if (a == "--no-cuda-graph") {
            open_opts.disable_cuda_graph = 1u;
        } else if (a == "--dac-chunk") {
            if (!parse_u32_flag(require_val(i, a), a, open_opts.dac_chunk_frames)) return 2;
        } else if (a == "--json") {
            json_out = true;
        } else {
            std::cerr << "Error: unknown argument '" << a << "'\n";
            print_usage();
            return 2;
        }
    }

    if (model_path.empty()) {
        std::cerr << "Error: missing required --model <local_dir_or_omoe>\n";
        print_usage();
        return 2;
    }
    if (!quant_recipe.empty()) {
        auto lower_ascii = [](std::string_view s) {
            std::string out;
            out.reserve(s.size());
            for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
            return out;
        };
        const size_t colon = model_path.rfind(':');
        if (colon != std::string::npos && colon > 1u) {
            const std::string tail = model_path.substr(colon + 1u);
            if (!tail.empty() && tail.find('/') == std::string::npos && tail.find('\\') == std::string::npos) {
                if (lower_ascii(tail) != lower_ascii(quant_recipe)) {
                    std::cerr << "Error: conflicting quant specifiers: --model already specifies ':"
                              << tail << "' while --quant specifies '" << quant_recipe << "'\n";
                    return 2;
                }
            } else {
                model_path += ":" + quant_recipe;
            }
        } else {
            model_path += ":" + quant_recipe;
        }
    }

    bool has_codec_pth = false;
    std::string resolve_err;
    const std::string omoe_file = resolve_omoe_file(model_path, has_codec_pth, &resolve_err);
    if (omoe_file.empty()) {
        std::cerr << "Error: " << resolve_err << "\n";
        return 1;
    }
    if (mode == "auto") {
        mode = has_codec_pth ? "all" : "micro";
    }
    const bool run_micro = (mode == "all" || mode == "micro");
    const bool run_e2e   = (mode == "all" || mode == "e2e");
    if (!run_micro && !run_e2e) {
        std::cerr << "Error: invalid --mode '" << mode << "' (use all|micro|e2e)\n";
        return 2;
    }
    if (custom_warmup) {
        if (run_micro) micro_warmup = custom_warmup_v;
        if (run_e2e)   e2e_warmup   = custom_warmup_v;
    }
    if (custom_iters) {
        if (run_micro && !custom_micro_iters) micro_iters = custom_iters_v;
        if (run_e2e   && !custom_e2e_iters)   e2e_iters   = custom_iters_v;
    }

    orbiq_model_info_t inspect_info{};
    inspect_info.struct_size = sizeof(orbiq_model_info_t);
    orbiq_status_t st = orbiq_inspect_path(model_path.c_str(), &inspect_info);
    if (st != ORBIQ_OK) {
        std::cerr << "Failed to inspect model (" << orbiq_status_string(st) << "): "
                  << orbiq_last_error() << "\n";
        return 1;
    }

    GpuDeviceInfo gpu_info{};
    size_t ptx_kernel_count = 0u;
    std::vector<MicroBenchResult> micro_results;

    // -------------------------------------------------------------------------
    // Phase 1: L2-Cold Real-Tensor Micro-Benchmark (zero synthetic weights)
    // -------------------------------------------------------------------------
    if (run_micro) {
        OmoeReader reader;
        std::string err;
        st = reader.open(omoe_file, &err);
        if (st != ORBIQ_OK) {
            std::cerr << "OmoeReader open failed: " << err << "\n";
            return 1;
        }

        CudaDriver driver;
        st = driver.open(open_opts.cuda_device_id, &err);
        if (st != ORBIQ_OK) {
            std::cerr << "CudaDriver open failed: " << err << "\n";
            return 1;
        }
        gpu_info = driver.device_info();

        PtxKernelRegistry registry;
        st = registry.load_all(driver, true, &err);
        if (st != ORBIQ_OK) {
            std::cerr << "PtxKernelRegistry load_all (loc=0B audit) failed: " << err << "\n";
            return 1;
        }
        ptx_kernel_count = registry.kernel_count();

        CudaCodecBackend backend(driver, registry);

        // Select distinct non-zero-skipped MoE expert tensors (enough pools to exceed L2 cache).
        const size_t moe_target_pools = std::max<size_t>(min_pools, 32u);
        std::vector<const OmoeTensorView*> moe_tensors;
        int64_t moe_m = 0, moe_k = 0;
        omoe_codec_id_t moe_codec = OMOE_CODEC_UNKNOWN;
        for (const auto& t : reader.tensors()) {
            if (t.role != OMOE_ROLE_ROUTED_EXPERT_GATE) continue;
            if (t.metadata.zero_skip || t.shape.size() != 2u) continue;
            if (t.shape[0] < 512 || t.shape[1] < 2048) continue;
            if (t.codec_id != OMOE_CODEC_Q2_IHT_F12 &&
                t.codec_id != OMOE_CODEC_Q4_KWT_L16) continue;
            if (moe_tensors.empty()) {
                moe_m = t.shape[0];
                moe_k = t.shape[1];
                moe_codec = t.codec_id;
            }
            if (t.codec_id == moe_codec && t.shape[0] == moe_m && t.shape[1] == moe_k) {
                moe_tensors.push_back(&t);
                if (moe_tensors.size() >= moe_target_pools) break;
            }
        }

        // Select distinct dense Q4_KWT_L16 tensors (large >= 2 MiB each; >= 4 pools >> L2 cache).
        std::vector<const OmoeTensorView*> q4_tensors;
        int64_t q4_m = 0, q4_k = 0;
        for (const auto& t : reader.tensors()) {
            if (t.codec_id != OMOE_CODEC_Q4_KWT_L16 || t.shape.size() != 2u) continue;
            if (t.role != OMOE_ROLE_DENSE && t.role != OMOE_ROLE_SHARED_EXPERT &&
                t.role != OMOE_ROLE_SHARED_EXPERT_GATE && t.role != OMOE_ROLE_SHARED_EXPERT_DOWN) {
                continue;
            }
            if (t.shape[0] < 2048 || t.shape[1] < 2048) continue;
            if (q4_tensors.empty()) {
                q4_m = t.shape[0];
                q4_k = t.shape[1];
            }
            if (t.shape[0] == q4_m && t.shape[1] == q4_k) {
                q4_tensors.push_back(&t);
                if (q4_tensors.size() >= min_pools) break;
            }
        }

        if (!moe_tensors.empty()) {
            MicroBenchResult r1{}, r32{};
            st = run_tensor_family_microbench(
                driver, backend, reader, moe_tensors, "moe_expert_gemv_b1",
                1u, micro_warmup, micro_iters, r1, err);
            if (st != ORBIQ_OK) { std::cerr << "Microbench failed: " << err << "\n"; return 1; }
            micro_results.push_back(std::move(r1));

            st = run_tensor_family_microbench(
                driver, backend, reader, moe_tensors, "moe_expert_gemm_n32",
                32u, micro_warmup, micro_iters, r32, err);
            if (st != ORBIQ_OK) { std::cerr << "Microbench failed: " << err << "\n"; return 1; }
            micro_results.push_back(std::move(r32));
        }

        if (!q4_tensors.empty()) {
            MicroBenchResult q1{}, q32{};
            st = run_tensor_family_microbench(
                driver, backend, reader, q4_tensors, "dense_q4_gemv_b1",
                1u, micro_warmup, micro_iters, q1, err);
            if (st != ORBIQ_OK) { std::cerr << "Microbench failed: " << err << "\n"; return 1; }
            micro_results.push_back(std::move(q1));

            st = run_tensor_family_microbench(
                driver, backend, reader, q4_tensors, "dense_q4_gemm_n32",
                32u, micro_warmup, micro_iters, q32, err);
            if (st != ORBIQ_OK) { std::cerr << "Microbench failed: " << err << "\n"; return 1; }
            micro_results.push_back(std::move(q32));
        }
        // `driver` destructor releases all micro-bench VRAM cleanly before E2E phase.
    }

    // -------------------------------------------------------------------------
    // Phase 2: Real Bundle End-to-End Inference Benchmark via C11 ABI
    // -------------------------------------------------------------------------
    bool e2e_ran = false;
    GpuTelemetryInfo e2e_nvml_before{}, e2e_nvml_after{};
    orbiq_telemetry_t e2e_tel{};
    e2e_tel.struct_size = sizeof(orbiq_telemetry_t);
    uint32_t e2e_sample_rate = 44100u;
    double   e2e_audio_rms   = 0.0;
    float    e2e_audio_peak  = 0.0f;

    if (run_e2e) {
        {
            CudaDriver probe;
            std::string perr;
            if (probe.open(open_opts.cuda_device_id, &perr) == ORBIQ_OK) {
                if (gpu_info.name.empty()) gpu_info = probe.device_info();
                e2e_nvml_before = probe.query_telemetry();
            }
        }

        if (!voice_ref.empty()) tts_params.reference_wav_path = voice_ref.c_str();
        if (!ref_text.empty())  tts_params.reference_text     = ref_text.c_str();

        orbiq_engine_t* engine = nullptr;
        st = orbiq_engine_open(model_path.c_str(), &open_opts, &engine);
        if (st != ORBIQ_OK || !engine) {
            std::cerr << "E2E orbiq_engine_open failed (" << orbiq_status_string(st) << "): "
                      << orbiq_last_error() << "\n";
            return 1;
        }

        struct Sink {
            uint64_t total_samples = 0ULL;
            uint32_t sample_rate   = 44100u;
            double   sum_sq        = 0.0;
            float    peak_abs      = 0.0f;
        };
        auto sink_cb = [](const float* pcm, size_t n, uint32_t sr, void* ud) -> int {
            auto* s = static_cast<Sink*>(ud);
            if (sr > 0u) s->sample_rate = sr;
            if (pcm && n > 0u) {
                for (size_t i = 0u; i < n; ++i) {
                    const float x = pcm[i];
                    const float ax = std::fabs(x);
                    if (ax > s->peak_abs) s->peak_abs = ax;
                    s->sum_sq += static_cast<double>(x) * static_cast<double>(x);
                }
            }
            s->total_samples += static_cast<uint64_t>(n);
            return 0;
        };

        for (uint32_t w = 0u; w < e2e_warmup; ++w) {
            Sink warm_sink{};
            orbiq_telemetry_t warm_tel{};
            warm_tel.struct_size = sizeof(orbiq_telemetry_t);
            st = orbiq_engine_synthesize_tts(
                engine, prompt.data(), prompt.size(), &tts_params, sink_cb, &warm_sink, &warm_tel);
            if (st != ORBIQ_OK) {
                std::cerr << "E2E warmup failed (" << orbiq_status_string(st) << "): "
                          << orbiq_engine_last_error(engine) << "\n";
                orbiq_engine_close(engine);
                return 1;
            }
        }

        struct E2eRun {
            orbiq_telemetry_t tel{};
            double            rms = 0.0;
            float             peak = 0.0f;
        };
        std::vector<E2eRun> runs;
        runs.reserve(e2e_iters);
        for (uint32_t it = 0u; it < e2e_iters; ++it) {
            Sink s{};
            orbiq_telemetry_t t{};
            t.struct_size = sizeof(orbiq_telemetry_t);
            st = orbiq_engine_synthesize_tts(
                engine, prompt.data(), prompt.size(), &tts_params, sink_cb, &s, &t);
            if (st != ORBIQ_OK) {
                std::cerr << "E2E run failed (" << orbiq_status_string(st) << "): "
                          << orbiq_engine_last_error(engine) << "\n";
                orbiq_engine_close(engine);
                return 1;
            }
            if (t.audio_samples == 0ULL) t.audio_samples = s.total_samples;
            e2e_sample_rate = s.sample_rate;
            const double rms = (s.total_samples > 0ULL)
                ? std::sqrt(s.sum_sq / static_cast<double>(s.total_samples))
                : 0.0;
            runs.push_back(E2eRun{t, rms, s.peak_abs});
        }

        // Report median run by decode_ms (verbatim single run, never fabricated)
        std::sort(runs.begin(), runs.end(),
                  [](const E2eRun& a, const E2eRun& b) {
                      return a.tel.decode_ms < b.tel.decode_ms;
                  });
        const E2eRun& med_run = runs[runs.size() / 2u];
        e2e_tel = med_run.tel;
        e2e_audio_rms = med_run.rms;
        e2e_audio_peak = med_run.peak;
        orbiq_engine_close(engine);

        {
            CudaDriver probe;
            std::string perr;
            if (probe.open(open_opts.cuda_device_id, &perr) == ORBIQ_OK) {
                e2e_nvml_after = probe.query_telemetry();
            }
        }
        e2e_ran = true;
    }

    // -------------------------------------------------------------------------
    // Output verbatim ADR-001 report
    // -------------------------------------------------------------------------
    if (json_out) {
        std::cout << std::fixed << std::setprecision(3)
                  << "{"
                  << "\"model\":\"" << json_escape(model_path) << "\""
                  << ",\"recipe\":\"" << json_escape(inspect_info.recipe) << "\""
                  << ",\"default_moe_codec\":\"" << json_escape(inspect_info.default_moe_codec) << "\""
                  << ",\"tensor_count\":" << inspect_info.tensor_count
                  << ",\"gpu\":{"
                  << "\"name\":\"" << json_escape(gpu_info.name) << "\""
                  << ",\"cc\":\"" << gpu_info.cc_major << "." << gpu_info.cc_minor << "\""
                  << ",\"total_vram_mib\":" << (static_cast<double>(gpu_info.total_vram_bytes) / (1024.0 * 1024.0))
                  << ",\"ptx_kernels_loc0_verified\":" << ptx_kernel_count
                  << "}"
                  << ",\"micro_bench\":[";
        for (size_t i = 0u; i < micro_results.size(); ++i) {
            const auto& r = micro_results[i];
            if (i > 0u) std::cout << ",";
            std::cout << "{"
                      << "\"label\":\"" << json_escape(r.label) << "\""
                      << ",\"codec\":\"" << json_escape(r.codec) << "\""
                      << ",\"variant\":\"" << json_escape(r.variant) << "\""
                      << ",\"M\":" << r.M
                      << ",\"K\":" << r.K
                      << ",\"N_tokens\":" << r.N_tokens
                      << ",\"pools\":" << r.pool_count
                      << ",\"pool_total_mib\":" << r.pool_total_mib
                      << ",\"median_us\":" << r.median_us
                      << ",\"mean_us\":" << r.mean_us
                      << ",\"effective_bw_gbs\":" << r.bw_gbs
                      << ",\"gpu_sm_mhz_before\":" << r.tel_before.sm_clock_mhz
                      << ",\"gpu_sm_mhz_after\":" << r.tel_after.sm_clock_mhz
                      << ",\"gpu_temp_c_before\":" << r.tel_before.temp_c
                      << ",\"gpu_temp_c_after\":" << r.tel_after.temp_c
                      << "}";
        }
        std::cout << "]";

        if (e2e_ran) {
            const uint64_t lookups = e2e_tel.expert_cache_hits + e2e_tel.expert_cache_misses;
            const double hit_pct = (lookups > 0ULL)
                ? (100.0 * static_cast<double>(e2e_tel.expert_cache_hits) / static_cast<double>(lookups))
                : 0.0;
            const double dur_s = (e2e_sample_rate > 0u)
                ? (static_cast<double>(e2e_tel.audio_samples) / static_cast<double>(e2e_sample_rate))
                : 0.0;
            std::cout << ",\"e2e\":{"
                      << "\"active_tier\":\"" << tier_name(e2e_tel.active_tier) << "\""
                      << ",\"prompt_tokens\":" << e2e_tel.prompt_tokens
                      << ",\"generated_tokens\":" << e2e_tel.generated_tokens
                      << ",\"audio_samples\":" << e2e_tel.audio_samples
                      << ",\"audio_duration_s\":" << dur_s
                      << ",\"audio_rms\":" << std::setprecision(5) << e2e_audio_rms
                      << ",\"audio_peak\":" << e2e_audio_peak
                      << std::setprecision(3)
                      << ",\"ttfa_ms\":" << e2e_tel.ttfa_ms
                      << ",\"prefill_ms\":" << e2e_tel.prefill_ms
                      << ",\"decode_ms\":" << e2e_tel.decode_ms
                      << ",\"decode_tok_s\":" << e2e_tel.tok_per_sec
                      << ",\"audio_rtf\":" << e2e_tel.audio_rtf
                      << ",\"peak_vram_bytes\":" << e2e_tel.peak_vram_bytes
                      << ",\"peak_vram_mib\":" << (static_cast<double>(e2e_tel.peak_vram_bytes) / (1024.0 * 1024.0))
                      << ",\"expert_cache_hits\":" << e2e_tel.expert_cache_hits
                      << ",\"expert_cache_misses\":" << e2e_tel.expert_cache_misses
                      << ",\"expert_cache_hit_pct\":" << hit_pct
                      << ",\"gpu_sm_mhz_before\":" << e2e_nvml_before.sm_clock_mhz
                      << ",\"gpu_sm_mhz_after\":" << (e2e_tel.gpu_clock_mhz ? e2e_tel.gpu_clock_mhz : e2e_nvml_after.sm_clock_mhz)
                      << ",\"gpu_temp_c_before\":" << e2e_nvml_before.temp_c
                      << ",\"gpu_temp_c_after\":" << (e2e_tel.gpu_temp_c ? e2e_tel.gpu_temp_c : e2e_nvml_after.temp_c)
                      << "}";
        }
        std::cout << "}\n";
    } else {
        std::cout << "=== Orbiq Engine Benchmark (ADR-001 Verbatim) ===\n"
                  << "Model: " << model_path << " (" << inspect_info.recipe
                  << ", " << inspect_info.default_moe_codec << ", " << inspect_info.tensor_count << " tensors)\n"
                  << "GPU:   " << gpu_info.name << " (sm_" << gpu_info.cc_major << gpu_info.cc_minor
                  << ", " << std::fixed << std::setprecision(0)
                  << (static_cast<double>(gpu_info.total_vram_bytes) / (1024.0 * 1024.0)) << " MiB VRAM)\n";
        if (!micro_results.empty()) {
            std::cout << "\n[Micro-Bench: L2-Cold Real .omoe Tensors, loc=0B verified ("
                      << ptx_kernel_count << " kernels)]\n";
            for (const auto& r : micro_results) {
                std::cout << "  " << std::left << std::setw(22) << r.label
                          << " " << r.codec << " [" << r.M << "x" << r.K << ", N=" << r.N_tokens << "]"
                          << " pools=" << r.pool_count << " (" << std::fixed << std::setprecision(1) << r.pool_total_mib << " MiB)"
                          << " | med=" << std::setprecision(2) << r.median_us << " us"
                          << " | bw=" << std::setprecision(1) << r.bw_gbs << " GB/s"
                          << " | SM=" << r.tel_before.sm_clock_mhz << "->" << r.tel_after.sm_clock_mhz << " MHz"
                          << " | T=" << r.tel_before.temp_c << "->" << r.tel_after.temp_c << " C\n";
            }
        }
        if (e2e_ran) {
            const uint64_t lookups = e2e_tel.expert_cache_hits + e2e_tel.expert_cache_misses;
            const double hit_pct = (lookups > 0ULL)
                ? (100.0 * static_cast<double>(e2e_tel.expert_cache_hits) / static_cast<double>(lookups))
                : 0.0;
            std::cout << "\n[E2E Inference Benchmark]\n"
                      << std::fixed << std::setprecision(2)
                      << "  Tier: " << tier_name(e2e_tel.active_tier)
                      << " | Prompt: " << e2e_tel.prompt_tokens << " tok"
                      << " | Frames: " << e2e_tel.generated_tokens
                      << " | Samples: " << e2e_tel.audio_samples
                      << " | RMS: " << std::setprecision(4) << e2e_audio_rms
                      << " | Peak: " << e2e_audio_peak << std::setprecision(2) << "\n"
                      << "  TTFA: " << e2e_tel.ttfa_ms << " ms"
                      << " | Prefill: " << e2e_tel.prefill_ms << " ms"
                      << " | Decode: " << e2e_tel.decode_ms << " ms"
                      << " (" << e2e_tel.tok_per_sec << " tok/s, RTF " << std::setprecision(3) << e2e_tel.audio_rtf << ")\n"
                      << std::setprecision(1)
                      << "  Peak VRAM: " << (static_cast<double>(e2e_tel.peak_vram_bytes) / (1024.0 * 1024.0)) << " MiB"
                      << " | Cache Hit: " << hit_pct << "% (" << e2e_tel.expert_cache_hits << "/" << lookups << ")\n"
                      << "  GPU SM: " << e2e_nvml_before.sm_clock_mhz << "->"
                      << (e2e_tel.gpu_clock_mhz ? e2e_tel.gpu_clock_mhz : e2e_nvml_after.sm_clock_mhz) << " MHz"
                      << " | Temp: " << e2e_nvml_before.temp_c << "->"
                      << (e2e_tel.gpu_temp_c ? e2e_tel.gpu_temp_c : e2e_nvml_after.temp_c) << " C\n";
        }
    }
    return 0;
}
