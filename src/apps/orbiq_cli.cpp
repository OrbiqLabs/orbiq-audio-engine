#include "core/wav_io.h"
#include "orbiq/engine.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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

bool is_blank_utf8(std::string_view s) noexcept {
    for (unsigned char c : s) {
        if (c > 0x20u) return false;
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\v' && c != '\f') {
            return false;
        }
    }
    return true;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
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
    const std::string low = to_lower_ascii(s);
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

bool read_utf8_file(const std::string& path_utf8, std::string& out, std::string& err) {
    const auto* u8 = reinterpret_cast<const char8_t*>(path_utf8.data());
    const std::filesystem::path p(std::u8string_view(u8, path_utf8.size()));
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        err = "Failed to open prompt file: " + path_utf8;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    // Strip UTF-8 BOM if present
    if (out.size() >= 3u &&
        static_cast<unsigned char>(out[0]) == 0xEFu &&
        static_cast<unsigned char>(out[1]) == 0xBBu &&
        static_cast<unsigned char>(out[2]) == 0xBFu) {
        out.erase(0u, 3u);
    }
    return true;
}

void print_usage() {
    std::cout
        << "Orbiq Engine CLI (ABI v" << orbiq_abi_version() << ")\n"
        << "Usage:\n"
        << "  orbiq-cli --inspect <local_dir_or_omoe> [--json]\n"
        << "  orbiq-cli --verify  <local_dir_or_omoe> [--full-sha256] [--json]\n"
        << "  orbiq-cli --tts --model <local_dir_or_omoe> --prompt <utf8> [options]\n"
        << "\nTTS Options:\n"
        << "  --model <path>           Local bundle directory or model.omoe path\n"
        << "  --prompt <utf8>          UTF-8 text prompt (supports <|speaker:0|>, Vietnamese diacritics)\n"
        << "  --prompt-file <path>     Read UTF-8 prompt from file\n"
        << "  --voice-ref <wav>        Optional reference WAV for zero-shot voice cloning\n"
        << "  --ref-text <utf8>        Optional reference transcript for --voice-ref\n"
        << "  --out <wav>              Output 44.1 kHz PCM16 WAV path (default: out.wav)\n"
        << "  --temperature <f>        Sampling temperature (default: 0.7)\n"
        << "  --top-p <f>              Nucleus top-p (default: 0.8)\n"
        << "  --top-k <n>              Top-k (default: 30)\n"
        << "  --rep-penalty <f>        Repetition penalty (default: 1.1)\n"
        << "  --max-frames <n>         Max audio frames (default: 512)\n"
        << "  --seed <n>               RNG seed (default: 42)\n"
        << "  --tier <auto|s|m|h>      VRAM residency tier (default: auto)\n"
        << "  --vram-budget-mb <n>     Override VRAM budget in MiB (0 = auto)\n"
        << "  --cuda-device <n>        CUDA device ordinal (default: 0)\n"
        << "  --uva-zero-copy          Enable UVA zero-copy expert reads on Tier H misses\n"
        << "  --no-prefix-cache        Disable voice-reference prefix cache\n"
        << "  --no-cuda-graph          Disable CUDA Graph capture\n"
        << "  --dac-chunk <n>          Causal DAC streaming chunk frames (default: 0=auto)\n"
        << "  --json                   Emit machine-readable JSON summary\n";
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

void print_model_info_json(const orbiq_model_info_t& info) {
    std::cout
        << "{"
        << "\"format_version\":" << info.format_version
        << ",\"flags\":" << info.flags
        << ",\"active_tier\":\"" << tier_name(info.active_tier) << "\""
        << ",\"tensor_count\":" << info.tensor_count
        << ",\"codec_table_count\":" << info.codec_table_count
        << ",\"num_layers\":" << info.num_layers
        << ",\"hidden_size\":" << info.hidden_size
        << ",\"moe_intermediate_size\":" << info.moe_intermediate_size
        << ",\"vocab_size\":" << info.vocab_size
        << ",\"num_experts\":" << info.num_experts
        << ",\"top_k\":" << info.top_k
        << ",\"has_audio_codec\":" << (info.has_audio_codec ? "true" : "false")
        << ",\"model_file_bytes\":" << info.model_file_bytes
        << ",\"architecture\":\"" << json_escape(info.architecture) << "\""
        << ",\"recipe\":\"" << json_escape(info.recipe) << "\""
        << ",\"default_moe_codec\":\"" << json_escape(info.default_moe_codec) << "\""
        << ",\"shared_expert_codec\":\"" << json_escape(info.shared_expert_codec) << "\""
        << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args = get_utf8_args(argc, argv);
    if (args.size() <= 1u) {
        print_usage();
        return 1;
    }

    enum class Mode { None, Inspect, Verify, Tts };
    Mode mode = Mode::None;

    std::string model_path;
    std::string quant_tag;
    std::string prompt;
    std::string prompt_file;
    std::string voice_ref;
    std::string ref_text;
    std::string out_wav = "out.wav";
    bool        full_sha256 = false;
    bool        json_out    = false;

    orbiq_open_options_t open_opts{};
    orbiq_open_options_default(&open_opts);

    orbiq_tts_params_t tts_params{};
    orbiq_tts_params_default(&tts_params);

    auto require_val = [&](size_t& idx, const std::string& flag) -> std::string {
        if (idx + 1u >= args.size()) {
            std::cerr << "Error: missing value after " << flag << "\n";
            std::exit(2);
        }
        return args[++idx];
    };

    for (size_t i = 1u; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        } else if (a == "-V" || a == "--version") {
            std::cout << "orbiq-cli ABI v" << orbiq_abi_version() << "\n";
            return 0;
        } else if (a == "--inspect") {
            mode = Mode::Inspect;
            if (i + 1u < args.size() && !args[i + 1u].empty() && args[i + 1u][0] != '-') {
                model_path = args[++i];
            }
        } else if (a == "--verify") {
            mode = Mode::Verify;
            if (i + 1u < args.size() && !args[i + 1u].empty() && args[i + 1u][0] != '-') {
                model_path = args[++i];
            }
        } else if (a == "--tts") {
            mode = Mode::Tts;
        } else if (a == "--model" || a == "-m") {
            model_path = require_val(i, a);
        } else if (a == "--quant" || a == "--recipe" || a == "-q") {
            quant_tag = require_val(i, a);
        } else if (a == "--prompt" || a == "-p") {
            prompt = require_val(i, a);
        } else if (a == "--prompt-file") {
            prompt_file = require_val(i, a);
        } else if (a == "--voice-ref") {
            voice_ref = require_val(i, a);
        } else if (a == "--ref-text") {
            ref_text = require_val(i, a);
        } else if (a == "--out" || a == "-o") {
            out_wav = require_val(i, a);
        } else if (a == "--full-sha256" || a == "--verify-sha256") {
            full_sha256 = true;
            open_opts.verify_sha256 = 1u;
        } else if (a == "--temperature") {
            if (!parse_f32_flag(require_val(i, a), a, tts_params.temperature)) return 2;
        } else if (a == "--top-p") {
            if (!parse_f32_flag(require_val(i, a), a, tts_params.top_p)) return 2;
        } else if (a == "--top-k") {
            if (!parse_u32_flag(require_val(i, a), a, tts_params.top_k)) return 2;
        } else if (a == "--rep-penalty") {
            if (!parse_f32_flag(require_val(i, a), a, tts_params.repetition_penalty)) return 2;
        } else if (a == "--max-frames") {
            if (!parse_u32_flag(require_val(i, a), a, tts_params.max_audio_frames)) return 2;
        } else if (a == "--seed") {
            if (!parse_u64_flag(require_val(i, a), a, tts_params.seed)) return 2;
        } else if (a == "--tier") {
            const std::string t = require_val(i, a);
            if (!parse_tier(t, open_opts.tier)) {
                std::cerr << "Error: invalid --tier value '" << t << "' (use auto|s|m|h)\n";
                return 2;
            }
        } else if (a == "--vram-budget-mb") {
            if (!parse_u32_flag(require_val(i, a), a, open_opts.vram_budget_mb)) return 2;
        } else if (a == "--cuda-device") {
            if (!parse_i32_flag(require_val(i, a), a, open_opts.cuda_device_id)) return 2;
        } else if (a == "--uva-zero-copy") {
            open_opts.enable_uva_zero_copy = 1u;
        } else if (a == "--no-prefix-cache") {
            open_opts.disable_prefix_cache = 1u;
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

    if (mode == Mode::None) {
        std::cerr << "Error: specify one of --inspect, --verify, or --tts\n";
        print_usage();
        return 2;
    }
    if (model_path.empty()) {
        std::cerr << "Error: missing --model <local_dir_or_omoe>\n";
        return 2;
    }
    if (!quant_tag.empty()) {
        const size_t colon = model_path.rfind(':');
        if (colon != std::string::npos && colon > 1u) {
            const std::string tail = model_path.substr(colon + 1u);
            if (!tail.empty() && tail.find('/') == std::string::npos && tail.find('\\') == std::string::npos) {
                if (to_lower_ascii(tail) != to_lower_ascii(quant_tag)) {
                    std::cerr << "Error: conflicting quant specifiers: --model already specifies ':"
                              << tail << "' while --quant specifies '" << quant_tag << "'\n";
                    return 2;
                }
            } else {
                model_path += ":" + quant_tag;
            }
        } else {
            model_path += ":" + quant_tag;
        }
    }

    if (mode == Mode::Inspect) {
        orbiq_model_info_t info{};
        info.struct_size = sizeof(orbiq_model_info_t);
        const orbiq_status_t st = orbiq_inspect_path(model_path.c_str(), &info);
        if (st != ORBIQ_OK) {
            std::cerr << "Inspect failed (" << orbiq_status_string(st) << "): "
                      << orbiq_last_error() << "\n";
            return 1;
        }
        if (json_out) {
            print_model_info_json(info);
        } else {
            const double gib = static_cast<double>(info.model_file_bytes) / (1024.0 * 1024.0 * 1024.0);
            std::cout << "Model:               " << model_path << "\n"
                      << "Architecture:        " << info.architecture << "\n"
                      << "Recipe:              " << info.recipe << "\n"
                      << "Format Version:      " << info.format_version << "\n"
                      << "File Size:           " << std::fixed << std::setprecision(3) << gib << " GiB ("
                      << info.model_file_bytes << " bytes)\n"
                      << "Tensors:             " << info.tensor_count << "\n"
                      << "Codec Tables:        " << info.codec_table_count << "\n"
                      << "Default MoE Codec:   " << info.default_moe_codec << "\n"
                      << "Shared Expert Codec: " << info.shared_expert_codec << "\n"
                      << "Layers / Hidden:     " << info.num_layers << " / " << info.hidden_size << "\n"
                      << "MoE Experts / Top-K: " << info.num_experts << " / " << info.top_k << "\n"
                      << "Vocab Size:          " << info.vocab_size << "\n"
                      << "Audio Codec (DAC):   " << (info.has_audio_codec ? "present (codec.pth)" : "absent") << "\n";
        }
        return 0;
    }

    if (mode == Mode::Verify) {
        const orbiq_status_t st = orbiq_verify_path(model_path.c_str(), full_sha256 ? 1 : 0);
        if (st != ORBIQ_OK) {
            std::cerr << "Verify failed (" << orbiq_status_string(st) << "): "
                      << orbiq_last_error() << "\n";
            return 1;
        }
        if (json_out) {
            std::cout << "{\"status\":\"ok\",\"full_sha256\":" << (full_sha256 ? "true" : "false") << "}\n";
        } else {
            std::cout << "PASS: " << model_path
                      << (full_sha256 ? " (header CRC32 + bounds + full SHA-256)"
                                      : " (header CRC32 + bounds + codec table SHA-256)")
                      << "\n";
        }
        return 0;
    }

    // Mode::Tts
    if (!prompt_file.empty()) {
        std::string ferr;
        if (!read_utf8_file(prompt_file, prompt, ferr)) {
            std::cerr << "Error: " << ferr << "\n";
            return 2;
        }
    }
    if (prompt.empty() || is_blank_utf8(prompt)) {
        std::cerr << "Error (ORBIQ_ERR_INVALID_ARG): --tts requires non-empty, non-blank --prompt <utf8> or --prompt-file <path>\n";
        return 2;
    }

    if (!voice_ref.empty()) tts_params.reference_wav_path = voice_ref.c_str();
    if (!ref_text.empty())  tts_params.reference_text     = ref_text.c_str();

    orbiq_engine_t* engine = nullptr;
    orbiq_status_t st = orbiq_engine_open(model_path.c_str(), &open_opts, &engine);
    if (st != ORBIQ_OK || !engine) {
        std::cerr << "Engine open failed (" << orbiq_status_string(st) << "): "
                  << orbiq_last_error() << "\n";
        return 1;
    }

    struct PcmCollector {
        std::vector<float> samples;
        uint32_t           sample_rate = 44100u;
    };
    PcmCollector collector;

    auto pcm_cb = [](const float* pcm, size_t n, uint32_t sr, void* ud) -> int {
        auto* c = static_cast<PcmCollector*>(ud);
        if (sr > 0u) c->sample_rate = sr;
        if (pcm && n > 0u) {
            c->samples.insert(c->samples.end(), pcm, pcm + n);
        }
        return 0;
    };

    orbiq_telemetry_t tel{};
    tel.struct_size = sizeof(orbiq_telemetry_t);
    st = orbiq_engine_synthesize_tts(
        engine, prompt.data(), prompt.size(), &tts_params, pcm_cb, &collector, &tel);
    if (st != ORBIQ_OK) {
        std::cerr << "TTS synthesis failed (" << orbiq_status_string(st) << "): "
                  << orbiq_engine_last_error(engine) << "\n";
        orbiq_engine_close(engine);
        return (st == ORBIQ_ERR_INVALID_ARG) ? 2 : 1;
    }

    std::string wav_err;
    st = orbiq::core::WavIo::write_pcm16(out_wav, collector.samples, collector.sample_rate, &wav_err);
    orbiq_engine_close(engine);
    if (st != ORBIQ_OK) {
        std::cerr << "Failed to write WAV '" << out_wav << "': " << wav_err << "\n";
        return 1;
    }

    const double duration_s = (collector.sample_rate > 0u)
        ? (static_cast<double>(collector.samples.size()) / static_cast<double>(collector.sample_rate))
        : 0.0;
    const uint64_t total_lookups = tel.expert_cache_hits + tel.expert_cache_misses;
    const double hit_pct = (total_lookups > 0ULL)
        ? (100.0 * static_cast<double>(tel.expert_cache_hits) / static_cast<double>(total_lookups))
        : 0.0;
    const double peak_vram_mib = static_cast<double>(tel.peak_vram_bytes) / (1024.0 * 1024.0);

    if (json_out) {
        std::cout << std::fixed << std::setprecision(3)
                  << "{"
                  << "\"out_wav\":\"" << json_escape(out_wav) << "\""
                  << ",\"active_tier\":\"" << tier_name(tel.active_tier) << "\""
                  << ",\"sample_rate\":" << collector.sample_rate
                  << ",\"audio_samples\":" << collector.samples.size()
                  << ",\"audio_duration_s\":" << duration_s
                  << ",\"prompt_tokens\":" << tel.prompt_tokens
                  << ",\"generated_tokens\":" << tel.generated_tokens
                  << ",\"ttfa_ms\":" << tel.ttfa_ms
                  << ",\"prefill_ms\":" << tel.prefill_ms
                  << ",\"decode_ms\":" << tel.decode_ms
                  << ",\"tok_per_sec\":" << tel.tok_per_sec
                  << ",\"audio_rtf\":" << tel.audio_rtf
                  << ",\"peak_vram_bytes\":" << tel.peak_vram_bytes
                  << ",\"peak_vram_mib\":" << peak_vram_mib
                  << ",\"expert_cache_hits\":" << tel.expert_cache_hits
                  << ",\"expert_cache_misses\":" << tel.expert_cache_misses
                  << ",\"expert_cache_hit_pct\":" << hit_pct
                  << ",\"gpu_clock_mhz\":" << tel.gpu_clock_mhz
                  << ",\"gpu_temp_c\":" << tel.gpu_temp_c
                  << "}\n";
    } else {
        std::cout << std::fixed << std::setprecision(2)
                  << "Wrote " << out_wav << " (" << collector.samples.size() << " samples, "
                  << duration_s << " s @ " << collector.sample_rate << " Hz)\n"
                  << "Tier: " << tier_name(tel.active_tier)
                  << " | Prompt: " << tel.prompt_tokens << " tok"
                  << " | Generated: " << tel.generated_tokens << " frames\n"
                  << "TTFA: " << tel.ttfa_ms << " ms"
                  << " | Prefill: " << tel.prefill_ms << " ms"
                  << " | Decode: " << tel.decode_ms << " ms"
                  << " (" << tel.tok_per_sec << " tok/s, RTF " << std::setprecision(3) << tel.audio_rtf << ")\n"
                  << std::setprecision(1)
                  << "Peak VRAM: " << peak_vram_mib << " MiB"
                  << " | Expert Cache Hit: " << hit_pct << "% ("
                  << tel.expert_cache_hits << "/" << total_lookups << ")"
                  << " | GPU: " << tel.gpu_clock_mhz << " MHz, " << tel.gpu_temp_c << " C\n";
    }
    return 0;
}
