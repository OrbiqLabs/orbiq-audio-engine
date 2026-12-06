#include "apps/http_server.h"
#include "orbiq/engine.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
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

std::atomic<bool> g_shutdown_requested{false};

#if defined(_WIN32)
BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT ||
        ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
        g_shutdown_requested.store(true, std::memory_order_release);
        return TRUE;
    }
    return FALSE;
}
#else
void posix_signal_handler(int) {
    g_shutdown_requested.store(true, std::memory_order_release);
}
#endif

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

bool parse_tier(std::string_view s, uint32_t& out) {
    std::string low;
    for (unsigned char c : s) low.push_back(static_cast<char>(std::tolower(c)));
    if (low == "auto" || low == "0") { out = ORBIQ_TIER_AUTO; return true; }
    if (low == "s"    || low == "1") { out = ORBIQ_TIER_S;    return true; }
    if (low == "m"    || low == "2") { out = ORBIQ_TIER_M;    return true; }
    if (low == "h"    || low == "3") { out = ORBIQ_TIER_H;    return true; }
    return false;
}

void print_usage() {
    std::cout
        << "Orbiq Engine HTTP/1.1 Server (ABI v" << orbiq_abi_version() << ")\n"
        << "Usage:\n"
        << "  orbiq-server --model <local_dir_or_omoe> [options]\n\n"
        << "Options:\n"
        << "  --model <path>         Local bundle directory, <dir>:<QUANT>, or .omoe path (required)\n"
        << "  --quant <recipe>       Select quant recipe inside multi-quant bundle (e.g. OQ2_M)\n"
        << "  --host <ip>            Bind host (default: 127.0.0.1)\n"
        << "  --port <port>          Bind port (default: 8080; 0 = ephemeral)\n"
        << "  --model-id <name>      Override model ID reported by /v1/models\n"
        << "  --tier <auto|s|m|h>    VRAM residency tier (default: auto)\n"
        << "  --vram-budget-mb <n>   VRAM budget in MiB (0 = auto)\n"
        << "  --cuda-device <n>      CUDA device ordinal (default: 0)\n"
        << "  --uva-zero-copy        Enable UVA zero-copy expert reads on Tier H misses\n"
        << "  --no-prefix-cache      Disable voice-reference prefix cache\n"
        << "  --no-cuda-graph        Disable CUDA Graph capture\n"
        << "  --dac-chunk <n>        Causal DAC chunk frames (default: 0=auto)\n"
        << "  --verify-sha256        Verify full SHA-256 on load\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args = get_utf8_args(argc, argv);

    std::string model_path;
    std::string quant_recipe;
    orbiq::apps::HttpServerConfig srv_cfg{};
    orbiq_open_options_t open_opts{};
    orbiq_open_options_default(&open_opts);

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
        } else if (a == "--model" || a == "-m") {
            model_path = require_val(i, a);
        } else if (a == "--quant" || a == "--recipe" || a == "-q") {
            quant_recipe = require_val(i, a);
        } else if (a == "--host") {
            srv_cfg.host = require_val(i, a);
        } else if (a == "--port") {
            uint32_t p = 0u;
            if (!parse_u32_flag(require_val(i, a), a, p) || p > 65535u) {
                if (p > 65535u) std::cerr << "Error: port out of range (0..65535): " << p << "\n";
                return 2;
            }
            srv_cfg.port = static_cast<uint16_t>(p);
        } else if (a == "--model-id") {
            srv_cfg.model_id = require_val(i, a);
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
        } else if (a == "--no-prefix-cache") {
            open_opts.disable_prefix_cache = 1u;
        } else if (a == "--no-cuda-graph") {
            open_opts.disable_cuda_graph = 1u;
        } else if (a == "--dac-chunk") {
            if (!parse_u32_flag(require_val(i, a), a, open_opts.dac_chunk_frames)) return 2;
        } else if (a == "--verify-sha256") {
            open_opts.verify_sha256 = 1u;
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

    orbiq_engine_t* engine = nullptr;
    orbiq_status_t st = orbiq_engine_open(model_path.c_str(), &open_opts, &engine);
    if (st != ORBIQ_OK || !engine) {
        std::cerr << "Failed to open model (" << orbiq_status_string(st) << "): "
                  << orbiq_last_error() << "\n";
        return 1;
    }

    orbiq_model_info_t info{};
    info.struct_size = sizeof(orbiq_model_info_t);
    (void)orbiq_engine_inspect(engine, &info);

    orbiq::apps::HttpServer server(engine, srv_cfg);
    std::string err;
    st = server.start(&err);
    if (st != ORBIQ_OK) {
        std::cerr << "Failed to start HTTP server: " << err << "\n";
        orbiq_engine_close(engine);
        return 1;
    }

#if defined(_WIN32)
    ::SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
    std::signal(SIGINT, posix_signal_handler);
    std::signal(SIGTERM, posix_signal_handler);
    std::signal(SIGPIPE, SIG_IGN);
#endif

    const double vram_mib = static_cast<double>(info.vram_used_bytes) / (1024.0 * 1024.0);
    std::cout << "Orbiq Server listening on http://" << server.bound_host()
              << ":" << server.bound_port() << "\n"
              << "  Model:   " << (info.recipe[0] ? info.recipe : info.architecture)
              << " (" << info.tensor_count << " tensors, VRAM "
              << std::fixed << std::setprecision(1) << vram_mib << " MiB)\n"
              << "  Routes:  GET /health, GET /v1/models, POST /v1/audio/speech, POST /v1/chat/completions\n"
              << "Press Ctrl+C to stop.\n" << std::flush;

    while (!g_shutdown_requested.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::cout << "\nShutting down Orbiq Server...\n" << std::flush;
    server.stop();
    orbiq_engine_close(engine);
    return 0;
}
