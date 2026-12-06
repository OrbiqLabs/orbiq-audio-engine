// Orbiq Engine — Build-Time Header-Free AOT PTX Generator (`ptxgen`)
//
// Dynamically loads NVRTC (`nvrtc64_120_0.dll` / `libnvrtc.so`) at build time only
// to compile `.cu` kernel modules across target architectures (`compute_75..compute_90`)
// with strict IEEE-754 precision (`fast_math = false`) into `gen/orbiq_aot_ptx.inc`.
// Runtime binaries depend solely on the NVIDIA Display Driver (`nvcuda.dll` / `libcuda.so.1`).

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace {

struct KernelSpec {
    std::string module_name;
    std::string cu_path;
};

struct CompiledBlob {
    std::string              module_name;
    std::string              arch;
    uint32_t                 cc_major = 7u;
    uint32_t                 cc_minor = 5u;
    std::string              ptx;
    std::vector<std::string> kernel_names;
};

constexpr const char* kProhibitedFlags[] = {
    "fast_math",
    "fast-math",
    "ftz=true",
    "prec-div=false",
    "prec_div=false",
    "prec-sqrt=false",
    "prec_sqrt=false",
};

void reject_fast_math(std::string_view flag) {
    std::string lower;
    lower.reserve(flag.size());
    for (char ch : flag) {
        if (!std::isspace(static_cast<unsigned char>(ch))) {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
    }
    for (const char* pat : kProhibitedFlags) {
        if (lower.find(pat) != std::string::npos) {
            throw std::runtime_error(
                "Prohibited NVRTC fast-math flag rejected (strict IEEE-754 invariant): " +
                std::string(flag));
        }
    }
}

using nvrtcProgram = void*;
constexpr int32_t kNvrtcSuccess = 0;

using PFN_nvrtcVersion           = int32_t (*)(int32_t*, int32_t*);
using PFN_nvrtcGetErrorString    = const char* (*)(int32_t);
using PFN_nvrtcCreateProgram     = int32_t (*)(
    nvrtcProgram*, const char*, const char*, int32_t, const char* const*, const char* const*);
using PFN_nvrtcDestroyProgram    = int32_t (*)(nvrtcProgram*);
using PFN_nvrtcCompileProgram    = int32_t (*)(nvrtcProgram, int32_t, const char* const*);
using PFN_nvrtcGetProgramLogSize = int32_t (*)(nvrtcProgram, size_t*);
using PFN_nvrtcGetProgramLog     = int32_t (*)(nvrtcProgram, char*);
using PFN_nvrtcGetPTXSize        = int32_t (*)(nvrtcProgram, size_t*);
using PFN_nvrtcGetPTX            = int32_t (*)(nvrtcProgram, char*);

struct NvrtcApi {
    void*                      handle           = nullptr;
    PFN_nvrtcVersion           version          = nullptr;
    PFN_nvrtcGetErrorString    get_error_string = nullptr;
    PFN_nvrtcCreateProgram     create_program   = nullptr;
    PFN_nvrtcDestroyProgram    destroy_program  = nullptr;
    PFN_nvrtcCompileProgram    compile_program  = nullptr;
    PFN_nvrtcGetProgramLogSize get_log_size     = nullptr;
    PFN_nvrtcGetProgramLog     get_log          = nullptr;
    PFN_nvrtcGetPTXSize        get_ptx_size     = nullptr;
    PFN_nvrtcGetPTX            get_ptx          = nullptr;

    NvrtcApi() = default;
    NvrtcApi(const NvrtcApi&) = delete;
    NvrtcApi& operator=(const NvrtcApi&) = delete;

    NvrtcApi(NvrtcApi&& other) noexcept
        : handle(other.handle),
          version(other.version),
          get_error_string(other.get_error_string),
          create_program(other.create_program),
          destroy_program(other.destroy_program),
          compile_program(other.compile_program),
          get_log_size(other.get_log_size),
          get_log(other.get_log),
          get_ptx_size(other.get_ptx_size),
          get_ptx(other.get_ptx) {
        other.clear();
    }

    NvrtcApi& operator=(NvrtcApi&& other) noexcept {
        if (this != &other) {
            unload();
            handle           = other.handle;
            version          = other.version;
            get_error_string = other.get_error_string;
            create_program   = other.create_program;
            destroy_program  = other.destroy_program;
            compile_program  = other.compile_program;
            get_log_size     = other.get_log_size;
            get_log          = other.get_log;
            get_ptx_size     = other.get_ptx_size;
            get_ptx          = other.get_ptx;
            other.clear();
        }
        return *this;
    }

    ~NvrtcApi() { unload(); }

private:
    void clear() noexcept {
        handle           = nullptr;
        version          = nullptr;
        get_error_string = nullptr;
        create_program   = nullptr;
        destroy_program  = nullptr;
        compile_program  = nullptr;
        get_log_size     = nullptr;
        get_log          = nullptr;
        get_ptx_size     = nullptr;
        get_ptx          = nullptr;
    }

    void unload() noexcept {
        if (handle) {
#ifdef _WIN32
            FreeLibrary(static_cast<HMODULE>(handle));
#else
            dlclose(handle);
#endif
            handle = nullptr;
        }
    }
};

static_assert(!std::is_copy_constructible_v<NvrtcApi> &&
              !std::is_copy_assignable_v<NvrtcApi> &&
              std::is_move_constructible_v<NvrtcApi> &&
              std::is_move_assignable_v<NvrtcApi>,
              "NvrtcApi must be move-only");

template <typename Fn>
Fn load_sym(void* lib, const char* name) {
#ifdef _WIN32
    FARPROC p = GetProcAddress(static_cast<HMODULE>(lib), name);
    if (!p) throw std::runtime_error(std::string("Missing NVRTC symbol: ") + name);
    Fn fn = nullptr;
    std::memcpy(&fn, &p, sizeof(fn));
    return fn;
#else
    void* p = dlsym(lib, name);
    if (!p) throw std::runtime_error(std::string("Missing NVRTC symbol: ") + name);
    Fn fn = nullptr;
    std::memcpy(&fn, &p, sizeof(fn));
    return fn;
#endif
}

std::string find_nvrtc_library(const std::string& nvrtc_dir) {
    namespace fs = std::filesystem;
    std::vector<fs::path> search_dirs;
    if (!nvrtc_dir.empty()) search_dirs.emplace_back(nvrtc_dir);
    if (const char* env_dir = std::getenv("ORBIQ_NVRTC_DIR"); env_dir && *env_dir) {
        search_dirs.emplace_back(env_dir);
    }
    if (const char* cuda_path = std::getenv("CUDA_PATH"); cuda_path && *cuda_path) {
#ifdef _WIN32
        search_dirs.emplace_back(fs::path(cuda_path) / "bin");
#else
        search_dirs.emplace_back(fs::path(cuda_path) / "lib64");
        search_dirs.emplace_back(fs::path(cuda_path) / "lib");
#endif
    }
#ifdef _WIN32
    if (const char* path_env = std::getenv("PATH"); path_env && *path_env) {
        std::string_view pv(path_env);
        size_t pos = 0u;
        while (pos < pv.size()) {
            size_t sep = pv.find(';', pos);
            if (sep == std::string_view::npos) sep = pv.size();
            std::string_view seg = pv.substr(pos, sep - pos);
            if (!seg.empty()) search_dirs.emplace_back(std::string(seg));
            pos = sep + 1u;
        }
    }
#endif

    for (const auto& dir : search_dirs) {
        std::error_code ec;
        if (!fs::is_directory(dir, ec) || ec) continue;
#ifdef _WIN32
        const fs::path exact = dir / "nvrtc64_120_0.dll";
        if (fs::is_regular_file(exact, ec) && !ec) return exact.string();
        ec.clear();
        for (const auto& ent : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            const std::string fn = ent.path().filename().string();
            if (fn.rfind("nvrtc64_", 0) == 0 &&
                fn.find(".alt.") == std::string::npos &&
                fn.find("builtins") == std::string::npos &&
                ent.path().extension() == ".dll") {
                return ent.path().string();
            }
        }
#else
        for (const char* cand : {"libnvrtc.so.12", "libnvrtc.so"}) {
            const fs::path p = dir / cand;
            ec.clear();
            if (fs::is_regular_file(p, ec) && !ec) return p.string();
        }
#endif
    }
#ifdef _WIN32
    throw std::runtime_error(
        "Could not locate nvrtc64_*.dll; pass --nvrtc-dir <dir> or set ORBIQ_NVRTC_DIR");
#else
    return "libnvrtc.so";
#endif
}

NvrtcApi load_nvrtc(const std::string& nvrtc_dir) {
    const std::string lib_path = find_nvrtc_library(nvrtc_dir);
    NvrtcApi api;
#ifdef _WIN32
    const std::filesystem::path abs_lib = std::filesystem::absolute(lib_path);
    const std::string abs_str = abs_lib.string();
    const std::string parent = abs_lib.parent_path().string();
    if (!parent.empty()) {
        SetDllDirectoryA(parent.c_str());
    }
    HMODULE mod = LoadLibraryExA(abs_str.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!mod) mod = LoadLibraryA(abs_str.c_str());
    if (!mod) throw std::runtime_error("Failed to load NVRTC library: " + abs_str);
    api.handle = mod;
#else
    void* mod = nullptr;
    std::string last_dl_err;
    if (lib_path == "libnvrtc.so") {
        for (const char* cand : {"libnvrtc.so.12", "libnvrtc.so"}) {
            mod = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
            if (mod) break;
            if (const char* de = dlerror()) last_dl_err = de;
        }
    } else {
        mod = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!mod) {
            if (const char* de = dlerror()) last_dl_err = de;
        }
    }
    if (!mod) {
        throw std::runtime_error(
            "Failed to dlopen NVRTC library (" + lib_path + ")" +
            (last_dl_err.empty() ? "" : (": " + last_dl_err)));
    }
    api.handle = mod;
#endif

    api.version          = load_sym<PFN_nvrtcVersion>(api.handle, "nvrtcVersion");
    api.get_error_string = load_sym<PFN_nvrtcGetErrorString>(api.handle, "nvrtcGetErrorString");
    api.create_program   = load_sym<PFN_nvrtcCreateProgram>(api.handle, "nvrtcCreateProgram");
    api.destroy_program  = load_sym<PFN_nvrtcDestroyProgram>(api.handle, "nvrtcDestroyProgram");
    api.compile_program  = load_sym<PFN_nvrtcCompileProgram>(api.handle, "nvrtcCompileProgram");
    api.get_log_size     = load_sym<PFN_nvrtcGetProgramLogSize>(api.handle, "nvrtcGetProgramLogSize");
    api.get_log          = load_sym<PFN_nvrtcGetProgramLog>(api.handle, "nvrtcGetProgramLog");
    api.get_ptx_size     = load_sym<PFN_nvrtcGetPTXSize>(api.handle, "nvrtcGetPTXSize");
    api.get_ptx          = load_sym<PFN_nvrtcGetPTX>(api.handle, "nvrtcGetPTX");
    return api;
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open CUDA source: " + path.string());
    }
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

std::pair<uint32_t, uint32_t> parse_arch_cc(std::string_view arch) {
    // Accepts "compute_75", "sm_75", "compute_90", etc.
    const size_t pos = arch.find('_');
    if (pos == std::string_view::npos || pos + 2 >= arch.size()) {
        throw std::runtime_error("Invalid CUDA arch string: " + std::string(arch));
    }
    const std::string_view digits = arch.substr(pos + 1);
    uint32_t val = 0u;
    for (char c : digits) {
        if (!std::isdigit(static_cast<unsigned char>(c))) break;
        val = val * 10u + static_cast<uint32_t>(c - '0');
    }
    if (val < 50u) {
        throw std::runtime_error("Unsupported CUDA arch CC: " + std::string(arch));
    }
    return {val / 10u, val % 10u};
}

std::vector<std::string> split_csv(std::string_view s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t comma = s.find(',', start);
        if (comma == std::string_view::npos) comma = s.size();
        std::string_view tok = s.substr(start, comma - start);
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.remove_prefix(1);
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.remove_suffix(1);
        if (!tok.empty()) out.emplace_back(tok);
        start = comma + 1;
    }
    return out;
}

std::vector<std::string> extract_ptx_entries(std::string_view ptx) {
    std::vector<std::string> entries;
    std::set<std::string> seen;
    const std::string_view marker = ".entry";
    size_t pos = 0;
    while ((pos = ptx.find(marker, pos)) != std::string_view::npos) {
        const bool start_ok = (pos == 0) ||
            std::isspace(static_cast<unsigned char>(ptx[pos - 1]));
        pos += marker.size();
        if (!start_ok || pos >= ptx.size() || !std::isspace(static_cast<unsigned char>(ptx[pos]))) {
            continue;
        }
        while (pos < ptx.size() && std::isspace(static_cast<unsigned char>(ptx[pos]))) ++pos;
        const size_t name_start = pos;
        while (pos < ptx.size()) {
            const unsigned char c = static_cast<unsigned char>(ptx[pos]);
            if (std::isalnum(c) || c == '_' || c == '$') {
                ++pos;
            } else {
                break;
            }
        }
        if (pos > name_start) {
            std::string name(ptx.substr(name_start, pos - name_start));
            if (seen.insert(name).second) {
                entries.push_back(std::move(name));
            }
        }
    }
    return entries;
}

std::string compile_to_ptx(
    const NvrtcApi& api,
    const KernelSpec& spec,
    const std::string& arch,
    const std::filesystem::path& root_dir,
    const std::vector<std::string>& include_dirs,
    const std::vector<std::string>& extra_flags
) {
    const std::filesystem::path cu_abs = std::filesystem::path(spec.cu_path).is_absolute()
        ? std::filesystem::path(spec.cu_path)
        : (root_dir / spec.cu_path);
    const std::string src = read_text_file(cu_abs);

    // Enforce header-free invariant: reject any system/CUDA-Toolkit `#include <...>`
    {
        std::istringstream iss(src);
        std::string line;
        size_t lineno = 0;
        while (std::getline(iss, line)) {
            ++lineno;
            size_t p = 0;
            while (p < line.size() && std::isspace(static_cast<unsigned char>(line[p]))) ++p;
            if (p < line.size() && line[p] == '#') {
                ++p;
                while (p < line.size() && std::isspace(static_cast<unsigned char>(line[p]))) ++p;
                if (line.compare(p, 7, "include") == 0) {
                    p += 7;
                    while (p < line.size() && std::isspace(static_cast<unsigned char>(line[p]))) ++p;
                    if (p < line.size() && line[p] == '<') {
                        throw std::runtime_error(
                            "Header-free CUDA violation in " + spec.cu_path + ":" +
                            std::to_string(lineno) + ": angle-bracket include forbidden (" + line + ")");
                    }
                }
            }
        }
    }

    nvrtcProgram prog = nullptr;
    const int32_t cres = api.create_program(
        &prog, src.c_str(), spec.cu_path.c_str(), 0, nullptr, nullptr);
    if (cres != kNvrtcSuccess) {
        throw std::runtime_error(
            "nvrtcCreateProgram failed for " + spec.module_name + ": " +
            api.get_error_string(cres));
    }

    std::vector<std::string> opts;
    opts.emplace_back("--gpu-architecture=" + arch);
    opts.emplace_back("--std=c++17");
    for (const auto& inc : include_dirs) {
        opts.emplace_back("-I" + inc);
    }
    for (const auto& fl : extra_flags) {
        reject_fast_math(fl);
        opts.push_back(fl);
    }

    std::vector<const char*> opt_ptrs;
    opt_ptrs.reserve(opts.size());
    for (const auto& o : opts) opt_ptrs.push_back(o.c_str());

    const int32_t res = api.compile_program(
        prog, static_cast<int32_t>(opt_ptrs.size()), opt_ptrs.data());
    if (res != kNvrtcSuccess) {
        size_t log_sz = 0;
        api.get_log_size(prog, &log_sz);
        std::string log(log_sz, '\0');
        if (log_sz > 0) api.get_log(prog, log.data());
        api.destroy_program(&prog);
        throw std::runtime_error(
            "NVRTC compile failed for module '" + spec.module_name + "' (" + arch + "):\n" + log);
    }

    size_t ptx_sz = 0;
    const int32_t sres = api.get_ptx_size(prog, &ptx_sz);
    if (sres != kNvrtcSuccess) {
        api.destroy_program(&prog);
        throw std::runtime_error("nvrtcGetPTXSize failed for " + spec.module_name);
    }
    std::string ptx(ptx_sz, '\0');
    const int32_t gres = api.get_ptx(prog, ptx.data());
    api.destroy_program(&prog);
    if (gres != kNvrtcSuccess) {
        throw std::runtime_error("nvrtcGetPTX failed for " + spec.module_name);
    }

    while (!ptx.empty() && ptx.back() == '\0') {
        ptx.pop_back();
    }
    return ptx;
}

void write_aot_include(
    const std::filesystem::path& out_path,
    const std::vector<CompiledBlob>& blobs
) {
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Cannot open output file: " + out_path.string());
    }

    ofs << "#pragma once\n"
        << "// Auto-generated by orbiq ptxgen (strict IEEE-754, fast_math=false). Do not edit.\n"
        << "#include <cstddef>\n"
        << "#include <cstdint>\n"
        << "#include <string_view>\n\n"
        << "namespace orbiq::cuda::aot {\n\n";

    for (size_t idx = 0; idx < blobs.size(); ++idx) {
        const auto& b = blobs[idx];
        ofs << "// Module: " << b.module_name << " (" << b.arch << ", "
            << b.ptx.size() << " bytes, " << b.kernel_names.size() << " kernels)\n";
        ofs << "inline constexpr unsigned char kPtxData_" << idx << "[] = {\n";
        for (size_t i = 0; i < b.ptx.size(); ++i) {
            if ((i % 16u) == 0u) ofs << "    ";
            const unsigned int byte = static_cast<unsigned char>(b.ptx[i]);
            ofs << "0x" << std::hex << std::setw(2) << std::setfill('0') << byte << std::dec << ",";
            if ((i % 16u) == 15u) ofs << "\n";
            else ofs << " ";
        }
        if ((b.ptx.size() % 16u) != 0u) ofs << "\n";
        ofs << "    0x00\n};\n\n";

        if (!b.kernel_names.empty()) {
            ofs << "inline constexpr std::string_view kKernelNames_" << idx << "[] = {\n";
            for (const auto& kn : b.kernel_names) {
                ofs << "    \"" << kn << "\",\n";
            }
            ofs << "};\n\n";
        }
    }

    ofs << "struct EmbeddedPtxModule {\n"
        << "    std::string_view        module_name;\n"
        << "    std::string_view        arch;\n"
        << "    uint32_t                cc_major;\n"
        << "    uint32_t                cc_minor;\n"
        << "    const unsigned char*    ptx_data;\n"
        << "    size_t                  ptx_size;\n"
        << "    const std::string_view* kernel_names;\n"
        << "    size_t                  kernel_count;\n"
        << "};\n\n"
        << "inline constexpr EmbeddedPtxModule kEmbeddedPtxModules[] = {\n";

    for (size_t idx = 0; idx < blobs.size(); ++idx) {
        const auto& b = blobs[idx];
        ofs << "    {\"" << b.module_name << "\", \"" << b.arch << "\", "
            << b.cc_major << "u, " << b.cc_minor << "u, "
            << "kPtxData_" << idx << ", sizeof(kPtxData_" << idx << ") - 1u, ";
        if (!b.kernel_names.empty()) {
            ofs << "kKernelNames_" << idx << ", " << b.kernel_names.size() << "u";
        } else {
            ofs << "nullptr, 0u";
        }
        ofs << "},\n";
    }

    ofs << "};\n\n"
        << "inline constexpr size_t kEmbeddedPtxModuleCount = "
        << "sizeof(kEmbeddedPtxModules) / sizeof(kEmbeddedPtxModules[0]);\n\n"
        << "} // namespace orbiq::cuda::aot\n";

    if (!ofs) {
        throw std::runtime_error("Failed writing AOT PTX header: " + out_path.string());
    }
}

std::vector<KernelSpec> discover_default_kernels(const std::filesystem::path& root_dir) {
    // Stable deterministic order of all known `.cu` modules that currently exist on disk.
    const std::pair<const char*, const char*> kKnownModules[] = {
        {"rht",                  "cuda/rht.cu"},
        {"repack",               "cuda/repack.cu"},
        {"codec_alu_f12",        "cuda/codec_alu_f12.cu"},
        {"codec_q4_l16",         "cuda/codec_q4_l16.cu"},
        {"ops_norm_rope_sample", "cuda/ops_norm_rope_sample.cu"},
        {"ops_deltanet",         "cuda/ops_deltanet.cu"},
        {"ops_attention",        "cuda/ops_attention.cu"},
        {"ops_dac",              "cuda/ops_dac.cu"},
    };
    std::vector<KernelSpec> out;
    for (const auto& [name, rel] : kKnownModules) {
        if (std::filesystem::is_regular_file(root_dir / rel)) {
            out.push_back(KernelSpec{name, rel});
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string out_path;
        std::string nvrtc_dir;
        std::filesystem::path root_dir = ".";
        std::string arches_csv = "compute_75,compute_80,compute_86,compute_89,compute_90";
        std::vector<std::string> include_dirs;
        std::vector<std::string> extra_flags;
        std::vector<KernelSpec> kernels;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto require_val = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error(std::string("Missing value for ") + flag);
                }
                return argv[++i];
            };
            if (arg == "--out") {
                out_path = require_val("--out");
            } else if (arg == "--nvrtc-dir") {
                nvrtc_dir = require_val("--nvrtc-dir");
            } else if (arg == "--root") {
                root_dir = require_val("--root");
            } else if (arg == "--include-dir") {
                include_dirs.push_back(require_val("--include-dir"));
            } else if (arg == "--arches") {
                arches_csv = require_val("--arches");
            } else if (arg == "--flag") {
                std::string fl = require_val("--flag");
                reject_fast_math(fl);
                extra_flags.push_back(std::move(fl));
            } else if (arg == "--kernel") {
                const std::string kv = require_val("--kernel");
                const size_t eq = kv.find('=');
                if (eq == std::string::npos || eq == 0 || eq + 1 >= kv.size()) {
                    throw std::runtime_error("Expected --kernel name=path.cu, got: " + kv);
                }
                kernels.push_back(KernelSpec{kv.substr(0, eq), kv.substr(eq + 1)});
            } else {
                throw std::runtime_error("Unknown argument: " + arg);
            }
        }

        if (out_path.empty()) {
            throw std::runtime_error(
                "Usage: ptxgen --out <path> [--nvrtc-dir <dir>] [--root <dir>] "
                "[--include-dir <dir>] [--arches compute_75,...] [--kernel name=path.cu]");
        }

        if (include_dirs.empty()) {
            include_dirs.push_back((root_dir / "cuda").string());
        }
        if (kernels.empty()) {
            kernels = discover_default_kernels(root_dir);
        }
        if (kernels.empty()) {
            throw std::runtime_error("No CUDA .cu modules found to compile");
        }

        const std::vector<std::string> arches = split_csv(arches_csv);
        if (arches.empty()) {
            throw std::runtime_error("No CUDA target architectures specified");
        }

        const NvrtcApi nvrtc = load_nvrtc(nvrtc_dir);
        int32_t maj = 0, min = 0;
        nvrtc.version(&maj, &min);

        std::vector<CompiledBlob> blobs;
        blobs.reserve(kernels.size() * arches.size());
        for (const auto& spec : kernels) {
            for (const auto& arch : arches) {
                const auto [cc_maj, cc_min] = parse_arch_cc(arch);
                std::string ptx = compile_to_ptx(nvrtc, spec, arch, root_dir, include_dirs, extra_flags);
                std::vector<std::string> entries = extract_ptx_entries(ptx);
                std::cout << "[ptxgen] NVRTC " << maj << "." << min
                          << " compiled " << spec.module_name << " (" << arch << ") -> "
                          << ptx.size() << " B, " << entries.size() << " kernel(s)\n";
                blobs.push_back(CompiledBlob{
                    spec.module_name,
                    arch,
                    cc_maj,
                    cc_min,
                    std::move(ptx),
                    std::move(entries),
                });
            }
        }

        write_aot_include(out_path, blobs);
        std::cout << "[ptxgen] Wrote " << out_path << " (" << blobs.size() << " module blob(s))\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[ptxgen] ERROR: " << ex.what() << "\n";
        return 1;
    }
}
