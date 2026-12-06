#ifndef ORBIQ_TESTS_COMMON_TEST_ENV_H
#define ORBIQ_TESTS_COMMON_TEST_ENV_H

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <unistd.h>
#endif

namespace orbiq::test {

struct EnvConfig {
    std::string model_dir;
    std::string samples_dir;
    std::string golden_dir;
    std::string quant = "OQ2_M";
    bool        strict_no_skip = false;
};

inline std::string get_env_str(const char* name) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string();
}

inline EnvConfig resolve_test_env() {
    EnvConfig cfg;
    cfg.model_dir   = get_env_str("ORBIQ_TEST_MODEL_DIR");
    cfg.samples_dir = get_env_str("ORBIQ_TEST_SAMPLES_DIR");
    cfg.golden_dir  = get_env_str("ORBIQ_TEST_GOLDEN_DIR");
    if (std::string q = get_env_str("ORBIQ_TEST_QUANT"); !q.empty()) {
        cfg.quant = std::move(q);
    }
    cfg.strict_no_skip = (get_env_str("ORBIQ_STRICT_NO_SKIP") == "1");
    return cfg;
}

inline std::string resolve_omoe_path(const EnvConfig& cfg) {
    namespace fs = std::filesystem;
    if (cfg.model_dir.empty()) return {};
    const fs::path base(cfg.model_dir);
    if (fs::is_regular_file(base)) return base.string();
    const fs::path by_quant = base / ("drama-3-" + cfg.quant + ".omoe");
    if (fs::is_regular_file(by_quant)) return by_quant.string();
    const fs::path fallback = base / "model.omoe";
    if (fs::is_regular_file(fallback)) return fallback.string();
    if (fs::is_directory(base)) {
        for (const auto& ent : fs::directory_iterator(base)) {
            if (ent.is_regular_file() && ent.path().extension() == ".omoe") {
                return ent.path().string();
            }
        }
    }
    return {};
}

inline std::string resolve_model_file(const EnvConfig& cfg, const std::string& filename) {
    namespace fs = std::filesystem;
    if (cfg.model_dir.empty()) return {};
    const fs::path base(cfg.model_dir);
    const fs::path dir = fs::is_regular_file(base) ? base.parent_path() : base;
    const fs::path cand = dir / filename;
    return fs::is_regular_file(cand) ? cand.string() : std::string();
}

inline std::string resolve_sample_file(const EnvConfig& cfg, const std::string& filename) {
    namespace fs = std::filesystem;
    if (cfg.samples_dir.empty()) return {};
    const fs::path cand = fs::path(cfg.samples_dir) / filename;
    return fs::is_regular_file(cand) ? cand.string() : std::string();
}

inline std::string resolve_golden_file(const EnvConfig& cfg, const std::string& filename) {
    namespace fs = std::filesystem;
    if (!cfg.golden_dir.empty()) {
        const fs::path cand = fs::path(cfg.golden_dir) / filename;
        if (fs::is_regular_file(cand)) return cand.string();
    }
    if (!cfg.model_dir.empty()) {
        const fs::path base(cfg.model_dir);
        const fs::path parent = fs::is_regular_file(base) ? base.parent_path() : base;
        const fs::path cand1 = parent / filename;
        if (fs::is_regular_file(cand1)) return cand1.string();
        if (parent.has_parent_path()) {
            const fs::path cand2 = parent.parent_path() / filename;
            if (fs::is_regular_file(cand2)) return cand2.string();
        }
    }
    return {};
}

class TempDir {
public:
    explicit TempDir(const std::string& prefix = "unit") {
        static std::atomic<uint64_t> counter{0ULL};
        const uint64_t seq = ++counter;
        const uint64_t now = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
#ifdef _WIN32
        const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
#else
        const uint64_t pid = static_cast<uint64_t>(getpid());
#endif
        path_ = std::filesystem::temp_directory_path() /
                ("orbiq_test_" + prefix + "_" + std::to_string(pid) + "_" +
                 std::to_string(seq) + "_" + std::to_string(now & 0xFFFFu));
        std::filesystem::create_directories(path_);
    }

    ~TempDir() noexcept {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::filesystem::path& path() const noexcept { return path_; }
    std::string file(const std::string& name) const { return (path_ / name).string(); }

private:
    std::filesystem::path path_;
};

} // namespace orbiq::test

#endif // ORBIQ_TESTS_COMMON_TEST_ENV_H
