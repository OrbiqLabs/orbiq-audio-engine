#ifndef ORBIQ_TESTS_COMMON_TEST_HARNESS_H
#define ORBIQ_TESTS_COMMON_TEST_HARNESS_H

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace orbiq::test {

struct RequireFailure final : std::exception {
    const char* what() const noexcept override { return "REQUIRE assertion failed"; }
};

struct TestSkip final : std::exception {
    std::string reason;
    explicit TestSkip(std::string r) : reason(std::move(r)) {}
    const char* what() const noexcept override { return reason.c_str(); }
};

struct TestCase {
    const char* suite = "";
    const char* name  = "";
    void (*fn)()      = nullptr;
};

struct ActiveTestState {
    int  failures = 0;
    bool strict_no_skip = false;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

inline ActiveTestState& active_state() {
    static ActiveTestState st{};
    return st;
}

inline int register_test(const char* suite, const char* name, void (*fn)()) {
    registry().push_back(TestCase{suite, name, fn});
    return 0;
}

inline void record_failure(const char* file, int line, const char* expr, const std::string& detail = {}) {
    ++active_state().failures;
    if (detail.empty()) {
        std::fprintf(stderr, "  FAIL [%s:%d]: %s\n", file, line, expr);
    } else {
        std::fprintf(stderr, "  FAIL [%s:%d]: %s (%s)\n", file, line, expr, detail.c_str());
    }
    std::fflush(stderr);
}

template <typename T>
inline std::string to_debug_str(const T& v) {
    if constexpr (std::is_same_v<T, bool>) {
        return v ? "true" : "false";
    } else if constexpr (std::is_same_v<T, std::string>) {
        return "\"" + v + "\"";
    } else if constexpr (std::is_same_v<T, std::string_view>) {
        return "\"" + std::string(v) + "\"";
    } else if constexpr (std::is_same_v<T, const char*> || std::is_same_v<T, char*>) {
        return v ? ("\"" + std::string(v) + "\"") : "nullptr";
    } else if constexpr (std::is_enum_v<T>) {
        return std::to_string(static_cast<long long>(v));
    } else if constexpr (std::is_arithmetic_v<T>) {
        std::ostringstream oss;
        oss << v;
        return oss.str();
    } else if constexpr (std::is_pointer_v<T>) {
        std::ostringstream oss;
        oss << static_cast<const void*>(v);
        return oss.str();
    } else {
        return "<val>";
    }
}

template <typename A, typename B>
inline bool check_eq(const A& a, const B& b, const char* expr_a, const char* expr_b,
                     const char* file, int line, bool fatal) {
    if (a == b) return true;
    record_failure(file, line,
                   (std::string(expr_a) + " == " + expr_b).c_str(),
                   "lhs=" + to_debug_str(a) + ", rhs=" + to_debug_str(b));
    if (fatal) throw RequireFailure{};
    return false;
}

template <typename A, typename B>
inline bool check_ne(const A& a, const B& b, const char* expr_a, const char* expr_b,
                     const char* file, int line, bool fatal) {
    if (a != b) return true;
    record_failure(file, line,
                   (std::string(expr_a) + " != " + expr_b).c_str(),
                   "both=" + to_debug_str(a));
    if (fatal) throw RequireFailure{};
    return false;
}

template <typename A, typename B>
inline bool check_lt(const A& a, const B& b, const char* expr_a, const char* expr_b,
                     const char* file, int line, bool fatal) {
    if (a < b) return true;
    record_failure(file, line,
                   (std::string(expr_a) + " < " + expr_b).c_str(),
                   "lhs=" + to_debug_str(a) + ", rhs=" + to_debug_str(b));
    if (fatal) throw RequireFailure{};
    return false;
}

template <typename A, typename B>
inline bool check_le(const A& a, const B& b, const char* expr_a, const char* expr_b,
                     const char* file, int line, bool fatal) {
    if (a <= b) return true;
    record_failure(file, line,
                   (std::string(expr_a) + " <= " + expr_b).c_str(),
                   "lhs=" + to_debug_str(a) + ", rhs=" + to_debug_str(b));
    if (fatal) throw RequireFailure{};
    return false;
}

template <typename A, typename B>
inline bool check_gt(const A& a, const B& b, const char* expr_a, const char* expr_b,
                     const char* file, int line, bool fatal) {
    if (a > b) return true;
    record_failure(file, line,
                   (std::string(expr_a) + " > " + expr_b).c_str(),
                   "lhs=" + to_debug_str(a) + ", rhs=" + to_debug_str(b));
    if (fatal) throw RequireFailure{};
    return false;
}

template <typename A, typename B>
inline bool check_ge(const A& a, const B& b, const char* expr_a, const char* expr_b,
                     const char* file, int line, bool fatal) {
    if (a >= b) return true;
    record_failure(file, line,
                   (std::string(expr_a) + " >= " + expr_b).c_str(),
                   "lhs=" + to_debug_str(a) + ", rhs=" + to_debug_str(b));
    if (fatal) throw RequireFailure{};
    return false;
}

inline bool check_near(double a, double b, double tol,
                       const char* expr_a, const char* expr_b,
                       const char* file, int line, bool fatal) {
    const double diff = std::abs(a - b);
    if (std::isfinite(a) && std::isfinite(b) && diff <= tol) return true;
    std::ostringstream oss;
    oss << "lhs=" << a << ", rhs=" << b << ", diff=" << diff << ", tol=" << tol;
    record_failure(file, line, (std::string("|") + expr_a + " - " + expr_b + "| <= tol").c_str(), oss.str());
    if (fatal) throw RequireFailure{};
    return false;
}

inline int run_all_tests(int argc, char** argv, const char* suite_banner = nullptr) {
    std::string filter;
    bool list_only = false;
    bool strict_no_skip = false;

    if (const char* env_strict = std::getenv("ORBIQ_STRICT_NO_SKIP");
        env_strict && std::strcmp(env_strict, "1") == 0) {
        strict_no_skip = true;
    }

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--list") {
            list_only = true;
        } else if (arg == "--strict-no-skip") {
            strict_no_skip = true;
        } else if (arg == "--filter" && i + 1 < argc) {
            filter = argv[++i];
        } else if (arg.rfind("--filter=", 0) == 0) {
            filter = std::string(arg.substr(9));
        }
    }

    const auto& cases = registry();
    if (list_only) {
        for (const auto& tc : cases) {
            std::printf("%s.%s\n", tc.suite, tc.name);
        }
        return 0;
    }

    active_state().strict_no_skip = strict_no_skip;

    int passed  = 0;
    int failed  = 0;
    int skipped = 0;

    if (suite_banner && *suite_banner) {
        std::printf("=== %s ===\n", suite_banner);
    }

    for (const auto& tc : cases) {
        const std::string full = std::string(tc.suite) + "." + tc.name;
        if (!filter.empty() && full.find(filter) == std::string::npos) {
            continue;
        }

        active_state().failures = 0;
        const auto t0 = std::chrono::steady_clock::now();
        bool was_skipped = false;
        std::string skip_reason;
        bool uncaught = false;
        std::string uncaught_msg;

        try {
            tc.fn();
        } catch (const RequireFailure&) {
            // Failure already recorded.
        } catch (const TestSkip& sk) {
            was_skipped = true;
            skip_reason = sk.reason;
        } catch (const std::exception& ex) {
            uncaught = true;
            uncaught_msg = ex.what();
        } catch (...) {
            uncaught = true;
            uncaught_msg = "unknown exception";
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (was_skipped) {
            ++skipped;
            std::printf("[SKIP] %s (%.2f ms): %s\n", full.c_str(), ms, skip_reason.c_str());
        } else if (uncaught) {
            ++failed;
            std::fprintf(stderr, "[FAIL] %s (%.2f ms): uncaught exception: %s\n",
                         full.c_str(), ms, uncaught_msg.c_str());
        } else if (active_state().failures > 0) {
            ++failed;
            std::fprintf(stderr, "[FAIL] %s (%.2f ms): %d assertion(s) failed\n",
                         full.c_str(), ms, active_state().failures);
        } else {
            ++passed;
            std::printf("[PASS] %s (%.2f ms)\n", full.c_str(), ms);
        }
        std::fflush(stdout);
        std::fflush(stderr);
    }

    const char* label = (suite_banner && *suite_banner) ? suite_banner : "orbiq_tests";
    if (failed > 0) {
        std::fprintf(stderr, "FAILED: %s (%d passed, %d failed, %d skipped)\n",
                     label, passed, failed, skipped);
        return 1;
    }
    if (strict_no_skip && skipped > 0) {
        std::fprintf(stderr, "FAILED (--strict-no-skip): %s (%d passed, 0 failed, %d skipped)\n",
                     label, passed, skipped);
        return 2;
    }
    std::printf("PASS: %s (%d passed, 0 failed, %d skipped)\n", label, passed, skipped);
    return 0;
}

} // namespace orbiq::test

#define ORBIQ_TEST(suite_name, test_name)                                                   \
    static void orbiq_test_fn_##suite_name##_##test_name();                                 \
    static const int orbiq_test_reg_##suite_name##_##test_name =                            \
        ::orbiq::test::register_test(#suite_name, #test_name,                               \
                                     &orbiq_test_fn_##suite_name##_##test_name);            \
    static void orbiq_test_fn_##suite_name##_##test_name()

#define EXPECT_TRUE(cond)                                                                   \
    do {                                                                                    \
        if (!static_cast<bool>(cond)) {                                                     \
            ::orbiq::test::record_failure(__FILE__, __LINE__, #cond);                       \
        }                                                                                   \
    } while (0)

#define EXPECT_FALSE(cond)                                                                  \
    do {                                                                                    \
        if (static_cast<bool>(cond)) {                                                      \
            ::orbiq::test::record_failure(__FILE__, __LINE__, "!(" #cond ")");              \
        }                                                                                   \
    } while (0)

#define REQUIRE_TRUE(cond)                                                                  \
    do {                                                                                    \
        if (!static_cast<bool>(cond)) {                                                     \
            ::orbiq::test::record_failure(__FILE__, __LINE__, #cond);                       \
            throw ::orbiq::test::RequireFailure{};                                          \
        }                                                                                   \
    } while (0)

#define REQUIRE_FALSE(cond)                                                                 \
    do {                                                                                    \
        if (static_cast<bool>(cond)) {                                                      \
            ::orbiq::test::record_failure(__FILE__, __LINE__, "!(" #cond ")");              \
            throw ::orbiq::test::RequireFailure{};                                          \
        }                                                                                   \
    } while (0)

#define EXPECT_EQ(a, b)   ::orbiq::test::check_eq((a), (b), #a, #b, __FILE__, __LINE__, false)
#define REQUIRE_EQ(a, b)  ::orbiq::test::check_eq((a), (b), #a, #b, __FILE__, __LINE__, true)
#define EXPECT_NE(a, b)   ::orbiq::test::check_ne((a), (b), #a, #b, __FILE__, __LINE__, false)
#define REQUIRE_NE(a, b)  ::orbiq::test::check_ne((a), (b), #a, #b, __FILE__, __LINE__, true)
#define EXPECT_LT(a, b)   ::orbiq::test::check_lt((a), (b), #a, #b, __FILE__, __LINE__, false)
#define REQUIRE_LT(a, b)  ::orbiq::test::check_lt((a), (b), #a, #b, __FILE__, __LINE__, true)
#define EXPECT_LE(a, b)   ::orbiq::test::check_le((a), (b), #a, #b, __FILE__, __LINE__, false)
#define REQUIRE_LE(a, b)  ::orbiq::test::check_le((a), (b), #a, #b, __FILE__, __LINE__, true)
#define EXPECT_GT(a, b)   ::orbiq::test::check_gt((a), (b), #a, #b, __FILE__, __LINE__, false)
#define REQUIRE_GT(a, b)  ::orbiq::test::check_gt((a), (b), #a, #b, __FILE__, __LINE__, true)
#define EXPECT_GE(a, b)   ::orbiq::test::check_ge((a), (b), #a, #b, __FILE__, __LINE__, false)
#define REQUIRE_GE(a, b)  ::orbiq::test::check_ge((a), (b), #a, #b, __FILE__, __LINE__, true)
#define EXPECT_NEAR(a, b, tol)                                                              \
    ::orbiq::test::check_near(static_cast<double>(a), static_cast<double>(b),               \
                              static_cast<double>(tol), #a, #b, __FILE__, __LINE__, false)
#define REQUIRE_NEAR(a, b, tol)                                                             \
    ::orbiq::test::check_near(static_cast<double>(a), static_cast<double>(b),               \
                              static_cast<double>(tol), #a, #b, __FILE__, __LINE__, true)

#define TEST_SKIP(reason_expr)                                                              \
    throw ::orbiq::test::TestSkip(std::string(reason_expr))

#define ORBIQ_TEST_MAIN(suite_banner)                                                       \
    int main(int argc, char** argv) {                                                       \
        return ::orbiq::test::run_all_tests(argc, argv, (suite_banner));                    \
    }

#endif // ORBIQ_TESTS_COMMON_TEST_HARNESS_H
