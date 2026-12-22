// Minimal self-registering test harness (no third-party dependencies).
#pragma once

#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace sledge_test {

struct Case {
    const char* name;
    void (*fn)();
};

inline std::vector<Case>& registry() {
    static std::vector<Case> cases;
    return cases;
}

inline int& failures() {
    static int count = 0;
    return count;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

template <typename T>
std::string show(const T& v) {
    std::ostringstream os;
    os << v;
    return os.str();
}
inline std::string show(const std::string& v) { return "\"" + v + "\""; }
inline std::string show(const char* v) { return v ? "\"" + std::string(v) + "\"" : "null"; }
inline std::string show(bool v) { return v ? "true" : "false"; }

inline void report(const char* file, int line, const std::string& what) {
    ++failures();
    std::fprintf(stderr, "  %s:%d: %s\n", file, line, what.c_str());
}

inline int run_all(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : nullptr;
    int ran = 0;
    int failed_cases = 0;
    for (const Case& c : registry()) {
        if (filter && !std::strstr(c.name, filter)) continue;
        const int before = failures();
        c.fn();
        ++ran;
        const bool ok = failures() == before;
        if (!ok) ++failed_cases;
        std::printf("%s %s\n", ok ? "[ ok ]" : "[FAIL]", c.name);
    }
    std::printf("%d test(s), %d failed, %d failed check(s)\n", ran, failed_cases, failures());
    return failures() == 0 ? 0 : 1;
}

}  // namespace sledge_test

#define TEST(name)                                                    \
    static void name();                                               \
    static ::sledge_test::Registrar name##_registrar(#name, &name);   \
    static void name()

#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) ::sledge_test::report(__FILE__, __LINE__, "CHECK(" #cond ")"); \
    } while (0)

#define CHECK_EQ(a, b)                                                                                    \
    do {                                                                                                  \
        const auto sledge_a_ = (a); /* copies: operands may be temporaries */                             \
        const auto sledge_b_ = (b);                                                                       \
        if (!(sledge_a_ == sledge_b_)) {                                                                  \
            ::sledge_test::report(__FILE__, __LINE__,                                                     \
                                  "CHECK_EQ(" #a ", " #b "): " + ::sledge_test::show(sledge_a_) + " != " + \
                                      ::sledge_test::show(sledge_b_));                                    \
        }                                                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                                                 \
    do {                                                                                                      \
        const double sledge_a_ = static_cast<double>(a);                                                      \
        const double sledge_b_ = static_cast<double>(b);                                                      \
        if (!(std::fabs(sledge_a_ - sledge_b_) <= (eps))) {                                                   \
            ::sledge_test::report(__FILE__, __LINE__,                                                         \
                                  "CHECK_NEAR(" #a ", " #b "): " + ::sledge_test::show(sledge_a_) + " vs " +  \
                                      ::sledge_test::show(sledge_b_));                                        \
        }                                                                                                     \
    } while (0)

// Stops the current test when the condition fails (for preconditions).
#define REQUIRE(cond)                                                                 \
    do {                                                                              \
        if (!(cond)) {                                                                \
            ::sledge_test::report(__FILE__, __LINE__, "REQUIRE(" #cond ")");          \
            return;                                                                   \
        }                                                                             \
    } while (0)

#define TEST_MAIN() \
    int main(int argc, char** argv) { return ::sledge_test::run_all(argc, argv); }
