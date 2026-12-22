#include "core/term.hpp"

#include <cstdlib>
#include <cstring>

#include <unistd.h>

#include "core/util.hpp"

namespace sledge::term {

namespace {
bool g_color = false;

std::string wrap(const char* code, std::string_view s) {
    if (!g_color) return std::string(s);
    std::string out;
    out.reserve(s.size() + 12);
    out.append(code);
    out.append(s);
    out.append("\033[0m");
    return out;
}
}  // namespace

void init(bool force_off) {
    const char* no_color = std::getenv("NO_COLOR");
    const char* term = std::getenv("TERM");
    g_color = !force_off && ::isatty(STDOUT_FILENO) && !(no_color && *no_color) &&
              !(term && std::strcmp(term, "dumb") == 0);
}

bool color() { return g_color; }
bool stdout_is_tty() { return ::isatty(STDOUT_FILENO) != 0; }
bool stdin_is_tty() { return ::isatty(STDIN_FILENO) != 0; }

std::string bold(std::string_view s) { return wrap("\033[1m", s); }
std::string dim(std::string_view s) { return wrap("\033[2m", s); }
std::string red(std::string_view s) { return wrap("\033[31m", s); }
std::string green(std::string_view s) { return wrap("\033[32m", s); }
std::string yellow(std::string_view s) { return wrap("\033[33m", s); }
std::string blue(std::string_view s) { return wrap("\033[34m", s); }
std::string magenta(std::string_view s) { return wrap("\033[35m", s); }
std::string cyan(std::string_view s) { return wrap("\033[36m", s); }

std::string temp(double celsius) {
    const std::string text = fixed(celsius, 1) + " C";
    if (celsius >= 80.0) return red(text);
    if (celsius >= 65.0) return yellow(text);
    return green(text);
}

std::string frame_ms(double ms) {
    const std::string text = fixed(ms, 2);
    if (ms > 1000.0 / 60.0) return red(text);
    if (ms > 1000.0 / 120.0) return yellow(text);
    return green(text);
}

const char* code_dim() { return g_color ? "\033[2m" : ""; }
const char* code_reset() { return g_color ? "\033[0m" : ""; }

}  // namespace sledge::term
