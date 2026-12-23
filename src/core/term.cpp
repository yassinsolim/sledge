#include "core/term.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#include <termios.h>
#include <unistd.h>

#include "core/util.hpp"

namespace sledge::term {

namespace {

// One theme: the escape sequence that starts each style. A sequence that is empty leaves the text as it is.
struct Theme {
    std::string name;
    bool styled;  // false: no escape sequence at all, not even a reset
    const char* bold;
    const char* dim;
    const char* accent;
    const char* heading;
    const char* red;
    const char* green;
    const char* yellow;
    const char* blue;
    const char* magenta;
    const char* cyan;
};

// The 256-color palettes are the nearest xterm colors to Nord's frost and aurora and to an amber monitor; they work on
// anything that has 256 colors (Termux, macOS Terminal, Linux terminals), where 24-bit colors would not.
const std::vector<Theme>& themes() {
    static const std::vector<Theme> all = {
        {"default", true, "\033[1m", "\033[2m", "\033[1;36m", "\033[1m", "\033[31m", "\033[32m", "\033[33m", "\033[34m",
         "\033[35m", "\033[36m"},
        {"nord", true, "\033[1m", "\033[2m", "\033[1;38;5;116m", "\033[1;38;5;110m", "\033[38;5;131m", "\033[38;5;108m",
         "\033[38;5;222m", "\033[38;5;110m", "\033[38;5;139m", "\033[38;5;116m"},
        {"amber", true, "\033[1m", "\033[2m", "\033[1;38;5;220m", "\033[1;38;5;214m", "\033[38;5;203m", "\033[38;5;178m",
         "\033[38;5;220m", "\033[38;5;172m", "\033[38;5;208m", "\033[38;5;214m"},
        {"mono", false, "", "", "", "", "", "", "", "", "", ""},
        // Faint text is what makes a terminal hard to read, so dim() leaves the text alone here.
        {"high-contrast", true, "\033[1m", "", "\033[1;96m", "\033[1m", "\033[1;91m", "\033[1;92m", "\033[1;93m",
         "\033[1;94m", "\033[1;95m", "\033[1;96m"},
    };
    return all;
}

bool g_color = false;
const Theme* g_theme = &themes().front();

std::string wrap(const char* code, std::string_view s) {
    if (!g_color || !g_theme->styled || *code == '\0') return std::string(s);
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

// Whether output carries escape sequences: the terminal allows it and the theme is not "mono".
bool color() { return g_color && g_theme->styled; }
bool stdout_is_tty() { return ::isatty(STDOUT_FILENO) != 0; }
bool stdin_is_tty() { return ::isatty(STDIN_FILENO) != 0; }

const std::vector<std::string>& theme_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> out;
        for (const Theme& t : themes()) out.push_back(t.name);
        return out;
    }();
    return names;
}

std::string canonical_theme(std::string_view name) {
    std::string wanted = to_lower(trim(name));
    std::replace(wanted.begin(), wanted.end(), '_', '-');
    for (const Theme& t : themes()) {
        if (t.name == wanted) return t.name;
    }
    return std::string();
}

bool set_theme(std::string_view name) {
    const std::string wanted = canonical_theme(name);
    if (wanted.empty()) return false;
    for (const Theme& t : themes()) {
        if (t.name == wanted) g_theme = &t;
    }
    return true;
}

const std::string& theme_name() { return g_theme->name; }

std::optional<std::string> read_line(int fd, bool* interrupted) {
    std::string line;
    char c;
    while (true) {
        const ssize_t n = ::read(fd, &c, 1);
        if (n == 1) {
            if (c == '\n') return line;
            line.push_back(c);
            continue;
        }
        if (n == 0) {
            if (line.empty()) return std::nullopt;
            return line;
        }
        if (errno == EINTR) {
            if (interrupted) *interrupted = true;
            return std::nullopt;
        }
        return std::nullopt;
    }
}

std::optional<std::string> read_line_hidden(int fd, bool* interrupted) {
    termios saved{};
    const bool tty = ::isatty(fd) && ::tcgetattr(fd, &saved) == 0;
    if (tty) {
        termios quiet = saved;
        quiet.c_lflag &= ~static_cast<tcflag_t>(ECHO);
        ::tcsetattr(fd, TCSAFLUSH, &quiet);
    }
    std::optional<std::string> line = read_line(fd, interrupted);
    if (tty) {
        ::tcsetattr(fd, TCSAFLUSH, &saved);
        // The Enter key was not echoed either: end the prompt's line.
        const ssize_t ignored = ::write(STDOUT_FILENO, "\n", 1);
        static_cast<void>(ignored);
    }
    return line;
}

std::string bold(std::string_view s) { return wrap(g_theme->bold, s); }
std::string dim(std::string_view s) { return wrap(g_theme->dim, s); }
std::string accent(std::string_view s) { return wrap(g_theme->accent, s); }
std::string heading(std::string_view s) { return wrap(g_theme->heading, s); }
std::string red(std::string_view s) { return wrap(g_theme->red, s); }
std::string green(std::string_view s) { return wrap(g_theme->green, s); }
std::string yellow(std::string_view s) { return wrap(g_theme->yellow, s); }
std::string blue(std::string_view s) { return wrap(g_theme->blue, s); }
std::string magenta(std::string_view s) { return wrap(g_theme->magenta, s); }
std::string cyan(std::string_view s) { return wrap(g_theme->cyan, s); }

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

const char* code_dim() { return g_color && g_theme->styled ? g_theme->dim : ""; }
const char* code_reset() { return g_color && g_theme->styled ? "\033[0m" : ""; }

}  // namespace sledge::term
