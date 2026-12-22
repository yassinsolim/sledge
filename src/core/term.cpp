#include "core/term.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>

#include <termios.h>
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
