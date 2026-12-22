// ANSI terminal styling that switches itself off for pipes and NO_COLOR.
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace sledge::term {

void init(bool force_off = false);
bool color();
bool stdout_is_tty();
bool stdin_is_tty();

// One line from `fd`, without its line ending; nullopt at end of input, and also when a signal (Ctrl+C) interrupted
// the read, in which case `*interrupted` (may be null) is set.
std::optional<std::string> read_line(int fd, bool* interrupted = nullptr);
// The same for a secret (an API key): when `fd` is a terminal its echo is turned off while the line is typed and
// restored afterwards, even when the read is interrupted. A pipe or a file is read like read_line().
std::optional<std::string> read_line_hidden(int fd, bool* interrupted = nullptr);

std::string bold(std::string_view s);
std::string dim(std::string_view s);
std::string red(std::string_view s);
std::string green(std::string_view s);
std::string yellow(std::string_view s);
std::string blue(std::string_view s);
std::string magenta(std::string_view s);
std::string cyan(std::string_view s);

// Colors a temperature (°C) by severity for gaming handhelds.
std::string temp(double celsius);
// Colors a frame-time value (ms) against a 120 Hz / 60 Hz budget.
std::string frame_ms(double ms);

// Raw escape codes (empty when color is off) for streaming output.
const char* code_dim();
const char* code_reset();

}  // namespace sledge::term
