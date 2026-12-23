// ANSI terminal styling that switches itself off for pipes and NO_COLOR, with a few color themes.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sledge::term {

// Decides from the environment whether output is styled: not for a pipe, a dumb terminal, NO_COLOR or `force_off`.
// A theme (below) only chooses the colors; it can never turn styling on where this turned it off.
void init(bool force_off = false);
bool color();
bool stdout_is_tty();
bool stdin_is_tty();

// ---- themes ---------------------------------------------------------------------------------------------------
//
//   default        the terminal's own 16 colors (cyan prompt, bold headings)
//   nord           muted frost blues and aurora greens (256-color palette)
//   amber          an amber phosphor look (256-color palette)
//   mono           no color and no other styling at all, as with NO_COLOR
//   high-contrast  bright, bold colors; no faint text
// The accent is the prompt and the marks that point at something, headings are titles and labels. Red, green and
// yellow keep their meaning (error or hot, fine or cool, warning) in every theme; only their shade changes.

// The theme names set_theme() accepts, in the order the setup menu lists them.
const std::vector<std::string>& theme_names();
// The theme `name` stands for ("Nord", "high_contrast" and " amber " are fine), or an empty string when it is none.
std::string canonical_theme(std::string_view name);
// Selects a theme. False, with the theme unchanged, when `name` is not one of theme_names().
bool set_theme(std::string_view name);
// The selected theme; "default" until set_theme() is called.
const std::string& theme_name();

// One line from `fd`, without its line ending; nullopt at end of input, and also when a signal (Ctrl+C) interrupted
// the read, in which case `*interrupted` (may be null) is set.
std::optional<std::string> read_line(int fd, bool* interrupted = nullptr);
// The same for a secret (an API key): when `fd` is a terminal its echo is turned off while the line is typed and
// restored afterwards, even when the read is interrupted. A pipe or a file is read like read_line().
std::optional<std::string> read_line_hidden(int fd, bool* interrupted = nullptr);

std::string bold(std::string_view s);
std::string dim(std::string_view s);
// The prompt and the marks that point at something (a "[env: KEY]" tag).
std::string accent(std::string_view s);
// Titles and labels.
std::string heading(std::string_view s);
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
