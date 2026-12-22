// Small string, filesystem and time helpers shared across Sledge.
#pragma once

#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sledge {

// ---- strings ---------------------------------------------------------------
std::string_view trim(std::string_view s);
std::vector<std::string_view> split(std::string_view s, char sep, bool skip_empty = false);
std::vector<std::string_view> split_lines(std::string_view s);  // handles \n and \r\n
std::vector<std::string_view> split_ws(std::string_view s);     // runs of spaces/tabs
std::string to_lower(std::string_view s);
bool contains(std::string_view hay, std::string_view needle);
bool icontains(std::string_view hay, std::string_view needle);
bool iequals(std::string_view a, std::string_view b);
std::string join(const std::vector<std::string>& parts, std::string_view sep);
std::string replace_all(std::string_view s, std::string_view from, std::string_view to);

std::optional<int64_t> parse_int(std::string_view s);  // decimal, optional sign, trimmed
std::optional<uint64_t> parse_hex(std::string_view s); // with or without 0x prefix
std::optional<double> parse_double(std::string_view s);

std::string strf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
// Length of the valid UTF-8 sequence starting at s[i], or 0 when invalid.
size_t utf8_sequence_length(std::string_view s, size_t i);
std::string human_bytes(uint64_t bytes);
std::string fixed(double v, int decimals);

// Replaces invalid UTF-8 with U+FFFD.
std::string sanitize_utf8(std::string_view s);
// Cuts at most `max_bytes` without splitting a UTF-8 sequence.
std::string_view utf8_prefix(std::string_view s, size_t max_bytes);
// Keeps head and tail when `s` is longer than `max_bytes`.
std::string truncate_middle(std::string_view s, size_t max_bytes);

// POSIX shell single-quote escaping.
std::string shell_quote(std::string_view s);

// Shell-style glob for file names: '*', '?', '[abc]'.
bool glob_match(std::string_view pattern, std::string_view name);

// Glob over '/'-separated paths: every segment is matched with glob_match, and a "**" segment matches
// any number of directories (a trailing "**" needs at least one more segment).
bool glob_match_path(std::string_view pattern, std::string_view path);
// "src/*.{cpp,h}" -> "src/*.cpp", "src/*.h". Braces without a comma stay literal; at most `limit` results.
std::vector<std::string> expand_braces(std::string_view pattern, size_t limit = 64);

// Decodes &amp; &lt; &gt; &quot; &apos; and numeric references such as &#39; or &#x27;.
// Anything else is kept as written.
std::string xml_unescape(std::string_view s);

// ---- filesystem --------------------------------------------------------------
std::optional<std::string> read_text_file(const std::string& path, size_t max_bytes = 64u << 20);
bool write_file_atomic(const std::string& path, std::string_view data, std::string* error = nullptr,
                       unsigned mode = 0644);
bool make_dirs(const std::string& path);
bool path_exists(const std::string& path);
bool is_directory(const std::string& path);
bool is_executable_file(const std::string& path);
std::vector<std::string> list_directory(const std::string& path);  // names only, sorted
std::string parent_path(const std::string& path);
std::string path_join(std::string_view a, std::string_view b);

// ---- environment -------------------------------------------------------------
std::string env(const char* name);
std::string home_dir();
std::string temp_dir();
// Finds an executable in $PATH (or returns `name` if it contains a '/').
std::string which(std::string_view name);
bool running_on_android();
bool running_in_termux();

// ---- time --------------------------------------------------------------------
int64_t monotonic_ms();
int64_t monotonic_ns();
int64_t wall_ms();
std::string iso8601_utc(int64_t wall_ms_value);
std::string timestamp_for_filename();
// Local time through strftime, e.g. local_time_string(ms, "%Y-%m-%d %H:%M").
std::string local_time_string(int64_t wall_ms_value, const char* format) __attribute__((format(strftime, 2, 0)));
void sleep_ms(int64_t ms);
// Sleeps `ms` in short slices; false when `cancel` (may be null) became true before the time was up.
bool sleep_cancellable(int64_t ms, const std::atomic<bool>* cancel);

}  // namespace sledge
