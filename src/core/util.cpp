#include "core/util.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sledge {

// ---- strings ---------------------------------------------------------------

namespace {
bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
char lower_ascii(char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; }
}  // namespace

std::string_view trim(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && is_space(s[b])) ++b;
    while (e > b && is_space(s[e - 1])) --e;
    return s.substr(b, e - b);
}

std::vector<std::string_view> split(std::string_view s, char sep, bool skip_empty) {
    std::vector<std::string_view> out;
    size_t start = 0;
    while (start <= s.size()) {
        size_t end = s.find(sep, start);
        if (end == std::string_view::npos) end = s.size();
        std::string_view part = s.substr(start, end - start);
        if (!skip_empty || !part.empty()) out.push_back(part);
        start = end + 1;
    }
    return out;
}

std::vector<std::string_view> split_lines(std::string_view s) {
    std::vector<std::string_view> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t end = s.find('\n', start);
        if (end == std::string_view::npos) end = s.size();
        std::string_view line = s.substr(start, end - start);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        out.push_back(line);
        start = end + 1;
    }
    return out;
}

std::vector<std::string_view> split_ws(std::string_view s) {
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && is_space(s[i])) ++i;
        const size_t start = i;
        while (i < s.size() && !is_space(s[i])) ++i;
        if (i > start) out.push_back(s.substr(start, i - start));
    }
    return out;
}

std::string to_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = lower_ascii(c);
    return out;
}

bool contains(std::string_view hay, std::string_view needle) { return hay.find(needle) != std::string_view::npos; }

bool icontains(std::string_view hay, std::string_view needle) {
    if (needle.empty()) return true;
    if (needle.size() > hay.size()) return false;
    for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        size_t k = 0;
        while (k < needle.size() && lower_ascii(hay[i + k]) == lower_ascii(needle[k])) ++k;
        if (k == needle.size()) return true;
    }
    return false;
}

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (lower_ascii(a[i]) != lower_ascii(b[i])) return false;
    }
    return true;
}

std::string join(const std::vector<std::string>& parts, std::string_view sep) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) out.append(sep);
        out.append(parts[i]);
    }
    return out;
}

std::string replace_all(std::string_view s, std::string_view from, std::string_view to) {
    if (from.empty()) return std::string(s);
    std::string out;
    size_t pos = 0;
    while (true) {
        const size_t hit = s.find(from, pos);
        if (hit == std::string_view::npos) break;
        out.append(s.substr(pos, hit - pos));
        out.append(to);
        pos = hit + from.size();
    }
    out.append(s.substr(pos));
    return out;
}

std::optional<int64_t> parse_int(std::string_view s) {
    s = trim(s);
    if (!s.empty() && s.front() == '+') s.remove_prefix(1);
    if (s.empty()) return std::nullopt;
    int64_t v = 0;
    auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc() || res.ptr != s.data() + s.size()) return std::nullopt;
    return v;
}

std::optional<uint64_t> parse_hex(std::string_view s) {
    s = trim(s);
    if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s.remove_prefix(2);
    if (s.empty()) return std::nullopt;
    uint64_t v = 0;
    auto res = std::from_chars(s.data(), s.data() + s.size(), v, 16);
    if (res.ec != std::errc() || res.ptr != s.data() + s.size()) return std::nullopt;
    return v;
}

std::optional<double> parse_double(std::string_view s) {
    s = trim(s);
    if (s.empty() || s.size() > 64) return std::nullopt;
    char buf[72];
    std::memcpy(buf, s.data(), s.size());
    buf[s.size()] = '\0';
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(buf, &end);
    if (end != buf + s.size() || errno == ERANGE) return std::nullopt;
    return v;
}

std::string strf(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    char small[256];
    const int n = std::vsnprintf(small, sizeof(small), fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        return {};
    }
    if (static_cast<size_t>(n) < sizeof(small)) {
        va_end(ap2);
        return std::string(small, static_cast<size_t>(n));
    }
    std::string out(static_cast<size_t>(n) + 1, '\0');
    std::vsnprintf(out.data(), out.size(), fmt, ap2);
    va_end(ap2);
    out.resize(static_cast<size_t>(n));
    return out;
}

std::string human_bytes(uint64_t bytes) {
    static const char* kUnits[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double v = static_cast<double>(bytes);
    int unit = 0;
    while (v >= 1024.0 && unit < 4) {
        v /= 1024.0;
        ++unit;
    }
    if (unit == 0) return strf("%llu B", static_cast<unsigned long long>(bytes));
    return strf("%.2f %s", v, kUnits[unit]);
}

std::string fixed(double v, int decimals) { return strf("%.*f", decimals, v); }

size_t utf8_sequence_length(std::string_view s, size_t i) {
    const auto byte = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char c = byte(i);
    const size_t n = s.size();
    auto cont = [&](size_t k) { return k < n && (byte(k) & 0xC0) == 0x80; };
    if (c < 0x80) return 1;
    if (c >= 0xC2 && c <= 0xDF) return cont(i + 1) ? 2 : 0;
    if (c == 0xE0) return (i + 2 < n && byte(i + 1) >= 0xA0 && byte(i + 1) <= 0xBF && cont(i + 2)) ? 3 : 0;
    if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) return (cont(i + 1) && cont(i + 2)) ? 3 : 0;
    if (c == 0xED) return (i + 2 < n && byte(i + 1) >= 0x80 && byte(i + 1) <= 0x9F && cont(i + 2)) ? 3 : 0;
    if (c == 0xF0) {
        return (i + 3 < n && byte(i + 1) >= 0x90 && byte(i + 1) <= 0xBF && cont(i + 2) && cont(i + 3)) ? 4 : 0;
    }
    if (c >= 0xF1 && c <= 0xF3) return (cont(i + 1) && cont(i + 2) && cont(i + 3)) ? 4 : 0;
    if (c == 0xF4) {
        return (i + 3 < n && byte(i + 1) >= 0x80 && byte(i + 1) <= 0x8F && cont(i + 2) && cont(i + 3)) ? 4 : 0;
    }
    return 0;
}

std::string sanitize_utf8(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const size_t len = utf8_sequence_length(s, i);
        if (len == 0) {
            out.append("\xEF\xBF\xBD");
            ++i;
        } else {
            out.append(s.substr(i, len));
            i += len;
        }
    }
    return out;
}

std::string_view utf8_prefix(std::string_view s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) --cut;
    return s.substr(0, cut);
}

std::string truncate_middle(std::string_view s, size_t max_bytes) {
    if (s.size() <= max_bytes) return std::string(s);
    const size_t head_budget = max_bytes * 3 / 5;
    const size_t tail_budget = max_bytes - head_budget;
    std::string_view head = utf8_prefix(s, head_budget);
    size_t tail_start = s.size() - tail_budget;
    while (tail_start < s.size() && (static_cast<unsigned char>(s[tail_start]) & 0xC0) == 0x80) ++tail_start;
    std::string_view tail = s.substr(tail_start);
    std::string out;
    out.reserve(max_bytes + 64);
    out.append(head);
    out.append(strf("\n... [%zu bytes omitted] ...\n", s.size() - head.size() - tail.size()));
    out.append(tail);
    return out;
}

std::string shell_quote(std::string_view s) {
    if (!s.empty()) {
        bool safe = true;
        for (char c : s) {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                            c == '_' || c == '-' || c == '.' || c == '/' || c == ':' || c == '=' || c == '@' ||
                            c == '%' || c == '+' || c == ',';
            if (!ok) {
                safe = false;
                break;
            }
        }
        if (safe) return std::string(s);
    }
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out.append("'\\''");
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

namespace {

// Matches a bracket expression starting at pattern[pi] == '['. On success sets
// `next` to the index after ']' and `matched` to whether `c` is in the set.
bool match_bracket(std::string_view pattern, size_t pi, char c, size_t& next, bool& matched) {
    size_t i = pi + 1;
    bool negate = false;
    if (i < pattern.size() && (pattern[i] == '!' || pattern[i] == '^')) {
        negate = true;
        ++i;
    }
    bool found = false;
    bool first = true;
    while (i < pattern.size() && (first || pattern[i] != ']')) {
        first = false;
        char lo = pattern[i];
        char hi = lo;
        if (i + 2 < pattern.size() && pattern[i + 1] == '-' && pattern[i + 2] != ']') {
            hi = pattern[i + 2];
            i += 3;
        } else {
            ++i;
        }
        if (c >= lo && c <= hi) found = true;
    }
    if (i >= pattern.size()) return false;  // no closing bracket: treat '[' literally
    next = i + 1;
    matched = found != negate;
    return true;
}

}  // namespace

bool glob_match(std::string_view pattern, std::string_view name) {
    size_t p = 0, n = 0;
    size_t star_p = std::string_view::npos, star_n = 0;
    while (n < name.size()) {
        if (p < pattern.size()) {
            const char pc = pattern[p];
            if (pc == '*') {
                star_p = p++;
                star_n = n;
                continue;
            }
            if (pc == '?') {
                ++p;
                ++n;
                continue;
            }
            if (pc == '[') {
                size_t next = 0;
                bool matched = false;
                if (match_bracket(pattern, p, name[n], next, matched)) {
                    if (matched) {
                        p = next;
                        ++n;
                        continue;
                    }
                } else if (name[n] == '[') {
                    ++p;
                    ++n;
                    continue;
                }
            } else if (pc == name[n]) {
                ++p;
                ++n;
                continue;
            }
        }
        if (star_p != std::string_view::npos) {
            p = star_p + 1;
            n = ++star_n;
            continue;
        }
        return false;
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

namespace {

bool match_segments(const std::vector<std::string_view>& pat, size_t pi, const std::vector<std::string_view>& seg,
                    size_t si, std::vector<signed char>& memo) {
    signed char& slot = memo[pi * (seg.size() + 1) + si];
    if (slot >= 0) return slot == 1;
    bool ok = false;
    if (pi == pat.size()) {
        ok = si == seg.size();
    } else if (pat[pi] == "**") {
        if (pi + 1 == pat.size()) {
            ok = si < seg.size();
        } else {
            for (size_t k = si; k <= seg.size() && !ok; ++k) ok = match_segments(pat, pi + 1, seg, k, memo);
        }
    } else {
        ok = si < seg.size() && glob_match(pat[pi], seg[si]) && match_segments(pat, pi + 1, seg, si + 1, memo);
    }
    slot = ok ? 1 : 0;
    return ok;
}

void expand_braces_into(std::string_view p, size_t limit, std::vector<std::string>& out) {
    if (out.size() >= limit) return;
    for (size_t open = p.find('{'); open != std::string_view::npos; open = p.find('{', open + 1)) {
        int depth = 0;
        size_t close = std::string_view::npos;
        bool has_comma = false;
        for (size_t j = open; j < p.size(); ++j) {
            if (p[j] == '{') {
                ++depth;
            } else if (p[j] == '}') {
                if (--depth == 0) {
                    close = j;
                    break;
                }
            } else if (p[j] == ',' && depth == 1) {
                has_comma = true;
            }
        }
        if (close == std::string_view::npos || !has_comma) continue;  // a literal brace
        const std::string_view prefix = p.substr(0, open);
        const std::string_view suffix = p.substr(close + 1);
        const std::string_view inner = p.substr(open + 1, close - open - 1);
        size_t start = 0;
        int level = 0;
        for (size_t j = 0; j <= inner.size(); ++j) {
            const bool at_end = j == inner.size();
            if (!at_end && inner[j] == '{') ++level;
            if (!at_end && inner[j] == '}') --level;
            if (at_end || (inner[j] == ',' && level == 0)) {
                std::string alt(prefix);
                alt.append(inner.substr(start, j - start));
                alt.append(suffix);
                expand_braces_into(alt, limit, out);
                start = j + 1;
            }
        }
        return;
    }
    out.emplace_back(p);
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

}  // namespace

bool glob_match_path(std::string_view pattern, std::string_view path) {
    const auto pat = split(pattern, '/', true);
    const auto seg = split(path, '/', true);
    std::vector<signed char> memo((pat.size() + 1) * (seg.size() + 1), -1);
    return match_segments(pat, 0, seg, 0, memo);
}

std::vector<std::string> expand_braces(std::string_view pattern, size_t limit) {
    std::vector<std::string> out;
    expand_braces_into(pattern, limit, out);
    return out;
}

std::string xml_unescape(std::string_view s) {
    if (s.find('&') == std::string_view::npos) return std::string(s);
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] != '&') {
            out.push_back(s[i++]);
            continue;
        }
        // Entity names are short; do not scan a whole file for the ';'.
        const size_t semi = s.substr(i + 1, 10).find(';');
        const std::string_view entity = semi == std::string_view::npos ? std::string_view() : s.substr(i + 1, semi);
        bool decoded = true;
        if (entity == "amp") {
            out.push_back('&');
        } else if (entity == "lt") {
            out.push_back('<');
        } else if (entity == "gt") {
            out.push_back('>');
        } else if (entity == "quot") {
            out.push_back('"');
        } else if (entity == "apos") {
            out.push_back('\'');
        } else if (entity.size() >= 2 && entity[0] == '#') {
            const bool hex = entity[1] == 'x' || entity[1] == 'X';
            std::optional<uint64_t> cp;
            if (hex) {
                cp = parse_hex(entity.substr(2));
            } else if (entity.substr(1).find_first_not_of("0123456789") == std::string_view::npos) {
                if (auto n = parse_int(entity.substr(1)); n && *n > 0) cp = static_cast<uint64_t>(*n);
            }
            if (cp && *cp > 0 && *cp <= 0x10FFFF && !(*cp >= 0xD800 && *cp <= 0xDFFF)) {
                append_utf8(out, static_cast<uint32_t>(*cp));
            } else {
                decoded = false;
            }
        } else {
            decoded = false;
        }
        if (!decoded) {
            out.push_back('&');
            ++i;
            continue;
        }
        i += semi + 2;  // '&', the entity, ';'
    }
    return out;
}

// ---- filesystem --------------------------------------------------------------

std::optional<std::string> read_text_file(const std::string& path, size_t max_bytes) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return std::nullopt;
    std::string out;
    char buf[16384];
    while (out.size() < max_bytes) {
        const ssize_t n = ::read(fd, buf, std::min(sizeof(buf), max_bytes - out.size()));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            // Some sysfs nodes are readable only partially; report what we got.
            if (out.empty()) return std::nullopt;
            return out;
        }
        if (n == 0) break;
        out.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return out;
}

bool write_file_atomic(const std::string& path, std::string_view data, std::string* error, unsigned mode) {
    const std::string dir = parent_path(path);
    if (!dir.empty() && !is_directory(dir) && !make_dirs(dir)) {
        if (error) *error = "cannot create directory " + dir;
        return false;
    }
    const std::string tmp = path + ".sledge-tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, static_cast<mode_t>(mode));
    if (fd < 0) {
        if (error) *error = "cannot open " + tmp + ": " + std::strerror(errno);
        return false;
    }
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (error) *error = std::string("write failed: ") + std::strerror(errno);
            ::close(fd);
            ::unlink(tmp.c_str());
            return false;
        }
        off += static_cast<size_t>(n);
    }
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        if (error) *error = "rename to " + path + " failed: " + std::strerror(errno);
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

bool make_dirs(const std::string& path) {
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
    return is_directory(path);
}

bool path_exists(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0;
}

bool is_directory(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool is_executable_file(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(path.c_str(), X_OK) == 0;
}

std::vector<std::string> list_directory(const std::string& path) {
    std::vector<std::string> out;
    DIR* d = ::opendir(path.c_str());
    if (!d) return out;
    while (dirent* e = ::readdir(d)) {
        const char* name = e->d_name;
        if (std::strcmp(name, ".") == 0 || std::strcmp(name, "..") == 0) continue;
        out.emplace_back(name);
    }
    ::closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

std::string parent_path(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return {};
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

std::string path_join(std::string_view a, std::string_view b) {
    if (a.empty()) return std::string(b);
    if (!b.empty() && b.front() == '/') return std::string(b);
    std::string out(a);
    if (out.back() != '/') out.push_back('/');
    out.append(b);
    return out;
}

// ---- environment -------------------------------------------------------------

std::string env(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

bool running_on_android() {
#if defined(__ANDROID__)
    return true;
#else
    return false;
#endif
}

bool running_in_termux() {
    return !env("TERMUX_VERSION").empty() || contains(env("PREFIX"), "com.termux");
}

std::string home_dir() {
    std::string home = env("HOME");
    if (!home.empty() && home != "/" && is_directory(home) && ::access(home.c_str(), W_OK) == 0) return home;
    if (running_on_android()) return "/data/local/tmp";
    return home.empty() ? "/" : home;
}

std::string temp_dir() {
    std::string t = env("TMPDIR");
    if (!t.empty() && is_directory(t) && ::access(t.c_str(), W_OK) == 0) return t;
    if (running_on_android() && ::access("/data/local/tmp", W_OK) == 0) return "/data/local/tmp";
    if (::access("/tmp", W_OK) == 0) return "/tmp";
    return home_dir();
}

std::string which(std::string_view name) {
    if (name.empty()) return {};
    if (name.find('/') != std::string_view::npos) {
        const std::string p(name);
        return is_executable_file(p) ? p : std::string();
    }
    std::string path = env("PATH");
    if (path.empty()) path = running_on_android() ? "/system/bin:/system/xbin:/vendor/bin" : "/usr/bin:/bin";
    for (std::string_view dir : split(path, ':', true)) {
        std::string candidate = path_join(dir, name);
        if (is_executable_file(candidate)) return candidate;
    }
    return {};
}

// ---- time --------------------------------------------------------------------

int64_t monotonic_ns() {
    timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

int64_t monotonic_ms() { return monotonic_ns() / 1000000LL; }

int64_t wall_ms() {
    timespec ts{};
    ::clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000LL + ts.tv_nsec / 1000000LL;
}

std::string iso8601_utc(int64_t wall_ms_value) {
    const time_t secs = static_cast<time_t>(wall_ms_value / 1000);
    tm t{};
    ::gmtime_r(&secs, &t);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &t);
    return buf;
}

std::string timestamp_for_filename() {
    const time_t now = ::time(nullptr);
    tm t{};
    ::localtime_r(&now, &t);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d-%H%M%S", &t);
    return buf;
}

std::string local_time_string(int64_t wall_ms_value, const char* format) {
    const time_t secs = static_cast<time_t>(wall_ms_value / 1000);
    tm t{};
    ::localtime_r(&secs, &t);
    char buf[96];
    const size_t n = std::strftime(buf, sizeof(buf), format, &t);
    return std::string(buf, n);
}

void sleep_ms(int64_t ms) {
    if (ms <= 0) return;
    timespec ts{};
    ts.tv_sec = static_cast<time_t>(ms / 1000);
    ts.tv_nsec = static_cast<long>((ms % 1000) * 1000000L);
    // A single nanosleep: a signal (Ctrl+C) ends the wait early so callers can
    // check their cancel flag promptly.
    ::nanosleep(&ts, nullptr);
}

bool sleep_cancellable(int64_t ms, const std::atomic<bool>* cancel) {
    const int64_t until = monotonic_ms() + ms;
    while (monotonic_ms() < until) {
        if (cancel && cancel->load()) return false;
        sleep_ms(std::min<int64_t>(100, until - monotonic_ms()));
    }
    return !(cancel && cancel->load());
}

}  // namespace sledge
