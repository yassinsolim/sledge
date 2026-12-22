#include "tools/workspace.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <regex>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/util.hpp"

namespace fs = std::filesystem;

namespace sledge::tools {

namespace {

constexpr size_t kReadBudget = 10000;      // bytes of file content per read_file call
constexpr size_t kMaxLineChars = 500;
constexpr uintmax_t kMaxGrepFileBytes = 4u << 20;
constexpr size_t kMaxGlobScan = 200000;    // files visited by one glob_files call
constexpr size_t kGitDiffBytes = 24000;
constexpr size_t kGitStatusFiles = 200;

json::Value error(std::string msg) { return json::obj({{"error", std::move(msg)}}); }

bool looks_binary(std::string_view data) {
    return std::memchr(data.data(), '\0', std::min<size_t>(data.size(), 8192)) != nullptr;
}

bool skip_dir_name(const std::string& name) {
    static const char* kSkip[] = {".git", "node_modules", ".gradle", ".cxx", ".idea", "__pycache__", ".cache", "out"};
    for (const char* s : kSkip) {
        if (name == s) return true;
    }
    return name.rfind("build", 0) == 0;
}

std::string display_path(const std::string& root, const fs::path& p) {
    const std::string s = p.lexically_normal().string();
    if (s.size() > root.size() && s.compare(0, root.size(), root) == 0 && s[root.size()] == '/') {
        return s.substr(root.size() + 1);
    }
    return s;
}

unsigned existing_mode(const std::string& path, unsigned fallback) {
    struct stat st {};
    if (::stat(path.c_str(), &st) == 0) return st.st_mode & 07777;
    return fallback;
}

bool matches_any_glob(std::string_view globs, std::string_view name) {
    if (globs.empty()) return true;
    for (std::string_view g : split(globs, ',', true)) {
        if (glob_match(trim(g), name)) return true;
    }
    return false;
}

proc::Options device_options(int timeout_ms, const std::atomic<bool>* cancel) {
    proc::Options o;
    o.timeout_ms = timeout_ms;
    o.cancel = cancel;
    return o;
}

// (st_dev, st_ino) pairs identify a file whatever path or link reaches it.
using FileIds = std::vector<std::pair<dev_t, ino_t>>;

FileIds existing_file_ids(const std::vector<std::string>& paths) {
    FileIds ids;
    for (const std::string& p : paths) {
        struct stat st {};
        if (::stat(p.c_str(), &st) == 0) ids.emplace_back(st.st_dev, st.st_ino);
    }
    return ids;
}

// 1: `path` is one of `ids`; 0: it is another file; -1: it does not exist.
int match_file_ids(const std::string& path, const FileIds& ids) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return -1;
    for (const auto& [dev, ino] : ids) {
        if (st.st_dev == dev && st.st_ino == ino) return 1;
    }
    return 0;
}

std::string canonical_path(const fs::path& p) {
    std::error_code ec;
    const fs::path abs = p.is_relative() ? fs::absolute(p, ec) : p;
    const fs::path canon = fs::weakly_canonical(abs, ec);
    return (ec ? abs : canon).lexically_normal().string();
}

}  // namespace

Workspace::Workspace(std::string root, bool unrestricted, const std::vector<std::string>& private_files)
    : unrestricted_(unrestricted) {
    std::error_code ec;
    fs::path p = root.empty() ? fs::current_path(ec) : fs::path(root);
    if (p.is_relative()) p = fs::absolute(p, ec);
    fs::path canon = fs::weakly_canonical(p, ec);
    root_ = (ec ? p : canon).lexically_normal().string();
    while (root_.size() > 1 && root_.back() == '/') root_.pop_back();
    for (const std::string& f : private_files) {
        if (f.empty()) continue;
        std::string c = canonical_path(f);
        if (std::find(private_files_.begin(), private_files_.end(), c) == private_files_.end()) {
            private_files_.push_back(std::move(c));
        }
    }
}

bool Workspace::is_private(const std::string& path) const {
    if (private_files_.empty()) return false;
    const int match = match_file_ids(path, existing_file_ids(private_files_));
    if (match >= 0) return match == 1;
    // Not there yet: refuse to create a file where a private file belongs.
    const std::string c = canonical_path(path);
    return std::find(private_files_.begin(), private_files_.end(), c) != private_files_.end();
}

std::optional<std::string> Workspace::resolve(std::string_view path, bool for_write, std::string* err) const {
    std::string raw(trim(path));
    if (raw.empty()) raw = ".";
    if (raw == "~" || raw.rfind("~/", 0) == 0) raw = home_dir() + raw.substr(1);
    fs::path p(raw);
    if (p.is_relative()) p = fs::path(root_) / p;
    p = p.lexically_normal();
    std::string s = p.string();
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    if (is_private(s)) {
        if (err) *err = "refusing to access Sledge's config file (it can hold API keys): " + s;
        return std::nullopt;
    }
    if (!for_write || unrestricted_) return s;
    std::error_code ec;
    const std::string canon = fs::weakly_canonical(p, ec).lexically_normal().string();
    const std::string& check = ec ? s : canon;
    if (check == root_ || (check.size() > root_.size() && check.compare(0, root_.size(), root_) == 0 &&
                           (root_ == "/" || check[root_.size()] == '/'))) {
        return s;
    }
    if (err) *err = "refusing to write outside the workspace (" + root_ + "): " + s;
    return std::nullopt;
}

json::Value Workspace::read_file(std::string_view path, int64_t start_line, int64_t max_lines) const {
    std::string err;
    auto p = resolve(path, false, &err);
    if (!p) return error(err);
    if (is_directory(*p)) return error(*p + " is a directory; use list_files");
    auto content = read_text_file(*p, 32u << 20);
    if (!content) return error("cannot read " + *p + ": " + std::strerror(errno));
    if (looks_binary(*content)) {
        return json::obj({{"path", *p}, {"error", "binary file"}, {"bytes", static_cast<int64_t>(content->size())}});
    }
    const auto lines = split_lines(*content);
    const int64_t total = static_cast<int64_t>(lines.size());
    // A negative start counts from the end: -50 is the last 50 lines.
    const int64_t start = std::max<int64_t>(1, start_line < 0 ? total + start_line + 1 : start_line);
    const int64_t limit = std::clamp<int64_t>(max_lines <= 0 ? 400 : max_lines, 1, 4000);
    std::string out;
    int64_t line_no = start;
    bool truncated = false;
    for (; line_no <= total && line_no < start + limit; ++line_no) {
        std::string_view line = lines[static_cast<size_t>(line_no - 1)];
        std::string text(utf8_prefix(line, kMaxLineChars));
        if (text.size() < line.size()) text += " [...]";
        std::string row = strf("%6lld\t", static_cast<long long>(line_no)) + text + "\n";
        if (!out.empty() && out.size() + row.size() > kReadBudget) {
            truncated = true;
            break;
        }
        out += row;
    }
    json::Value r = json::obj({{"path", *p},
                               {"total_lines", total},
                               {"start_line", start},
                               {"end_line", line_no - 1},
                               {"content", sanitize_utf8(out)}});
    if (truncated || line_no <= total) r.set("next_offset", line_no);
    if (start > total && total > 0) {
        r.set("note", strf("offset %lld is past the end of the file (%lld lines)", static_cast<long long>(start),
                           static_cast<long long>(total)));
    }
    return r;
}

json::Value Workspace::write_file(std::string_view path, std::string_view content) const {
    std::string err;
    auto p = resolve(path, true, &err);
    if (!p) return error(err);
    if (is_directory(*p)) return error(*p + " is a directory");
    const bool existed = path_exists(*p);
    if (!write_file_atomic(*p, content, &err, existing_mode(*p, 0644))) return error(err);
    return json::obj({{"path", *p}, {"bytes", static_cast<int64_t>(content.size())}, {"created", !existed}});
}

json::Value Workspace::edit_file(std::string_view path, std::string_view old_text, std::string_view new_text,
                                 bool replace_all) const {
    std::string err;
    auto p = resolve(path, true, &err);
    if (!p) return error(err);
    if (old_text.empty()) return error("old_string must not be empty (use write_file to create a file)");
    auto content = read_text_file(*p, 32u << 20);
    if (!content) return error("cannot read " + *p + ": " + std::strerror(errno));
    size_t count = 0;
    size_t first = std::string::npos;
    for (size_t pos = content->find(old_text); pos != std::string::npos; pos = content->find(old_text, pos + old_text.size())) {
        if (first == std::string::npos) first = pos;
        ++count;
    }
    if (count == 0) {
        std::string msg = "old_string not found in " + *p;
        if (trim(old_text) != old_text && content->find(trim(old_text)) != std::string::npos) {
            msg += " (it matches after trimming whitespace: check indentation and line endings)";
        }
        return error(msg);
    }
    if (count > 1 && !replace_all) {
        return error(strf("old_string matches %zu times in %s; include more surrounding context or set replace_all", count,
                          p->c_str()));
    }
    std::string updated = replace_all ? sledge::replace_all(*content, old_text, new_text) : *content;
    if (!replace_all) updated.replace(first, old_text.size(), new_text);
    if (!write_file_atomic(*p, updated, &err, existing_mode(*p, 0644))) return error(err);
    const int64_t line = 1 + std::count(content->begin(), content->begin() + static_cast<long>(first), '\n');
    return json::obj({{"path", *p}, {"replacements", static_cast<int64_t>(replace_all ? count : 1)}, {"first_line", line}});
}

json::Value Workspace::list_files(std::string_view path, bool recursive, int64_t max_entries) const {
    std::string err;
    auto p = resolve(path, false, &err);
    if (!p) return error(err);
    if (!is_directory(*p)) return error(*p + " is not a directory");
    const size_t limit = static_cast<size_t>(std::clamp<int64_t>(max_entries <= 0 ? 300 : max_entries, 1, 5000));
    json::Value entries = json::Value::array();
    bool truncated = false;
    std::error_code ec;
    auto describe = [&](const fs::directory_entry& e) {
        std::error_code ec2;
        std::string rel = recursive ? display_path(*p, e.path()) : e.path().filename().string();
        if (e.is_directory(ec2)) return rel + "/";
        if (e.is_symlink(ec2)) return rel + " -> " + fs::read_symlink(e.path(), ec2).string();
        const uintmax_t size = e.is_regular_file(ec2) ? e.file_size(ec2) : 0;
        return rel + "  " + std::to_string(ec2 ? 0 : size);
    };
    std::vector<std::string> rows;
    if (recursive) {
        fs::recursive_directory_iterator it(*p, fs::directory_options::skip_permission_denied, ec);
        for (; !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            std::error_code ec2;
            if (it->is_directory(ec2) && !it->is_symlink(ec2) && skip_dir_name(it->path().filename().string())) {
                rows.push_back(describe(*it) + "  (skipped)");
                it.disable_recursion_pending();
            } else {
                rows.push_back(describe(*it));
            }
            if (rows.size() > limit) break;
        }
    } else {
        for (fs::directory_iterator it(*p, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::directory_iterator(); it.increment(ec)) {
            rows.push_back(describe(*it));
        }
        std::sort(rows.begin(), rows.end());
    }
    if (rows.size() > limit) {
        rows.resize(limit);
        truncated = true;
    }
    for (std::string& r : rows) entries.push_back(sanitize_utf8(r));
    json::Value out = json::obj({{"path", *p}, {"entries", std::move(entries)}});
    if (truncated) out.set("truncated", true);
    return out;
}

json::Value Workspace::grep_files(std::string_view pattern, std::string_view path, std::string_view glob,
                                  bool ignore_case, int64_t max_results) const {
    if (pattern.empty()) return error("pattern must not be empty");
    std::string err;
    auto p = resolve(path, false, &err);
    if (!p) return error(err);
    const size_t limit = static_cast<size_t>(std::clamp<int64_t>(max_results <= 0 ? 100 : max_results, 1, 2000));

    std::optional<std::regex> re;
    std::string note;
    try {
        auto flags = std::regex::ECMAScript | std::regex::optimize;
        if (ignore_case) flags |= std::regex::icase;
        re.emplace(std::string(pattern), flags);
    } catch (const std::regex_error&) {
        note = "pattern is not a valid regex; matched it literally";
    }
    const std::string needle = ignore_case ? to_lower(pattern) : std::string(pattern);

    json::Value matches = json::Value::array();
    size_t files_scanned = 0;
    bool truncated = false;
    bool skipped_private = false;
    const FileIds private_ids = existing_file_ids(private_files_);
    auto scan_file = [&](const fs::path& file) {
        if (!private_ids.empty() && match_file_ids(file.string(), private_ids) == 1) {
            skipped_private = true;
            return;
        }
        std::error_code ec;
        if (fs::file_size(file, ec) > kMaxGrepFileBytes || ec) return;
        auto content = read_text_file(file.string(), kMaxGrepFileBytes);
        if (!content || looks_binary(*content)) return;
        ++files_scanned;
        const auto lines = split_lines(*content);
        for (size_t i = 0; i < lines.size(); ++i) {
            const std::string_view line = utf8_prefix(lines[i], 2000);
            bool hit = false;
            if (re) {
                hit = std::regex_search(line.begin(), line.end(), *re);
            } else {
                hit = ignore_case ? icontains(line, needle) : contains(line, needle);
            }
            if (!hit) continue;
            if (matches.size() >= limit) {
                truncated = true;
                return;
            }
            matches.push_back(sanitize_utf8(display_path(root_, file) + ":" + std::to_string(i + 1) + ": " +
                                            std::string(utf8_prefix(trim(line), 300))));
        }
    };

    std::error_code ec;
    if (fs::is_regular_file(*p, ec)) {
        scan_file(*p);
    } else {
        fs::recursive_directory_iterator it(*p, fs::directory_options::skip_permission_denied, ec);
        for (; !ec && it != fs::recursive_directory_iterator() && !truncated; it.increment(ec)) {
            std::error_code ec2;
            if (it->is_directory(ec2)) {
                if (skip_dir_name(it->path().filename().string())) it.disable_recursion_pending();
                continue;
            }
            if (!it->is_regular_file(ec2)) continue;
            if (!matches_any_glob(glob, it->path().filename().string())) continue;
            scan_file(it->path());
        }
    }
    json::Value out = json::obj({{"matches", std::move(matches)}, {"files_scanned", static_cast<int64_t>(files_scanned)}});
    if (truncated) out.set("truncated", true);
    if (skipped_private) note += std::string(note.empty() ? "" : "; ") + "skipped Sledge's config file (it can hold API keys)";
    if (!note.empty()) out.set("note", note);
    return out;
}

json::Value Workspace::glob_files(std::string_view pattern, std::string_view path, int64_t max_results) const {
    std::string err;
    auto p = resolve(path, false, &err);
    if (!p) return error(err);
    if (!is_directory(*p)) return error(*p + " is not a directory");
    std::string pat(trim(pattern));
    if (pat.empty()) return error("pattern must not be empty");
    if (pat.front() == '/') {
        // An absolute pattern is fine when it points below the search directory.
        const std::string prefix = *p == "/" ? std::string("/") : *p + "/";
        if (pat.compare(0, prefix.size(), prefix) != 0) {
            return error("pattern must be relative to " + *p + " (set path to search elsewhere): " + pat);
        }
        pat.erase(0, prefix.size());
    }
    while (pat.rfind("./", 0) == 0) pat.erase(0, 2);
    if (pat.empty() || pat.back() == '/') pat += "**";  // "src/" means everything below src
    const std::vector<std::string> patterns = expand_braces(pat);
    const size_t limit = static_cast<size_t>(std::clamp<int64_t>(max_results <= 0 ? 200 : max_results, 1, 2000));

    struct Hit {
        fs::file_time_type mtime;
        std::string shown;
    };
    std::vector<Hit> hits;
    size_t scanned = 0;
    bool scan_limited = false;
    std::error_code ec;
    fs::recursive_directory_iterator it(*p, fs::directory_options::skip_permission_denied, ec);
    for (; !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        std::error_code ec2;
        const fs::directory_entry& entry = *it;
        const std::string name = entry.path().filename().string();
        if (entry.is_directory(ec2)) {
            if (!entry.is_symlink(ec2) && skip_dir_name(name)) it.disable_recursion_pending();
            continue;
        }
        if (!entry.is_regular_file(ec2)) continue;
        if (++scanned > kMaxGlobScan) {
            scan_limited = true;
            break;
        }
        const std::string rel = display_path(*p, entry.path());
        bool hit = false;
        for (const std::string& g : patterns) {
            hit = hit || (g.find('/') == std::string::npos ? glob_match(g, name) : glob_match_path(g, rel));
        }
        if (!hit) continue;
        hits.push_back(Hit{entry.last_write_time(ec2), display_path(root_, entry.path())});
    }
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
        return a.mtime != b.mtime ? a.mtime > b.mtime : a.shown < b.shown;
    });

    json::Value files = json::Value::array();
    for (size_t i = 0; i < hits.size() && i < limit; ++i) files.push_back(sanitize_utf8(hits[i].shown));
    json::Value out = json::obj({{"files", std::move(files)},
                                 {"count", static_cast<int64_t>(std::min(hits.size(), limit))},
                                 {"total_matches", static_cast<int64_t>(hits.size())},
                                 {"scanned", static_cast<int64_t>(scanned)}});
    if (hits.size() > limit) out.set("truncated", true);
    if (scan_limited) {
        out.set("note", strf("stopped after scanning %zu files; narrow path or the pattern", kMaxGlobScan));
    } else if (hits.empty()) {
        out.set("note", "no file matches '" + pat + "' under " + *p +
                            "; a pattern without '/' matches names at any depth, one with '/' matches paths below the "
                            "search directory (use ** for any number of directories)");
    }
    return out;
}

json::Value shell_exec(const DeviceShell& sh, const Workspace& ws, const ShellExecOptions& opt) {
    if (trim(opt.command).empty()) return error("command must not be empty");
    std::string cmd = opt.command;
    std::string cwd = opt.cwd;
    if (!opt.privileged) {
        std::string err;
        auto dir = ws.resolve(cwd.empty() ? std::string(".") : cwd, false, &err);
        if (!dir) return error(err);
        if (!is_directory(*dir)) return error("cwd is not a directory: " + *dir);
        cwd = *dir;
    }
    if (!cwd.empty()) cmd = "cd " + shell_quote(cwd) + " && " + cmd;
    proc::Options popt = device_options(std::clamp(opt.timeout_sec, 1, 3600) * 1000, opt.cancel);
    popt.max_output = 8u << 20;
    proc::Result r = opt.privileged ? sh.run(cmd, popt) : proc::shell(cmd, popt);
    const std::string clean = sanitize_utf8(r.out);
    json::Value out = json::obj({{"exit_code", r.exit_code}, {"elapsed_ms", r.elapsed_ms}});
    if (r.timed_out) out.set("timed_out", true);
    if (r.cancelled) out.set("cancelled", true);
    if (r.signal) out.set("signal", r.signal);
    if (r.spawn_failed) out.set("error", r.describe());
    out.set("output", truncate_middle(clean, opt.max_output));
    if (clean.size() > opt.max_output || r.truncated) out.set("output_truncated", true);
    return out;
}

namespace {

constexpr const char* kGitMissing = "git was not found on PATH (Termux: pkg install git)";

proc::Result run_git(const Workspace& ws, const std::vector<std::string>& args, const std::atomic<bool>* cancel,
                     size_t max_output) {
    std::vector<std::string> argv = {"git", "--no-optional-locks", "-c", "core.quotepath=false", "-C", ws.root()};
    argv.insert(argv.end(), args.begin(), args.end());
    proc::Options o;
    o.timeout_ms = 30000;
    o.cancel = cancel;
    o.max_output = max_output;
    o.merge_stderr = false;
    return proc::run(argv, o);
}

json::Value git_failure(const proc::Result& r) {
    if (r.spawn_failed || r.timed_out || r.cancelled) return error("git " + r.describe());
    const std::string_view text = trim(r.err.empty() ? std::string_view(r.out) : std::string_view(r.err));
    const size_t eol = text.find('\n');
    return error("git failed (" + r.describe() + "): " + std::string(utf8_prefix(text.substr(0, eol), 300)));
}

bool valid_revision(std::string_view rev) {
    constexpr std::string_view kPunct = "_./~^@{}:+,-";
    if (rev.empty() || rev.front() == '-') return false;
    for (char c : rev) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && kPunct.find(c) == std::string_view::npos) return false;
    }
    return true;
}

}  // namespace

json::Value parse_git_status(std::string_view text) {
    json::Value files = json::Value::array();
    std::string branch, upstream;
    int64_t ahead = 0, behind = 0, staged = 0, unstaged = 0, untracked = 0, conflicted = 0, total = 0;
    for (std::string_view line : split_lines(text)) {
        if (line.rfind("## ", 0) == 0) {
            std::string_view b = line.substr(3);
            // "main...origin/main [ahead 1, behind 2]", "main", "No commits yet on main", "HEAD (no branch)"
            if (b.rfind("No commits yet on ", 0) == 0) {
                branch = std::string(b.substr(18));
                continue;
            }
            std::string_view track;
            const size_t open = b.rfind(" [");
            if (open != std::string_view::npos && b.back() == ']') {
                track = b.substr(open + 2, b.size() - open - 3);
                b = b.substr(0, open);
            }
            const size_t dots = b.find("...");
            branch = std::string(b.substr(0, dots));
            if (dots != std::string_view::npos) upstream = std::string(b.substr(dots + 3));
            for (std::string_view part : split(track, ',', true)) {
                part = trim(part);
                if (part.rfind("ahead ", 0) == 0) ahead = parse_int(part.substr(6)).value_or(0);
                if (part.rfind("behind ", 0) == 0) behind = parse_int(part.substr(7)).value_or(0);
            }
            continue;
        }
        if (line.size() < 4) continue;
        const char x = line[0];
        const char y = line[1];
        ++total;
        if (x == '?' && y == '?') {
            ++untracked;
        } else if (x == 'U' || y == 'U' || (x == 'A' && y == 'A') || (x == 'D' && y == 'D')) {
            ++conflicted;
        } else {
            staged += x != ' ' ? 1 : 0;
            unstaged += y != ' ' ? 1 : 0;
        }
        if (files.size() < kGitStatusFiles) files.push_back(sanitize_utf8(line));
    }
    json::Value out = json::obj({{"branch", branch},
                                 {"clean", total == 0},
                                 {"staged", staged},
                                 {"unstaged", unstaged},
                                 {"untracked", untracked},
                                 {"conflicted", conflicted},
                                 {"files", std::move(files)}});
    if (!upstream.empty()) {
        out.set("upstream", upstream);
        out.set("ahead", ahead);
        out.set("behind", behind);
    }
    if (total > static_cast<int64_t>(kGitStatusFiles)) out.set("truncated", true);
    return out;
}

json::Value git_status(const Workspace& ws, const std::atomic<bool>* cancel) {
    if (which("git").empty()) return error(kGitMissing);
    const proc::Result r = run_git(ws, {"status", "--porcelain=v1", "--branch"}, cancel, 4u << 20);
    if (!r.ok()) return git_failure(r);
    return parse_git_status(r.out);
}

// Files the diff would show that are one of the workspace's private files (Sledge's config, which can hold API
// keys), as git pathspecs relative to the repository root. `scan` is the diff's own revision selection.
// Returns false, with `err` set, when git could not list the changed files.
bool private_diff_pathspecs(const Workspace& ws, const std::vector<std::string>& scan, const std::atomic<bool>* cancel,
                            std::vector<std::string>* pathspecs, json::Value* err) {
    if (!ws.has_private_files()) return true;
    std::vector<std::string> list_args = {"diff", "--name-only", "-z", "--no-renames", "--no-ext-diff", "--no-textconv"};
    list_args.insert(list_args.end(), scan.begin(), scan.end());
    const proc::Result changed = run_git(ws, list_args, cancel, 4u << 20);
    if (!changed.ok()) {
        *err = git_failure(changed);
        return false;
    }
    if (changed.out.empty()) return true;
    const proc::Result top = run_git(ws, {"rev-parse", "--show-toplevel"}, cancel, 64u << 10);
    if (!top.ok()) {
        *err = git_failure(top);
        return false;
    }
    const std::string toplevel(trim(top.out));
    for (std::string_view name : split(changed.out, '\0', true)) {
        if (name.empty()) continue;
        if (ws.is_private(path_join(toplevel, name))) pathspecs->push_back(":(top,literal,exclude)" + std::string(name));
    }
    return true;
}

json::Value git_diff(const Workspace& ws, const GitDiffOptions& opt) {
    if (which("git").empty()) return error(kGitMissing);
    std::vector<std::string> args = {"diff", "--no-ext-diff", "--no-textconv", "--no-color"};
    std::vector<std::string> selection;  // which changes, shared with the private-file scan
    if (opt.staged) selection.emplace_back("--cached");
    if (!opt.revision.empty()) {
        if (!valid_revision(opt.revision)) {
            return error("revision may only use letters, digits and _./~^@{}:+,- (and must not start with '-'): " +
                         opt.revision);
        }
        selection.push_back(opt.revision);
    }
    std::string pathspec;
    if (!opt.path.empty()) {
        std::string err;
        if (!ws.resolve(opt.path, false, &err)) return error(err);
        pathspec = opt.path;
    }
    std::vector<std::string> excluded;
    json::Value scan_error;
    if (!private_diff_pathspecs(ws, selection, opt.cancel, &excluded, &scan_error)) return scan_error;
    if (opt.stat) args.emplace_back("--stat");
    if (!excluded.empty()) args.emplace_back("--no-renames");  // a rename must not show the private file as its source
    args.insert(args.end(), selection.begin(), selection.end());
    if (!pathspec.empty() || !excluded.empty()) {
        args.emplace_back("--");
        args.push_back(pathspec.empty() ? std::string(":(top)") : pathspec);
        args.insert(args.end(), excluded.begin(), excluded.end());
    }
    const proc::Result r = run_git(ws, args, opt.cancel, kGitDiffBytes);
    if (!r.ok()) return git_failure(r);
    json::Value out = json::obj({{"diff", sanitize_utf8(r.out)}, {"empty", trim(r.out).empty()}});
    if (r.truncated) out.set("truncated", true);
    if (!excluded.empty()) out.set("note", "left out Sledge's config file (it can hold API keys)");
    return out;
}

json::Value parse_package_info(std::string_view text) {
    json::Value out = json::Value::object();
    auto take = [&](std::string_view line, std::string_view key, const char* name, bool numeric) {
        if (out.contains(name)) return;
        const size_t at = line.find(key);
        if (at == std::string_view::npos) return;
        std::string_view rest = line.substr(at + key.size());
        rest = rest.substr(0, numeric ? rest.find_first_of(" \t") : rest.size());
        rest = trim(rest);
        if (numeric) {
            if (auto v = parse_int(rest)) out.set(name, *v);
        } else if (!rest.empty()) {
            out.set(name, std::string(rest));
        }
    };
    for (std::string_view line : split_lines(text)) {
        line = trim(line);
        take(line, "versionCode=", "version_code", true);
        take(line, "minSdk=", "min_sdk", true);
        take(line, "targetSdk=", "target_sdk", true);
        if (line.rfind("versionName=", 0) == 0) take(line, "versionName=", "version_name", false);
        if (line.rfind("primaryCpuAbi=", 0) == 0) take(line, "primaryCpuAbi=", "primary_abi", false);
        if (line.rfind("codePath=", 0) == 0) take(line, "codePath=", "code_path", false);
        if (line.rfind("firstInstallTime=", 0) == 0) take(line, "firstInstallTime=", "first_install", false);
        if (line.rfind("lastUpdateTime=", 0) == 0) take(line, "lastUpdateTime=", "last_update", false);
        if (line.rfind("pkgFlags=[", 0) == 0 && !out.contains("debuggable")) {
            out.set("debuggable", contains(line, " DEBUGGABLE "));
        }
    }
    return out;
}

json::Value app_control(const DeviceShell& sh, const Workspace& ws, const AppControlOptions& opt) {
    if (!sh.has_android()) return error("no Android device: run on the device, or use --privilege adb");
    const std::string action = to_lower(opt.action);
    const std::string qpkg = shell_quote(opt.package);
    const bool needs_pkg = action != "list" && action != "install";
    if (needs_pkg && opt.package.empty()) return error("package is required for " + action);

    if (action == "list") {
        proc::Result r = sh.run("pm list packages -3", device_options(30000, opt.cancel));
        if (!r.ok()) return error("pm list packages failed: " + r.describe() + " " + std::string(trim(r.out)));
        std::vector<std::string> pkgs;
        for (std::string_view line : split_lines(r.out)) {
            line = trim(line);
            if (line.rfind("package:", 0) == 0) pkgs.emplace_back(line.substr(8));
        }
        std::sort(pkgs.begin(), pkgs.end());
        json::Value list = json::Value::array();
        for (auto& pkg : pkgs) list.push_back(std::move(pkg));
        return json::obj({{"packages", std::move(list)}});
    }
    if (action == "info") {
        proc::Result r = sh.run("dumpsys package " + qpkg, device_options(30000, opt.cancel));
        json::Value info = parse_package_info(r.out);
        if (info.empty()) return error(opt.package + " is not installed (or dumpsys needs shell privileges)");
        info.set("package", opt.package);
        return info;
    }
    if (action == "stop") {
        proc::Result r = sh.run("am force-stop " + qpkg, device_options(30000, opt.cancel));
        if (!r.ok()) return error("am force-stop failed: " + std::string(trim(r.out)));
        return json::obj({{"package", opt.package}, {"stopped", true}});
    }
    if (action == "launch") {
        std::string component = opt.activity;
        if (!component.empty() && component.find('/') == std::string::npos) component = opt.package + "/" + component;
        if (component.empty()) {
            proc::Result r = sh.run("cmd package resolve-activity --brief -c android.intent.category.LAUNCHER " + qpkg,
                                    device_options(30000, opt.cancel));
            for (std::string_view line : split_lines(r.out)) {
                line = trim(line);
                if (line.find('/') != std::string_view::npos && line.rfind(opt.package, 0) == 0) component = std::string(line);
            }
        }
        if (component.empty()) {
            proc::Result r = sh.run("monkey -p " + qpkg + " -c android.intent.category.LAUNCHER 1",
                                    device_options(60000, opt.cancel));
            if (!contains(r.out, "Events injected: 1")) {
                return error("could not launch " + opt.package + ": " + std::string(trim(r.out)));
            }
            return json::obj({{"package", opt.package}, {"launched", true}, {"method", "monkey"}});
        }
        proc::Result r = sh.run("am start -W -n " + shell_quote(component), device_options(60000, opt.cancel));
        json::Value out = json::obj({{"package", opt.package}, {"component", component}});
        for (std::string_view line : split_lines(r.out)) {
            line = trim(line);
            const size_t colon = line.find(':');
            if (colon == std::string_view::npos) continue;
            const std::string_view key = line.substr(0, colon);
            const std::string_view value = trim(line.substr(colon + 1));
            if (key == "Status") out.set("status", std::string(value));
            if (key == "LaunchState") out.set("launch_state", std::string(value));
            if (key == "TotalTime") {
                if (auto v = parse_int(value)) out.set("total_time_ms", *v);
            }
            if (key == "WaitTime") {
                if (auto v = parse_int(value)) out.set("wait_time_ms", *v);
            }
            if (key == "Error") out.set("error", std::string(value));
        }
        out.set("launched", r.ok() && !out.contains("error"));
        return out;
    }
    if (action == "install") {
        std::string err;
        auto apk = ws.resolve(opt.apk, false, &err);
        if (!apk) return error(err);
        struct stat st {};
        if (opt.apk.empty() || ::stat(apk->c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
            return error("apk not found: " + (opt.apk.empty() ? std::string("(missing apk argument)") : *apk));
        }
        const int fd = ::open(apk->c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return error("cannot open " + *apk + ": " + std::strerror(errno));
        // Stream the APK over stdin so it works even when the installing uid
        // (shell via rish/adb) cannot read the caller's private directories.
        proc::Options popt = device_options(300000, opt.cancel);
        popt.stdin_fd = fd;
        proc::Result r = sh.run(strf("cmd package install -r -t -S %lld", static_cast<long long>(st.st_size)), popt);
        ::close(fd);
        std::string output(trim(r.out));
        if (!contains(output, "Success") && (apk->rfind("/sdcard/", 0) == 0 || apk->rfind("/storage/", 0) == 0)) {
            r = sh.run("pm install -r -t " + shell_quote(*apk), device_options(300000, opt.cancel));
            output = std::string(trim(r.out));
        }
        if (!contains(output, "Success")) {
            return json::obj({{"apk", *apk},
                              {"installed", false},
                              {"error", "install failed: " + output},
                              {"hint", "if this runs through rish, copy the APK to /sdcard/Download and retry"}});
        }
        return json::obj({{"apk", *apk}, {"installed", true}, {"bytes", static_cast<int64_t>(st.st_size)}});
    }
    if (action == "uninstall" || action == "clear") {
        const std::string cmd = (action == "uninstall" ? "pm uninstall " : "pm clear ") + qpkg;
        proc::Result r = sh.run(cmd, device_options(120000, opt.cancel));
        const std::string output(trim(r.out));
        return json::obj({{"package", opt.package}, {"ok", contains(output, "Success")}, {"output", output}});
    }
    return error("unknown action '" + opt.action + "' (use launch, stop, install, uninstall, clear, info, list)");
}

}  // namespace sledge::tools
