#include "tools/packages.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <random>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/process.hpp"
#include "core/util.hpp"

namespace sledge::tools {

namespace fs = std::filesystem;

namespace {

constexpr size_t kMaxPackageFiles = 5000;
constexpr uint64_t kMaxPackageBytes = 64u << 20;
constexpr int kMaxPackageDepth = 12;
constexpr size_t kMaxMetadataBytes = 256u << 10;
constexpr int kCloneTimeoutMs = 180000;

bool starts_with(std::string_view s, std::string_view prefix) { return s.substr(0, prefix.size()) == prefix; }

// A regular file that is not one of the private files.
bool usable_file(const std::string& path, const Workspace* guard) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    return !(guard && guard->is_private(path));
}

// One line of printable text from package.json, cut at `max_bytes`.
std::string clean_text(std::string_view text, size_t max_bytes) {
    std::string out;
    bool space = true;
    for (const unsigned char c : text) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            if (!space) out.push_back(' ');
            space = true;
        } else if (c >= 0x20 && c != 0x7f) {
            out.push_back(static_cast<char>(c));
            space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    out = sanitize_utf8(out);
    if (out.size() > max_bytes) out = std::string(utf8_prefix(out, max_bytes)) + "...";
    return out;
}

bool is_within(const std::string& path, const std::string& dir) {
    return path == dir || (path.size() > dir.size() && path.compare(0, dir.size(), dir) == 0 &&
                           (dir == "/" || path[dir.size()] == '/'));
}

// The name package.json gives the package, when it is usable as a directory name.
std::string declared_name(const std::string& dir, const Workspace* guard) {
    const std::string path = path_join(dir, "package.json");
    if (!usable_file(path, guard)) return {};
    auto text = read_text_file(path, kMaxMetadataBytes);
    if (!text) return {};
    auto v = json::parse(*text);
    if (!v) return {};
    const std::string& name = v->get("name").as_string();
    return valid_entry_name(name) ? name : std::string();
}

Package read_package(const std::string& dir, const std::string& name, const Workspace* guard) {
    Package p;
    p.name = name;
    p.dir = dir;
    const std::string manifest = path_join(dir, "package.json");
    if (usable_file(manifest, guard)) {
        if (auto text = read_text_file(manifest, kMaxMetadataBytes)) {
            if (auto v = json::parse(*text)) {
                p.version = clean_text(v->get("version").as_string(), 32);
                p.description = clean_text(v->get("description").as_string(), 160);
            }
        }
    }
    const std::string skills = path_join(dir, "skills");
    for (const std::string& entry : list_directory(skills)) {
        if (valid_entry_name(entry) && usable_file(path_join(path_join(skills, entry), "SKILL.md"), guard)) {
            p.skills.push_back(entry);
        }
    }
    const std::string prompts = path_join(dir, "prompts");
    for (const std::string& entry : list_directory(prompts)) {
        if (entry.size() <= 3 || entry.compare(entry.size() - 3, 3, ".md") != 0) continue;
        const std::string prompt = entry.substr(0, entry.size() - 3);
        if (valid_entry_name(prompt) && usable_file(path_join(prompts, entry), guard)) p.prompts.push_back(prompt);
    }
    const std::string extensions = path_join(dir, "extensions");
    for (const std::string& entry : list_directory(extensions)) {
        if (valid_entry_name(entry) && usable_file(path_join(path_join(extensions, entry), "extension.json"), guard)) {
            p.extensions.push_back(entry);
        }
    }
    return p;
}

// The directory removed with the object.
struct TempDir {
    std::string path;
    TempDir() = default;
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        if (path.empty()) return;
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct CopyState {
    const Workspace* guard = nullptr;
    const std::atomic<bool>* cancel = nullptr;
    size_t files = 0;
    uint64_t bytes = 0;
    std::vector<std::string> skipped;
    std::string error;
};

// Copies one regular file, keeping its permission bits (an extension's script must stay executable). False only
// for a failure that ends the install; a file that cannot be read is skipped.
bool copy_file(const std::string& from, const std::string& to, const struct stat& expected, const std::string& shown,
               CopyState& state) {
    const int in = ::open(from.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (in < 0) {
        state.skipped.push_back(shown + " (cannot be read: " + std::strerror(errno) + ")");
        return true;
    }
    struct stat sb {};
    if (::fstat(in, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_ino != expected.st_ino || sb.st_dev != expected.st_dev) {
        ::close(in);
        state.skipped.push_back(shown + " (changed while it was being copied)");
        return true;
    }
    if (state.files >= kMaxPackageFiles) {
        ::close(in);
        state.error = strf("the package has more than %zu files", kMaxPackageFiles);
        return false;
    }
    const int out = ::open(to.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (out < 0) {
        ::close(in);
        state.error = "cannot create " + to + ": " + std::strerror(errno);
        return false;
    }
    std::vector<char> buf(64 * 1024);
    bool ok = true;
    while (ok) {
        const ssize_t n = ::read(in, buf.data(), buf.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            state.error = "cannot read " + from + ": " + std::strerror(errno);
            ok = false;
        } else if (n == 0) {
            break;
        } else {
            state.bytes += static_cast<uint64_t>(n);
            if (state.bytes > kMaxPackageBytes) {
                state.error = strf("the package is larger than %llu MiB", static_cast<unsigned long long>(kMaxPackageBytes >> 20));
                ok = false;
                break;
            }
            for (size_t off = 0; off < static_cast<size_t>(n) && ok;) {
                const ssize_t w = ::write(out, buf.data() + off, static_cast<size_t>(n) - off);
                if (w < 0) {
                    if (errno == EINTR) continue;
                    state.error = "cannot write " + to + ": " + std::strerror(errno);
                    ok = false;
                } else {
                    off += static_cast<size_t>(w);
                }
            }
        }
    }
    if (ok) ::fchmod(out, static_cast<mode_t>((sb.st_mode & 0777) | S_IRUSR | S_IWUSR));
    ::close(in);
    ::close(out);
    if (ok) ++state.files;
    return ok;
}

// Copies the regular files and directories below `src` into `dst` (created). Symbolic links, special files, the
// private files, and .git and node_modules directories are not copied.
bool copy_tree(const std::string& src, const std::string& dst, const std::string& rel, int depth, CopyState& state) {
    if (depth > kMaxPackageDepth) {
        state.error = strf("directories nested more than %d levels deep", kMaxPackageDepth);
        return false;
    }
    if (::mkdir(dst.c_str(), 0755) != 0 && errno != EEXIST) {
        state.error = "cannot create " + dst + ": " + std::strerror(errno);
        return false;
    }
    for (const std::string& name : list_directory(src)) {
        if (state.cancel && state.cancel->load()) {
            state.error = "cancelled";
            return false;
        }
        const std::string from = path_join(src, name);
        const std::string to = path_join(dst, name);
        const std::string shown = rel.empty() ? name : rel + "/" + name;
        struct stat sb {};
        if (::lstat(from.c_str(), &sb) != 0) continue;
        if (S_ISDIR(sb.st_mode)) {
            if (name == ".git" || name == "node_modules") continue;
            if (!copy_tree(from, to, shown, depth + 1, state)) return false;
        } else if (S_ISLNK(sb.st_mode)) {
            state.skipped.push_back(shown + " (symbolic link)");
        } else if (!S_ISREG(sb.st_mode)) {
            state.skipped.push_back(shown + " (not a regular file)");
        } else if (state.guard && state.guard->is_private(from)) {
            state.skipped.push_back(shown + " (Sledge's private config file)");
        } else if (!copy_file(from, to, sb, shown, state)) {
            return false;
        }
    }
    return true;
}

// "repo" from https://host/org/repo.git, git@host:org/repo.git or file:///tmp/repo/.
std::string name_from_source(std::string_view source) {
    std::string s(trim(source));
    while (!s.empty() && s.back() == '/') s.pop_back();
    const size_t cut = s.find_last_of("/:");
    std::string name = cut == std::string::npos ? s : s.substr(cut + 1);
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".git") == 0) name.resize(name.size() - 4);
    return name;
}

std::string last_line(std::string_view text) {
    const std::vector<std::string_view> lines = split_lines(trim(text));
    return lines.empty() ? std::string() : std::string(utf8_prefix(trim(lines.back()), 300));
}

}  // namespace

bool valid_entry_name(std::string_view name) {
    if (name.empty() || name.size() > 64 || name.front() == '.') return false;
    for (const char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
                        c == '_' || c == '.';
        if (!ok) return false;
    }
    return true;
}

std::string packages_dir(const std::string& home) { return path_join(path_join(home, ".sledge"), "packages"); }

std::vector<std::string> package_dirs(const std::string& home) {
    std::vector<std::string> out;
    const std::string root = packages_dir(home);
    for (const std::string& name : list_directory(root)) {
        if (name.empty() || name.front() == '.') continue;
        const std::string dir = path_join(root, name);
        if (is_directory(dir)) out.push_back(dir);
    }
    return out;
}

std::vector<Package> list_packages(const std::string& home, const Workspace* guard) {
    std::vector<Package> out;
    for (const std::string& dir : package_dirs(home)) {
        out.push_back(read_package(dir, dir.substr(dir.find_last_of('/') + 1), guard));
    }
    return out;
}

bool is_git_source(std::string_view source) {
    const std::string_view s = trim(source);
    if (s.empty() || s.front() == '-' || s.find_first_of(" \t\r\n") != std::string_view::npos) return false;
    for (const std::string_view scheme : {"https://", "http://", "ssh://", "git://", "file://"}) {
        if (starts_with(s, scheme)) return s.size() > scheme.size();
    }
    // scp-like: user@host:path
    const size_t at = s.find('@');
    const size_t colon = s.find(':');
    return at != std::string_view::npos && colon != std::string_view::npos && at < colon && s.find('/') > colon &&
           colon + 1 < s.size();
}

PackageInstall install_package(const std::string& home, const std::string& source_text, const InstallOptions& options,
                               const Workspace* guard) {
    PackageInstall out;
    const std::string source(trim(source_text));
    if (source.empty()) {
        out.error = "no package source given (a directory or a git URL)";
        return out;
    }
    if (!options.name.empty() && !valid_entry_name(options.name)) {
        out.error = "'" + options.name + "' is not a usable package name (letters, digits, '-', '_' and '.', at most 64)";
        return out;
    }
    std::string local = source;
    if (local == "~" || local.rfind("~/", 0) == 0) local = home + local.substr(1);
    const bool is_local = is_directory(local);
    if (!is_local && !is_git_source(source)) {
        out.error = "'" + source + "' is neither a directory nor a git URL (https://, ssh://, git@host:path)";
        return out;
    }

    const std::string root = packages_dir(home);
    if (!make_dirs(root)) {
        out.error = "cannot create " + root;
        return out;
    }
    std::random_device rd;
    TempDir staging;
    const std::string staging_path = path_join(root, strf(".install-%d-%04x", static_cast<int>(::getpid()), rd() & 0xFFFFu));
    if (::mkdir(staging_path.c_str(), 0700) != 0) {
        out.error = "cannot create " + staging_path + ": " + std::strerror(errno);
        return out;
    }
    staging.path = staging_path;

    std::string source_dir;
    std::string derived_name;
    if (is_local) {
        std::error_code ec;
        const fs::path canonical_source = fs::canonical(local, ec);
        const fs::path canonical_root = fs::canonical(root, ec);
        if (ec) {
            out.error = "cannot resolve " + local + ": " + ec.message();
            return out;
        }
        source_dir = canonical_source.string();
        if (is_within(canonical_root.string(), source_dir)) {
            out.error = "refusing to install " + source_dir + ": it contains the packages directory itself";
            return out;
        }
        derived_name = canonical_source.filename().string();
    } else {
        if (which("git").empty()) {
            out.error = "git was not found on PATH (Termux: pkg install git)";
            return out;
        }
        source_dir = path_join(staging_path, "clone");
        proc::Options o;
        o.timeout_ms = kCloneTimeoutMs;
        o.cancel = options.cancel;
        o.max_output = 1u << 20;
        // No credential prompt on a terminal that nobody is watching, and no `ext::` transport (it runs commands).
        const proc::Result r = proc::run({proc::shell_path(), "-c",
                                          "GIT_TERMINAL_PROMPT=0; export GIT_TERMINAL_PROMPT; "
                                          "exec git -c protocol.ext.allow=never clone --depth 1 --quiet -- \"$1\" \"$2\"",
                                          "sledge-pkg", source, source_dir},
                                         o);
        if (!r.ok()) {
            out.error = "git clone failed (" + r.describe() + ")" + (last_line(r.out).empty() ? "" : ": " + last_line(r.out));
            return out;
        }
        derived_name = name_from_source(source);
    }

    const std::string staged = path_join(staging_path, "pkg");
    CopyState state;
    state.guard = guard;
    state.cancel = options.cancel;
    if (!copy_tree(source_dir, staged, "", 0, state)) {
        out.error = state.error;
        return out;
    }
    out.skipped = std::move(state.skipped);
    if (!is_directory(path_join(staged, "skills")) && !is_directory(path_join(staged, "prompts")) &&
        !is_directory(path_join(staged, "extensions")) && !usable_file(path_join(staged, "package.json"), guard)) {
        out.error = "'" + source + "' is not a Sledge package: it has no skills/, prompts/, extensions/ or package.json";
        return out;
    }

    std::string name = options.name;
    if (name.empty()) name = declared_name(staged, guard);
    if (name.empty() && valid_entry_name(derived_name)) name = derived_name;
    if (name.empty()) {
        out.error = "cannot tell what to call this package; pass --name NAME";
        return out;
    }

    const std::string target = path_join(root, name);
    struct stat existing {};
    const bool exists = ::lstat(target.c_str(), &existing) == 0;
    if (exists && !options.force) {
        out.error = "package '" + name + "' is already installed (--force replaces it, `sledge pkg remove " + name +
                    "` deletes it)";
        return out;
    }
    std::string previous;
    if (exists) {
        previous = path_join(staging_path, "previous");
        if (::rename(target.c_str(), previous.c_str()) != 0) {
            out.error = "cannot replace " + target + ": " + std::strerror(errno);
            return out;
        }
    }
    if (::rename(staged.c_str(), target.c_str()) != 0) {
        const int failure = errno;
        if (!previous.empty()) ::rename(previous.c_str(), target.c_str());
        out.error = "cannot install into " + target + ": " + std::strerror(failure);
        return out;
    }
    out.replaced = exists;
    out.package = read_package(target, name, guard);
    out.ok = true;
    return out;
}

bool remove_package(const std::string& home, const std::string& name, std::string* error) {
    if (!valid_entry_name(name)) {
        if (error) *error = "'" + name + "' is not a package name (sledge pkg list shows the installed ones)";
        return false;
    }
    const std::string dir = path_join(packages_dir(home), name);
    struct stat st {};
    if (::lstat(dir.c_str(), &st) != 0) {
        if (error) *error = "no package named '" + name + "' is installed (sledge pkg list shows them)";
        return false;
    }
    std::error_code ec;
    fs::remove_all(dir, ec);  // a symbolic link to a package under development is removed, not followed
    if (ec || ::lstat(dir.c_str(), &st) == 0) {
        if (error) *error = "cannot remove " + dir + (ec ? ": " + ec.message() : std::string());
        return false;
    }
    return true;
}

json::Value package_json(const Package& p) {
    const auto names = [](const std::vector<std::string>& v) {
        json::Value a = json::Value::array();
        for (const std::string& n : v) a.push_back(n);
        return a;
    };
    return json::obj({{"name", p.name},
                      {"dir", p.dir},
                      {"version", p.version},
                      {"description", p.description},
                      {"skills", names(p.skills)},
                      {"prompts", names(p.prompts)},
                      {"extensions", names(p.extensions)}});
}

std::string format_package_list(const std::vector<Package>& packages) {
    if (packages.empty()) return "no packages installed\n";
    size_t width = 4;
    for (const Package& p : packages) width = std::max(width, p.name.size());
    std::string out = strf("%-*s  %-8s  %6s  %7s  %10s  %s\n", static_cast<int>(width), "NAME", "VERSION", "SKILLS",
                           "PROMPTS", "EXTENSIONS", "DESCRIPTION");
    for (const Package& p : packages) {
        out += strf("%-*s  %-8s  %6zu  %7zu  %10zu  %s\n", static_cast<int>(width), p.name.c_str(),
                    p.version.empty() ? "-" : p.version.c_str(), p.skills.size(), p.prompts.size(), p.extensions.size(),
                    p.description.c_str());
    }
    return out;
}

std::string describe_package_contents(const Package& p) {
    std::string out;
    const auto part = [&](const char* label, const std::vector<std::string>& names) {
        if (names.empty()) return;
        out += (out.empty() ? "" : "; ") + std::string(label) + ": " + join(names, ", ");
    };
    part("skills", p.skills);
    part("prompts", p.prompts);
    part("extensions", p.extensions);
    return out.empty() ? std::string("nothing") : out;
}

}  // namespace sledge::tools
