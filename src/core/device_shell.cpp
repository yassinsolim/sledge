#include "core/device_shell.hpp"

#include <algorithm>

#include <unistd.h>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

#include "core/util.hpp"

namespace sledge {

std::optional<Privilege> parse_privilege(std::string_view name) {
    const std::string n = to_lower(trim(name));
    if (n == "direct" || n == "shell" || n == "none") return Privilege::Direct;
    if (n == "rish" || n == "shizuku") return Privilege::Rish;
    if (n == "su" || n == "root") return Privilege::Su;
    if (n == "adb") return Privilege::Adb;
    return std::nullopt;
}

const char* privilege_name(Privilege p) {
    switch (p) {
        case Privilege::Direct: return "direct";
        case Privilege::Rish: return "rish";
        case Privilege::Su: return "su";
        case Privilege::Adb: return "adb";
    }
    return "direct";
}

Privilege auto_privilege(const ShellConfig& cfg) {
    if (!running_on_android()) return Privilege::Direct;
    const uid_t uid = ::getuid();
    if (uid == 0 || uid == 2000) return Privilege::Direct;
    if (!which(cfg.rish_path).empty()) return Privilege::Rish;
    return Privilege::Direct;
}

DeviceShell::DeviceShell(ShellConfig cfg) : cfg_(std::move(cfg)) {}

bool DeviceShell::has_android() const { return remote() || running_on_android(); }

std::string DeviceShell::wrap(std::string_view command) const {
    switch (cfg_.mode) {
        case Privilege::Direct: return std::string(command);
        case Privilege::Rish: return shell_quote(cfg_.rish_path) + " -c " + shell_quote(command);
        case Privilege::Su: return shell_quote(cfg_.su_path) + " -c " + shell_quote(command);
        case Privilege::Adb: {
            std::string out = shell_quote(cfg_.adb_path);
            if (!cfg_.adb_serial.empty()) out += " -s " + shell_quote(cfg_.adb_serial);
            out += " shell " + shell_quote(command);
            return out;
        }
    }
    return std::string(command);
}

proc::Result DeviceShell::run(std::string_view command, proc::Options options) const {
    return proc::shell(wrap(command), options);
}

std::optional<std::string> DeviceShell::read_file(const std::string& path) const {
    if (!remote()) {
        if (auto content = read_text_file(path)) return content;
        if (!can_escalate()) return std::nullopt;
    }
    proc::Options opt;
    opt.timeout_ms = 15000;
    opt.merge_stderr = false;
    proc::Result r = run("cat " + shell_quote(path), opt);
    if (!r.ok()) return std::nullopt;
    return r.out;
}

std::map<std::string, std::string> DeviceShell::read_files(const std::vector<std::string>& paths) const {
    std::map<std::string, std::string> out;
    std::vector<std::string> missing;
    for (const std::string& p : paths) {
        if (!remote()) {
            if (auto content = read_text_file(p, 1u << 20)) {
                out.emplace(p, std::move(*content));
                continue;
            }
        }
        missing.push_back(p);
    }
    if (missing.empty() || (!remote() && !can_escalate())) return out;

    // One subprocess for everything that needs elevated access.
    static constexpr std::string_view kMarker = "@@sledge-file@@ ";
    std::string script = "for f in";
    for (const std::string& p : missing) script += " " + shell_quote(p);
    script += "; do if [ -r \"$f\" ]; then echo \"";
    script += kMarker;
    script += "$f\"; cat \"$f\" 2>/dev/null; echo; fi; done";
    proc::Options opt;
    opt.timeout_ms = 20000;
    opt.merge_stderr = false;
    proc::Result r = run(script, opt);
    std::string current;
    std::string body;
    bool have = false;
    auto flush = [&] {
        if (have) {
            if (!body.empty() && body.back() == '\n') body.pop_back();  // the separator echo
            out[current] = body;
        }
    };
    size_t pos = 0;
    const std::string& text = r.out;
    while (pos < text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string::npos) end = text.size();
        std::string_view line(text.data() + pos, end - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.substr(0, kMarker.size()) == kMarker) {
            flush();
            current = std::string(line.substr(kMarker.size()));
            body.clear();
            have = true;
        } else if (have) {
            body.append(line);
            body.push_back('\n');
        }
        pos = end + 1;
    }
    flush();
    return out;
}

std::vector<std::string> DeviceShell::list_dir(const std::string& path) const {
    if (!remote()) {
        std::vector<std::string> names = list_directory(path);
        if (!names.empty() || !can_escalate()) return names;
    }
    proc::Options opt;
    opt.timeout_ms = 15000;
    opt.merge_stderr = false;
    proc::Result r = run("ls -1 " + shell_quote(path), opt);
    std::vector<std::string> names;
    if (!r.ok()) return names;
    for (std::string_view line : split_lines(r.out)) {
        line = trim(line);
        if (!line.empty()) names.emplace_back(line);
    }
    std::sort(names.begin(), names.end());
    return names;
}

std::vector<std::pair<std::string, std::string>> parse_getprop_output(std::string_view text) {
    std::vector<std::pair<std::string, std::string>> out;
    for (std::string_view line : split_lines(text)) {
        line = trim(line);
        if (line.size() < 6 || line.front() != '[') continue;
        const size_t key_end = line.find("]: [");
        if (key_end == std::string_view::npos || line.back() != ']') continue;
        std::string_view key = line.substr(1, key_end - 1);
        std::string_view value = line.substr(key_end + 4, line.size() - key_end - 5);
        out.emplace_back(std::string(key), std::string(value));
    }
    return out;
}

std::string DeviceShell::getprop(std::string_view name) const {
    if (remote()) {
        proc::Options opt;
        opt.timeout_ms = 10000;
        opt.merge_stderr = false;
        proc::Result r = run("getprop " + shell_quote(name), opt);
        return r.ok() ? std::string(trim(r.out)) : std::string();
    }
#if defined(__ANDROID__)
    const std::string key(name);
    const prop_info* pi = __system_property_find(key.c_str());
    if (!pi) return {};
    std::string value;
    __system_property_read_callback(
        pi,
        [](void* cookie, const char*, const char* v, uint32_t) { *static_cast<std::string*>(cookie) = v; },
        &value);
    return value;
#else
    return {};
#endif
}

std::vector<std::pair<std::string, std::string>> DeviceShell::getprops() const {
    if (remote()) {
        proc::Options opt;
        opt.timeout_ms = 15000;
        opt.merge_stderr = false;
        proc::Result r = run("getprop", opt);
        return r.ok() ? parse_getprop_output(r.out) : std::vector<std::pair<std::string, std::string>>{};
    }
    std::vector<std::pair<std::string, std::string>> out;
#if defined(__ANDROID__)
    __system_property_foreach(
        [](const prop_info* pi, void* cookie) {
            __system_property_read_callback(
                pi,
                [](void* c, const char* k, const char* v, uint32_t) {
                    static_cast<std::vector<std::pair<std::string, std::string>>*>(c)->emplace_back(k, v);
                },
                cookie);
        },
        &out);
    std::sort(out.begin(), out.end());
#endif
    return out;
}

int DeviceShell::effective_uid() const {
    if (cfg_.mode == Privilege::Direct) return static_cast<int>(::getuid());
    proc::Options opt;
    opt.timeout_ms = 15000;
    opt.merge_stderr = false;
    proc::Result r = run("id -u", opt);
    auto uid = r.ok() ? parse_int(r.out) : std::nullopt;
    return uid ? static_cast<int>(*uid) : -1;
}

}  // namespace sledge
