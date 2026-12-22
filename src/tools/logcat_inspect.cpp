#include "tools/logcat_inspect.hpp"

#include <algorithm>
#include <map>

#include <unistd.h>

#include "core/term.hpp"
#include "core/util.hpp"

namespace sledge::tools {

namespace {

int priority_rank(char p) {
    switch (p) {
        case 'V': return 0;
        case 'D': return 1;
        case 'I': return 2;
        case 'W': return 3;
        case 'E': return 4;
        case 'F': return 5;
        case 'S': return 6;
        default: return 0;
    }
}

bool is_error_priority(char p) { return p == 'E' || p == 'F'; }

// Parses the integer following `key` in `s` ("pid 1234", "PID: 1234").
std::optional<int> int_after(std::string_view s, std::string_view key) {
    const size_t at = s.find(key);
    if (at == std::string_view::npos) return std::nullopt;
    size_t i = at + key.size();
    while (i < s.size() && (s[i] == ' ' || s[i] == ':' || s[i] == '=')) ++i;
    size_t j = i;
    while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
    auto v = parse_int(s.substr(i, j - i));
    if (!v) return std::nullopt;
    return static_cast<int>(*v);
}

std::string between(std::string_view s, std::string_view open, std::string_view close) {
    const size_t a = s.find(open);
    if (a == std::string_view::npos) return {};
    const size_t b = s.find(close, a + open.size());
    if (b == std::string_view::npos) return {};
    return std::string(trim(s.substr(a + open.size(), b - a - open.size())));
}

bool is_crash_dump_tag(std::string_view tag) {
    return tag == "DEBUG" || tag == "crash_dump64" || tag == "crash_dump32" || tag == "tombstoned";
}

bool is_gpu_fault(const LogLine& l) {
    const std::string_view m = l.message;
    return icontains(m, "gpu fault") || icontains(m, "gpu hang") || icontains(m, "gpu page fault") ||
           contains(m, "VK_ERROR_DEVICE_LOST") ||
           (icontains(l.tag, "kgsl") && (icontains(m, "fault") || icontains(m, "hang")));
}

bool is_vulkan_error(const LogLine& l) {
    const std::string_view m = l.message;
    if (contains(m, "VUID-") || icontains(m, "validation error") || contains(m, "VK_ERROR_")) return true;
    return icontains(l.tag, "vulkan") && is_error_priority(l.priority);
}

bool is_gles_error(const LogLine& l) {
    const std::string_view m = l.message;
    if (contains(m, "GL_INVALID_") || contains(m, "EGL_BAD_") || contains(m, "GL_OUT_OF_MEMORY")) return true;
    if (!is_error_priority(l.priority)) return false;
    static const char* kTags[] = {"libEGL", "OpenGLRenderer", "EGL_emulation", "GLConsumer", "Adreno-EGL",
                                  "Adreno-GSL", "AdrenoGLES", "AdrenoGLES-0", "Adreno-UNKNOWN", "libGLESv2"};
    for (const char* t : kTags) {
        if (l.tag == t) return true;
    }
    return icontains(m, "glGetError") || icontains(m, "GL error");
}

bool is_lmk(const LogLine& l) {
    if (l.tag != "lowmemorykiller" && l.tag != "lmkd") return false;
    if (icontains(l.message, "not killing")) return false;
    if (l.message.starts_with("Kill '") || l.message.starts_with("Killing '")) return true;
    return icontains(l.message, "killed '") || icontains(l.message, "sigkill");
}

}  // namespace

std::optional<LogLine> parse_logcat_line(std::string_view line) {
    // "12-22 14:01:02.123  1234  1250 F DEBUG   : message"
    if (line.size() < 33 || line[2] != '-' || line[5] != ' ' || line[8] != ':') return std::nullopt;
    LogLine out;
    out.raw = std::string(line);
    out.time = std::string(line.substr(0, 18));
    std::string_view rest = trim(line.substr(18));
    auto take_token = [&](std::string_view& s) {
        s = trim(s);
        const size_t sp = s.find_first_of(" \t");
        std::string_view tok = s.substr(0, sp);
        s = sp == std::string_view::npos ? std::string_view() : s.substr(sp);
        return tok;
    };
    auto pid = parse_int(take_token(rest));
    auto tid = parse_int(take_token(rest));
    std::string_view prio = take_token(rest);
    if (!pid || !tid || prio.size() != 1 || std::string_view("VDIWEFS").find(prio[0]) == std::string_view::npos) {
        return std::nullopt;
    }
    out.pid = static_cast<int>(*pid);
    out.tid = static_cast<int>(*tid);
    out.priority = prio[0];
    rest = trim(rest);
    size_t colon = rest.find(": ");
    if (colon == std::string_view::npos && !rest.empty() && rest.back() == ':') colon = rest.size() - 1;
    if (colon == std::string_view::npos) {
        out.tag = std::string(rest);
        return out;
    }
    out.tag = std::string(trim(rest.substr(0, colon)));
    out.message = std::string(colon + 2 <= rest.size() ? rest.substr(colon + 2) : std::string_view());
    return out;
}

std::vector<LogLine> parse_logcat(std::string_view text) {
    std::vector<LogLine> out;
    for (std::string_view line : split_lines(text)) {
        if (auto l = parse_logcat_line(line)) out.push_back(std::move(*l));
    }
    return out;
}

std::vector<int> pids_from_log(const std::vector<LogLine>& lines, std::string_view package) {
    std::vector<int> pids;
    if (package.empty()) return pids;
    auto add = [&](int pid) {
        if (pid > 0 && std::find(pids.begin(), pids.end(), pid) == pids.end()) pids.push_back(pid);
    };
    for (const LogLine& l : lines) {
        const std::string_view m = l.message;
        if (l.tag == "ActivityManager" && m.rfind("Start proc ", 0) == 0) {
            // "Start proc 12345:com.pkg/u0a123 for ..."
            std::string_view rest = m.substr(11);
            const size_t colon = rest.find(':');
            if (colon != std::string_view::npos && rest.substr(colon + 1).rfind(package, 0) == 0) {
                if (auto pid = parse_int(rest.substr(0, colon))) add(static_cast<int>(*pid));
            }
        } else if (l.tag == "libc" && contains(m, "Fatal signal") && contains(m, package)) {
            if (auto pid = int_after(m, ", pid ")) add(*pid);
        } else if (is_crash_dump_tag(l.tag) && contains(m, ">>> ") && contains(m, package)) {
            if (auto pid = int_after(m, "pid")) add(*pid);
        } else if (l.tag == "AndroidRuntime" && m.rfind("Process: ", 0) == 0 && contains(m, package)) {
            if (auto pid = int_after(m, "PID")) add(*pid);
        }
    }
    return pids;
}

std::vector<Incident> extract_incidents(const std::vector<LogLine>& lines, std::string_view package,
                                        const std::vector<int>& pids) {
    std::vector<Incident> out;
    std::map<int, size_t> native_by_pid;
    std::map<std::string, size_t> dedupe;
    const auto has_pid = [&](int pid) { return std::find(pids.begin(), pids.end(), pid) != pids.end(); };

    auto add_repeated = [&](const LogLine& l, const char* kind) {
        const std::string key = std::string(kind) + "|" + std::string(utf8_prefix(l.message, 200));
        auto it = dedupe.find(key);
        if (it != dedupe.end()) {
            ++out[it->second].count;
            return;
        }
        Incident inc;
        inc.kind = kind;
        inc.time = l.time;
        inc.pid = l.pid;
        inc.headline = std::string(utf8_prefix(l.message, 400));
        inc.details.push_back(l.tag);
        dedupe[key] = out.size();
        out.push_back(std::move(inc));
    };

    for (size_t i = 0; i < lines.size(); ++i) {
        const LogLine& l = lines[i];
        const std::string_view m = l.message;
        if (l.tag == "libc" && contains(m, "Fatal signal")) {
            // "Fatal signal 11 (SIGSEGV), code 1 (SEGV_MAPERR), fault addr 0x0 in tid 1250 (UnityMain), pid 1234 (com.pkg)"
            Incident inc;
            inc.kind = "native_crash";
            inc.time = l.time;
            inc.pid = int_after(m, ", pid ").value_or(l.pid);
            const size_t pid_at = m.find(", pid ");
            if (pid_at != std::string_view::npos) inc.process = between(m.substr(pid_at), "(", ")");
            inc.headline = std::string(m);
            native_by_pid[inc.pid] = out.size();
            out.push_back(std::move(inc));
        } else if (is_crash_dump_tag(l.tag) && m.rfind("*** *** ***", 0) == 0) {
            int crash_pid = -1;
            std::string process, signal_line, abort_msg;
            std::vector<std::string> frames;
            size_t j = i + 1;
            bool in_backtrace = false;
            for (; j < lines.size(); ++j) {
                const LogLine& d = lines[j];
                if (!is_crash_dump_tag(d.tag) || d.pid != l.pid) break;
                const std::string_view dm = trim(d.message);
                if (dm.rfind("*** *** ***", 0) == 0) break;
                if (dm.rfind("pid:", 0) == 0) {
                    crash_pid = int_after(dm, "pid").value_or(-1);
                    process = between(dm, ">>> ", " <<<");
                } else if (dm.rfind("signal ", 0) == 0) {
                    signal_line = std::string(dm);
                } else if (dm.rfind("Abort message:", 0) == 0) {
                    abort_msg = std::string(dm);
                } else if (dm == "backtrace:") {
                    in_backtrace = true;
                } else if (in_backtrace && dm.rfind("#", 0) == 0) {
                    if (frames.size() < 16) frames.emplace_back(dm);
                } else if (in_backtrace && !dm.empty()) {
                    in_backtrace = false;
                }
            }
            i = j - 1;
            std::vector<std::string> details;
            if (!signal_line.empty()) details.push_back(signal_line);
            if (!abort_msg.empty()) details.push_back(abort_msg);
            for (auto& f : frames) details.push_back(std::move(f));
            auto it = native_by_pid.find(crash_pid);
            if (it != native_by_pid.end()) {
                Incident& inc = out[it->second];
                if (inc.process.empty()) inc.process = process;
                for (auto& d : details) inc.details.push_back(std::move(d));
            } else {
                Incident inc;
                inc.kind = "native_crash";
                inc.time = l.time;
                inc.pid = crash_pid;
                inc.process = process;
                inc.headline = signal_line.empty() ? "native crash (tombstone)" : signal_line;
                if (!abort_msg.empty()) inc.headline += " - " + abort_msg;
                inc.details = std::move(details);
                native_by_pid[crash_pid] = out.size();
                out.push_back(std::move(inc));
            }
        } else if (l.tag == "AndroidRuntime" && m.rfind("FATAL EXCEPTION", 0) == 0) {
            Incident inc;
            inc.kind = "java_crash";
            inc.time = l.time;
            inc.pid = l.pid;
            size_t j = i + 1;
            for (; j < lines.size(); ++j) {
                const LogLine& d = lines[j];
                if (d.tag != "AndroidRuntime" || d.pid != l.pid) break;
                const std::string_view dm = d.message;
                if (dm.rfind("FATAL EXCEPTION", 0) == 0) break;
                if (dm.rfind("Process: ", 0) == 0) {
                    const size_t comma = dm.find(',');
                    inc.process = std::string(trim(dm.substr(9, comma == std::string_view::npos ? dm.npos : comma - 9)));
                    inc.pid = int_after(dm, "PID").value_or(inc.pid);
                    continue;
                }
                if (inc.headline.empty()) {
                    inc.headline = std::string(dm);
                } else if (inc.details.size() < 20) {
                    inc.details.emplace_back(trim(dm));
                }
            }
            i = j - 1;
            if (inc.headline.empty()) inc.headline = std::string(m);
            out.push_back(std::move(inc));
        } else if (l.tag == "ActivityManager" && m.rfind("ANR in ", 0) == 0) {
            Incident inc;
            inc.kind = "anr";
            inc.time = l.time;
            std::string_view proc_name = m.substr(7);
            proc_name = proc_name.substr(0, proc_name.find_first_of(" ("));
            inc.process = std::string(proc_name);
            inc.headline = std::string(m);
            size_t j = i + 1;
            for (; j < lines.size() && inc.details.size() < 10; ++j) {
                const LogLine& d = lines[j];
                if (d.tag != "ActivityManager" || d.pid != l.pid) break;
                const std::string_view dm = trim(d.message);
                if (dm.rfind("ANR in ", 0) == 0) break;
                if (dm.rfind("PID:", 0) == 0) inc.pid = int_after(dm, "PID").value_or(-1);
                if (dm.rfind("Reason:", 0) == 0) inc.headline += " - " + std::string(dm);
                inc.details.emplace_back(dm);
            }
            i = j - 1;
            out.push_back(std::move(inc));
        } else if (is_gpu_fault(l)) {
            add_repeated(l, "gpu_fault");
        } else if (is_vulkan_error(l)) {
            add_repeated(l, "vulkan_error");
        } else if (is_gles_error(l)) {
            add_repeated(l, "gles_error");
        } else if (is_lmk(l)) {
            Incident inc;
            inc.kind = "low_memory_kill";
            inc.time = l.time;
            inc.pid = l.pid;
            inc.process = between(m, "'", "'");
            inc.headline = std::string(m);
            out.push_back(std::move(inc));
        }
    }

    if (package.empty()) return out;
    std::vector<Incident> filtered;
    for (Incident& inc : out) {
        bool keep = false;
        if (inc.kind == "native_crash" || inc.kind == "java_crash" || inc.kind == "anr") {
            keep = contains(inc.process, package) || has_pid(inc.pid) || contains(inc.headline, package);
        } else if (inc.kind == "low_memory_kill") {
            keep = contains(inc.headline, package);
        } else {
            keep = has_pid(inc.pid) || contains(inc.headline, package);
        }
        if (keep) filtered.push_back(std::move(inc));
    }
    return filtered;
}

json::Value incident_json(const Incident& inc) {
    json::Value v = json::obj({{"kind", inc.kind}, {"time", inc.time}, {"pid", inc.pid}});
    if (!inc.process.empty()) v.set("process", inc.process);
    v.set("headline", inc.headline);
    if (inc.count > 1) v.set("count", inc.count);
    if (!inc.details.empty()) {
        json::Value d = json::Value::array();
        for (const std::string& s : inc.details) d.push_back(s);
        v.set("details", std::move(d));
    }
    return v;
}

json::Value logcat_inspect(const DeviceShell& sh, const LogcatOptions& opt) {
    if (!sh.has_android()) {
        return json::obj({{"error", "no Android device: run on the device, or use --privilege adb"}});
    }
    const int want = std::clamp(opt.lines, 1, 5000);
    const bool filtering = !opt.package.empty() || !opt.tag.empty() || opt.errors_only || opt.min_priority != 'V';
    const int fetch = filtering ? std::clamp(want * 10, 3000, 30000) : want;
    proc::Options popt;
    popt.timeout_ms = 30000;
    popt.merge_stderr = false;
    popt.max_output = 64u << 20;
    proc::Result r = sh.run("logcat -d -v threadtime -b main,system,crash -t " + std::to_string(fetch), popt);
    if (!r.ok() && r.out.empty()) {
        return json::obj({{"error", "logcat failed: " + r.describe() + " " + std::string(trim(r.err))}});
    }
    const std::vector<LogLine> lines = parse_logcat(r.out);

    std::vector<int> pids;
    if (!opt.package.empty()) {
        proc::Options qopt;
        qopt.timeout_ms = 10000;
        qopt.merge_stderr = false;
        proc::Result pr = sh.run("pidof " + shell_quote(opt.package), qopt);
        for (std::string_view tok : split_ws(pr.out)) {
            if (auto pid = parse_int(tok)) pids.push_back(static_cast<int>(*pid));
        }
        for (int pid : pids_from_log(lines, opt.package)) {
            if (std::find(pids.begin(), pids.end(), pid) == pids.end()) pids.push_back(pid);
        }
    }

    const int min_rank = opt.errors_only ? priority_rank('E') : priority_rank(opt.min_priority);
    std::vector<const LogLine*> matched;
    std::map<char, int> counts;
    for (const LogLine& l : lines) {
        if (!opt.package.empty() && std::find(pids.begin(), pids.end(), l.pid) == pids.end() &&
            !contains(l.message, opt.package)) {
            continue;
        }
        if (!opt.tag.empty() && !iequals(l.tag, opt.tag)) continue;
        if (priority_rank(l.priority) < min_rank) continue;
        matched.push_back(&l);
        ++counts[l.priority];
    }

    json::Value out = json::Value::object();
    if (!opt.package.empty()) {
        out.set("package", opt.package);
        json::Value pj = json::Value::array();
        for (int pid : pids) pj.push_back(pid);
        out.set("pids", std::move(pj));
    }
    out.set("lines_scanned", static_cast<int64_t>(lines.size()));
    out.set("lines_matched", static_cast<int64_t>(matched.size()));
    json::Value cj = json::Value::object();
    for (const auto& [p, n] : counts) cj.set(std::string(1, p), n);
    out.set("counts", std::move(cj));
    json::Value inc = json::Value::array();
    for (const Incident& i : extract_incidents(lines, opt.package, pids)) inc.push_back(incident_json(i));
    out.set("incidents", std::move(inc));
    json::Value lj = json::Value::array();
    const size_t start = matched.size() > static_cast<size_t>(want) ? matched.size() - static_cast<size_t>(want) : 0;
    for (size_t i = start; i < matched.size(); ++i) lj.push_back(matched[i]->raw);
    out.set("lines", std::move(lj));
    if (sh.mode() == Privilege::Direct && running_on_android() && ::getuid() >= 10000) {
        out.set("note", "running as an app uid: logcat only shows this app's own logs; use --privilege rish or su");
    }
    return out;
}

std::string format_logcat(const json::Value& r) {
    if (r.contains("error")) return term::red("error: ") + r.get("error").as_string() + "\n";
    std::string out;
    for (const json::Value& line : r.get("lines").as_array()) {
        const std::string& s = line.as_string();
        auto parsed = parse_logcat_line(s);
        const char p = parsed ? parsed->priority : '?';
        if (p == 'E' || p == 'F') {
            out += term::red(s);
        } else if (p == 'W') {
            out += term::yellow(s);
        } else if (p == 'V' || p == 'D') {
            out += term::dim(s);
        } else {
            out += s;
        }
        out += "\n";
    }
    const json::Value& incidents = r.get("incidents");
    out += term::bold(strf("Scanned %lld lines, %lld matched", static_cast<long long>(r.get("lines_scanned").as_int()),
                           static_cast<long long>(r.get("lines_matched").as_int())));
    std::string counts;
    for (const json::Member& m : r.get("counts").as_object()) {
        counts += strf(" %s=%lld", m.key.c_str(), static_cast<long long>(m.value.as_int()));
    }
    out += term::dim(counts) + "\n";
    if (incidents.empty()) {
        out += term::green("No crashes, ANRs or graphics errors found") + "\n";
    } else {
        out += term::bold(strf("%zu incident(s)", incidents.size())) + "\n";
        for (const json::Value& i : incidents.as_array()) {
            std::string head = strf("[%s] %s", i.get("kind").as_string().c_str(), i.get("time").as_string().c_str());
            if (i.contains("process")) head += " " + i.get("process").as_string();
            if (i.contains("count")) head += strf(" (x%lld)", static_cast<long long>(i.get("count").as_int()));
            out += term::red(head) + "\n    " + i.get("headline").as_string() + "\n";
            const auto& details = i.get("details").as_array();
            for (size_t k = 0; k < details.size() && k < 12; ++k) out += term::dim("    " + details[k].as_string()) + "\n";
        }
    }
    if (r.contains("note")) out += term::yellow("note: " + r.get("note").as_string()) + "\n";
    return out;
}

}  // namespace sledge::tools
