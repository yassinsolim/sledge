#include "tools/device_probe.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <set>

#include <sys/statvfs.h>
#include <sys/utsname.h>
#include <unistd.h>

#include "core/term.hpp"
#include "core/util.hpp"
#include "tools/gpu_info.hpp"
#include "tools/thermal_watch.hpp"

namespace sledge::tools {

namespace {

proc::Options quick_options(int timeout_ms = 15000) {
    proc::Options o;
    o.timeout_ms = timeout_ms;
    o.merge_stderr = false;
    return o;
}

json::Value str_or_null(const std::string& s) { return s.empty() ? json::Value() : json::Value(s); }

std::string first_line(std::string_view s) {
    const auto lines = split_lines(s);
    return lines.empty() ? std::string() : std::string(trim(lines[0]));
}

std::optional<int64_t> int_after(std::string_view s, std::string_view key) {
    const size_t at = s.find(key);
    if (at == std::string_view::npos) return std::nullopt;
    size_t i = at + key.size();
    size_t j = i;
    while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == '-')) ++j;
    return parse_int(s.substr(i, j - i));
}

std::string token_after(std::string_view s, std::string_view key) {
    const size_t at = s.find(key);
    if (at == std::string_view::npos) return {};
    std::string_view rest = s.substr(at + key.size());
    const size_t end = rest.find_first_of(" ,}");
    return std::string(rest.substr(0, end));
}

json::Value props_section(const DeviceShell& sh) {
    auto p = [&](const char* name) { return sh.getprop(name); };
    json::Value d = json::Value::object();
    d.set("manufacturer", str_or_null(p("ro.product.manufacturer")));
    d.set("brand", str_or_null(p("ro.product.brand")));
    d.set("model", str_or_null(p("ro.product.model")));
    d.set("device", str_or_null(p("ro.product.device")));
    d.set("soc_manufacturer", str_or_null(p("ro.soc.manufacturer")));
    d.set("soc_model", str_or_null(p("ro.soc.model")));
    d.set("platform", str_or_null(p("ro.board.platform")));
    d.set("hardware", str_or_null(p("ro.hardware")));
    d.set("android", str_or_null(p("ro.build.version.release")));
    const std::string sdk = p("ro.build.version.sdk");
    d.set("sdk", parse_int(sdk) ? json::Value(*parse_int(sdk)) : json::Value());
    d.set("security_patch", str_or_null(p("ro.build.version.security_patch")));
    d.set("build", str_or_null(p("ro.build.display.id")));
    d.set("build_type", str_or_null(p("ro.build.type")));
    d.set("fingerprint", str_or_null(p("ro.build.fingerprint")));
    d.set("abi", str_or_null(p("ro.product.cpu.abi")));
    d.set("vulkan_hal", str_or_null(p("ro.hardware.vulkan")));
    d.set("egl_hal", str_or_null(p("ro.hardware.egl")));
    const std::string gles = decode_gles_version(p("ro.opengles.version"));
    d.set("opengles", str_or_null(gles));
    const std::string updatable = p("ro.gfx.driver.0");
    if (!updatable.empty()) d.set("updatable_gfx_driver", updatable);
    const std::string traced = p("persist.traced.enable");
    d.set("perfetto_traced_enabled", traced.empty() ? json::Value() : json::Value(traced == "1"));
    d.set("debuggable", p("ro.debuggable") == "1");
    return d;
}

json::Value kernel_section(const DeviceShell& sh) {
    if (sh.remote()) {
        proc::Result r = sh.run("uname -srvm", quick_options());
        return json::obj({{"uname", first_line(r.out)}});
    }
    utsname u{};
    ::uname(&u);
    return json::obj({{"sysname", std::string(u.sysname)},
                      {"release", std::string(u.release)},
                      {"version", std::string(u.version)},
                      {"machine", std::string(u.machine)}});
}

json::Value cpu_features(std::string_view cpuinfo) {
    std::set<std::string> features;
    for (std::string_view line : split_lines(cpuinfo)) {
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos || trim(line.substr(0, colon)) != "Features") continue;
        for (std::string_view f : split_ws(line.substr(colon + 1))) features.emplace(f);
        break;
    }
    json::Value out = json::Value::object();
    const std::pair<const char*, const char*> notable[] = {
        {"dotprod", "asimddp"}, {"fp16", "fphp"},  {"fp16_simd", "asimdhp"}, {"i8mm", "i8mm"},
        {"bf16", "bf16"},       {"sve", "sve"},    {"sve2", "sve2"},         {"atomics", "atomics"},
    };
    for (const auto& [name, flag] : notable) out.set(name, features.count(flag) > 0);
    return out;
}

// Collapses runs of whitespace (including newlines) for one-line display.
std::string one_line(std::string_view s) {
    std::string out;
    for (std::string_view tok : split_ws(s)) {
        if (!out.empty()) out.push_back(' ');
        out.append(tok);
    }
    return out;
}

// "Enforcing" or "Permissive", or null when this user may not ask: getenforce
// is denied to the shell user on some builds (the AYN Thor among them).
json::Value selinux_mode(const DeviceShell& sh) {
    if (auto v = sh.read_file("/sys/fs/selinux/enforce")) {
        const std::string_view t = trim(*v);
        if (t == "1") return "Enforcing";
        if (t == "0") return "Permissive";
    }
    proc::Options opt = quick_options();
    opt.merge_stderr = false;
    const proc::Result r = sh.run("getenforce", opt);
    const std::string mode(trim(first_line(r.out)));
    if (r.ok() && (mode == "Enforcing" || mode == "Permissive" || mode == "Disabled")) return mode;
    return json::Value();
}

json::Value cpu_section(const DeviceShell& sh, const ThermalTopology& topo) {
    std::vector<std::string> paths = {"/proc/cpuinfo"};
    for (const CpuPolicy& p : topo.policies) {
        for (const char* leaf : {"scaling_cur_freq", "scaling_max_freq", "scaling_governor"}) {
            paths.push_back(strf("/sys/devices/system/cpu/cpufreq/policy%d/%s", p.id, leaf));
        }
    }
    const auto files = sh.read_files(paths);
    auto get = [&](int id, const char* leaf) -> std::string {
        auto it = files.find(strf("/sys/devices/system/cpu/cpufreq/policy%d/%s", id, leaf));
        return it == files.end() ? std::string() : std::string(trim(it->second));
    };
    json::Value clusters = json::Value::array();
    int cores = 0;
    for (const CpuPolicy& p : topo.policies) {
        cores += static_cast<int>(p.cpus.size());
        const auto cur = parse_int(get(p.id, "scaling_cur_freq"));
        const auto cap = parse_int(get(p.id, "scaling_max_freq"));
        clusters.push_back(json::obj({
            {"policy", p.id},
            {"cpus", format_cpu_list(p.cpus)},
            {"cores", p.label},
            {"min_mhz", p.hw_min_khz > 0 ? json::Value(p.hw_min_khz / 1000) : json::Value()},
            {"max_mhz", p.hw_max_khz > 0 ? json::Value(p.hw_max_khz / 1000) : json::Value()},
            {"cur_mhz", cur ? json::Value(*cur / 1000) : json::Value()},
            {"cap_mhz", cap ? json::Value(*cap / 1000) : json::Value()},
            {"governor", str_or_null(get(p.id, "scaling_governor"))},
            {"capped", cap && p.hw_max_khz > 0 && *cap < p.hw_max_khz},
        }));
    }
    auto it = files.find("/proc/cpuinfo");
    const std::string cpuinfo = it == files.end() ? std::string() : it->second;
    if (cores == 0) cores = static_cast<int>(parse_cpuinfo_cores(cpuinfo).size());
    if (cores == 0 && !sh.remote()) cores = static_cast<int>(::sysconf(_SC_NPROCESSORS_CONF));
    return json::obj({{"cores", cores}, {"clusters", std::move(clusters)}, {"features", cpu_features(cpuinfo)}});
}

json::Value gpu_section(const DeviceShell& sh, const ThermalTopology& topo, const ThermalSample& sample, bool gpu_api) {
    json::Value g = json::Value::object();
    if (topo.has_kgsl) {
        const auto files = sh.read_files({"/sys/class/kgsl/kgsl-3d0/devfreq/governor",
                                          "/sys/class/kgsl/kgsl-3d0/gpu_available_frequencies"});
        g.set("model", str_or_null(topo.gpu_model));
        g.set("hw_max_mhz", topo.gpu_hw_max_hz > 0 ? json::Value(topo.gpu_hw_max_hz / 1000000) : json::Value());
        g.set("cur_mhz", sample.gpu.cur_hz > 0 ? json::Value(sample.gpu.cur_hz / 1000000) : json::Value());
        g.set("cap_mhz", sample.gpu.max_hz > 0 ? json::Value(sample.gpu.max_hz / 1000000) : json::Value());
        g.set("busy_pct", sample.gpu.busy_pct >= 0 ? json::Value(sample.gpu.busy_pct) : json::Value());
        g.set("thermal_pwrlevel", sample.gpu.thermal_pwrlevel >= 0 ? json::Value(sample.gpu.thermal_pwrlevel) : json::Value());
        auto gov = files.find("/sys/class/kgsl/kgsl-3d0/devfreq/governor");
        g.set("governor", gov == files.end() ? json::Value() : json::Value(std::string(trim(gov->second))));
        auto freqs = files.find("/sys/class/kgsl/kgsl-3d0/gpu_available_frequencies");
        if (freqs != files.end()) {
            json::Value list = json::Value::array();
            std::vector<int64_t> mhz;
            for (std::string_view tok : split_ws(freqs->second)) {
                if (auto v = parse_int(tok)) mhz.push_back(*v / 1000000);
            }
            std::sort(mhz.begin(), mhz.end());
            for (int64_t v : mhz) list.push_back(v);
            g.set("available_mhz", std::move(list));
        }
    }
    if (sh.has_android()) {
        proc::Result r = sh.run("dumpsys SurfaceFlinger | grep -m 1 'GLES:'", quick_options());
        std::string gles = first_line(r.out);
        if (gles.rfind("GLES:", 0) == 0) gles = std::string(trim(std::string_view(gles).substr(5)));
        g.set("gles", str_or_null(gles));
    }
    if (gpu_api) {
        if (sh.remote()) {
            g.set("driver_apis", json::obj({{"note", "OpenCL/Vulkan queries run on-device only (not over adb)"}}));
        } else {
            json::Value apis = probe_gpu_apis_isolated();
            g.set("opencl", apis.get("opencl"));
            g.set("vulkan", apis.get("vulkan"));
            if (apis.contains("error")) g.set("driver_api_error", apis.get("error"));
        }
    }
    return g;
}

json::Value storage_section(const DeviceShell& sh) {
    json::Value s = json::Value::object();
    if (sh.remote()) {
        proc::Result r = sh.run("df -k /data | tail -n 1", quick_options());
        const auto tok = split_ws(r.out);
        if (tok.size() >= 4) {
            const auto total = parse_int(tok[1]);
            const auto avail = parse_int(tok[3]);
            if (total) s.set("data_total_gb", std::round(static_cast<double>(*total) / 1048576.0 * 10) / 10);
            if (avail) s.set("data_free_gb", std::round(static_cast<double>(*avail) / 1048576.0 * 10) / 10);
        }
    } else {
        struct statvfs vfs {};
        const char* path = running_on_android() ? "/data" : "/";
        if (::statvfs(path, &vfs) == 0 || ::statvfs(home_dir().c_str(), &vfs) == 0) {
            const double total = static_cast<double>(vfs.f_blocks) * static_cast<double>(vfs.f_frsize);
            const double avail = static_cast<double>(vfs.f_bavail) * static_cast<double>(vfs.f_frsize);
            s.set("data_total_gb", std::round(total / (1u << 30) * 10) / 10);
            s.set("data_free_gb", std::round(avail / (1u << 30) * 10) / 10);
        }
    }
    if (!sh.has_android()) return s;
    for (const std::string& name : sh.list_dir("/sys/devices/platform/soc")) {
        if (name.size() < 6 || name.compare(name.size() - 6, 6, ".ufshc") != 0) continue;
        const std::string base = "/sys/devices/platform/soc/" + name;
        const auto files = sh.read_files({base + "/device_descriptor/specification_version",
                                          base + "/string_descriptors/manufacturer_name",
                                          base + "/string_descriptors/product_name"});
        auto get = [&](const std::string& path) {
            auto it = files.find(path);
            return it == files.end() ? std::string() : std::string(trim(it->second));
        };
        if (auto spec = parse_hex(get(base + "/device_descriptor/specification_version"))) {
            s.set("ufs_version", strf("UFS %llu.%llu", static_cast<unsigned long long>((*spec >> 8) & 0xFF),
                                      static_cast<unsigned long long>((*spec >> 4) & 0xF)));
        }
        const std::string vendor = get(base + "/string_descriptors/manufacturer_name");
        const std::string product = get(base + "/string_descriptors/product_name");
        if (!vendor.empty() || !product.empty()) s.set("ufs_device", std::string(trim(vendor + " " + product)));
        break;
    }
    return s;
}

json::Value battery_section(const DeviceShell& sh) {
    const std::string base = "/sys/class/power_supply/battery/";
    std::vector<std::string> leaves = {"capacity", "status", "temp", "voltage_now", "current_now", "health", "cycle_count"};
    std::vector<std::string> paths;
    for (const std::string& l : leaves) paths.push_back(base + l);
    const auto files = sh.read_files(paths);
    auto get = [&](const std::string& leaf) {
        auto it = files.find(base + leaf);
        return it == files.end() ? std::string() : std::string(trim(it->second));
    };
    json::Value b = json::Value::object();
    if (auto v = parse_int(get("capacity"))) b.set("level_pct", *v);
    if (!get("status").empty()) b.set("status", get("status"));
    if (auto v = parse_int(get("temp"))) b.set("temp_c", static_cast<double>(*v) / 10.0);
    if (auto v = parse_int(get("voltage_now"))) b.set("voltage_mv", *v / 1000);
    if (auto v = parse_int(get("current_now"))) b.set("current_ma", *v / 1000);
    if (!get("health").empty()) b.set("health", get("health"));
    if (auto v = parse_int(get("cycle_count"))) b.set("cycle_count", *v);
    if (!b.empty() || !sh.has_android()) return b;

    // sysfs hidden from this uid: ask the battery service.
    proc::Result r = sh.run("dumpsys battery", quick_options());
    for (std::string_view line : split_lines(r.out)) {
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) continue;
        const std::string_view key = trim(line.substr(0, colon));
        const std::string_view value = trim(line.substr(colon + 1));
        if (key == "level") {
            if (auto v = parse_int(value)) b.set("level_pct", *v);
        } else if (key == "temperature") {
            if (auto v = parse_int(value)) b.set("temp_c", static_cast<double>(*v) / 10.0);
        } else if (key == "voltage") {
            if (auto v = parse_int(value)) b.set("voltage_mv", *v);
        } else if (key == "status") {
            static const char* kStatus[] = {"Unknown", "Unknown", "Charging", "Discharging", "Not charging", "Full"};
            if (auto v = parse_int(value); v && *v >= 0 && *v <= 5) b.set("status", kStatus[*v]);
        } else if (key == "AC powered" || key == "USB powered" || key == "Wireless powered") {
            if (value == "true") b.set("plugged", std::string(key.substr(0, key.find(' '))));
        }
    }
    return b;
}

json::Value privilege_section(const DeviceShell& sh) {
    const bool termux = running_in_termux();
    const int process_uid = sh.remote() ? -1 : static_cast<int>(::getuid());
    const int effective = sh.effective_uid();
    json::Value p = json::obj({{"mode", privilege_name(sh.mode())}});
    if (process_uid >= 0) {
        p.set("process_uid", process_uid);
        p.set("process_identity", identity_name(process_uid, termux, false));
    }
    p.set("effective_uid", effective);
    p.set("effective_identity", identity_name(effective, termux && sh.mode() == Privilege::Direct,
                                              sh.mode() == Privilege::Rish));
    p.set("termux", termux);
    if (!sh.remote()) {
        p.set("rish_available", !which(sh.config().rish_path).empty());
        p.set("su_available", !which(sh.config().su_path).empty());
    }
    if (sh.has_android()) {
        p.set("selinux", selinux_mode(sh));
    }
    const bool full = effective == 0 || effective == 2000;
    p.set("can_profile", full);
    if (!full && sh.has_android()) {
        p.set("hint", "dumpsys, perfetto and full logcat need shell privileges: set up Shizuku and use --privilege rish");
    }
    return p;
}

}  // namespace

std::string decode_gles_version(std::string_view prop) {
    auto v = parse_int(prop);
    if (!v || *v <= 0) return {};
    return strf("%lld.%lld", static_cast<long long>(*v >> 16), static_cast<long long>(*v & 0xFFFF));
}

std::string identity_name(int uid, bool termux, bool via_rish) {
    if (uid == 0) return "root";
    if (uid == 2000) return via_rish ? "shizuku (shell uid)" : "shell";
    if (uid >= 10000) return termux ? "termux (app uid)" : "app";
    if (uid < 0) return "unknown";
    return "system (uid " + std::to_string(uid) + ")";
}

json::Value parse_meminfo(std::string_view text) {
    std::map<std::string, int64_t> kb;
    for (std::string_view line : split_lines(text)) {
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) continue;
        const auto tok = split_ws(line.substr(colon + 1));
        if (tok.empty()) continue;
        if (auto v = parse_int(tok[0])) kb[std::string(trim(line.substr(0, colon)))] = *v;
    }
    json::Value out = json::Value::object();
    auto mb = [&](const char* key, const char* name) {
        auto it = kb.find(key);
        if (it != kb.end()) out.set(name, it->second / 1024);
    };
    mb("MemTotal", "total_mb");
    mb("MemAvailable", "available_mb");
    mb("MemFree", "free_mb");
    mb("Cached", "cached_mb");
    mb("SwapTotal", "swap_total_mb");
    mb("SwapFree", "swap_free_mb");
    auto total = kb.find("MemTotal");
    auto avail = kb.find("MemAvailable");
    if (total != kb.end() && avail != kb.end() && total->second > 0) {
        out.set("used_pct", std::round(1000.0 * static_cast<double>(total->second - avail->second) /
                                       static_cast<double>(total->second)) / 10.0);
    }
    return out;
}

json::Value parse_display_info(std::string_view text) {
    json::Value displays = json::Value::array();
    std::set<int64_t> seen;
    for (std::string_view line : split_lines(text)) {
        const size_t at = line.find("DisplayInfo{\"");
        if (at == std::string_view::npos) continue;
        const std::string_view info = line.substr(at + 13);
        const size_t name_end = info.find('"');
        if (name_end == std::string_view::npos) continue;
        auto id = int_after(info, "displayId ");
        if (!id || seen.count(*id)) continue;
        seen.insert(*id);
        json::Value d = json::obj({{"id", *id}, {"name", std::string(info.substr(0, name_end))}});
        const size_t real = info.find("real ");
        if (real != std::string_view::npos) {
            const auto tok = split_ws(info.substr(real + 5, 32));
            if (tok.size() >= 3 && tok[1] == "x") {
                auto w = parse_int(tok[0]);
                std::string_view hs = tok[2];
                if (!hs.empty() && hs.back() == ',') hs.remove_suffix(1);
                auto h = parse_int(hs);
                if (w && h) d.set("width", *w).set("height", *h);
            }
        }
        // Active mode's refresh rate: "mode 1," then "{id=1, ... fps=120.00001".
        double fps = 0;
        if (auto mode = int_after(info, ", mode ")) {
            const std::string key = "{id=" + std::to_string(*mode) + ",";
            const size_t m = info.find(key);
            if (m != std::string_view::npos) {
                const std::string f = token_after(info.substr(m), "fps=");
                fps = parse_double(f).value_or(0);
            }
        }
        if (fps <= 0) fps = parse_double(token_after(info, "renderFrameRate ")).value_or(0);
        if (fps <= 0) fps = parse_double(token_after(info, "fps=")).value_or(0);
        if (fps > 0) d.set("refresh_hz", std::round(fps * 10) / 10);
        if (auto density = int_after(info, "density ")) d.set("density_dpi", *density);
        const std::string type = token_after(info, ", type ");
        if (!type.empty()) d.set("type", type);
        const std::string state = token_after(info, ", state ");
        if (!state.empty()) d.set("state", state);
        displays.push_back(std::move(d));
    }
    return displays;
}

json::Value probe_device(const DeviceShell& sh, const ProbeOptions& opt) {
    json::Value out = json::Value::object();
    out.set("sledge_version", SLEDGE_VERSION);
    out.set("android", sh.has_android());
    if (!sh.has_android()) {
        out.set("note", "not running on Android; run on the device (adb shell / Termux) or use --privilege adb");
    }
    if (sh.has_android()) out.set("device", props_section(sh));
    out.set("kernel", kernel_section(sh));
    out.set("privilege", privilege_section(sh));

    const ThermalTopology topo = discover_topology(sh);
    const ThermalSample sample = take_sample(sh, topo, 0);
    out.set("cpu", cpu_section(sh, topo));
    out.set("gpu", gpu_section(sh, topo, sample, opt.gpu_api));
    auto meminfo = sh.read_file("/proc/meminfo");
    out.set("memory", meminfo ? parse_meminfo(*meminfo) : json::Value());
    out.set("storage", storage_section(sh));
    if (sh.has_android()) {
        out.set("battery", battery_section(sh));
        json::Value thermal = snapshot_json(sample, topo);
        thermal.set("zones_tracked", static_cast<int64_t>(topo.zones.size()));
        out.set("thermal", std::move(thermal));
        proc::Result r = sh.run("dumpsys display", quick_options(20000));
        out.set("displays", parse_display_info(r.out));
    }
    return out;
}

std::string device_summary(const DeviceShell& sh) {
    if (!sh.has_android()) {
        utsname u{};
        ::uname(&u);
        return strf("%s %s host (no Android device attached)", u.sysname, u.machine);
    }
    const std::string model(trim(sh.getprop("ro.product.manufacturer") + " " + sh.getprop("ro.product.model")));
    std::string soc = sh.getprop("ro.soc.model");
    if (soc.empty()) soc = sh.getprop("ro.board.platform");
    const std::string release = sh.getprop("ro.build.version.release");
    std::string out = model.empty() ? std::string("Android device") : model;
    if (!soc.empty()) out += ", " + soc;
    if (!release.empty()) out += ", Android " + release;
    return out;
}

std::string format_probe(const json::Value& p) {
    std::string out;
    auto row = [&](const char* label, const std::string& value) {
        out += term::bold(strf("%-10s", label)) + value + "\n";
    };
    const json::Value& d = p.get("device");
    if (d.is_object()) {
        std::string title(trim(d.get("manufacturer").as_string() + " " + d.get("model").as_string()));
        if (!d.get("device").as_string().empty()) title += " (" + d.get("device").as_string() + ")";
        std::string soc = d.get("soc_manufacturer").as_string();
        if (!d.get("soc_model").as_string().empty()) soc += " " + d.get("soc_model").as_string();
        if (!d.get("platform").as_string().empty()) soc += " [" + d.get("platform").as_string() + "]";
        out += term::bold(title) + "  " + std::string(trim(soc)) + "\n";
        row("Android", strf("%s (SDK %lld), build %s, patch %s", d.get("android").as_string().c_str(),
                            static_cast<long long>(d.get("sdk").as_int()), d.get("build").as_string().c_str(),
                            d.get("security_patch").as_string().c_str()));
    } else if (p.contains("note")) {
        out += term::yellow(p.get("note").as_string()) + "\n";
    }
    const json::Value& k = p.get("kernel");
    row("Kernel", k.contains("uname") ? k.get("uname").as_string()
                                      : k.get("release").as_string() + " " + k.get("machine").as_string());
    const json::Value& pr = p.get("privilege");
    std::string priv = strf("mode %s, commands run as %s", pr.get("mode").as_string().c_str(),
                            pr.get("effective_identity").as_string().c_str());
    if (pr.contains("selinux")) {
        priv += ", SELinux " + (pr.get("selinux").is_null() ? std::string("unknown") : pr.get("selinux").as_string());
    }
    if (pr.contains("rish_available")) priv += pr.get("rish_available").as_bool() ? ", rish found" : ", no rish";
    row("Privilege", priv);
    if (pr.contains("hint")) out += "          " + term::yellow(pr.get("hint").as_string()) + "\n";

    const json::Value& cpu = p.get("cpu");
    std::string cpus = strf("%lld cores", static_cast<long long>(cpu.get("cores").as_int()));
    for (const json::Value& c : cpu.get("clusters").as_array()) {
        const json::Value& lo = c.get("min_mhz");
        const json::Value& hi = c.get("max_mhz");
        std::string range = "? MHz";
        if (!hi.is_null()) {
            range = lo.is_null() ? strf("up to %lld MHz", static_cast<long long>(hi.as_int()))
                                 : strf("%lld-%lld MHz", static_cast<long long>(lo.as_int()),
                                        static_cast<long long>(hi.as_int()));
        }
        cpus += strf("\n          cpu%-5s %-32s %-15s now %s", c.get("cpus").as_string().c_str(),
                     c.get("cores").as_string().c_str(), range.c_str(),
                     c.get("cur_mhz").is_null() ? "?" : std::to_string(c.get("cur_mhz").as_int()).c_str());
        if (c.get("capped").as_bool()) cpus += term::yellow(strf("  capped at %lld", static_cast<long long>(c.get("cap_mhz").as_int())));
        if (!c.get("governor").is_null()) cpus += term::dim("  " + c.get("governor").as_string());
    }
    std::string feats;
    for (const json::Member& m : cpu.get("features").as_object()) {
        if (m.value.as_bool()) feats += " " + m.key;
    }
    if (!feats.empty()) cpus += "\n          features:" + feats;
    row("CPU", cpus);

    const json::Value& g = p.get("gpu");
    std::string gpu;
    if (!g.get("model").is_null()) {
        gpu += g.get("model").as_string() + strf("  max %lld MHz", static_cast<long long>(g.get("hw_max_mhz").as_int()));
        if (!g.get("cur_mhz").is_null()) gpu += strf(", now %lld MHz", static_cast<long long>(g.get("cur_mhz").as_int()));
        if (!g.get("busy_pct").is_null()) gpu += strf(", busy %lld%%", static_cast<long long>(g.get("busy_pct").as_int()));
    }
    if (!g.get("gles").is_null()) gpu += std::string(gpu.empty() ? "" : "\n          ") + "GLES: " + one_line(g.get("gles").as_string());
    for (const json::Value& v : g.get("vulkan").get("devices").as_array()) {
        gpu += (gpu.empty() ? "" : "\n          ") +
               strf("Vulkan %s: %s, driver %s", v.get("api_version").as_string().c_str(),
                    one_line(v.get("name").as_string()).c_str(), one_line(v.get("driver_version").as_string()).c_str());
        const std::string info = one_line(v.get("driver_info").as_string());
        if (!info.empty()) gpu += " (" + info + ")";
    }
    for (const json::Value& pl : g.get("opencl").get("platforms").as_array()) {
        for (const json::Value& dev : pl.get("devices").as_array()) {
            gpu += (gpu.empty() ? "" : "\n          ") +
                   strf("OpenCL: %s, %s, %lld CUs, %lld MiB max alloc", one_line(dev.get("name").as_string()).c_str(),
                        one_line(dev.get("version").as_string()).c_str(), static_cast<long long>(dev.get("compute_units").as_int()),
                        static_cast<long long>(dev.get("max_alloc_mb").as_int()));
        }
    }
    if (!gpu.empty()) row("GPU", gpu);

    const json::Value& m = p.get("memory");
    if (m.is_object()) {
        row("Memory", strf("%.1f GiB total, %.1f GiB available (%.1f%% used), swap %.1f/%.1f GiB free",
                           static_cast<double>(m.get("total_mb").as_int()) / 1024.0,
                           static_cast<double>(m.get("available_mb").as_int()) / 1024.0, m.get("used_pct").as_double(),
                           static_cast<double>(m.get("swap_free_mb").as_int()) / 1024.0,
                           static_cast<double>(m.get("swap_total_mb").as_int()) / 1024.0));
    }
    const json::Value& s = p.get("storage");
    if (s.contains("data_total_gb")) {
        std::string st = strf("%.1f GB free of %.1f GB", s.get("data_free_gb").as_double(), s.get("data_total_gb").as_double());
        if (s.contains("ufs_version")) st += "  " + s.get("ufs_version").as_string();
        if (s.contains("ufs_device")) st += " (" + s.get("ufs_device").as_string() + ")";
        row("Storage", st);
    }
    const json::Value& b = p.get("battery");
    if (b.is_object() && !b.empty()) {
        std::string bt = strf("%lld%%", static_cast<long long>(b.get("level_pct").as_int()));
        if (b.contains("status")) bt += " " + b.get("status").as_string();
        if (b.contains("temp_c")) bt += "  " + term::temp(b.get("temp_c").as_double());
        if (b.contains("voltage_mv")) bt += strf("  %.2f V", static_cast<double>(b.get("voltage_mv").as_int()) / 1000.0);
        if (b.contains("current_ma")) bt += strf("  %lld mA", static_cast<long long>(b.get("current_ma").as_int()));
        row("Battery", bt);
    }
    const json::Value& t = p.get("thermal");
    if (t.is_object()) {
        std::string th;
        for (const char* kname : {"cpu", "gpu", "skin", "battery"}) {
            const json::Value& v = t.get(std::string(kname) + "_c");
            if (!v.is_null()) th += strf("%s %s  ", kname, term::temp(v.as_double()).c_str());
        }
        if (t.get("throttled").as_bool()) th += term::yellow("clock caps active");
        row("Thermal", th);
    }
    std::string disp;
    for (const json::Value& dv : p.get("displays").as_array()) {
        if (!disp.empty()) disp += "\n          ";
        disp += strf("#%lld %s %lldx%lld @ %.0f Hz", static_cast<long long>(dv.get("id").as_int()),
                     dv.get("name").as_string().c_str(), static_cast<long long>(dv.get("width").as_int()),
                     static_cast<long long>(dv.get("height").as_int()), dv.get("refresh_hz").as_double());
        if (dv.contains("state")) disp += " " + dv.get("state").as_string();
    }
    if (!disp.empty()) row("Displays", disp);
    return out;
}

}  // namespace sledge::tools
