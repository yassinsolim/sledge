#include "tools/thermal_watch.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

#include "core/term.hpp"
#include "core/util.hpp"

namespace sledge::tools {

namespace {

constexpr std::string_view kThermal = "/sys/class/thermal";
constexpr std::string_view kCpufreq = "/sys/devices/system/cpu/cpufreq";
constexpr std::string_view kKgsl = "/sys/class/kgsl/kgsl-3d0";
constexpr std::string_view kBatteryTemp = "/sys/class/power_supply/battery/temp";

std::string zone_path(int index, std::string_view leaf) {
    return strf("%.*s/thermal_zone%d/%.*s", static_cast<int>(kThermal.size()), kThermal.data(), index,
                static_cast<int>(leaf.size()), leaf.data());
}
std::string cooling_path(int index, std::string_view leaf) {
    return strf("%.*s/cooling_device%d/%.*s", static_cast<int>(kThermal.size()), kThermal.data(), index,
                static_cast<int>(leaf.size()), leaf.data());
}
std::string policy_path(int id, std::string_view leaf) {
    return strf("%.*s/policy%d/%.*s", static_cast<int>(kCpufreq.size()), kCpufreq.data(), id,
                static_cast<int>(leaf.size()), leaf.data());
}
std::string kgsl_path(std::string_view leaf) { return std::string(kKgsl) + "/" + std::string(leaf); }

std::optional<int64_t> first_int(const std::map<std::string, std::string>& files, const std::string& path) {
    auto it = files.find(path);
    if (it == files.end()) return std::nullopt;
    auto tokens = split_ws(it->second);
    if (tokens.empty()) return std::nullopt;
    return parse_int(tokens[0]);
}

std::string file_text(const std::map<std::string, std::string>& files, const std::string& path) {
    auto it = files.find(path);
    return it == files.end() ? std::string() : std::string(trim(it->second));
}

int64_t max_of_list(std::string_view text) {
    int64_t best = 0;
    for (std::string_view tok : split_ws(text)) {
        if (auto v = parse_int(tok)) best = std::max(best, *v);
    }
    return best;
}

double mhz(int64_t khz) { return static_cast<double>(khz) / 1000.0; }
double round1(double v) { return std::round(v * 10.0) / 10.0; }

bool is_mitigation_cooling(std::string_view type) {
    return icontains(type, "cpu") || icontains(type, "gpu") || icontains(type, "cluster") ||
           icontains(type, "freq");
}

// Positive frequencies (kHz) from a whitespace-separated list, or from the
// first column of `stats/time_in_state` lines, sorted ascending.
std::vector<int64_t> parse_frequency_table(std::string_view text, bool first_column_only) {
    std::vector<int64_t> out;
    for (std::string_view line : split_lines(text)) {
        for (std::string_view tok : split_ws(line)) {
            if (auto v = parse_int(tok); v && *v > 0) out.push_back(*v);
            if (first_column_only) break;
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

int64_t leading_value(std::string_view text) {
    const auto tokens = split_ws(text);
    if (tokens.empty()) return 0;
    return std::max<int64_t>(0, parse_int(tokens[0]).value_or(0));
}

// "max 2803 MHz", "max 2803 MHz, capped to 2400", or a note that the cap node
// is unreadable (which says nothing about throttling).
std::string clock_limit_text(const json::Value& cap_mhz, const json::Value& hw_mhz) {
    if (hw_mhz.is_null()) {
        return cap_mhz.is_null() ? term::dim("clock limits unreadable")
                                 : strf("cap %lld MHz", static_cast<long long>(cap_mhz.as_int()));
    }
    const long long hw = static_cast<long long>(hw_mhz.as_int());
    std::string out = strf("max %lld MHz", hw);
    if (cap_mhz.is_null()) return out + term::dim(", cap unreadable");
    const long long cap = static_cast<long long>(cap_mhz.as_int());
    if (cap < hw) out += term::yellow(strf(", capped to %lld", cap));
    return out;
}

}  // namespace

std::pair<int64_t, int64_t> policy_hw_range(const PolicyFreqFiles& f) {
    // scaling_available_frequencies never lists boost levels; time_in_state
    // does even while boost is off, so it only stands in for a missing max.
    std::vector<int64_t> table = parse_frequency_table(f.available, false);
    const bool from_stats = table.empty();
    if (from_stats) table = parse_frequency_table(f.time_in_state, true);

    int64_t min_khz = leading_value(f.cpuinfo_min);
    if (min_khz <= 0 && !table.empty()) min_khz = table.front();
    if (min_khz <= 0) min_khz = leading_value(f.scaling_min);

    int64_t max_khz = leading_value(f.cpuinfo_max);
    if (!table.empty() && (!from_stats || max_khz <= 0)) max_khz = std::max(max_khz, table.back());
    return {min_khz, max_khz};
}

const char* zone_kind_name(ZoneKind kind) {
    switch (kind) {
        case ZoneKind::Cpu: return "cpu";
        case ZoneKind::Gpu: return "gpu";
        case ZoneKind::Skin: return "skin";
        case ZoneKind::Battery: return "battery";
        case ZoneKind::Npu: return "npu";
        case ZoneKind::Ddr: return "ddr";
        case ZoneKind::Modem: return "modem";
        case ZoneKind::Other: return "other";
    }
    return "other";
}

ZoneKind classify_zone(std::string_view type) {
    const std::string t = to_lower(type);
    if (contains(t, "gpu")) return ZoneKind::Gpu;
    if (contains(t, "batt") || t == "bms") return ZoneKind::Battery;
    if (contains(t, "cpu")) return ZoneKind::Cpu;
    if (contains(t, "nsp") || contains(t, "npu") || contains(t, "cdsp") || contains(t, "hvx")) return ZoneKind::Npu;
    if (contains(t, "ddr")) return ZoneKind::Ddr;
    if (contains(t, "mdm") || contains(t, "modem") || contains(t, "pa-therm") || contains(t, "pa_therm") ||
        contains(t, "mmw")) {
        return ZoneKind::Modem;
    }
    if (contains(t, "skin") || contains(t, "xo-therm") || contains(t, "xo_therm") || contains(t, "quiet") ||
        contains(t, "sys-therm") || contains(t, "sys_therm") || contains(t, "shell") || contains(t, "case") ||
        contains(t, "board") || contains(t, "ambient")) {
        return ZoneKind::Skin;
    }
    return ZoneKind::Other;
}

std::optional<double> parse_zone_temp(std::string_view raw) {
    auto v = parse_int(raw);
    if (!v) return std::nullopt;
    const double c = (*v >= 1000 || *v <= -1000) ? static_cast<double>(*v) / 1000.0 : static_cast<double>(*v);
    if (c <= -40.0 || c >= 150.0) return std::nullopt;
    return c;
}

std::vector<int> parse_cpu_list(std::string_view text) {
    std::vector<int> cpus;
    std::string normalized(text);
    for (char& c : normalized) {
        if (c == ',' || c == '\n' || c == '\t') c = ' ';
    }
    for (std::string_view tok : split_ws(normalized)) {
        const size_t dash = tok.find('-');
        if (dash == std::string_view::npos) {
            if (auto v = parse_int(tok)) cpus.push_back(static_cast<int>(*v));
            continue;
        }
        auto lo = parse_int(tok.substr(0, dash));
        auto hi = parse_int(tok.substr(dash + 1));
        if (lo && hi && *lo <= *hi && *hi - *lo < 1024) {
            for (int64_t c = *lo; c <= *hi; ++c) cpus.push_back(static_cast<int>(c));
        }
    }
    std::sort(cpus.begin(), cpus.end());
    cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
    return cpus;
}

std::string format_cpu_list(const std::vector<int>& cpus) {
    std::string out;
    size_t i = 0;
    while (i < cpus.size()) {
        size_t j = i;
        while (j + 1 < cpus.size() && cpus[j + 1] == cpus[j] + 1) ++j;
        if (!out.empty()) out.push_back(',');
        out += std::to_string(cpus[i]);
        if (j > i) out += "-" + std::to_string(cpus[j]);
        i = j + 1;
    }
    return out;
}

std::string core_name(uint64_t implementer, uint64_t part) {
    if (implementer == 0x41) {
        switch (part) {
            case 0xd03: return "Cortex-A53";
            case 0xd04: return "Cortex-A35";
            case 0xd05: return "Cortex-A55";
            case 0xd07: return "Cortex-A57";
            case 0xd08: return "Cortex-A72";
            case 0xd09: return "Cortex-A73";
            case 0xd0a: return "Cortex-A75";
            case 0xd0b: return "Cortex-A76";
            case 0xd0c: return "Neoverse-N1";
            case 0xd0d: return "Cortex-A77";
            case 0xd0e: return "Cortex-A76AE";
            case 0xd40: return "Neoverse-V1";
            case 0xd41: return "Cortex-A78";
            case 0xd44: return "Cortex-X1";
            case 0xd46: return "Cortex-A510";
            case 0xd47: return "Cortex-A710";
            case 0xd48: return "Cortex-X2";
            case 0xd49: return "Neoverse-N2";
            case 0xd4b: return "Cortex-A78C";
            case 0xd4d: return "Cortex-A715";
            case 0xd4e: return "Cortex-X3";
            case 0xd80: return "Cortex-A520";
            case 0xd81: return "Cortex-A720";
            case 0xd82: return "Cortex-X4";
            case 0xd85: return "Cortex-X925";
            case 0xd87: return "Cortex-A725";
            default: break;
        }
    } else if (implementer == 0x51) {
        switch (part) {
            case 0x001: return "Oryon";
            case 0x800: return "Kryo Gold (A73)";
            case 0x801: return "Kryo Silver (A53)";
            case 0x802: return "Kryo Gold (A75)";
            case 0x803: return "Kryo Silver (A55)";
            case 0x804: return "Kryo Gold (A76)";
            case 0x805: return "Kryo Silver (A55)";
            default: break;
        }
    }
    return strf("0x%02llx:0x%03llx", static_cast<unsigned long long>(implementer),
                static_cast<unsigned long long>(part));
}

std::map<int, std::string> parse_cpuinfo_cores(std::string_view cpuinfo) {
    std::map<int, std::string> out;
    int cpu = -1;
    std::optional<uint64_t> implementer, part;
    auto flush = [&] {
        if (cpu >= 0 && implementer && part) out[cpu] = core_name(*implementer, *part);
        implementer.reset();
        part.reset();
    };
    for (std::string_view line : split_lines(cpuinfo)) {
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) continue;
        const std::string_view key = trim(line.substr(0, colon));
        const std::string_view value = trim(line.substr(colon + 1));
        if (key == "processor") {
            flush();
            auto v = parse_int(value);
            cpu = v ? static_cast<int>(*v) : -1;
        } else if (key == "CPU implementer") {
            implementer = parse_hex(value);
        } else if (key == "CPU part") {
            part = parse_hex(value);
        }
    }
    flush();
    return out;
}

std::string cluster_label(const std::vector<int>& cpus, const std::map<int, std::string>& cores) {
    std::vector<std::pair<std::string, int>> counts;
    for (int c : cpus) {
        auto it = cores.find(c);
        if (it == cores.end()) continue;
        auto found = std::find_if(counts.begin(), counts.end(), [&](const auto& p) { return p.first == it->second; });
        if (found == counts.end()) {
            counts.emplace_back(it->second, 1);
        } else {
            ++found->second;
        }
    }
    if (counts.empty()) return "cpu" + format_cpu_list(cpus);
    std::string out;
    for (const auto& [name, n] : counts) {
        if (!out.empty()) out += " + ";
        out += name + " x" + std::to_string(n);
    }
    return out;
}

ThermalTopology discover_topology(const DeviceShell& sh, bool include_other_zones) {
    ThermalTopology topo;
    std::vector<int> zone_ids, cooling_ids, policy_ids;
    for (const std::string& name : sh.list_dir(std::string(kThermal))) {
        if (name.rfind("thermal_zone", 0) == 0) {
            if (auto id = parse_int(std::string_view(name).substr(12))) zone_ids.push_back(static_cast<int>(*id));
        } else if (name.rfind("cooling_device", 0) == 0) {
            if (auto id = parse_int(std::string_view(name).substr(14))) cooling_ids.push_back(static_cast<int>(*id));
        }
    }
    for (const std::string& name : sh.list_dir(std::string(kCpufreq))) {
        if (name.rfind("policy", 0) == 0) {
            if (auto id = parse_int(std::string_view(name).substr(6))) policy_ids.push_back(static_cast<int>(*id));
        }
    }
    const bool probe_policies = policy_ids.empty();
    if (probe_policies) {
        for (int i = 0; i < 16; ++i) policy_ids.push_back(i);
    }

    std::vector<std::string> paths;
    for (int id : zone_ids) paths.push_back(zone_path(id, "type"));
    for (int id : cooling_ids) {
        paths.push_back(cooling_path(id, "type"));
        paths.push_back(cooling_path(id, "max_state"));
    }
    for (int id : policy_ids) {
        for (const char* leaf : {"related_cpus", "cpuinfo_max_freq", "cpuinfo_min_freq", "scaling_available_frequencies",
                                 "stats/time_in_state", "scaling_min_freq"}) {
            paths.push_back(policy_path(id, leaf));
        }
    }
    for (const char* leaf : {"gpu_model", "gpuclk", "max_gpuclk", "gpu_available_frequencies",
                             "devfreq/available_frequencies"}) {
        paths.push_back(kgsl_path(leaf));
    }
    paths.emplace_back(kBatteryTemp);
    paths.emplace_back("/proc/cpuinfo");
    const auto files = sh.read_files(paths);

    for (int id : zone_ids) {
        const std::string type = file_text(files, zone_path(id, "type"));
        if (type.empty()) continue;
        const ZoneKind kind = classify_zone(type);
        if (kind == ZoneKind::Other && !include_other_zones) continue;
        topo.zones.push_back(ThermalZone{id, type, kind});
    }
    for (int id : cooling_ids) {
        const std::string type = file_text(files, cooling_path(id, "type"));
        auto max_state = first_int(files, cooling_path(id, "max_state"));
        if (type.empty() || !max_state || *max_state <= 0) continue;
        topo.cooling.push_back(CoolingDevice{id, type, *max_state});
    }
    const auto cores = parse_cpuinfo_cores(file_text(files, "/proc/cpuinfo"));
    for (int id : policy_ids) {
        const std::string related = file_text(files, policy_path(id, "related_cpus"));
        if (related.empty()) continue;
        CpuPolicy p;
        p.id = id;
        p.cpus = parse_cpu_list(related);
        p.label = cluster_label(p.cpus, cores);
        std::tie(p.hw_min_khz, p.hw_max_khz) = policy_hw_range(PolicyFreqFiles{
            file_text(files, policy_path(id, "cpuinfo_min_freq")),
            file_text(files, policy_path(id, "cpuinfo_max_freq")),
            file_text(files, policy_path(id, "scaling_available_frequencies")),
            file_text(files, policy_path(id, "stats/time_in_state")),
            file_text(files, policy_path(id, "scaling_min_freq")),
        });
        topo.policies.push_back(std::move(p));
    }
    topo.has_kgsl = files.count(kgsl_path("gpuclk")) > 0;
    topo.gpu_model = file_text(files, kgsl_path("gpu_model"));
    int64_t hw_max = max_of_list(file_text(files, kgsl_path("gpu_available_frequencies")));
    if (hw_max <= 0) hw_max = max_of_list(file_text(files, kgsl_path("devfreq/available_frequencies")));
    if (hw_max <= 0) hw_max = first_int(files, kgsl_path("max_gpuclk")).value_or(0);
    topo.gpu_hw_max_hz = hw_max;
    topo.has_battery_temp = files.count(std::string(kBatteryTemp)) > 0;
    return topo;
}

ThermalSample take_sample(const DeviceShell& sh, const ThermalTopology& topo, int64_t t_ms) {
    std::vector<std::string> paths;
    paths.reserve(topo.zones.size() + topo.policies.size() * 2 + topo.cooling.size() + 6);
    for (const ThermalZone& z : topo.zones) paths.push_back(zone_path(z.index, "temp"));
    for (const CpuPolicy& p : topo.policies) {
        paths.push_back(policy_path(p.id, "scaling_cur_freq"));
        paths.push_back(policy_path(p.id, "scaling_max_freq"));
    }
    if (topo.has_kgsl) {
        for (const char* leaf : {"gpuclk", "max_gpuclk", "gpu_busy_percentage", "thermal_pwrlevel"}) {
            paths.push_back(kgsl_path(leaf));
        }
    }
    if (topo.has_battery_temp) paths.emplace_back(kBatteryTemp);
    for (const CoolingDevice& c : topo.cooling) paths.push_back(cooling_path(c.index, "cur_state"));
    const auto files = sh.read_files(paths);

    ThermalSample s;
    s.t_ms = t_ms;
    for (const ThermalZone& z : topo.zones) {
        auto it = files.find(zone_path(z.index, "temp"));
        if (it == files.end()) continue;
        if (auto c = parse_zone_temp(it->second)) s.zone_temps.emplace_back(z.index, *c);
    }
    for (const CpuPolicy& p : topo.policies) {
        ClusterSample c;
        c.policy = p.id;
        c.cur_khz = first_int(files, policy_path(p.id, "scaling_cur_freq")).value_or(-1);
        c.max_khz = first_int(files, policy_path(p.id, "scaling_max_freq")).value_or(-1);
        c.hw_max_khz = p.hw_max_khz > 0 ? p.hw_max_khz : -1;
        s.clusters.push_back(c);
    }
    if (topo.has_kgsl) {
        s.gpu.cur_hz = first_int(files, kgsl_path("gpuclk")).value_or(-1);
        s.gpu.max_hz = first_int(files, kgsl_path("max_gpuclk")).value_or(-1);
        s.gpu.hw_max_hz = topo.gpu_hw_max_hz > 0 ? topo.gpu_hw_max_hz : -1;
        s.gpu.busy_pct = static_cast<int>(first_int(files, kgsl_path("gpu_busy_percentage")).value_or(-1));
        s.gpu.thermal_pwrlevel = static_cast<int>(first_int(files, kgsl_path("thermal_pwrlevel")).value_or(-1));
    }
    if (topo.has_battery_temp) {
        // power_supply reports tenths of a degree.
        if (auto raw = first_int(files, std::string(kBatteryTemp))) s.battery_c = static_cast<double>(*raw) / 10.0;
    }
    for (const CoolingDevice& c : topo.cooling) {
        if (auto v = first_int(files, cooling_path(c.index, "cur_state"))) s.cooling_states.emplace_back(c.index, *v);
    }
    return s;
}

std::vector<ThrottleEvent> detect_throttle_events(const std::vector<ThermalSample>& samples) {
    std::vector<ThrottleEvent> events;
    if (samples.empty()) return events;
    const ThermalSample& first = samples.front();
    for (const ClusterSample& c : first.clusters) {
        if (c.max_khz > 0 && c.hw_max_khz > 0 && c.max_khz < c.hw_max_khz) {
            events.push_back({first.t_ms, "cpu" + std::to_string(c.policy), "capped_at_start", c.hw_max_khz, c.max_khz});
        }
    }
    if (first.gpu.max_hz > 0 && first.gpu.hw_max_hz > 0 && first.gpu.max_hz < first.gpu.hw_max_hz) {
        events.push_back({first.t_ms, "gpu", "capped_at_start", first.gpu.hw_max_hz, first.gpu.max_hz});
    }
    if (first.gpu.thermal_pwrlevel > 0) {
        events.push_back({first.t_ms, "gpu", "pwrlevel_up", 0, first.gpu.thermal_pwrlevel});
    }
    for (size_t i = 1; i < samples.size(); ++i) {
        const ThermalSample& prev = samples[i - 1];
        const ThermalSample& cur = samples[i];
        for (const ClusterSample& c : cur.clusters) {
            auto p = std::find_if(prev.clusters.begin(), prev.clusters.end(),
                                  [&](const ClusterSample& x) { return x.policy == c.policy; });
            if (p == prev.clusters.end() || p->max_khz <= 0 || c.max_khz <= 0) continue;
            if (c.max_khz < p->max_khz) {
                events.push_back({cur.t_ms, "cpu" + std::to_string(c.policy), "cap_drop", p->max_khz, c.max_khz});
            } else if (c.max_khz > p->max_khz) {
                events.push_back({cur.t_ms, "cpu" + std::to_string(c.policy), "cap_restore", p->max_khz, c.max_khz});
            }
        }
        if (prev.gpu.max_hz > 0 && cur.gpu.max_hz > 0) {
            if (cur.gpu.max_hz < prev.gpu.max_hz) {
                events.push_back({cur.t_ms, "gpu", "cap_drop", prev.gpu.max_hz, cur.gpu.max_hz});
            } else if (cur.gpu.max_hz > prev.gpu.max_hz) {
                events.push_back({cur.t_ms, "gpu", "cap_restore", prev.gpu.max_hz, cur.gpu.max_hz});
            }
        }
        if (prev.gpu.thermal_pwrlevel >= 0 && cur.gpu.thermal_pwrlevel >= 0 &&
            cur.gpu.thermal_pwrlevel != prev.gpu.thermal_pwrlevel) {
            events.push_back({cur.t_ms, "gpu",
                              cur.gpu.thermal_pwrlevel > prev.gpu.thermal_pwrlevel ? "pwrlevel_up" : "pwrlevel_down",
                              prev.gpu.thermal_pwrlevel, cur.gpu.thermal_pwrlevel});
        }
    }
    return events;
}

json::Value throttle_event_json(const ThrottleEvent& e) {
    json::Value v = json::obj({{"t_s", round1(static_cast<double>(e.t_ms) / 1000.0)},
                               {"domain", e.domain},
                               {"kind", e.kind}});
    if (e.kind.rfind("pwrlevel", 0) == 0) {
        v.set("from_level", e.from).set("to_level", e.to);
    } else if (e.domain == "gpu") {
        v.set("from_mhz", e.from / 1000000).set("to_mhz", e.to / 1000000);
    } else {
        v.set("from_mhz", e.from / 1000).set("to_mhz", e.to / 1000);
    }
    return v;
}

std::map<ZoneKind, double> category_temps(const ThermalSample& s, const ThermalTopology& topo) {
    std::map<ZoneKind, double> out;
    for (const auto& [index, temp] : s.zone_temps) {
        auto z = std::find_if(topo.zones.begin(), topo.zones.end(), [&](const ThermalZone& x) { return x.index == index; });
        if (z == topo.zones.end()) continue;
        auto it = out.find(z->kind);
        if (it == out.end() || temp > it->second) out[z->kind] = temp;
    }
    if (s.battery_c) {
        auto it = out.find(ZoneKind::Battery);
        if (it == out.end()) out[ZoneKind::Battery] = *s.battery_c;
    }
    return out;
}

json::Value snapshot_json(const ThermalSample& s, const ThermalTopology& topo) {
    json::Value out = json::Value::object();
    const auto temps = category_temps(s, topo);
    for (ZoneKind k : {ZoneKind::Cpu, ZoneKind::Gpu, ZoneKind::Skin, ZoneKind::Battery}) {
        auto it = temps.find(k);
        out.set(std::string(zone_kind_name(k)) + "_c", it == temps.end() ? json::Value() : json::Value(round1(it->second)));
    }
    json::Value clusters = json::Value::array();
    bool throttled = false;
    for (const ClusterSample& c : s.clusters) {
        auto p = std::find_if(topo.policies.begin(), topo.policies.end(), [&](const CpuPolicy& x) { return x.id == c.policy; });
        json::Value cj = json::obj({{"policy", c.policy},
                                    {"cpus", p == topo.policies.end() ? std::string() : format_cpu_list(p->cpus)},
                                    {"label", p == topo.policies.end() ? std::string() : p->label},
                                    {"cur_mhz", c.cur_khz > 0 ? json::Value(c.cur_khz / 1000) : json::Value()},
                                    {"max_mhz", c.max_khz > 0 ? json::Value(c.max_khz / 1000) : json::Value()},
                                    {"hw_max_mhz", c.hw_max_khz > 0 ? json::Value(c.hw_max_khz / 1000) : json::Value()}});
        const bool capped = c.max_khz > 0 && c.hw_max_khz > 0 && c.max_khz < c.hw_max_khz;
        cj.set("capped", capped);
        throttled = throttled || capped;
        clusters.push_back(std::move(cj));
    }
    out.set("clusters", std::move(clusters));
    if (topo.has_kgsl) {
        const bool capped = (s.gpu.max_hz > 0 && s.gpu.hw_max_hz > 0 && s.gpu.max_hz < s.gpu.hw_max_hz) ||
                            s.gpu.thermal_pwrlevel > 0;
        throttled = throttled || capped;
        out.set("gpu", json::obj({{"model", topo.gpu_model},
                                  {"cur_mhz", s.gpu.cur_hz > 0 ? json::Value(s.gpu.cur_hz / 1000000) : json::Value()},
                                  {"max_mhz", s.gpu.max_hz > 0 ? json::Value(s.gpu.max_hz / 1000000) : json::Value()},
                                  {"hw_max_mhz", s.gpu.hw_max_hz > 0 ? json::Value(s.gpu.hw_max_hz / 1000000) : json::Value()},
                                  {"busy_pct", s.gpu.busy_pct >= 0 ? json::Value(s.gpu.busy_pct) : json::Value()},
                                  {"thermal_pwrlevel", s.gpu.thermal_pwrlevel >= 0 ? json::Value(s.gpu.thermal_pwrlevel) : json::Value()},
                                  {"capped", capped}}));
    } else {
        out.set("gpu", json::Value());
    }
    json::Value cooling = json::Value::array();
    for (const auto& [index, state] : s.cooling_states) {
        if (state <= 0) continue;
        auto d = std::find_if(topo.cooling.begin(), topo.cooling.end(), [&](const CoolingDevice& x) { return x.index == index; });
        if (d == topo.cooling.end()) continue;
        if (is_mitigation_cooling(d->type)) throttled = true;
        cooling.push_back(json::obj({{"type", d->type}, {"state", state}, {"max_state", d->max_state}}));
    }
    out.set("cooling_active", std::move(cooling));
    out.set("throttled", throttled);
    return out;
}

json::Value summarize_watch(const std::vector<ThermalSample>& samples, const ThermalTopology& topo, int interval_ms) {
    json::Value report = json::Value::object();
    const double duration =
        samples.size() >= 2 ? static_cast<double>(samples.back().t_ms - samples.front().t_ms) / 1000.0 : 0.0;
    report.set("duration_s", round1(duration));
    report.set("interval_ms", interval_ms);
    report.set("samples", static_cast<int64_t>(samples.size()));

    // Category peaks and means.
    struct Acc {
        double peak = -1e9;
        double sum = 0;
        int n = 0;
        std::string peak_zone;
    };
    std::map<ZoneKind, Acc> cats;
    struct ZoneAcc {
        double min = 1e9, max = -1e9, sum = 0, last = 0;
        int n = 0;
    };
    std::map<int, ZoneAcc> zones;
    for (const ThermalSample& s : samples) {
        std::map<ZoneKind, std::pair<double, std::string>> per_sample;
        for (const auto& [index, temp] : s.zone_temps) {
            auto z = std::find_if(topo.zones.begin(), topo.zones.end(), [&](const ThermalZone& x) { return x.index == index; });
            if (z == topo.zones.end()) continue;
            ZoneAcc& za = zones[index];
            za.min = std::min(za.min, temp);
            za.max = std::max(za.max, temp);
            za.sum += temp;
            za.last = temp;
            ++za.n;
            auto it = per_sample.find(z->kind);
            if (it == per_sample.end() || temp > it->second.first) per_sample[z->kind] = {temp, z->type};
        }
        if (s.battery_c && per_sample.find(ZoneKind::Battery) == per_sample.end()) {
            per_sample[ZoneKind::Battery] = {*s.battery_c, "power_supply/battery"};
        }
        for (const auto& [kind, value] : per_sample) {
            Acc& a = cats[kind];
            a.sum += value.first;
            ++a.n;
            if (value.first > a.peak) {
                a.peak = value.first;
                a.peak_zone = value.second;
            }
        }
    }
    json::Value categories = json::Value::object();
    for (const auto& [kind, a] : cats) {
        if (a.n == 0) continue;
        categories.set(zone_kind_name(kind), json::obj({{"peak_c", round1(a.peak)},
                                                        {"mean_c", round1(a.sum / a.n)},
                                                        {"peak_zone", a.peak_zone}}));
    }
    report.set("categories", std::move(categories));

    std::vector<std::pair<int, ZoneAcc>> zone_list(zones.begin(), zones.end());
    std::sort(zone_list.begin(), zone_list.end(), [](const auto& a, const auto& b) { return a.second.max > b.second.max; });
    json::Value hottest = json::Value::array();
    for (size_t i = 0; i < zone_list.size() && i < 12; ++i) {
        const auto& [index, za] = zone_list[i];
        auto z = std::find_if(topo.zones.begin(), topo.zones.end(), [&](const ThermalZone& x) { return x.index == index; });
        hottest.push_back(json::obj({{"zone", z->type},
                                     {"kind", zone_kind_name(z->kind)},
                                     {"min_c", round1(za.min)},
                                     {"mean_c", round1(za.sum / za.n)},
                                     {"peak_c", round1(za.max)},
                                     {"last_c", round1(za.last)}}));
    }
    report.set("hottest_zones", std::move(hottest));

    // Clusters.
    json::Value clusters = json::Value::array();
    for (const CpuPolicy& p : topo.policies) {
        double cur_sum = 0;
        int64_t cur_peak = -1, cap_min = -1, cap_last = -1;
        int n = 0;
        for (const ThermalSample& s : samples) {
            for (const ClusterSample& c : s.clusters) {
                if (c.policy != p.id) continue;
                if (c.cur_khz > 0) {
                    cur_sum += static_cast<double>(c.cur_khz);
                    cur_peak = std::max(cur_peak, c.cur_khz);
                    ++n;
                }
                if (c.max_khz > 0) {
                    cap_min = cap_min < 0 ? c.max_khz : std::min(cap_min, c.max_khz);
                    cap_last = c.max_khz;
                }
            }
        }
        json::Value cj = json::obj({{"policy", p.id}, {"cpus", format_cpu_list(p.cpus)}, {"label", p.label}});
        cj.set("hw_max_mhz", p.hw_max_khz > 0 ? json::Value(p.hw_max_khz / 1000) : json::Value());
        cj.set("cur_mean_mhz", n ? json::Value(static_cast<int64_t>(std::lround(mhz(static_cast<int64_t>(cur_sum / n))))) : json::Value());
        cj.set("cur_peak_mhz", cur_peak > 0 ? json::Value(cur_peak / 1000) : json::Value());
        cj.set("cap_min_mhz", cap_min > 0 ? json::Value(cap_min / 1000) : json::Value());
        cj.set("cap_last_mhz", cap_last > 0 ? json::Value(cap_last / 1000) : json::Value());
        if (cap_min > 0 && p.hw_max_khz > 0) {
            cj.set("cap_min_pct_of_hw", round1(100.0 * static_cast<double>(cap_min) / static_cast<double>(p.hw_max_khz)));
        }
        clusters.push_back(std::move(cj));
    }
    report.set("clusters", std::move(clusters));

    if (topo.has_kgsl) {
        double cur_sum = 0, busy_sum = 0;
        int n = 0, nb = 0, level_max = -1;
        int64_t cur_peak = -1, cap_min = -1;
        int busy_peak = -1;
        for (const ThermalSample& s : samples) {
            if (s.gpu.cur_hz > 0) {
                cur_sum += static_cast<double>(s.gpu.cur_hz);
                cur_peak = std::max(cur_peak, s.gpu.cur_hz);
                ++n;
            }
            if (s.gpu.max_hz > 0) cap_min = cap_min < 0 ? s.gpu.max_hz : std::min(cap_min, s.gpu.max_hz);
            if (s.gpu.busy_pct >= 0) {
                busy_sum += s.gpu.busy_pct;
                busy_peak = std::max(busy_peak, s.gpu.busy_pct);
                ++nb;
            }
            level_max = std::max(level_max, s.gpu.thermal_pwrlevel);
        }
        report.set("gpu", json::obj({
            {"model", topo.gpu_model},
            {"hw_max_mhz", topo.gpu_hw_max_hz > 0 ? json::Value(topo.gpu_hw_max_hz / 1000000) : json::Value()},
            {"cur_mean_mhz", n ? json::Value(static_cast<int64_t>(std::lround(cur_sum / n / 1e6))) : json::Value()},
            {"cur_peak_mhz", cur_peak > 0 ? json::Value(cur_peak / 1000000) : json::Value()},
            {"cap_min_mhz", cap_min > 0 ? json::Value(cap_min / 1000000) : json::Value()},
            {"busy_mean_pct", nb ? json::Value(round1(busy_sum / nb)) : json::Value()},
            {"busy_peak_pct", busy_peak >= 0 ? json::Value(busy_peak) : json::Value()},
            {"thermal_pwrlevel_max", level_max >= 0 ? json::Value(level_max) : json::Value()},
        }));
    }

    // Cooling devices that engaged.
    json::Value cooling = json::Value::array();
    bool mitigation = false;
    for (const CoolingDevice& d : topo.cooling) {
        int64_t peak = 0;
        for (const ThermalSample& s : samples) {
            for (const auto& [index, state] : s.cooling_states) {
                if (index == d.index) peak = std::max(peak, state);
            }
        }
        if (peak <= 0) continue;
        if (is_mitigation_cooling(d.type)) mitigation = true;
        cooling.push_back(json::obj({{"type", d.type}, {"peak_state", peak}, {"max_state", d.max_state}}));
    }
    report.set("cooling_engaged", std::move(cooling));

    const auto events = detect_throttle_events(samples);
    json::Value ev = json::Value::array();
    bool runtime_throttle = false;
    bool capped_from_start = false;
    for (const ThrottleEvent& e : events) {
        ev.push_back(throttle_event_json(e));
        if (e.kind == "cap_drop" || e.kind == "pwrlevel_up") runtime_throttle = true;
        if (e.kind == "capped_at_start") capped_from_start = true;
    }
    report.set("throttle_events", std::move(ev));
    report.set("throttled", runtime_throttle || mitigation);

    std::string verdict;
    const json::Value& cpu = report.get("categories").get("cpu");
    const json::Value& gpu = report.get("categories").get("gpu");
    std::string peaks;
    if (!cpu.is_null()) peaks += strf("CPU peak %.1f C", cpu.get("peak_c").as_double());
    if (!gpu.is_null()) peaks += strf("%sGPU peak %.1f C", peaks.empty() ? "" : ", ", gpu.get("peak_c").as_double());
    if (runtime_throttle) {
        int drops = 0;
        for (const ThrottleEvent& e : events) drops += (e.kind == "cap_drop" || e.kind == "pwrlevel_up") ? 1 : 0;
        verdict = strf("Thermal throttling detected: %d clock cap reduction(s) during the window", drops);
    } else if (mitigation) {
        verdict = "Thermal mitigation engaged (CPU/GPU cooling devices active)";
    } else if (capped_from_start) {
        verdict = "Clocks were capped below hardware max for the whole window (performance profile or earlier thermal limit)";
    } else {
        verdict = "No throttling detected";
    }
    if (!peaks.empty()) verdict += "; " + peaks;
    report.set("verdict", verdict);
    return report;
}

json::Value thermal_watch(const DeviceShell& sh, const WatchOptions& opt) {
    const ThermalTopology topo = discover_topology(sh);
    if (topo.zones.empty() && topo.policies.empty()) {
        return json::obj({{"error", sh.has_android()
                                        ? "no readable thermal zones or cpufreq policies (try --privilege rish or su)"
                                        : "no Android device: run on the device, or use --privilege adb"}});
    }
    const int interval = std::clamp(opt.interval_ms, 100, 60000);
    const double duration = std::clamp(opt.duration_sec, 0.0, 3600.0);
    std::vector<ThermalSample> samples;
    const int64_t start = monotonic_ms();
    bool cancelled = false;
    for (int64_t k = 0;; ++k) {
        const int64_t t = monotonic_ms() - start;
        samples.push_back(take_sample(sh, topo, t));
        if (opt.on_sample) opt.on_sample(samples.back(), topo);
        if (static_cast<double>(t) >= duration * 1000.0 && samples.size() >= 2) break;
        const int64_t next = start + (k + 1) * interval;
        while (monotonic_ms() < next) {
            if (opt.cancel && opt.cancel->load()) {
                cancelled = true;
                break;
            }
            sleep_ms(std::min<int64_t>(50, next - monotonic_ms()));
        }
        if (cancelled) break;
    }
    json::Value report = summarize_watch(samples, topo, interval);
    if (cancelled) report.set("partial", true);
    return report;
}

std::string format_thermal_report(const json::Value& r) {
    if (r.contains("error")) return term::red("error: ") + r.get("error").as_string() + "\n";
    std::string out;
    out += term::bold(strf("Thermals over %.1f s (%lld samples @ %lld ms)%s", r.get("duration_s").as_double(),
                           static_cast<long long>(r.get("samples").as_int()),
                           static_cast<long long>(r.get("interval_ms").as_int()),
                           r.get("partial").as_bool() ? ", stopped early" : "")) +
           "\n";
    for (const char* kind : {"cpu", "gpu", "skin", "battery", "npu", "ddr", "modem"}) {
        const json::Value& c = r.get("categories").get(kind);
        if (c.is_null()) continue;
        out += strf("  %-8s peak %s  mean %5.1f C  (%s)\n", kind, term::temp(c.get("peak_c").as_double()).c_str(),
                    c.get("mean_c").as_double(), c.get("peak_zone").as_string().c_str());
    }
    if (!r.get("clusters").empty()) out += term::bold("Clusters") + "\n";
    for (const json::Value& c : r.get("clusters").as_array()) {
        out += strf("  cpu%-6s %-30s cur %5lld avg / %5lld peak MHz   ", c.get("cpus").as_string().c_str(),
                    c.get("label").as_string().c_str(), static_cast<long long>(c.get("cur_mean_mhz").as_int()),
                    static_cast<long long>(c.get("cur_peak_mhz").as_int())) +
               clock_limit_text(c.get("cap_min_mhz"), c.get("hw_max_mhz")) + "\n";
    }
    const json::Value& gpu = r.get("gpu");
    if (gpu.is_object()) {
        out += term::bold("GPU") + strf("  %s  cur %lld avg / %lld peak MHz   ", gpu.get("model").as_string().c_str(),
                                        static_cast<long long>(gpu.get("cur_mean_mhz").as_int()),
                                        static_cast<long long>(gpu.get("cur_peak_mhz").as_int())) +
               clock_limit_text(gpu.get("cap_min_mhz"), gpu.get("hw_max_mhz"));
        if (!gpu.get("busy_mean_pct").is_null()) {
            out += strf("   busy %.0f%% avg / %lld%% peak", gpu.get("busy_mean_pct").as_double(),
                        static_cast<long long>(gpu.get("busy_peak_pct").as_int()));
        }
        out += "\n";
    }
    const json::Value& events = r.get("throttle_events");
    if (!events.empty()) {
        out += term::bold("Clock caps") + "\n";
        for (const json::Value& e : events.as_array()) {
            if (e.contains("from_level")) {
                out += strf("  t=%5.1fs  %-5s %-15s level %lld -> %lld\n", e.get("t_s").as_double(),
                            e.get("domain").as_string().c_str(), e.get("kind").as_string().c_str(),
                            static_cast<long long>(e.get("from_level").as_int()),
                            static_cast<long long>(e.get("to_level").as_int()));
            } else {
                out += strf("  t=%5.1fs  %-5s %-15s %lld -> %lld MHz\n", e.get("t_s").as_double(),
                            e.get("domain").as_string().c_str(), e.get("kind").as_string().c_str(),
                            static_cast<long long>(e.get("from_mhz").as_int()),
                            static_cast<long long>(e.get("to_mhz").as_int()));
            }
        }
    }
    for (const json::Value& c : r.get("cooling_engaged").as_array()) {
        out += strf("  cooling %-24s peak state %lld/%lld\n", c.get("type").as_string().c_str(),
                    static_cast<long long>(c.get("peak_state").as_int()),
                    static_cast<long long>(c.get("max_state").as_int()));
    }
    const std::string verdict = r.get("verdict").as_string();
    out += (r.get("throttled").as_bool() ? term::yellow(verdict) : term::green(verdict)) + "\n";
    return out;
}

}  // namespace sledge::tools
