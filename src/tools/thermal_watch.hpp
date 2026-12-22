// Thermal zones, CPU cluster clocks, Adreno GPU clocks and throttling detection.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/device_shell.hpp"
#include "core/json.hpp"

namespace sledge::tools {

enum class ZoneKind { Cpu, Gpu, Skin, Battery, Npu, Ddr, Modem, Other };
const char* zone_kind_name(ZoneKind kind);
ZoneKind classify_zone(std::string_view type);
// Thermal zone `temp` values are millidegrees C on Qualcomm; some drivers report
// whole degrees. Returns nullopt for disabled/bogus sensors.
std::optional<double> parse_zone_temp(std::string_view raw);

// "0-2,4 6" style CPU lists from sysfs.
std::vector<int> parse_cpu_list(std::string_view text);
std::string format_cpu_list(const std::vector<int>& cpus);
// ARM MIDR implementer/part -> marketing core name ("Cortex-X3").
std::string core_name(uint64_t implementer, uint64_t part);
// cpu index -> core name from /proc/cpuinfo.
std::map<int, std::string> parse_cpuinfo_cores(std::string_view cpuinfo);
// "Cortex-A715 x2 + Cortex-A710 x2"
std::string cluster_label(const std::vector<int>& cpus, const std::map<int, std::string>& cores);

struct ThermalZone {
    int index = 0;
    std::string type;
    ZoneKind kind = ZoneKind::Other;
};

struct CpuPolicy {
    int id = 0;
    std::vector<int> cpus;
    std::string label;
    int64_t hw_max_khz = 0;  // 0 when unknown
    int64_t hw_min_khz = 0;
};

// Raw contents of a cpufreq policy's frequency nodes; empty when unreadable.
struct PolicyFreqFiles {
    std::string cpuinfo_min;
    std::string cpuinfo_max;
    std::string available;      // scaling_available_frequencies
    std::string time_in_state;  // stats/time_in_state
    std::string scaling_min;
};

// Hardware clock range {min_khz, max_khz} from whichever nodes are readable
// (0 when unknown). Vendors lock some of them down: on the AYN Thor,
// cpuinfo_min_freq and scaling_min_freq are not readable by the shell user.
// The max is the larger of cpuinfo_max_freq and the frequency table, because
// scaling_available_frequencies leaves out boost levels.
std::pair<int64_t, int64_t> policy_hw_range(const PolicyFreqFiles& files);

struct CoolingDevice {
    int index = 0;
    std::string type;
    int64_t max_state = 0;
};

struct ThermalTopology {
    std::vector<ThermalZone> zones;
    std::vector<CpuPolicy> policies;
    bool has_kgsl = false;
    std::string gpu_model;
    int64_t gpu_hw_max_hz = 0;
    std::vector<CoolingDevice> cooling;
    bool has_battery_temp = false;
};

ThermalTopology discover_topology(const DeviceShell& sh, bool include_other_zones = false);

struct ClusterSample {
    int policy = 0;
    int64_t cur_khz = -1;
    int64_t max_khz = -1;     // scaling_max_freq: the active cap; -1 when unreadable (cap unknown)
    int64_t hw_max_khz = -1;  // CpuPolicy::hw_max_khz
};

struct GpuSample {
    int64_t cur_hz = -1;
    int64_t max_hz = -1;      // max_gpuclk: the active cap
    int64_t hw_max_hz = -1;
    int busy_pct = -1;
    int thermal_pwrlevel = -1;
};

struct ThermalSample {
    int64_t t_ms = 0;
    std::vector<std::pair<int, double>> zone_temps;  // zone index -> C
    std::vector<ClusterSample> clusters;
    GpuSample gpu;
    std::optional<double> battery_c;
    std::vector<std::pair<int, int64_t>> cooling_states;  // device index -> cur_state
};

ThermalSample take_sample(const DeviceShell& sh, const ThermalTopology& topo, int64_t t_ms);

struct ThrottleEvent {
    int64_t t_ms = 0;
    std::string domain;  // "cpu<policy>" or "gpu"
    std::string kind;    // capped_at_start, cap_drop, cap_restore, pwrlevel_up, pwrlevel_down
    int64_t from = 0;    // kHz for cpu, Hz for gpu, level for pwrlevel
    int64_t to = 0;
};

// Pure analysis over a series of samples (unit-tested).
std::vector<ThrottleEvent> detect_throttle_events(const std::vector<ThermalSample>& samples);
json::Value throttle_event_json(const ThrottleEvent& e);

// Max temperature per category in one sample.
std::map<ZoneKind, double> category_temps(const ThermalSample& s, const ThermalTopology& topo);

// One-shot snapshot (temps per category, clocks, caps) for probes and dashboards.
json::Value snapshot_json(const ThermalSample& s, const ThermalTopology& topo);

struct WatchOptions {
    double duration_sec = 10;
    int interval_ms = 1000;
    const std::atomic<bool>* cancel = nullptr;
    std::function<void(const ThermalSample&, const ThermalTopology&)> on_sample;
};

json::Value summarize_watch(const std::vector<ThermalSample>& samples, const ThermalTopology& topo,
                            int interval_ms);
json::Value thermal_watch(const DeviceShell& sh, const WatchOptions& options);
std::string format_thermal_report(const json::Value& report);

}  // namespace sledge::tools
