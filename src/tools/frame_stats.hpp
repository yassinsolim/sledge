// Frame pacing from `dumpsys gfxinfo <pkg> framestats` (HWUI apps) and
// `dumpsys SurfaceFlinger --latency <layer>` (games rendering through a
// SurfaceView with Vulkan/GLES, which gfxinfo does not see).
#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "core/device_shell.hpp"
#include "core/json.hpp"

namespace sledge::tools {

constexpr double kBudget60HzMs = 1000.0 / 60.0;    // 16.67 ms
constexpr double kBudget120HzMs = 1000.0 / 120.0;  // 8.33 ms

struct FrameRecord {
    int64_t intended_vsync_ns = 0;
    int64_t completed_ns = 0;
    uint64_t flags = 0;
    int64_t frame_interval_ns = 0;  // vsync period, Android 12+
};

struct GfxinfoWindow {
    std::string name;
    std::vector<FrameRecord> frames;
};

struct GfxinfoDump {
    std::vector<GfxinfoWindow> windows;
    json::Value summary;  // Android's own counters (bucketed percentiles, janky frames)
};

GfxinfoDump parse_gfxinfo(std::string_view text);

struct SfLatency {
    int64_t refresh_period_ns = 0;
    std::vector<int64_t> present_ns;  // actual present times of finished frames
};

SfLatency parse_sf_latency(std::string_view text);
// Picks the buffer layer for `package` from `dumpsys SurfaceFlinger --list`.
std::string pick_sf_layer(std::string_view list_output, std::string_view package);

struct FrameMetrics {
    size_t frames = 0;
    double span_s = 0;
    double fps = 0;
    double avg_ms = 0, min_ms = 0, max_ms = 0;
    double p50 = 0, p90 = 0, p95 = 0, p99 = 0;
    size_t jank_16 = 0, jank_8 = 0;
    double jank_16_pct = 0, jank_8_pct = 0;
};

// Linear interpolation between closest ranks over sorted data (numpy "linear").
double percentile(const std::vector<double>& sorted, double p);
// `frame_ms` are per-frame times; `presented_frames` and `span_s` define the FPS.
FrameMetrics compute_metrics(std::vector<double> frame_ms, size_t presented_frames, double span_s,
                             double jank_tolerance_ms);
json::Value metrics_json(const FrameMetrics& m, double jank_tolerance_ms);

// Frames from gfxinfo windows: render time = FrameCompleted - IntendedVsync, cadence from IntendedVsync.
FrameMetrics metrics_from_gfx(const std::vector<FrameRecord>& frames, size_t* flagged_skipped);
// Frames from SurfaceFlinger: time between consecutive presents.
FrameMetrics metrics_from_presents(const std::vector<int64_t>& present_ns, double jank_tolerance_ms);

// Packages with resumed activities, focused one first.
std::vector<std::string> parse_resumed_packages(std::string_view dumpsys_activities);
std::vector<std::string> foreground_packages(const DeviceShell& sh);
// Best guess at the game/app being measured (skips terminals, browsers, launchers).
std::string pick_target_package(const std::vector<std::string>& packages);

struct FrameStatsOptions {
    std::string package;
    bool reset = true;
    double wait_sec = 5;
    std::string source = "auto";  // auto | gfxinfo | surfaceflinger
    int poll_ms = 500;
    const std::atomic<bool>* cancel = nullptr;
};

json::Value frame_stats(const DeviceShell& sh, const FrameStatsOptions& options);
std::string format_frame_stats(const json::Value& report);

// Rolling frame collector for the live dashboard. Thread-safe.
class LiveFrameMonitor {
public:
    // Polls the device once and returns metrics over the most recent `window_s`.
    json::Value poll(const DeviceShell& sh, const std::string& package, double window_s);
    void reset();

private:
    std::mutex mu_;
    std::string package_;
    std::string layer_;
    int64_t layer_checked_ms_ = 0;
    std::set<int64_t> presents_;
    std::map<int64_t, FrameRecord> gfx_frames_;
};

}  // namespace sledge::tools
