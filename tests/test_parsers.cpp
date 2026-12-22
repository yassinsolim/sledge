// Parsers and analysis: frame stats, thermal throttling, logcat incidents,
// tool-call formats, request building, config and workspace tools.
#include <filesystem>
#include <string>
#include <tuple>
#include <vector>

#include <unistd.h>

#include "agent/agent_loop.hpp"
#include "agent/config.hpp"
#include "agent/llm_client.hpp"
#include "agent/tool_calls.hpp"
#include "core/device_shell.hpp"
#include "core/util.hpp"
#include "test_framework.hpp"
#include "tools/device_probe.hpp"
#include "tools/frame_stats.hpp"
#include "tools/logcat_inspect.hpp"
#include "tools/perfetto_capture.hpp"
#include "tools/registry.hpp"
#include "tools/thermal_watch.hpp"
#include "tools/workspace.hpp"

using namespace sledge;
using namespace sledge::tools;
namespace ag = sledge::agent;

// ---- frame stats -----------------------------------------------------------------------

namespace {

const char* kGfxinfo = R"(Applications Graphics Acceleration Info:
Uptime: 4389371 Realtime: 4389371

** Graphics info for pid 4321 [com.example.app] **

Stats since: 4385091417383ns
Total frames rendered: 112
Janky frames: 7 (6.25%)
Janky frames (legacy): 12 (10.71%)
50th percentile: 5ms
90th percentile: 9ms
95th percentile: 13ms
99th percentile: 32ms
Number Missed Vsync: 2
Number High input latency: 27
Number Slow UI thread: 3
Number Slow bitmap uploads: 0
Number Slow issue draw commands: 3
Number Frame deadline missed: 7
HISTOGRAM: 5ms=80 6ms=9 7ms=4
50th gpu percentile: 2ms
90th gpu percentile: 4ms
95th gpu percentile: 4ms
99th gpu percentile: 10ms
Pipeline=Skia (OpenGL)

Profile data in ms:

	com.example.app/com.example.app.MainActivity/android.view.ViewRootImpl@4e8f5d1 (visibility=0)
---PROFILEDATA---
Flags,FrameTimelineVsyncId,IntendedVsync,Vsync,InputEventId,HandleInputStart,AnimationStart,PerformTraversalsStart,DrawStart,FrameDeadline,FrameInterval,FrameStartTime,SyncQueued,SyncStart,IssueDrawCommandsStart,SwapBuffers,FrameCompleted,DequeueBufferDuration,QueueBufferDuration,GpuCompleted,SwapBuffersCompleted,DisplayPresentTime,CommandSubmissionCompleted,
0,101,1000000000,1000000000,0,0,0,0,0,0,8333333,0,0,0,0,0,1005000000,0,0,0,0,0,0,
0,102,1008333333,1008333333,0,0,0,0,0,0,8333333,0,0,0,0,0,1014333333,0,0,0,0,0,0,
1,103,1016666666,1016666666,0,0,0,0,0,0,8333333,0,0,0,0,0,1066666666,0,0,0,0,0,0,
0,104,1024999999,1024999999,0,0,0,0,0,0,8333333,0,0,0,0,0,0,0,0,0,0,0,0,
0,105,1033333332,1033333332,0,0,0,0,0,0,8333333,0,0,0,0,0,1050333332,0,0,0,0,0,0,
---PROFILEDATA---

View hierarchy:
)";

std::vector<FrameRecord> synthetic_frames(const std::vector<double>& durations_ms) {
    std::vector<FrameRecord> frames;
    for (size_t i = 0; i < durations_ms.size(); ++i) {
        FrameRecord f;
        f.intended_vsync_ns = 1'000'000'000LL + static_cast<int64_t>(i) * 8'333'333LL;
        f.completed_ns = f.intended_vsync_ns + static_cast<int64_t>(durations_ms[i] * 1e6);
        f.frame_interval_ns = 8'333'333;
        frames.push_back(f);
    }
    return frames;
}

}  // namespace

TEST(gfxinfo_parses_profile_data_and_summary) {
    const GfxinfoDump d = parse_gfxinfo(kGfxinfo);
    REQUIRE(d.windows.size() == 1);
    const GfxinfoWindow& w = d.windows[0];
    CHECK(w.name.find("ViewRootImpl@4e8f5d1") != std::string::npos);
    // Row 104 has FrameCompleted == 0 (still in flight) and is skipped.
    REQUIRE(w.frames.size() == 4);
    CHECK_EQ(w.frames[0].intended_vsync_ns, int64_t(1000000000));
    CHECK_EQ(w.frames[0].completed_ns, int64_t(1005000000));
    CHECK_EQ(w.frames[2].flags, uint64_t(1));
    CHECK_EQ(w.frames[1].frame_interval_ns, int64_t(8333333));
    CHECK_EQ(d.summary["process"].as_string(), std::string("com.example.app"));
    CHECK_EQ(d.summary["total_frames_rendered"].as_int(), 112);
    CHECK_EQ(d.summary["janky_frames"].as_int(), 7);
    CHECK_NEAR(d.summary["janky_pct"].as_double(), 6.25, 1e-9);
    CHECK_NEAR(d.summary["p99_ms"].as_double(), 32, 1e-9);
    CHECK_NEAR(d.summary["gpu_p90_ms"].as_double(), 4, 1e-9);
    CHECK_EQ(d.summary["frame_deadline_missed"].as_int(), 7);

    size_t flagged = 0;
    const FrameMetrics m = metrics_from_gfx(w.frames, &flagged);
    CHECK_EQ(flagged, size_t(1));
    CHECK_EQ(m.frames, size_t(3));  // durations: 5, 6, 17 ms
    CHECK_NEAR(m.p50, 6.0, 1e-6);
    CHECK_NEAR(m.max_ms, 17.0, 1e-6);
    CHECK_EQ(m.jank_16, size_t(1));
    // Cadence uses all 4 frames, including the flagged one.
    CHECK_NEAR(m.fps, 3.0 / 0.033333332, 1e-3);
}

TEST(exact_percentiles_and_jank) {
    const FrameMetrics m = metrics_from_gfx(synthetic_frames({5, 6, 7, 8, 9, 10, 12, 17, 20, 4}), nullptr);
    CHECK_EQ(m.frames, size_t(10));
    CHECK_NEAR(m.p50, 8.5, 1e-6);
    CHECK_NEAR(m.p90, 17.3, 1e-6);
    CHECK_NEAR(m.p95, 18.65, 1e-6);
    CHECK_NEAR(m.p99, 19.73, 1e-6);
    CHECK_NEAR(m.avg_ms, 9.8, 1e-6);
    CHECK_NEAR(m.min_ms, 4.0, 1e-6);
    CHECK_EQ(m.jank_16, size_t(2));
    CHECK_EQ(m.jank_8, size_t(5));
    CHECK_NEAR(m.jank_16_pct, 20.0, 1e-9);
    CHECK_NEAR(m.jank_8_pct, 50.0, 1e-9);
    CHECK_NEAR(m.fps, 120.0, 0.01);
    const json::Value j = metrics_json(m, 0.0);
    CHECK_NEAR(j["frame_time_ms"]["p95"].as_double(), 18.65, 1e-9);
    CHECK_NEAR(j["jank"]["over_8_33ms_pct"].as_double(), 50.0, 1e-9);
}

TEST(percentile_edges) {
    CHECK_NEAR(percentile({}, 50), 0.0, 0);
    CHECK_NEAR(percentile({7.0}, 99), 7.0, 0);
    CHECK_NEAR(percentile({1.0, 2.0, 3.0}, 0), 1.0, 0);
    CHECK_NEAR(percentile({1.0, 2.0, 3.0}, 100), 3.0, 0);
    CHECK_NEAR(percentile({1.0, 2.0}, 50), 1.5, 1e-12);
}

TEST(surfaceflinger_latency) {
    std::string text = "8333333\n0\t0\t0\n0\t0\t0\n";
    int64_t t = 5'000'000'000LL;
    std::vector<int64_t> presents;
    for (int i = 0; i < 20; ++i) {
        t += (i == 10) ? 16'666'666 : 8'333'333;  // one missed vsync
        presents.push_back(t);
        text += strf("%lld\t%lld\t%lld\n", static_cast<long long>(t - 3'000'000), static_cast<long long>(t),
                     static_cast<long long>(t - 1'000'000));
    }
    text += "9223372036854775807\t9223372036854775807\t9223372036854775807\n";
    const SfLatency lat = parse_sf_latency(text);
    CHECK_EQ(lat.refresh_period_ns, int64_t(8333333));
    REQUIRE(lat.present_ns.size() == 20);
    CHECK_EQ(lat.present_ns.front(), presents.front());
    const FrameMetrics m = metrics_from_presents(lat.present_ns, 0.5);
    CHECK_EQ(m.frames, size_t(20));
    CHECK_EQ(m.jank_8, size_t(1));  // the 16.67 ms gap
    CHECK_EQ(m.jank_16, size_t(0));  // not slower than 60 Hz
    CHECK_NEAR(m.p50, 8.333333, 1e-6);
    CHECK_NEAR(m.max_ms, 16.666666, 1e-6);
    const double span = static_cast<double>(presents.back() - presents.front()) / 1e9;
    CHECK_NEAR(m.fps, 19.0 / span, 1e-9);
}

TEST(surfaceflinger_layer_choice) {
    const char* list = R"(Display 0 (HWC display 0): port=0
com.android.systemui.ImageWallpaper#0
Background for SurfaceView[com.game.x/com.game.x.UnityPlayerActivity]#10
SurfaceView[com.game.x/com.game.x.UnityPlayerActivity]#11
SurfaceView[com.game.x/com.game.x.UnityPlayerActivity](BLAST)#12
com.game.x/com.game.x.UnityPlayerActivity#9
StatusBar#20
)";
    CHECK_EQ(pick_sf_layer(list, "com.game.x"),
             std::string("SurfaceView[com.game.x/com.game.x.UnityPlayerActivity](BLAST)#12"));
    CHECK_EQ(pick_sf_layer("com.app/com.app.Main#3\nother#1\n", "com.app"), std::string("com.app/com.app.Main#3"));
    CHECK(pick_sf_layer(list, "com.missing").empty());
}

TEST(foreground_package_detection) {
    const char* dump = R"(ACTIVITY MANAGER ACTIVITIES (dumpsys activity activities)
Display #0 (activities from top to bottom):
    mResumedActivity: ActivityRecord{5b1c2d u0 com.game.x/.UnityPlayerActivity t41}
Display #2 (activities from top to bottom):
    mResumedActivity: ActivityRecord{9a8b7c u0 com.android.chrome/com.google.android.apps.chrome.Main t43}
  topResumedActivity=ActivityRecord{9a8b7c u0 com.android.chrome/com.google.android.apps.chrome.Main t43}
)";
    const auto pkgs = parse_resumed_packages(dump);
    REQUIRE(pkgs.size() == 2);
    CHECK_EQ(pkgs[0], std::string("com.android.chrome"));  // focused first
    CHECK_EQ(pkgs[1], std::string("com.game.x"));
    // The dashboard browser on the second screen is skipped in favor of the game.
    CHECK_EQ(pick_target_package(pkgs), std::string("com.game.x"));
    CHECK_EQ(pick_target_package({"com.termux", "com.android.launcher3"}), std::string("com.termux"));
    CHECK(pick_target_package({}).empty());
    const auto window = parse_resumed_packages("  mCurrentFocus=Window{1f2e u0 com.app.y/com.app.y.Main}\n");
    REQUIRE(window.size() == 1);
    CHECK_EQ(window[0], std::string("com.app.y"));
}

// ---- thermals ------------------------------------------------------------------------------

TEST(thermal_zone_classification) {
    CHECK(classify_zone("cpu-1-0-0") == ZoneKind::Cpu);
    CHECK(classify_zone("cpuss-0") == ZoneKind::Cpu);
    CHECK(classify_zone("gpuss-3") == ZoneKind::Gpu);
    CHECK(classify_zone("skin-msm-therm") == ZoneKind::Skin);
    CHECK(classify_zone("xo-therm") == ZoneKind::Skin);
    CHECK(classify_zone("battery") == ZoneKind::Battery);
    CHECK(classify_zone("nspss-0") == ZoneKind::Npu);
    CHECK(classify_zone("ddr") == ZoneKind::Ddr);
    CHECK(classify_zone("mdmss-1") == ZoneKind::Modem);
    CHECK(classify_zone("pm8550_tz") == ZoneKind::Other);
    CHECK_NEAR(*parse_zone_temp("45000\n"), 45.0, 1e-9);
    CHECK_NEAR(*parse_zone_temp("38"), 38.0, 1e-9);
    CHECK_NEAR(*parse_zone_temp("-5000"), -5.0, 1e-9);
    CHECK(!parse_zone_temp("-273000"));
    CHECK(!parse_zone_temp("200000"));
    CHECK(!parse_zone_temp("n/a"));
}

TEST(cpu_lists_and_core_names) {
    CHECK(parse_cpu_list("0-2,4 6\n") == (std::vector<int>{0, 1, 2, 4, 6}));
    CHECK(parse_cpu_list("7") == (std::vector<int>{7}));
    CHECK_EQ(format_cpu_list({0, 1, 2, 4, 6, 7}), std::string("0-2,4,6-7"));
    std::string cpuinfo;
    const int parts[] = {0xd46, 0xd46, 0xd46, 0xd4d, 0xd4d, 0xd47, 0xd47, 0xd4e};
    for (int i = 0; i < 8; ++i) {
        cpuinfo += strf("processor\t: %d\nBogoMIPS\t: 38.40\nFeatures\t: fp asimd asimddp i8mm\nCPU implementer\t: 0x41\n"
                        "CPU part\t: 0x%x\n\n",
                        i, parts[i]);
    }
    const auto cores = parse_cpuinfo_cores(cpuinfo);
    REQUIRE(cores.size() == 8);
    CHECK_EQ(cores.at(7), std::string("Cortex-X3"));
    CHECK_EQ(cluster_label({0, 1, 2}, cores), std::string("Cortex-A510 x3"));
    CHECK_EQ(cluster_label({3, 4, 5, 6}, cores), std::string("Cortex-A715 x2 + Cortex-A710 x2"));
    CHECK_EQ(cluster_label({9}, cores), std::string("cpu9"));
    CHECK_EQ(core_name(0x41, 0xd0d), std::string("Cortex-A77"));
    CHECK_EQ(core_name(0x41, 0xd05), std::string("Cortex-A55"));
}

namespace {

ThermalSample sample(int64_t t_ms, int64_t prime_cap, int64_t gpu_cap, int level, double cpu_temp, double gpu_temp) {
    ThermalSample s;
    s.t_ms = t_ms;
    s.zone_temps = {{1, cpu_temp}, {2, gpu_temp}, {3, 36.0}};
    s.clusters = {ClusterSample{0, 1500000, 2016000, 2016000}, ClusterSample{7, 3000000, prime_cap, 3187200}};
    s.gpu = GpuSample{600000000, gpu_cap, 680000000, 90, level};
    s.battery_c = 33.0;
    s.cooling_states = {{0, level > 0 ? 2 : 0}};
    return s;
}

ThermalTopology topology() {
    ThermalTopology t;
    t.zones = {{1, "cpu-1-0-0", ZoneKind::Cpu}, {2, "gpuss-0", ZoneKind::Gpu}, {3, "skin-msm-therm", ZoneKind::Skin}};
    t.policies = {CpuPolicy{0, {0, 1, 2}, "Cortex-A510 x3", 2016000, 307200},
                  CpuPolicy{7, {7}, "Cortex-X3 x1", 3187200, 595200}};
    t.has_kgsl = true;
    t.gpu_model = "Adreno740v2";
    t.gpu_hw_max_hz = 680000000;
    t.cooling = {CoolingDevice{0, "thermal-cpufreq-7", 20}};
    t.has_battery_temp = true;
    return t;
}

}  // namespace

TEST(throttle_detection) {
    const std::vector<ThermalSample> samples = {
        sample(0, 3187200, 680000000, 0, 60.0, 55.0),
        sample(1000, 2803200, 615000000, 0, 72.0, 63.0),
        sample(2000, 2803200, 615000000, 1, 79.5, 70.0),
        sample(3000, 3187200, 615000000, 0, 70.0, 66.0),
    };
    const auto events = detect_throttle_events(samples);
    REQUIRE(events.size() == 5);
    CHECK_EQ(events[0].domain, std::string("cpu7"));
    CHECK_EQ(events[0].kind, std::string("cap_drop"));
    CHECK_EQ(events[0].from, int64_t(3187200));
    CHECK_EQ(events[0].to, int64_t(2803200));
    CHECK_EQ(events[1].domain, std::string("gpu"));
    CHECK_EQ(events[1].kind, std::string("cap_drop"));
    CHECK_EQ(events[2].kind, std::string("pwrlevel_up"));
    CHECK_EQ(events[2].t_ms, int64_t(2000));
    CHECK_EQ(events[3].kind, std::string("cap_restore"));
    CHECK_EQ(events[4].kind, std::string("pwrlevel_down"));
    const json::Value ev = throttle_event_json(events[0]);
    CHECK_EQ(ev["from_mhz"].as_int(), 3187);
    CHECK_EQ(ev["to_mhz"].as_int(), 2803);

    const json::Value report = summarize_watch(samples, topology(), 1000);
    CHECK(report["throttled"].as_bool());
    CHECK_NEAR(report["categories"]["cpu"]["peak_c"].as_double(), 79.5, 1e-9);
    CHECK_NEAR(report["categories"]["cpu"]["mean_c"].as_double(), 70.4, 0.051);
    CHECK_EQ(report["categories"]["cpu"]["peak_zone"].as_string(), std::string("cpu-1-0-0"));
    CHECK_NEAR(report["categories"]["battery"]["peak_c"].as_double(), 33.0, 1e-9);
    CHECK_EQ(report["clusters"][1]["cap_min_mhz"].as_int(), 2803);
    CHECK_EQ(report["gpu"]["cap_min_mhz"].as_int(), 615);
    CHECK_EQ(report["gpu"]["thermal_pwrlevel_max"].as_int(), 1);
    CHECK_EQ(report["cooling_engaged"].size(), size_t(1));
    CHECK(report["verdict"].as_string().find("Thermal throttling detected") != std::string::npos);
    CHECK_NEAR(report["duration_s"].as_double(), 3.0, 1e-9);
}

TEST(throttle_capped_from_start_and_quiet) {
    std::vector<ThermalSample> capped = {sample(0, 2400000, 680000000, 0, 50, 45), sample(1000, 2400000, 680000000, 0, 51, 46)};
    auto events = detect_throttle_events(capped);
    REQUIRE(events.size() == 1);
    CHECK_EQ(events[0].kind, std::string("capped_at_start"));
    const json::Value r = summarize_watch(capped, topology(), 1000);
    CHECK(!r["throttled"].as_bool());
    CHECK(r["verdict"].as_string().find("capped below hardware max") != std::string::npos);

    std::vector<ThermalSample> quiet = {sample(0, 3187200, 680000000, 0, 45, 40), sample(500, 3187200, 680000000, 0, 46, 41)};
    CHECK(detect_throttle_events(quiet).empty());
    CHECK(summarize_watch(quiet, topology(), 500)["verdict"].as_string().find("No throttling") != std::string::npos);
    const json::Value snap = snapshot_json(quiet[1], topology());
    CHECK_NEAR(snap["cpu_c"].as_double(), 46.0, 1e-9);
    CHECK_EQ(snap["clusters"][1]["label"].as_string(), std::string("Cortex-X3 x1"));
    CHECK(!snap["throttled"].as_bool());
}

// ---- logcat ------------------------------------------------------------------------------

namespace {

const char* kLogcat = R"(--------- beginning of crash
12-22 14:01:02.100  4321  4350 F libc    : Fatal signal 11 (SIGSEGV), code 1 (SEGV_MAPERR), fault addr 0x0 in tid 4350 (UnityMain), pid 4321 (com.example.game)
12-22 14:01:02.300  4400  4400 F DEBUG   : *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** ***
12-22 14:01:02.300  4400  4400 F DEBUG   : Build fingerprint: 'ayn/thor/thor:13/TKQ1/1:user/release-keys'
12-22 14:01:02.300  4400  4400 F DEBUG   : pid: 4321, tid: 4350, name: UnityMain  >>> com.example.game <<<
12-22 14:01:02.300  4400  4400 F DEBUG   : signal 11 (SIGSEGV), code 1 (SEGV_MAPERR), fault addr 0x0000000000000000
12-22 14:01:02.300  4400  4400 F DEBUG   : backtrace:
12-22 14:01:02.300  4400  4400 F DEBUG   :       #00 pc 0000000000a1b2c4  /data/app/com.example.game-1/lib/arm64/libgame.so (Renderer::draw()+132)
12-22 14:01:02.300  4400  4400 F DEBUG   :       #01 pc 0000000000a1b000  /data/app/com.example.game-1/lib/arm64/libgame.so (Engine::tick()+64)
--------- beginning of system
12-22 14:01:03.000  1500  1530 E ActivityManager: ANR in com.example.other (com.example.other/.MainActivity)
12-22 14:01:03.000  1500  1530 E ActivityManager: PID: 5555
12-22 14:01:03.000  1500  1530 E ActivityManager: Reason: Input dispatching timed out
12-22 14:01:04.000  4321  4340 E vulkan  : vkCreateGraphicsPipelines failed: VK_ERROR_OUT_OF_DEVICE_MEMORY
12-22 14:01:04.100  4321  4340 W VALIDATION: Validation Error: [ VUID-vkCmdDraw-None-02699 ] Object 0: handle = 0x1
12-22 14:01:04.200  4321  4340 W VALIDATION: Validation Error: [ VUID-vkCmdDraw-None-02699 ] Object 0: handle = 0x1
12-22 14:01:05.000  4321  4341 E AndroidRuntime: FATAL EXCEPTION: GLThread 12
12-22 14:01:05.000  4321  4341 E AndroidRuntime: Process: com.example.game, PID: 4321
12-22 14:01:05.000  4321  4341 E AndroidRuntime: java.lang.IllegalStateException: surface lost
12-22 14:01:05.000  4321  4341 E AndroidRuntime: 	at com.example.game.Render.onDraw(Render.java:42)
12-22 14:01:06.000  4321  4340 E libEGL  : eglMakeCurrent: EGL_BAD_SURFACE
12-22 14:01:06.500   700   700 I lowmemorykiller: Kill 'com.example.bg' (6666), uid 10123, oom_score_adj 900 to free 120000kB
12-22 14:01:07.000  4321  4340 I Unity   : frame 1200
)";

const Incident* find_kind(const std::vector<Incident>& v, const std::string& kind, size_t nth = 0) {
    for (const Incident& i : v) {
        if (i.kind == kind && nth-- == 0) return &i;
    }
    return nullptr;
}

}  // namespace

TEST(cpufreq_range_fallbacks) {
    // AYN Thor as the shell user: cpuinfo_min_freq and scaling_min_freq are
    // unreadable and the available list leaves out the boost level.
    PolicyFreqFiles big;
    big.cpuinfo_max = "2803200\n";
    big.available = "499200 614400 1497600 2592000 2707200 \n";
    auto [lo, hi] = policy_hw_range(big);
    CHECK_EQ(lo, int64_t(499200));
    CHECK_EQ(hi, int64_t(2803200));

    PolicyFreqFiles all;
    all.cpuinfo_min = "307200";
    all.cpuinfo_max = "2016000";
    all.available = "441600 2016000";
    std::tie(lo, hi) = policy_hw_range(all);
    CHECK_EQ(lo, int64_t(307200));
    CHECK_EQ(hi, int64_t(2016000));

    // Without cpuinfo_max_freq the table supplies the max.
    PolicyFreqFiles table_only;
    table_only.available = "595200 2956800 729600";
    std::tie(lo, hi) = policy_hw_range(table_only);
    CHECK_EQ(lo, int64_t(595200));
    CHECK_EQ(hi, int64_t(2956800));

    // time_in_state lists boost levels even with boost off: min only, unless nothing else is known.
    PolicyFreqFiles stats;
    stats.cpuinfo_max = "2803200";
    stats.time_in_state = "499200 100\n2803200 5\n3014400 0\n";
    std::tie(lo, hi) = policy_hw_range(stats);
    CHECK_EQ(lo, int64_t(499200));
    CHECK_EQ(hi, int64_t(2803200));
    stats.cpuinfo_max.clear();
    std::tie(lo, hi) = policy_hw_range(stats);
    CHECK_EQ(hi, int64_t(3014400));

    PolicyFreqFiles scaling_min_only;
    scaling_min_only.scaling_min = "300000";
    std::tie(lo, hi) = policy_hw_range(scaling_min_only);
    CHECK_EQ(lo, int64_t(300000));
    CHECK_EQ(hi, int64_t(0));
    std::tie(lo, hi) = policy_hw_range(PolicyFreqFiles{});
    CHECK_EQ(lo, int64_t(0));
    CHECK_EQ(hi, int64_t(0));
}

TEST(logcat_line_parsing) {
    auto l = parse_logcat_line("12-22 14:01:05.000  4321  4341 E AndroidRuntime: FATAL EXCEPTION: GLThread 12");
    REQUIRE(l.has_value());
    CHECK_EQ(l->time, std::string("12-22 14:01:05.000"));
    CHECK_EQ(l->pid, 4321);
    CHECK_EQ(l->tid, 4341);
    CHECK_EQ(l->priority, 'E');
    CHECK_EQ(l->tag, std::string("AndroidRuntime"));
    CHECK_EQ(l->message, std::string("FATAL EXCEPTION: GLThread 12"));
    auto spaced = parse_logcat_line("12-22 14:01:02.100  4321  4350 F libc    : Fatal signal 6");
    REQUIRE(spaced.has_value());
    CHECK_EQ(spaced->tag, std::string("libc"));
    CHECK(!parse_logcat_line("--------- beginning of crash"));
    CHECK(!parse_logcat_line("garbage"));
    CHECK_EQ(parse_logcat(kLogcat).size(), size_t(21));
}

TEST(logcat_incident_extraction) {
    const auto lines = parse_logcat(kLogcat);
    const auto all = extract_incidents(lines, "", {});
    const Incident* native = find_kind(all, "native_crash");
    REQUIRE(native != nullptr);
    CHECK_EQ(native->pid, 4321);
    CHECK_EQ(native->process, std::string("com.example.game"));
    CHECK(native->headline.find("SIGSEGV") != std::string::npos);
    REQUIRE(native->details.size() >= 3);
    CHECK(native->details[0].rfind("signal 11", 0) == 0);
    CHECK(native->details[1].find("Renderer::draw()") != std::string::npos);
    CHECK(find_kind(all, "native_crash", 1) == nullptr);  // libc + tombstone merged

    const Incident* anr = find_kind(all, "anr");
    REQUIRE(anr != nullptr);
    CHECK_EQ(anr->process, std::string("com.example.other"));
    CHECK_EQ(anr->pid, 5555);
    CHECK(anr->headline.find("Input dispatching timed out") != std::string::npos);

    const Incident* vk = find_kind(all, "vulkan_error");
    REQUIRE(vk != nullptr);
    CHECK(vk->headline.find("VK_ERROR_OUT_OF_DEVICE_MEMORY") != std::string::npos);
    const Incident* vuid = find_kind(all, "vulkan_error", 1);
    REQUIRE(vuid != nullptr);
    CHECK_EQ(vuid->count, 2);

    const Incident* java = find_kind(all, "java_crash");
    REQUIRE(java != nullptr);
    CHECK_EQ(java->process, std::string("com.example.game"));
    CHECK_EQ(java->headline, std::string("java.lang.IllegalStateException: surface lost"));
    CHECK(!java->details.empty());

    CHECK(find_kind(all, "gles_error") != nullptr);
    const Incident* lmk = find_kind(all, "low_memory_kill");
    REQUIRE(lmk != nullptr);
    CHECK_EQ(lmk->process, std::string("com.example.bg"));
    // Non-kill lmkd status lines from the AYN Thor must not be flagged as kills.
    const auto non_kills = parse_logcat(
        "12-22 07:45:53.499   512   512 E lmkd    : Not killing for medium pressure event trigger\n"
        "12-22 07:45:53.736   512   512 E lmkd    : Not killing for medium pressure event polling check\n");
    CHECK(extract_incidents(non_kills, "", {}).empty());

    const auto pids = pids_from_log(lines, "com.example.game");
    REQUIRE(!pids.empty());
    CHECK_EQ(pids[0], 4321);
    const auto game = extract_incidents(lines, "com.example.game", pids);
    CHECK(find_kind(game, "native_crash") != nullptr);
    CHECK(find_kind(game, "java_crash") != nullptr);
    CHECK(find_kind(game, "gles_error") != nullptr);
    CHECK(find_kind(game, "anr") == nullptr);
    CHECK(find_kind(game, "low_memory_kill") == nullptr);
    const json::Value j = incident_json(*native);
    CHECK_EQ(j["kind"].as_string(), std::string("native_crash"));
    CHECK(j["details"].size() >= 3);
}

// ---- tool calls ----------------------------------------------------------------------------

TEST(qwen_json_tool_calls) {
    const auto ext = ag::extract_xml_tool_calls(
        "Let me check.\n<tool_call>\n{\"name\": \"frame_stats\", \"arguments\": {\"package\": \"com.x\", \"wait_sec\": 5}}\n"
        "</tool_call>\n<tool_call>\n{\"name\": \"thermal_watch\", \"arguments\": {}}\n</tool_call>",
        {});
    REQUIRE(ext.calls.size() == 2);
    CHECK_EQ(ext.calls[0].name, std::string("frame_stats"));
    CHECK_EQ(ext.calls[0].arguments["package"].as_string(), std::string("com.x"));
    CHECK_EQ(ext.calls[0].arguments["wait_sec"].as_int(), 5);
    CHECK(ext.calls[0].error.empty());
    CHECK(!ext.calls[0].id.empty());
    CHECK(ext.calls[0].id != ext.calls[1].id);
    CHECK_EQ(ext.calls[1].name, std::string("thermal_watch"));
    CHECK_EQ(ext.text, std::string("Let me check."));
}

TEST(qwen3_coder_function_blocks) {
    const auto ext = ag::extract_xml_tool_calls(
        "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.cpp\n</parameter>\n<parameter=start_line>\n10\n"
        "</parameter>\n<parameter=content>\nline one\n  line two\n</parameter>\n</function>\n</tool_call>",
        {});
    REQUIRE(ext.calls.size() == 1);
    CHECK_EQ(ext.calls[0].name, std::string("read_file"));
    CHECK_EQ(ext.calls[0].arguments["path"].as_string(), std::string("src/main.cpp"));
    CHECK(ext.calls[0].arguments["start_line"].is_int());
    CHECK_EQ(ext.calls[0].arguments["start_line"].as_int(), 10);
    CHECK_EQ(ext.calls[0].arguments["content"].as_string(), std::string("line one\n  line two"));
    CHECK(ext.text.empty());
    const auto bare = ag::extract_xml_tool_calls("<function=device_probe>\n</function>\n</tool_call> done", {});
    REQUIRE(bare.calls.size() == 1);
    CHECK_EQ(bare.calls[0].name, std::string("device_probe"));
    CHECK_EQ(bare.text, std::string("done"));
}

TEST(think_blocks_and_bare_calls) {
    auto [r1, t1] = ag::split_think("<think>check clocks first</think>\nThe GPU is capped.");
    CHECK_EQ(r1, std::string("check clocks first"));
    CHECK_EQ(t1, std::string("The GPU is capped."));
    auto [r2, t2] = ag::split_think("reasoning only in output</think>\n\nfinal answer");
    CHECK_EQ(r2, std::string("reasoning only in output"));
    CHECK_EQ(t2, std::string("final answer"));
    auto [r3, t3] = ag::split_think("plain");
    CHECK(r3.empty());
    CHECK_EQ(t3, std::string("plain"));

    const std::vector<std::string> known = {"device_probe", "frame_stats"};
    auto bare = ag::extract_xml_tool_calls("```json\n{\"name\": \"frame_stats\", \"parameters\": {\"package\": \"a.b\"}}\n```", known);
    REQUIRE(bare.calls.size() == 1);
    CHECK_EQ(bare.calls[0].arguments["package"].as_string(), std::string("a.b"));
    CHECK(bare.text.empty());
    auto unknown = ag::extract_xml_tool_calls("{\"name\": \"rm_rf\", \"arguments\": {}}", known);
    CHECK(unknown.calls.empty());
    CHECK_EQ(unknown.text, std::string("{\"name\": \"rm_rf\", \"arguments\": {}}"));
    auto llama = ag::extract_xml_tool_calls("<|python_tag|>{\"name\": \"device_probe\", \"parameters\": {}}", known);
    REQUIRE(llama.calls.size() == 1);
    auto with_reason = ag::extract_xml_tool_calls("<think>plan</think><tool_call>{\"name\":\"device_probe\"}</tool_call>", {});
    REQUIRE(with_reason.calls.size() == 1);
    CHECK_EQ(with_reason.reasoning, std::string("plan"));
    CHECK(with_reason.calls[0].arguments.is_object());

    auto broken = ag::extract_xml_tool_calls("<tool_call>{not json at all</tool_call>", {});
    REQUIRE(broken.calls.size() == 1);
    CHECK(!broken.calls[0].error.empty());
    CHECK(ag::has_tool_call_markup("x <tool_call> y"));
    CHECK(!ag::has_tool_call_markup("plain text"));
}

TEST(lenient_json_and_openai_tool_calls) {
    auto v = ag::parse_lenient_json("```json\n{\"a\": 1, \"b\": [1, 2,],}\n```");
    REQUIRE(v.has_value());
    CHECK_EQ((*v)["b"].size(), size_t(2));
    auto embedded = ag::parse_lenient_json("Sure! {\"x\": {\"y\": \"}\"}} trailing");
    REQUIRE(embedded.has_value());
    CHECK_EQ((*embedded)["x"]["y"].as_string(), std::string("}"));
    auto py = ag::parse_lenient_json("{'path': 'a.txt', 'recursive': True, 'max': None}");
    REQUIRE(py.has_value());
    CHECK((*py)["recursive"].as_bool());
    CHECK((*py)["max"].is_null());
    CHECK(!ag::parse_lenient_json("not json").has_value());

    const json::Value calls = *json::parse(
        R"([{"id":"call_1","type":"function","function":{"name":"thermal_watch","arguments":"{\"duration_sec\": 10}"}},
            {"id":"call_2","type":"function","function":{"name":"device_probe","arguments":""}},
            {"id":"call_3","type":"function","function":{"name":"read_file","arguments":{"path":"x"}}},
            {"id":"call_4","type":"function","function":{"name":"grep_files","arguments":"{\"pattern\": "}}])");
    const auto parsed = ag::parse_openai_tool_calls(calls);
    REQUIRE(parsed.size() == 4);
    CHECK_EQ(parsed[0].id, std::string("call_1"));
    CHECK_EQ(parsed[0].arguments["duration_sec"].as_int(), 10);
    CHECK(parsed[1].arguments.is_object());
    CHECK(parsed[1].error.empty());
    CHECK_EQ(parsed[2].arguments["path"].as_string(), std::string("x"));
    CHECK(!parsed[3].error.empty());
}

TEST(openai_stream_assembly) {
    ag::OpenAiStream s;
    std::string streamed, reasoning;
    ag::StreamSink sink{[&](std::string_view t) { streamed += t; }, [&](std::string_view t) { reasoning += t; }};
    const char* chunks[] = {
        R"({"choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"thinking"}}]})",
        R"({"choices":[{"index":0,"delta":{"content":"Checking "}}]})",
        R"({"choices":[{"index":0,"delta":{"content":"now."}}]})",
        R"({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"frame_stats","arguments":""}}]}}]})",
        R"({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"pa"}}]}}]})",
        R"({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ckage\": \"com.x\"}"}}]}}]})",
        R"({"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","function":{"name":"thermal_watch","arguments":"{}"}}]}}]})",
        R"({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]})",
        R"({"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":40}})",
    };
    for (const char* c : chunks) s.feed(*json::parse(c), &sink);
    const ag::ChatResult r = s.finish();
    CHECK_EQ(r.content, std::string("Checking now."));
    CHECK_EQ(streamed, std::string("Checking now."));
    CHECK_EQ(r.reasoning, std::string("thinking"));
    CHECK_EQ(reasoning, std::string("thinking"));
    REQUIRE(r.tool_calls.size() == 2);
    CHECK_EQ(r.tool_calls[0].id, std::string("call_a"));
    CHECK_EQ(r.tool_calls[0].arguments["package"].as_string(), std::string("com.x"));
    CHECK_EQ(r.tool_calls[1].name, std::string("thermal_watch"));
    CHECK_EQ(r.finish_reason, std::string("tool_calls"));
    CHECK_EQ(r.prompt_tokens, int64_t(1200));
    CHECK_EQ(r.completion_tokens, int64_t(40));
}

TEST(anthropic_stream_assembly) {
    ag::AnthropicStream s;
    std::string streamed;
    ag::StreamSink sink{[&](std::string_view t) { streamed += t; }, nullptr};
    const char* events[] = {
        R"({"type":"message_start","message":{"usage":{"input_tokens":900}}})",
        R"({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})",
        R"({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Let me "}})",
        R"({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"look."}})",
        R"({"type":"content_block_stop","index":0})",
        R"({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"logcat_inspect","input":{}}})",
        R"({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"errors_"}})",
        R"({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"only\": true}"}})",
        R"({"type":"content_block_stop","index":1})",
        R"({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":55}})",
        R"({"type":"message_stop"})",
    };
    for (const char* e : events) s.feed(*json::parse(e), &sink);
    const ag::ChatResult r = s.finish();
    CHECK_EQ(r.content, std::string("Let me look."));
    CHECK_EQ(streamed, std::string("Let me look."));
    REQUIRE(r.tool_calls.size() == 1);
    CHECK_EQ(r.tool_calls[0].id, std::string("toolu_1"));
    CHECK(r.tool_calls[0].arguments["errors_only"].as_bool());
    CHECK_EQ(r.finish_reason, std::string("tool_use"));
    CHECK_EQ(r.prompt_tokens, int64_t(900));
    CHECK_EQ(r.completion_tokens, int64_t(55));
}

TEST(stream_filter_hides_markup) {
    std::string content, reasoning;
    ag::StreamFilter f([&](std::string_view s) { content += s; }, [&](std::string_view s) { reasoning += s; });
    for (const char* piece : {"Hello <thi", "nk>secret plan</th", "ink> world <tool_c", "all>{\"name\":\"x\"}</tool",
                              "_call> done <b>bold</b> a<b", " 3 <", "/think> tail <functi", "on=x>p</function>!"}) {
        f.feed(piece);
    }
    f.finish();
    CHECK_EQ(content, std::string("Hello  world  done <b>bold</b> a<b 3  tail !"));
    CHECK_EQ(reasoning, std::string("secret plan"));
    std::string c2;
    ag::StreamFilter g([&](std::string_view s) { c2 += s; }, nullptr);
    g.feed("x < y and <t");
    g.finish();
    CHECK_EQ(c2, std::string("x < y and <t"));
}

// ---- request building --------------------------------------------------------------------

namespace {

std::vector<ag::Message> sample_conversation() {
    std::vector<ag::Message> m(5);
    m[0].role = ag::Role::System;
    m[0].content = "You are Sledge.";
    m[1].role = ag::Role::User;
    m[1].content = "How hot is it?";
    m[2].role = ag::Role::Assistant;
    m[2].content = "Checking.";
    ag::ToolCall call;
    call.id = "call_1";
    call.name = "thermal_watch";
    call.arguments = json::obj({{"duration_sec", 5}});
    m[2].tool_calls.push_back(call);
    m[3].role = ag::Role::Tool;
    m[3].tool_call_id = "call_1";
    m[3].tool_name = "thermal_watch";
    m[3].content = R"({"verdict":"No throttling detected"})";
    m[4].role = ag::Role::User;
    m[4].content = "Thanks";
    return m;
}

json::Value one_tool() {
    return *json::parse(R"([{"type":"function","function":{"name":"thermal_watch","description":"temps",
        "parameters":{"type":"object","properties":{"duration_sec":{"type":"number"}}}}}])");
}

}  // namespace

TEST(openai_request_native_and_xml) {
    LlmSettings s;
    s.provider = "openai";
    s.model = "gpt-test";
    s.tool_mode = "native";
    finalize_llm(s);
    const json::Value native = ag::LlmClient(s).build_request(sample_conversation(), one_tool(), true);
    CHECK_EQ(native["model"].as_string(), std::string("gpt-test"));
    CHECK(native.contains("max_completion_tokens"));
    CHECK(!native.contains("max_tokens"));
    CHECK(!native.contains("temperature"));
    CHECK(native["stream_options"]["include_usage"].as_bool());
    CHECK_EQ(native["tools"].size(), size_t(1));
    CHECK_EQ(native["messages"][2]["tool_calls"][0]["function"]["arguments"].as_string(), std::string(R"({"duration_sec":5})"));
    CHECK_EQ(native["messages"][3]["role"].as_string(), std::string("tool"));
    CHECK_EQ(native["messages"][3]["tool_call_id"].as_string(), std::string("call_1"));

    LlmSettings local;
    finalize_llm(local);
    CHECK_EQ(local.provider, std::string("local"));
    CHECK_EQ(local.tool_mode, std::string("xml"));
    CHECK_EQ(local.api_url, std::string("http://127.0.0.1:8080/v1/chat/completions"));
    const json::Value xml = ag::LlmClient(local).build_request(sample_conversation(), one_tool(), false);
    CHECK(!xml.contains("tools"));
    CHECK(!xml.contains("model"));
    CHECK_NEAR(xml["temperature"].as_double(), 0.2, 1e-12);
    CHECK(xml.contains("max_tokens"));
    const std::string& sys = xml["messages"][0]["content"].as_string();
    CHECK(sys.find("<tools>") != std::string::npos);
    CHECK(sys.find("\"thermal_watch\"") != std::string::npos);
    CHECK(xml["messages"][2]["content"].as_string().find("<tool_call>") != std::string::npos);
    CHECK_EQ(xml["messages"][3]["role"].as_string(), std::string("user"));
    CHECK(xml["messages"][3]["content"].as_string().find("<tool_response>") == 0);
    CHECK_EQ(xml["messages"].size(), size_t(5));

    LlmSettings auto_local;
    auto_local.tool_mode = "auto";
    finalize_llm(auto_local);
    CHECK_EQ(auto_local.tool_mode, std::string("xml"));
    LlmSettings auto_remote;
    auto_remote.provider = "anthropic";
    auto_remote.tool_mode = "auto";
    finalize_llm(auto_remote);
    CHECK_EQ(auto_remote.tool_mode, std::string("native"));
}

TEST(anthropic_request) {
    LlmSettings s;
    s.provider = "anthropic";
    s.model = "claude-test";
    finalize_llm(s);
    CHECK_EQ(s.api_url, std::string("https://api.anthropic.com/v1/messages"));
    const ag::LlmClient client(s);
    const json::Value req = client.build_request(sample_conversation(), one_tool(), true);
    CHECK_EQ(req["system"].as_string(), std::string("You are Sledge."));
    REQUIRE(req["messages"].size() == 3);
    CHECK_EQ(req["messages"][0]["role"].as_string(), std::string("user"));
    const json::Value& assistant = req["messages"][1];
    CHECK_EQ(assistant["content"][0]["type"].as_string(), std::string("text"));
    CHECK_EQ(assistant["content"][1]["type"].as_string(), std::string("tool_use"));
    CHECK_EQ(assistant["content"][1]["input"]["duration_sec"].as_int(), 5);
    const json::Value& user = req["messages"][2];
    CHECK_EQ(user["content"][0]["type"].as_string(), std::string("tool_result"));
    CHECK_EQ(user["content"][0]["tool_use_id"].as_string(), std::string("call_1"));
    CHECK_EQ(user["content"][1]["text"].as_string(), std::string("Thanks"));
    CHECK_EQ(req["tools"][0]["input_schema"]["type"].as_string(), std::string("object"));
    bool has_version = false;
    for (const auto& h : client.request_headers(true)) has_version = has_version || h.name == "anthropic-version";
    CHECK(has_version);
}

TEST(response_parsing_and_postprocess) {
    const json::Value openai = *json::parse(
        R"({"choices":[{"message":{"role":"assistant","content":"<think>hmm</think>Answer <tool_call>{\"name\":\"device_probe\",\"arguments\":{}}</tool_call>"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":10,"completion_tokens":5}})");
    ag::ChatResult r = ag::LlmClient::parse_openai_response(openai);
    CHECK_EQ(r.prompt_tokens, int64_t(10));
    LlmSettings s;
    s.provider = "local";
    s.tool_mode = "native";  // markup in content is still recognized as a fallback
    finalize_llm(s);
    ag::LlmClient(s).postprocess(r, one_tool());
    CHECK_EQ(r.reasoning, std::string("hmm"));
    CHECK_EQ(r.content, std::string("Answer"));
    REQUIRE(r.tool_calls.size() == 1);
    CHECK_EQ(r.tool_calls[0].name, std::string("device_probe"));

    const json::Value anth = *json::parse(
        R"({"type":"message","content":[{"type":"text","text":"ok"},{"type":"tool_use","id":"t1","name":"thermal_watch","input":{"duration_sec":3}}],
            "stop_reason":"tool_use","usage":{"input_tokens":7,"output_tokens":3}})");
    const ag::ChatResult a = ag::LlmClient::parse_anthropic_response(anth);
    CHECK_EQ(a.content, std::string("ok"));
    REQUIRE(a.tool_calls.size() == 1);
    CHECK_EQ(a.tool_calls[0].arguments["duration_sec"].as_int(), 3);
    CHECK(ag::api_error_message(401, R"({"error":{"message":"bad key"}})").find("bad key") != std::string::npos);
    CHECK(ag::api_error_message(500, "plain failure").find("HTTP 500: plain failure") == 0);
}

// ---- config ------------------------------------------------------------------------------

TEST(endpoint_normalization) {
    CHECK_EQ(normalize_endpoint("http://127.0.0.1:8080", false), std::string("http://127.0.0.1:8080/v1/chat/completions"));
    CHECK_EQ(normalize_endpoint("http://127.0.0.1:8080/v1/", false), std::string("http://127.0.0.1:8080/v1/chat/completions"));
    CHECK_EQ(normalize_endpoint("https://openrouter.ai/api/v1", false),
             std::string("https://openrouter.ai/api/v1/chat/completions"));
    CHECK_EQ(normalize_endpoint("https://api.anthropic.com/v1", true), std::string("https://api.anthropic.com/v1/messages"));
    CHECK_EQ(normalize_endpoint("http://host:1234/custom/path", false), std::string("http://host:1234/custom/path"));
    CHECK_EQ(infer_provider("https://api.anthropic.com/v1/messages"), std::string("anthropic"));
    CHECK_EQ(infer_provider("http://192.168.1.10:8080/v1"), std::string("local"));
    CHECK_EQ(infer_provider("https://example.com/v1"), std::string("custom"));
}

TEST(config_file_profiles_and_env) {
    const std::string dir = temp_dir() + "/sledge-test-config-" + std::to_string(::getpid());
    make_dirs(dir);
    const std::string path = dir + "/config.json";
    write_file_atomic(path, R"({
      // comments and trailing commas are fine
      "provider": "local",
      "api_url": "http://127.0.0.1:9000",
      "approval": "deny",
      "max_turns": 7,
      "profiles": {
        "claude": {"provider": "anthropic", "model": "claude-x", "api_key_env": "SLEDGE_TEST_KEY"},
      },
    })");
    ::setenv("SLEDGE_TEST_KEY", "sk-test-123456789", 1);
    ConfigOverrides ov;
    ov.config_path = path;
    Config cfg = load_config(ov);
    CHECK(cfg.warnings.empty());
    CHECK_EQ(cfg.llm.api_url, std::string("http://127.0.0.1:9000/v1/chat/completions"));
    CHECK_EQ(cfg.approval, std::string("deny"));
    CHECK_EQ(cfg.max_turns, 7);
    std::string err;
    REQUIRE(apply_profile(cfg, "claude", &err));
    CHECK_EQ(cfg.llm.provider, std::string("anthropic"));
    CHECK_EQ(cfg.llm.api_url, std::string("https://api.anthropic.com/v1/messages"));
    CHECK_EQ(cfg.llm.api_key, std::string("sk-test-123456789"));
    CHECK_EQ(cfg.llm.tool_mode, std::string("native"));
    CHECK(!apply_profile(cfg, "nope", &err));
    CHECK(err.find("claude") != std::string::npos);
    const json::Value shown = config_json(cfg, true);
    CHECK_EQ(shown["llm"]["api_key"].as_string(), std::string("****6789"));

    ov.profile = "claude";
    ov.model = "claude-y";
    Config with_profile = load_config(ov);
    CHECK_EQ(with_profile.llm.model, std::string("claude-y"));
    CHECK_EQ(with_profile.profile, std::string("claude"));
    ::unsetenv("SLEDGE_TEST_KEY");
    std::filesystem::remove_all(dir);
}

// ---- tools: registry, workspace, perfetto -----------------------------------------------------

TEST(argument_coercion) {
    const ToolRegistry reg = build_default_registry();
    const ToolSpec* fs = reg.find("frame_stats");
    REQUIRE(fs != nullptr);
    std::string err;
    const json::Value args = coerce_arguments(fs->parameters, *json::parse(R"({"wait_sec":"7.5","reset":"false","package":12})"), &err);
    CHECK(err.empty());
    CHECK(args["wait_sec"].is_double());
    CHECK_NEAR(args["wait_sec"].as_double(), 7.5, 0);
    CHECK(args["reset"].is_bool());
    CHECK(!args["reset"].as_bool());
    CHECK_EQ(args["package"].as_string(), std::string("12"));
    const ToolSpec* rf = reg.find("read_file");
    REQUIRE(rf != nullptr);
    coerce_arguments(rf->parameters, json::Value::object(), &err);
    CHECK(err.find("path") != std::string::npos);
    err.clear();
    const json::Value from_string = coerce_arguments(rf->parameters, json::Value(R"({"path":"a"})"), &err);
    CHECK_EQ(from_string["path"].as_string(), std::string("a"));
    CHECK_EQ(reg.approval_reason("shell_exec", *json::parse(R"({"command":"ls"})")), std::string("run: ls"));
    CHECK(reg.approval_reason("read_file", *json::parse(R"({"path":"a"})")).empty());
    CHECK(reg.approval_reason("app_control", *json::parse(R"({"action":"launch","package":"x"})")).empty());
    CHECK(!reg.approval_reason("app_control", *json::parse(R"({"action":"uninstall","package":"x"})")).empty());
    CHECK_EQ(reg.openai_tools().size(), reg.tools().size());
}

TEST(workspace_file_tools) {
    namespace fs = std::filesystem;
    const fs::path root = fs::path(temp_dir()) / ("sledge-test-ws-" + std::to_string(::getpid()));
    const fs::path outside = fs::path(temp_dir()) / ("sledge-test-out-" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::remove_all(outside);
    fs::create_directories(root / "src");
    fs::create_directories(root / "build-android");
    fs::create_directories(outside);
    const Workspace ws(root.string());

    json::Value w = ws.write_file("src/main.cpp", "int main() {\n  return 0;\n}\n");
    CHECK(!w.contains("error"));
    CHECK(w["created"].as_bool());
    json::Value r = ws.read_file("src/main.cpp", 2, 1);
    CHECK_EQ(r["total_lines"].as_int(), 3);
    CHECK_EQ(r["content"].as_string(), std::string("     2\t  return 0;\n"));
    CHECK_EQ(r["next_start_line"].as_int(), 3);

    json::Value e = ws.edit_file("src/main.cpp", "return 0;", "return 42;", false);
    CHECK_EQ(e["replacements"].as_int(), 1);
    CHECK_EQ(e["first_line"].as_int(), 2);
    ws.write_file("src/dup.txt", "a\na\n");
    CHECK(ws.edit_file("src/dup.txt", "a", "b", false).contains("error"));
    CHECK_EQ(ws.edit_file("src/dup.txt", "a", "b", true)["replacements"].as_int(), 2);
    CHECK(ws.edit_file("src/dup.txt", "zzz", "b", false)["error"].as_string().find("not found") != std::string::npos);

    const json::Value g = ws.grep_files("return \\d+", ".", "*.cpp", false, 10);
    REQUIRE(g["matches"].size() == 1);
    CHECK_EQ(g["matches"][0].as_string(), std::string("src/main.cpp:2: return 42;"));
    const json::Value literal = ws.grep_files("return (", ".", "", false, 10);
    CHECK(literal.contains("note"));

    const json::Value ls = ws.list_files(".", true, 50);
    bool saw_main = false, saw_build_skipped = false;
    for (const json::Value& entry : ls["entries"].as_array()) {
        saw_main = saw_main || entry.as_string().rfind("src/main.cpp", 0) == 0;
        saw_build_skipped = saw_build_skipped || entry.as_string() == "build-android/  (skipped)";
    }
    CHECK(saw_main);
    CHECK(saw_build_skipped);

    // Writes outside the workspace are refused, including through symlinks.
    CHECK(ws.write_file("../escape.txt", "x").contains("error"));
    CHECK(ws.write_file((outside / "abs.txt").string(), "x").contains("error"));
    fs::create_directory_symlink(outside, root / "link");
    CHECK(ws.write_file("link/through.txt", "x").contains("error"));
    CHECK(!fs::exists(outside / "through.txt"));
    // Reads may go anywhere (sysfs, NDK headers, ...).
    write_file_atomic((outside / "readable.txt").string(), "hello\n");
    CHECK(!ws.read_file((outside / "readable.txt").string(), 1, 10).contains("error"));
    const Workspace open_ws(root.string(), true);
    CHECK(!open_ws.write_file((outside / "abs.txt").string(), "x").contains("error"));

    fs::remove_all(root);
    fs::remove_all(outside);
}

TEST(workspace_hides_config_file) {
    namespace fs = std::filesystem;
    const fs::path root = fs::path(temp_dir()) / ("sledge-test-priv-" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root / "conf");
    const fs::path config = root / "conf" / "config.json";
    REQUIRE(write_file_atomic(config.string(), "{\"api_key\": \"sk-secret-value\"}\n"));
    write_file_atomic((root / "notes.txt").string(), "sk-public-note\n");
    const fs::path missing = root / "later" / "config.json";
    const Workspace ws(root.string(), false, {config.string(), missing.string(), ""});

    CHECK(ws.is_private(config.string()));
    CHECK(!ws.is_private((root / "notes.txt").string()));
    const json::Value r = ws.read_file("conf/config.json", 1, 10);
    CHECK(r["error"].as_string().find("config file") != std::string::npos);
    CHECK(!r.contains("content"));
    CHECK(ws.read_file("conf/../conf/config.json", 1, 10).contains("error"));
    CHECK(ws.read_file(config.string(), 1, 10).contains("error"));

    // Symlinks and hard links lead to the same file and are refused too.
    fs::create_symlink(config, root / "alias.json");
    CHECK(ws.read_file("alias.json", 1, 10).contains("error"));
    fs::create_hard_link(config, root / "hard.json");
    CHECK(ws.read_file("hard.json", 1, 10).contains("error"));

    // Searches skip it and say so; other files still match.
    const json::Value g = ws.grep_files("sk-", ".", "", false, 20);
    CHECK_EQ(g["matches"].size(), size_t(1));
    CHECK(g["matches"][0].as_string().rfind("notes.txt:1:", 0) == 0);
    CHECK(g["note"].as_string().find("config file") != std::string::npos);
    CHECK(ws.grep_files("sk-", "conf/config.json", "", false, 20).contains("error"));

    // No writes or edits, and no creating it where it does not exist yet.
    CHECK(ws.write_file("conf/config.json", "{}").contains("error"));
    CHECK(ws.edit_file("alias.json", "sk-secret-value", "x", false).contains("error"));
    CHECK(ws.write_file("later/config.json", "{}").contains("error"));
    CHECK(!fs::exists(missing));
    CHECK_EQ(*read_text_file(config.string()), std::string("{\"api_key\": \"sk-secret-value\"}\n"));
    const Workspace open_ws(root.string(), true, {config.string()});
    CHECK(open_ws.write_file(config.string(), "{}").contains("error"));

    fs::remove_all(root);
}

TEST(perfetto_config_contents) {
    PerfettoOptions o;
    o.package = "com.example.game";
    o.duration_sec = 15;
    o.buffer_mb = 64;
    const std::string c = build_perfetto_config(o);
    for (const char* needle : {"name: \"linux.ftrace\"", "ftrace_events: \"sched/sched_switch\"",
                               "ftrace_events: \"power/gpu_frequency\"", "ftrace_events: \"power/cpu_frequency\"",
                               "atrace_categories: \"gfx\"", "atrace_categories: \"view\"", "atrace_categories: \"dalvik\"",
                               "atrace_apps: \"com.example.game\"", "name: \"linux.process_stats\"",
                               "name: \"android.surfaceflinger.frametimeline\"", "meminfo_counters: MEMINFO_MEM_AVAILABLE",
                               "duration_ms: 15000", "write_into_file: true", "size_kb: 57344"}) {
        if (c.find(needle) == std::string::npos) sledge_test::report(__FILE__, __LINE__, std::string("missing: ") + needle);
    }
    int depth = 0;
    for (char ch : c) {
        if (ch == '{') ++depth;
        if (ch == '}') --depth;
        CHECK(depth >= 0);
    }
    CHECK_EQ(depth, 0);
    o.package.clear();
    CHECK(build_perfetto_config(o).find("atrace_apps") == std::string::npos);
}

// ---- device probe parsers ---------------------------------------------------------------------

TEST(probe_parsers) {
    const json::Value mem = parse_meminfo("MemTotal:       15944260 kB\nMemFree:          812340 kB\n"
                                          "MemAvailable:    9216000 kB\nCached:          4000000 kB\n"
                                          "SwapTotal:       4194300 kB\nSwapFree:        4194300 kB\n");
    CHECK_EQ(mem["total_mb"].as_int(), 15570);
    CHECK_EQ(mem["available_mb"].as_int(), 9000);
    CHECK_NEAR(mem["used_pct"].as_double(), 42.2, 0.05);
    CHECK_EQ(decode_gles_version("196610"), std::string("3.2"));
    CHECK(decode_gles_version("").empty());
    CHECK_EQ(identity_name(2000, false, true), std::string("shizuku (shell uid)"));
    CHECK_EQ(identity_name(10234, true, false), std::string("termux (app uid)"));

    const char* display = R"(Logical Displays: size=2
  Display 0:
    mBaseDisplayInfo=DisplayInfo{"Built-in Screen", displayId 0, displayGroupId 0, FLAG_SECURE, real 1080 x 1920, largest app 1080 x 1920, appVsyncOff 7500000, mode 2, defaultMode 1, modes [{id=1, width=1080, height=1920, fps=60.0, alternativeRefreshRates=[]}, {id=2, width=1080, height=1920, fps=120.00001, alternativeRefreshRates=[]}], rotation 0, state ON, type INTERNAL, density 420 (409.4 x 411.4) dpi}
    mOverrideDisplayInfo=DisplayInfo{"Built-in Screen", displayId 0, real 1080 x 1920, mode 2, modes [{id=2, width=1080, height=1920, fps=120.00001}], state ON, type INTERNAL, density 420}
  Display 2:
    mBaseDisplayInfo=DisplayInfo{"Second Screen", displayId 2, real 1240 x 1080, mode 5, modes [{id=5, width=1240, height=1080, fps=60.000004}], state ON, type INTERNAL, density 320}
)";
    const json::Value d = parse_display_info(display);
    REQUIRE(d.size() == 2);
    CHECK_EQ(d[0]["width"].as_int(), 1080);
    CHECK_EQ(d[0]["height"].as_int(), 1920);
    CHECK_NEAR(d[0]["refresh_hz"].as_double(), 120.0, 1e-9);
    CHECK_EQ(d[0]["density_dpi"].as_int(), 420);
    CHECK_EQ(d[0]["state"].as_string(), std::string("ON"));
    CHECK_EQ(d[1]["id"].as_int(), 2);
    CHECK_EQ(d[1]["name"].as_string(), std::string("Second Screen"));
    CHECK_NEAR(d[1]["refresh_hz"].as_double(), 60.0, 1e-9);

    const auto props = parse_getprop_output("[ro.product.model]: [AYN Thor]\n[ro.soc.model]: [SM8550]\n[empty]: []\nnoise\n");
    REQUIRE(props.size() == 3);
    CHECK_EQ(props[0].second, std::string("AYN Thor"));
    CHECK(props[2].second.empty());

    const json::Value pkg = parse_package_info(R"(Packages:
  Package [com.example.game] (a1b2c3):
    codePath=/data/app/~~abc==/com.example.game-xyz==
    primaryCpuAbi=arm64-v8a
    versionCode=4021 minSdk=26 targetSdk=33
    versionName=2.3.1
    pkgFlags=[ HAS_CODE ALLOW_CLEAR_USER_DATA DEBUGGABLE ]
    firstInstallTime=2026-12-01 10:00:00
)");
    CHECK_EQ(pkg["version_code"].as_int(), 4021);
    CHECK_EQ(pkg["target_sdk"].as_int(), 33);
    CHECK_EQ(pkg["version_name"].as_string(), std::string("2.3.1"));
    CHECK_EQ(pkg["primary_abi"].as_string(), std::string("arm64-v8a"));
    CHECK(pkg["debuggable"].as_bool());
}

// ---- agent history compaction -----------------------------------------------------------------

TEST(history_compaction) {
    std::vector<ag::Message> h;
    auto push = [&](ag::Role role, std::string content) {
        ag::Message m;
        m.role = role;
        m.content = std::move(content);
        h.push_back(std::move(m));
    };
    push(ag::Role::System, "system");
    for (int i = 0; i < 4; ++i) {
        push(ag::Role::User, "question " + std::to_string(i));
        push(ag::Role::Assistant, "calling");
        push(ag::Role::Tool, std::string(5000, 'a' + static_cast<char>(i)));
        push(ag::Role::Assistant, "answer " + std::to_string(i));
    }
    std::vector<ag::Message> trimmed = h;
    ag::compact_history(trimmed, 12000);
    REQUIRE(trimmed.size() == h.size());  // trimming old tool output was enough
    CHECK(trimmed[3].content.size() < 600);
    CHECK_EQ(trimmed[15].content.size(), size_t(5000));  // two most recent results kept

    std::vector<ag::Message> dropped = h;
    ag::compact_history(dropped, 3000);
    CHECK_EQ(static_cast<int>(dropped[0].role), static_cast<int>(ag::Role::System));
    CHECK_EQ(dropped[1].content, std::string("question 3"));
    CHECK_EQ(dropped.back().content, std::string("answer 3"));
}

// ---- small utilities -------------------------------------------------------------------------

TEST(string_and_glob_helpers) {
    CHECK(glob_match("*.cpp", "main.cpp"));
    CHECK(!glob_match("*.cpp", "main.hpp"));
    CHECK(glob_match("test_?.c[cp]p", "test_a.cpp"));
    CHECK(glob_match("[!a]*", "zeta"));
    CHECK(!glob_match("[!a]*", "alpha"));
    CHECK(glob_match("*", ""));
    CHECK(glob_match("a*b*c", "aXXbYYc"));
    CHECK_EQ(shell_quote("simple/path-1.txt"), std::string("simple/path-1.txt"));
    CHECK_EQ(shell_quote("it's here"), std::string("'it'\\''s here'"));
    CHECK_EQ(shell_quote(""), std::string("''"));
    CHECK(split_lines("a\r\nb\n\nc").size() == 4);
    CHECK_EQ(*parse_hex("0x1F"), uint64_t(31));
    CHECK(!parse_int("12abc"));
    CHECK_EQ(*parse_int(" +42 "), int64_t(42));
    const std::string euro = "\xE2\x82\xAC\xE2\x82\xAC\xE2\x82\xAC";
    CHECK_EQ(std::string(utf8_prefix(euro, 4)), std::string("\xE2\x82\xAC"));
    const std::string t = truncate_middle(std::string(100, 'x') + euro + std::string(100, 'y'), 50);
    CHECK(t.find("bytes omitted") != std::string::npos);
    CHECK(sanitize_utf8(t) == t);
    CHECK_EQ(DeviceShell(ShellConfig{Privilege::Rish, "rish", "su", "adb", ""}).wrap("dumpsys gfxinfo x"),
             std::string("rish -c 'dumpsys gfxinfo x'"));
    CHECK_EQ(DeviceShell(ShellConfig{Privilege::Su, "rish", "su", "adb", ""}).wrap("id"), std::string("su -c id"));
    CHECK_EQ(DeviceShell(ShellConfig{Privilege::Adb, "rish", "su", "adb", "R5CT"}).wrap("echo 'a b'"),
             std::string("adb -s R5CT shell 'echo '\\''a b'\\'''"));
    CHECK(DeviceShell(ShellConfig{}).wrap("ls") == "ls");
    CHECK(parse_privilege("shizuku") == Privilege::Rish);
    CHECK(!parse_privilege("magic"));
}

TEST_MAIN()
