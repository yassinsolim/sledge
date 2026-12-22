#include "tools/frame_stats.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>

#include "core/term.hpp"
#include "core/util.hpp"
#include "tools/thermal_watch.hpp"

namespace sledge::tools {

namespace {

double round2(double v) { return std::round(v * 100.0) / 100.0; }

std::string_view after_colon(std::string_view line) {
    const size_t colon = line.find(':');
    return colon == std::string_view::npos ? std::string_view() : trim(line.substr(colon + 1));
}

// "5ms" -> 5, "7 (6.25%)" -> 7
std::optional<double> leading_number(std::string_view s) {
    s = trim(s);
    size_t end = 0;
    while (end < s.size() && (std::isdigit(static_cast<unsigned char>(s[end])) || s[end] == '.' || s[end] == '-')) ++end;
    return parse_double(s.substr(0, end));
}

std::optional<double> parenthesized_percent(std::string_view s) {
    const size_t open = s.find('(');
    const size_t pct = s.find('%', open == std::string_view::npos ? 0 : open);
    if (open == std::string_view::npos || pct == std::string_view::npos) return std::nullopt;
    return parse_double(s.substr(open + 1, pct - open - 1));
}

int column_index(const std::vector<std::string_view>& cols, std::string_view name) {
    for (size_t i = 0; i < cols.size(); ++i) {
        if (trim(cols[i]) == name) return static_cast<int>(i);
    }
    return -1;
}

proc::Options dumpsys_options() {
    proc::Options o;
    o.timeout_ms = 20000;
    o.merge_stderr = false;
    o.max_output = 32u << 20;
    return o;
}

bool sleep_with_cancel(int64_t ms, const std::atomic<bool>* cancel) {
    const int64_t until = monotonic_ms() + ms;
    while (monotonic_ms() < until) {
        if (cancel && cancel->load()) return false;
        sleep_ms(std::min<int64_t>(50, until - monotonic_ms()));
    }
    return !(cancel && cancel->load());
}

json::Value frame_times_json(const std::vector<double>& ms, size_t max_items) {
    json::Value arr = json::Value::array();
    const size_t start = ms.size() > max_items ? ms.size() - max_items : 0;
    for (size_t i = start; i < ms.size(); ++i) arr.push_back(round2(ms[i]));
    return arr;
}

}  // namespace

GfxinfoDump parse_gfxinfo(std::string_view text) {
    GfxinfoDump dump;
    dump.summary = json::Value::object();
    const auto lines = split_lines(text);
    std::string label;
    auto set_once = [&](std::string_view key, json::Value v) {
        if (!dump.summary.contains(key)) dump.summary.set(key, std::move(v));
    };
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string_view line = trim(lines[i]);
        if (line == "---PROFILEDATA---") {
            GfxinfoWindow window;
            window.name = label.empty() ? "window" + std::to_string(dump.windows.size()) : label;
            if (++i >= lines.size()) break;
            const auto cols = split(trim(lines[i]), ',');
            const int flags_idx = column_index(cols, "Flags");
            const int intended_idx = column_index(cols, "IntendedVsync");
            const int completed_idx = column_index(cols, "FrameCompleted");
            const int interval_idx = column_index(cols, "FrameInterval");
            const int max_idx = std::max({flags_idx, intended_idx, completed_idx, interval_idx});
            for (++i; i < lines.size(); ++i) {
                const std::string_view row = trim(lines[i]);
                if (row == "---PROFILEDATA---") break;
                if (row.empty() || intended_idx < 0 || completed_idx < 0) continue;
                const auto f = split(row, ',');
                if (static_cast<int>(f.size()) <= max_idx) continue;
                auto intended = parse_int(f[static_cast<size_t>(intended_idx)]);
                auto completed = parse_int(f[static_cast<size_t>(completed_idx)]);
                if (!intended || !completed || *intended <= 0 || *completed <= 0 || *completed < *intended) continue;
                FrameRecord rec;
                rec.intended_vsync_ns = *intended;
                rec.completed_ns = *completed;
                if (flags_idx >= 0) {
                    auto flags = parse_int(f[static_cast<size_t>(flags_idx)]);
                    rec.flags = flags ? static_cast<uint64_t>(*flags) : 0;
                }
                if (interval_idx >= 0) rec.frame_interval_ns = parse_int(f[static_cast<size_t>(interval_idx)]).value_or(0);
                window.frames.push_back(rec);
            }
            dump.windows.push_back(std::move(window));
            label.clear();
            continue;
        }
        if (line.rfind("** Graphics info for pid", 0) == 0) {
            const size_t open = line.find('[');
            const size_t close = line.find(']', open);
            if (open != std::string_view::npos && close != std::string_view::npos) {
                set_once("process", std::string(line.substr(open + 1, close - open - 1)));
            }
        } else if (line.rfind("Total frames rendered:", 0) == 0) {
            if (auto v = leading_number(after_colon(line))) set_once("total_frames_rendered", static_cast<int64_t>(*v));
        } else if (line.rfind("Janky frames:", 0) == 0) {
            const std::string_view value = after_colon(line);
            if (auto v = leading_number(value)) set_once("janky_frames", static_cast<int64_t>(*v));
            if (auto p = parenthesized_percent(value)) set_once("janky_pct", *p);
        } else if (line.rfind("50th percentile:", 0) == 0 || line.rfind("90th percentile:", 0) == 0 ||
                   line.rfind("95th percentile:", 0) == 0 || line.rfind("99th percentile:", 0) == 0) {
            if (auto v = leading_number(after_colon(line))) set_once("p" + std::string(line.substr(0, 2)) + "_ms", *v);
        } else if (line.rfind("50th gpu percentile:", 0) == 0 || line.rfind("90th gpu percentile:", 0) == 0 ||
                   line.rfind("95th gpu percentile:", 0) == 0 || line.rfind("99th gpu percentile:", 0) == 0) {
            if (auto v = leading_number(after_colon(line))) set_once("gpu_p" + std::string(line.substr(0, 2)) + "_ms", *v);
        } else if (line.rfind("Number Missed Vsync:", 0) == 0) {
            if (auto v = leading_number(after_colon(line))) set_once("missed_vsync", static_cast<int64_t>(*v));
        } else if (line.rfind("Number Slow UI thread:", 0) == 0) {
            if (auto v = leading_number(after_colon(line))) set_once("slow_ui_thread", static_cast<int64_t>(*v));
        } else if (line.rfind("Number Slow issue draw commands:", 0) == 0) {
            if (auto v = leading_number(after_colon(line))) set_once("slow_draw_commands", static_cast<int64_t>(*v));
        } else if (line.rfind("Number Frame deadline missed:", 0) == 0) {
            if (auto v = leading_number(after_colon(line))) set_once("frame_deadline_missed", static_cast<int64_t>(*v));
        } else if (contains(line, "ViewRootImpl") || (contains(line, "/") && contains(line, "(visibility="))) {
            label = std::string(line);
        }
    }
    return dump;
}

SfLatency parse_sf_latency(std::string_view text) {
    SfLatency out;
    bool have_period = false;
    for (std::string_view line : split_lines(text)) {
        const auto tokens = split_ws(line);
        if (tokens.empty()) continue;
        if (!have_period) {
            if (tokens.size() == 1) {
                out.refresh_period_ns = parse_int(tokens[0]).value_or(0);
                have_period = true;
                continue;
            }
            have_period = true;
        }
        if (tokens.size() != 3) continue;
        auto actual = parse_int(tokens[1]);
        if (!actual || *actual <= 0 || *actual == INT64_MAX) continue;
        out.present_ns.push_back(*actual);
    }
    std::sort(out.present_ns.begin(), out.present_ns.end());
    out.present_ns.erase(std::unique(out.present_ns.begin(), out.present_ns.end()), out.present_ns.end());
    return out;
}

std::string pick_sf_layer(std::string_view list_output, std::string_view package) {
    if (package.empty()) return {};
    int best_score = 0;
    std::string best;
    for (std::string_view raw : split_lines(list_output)) {
        const std::string_view name = trim(raw);
        if (name.empty() || !contains(name, package)) continue;
        int score = 1;
        if (contains(name, "SurfaceView")) score += 10;
        if (contains(name, "(BLAST)")) score += 5;
        if (contains(name, "Background for") || contains(name, "Bounds for") || name.rfind("ActivityRecord", 0) == 0 ||
            contains(name, "Task=") || contains(name, "Splash Screen")) {
            score -= 20;
        }
        if (score > best_score) {
            best_score = score;
            best = std::string(name);
        }
    }
    return best;
}

double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted.front();
    const double rank = std::clamp(p, 0.0, 100.0) / 100.0 * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(rank));
    const size_t hi = static_cast<size_t>(std::ceil(rank));
    const double frac = rank - static_cast<double>(lo);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

FrameMetrics compute_metrics(std::vector<double> frame_ms, size_t presented_frames, double span_s,
                             double jank_tolerance_ms) {
    FrameMetrics m;
    m.frames = frame_ms.size();
    m.span_s = span_s;
    m.fps = (span_s > 0 && presented_frames > 1) ? static_cast<double>(presented_frames - 1) / span_s : 0.0;
    if (frame_ms.empty()) return m;
    std::sort(frame_ms.begin(), frame_ms.end());
    m.min_ms = frame_ms.front();
    m.max_ms = frame_ms.back();
    m.avg_ms = std::accumulate(frame_ms.begin(), frame_ms.end(), 0.0) / static_cast<double>(frame_ms.size());
    m.p50 = percentile(frame_ms, 50);
    m.p90 = percentile(frame_ms, 90);
    m.p95 = percentile(frame_ms, 95);
    m.p99 = percentile(frame_ms, 99);
    for (double v : frame_ms) {
        if (v > kBudget60HzMs + jank_tolerance_ms) ++m.jank_16;
        if (v > kBudget120HzMs + jank_tolerance_ms) ++m.jank_8;
    }
    m.jank_16_pct = 100.0 * static_cast<double>(m.jank_16) / static_cast<double>(m.frames);
    m.jank_8_pct = 100.0 * static_cast<double>(m.jank_8) / static_cast<double>(m.frames);
    return m;
}

json::Value metrics_json(const FrameMetrics& m, double jank_tolerance_ms) {
    return json::obj({
        {"frames", static_cast<int64_t>(m.frames)},
        {"span_s", round2(m.span_s)},
        {"fps_avg", round2(m.fps)},
        {"frame_time_ms", json::obj({{"p50", round2(m.p50)},
                                     {"p90", round2(m.p90)},
                                     {"p95", round2(m.p95)},
                                     {"p99", round2(m.p99)},
                                     {"avg", round2(m.avg_ms)},
                                     {"min", round2(m.min_ms)},
                                     {"max", round2(m.max_ms)}})},
        {"jank", json::obj({{"over_16_67ms", static_cast<int64_t>(m.jank_16)},
                            {"over_16_67ms_pct", round2(m.jank_16_pct)},
                            {"over_8_33ms", static_cast<int64_t>(m.jank_8)},
                            {"over_8_33ms_pct", round2(m.jank_8_pct)},
                            {"tolerance_ms", jank_tolerance_ms}})},
    });
}

FrameMetrics metrics_from_gfx(const std::vector<FrameRecord>& frames, size_t* flagged_skipped) {
    std::vector<double> ms;
    std::vector<int64_t> starts;
    size_t flagged = 0;
    for (const FrameRecord& f : frames) {
        starts.push_back(f.intended_vsync_ns);
        if (f.flags != 0) {
            ++flagged;  // first draw, resize, etc.: real frames, outlier durations
            continue;
        }
        ms.push_back(static_cast<double>(f.completed_ns - f.intended_vsync_ns) / 1e6);
    }
    if (flagged_skipped) *flagged_skipped = flagged;
    std::sort(starts.begin(), starts.end());
    const double span = starts.size() >= 2 ? static_cast<double>(starts.back() - starts.front()) / 1e9 : 0.0;
    return compute_metrics(std::move(ms), starts.size(), span, 0.0);
}

FrameMetrics metrics_from_presents(const std::vector<int64_t>& present_ns, double jank_tolerance_ms) {
    std::vector<int64_t> p = present_ns;
    std::sort(p.begin(), p.end());
    p.erase(std::unique(p.begin(), p.end()), p.end());
    std::vector<double> intervals;
    for (size_t i = 1; i < p.size(); ++i) intervals.push_back(static_cast<double>(p[i] - p[i - 1]) / 1e6);
    const double span = p.size() >= 2 ? static_cast<double>(p.back() - p.front()) / 1e9 : 0.0;
    FrameMetrics m = compute_metrics(std::move(intervals), p.size(), span, jank_tolerance_ms);
    m.frames = p.size();
    return m;
}

namespace {

// "ActivityRecord{2f3e1a u0 com.foo/.Main t12}" -> "com.foo"
std::string record_package(std::string_view line, std::string_view marker) {
    const size_t at = line.find(marker);
    if (at == std::string_view::npos) return {};
    std::string_view rest = line.substr(at + marker.size());
    const size_t close = rest.find('}');
    if (close != std::string_view::npos) rest = rest.substr(0, close);
    const auto tokens = split_ws(rest);
    for (std::string_view tok : tokens) {
        const size_t slash = tok.find('/');
        if (slash != std::string_view::npos && slash > 0) return std::string(tok.substr(0, slash));
    }
    return {};
}

}  // namespace

std::vector<std::string> parse_resumed_packages(std::string_view text) {
    std::vector<std::string> out;
    std::string top;
    for (std::string_view line : split_lines(text)) {
        if (!contains(line, "ResumedActivity") && !contains(line, "mFocusedApp") && !contains(line, "mCurrentFocus")) {
            continue;
        }
        std::string pkg = record_package(line, "ActivityRecord{");
        if (pkg.empty()) pkg = record_package(line, "Window{");
        if (pkg.empty()) continue;
        if (top.empty() && (contains(line, "topResumedActivity") || contains(line, "mFocusedApp") ||
                            contains(line, "mCurrentFocus"))) {
            top = pkg;
        }
        if (std::find(out.begin(), out.end(), pkg) == out.end()) out.push_back(pkg);
    }
    if (!top.empty()) {
        out.erase(std::find(out.begin(), out.end(), top));
        out.insert(out.begin(), top);
    }
    return out;
}

std::vector<std::string> foreground_packages(const DeviceShell& sh) {
    if (!sh.has_android()) return {};
    proc::Result r = sh.run("dumpsys activity activities", dumpsys_options());
    std::vector<std::string> pkgs = parse_resumed_packages(r.out);
    if (pkgs.empty()) {
        r = sh.run("dumpsys window windows", dumpsys_options());
        pkgs = parse_resumed_packages(r.out);
    }
    return pkgs;
}

std::string pick_target_package(const std::vector<std::string>& packages) {
    static const char* kSkip[] = {"com.termux",
                                  "com.android.chrome",
                                  "org.mozilla.firefox",
                                  "org.mozilla.fenix",
                                  "com.brave.browser",
                                  "com.microsoft.emmx",
                                  "com.opera.browser",
                                  "com.sec.android.app.sbrowser",
                                  "com.kiwibrowser.browser",
                                  "com.vivaldi.browser",
                                  "com.duckduckgo.mobile.android",
                                  "com.android.systemui",
                                  "moe.shizuku.privileged.api"};
    for (const std::string& p : packages) {
        bool skip = contains(p, "launcher");
        for (const char* s : kSkip) skip = skip || p == s;
        if (!skip) return p;
    }
    return packages.empty() ? std::string() : packages.front();
}

json::Value frame_stats(const DeviceShell& sh, const FrameStatsOptions& opt) {
    if (!sh.has_android()) {
        return json::obj({{"error", "no Android device: run on the device, or use --privilege adb"}});
    }
    const std::string source = opt.source.empty() ? "auto" : to_lower(opt.source);
    if (source != "auto" && source != "gfxinfo" && source != "surfaceflinger") {
        return json::obj({{"error", "source must be auto, gfxinfo or surfaceflinger"}});
    }
    std::string pkg = opt.package;
    json::Value warnings = json::Value::array();
    if (pkg.empty()) {
        pkg = pick_target_package(foreground_packages(sh));
        if (pkg.empty()) return json::obj({{"error", "could not detect the foreground app; pass a package name"}});
        warnings.push_back("package auto-detected from the resumed activity: " + pkg);
    }
    const ThermalTopology topo = discover_topology(sh);
    const bool want_gfx = source != "surfaceflinger";
    const bool want_sf = source != "gfxinfo";
    const std::string qpkg = shell_quote(pkg);

    std::string layer;
    if (want_sf) {
        proc::Result r = sh.run("dumpsys SurfaceFlinger --list", dumpsys_options());
        layer = pick_sf_layer(r.out, pkg);
        if (layer.empty() && source == "surfaceflinger") {
            return json::obj({{"error", "no SurfaceFlinger layer found for " + pkg + " (is it on screen?)"},
                              {"package", pkg}});
        }
    }
    if (opt.reset) {
        if (want_gfx) sh.run("dumpsys gfxinfo " + qpkg + " reset", dumpsys_options());
        if (!layer.empty()) sh.run("dumpsys SurfaceFlinger --latency-clear " + shell_quote(layer), dumpsys_options());
    }

    std::map<std::string, std::map<int64_t, FrameRecord>> gfx;
    std::set<int64_t> presents;
    int64_t gfx_baseline = 0, sf_baseline = 0, refresh_ns = 0;
    json::Value android_summary;
    bool gfx_error = false;
    auto poll_once = [&](bool baseline) {
        if (want_gfx) {
            proc::Result r = sh.run("dumpsys gfxinfo " + qpkg + " framestats", dumpsys_options());
            if (!r.ok()) gfx_error = true;
            GfxinfoDump dump = parse_gfxinfo(r.out);
            if (!dump.summary.empty()) android_summary = dump.summary;
            for (const GfxinfoWindow& w : dump.windows) {
                for (const FrameRecord& f : w.frames) {
                    if (baseline) {
                        gfx_baseline = std::max(gfx_baseline, f.intended_vsync_ns);
                    } else if (f.intended_vsync_ns > gfx_baseline) {
                        gfx[w.name][f.intended_vsync_ns] = f;
                    }
                }
            }
        }
        if (!layer.empty()) {
            proc::Result r = sh.run("dumpsys SurfaceFlinger --latency " + shell_quote(layer), dumpsys_options());
            SfLatency lat = parse_sf_latency(r.out);
            if (lat.refresh_period_ns > 0) refresh_ns = lat.refresh_period_ns;
            for (int64_t t : lat.present_ns) {
                if (baseline) {
                    sf_baseline = std::max(sf_baseline, t);
                } else if (t > sf_baseline) {
                    presents.insert(t);
                }
            }
        }
    };

    // Only frames newer than this first poll count, whether or not the reset cleared the buffers.
    poll_once(true);
    const double wait_sec = std::clamp(opt.wait_sec, 0.5, 300.0);
    const int poll_ms = std::clamp(opt.poll_ms, 100, 1000);  // gfxinfo keeps ~120 frames: ~1 s at 120 Hz
    const int64_t start = monotonic_ms();
    bool cancelled = false;
    while (true) {
        const int64_t left = static_cast<int64_t>(wait_sec * 1000.0) - (monotonic_ms() - start);
        if (left <= 0) break;
        if (!sleep_with_cancel(std::min<int64_t>(poll_ms, left), opt.cancel)) {
            cancelled = true;
            break;
        }
        poll_once(false);
    }
    const double elapsed_s = static_cast<double>(monotonic_ms() - start) / 1000.0;

    // Busiest HWUI window.
    std::vector<FrameRecord> gfx_frames;
    std::string gfx_window;
    for (const auto& [name, frames] : gfx) {
        if (frames.size() > gfx_frames.size()) {
            gfx_frames.clear();
            for (const auto& kv : frames) gfx_frames.push_back(kv.second);
            gfx_window = name;
        }
    }
    const std::vector<int64_t> present_list(presents.begin(), presents.end());
    size_t flagged = 0;
    const FrameMetrics gm = metrics_from_gfx(gfx_frames, &flagged);
    constexpr double kSfTolerance = 0.5;  // present timestamps jitter around the vsync grid
    const FrameMetrics sm = metrics_from_presents(present_list, kSfTolerance);

    std::string chosen = source;
    if (source == "auto") {
        const bool sf_better = present_list.size() >= 10 &&
                               (gfx_frames.size() < 10 || present_list.size() > gfx_frames.size() * 3 / 2);
        chosen = sf_better ? "surfaceflinger" : "gfxinfo";
    }
    const bool use_sf = chosen == "surfaceflinger";
    const FrameMetrics& m = use_sf ? sm : gm;

    json::Value out = json::obj({{"package", pkg}, {"source", chosen}});
    out.set("target", use_sf ? layer : gfx_window);
    out.set("sample_window_s", round2(elapsed_s));
    if (cancelled) out.set("partial", true);
    if ((use_sf ? present_list.size() : gfx_frames.size()) < 2) {
        std::string why = "no frames were rendered during the window";
        if (want_gfx && gfx_error) why += " (dumpsys gfxinfo failed: needs shell privileges; try --privilege rish)";
        out.set("error", why + ". Is " + pkg + " on screen and drawing?");
    }
    json::Value metrics = metrics_json(m, use_sf ? kSfTolerance : 0.0);
    for (const json::Member& mem : metrics.as_object()) out.set(mem.key, mem.value);

    double refresh_hz = 0;
    if (refresh_ns > 0) {
        refresh_hz = 1e9 / static_cast<double>(refresh_ns);
    } else {
        std::vector<int64_t> intervals;
        for (const FrameRecord& f : gfx_frames) {
            if (f.frame_interval_ns > 0) intervals.push_back(f.frame_interval_ns);
        }
        if (!intervals.empty()) {
            std::nth_element(intervals.begin(), intervals.begin() + static_cast<long>(intervals.size() / 2), intervals.end());
            refresh_hz = 1e9 / static_cast<double>(intervals[intervals.size() / 2]);
        }
    }
    if (refresh_hz > 0) out.set("refresh_hz", round2(refresh_hz));
    if (!use_sf) out.set("flagged_frames_skipped", static_cast<int64_t>(flagged));
    out.set("frames_seen", json::obj({{"gfxinfo", static_cast<int64_t>(gfx_frames.size())},
                                      {"surfaceflinger", static_cast<int64_t>(present_list.size())}}));
    if (!android_summary.is_null() && !use_sf) out.set("android_summary", android_summary);
    if (!use_sf && present_list.size() > gfx_frames.size() * 3 / 2 && present_list.size() >= 10) {
        warnings.push_back("SurfaceFlinger saw more frames than HWUI; the app likely renders through a SurfaceView");
    }
    if (use_sf && source == "auto" && gfx_frames.size() < 10) {
        warnings.push_back("gfxinfo saw few HWUI frames (Vulkan/GLES game); measured SurfaceFlinger presents instead");
    }
    out.set("thermal", snapshot_json(take_sample(sh, topo, 0), topo));
    if (!warnings.empty()) out.set("notes", std::move(warnings));
    return out;
}

std::string format_frame_stats(const json::Value& r) {
    std::string out;
    if (r.contains("error") && !r.contains("fps_avg")) return term::red("error: ") + r.get("error").as_string() + "\n";
    out += term::bold(r.get("package").as_string()) +
           term::dim(strf("  (%s: %s)", r.get("source").as_string().c_str(), r.get("target").as_string().c_str())) + "\n";
    out += strf("  Window      %.1f s%s", r.get("sample_window_s").as_double(), r.get("partial").as_bool() ? " (stopped early)" : "");
    if (r.contains("refresh_hz")) out += strf(", display %.0f Hz", r.get("refresh_hz").as_double());
    out += "\n";
    out += strf("  FPS         %s avg  (%lld frames)\n", term::bold(fixed(r.get("fps_avg").as_double(), 1)).c_str(),
                static_cast<long long>(r.get("frames").as_int()));
    const json::Value& ft = r.get("frame_time_ms");
    out += strf("  Frame time  p50 %s  p90 %s  p95 %s  p99 %s  max %s ms\n", term::frame_ms(ft.get("p50").as_double()).c_str(),
                term::frame_ms(ft.get("p90").as_double()).c_str(), term::frame_ms(ft.get("p95").as_double()).c_str(),
                term::frame_ms(ft.get("p99").as_double()).c_str(), term::frame_ms(ft.get("max").as_double()).c_str());
    const json::Value& j = r.get("jank");
    out += strf("  Jank        >16.67 ms: %lld (%.1f%%)   >8.33 ms: %lld (%.1f%%)\n",
                static_cast<long long>(j.get("over_16_67ms").as_int()), j.get("over_16_67ms_pct").as_double(),
                static_cast<long long>(j.get("over_8_33ms").as_int()), j.get("over_8_33ms_pct").as_double());
    const json::Value& t = r.get("thermal");
    if (t.is_object()) {
        std::string line = "  Thermal    ";
        for (const char* k : {"cpu", "gpu", "skin", "battery"}) {
            const json::Value& v = t.get(std::string(k) + "_c");
            if (!v.is_null()) line += strf(" %s %s", k, term::temp(v.as_double()).c_str());
        }
        const json::Value& gpu = t.get("gpu");
        if (gpu.is_object() && !gpu.get("cur_mhz").is_null()) {
            line += strf("  gpu %lld MHz", static_cast<long long>(gpu.get("cur_mhz").as_int()));
            if (!gpu.get("busy_pct").is_null()) line += strf(" busy %lld%%", static_cast<long long>(gpu.get("busy_pct").as_int()));
        }
        if (t.get("throttled").as_bool()) line += "  " + term::yellow("[clock caps active]");
        out += line + "\n";
    }
    if (r.contains("error")) out += term::red("  " + r.get("error").as_string()) + "\n";
    for (const json::Value& n : r.get("notes").as_array()) out += term::dim("  note: " + n.as_string()) + "\n";
    return out;
}

json::Value LiveFrameMonitor::poll(const DeviceShell& sh, const std::string& package, double window_s) {
    std::lock_guard<std::mutex> lock(mu_);
    if (package != package_) {
        package_ = package;
        layer_.clear();
        layer_checked_ms_ = 0;
        presents_.clear();
        gfx_frames_.clear();
    }
    const int64_t now = monotonic_ms();
    if (layer_.empty() && now - layer_checked_ms_ > 3000) {
        layer_checked_ms_ = now;
        layer_ = pick_sf_layer(sh.run("dumpsys SurfaceFlinger --list", dumpsys_options()).out, package);
    }
    int64_t refresh_ns = 0;
    size_t new_frames = 0;
    if (!layer_.empty()) {
        SfLatency lat = parse_sf_latency(sh.run("dumpsys SurfaceFlinger --latency " + shell_quote(layer_), dumpsys_options()).out);
        refresh_ns = lat.refresh_period_ns;
        for (int64_t t : lat.present_ns) new_frames += presents_.insert(t).second ? 1 : 0;
    }
    if (presents_.size() < 2) {
        GfxinfoDump dump = parse_gfxinfo(sh.run("dumpsys gfxinfo " + shell_quote(package) + " framestats", dumpsys_options()).out);
        for (const GfxinfoWindow& w : dump.windows) {
            for (const FrameRecord& f : w.frames) new_frames += gfx_frames_.emplace(f.intended_vsync_ns, f).second ? 1 : 0;
        }
    }
    // Device timestamps share CLOCK_MONOTONIC with us unless we are driving a device over adb.
    const bool same_clock = !sh.remote();
    int64_t newest = 0;
    if (!presents_.empty()) newest = std::max(newest, *presents_.rbegin());
    if (!gfx_frames_.empty()) newest = std::max(newest, gfx_frames_.rbegin()->first);
    const int64_t ref = same_clock ? monotonic_ns() : newest;
    const int64_t window_ns = static_cast<int64_t>(std::clamp(window_s, 0.5, 30.0) * 1e9);
    const int64_t keep_from = ref - 30'000'000'000LL;
    while (!presents_.empty() && *presents_.begin() < keep_from) presents_.erase(presents_.begin());
    while (!gfx_frames_.empty() && gfx_frames_.begin()->first < keep_from) gfx_frames_.erase(gfx_frames_.begin());

    json::Value out = json::obj({{"package", package}});
    std::vector<double> times;
    FrameMetrics m;
    if (presents_.size() >= 2) {
        std::vector<int64_t> in_window;
        for (auto it = presents_.lower_bound(ref - window_ns); it != presents_.end(); ++it) in_window.push_back(*it);
        m = metrics_from_presents(in_window, 0.5);
        const std::vector<int64_t> all(presents_.begin(), presents_.end());
        for (size_t i = 1; i < all.size(); ++i) times.push_back(static_cast<double>(all[i] - all[i - 1]) / 1e6);
        out.set("source", "surfaceflinger").set("target", layer_);
    } else {
        std::vector<FrameRecord> in_window;
        for (auto it = gfx_frames_.lower_bound(ref - window_ns); it != gfx_frames_.end(); ++it) in_window.push_back(it->second);
        m = metrics_from_gfx(in_window, nullptr);
        for (const auto& kv : gfx_frames_) {
            times.push_back(static_cast<double>(kv.second.completed_ns - kv.second.intended_vsync_ns) / 1e6);
        }
        out.set("source", "gfxinfo");
    }
    out.set("fps", round2(m.fps));
    out.set("frames", static_cast<int64_t>(m.frames));
    out.set("p50_ms", round2(m.p50)).set("p95_ms", round2(m.p95)).set("p99_ms", round2(m.p99)).set("max_ms", round2(m.max_ms));
    out.set("jank_16_pct", round2(m.jank_16_pct)).set("jank_8_pct", round2(m.jank_8_pct));
    if (refresh_ns > 0) out.set("refresh_hz", round2(1e9 / static_cast<double>(refresh_ns)));
    out.set("idle", new_frames == 0);
    out.set("frame_times_ms", frame_times_json(times, 240));
    return out;
}

void LiveFrameMonitor::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    package_.clear();
    layer_.clear();
    layer_checked_ms_ = 0;
    presents_.clear();
    gfx_frames_.clear();
}

}  // namespace sledge::tools
