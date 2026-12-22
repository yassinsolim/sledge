#include "tools/perfetto_capture.hpp"

#include <algorithm>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/term.hpp"
#include "core/util.hpp"

namespace sledge::tools {

namespace {

constexpr const char* kDeviceTraceDir = "/data/misc/perfetto-traces";

std::string sanitize_for_filename(std::string_view s) {
    std::string out;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
                        c == '_' || c == '-';
        out.push_back(ok ? c : '_');
    }
    return out.empty() ? std::string("trace") : out;
}

std::string tail(std::string_view s, size_t n) {
    s = trim(s);
    return std::string(s.size() > n ? s.substr(s.size() - n) : s);
}

}  // namespace

std::string build_perfetto_config(const PerfettoOptions& opt) {
    const int buffer_kb = std::clamp(opt.buffer_mb, 8, 1024) * 1024;
    const int main_kb = buffer_kb * 7 / 8;
    const int aux_kb = std::max(2048, buffer_kb / 8);
    const int duration_ms = std::clamp(opt.duration_sec, 1, 600) * 1000;

    std::string c;
    c += strf("buffers {\n  size_kb: %d\n  fill_policy: RING_BUFFER\n}\n", main_kb);
    c += strf("buffers {\n  size_kb: %d\n  fill_policy: RING_BUFFER\n}\n", aux_kb);

    c += "data_sources {\n  config {\n    name: \"linux.ftrace\"\n    target_buffer: 0\n    ftrace_config {\n";
    for (const char* ev : {"sched/sched_switch", "sched/sched_waking", "sched/sched_wakeup_new",
                           "sched/sched_process_exit", "sched/sched_process_free", "task/task_newtask",
                           "task/task_rename", "power/cpu_frequency", "power/cpu_idle", "power/gpu_frequency",
                           "power/suspend_resume", "gpu_mem/gpu_mem_total", "kmem/rss_stat",
                           "mm_event/mm_event_record", "ftrace/print"}) {
        c += strf("      ftrace_events: \"%s\"\n", ev);
    }
    for (const char* cat : {"gfx", "view", "input", "dalvik", "am", "wm", "hal", "freq", "binder_driver", "power"}) {
        c += strf("      atrace_categories: \"%s\"\n", cat);
    }
    if (!opt.package.empty()) c += strf("      atrace_apps: \"%s\"\n", opt.package.c_str());
    c += "      buffer_size_kb: 16384\n      drain_period_ms: 250\n";
    c += "      compact_sched {\n        enabled: true\n      }\n";
    c += "    }\n  }\n}\n";

    c += "data_sources {\n  config {\n    name: \"linux.process_stats\"\n    target_buffer: 1\n"
         "    process_stats_config {\n      scan_all_processes_on_start: true\n      record_thread_names: true\n"
         "      proc_stats_poll_ms: 1000\n    }\n  }\n}\n";

    c += "data_sources {\n  config {\n    name: \"linux.sys_stats\"\n    target_buffer: 1\n    sys_stats_config {\n"
         "      meminfo_period_ms: 1000\n";
    for (const char* counter : {"MEMINFO_MEM_TOTAL", "MEMINFO_MEM_FREE", "MEMINFO_MEM_AVAILABLE", "MEMINFO_CACHED",
                                "MEMINFO_SWAP_TOTAL", "MEMINFO_SWAP_FREE"}) {
        c += strf("      meminfo_counters: %s\n", counter);
    }
    c += "      stat_period_ms: 1000\n      stat_counters: STAT_CPU_TIMES\n      stat_counters: STAT_FORK_COUNT\n";
    c += "    }\n  }\n}\n";

    c += "data_sources {\n  config {\n    name: \"android.surfaceflinger.frametimeline\"\n  }\n}\n";
    c += "data_sources {\n  config {\n    name: \"android.gpu.memory\"\n  }\n}\n";
    c += "data_sources {\n  config {\n    name: \"android.power\"\n    target_buffer: 1\n    android_power_config {\n"
         "      battery_poll_ms: 1000\n      battery_counters: BATTERY_COUNTER_CAPACITY_PERCENT\n"
         "      battery_counters: BATTERY_COUNTER_CHARGE\n      battery_counters: BATTERY_COUNTER_CURRENT\n"
         "      collect_power_rails: true\n    }\n  }\n}\n";
    c += "data_sources {\n  config {\n    name: \"android.log\"\n    target_buffer: 1\n    android_log_config {\n"
         "      log_ids: LID_DEFAULT\n      log_ids: LID_SYSTEM\n      log_ids: LID_CRASH\n"
         "      min_prio: PRIO_WARN\n    }\n  }\n}\n";

    c += strf("duration_ms: %d\n", duration_ms);
    c += "write_into_file: true\nfile_write_period_ms: 2500\nflush_period_ms: 10000\n";
    c += "incremental_state_config {\n  clear_period_ms: 5000\n}\n";
    return c;
}

json::Value perfetto_capture(const DeviceShell& sh, const PerfettoOptions& opt) {
    if (!sh.has_android()) {
        return json::obj({{"status", "failed"}, {"error", "no Android device: run on the device, or use --privilege adb"}});
    }
    const int duration = std::clamp(opt.duration_sec, 1, 600);
    const std::string name = "sledge-" + sanitize_for_filename(opt.package.empty() ? "system" : opt.package) + "-" +
                             timestamp_for_filename() + ".pftrace";
    const std::string device_path = std::string(kDeviceTraceDir) + "/" + name;
    const std::string config = build_perfetto_config(PerfettoOptions{opt.package, duration, opt.buffer_mb, {}, nullptr});

    // The config travels in a here-document so it works the same under
    // direct, rish, su and adb (no stdin forwarding or temp files involved).
    const std::string cmd = "perfetto --txt -c - -o " + shell_quote(device_path) + " <<'SLEDGE_PERFETTO_EOF'\n" + config +
                            "SLEDGE_PERFETTO_EOF\n";
    proc::Options popt;
    popt.timeout_ms = (duration + 60) * 1000;
    popt.cancel = opt.cancel;
    const int64_t start = monotonic_ms();
    proc::Result r = sh.run(cmd, popt);
    const double elapsed = static_cast<double>(monotonic_ms() - start) / 1000.0;

    json::Value out = json::obj({{"package", opt.package}, {"duration_s", duration}, {"device_path", device_path}});
    out.set("elapsed_s", static_cast<double>(static_cast<int64_t>(elapsed * 10)) / 10.0);
    if (!r.ok()) {
        std::string err = "perfetto " + r.describe();
        if (r.exit_code == 127 || contains(r.out, "not found")) err = "perfetto binary not found on the device";
        if (contains(r.out, "Could not connect") || contains(r.out, "traced")) {
            err += " (is traced running? check `getprop persist.traced.enable`)";
        }
        if (contains(r.out, "Permission denied") || contains(r.out, "permission")) {
            err += " (needs shell privileges: --privilege rish, su, or run from adb shell)";
        }
        out.set("status", r.cancelled ? "cancelled" : "failed");
        out.set("error", err);
        out.set("perfetto_output", tail(r.out, 800));
        return out;
    }

    proc::Options sopt;
    sopt.timeout_ms = 15000;
    sopt.merge_stderr = false;
    proc::Result sz = sh.run("wc -c < " + shell_quote(device_path), sopt);
    const int64_t bytes = parse_int(trim(sz.out)).value_or(-1);
    out.set("bytes", bytes);
    if (bytes <= 0) {
        out.set("status", "failed");
        out.set("error", "perfetto finished but the trace file is missing or empty");
        out.set("perfetto_output", tail(r.out, 800));
        return out;
    }

    // Copy the trace somewhere the caller can open: always when an explicit
    // path was given, and by default when the current user cannot read
    // /data/misc/perfetto-traces itself (Termux via rish/su, or adb from a PC).
    std::string local = opt.out_path;
    if (local.empty() && sh.mode() != Privilege::Direct) local = path_join(home_dir(), "sledge-traces/" + name);
    if (!local.empty()) {
        make_dirs(parent_path(local).empty() ? "." : parent_path(local));
        const int fd = ::open(local.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) {
            out.set("copy_error", "cannot write " + local);
        } else {
            proc::Options copt;
            copt.timeout_ms = 120000;
            copt.stdout_fd = fd;
            copt.cancel = opt.cancel;
            proc::Result cr = sh.run("cat " + shell_quote(device_path), copt);
            struct stat st {};
            const bool copied = cr.ok() && ::fstat(fd, &st) == 0 && st.st_size == bytes;
            ::close(fd);
            if (copied) {
                out.set("local_path", local);
            } else {
                ::unlink(local.c_str());
                out.set("copy_error", "copy to " + local + " failed: " + cr.describe() + " " + tail(cr.err, 200));
            }
        }
    }
    out.set("status", "ok");
    out.set("open_with", "https://ui.perfetto.dev (Open trace file)");
    return out;
}

std::string format_perfetto_result(const json::Value& r) {
    std::string out;
    if (r.get("status").as_string() != "ok") {
        out += term::red("trace " + r.get("status").string_or("failed") + ": ") + r.get("error").as_string() + "\n";
        if (!r.get("perfetto_output").as_string().empty()) out += term::dim(r.get("perfetto_output").as_string()) + "\n";
        return out;
    }
    out += term::green("trace captured") + strf("  %s  (%s, %lld s)\n", r.get("device_path").as_string().c_str(),
                                                human_bytes(static_cast<uint64_t>(r.get("bytes").as_int())).c_str(),
                                                static_cast<long long>(r.get("duration_s").as_int()));
    if (r.contains("local_path")) out += "  copied to " + r.get("local_path").as_string() + "\n";
    if (r.contains("copy_error")) out += term::yellow("  " + r.get("copy_error").as_string()) + "\n";
    out += term::dim("  open it at https://ui.perfetto.dev") + "\n";
    return out;
}

}  // namespace sledge::tools
