// Perfetto system traces tuned for game profiling.
#pragma once

#include <atomic>
#include <string>

#include "core/device_shell.hpp"
#include "core/json.hpp"

namespace sledge::tools {

struct PerfettoOptions {
    std::string package;     // enables app atrace tags and process-scoped data
    int duration_sec = 10;
    int buffer_mb = 64;
    std::string out_path;    // local copy destination; empty picks a default
    const std::atomic<bool>* cancel = nullptr;
};

// Text-format TraceConfig (for `perfetto --txt -c -`): sched, cpu/gpu
// frequency, gfx/view/dalvik atrace, SurfaceFlinger frame timeline, memory
// counters, process RSS, battery and power rails.
std::string build_perfetto_config(const PerfettoOptions& options);

json::Value perfetto_capture(const DeviceShell& sh, const PerfettoOptions& options);
std::string format_perfetto_result(const json::Value& result);

}  // namespace sledge::tools
