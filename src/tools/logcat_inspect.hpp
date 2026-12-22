// Filtered logcat capture with crash, ANR and graphics-error extraction.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/device_shell.hpp"
#include "core/json.hpp"

namespace sledge::tools {

struct LogLine {
    std::string time;  // "MM-DD HH:MM:SS.mmm"
    int pid = -1;
    int tid = -1;
    char priority = '?';
    std::string tag;
    std::string message;
    std::string raw;
};

// Parses one `logcat -v threadtime` line.
std::optional<LogLine> parse_logcat_line(std::string_view line);
std::vector<LogLine> parse_logcat(std::string_view text);

struct Incident {
    std::string kind;  // native_crash, java_crash, anr, vulkan_error, gles_error, gpu_fault, low_memory_kill
    std::string time;
    int pid = -1;
    std::string process;
    std::string headline;
    std::vector<std::string> details;
    int count = 1;
};

// Extracts incidents. With a non-empty `package`, keeps those that mention it
// or belong to one of `pids`.
std::vector<Incident> extract_incidents(const std::vector<LogLine>& lines, std::string_view package,
                                        const std::vector<int>& pids);
// Process ids that belonged to `package` according to the log itself
// ("Start proc", crash headers), for apps that already died.
std::vector<int> pids_from_log(const std::vector<LogLine>& lines, std::string_view package);
json::Value incident_json(const Incident& incident);

struct LogcatOptions {
    std::string package;
    std::string tag;
    char min_priority = 'V';
    int lines = 300;
    bool errors_only = false;
};

json::Value logcat_inspect(const DeviceShell& sh, const LogcatOptions& options);
std::string format_logcat(const json::Value& report);

}  // namespace sledge::tools
