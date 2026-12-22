// Child process execution with timeouts, output capture and cancellation.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace sledge::proc {

struct Options {
    int timeout_ms = 30000;           // <= 0 disables the timeout
    size_t max_output = 16u << 20;    // bytes kept per stream; the rest is drained
    bool merge_stderr = true;         // stderr into `out` (ignored when stdout_fd is set)
    std::string stdin_data;           // written to the child's stdin, then closed
    int stdin_fd = -1;                // or: child's stdin comes from this descriptor
    int stdout_fd = -1;               // child's stdout goes straight here (not captured)
    // Streaming tap on stdout. Return false to stop the child early.
    std::function<bool(std::string_view)> on_output;
    const std::atomic<bool>* cancel = nullptr;
};

struct Result {
    int exit_code = -1;  // -1 when not started or killed by a signal
    int signal = 0;
    bool timed_out = false;
    bool cancelled = false;
    bool truncated = false;
    bool spawn_failed = false;
    std::string out;
    std::string err;
    int64_t elapsed_ms = 0;

    bool ok() const { return exit_code == 0 && !timed_out && !cancelled; }
    std::string describe() const;  // "exit 0", "timed out after 30000 ms", ...
};

Result run(const std::vector<std::string>& argv, const Options& options = {});
// Runs `command` with the platform shell (`/system/bin/sh` on Android).
Result shell(std::string_view command, const Options& options = {});
const std::string& shell_path();

// SIGPIPE is ignored process-wide so broken pipes and sockets surface as EPIPE.
void ignore_sigpipe();

}  // namespace sledge::proc
