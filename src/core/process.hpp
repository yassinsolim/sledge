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
// Runs `command` with the platform shell (see shell_path()).
Result shell(std::string_view command, const Options& options = {});

// The shell that shell() runs commands with. Inside Termux that is $PREFIX/bin/sh, because git, clang, cmake, ninja,
// python, cargo, npm and everything else `pkg install` brings live in $PREFIX/bin and only Termux's own sh puts them
// on the PATH; elsewhere it is /system/bin/sh (Android) or /bin/sh. Nothing is cached: $PREFIX is read on every call.
std::string shell_path();
// The same choice with the environment made explicit. The first of "<termux_prefix>/bin/sh" (skipped when the prefix
// is empty), /system/bin/sh and /bin/sh that is an executable file; /bin/sh when none is.
std::string resolve_shell_path(std::string_view termux_prefix);
std::string resolve_shell_path();  // resolve_shell_path($PREFIX)

// SIGPIPE is ignored process-wide so broken pipes and sockets surface as EPIPE.
void ignore_sigpipe();

}  // namespace sledge::proc
