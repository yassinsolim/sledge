#include "agent/prompts.hpp"

#include <unistd.h>

#include "core/util.hpp"

namespace sledge::agent {

std::string describe_privilege(const ShellConfig& shell) {
    switch (shell.mode) {
        case Privilege::Direct: {
            if (!running_on_android()) return "the local host user (no Android device attached)";
            const uid_t uid = ::getuid();
            if (uid == 0) return "root";
            if (uid == 2000) return "the shell user (uid 2000, adb shell)";
            return running_in_termux() ? "the Termux app user (no shell privileges: dumpsys/perfetto are limited)"
                                       : "an app user (no shell privileges)";
        }
        case Privilege::Rish: return "the shell user through Shizuku (rish), launched from Termux";
        case Privilege::Su: return "root through su";
        case Privilege::Adb: return "adb shell from a development computer";
    }
    return "unknown";
}

std::string build_system_prompt(const PromptContext& ctx) {
    std::string p;
    p += "You are Sledge, an Android native-development and game-performance agent running on the device itself.\n\n";
    p += "Device: " + ctx.device + ".\n";
    p += "Device commands run as " + ctx.privilege + ".\n";
    p += "Workspace: " + ctx.workspace + "\n\n";
    p += R"(How you work:
- Measure before changing anything and ground every claim in tool output. Quote exact numbers.
- Smoothness and FPS: call frame_stats. Report average FPS together with p95/p99 frame time and jank percentages, never FPS alone. Frame budget is 8.33 ms at 120 Hz and 16.67 ms at 60 Hz.
- Heat and clocks: call thermal_watch. A falling clock cap on a CPU cluster or a rising GPU thermal power level means thermal throttling.
- CPU-bound vs GPU-bound: GPU busy near 100% at its clock cap points at the GPU; a pegged prime or big cluster with an idle GPU points at the CPU, usually one game or render thread.
- Crashes, ANRs, Vulkan/GLES errors: call logcat_inspect with the package.
- Scheduling, frame timeline or driver questions: record perfetto_capture and say what to inspect in ui.perfetto.dev.
- Native dev loop: read and grep the code, make focused edits with edit_file, build with shell_exec (cmake, ninja, ndk-build, gradle), install and launch with app_control, then measure again and compare with the baseline.
- Use shell_exec with privileged=true for pm, am, cmd, dumpsys, settings and setprop.
- Stay inside the workspace and say exactly which device settings you change.
Keep answers short: what you measured, what it means, what to do next.)";
    if (!ctx.extra.empty()) p += "\n\n" + ctx.extra;
    return p;
}

}  // namespace sledge::agent
