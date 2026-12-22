#include "agent/prompts.hpp"

#include <algorithm>
#include <utility>

#include <sys/stat.h>
#include <unistd.h>

#include "core/util.hpp"

namespace sledge::agent {

namespace {

constexpr size_t kMaxContextFileRead = 1u << 20;
constexpr size_t kTruncationNote = 160;  // room kept for the "[... truncated ...]" line

// `text` cut to at most `limit` bytes: at a line boundary when one is near, never inside a UTF-8 sequence.
std::string cut_cleanly(std::string_view text, size_t limit) {
    std::string_view head = utf8_prefix(text, limit);
    const size_t newline = head.rfind('\n');
    if (newline != std::string_view::npos && newline > limit / 2) head = head.substr(0, newline);
    return std::string(trim(head));
}

// The characters that could end the <skills> block early.
std::string escape_markup(std::string_view text) {
    std::string out;
    for (const char c : text) {
        if (c == '<') out += "&lt;";
        else if (c == '>') out += "&gt;";
        else if (c == '&') out += "&amp;";
        else out.push_back(c);
    }
    return out;
}

}  // namespace

ProjectContext load_project_context(const std::string& workspace_root, const std::string& home,
                                    const tools::Workspace* guard) {
    struct Candidate {
        std::string label;
        std::string path;
        bool global;
    };
    std::vector<Candidate> candidates;
    for (const char* name : {"AGENTS.md", "SLEDGE.md"}) {
        candidates.push_back({name, path_join(workspace_root, name), false});
    }
    for (const char* name : {"AGENTS.md", "SLEDGE.md"}) {
        candidates.push_back({std::string("~/.sledge/") + name, path_join(path_join(home, ".sledge"), name), true});
    }

    ProjectContext ctx;
    std::vector<std::pair<dev_t, ino_t>> seen;
    size_t remaining = kProjectContextBytes;
    for (const Candidate& c : candidates) {
        struct stat st {};
        if (::stat(c.path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (guard && guard->is_private(c.path)) continue;
        const std::pair<dev_t, ino_t> id{st.st_dev, st.st_ino};
        if (std::find(seen.begin(), seen.end(), id) != seen.end()) continue;
        seen.push_back(id);
        auto raw = read_text_file(c.path, kMaxContextFileRead);
        if (!raw) continue;
        std::string body = sanitize_utf8(trim(*raw));
        if (body.empty()) continue;

        ContextFile f;
        f.label = c.label;
        f.path = c.path;
        f.bytes = static_cast<size_t>(st.st_size);
        f.global = c.global;
        if (body.size() > remaining) {
            if (remaining < kTruncationNote + 200) {
                ctx.omitted.push_back(c.label);
                continue;
            }
            body = cut_cleanly(body, remaining - kTruncationNote);
            body += "\n[... " + c.label + " is " + human_bytes(f.bytes) + "; only the first " + human_bytes(body.size()) +
                    " are loaded ...]";
            f.truncated = true;
        }
        remaining -= std::min(remaining, body.size());
        f.text = std::move(body);
        ctx.files.push_back(std::move(f));
    }
    std::stable_partition(ctx.files.begin(), ctx.files.end(), [](const ContextFile& f) { return f.global; });
    return ctx;
}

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
- Native dev loop: find code with glob_files and grep_files, read the part you need with read_file (offset and limit), make focused edits with edit_file, build with shell_exec (cmake, ninja, ndk-build, gradle), install and launch with app_control, then measure again and compare with the baseline. Check your changes with git_status and git_diff.
- Multi-step work: write the plan with todo_list (init), mark each task start and done as you go, add tasks you discover. The user watches the list.
- Use shell_exec with privileged=true for pm, am, cmd, dumpsys, settings and setprop.
- Stay inside the workspace and say exactly which device settings you change.
Keep answers short: what you measured, what it means, what to do next.)";
    if (!ctx.extra.empty()) p += "\n\n" + ctx.extra;
    if (!ctx.project.empty()) {
        p += "\n\n# Project context\n\nThe user wrote these instructions for their projects; follow them.";
        for (const ContextFile& f : ctx.project.files) {
            p += "\n\n## " + f.label + (f.global ? " (global)" : " (workspace)") + "\n\n" + f.text;
        }
    }
    if (!ctx.skills.empty()) {
        p += "\n\n# Skills\n\nSkills are written instructions for particular jobs. When the task matches one, call "
             "read_skill with its name and follow it before you start.\n<skills>";
        for (const tools::Skill& s : ctx.skills) {
            p += "\n- " + escape_markup(s.name) + ": " + escape_markup(s.description);
        }
        p += "\n</skills>";
    }
    return p;
}

}  // namespace sledge::agent
