// System prompt for Android native development and game optimization, plus the project instructions
// (AGENTS.md / SLEDGE.md), the lessons (lessons.md) and the skill catalog that are appended to it.
#pragma once

#include <string>
#include <vector>

#include "agent/config.hpp"
#include "tools/learn.hpp"
#include "tools/skills.hpp"
#include "tools/workspace.hpp"

namespace sledge::agent {

// Everything AGENTS.md and SLEDGE.md may add to the prompt, in total. Longer text is cut at a line boundary.
constexpr size_t kProjectContextBytes = 16 * 1024;

struct ContextFile {
    std::string label;  // "AGENTS.md", "SLEDGE.md" or "~/.sledge/AGENTS.md"
    std::string path;
    std::string text;      // what goes into the prompt
    size_t bytes = 0;      // size of the file
    bool truncated = false;
    bool global = false;   // from ~/.sledge rather than the workspace
};

struct ProjectContext {
    std::vector<ContextFile> files;     // in prompt order: global first, so the workspace has the last word
    std::vector<std::string> omitted;   // files left out because the size cap was already used up
    bool empty() const { return files.empty(); }
};

// Reads AGENTS.md and SLEDGE.md from the workspace root and from ~/.sledge (`home` is the directory that holds
// `.sledge`), within kProjectContextBytes in total; the workspace gets the budget first. A file that is reachable
// under both names (a symlink) is loaded once. A file that is one of `guard`'s private files (Sledge's config with
// the API keys), also through a symlink or hard link, is skipped.
ProjectContext load_project_context(const std::string& workspace_root, const std::string& home,
                                    const tools::Workspace* guard = nullptr);

struct PromptContext {
    std::string device;     // "AYN Thor, SM8550, Android 13"
    std::string privilege;  // how device commands run
    std::string workspace;
    std::string extra;      // user additions from the config
    ProjectContext project;
    std::vector<tools::Skill> skills;  // listed in the prompt; the model loads one with read_skill
    tools::LessonsContext lessons{};   // lessons.md of the workspace and of ~/.sledge, within kLessonsPromptBytes
    // Where the agent runs. `on_android` means this process is on the Android device itself (a Termux session or an
    // adb shell), so with direct, rish or su the device is the machine the agent works on and it must never run adb.
    // Privilege::Adb is the other way round: a development computer with a device attached.
    bool on_android{false};
    Privilege shell_mode{Privilege::Direct};
    std::string termux_prefix{};  // $PREFIX inside Termux (where clang, cmake, git, python and pkg live), else empty
};

std::string build_system_prompt(const PromptContext& ctx);
std::string describe_privilege(const ShellConfig& shell);

}  // namespace sledge::agent
