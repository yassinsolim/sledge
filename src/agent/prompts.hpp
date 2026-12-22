// System prompt for Android native development and game optimization, plus the project instructions
// (AGENTS.md / SLEDGE.md) that are appended to it.
#pragma once

#include <string>
#include <vector>

#include "agent/config.hpp"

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
// under both names (a symlink) is loaded once.
ProjectContext load_project_context(const std::string& workspace_root, const std::string& home);

struct PromptContext {
    std::string device;     // "AYN Thor, SM8550, Android 13"
    std::string privilege;  // how device commands run
    std::string workspace;
    std::string extra;      // user additions from the config
    ProjectContext project;
};

std::string build_system_prompt(const PromptContext& ctx);
std::string describe_privilege(const ShellConfig& shell);

}  // namespace sledge::agent
