// Coding-agent file and process tools scoped to a workspace directory, plus
// app install/launch helpers for the build -> install -> profile loop.
#pragma once

#include <atomic>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/device_shell.hpp"
#include "core/json.hpp"

namespace sledge::tools {

class Workspace {
public:
    // `unrestricted` lets write/edit touch paths outside `root`. `private_files`
    // (Sledge's own config, which can hold API keys) are off limits to every
    // file tool, for reading as well as writing.
    explicit Workspace(std::string root, bool unrestricted = false, const std::vector<std::string>& private_files = {});

    const std::string& root() const { return root_; }
    bool unrestricted() const { return unrestricted_; }

    // Resolves a model-supplied path against the root. Writes must stay inside
    // the root unless unrestricted. Reads may go anywhere (e.g. /proc, /sys)
    // except the private files.
    std::optional<std::string> resolve(std::string_view path, bool for_write, std::string* error) const;
    // True when `path` is one of the private files, also through a symlink or
    // hard link, or would create one.
    bool is_private(const std::string& path) const;
    bool has_private_files() const { return !private_files_.empty(); }

    json::Value read_file(std::string_view path, int64_t start_line, int64_t max_lines) const;
    json::Value write_file(std::string_view path, std::string_view content) const;
    json::Value edit_file(std::string_view path, std::string_view old_text, std::string_view new_text,
                          bool replace_all) const;
    json::Value list_files(std::string_view path, bool recursive, int64_t max_entries) const;
    json::Value grep_files(std::string_view pattern, std::string_view path, std::string_view glob, bool ignore_case,
                           int64_t max_results) const;
    // Regular files under `path` that match a glob, newest first. A pattern without '/' (`*.cpp`) matches file
    // names at any depth; one with '/' (`src/**/*.glsl`) matches paths relative to `path`, where `**` stands for
    // any number of directories. `{a,b}` alternatives work. Skips .git, build*, node_modules and similar.
    json::Value glob_files(std::string_view pattern, std::string_view path, int64_t max_results) const;

private:
    std::string root_;
    bool unrestricted_;
    std::vector<std::string> private_files_;  // absolute, symlinks resolved where they exist
};

// Read-only git queries in the workspace root, so the model can look at the repository without a shell
// command that needs approval. They fail with an error message when git is missing or this is not a repository.
json::Value git_status(const Workspace& ws, const std::atomic<bool>* cancel);
// Parses `git status --porcelain=v1 --branch`: branch, upstream, ahead/behind, counts and "XY path" lines.
json::Value parse_git_status(std::string_view porcelain);

struct GitDiffOptions {
    std::string path;      // limit the diff to this file or directory
    std::string revision;  // e.g. HEAD~1 or main..HEAD; empty: the working tree against the index
    bool staged = false;   // the index against HEAD
    bool stat = false;     // only the per-file change summary
    const std::atomic<bool>* cancel = nullptr;
};
json::Value git_diff(const Workspace& ws, const GitDiffOptions& options);

struct ShellExecOptions {
    std::string command;
    std::string cwd;
    int timeout_sec = 120;
    bool privileged = false;  // run through rish/su/adb instead of the local shell
    size_t max_output = 16000;
    const std::atomic<bool>* cancel = nullptr;
};

json::Value shell_exec(const DeviceShell& sh, const Workspace& ws, const ShellExecOptions& options);

struct AppControlOptions {
    std::string action;  // launch, stop, install, uninstall, clear, info, list
    std::string package;
    std::string apk;
    std::string activity;
    const std::atomic<bool>* cancel = nullptr;
};

json::Value app_control(const DeviceShell& sh, const Workspace& ws, const AppControlOptions& options);
// Fields from `dumpsys package <pkg>` (version, SDK levels, ABI, flags).
json::Value parse_package_info(std::string_view dumpsys_package);

}  // namespace sledge::tools
