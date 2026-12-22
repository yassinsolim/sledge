// Packages: bundles of skills, prompt templates and extensions that live under ~/.sledge/packages/<name>/.
//
//   <package>/skills/<name>/SKILL.md          skills (tools/skills.hpp)
//   <package>/prompts/<name>.md               prompt templates (tools/skills.hpp)
//   <package>/extensions/<name>/extension.json  executable extensions (tools/extensions.hpp)
//   <package>/package.json                    optional: {"name": "...", "version": "...", "description": "..."}
//
// `sledge pkg install <dir-or-git-url>` copies a package into place, `sledge pkg list` shows what is installed and
// `sledge pkg remove <name>` deletes one. Skills and prompts from packages rank below the user's own
// (~/.sledge) and the workspace's (<workspace>/.sledge); extensions follow the same order.
//
// Installing copies regular files and directories only: symbolic links are not followed or copied, and a file that
// is Sledge's private config (the API keys), also through a hard link, is skipped, so a package can never carry a
// copy of it into a place where it would be loaded.
#pragma once

#include <atomic>
#include <string>
#include <string_view>
#include <vector>

#include "core/json.hpp"
#include "tools/workspace.hpp"

namespace sledge::tools {

// A name that is safe as a directory entry under ~/.sledge: letters, digits, '-', '_' and '.', at most 64 characters,
// not starting with a dot.
bool valid_entry_name(std::string_view name);

struct Package {
    std::string name;
    std::string dir;
    std::string version;      // from package.json
    std::string description;  // from package.json
    std::vector<std::string> skills;      // skills/<name>/SKILL.md
    std::vector<std::string> prompts;     // prompts/<name>.md
    std::vector<std::string> extensions;  // extensions/<name>/extension.json
};

// ~/.sledge/packages (`home` is the directory that holds `.sledge`).
std::string packages_dir(const std::string& home);
// The installed package directories, sorted by name. Entries that start with a dot (an install in progress) and
// files are left out.
std::vector<std::string> package_dirs(const std::string& home);
// Every installed package with what it provides. `guard` (may be null) supplies the private files.
std::vector<Package> list_packages(const std::string& home, const Workspace* guard);

struct InstallOptions {
    std::string name;    // overrides the name from package.json or the directory
    bool force = false;  // replace an installed package of the same name
    const std::atomic<bool>* cancel = nullptr;
};

struct PackageInstall {
    bool ok = false;
    std::string error;
    Package package;
    bool replaced = false;
    std::vector<std::string> skipped;  // what was not copied, and why
};

// Installs a package from a local directory, or from a git URL (https://, http://, ssh://, git://, file:// or
// user@host:path; cloned with --depth 1). The source must contain skills/, prompts/, extensions/ or package.json.
// Nothing is left behind when the install fails.
PackageInstall install_package(const std::string& home, const std::string& source, const InstallOptions& options,
                               const Workspace* guard);
// True when `source` is a git URL rather than a path.
bool is_git_source(std::string_view source);

// Deletes ~/.sledge/packages/<name>. False, with `*error` set, when no such package is installed.
bool remove_package(const std::string& home, const std::string& name, std::string* error);

json::Value package_json(const Package& p);
// A table: name, version, how many skills, prompts and extensions, description.
std::string format_package_list(const std::vector<Package>& packages);
// "skills: a, b; prompts: c; extensions: d" for what a package provides ("nothing" when it has none of them).
std::string describe_package_contents(const Package& p);

}  // namespace sledge::tools
