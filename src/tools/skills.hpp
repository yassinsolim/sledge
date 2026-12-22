// Skills and prompt templates the user keeps next to their projects.
//
//   <dir>/skills/<name>/SKILL.md   instructions the model loads on demand (read_skill); YAML frontmatter with
//                                  `name:` and `description:`, then Markdown
//   <dir>/prompts/<name>.md        a reusable prompt, run as /<name> [args] in `sledge chat`; `$ARGUMENTS` in the
//                                  text is replaced by the arguments, otherwise they are appended
//
// <dir> is <workspace>/.sledge or ~/.sledge (global). A workspace entry replaces a global one of the same name.
// Installed packages (tools/packages.hpp) add their own skills/ and prompts/ below both: a package entry is used
// only when neither the workspace nor ~/.sledge has one of that name, and the first package by name wins.
// Files that are Sledge's private files (the config with the API keys), also through a symlink or hard link, are
// never loaded.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "tools/workspace.hpp"

namespace sledge::tools {

struct Skill {
    std::string name;
    std::string description;  // one line
    std::string path;         // the SKILL.md
    bool global = false;      // from ~/.sledge (or a package) rather than the workspace
    std::string package;      // the installed package it came from, if any
};

struct PromptTemplate {
    std::string name;
    std::string description;  // one line
    std::string path;
    std::string body;  // without the frontmatter
    bool global = false;
    std::string package;  // the installed package it came from, if any
};

// Sorted by name. `home` is the directory that holds `.sledge`; `guard` (may be null) supplies the private files.
std::vector<Skill> discover_skills(const std::string& workspace_root, const std::string& home, const Workspace* guard);
std::vector<PromptTemplate> discover_prompts(const std::string& workspace_root, const std::string& home,
                                             const Workspace* guard);

// The skill's SKILL.md (frontmatter included), at most `max_bytes`. Empty `error` on success; `truncated` says
// whether the text was cut.
std::string read_skill_text(const Skill& skill, const Workspace* guard, size_t max_bytes, bool* truncated,
                            std::string* error);

// The user message a template stands for: `$ARGUMENTS` replaced by `args`, or `args` appended after a blank line
// when the template has no `$ARGUMENTS`.
std::string expand_prompt_template(const PromptTemplate& tpl, std::string_view args);

// Frontmatter of `text` ("---" line, `key: value` lines, "---" line): the value of `key`, quotes removed; the
// rest of the text in `body`. Exposed for tests.
std::string frontmatter_value(std::string_view text, std::string_view key, std::string* body = nullptr);

}  // namespace sledge::tools
