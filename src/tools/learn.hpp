// What the agent keeps for itself between sessions: lessons it saves and skills it writes.
//
//   <workspace>/.sledge/lessons.md   lessons for this project
//   ~/.sledge/lessons.md             lessons for every project on this device
//
// `save_lesson` appends one short entry (date, scope, the lesson, the evidence for it, and an optional guardrail) to
// one of the two files; `list_lessons` and `/lessons` read them back. Both files go into the system prompt of every
// conversation, beside AGENTS.md and the skill catalog, within kLessonsPromptBytes in total: when there are more
// lessons than fit, the newest are kept. A skill the agent writes with `manage_skill` is an ordinary
// <dir>/skills/<name>/SKILL.md (tools/skills.hpp), so `read_skill` finds it at once.
//
// Everything is read and written through the workspace's private-file guard (Sledge's config and credentials, also
// through a symlink or hard link, are never read as lessons or skills, and never overwritten by them).
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "core/json.hpp"
#include "tools/workspace.hpp"

namespace sledge::tools {

// What lessons.md files may add to the system prompt, in total.
constexpr size_t kLessonsPromptBytes = 8 * 1024;
// One lesson stays short: a sentence or two, the proof, and a rule.
constexpr size_t kMaxLessonBytes = 600;
constexpr size_t kMaxEvidenceBytes = 400;
constexpr size_t kMaxGuardrailBytes = 300;
// A lessons.md that grows past this refuses new entries (prune it by hand).
constexpr size_t kMaxLessonsFileBytes = 256 * 1024;
// The most a skill written through manage_skill may weigh (read_skill returns 64 KiB at most).
constexpr size_t kMaxManagedSkillBytes = 32 * 1024;

struct Lesson {
    std::string date;  // "2026-12-22"
    bool global = false;
    std::string text;
    std::string evidence;
    std::string guardrail;
};

// <workspace>/.sledge/lessons.md, or ~/.sledge/lessons.md (`home` is the directory that holds `.sledge`).
std::string lessons_path(const std::string& workspace_root, const std::string& home, bool global);

// The entries of a lessons.md, oldest first. An entry is a `## <date> [<scope>]` heading with `- Lesson:`,
// `- Evidence:` and `- Guardrail:` lines; text written by hand under a heading counts as the lesson, and a file
// without any heading is read as one lesson per line.
std::vector<Lesson> parse_lessons(std::string_view text, bool global);
// The entry save_lesson appends for `lesson` (a heading and its lines, newline-terminated).
std::string format_lesson(const Lesson& lesson, std::string_view scope_name);
// One line for the system prompt and /lessons: "- 2026-12-22: <lesson> Evidence: <e> Guardrail: <g>".
std::string render_lesson(const Lesson& lesson);

struct LessonSection {
    std::string label;  // "~/.sledge/lessons.md" or ".sledge/lessons.md"
    std::string path;
    bool global = false;
    std::string text;    // the entries that fit, one line each (what goes into the prompt)
    size_t shown = 0;    // entries in `text`
    size_t total = 0;    // entries in the file
};

struct LessonsContext {
    std::vector<LessonSection> sections;  // in prompt order: global first, so the workspace has the last word
    bool empty() const { return sections.empty(); }
};

// Reads both lessons files within kLessonsPromptBytes in total. The workspace's lessons get the budget first; of each
// file the newest entries are kept, and a note says how many older ones were left out. Files that are one of
// `guard`'s private files, or are not regular files, are skipped.
LessonsContext load_lessons(const std::string& workspace_root, const std::string& home, const Workspace* guard);

struct LessonRequest {
    std::string lesson;
    std::string evidence;   // the measurement, error or command output that shows it
    std::string guardrail;  // optional: a rule that prevents the mistake
    bool global = false;    // every project on this device rather than this workspace
};
// Appends one entry. The result has `saved`, `scope`, `path`, `date` and `lessons` (entries in the file), or
// `duplicate` when the same lesson is already there, or an `error`.
json::Value save_lesson(const Workspace& ws, const std::string& home, const LessonRequest& request);
// The lessons of `scope` ("workspace", "global" or "all"), the newest `limit` of them, oldest first.
json::Value list_lessons(const Workspace& ws, const std::string& home, std::string_view scope, int64_t limit);
// The listing list_lessons returned as text, for /lessons.
std::string format_lessons_text(const json::Value& listing);

// The message /reflect sends: review the session, then save what is reusable (`focus` narrows it).
std::string reflection_prompt(std::string_view focus);

struct SkillRequest {
    std::string action;       // create, update or delete
    std::string name;         // see valid_entry_name (tools/packages.hpp)
    std::string description;  // one line
    std::string content;      // the Markdown body, without frontmatter
    bool global = false;      // ~/.sledge/skills rather than <workspace>/.sledge/skills
};
// Writes, rewrites or removes <dir>/skills/<name>/SKILL.md. `update` keeps the description or the body that the
// request leaves out; `delete` also removes the skill's directory when nothing else is in it. A skill that exists
// only in an installed package is not touched. The result has `action`, `name`, `scope` and `path`, or an `error`.
json::Value manage_skill(const Workspace& ws, const std::string& home, const SkillRequest& request);

}  // namespace sledge::tools
