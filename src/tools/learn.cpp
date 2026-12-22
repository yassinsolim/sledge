#include "tools/learn.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <utility>

#include <sys/stat.h>
#include <unistd.h>

#include "core/util.hpp"
#include "tools/packages.hpp"
#include "tools/skills.hpp"

namespace sledge::tools {

namespace {

constexpr size_t kMaxRenderedLesson = 1200;  // one entry in the prompt, however long the hand-written text is
constexpr size_t kNoteReserve = 160;         // room for the "N older lessons are not shown" line
constexpr size_t kMaxLessonsRead = 512 * 1024;
constexpr size_t kMaxSkillDescription = 200;

json::Value error(std::string message) { return json::obj({{"error", std::move(message)}}); }

bool starts_with(std::string_view s, std::string_view prefix) { return s.substr(0, prefix.size()) == prefix; }

// One line of printable text: whitespace runs collapse to one space and control characters go, so a field can never
// start a new heading or entry of the file.
std::string one_line(std::string_view text) {
    std::string out;
    bool space = true;
    for (const unsigned char c : text) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (!space) out.push_back(' ');
            space = true;
        } else if (c >= 0x20 && c != 0x7f) {
            out.push_back(static_cast<char>(c));
            space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return sanitize_utf8(out);
}

std::string_view strip_bullet(std::string_view line) {
    line = trim(line);
    if (line.size() >= 2 && (line[0] == '-' || line[0] == '*' || line[0] == '+') && line[1] == ' ') line.remove_prefix(2);
    return trim(line);
}

// The text after "<key>:" when `line` starts with it (a bullet and spaces are allowed before the key).
bool field_value(std::string_view line, std::string_view key, std::string* value) {
    line = strip_bullet(line);
    if (!starts_with(line, key) || line.size() <= key.size() || line[key.size()] != ':') return false;
    *value = std::string(trim(line.substr(key.size() + 1)));
    return true;
}

std::optional<std::string> read_lessons_file(const std::string& path, const Workspace* guard) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return std::nullopt;
    if (guard && guard->is_private(path)) return std::nullopt;
    return read_text_file(path, kMaxLessonsRead);
}

constexpr const char* kLessonsHeader =
    "# Sledge lessons\n\nLessons Sledge saved with save_lesson, oldest first. Every conversation in this scope starts "
    "with them in its system prompt. Edit or delete entries freely.\n";

std::string scope_name(bool global) { return global ? "global" : "workspace"; }

json::Value lesson_json(const Lesson& l) {
    json::Value v = json::obj({{"date", l.date}, {"scope", scope_name(l.global)}, {"lesson", l.text}});
    if (!l.evidence.empty()) v.set("evidence", l.evidence);
    if (!l.guardrail.empty()) v.set("guardrail", l.guardrail);
    return v;
}

}  // namespace

std::string lessons_path(const std::string& workspace_root, const std::string& home, bool global) {
    return path_join(path_join(global ? home : workspace_root, ".sledge"), "lessons.md");
}

std::vector<Lesson> parse_lessons(std::string_view text, bool global) {
    std::vector<Lesson> out;
    Lesson current;
    std::string loose;  // hand-written text under a heading that has no "- Lesson:" line
    bool open = false;
    bool any_heading = false;
    const auto flush = [&] {
        if (open) {
            if (current.text.empty()) current.text = loose;
            if (!current.text.empty()) out.push_back(std::move(current));
        }
        current = Lesson();
        current.global = global;
        loose.clear();
    };
    current.global = global;
    for (const std::string_view line : split_lines(text)) {
        if (starts_with(line, "## ")) {
            flush();
            open = true;
            any_heading = true;
            const std::string_view heading = trim(line.substr(3));
            if (!heading.empty() && std::isdigit(static_cast<unsigned char>(heading.front()))) {
                current.date = std::string(heading.substr(0, heading.find_first_of(" [")));
            } else {
                loose = one_line(heading);  // a title written by hand: it starts the lesson's text
            }
            continue;
        }
        if (!open) continue;
        std::string value;
        if (field_value(line, "Lesson", &value)) {
            current.text = one_line(value);
        } else if (field_value(line, "Evidence", &value)) {
            current.evidence = one_line(value);
        } else if (field_value(line, "Guardrail", &value)) {
            current.guardrail = one_line(value);
        } else if (!trim(line).empty()) {
            const std::string piece = one_line(strip_bullet(line));
            if (!piece.empty()) loose += (loose.empty() ? "" : " ") + piece;
        }
    }
    flush();
    if (!any_heading) {
        // A plain list written by hand: one lesson per line (headings and the like are not lessons).
        for (const std::string_view line : split_lines(text)) {
            const std::string_view t = trim(line);
            if (t.empty() || t.front() == '#') continue;
            const std::string piece = one_line(strip_bullet(t));
            if (piece.empty()) continue;
            Lesson l;
            l.global = global;
            l.text = piece;
            out.push_back(std::move(l));
        }
    }
    return out;
}

std::string format_lesson(const Lesson& l, std::string_view scope) {
    std::string out = "## " + l.date + " [" + std::string(scope) + "]\n- Lesson: " + l.text + "\n";
    if (!l.evidence.empty()) out += "- Evidence: " + l.evidence + "\n";
    if (!l.guardrail.empty()) out += "- Guardrail: " + l.guardrail + "\n";
    return out;
}

std::string render_lesson(const Lesson& l) {
    std::string out = "- ";
    if (!l.date.empty()) out += l.date + ": ";
    out += l.text;
    if (!l.evidence.empty()) out += " Evidence: " + l.evidence;
    if (!l.guardrail.empty()) out += " Guardrail: " + l.guardrail;
    if (out.size() > kMaxRenderedLesson) out = std::string(utf8_prefix(out, kMaxRenderedLesson - 3)) + "...";
    return out;
}

LessonsContext load_lessons(const std::string& workspace_root, const std::string& home, const Workspace* guard) {
    struct Candidate {
        std::string label;
        std::string path;
        bool global;
    };
    // In budget order: the workspace's lessons are served first.
    const Candidate candidates[] = {{".sledge/lessons.md", lessons_path(workspace_root, home, false), false},
                                    {"~/.sledge/lessons.md", lessons_path(workspace_root, home, true), true}};
    LessonsContext ctx;
    std::vector<std::pair<dev_t, ino_t>> seen;
    size_t remaining = kLessonsPromptBytes;
    for (const Candidate& c : candidates) {
        struct stat st {};
        if (::stat(c.path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        const std::pair<dev_t, ino_t> id{st.st_dev, st.st_ino};
        if (std::find(seen.begin(), seen.end(), id) != seen.end()) continue;  // the workspace is the home directory
        seen.push_back(id);
        auto raw = read_lessons_file(c.path, guard);
        if (!raw) continue;
        const std::vector<Lesson> entries = parse_lessons(sanitize_utf8(*raw), c.global);
        if (entries.empty()) continue;
        std::vector<std::string> lines;
        size_t all = 0;
        for (const Lesson& l : entries) {
            lines.push_back(render_lesson(l));
            all += lines.back().size() + 1;
        }
        size_t first = 0;  // the oldest entry that is shown
        if (all > remaining) {
            // Keep the newest entries that fit, and say how many older ones were left out.
            const size_t budget = remaining > kNoteReserve ? remaining - kNoteReserve : 0;
            size_t used = 0;
            first = lines.size();
            for (size_t i = lines.size(); i-- > 0;) {
                if (used + lines[i].size() + 1 > budget) break;
                used += lines[i].size() + 1;
                first = i;
            }
            if (first == lines.size()) continue;
        }
        LessonSection section;
        section.label = c.label;
        section.path = c.path;
        section.global = c.global;
        section.total = lines.size();
        section.shown = lines.size() - first;
        if (first > 0) {
            section.text = "- (" + std::to_string(first) + " older lesson(s) are not shown; they are in " + c.label + ")\n";
        }
        for (size_t i = first; i < lines.size(); ++i) section.text += lines[i] + (i + 1 < lines.size() ? "\n" : "");
        remaining -= std::min(remaining, section.text.size());
        ctx.sections.push_back(std::move(section));
    }
    std::stable_partition(ctx.sections.begin(), ctx.sections.end(), [](const LessonSection& s) { return s.global; });
    return ctx;
}

json::Value save_lesson(const Workspace& ws, const std::string& home, const LessonRequest& req) {
    Lesson lesson;
    lesson.global = req.global;
    lesson.text = one_line(req.lesson);
    lesson.evidence = one_line(req.evidence);
    lesson.guardrail = one_line(req.guardrail);
    if (lesson.text.empty()) return error("the lesson is empty: say what to do or avoid, in a sentence or two");
    const struct {
        const char* name;
        const std::string& value;
        size_t limit;
    } limits[] = {{"lesson", lesson.text, kMaxLessonBytes},
                  {"evidence", lesson.evidence, kMaxEvidenceBytes},
                  {"guardrail", lesson.guardrail, kMaxGuardrailBytes}};
    for (const auto& l : limits) {
        if (l.value.size() > l.limit) {
            return error(strf("the %s is %zu bytes; keep it under %zu: a lesson is a short note, not a report", l.name,
                              l.value.size(), l.limit));
        }
    }
    lesson.date = local_time_string(wall_ms(), "%Y-%m-%d");

    const std::string path = lessons_path(ws.root(), home, req.global);
    std::string target = path;
    std::string err;
    if (req.global) {
        // Outside the workspace on purpose; only the private files are off limits.
        if (ws.is_private(path)) return error("refusing to write " + path + ": it is one of Sledge's private files");
    } else {
        auto resolved = ws.resolve(path, true, &err);
        if (!resolved) return error(err);
        target = *resolved;
    }
    std::string existing;
    unsigned mode = 0600;
    struct stat st {};
    if (::stat(target.c_str(), &st) == 0) {
        if (!S_ISREG(st.st_mode)) return error(target + " is not a regular file");
        auto text = read_text_file(target, kMaxLessonsFileBytes + 1);
        if (!text) return error("cannot read " + target + ": " + std::strerror(errno));
        existing = std::move(*text);
        mode = static_cast<unsigned>(st.st_mode & 07777);
    }
    const std::vector<Lesson> entries = parse_lessons(existing, req.global);
    for (const Lesson& e : entries) {
        if (iequals(e.text, lesson.text)) {
            return json::obj({{"saved", false},
                              {"duplicate", true},
                              {"scope", scope_name(req.global)},
                              {"path", target},
                              {"note", "this lesson is already saved; nothing was added"}});
        }
    }
    std::string updated = existing;
    if (updated.empty()) {
        updated = kLessonsHeader;
    } else if (updated.back() != '\n') {
        updated.push_back('\n');
    }
    updated += "\n" + format_lesson(lesson, scope_name(req.global));
    if (updated.size() > kMaxLessonsFileBytes) {
        return error(target + " is full (over " + human_bytes(kMaxLessonsFileBytes) + "): prune old entries by hand first");
    }
    if (!write_file_atomic(target, updated, &err, mode)) return error(err);
    json::Value out = json::obj({{"saved", true},
                                 {"scope", scope_name(req.global)},
                                 {"path", target},
                                 {"date", lesson.date},
                                 {"lessons", static_cast<int64_t>(entries.size() + 1)}});
    if (lesson.evidence.empty()) out.set("note", "saved without evidence: a lesson is easier to trust with the measurement or error that proves it");
    return out;
}

json::Value list_lessons(const Workspace& ws, const std::string& home, std::string_view scope, int64_t limit) {
    const std::string s = to_lower(trim(scope));
    if (!s.empty() && s != "all" && s != "workspace" && s != "global") return error("scope must be workspace, global or all");
    const size_t keep = static_cast<size_t>(std::clamp<int64_t>(limit <= 0 ? 50 : limit, 1, 500));
    json::Value list = json::Value::array();
    size_t total = 0;
    bool truncated = false;
    for (const bool global : {true, false}) {  // global first, like the system prompt
        if (s == (global ? "workspace" : "global")) continue;
        auto raw = read_lessons_file(lessons_path(ws.root(), home, global), &ws);
        if (!raw) continue;
        const std::vector<Lesson> entries = parse_lessons(sanitize_utf8(*raw), global);
        total += entries.size();
        const size_t first = entries.size() > keep ? entries.size() - keep : 0;
        truncated = truncated || first > 0;
        for (size_t i = first; i < entries.size(); ++i) list.push_back(lesson_json(entries[i]));
    }
    json::Value out = json::obj({{"lessons", std::move(list)},
                                 {"total", static_cast<int64_t>(total)},
                                 {"workspace_file", lessons_path(ws.root(), home, false)},
                                 {"global_file", lessons_path(ws.root(), home, true)}});
    if (truncated) out.set("truncated", true);
    return out;
}

std::string format_lessons_text(const json::Value& listing) {
    if (listing.contains("error")) return listing.get("error").as_string() + "\n";
    std::string out;
    for (const char* scope : {"global", "workspace"}) {
        std::string block;
        for (const json::Value& l : listing.get("lessons").as_array()) {
            if (l.get("scope").as_string() != scope) continue;
            block += "  " + (l.get("date").as_string().empty() ? std::string("          ") : l.get("date").as_string()) + "  " +
                     l.get("lesson").as_string() + "\n";
            if (!l.get("evidence").as_string().empty()) block += "              evidence: " + l.get("evidence").as_string() + "\n";
            if (!l.get("guardrail").as_string().empty()) block += "              guardrail: " + l.get("guardrail").as_string() + "\n";
        }
        if (block.empty()) continue;
        const bool global = std::string(scope) == "global";
        out += std::string(scope) + " (" + listing.get(global ? "global_file" : "workspace_file").as_string() + "):\n" + block;
    }
    if (out.empty()) return "no lessons yet: the agent saves them with save_lesson (try /reflect after some work)\n";
    return out;
}

std::string reflection_prompt(std::string_view focus) {
    std::string p =
        "Reflect on this session so far. Review what worked, what failed and what cost extra turns: commands that "
        "failed and how you fixed them, assumptions that turned out wrong, measurements that surprised you, steps the "
        "user had to correct.\n\n"
        "For every insight that is genuinely reusable on this device or in this project, and that you can back with "
        "evidence from this session:\n"
        "- call save_lesson (scope \"workspace\" for this project, \"global\" for this device or the user's habits) with "
        "the evidence and, when a rule would have prevented the mistake, a guardrail;\n"
        "- call manage_skill (create, or update an existing skill) when it is a multi-step procedure worth following "
        "again.\n\n"
        "Call list_lessons first so you do not save duplicates. Save nothing that is a guess, a one-off fact, or "
        "already in the lessons or in AGENTS.md. If nothing qualifies, say so in one sentence and save nothing. Finish "
        "with one line that says what you saved.";
    const std::string_view f = trim(focus);
    if (!f.empty()) p += "\n\nFocus on: " + std::string(f);
    return p;
}

// ---- skills ---------------------------------------------------------------------------------------------------------

namespace {

std::string compose_skill(std::string_view name, std::string_view description, std::string_view body) {
    return "---\nname: " + std::string(name) + "\ndescription: " + std::string(description) + "\n---\n\n" +
           std::string(trim(body)) + "\n";
}

// The directory of an installed package that holds a skill called `name`, or empty.
std::string package_with_skill(const std::string& home, std::string_view name) {
    for (const std::string& pkg : package_dirs(home)) {
        struct stat st {};
        if (::stat(path_join(path_join(path_join(pkg, "skills"), name), "SKILL.md").c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            return pkg.substr(pkg.find_last_of('/') + 1);
        }
    }
    return {};
}

}  // namespace

json::Value manage_skill(const Workspace& ws, const std::string& home, const SkillRequest& req) {
    const std::string action = to_lower(trim(req.action));
    if (action != "create" && action != "update" && action != "delete") return error("action must be create, update or delete");
    const std::string name(trim(req.name));
    if (!valid_entry_name(name)) {
        return error("'" + name + "' is not a usable skill name: letters, digits, '-', '_' and '.', at most 64 characters, "
                     "not starting with a dot");
    }
    const std::string base = path_join(req.global ? home : ws.root(), ".sledge");
    const std::string skills_dir = path_join(base, "skills");
    const std::string dir = path_join(skills_dir, name);
    const std::string file = path_join(dir, "SKILL.md");
    const char* scope = req.global ? "global" : "workspace";

    std::string target = file;
    std::string err;
    if (req.global) {
        if (ws.is_private(file)) return error("refusing to touch " + file + ": it is one of Sledge's private files");
    } else {
        auto resolved = ws.resolve(file, true, &err);
        if (!resolved) return error(err);
        target = *resolved;
    }
    struct stat st {};
    const bool exists = ::stat(target.c_str(), &st) == 0;
    if (exists && !S_ISREG(st.st_mode)) return error(target + " is not a regular file");

    if (action == "delete" || action == "update") {
        if (!exists) {
            const std::string package = package_with_skill(home, name);
            if (!package.empty()) {
                return error("skill '" + name + "' comes from the installed package '" + package +
                             "' and is left alone: create a skill with that name to override it, or `sledge pkg remove " +
                             package + "`");
            }
            return error("there is no " + std::string(scope) + " skill named '" + name + "' (action create makes one)");
        }
    } else if (exists) {
        return error("the " + std::string(scope) + " skill '" + name + "' already exists: use action update");
    } else {
        // Names are matched without regard to case by read_skill, so a second spelling would hide one of them.
        for (const std::string& other : list_directory(skills_dir)) {
            if (other != name && iequals(other, name)) {
                return error("a skill named '" + other + "' exists in " + skills_dir + "; names differ only in case");
            }
        }
    }

    if (action == "delete") {
        if (::unlink(target.c_str()) != 0) return error("cannot remove " + target + ": " + std::strerror(errno));
        const bool removed_dir = ::rmdir(parent_path(target).c_str()) == 0;  // only when nothing else is in it
        return json::obj({{"action", "deleted"}, {"name", name}, {"scope", scope}, {"path", target}, {"removed_dir", removed_dir}});
    }

    // create / update: what the request leaves out, update keeps.
    std::string body;
    std::string description = one_line(req.description);
    const std::string given_description = frontmatter_value(req.content, "description", &body);  // tolerates frontmatter in `content`
    if (description.empty()) description = one_line(given_description);
    body = std::string(trim(sanitize_utf8(body)));
    if (action == "update") {
        auto old = read_text_file(target, 1u << 20);
        if (!old) return error("cannot read " + target + ": " + std::strerror(errno));
        std::string old_body;
        const std::string old_description = frontmatter_value(sanitize_utf8(*old), "description", &old_body);
        if (description.empty() && body.empty()) return error("nothing to update: give a description and/or content");
        if (description.empty()) description = one_line(old_description);
        if (body.empty()) body = std::string(trim(old_body));
    }
    if (description.empty()) return error("a skill needs a one-line description (what it is for and when to use it)");
    if (description.size() > kMaxSkillDescription) {
        return error(strf("the description is %zu bytes; keep it to one line under %zu", description.size(), kMaxSkillDescription));
    }
    if (body.empty()) return error("a skill needs content: the instructions, as Markdown");
    const std::string text = compose_skill(name, description, body);
    if (text.size() > kMaxManagedSkillBytes) {
        return error(strf("the skill is %s; keep it under %s", human_bytes(text.size()).c_str(),
                          human_bytes(kMaxManagedSkillBytes).c_str()));
    }
    const unsigned mode = exists ? static_cast<unsigned>(st.st_mode & 07777) : 0644u;
    if (!write_file_atomic(target, text, &err, mode)) return error(err);
    return json::obj({{"action", action == "create" ? "created" : "updated"},
                      {"name", name},
                      {"scope", scope},
                      {"path", target},
                      {"description", description},
                      {"bytes", static_cast<int64_t>(text.size())}});
}

}  // namespace sledge::tools
