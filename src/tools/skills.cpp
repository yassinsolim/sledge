#include "tools/skills.hpp"

#include <algorithm>

#include <sys/stat.h>

#include "core/util.hpp"
#include "tools/packages.hpp"

namespace sledge::tools {

namespace {

constexpr size_t kMaxSkillFile = 1u << 20;
constexpr size_t kMaxDescription = 200;

// Whitespace collapsed to single spaces, cut at kMaxDescription.
std::string one_line(std::string_view text) {
    std::string out;
    bool space = true;
    for (const char c : text) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (!space) out.push_back(' ');
            space = true;
        } else {
            out.push_back(c);
            space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (out.size() > kMaxDescription) out = std::string(utf8_prefix(out, kMaxDescription)) + "...";
    return out;
}

// The first line of the body that is text, without Markdown heading marks.
std::string first_text_line(std::string_view body) {
    for (std::string_view line : split_lines(body)) {
        line = trim(line);
        while (!line.empty() && line.front() == '#') line.remove_prefix(1);
        line = trim(line);
        if (!line.empty()) return one_line(line);
    }
    return {};
}

bool regular_and_allowed(const std::string& path, const Workspace* guard) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    return !(guard && guard->is_private(path));
}

// Reads a file that passed the private-file check; nullopt when it is missing, private or unreadable.
std::optional<std::string> read_allowed(const std::string& path, const Workspace* guard, size_t max_bytes) {
    if (!regular_and_allowed(path, guard)) return std::nullopt;
    return read_text_file(path, max_bytes);
}

std::string sledge_dir(const std::string& base) { return path_join(base, ".sledge"); }

}  // namespace

std::string frontmatter_value(std::string_view text, std::string_view key, std::string* body) {
    if (body) *body = std::string(text);
    std::vector<std::string_view> lines = split_lines(text);
    if (lines.empty() || trim(lines[0]) != "---") return {};
    size_t close = 0;
    for (size_t i = 1; i < lines.size(); ++i) {
        if (trim(lines[i]) == "---") {
            close = i;
            break;
        }
    }
    if (close == 0) return {};
    std::string value;
    for (size_t i = 1; i < close; ++i) {
        const std::string_view line = lines[i];
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos || line.empty() || line[0] == ' ' || line[0] == '\t') continue;
        if (trim(line.substr(0, colon)) != key) continue;
        std::string_view v = trim(line.substr(colon + 1));
        if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front()) v = v.substr(1, v.size() - 2);
        value = std::string(v);
        break;
    }
    if (body) {
        const char* after = lines[close].data() + lines[close].size();
        const char* end = text.data() + text.size();
        while (after < end && (*after == '\r' || *after == '\n')) {
            ++after;
            if (after[-1] == '\n') break;
        }
        *body = std::string(after, static_cast<size_t>(end - after));
    }
    return value;
}

std::vector<Skill> discover_skills(const std::string& workspace_root, const std::string& home, const Workspace* guard) {
    std::vector<Skill> found;
    const auto scan = [&](const std::string& dir, bool global, const std::string& package) {
        for (const std::string& entry : list_directory(dir)) {
            const std::string path = path_join(path_join(dir, entry), "SKILL.md");
            auto text = read_allowed(path, guard, kMaxSkillFile);
            if (!text) continue;
            std::string body;
            const std::string declared = sanitize_utf8(frontmatter_value(*text, "name", &body));
            const std::string name = valid_entry_name(declared) ? declared : entry;
            if (!valid_entry_name(name)) continue;
            Skill s;
            s.name = name;
            s.description = one_line(sanitize_utf8(frontmatter_value(*text, "description")));
            if (s.description.empty()) s.description = first_text_line(sanitize_utf8(body));
            s.path = path;
            s.global = global;
            s.package = package;
            found.push_back(std::move(s));
        }
    };
    // Most specific first, so a workspace skill wins over a global one and both win over a package's.
    scan(path_join(sledge_dir(workspace_root), "skills"), false, "");
    scan(path_join(sledge_dir(home), "skills"), true, "");
    for (const std::string& pkg : package_dirs(home)) scan(path_join(pkg, "skills"), true, pkg.substr(pkg.find_last_of('/') + 1));
    std::vector<Skill> out;
    for (Skill& s : found) {
        if (std::none_of(out.begin(), out.end(), [&](const Skill& o) { return o.name == s.name; })) out.push_back(std::move(s));
    }
    std::sort(out.begin(), out.end(), [](const Skill& a, const Skill& b) { return a.name < b.name; });
    return out;
}

std::vector<PromptTemplate> discover_prompts(const std::string& workspace_root, const std::string& home,
                                             const Workspace* guard) {
    std::vector<PromptTemplate> out;
    const auto scan = [&](const std::string& dir, bool global, const std::string& package) {
        for (const std::string& entry : list_directory(dir)) {
            if (entry.size() <= 3 || entry.compare(entry.size() - 3, 3, ".md") != 0) continue;
            const std::string name = entry.substr(0, entry.size() - 3);
            if (!valid_entry_name(name)) continue;
            if (std::any_of(out.begin(), out.end(), [&](const PromptTemplate& o) { return o.name == name; })) continue;
            const std::string path = path_join(dir, entry);
            auto text = read_allowed(path, guard, kMaxSkillFile);
            if (!text) continue;
            PromptTemplate t;
            t.name = name;
            t.path = path;
            t.global = global;
            t.package = package;
            const std::string description = frontmatter_value(*text, "description", &t.body);
            t.body = std::string(trim(sanitize_utf8(t.body)));
            if (t.body.empty()) continue;
            t.description = one_line(sanitize_utf8(description));
            if (t.description.empty()) t.description = first_text_line(t.body);
            out.push_back(std::move(t));
        }
    };
    scan(path_join(sledge_dir(workspace_root), "prompts"), false, "");
    scan(path_join(sledge_dir(home), "prompts"), true, "");
    for (const std::string& pkg : package_dirs(home)) scan(path_join(pkg, "prompts"), true, pkg.substr(pkg.find_last_of('/') + 1));
    std::sort(out.begin(), out.end(), [](const PromptTemplate& a, const PromptTemplate& b) { return a.name < b.name; });
    return out;
}

std::string read_skill_text(const Skill& skill, const Workspace* guard, size_t max_bytes, bool* truncated,
                            std::string* error) {
    if (truncated) *truncated = false;
    auto text = read_allowed(skill.path, guard, kMaxSkillFile);
    if (!text) {
        if (error) *error = "skill '" + skill.name + "' cannot be read";
        return {};
    }
    std::string out = sanitize_utf8(*text);
    if (out.size() > max_bytes) {
        out = std::string(utf8_prefix(out, max_bytes));
        if (truncated) *truncated = true;
    }
    return out;
}

std::string expand_prompt_template(const PromptTemplate& tpl, std::string_view args) {
    constexpr std::string_view kPlaceholder = "$ARGUMENTS";
    args = trim(args);
    if (tpl.body.find(kPlaceholder) == std::string::npos) {
        return args.empty() ? tpl.body : tpl.body + "\n\n" + std::string(args);
    }
    std::string out;
    size_t at = 0;
    while (true) {
        const size_t hit = tpl.body.find(kPlaceholder, at);
        if (hit == std::string::npos) break;
        out.append(tpl.body, at, hit - at);
        out.append(args);
        at = hit + kPlaceholder.size();
    }
    out.append(tpl.body, at, std::string::npos);
    return out;
}

}  // namespace sledge::tools
