#include "agent/session.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <random>
#include <set>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/util.hpp"
#include "tools/todo.hpp"
#include "tools/workspace.hpp"

namespace sledge::agent {

namespace {

constexpr std::string_view kSuffix = ".jsonl";
constexpr int kFormatVersion = 1;
constexpr size_t kPreviewBytes = 120;
constexpr size_t kMarkdownOutputBytes = 2000;
constexpr size_t kMaxLabelBytes = 60;

bool starts_with(std::string_view s, std::string_view prefix) { return s.substr(0, prefix.size()) == prefix; }
bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

// Calls `fn` with every line of the file, without its line ending. False when the file cannot be opened.
bool for_each_line(const std::string& path, const std::function<void(std::string_view)>& fn) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char* buf = nullptr;
    size_t cap = 0;
    ssize_t n;
    while ((n = ::getline(&buf, &cap, f)) >= 0) {
        std::string_view line(buf, static_cast<size_t>(n));
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.remove_suffix(1);
        fn(line);
    }
    std::free(buf);
    std::fclose(f);
    return true;
}

// Whitespace collapsed to single spaces, cut at `max_bytes` (never inside a UTF-8 sequence).
std::string one_line(std::string_view text, size_t max_bytes) {
    std::string out;
    bool space = true;  // also drops leading whitespace
    for (const char c : text) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            if (!space) out.push_back(' ');
            space = true;
        } else {
            out.push_back(c);
            space = false;
        }
        if (out.size() > max_bytes + 8) break;
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (out.size() > max_bytes) out = std::string(utf8_prefix(out, max_bytes)) + "...";
    return out;
}

std::string model_label(const std::string& provider, const std::string& model) {
    if (model.empty()) return provider.empty() ? std::string("?") : provider;
    return provider.empty() ? model : provider + ":" + model;
}

// One line of printable text for a label or an id that came from a file: whitespace collapsed, control characters
// (terminal escapes) dropped, cut at `max_bytes`.
std::string clean_label(std::string_view text, size_t max_bytes) {
    std::string filtered;
    filtered.reserve(text.size());
    for (const unsigned char c : text) {
        if (c == '\n' || c == '\r' || c == '\t') {
            filtered.push_back(' ');
        } else if (c >= 0x20 && c != 0x7f) {
            filtered.push_back(static_cast<char>(c));
        }
    }
    return one_line(sanitize_utf8(filtered), max_bytes);
}

json::Value header_json(const SessionMeta& meta) {
    json::Value v = json::obj({{"type", "session"},
                               {"version", kFormatVersion},
                               {"id", meta.id},
                               {"created", meta.created},
                               {"workspace", meta.workspace},
                               {"provider", meta.provider},
                               {"model", meta.model},
                               {"sledge", meta.sledge}});
    if (!meta.parent_session.empty()) {
        v.set("parent_session", meta.parent_session);
        v.set("branch_point", meta.branch_point);
    }
    if (!meta.label.empty()) v.set("label", meta.label);
    return v;
}

SessionMeta meta_from_header(const json::Value& v) {
    SessionMeta m;
    m.id = v.get("id").as_string();
    m.created = v.get("created").as_string();
    m.workspace = v.get("workspace").as_string();
    m.provider = v.get("provider").as_string();
    m.model = v.get("model").as_string();
    m.sledge = v.get("sledge").as_string();
    m.parent_session = clean_label(v.get("parent_session").as_string(), 128);
    if (!m.parent_session.empty()) {
        m.branch_point = static_cast<int>(std::clamp<int64_t>(v.get("branch_point").as_int(), 0, 1 << 20));
    }
    m.label = clean_label(v.get("label").as_string(), kMaxLabelBytes);
    return m;
}

// "type" and "role" come first, so listings can classify a line by its prefix without parsing it.
json::Value message_json(const Message& m) {
    json::Value v = json::obj(
        {{"type", "message"}, {"role", role_name(m.role)}, {"t", wall_ms()}, {"content", m.content}});
    if (!m.reasoning.empty()) v.set("reasoning", m.reasoning);
    if (!m.tool_calls.empty()) {
        json::Value calls = json::Value::array();
        for (const ToolCall& tc : m.tool_calls) {
            json::Value c = json::obj({{"id", tc.id},
                                       {"name", tc.name},
                                       {"arguments", tc.arguments.is_null() ? json::Value::object() : tc.arguments}});
            if (!tc.error.empty()) c.set("error", tc.error);
            calls.push_back(std::move(c));
        }
        v.set("tool_calls", std::move(calls));
    }
    if (m.role == Role::Tool) {
        v.set("tool_call_id", m.tool_call_id);
        v.set("name", m.tool_name);
        if (!m.summary.empty()) v.set("summary", m.summary);
        v.set("ok", m.ok);
    }
    return v;
}

std::optional<Message> message_from_json(const json::Value& v) {
    const std::string& role = v.get("role").as_string();
    Message m;
    if (role == "user") {
        m.role = Role::User;
    } else if (role == "assistant") {
        m.role = Role::Assistant;
    } else if (role == "tool") {
        m.role = Role::Tool;
    } else {
        return std::nullopt;
    }
    m.content = v.get("content").as_string();
    m.reasoning = v.get("reasoning").as_string();
    for (const json::Value& c : v.get("tool_calls").as_array()) {
        ToolCall tc;
        tc.id = c.get("id").as_string();
        tc.name = c.get("name").as_string();
        tc.arguments = c.get("arguments").is_object() ? c.get("arguments") : json::Value::object();
        tc.error = c.get("error").as_string();
        m.tool_calls.push_back(std::move(tc));
    }
    if (m.role == Role::Tool) {
        m.tool_call_id = v.get("tool_call_id").as_string();
        m.tool_name = v.get("name").as_string();
        m.summary = v.get("summary").as_string();
        m.ok = v.get("ok").is_bool() ? v.get("ok").as_bool() : true;
    }
    return m;
}

// Summary of one session file. Only the header, user lines and model lines are parsed; the rest of the
// (possibly large) file is classified by its prefix.
std::optional<SessionSummary> summarize(const std::string& path, const std::string& id) {
    struct Exchange {
        int messages = 0;
        int tools = 0;
        std::string preview;
    };
    constexpr std::string_view kUser = R"({"type":"message","role":"user")";
    constexpr std::string_view kAssistant = R"({"type":"message","role":"assistant")";
    constexpr std::string_view kTool = R"({"type":"message","role":"tool")";
    constexpr std::string_view kUndo = R"({"type":"undo")";
    constexpr std::string_view kModel = R"({"type":"model")";

    SessionSummary s;
    s.id = id;
    s.path = path;
    bool have_header = false;
    bool first_line = true;
    std::vector<Exchange> exchanges;
    const bool opened = for_each_line(path, [&](std::string_view line) {
        if (first_line) {
            first_line = false;
            auto header = json::parse(line);
            if (!header || header->get("type").as_string() != "session") return;
            const SessionMeta meta = meta_from_header(*header);
            s.created = meta.created;
            s.workspace = meta.workspace;
            s.provider = meta.provider;
            s.model = meta.model;
            s.parent_session = meta.parent_session;
            s.branch_point = meta.branch_point;
            s.label = meta.label;
            have_header = true;
            return;
        }
        if (!have_header) return;
        if (starts_with(line, kUser)) {
            if (auto v = json::parse(line)) {
                exchanges.push_back(Exchange{1, 0, one_line(v->get("content").as_string(), kPreviewBytes)});
            }
        } else if (starts_with(line, kAssistant)) {
            if (!exchanges.empty()) ++exchanges.back().messages;
        } else if (starts_with(line, kTool)) {
            if (!exchanges.empty()) {
                ++exchanges.back().messages;
                ++exchanges.back().tools;
            }
        } else if (starts_with(line, kUndo)) {
            if (!exchanges.empty()) exchanges.pop_back();
        } else if (starts_with(line, kModel)) {
            if (auto v = json::parse(line)) {
                s.provider = v->get("provider").as_string();
                s.model = v->get("model").as_string();
            }
        }
    });
    if (!opened || !have_header) return std::nullopt;
    for (const Exchange& e : exchanges) {
        s.messages += e.messages;
        s.tool_calls += e.tools;
    }
    s.turns = static_cast<int>(exchanges.size());
    if (!exchanges.empty()) s.first_prompt = exchanges.front().preview;
    struct stat st {};
    if (::stat(path.c_str(), &st) == 0) s.updated_ms = static_cast<int64_t>(st.st_mtime) * 1000;
    return s;
}

// A backtick fence longer than any run of backticks inside `text`.
std::string fence_for(std::string_view text) {
    size_t longest = 0;
    size_t run = 0;
    for (const char c : text) {
        run = c == '`' ? run + 1 : 0;
        longest = std::max(longest, run);
    }
    return std::string(std::max<size_t>(3, longest + 1), '`');
}

std::string code_block(std::string_view text, const char* lang) {
    const std::string fence = fence_for(text);
    return fence + lang + "\n" + std::string(text) + "\n" + fence + "\n";
}

}  // namespace

std::string default_sessions_dir() {
    const std::string xdg = env("XDG_DATA_HOME");
    if (!xdg.empty()) return xdg + "/sledge/sessions";
    return home_dir() + "/.sledge/sessions";
}

std::string new_session_id() {
    std::random_device rd;
    return timestamp_for_filename() + strf("-%04x", static_cast<unsigned>(rd() & 0xFFFF));
}

std::string session_id_from_path(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    std::string name = path.substr(slash == std::string::npos ? 0 : slash + 1);
    if (name.size() > kSuffix.size() && ends_with(name, kSuffix)) name.resize(name.size() - kSuffix.size());
    return name;
}

size_t pop_last_exchange(std::vector<Message>& history, std::string* prompt) {
    size_t i = history.size();
    while (i > 0 && history[i - 1].role != Role::User) --i;
    if (i == 0) return 0;
    --i;
    if (prompt) *prompt = history[i].content;
    const size_t removed = history.size() - i;
    history.erase(history.begin() + static_cast<long>(i), history.end());
    return removed;
}

int count_exchanges(const std::vector<Message>& messages) {
    int n = 0;
    for (const Message& m : messages) n += m.role == Role::User ? 1 : 0;
    return n;
}

// ---- writer ---------------------------------------------------------------------------

SessionFile::~SessionFile() {
    if (fd_ >= 0) ::close(fd_);
}

std::unique_ptr<SessionFile> SessionFile::create(const std::string& dir, const SessionMeta& meta, std::string* error) {
    if (!is_directory(dir)) {
        if (!make_dirs(dir)) {
            if (error) *error = "cannot create " + dir;
            return nullptr;
        }
        ::chmod(dir.c_str(), 0700);  // transcripts hold tool output
    }
    const std::string path = path_join(dir, meta.id + std::string(kSuffix));
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_APPEND | O_CLOEXEC, 0600);
    if (fd < 0) {
        if (error) *error = "cannot create " + path + ": " + std::strerror(errno);
        return nullptr;
    }
    std::unique_ptr<SessionFile> file(new SessionFile(fd, path));
    if (!file->write_line(header_json(meta))) {
        if (error) *error = "cannot write " + path + ": " + std::strerror(errno);
        ::unlink(path.c_str());
        return nullptr;
    }
    return file;
}

std::unique_ptr<SessionFile> SessionFile::append_to(const std::string& path, std::string* error) {
    const int fd = ::open(path.c_str(), O_RDWR | O_APPEND | O_CLOEXEC);
    if (fd < 0) {
        if (error) *error = "cannot open " + path + ": " + std::strerror(errno);
        return nullptr;
    }
    // A crash can leave the last line unfinished; start on a fresh line so the next record stays parseable.
    struct stat st {};
    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
        char last = '\n';
        if (::pread(fd, &last, 1, st.st_size - 1) == 1 && last != '\n') {
            const ssize_t n = ::write(fd, "\n", 1);
            (void)n;
        }
    }
    return std::unique_ptr<SessionFile>(new SessionFile(fd, path));
}

bool SessionFile::write_line(const json::Value& line) {
    std::string text = line.dump();
    text.push_back('\n');
    size_t off = 0;
    while (off < text.size()) {
        const ssize_t n = ::write(fd_, text.data() + off, text.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

bool SessionFile::write_message(const Message& m) { return write_line(message_json(m)); }

bool SessionFile::write_undo() { return write_line(json::obj({{"type", "undo"}, {"t", wall_ms()}})); }

bool SessionFile::write_model(const std::string& provider, const std::string& model,
                              const std::string& reasoning_effort) {
    json::Value v = json::obj({{"type", "model"}, {"t", wall_ms()}, {"provider", provider}, {"model", model}});
    if (!reasoning_effort.empty()) v.set("reasoning_effort", reasoning_effort);
    return write_line(v);
}

// ---- reading --------------------------------------------------------------------------

int repair_interrupted_tool_calls(std::vector<Message>& messages) {
    int added = 0;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role != Role::Assistant || messages[i].tool_calls.empty()) continue;
        size_t end = i + 1;  // one past the results that follow this assistant turn
        while (end < messages.size() && messages[end].role == Role::Tool) ++end;
        std::vector<Message> missing;
        for (const ToolCall& call : messages[i].tool_calls) {
            bool answered = false;
            for (size_t j = i + 1; j < end && !answered; ++j) answered = messages[j].tool_call_id == call.id;
            if (answered) continue;
            Message m;
            m.role = Role::Tool;
            m.tool_call_id = call.id;
            m.tool_name = call.name;
            m.content = kInterruptedToolResult;
            m.summary = "interrupted";
            m.ok = false;
            missing.push_back(std::move(m));
        }
        if (missing.empty()) continue;
        added += static_cast<int>(missing.size());
        const size_t count = missing.size();
        messages.insert(messages.begin() + static_cast<std::ptrdiff_t>(end), std::make_move_iterator(missing.begin()),
                        std::make_move_iterator(missing.end()));
        i = end + count - 1;
    }
    return added;
}

std::optional<LoadedSession> load_session(const std::string& path, std::string* error) {
    LoadedSession out;
    bool have_header = false;
    const bool opened = for_each_line(path, [&](std::string_view line) {
        if (trim(line).empty()) return;
        auto v = json::parse(line);
        if (!v || !v->is_object()) {
            ++out.skipped_lines;
            return;
        }
        const std::string& type = v->get("type").as_string();
        if (type == "session") {
            if (!have_header) out.meta = meta_from_header(*v);
            have_header = true;
        } else if (type == "message") {
            if (auto m = message_from_json(*v)) {
                out.messages.push_back(std::move(*m));
            } else {
                ++out.skipped_lines;
            }
        } else if (type == "undo") {
            pop_last_exchange(out.messages);
        } else if (type == "model") {
            out.meta.provider = v->get("provider").as_string();
            out.meta.model = v->get("model").as_string();
        }
    });
    if (!opened) {
        if (error) *error = "cannot read " + path + ": " + std::strerror(errno);
        return std::nullopt;
    }
    if (!have_header) {
        if (error) *error = path + " is not a Sledge session (no header line)";
        return std::nullopt;
    }
    out.repaired_tool_calls = repair_interrupted_tool_calls(out.messages);
    return out;
}

std::vector<SessionSummary> list_sessions(const std::string& dir, const tools::Workspace* guard) {
    std::vector<SessionSummary> out;
    for (const std::string& name : list_directory(dir)) {
        if (!ends_with(name, kSuffix)) continue;
        const std::string path = path_join(dir, name);
        if (guard && guard->is_private(path)) continue;
        if (auto s = summarize(path, name.substr(0, name.size() - kSuffix.size()))) out.push_back(std::move(*s));
    }
    std::sort(out.begin(), out.end(), [](const SessionSummary& a, const SessionSummary& b) {
        return a.updated_ms != b.updated_ms ? a.updated_ms > b.updated_ms : a.id > b.id;
    });
    return out;
}

std::optional<std::string> find_session(const std::string& dir, std::string_view id_or_path, std::string* error) {
    const std::string arg(trim(id_or_path));
    if (arg.empty()) {
        if (error) *error = "no session id given";
        return std::nullopt;
    }
    if (arg.find('/') != std::string::npos || ends_with(arg, kSuffix)) {
        const std::string path = arg == "~" || arg.rfind("~/", 0) == 0 ? home_dir() + arg.substr(1) : arg;
        if (!path_exists(path)) {
            if (error) *error = "no such session file: " + path;
            return std::nullopt;
        }
        return path;
    }
    std::vector<std::string> matches;
    for (const std::string& name : list_directory(dir)) {
        if (!ends_with(name, kSuffix)) continue;
        const std::string id = name.substr(0, name.size() - kSuffix.size());
        if (id == arg) return path_join(dir, name);
        if (starts_with(id, arg)) matches.push_back(id);
    }
    if (matches.size() == 1) return path_join(dir, matches[0] + std::string(kSuffix));
    if (error) {
        *error = matches.empty() ? "no session '" + arg + "' in " + dir + " (sledge sessions lists them)"
                                 : "'" + arg + "' matches several sessions (" + join(matches, ", ") +
                                       "); give more of the id";
    }
    return std::nullopt;
}

std::optional<SessionSummary> latest_session(const std::vector<SessionSummary>& sessions, std::string_view workspace,
                                             bool* other_workspace) {
    if (other_workspace) *other_workspace = false;
    for (const SessionSummary& s : sessions) {
        if (s.workspace == workspace) return s;
    }
    if (sessions.empty()) return std::nullopt;
    if (other_workspace) *other_workspace = true;
    return sessions.front();
}

// ---- branches ----------------------------------------------------------------------------

std::optional<ForkedSession> fork_session(const std::string& dir, const std::string& parent_path,
                                          const SessionMeta& child, int exchange_index, std::string* error,
                                          const tools::Workspace* guard) {
    if (guard && guard->is_private(parent_path)) {
        if (error) *error = parent_path + " is Sledge's private config file, not a session";
        return std::nullopt;
    }
    auto parent = load_session(parent_path, error);
    if (!parent) return std::nullopt;
    const int total = count_exchanges(parent->messages);
    if (total == 0) {
        if (error) *error = "nothing to branch: the conversation has no turns yet";
        return std::nullopt;
    }
    const int keep = exchange_index <= 0 ? total : exchange_index;
    if (keep > total) {
        if (error) {
            *error = strf("turn %d does not exist: the conversation has %d turn%s", keep, total, total == 1 ? "" : "s");
        }
        return std::nullopt;
    }

    ForkedSession out;
    out.parent_turns = total;
    out.meta = child;
    out.meta.created = iso8601_utc(wall_ms());
    out.meta.parent_session = session_id_from_path(parent_path);
    out.meta.branch_point = keep;
    out.meta.label = clean_label(child.label, kMaxLabelBytes);
    size_t end = parent->messages.size();
    int seen = 0;
    for (size_t i = 0; i < parent->messages.size(); ++i) {
        if (parent->messages[i].role == Role::User && ++seen > keep) {
            end = i;
            break;
        }
    }
    out.messages.assign(std::make_move_iterator(parent->messages.begin()),
                        std::make_move_iterator(parent->messages.begin() + static_cast<std::ptrdiff_t>(end)));

    // A clash with an existing id needs the same second and the same four random digits.
    for (int attempt = 0; attempt < 8 && !out.file; ++attempt) {
        out.meta.id = new_session_id();
        if (path_exists(path_join(dir, out.meta.id + std::string(kSuffix)))) continue;
        out.file = SessionFile::create(dir, out.meta, error);
        if (!out.file) return std::nullopt;
    }
    if (!out.file) {
        if (error) *error = "cannot pick a free session id in " + dir;
        return std::nullopt;
    }
    out.path = out.file->path();
    for (const Message& m : out.messages) {
        if (out.file->write_message(m)) continue;
        if (error) *error = "cannot write " + out.path + ": " + std::strerror(errno);
        ::unlink(out.path.c_str());
        return std::nullopt;
    }
    return out;
}

BranchArgs parse_branch_args(std::string_view text) {
    BranchArgs out;
    std::vector<std::string_view> words = split_ws(trim(text));
    if (!words.empty() && words.back().find_first_not_of("0123456789") == std::string_view::npos) {
        const auto turn = parse_int(words.back());
        if (!turn || *turn < 1 || *turn > (1 << 20)) {
            out.error = "the turn must be a whole number of 1 or more (/status shows how many turns there are)";
            return out;
        }
        out.turn = static_cast<int>(*turn);
        words.pop_back();
    }
    for (const std::string_view w : words) out.label += (out.label.empty() ? "" : " ") + std::string(w);
    return out;
}

std::string format_session_tree(const std::vector<SessionSummary>& sessions, std::string_view current_id) {
    std::map<std::string, const SessionSummary*, std::less<>> by_id;
    for (const SessionSummary& s : sessions) by_id.emplace(s.id, &s);
    const auto current = by_id.find(current_id);
    if (current == by_id.end()) return {};

    std::map<std::string, std::vector<const SessionSummary*>> children;
    for (const SessionSummary& s : sessions) {
        if (!s.parent_session.empty()) children[s.parent_session].push_back(&s);
    }
    for (auto& entry : children) {
        std::sort(entry.second.begin(), entry.second.end(), [](const SessionSummary* a, const SessionSummary* b) {
            return a->created != b->created ? a->created < b->created : a->id < b->id;
        });
    }

    // Up to the oldest ancestor that is still saved. The set stops a damaged file that names its own descendant.
    const SessionSummary* root = current->second;
    std::set<std::string> climbed{root->id};
    while (!root->parent_session.empty()) {
        const auto parent = by_id.find(root->parent_session);
        if (parent == by_id.end() || !climbed.insert(parent->second->id).second) break;
        root = parent->second;
    }

    std::string out;
    const auto row = [&](const SessionSummary& s, const std::string& prefix, bool is_root) {
        std::string text = s.id;
        if (!s.parent_session.empty()) {
            if (!s.label.empty()) text += "  [" + s.label + "]";
            text += strf("  from turn %d", s.branch_point);
        }
        text += strf("  %d turn%s", s.turns, s.turns == 1 ? "" : "s");
        if (is_root && !s.first_prompt.empty()) text += "  \"" + one_line(s.first_prompt, 50) + "\"";
        if (is_root && !s.parent_session.empty() && by_id.find(s.parent_session) == by_id.end()) {
            text += "  (branched from " + s.parent_session + ", no longer saved)";
        }
        out += strf("%c %s%s\n", s.id == current_id ? '*' : ' ', prefix.c_str(), text.c_str());
    };

    std::set<std::string> drawn{root->id};
    row(*root, "", true);
    std::function<void(const SessionSummary&, const std::string&)> walk = [&](const SessionSummary& node,
                                                                             const std::string& indent) {
        const auto it = children.find(node.id);
        if (it == children.end()) return;
        std::vector<const SessionSummary*> kids;
        for (const SessionSummary* kid : it->second) {
            if (drawn.insert(kid->id).second) kids.push_back(kid);
        }
        for (size_t i = 0; i < kids.size(); ++i) {
            const bool last = i + 1 == kids.size();
            row(*kids[i], indent + (last ? "`-- " : "|-- "), false);
            walk(*kids[i], indent + (last ? "    " : "|   "));
        }
    };
    walk(*root, "");
    return out;
}

// ---- output formats ----------------------------------------------------------------------

std::string serialize_session(const SessionMeta& meta, const std::vector<Message>& messages) {
    std::string out = header_json(meta).dump() + "\n";
    for (const Message& m : messages) {
        if (m.role != Role::System) out += message_json(m).dump() + "\n";
    }
    return out;
}

std::string export_markdown(const SessionMeta& meta, const std::vector<Message>& messages, const json::Value& todos) {
    std::string out = "# Sledge session" + (meta.id.empty() ? std::string() : " " + meta.id) + "\n\n";
    if (!meta.created.empty()) out += "- Started: " + meta.created + "\n";
    out += "- Model: " + model_label(meta.provider, meta.model) + "\n";
    if (!meta.workspace.empty()) out += "- Workspace: `" + meta.workspace + "`\n";
    out += "\n";
    for (const Message& m : messages) {
        switch (m.role) {
            case Role::System: break;
            case Role::User: out += "## User\n\n" + m.content + "\n\n"; break;
            case Role::Assistant: {
                out += "## Assistant\n\n";
                if (!trim(m.reasoning).empty()) {
                    out += "<details>\n<summary>Thinking</summary>\n\n" + std::string(trim(m.reasoning)) + "\n\n</details>\n\n";
                }
                if (!trim(m.content).empty()) out += m.content + "\n\n";
                for (const ToolCall& tc : m.tool_calls) {
                    std::string args = tc.arguments.is_null() ? std::string("{}") : tc.arguments.dump();
                    if (args.size() > 400) args = std::string(utf8_prefix(args, 397)) + "...";
                    out += "- Tool call `" + tc.name + "` " + "`" + replace_all(args, "`", "'") + "`\n";
                }
                if (!m.tool_calls.empty()) out += "\n";
                break;
            }
            case Role::Tool: {
                out += std::string(m.ok ? "> Result" : "> Error") + " from `" + m.tool_name + "`" +
                       (m.summary.empty() ? std::string() : ": " + one_line(m.summary, 300)) + "\n\n";
                const std::string output = truncate_middle(m.content, kMarkdownOutputBytes);
                if (!output.empty()) {
                    out += "<details>\n<summary>Output</summary>\n\n" + code_block(output, "") + "\n</details>\n\n";
                }
                break;
            }
        }
    }
    if (todos.get("items").size() > 0) out += "## Todo\n\n" + tools::todos_markdown(todos) + "\n";
    return out;
}

std::string format_session_list(const std::vector<SessionSummary>& sessions, std::string_view current_id) {
    if (sessions.empty()) return "no saved sessions\n";
    size_t id_width = 2;
    size_t model_width = 5;
    std::vector<std::string> models;
    for (const SessionSummary& s : sessions) {
        models.push_back(std::string(utf8_prefix(model_label(s.provider, s.model), 28)));
        id_width = std::max(id_width, s.id.size());
        model_width = std::max(model_width, models.back().size());
    }
    std::string out = strf("  %-*s  %-16s  %-*s  %5s  %s\n", static_cast<int>(id_width), "ID", "UPDATED",
                           static_cast<int>(model_width), "MODEL", "TURNS", "FIRST PROMPT");
    for (size_t i = 0; i < sessions.size(); ++i) {
        const SessionSummary& s = sessions[i];
        out += strf("%c %-*s  %-16s  %-*s  %5d  %s\n", s.id == current_id ? '*' : ' ', static_cast<int>(id_width),
                    s.id.c_str(), local_time_string(s.updated_ms, "%Y-%m-%d %H:%M").c_str(),
                    static_cast<int>(model_width), models[i].c_str(), s.turns,
                    one_line(s.first_prompt, 60).c_str());
    }
    return out;
}

json::Value session_json(const SessionSummary& s) {
    json::Value v = json::obj({{"id", s.id},
                               {"path", s.path},
                               {"created", s.created},
                               {"updated", iso8601_utc(s.updated_ms)},
                               {"workspace", s.workspace},
                               {"provider", s.provider},
                               {"model", s.model},
                               {"turns", s.turns},
                               {"messages", s.messages},
                               {"tool_calls", s.tool_calls},
                               {"first_prompt", s.first_prompt}});
    if (!s.parent_session.empty()) {
        v.set("parent_session", s.parent_session);
        v.set("branch_point", s.branch_point);
    }
    if (!s.label.empty()) v.set("label", s.label);
    return v;
}

}  // namespace sledge::agent
