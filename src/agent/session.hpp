// Persistent conversations. Each session is one JSONL file, <dir>/<id>.jsonl, where <dir> is
// $XDG_DATA_HOME/sledge/sessions or ~/.sledge/sessions. The first line describes the session; every later
// line is a message, an undo marker or a model change:
//
//   {"type":"session","version":1,"id":"20261222-153045-a1b2","created":"...","workspace":"...","provider":"local",...}
//   {"type":"message","role":"user","t":1766417445123,"content":"Why does it stutter?"}
//   {"type":"message","role":"assistant","t":...,"content":"...","reasoning":"...","tool_calls":[{"id","name","arguments"}]}
//   {"type":"message","role":"tool","t":...,"tool_call_id":"...","name":"frame_stats","content":"{...}","summary":"...","ok":true}
//   {"type":"undo","t":...}
//   {"type":"model","t":...,"provider":"local","model":"...","reasoning_effort":"high"}
//
// Lines are only ever appended, so a crash costs at most the last line and nothing is rewritten. Loading replays
// the file: an undo marker removes the last exchange, malformed lines are skipped. The system prompt is not stored;
// it is rebuilt when a session continues. A tool call whose result never reached the file (a crash or kill during
// the call) gets an "[interrupted ...]" result when the session is loaded; the file itself is not rewritten.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "agent/llm_client.hpp"
#include "core/json.hpp"

namespace sledge::agent {

struct SessionMeta {
    std::string id;
    std::string created;  // ISO 8601, UTC
    std::string workspace;
    std::string provider;
    std::string model;
    std::string sledge;  // version that wrote the file
};

struct SessionSummary {
    std::string id;
    std::string path;
    std::string created;
    int64_t updated_ms = 0;  // modification time of the file
    std::string workspace;
    std::string provider;
    std::string model;         // the model used last
    int turns = 0;             // user prompts that were not undone
    int messages = 0;          // user, assistant and tool messages that were not undone
    int tool_calls = 0;        // tool results among them
    std::string first_prompt;  // one line, at most ~120 characters
};

struct LoadedSession {
    SessionMeta meta;               // model and provider as of the last model change
    std::vector<Message> messages;  // undo markers applied; never a system message
    int skipped_lines = 0;          // malformed lines (an append cut short by a crash)
    int repaired_tool_calls = 0;    // tool calls with no result (the session ended mid-turn) given a synthetic one
};

// The result text of a tool call that never finished because the session ended first.
constexpr const char* kInterruptedToolResult =
    "[interrupted: tool execution did not complete before the previous session ended]";

// Gives every tool call that has no matching tool message a synthetic one, right after the results that did
// arrive for that assistant turn, so the next request is valid for OpenAI and Anthropic. The tool is not run
// again. Returns how many results were added.
int repair_interrupted_tool_calls(std::vector<Message>& messages);

// $XDG_DATA_HOME/sledge/sessions, else ~/.sledge/sessions.
std::string default_sessions_dir();
// Local time plus four random hex digits: 20261222-153045-a1b2 (ids sort by start time).
std::string new_session_id();

// Removes the last user message and everything after it (the /undo operation). Stores the removed prompt in
// `prompt` and returns how many messages went; 0 when there is no user message.
size_t pop_last_exchange(std::vector<Message>& history, std::string* prompt = nullptr);

// The append-only writer behind an open session.
class SessionFile {
public:
    SessionFile(const SessionFile&) = delete;
    SessionFile& operator=(const SessionFile&) = delete;
    ~SessionFile();

    // Creates <dir>/<meta.id>.jsonl (directory mode 0700, file mode 0600) and writes the header line.
    static std::unique_ptr<SessionFile> create(const std::string& dir, const SessionMeta& meta, std::string* error);
    // Opens an existing session file for appending.
    static std::unique_ptr<SessionFile> append_to(const std::string& path, std::string* error);

    const std::string& path() const { return path_; }
    // Each returns false when the line could not be written.
    bool write_message(const Message& m);
    bool write_undo();
    bool write_model(const std::string& provider, const std::string& model, const std::string& reasoning_effort);

private:
    SessionFile(int fd, std::string path) : fd_(fd), path_(std::move(path)) {}
    bool write_line(const json::Value& line);

    int fd_ = -1;
    std::string path_;
};

std::optional<LoadedSession> load_session(const std::string& path, std::string* error);
// Every session in `dir`, newest first. Files that are not sessions are ignored.
std::vector<SessionSummary> list_sessions(const std::string& dir);
// Path of a session given its id, a unique id prefix, or a path to a .jsonl file.
std::optional<std::string> find_session(const std::string& dir, std::string_view id_or_path, std::string* error);
// The newest session started in `workspace`, else the newest of all (then `*other_workspace` is set).
// `sessions` must be sorted newest first, as list_sessions returns them.
std::optional<SessionSummary> latest_session(const std::vector<SessionSummary>& sessions, std::string_view workspace,
                                             bool* other_workspace);

// The whole conversation in the JSONL format above (for /save when no session file exists).
std::string serialize_session(const SessionMeta& meta, const std::vector<Message>& messages);
// A readable transcript: prompts, thinking in collapsed blocks, tool calls with their one-line summaries and
// trimmed outputs, and the todo list when `todos` has items.
std::string export_markdown(const SessionMeta& meta, const std::vector<Message>& messages,
                            const json::Value& todos = json::Value());

// A table for terminals: id, last change, model, turns and the first prompt; `current_id` is marked with '*'.
std::string format_session_list(const std::vector<SessionSummary>& sessions, std::string_view current_id);
json::Value session_json(const SessionSummary& s);

}  // namespace sledge::agent
