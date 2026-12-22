// Multi-turn tool-calling loop shared by `ask`, `chat` and the web UI.
#pragma once

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "agent/config.hpp"
#include "agent/llm_client.hpp"
#include "agent/prompts.hpp"
#include "agent/session.hpp"
#include "core/device_shell.hpp"
#include "tools/registry.hpp"
#include "tools/todo.hpp"
#include "tools/workspace.hpp"

namespace sledge::agent {

class AgentObserver {
public:
    virtual ~AgentObserver() = default;
    virtual void on_turn_start(int /*turn*/) {}
    virtual void on_content(std::string_view /*text*/) {}
    // The model's thinking (`reasoning_content`, <think> blocks). Always delivered; the observer decides whether
    // to show it.
    virtual void on_reasoning(std::string_view /*text*/) {}
    virtual void on_assistant_done(const ChatResult& /*result*/) {}
    virtual void on_tool_start(const ToolCall& /*call*/) {}
    virtual void on_tool_end(const ToolCall& /*call*/, const tools::ToolResult& /*result*/) {}
    // Asked only in approval mode "ask". Return true to run the call.
    virtual bool approve(const ToolCall& /*call*/, const std::string& /*action*/) { return false; }
    virtual void on_notice(std::string_view /*text*/) {}
};

struct RunResult {
    std::string final_text;
    int turns = 0;
    int tool_calls = 0;
    bool cancelled = false;
    bool hit_max_turns = false;
    std::string error;
};

// What compact_history did, measured in the characters that go into a request.
struct CompactionStats {
    size_t chars_before = 0;
    size_t chars_after = 0;
    size_t messages_before = 0;
    size_t messages_after = 0;
    size_t tool_outputs_trimmed = 0;
    size_t exchanges_dropped = 0;

    bool changed() const { return chars_after != chars_before || messages_after != messages_before; }
};

struct AgentStats {
    size_t messages = 0;       // user, assistant and tool messages in the context
    int turns = 0;             // user prompts
    int tool_calls = 0;        // tool calls the assistant made
    size_t context_chars = 0;  // size of the next request, system prompt included
    size_t budget_chars = 0;   // context_budget_chars
    int64_t last_prompt_tokens = -1;
    int64_t last_completion_tokens = -1;
};

struct UndoResult {
    bool undone = false;
    size_t messages = 0;  // messages removed with the prompt
    std::string prompt;
};

// What Agent::branch did.
struct BranchResult {
    bool ok = false;
    std::string error;
    std::string session_id;  // the new branch, which is now the active session
    std::string parent_id;
    std::string label;
    int branch_point = 0;  // exchanges the branch starts with
    int parent_turns = 0;  // exchanges the parent has
    size_t messages = 0;   // messages copied
};

class Agent {
public:
    Agent(Config cfg, const tools::ToolRegistry& registry, const DeviceShell& shell, const tools::Workspace& workspace);

    RunResult run(const std::string& user_message, AgentObserver& observer, const std::atomic<bool>* cancel);
    // Starts a new conversation: no history, no todo list, and a new session file for the next message.
    void clear();

    const Config& config() const { return cfg_; }
    Config& mutable_config() { return cfg_; }
    // Applies new model settings (after /model, /reasoning or a profile switch).
    void set_llm(const LlmSettings& llm);
    const LlmClient& client() const { return client_; }
    const std::vector<Message>& history() const { return history_; }
    std::string system_prompt() const;
    // AGENTS.md / SLEDGE.md as loaded for this conversation.
    const ProjectContext& project_context() const;
    // The skills listed in the system prompt (<workspace>/.sledge/skills, ~/.sledge/skills and installed packages).
    const std::vector<tools::Skill>& skills() const;
    // The lessons.md files of the workspace and ~/.sledge, as they went into the system prompt.
    const tools::LessonsContext& lessons() const;
    // Tool calls without a result that the last resume() closed with an "[interrupted ...]" result.
    int repaired_tool_calls() const { return repaired_tool_calls_; }

    // ---- history operations
    // Trims old tool output and drops the oldest exchanges until the context fits in half the budget.
    CompactionStats compact_now();
    // Removes the last prompt with everything that followed it.
    UndoResult undo();
    AgentStats stats() const;
    const tools::TodoList& todos() const { return todos_; }

    // ---- sessions
    // Appends every message to <dir>/<id>.jsonl (the file appears with the first message). Empty: no saving.
    void enable_sessions(std::string dir);
    bool sessions_enabled() const { return !sessions_dir_.empty(); }
    const std::string& session_id() const { return session_id_; }
    // "" until the first message is saved.
    std::string session_path() const;
    SessionMeta session_meta() const;
    // Continues a saved session: replaces the conversation and keeps appending to that file.
    bool resume(const std::string& path, std::string* error);
    // The conversation as session JSONL (the full session file when there is one).
    bool save_transcript(const std::string& path, std::string* error) const;
    // A Markdown transcript of the whole conversation, todo list included.
    std::string export_markdown() const;

    // ---- branches
    // Forks the conversation into a new session and continues there: the branch starts with the first
    // `exchange_index` exchanges (0 or less: all of them) of the saved conversation, records the current session
    // as its parent and `label` as its name, and becomes the active session. The parent file is left as it is, so
    // /resume brings it back. Needs saved sessions and at least one turn.
    BranchResult branch(const std::string& label, int exchange_index = 0);
    // Set when the active session is a branch.
    const std::string& parent_session() const { return parent_session_; }
    int branch_point() const { return branch_point_; }
    const std::string& branch_label() const { return branch_label_; }

private:
    void ensure_system_prompt();
    // Rebuilds the system prompt of the running conversation after the agent changed its own lessons or skills.
    void refresh_system_prompt();
    void compact();
    // Model-facing text for a tool result, trimmed to the configured budget.
    std::string tool_message(const tools::ToolResult& result) const;
    // Adds `m` to the history and appends it to the session file.
    void push(Message m, AgentObserver* observer);
    void persist(const Message& m, AgentObserver* observer);
    void new_session();
    // Rebuilds the todo list from the newest todo_list result in the history.
    void restore_todos();
    std::vector<Message> full_transcript() const;

    Config cfg_;
    const tools::ToolRegistry& registry_;
    const DeviceShell& shell_;
    const tools::Workspace& workspace_;
    LlmClient client_;
    std::vector<Message> history_;
    tools::TodoList todos_;
    mutable std::string device_line_;
    mutable std::optional<ProjectContext> context_;
    mutable std::optional<std::vector<tools::Skill>> skills_;
    mutable std::optional<tools::LessonsContext> lessons_;
    int repaired_tool_calls_ = 0;

    std::string sessions_dir_;
    std::string session_id_;
    std::string session_created_;
    std::unique_ptr<SessionFile> session_;
    std::string parent_session_;
    int branch_point_ = 0;
    std::string branch_label_;
    bool persist_warned_ = false;
    int64_t last_prompt_tokens_ = -1;
    int64_t last_completion_tokens_ = -1;
};

// Fits the history into `budget_chars`: first shrinks old tool results (keeping the two newest, and every todo_list
// result), then drops the oldest exchanges. Keeps the system prompt and the latest user message. With
// `trim_all_old_tool_output` the tool results are shrunk even when the history already fits.
CompactionStats compact_history(std::vector<Message>& history, size_t budget_chars,
                                bool trim_all_old_tool_output = false);

}  // namespace sledge::agent
