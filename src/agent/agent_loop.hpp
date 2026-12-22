// Multi-turn tool-calling loop shared by `ask`, `chat` and the web UI.
#pragma once

#include <atomic>
#include <string>
#include <string_view>
#include <vector>

#include "agent/config.hpp"
#include "agent/llm_client.hpp"
#include "core/device_shell.hpp"
#include "tools/registry.hpp"
#include "tools/workspace.hpp"

namespace sledge::agent {

class AgentObserver {
public:
    virtual ~AgentObserver() = default;
    virtual void on_turn_start(int /*turn*/) {}
    virtual void on_content(std::string_view /*text*/) {}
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

class Agent {
public:
    Agent(Config cfg, const tools::ToolRegistry& registry, const DeviceShell& shell, const tools::Workspace& workspace);

    RunResult run(const std::string& user_message, AgentObserver& observer, const std::atomic<bool>* cancel);
    void clear();

    const Config& config() const { return cfg_; }
    Config& mutable_config() { return cfg_; }
    // Applies new model settings (after /model or a profile switch).
    void set_llm(const LlmSettings& llm);
    const LlmClient& client() const { return client_; }
    const std::vector<Message>& history() const { return history_; }
    std::string system_prompt() const;

private:
    void ensure_system_prompt();
    void compact();
    // Model-facing text for a tool result, trimmed to the configured budget.
    std::string tool_message(const tools::ToolResult& result) const;

    Config cfg_;
    const tools::ToolRegistry& registry_;
    const DeviceShell& shell_;
    const tools::Workspace& workspace_;
    LlmClient client_;
    std::vector<Message> history_;
    mutable std::string device_line_;
};

// Shrinks old tool results, then drops the oldest exchanges, until the history
// fits in `budget_chars`. Keeps the system prompt and the latest user message.
void compact_history(std::vector<Message>& history, size_t budget_chars);

}  // namespace sledge::agent
