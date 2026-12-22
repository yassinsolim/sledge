#include "agent/agent_loop.hpp"

#include "agent/prompts.hpp"
#include "core/util.hpp"
#include "tools/device_probe.hpp"

namespace sledge::agent {

namespace {

size_t message_size(const Message& m) {
    size_t n = m.content.size() + 32;
    for (const ToolCall& tc : m.tool_calls) n += tc.name.size() + tc.arguments.dump().size() + 32;
    return n;
}

size_t history_size(const std::vector<Message>& history) {
    size_t total = 0;
    for (const Message& m : history) total += message_size(m);
    return total;
}

}  // namespace

void compact_history(std::vector<Message>& history, size_t budget_chars) {
    size_t total = history_size(history);
    if (total <= budget_chars) return;

    // 1) Trim old tool output, oldest first, keeping the two most recent results intact.
    std::vector<size_t> tool_indices;
    for (size_t i = 0; i < history.size(); ++i) {
        if (history[i].role == Role::Tool) tool_indices.push_back(i);
    }
    for (size_t k = 0; k + 2 < tool_indices.size() && total > budget_chars; ++k) {
        Message& m = history[tool_indices[k]];
        if (m.content.size() <= 600) continue;
        const size_t before = m.content.size();
        m.content = std::string(utf8_prefix(m.content, 400)) + "\n[older tool output trimmed to fit the context window]";
        total -= before - m.content.size();
    }

    // 2) Drop whole exchanges (a user message up to the next one) from the front.
    const size_t first = (!history.empty() && history[0].role == Role::System) ? 1 : 0;
    while (total > budget_chars) {
        size_t next_user = std::string::npos;
        for (size_t i = first + 1; i < history.size(); ++i) {
            if (history[i].role == Role::User) {
                next_user = i;
                break;
            }
        }
        if (next_user == std::string::npos) break;  // only the current exchange is left
        history.erase(history.begin() + static_cast<long>(first), history.begin() + static_cast<long>(next_user));
        total = history_size(history);
    }
}

Agent::Agent(Config cfg, const tools::ToolRegistry& registry, const DeviceShell& shell, const tools::Workspace& workspace)
    : cfg_(std::move(cfg)), registry_(registry), shell_(shell), workspace_(workspace), client_(cfg_.llm) {}

std::string Agent::system_prompt() const {
    if (device_line_.empty()) device_line_ = tools::device_summary(shell_);
    return build_system_prompt(PromptContext{device_line_, describe_privilege(cfg_.shell), workspace_.root(),
                                             cfg_.system_prompt_extra});
}

void Agent::ensure_system_prompt() {
    if (history_.empty() || history_.front().role != Role::System) {
        Message sys;
        sys.role = Role::System;
        sys.content = system_prompt();
        history_.insert(history_.begin(), std::move(sys));
    }
}

void Agent::clear() { history_.clear(); }

void Agent::set_llm(const LlmSettings& llm) {
    cfg_.llm = llm;
    client_ = LlmClient(llm);
}

void Agent::compact() { compact_history(history_, cfg_.context_budget_chars); }

std::string Agent::tool_message(const tools::ToolResult& result) const {
    std::string text = result.data.dump();
    if (text.size() > cfg_.max_tool_output_chars) text = truncate_middle(text, cfg_.max_tool_output_chars);
    return text;
}

RunResult Agent::run(const std::string& user_message, AgentObserver& observer, const std::atomic<bool>* cancel) {
    RunResult res;
    ensure_system_prompt();
    Message user;
    user.role = Role::User;
    user.content = user_message;
    history_.push_back(std::move(user));
    const json::Value tool_list = registry_.openai_tools();
    const auto cancelled = [&] { return cancel && cancel->load(); };
    std::string last_content;

    for (int turn = 1; turn <= cfg_.max_turns; ++turn) {
        res.turns = turn;
        compact();
        observer.on_turn_start(turn);
        StreamSink sink{[&](std::string_view s) { observer.on_content(s); },
                        [&](std::string_view s) {
                            if (cfg_.show_reasoning) observer.on_reasoning(s);
                        }};
        ChatResult r = client_.chat(history_, tool_list, &sink, cancel);
        if (r.cancelled || cancelled()) {
            if (!trim(r.content).empty()) {
                Message partial;
                partial.role = Role::Assistant;
                partial.content = r.content + "\n[interrupted by the user]";
                history_.push_back(std::move(partial));
            }
            res.cancelled = true;
            res.final_text = r.content;
            return res;
        }
        if (!r.error.empty()) {
            res.error = r.error;
            return res;
        }
        observer.on_assistant_done(r);
        Message assistant;
        assistant.role = Role::Assistant;
        assistant.content = r.content;
        assistant.tool_calls = r.tool_calls;
        history_.push_back(std::move(assistant));
        last_content = r.content;
        if (r.tool_calls.empty()) {
            res.final_text = r.content;
            if (r.finish_reason == "length" || r.finish_reason == "max_tokens") {
                observer.on_notice("the reply hit max_tokens and may be cut off");
            }
            return res;
        }

        for (const ToolCall& call : r.tool_calls) {
            Message tool_msg;
            tool_msg.role = Role::Tool;
            tool_msg.tool_call_id = call.id;
            tool_msg.tool_name = call.name;
            if (cancelled()) {
                // Every call needs a result or the next request is rejected.
                tool_msg.content = R"({"error":"cancelled by the user"})";
                history_.push_back(std::move(tool_msg));
                continue;
            }
            ++res.tool_calls;
            tools::ToolResult tr;
            observer.on_tool_start(call);
            if (!call.error.empty()) {
                tr.ok = false;
                tr.data = json::obj({{"error", call.error + ". Repeat the call with a valid JSON object as arguments."}});
                tr.summary = "invalid arguments: " + call.error;
            } else {
                const std::string action = registry_.approval_reason(call.name, call.arguments);
                bool allowed = true;
                if (!action.empty()) {
                    if (cfg_.approval == "deny") {
                        allowed = false;
                    } else if (cfg_.approval == "ask") {
                        allowed = observer.approve(call, action);
                    }
                }
                if (allowed) {
                    tools::ToolEnv env{shell_, workspace_, cancel};
                    tr = registry_.call(call.name, call.arguments, env);
                } else {
                    tr.ok = false;
                    tr.data = json::obj({{"error", "not approved by the user: " + action}});
                    tr.summary = "not approved";
                }
            }
            observer.on_tool_end(call, tr);
            tool_msg.content = tool_message(tr);
            history_.push_back(std::move(tool_msg));
        }
        if (cancelled()) {
            res.cancelled = true;
            res.final_text = last_content;
            return res;
        }
    }
    res.hit_max_turns = true;
    res.final_text = last_content;
    observer.on_notice(strf("stopped after %d model turns (max_turns); ask again to continue", cfg_.max_turns));
    return res;
}

}  // namespace sledge::agent
