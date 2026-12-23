#include "agent/agent_loop.hpp"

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

// The first line of `error`, short enough for a notice.
std::string brief(std::string_view error) {
    std::string line(trim(error.substr(0, error.find('\n'))));
    if (line.size() > 160) line = std::string(utf8_prefix(line, 157)) + "...";
    return line;
}

// The models one prompt may be answered by: the configured one, then cfg.fallback_models in order. A fallback is
// resolved when the first request fails, the way `/model` resolves its argument (a profile, provider/model, a provider
// alone, or a model of the configured provider), with the credentials of auth.json. Once a fallback has answered, the
// rest of the prompt's requests start with it, so a provider that is down is not tried again at every tool-calling
// turn; the next prompt starts with the configured model again.
class ModelChain {
public:
    ModelChain(const Config& cfg, const LlmClient& primary) : cfg_(cfg), primary_(primary) {}

    ChatResult chat(const std::vector<Message>& history, const json::Value& tools, const StreamSink* sink,
                    const std::atomic<bool>* cancel, AgentObserver& observer) {
        const auto stopped = [&](const ChatResult& r) { return r.cancelled || (cancel && cancel->load()); };
        ChatResult first = client(current_)->chat(history, tools, sink, cancel);
        if (first.error.empty() || stopped(first) || cfg_.fallback_models.empty()) return first;

        resolve(observer);
        // The model that answered last goes first, then the others in order.
        std::vector<size_t> order;
        for (size_t i = 0; i <= fallbacks_.size(); ++i) {
            if (i != current_ && client(i)) order.push_back(i);
        }
        std::string failed_error = brief(first.error);
        std::vector<std::string> failures = {label(current_) + ": " + failed_error};
        size_t failed = current_;
        for (const size_t next : order) {
            observer.on_notice(label(failed) + " failed (" + failed_error + "); falling back to " + label(next));
            ChatResult r = client(next)->chat(history, tools, sink, cancel);
            if (r.error.empty()) {
                current_ = next;
                return r;
            }
            if (stopped(r)) return r;
            failed_error = brief(r.error);
            failures.push_back(label(next) + ": " + failed_error);
            failed = next;
        }
        if (!order.empty()) first.error = join(failures, "; ");
        return first;
    }

private:
    struct Fallback {
        std::string spec;
        std::optional<LlmClient> client;  // empty when the spec is unusable, or names the configured model again
    };

    const LlmClient* client(size_t i) const {
        if (i == 0) return &primary_;
        const std::optional<LlmClient>& c = fallbacks_[i - 1].client;
        return c ? &*c : nullptr;
    }
    std::string label(size_t i) const { return i == 0 ? std::string("primary") : fallbacks_[i - 1].spec; }

    void resolve(AgentObserver& observer) {
        if (resolved_) return;
        resolved_ = true;
        const LlmSettings& primary = primary_.settings();
        for (const std::string& spec : cfg_.fallback_models) {
            Fallback fb;
            fb.spec = spec;
            Config next = cfg_;
            next.llm = primary;  // a model alone means a model of the provider in use
            std::string err;
            if (!select_model(next, spec, &err)) {
                observer.on_notice("fallback " + spec + " skipped: " + err);
            } else if (next.llm.provider != primary.provider || next.llm.model != primary.model ||
                       next.llm.api_url != primary.api_url) {
                fb.client = LlmClient(next.llm);
            }
            fallbacks_.push_back(std::move(fb));
        }
    }

    const Config& cfg_;
    const LlmClient& primary_;
    std::vector<Fallback> fallbacks_;
    bool resolved_ = false;
    size_t current_ = 0;  // 0: the configured model, n: fallbacks_[n - 1]
};

}  // namespace

CompactionStats compact_history(std::vector<Message>& history, size_t budget_chars, bool trim_all_old_tool_output) {
    CompactionStats stats;
    stats.chars_before = history_size(history);
    stats.messages_before = history.size();
    size_t total = stats.chars_before;
    const auto finish = [&] {
        stats.chars_after = history_size(history);
        stats.messages_after = history.size();
        return stats;
    };
    if (total <= budget_chars && !trim_all_old_tool_output) return finish();

    // 1) Trim old tool output, oldest first, keeping the two most recent results intact. The todo list is small
    // and is the model's plan, so it is never trimmed.
    std::vector<size_t> tool_indices;
    for (size_t i = 0; i < history.size(); ++i) {
        if (history[i].role == Role::Tool && history[i].tool_name != "todo_list") tool_indices.push_back(i);
    }
    for (size_t k = 0; k + 2 < tool_indices.size() && (trim_all_old_tool_output || total > budget_chars); ++k) {
        Message& m = history[tool_indices[k]];
        if (m.content.size() <= 600) continue;
        const size_t before = m.content.size();
        m.content = std::string(utf8_prefix(m.content, 400)) + "\n[older tool output trimmed to fit the context window]";
        total -= before - m.content.size();
        ++stats.tool_outputs_trimmed;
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
        ++stats.exchanges_dropped;
    }
    return finish();
}

Agent::Agent(Config cfg, const tools::ToolRegistry& registry, const DeviceShell& shell, const tools::Workspace& workspace)
    : cfg_(std::move(cfg)), registry_(registry), shell_(shell), workspace_(workspace), client_(cfg_.llm) {}

const ProjectContext& Agent::project_context() const {
    if (!context_) context_ = load_project_context(workspace_.root(), home_dir(), &workspace_);
    return *context_;
}

const std::vector<tools::Skill>& Agent::skills() const {
    if (!skills_) skills_ = tools::discover_skills(workspace_.root(), home_dir(), &workspace_);
    return *skills_;
}

const tools::LessonsContext& Agent::lessons() const {
    if (!lessons_) lessons_ = tools::load_lessons(workspace_.root(), home_dir(), &workspace_);
    return *lessons_;
}

std::string Agent::system_prompt() const {
    if (device_line_.empty()) device_line_ = tools::device_summary(shell_);
    PromptContext pc{device_line_, describe_privilege(cfg_.shell), workspace_.root(), cfg_.system_prompt_extra,
                     project_context(), skills(), lessons()};
    pc.on_android = running_on_android();
    pc.shell_mode = cfg_.shell.mode;
    if (running_in_termux()) pc.termux_prefix = env("PREFIX");
    return build_system_prompt(pc);
}

void Agent::refresh_system_prompt() {
    skills_.reset();
    lessons_.reset();
    if (!history_.empty() && history_.front().role == Role::System) history_.front().content = system_prompt();
}

void Agent::ensure_system_prompt() {
    if (history_.empty() || history_.front().role != Role::System) {
        Message sys;
        sys.role = Role::System;
        sys.content = system_prompt();
        history_.insert(history_.begin(), std::move(sys));
    }
}

void Agent::clear() {
    history_.clear();
    todos_.clear();
    context_.reset();
    skills_.reset();
    lessons_.reset();
    repaired_tool_calls_ = 0;
    last_prompt_tokens_ = -1;
    last_completion_tokens_ = -1;
    new_session();
}

void Agent::set_llm(const LlmSettings& llm) {
    const bool changed = llm.provider != cfg_.llm.provider || llm.model != cfg_.llm.model ||
                         llm.reasoning_effort != cfg_.llm.reasoning_effort;
    cfg_.llm = llm;
    client_ = LlmClient(llm);
    if (changed && session_) session_->write_model(llm.provider, llm.model, llm.reasoning_effort);
}

void Agent::compact() { compact_history(history_, cfg_.context_budget_chars); }

CompactionStats Agent::compact_now() { return compact_history(history_, cfg_.context_budget_chars / 2, true); }

UndoResult Agent::undo() {
    UndoResult r;
    r.messages = pop_last_exchange(history_, &r.prompt);
    r.undone = r.messages > 0;
    if (r.undone) {
        restore_todos();
        if (session_) session_->write_undo();
    }
    return r;
}

AgentStats Agent::stats() const {
    AgentStats s;
    for (const Message& m : history_) {
        if (m.role == Role::System) continue;
        ++s.messages;
        if (m.role == Role::User) ++s.turns;
        s.tool_calls += static_cast<int>(m.tool_calls.size());
    }
    s.context_chars = history_size(history_);
    if (history_.empty() || history_.front().role != Role::System) s.context_chars += system_prompt().size();
    s.budget_chars = cfg_.context_budget_chars;
    s.last_prompt_tokens = last_prompt_tokens_;
    s.last_completion_tokens = last_completion_tokens_;
    return s;
}

std::string Agent::tool_message(const tools::ToolResult& result) const {
    std::string text = result.data.dump();
    if (text.size() > cfg_.max_tool_output_chars) text = truncate_middle(text, cfg_.max_tool_output_chars);
    return text;
}

void Agent::restore_todos() {
    todos_.clear();
    for (size_t i = history_.size(); i-- > 0;) {
        const Message& m = history_[i];
        if (m.role != Role::Tool || m.tool_name != "todo_list") continue;
        auto v = json::parse(m.content);
        if (v && !v->contains("error") && todos_.from_json(*v)) return;
    }
}

// ---- sessions ---------------------------------------------------------------------------

void Agent::new_session() {
    session_.reset();
    persist_warned_ = false;
    parent_session_.clear();
    branch_point_ = 0;
    branch_label_.clear();
    if (sessions_dir_.empty()) {
        session_id_.clear();
        session_created_.clear();
        return;
    }
    session_id_ = new_session_id();
    session_created_ = iso8601_utc(wall_ms());
}

void Agent::enable_sessions(std::string dir) {
    sessions_dir_ = std::move(dir);
    new_session();
}

std::string Agent::session_path() const { return session_ ? session_->path() : std::string(); }

SessionMeta Agent::session_meta() const {
    SessionMeta m;
    m.id = session_id_;
    m.created = session_created_.empty() ? iso8601_utc(wall_ms()) : session_created_;
    m.workspace = workspace_.root();
    m.provider = cfg_.llm.provider;
    m.model = cfg_.llm.model;
    m.sledge = SLEDGE_VERSION;
    m.parent_session = parent_session_;
    m.branch_point = branch_point_;
    m.label = branch_label_;
    return m;
}

void Agent::push(Message m, AgentObserver* observer) {
    history_.push_back(std::move(m));
    persist(history_.back(), observer);
}

void Agent::persist(const Message& m, AgentObserver* observer) {
    if (sessions_dir_.empty() || m.role == Role::System) return;
    std::string err;
    if (!session_) session_ = SessionFile::create(sessions_dir_, session_meta(), &err);
    if (session_ && session_->write_message(m)) return;
    if (!persist_warned_ && observer) {
        persist_warned_ = true;
        observer->on_notice("this conversation is not being saved: " + (err.empty() ? std::string("write failed") : err));
    }
}

bool Agent::resume(const std::string& path, std::string* error) {
    // The session file is appended to from here on: never the config with the API keys, whatever it is linked as.
    if (workspace_.is_private(path)) {
        if (error) *error = path + " is Sledge's private config file, not a session";
        return false;
    }
    auto loaded = load_session(path, error);
    if (!loaded) return false;
    std::unique_ptr<SessionFile> file;
    if (sessions_enabled()) {
        file = SessionFile::append_to(path, error);
        if (!file) return false;
    }
    history_ = std::move(loaded->messages);
    session_ = std::move(file);
    persist_warned_ = false;
    context_.reset();
    skills_.reset();
    lessons_.reset();
    repaired_tool_calls_ = loaded->repaired_tool_calls;
    last_prompt_tokens_ = -1;
    last_completion_tokens_ = -1;
    if (sessions_enabled()) {
        session_id_ = loaded->meta.id.empty() ? session_id_from_path(path) : loaded->meta.id;
        session_created_ = loaded->meta.created;
        parent_session_ = loaded->meta.parent_session;
        branch_point_ = loaded->meta.branch_point;
        branch_label_ = loaded->meta.label;
    }
    restore_todos();
    if (session_ && (loaded->meta.provider != cfg_.llm.provider || loaded->meta.model != cfg_.llm.model)) {
        session_->write_model(cfg_.llm.provider, cfg_.llm.model, cfg_.llm.reasoning_effort);
    }
    return true;
}

BranchResult Agent::branch(const std::string& label, int exchange_index) {
    BranchResult r;
    if (!sessions_enabled()) {
        r.error = "branching needs saved sessions (they are off: --no-session or save_sessions: false)";
        return r;
    }
    if (!session_) {
        r.error = "nothing to branch yet: this conversation has no saved turns";
        return r;
    }
    SessionMeta child = session_meta();
    child.label = label;
    std::string err;
    auto forked = fork_session(sessions_dir_, session_->path(), child, exchange_index, &err, &workspace_);
    if (!forked) {
        r.error = err;
        return r;
    }
    history_ = std::move(forked->messages);
    session_ = std::move(forked->file);
    session_id_ = forked->meta.id;
    session_created_ = forked->meta.created;
    parent_session_ = forked->meta.parent_session;
    branch_point_ = forked->meta.branch_point;
    branch_label_ = forked->meta.label;
    persist_warned_ = false;
    context_.reset();
    skills_.reset();
    lessons_.reset();
    repaired_tool_calls_ = 0;
    last_prompt_tokens_ = -1;
    last_completion_tokens_ = -1;
    restore_todos();
    r.ok = true;
    r.session_id = session_id_;
    r.parent_id = parent_session_;
    r.label = branch_label_;
    r.branch_point = branch_point_;
    r.parent_turns = forked->parent_turns;
    r.messages = history_.size();
    return r;
}

std::vector<Message> Agent::full_transcript() const {
    if (session_) {
        if (auto loaded = load_session(session_->path(), nullptr)) return std::move(loaded->messages);
    }
    std::vector<Message> out;
    for (const Message& m : history_) {
        if (m.role != Role::System) out.push_back(m);
    }
    return out;
}

bool Agent::save_transcript(const std::string& path, std::string* error) const {
    std::string text;
    if (session_) {
        if (auto raw = read_text_file(session_->path(), 512u << 20)) text = std::move(*raw);
    }
    if (text.empty()) text = serialize_session(session_meta(), history_);
    return write_file_atomic(path, text, error, 0600);
}

std::string Agent::export_markdown() const {
    return agent::export_markdown(session_meta(), full_transcript(), todos_.to_json());
}

// ---- the loop ------------------------------------------------------------------------------

RunResult Agent::run(const std::string& user_message, AgentObserver& observer, const std::atomic<bool>* cancel) {
    RunResult res;
    ensure_system_prompt();
    Message user;
    user.role = Role::User;
    user.content = user_message;
    push(std::move(user), &observer);
    const json::Value tool_list = registry_.openai_tools();
    const auto cancelled = [&] { return cancel && cancel->load(); };
    std::string last_content;
    ModelChain models(cfg_, client_);

    for (int turn = 1; turn <= cfg_.max_turns; ++turn) {
        res.turns = turn;
        compact();
        observer.on_turn_start(turn);
        StreamSink sink{[&](std::string_view s) { observer.on_content(s); },
                        [&](std::string_view s) { observer.on_reasoning(s); }};
        ChatResult r = models.chat(history_, tool_list, &sink, cancel, observer);
        if (r.prompt_tokens >= 0) last_prompt_tokens_ = r.prompt_tokens;
        if (r.completion_tokens >= 0) last_completion_tokens_ = r.completion_tokens;
        if (r.cancelled || cancelled()) {
            if (!trim(r.content).empty()) {
                Message partial;
                partial.role = Role::Assistant;
                partial.content = r.content + "\n[interrupted by the user]";
                partial.reasoning = r.reasoning;
                push(std::move(partial), &observer);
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
        assistant.reasoning = r.reasoning;
        assistant.tool_calls = r.tool_calls;
        push(std::move(assistant), &observer);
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
                tool_msg.summary = "cancelled";
                tool_msg.ok = false;
                push(std::move(tool_msg), &observer);
                continue;
            }
            ++res.tool_calls;
            tools::ToolResult tr;
            tools::ToolEnv env{shell_, workspace_, cancel, &todos_};
            bool ran = false;
            observer.on_tool_start(call);
            if (!call.error.empty()) {
                tr.ok = false;
                tr.data = json::obj({{"error", call.error + ". Repeat the call with a valid JSON object as arguments."}});
                tr.summary = "invalid arguments: " + call.error;
            } else {
                // Extension hooks see the call first; a refusal skips the approval question and the tool.
                const tools::HookVerdict gate = registry_.run_pre_tool_hooks(call.name, call.arguments, env);
                for (const std::string& note : gate.notices) observer.on_notice(note);
                const std::string action = gate.allow ? registry_.approval_reason(call.name, call.arguments) : std::string();
                bool allowed = gate.allow;
                if (allowed && !action.empty()) {
                    if (cfg_.approval == "deny") {
                        allowed = false;
                    } else if (cfg_.approval == "ask") {
                        allowed = observer.approve(call, action);
                    }
                }
                if (!gate.allow) {
                    tr.ok = false;
                    tr.data = json::obj({{"error", "blocked by extension " + gate.extension + ": " + gate.reason}});
                    tr.summary = "blocked by extension " + gate.extension;
                } else if (allowed) {
                    tr = registry_.call(call.name, call.arguments, env);
                    ran = true;
                } else {
                    tr.ok = false;
                    tr.data = json::obj({{"error", "not approved by the user: " + action}});
                    tr.summary = "not approved";
                }
            }
            observer.on_tool_end(call, tr);
            tool_msg.content = tool_message(tr);
            tool_msg.summary = tr.summary;
            tool_msg.ok = tr.ok;
            push(std::move(tool_msg), &observer);
            if (ran) {
                // What the agent just learned or wrote is part of its instructions from the next request on.
                if (tr.ok && (call.name == "save_lesson" || call.name == "manage_skill")) refresh_system_prompt();
                for (const std::string& note : registry_.run_post_tool_hooks(call.name, call.arguments, tr, env)) {
                    observer.on_notice(note);
                }
            }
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
