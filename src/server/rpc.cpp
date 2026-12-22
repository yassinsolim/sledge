#include "server/rpc.hpp"

#include <cerrno>
#include <cstring>
#include <optional>

#include <unistd.h>

#include "agent/agent_loop.hpp"
#include "core/util.hpp"

namespace sledge::server {

namespace {

constexpr size_t kMaxRequestBytes = 16u << 20;

// JSON-RPC's error codes, where one fits.
constexpr int kParseError = -32700;
constexpr int kInvalidRequest = -32600;
constexpr int kMethodNotFound = -32601;
constexpr int kInvalidParams = -32602;
constexpr int kServerError = -32000;

// One JSON document per line on a descriptor. A failed write (the reader went away) sets `stop`, which also ends a
// running prompt.
class LineWriter {
public:
    LineWriter(int fd, std::atomic<bool>& stop) : fd_(fd), stop_(stop) {}
    bool failed() const { return failed_; }

    void send(const json::Value& v) {
        if (failed_) return;
        std::string line = v.dump();
        line.push_back('\n');
        for (size_t off = 0; off < line.size();) {
            const ssize_t n = ::write(fd_, line.data() + off, line.size() - off);
            if (n < 0) {
                if (errno == EINTR) continue;
                failed_ = true;
                stop_.store(true);
                return;
            }
            off += static_cast<size_t>(n);
        }
    }

private:
    int fd_;
    std::atomic<bool>& stop_;
    bool failed_ = false;
};

// Request lines from a descriptor. A line longer than kMaxRequestBytes is dropped as a whole.
class LineReader {
public:
    enum class Next { Line, Eof, Interrupted, TooLong };

    explicit LineReader(int fd) : fd_(fd) {}

    Next next(std::string& line, const std::atomic<bool>& stop) {
        while (true) {
            const size_t eol = buf_.find('\n');
            if (eol != std::string::npos) {
                const bool too_long = discarding_ || eol > kMaxRequestBytes;
                if (!too_long) line.assign(buf_, 0, eol);
                buf_.erase(0, eol + 1);
                discarding_ = false;
                if (too_long) return Next::TooLong;
                if (!line.empty() && line.back() == '\r') line.pop_back();
                return Next::Line;
            }
            if (buf_.size() > kMaxRequestBytes) {
                buf_.clear();
                discarding_ = true;
            }
            if (eof_) {
                if (discarding_) {
                    discarding_ = false;
                    return Next::TooLong;
                }
                if (buf_.empty()) return Next::Eof;
                line.swap(buf_);
                buf_.clear();
                if (!line.empty() && line.back() == '\r') line.pop_back();
                return Next::Line;
            }
            char chunk[65536];
            const ssize_t n = ::read(fd_, chunk, sizeof(chunk));
            if (n > 0) {
                if (!discarding_) {
                    buf_.append(chunk, static_cast<size_t>(n));
                } else if (const void* nl = std::memchr(chunk, '\n', static_cast<size_t>(n))) {
                    // The rest of the dropped line is skipped; what follows its newline is kept.
                    const size_t from = static_cast<size_t>(static_cast<const char*>(nl) - chunk);
                    buf_.assign(chunk + from, static_cast<size_t>(n) - from);
                }
                continue;
            }
            if (n == 0) {
                eof_ = true;
            } else if (errno == EINTR) {
                if (stop.load()) return Next::Interrupted;
            } else {
                eof_ = true;  // an unreadable input is the end of it
            }
        }
    }

private:
    int fd_;
    std::string buf_;
    bool eof_ = false;
    bool discarding_ = false;
};

// Turns what the agent reports into event lines.
class RpcObserver : public agent::AgentObserver {
public:
    explicit RpcObserver(LineWriter& out) : out_(out) {}

    void on_turn_start(int turn) override { out_.send(json::obj({{"event", "turn"}, {"turn", turn}})); }
    void on_content(std::string_view text) override {
        out_.send(json::obj({{"event", "content"}, {"text", std::string(text)}}));
    }
    void on_reasoning(std::string_view text) override {
        out_.send(json::obj({{"event", "reasoning"}, {"text", std::string(text)}}));
    }
    void on_tool_start(const agent::ToolCall& call) override {
        out_.send(json::obj({{"event", "tool_start"},
                             {"call_id", call.id},
                             {"name", call.name},
                             {"arguments", call.arguments.is_null() ? json::Value::object() : call.arguments}}));
    }
    void on_tool_end(const agent::ToolCall& call, const tools::ToolResult& r) override {
        out_.send(json::obj({{"event", "tool_end"},
                             {"call_id", call.id},
                             {"name", call.name},
                             {"ok", r.ok},
                             {"summary", r.summary},
                             {"elapsed_ms", r.elapsed_ms}}));
    }
    // Nobody can be asked: the call is refused, and the notice says how to allow such calls.
    bool approve(const agent::ToolCall&, const std::string& action) override {
        on_notice("not approved (sledge rpc cannot ask; start it with --yes to allow this): " + action);
        return false;
    }
    void on_notice(std::string_view text) override {
        out_.send(json::obj({{"event", "notice"}, {"text", std::string(text)}}));
    }

private:
    LineWriter& out_;
};

struct Failure {
    int code = kServerError;
    std::string message;
    json::Value data;
};

// A handler's outcome: a result, or a failure.
struct Outcome {
    json::Value result;
    std::optional<Failure> failure;

    static Outcome ok(json::Value v) {
        Outcome o;
        o.result = std::move(v);
        return o;
    }
    static Outcome fail(int code, std::string message, json::Value data = json::Value()) {
        Outcome o;
        o.failure = Failure{code, std::move(message), std::move(data)};
        return o;
    }
};

json::Value names_of(const std::vector<std::string>& v) {
    json::Value a = json::Value::array();
    for (const std::string& s : v) a.push_back(s);
    return a;
}

class RpcServer {
public:
    RpcServer(const Config& cfg, const DeviceShell& shell, const tools::ToolRegistry& registry,
              const tools::Workspace& workspace, const RpcOptions& options, LineWriter& out, std::atomic<bool>& stop)
        : registry_(registry), workspace_(workspace), agent_(cfg, registry, shell, workspace), out_(out), stop_(stop) {
        agent_.enable_sessions(options.sessions_dir);
    }

    bool done() const { return shutdown_; }

    void handle(const std::string& line) {
        json::ParseError parse_error;
        const auto request = json::parse(line, &parse_error);
        if (!request) {
            reply(json::Value(), Outcome::fail(kParseError, "invalid JSON: " + parse_error.to_string()));
            return;
        }
        if (!request->is_object()) {
            reply(json::Value(), Outcome::fail(kInvalidRequest, "a request is a JSON object with a \"method\""));
            return;
        }
        const json::Value id = request->get("id");
        if (!id.is_null() && !id.is_string() && !id.is_number()) {
            reply(json::Value(), Outcome::fail(kInvalidRequest, "\"id\" must be a string, a number or null"));
            return;
        }
        const json::Value& method = request->get("method");
        if (!method.is_string() || method.as_string().empty()) {
            reply(id, Outcome::fail(kInvalidRequest, "the request has no \"method\""));
            return;
        }
        const json::Value& params = request->get("params");
        if (!params.is_null() && !params.is_object()) {
            reply(id, Outcome::fail(kInvalidParams, "\"params\" must be an object"));
            return;
        }
        reply(id, dispatch(method.as_string(), params));
    }

private:
    void reply(const json::Value& id, Outcome outcome) {
        if (outcome.failure) {
            json::Value error = json::obj({{"code", outcome.failure->code}, {"message", outcome.failure->message}});
            if (!outcome.failure->data.is_null()) error.set("data", outcome.failure->data);
            out_.send(json::obj({{"id", id}, {"error", std::move(error)}}));
        } else {
            out_.send(json::obj({{"id", id}, {"result", std::move(outcome.result)}}));
        }
    }

    Outcome dispatch(const std::string& method, const json::Value& params) {
        if (method == "prompt") return prompt(params);
        if (method == "status") return status();
        if (method == "compact") return compact();
        if (method == "branch") return branch(params);
        if (method == "clear") return clear();
        if (method == "list_tools") return list_tools();
        if (method == "shutdown") {
            shutdown_ = true;
            return Outcome::ok(json::obj({{"ok", true}}));
        }
        return Outcome::fail(kMethodNotFound,
                             "unknown method '" + method +
                                 "' (prompt, status, compact, branch, clear, list_tools, shutdown)");
    }

    Outcome prompt(const json::Value& params) {
        const std::string& text = params.get("text").as_string();
        if (trim(text).empty()) return Outcome::fail(kInvalidParams, "params.text must be a non-empty string");
        RpcObserver observer(out_);
        const agent::RunResult r = agent_.run(text, observer, &stop_);
        if (!r.error.empty()) {
            return Outcome::fail(kServerError, r.error,
                                 json::obj({{"turns", r.turns},
                                            {"tool_calls", r.tool_calls},
                                            {"session_id", agent_.session_id()}}));
        }
        return Outcome::ok(json::obj({{"answer", r.final_text},
                                      {"turns", r.turns},
                                      {"tool_calls", r.tool_calls},
                                      {"session_id", agent_.session_id()},
                                      {"cancelled", r.cancelled},
                                      {"max_turns_reached", r.hit_max_turns}}));
    }

    Outcome status() {
        const Config& cfg = agent_.config();
        const agent::AgentStats st = agent_.stats();
        std::vector<std::string> tool_names;
        for (const tools::ToolSpec& t : registry_.tools()) tool_names.push_back(t.name);
        json::Value extensions = json::Value::array();
        for (const tools::ExtensionInfo& e : registry_.extensions()) {
            extensions.push_back(json::obj({{"name", e.name},
                                            {"description", e.description},
                                            {"source", e.source},
                                            {"tools", names_of(e.tools)},
                                            {"hooks", names_of(e.hooks)}}));
        }
        json::Value skills = json::Value::array();
        for (const tools::Skill& s : agent_.skills()) {
            skills.push_back(json::obj({{"name", s.name}, {"description", s.description}}));
        }
        json::Value result = json::obj({{"version", SLEDGE_VERSION},
                                        {"provider", cfg.llm.provider},
                                        {"model", cfg.llm.model},
                                        {"reasoning_effort", cfg.llm.reasoning_effort},
                                        {"session_id", agent_.session_id()},
                                        {"messages", static_cast<int64_t>(st.messages)},
                                        {"turns", st.turns},
                                        {"tool_calls", st.tool_calls},
                                        {"context_chars", static_cast<int64_t>(st.context_chars)},
                                        {"budget_chars", static_cast<int64_t>(st.budget_chars)},
                                        {"approval", cfg.approval},
                                        {"workspace", workspace_.root()},
                                        {"tools", names_of(tool_names)},
                                        {"extensions", std::move(extensions)},
                                        {"skills", std::move(skills)}});
        if (!agent_.parent_session().empty()) {
            result.set("parent_session", agent_.parent_session());
            result.set("branch_point", agent_.branch_point());
            if (!agent_.branch_label().empty()) result.set("label", agent_.branch_label());
        }
        return Outcome::ok(std::move(result));
    }

    Outcome compact() {
        const agent::CompactionStats c = agent_.compact_now();
        return Outcome::ok(json::obj({{"changed", c.changed()},
                                      {"before_chars", static_cast<int64_t>(c.chars_before)},
                                      {"after_chars", static_cast<int64_t>(c.chars_after)},
                                      {"before_messages", static_cast<int64_t>(c.messages_before)},
                                      {"after_messages", static_cast<int64_t>(c.messages_after)},
                                      {"tool_outputs_trimmed", static_cast<int64_t>(c.tool_outputs_trimmed)},
                                      {"exchanges_dropped", static_cast<int64_t>(c.exchanges_dropped)}}));
    }

    Outcome branch(const json::Value& params) {
        const json::Value& label = params.get("label");
        if (!label.is_null() && !label.is_string()) return Outcome::fail(kInvalidParams, "params.label must be a string");
        const json::Value& turn = params.get("turn");
        if (!turn.is_null() && (!turn.is_int() || turn.as_int() < 1 || turn.as_int() > (1 << 20))) {
            return Outcome::fail(kInvalidParams, "params.turn must be a whole number of 1 or more");
        }
        const agent::BranchResult b = agent_.branch(label.as_string(), static_cast<int>(turn.as_int(0)));
        if (!b.ok) return Outcome::fail(kServerError, b.error);
        return Outcome::ok(json::obj({{"session_id", b.session_id},
                                      {"parent_session", b.parent_id},
                                      {"label", b.label},
                                      {"branch_point", b.branch_point},
                                      {"parent_turns", b.parent_turns},
                                      {"messages", static_cast<int64_t>(b.messages)}}));
    }

    Outcome clear() {
        agent_.clear();
        return Outcome::ok(json::obj({{"cleared", true}, {"session_id", agent_.session_id()}}));
    }

    Outcome list_tools() {
        json::Value list = json::Value::array();
        for (const tools::ToolSpec& t : registry_.tools()) {
            list.push_back(json::obj({{"name", t.name}, {"description", t.description}}));
        }
        return Outcome::ok(json::obj({{"tools", std::move(list)}}));
    }

    const tools::ToolRegistry& registry_;
    const tools::Workspace& workspace_;
    agent::Agent agent_;
    LineWriter& out_;
    std::atomic<bool>& stop_;
    bool shutdown_ = false;
};

}  // namespace

int run_rpc(const Config& cfg, const DeviceShell& shell, const tools::ToolRegistry& registry,
            const tools::Workspace& workspace, const RpcOptions& options, int in_fd, int out_fd,
            std::atomic<bool>& stop) {
    LineWriter writer(out_fd, stop);
    RpcServer server(cfg, shell, registry, workspace, options, writer, stop);
    LineReader reader(in_fd);
    std::string line;
    while (!server.done() && !stop.load()) {
        switch (reader.next(line, stop)) {
            case LineReader::Next::Eof: return writer.failed() ? 1 : 0;
            case LineReader::Next::Interrupted: return writer.failed() ? 1 : 130;
            case LineReader::Next::TooLong:
                writer.send(json::obj({{"id", json::Value()},
                                       {"error", json::obj({{"code", kInvalidRequest},
                                                            {"message", "request line longer than 16 MiB; skipped"}})}}));
                break;
            case LineReader::Next::Line:
                if (!trim(line).empty()) server.handle(line);
                break;
        }
    }
    if (writer.failed()) return 1;
    return server.done() ? 0 : 130;
}

}  // namespace sledge::server
