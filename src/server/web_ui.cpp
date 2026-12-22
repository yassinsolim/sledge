#include "server/web_ui.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <random>

#include "agent/agent_loop.hpp"
#include "agent/prompts.hpp"
#include "core/http.hpp"
#include "core/term.hpp"
#include "core/util.hpp"
#include "tools/device_probe.hpp"
#include "tools/frame_stats.hpp"
#include "tools/thermal_watch.hpp"

namespace sledge::server {

namespace {

std::string random_token() {
    std::random_device rd;
    std::string out;
    for (int i = 0; i < 4; ++i) out += strf("%08x", rd());
    return out;
}

bool constant_time_equal(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0;
}

bool is_loopback(std::string_view host) {
    return host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]";
}

void send_json(http::ResponseWriter& w, int status, const json::Value& v) { w.send_json(status, v.dump()); }

void send_error(http::ResponseWriter& w, int status, const std::string& message) {
    send_json(w, status, json::obj({{"error", message}}));
}

// One agent conversation shared by the dashboard.
struct ChatSession {
    std::mutex run_mutex;
    std::unique_ptr<agent::Agent> agent;
    std::atomic<bool> cancel{false};
    std::atomic<bool> busy{false};
    std::atomic<bool> auto_approve{false};  // "always allow" clicked in the page

    std::mutex approval_mutex;
    std::condition_variable approval_cv;
    int approval_next = 0;
    int approval_pending = 0;
    int approval_decision = -1;

    std::mutex transcript_mutex;
    json::Value transcript = json::Value::array();

    void record(const char* role, std::string text) {
        std::lock_guard<std::mutex> lock(transcript_mutex);
        transcript.push_back(json::obj({{"role", role}, {"text", std::move(text)}}));
        if (transcript.size() > 200) transcript.as_array().erase(transcript.as_array().begin());
    }
};

class WebObserver : public agent::AgentObserver {
public:
    WebObserver(http::ResponseWriter& w, ChatSession& s) : w_(w), s_(s) {}

    void on_turn_start(int turn) override { event("turn", json::obj({{"turn", turn}})); }
    void on_content(std::string_view text) override {
        text_.append(text);
        event("content", json::obj({{"text", std::string(text)}}));
    }
    void on_reasoning(std::string_view text) override { event("reasoning", json::obj({{"text", std::string(text)}})); }
    void on_tool_start(const agent::ToolCall& call) override {
        flush_text();
        event("tool_start", json::obj({{"id", call.id}, {"name", call.name}, {"args", call.arguments}}));
    }
    void on_tool_end(const agent::ToolCall& call, const tools::ToolResult& r) override {
        s_.record("tool", call.name + ": " + r.summary);
        event("tool_end", json::obj({{"id", call.id},
                                     {"name", call.name},
                                     {"ok", r.ok},
                                     {"summary", r.summary},
                                     {"elapsed_ms", r.elapsed_ms}}));
    }
    void on_notice(std::string_view text) override { event("notice", json::obj({{"text", std::string(text)}})); }

    bool approve(const agent::ToolCall& call, const std::string& action) override {
        if (s_.auto_approve.load()) return true;
        int id;
        {
            std::lock_guard<std::mutex> lock(s_.approval_mutex);
            id = ++s_.approval_next;
            s_.approval_pending = id;
            s_.approval_decision = -1;
        }
        event("approval", json::obj({{"id", id}, {"tool", call.name}, {"action", action}}));
        std::unique_lock<std::mutex> lock(s_.approval_mutex);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(10);
        while (s_.approval_decision < 0 && !s_.cancel.load() && w_.alive()) {
            const auto wake = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::seconds(15));
            if (s_.approval_cv.wait_until(lock, wake) == std::cv_status::timeout) {
                if (std::chrono::steady_clock::now() >= deadline) break;
                // Keep-alive comment; a failed write means the page is gone.
                lock.unlock();
                if (!w_.write_chunk(": ping\n\n")) s_.cancel.store(true);
                lock.lock();
            }
        }
        const bool allowed = s_.approval_decision == 1;
        s_.approval_pending = 0;
        return allowed;
    }

    void flush_text() {
        if (!trim(text_).empty()) s_.record("assistant", text_);
        text_.clear();
    }

    void event(const char* name, const json::Value& data) {
        if (!w_.send_event(name, data.dump())) s_.cancel.store(true);  // client went away
    }

private:
    http::ResponseWriter& w_;
    ChatSession& s_;
    std::string text_;
};

struct ServerState {
    const Config& cfg;
    const DeviceShell& shell;
    const tools::ToolRegistry& registry;
    const tools::Workspace& workspace;
    WebOptions opts;
    int port = 0;

    std::mutex topo_mutex;
    tools::ThermalTopology topo;
    bool topo_ready = false;
    json::Value battery;
    int64_t battery_at = 0;

    tools::LiveFrameMonitor fps;
    ChatSession chat;
    std::string device;

    ServerState(const Config& c, const DeviceShell& s, const tools::ToolRegistry& r, const tools::Workspace& w,
                WebOptions o)
        : cfg(c), shell(s), registry(r), workspace(w), opts(std::move(o)) {}
};

bool authorized(const ServerState& st, const http::Request& req) {
    if (!st.opts.require_token) return true;
    std::string t = req.header("X-Sledge-Token");
    if (t.empty()) t = req.param("token");
    return constant_time_equal(t, st.opts.token);
}

// Rejects DNS-rebinding and cross-site requests before any API work happens.
bool guard(const ServerState& st, const http::Request& req, http::ResponseWriter& w, bool mutating) {
    if (!host_header_allowed(req.header("Host"), st.opts.host, st.port)) {
        send_error(w, 403, "unexpected Host header");
        return false;
    }
    const std::string origin = req.header("Origin");
    if (!origin.empty() && origin != "http://" + req.header("Host")) {
        send_error(w, 403, "cross-origin request refused");
        return false;
    }
    if (mutating && !icontains(req.header("Content-Type"), "application/json")) {
        send_error(w, 415, "expected application/json");
        return false;
    }
    if (!authorized(st, req)) {
        send_error(w, 401, "missing or wrong token: open the URL printed by `sledge serve`");
        return false;
    }
    return true;
}

json::Value telemetry(ServerState& st) {
    std::lock_guard<std::mutex> lock(st.topo_mutex);
    if (!st.topo_ready || (st.topo.zones.empty() && st.topo.policies.empty())) {
        st.topo = tools::discover_topology(st.shell);
        st.topo_ready = true;
    }
    const tools::ThermalSample sample = tools::take_sample(st.shell, st.topo, 0);
    json::Value out = tools::snapshot_json(sample, st.topo);
    const int64_t now = monotonic_ms();
    if (st.shell.has_android() && (st.battery.is_null() || now - st.battery_at > 10000)) {
        const std::string base = "/sys/class/power_supply/battery/";
        const auto files = st.shell.read_files({base + "capacity", base + "status", base + "current_now"});
        json::Value b = json::Value::object();
        auto get = [&](const char* leaf) {
            auto it = files.find(base + leaf);
            return it == files.end() ? std::string() : std::string(trim(it->second));
        };
        if (auto v = parse_int(get("capacity"))) b.set("level_pct", *v);
        if (!get("status").empty()) b.set("status", get("status"));
        if (auto v = parse_int(get("current_now"))) b.set("current_ma", *v / 1000);
        st.battery = std::move(b);
        st.battery_at = now;
    }
    out.set("battery", st.battery);
    out.set("t", wall_ms());
    return out;
}

// Called with run_mutex held. Approvals in "ask" mode go through the page.
agent::Agent& ensure_agent(ServerState& st) {
    if (!st.chat.agent) st.chat.agent = std::make_unique<agent::Agent>(st.cfg, st.registry, st.shell, st.workspace);
    return *st.chat.agent;
}

void handle_chat(ServerState& st, const http::Request& req, http::ResponseWriter& w) {
    auto body = json::parse(req.body);
    const std::string message = body ? std::string(trim(body->get("message").as_string())) : std::string();
    if (message.empty()) {
        send_error(w, 400, "message is required");
        return;
    }
    std::unique_lock<std::mutex> run_lock(st.chat.run_mutex, std::try_to_lock);
    if (!run_lock.owns_lock()) {
        send_error(w, 409, "the agent is busy with another request");
        return;
    }
    st.chat.busy.store(true);
    st.chat.cancel.store(false);
    agent::Agent& ag = ensure_agent(st);
    st.chat.record("user", message);
    w.begin_stream(200, "text/event-stream; charset=utf-8");
    WebObserver obs(w, st.chat);
    agent::RunResult res = ag.run(message, obs, &st.chat.cancel);
    obs.flush_text();
    if (!res.error.empty()) {
        st.chat.record("error", res.error);
        obs.event("error", json::obj({{"message", res.error}}));
    }
    obs.event("done", json::obj({{"text", res.final_text},
                                 {"turns", res.turns},
                                 {"tool_calls", res.tool_calls},
                                 {"cancelled", res.cancelled},
                                 {"max_turns", res.hit_max_turns}}));
    w.end_stream();
    st.chat.busy.store(false);
}

void open_browser(const DeviceShell& shell, const std::string& url, int display) {
    proc::Options opt;
    opt.timeout_ms = 15000;
    if (running_in_termux() && display < 0 && !which("termux-open-url").empty()) {
        proc::shell("termux-open-url " + shell_quote(url), opt);
        return;
    }
    std::string cmd = "am start -a android.intent.action.VIEW -d " + shell_quote(url);
    if (display >= 0) cmd += " --display " + std::to_string(display);
    proc::Result r = shell.run(cmd, opt);
    if (!r.ok()) std::fprintf(stderr, "could not open a browser: %s\n", std::string(trim(r.out)).c_str());
}

}  // namespace

bool host_header_allowed(std::string_view host_header, std::string_view bind_host, int port) {
    if (host_header.empty()) return false;
    if (!is_loopback(bind_host)) return true;  // non-loopback binds always require the token
    const std::string p = ":" + std::to_string(port);
    for (const char* h : {"127.0.0.1", "localhost", "[::1]"}) {
        if (host_header == std::string(h) + p) return true;
    }
    return false;
}

int run_web_ui(const Config& cfg, const DeviceShell& shell, const tools::ToolRegistry& registry,
               const tools::Workspace& workspace, const WebOptions& options, const std::atomic<bool>& stop) {
    WebOptions opts = options;
    if (!is_loopback(opts.host)) opts.require_token = true;  // never expose the agent without a token
    if (opts.require_token && opts.token.empty()) opts.token = random_token();

    ServerState st(cfg, shell, registry, workspace, opts);
    st.device = tools::device_summary(shell);
    http::Server server;
    std::string err;
    if (!server.listen(opts.host, opts.port, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    st.port = server.port();
    server.on_stop = [&st] {
        st.chat.cancel.store(true);
        st.chat.approval_cv.notify_all();
    };

    server.route("GET", "/", [](const http::Request&, http::ResponseWriter& w) {
        w.send(200, "text/html; charset=utf-8", index_html(),
               {{"Content-Security-Policy",
                 "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
                 "img-src 'self' data:; frame-ancestors 'none'"},
                {"X-Frame-Options", "DENY"},
                {"Referrer-Policy", "no-referrer"}});
    });
    server.route("GET", "/api/status", [&st](const http::Request& req, http::ResponseWriter& w) {
        if (!guard(st, req, w, false)) return;
        const LlmSettings& llm = st.cfg.llm;
        std::string host;
        if (auto u = http::parse_url(llm.api_url)) host = u->host_port();
        send_json(w, 200, json::obj({{"version", SLEDGE_VERSION},
                                     {"device", st.device},
                                     {"android", st.shell.has_android()},
                                     {"privilege", privilege_name(st.shell.mode())},
                                     {"privilege_detail", agent::describe_privilege(st.shell.config())},
                                     {"provider", llm.provider},
                                     {"model", llm.model.empty() ? std::string("(server default)") : llm.model},
                                     {"endpoint", host},
                                     {"approval", st.cfg.approval},
                                     {"workspace", st.workspace.root()},
                                     {"busy", st.chat.busy.load()}}));
    });
    server.route("GET", "/api/telemetry", [&st](const http::Request& req, http::ResponseWriter& w) {
        if (!guard(st, req, w, false)) return;
        send_json(w, 200, telemetry(st));
    });
    server.route("GET", "/api/foreground", [&st](const http::Request& req, http::ResponseWriter& w) {
        if (!guard(st, req, w, false)) return;
        const auto pkgs = tools::foreground_packages(st.shell);
        json::Value list = json::Value::array();
        for (const std::string& p : pkgs) list.push_back(p);
        send_json(w, 200, json::obj({{"packages", std::move(list)}, {"suggested", tools::pick_target_package(pkgs)}}));
    });
    server.route("GET", "/api/fps", [&st](const http::Request& req, http::ResponseWriter& w) {
        if (!guard(st, req, w, false)) return;
        const std::string pkg = req.param("pkg");
        if (pkg.empty()) {
            send_error(w, 400, "pkg is required");
            return;
        }
        const double window = parse_double(req.param("window")).value_or(3.0);
        send_json(w, 200, st.fps.poll(st.shell, pkg, window));
    });
    server.route("POST", "/api/fps/reset", [&st](const http::Request& req, http::ResponseWriter& w) {
        if (!guard(st, req, w, true)) return;
        st.fps.reset();
        send_json(w, 200, json::obj({{"ok", true}}));
    });
    server.route("GET", "/api/probe", [&st](const http::Request& req, http::ResponseWriter& w) {
        if (!guard(st, req, w, false)) return;
        send_json(w, 200, tools::probe_device(st.shell, tools::ProbeOptions{req.param("gpu_api") != "0"}));
    });
    server.route("POST", "/api/chat", [&st](const http::Request& req, http::ResponseWriter& w) {
        if (!guard(st, req, w, true)) return;
        handle_chat(st, req, w);
    });
    server.route("POST", "/api/chat/cancel", [&st](const http::Request& req, http::ResponseWriter& w) {
        if (!guard(st, req, w, true)) return;
        st.chat.cancel.store(true);
        st.chat.approval_cv.notify_all();
        send_json(w, 200, json::obj({{"ok", true}}));
    });
    server.route("POST", "/api/chat/approve", [&st](const http::Request& req, http::ResponseWriter& w) {
        if (!guard(st, req, w, true)) return;
        auto body = json::parse(req.body);
        if (!body) {
            send_error(w, 400, "invalid JSON");
            return;
        }
        {
            std::lock_guard<std::mutex> lock(st.chat.approval_mutex);
            if (body->get("id").as_int() != st.chat.approval_pending || st.chat.approval_pending == 0) {
                send_error(w, 409, "no matching approval request");
                return;
            }
            st.chat.approval_decision = body->get("allow").as_bool() ? 1 : 0;
            if (body->get("allow").as_bool() && body->get("always").as_bool()) st.chat.auto_approve.store(true);
        }
        st.chat.approval_cv.notify_all();
        send_json(w, 200, json::obj({{"ok", true}}));
    });
    server.route("POST", "/api/chat/reset", [&st](const http::Request& req, http::ResponseWriter& w) {
        if (!guard(st, req, w, true)) return;
        std::unique_lock<std::mutex> lock(st.chat.run_mutex, std::try_to_lock);
        if (!lock.owns_lock()) {
            send_error(w, 409, "the agent is busy; stop it first");
            return;
        }
        if (st.chat.agent) st.chat.agent->clear();
        {
            std::lock_guard<std::mutex> tl(st.chat.transcript_mutex);
            st.chat.transcript = json::Value::array();
        }
        send_json(w, 200, json::obj({{"ok", true}}));
    });
    server.route("GET", "/api/chat/history", [&st](const http::Request& req, http::ResponseWriter& w) {
        if (!guard(st, req, w, false)) return;
        std::lock_guard<std::mutex> lock(st.chat.transcript_mutex);
        send_json(w, 200, json::obj({{"messages", st.chat.transcript}, {"busy", st.chat.busy.load()}}));
    });

    const std::string shown_host = opts.host == "0.0.0.0" || opts.host == "::" ? "127.0.0.1" : opts.host;
    std::string url = "http://" + (shown_host.find(':') != std::string::npos ? "[" + shown_host + "]" : shown_host) +
                      ":" + std::to_string(st.port) + "/";
    if (opts.require_token) url += "#token=" + opts.token;
    std::printf("%s\n", term::bold("Sledge dashboard").c_str());
    std::printf("  %s\n", url.c_str());
    std::printf("  %s\n", term::dim("device: " + st.device).c_str());
    std::printf("  %s\n", term::dim("model:  " + cfg.llm.provider + " " + cfg.llm.api_url).c_str());
    if (!is_loopback(opts.host)) {
        std::printf("  %s\n", term::yellow("listening beyond loopback: anyone with the token can run tools on this device").c_str());
    }
    std::printf("  %s\n", term::dim("Ctrl+C to stop").c_str());
    std::fflush(stdout);
    if (opts.open_browser) open_browser(shell, url, opts.display);

    server.run(stop);
    return 0;
}

}  // namespace sledge::server
