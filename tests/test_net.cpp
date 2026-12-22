// Sockets, HTTP client/server, SSE, chunked encoding, subprocesses, and the
// agent loop end to end against a scripted local model server.
#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "agent/agent_loop.hpp"
#include "agent/llm_client.hpp"
#include "core/device_shell.hpp"
#include "core/http.hpp"
#include "core/process.hpp"
#include "core/util.hpp"
#include "server/web_ui.hpp"
#include "test_framework.hpp"
#include "tools/registry.hpp"
#include "tools/workspace.hpp"

using namespace sledge;
namespace ag = sledge::agent;

namespace {

// Runs an http::Server on an ephemeral loopback port for the duration of a test.
class TestServer {
public:
    TestServer() = default;
    ~TestServer() { stop(); }

    http::Server server;

    bool start() {
        std::string err;
        if (!server.listen("127.0.0.1", 0, &err)) {
            std::fprintf(stderr, "listen failed: %s\n", err.c_str());
            return false;
        }
        thread_ = std::thread([this] { server.run(stop_); });
        return true;
    }
    void stop() {
        if (thread_.joinable()) {
            stop_.store(true);
            thread_.join();
        }
    }
    std::string url(const std::string& path) const { return "http://127.0.0.1:" + std::to_string(server.port()) + path; }

private:
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

std::string sse_chunk(const json::Value& v) { return "data: " + v.dump() + "\n\n"; }

json::Value delta_content(const std::string& text) {
    return json::obj({{"choices", json::arr({json::obj({{"index", 0}, {"delta", json::obj({{"content", text}})}})})}});
}

}  // namespace

TEST(url_parsing) {
    auto u = http::parse_url("http://127.0.0.1:8080/v1/chat/completions?x=1#frag");
    REQUIRE(u.has_value());
    CHECK_EQ(u->scheme, std::string("http"));
    CHECK_EQ(u->host, std::string("127.0.0.1"));
    CHECK_EQ(u->port, 8080);
    CHECK_EQ(u->target, std::string("/v1/chat/completions?x=1"));
    CHECK_EQ(u->host_port(), std::string("127.0.0.1:8080"));
    auto s = http::parse_url("HTTPS://api.example.com");
    REQUIRE(s.has_value());
    CHECK_EQ(s->port, 443);
    CHECK_EQ(s->target, std::string("/"));
    CHECK_EQ(s->origin(), std::string("https://api.example.com"));
    auto v6 = http::parse_url("http://[::1]:9000/x");
    REQUIRE(v6.has_value());
    CHECK_EQ(v6->host, std::string("::1"));
    CHECK_EQ(v6->host_port(), std::string("[::1]:9000"));
    CHECK(!http::parse_url("ftp://x").has_value());
    CHECK(!http::parse_url("http://:80/").has_value());
    CHECK(!http::parse_url("http://host:99999/").has_value());
    CHECK(!http::parse_url("http://user:pw@host/").has_value());
    CHECK_EQ(http::url_decode("a%20b+c%2Fd%zz"), std::string("a b c/d%zz"));
    CHECK_EQ(http::url_encode("a b/c"), std::string("a%20b%2Fc"));
    const auto q = http::parse_query("pkg=com.x&window=3&flag");
    CHECK_EQ(q.at("pkg"), std::string("com.x"));
    CHECK_EQ(q.at("flag"), std::string());
}

TEST(chunked_decoding) {
    const std::string wire = "4\r\nWiki\r\n5;ext=1\r\npedia\r\nE\r\n in\r\n\r\nchunks.\r\n0\r\nTrailer: x\r\n\r\n";
    http::ChunkedDecoder whole;
    std::string out;
    CHECK(whole.feed(wire, out));
    CHECK(whole.done());
    CHECK_EQ(out, std::string("Wikipedia in\r\n\r\nchunks."));
    http::ChunkedDecoder bytewise;
    std::string out2;
    for (char c : wire) CHECK(bytewise.feed(std::string_view(&c, 1), out2));
    CHECK(bytewise.done());
    CHECK_EQ(out2, out);
    http::ChunkedDecoder bad;
    std::string out3;
    CHECK(!bad.feed("zz\r\nabc", out3));
    http::ChunkedDecoder missing_crlf;
    CHECK(!missing_crlf.feed("3\r\nabcX", out3));
}

TEST(sse_parsing) {
    http::SseParser p;
    std::vector<http::SseEvent> events;
    auto collect = [&](const http::SseEvent& e) {
        events.push_back(e);
        return true;
    };
    CHECK(p.feed(": keep-alive\n\ndata: {\"a\"", collect));
    CHECK(events.empty());
    CHECK(p.feed(":1}\n\nevent: content_block_delta\r\ndata: line1\r\ndata: line2\r\nid: 7\r\n\r\ndata: [DONE]\n", collect));
    REQUIRE(events.size() == 2);
    CHECK_EQ(events[0].data, std::string("{\"a\":1}"));
    CHECK(events[0].event.empty());
    CHECK_EQ(events[1].event, std::string("content_block_delta"));
    CHECK_EQ(events[1].data, std::string("line1\nline2"));
    CHECK_EQ(events[1].id, std::string("7"));
    CHECK(p.feed("\n", collect));
    REQUIRE(events.size() == 3);
    CHECK_EQ(events[2].data, std::string("[DONE]"));
    http::SseParser stopper;
    int seen = 0;
    CHECK(!stopper.feed("data: 1\n\ndata: 2\n\n", [&](const http::SseEvent&) { return ++seen < 1; }));
    CHECK_EQ(seen, 1);
}

TEST(http_server_and_client) {
    TestServer ts;
    ts.server.route("GET", "/hello", [](const http::Request& req, http::ResponseWriter& w) {
        w.send(200, "text/plain", "hi " + req.param("name"));
    });
    ts.server.route("POST", "/echo", [](const http::Request& req, http::ResponseWriter& w) {
        w.send(201, "application/octet-stream", req.body, {{"X-Len", std::to_string(req.body.size())}});
    });
    ts.server.route("GET", "/big", [](const http::Request&, http::ResponseWriter& w) {
        w.send(200, "text/plain", std::string(1 << 20, 'z'));
    });
    ts.server.route("GET", "/events", [](const http::Request&, http::ResponseWriter& w) {
        w.begin_stream(200, "text/event-stream");
        for (int i = 0; i < 5; ++i) w.send_event("tick", "{\"i\":" + std::to_string(i) + "}");
        w.end_stream();
    });
    ts.server.route("GET", "/boom", [](const http::Request&, http::ResponseWriter&) { throw std::runtime_error("kaboom"); });
    REQUIRE(ts.start());

    http::Response r = http::request("GET", ts.url("/hello?name=thor%20max"), {}, "");
    CHECK(r.ok());
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, std::string("hi thor max"));
    CHECK_EQ(r.header("content-type"), std::string("text/plain"));

    std::string payload;
    for (int i = 0; i < 200000; ++i) payload.push_back(static_cast<char>('a' + i % 26));
    r = http::request("POST", ts.url("/echo"), {{"Content-Type", "application/octet-stream"}}, payload);
    CHECK_EQ(r.status, 201);
    CHECK(r.body == payload);
    CHECK_EQ(r.header("X-Len"), std::to_string(payload.size()));

    r = http::request("GET", ts.url("/big"), {}, "");
    CHECK_EQ(r.body.size(), size_t(1) << 20);

    // Chunked streaming delivered incrementally to the caller.
    http::SseParser sse;
    std::vector<std::string> ticks;
    http::RequestOptions opt;
    opt.on_body = [&](std::string_view chunk) {
        return sse.feed(chunk, [&](const http::SseEvent& e) {
            ticks.push_back(e.event + ":" + e.data);
            return true;
        });
    };
    r = http::request("GET", ts.url("/events"), {}, "", opt);
    CHECK(r.ok());
    CHECK(r.body.empty());
    REQUIRE(ticks.size() == 5);
    CHECK_EQ(ticks[4], std::string("tick:{\"i\":4}"));

    CHECK_EQ(http::request("GET", ts.url("/missing"), {}, "").status, 404);
    CHECK_EQ(http::request("POST", ts.url("/hello"), {}, "x").status, 405);
    r = http::request("GET", ts.url("/boom"), {}, "");
    CHECK_EQ(r.status, 500);
    CHECK(r.body.find("kaboom") != std::string::npos);
    CHECK_EQ(http::request("HEAD", ts.url("/hello"), {}, "").status, 200);

    // A consumer that stops reading aborts the transfer.
    http::RequestOptions stop_opt;
    stop_opt.on_body = [](std::string_view) { return false; };
    r = http::request("GET", ts.url("/events"), {}, "", stop_opt);
    CHECK(r.cancelled);
    ts.stop();

    r = http::request("GET", ts.url("/hello"), {}, "");
    CHECK(!r.error.empty());
}

TEST(client_cancellation_and_timeouts) {
    TestServer ts;
    ts.server.route("GET", "/slow", [](const http::Request&, http::ResponseWriter& w) {
        w.begin_stream(200, "text/plain");
        for (int i = 0; i < 40 && w.write_chunk("x"); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        w.end_stream();
    });
    ts.server.route("GET", "/stall", [](const http::Request&, http::ResponseWriter& w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        w.send(200, "text/plain", "late");
    });
    REQUIRE(ts.start());
    std::atomic<bool> cancel{false};
    std::thread canceller([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        cancel.store(true);
    });
    http::RequestOptions opt;
    opt.cancel = &cancel;
    const int64_t start = monotonic_ms();
    http::Response r = http::request("GET", ts.url("/slow"), {}, "", opt);
    canceller.join();
    CHECK(r.cancelled);
    CHECK(monotonic_ms() - start < 1500);

    http::RequestOptions idle;
    idle.idle_timeout_ms = 20;
    r = http::request("GET", ts.url("/stall"), {}, "", idle);
    CHECK(r.error.find("timed out") != std::string::npos);
}

TEST(dashboard_host_guard) {
    CHECK(server::host_header_allowed("127.0.0.1:8787", "127.0.0.1", 8787));
    CHECK(server::host_header_allowed("localhost:8787", "127.0.0.1", 8787));
    CHECK(!server::host_header_allowed("evil.example:8787", "127.0.0.1", 8787));
    CHECK(!server::host_header_allowed("127.0.0.1:9999", "127.0.0.1", 8787));
    CHECK(!server::host_header_allowed("", "127.0.0.1", 8787));
    CHECK(server::host_header_allowed("192.168.1.5:8787", "0.0.0.0", 8787));
    const std::string page = server::index_html();
    CHECK(page.find("<!doctype html>") == 0);
    CHECK(page.find("/api/telemetry") != std::string::npos);
    CHECK(page.find("X-Sledge-Token") != std::string::npos);
}

TEST(subprocess_execution) {
    proc::Result r = proc::shell("echo hello; echo oops 1>&2; exit 3");
    CHECK_EQ(r.exit_code, 3);
    CHECK(r.out.find("hello") != std::string::npos);
    CHECK(r.out.find("oops") != std::string::npos);
    CHECK(!r.ok());

    proc::Options sep;
    sep.merge_stderr = false;
    r = proc::shell("echo out; echo err 1>&2", sep);
    CHECK_EQ(r.out, std::string("out\n"));
    CHECK_EQ(r.err, std::string("err\n"));
    CHECK(r.ok());

    proc::Options in;
    in.stdin_data = std::string(300000, 'q');
    r = proc::shell("wc -c", in);
    CHECK_EQ(std::string(trim(r.out)), std::string("300000"));

    proc::Options slow;
    slow.timeout_ms = 300;
    const int64_t start = monotonic_ms();
    r = proc::shell("sleep 5", slow);
    CHECK(r.timed_out);
    CHECK(monotonic_ms() - start < 3000);

    std::string streamed;
    proc::Options tap;
    tap.on_output = [&](std::string_view s) {
        streamed.append(s);
        return true;
    };
    r = proc::shell("printf 'a\\nb\\n'", tap);
    CHECK_EQ(streamed, std::string("a\nb\n"));

    proc::Options cap;
    cap.max_output = 10;
    r = proc::shell("yes | head -c 100000", cap);
    CHECK(r.truncated);
    CHECK_EQ(r.out.size(), size_t(10));
    CHECK_EQ(r.exit_code, 0);

    std::atomic<bool> cancel{false};
    proc::Options can;
    can.cancel = &cancel;
    std::thread t([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        cancel.store(true);
    });
    r = proc::shell("sleep 5", can);
    t.join();
    CHECK(r.cancelled);

    r = proc::run({"/nonexistent/binary/sledge-test"});
    CHECK(!r.ok());
    CHECK(r.spawn_failed || r.exit_code == 127);
}

TEST(device_shell_batched_reads) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(temp_dir()) / ("sledge-test-files-" + std::to_string(::getpid()));
    fs::create_directories(dir);
    write_file_atomic((dir / "a").string(), "41000\n");
    write_file_atomic((dir / "b").string(), "hello world");
    const DeviceShell sh;
    const auto files = sh.read_files({(dir / "a").string(), (dir / "b").string(), (dir / "missing").string()});
    CHECK_EQ(files.size(), size_t(2));
    CHECK_EQ(files.at((dir / "a").string()), std::string("41000\n"));
    CHECK_EQ(*sh.read_file((dir / "b").string()), std::string("hello world"));
    CHECK(!sh.read_file((dir / "missing").string()).has_value());
    const auto names = sh.list_dir(dir.string());
    REQUIRE(names.size() == 2);
    CHECK_EQ(names[0], std::string("a"));
    const proc::Result r = sh.run("echo $((6*7))");
    CHECK_EQ(std::string(trim(r.out)), std::string("42"));
    fs::remove_all(dir);
}

// A tiny scripted OpenAI-compatible server: the first request gets a tool
// call, the second a final answer. Verifies streaming, tool execution and the
// tool result travelling back to the model.
TEST(agent_loop_end_to_end) {
    namespace fs = std::filesystem;
    const fs::path root = fs::path(temp_dir()) / ("sledge-test-agent-" + std::to_string(::getpid()));
    fs::create_directories(root);
    write_file_atomic((root / "notes.txt").string(), "frame budget 8.33 ms\n");

    TestServer ts;
    std::atomic<int> calls{0};
    std::string second_request;
    std::mutex mu;
    ts.server.route("POST", "/v1/chat/completions", [&](const http::Request& req, http::ResponseWriter& w) {
        const int n = calls.fetch_add(1);
        auto body = json::parse(req.body);
        if (!body) {
            w.send(400, "text/plain", "bad json");
            return;
        }
        if (n == 0) {
            // XML tool mode: the schemas must be in the system prompt, not in `tools`.
            const bool has_tools_prompt =
                (*body)["messages"][0]["content"].as_string().find("<tools>") != std::string::npos;
            w.begin_stream(200, "text/event-stream");
            w.write_chunk(sse_chunk(delta_content(has_tools_prompt ? "Reading the notes.\n<tool_" : "no tools prompt")));
            w.write_chunk(sse_chunk(delta_content("call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"notes.txt\"}}\n</tool_call>")));
            w.write_chunk("data: [DONE]\n\n");
            w.end_stream();
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            second_request = req.body;
        }
        w.send_json(200, json::obj({{"choices", json::arr({json::obj({{"index", 0},
                                                                       {"message", json::obj({{"role", "assistant"},
                                                                                              {"content", "The budget is 8.33 ms."}})},
                                                                       {"finish_reason", "stop"}})})}})
                             .dump());
    });
    REQUIRE(ts.start());

    Config cfg;
    cfg.llm.provider = "local";
    cfg.llm.api_url = ts.url("/v1/chat/completions");
    finalize_llm(cfg.llm);
    cfg.approval = "deny";
    cfg.workspace = root.string();
    const DeviceShell shell;
    const tools::Workspace ws(root.string());
    const tools::ToolRegistry reg = tools::build_default_registry();
    ag::Agent agent(cfg, reg, shell, ws);

    struct Recorder : ag::AgentObserver {
        std::string content;
        std::vector<std::string> tools;
        void on_content(std::string_view t) override { content.append(t); }
        void on_tool_end(const ag::ToolCall& c, const tools::ToolResult& r) override {
            tools.push_back(c.name + (r.ok ? ":ok" : ":fail"));
        }
    } rec;
    std::atomic<bool> cancel{false};
    const ag::RunResult res = agent.run("What is the frame budget in my notes?", rec, &cancel);
    CHECK(res.error.empty());
    CHECK_EQ(res.final_text, std::string("The budget is 8.33 ms."));
    CHECK_EQ(res.tool_calls, 1);
    CHECK_EQ(res.turns, 2);
    REQUIRE(rec.tools.size() == 1);
    CHECK_EQ(rec.tools[0], std::string("read_file:ok"));
    // Tool-call markup never reaches the visible stream.
    CHECK(rec.content.find("<tool_call>") == std::string::npos);
    CHECK(rec.content.find("Reading the notes.") != std::string::npos);
    CHECK(rec.content.find("The budget is 8.33 ms.") != std::string::npos);
    {
        std::lock_guard<std::mutex> lock(mu);
        auto second = json::parse(second_request);
        REQUIRE(second.has_value());
        const json::Value& msgs = (*second)["messages"];
        REQUIRE(msgs.size() == 4);
        CHECK(msgs[2]["content"].as_string().find("<tool_call>") != std::string::npos);
        CHECK(msgs[3]["content"].as_string().find("frame budget 8.33 ms") != std::string::npos);
    }
    CHECK_EQ(agent.history().size(), size_t(5));
    ts.stop();
    fs::remove_all(root);
}

TEST(llm_client_errors) {
    TestServer ts;
    ts.server.route("POST", "/v1/chat/completions", [](const http::Request&, http::ResponseWriter& w) {
        w.send(401, "application/json", R"({"error":{"message":"invalid api key","type":"auth"}})");
    });
    REQUIRE(ts.start());
    LlmSettings s;
    s.provider = "local";
    s.api_url = ts.url("/v1/chat/completions");
    finalize_llm(s);
    const ag::LlmClient client(s);
    std::vector<ag::Message> msgs(1);
    msgs[0].content = "hi";
    ag::ChatResult r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK_EQ(r.http_status, 401);
    CHECK(r.error.find("invalid api key") != std::string::npos);
    ts.stop();

    // Nothing listening: a clear hint about starting the local server.
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(r.error.find("local model server") != std::string::npos);
}

TEST_MAIN()
