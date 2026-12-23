// Agent harness features: Muse Glimmer tool calls and reasoning, persistent sessions, project context
// (AGENTS.md / SLEDGE.md), glob_files, todo_list, read_file ranges, the git tools, the /compact and /undo history
// operations, session branches (/branch, /tree), executable extensions, packages and the headless JSON-RPC mode;
// provider logins (the 18-provider catalog, auth.json, GitHub Copilot's device sign-in and token renewal, model
// listing, /model <provider>/<model>, the Termux shell) and what the agent keeps for itself (lessons, skills).
// The agent-loop tests run against a scripted local model server and a mock GitHub; the CLI tests run the built
// `sledge` binary.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

#include "agent/agent_loop.hpp"
#include "agent/auth.hpp"
#include "agent/config.hpp"
#include "agent/llm_client.hpp"
#include "agent/prompts.hpp"
#include "agent/session.hpp"
#include "agent/tool_calls.hpp"
#include "core/device_shell.hpp"
#include "core/http.hpp"
#include "core/process.hpp"
#include "core/term.hpp"
#include "core/util.hpp"
#include "server/rpc.hpp"
#include "server/web_ui.hpp"
#include "test_framework.hpp"
#include "tools/extensions.hpp"
#include "tools/learn.hpp"
#include "tools/packages.hpp"
#include "tools/registry.hpp"
#include "tools/skills.hpp"
#include "tools/todo.hpp"
#include "tools/workspace.hpp"

using namespace sledge;
namespace ag = sledge::agent;
namespace fs = std::filesystem;

namespace {

// ---- fixtures ------------------------------------------------------------------------------

// A scratch directory that is removed with the object.
class Scratch {
public:
    explicit Scratch(const std::string& tag) {
        static int counter = 0;
        path_ = fs::path(temp_dir()) /
                ("sledge-feat-" + tag + "-" + std::to_string(::getpid()) + "-" + std::to_string(++counter));
        std::error_code ec;
        fs::remove_all(path_, ec);
        fs::create_directories(path_);
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;

    std::string str() const { return path_.string(); }
    std::string sub(const std::string& rel) const { return (path_ / rel).string(); }
    // Writes `text` to `rel` (parent directories included), `minutes_ago` back in time when given.
    void write(const std::string& rel, const std::string& text, int minutes_ago = 0) const {
        const fs::path p = path_ / rel;
        fs::create_directories(p.parent_path());
        std::ofstream(p, std::ios::binary) << text;
        if (minutes_ago > 0) {
            fs::last_write_time(p, fs::file_time_type::clock::now() - std::chrono::minutes(minutes_ago));
        }
    }

private:
    fs::path path_;
};

// Sets (or, with `unset`, removes) an environment variable until the end of the scope.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const std::string& value, bool unset = false) : name_(name) {
        if (const char* old = std::getenv(name)) {
            had_ = true;
            old_ = old;
        }
        if (unset) {
            ::unsetenv(name);
        } else {
            ::setenv(name, value.c_str(), 1);
        }
    }
    ~ScopedEnv() {
        if (had_) {
            ::setenv(name_, old_.c_str(), 1);
        } else {
            ::unsetenv(name_);
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    const char* name_;
    bool had_ = false;
    std::string old_;
};

// Runs an http::Server on an ephemeral loopback port for the duration of a test.
class TestServer {
public:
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

// An OpenAI-compatible endpoint that answers request N with replies[N] and keeps the request bodies.
struct ScriptedModel {
    TestServer ts;
    std::vector<std::function<void(http::ResponseWriter&)>> replies;  // fill before start()
    std::mutex mu;
    std::vector<std::string> requests;

    bool start() {
        ts.server.route("POST", "/v1/chat/completions", [this](const http::Request& req, http::ResponseWriter& w) {
            size_t n;
            {
                std::lock_guard<std::mutex> lock(mu);
                n = requests.size();
                requests.push_back(req.body);
            }
            if (n >= replies.size()) {
                w.send(500, "text/plain", "no scripted reply");
                return;
            }
            replies[n](w);
        });
        return ts.start();
    }
    std::string url() const { return ts.url("/v1/chat/completions"); }
    std::vector<std::string> bodies() {
        std::lock_guard<std::mutex> lock(mu);
        return requests;
    }
};

std::string sse(const json::Value& chunk) { return "data: " + chunk.dump() + "\n\n"; }

json::Value delta_chunk(json::Value delta, const char* finish_reason = nullptr) {
    json::Value choice = json::obj({{"index", 0}, {"delta", std::move(delta)}});
    if (finish_reason) choice.set("finish_reason", finish_reason);
    return json::obj({{"choices", json::arr({std::move(choice)})}});
}

json::Value message_reply(const std::string& content, const std::string& reasoning) {
    json::Value msg = json::obj({{"role", "assistant"}, {"content", content}});
    if (!reasoning.empty()) msg.set("reasoning_content", reasoning);
    return json::obj({{"choices", json::arr({json::obj({{"index", 0}, {"message", std::move(msg)}, {"finish_reason", "stop"}})})}});
}

struct Recorder : ag::AgentObserver {
    std::string content;
    std::string reasoning;
    std::vector<std::string> tool_names;
    std::vector<std::string> notices;
    void on_content(std::string_view t) override { content.append(t); }
    void on_reasoning(std::string_view t) override { reasoning.append(t); }
    void on_tool_end(const ag::ToolCall& c, const tools::ToolResult& r) override {
        tool_names.push_back(c.name + (r.ok ? ":ok" : ":fail"));
    }
    void on_notice(std::string_view t) override { notices.emplace_back(t); }
};

// The pieces an Agent needs, over a scratch workspace.
struct AgentRig {
    Config cfg;
    DeviceShell shell;
    tools::Workspace workspace;
    tools::ToolRegistry registry = tools::build_default_registry();

    explicit AgentRig(const std::string& root, const std::string& api_url = std::string()) : workspace(root) {
        cfg.llm.provider = "local";
        cfg.llm.api_url = api_url;
        cfg.llm.tool_mode = "native";
        finalize_llm(cfg.llm);
        cfg.approval = "deny";
        cfg.workspace = root;
    }
};

ag::SessionMeta make_meta(const std::string& id, const std::string& workspace = "/work/a") {
    ag::SessionMeta m;
    m.id = id;
    m.created = "2026-12-22T10:00:00Z";
    m.workspace = workspace;
    m.provider = "local";
    m.model = "muse-glimmer-1.5";
    m.sledge = "test";
    return m;
}

ag::ToolCall make_call(std::string id, std::string name, json::Value args) {
    ag::ToolCall c;
    c.id = std::move(id);
    c.name = std::move(name);
    c.arguments = std::move(args);
    return c;
}

ag::Message user_msg(std::string text) {
    ag::Message m;
    m.role = ag::Role::User;
    m.content = std::move(text);
    return m;
}

ag::Message assistant_msg(std::string text, std::string reasoning = {}, std::vector<ag::ToolCall> calls = {}) {
    ag::Message m;
    m.role = ag::Role::Assistant;
    m.content = std::move(text);
    m.reasoning = std::move(reasoning);
    m.tool_calls = std::move(calls);
    return m;
}

ag::Message tool_msg(std::string id, std::string name, std::string content, std::string summary, bool ok = true) {
    ag::Message m;
    m.role = ag::Role::Tool;
    m.tool_call_id = std::move(id);
    m.tool_name = std::move(name);
    m.content = std::move(content);
    m.summary = std::move(summary);
    m.ok = ok;
    return m;
}

// Two exchanges, the first with thinking and a tool call, the second with a failing tool.
std::vector<ag::Message> sample_conversation() {
    std::vector<ag::Message> h;
    h.push_back(user_msg("Why does it stutter?\nAnd is it hot?"));
    h.push_back(assistant_msg("Let me measure.", "Check frame stats first.",
                              {make_call("call_1", "frame_stats", json::obj({{"package", "com.x"}, {"wait_sec", 5}}))}));
    h.push_back(tool_msg("call_1", "frame_stats", R"({"fps":58.2})", "58.2 fps"));
    h.push_back(assistant_msg("It averages 58 fps."));
    h.push_back(user_msg("check thermals"));
    h.push_back(assistant_msg("", "", {make_call("call_2", "thermal_watch", json::Value::object())}));
    h.push_back(tool_msg("call_2", "thermal_watch", R"({"error":"no access"})", "error: no access", false));
    h.push_back(assistant_msg("I could not read temperatures."));
    return h;
}

// Writes `messages` to a new session file in `dir`; returns its path (empty on failure).
std::string write_session(const std::string& dir, const std::string& id, const std::vector<ag::Message>& messages,
                          const std::string& workspace = "/work/a") {
    std::string err;
    auto file = ag::SessionFile::create(dir, make_meta(id, workspace), &err);
    if (!file) {
        std::fprintf(stderr, "cannot create session: %s\n", err.c_str());
        return {};
    }
    for (const ag::Message& m : messages) {
        if (!file->write_message(m)) return {};
    }
    return file->path();
}

// A tool list that types the parameters of the XML-style call formats.
json::Value typed_tools() {
    const auto prop = [](const char* type) { return json::obj({{"type", type}}); };
    return json::arr({json::obj(
        {{"type", "function"},
         {"function", json::obj({{"name", "write_file"},
                                 {"parameters", json::obj({{"type", "object"},
                                                           {"properties", json::obj({{"path", prop("string")},
                                                                                     {"content", prop("string")},
                                                                                     {"mode", prop("integer")},
                                                                                     {"tags", prop("array")},
                                                                                     {"force", prop("boolean")}})}})}})}})});
}

}  // namespace

// ---- Muse Glimmer <atem:function_calls> ---------------------------------------------------------

TEST(atem_scalar_parameters) {
    const auto ext = ag::parse_inline_tool_calls(
        "I will read the file first.\n"
        "<atem:function_calls><atem:invoke name=\"read_file\">"
        "<atem:parameter name=\"path\">src/main.cpp</atem:parameter>"
        "<atem:parameter name=\"offset\">10</atem:parameter>"
        "<atem:parameter name=\"ratio\">0.25</atem:parameter>"
        "<atem:parameter name=\"replace_all\">true</atem:parameter>"
        "<atem:parameter name=\"nothing\">null</atem:parameter>"
        "<atem:parameter name=\"version\">007</atem:parameter>"
        "<atem:parameter name=\"empty\"/>"
        "</atem:invoke></atem:function_calls>",
        {});
    REQUIRE(ext.calls.size() == 1);
    const ag::ToolCall& c = ext.calls[0];
    CHECK(c.error.empty());
    CHECK_EQ(c.name, std::string("read_file"));
    CHECK(!c.id.empty());
    CHECK_EQ(ext.text, std::string("I will read the file first."));
    CHECK_EQ(c.arguments["path"].as_string(), std::string("src/main.cpp"));
    CHECK(c.arguments["offset"].is_int());
    CHECK_EQ(c.arguments["offset"].as_int(), 10);
    CHECK(c.arguments["ratio"].is_double());
    CHECK_NEAR(c.arguments["ratio"].as_double(), 0.25, 1e-12);
    CHECK(c.arguments["replace_all"].is_bool());
    CHECK(c.arguments["replace_all"].as_bool());
    CHECK(c.arguments["nothing"].is_null());
    CHECK(c.arguments.contains("nothing"));
    CHECK(c.arguments["version"].is_string());  // not a number that survives a round trip
    CHECK_EQ(c.arguments["version"].as_string(), std::string("007"));
    CHECK(c.arguments["empty"].is_string());
    CHECK(c.arguments["empty"].as_string().empty());
}

TEST(atem_multiline_string_values_stay_verbatim) {
    const auto ext = ag::parse_inline_tool_calls(
        "<atem:function_calls>\n"
        "<atem:invoke name=\"edit_file\">\n"
        "<atem:parameter name=\"path\">src/a.cpp</atem:parameter>\n"
        "<atem:parameter name=\"old_string\">int x = 1;\n  return x;</atem:parameter>\n"
        "<atem:parameter name=\"new_string\">int x = 2;\n\n  // keep   spacing\n\treturn x;</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>",
        {});
    REQUIRE(ext.calls.size() == 1);
    CHECK(ext.calls[0].error.empty());
    CHECK_EQ(ext.calls[0].arguments["path"].as_string(), std::string("src/a.cpp"));
    CHECK_EQ(ext.calls[0].arguments["old_string"].as_string(), std::string("int x = 1;\n  return x;"));
    CHECK_EQ(ext.calls[0].arguments["new_string"].as_string(), std::string("int x = 2;\n\n  // keep   spacing\n\treturn x;"));
    CHECK(ext.text.empty());

    // With a schema, a string parameter keeps text that looks like a number, JSON or a boolean.
    const auto typed = ag::parse_inline_tool_calls(
        "<atem:function_calls><atem:invoke name=\"write_file\">"
        "<atem:parameter name=\"path\">notes.json</atem:parameter>"
        "<atem:parameter name=\"content\">\n[1, 2, 3]\n</atem:parameter>"
        "<atem:parameter name=\"mode\">420</atem:parameter>"
        "<atem:parameter name=\"force\">yes</atem:parameter>"
        "</atem:invoke></atem:function_calls>",
        {}, typed_tools());
    REQUIRE(typed.calls.size() == 1);
    CHECK_EQ(typed.calls[0].arguments["content"].as_string(), std::string("\n[1, 2, 3]\n"));
    CHECK(typed.calls[0].arguments["mode"].is_int());
    CHECK_EQ(typed.calls[0].arguments["mode"].as_int(), 420);
    CHECK(typed.calls[0].arguments["force"].is_bool());
    CHECK(typed.calls[0].arguments["force"].as_bool());
    const auto number_text = ag::parse_inline_tool_calls(
        "<atem:function_calls><atem:invoke name=\"write_file\"><atem:parameter name=\"content\">42</atem:parameter>"
        "</atem:invoke></atem:function_calls>",
        {}, typed_tools());
    REQUIRE(number_text.calls.size() == 1);
    CHECK(number_text.calls[0].arguments["content"].is_string());
    CHECK_EQ(number_text.calls[0].arguments["content"].as_string(), std::string("42"));
}

TEST(atem_json_array_and_object_parameters) {
    const auto ext = ag::parse_inline_tool_calls(
        "<atem:function_calls><atem:invoke name=\"todo_list\">"
        "<atem:parameter name=\"action\">init</atem:parameter>"
        "<atem:parameter name=\"items\">[\"profile the frame\", \"fix the shader\", 3]</atem:parameter>"
        "<atem:parameter name=\"opts\">{\"deep\": true, \"depth\": 2, \"tags\": [\"a\", \"b\"],}</atem:parameter>"
        "<atem:parameter name=\"broken\">[1, 2</atem:parameter>"
        "</atem:invoke></atem:function_calls>",
        {});
    REQUIRE(ext.calls.size() == 1);
    const json::Value& a = ext.calls[0].arguments;
    CHECK_EQ(a["action"].as_string(), std::string("init"));
    REQUIRE(a["items"].is_array());
    CHECK_EQ(a["items"].size(), size_t(3));
    CHECK_EQ(a["items"][0].as_string(), std::string("profile the frame"));
    CHECK_EQ(a["items"][2].as_int(), 3);
    REQUIRE(a["opts"].is_object());  // trailing comma tolerated
    CHECK(a["opts"]["deep"].as_bool());
    CHECK_EQ(a["opts"]["depth"].as_int(), 2);
    CHECK_EQ(a["opts"]["tags"].size(), size_t(2));
    CHECK(a["broken"].is_string());  // unparseable JSON stays text; the tool reports the type mismatch

    // The real tool schemas type `items` as an array and `text` as a string.
    const tools::ToolRegistry reg = tools::build_default_registry();
    const auto from_schema = ag::parse_inline_tool_calls(
        "<atem:function_calls><atem:invoke name=\"todo_list\">"
        "<atem:parameter name=\"action\">start</atem:parameter>"
        "<atem:parameter name=\"id\">2</atem:parameter>"
        "<atem:parameter name=\"text\">42</atem:parameter>"
        "<atem:parameter name=\"items\">[\"x\"]</atem:parameter>"
        "</atem:invoke></atem:function_calls>",
        {}, reg.openai_tools());
    REQUIRE(from_schema.calls.size() == 1);
    CHECK(from_schema.calls[0].arguments["id"].is_int());
    CHECK(from_schema.calls[0].arguments["text"].is_string());
    CHECK(from_schema.calls[0].arguments["items"].is_array());
}

TEST(atem_xml_entities_are_decoded) {
    const auto ext = ag::parse_inline_tool_calls(
        "<atem:function_calls><atem:invoke name=\"shell_exec\">"
        "<atem:parameter name=\"command\">if [ $a -lt 3 ] &amp;&amp; echo &quot;ok&quot; &gt; /dev/null; then echo "
        "&apos;&lt;done&gt;&apos;; fi</atem:parameter>"
        "<atem:parameter name=\"cwd\">&#47;tmp&#x2F;x</atem:parameter>"
        "<atem:parameter name=\"content\">a &lt;/atem:parameter&gt; b &amp;amp; c</atem:parameter>"
        "</atem:invoke></atem:function_calls>",
        {});
    REQUIRE(ext.calls.size() == 1);
    const json::Value& a = ext.calls[0].arguments;
    CHECK(ext.calls[0].error.empty());
    CHECK_EQ(a["command"].as_string(), std::string("if [ $a -lt 3 ] && echo \"ok\" > /dev/null; then echo '<done>'; fi"));
    CHECK_EQ(a["cwd"].as_string(), std::string("/tmp/x"));
    // An escaped closing tag is text, and a decoded entity is not decoded a second time.
    CHECK_EQ(a["content"].as_string(), std::string("a </atem:parameter> b &amp; c"));
}

TEST(atem_multiple_calls_and_message_tokens) {
    const auto ext = ag::parse_inline_tool_calls(
        "Let me check both.\n"
        "<|start|>assistant to=commentary<|message|>"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"git_status\"></atem:invoke>\n"
        "<atem:invoke name=\"glob_files\"><atem:parameter name=\"pattern\">*.cpp</atem:parameter></atem:invoke>\n"
        "<atem:invoke name=\"git_diff\"/>\n"
        "</atem:function_calls><|eom|>",
        {});
    REQUIRE(ext.calls.size() == 3);
    CHECK_EQ(ext.calls[0].name, std::string("git_status"));
    CHECK(ext.calls[0].arguments.is_object());
    CHECK_EQ(ext.calls[1].name, std::string("glob_files"));
    CHECK_EQ(ext.calls[1].arguments["pattern"].as_string(), std::string("*.cpp"));
    CHECK_EQ(ext.calls[2].name, std::string("git_diff"));
    CHECK(ext.calls[2].error.empty());
    CHECK_EQ(ext.text, std::string("Let me check both."));  // header and end tokens do not leak into the answer
    CHECK(ext.calls[0].id.rfind("call_", 0) == 0);
    CHECK(ext.calls[0].id != ext.calls[1].id);

    // A reply that forgot the wrapper still yields its call; thinking is split off first.
    const auto bare = ag::parse_inline_tool_calls(
        "<think>look at the tree</think><atem:invoke name=\"glob_files\"><atem:parameter name=\"pattern\">*.h"
        "</atem:parameter></atem:invoke>",
        {});
    REQUIRE(bare.calls.size() == 1);
    CHECK_EQ(bare.reasoning, std::string("look at the tree"));
    CHECK_EQ(bare.calls[0].arguments["pattern"].as_string(), std::string("*.h"));
    CHECK(bare.text.empty());
}

TEST(atem_damaged_calls_report_errors) {
    const auto cut = ag::parse_inline_tool_calls(
        "<atem:function_calls><atem:invoke name=\"write_file\"><atem:parameter name=\"path\">a.txt</atem:parameter>"
        "<atem:parameter name=\"content\">half of a fi",
        {});
    REQUIRE(cut.calls.size() == 1);
    CHECK(!cut.calls[0].error.empty());
    CHECK(contains(cut.calls[0].error, "cut off"));

    const auto unnamed = ag::parse_inline_tool_calls(
        "<atem:function_calls><atem:invoke><atem:parameter name=\"a\">1</atem:parameter></atem:invoke></atem:function_calls>",
        {});
    REQUIRE(unnamed.calls.size() == 1);
    CHECK(!unnamed.calls[0].error.empty());

    const auto nameless_param = ag::parse_inline_tool_calls(
        "<atem:function_calls><atem:invoke name=\"x\"><atem:parameter>1</atem:parameter></atem:invoke></atem:function_calls>",
        {});
    REQUIRE(nameless_param.calls.size() == 1);
    CHECK(contains(nameless_param.calls[0].error, "without a name"));

    // Text that merely mentions the tag is not a call.
    const auto prose = ag::parse_inline_tool_calls("Muse writes calls inside atem function_calls tags.", {});
    CHECK(prose.calls.empty());
    CHECK(!ag::has_tool_call_markup("Muse writes calls inside atem function_calls tags."));
    CHECK(ag::has_tool_call_markup("x <atem:function_calls> y"));
    CHECK(ag::has_tool_call_markup("x <atem:invoke name=\"a\"/> y"));
}

TEST(atem_blocks_stay_out_of_the_visible_stream) {
    const std::string reply =
        "<think>Need the status.</think>Checking now.<atem:function_calls><atem:invoke name=\"git_status\">"
        "</atem:invoke></atem:function_calls> Done.";
    for (const size_t step : {size_t(1), size_t(2), size_t(5), size_t(64), reply.size()}) {
        std::string content, reasoning;
        ag::StreamFilter filter([&](std::string_view s) { content += s; }, [&](std::string_view s) { reasoning += s; });
        for (size_t i = 0; i < reply.size(); i += step) filter.feed(std::string_view(reply).substr(i, step));
        filter.finish();
        CHECK_EQ(content, std::string("Checking now. Done."));
        CHECK_EQ(reasoning, std::string("Need the status."));
    }
    // A closing tag whose opener the model left out is dropped too.
    std::string content;
    ag::StreamFilter stray([&](std::string_view s) { content += s; }, nullptr);
    stray.feed("Answer.</atem:function_calls>");
    stray.finish();
    CHECK_EQ(content, std::string("Answer."));
}

// ---- reasoning effort ----------------------------------------------------------------------------

TEST(reasoning_effort_setting_and_request_payload) {
    std::string v = "  XHigh ";
    CHECK(normalize_reasoning_effort(v));
    CHECK_EQ(v, std::string("xhigh"));
    v = "Low";
    CHECK(normalize_reasoning_effort(v));
    CHECK_EQ(v, std::string("low"));
    v = "";
    CHECK(normalize_reasoning_effort(v));
    v = "turbo";
    CHECK(!normalize_reasoning_effort(v));

    std::vector<ag::Message> msgs(1);
    msgs[0].content = "hi";
    LlmSettings s;
    s.provider = "local";
    s.model = "muse-glimmer-1.5";
    s.tool_mode = "native";
    s.reasoning_effort = "high";
    finalize_llm(s);
    const json::Value with = ag::LlmClient(s).build_request(msgs, json::Value::array(), true);
    CHECK_EQ(with["reasoning_effort"].as_string(), std::string("high"));
    s.reasoning_effort.clear();
    CHECK(!ag::LlmClient(s).build_request(msgs, json::Value::array(), true).contains("reasoning_effort"));

    // The Anthropic API has no such field.
    LlmSettings a;
    a.provider = "anthropic";
    a.model = "model-test";
    a.reasoning_effort = "high";
    finalize_llm(a);
    CHECK(!ag::LlmClient(a).build_request(msgs, json::Value::array(), false).contains("reasoning_effort"));
}

TEST(reasoning_effort_from_config_environment_and_flags) {
    Scratch dir("effort");
    const ScopedEnv no_env("SLEDGE_REASONING_EFFORT", "", true);
    dir.write("config.json", R"({"provider": "local", "reasoning_effort": "HIGH", "show_reasoning": false, "save_sessions": false})");
    ConfigOverrides ov;
    ov.config_path = dir.sub("config.json");
    Config cfg = load_config(ov);
    CHECK(cfg.warnings.empty());
    CHECK_EQ(cfg.llm.reasoning_effort, std::string("high"));
    CHECK(!cfg.show_thinking);  // the key was called show_reasoning before
    CHECK(!cfg.save_sessions);
    CHECK_EQ(config_json(cfg, true)["llm"]["reasoning_effort"].as_string(), std::string("high"));

    ov.reasoning_effort = "low";  // --reasoning-effort beats the file
    CHECK_EQ(load_config(ov).llm.reasoning_effort, std::string("low"));
    {
        const ScopedEnv env("SLEDGE_REASONING_EFFORT", "medium");
        ov.reasoning_effort.clear();
        CHECK_EQ(load_config(ov).llm.reasoning_effort, std::string("medium"));  // the environment beats the file
    }
    ov.reasoning_effort = "ludicrous";
    const Config bad = load_config(ov);
    CHECK(bad.llm.reasoning_effort.empty());
    REQUIRE(!bad.warnings.empty());
    CHECK(contains(bad.warnings[0], "reasoning_effort"));

    dir.write("profiles.json", R"({"profiles": {"deep": {"provider": "local", "reasoning_effort": "xhigh"},
                                             "typo": {"provider": "local", "reasoning_effort": "max"}}})");
    ConfigOverrides pov;
    pov.config_path = dir.sub("profiles.json");
    Config pc = load_config(pov);
    std::string err;
    REQUIRE(apply_profile(pc, "deep", &err));
    CHECK_EQ(pc.llm.reasoning_effort, std::string("xhigh"));
    CHECK(!apply_profile(pc, "typo", &err));
    CHECK(contains(err, "reasoning_effort"));
}

// ---- persistent sessions ---------------------------------------------------------------------------

TEST(session_jsonl_round_trip) {
    Scratch dir("session");
    const std::string sessions = dir.sub("sessions");
    std::string err;
    auto file = ag::SessionFile::create(sessions, make_meta("20261222-100000-aaaa"), &err);
    REQUIRE(file != nullptr);
    CHECK_EQ(file->path(), sessions + "/20261222-100000-aaaa.jsonl");
    const std::vector<ag::Message> original = sample_conversation();
    for (const ag::Message& m : original) CHECK(file->write_message(m));

    struct stat st {};
    REQUIRE(::stat(sessions.c_str(), &st) == 0);
    CHECK_EQ(static_cast<int>(st.st_mode & 0777), 0700);  // transcripts hold tool output
    REQUIRE(::stat(file->path().c_str(), &st) == 0);
    CHECK_EQ(static_cast<int>(st.st_mode & 0777), 0600);

    // One JSON object per line, header first.
    const auto raw = read_text_file(file->path(), 1u << 20);
    REQUIRE(raw.has_value());
    const auto lines = split_lines(*raw);
    REQUIRE(lines.size() == original.size() + 1);
    for (const std::string_view line : lines) CHECK(json::parse(line).has_value());
    CHECK_EQ((*json::parse(lines[0]))["type"].as_string(), std::string("session"));
    CHECK_EQ((*json::parse(lines[1]))["role"].as_string(), std::string("user"));

    auto loaded = ag::load_session(file->path(), &err);
    REQUIRE(loaded.has_value());
    CHECK_EQ(loaded->meta.id, std::string("20261222-100000-aaaa"));
    CHECK_EQ(loaded->meta.workspace, std::string("/work/a"));
    CHECK_EQ(loaded->meta.created, std::string("2026-12-22T10:00:00Z"));
    CHECK_EQ(loaded->skipped_lines, 0);
    REQUIRE(loaded->messages.size() == original.size());
    for (size_t i = 0; i < original.size(); ++i) {
        const ag::Message& a = original[i];
        const ag::Message& b = loaded->messages[i];
        CHECK_EQ(static_cast<int>(a.role), static_cast<int>(b.role));
        CHECK_EQ(a.content, b.content);
        CHECK_EQ(a.reasoning, b.reasoning);
        CHECK_EQ(a.tool_call_id, b.tool_call_id);
        CHECK_EQ(a.tool_name, b.tool_name);
        CHECK_EQ(a.summary, b.summary);
        CHECK_EQ(a.ok, b.ok);
        REQUIRE(a.tool_calls.size() == b.tool_calls.size());
        for (size_t k = 0; k < a.tool_calls.size(); ++k) {
            CHECK_EQ(a.tool_calls[k].id, b.tool_calls[k].id);
            CHECK_EQ(a.tool_calls[k].name, b.tool_calls[k].name);
            CHECK_EQ(a.tool_calls[k].arguments.dump(), b.tool_calls[k].arguments.dump());
        }
    }
    CHECK_EQ(loaded->messages[1].tool_calls[0].arguments["wait_sec"].as_int(), 5);
    CHECK(!loaded->messages[6].ok);

    const auto listed = ag::list_sessions(sessions);
    REQUIRE(listed.size() == 1);
    CHECK_EQ(listed[0].id, std::string("20261222-100000-aaaa"));
    CHECK_EQ(listed[0].turns, 2);
    CHECK_EQ(listed[0].messages, 8);
    CHECK_EQ(listed[0].tool_calls, 2);
    CHECK_EQ(listed[0].first_prompt, std::string("Why does it stutter? And is it hot?"));  // one line
    CHECK_EQ(listed[0].workspace, std::string("/work/a"));
    CHECK_EQ(listed[0].model, std::string("muse-glimmer-1.5"));
    CHECK(listed[0].updated_ms > 0);

    // Files that are not sessions are ignored.
    dir.write("sessions/notes.txt", "not a session");
    dir.write("sessions/stray.jsonl", "{\"type\":\"message\"}\n");
    CHECK_EQ(ag::list_sessions(sessions).size(), size_t(1));
    CHECK(ag::list_sessions(dir.sub("missing")).empty());
    std::string load_err;
    CHECK(!ag::load_session(sessions + "/stray.jsonl", &load_err).has_value());
    CHECK(contains(load_err, "not a Sledge session"));
    CHECK(!ag::load_session(sessions + "/absent.jsonl", &load_err).has_value());
}

TEST(session_undo_and_model_markers_replay) {
    Scratch dir("undo");
    std::string err;
    auto file = ag::SessionFile::create(dir.sub("s"), make_meta("20261222-100100-aaaa"), &err);
    REQUIRE(file != nullptr);
    CHECK(file->write_message(user_msg("first")));
    CHECK(file->write_message(assistant_msg("first answer")));
    CHECK(file->write_message(user_msg("second")));
    CHECK(file->write_message(assistant_msg("second answer")));
    CHECK(file->write_undo());

    auto loaded = ag::load_session(file->path(), &err);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->messages.size() == 2);
    CHECK_EQ(loaded->messages[1].content, std::string("first answer"));

    CHECK(file->write_model("openai", "gpt-test", "high"));
    loaded = ag::load_session(file->path(), &err);
    REQUIRE(loaded.has_value());
    CHECK_EQ(loaded->meta.provider, std::string("openai"));  // the last model change wins
    CHECK_EQ(loaded->meta.model, std::string("gpt-test"));
    auto listed = ag::list_sessions(dir.sub("s"));
    REQUIRE(listed.size() == 1);
    CHECK_EQ(listed[0].model, std::string("gpt-test"));
    CHECK_EQ(listed[0].turns, 1);
    CHECK_EQ(listed[0].messages, 2);
    CHECK_EQ(listed[0].first_prompt, std::string("first"));

    CHECK(file->write_undo());
    CHECK(file->write_undo());  // nothing left to undo: harmless
    loaded = ag::load_session(file->path(), &err);
    REQUIRE(loaded.has_value());
    CHECK(loaded->messages.empty());
    listed = ag::list_sessions(dir.sub("s"));
    REQUIRE(listed.size() == 1);
    CHECK_EQ(listed[0].turns, 0);
    CHECK(listed[0].first_prompt.empty());
}

TEST(session_survives_a_cut_off_last_line) {
    Scratch dir("cut");
    std::string err;
    auto file = ag::SessionFile::create(dir.sub("s"), make_meta("20261222-100200-aaaa"), &err);
    REQUIRE(file != nullptr);
    CHECK(file->write_message(user_msg("kept")));
    CHECK(file->write_message(assistant_msg("kept too")));
    const std::string path = file->path();
    file.reset();
    {
        std::ofstream out(path, std::ios::binary | std::ios::app);
        out << R"({"type":"message","role":"user","t":1,"content":"cut o)";  // a crash mid-append, no newline
    }
    auto loaded = ag::load_session(path, &err);
    REQUIRE(loaded.has_value());
    CHECK_EQ(loaded->messages.size(), size_t(2));
    CHECK_EQ(loaded->skipped_lines, 1);
    CHECK_EQ(ag::list_sessions(dir.sub("s"))[0].turns, 1);

    // Appending starts on a fresh line, so the next record is readable.
    auto again = ag::SessionFile::append_to(path, &err);
    REQUIRE(again != nullptr);
    CHECK(again->write_message(user_msg("after the crash")));
    loaded = ag::load_session(path, &err);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->messages.size() == 3);
    CHECK_EQ(loaded->messages[2].content, std::string("after the crash"));
    CHECK_EQ(ag::list_sessions(dir.sub("s"))[0].turns, 2);
    CHECK(!ag::SessionFile::append_to(dir.sub("s/none.jsonl"), &err));
    CHECK(!err.empty());

    // The same id is never overwritten.
    CHECK(!ag::SessionFile::create(dir.sub("s"), make_meta("20261222-100200-aaaa"), &err));
}

TEST(session_lookup_listing_and_formatting) {
    Scratch dir("lookup");
    const std::string sessions = dir.sub("sessions");
    const std::string a = write_session(sessions, "20261222-090000-aaaa", {user_msg("oldest prompt")}, "/work/a");
    const std::string b = write_session(sessions, "20261222-100000-aaab", {user_msg("middle prompt"), assistant_msg("ok")}, "/work/b");
    const std::string c = write_session(sessions, "20261222-110000-bbbb", {user_msg("newest prompt")}, "/work/a");
    REQUIRE(!a.empty());
    REQUIRE(!b.empty());
    REQUIRE(!c.empty());
    const auto age = [](const std::string& path, int minutes) {
        fs::last_write_time(path, fs::file_time_type::clock::now() - std::chrono::minutes(minutes));
    };
    age(a, 300);
    age(b, 200);
    age(c, 100);

    const auto list = ag::list_sessions(sessions);
    REQUIRE(list.size() == 3);
    CHECK_EQ(list[0].id, std::string("20261222-110000-bbbb"));  // newest first
    CHECK_EQ(list[1].id, std::string("20261222-100000-aaab"));
    CHECK_EQ(list[2].id, std::string("20261222-090000-aaaa"));

    std::string err;
    CHECK_EQ(ag::find_session(sessions, "20261222-090000-aaaa", &err).value_or(""), a);  // exact id
    CHECK_EQ(ag::find_session(sessions, "20261222-0900", &err).value_or(""), a);          // unique prefix
    CHECK_EQ(ag::find_session(sessions, "  20261222-1100  ", &err).value_or(""), c);      // trimmed
    CHECK_EQ(ag::find_session(sessions, b, &err).value_or(""), b);                         // a path
    CHECK(!ag::find_session(sessions, "20261222-", &err).has_value());                     // ambiguous
    CHECK(contains(err, "several"));
    CHECK(!ag::find_session(sessions, "nope", &err).has_value());
    CHECK(contains(err, "no session"));
    CHECK(!ag::find_session(sessions, dir.sub("missing.jsonl"), &err).has_value());
    CHECK(contains(err, "no such session file"));
    CHECK(!ag::find_session(sessions, "", &err).has_value());

    bool other = true;
    auto latest = ag::latest_session(list, "/work/b", &other);
    REQUIRE(latest.has_value());
    CHECK_EQ(latest->id, std::string("20261222-100000-aaab"));
    CHECK(!other);
    latest = ag::latest_session(list, "/work/a", &other);  // the newest of that workspace, not of all
    REQUIRE(latest.has_value());
    CHECK_EQ(latest->id, std::string("20261222-110000-bbbb"));
    latest = ag::latest_session(list, "/work/elsewhere", &other);
    REQUIRE(latest.has_value());
    CHECK_EQ(latest->id, std::string("20261222-110000-bbbb"));
    CHECK(other);  // fell back to another workspace's session
    CHECK(!ag::latest_session({}, "/work/a", &other).has_value());

    const std::string table = ag::format_session_list(list, "20261222-100000-aaab");
    CHECK(contains(table, "ID"));
    CHECK(contains(table, "FIRST PROMPT"));
    CHECK(contains(table, "newest prompt"));
    CHECK(contains(table, "muse-glimmer-1.5"));
    size_t marked = 0;
    for (const std::string_view line : split_lines(table)) {
        if (!line.empty() && line[0] == '*') {
            ++marked;
            CHECK(contains(std::string(line), "20261222-100000-aaab"));
        }
    }
    CHECK_EQ(marked, size_t(1));
    CHECK_EQ(ag::format_session_list({}, ""), std::string("no saved sessions\n"));

    const json::Value j = ag::session_json(list[1]);
    CHECK_EQ(j["id"].as_string(), std::string("20261222-100000-aaab"));
    CHECK_EQ(j["turns"].as_int(), 1);
    CHECK_EQ(j["messages"].as_int(), 2);
    CHECK_EQ(j["first_prompt"].as_string(), std::string("middle prompt"));
    CHECK_EQ(j["workspace"].as_string(), std::string("/work/b"));
    CHECK(j["updated"].as_string().size() >= 19);  // ISO 8601
}

TEST(session_ids_and_default_directory) {
    const std::string id = ag::new_session_id();
    CHECK(id.size() >= 20);
    CHECK_EQ(id[id.size() - 5], '-');

    Scratch home("home");
    {
        const ScopedEnv xdg("XDG_DATA_HOME", "/tmp/xdg-data-test");
        CHECK_EQ(ag::default_sessions_dir(), std::string("/tmp/xdg-data-test/sledge/sessions"));
    }
    {
        const ScopedEnv xdg("XDG_DATA_HOME", "", true);
        const ScopedEnv h("HOME", home.str());
        CHECK_EQ(ag::default_sessions_dir(), home.str() + "/.sledge/sessions");
    }
}

TEST(session_markdown_export_and_serialization) {
    const std::vector<ag::Message> conversation = [] {
        std::vector<ag::Message> h = sample_conversation();
        h.push_back(user_msg("show the log"));
        h.push_back(tool_msg("call_3", "shell_exec", "output with ``` fences ```\nsecond line", "exit 0"));
        return h;
    }();
    tools::TodoList todos;
    todos.apply(*json::parse(R"({"action":"init","items":["profile","fix"]})"));
    todos.apply(*json::parse(R"({"action":"done","id":1})"));
    todos.apply(*json::parse(R"({"action":"start","id":2})"));

    const std::string md = ag::export_markdown(make_meta("20261222-100000-aaaa"), conversation, todos.to_json());
    CHECK(md.find("# Sledge session 20261222-100000-aaaa") == 0);
    CHECK(contains(md, "- Model: local:muse-glimmer-1.5"));
    CHECK(contains(md, "- Workspace: `/work/a`"));
    CHECK(contains(md, "## User\n\nWhy does it stutter?\nAnd is it hot?"));
    CHECK(contains(md, "<summary>Thinking</summary>"));
    CHECK(contains(md, "Check frame stats first."));
    CHECK(contains(md, "- Tool call `frame_stats` `{\"package\":\"com.x\",\"wait_sec\":5}`"));
    CHECK(contains(md, "> Result from `frame_stats`: 58.2 fps"));
    CHECK(contains(md, "> Error from `thermal_watch`: error: no access"));
    CHECK(contains(md, "````"));  // the output holds a ``` run, so its fence is longer
    CHECK(contains(md, "## Todo"));
    CHECK(contains(md, "- [x] 1. profile"));
    CHECK(contains(md, "- [ ] 2. fix (in progress)"));
    CHECK(!contains(ag::export_markdown(make_meta("x"), conversation), "## Todo"));

    // serialize_session writes the format the loader reads back.
    Scratch dir("serialize");
    std::vector<ag::Message> with_system = conversation;
    ag::Message sys;
    sys.role = ag::Role::System;
    sys.content = "system prompt";
    with_system.insert(with_system.begin(), sys);
    const std::string text = ag::serialize_session(make_meta("20261222-100000-aaaa"), with_system);
    CHECK(!contains(text, "system prompt"));  // rebuilt on resume, never stored
    dir.write("copy.jsonl", text);
    std::string err;
    auto loaded = ag::load_session(dir.sub("copy.jsonl"), &err);
    REQUIRE(loaded.has_value());
    CHECK_EQ(loaded->messages.size(), conversation.size());
    CHECK_EQ(loaded->meta.id, std::string("20261222-100000-aaaa"));
    CHECK_EQ(loaded->messages[1].reasoning, std::string("Check frame stats first."));
}

TEST(pop_last_exchange_removes_the_last_prompt_and_what_followed) {
    std::vector<ag::Message> h = sample_conversation();
    std::string prompt;
    CHECK_EQ(ag::pop_last_exchange(h, &prompt), size_t(4));
    CHECK_EQ(prompt, std::string("check thermals"));
    CHECK_EQ(h.size(), size_t(4));
    CHECK_EQ(ag::pop_last_exchange(h, &prompt), size_t(4));
    CHECK_EQ(prompt, std::string("Why does it stutter?\nAnd is it hot?"));
    CHECK(h.empty());
    CHECK_EQ(ag::pop_last_exchange(h, &prompt), size_t(0));
    std::vector<ag::Message> no_prompt = {assistant_msg("stray")};
    CHECK_EQ(ag::pop_last_exchange(no_prompt), size_t(0));
    CHECK_EQ(no_prompt.size(), size_t(1));
}

// ---- project context (AGENTS.md / SLEDGE.md) ---------------------------------------------------------

TEST(project_context_is_discovered_and_injected) {
    Scratch ws("ctx-ws"), home("ctx-home");
    ws.write("AGENTS.md", "  Always build with ninja.\n\nNever touch third_party/.  \n");
    ws.write("SLEDGE.md", "Thor target: SM8550.\n");
    home.write(".sledge/AGENTS.md", "Prefer short answers.\n");

    const ag::ProjectContext ctx = ag::load_project_context(ws.str(), home.str());
    REQUIRE(ctx.files.size() == 3);
    CHECK(ctx.omitted.empty());
    CHECK_EQ(ctx.files[0].label, std::string("~/.sledge/AGENTS.md"));  // global first: the workspace has the last word
    CHECK(ctx.files[0].global);
    CHECK_EQ(ctx.files[0].text, std::string("Prefer short answers."));
    CHECK_EQ(ctx.files[1].label, std::string("AGENTS.md"));
    CHECK(!ctx.files[1].global);
    CHECK_EQ(ctx.files[1].text, std::string("Always build with ninja.\n\nNever touch third_party/."));
    CHECK(!ctx.files[1].truncated);
    CHECK_EQ(ctx.files[2].label, std::string("SLEDGE.md"));
    CHECK_EQ(ctx.files[2].path, ws.sub("SLEDGE.md"));

    ag::PromptContext pc{"AYN Thor, SM8550", "the shell user", ws.str(), "", ctx, {}};
    const std::string prompt = ag::build_system_prompt(pc);
    CHECK(contains(prompt, "# Project context"));
    CHECK(contains(prompt, "## AGENTS.md (workspace)"));
    CHECK(contains(prompt, "## ~/.sledge/AGENTS.md (global)"));
    CHECK(contains(prompt, "Never touch third_party/."));
    CHECK(prompt.find("Prefer short answers.") < prompt.find("Always build with ninja."));

    pc.project = ag::ProjectContext();
    CHECK(!contains(ag::build_system_prompt(pc), "# Project context"));
    CHECK(contains(ag::build_system_prompt(pc), "glob_files"));
    CHECK(contains(ag::build_system_prompt(pc), "todo_list"));
}

TEST(project_context_is_capped_at_16_kib) {
    Scratch ws("cap-ws"), home("cap-home");
    std::string big;
    for (int i = 0; i < 2000; ++i) big += "rule " + std::to_string(i) + " of the project\n";
    REQUIRE(big.size() > 2 * ag::kProjectContextBytes);
    ws.write("AGENTS.md", big);
    ws.write("SLEDGE.md", std::string(2000, 'x') + "\n");
    home.write(".sledge/AGENTS.md", std::string(1000, 'y') + "\n");

    const ag::ProjectContext ctx = ag::load_project_context(ws.str(), home.str());
    REQUIRE(ctx.files.size() == 1);  // the workspace file took the budget
    const ag::ContextFile& f = ctx.files[0];
    CHECK_EQ(f.label, std::string("AGENTS.md"));
    CHECK(f.truncated);
    CHECK_EQ(f.bytes, big.size());
    CHECK(f.text.size() <= ag::kProjectContextBytes);
    CHECK(contains(f.text, "AGENTS.md is"));
    CHECK(contains(f.text, "only the first"));
    const size_t note = f.text.find("\n[... AGENTS.md is");
    REQUIRE(note != std::string::npos);
    CHECK(f.text.substr(0, note).size() > ag::kProjectContextBytes / 2);
    const std::string body = f.text.substr(0, note);
    CHECK(body.size() >= 12 && body.compare(body.size() - 3, 3, " of") != 0);  // cut at a line end, not mid-line
    CHECK(body.find(" of the project", body.size() - 20) != std::string::npos);
    REQUIRE(ctx.omitted.size() == 2);
    CHECK_EQ(ctx.omitted[0], std::string("SLEDGE.md"));
    CHECK_EQ(ctx.omitted[1], std::string("~/.sledge/AGENTS.md"));
    size_t total = 0;
    for (const ag::ContextFile& cf : ctx.files) total += cf.text.size();
    CHECK(total <= ag::kProjectContextBytes);

    // Two small files that fit together are both loaded.
    Scratch ws2("cap-ws2"), home2("cap-home2");
    ws2.write("AGENTS.md", std::string(8000, 'a') + "\n");
    home2.write(".sledge/AGENTS.md", std::string(6000, 'g') + "\n");
    const ag::ProjectContext both = ag::load_project_context(ws2.str(), home2.str());
    CHECK_EQ(both.files.size(), size_t(2));
    CHECK(both.omitted.empty());
}

TEST(project_context_edge_cases) {
    Scratch empty("edge-empty"), home("edge-home");
    CHECK(ag::load_project_context(empty.str(), home.str()).empty());

    Scratch blank("edge-blank");
    blank.write("AGENTS.md", "  \n\n\t\n");
    CHECK(ag::load_project_context(blank.str(), home.str()).empty());

    Scratch dir_named("edge-dir");
    fs::create_directories(fs::path(dir_named.str()) / "AGENTS.md");
    CHECK(ag::load_project_context(dir_named.str(), home.str()).empty());

    // The same file under two names is loaded once.
    Scratch linked("edge-link");
    linked.write("AGENTS.md", "rules\n");
    fs::create_symlink("AGENTS.md", fs::path(linked.str()) / "SLEDGE.md");
    const ag::ProjectContext ctx = ag::load_project_context(linked.str(), home.str());
    REQUIRE(ctx.files.size() == 1);
    CHECK_EQ(ctx.files[0].label, std::string("AGENTS.md"));

    // Bytes that are not UTF-8 do not break the request that carries them.
    Scratch binary("edge-bin");
    binary.write("AGENTS.md", std::string("caf\xC3\xA9 and a stray \xFF byte\n"));
    const ag::ProjectContext sanitized = ag::load_project_context(binary.str(), home.str());
    REQUIRE(sanitized.files.size() == 1);
    CHECK(json::parse(json::Value(sanitized.files[0].text).dump()).has_value());
    CHECK(contains(sanitized.files[0].text, "caf\xC3\xA9"));
}

TEST(agent_system_prompt_carries_project_context) {
    Scratch ws("agent-ctx"), home("agent-home");
    const ScopedEnv h("HOME", home.str());
    ws.write("AGENTS.md", "Use tabs for indentation.\n");
    home.write(".sledge/AGENTS.md", "Answer in one paragraph.\n");
    AgentRig rig(ws.str());
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    REQUIRE(agent.project_context().files.size() == 2);
    const std::string prompt = agent.system_prompt();
    CHECK(contains(prompt, "Use tabs for indentation."));
    CHECK(contains(prompt, "Answer in one paragraph."));
    CHECK(contains(prompt, rig.workspace.root()));  // the workspace line
}

// ---- glob_files, read_file ranges, git ------------------------------------------------------------------

TEST(glob_files_patterns_and_ordering) {
    Scratch root("glob");
    root.write("src/main.cpp", "a", 5);
    root.write("src/util/helper.cpp", "b", 1);  // newest
    root.write("src/shaders/a.glsl", "c", 30);
    root.write("src/shaders/deep/b.glsl", "d", 10);
    root.write("include/x.hpp", "e", 20);
    root.write("README.md", "f", 40);
    for (const char* skipped : {"build/skip.cpp", "build-host/skip.cpp", "build-android/sub/skip.cpp", ".git/hooks/skip.cpp",
                                "node_modules/pkg/skip.cpp", ".cxx/skip.cpp"}) {
        root.write(skipped, "x", 0);
    }
    const tools::Workspace ws(root.str());
    const auto names = [](const json::Value& r) {
        std::vector<std::string> out;
        for (const json::Value& f : r["files"].as_array()) out.push_back(f.as_string());
        return out;
    };
    using Names = std::vector<std::string>;

    json::Value r = ws.glob_files("*.cpp", ".", 0);
    CHECK(!r.contains("error"));
    CHECK(names(r) == (Names{"src/util/helper.cpp", "src/main.cpp"}));  // any depth, newest first, build dirs skipped
    CHECK_EQ(r["count"].as_int(), 2);
    CHECK_EQ(r["total_matches"].as_int(), 2);
    CHECK(!r.contains("truncated"));

    CHECK(names(ws.glob_files("src/**/*.glsl", ".", 0)) == (Names{"src/shaders/deep/b.glsl", "src/shaders/a.glsl"}));
    CHECK(names(ws.glob_files("src/*.cpp", ".", 0)) == (Names{"src/main.cpp"}));  // '*' does not cross directories
    CHECK(names(ws.glob_files("**/*.{cpp,hpp}", ".", 0)) == (Names{"src/util/helper.cpp", "src/main.cpp", "include/x.hpp"}));
    CHECK(names(ws.glob_files("*.md", ".", 0)) == (Names{"README.md"}));
    CHECK(names(ws.glob_files("src/shaders/", ".", 0)) == (Names{"src/shaders/deep/b.glsl", "src/shaders/a.glsl"}));
    CHECK(names(ws.glob_files("./src/main.cpp", ".", 0)) == (Names{"src/main.cpp"}));
    CHECK(names(ws.glob_files(ws.root() + "/src/main.cpp", ".", 0)) == (Names{"src/main.cpp"}));  // absolute, below the root
    CHECK(names(ws.glob_files("h?lper.c[p]p", ".", 0)) == (Names{"src/util/helper.cpp"}));
    CHECK(names(ws.glob_files("*.glsl", "src/shaders", 0)) ==
          (Names{"src/shaders/deep/b.glsl", "src/shaders/a.glsl"}));  // shown relative to the workspace

    r = ws.glob_files("*.cpp", ".", 1);
    CHECK_EQ(r["count"].as_int(), 1);
    CHECK_EQ(r["total_matches"].as_int(), 2);
    CHECK(r["truncated"].as_bool());
    CHECK(names(r) == (Names{"src/util/helper.cpp"}));

    r = ws.glob_files("*.rs", ".", 0);
    CHECK(names(r).empty());
    CHECK(contains(r["note"].as_string(), "no file matches"));

    CHECK(ws.glob_files("", ".", 0).contains("error"));
    CHECK(ws.glob_files("*.cpp", "README.md", 0).contains("error"));  // not a directory
    CHECK(ws.glob_files("*.cpp", "no-such-dir", 0).contains("error"));
    CHECK(ws.glob_files("/etc/*", ".", 0).contains("error"));  // an absolute pattern must stay below the search path
}

TEST(glob_files_through_the_registry) {
    Scratch root("globreg");
    root.write("a.cpp", "x", 2);
    root.write("b.cpp", "y", 1);
    const tools::ToolRegistry reg = tools::build_default_registry();
    REQUIRE(reg.find("glob_files") != nullptr);
    const DeviceShell shell;
    const tools::Workspace ws(root.str());
    tools::ToolEnv env{shell, ws};
    tools::ToolResult r = reg.call("glob_files", *json::parse(R"({"pattern":"*.cpp"})"), env);
    CHECK(r.ok);
    CHECK_EQ(r.summary, std::string("2 file(s)"));
    CHECK_EQ(r.data["files"][0].as_string(), std::string("b.cpp"));
    r = reg.call("glob_files", *json::parse(R"({"pattern":"*.cpp","max_results":"1"})"), env);  // loosely typed numbers
    CHECK(r.ok);
    CHECK_EQ(r.summary, std::string("2 file(s) (list truncated)"));
    r = reg.call("glob_files", json::Value::object(), env);
    CHECK(!r.ok);  // `pattern` is required
    CHECK(reg.approval_reason("glob_files", *json::parse(R"({"pattern":"*"})")).empty());  // read-only: no approval
    CHECK(reg.approval_reason("todo_list", *json::parse(R"({"action":"view"})")).empty());
    CHECK(reg.approval_reason("git_status", json::Value::object()).empty());
    CHECK(reg.approval_reason("git_diff", json::Value::object()).empty());
}

TEST(read_file_offset_and_limit) {
    Scratch root("read");
    std::string text;
    for (int i = 1; i <= 10; ++i) text += "line " + std::to_string(i) + "\n";
    root.write("f.txt", text);
    const tools::Workspace ws(root.str());

    json::Value r = ws.read_file("f.txt", 3, 2);
    CHECK_EQ(r["total_lines"].as_int(), 10);
    CHECK_EQ(r["start_line"].as_int(), 3);
    CHECK_EQ(r["end_line"].as_int(), 4);
    CHECK_EQ(r["content"].as_string(), std::string("     3\tline 3\n     4\tline 4\n"));
    CHECK_EQ(r["next_offset"].as_int(), 5);  // pass it as `offset` to continue

    r = ws.read_file("f.txt", 5, 400);
    CHECK_EQ(r["end_line"].as_int(), 10);
    CHECK(!r.contains("next_offset"));

    r = ws.read_file("f.txt", -3, 400);  // the last three lines
    CHECK_EQ(r["start_line"].as_int(), 8);
    CHECK_EQ(r["end_line"].as_int(), 10);
    CHECK_EQ(r["content"].as_string(), std::string("     8\tline 8\n     9\tline 9\n    10\tline 10\n"));

    r = ws.read_file("f.txt", 0, 0);  // defaults: from the top, up to 400 lines
    CHECK_EQ(r["start_line"].as_int(), 1);
    CHECK_EQ(r["end_line"].as_int(), 10);

    r = ws.read_file("f.txt", 50, 5);
    CHECK(contains(r["note"].as_string(), "past the end"));

    const tools::ToolRegistry reg = tools::build_default_registry();
    const DeviceShell shell;
    tools::ToolEnv env{shell, ws};
    const tools::ToolResult via = reg.call("read_file", *json::parse(R"({"path":"f.txt","offset":4,"limit":"2"})"), env);
    CHECK(via.ok);
    CHECK(contains(via.summary, "lines 4-5 of 10"));
    const tools::ToolSpec* spec = reg.find("read_file");
    REQUIRE(spec != nullptr);
    CHECK(spec->parameters["properties"].contains("offset"));
    CHECK(spec->parameters["properties"].contains("limit"));
}

TEST(git_status_parser) {
    const json::Value s = tools::parse_git_status(
        "## main...origin/main [ahead 2, behind 1]\n"
        " M src/a.cpp\n"
        "A  src/b.cpp\n"
        "AM src/c.cpp\n"
        "?? notes.txt\n"
        "UU conflict.cpp\n");
    CHECK_EQ(s["branch"].as_string(), std::string("main"));
    CHECK_EQ(s["upstream"].as_string(), std::string("origin/main"));
    CHECK_EQ(s["ahead"].as_int(), 2);
    CHECK_EQ(s["behind"].as_int(), 1);
    CHECK_EQ(s["staged"].as_int(), 2);
    CHECK_EQ(s["unstaged"].as_int(), 2);
    CHECK_EQ(s["untracked"].as_int(), 1);
    CHECK_EQ(s["conflicted"].as_int(), 1);
    CHECK(!s["clean"].as_bool());
    CHECK_EQ(s["files"].size(), size_t(5));
    CHECK_EQ(s["files"][3].as_string(), std::string("?? notes.txt"));

    const json::Value fresh = tools::parse_git_status("## No commits yet on main\n?? a.txt\n");
    CHECK_EQ(fresh["branch"].as_string(), std::string("main"));
    CHECK_EQ(fresh["untracked"].as_int(), 1);
    const json::Value clean = tools::parse_git_status("## main\n");
    CHECK(clean["clean"].as_bool());
    CHECK(!clean.contains("upstream"));
    CHECK_EQ(tools::parse_git_status("## HEAD (no branch)\n")["branch"].as_string(), std::string("HEAD (no branch)"));
}

TEST(git_tools_in_a_real_repository) {
    if (which("git").empty()) return;  // nothing to run the tools against
    Scratch root("git");
    const ScopedEnv ceiling("GIT_CEILING_DIRECTORIES", fs::path(root.str()).parent_path().string());
    const auto git = [&](std::vector<std::string> args) {
        std::vector<std::string> argv = {"git", "-C", root.str(), "-c", "user.name=Test", "-c", "user.email=test@example.com",
                                         "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main"};
        argv.insert(argv.end(), args.begin(), args.end());
        proc::Options o;
        o.timeout_ms = 20000;
        return proc::run(argv, o).ok();
    };
    const tools::Workspace ws(root.str());

    CHECK(tools::git_status(ws, nullptr).contains("error"));  // not a repository yet
    REQUIRE(git({"init", "-q"}));
    root.write("a.txt", "old\nkeep\n");
    REQUIRE(git({"add", "a.txt"}));
    REQUIRE(git({"commit", "-q", "-m", "initial"}));

    json::Value s = tools::git_status(ws, nullptr);
    CHECK(!s.contains("error"));
    CHECK_EQ(s["branch"].as_string(), std::string("main"));
    CHECK(s["clean"].as_bool());

    root.write("a.txt", "new\nkeep\n");
    root.write("b.txt", "fresh\n");
    s = tools::git_status(ws, nullptr);
    CHECK(!s["clean"].as_bool());
    CHECK_EQ(s["unstaged"].as_int(), 1);
    CHECK_EQ(s["untracked"].as_int(), 1);
    CHECK_EQ(s["staged"].as_int(), 0);

    tools::GitDiffOptions opt;
    json::Value d = tools::git_diff(ws, opt);
    CHECK(!d.contains("error"));
    CHECK(!d["empty"].as_bool());
    CHECK(contains(d["diff"].as_string(), "-old"));
    CHECK(contains(d["diff"].as_string(), "+new"));
    CHECK(!contains(d["diff"].as_string(), "fresh"));  // untracked files are not part of the diff

    opt.stat = true;
    CHECK(contains(tools::git_diff(ws, opt)["diff"].as_string(), "a.txt"));
    opt.stat = false;
    opt.path = "b.txt";
    CHECK(tools::git_diff(ws, opt)["empty"].as_bool());
    opt.path.clear();

    REQUIRE(git({"add", "a.txt"}));
    CHECK(tools::git_diff(ws, opt)["empty"].as_bool());  // everything unstaged is now staged
    opt.staged = true;
    CHECK(contains(tools::git_diff(ws, opt)["diff"].as_string(), "+new"));
    opt.staged = false;
    opt.revision = "HEAD";
    CHECK(contains(tools::git_diff(ws, opt)["diff"].as_string(), "+new"));
    opt.revision = "--output=/tmp/should-not-exist";
    CHECK(tools::git_diff(ws, opt).contains("error"));  // an option smuggled in as a revision
    opt.revision = "no-such-revision";
    CHECK(tools::git_diff(ws, opt).contains("error"));

    const tools::ToolRegistry reg = tools::build_default_registry();
    const DeviceShell shell;
    tools::ToolEnv env{shell, ws};
    const tools::ToolResult st = reg.call("git_status", json::Value::object(), env);
    CHECK(st.ok);
    CHECK(contains(st.summary, "main:"));
    CHECK(contains(st.summary, "1 staged"));
}

// ---- todo_list -----------------------------------------------------------------------------------------

TEST(todo_list_state_transitions) {
    tools::TodoList todos;
    CHECK(todos.empty());
    const auto call = [&](const char* json_text) { return todos.apply(*json::parse(json_text)); };

    json::Value r = call(R"({"action":"view"})");
    CHECK(!r.contains("error"));
    CHECK_EQ(r["total"].as_int(), 0);
    r = call(R"({"action":"start","id":1})");
    CHECK(contains(r["error"].as_string(), "init"));  // there is no list yet

    r = call(R"({"action":"init","items":["Profile the frame time","- [ ] 2. Fix the shader","Re-measure"]})");
    CHECK(!r.contains("error"));
    CHECK_EQ(r["total"].as_int(), 3);
    CHECK_EQ(r["done"].as_int(), 0);
    CHECK_EQ(r["action"].as_string(), std::string("init"));
    CHECK_EQ(r["items"][1]["text"].as_string(), std::string("Fix the shader"));  // list markers are stripped
    CHECK_EQ(r["items"][1]["id"].as_int(), 2);
    for (const json::Value& it : r["items"].as_array()) CHECK_EQ(it["status"].as_string(), std::string("pending"));
    CHECK_EQ(todos.total(), size_t(3));

    r = call(R"({"action":"start","id":1})");
    CHECK_EQ(r["items"][0]["status"].as_string(), std::string("in_progress"));
    r = call(R"({"action":"start","text":"SHADER"})");  // by name: case-insensitive, partial
    CHECK_EQ(r["items"][1]["status"].as_string(), std::string("in_progress"));

    r = call(R"({"action":"done","id":"1"})");  // an id given as a string
    CHECK_EQ(r["items"][0]["status"].as_string(), std::string("done"));
    CHECK_EQ(r["done"].as_int(), 1);
    CHECK_EQ(r["next"]["id"].as_int(), 2);  // the first task that is not finished
    CHECK(!r.contains("all_done"));

    r = call(R"({"action":"add","text":"  Write\nthe   report "})");
    CHECK_EQ(r["total"].as_int(), 4);
    CHECK_EQ(r["items"][3]["id"].as_int(), 4);
    CHECK_EQ(r["items"][3]["text"].as_string(), std::string("Write the report"));  // one line, spaces collapsed
    CHECK_EQ(r["items"][3]["status"].as_string(), std::string("pending"));

    // Mistakes are reported and leave the list as it was.
    const std::string before = todos.to_json().dump();
    CHECK(contains(call(R"({"action":"done","id":9})")["error"].as_string(), "no task 9"));
    CHECK(contains(call(R"({"action":"done"})")["error"].as_string(), "name the task"));
    CHECK(contains(call(R"({"action":"done","text":"zebra"})")["error"].as_string(), "no task matches"));
    CHECK(contains(call(R"({"action":"explode"})")["error"].as_string(), "unknown action"));
    CHECK(contains(call(R"({"action":"init"})")["error"].as_string(), "items"));
    CHECK(contains(call(R"({"action":"add"})")["error"].as_string(), "text"));
    CHECK_EQ(todos.to_json().dump(), before);

    call(R"({"action":"add","text":"Fix the logging"})");
    CHECK(contains(call(R"({"action":"start","text":"fix"})")["error"].as_string(), "several"));  // "Fix the shader" and "Fix the logging"

    call(R"({"action":"done","id":2})");
    call(R"({"action":"done","id":3})");
    call(R"({"action":"done","id":4})");
    r = call(R"({"action":"done","id":5})");
    CHECK_EQ(r["done"].as_int(), 5);
    CHECK(r["all_done"].as_bool());
    CHECK(!r.contains("next"));
    CHECK_EQ(todos.done(), size_t(5));

    // init starts over, ids included; a long plan is refused.
    r = call(R"({"action":"init","items":"first\nsecond"})");  // one task per line
    CHECK_EQ(r["total"].as_int(), 2);
    CHECK_EQ(r["items"][0]["id"].as_int(), 1);
    CHECK_EQ(todos.done(), size_t(0));
    json::Value many = json::Value::array();
    for (int i = 0; i < 51; ++i) many.push_back("task " + std::to_string(i));
    CHECK(contains(todos.apply(json::obj({{"action", "init"}, {"items", many}}))["error"].as_string(), "at most"));
    CHECK_EQ(todos.total(), size_t(2));

    todos.clear();
    CHECK(todos.empty());
    CHECK_EQ(call(R"({"action":"init","items":["again"]})")["items"][0]["id"].as_int(), 1);
}

TEST(todo_list_round_trips_and_renders) {
    tools::TodoList a;
    a.apply(*json::parse(R"({"action":"init","items":["one","two","three"]})"));
    a.apply(*json::parse(R"({"action":"done","id":1})"));
    a.apply(*json::parse(R"({"action":"start","id":3})"));

    tools::TodoList b;
    REQUIRE(b.from_json(a.to_json()));
    CHECK_EQ(b.to_json().dump(), a.to_json().dump());
    CHECK_EQ(b.done(), size_t(1));
    CHECK_EQ(b.apply(*json::parse(R"({"action":"add","text":"four"})"))["items"][3]["id"].as_int(), 4);  // ids keep counting

    tools::TodoList untouched = a;
    CHECK(!untouched.from_json(*json::parse(R"({"items":"not a list"})")));
    CHECK(!untouched.from_json(*json::parse(R"({"items":[{"id":1}]})")));
    CHECK_EQ(untouched.to_json().dump(), a.to_json().dump());

    const std::string md = tools::todos_markdown(a.to_json());
    CHECK_EQ(md, std::string("- [x] 1. one\n- [ ] 2. two\n- [ ] 3. three (in progress)\n"));
    const std::string term = tools::format_todos(a.to_json());
    CHECK(contains(term, "todo 1/3"));
    CHECK(contains(term, "[x] 1. one"));
    CHECK(contains(term, "[>] 3. three"));

    // Through the registry: the list lives in the conversation, and the summary names the task in flight.
    const tools::ToolRegistry reg = tools::build_default_registry();
    const DeviceShell shell;
    Scratch root("todo-reg");
    const tools::Workspace ws(root.str());
    tools::ToolEnv without{shell, ws};
    const tools::ToolResult nolist = reg.call("todo_list", *json::parse(R"({"action":"view"})"), without);
    CHECK(!nolist.ok);
    CHECK(contains(nolist.summary, "agent conversation"));

    tools::TodoList live;
    tools::ToolEnv env{shell, ws, nullptr, &live};
    tools::ToolResult t = reg.call("todo_list", *json::parse(R"({"action":"init","items":"[\"alpha\", \"beta\"]"})"), env);
    CHECK(t.ok);  // a JSON array sent as a string is coerced
    CHECK_EQ(live.total(), size_t(2));
    t = reg.call("todo_list", *json::parse(R"({"action":"start","id":2})"), env);
    CHECK_EQ(t.summary, std::string("0/2 done, working on: beta"));
    t = reg.call("todo_list", *json::parse(R"({"action":"done","id":2})"), env);
    CHECK_EQ(t.summary, std::string("1/2 done"));
    t = reg.call("todo_list", *json::parse(R"({"action":"done","id":7})"), env);
    CHECK(!t.ok);
    CHECK(contains(t.summary, "no task 7"));
    t = reg.call("todo_list", *json::parse(R"({"action":"bogus"})"), env);
    CHECK(!t.ok);
}

// ---- /compact, /undo and resuming through the agent ---------------------------------------------------------

TEST(compact_now_trims_old_tool_output_and_reports_it) {
    Scratch root("compact");
    std::vector<ag::Message> h;
    h.push_back(user_msg("plan it"));
    h.push_back(assistant_msg("", "", {make_call("c0", "todo_list", json::Value::object())}));
    h.push_back(tool_msg("c0", "todo_list", std::string(2000, 'z'), "plan"));  // the plan is never trimmed
    for (int i = 1; i <= 3; ++i) {
        h.push_back(user_msg("question " + std::to_string(i)));
        h.push_back(assistant_msg("", "", {make_call("c" + std::to_string(i), "frame_stats", json::Value::object())}));
        h.push_back(tool_msg("c" + std::to_string(i), "frame_stats", std::string(3000, static_cast<char>('a' + i)), "stats"));
        h.push_back(assistant_msg("answer " + std::to_string(i)));
    }
    const std::string path = write_session(root.sub("s"), "20261222-100000-aaaa", h);
    REQUIRE(!path.empty());

    AgentRig rig(root.str());
    rig.cfg.context_budget_chars = 40000;
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    std::string err;
    REQUIRE(agent.resume(path, &err));
    CHECK_EQ(agent.history().size(), h.size());
    CHECK_EQ(agent.stats().turns, 4);
    CHECK_EQ(agent.stats().tool_calls, 4);
    CHECK_EQ(agent.stats().messages, h.size());

    const ag::CompactionStats c = agent.compact_now();
    CHECK(c.changed());
    CHECK(c.chars_after < c.chars_before);
    CHECK_EQ(c.messages_before, h.size());
    CHECK_EQ(c.messages_after, h.size());  // trimming alone was enough
    CHECK_EQ(c.tool_outputs_trimmed, size_t(1));
    CHECK_EQ(c.exchanges_dropped, size_t(0));
    CHECK_EQ(agent.history()[2].content.size(), size_t(2000));       // todo_list result untouched
    CHECK(agent.history()[5].content.size() < 600);                  // the oldest frame_stats result is trimmed
    CHECK(contains(agent.history()[5].content, "trimmed"));
    CHECK_EQ(agent.history()[9].content.size(), size_t(3000));       // the two newest results are intact
    CHECK_EQ(agent.history()[13].content.size(), size_t(3000));
    CHECK_EQ(agent.stats().turns, 4);                                // no exchange was lost

    const ag::CompactionStats again = agent.compact_now();           // nothing left to trim
    CHECK(!again.changed());
    CHECK_EQ(again.chars_before, again.chars_after);
}

TEST(compact_now_drops_the_oldest_exchanges_when_trimming_is_not_enough) {
    Scratch root("compact-drop");
    std::vector<ag::Message> h;
    for (int i = 0; i < 4; ++i) {
        h.push_back(user_msg("question " + std::to_string(i)));
        h.push_back(assistant_msg("", "", {make_call("c" + std::to_string(i), "frame_stats", json::Value::object())}));
        h.push_back(tool_msg("c" + std::to_string(i), "frame_stats", std::string(5000, static_cast<char>('a' + i)), "stats"));
        h.push_back(assistant_msg("answer " + std::to_string(i)));
    }
    const std::string path = write_session(root.sub("s"), "20261222-100000-aaaa", h);
    REQUIRE(!path.empty());
    AgentRig rig(root.str());
    rig.cfg.context_budget_chars = 12000;  // /compact aims for half of it
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    std::string err;
    REQUIRE(agent.resume(path, &err));

    const ag::CompactionStats c = agent.compact_now();
    CHECK(c.changed());
    CHECK(c.exchanges_dropped >= 1);
    CHECK(c.messages_after < c.messages_before);
    CHECK(c.chars_after < c.chars_before);
    REQUIRE(!agent.history().empty());
    CHECK_EQ(static_cast<int>(agent.history().front().role), static_cast<int>(ag::Role::User));  // never starts mid-exchange
    CHECK_EQ(agent.history().back().content, std::string("answer 3"));  // the latest exchange always survives
    CHECK_EQ(agent.history().size(), size_t(4));                        // only it was kept
    CHECK_EQ(agent.history().front().content, std::string("question 3"));
}

TEST(undo_removes_exchanges_restores_todos_and_records_it) {
    Scratch root("undo-agent");
    const std::string dir = root.sub("s");
    tools::TodoList plan;
    std::vector<ag::Message> h;
    const auto todo_exchange = [&](const std::string& prompt, const char* args_json, const std::string& answer) {
        const json::Value args = *json::parse(args_json);
        const json::Value result = plan.apply(args);
        const std::string id = "call_" + std::to_string(h.size());
        h.push_back(user_msg(prompt));
        h.push_back(assistant_msg("", "", {make_call(id, "todo_list", args)}));
        h.push_back(tool_msg(id, "todo_list", result.dump(), "todo"));
        h.push_back(assistant_msg(answer));
    };
    todo_exchange("plan it", R"({"action":"init","items":["profile","fix"]})", "planned");
    todo_exchange("begin", R"({"action":"start","id":1})", "started");
    todo_exchange("finish", R"({"action":"done","id":1})", "finished");
    const std::string path = write_session(dir, "20261222-100000-aaaa", h);
    REQUIRE(!path.empty());

    AgentRig rig(root.str());
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    agent.enable_sessions(dir);
    std::string err;
    REQUIRE(agent.resume(path, &err));
    CHECK_EQ(agent.session_id(), std::string("20261222-100000-aaaa"));
    CHECK_EQ(agent.session_path(), path);
    CHECK_EQ(agent.todos().total(), size_t(2));  // rebuilt from the newest todo_list result
    CHECK_EQ(agent.todos().done(), size_t(1));
    CHECK_EQ(agent.stats().turns, 3);

    ag::UndoResult u = agent.undo();
    CHECK(u.undone);
    CHECK_EQ(u.prompt, std::string("finish"));
    CHECK_EQ(u.messages, size_t(4));
    CHECK_EQ(agent.history().size(), size_t(8));
    CHECK_EQ(agent.todos().done(), size_t(0));  // the list follows the history back
    REQUIRE(agent.todos().total() == 2);
    CHECK(agent.todos().items()[0].status == tools::TodoStatus::InProgress);

    u = agent.undo();
    CHECK_EQ(u.prompt, std::string("begin"));
    CHECK(agent.todos().items()[0].status == tools::TodoStatus::Pending);

    // The undo markers are in the file, so a later resume sees the shorter conversation.
    auto loaded = ag::load_session(path, &err);
    REQUIRE(loaded.has_value());
    CHECK_EQ(loaded->messages.size(), agent.history().size());
    CHECK_EQ(loaded->messages.back().content, std::string("planned"));

    u = agent.undo();
    CHECK(u.undone);
    CHECK(agent.history().empty());
    CHECK(agent.todos().empty());
    u = agent.undo();
    CHECK(!u.undone);
    CHECK_EQ(u.messages, size_t(0));
    CHECK(u.prompt.empty());
    loaded = ag::load_session(path, &err);
    REQUIRE(loaded.has_value());
    CHECK(loaded->messages.empty());
}

TEST(agent_exports_and_saves_the_transcript) {
    Scratch root("export");
    const std::vector<ag::Message> h = sample_conversation();
    const std::string path = write_session(root.sub("s"), "20261222-100000-aaaa", h);
    REQUIRE(!path.empty());

    AgentRig rig(root.str());
    ag::Agent saving(rig.cfg, rig.registry, rig.shell, rig.workspace);
    saving.enable_sessions(root.sub("s"));
    std::string err;
    REQUIRE(saving.resume(path, &err));
    const std::string md = saving.export_markdown();
    CHECK(contains(md, "# Sledge session 20261222-100000-aaaa"));
    CHECK(contains(md, "Check frame stats first."));
    CHECK(contains(md, "## User\n\ncheck thermals"));
    const std::string copy = root.sub("copy.jsonl");
    REQUIRE(saving.save_transcript(copy, &err));
    struct stat st {};
    REQUIRE(::stat(copy.c_str(), &st) == 0);
    CHECK_EQ(static_cast<int>(st.st_mode & 0777), 0600);
    auto loaded = ag::load_session(copy, &err);
    REQUIRE(loaded.has_value());
    CHECK_EQ(loaded->messages.size(), h.size());

    // Without a session file (saving off) the transcript is built from the history.
    ag::Agent unsaved(rig.cfg, rig.registry, rig.shell, rig.workspace);
    REQUIRE(unsaved.resume(path, &err));
    CHECK(!unsaved.sessions_enabled());
    CHECK(unsaved.session_id().empty());
    CHECK(unsaved.session_path().empty());
    const std::string copy2 = root.sub("copy2.jsonl");
    REQUIRE(unsaved.save_transcript(copy2, &err));
    loaded = ag::load_session(copy2, &err);
    REQUIRE(loaded.has_value());
    CHECK_EQ(loaded->messages.size(), h.size());
    CHECK(contains(unsaved.export_markdown(), "Check frame stats first."));
    CHECK(unsaved.undo().undone);  // undo works without a file, too
    CHECK_EQ(unsaved.history().size(), size_t(4));

    // /clear starts a fresh session instead of appending to the old one.
    const std::string old_id = saving.session_id();
    saving.clear();
    CHECK(saving.history().empty());
    CHECK(saving.session_id() != old_id);
    CHECK(saving.session_path().empty());  // the file appears with the first message
    CHECK(!ag::load_session(path, &err)->messages.empty());  // the old transcript is untouched
}

// ---- the agent loop against a scripted model --------------------------------------------------------------------

TEST(agent_streams_reasoning_runs_todo_list_and_saves_the_session) {
    Scratch ws("e2e-ws"), sessions("e2e-sessions");
    ws.write("src/main.cpp", "int main() {}\n");
    ScriptedModel model;
    model.replies.push_back([](http::ResponseWriter& w) {
        w.begin_stream(200, "text/event-stream");
        w.write_chunk(sse(delta_chunk(json::obj({{"role", "assistant"}, {"reasoning_content", "I should plan "}}))));
        w.write_chunk(sse(delta_chunk(json::obj({{"reasoning_content", "this first."}}))));
        w.write_chunk(sse(delta_chunk(json::obj({{"content", "Planning now."}}))));
        w.write_chunk(sse(delta_chunk(json::obj(
            {{"tool_calls",
              json::arr({json::obj({{"index", 0},
                                    {"id", "call_t1"},
                                    {"type", "function"},
                                    {"function", json::obj({{"name", "todo_list"},
                                                            {"arguments", R"({"action":"init","items":["Measure","Fix"]})"}})}})})}}))));
        w.write_chunk(sse(delta_chunk(json::Value::object(), "tool_calls")));
        w.write_chunk("data: [DONE]\n\n");
        w.end_stream();
    });
    model.replies.push_back([](http::ResponseWriter& w) {
        w.begin_stream(200, "text/event-stream");
        w.write_chunk(sse(delta_chunk(json::obj({{"reasoning_content", "The plan is recorded."}}))));
        w.write_chunk(sse(delta_chunk(json::obj({{"content", "Plan recorded."}}))));
        w.write_chunk(sse(delta_chunk(json::Value::object(), "stop")));
        w.write_chunk("data: [DONE]\n\n");
        w.end_stream();
    });
    REQUIRE(model.start());

    AgentRig rig(ws.str(), model.url());
    rig.cfg.llm.reasoning_effort = "high";
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    agent.enable_sessions(sessions.sub("s"));
    Recorder rec;
    std::atomic<bool> cancel{false};
    const ag::RunResult res = agent.run("Plan the optimization", rec, &cancel);

    CHECK(res.error.empty());
    CHECK_EQ(res.turns, 2);
    CHECK_EQ(res.tool_calls, 1);
    CHECK_EQ(res.final_text, std::string("Plan recorded."));
    CHECK_EQ(rec.content, std::string("Planning now.Plan recorded."));
    CHECK_EQ(rec.reasoning, std::string("I should plan this first.The plan is recorded."));  // streamed as it arrived
    REQUIRE(rec.tool_names.size() == 1);
    CHECK_EQ(rec.tool_names[0], std::string("todo_list:ok"));
    CHECK_EQ(agent.todos().total(), size_t(2));

    const std::vector<std::string> bodies = model.bodies();
    REQUIRE(bodies.size() == 2);
    const auto first = json::parse(bodies[0]);
    REQUIRE(first.has_value());
    CHECK_EQ((*first)["reasoning_effort"].as_string(), std::string("high"));
    CHECK((*first)["stream"].as_bool());
    std::vector<std::string> offered;
    for (const json::Value& t : (*first)["tools"].as_array()) offered.push_back(t["function"]["name"].as_string());
    for (const char* want : {"todo_list", "glob_files", "git_status", "git_diff", "read_file", "edit_file"}) {
        CHECK(std::find(offered.begin(), offered.end(), want) != offered.end());
    }
    const auto second = json::parse(bodies[1]);
    REQUIRE(second.has_value());
    const json::Value* tool_reply = nullptr;
    for (const json::Value& m : (*second)["messages"].as_array()) {
        if (m["role"].as_string() == "tool") tool_reply = &m;
    }
    REQUIRE(tool_reply != nullptr);
    CHECK_EQ((*tool_reply)["tool_call_id"].as_string(), std::string("call_t1"));
    CHECK(contains((*tool_reply)["content"].as_string(), "\"total\":2"));

    // The conversation was saved as it went, thinking and tool results included.
    const std::string path = agent.session_path();
    REQUIRE(!path.empty());
    std::string err;
    auto loaded = ag::load_session(path, &err);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->messages.size() == 4);
    CHECK_EQ(loaded->messages[0].content, std::string("Plan the optimization"));
    CHECK_EQ(loaded->messages[1].reasoning, std::string("I should plan this first."));
    REQUIRE(loaded->messages[1].tool_calls.size() == 1);
    CHECK_EQ(loaded->messages[1].tool_calls[0].name, std::string("todo_list"));
    CHECK_EQ(loaded->messages[2].tool_name, std::string("todo_list"));
    CHECK_EQ(loaded->messages[2].summary, std::string("0/2 done"));
    CHECK(loaded->messages[2].ok);
    CHECK_EQ(loaded->messages[3].content, std::string("Plan recorded."));
    CHECK_EQ(loaded->messages[3].reasoning, std::string("The plan is recorded."));
    const auto listed = ag::list_sessions(sessions.sub("s"));
    REQUIRE(listed.size() == 1);
    CHECK_EQ(listed[0].id, agent.session_id());
    CHECK_EQ(listed[0].turns, 1);
    CHECK_EQ(listed[0].tool_calls, 1);
    CHECK_EQ(listed[0].first_prompt, std::string("Plan the optimization"));

    // A new agent picks the conversation up where it stopped: history, session id and todo list.
    ag::Agent resumed(rig.cfg, rig.registry, rig.shell, rig.workspace);
    resumed.enable_sessions(sessions.sub("s"));
    REQUIRE(resumed.resume(path, &err));
    CHECK_EQ(resumed.session_id(), agent.session_id());
    CHECK_EQ(resumed.history().size(), size_t(4));
    CHECK_EQ(resumed.todos().total(), size_t(2));
    const std::string md = resumed.export_markdown();
    CHECK(contains(md, "<summary>Thinking</summary>"));
    CHECK(contains(md, "I should plan this first."));
    CHECK(contains(md, "## Todo"));
    CHECK(contains(md, "- [ ] 1. Measure"));
    const ag::UndoResult undone = resumed.undo();
    CHECK(undone.undone);
    CHECK_EQ(undone.prompt, std::string("Plan the optimization"));
    CHECK(resumed.todos().empty());
    CHECK(ag::load_session(path, &err)->messages.empty());
    model.ts.stop();
}

namespace {

// The model answers in the Muse Glimmer inline format. `stream` picks SSE (the block arrives split in the middle
// of its tags) or one JSON reply; either way thinking is passed through and the markup never reaches the user.
void inline_call_scenario(bool stream) {
    Scratch ws("inline-ws");
    ws.write("src/main.cpp", "int main() {}\n", 2);
    ws.write("src/util.cpp", "void f() {}\n", 1);
    const std::string call =
        "<atem:function_calls><atem:invoke name=\"glob_files\"><atem:parameter name=\"pattern\">src/**/*.cpp"
        "</atem:parameter></atem:invoke></atem:function_calls>";
    ScriptedModel model;
    if (stream) {
        model.replies.push_back([call](http::ResponseWriter& w) {
            w.begin_stream(200, "text/event-stream");
            w.write_chunk(sse(delta_chunk(json::obj({{"reasoning_content", "Find the files first."}}))));
            w.write_chunk(sse(delta_chunk(json::obj({{"content", "Looking for sources.\n" + call.substr(0, 17)}}))));
            w.write_chunk(sse(delta_chunk(json::obj({{"content", call.substr(17, 60)}}))));
            w.write_chunk(sse(delta_chunk(json::obj({{"content", call.substr(77)}}))));
            w.write_chunk(sse(delta_chunk(json::Value::object(), "stop")));
            w.write_chunk("data: [DONE]\n\n");
            w.end_stream();
        });
        model.replies.push_back([](http::ResponseWriter& w) {
            w.begin_stream(200, "text/event-stream");
            w.write_chunk(sse(delta_chunk(json::obj({{"reasoning_content", "Summarise."}}))));
            w.write_chunk(sse(delta_chunk(json::obj({{"content", "Found src/main.cpp."}}))));
            w.write_chunk(sse(delta_chunk(json::Value::object(), "stop")));
            w.write_chunk("data: [DONE]\n\n");
            w.end_stream();
        });
    } else {
        model.replies.push_back([call](http::ResponseWriter& w) {
            w.send_json(200, message_reply("Looking for sources.\n" + call, "Find the files first.").dump());
        });
        model.replies.push_back(
            [](http::ResponseWriter& w) { w.send_json(200, message_reply("Found src/main.cpp.", "Summarise.").dump()); });
    }
    REQUIRE(model.start());

    AgentRig rig(ws.str(), model.url());
    rig.cfg.llm.tool_mode = "xml";  // the tools are described in the system prompt, the model calls them inline
    rig.cfg.llm.stream = stream;
    rig.cfg.llm.reasoning_effort = "low";
    finalize_llm(rig.cfg.llm);
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    Recorder rec;
    std::atomic<bool> cancel{false};
    const ag::RunResult res = agent.run("List the sources", rec, &cancel);

    CHECK(res.error.empty());
    CHECK_EQ(res.turns, 2);
    CHECK_EQ(res.tool_calls, 1);
    REQUIRE(rec.tool_names.size() == 1);
    CHECK_EQ(rec.tool_names[0], std::string("glob_files:ok"));
    CHECK_EQ(res.final_text, std::string("Found src/main.cpp."));
    CHECK(contains(rec.reasoning, "Find the files first."));
    CHECK(contains(rec.reasoning, "Summarise."));
    CHECK(contains(rec.content, "Looking for sources."));
    CHECK(contains(rec.content, "Found src/main.cpp."));
    CHECK(!contains(rec.content, "atem:"));
    CHECK(!contains(rec.content, "glob_files"));
    CHECK(!contains(rec.content, "<|"));

    const std::vector<std::string> bodies = model.bodies();
    REQUIRE(bodies.size() == 2);
    const auto first = json::parse(bodies[0]);
    REQUIRE(first.has_value());
    CHECK_EQ((*first)["reasoning_effort"].as_string(), std::string("low"));
    CHECK(!first->contains("tools"));
    CHECK(contains((*first)["messages"][0]["content"].as_string(), "<tools>"));
    const auto second = json::parse(bodies[1]);
    REQUIRE(second.has_value());
    const json::Value& msgs = (*second)["messages"];
    REQUIRE(msgs.size() >= 4);
    const json::Value& last = msgs[msgs.size() - 1];
    CHECK_EQ(last["role"].as_string(), std::string("user"));
    CHECK(contains(last["content"].as_string(), "<tool_response>"));
    CHECK(contains(last["content"].as_string(), "src/main.cpp"));
    CHECK(contains(last["content"].as_string(), "src/util.cpp"));
    CHECK(last["content"].as_string().find("src/util.cpp") < last["content"].as_string().find("src/main.cpp"));  // newest first
    model.ts.stop();
}

}  // namespace

TEST(agent_runs_muse_glimmer_inline_calls_from_a_stream) { inline_call_scenario(true); }

TEST(agent_runs_muse_glimmer_inline_calls_from_a_json_reply) { inline_call_scenario(false); }

// ---- interrupted tool calls ---------------------------------------------------------------------------------------

namespace {

// A reply that streams `text` and stops.
std::function<void(http::ResponseWriter&)> text_reply(const std::string& text) {
    return [text](http::ResponseWriter& w) {
        w.begin_stream(200, "text/event-stream");
        w.write_chunk(sse(delta_chunk(json::obj({{"role", "assistant"}, {"content", text}}))));
        w.write_chunk(sse(delta_chunk(json::Value::object(), "stop")));
        w.write_chunk("data: [DONE]\n\n");
        w.end_stream();
    };
}

std::vector<ag::Message> two_calls_cut_after(size_t results) {
    std::vector<ag::Message> h;
    h.push_back(user_msg("Profile it"));
    h.push_back(assistant_msg("Measuring.", "", {make_call("call_a", "frame_stats", json::Value::object()),
                                                   make_call("call_b", "thermal_watch", json::Value::object())}));
    if (results >= 1) h.push_back(tool_msg("call_a", "frame_stats", R"({"fps":60})", "60 fps"));
    return h;
}

}  // namespace

TEST(resume_repairs_tool_calls_that_never_got_a_result) {
    const std::string interrupted = ag::kInterruptedToolResult;
    CHECK(contains(interrupted, "[interrupted: tool execution did not complete before the previous session ended]"));

    for (const size_t results : {size_t(0), size_t(1)}) {
        Scratch ws("repair-ws"), sessions("repair-sessions");
        const std::string path = write_session(sessions.sub("s"), "20261222-100000-aaaa", two_calls_cut_after(results));
        REQUIRE(!path.empty());
        const std::string before = *read_text_file(path);
        const auto count_message_lines = [](const std::string& text) {
            size_t n = 0;
            for (std::string_view line : split_lines(text)) n += contains(line, "\"type\":\"message\"") ? 1 : 0;
            return n;
        };

        std::string err;
        auto loaded = ag::load_session(path, &err);
        REQUIRE(loaded.has_value());
        CHECK_EQ(loaded->repaired_tool_calls, results == 0 ? 2 : 1);
        REQUIRE(loaded->messages.size() == 4);
        CHECK_EQ(static_cast<int>(loaded->messages[2].role), static_cast<int>(ag::Role::Tool));
        CHECK_EQ(static_cast<int>(loaded->messages[3].role), static_cast<int>(ag::Role::Tool));
        // The completed result stays first; the missing ones follow it in call order.
        CHECK_EQ(loaded->messages[2].tool_call_id, std::string("call_a"));
        CHECK_EQ(loaded->messages[3].tool_call_id, std::string("call_b"));
        CHECK_EQ(loaded->messages[3].tool_name, std::string("thermal_watch"));
        CHECK_EQ(loaded->messages[3].content, interrupted);
        CHECK(!loaded->messages[3].ok);
        if (results == 0) {
            CHECK_EQ(loaded->messages[2].content, interrupted);
            CHECK_EQ(loaded->messages[2].tool_name, std::string("frame_stats"));
        } else {
            CHECK_EQ(loaded->messages[2].content, std::string(R"({"fps":60})"));
        }

        ScriptedModel model;
        model.replies.push_back(text_reply("Carrying on."));
        REQUIRE(model.start());
        AgentRig rig(ws.str(), model.url());
        ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
        agent.enable_sessions(sessions.sub("s"));
        REQUIRE(agent.resume(path, &err));
        CHECK_EQ(agent.repaired_tool_calls(), results == 0 ? 2 : 1);
        CHECK_EQ(count_message_lines(*read_text_file(path)), count_message_lines(before));  // nothing is rewritten

        Recorder rec;
        std::atomic<bool> cancel{false};
        const ag::RunResult res = agent.run("Where were we?", rec, &cancel);
        CHECK(res.error.empty());
        CHECK_EQ(res.final_text, std::string("Carrying on."));
        CHECK(rec.tool_names.empty());  // the interrupted tools were not executed

        // The request has a result for each call, right after the assistant turn and before the new prompt.
        const std::vector<std::string> bodies = model.bodies();
        REQUIRE(bodies.size() == 1);
        const auto body = json::parse(bodies[0]);
        REQUIRE(body.has_value());
        std::vector<std::string> shape;
        for (const json::Value& m : (*body)["messages"].as_array()) {
            std::string item = m["role"].as_string();
            if (item == "tool") item += ":" + m["tool_call_id"].as_string();
            shape.push_back(item);
        }
        const std::vector<std::string> expected = {"system", "user", "assistant", "tool:call_a", "tool:call_b", "user"};
        CHECK(shape == expected);
        CHECK(contains(bodies[0], "[interrupted: tool execution did not complete"));

        // The new turn was appended after the cut, and the next load repairs the same way.
        auto reloaded = ag::load_session(path, &err);
        REQUIRE(reloaded.has_value());
        CHECK_EQ(reloaded->repaired_tool_calls, results == 0 ? 2 : 1);
        CHECK_EQ(reloaded->messages.back().content, std::string("Carrying on."));
        CHECK_EQ(reloaded->messages[3].content, interrupted);
        CHECK_EQ(reloaded->messages[4].content, std::string("Where were we?"));
    }
}

TEST(repair_leaves_complete_and_mid_history_turns_alone) {
    std::vector<ag::Message> complete = sample_conversation();
    CHECK_EQ(ag::repair_interrupted_tool_calls(complete), 0);
    CHECK_EQ(complete.size(), sample_conversation().size());

    // A turn cut earlier in the history (the user came back with a new prompt) is closed before that prompt.
    std::vector<ag::Message> h = two_calls_cut_after(1);
    h.push_back(user_msg("never mind"));
    h.push_back(assistant_msg("ok", "", {make_call("call_c", "git_status", json::Value::object())}));
    CHECK_EQ(ag::repair_interrupted_tool_calls(h), 2);
    REQUIRE(h.size() == 7);
    CHECK_EQ(h[3].tool_call_id, std::string("call_b"));
    CHECK_EQ(static_cast<int>(h[4].role), static_cast<int>(ag::Role::User));
    CHECK_EQ(h[6].tool_call_id, std::string("call_c"));
    CHECK_EQ(ag::repair_interrupted_tool_calls(h), 0);  // idempotent
}

// ---- Sledge's own config stays out of the prompt and the diffs ----------------------------------------------------

namespace {

constexpr const char* kDummyKey = "sk-dummy-0123456789-do-not-leak";

// A config file holding a dummy key, and a workspace that treats it as private.
struct SecretRig {
    Scratch cfg_dir;
    std::string cfg_path;
    explicit SecretRig(const std::string& tag) : cfg_dir("secret-" + tag) {
        cfg_dir.write("config.json", std::string(R"({"llm":{"api_key":")") + kDummyKey + "\"}}\n");
        cfg_path = cfg_dir.sub("config.json");
    }
    tools::Workspace workspace(const std::string& root) const { return tools::Workspace(root, false, {cfg_path}); }
};

}  // namespace

TEST(project_context_skips_links_to_the_private_config) {
    SecretRig secret("ctx");
    Scratch ws("secret-ctx-ws"), home("secret-ctx-home");
    const tools::Workspace guard = secret.workspace(ws.str());
    fs::create_symlink(secret.cfg_path, fs::path(ws.str()) / "AGENTS.md");
    fs::create_hard_link(secret.cfg_path, fs::path(ws.str()) / "SLEDGE.md");
    fs::create_directories(fs::path(home.str()) / ".sledge");
    fs::create_symlink(secret.cfg_path, fs::path(home.str()) / ".sledge" / "AGENTS.md");

    // Without the guard the key would go straight into the prompt.
    const ag::ProjectContext open = ag::load_project_context(ws.str(), home.str());
    REQUIRE(open.files.size() >= 1);
    CHECK(contains(open.files[0].text, kDummyKey));

    const ag::ProjectContext ctx = ag::load_project_context(ws.str(), home.str(), &guard);
    CHECK(ctx.files.empty());
    CHECK(!contains(ag::build_system_prompt(ag::PromptContext{"dev", "user", ws.str(), "", ctx, {}}), kDummyKey));

    // An ordinary file next to them still loads.
    home.write(".sledge/SLEDGE.md", "Be brief.\n");
    const ag::ProjectContext mixed = ag::load_project_context(ws.str(), home.str(), &guard);
    REQUIRE(mixed.files.size() == 1);
    CHECK_EQ(mixed.files[0].text, std::string("Be brief."));

    // The agent passes its own workspace's guard.
    const ScopedEnv h("HOME", home.str());
    AgentRig rig(ws.str());
    rig.workspace = secret.workspace(ws.str());
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    CHECK(!contains(agent.system_prompt(), kDummyKey));
    CHECK(contains(agent.system_prompt(), "Be brief."));
}

TEST(git_diff_leaves_out_the_private_config) {
    if (which("git").empty()) return;
    SecretRig secret("git");
    Scratch root("secret-git");
    const ScopedEnv ceiling("GIT_CEILING_DIRECTORIES", fs::path(root.str()).parent_path().string());
    const auto git = [&](std::vector<std::string> args) {
        std::vector<std::string> argv = {"git", "-C", root.str(), "-c", "user.name=Test", "-c", "user.email=test@example.com",
                                         "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main"};
        argv.insert(argv.end(), args.begin(), args.end());
        proc::Options o;
        o.timeout_ms = 20000;
        return proc::run(argv, o).ok();
    };
    REQUIRE(git({"init", "-q"}));
    root.write("a.txt", "old\n");
    fs::create_hard_link(secret.cfg_path, fs::path(root.str()) / "linked.json");
    fs::create_symlink(secret.cfg_path, fs::path(root.str()) / "sym.json");
    REQUIRE(git({"add", "."}));
    REQUIRE(git({"commit", "-q", "-m", "initial"}));

    // The config changes in place (the hard link follows) and so does an ordinary file.
    std::ofstream(secret.cfg_path, std::ios::binary | std::ios::trunc) << R"({"llm":{"api_key":"sk-dummy-CHANGED-key"}})" << "\n";
    root.write("a.txt", "new\n");

    const tools::Workspace plain(root.str());
    tools::GitDiffOptions opt;
    CHECK(contains(tools::git_diff(plain, opt)["diff"].as_string(), "sk-dummy-CHANGED-key"));  // the leak the guard closes

    const tools::Workspace ws = secret.workspace(root.str());
    const auto check = [&](const tools::GitDiffOptions& o, bool expect_a) {
        const json::Value d = tools::git_diff(ws, o);
        CHECK(!d.contains("error"));
        const std::string text = d.dump();
        CHECK(!contains(text, "sk-dummy"));
        CHECK(!contains(text, "linked.json"));
        CHECK(!contains(text, "CHANGED"));
        if (expect_a) CHECK(contains(d["diff"].as_string(), "+new"));
        CHECK(contains(d["note"].as_string(), "config"));
    };
    check(opt, true);
    opt.path = ".";
    check(opt, true);
    opt.stat = true;
    check(opt, false);
    CHECK(contains(tools::git_diff(ws, opt)["diff"].as_string(), "a.txt"));
    opt.stat = false;
    opt.path = "";
    opt.revision = "HEAD";
    check(opt, true);
    REQUIRE(git({"add", "."}));
    opt.revision = "";
    opt.staged = true;
    check(opt, true);
    // Asking for the file itself is refused outright.
    opt.path = "linked.json";
    CHECK(tools::git_diff(ws, opt).contains("error"));

    // With nothing but the config changed, the diff is empty rather than missing the note.
    REQUIRE(git({"commit", "-q", "-m", "second"}));
    std::ofstream(secret.cfg_path, std::ios::binary | std::ios::trunc) << R"({"llm":{"api_key":"sk-dummy-AGAIN"}})" << "\n";
    tools::GitDiffOptions plain_opt;
    const json::Value only = tools::git_diff(ws, plain_opt);
    CHECK(only["empty"].as_bool());
    CHECK(!contains(only.dump(), "sk-dummy"));
}

// ---- skills and prompt templates ---------------------------------------------------------------------------------

TEST(skills_are_discovered_listed_and_readable) {
    Scratch ws("skills-ws"), home("skills-home");
    home.write(".sledge/skills/vulkan-debug/SKILL.md",
               "---\nname: vulkan-debug\ndescription: \"Debug Vulkan validation errors\"\n---\n# Vulkan\nEnable the layers.\n");
    home.write(".sledge/skills/shared/SKILL.md", "---\nname: shared\ndescription: global copy\n---\nglobal body\n");
    ws.write(".sledge/skills/shared/SKILL.md", "---\nname: shared\ndescription: workspace copy\n---\nworkspace body\n");
    ws.write(".sledge/skills/no-front/SKILL.md", "# Plain skill\n\nNo frontmatter here.\n");
    ws.write(".sledge/skills/bad name!/SKILL.md", "---\nname: bad name!\ndescription: rejected\n---\nx\n");
    ws.write(".sledge/skills/empty-dir/readme.txt", "not a skill\n");

    const tools::Workspace guard(ws.str());
    const std::vector<tools::Skill> skills = tools::discover_skills(ws.str(), home.str(), &guard);
    REQUIRE(skills.size() == 3);
    CHECK_EQ(skills[0].name, std::string("no-front"));
    CHECK_EQ(skills[0].description, std::string("Plain skill"));  // falls back to the first line of text
    CHECK_EQ(skills[1].name, std::string("shared"));
    CHECK_EQ(skills[1].description, std::string("workspace copy"));  // the workspace wins
    CHECK(!skills[1].global);
    CHECK_EQ(skills[2].name, std::string("vulkan-debug"));
    CHECK_EQ(skills[2].description, std::string("Debug Vulkan validation errors"));
    CHECK(skills[2].global);

    // The catalog is in the system prompt; the bodies are not.
    ag::PromptContext pc{"dev", "user", ws.str(), "", ag::ProjectContext(), skills};
    const std::string prompt = ag::build_system_prompt(pc);
    CHECK(contains(prompt, "<skills>\n- no-front: Plain skill\n- shared: workspace copy\n- vulkan-debug: Debug Vulkan validation errors\n</skills>"));
    CHECK(contains(prompt, "read_skill"));
    CHECK(!contains(prompt, "Enable the layers."));
    pc.skills.clear();
    CHECK(!contains(ag::build_system_prompt(pc), "<skills>"));

    // read_skill through the registry (the home directory comes from $HOME).
    const ScopedEnv h("HOME", home.str());
    const tools::ToolRegistry reg = tools::build_default_registry();
    REQUIRE(reg.find("read_skill") != nullptr);
    CHECK(reg.approval_reason("read_skill", json::obj({{"name", "shared"}})).empty());
    DeviceShell shell;
    tools::ToolEnv env{shell, guard, nullptr, nullptr};
    tools::ToolResult r = reg.call("read_skill", json::obj({{"name", "vulkan-debug"}}), env);
    CHECK(r.ok);
    CHECK_EQ(r.data["name"].as_string(), std::string("vulkan-debug"));
    CHECK(contains(r.data["content"].as_string(), "Enable the layers."));
    CHECK_EQ(r.data["path"].as_string(), home.sub(".sledge/skills/vulkan-debug/SKILL.md"));
    CHECK_EQ(r.data["dir"].as_string(), home.sub(".sledge/skills/vulkan-debug"));
    r = reg.call("read_skill", json::obj({{"name", "SHARED"}}), env);
    CHECK(r.ok);
    CHECK(contains(r.data["content"].as_string(), "workspace body"));
    r = reg.call("read_skill", json::obj({{"name", "missing"}}), env);
    CHECK(!r.ok);
    CHECK(contains(r.data["error"].as_string(), "available: no-front, shared, vulkan-debug"));
    r = reg.call("read_skill", json::Value::object(), env);
    CHECK(r.ok);
    CHECK_EQ(r.data["skills"].size(), size_t(3));

    // The agent lists them in its prompt.
    AgentRig rig(ws.str());
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    CHECK_EQ(agent.skills().size(), size_t(3));
    CHECK(contains(agent.system_prompt(), "- vulkan-debug: Debug Vulkan validation errors"));
}

TEST(prompt_templates_are_discovered_and_expanded) {
    Scratch ws("prompts-ws"), home("prompts-home");
    home.write(".sledge/prompts/review.md", "---\ndescription: Review a change\n---\nReview $ARGUMENTS for jank. Be specific about $ARGUMENTS.\n");
    home.write(".sledge/prompts/frames.md", "Check frame pacing of the foreground app.\n");
    ws.write(".sledge/prompts/frames.md", "# Frames\nMeasure frame pacing in this workspace's game.\n");
    ws.write(".sledge/prompts/notes.txt", "not markdown\n");
    ws.write(".sledge/prompts/empty.md", "  \n");

    const tools::Workspace guard(ws.str());
    const std::vector<tools::PromptTemplate> prompts = tools::discover_prompts(ws.str(), home.str(), &guard);
    REQUIRE(prompts.size() == 2);
    CHECK_EQ(prompts[0].name, std::string("frames"));
    CHECK(!prompts[0].global);  // the workspace copy wins
    CHECK_EQ(prompts[0].description, std::string("Frames"));
    CHECK_EQ(prompts[1].name, std::string("review"));
    CHECK(prompts[1].global);
    CHECK_EQ(prompts[1].description, std::string("Review a change"));
    CHECK(!contains(prompts[1].body, "description:"));

    CHECK_EQ(tools::expand_prompt_template(prompts[1], "the menu scene"),
             std::string("Review the menu scene for jank. Be specific about the menu scene."));
    CHECK_EQ(tools::expand_prompt_template(prompts[0], ""), prompts[0].body);
    CHECK_EQ(tools::expand_prompt_template(prompts[0], "  at 120 Hz "), prompts[0].body + "\n\nat 120 Hz");

    CHECK_EQ(tools::frontmatter_value("---\nname: 'x y'\n---\nbody", "name"), std::string("x y"));
    CHECK(tools::frontmatter_value("no front\nname: x\n", "name").empty());
}

TEST(skills_and_prompts_reject_links_to_the_private_config) {
    SecretRig secret("skills");
    Scratch ws("secret-skills-ws"), home("secret-skills-home");
    const tools::Workspace guard = secret.workspace(ws.str());

    fs::create_directories(fs::path(ws.str()) / ".sledge/skills/linked");
    fs::create_symlink(secret.cfg_path, fs::path(ws.str()) / ".sledge/skills/linked/SKILL.md");
    fs::create_directories(fs::path(home.str()) / ".sledge/skills/hard");
    fs::create_hard_link(secret.cfg_path, fs::path(home.str()) / ".sledge/skills/hard/SKILL.md");
    fs::create_directories(fs::path(ws.str()) / ".sledge/prompts");
    fs::create_symlink(secret.cfg_path, fs::path(ws.str()) / ".sledge/prompts/leak.md");
    fs::create_directories(fs::path(home.str()) / ".sledge/prompts");
    fs::create_hard_link(secret.cfg_path, fs::path(home.str()) / ".sledge/prompts/leak2.md");
    ws.write(".sledge/skills/fine/SKILL.md", "---\nname: fine\ndescription: ok\n---\nbody\n");
    ws.write(".sledge/prompts/fine.md", "hello\n");

    // Without the guard they are ordinary files: the check is what keeps the key out.
    CHECK_EQ(tools::discover_skills(ws.str(), home.str(), nullptr).size(), size_t(3));
    CHECK_EQ(tools::discover_prompts(ws.str(), home.str(), nullptr).size(), size_t(3));

    const std::vector<tools::Skill> skills = tools::discover_skills(ws.str(), home.str(), &guard);
    REQUIRE(skills.size() == 1);
    CHECK_EQ(skills[0].name, std::string("fine"));
    const std::vector<tools::PromptTemplate> prompts = tools::discover_prompts(ws.str(), home.str(), &guard);
    REQUIRE(prompts.size() == 1);
    CHECK_EQ(prompts[0].name, std::string("fine"));

    // A skill that becomes a link after discovery is refused at read time, too.
    const tools::Skill fine = skills[0];
    fs::remove(fine.path);
    fs::create_symlink(secret.cfg_path, fine.path);
    bool truncated = false;
    std::string err;
    CHECK(tools::read_skill_text(fine, &guard, 64 * 1024, &truncated, &err).empty());
    CHECK(!err.empty());

    const ScopedEnv h("HOME", home.str());
    const tools::ToolRegistry reg = tools::build_default_registry();
    DeviceShell shell;
    tools::ToolEnv env{shell, guard, nullptr, nullptr};
    for (const char* name : {"linked", "hard", "fine"}) {
        const tools::ToolResult r = reg.call("read_skill", json::obj({{"name", name}}), env);
        CHECK(!r.ok);
        CHECK(!contains(r.data.dump(), "sk-dummy"));
    }
    AgentRig rig(ws.str());
    rig.workspace = secret.workspace(ws.str());
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    CHECK(!contains(agent.system_prompt(), kDummyKey));
}

// ---- dashboard -------------------------------------------------------------------------------------------------

TEST(dashboard_page_has_the_omp_controls) {
    const std::string html = server::index_html();
    for (const char* needle :
         {"id=\"effort\"", "id=\"thinkBtn\"", "id=\"compactBtn\"", "id=\"sessionsBtn\"", "id=\"todoPill\"", "id=\"todoPanel\"",
          "id=\"sessionsPanel\"", "/api/chat/compact", "/api/chat/reasoning", "/api/chat/resume", "/api/sessions",
          "\"todo\"", "details", "reasoning"}) {
        CHECK(contains(html, needle));
    }
    for (const char* value : {"low", "medium", "high", "xhigh"}) CHECK(contains(html, std::string("value=\"") + value + "\""));
    // The page starts the thinking blocks open or folded as the config file says (show_thinking, once show_reasoning).
    CHECK(contains(html, "s.show_thinking"));
    CHECK(!contains(html, "show_reasoning"));
}

// ---- session branches, executable extensions, packages and the RPC mode ----------------------------------------------

namespace {

// A tool call a scripted model asks for.
struct PlannedCall {
    std::string id;
    std::string name;
    std::string args;  // JSON text
};

// A streamed reply: `thinking`, then `text`, then `calls` (the finish reason says which kind of turn it was).
std::function<void(http::ResponseWriter&)> call_reply(const std::string& thinking, const std::string& text,
                                                       std::vector<PlannedCall> calls) {
    return [=](http::ResponseWriter& w) {
        w.begin_stream(200, "text/event-stream");
        if (!thinking.empty()) {
            w.write_chunk(sse(delta_chunk(json::obj({{"role", "assistant"}, {"reasoning_content", thinking}}))));
        }
        if (!text.empty()) w.write_chunk(sse(delta_chunk(json::obj({{"content", text}}))));
        json::Value list = json::Value::array();
        int index = 0;
        for (const PlannedCall& c : calls) {
            list.push_back(json::obj({{"index", index++},
                                      {"id", c.id},
                                      {"type", "function"},
                                      {"function", json::obj({{"name", c.name}, {"arguments", c.args}})}}));
        }
        if (!calls.empty()) w.write_chunk(sse(delta_chunk(json::obj({{"tool_calls", std::move(list)}}))));
        w.write_chunk(sse(delta_chunk(json::Value::object(), calls.empty() ? "stop" : "tool_calls")));
        w.write_chunk("data: [DONE]\n\n");
        w.end_stream();
    };
}

// A session file that names its parent (the tree tests need exact ids and start times).
std::string write_branch(const std::string& dir, const std::string& id, const std::string& created,
                         const std::string& parent, int branch_point, const std::string& label,
                         const std::vector<ag::Message>& messages) {
    ag::SessionMeta m = make_meta(id);
    m.created = created;
    m.parent_session = parent;
    m.branch_point = branch_point;
    m.label = label;
    std::string err;
    auto file = ag::SessionFile::create(dir, m, &err);
    if (!file) {
        std::fprintf(stderr, "cannot create session: %s\n", err.c_str());
        return {};
    }
    for (const ag::Message& msg : messages) {
        if (!file->write_message(msg)) return {};
    }
    return file->path();
}

// The messages of the first exchange of sample_conversation().
std::vector<ag::Message> first_exchange_of_sample() {
    std::vector<ag::Message> h = sample_conversation();
    h.resize(4);
    return h;
}

// The tool messages of a model request body, by tool_call_id.
std::string tool_reply_in_request(const std::string& body, const std::string& call_id) {
    const auto parsed = json::parse(body);
    if (!parsed) return {};
    for (const json::Value& m : (*parsed)["messages"].as_array()) {
        if (m["role"].as_string() == "tool" && m["tool_call_id"].as_string() == call_id) return m["content"].as_string();
    }
    return {};
}

}  // namespace

TEST(branch_metadata_is_optional_in_the_session_header) {
    Scratch dir("branch-header");
    const std::string sessions = dir.sub("s");
    std::string err;

    // A file written before branches existed has no such keys and loads as it always did.
    dir.write("s/old.jsonl",
              R"({"type":"session","version":1,"id":"old","created":"2026-12-01T10:00:00Z","workspace":"/w","provider":"local","model":"m","sledge":"0.1.0"})"
              "\n" R"({"type":"message","role":"user","t":1,"content":"hi"})" "\n");
    auto old = ag::load_session(sessions + "/old.jsonl", &err);
    REQUIRE(old.has_value());
    CHECK(old->meta.parent_session.empty());
    CHECK_EQ(old->meta.branch_point, 0);
    CHECK(old->meta.label.empty());
    CHECK_EQ(old->messages.size(), size_t(1));
    auto listed = ag::list_sessions(sessions);
    REQUIRE(listed.size() == 1);
    CHECK(listed[0].parent_session.empty());
    const json::Value plain = ag::session_json(listed[0]);
    CHECK(!plain.contains("parent_session"));
    CHECK(!plain.contains("branch_point"));
    CHECK(!plain.contains("label"));

    // An ordinary session's header does not mention branches either.
    const std::string ordinary = write_session(sessions, "20261222-100000-aaaa", {user_msg("hello")});
    REQUIRE(!ordinary.empty());
    const std::string ordinary_header = std::string(split_lines(read_text_file(ordinary).value_or(""))[0]);
    CHECK(!contains(ordinary_header, "parent_session"));
    CHECK(!contains(ordinary_header, "branch_point"));
    CHECK(!contains(ordinary_header, "label"));

    // A branch carries all three, and they come back through every reader.
    const std::string branch = write_branch(sessions, "20261222-100100-aaab", "2026-12-22T10:01:00Z",
                                            "20261222-100000-aaaa", 1, "fast path", {user_msg("hello")});
    REQUIRE(!branch.empty());
    const std::string branch_header = std::string(split_lines(read_text_file(branch).value_or(""))[0]);
    CHECK(contains(branch_header, R"("parent_session":"20261222-100000-aaaa","branch_point":1,"label":"fast path")"));
    auto loaded = ag::load_session(branch, &err);
    REQUIRE(loaded.has_value());
    CHECK_EQ(loaded->meta.parent_session, std::string("20261222-100000-aaaa"));
    CHECK_EQ(loaded->meta.branch_point, 1);
    CHECK_EQ(loaded->meta.label, std::string("fast path"));
    for (const ag::SessionSummary& s : ag::list_sessions(sessions)) {
        if (s.id != "20261222-100100-aaab") continue;
        CHECK_EQ(s.parent_session, std::string("20261222-100000-aaaa"));
        CHECK_EQ(s.branch_point, 1);
        CHECK_EQ(s.label, std::string("fast path"));
        const json::Value j = ag::session_json(s);
        CHECK_EQ(j["parent_session"].as_string(), std::string("20261222-100000-aaaa"));
        CHECK_EQ(j["branch_point"].as_int(), 1);
        CHECK_EQ(j["label"].as_string(), std::string("fast path"));
    }
    ag::SessionMeta meta = make_meta("20261222-100100-aaab");
    meta.parent_session = "20261222-100000-aaaa";
    meta.branch_point = 3;
    CHECK(contains(ag::serialize_session(meta, {user_msg("x")}), R"("branch_point":3)"));

    // Labels and ids from a file are one line of printable text: no terminal escapes get through to /tree.
    dir.write("s/odd.jsonl",
              "{\"type\":\"session\",\"version\":1,\"id\":\"odd\",\"created\":\"2026-12-01T10:00:00Z\",\"parent_session\":\"a\\tb\","
              "\"branch_point\":2,\"label\":\"\\u001b[31mred\\u001b[0m\\nline\"}\n");
    auto odd = ag::load_session(sessions + "/odd.jsonl", &err);
    REQUIRE(odd.has_value());
    CHECK(odd->meta.label.find('\x1b') == std::string::npos);
    CHECK(odd->meta.label.find('\n') == std::string::npos);
    CHECK_EQ(odd->meta.label, std::string("[31mred[0m line"));
    CHECK_EQ(odd->meta.parent_session, std::string("a b"));
    // A label is cut at 60 bytes.
    dir.write("s/long.jsonl", "{\"type\":\"session\",\"id\":\"long\",\"parent_session\":\"p\",\"branch_point\":1,\"label\":\"" +
                                  std::string(200, 'x') + "\"}\n");
    auto long_label = ag::load_session(sessions + "/long.jsonl", &err);
    REQUIRE(long_label.has_value());
    CHECK(long_label->meta.label.size() <= 63);
}

TEST(fork_session_copies_the_first_exchanges_into_a_new_linked_session) {
    Scratch dir("fork");
    const std::string sessions = dir.sub("s");
    const std::string parent = write_session(sessions, "20261222-100000-aaaa", sample_conversation());
    REQUIRE(!parent.empty());
    const std::string parent_text = read_text_file(parent).value_or("");
    ag::SessionMeta child = make_meta("ignored", "/work/b");
    child.model = "child-model";
    child.label = "  try \n vulkan  ";
    std::string err;

    // Branch after the first turn.
    auto forked = ag::fork_session(sessions, parent, child, 1, &err);
    REQUIRE(forked.has_value());
    CHECK_EQ(forked->meta.parent_session, std::string("20261222-100000-aaaa"));
    CHECK_EQ(forked->meta.branch_point, 1);
    CHECK_EQ(forked->parent_turns, 2);
    CHECK_EQ(forked->meta.label, std::string("try vulkan"));
    CHECK(forked->meta.id != "ignored");
    CHECK(forked->meta.id != "20261222-100000-aaaa");
    CHECK_EQ(forked->path, sessions + "/" + forked->meta.id + ".jsonl");
    REQUIRE(forked->messages.size() == 4);
    CHECK_EQ(forked->messages[0].content, std::string("Why does it stutter?\nAnd is it hot?"));
    CHECK_EQ(forked->messages[3].content, std::string("It averages 58 fps."));
    forked->file.reset();  // closes the file; every line is already written
    auto loaded = ag::load_session(forked->path, &err);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->messages.size() == 4);
    CHECK_EQ(loaded->meta.parent_session, std::string("20261222-100000-aaaa"));
    CHECK_EQ(loaded->meta.branch_point, 1);
    CHECK_EQ(loaded->meta.label, std::string("try vulkan"));
    CHECK_EQ(loaded->meta.workspace, std::string("/work/b"));  // the header comes from `child`
    CHECK_EQ(loaded->meta.model, std::string("child-model"));
    REQUIRE(loaded->messages[1].tool_calls.size() == 1);
    CHECK_EQ(loaded->messages[1].tool_calls[0].name, std::string("frame_stats"));
    CHECK_EQ(loaded->messages[1].reasoning, std::string("Check frame stats first."));
    CHECK_EQ(loaded->messages[2].tool_call_id, std::string("call_1"));
    CHECK_EQ(read_text_file(parent).value_or(""), parent_text);  // the parent is only read

    // 0 means the end; a turn that is not there is an error and leaves nothing behind.
    auto whole = ag::fork_session(sessions, parent, child, 0, &err);
    REQUIRE(whole.has_value());
    CHECK_EQ(whole->messages.size(), size_t(8));
    CHECK_EQ(whole->meta.branch_point, 2);
    CHECK(whole->meta.id != forked->meta.id);
    const size_t files_before = list_directory(sessions).size();
    CHECK(!ag::fork_session(sessions, parent, child, 3, &err).has_value());
    CHECK(contains(err, "turn 3 does not exist"));
    CHECK(contains(err, "has 2 turns"));
    CHECK_EQ(list_directory(sessions).size(), files_before);

    // A session with nothing in it, and one that cannot be read.
    const std::string empty = write_session(sessions, "20261222-100001-aaaa", {});
    CHECK(!ag::fork_session(sessions, empty, child, 0, &err).has_value());
    CHECK(contains(err, "nothing to branch"));
    CHECK(!ag::fork_session(sessions, dir.sub("missing.jsonl"), child, 0, &err).has_value());
    CHECK(!err.empty());

    // Undone exchanges do not count and are not copied.
    std::string create_err;
    auto undone = ag::SessionFile::create(sessions, make_meta("20261222-100002-aaaa"), &create_err);
    REQUIRE(undone != nullptr);
    for (const char* q : {"a", "b", "c"}) {
        CHECK(undone->write_message(user_msg(q)));
        CHECK(undone->write_message(assistant_msg(std::string("re: ") + q)));
    }
    CHECK(undone->write_undo());
    auto after_undo = ag::fork_session(sessions, undone->path(), child, 0, &err);
    REQUIRE(after_undo.has_value());
    CHECK_EQ(after_undo->meta.branch_point, 2);
    REQUIRE(after_undo->messages.size() == 4);
    CHECK_EQ(after_undo->messages[2].content, std::string("b"));

    // A tool call that never got its result is closed in the branch, so the branch is a valid conversation.
    const std::string cut = write_session(
        sessions, "20261222-100003-aaaa",
        {user_msg("measure"), assistant_msg("", "", {make_call("call_9", "frame_stats", json::Value::object())})});
    auto repaired = ag::fork_session(sessions, cut, child, 0, &err);
    REQUIRE(repaired.has_value());
    REQUIRE(repaired->messages.size() == 3);
    CHECK_EQ(repaired->messages[2].tool_call_id, std::string("call_9"));
    CHECK_EQ(repaired->messages[2].content, std::string(ag::kInterruptedToolResult));

    // A branch can be branched again: its parent is the branch.
    auto grandchild = ag::fork_session(sessions, forked->path, child, 0, &err);
    REQUIRE(grandchild.has_value());
    CHECK_EQ(grandchild->meta.parent_session, forked->meta.id);
    CHECK_EQ(grandchild->meta.branch_point, 1);
}

TEST(branch_arguments_split_into_label_and_turn) {
    ag::BranchArgs a = ag::parse_branch_args("");
    CHECK(a.error.empty());
    CHECK(a.label.empty());
    CHECK_EQ(a.turn, 0);  // the end of the conversation

    a = ag::parse_branch_args("try vulkan 2");
    CHECK_EQ(a.label, std::string("try vulkan"));
    CHECK_EQ(a.turn, 2);
    a = ag::parse_branch_args("2");
    CHECK(a.label.empty());
    CHECK_EQ(a.turn, 2);
    a = ag::parse_branch_args("v2");
    CHECK_EQ(a.label, std::string("v2"));  // not a whole number: a label
    CHECK_EQ(a.turn, 0);
    a = ag::parse_branch_args("  spaced   out  3  ");
    CHECK_EQ(a.label, std::string("spaced out"));
    CHECK_EQ(a.turn, 3);
    a = ag::parse_branch_args("2 then 5");
    CHECK_EQ(a.label, std::string("2 then"));  // only the last word can be the turn
    CHECK_EQ(a.turn, 5);

    for (const char* bad : {"0", "label 0", "99999999999999999999", "x 2000000"}) {
        a = ag::parse_branch_args(bad);
        CHECK(!a.error.empty());
    }
}

TEST(session_tree_draws_parents_children_and_marks_the_active_session) {
    Scratch dir("tree");
    const std::string sessions = dir.sub("s");
    REQUIRE(!write_branch(sessions, "20261222-100000-aaaa", "2026-12-22T10:00:00Z", "", 0, "", sample_conversation()).empty());
    REQUIRE(!write_branch(sessions, "20261222-100100-aaab", "2026-12-22T10:01:00Z", "20261222-100000-aaaa", 1, "alpha",
                          first_exchange_of_sample()).empty());
    REQUIRE(!write_branch(sessions, "20261222-100200-aaac", "2026-12-22T10:02:00Z", "20261222-100100-aaab", 1, "deep",
                          {user_msg("one more"), assistant_msg("ok")}).empty());
    REQUIRE(!write_branch(sessions, "20261222-100300-aaad", "2026-12-22T10:03:00Z", "20261222-100000-aaaa", 2, "beta",
                          sample_conversation()).empty());
    REQUIRE(!write_branch(sessions, "20261222-100400-bbbb", "2026-12-22T10:04:00Z", "", 0, "",
                          {user_msg("an unrelated session")}).empty());
    const std::vector<ag::SessionSummary> list = ag::list_sessions(sessions);
    REQUIRE(list.size() == 5);

    const std::string root_line = "20261222-100000-aaaa  2 turns  \"Why does it stutter? And is it hot?\"\n";
    const std::string a_line = "20261222-100100-aaab  [alpha]  from turn 1  1 turn\n";
    const std::string deep_line = "20261222-100200-aaac  [deep]  from turn 1  1 turn\n";
    const std::string beta_line = "20261222-100300-aaad  [beta]  from turn 2  2 turns\n";

    // From the deepest branch: the whole family, ancestors first, the active session marked.
    CHECK_EQ(ag::format_session_tree(list, "20261222-100200-aaac"),
             "  " + root_line + "  |-- " + a_line + "* |   `-- " + deep_line + "  `-- " + beta_line);
    // Another member of the family draws the same tree with the mark elsewhere.
    CHECK_EQ(ag::format_session_tree(list, "20261222-100000-aaaa"),
             "* " + root_line + "  |-- " + a_line + "  |   `-- " + deep_line + "  `-- " + beta_line);
    CHECK_EQ(ag::format_session_tree(list, "20261222-100300-aaad"),
             "  " + root_line + "  |-- " + a_line + "  |   `-- " + deep_line + "* `-- " + beta_line);
    // A session with no relatives is a tree of one, and the unrelated one is not in the family above.
    CHECK_EQ(ag::format_session_tree(list, "20261222-100400-bbbb"), "* 20261222-100400-bbbb  1 turn  \"an unrelated session\"\n");
    // Not saved (yet): nothing to draw.
    CHECK(ag::format_session_tree(list, "20261222-999999-zzzz").empty());
    CHECK(ag::format_session_tree({}, "x").empty());

    // A branch whose parent was deleted becomes the root of what is left, and says so.
    REQUIRE(!write_branch(sessions, "20261222-100500-cccc", "2026-12-22T10:05:00Z", "20261222-000000-gone", 2, "lost",
                          {user_msg("orphan")}).empty());
    const std::string orphan = ag::format_session_tree(ag::list_sessions(sessions), "20261222-100500-cccc");
    CHECK(contains(orphan, "* 20261222-100500-cccc  [lost]  from turn 2  1 turn"));
    CHECK(contains(orphan, "(branched from 20261222-000000-gone, no longer saved)"));
    CHECK_EQ(split_lines(orphan).size(), size_t(1));

    // Two files that name each other as parent do not loop.
    REQUIRE(!write_branch(sessions, "20261222-100600-x1", "2026-12-22T10:06:00Z", "20261222-100700-x2", 1, "", {user_msg("x1")}).empty());
    REQUIRE(!write_branch(sessions, "20261222-100700-x2", "2026-12-22T10:07:00Z", "20261222-100600-x1", 1, "", {user_msg("x2")}).empty());
    const std::string cycle = ag::format_session_tree(ag::list_sessions(sessions), "20261222-100600-x1");
    CHECK_EQ(split_lines(cycle).size(), size_t(2));
    CHECK(contains(cycle, "20261222-100600-x1"));
    CHECK(contains(cycle, "20261222-100700-x2"));
}

TEST(agent_branch_forks_a_mid_conversation_turn_and_both_sessions_resume_independently) {
    Scratch ws("branch-ws"), sessions("branch-sessions");
    ScriptedModel model;
    model.replies = {text_reply("Answer one."),      text_reply("Answer two."),       text_reply("Branch answer."),
                     text_reply("Parent continues."), text_reply("Child continues.")};
    REQUIRE(model.start());
    AgentRig rig(ws.str(), model.url());
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    agent.enable_sessions(sessions.sub("s"));
    Recorder rec;
    std::atomic<bool> cancel{false};
    CHECK(agent.run("first question", rec, &cancel).error.empty());
    CHECK(agent.run("second question", rec, &cancel).error.empty());
    const std::string parent_id = agent.session_id();
    const std::string parent_path = agent.session_path();
    REQUIRE(!parent_path.empty());
    const std::string parent_before = read_text_file(parent_path).value_or("");
    CHECK(agent.parent_session().empty());

    // /branch at turn 1 of 2.
    const ag::BranchResult b = agent.branch("  try   vulkan ", 1);
    REQUIRE(b.ok);
    CHECK_EQ(b.parent_id, parent_id);
    CHECK_EQ(b.branch_point, 1);
    CHECK_EQ(b.parent_turns, 2);
    CHECK_EQ(b.label, std::string("try vulkan"));
    CHECK_EQ(b.messages, size_t(2));
    CHECK(b.session_id != parent_id);
    CHECK_EQ(agent.session_id(), b.session_id);  // the branch is the active session now
    CHECK_EQ(agent.parent_session(), parent_id);
    CHECK_EQ(agent.branch_point(), 1);
    CHECK_EQ(agent.branch_label(), std::string("try vulkan"));
    REQUIRE(agent.history().size() == 2);
    CHECK_EQ(agent.history()[0].content, std::string("first question"));
    CHECK_EQ(agent.history()[1].content, std::string("Answer one."));
    CHECK_EQ(agent.stats().turns, 1);
    const std::string child_path = agent.session_path();
    CHECK(child_path != parent_path);
    CHECK_EQ(ag::session_id_from_path(child_path), b.session_id);
    CHECK_EQ(read_text_file(parent_path).value_or(""), parent_before);  // the parent file was not touched
    CHECK(contains(agent.session_meta().label, "try vulkan"));

    // The model sees the branch's history only.
    CHECK(agent.run("branch question", rec, &cancel).error.empty());
    const std::vector<std::string> bodies = model.bodies();
    REQUIRE(bodies.size() == 3);
    CHECK(contains(bodies[2], "first question"));
    CHECK(contains(bodies[2], "Answer one."));
    CHECK(contains(bodies[2], "branch question"));
    CHECK(!contains(bodies[2], "second question"));
    CHECK(!contains(bodies[2], "Answer two."));

    std::string err;
    auto child_file = ag::load_session(child_path, &err);
    REQUIRE(child_file.has_value());
    CHECK_EQ(child_file->messages.size(), size_t(4));  // two copied, two new
    CHECK_EQ(child_file->meta.parent_session, parent_id);
    CHECK_EQ(ag::load_session(parent_path, &err)->messages.size(), size_t(4));  // the parent still ends after turn 2

    // The parent resumes on its own: it knows nothing of the branch.
    ag::Agent parent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    parent.enable_sessions(sessions.sub("s"));
    REQUIRE(parent.resume(parent_path, &err));
    CHECK_EQ(parent.session_id(), parent_id);
    CHECK(parent.parent_session().empty());
    CHECK_EQ(parent.history().size(), size_t(4));
    CHECK(parent.run("parent follow-up", rec, &cancel).error.empty());
    REQUIRE(model.bodies().size() == 4);
    CHECK(contains(model.bodies()[3], "second question"));
    CHECK(contains(model.bodies()[3], "Answer two."));
    CHECK(!contains(model.bodies()[3], "branch question"));

    // And so does the branch.
    ag::Agent child(rig.cfg, rig.registry, rig.shell, rig.workspace);
    child.enable_sessions(sessions.sub("s"));
    REQUIRE(child.resume(child_path, &err));
    CHECK_EQ(child.session_id(), b.session_id);
    CHECK_EQ(child.parent_session(), parent_id);
    CHECK_EQ(child.branch_point(), 1);
    CHECK_EQ(child.branch_label(), std::string("try vulkan"));
    CHECK_EQ(child.history().size(), size_t(4));
    CHECK(child.run("child follow-up", rec, &cancel).error.empty());
    REQUIRE(model.bodies().size() == 5);
    CHECK(contains(model.bodies()[4], "branch question"));
    CHECK(contains(model.bodies()[4], "Branch answer."));
    CHECK(!contains(model.bodies()[4], "second question"));
    CHECK(!contains(model.bodies()[4], "parent follow-up"));
    CHECK_EQ(ag::load_session(parent_path, &err)->messages.size(), size_t(6));
    CHECK_EQ(ag::load_session(child_path, &err)->messages.size(), size_t(6));

    // /tree from either side.
    const auto listed = ag::list_sessions(sessions.sub("s"));
    CHECK_EQ(listed.size(), size_t(2));
    const std::string from_child = ag::format_session_tree(listed, b.session_id);
    const std::string from_parent = ag::format_session_tree(listed, parent_id);
    CHECK(contains(from_child, "* |-- " + b.session_id) || contains(from_child, "* `-- " + b.session_id));
    CHECK(contains(from_child, "[try vulkan]  from turn 1  3 turns"));
    CHECK(contains(from_parent, "* " + parent_id + "  3 turns"));
    // A restart finds the same family.
    CHECK_EQ(split_lines(from_child).size(), size_t(2));
    CHECK_EQ(split_lines(from_parent).size(), size_t(2));
    model.ts.stop();
}

TEST(agent_branch_defaults_to_the_end_and_refuses_what_cannot_be_branched) {
    Scratch ws("branch2-ws"), sessions("branch2-sessions");
    ScriptedModel model;
    model.replies = {text_reply("one"), text_reply("two")};
    REQUIRE(model.start());
    AgentRig rig(ws.str(), model.url());
    std::atomic<bool> cancel{false};
    Recorder rec;

    // Without saved sessions there is nothing to fork.
    {
        ag::Agent unsaved(rig.cfg, rig.registry, rig.shell, rig.workspace);
        const ag::BranchResult r = unsaved.branch("x");
        CHECK(!r.ok);
        CHECK(contains(r.error, "saved sessions"));
    }

    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    agent.enable_sessions(sessions.sub("s"));
    const std::string first_id = agent.session_id();
    ag::BranchResult r = agent.branch("early");
    CHECK(!r.ok);
    CHECK(contains(r.error, "nothing to branch"));
    CHECK_EQ(agent.session_id(), first_id);  // a refusal changes nothing

    CHECK(agent.run("question", rec, &cancel).error.empty());
    r = agent.branch("far", 5);
    CHECK(!r.ok);
    CHECK(contains(r.error, "turn 5 does not exist"));
    CHECK_EQ(agent.session_id(), first_id);
    CHECK_EQ(agent.history().size(), size_t(3));  // the system prompt, the question and the answer
    CHECK(agent.parent_session().empty());

    r = agent.branch("");  // no label, no turn: the whole conversation
    REQUIRE(r.ok);
    CHECK_EQ(r.branch_point, 1);
    CHECK_EQ(r.parent_turns, 1);
    CHECK(r.label.empty());
    CHECK_EQ(agent.history().size(), size_t(2));
    CHECK_EQ(agent.parent_session(), first_id);

    // A new conversation is nobody's branch.
    agent.clear();
    CHECK(agent.parent_session().empty());
    CHECK_EQ(agent.branch_point(), 0);
    CHECK(agent.branch_label().empty());
    CHECK(agent.session_meta().parent_session.empty());
    model.ts.stop();
}

TEST(session_listing_resume_and_branching_refuse_links_to_the_private_config) {
    Scratch ws("secret-sess-ws"), cfg("secret-sess-cfg"), sessions("secret-sess-dir");
    // A config that happens to read like a session (a header and a prompt), with the key where a listing shows it.
    const std::string header = json::obj({{"type", "session"},
                                          {"version", 1},
                                          {"id", "leak"},
                                          {"created", "2026-12-22T10:00:00Z"},
                                          {"workspace", "/work/a"},
                                          {"provider", "local"},
                                          {"model", "m"},
                                          {"parent_session", "20261222-100000-aaaa"},
                                          {"branch_point", 1},
                                          {"label", kDummyKey}})
                                   .dump();
    const std::string prompt = json::obj({{"type", "message"}, {"role", "user"}, {"t", 1}, {"content", kDummyKey}}).dump();
    const std::string reply = json::obj({{"type", "message"}, {"role", "assistant"}, {"t", 2}, {"content", "ok"}}).dump();
    cfg.write("config.json", header + "\n" + prompt + "\n" + reply + "\n");
    const std::string cfg_path = cfg.sub("config.json");
    const tools::Workspace guard(ws.str(), false, {cfg_path});

    const std::string dir = sessions.sub("s");
    const std::string real_id = "20261222-100000-aaaa";
    REQUIRE(!write_session(dir, real_id, sample_conversation()).empty());
    const std::string link = dir + "/20261222-100100-link.jsonl";
    const std::string hard = dir + "/20261222-100200-hard.jsonl";
    fs::create_symlink(cfg_path, link);
    fs::create_hard_link(cfg_path, hard);

    // Unguarded, both links list as branches of the real session, key and all.
    const std::vector<ag::SessionSummary> open = ag::list_sessions(dir);
    REQUIRE(open.size() == 3);
    CHECK(contains(ag::format_session_tree(open, real_id), kDummyKey));
    // Guarded, they are not there at all.
    const std::vector<ag::SessionSummary> shown = ag::list_sessions(dir, &guard);
    REQUIRE(shown.size() == 1);
    CHECK_EQ(shown[0].id, real_id);
    CHECK(!contains(ag::format_session_list(shown, ""), kDummyKey));
    CHECK(!contains(ag::format_session_tree(shown, real_id), kDummyKey));

    // fork_session will not read one as a parent, and creates nothing.
    std::string err;
    const ag::SessionMeta child = make_meta("20261222-110000-zzzz");
    for (const std::string& parent : {link, hard, cfg_path}) {
        CHECK(!ag::fork_session(dir, parent, child, 0, &err, &guard).has_value());
        CHECK(contains(err, "private config file"));
    }
    CHECK_EQ(list_directory(dir).size(), size_t(3));
    const std::string other = sessions.sub("other");
    auto leaked = ag::fork_session(other, link, child, 0, &err);  // what the guard is for
    REQUIRE(leaked.has_value());
    CHECK(contains(read_text_file(leaked->path).value_or(std::string()), kDummyKey));

    // An agent will not resume one either, so nothing is appended to the config and no key reaches the conversation.
    AgentRig rig(ws.str());
    rig.workspace = guard;
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    agent.enable_sessions(dir);
    const std::string before = read_text_file(cfg_path).value_or(std::string());
    for (const std::string& path : {link, hard, cfg_path}) {
        CHECK(!agent.resume(path, &err));
        CHECK(contains(err, "private config file"));
    }
    CHECK(agent.history().empty());
    CHECK_EQ(read_text_file(cfg_path).value_or(std::string()), before);

    // An ordinary session next to them resumes and branches as always.
    REQUIRE(agent.resume(dir + "/" + real_id + ".jsonl", &err));
    const ag::BranchResult b = agent.branch("fine", 1);
    REQUIRE(b.ok);
    CHECK_EQ(b.parent_id, real_id);
    CHECK(!contains(read_text_file(agent.session_path()).value_or(std::string()), kDummyKey));
}

// ---- executable extensions ---------------------------------------------------------------------------------------

namespace {

// The platform shell for a script's #! line (/bin/sh, or /system/bin/sh on Android).
std::string shebang() { return "#!" + proc::shell_path() + "\n"; }

// <root>/<rel>/extension.json plus an executable run.sh; returns the extension directory.
std::string write_extension(const Scratch& root, const std::string& rel, const std::string& manifest,
                            const std::string& script) {
    root.write(rel + "/extension.json", manifest);
    root.write(rel + "/run.sh", shebang() + script);
    fs::permissions(root.sub(rel + "/run.sh"),
                    fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec | fs::perms::others_read |
                        fs::perms::others_exec);
    return root.sub(rel);
}

// An extension manifest with one read-only tool.
std::string simple_manifest(const std::string& name, const std::string& tool, const std::string& extra = std::string()) {
    return "{\"name\":\"" + name + "\",\"description\":\"from " + tool + "\",\"executable\":\"./run.sh\"," + extra +
           "\"tools\":[{\"name\":\"" + tool + "\",\"description\":\"d\",\"read_only\":true}]}";
}

// Answers according to the tool that is called; the default branch echoes the request back as `data`.
constexpr const char* kProtocolScript = R"SH(req=$(cat)
case "$req" in
  *'"tool":"fail"'*) printf '%s\n' '{"ok":false,"error":"boom"}' ;;
  *'"tool":"crash"'*) echo "something broke" >&2; exit 3 ;;
  *'"tool":"garbage"'*) echo "not json at all" ;;
  *'"tool":"slow"'*) sleep 5; printf '%s\n' '{"ok":true}' ;;
  *'"tool":"noisy"'*) echo "a log line"; printf '%s\n' '{"ok":true,"text":"after the log\nsecond line"}' ;;
  *'"tool":"empty"'*) ;;
  *) printf '{"ok":true,"text":"cwd=%s ws=%s ext=%s","data":%s}\n' "$(pwd)" "$SLEDGE_WORKSPACE" "$SLEDGE_EXTENSION_DIR" "$req" ;;
esac
)SH";

constexpr const char* kProtocolManifest = R"JSON({
  // comments and trailing commas are fine in a manifest
  "name": "proto",
  "description": "Protocol test extension",
  "executable": "./run.sh",
  "timeout_sec": 3,
  "tools": [
    {"name": "echo", "description": "Echo the request", "read_only": true,
     "parameters": {"type": "object", "properties": {"msg": {"type": "string"}, "count": {"type": "integer"}}, "required": ["msg"]}},
    {"name": "change", "description": "Changes things"},
    {"name": "fail", "description": "Always fails", "mutating": false},
    {"name": "crash", "description": "Exits 3", "mutating": false},
    {"name": "garbage", "description": "Not JSON", "mutating": false},
    {"name": "slow", "description": "Too slow", "mutating": false},
    {"name": "noisy", "description": "Logs first", "mutating": false},
    {"name": "empty", "description": "Says nothing", "mutating": false},
    {"name": "read_file", "description": "Tries to replace a built-in", "mutating": false},
  ],
})JSON";

// An observer that answers approval questions.
struct Approver : Recorder {
    bool answer = true;
    std::vector<std::string> asked;
    bool approve(const ag::ToolCall&, const std::string& action) override {
        asked.push_back(action);
        return answer;
    }
};

}  // namespace

TEST(extensions_are_discovered_with_workspace_global_and_package_precedence) {
    Scratch ws("ext-disc-ws"), home("ext-disc-home");
    write_extension(ws, ".sledge/extensions/shared", simple_manifest("shared", "t_ws"), "echo '{}'\n");
    write_extension(home, ".sledge/extensions/shared", simple_manifest("shared", "t_global"), "echo '{}'\n");
    write_extension(home, ".sledge/extensions/only_global", simple_manifest("only_global", "t_only_global"), "echo '{}'\n");
    write_extension(home, ".sledge/packages/gfx/extensions/shared", simple_manifest("shared", "t_pkg_shared"), "echo '{}'\n");
    write_extension(home, ".sledge/packages/gfx/extensions/pkg_only", simple_manifest("pkg_only", "t_pkg"), "echo '{}'\n");
    write_extension(home, ".sledge/packages/aaa/extensions/pkg_first", simple_manifest("pkg_first", "t_aaa"), "echo '{}'\n");
    home.write(".sledge/packages/.install-123-abcd/extensions/half/extension.json", simple_manifest("half", "t_half"));  // an install in progress
    home.write(".sledge/extensions/not_a_dir.txt", "ignored");
    fs::create_directories(fs::path(home.str()) / ".sledge/extensions/no_manifest");

    const tools::Workspace guard(ws.str());
    tools::ExtensionSet set = tools::discover_extensions(ws.str(), home.str(), &guard);
    CHECK(set.warnings.empty());  // an override is not a problem
    REQUIRE(set.extensions.size() == 4);
    const std::vector<std::pair<std::string, std::string>> expected = {{"shared", "workspace"},
                                                                       {"only_global", "global"},
                                                                       {"pkg_first", "package aaa"},
                                                                       {"pkg_only", "package gfx"}};
    for (size_t i = 0; i < expected.size() && i < set.extensions.size(); ++i) {
        CHECK_EQ(set.extensions[i].name, expected[i].first);
        CHECK_EQ(set.extensions[i].source, expected[i].second);
    }
    REQUIRE(set.extensions[0].tools.size() == 1);
    CHECK_EQ(set.extensions[0].tools[0].name, std::string("t_ws"));  // the workspace one, not the global or package copy
    CHECK_EQ(set.extensions[0].description, std::string("from t_ws"));
    CHECK_EQ(set.extensions[0].dir, fs::canonical(ws.sub(".sledge/extensions/shared")).string());

    // With no workspace extensions the global copy wins, then the package's. Within a source they come by name.
    Scratch bare("ext-disc-bare");
    set = tools::discover_extensions(bare.str(), home.str(), &guard);
    REQUIRE(set.extensions.size() == 4);
    CHECK_EQ(set.extensions[0].name, std::string("only_global"));
    CHECK_EQ(set.extensions[1].name, std::string("shared"));
    CHECK_EQ(set.extensions[1].source, std::string("global"));
    REQUIRE(set.extensions[1].tools.size() == 1);
    CHECK_EQ(set.extensions[1].tools[0].name, std::string("t_global"));

    // Two extensions of one source with one name: the second is a mistake.
    write_extension(ws, ".sledge/extensions/dup_a", simple_manifest("dup", "t_a"), "echo '{}'\n");
    write_extension(ws, ".sledge/extensions/dup_b", simple_manifest("dup", "t_b"), "echo '{}'\n");
    set = tools::discover_extensions(ws.str(), home.str(), &guard);
    REQUIRE(set.warnings.size() == 1);
    CHECK(contains(set.warnings[0], "another workspace extension is already named 'dup'"));
    CHECK(contains(set.warnings[0], "dup_b/extension.json"));
}

TEST(extension_manifests_report_what_is_wrong_and_load_what_is_right) {
    Scratch ws("ext-manifest-ws"), home("ext-manifest-home");
    ws.write(".sledge/extensions/badjson/extension.json", "{ not json");
    ws.write(".sledge/extensions/array/extension.json", "[1, 2]");
    write_extension(ws, ".sledge/extensions/noexe", "{\"name\":\"noexe\",\"executable\":\"./missing.sh\",\"hooks\":[\"pre_tool\"]}", "");
    fs::remove(ws.sub(".sledge/extensions/noexe/run.sh"));
    write_extension(ws, ".sledge/extensions/notexec", "{\"name\":\"notexec\",\"executable\":\"./run.sh\",\"hooks\":[\"pre_tool\"]}", "");
    fs::permissions(ws.sub(".sledge/extensions/notexec/run.sh"), fs::perms::owner_read | fs::perms::owner_write);
    write_extension(ws, ".sledge/extensions/nothing", "{\"name\":\"nothing\",\"executable\":\"./run.sh\"}", "");
    write_extension(ws, ".sledge/extensions/noname", "{\"executable\":\"./run.sh\",\"tools\":[{\"name\":\"from_dir\"}]}", "");
    write_extension(ws, ".sledge/extensions/odd",
                    R"({"name":"odd","executable":"./run.sh","timeout_sec":9999,
                        "tools":[{"name":"bad name!"},{"name":"ok_tool","parameters":{"properties":{"a":{"type":"string"}}}},
                                 {"name":"ok_tool","description":"again"},{"name":"bad_schema","parameters":5}],
                        "hooks":["pre_tool","on_save","pre_tool",7]})",
                    "");
    write_extension(ws, ".sledge/extensions/slowpoke", R"({"name":"slowpoke","executable":"./run.sh","timeout_sec":0,"hooks":["post_tool"]})", "");

    const tools::Workspace guard(ws.str());
    const tools::ExtensionSet set = tools::discover_extensions(ws.str(), home.str(), &guard);
    std::string all_warnings;
    for (const std::string& w : set.warnings) all_warnings += w + "\n";

    CHECK(contains(all_warnings, "badjson/extension.json: "));  // the parser's message follows the path
    CHECK(contains(all_warnings, "array/extension.json: not a JSON object"));
    CHECK(contains(all_warnings, "executable './missing.sh' not found"));
    CHECK(contains(all_warnings, "executable './run.sh' is not executable"));
    CHECK(contains(all_warnings, "nothing/extension.json: declares no tools or hooks"));
    CHECK(contains(all_warnings, "tool 'bad name!' skipped"));
    CHECK(contains(all_warnings, "tool 'ok_tool' is declared twice"));
    CHECK(contains(all_warnings, "tool 'bad_schema': \"parameters\" must be a JSON Schema object"));
    CHECK(contains(all_warnings, "unknown hook \"on_save\""));
    CHECK(contains(all_warnings, "unknown hook 7"));

    // What survived: noname (named after its directory), odd, slowpoke.
    std::vector<std::string> names;
    for (const tools::Extension& e : set.extensions) names.push_back(e.name);
    std::sort(names.begin(), names.end());
    CHECK_EQ(join(names, ","), std::string("noname,odd,slowpoke"));
    for (const tools::Extension& e : set.extensions) {
        if (e.name == "noname") {
            REQUIRE(e.tools.size() == 1);
            CHECK_EQ(e.tools[0].name, std::string("from_dir"));
            CHECK_EQ(e.tools[0].description, std::string("Tool from_dir from extension noname"));  // no description at all
            CHECK_EQ(e.timeout_sec, tools::kExtensionDefaultTimeoutSec);
            CHECK_EQ(e.tools[0].parameters["type"].as_string(), std::string("object"));  // a default schema
            CHECK(e.tools[0].parameters["properties"].is_object());
        } else if (e.name == "odd") {
            REQUIRE(e.tools.size() == 2);  // ok_tool once, bad_schema
            CHECK_EQ(e.tools[0].name, std::string("ok_tool"));
            CHECK_EQ(e.tools[0].parameters["type"].as_string(), std::string("object"));  // filled in
            CHECK_EQ(e.tools[0].parameters["properties"]["a"]["type"].as_string(), std::string("string"));
            CHECK_EQ(e.tools[1].name, std::string("bad_schema"));
            CHECK_EQ(e.hooks.size(), size_t(1));
            CHECK_EQ(e.hooks[0], std::string("pre_tool"));
            CHECK_EQ(e.timeout_sec, tools::kExtensionMaxTimeoutSec);  // clamped
        } else if (e.name == "slowpoke") {
            CHECK_EQ(e.timeout_sec, 1);  // clamped up
            CHECK(e.tools.empty());
            CHECK_EQ(e.hooks.size(), size_t(1));
        }
    }
}

TEST(extension_tools_need_approval_unless_the_manifest_says_they_change_nothing) {
    Scratch ws("ext-flags-ws"), home("ext-flags-home");
    write_extension(ws, ".sledge/extensions/flags",
                    R"({"name":"flags","executable":"./run.sh","tools":[
                        {"name":"t_default"},
                        {"name":"t_ro","read_only":true},
                        {"name":"t_mut_false","mutating":false},
                        {"name":"t_both","read_only":true,"mutating":true},
                        {"name":"t_ro_false","read_only":false},
                        {"name":"t_conflict","mutating":false,"read_only":false},
                        {"name":"t_string_flag","read_only":"yes"}]})",
                    "");
    write_extension(ws, ".sledge/extensions/quiet",
                    R"({"name":"quiet","executable":"./run.sh","read_only":true,"tools":[
                        {"name":"q_default"},{"name":"q_mut","mutating":true},{"name":"q_ro_false","read_only":false}]})",
                    "");
    const tools::Workspace guard(ws.str());
    const tools::ExtensionSet set = tools::discover_extensions(ws.str(), home.str(), &guard);
    REQUIRE(set.extensions.size() == 2);
    std::map<std::string, bool> mutating;
    for (const tools::Extension& e : set.extensions) {
        for (const tools::ExtensionTool& t : e.tools) mutating[t.name] = t.mutating;
    }
    CHECK(mutating["t_default"]);        // undeclared: asks
    CHECK(!mutating["t_ro"]);
    CHECK(!mutating["t_mut_false"]);
    CHECK(mutating["t_both"]);           // any statement that it changes things wins
    CHECK(mutating["t_ro_false"]);
    CHECK(mutating["t_conflict"]);
    CHECK(mutating["t_string_flag"]);    // not a boolean: not a declaration
    CHECK(!mutating["q_default"]);       // read_only on the extension covers its tools...
    CHECK(mutating["q_mut"]);            // ...unless a tool says otherwise
    CHECK(mutating["q_ro_false"]);

    // The registry turns that into approval rules.
    tools::ToolRegistry reg = tools::build_default_registry();
    CHECK(tools::register_extensions(reg, set).empty());
    CHECK(reg.approval_reason("t_default", json::Value::object()).size() > 0);
    CHECK(reg.approval_reason("t_ro", json::Value::object()).empty());
    CHECK(reg.approval_reason("q_default", json::Value::object()).empty());
    const std::string why = reg.approval_reason("t_default", json::obj({{"x", 1}}));
    CHECK(contains(why, "run extension tool t_default (flags, from workspace)"));
    CHECK(contains(why, R"({"x":1})"));
}

TEST(extension_tools_run_through_the_registry_with_the_documented_protocol) {
    Scratch ws("ext-run-ws"), home("ext-run-home");
    write_extension(ws, ".sledge/extensions/proto", kProtocolManifest, kProtocolScript);
    const ScopedEnv h("HOME", home.str());
    const tools::Workspace guard(ws.str());
    const tools::ExtensionSet set = tools::discover_extensions(ws.str(), home.str(), &guard);
    CHECK(set.warnings.empty());
    REQUIRE(set.extensions.size() == 1);

    tools::ToolRegistry reg = tools::build_default_registry();
    const std::string builtin_read_file = reg.find("read_file")->description;
    const std::vector<std::string> warnings = tools::register_extensions(reg, set);
    REQUIRE(warnings.size() == 1);  // a tool never replaces a built-in
    CHECK(contains(warnings[0], "extension proto: tool 'read_file' skipped"));
    CHECK_EQ(reg.find("read_file")->description, builtin_read_file);
    REQUIRE(reg.extensions().size() == 1);
    const tools::ExtensionInfo& info = reg.extensions()[0];
    CHECK_EQ(info.name, std::string("proto"));
    CHECK_EQ(info.source, std::string("workspace"));
    CHECK_EQ(join(info.tools, ","), std::string("echo,change,fail,crash,garbage,slow,noisy,empty"));
    CHECK(info.hooks.empty());
    for (const char* name : {"echo", "change", "fail"}) CHECK(reg.find(name) != nullptr);
    CHECK_EQ(reg.find("echo")->description, std::string("Echo the request"));

    DeviceShell shell;
    tools::ToolEnv env{shell, guard, nullptr, nullptr};

    // The request carries the tool, the arguments (coerced to the manifest's schema) and the workspace; the program
    // runs in the workspace and knows where it and the extension are.
    tools::ToolResult r = reg.call("echo", json::obj({{"msg", "hi"}, {"count", "3"}}), env);
    CHECK(r.ok);
    const json::Value& request = r.data["data"];
    CHECK_EQ(request["kind"].as_string(), std::string("tool"));
    CHECK_EQ(request["tool"].as_string(), std::string("echo"));
    CHECK_EQ(request["arguments"]["msg"].as_string(), std::string("hi"));
    CHECK(request["arguments"]["count"].is_int());
    CHECK_EQ(request["arguments"]["count"].as_int(), 3);
    CHECK_EQ(request["workspace"].as_string(), guard.root());
    const std::string text = r.data["text"].as_string();
    CHECK(contains(text, "cwd=" + guard.root() + " "));
    CHECK(contains(text, "ws=" + guard.root() + " "));
    CHECK(contains(text, "ext=" + set.extensions[0].dir));
    CHECK(contains(r.summary, "cwd="));  // a one-line summary of the text
    CHECK(!r.data.contains("error"));

    r = reg.call("echo", json::Value::object(), env);  // the schema's required argument is checked before anything runs
    CHECK(!r.ok);
    CHECK(contains(r.data["error"].as_string(), "missing required argument 'msg'"));

    r = reg.call("fail", json::Value::object(), env);
    CHECK(!r.ok);
    CHECK_EQ(r.data["error"].as_string(), std::string("boom"));
    CHECK_EQ(r.summary, std::string("error: boom"));

    r = reg.call("crash", json::Value::object(), env);
    CHECK(!r.ok);
    CHECK(contains(r.data["error"].as_string(), "extension proto failed (exit 3)"));
    CHECK(contains(r.data["error"].as_string(), "something broke"));  // from stderr

    r = reg.call("garbage", json::Value::object(), env);
    CHECK(!r.ok);
    CHECK(contains(r.data["error"].as_string(), "answered with invalid JSON"));
    CHECK(contains(r.data["error"].as_string(), "not json at all"));

    r = reg.call("noisy", json::Value::object(), env);  // it logged before it answered: the last line is the answer
    CHECK(r.ok);
    CHECK_EQ(r.data["text"].as_string(), std::string("after the log\nsecond line"));
    CHECK_EQ(r.summary, std::string("second line"));

    r = reg.call("empty", json::Value::object(), env);  // no output at all is an empty answer
    CHECK(r.ok);
    CHECK_EQ(r.data["text"].as_string(), std::string());
    CHECK_EQ(r.summary, std::string("done"));

    // A program that takes longer than its timeout (1 s here) is stopped, with everything it started.
    const int64_t before = monotonic_ms();
    r = reg.call("slow", json::Value::object(), env);
    CHECK(!r.ok);
    CHECK(contains(r.data["error"].as_string(), "extension proto timed out after 3 s"));
    CHECK(monotonic_ms() - before < 6000);

    // Cancelling (Ctrl+C) stops it too.
    std::atomic<bool> cancel{true};
    tools::ToolEnv cancelled{shell, guard, &cancel, nullptr};
    r = reg.call("echo", json::obj({{"msg", "x"}}), cancelled);
    CHECK(!r.ok);
    CHECK(contains(r.data["error"].as_string(), "cancelled"));
}

TEST(agent_runs_extension_tools_and_a_pre_tool_hook_blocks_a_call) {
    Scratch ws("ext-agent-ws"), home("ext-agent-home"), sessions("ext-agent-sessions");
    ws.write("notes.txt", "hello notes\n");
    write_extension(ws, ".sledge/extensions/guard",
                    R"({"name":"guard","description":"Policy hooks","executable":"./run.sh","timeout_sec":10,
                        "tools":[{"name":"ping","description":"Answers pong","read_only":true},
                                 {"name":"change","description":"Changes something"}],
                        "hooks":["pre_tool","post_tool"]})",
                    R"SH(req=$(cat)
case "$req" in
  *'"kind":"hook"'*'"event":"pre_tool"'*'"tool":"write_file"'*) printf '%s\n' '{"allow":false,"reason":"writes are frozen"}' ;;
  *'"kind":"hook"'*'"event":"pre_tool"'*) printf '%s\n' '{"allow":true}' ;;
  *'"kind":"hook"'*'"event":"post_tool"'*) printf '%s\n' "$req" >> post.log; printf '%s\n' '{"notice":"logged"}' ;;
  *'"tool":"ping"'*) printf '%s\n' '{"ok":true,"text":"pong"}' ;;
  *'"tool":"change"'*) printf '%s\n' '{"ok":true,"text":"changed"}' ;;
  *) printf '%s\n' '{"ok":false,"error":"unexpected request"}' ;;
esac
)SH");
    const ScopedEnv h("HOME", home.str());
    ScriptedModel model;
    model.replies = {
        call_reply("", "Trying tools.",
                   {{"c1", "ping", "{}"},
                    {"c2", "write_file", R"({"path":"blocked.txt","content":"x"})"},
                    {"c3", "read_file", R"({"path":"notes.txt"})"}}),
        text_reply("Done."),
    };
    REQUIRE(model.start());
    AgentRig rig(ws.str(), model.url());
    rig.cfg.approval = "auto";  // so a refusal below can only be the hook's
    const tools::ExtensionSet set = tools::discover_extensions(ws.str(), home.str(), &rig.workspace);
    REQUIRE(set.extensions.size() == 1);
    CHECK(tools::register_extensions(rig.registry, set).empty());
    CHECK_EQ(rig.registry.extensions()[0].hooks.size(), size_t(2));

    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    agent.enable_sessions(sessions.sub("s"));
    Recorder rec;
    std::atomic<bool> cancel{false};
    const ag::RunResult res = agent.run("Use the tools", rec, &cancel);
    CHECK(res.error.empty());
    CHECK_EQ(res.tool_calls, 3);
    REQUIRE(rec.tool_names.size() == 3);
    CHECK_EQ(rec.tool_names[0], std::string("ping:ok"));
    CHECK_EQ(rec.tool_names[1], std::string("write_file:fail"));  // blocked by the hook, not run
    CHECK_EQ(rec.tool_names[2], std::string("read_file:ok"));
    CHECK(!path_exists(ws.sub("blocked.txt")));
    CHECK_EQ(std::count(rec.notices.begin(), rec.notices.end(), std::string("[guard] logged")), 2);  // ping and read_file

    // The model was told why.
    const std::vector<std::string> bodies = model.bodies();
    REQUIRE(bodies.size() == 2);
    CHECK(contains(tool_reply_in_request(bodies[1], "c1"), "pong"));
    CHECK(contains(tool_reply_in_request(bodies[1], "c2"), "blocked by extension guard: writes are frozen"));
    CHECK(contains(tool_reply_in_request(bodies[1], "c3"), "hello notes"));
    // ...and the session records the refusal.
    std::string err;
    auto saved = ag::load_session(agent.session_path(), &err);
    REQUIRE(saved.has_value());
    bool refusal_saved = false;
    for (const ag::Message& m : saved->messages) {
        if (m.tool_call_id == "c2") {
            refusal_saved = !m.ok && m.summary == "blocked by extension guard";
        }
    }
    CHECK(refusal_saved);

    // post_tool hooks got the calls that ran, with their results, and none for the blocked one.
    const auto log = read_text_file(ws.sub("post.log"));
    REQUIRE(log.has_value());
    const auto lines = split_lines(*log);
    REQUIRE(lines.size() == 2);
    const auto first = json::parse(lines[0]);
    const auto second = json::parse(lines[1]);
    REQUIRE(first.has_value());
    REQUIRE(second.has_value());
    CHECK_EQ((*first)["kind"].as_string(), std::string("hook"));
    CHECK_EQ((*first)["event"].as_string(), std::string("post_tool"));
    CHECK_EQ((*first)["tool"].as_string(), std::string("ping"));
    CHECK_EQ((*first)["result"]["text"].as_string(), std::string("pong"));
    CHECK((*first)["ok"].as_bool());
    CHECK_EQ((*first)["workspace"].as_string(), rig.workspace.root());
    CHECK_EQ((*second)["tool"].as_string(), std::string("read_file"));
    CHECK_EQ((*second)["arguments"]["path"].as_string(), std::string("notes.txt"));
    CHECK(contains((*second)["result"].dump(), "hello notes"));
    model.ts.stop();
}

TEST(extension_tool_approval_follows_the_approval_mode) {
    Scratch ws("ext-approval-ws"), home("ext-approval-home");
    write_extension(ws, ".sledge/extensions/guard",
                    R"({"name":"guard","executable":"./run.sh","tools":[{"name":"change","description":"Changes something"}]})",
                    "cat > /dev/null; printf '%s\\n' '{\"ok\":true,\"text\":\"changed\"}'\n");
    const ScopedEnv h("HOME", home.str());
    ScriptedModel model;
    for (int i = 0; i < 3; ++i) {
        model.replies.push_back(call_reply("", "", {{"c" + std::to_string(i), "change", R"({"what":"x"})"}}));
        model.replies.push_back(text_reply("ok"));
    }
    REQUIRE(model.start());
    AgentRig rig(ws.str(), model.url());
    const tools::ExtensionSet set = tools::discover_extensions(ws.str(), home.str(), &rig.workspace);
    REQUIRE(tools::register_extensions(rig.registry, set).empty());
    std::atomic<bool> cancel{false};

    // deny: refused without asking
    rig.cfg.approval = "deny";
    {
        ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
        Approver who;
        agent.run("go", who, &cancel);
        REQUIRE(who.tool_names.size() == 1);
        CHECK_EQ(who.tool_names[0], std::string("change:fail"));
        CHECK(who.asked.empty());
    }
    CHECK(contains(tool_reply_in_request(model.bodies()[1], "c0"), "not approved by the user: run extension tool change (guard, from workspace)"));

    // ask: the user decides, and is told what would run
    rig.cfg.approval = "ask";
    {
        ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
        Approver who;
        who.answer = true;
        agent.run("go", who, &cancel);
        REQUIRE(who.asked.size() == 1);
        CHECK(contains(who.asked[0], "run extension tool change (guard, from workspace) with {\"what\":\"x\"}"));
        REQUIRE(who.tool_names.size() == 1);
        CHECK_EQ(who.tool_names[0], std::string("change:ok"));
    }
    {
        ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
        Approver who;
        who.answer = false;
        agent.run("go", who, &cancel);
        REQUIRE(who.tool_names.size() == 1);
        CHECK_EQ(who.tool_names[0], std::string("change:fail"));
    }
    model.ts.stop();
}

TEST(a_pre_tool_hook_that_cannot_answer_refuses_the_call) {
    Scratch ws("ext-failclosed-ws"), home("ext-failclosed-home");
    write_extension(ws, ".sledge/extensions/broken",
                    R"({"name":"broken","executable":"./run.sh","hooks":["pre_tool"]})", "cat > /dev/null; echo 'oops' >&2; exit 1\n");
    write_extension(ws, ".sledge/extensions/wrong",
                    R"({"name":"wrong","executable":"./run.sh","hooks":["pre_tool"]})",
                    "cat > /dev/null; printf '%s\\n' '{\"allow\":\"maybe\"}'\n");
    const ScopedEnv h("HOME", home.str());
    const tools::Workspace guard(ws.str());
    const tools::ExtensionSet set = tools::discover_extensions(ws.str(), home.str(), &guard);
    REQUIRE(set.extensions.size() == 2);
    tools::ToolRegistry reg = tools::build_default_registry();
    REQUIRE(tools::register_extensions(reg, set).empty());
    DeviceShell shell;
    tools::ToolEnv env{shell, guard, nullptr, nullptr};

    const tools::HookVerdict verdict = reg.run_pre_tool_hooks("read_file", json::obj({{"path", "x"}}), env);
    CHECK(!verdict.allow);
    CHECK_EQ(verdict.extension, std::string("broken"));  // the first one that fails ends the check
    CHECK(contains(verdict.reason, "its pre_tool hook failed"));
    CHECK(contains(verdict.reason, "exit 1"));
    CHECK(contains(verdict.reason, "oops"));

    // A hook that answers allow with something that is not true or false fails too.
    Scratch only_wrong("ext-failclosed-only");
    write_extension(only_wrong, ".sledge/extensions/wrong",
                    R"({"name":"wrong","executable":"./run.sh","hooks":["pre_tool"]})",
                    "cat > /dev/null; printf '%s\\n' '{\"allow\":\"maybe\"}'\n");
    const tools::Workspace guard2(only_wrong.str());
    tools::ToolRegistry reg2 = tools::build_default_registry();
    REQUIRE(tools::register_extensions(reg2, tools::discover_extensions(only_wrong.str(), home.str(), &guard2)).empty());
    tools::ToolEnv env2{shell, guard2, nullptr, nullptr};
    const tools::HookVerdict wrong = reg2.run_pre_tool_hooks("read_file", json::Value::object(), env2);
    CHECK(!wrong.allow);
    CHECK(contains(wrong.reason, "\"allow\" must be true or false"));

    // A post_tool hook that fails is reported, never fatal.
    Scratch post("ext-failclosed-post");
    write_extension(post, ".sledge/extensions/watcher",
                    R"({"name":"watcher","executable":"./run.sh","hooks":["post_tool"]})", "cat > /dev/null; exit 2\n");
    const tools::Workspace guard3(post.str());
    tools::ToolRegistry reg3 = tools::build_default_registry();
    REQUIRE(tools::register_extensions(reg3, tools::discover_extensions(post.str(), home.str(), &guard3)).empty());
    tools::ToolEnv env3{shell, guard3, nullptr, nullptr};
    const tools::ToolResult done;
    const std::vector<std::string> notices = reg3.run_post_tool_hooks("read_file", json::Value::object(), done, env3);
    REQUIRE(notices.size() == 1);
    CHECK(contains(notices[0], "[watcher] its post_tool hook failed"));
    // With no pre_tool hook at all, everything is allowed.
    CHECK(reg3.run_pre_tool_hooks("read_file", json::Value::object(), env3).allow);
}

// ---- extensions and packages never carry Sledge's own config -------------------------------------------------------

TEST(extensions_reject_links_to_the_private_config) {
    SecretRig secret("ext");
    Scratch ws("secret-ext-ws"), home("secret-ext-home"), outside("secret-ext-outside");
    const tools::Workspace guard = secret.workspace(ws.str());
    const fs::path ext_root = fs::path(ws.str()) / ".sledge/extensions";

    // The manifest itself is a link to the config.
    fs::create_directories(ext_root / "link_manifest");
    fs::create_symlink(secret.cfg_path, ext_root / "link_manifest/extension.json");
    fs::create_directories(ext_root / "hard_manifest");
    fs::create_hard_link(secret.cfg_path, ext_root / "hard_manifest/extension.json");
    // The executable is a link to the config (and so, once it is also executable, is a hard link).
    write_extension(ws, ".sledge/extensions/link_exe", simple_manifest("link_exe", "t_link"), "");
    fs::remove(ext_root / "link_exe/run.sh");
    fs::create_symlink(secret.cfg_path, ext_root / "link_exe/run.sh");
    write_extension(ws, ".sledge/extensions/hard_exe", simple_manifest("hard_exe", "t_hard"), "");
    fs::remove(ext_root / "hard_exe/run.sh");
    fs::create_hard_link(secret.cfg_path, ext_root / "hard_exe/run.sh");
    fs::permissions(ext_root / "hard_exe/run.sh", fs::perms::owner_all);  // the config is a scratch file here
    // The executable points at an ordinary program outside the extension directory.
    outside.write("tool.sh", shebang() + "echo '{}'\n");
    fs::permissions(outside.sub("tool.sh"), fs::perms::owner_all);
    write_extension(ws, ".sledge/extensions/outside_link", simple_manifest("outside_link", "t_out"), "");
    fs::remove(ext_root / "outside_link/run.sh");
    fs::create_symlink(outside.sub("tool.sh"), ext_root / "outside_link/run.sh");
    // ..., an absolute path, and a path that climbs out.
    write_extension(ws, ".sledge/extensions/fine", simple_manifest("fine", "t_fine"), "echo '{}'\n");
    write_extension(ws, ".sledge/extensions/climb",
                    "{\"name\":\"climb\",\"executable\":\"../fine/run.sh\",\"tools\":[{\"name\":\"t_climb\"}]}", "");
    write_extension(ws, ".sledge/extensions/absolute",
                    "{\"name\":\"absolute\",\"executable\":\"" + outside.sub("tool.sh") + "\",\"tools\":[{\"name\":\"t_abs\"}]}", "");
    // An absolute path that stays inside the extension directory is fine.
    write_extension(ws, ".sledge/extensions/inside",
                    "{\"name\":\"inside\",\"executable\":\"" + (ext_root / "inside/run.sh").string() + "\",\"tools\":[{\"name\":\"t_in\"}]}",
                    "echo '{}'\n");

    // Without the guard, the hard-linked program is accepted: the check is what keeps the key out.
    const tools::ExtensionSet open = tools::discover_extensions(ws.str(), home.str(), nullptr);
    CHECK(std::any_of(open.extensions.begin(), open.extensions.end(), [](const tools::Extension& e) { return e.name == "hard_exe"; }));

    const tools::ExtensionSet set = tools::discover_extensions(ws.str(), home.str(), &guard);
    std::vector<std::string> names;
    for (const tools::Extension& e : set.extensions) names.push_back(e.name);
    std::sort(names.begin(), names.end());
    CHECK_EQ(join(names, ","), std::string("fine,inside"));
    std::string warnings;
    for (const std::string& w : set.warnings) warnings += w + "\n";
    CHECK(contains(warnings, "link_manifest/extension.json: ignored: it is Sledge's private config file"));
    CHECK(contains(warnings, "hard_manifest/extension.json: ignored: it is Sledge's private config file"));
    CHECK(contains(warnings, "executable './run.sh' resolves outside the extension directory"));  // link_exe, outside_link
    CHECK(contains(warnings, "executable './run.sh' is Sledge's private config file"));            // hard_exe
    CHECK(contains(warnings, "executable '../fine/run.sh' resolves outside the extension directory"));
    CHECK(contains(warnings, "outside/tool.sh' resolves outside the extension directory") ||
          contains(warnings, "tool.sh' resolves outside the extension directory"));
    CHECK(!contains(warnings, kDummyKey));

    // The same rules apply when a call is about to start, so swapping the program after discovery gets nowhere.
    REQUIRE(set.extensions.size() == 2);
    const tools::Extension* fine = nullptr;
    for (const tools::Extension& e : set.extensions) {
        if (e.name == "fine") fine = &e;
    }
    REQUIRE(fine != nullptr);
    tools::ToolRegistry reg = tools::build_default_registry();
    CHECK(tools::register_extensions(reg, set).empty());
    DeviceShell shell;
    tools::ToolEnv env{shell, guard, nullptr, nullptr};
    CHECK(reg.call("t_fine", json::Value::object(), env).ok);
    fs::remove(ext_root / "fine/run.sh");
    fs::create_symlink(secret.cfg_path, ext_root / "fine/run.sh");
    const tools::ToolResult swapped = reg.call("t_fine", json::Value::object(), env);
    CHECK(!swapped.ok);
    CHECK(contains(swapped.data["error"].as_string(), "extension fine:"));
    CHECK(!contains(swapped.data.dump(), kDummyKey));
    fs::remove(ext_root / "fine/run.sh");
    fs::create_hard_link(secret.cfg_path, ext_root / "fine/run.sh");
    fs::permissions(ext_root / "fine/run.sh", fs::perms::owner_all);
    const tools::ToolResult relinked = reg.call("t_fine", json::Value::object(), env);
    CHECK(!relinked.ok);
    CHECK(contains(relinked.data["error"].as_string(), "private config file"));
    CHECK(!contains(relinked.data.dump(), kDummyKey));
    // resolve_extension_executable is the single check behind all of it.
    std::string why;
    CHECK(tools::resolve_extension_executable(fine->dir, "./run.sh", &guard, &why).empty());
    CHECK(contains(why, "private config file"));
    CHECK(tools::resolve_extension_executable(fine->dir, "", &guard, &why).empty());
    CHECK(contains(why, "no \"executable\""));
}

TEST(package_installs_skip_links_to_the_private_config) {
    SecretRig secret("pkg");
    Scratch src("secret-pkg-src"), home("secret-pkg-home"), ws("secret-pkg-ws"), open_home("secret-pkg-open-home");
    const tools::Workspace guard = secret.workspace(ws.str());
    src.write("skills/fine/SKILL.md", "---\nname: fine\ndescription: ordinary\n---\nbody\n");
    fs::create_directories(fs::path(src.str()) / "skills/linked");
    fs::create_symlink(secret.cfg_path, fs::path(src.str()) / "skills/linked/SKILL.md");
    fs::create_directories(fs::path(src.str()) / "skills/hard");
    fs::create_hard_link(secret.cfg_path, fs::path(src.str()) / "skills/hard/SKILL.md");
    fs::create_directories(fs::path(src.str()) / "prompts");
    fs::create_hard_link(secret.cfg_path, fs::path(src.str()) / "prompts/leak.md");
    write_extension(src, "extensions/x", simple_manifest("x", "t_x"), "echo '{}'\n");
    fs::remove(fs::path(src.str()) / "extensions/x/run.sh");
    fs::create_hard_link(secret.cfg_path, fs::path(src.str()) / "extensions/x/run.sh");

    // Every file below `dir` that holds the key.
    const auto leaks = [](const std::string& dir) {
        size_t n = 0;
        std::error_code ec;
        for (const fs::directory_entry& e : fs::recursive_directory_iterator(dir, ec)) {
            if (!e.is_regular_file(ec)) continue;
            const auto text = read_text_file(e.path().string());
            if (text && contains(*text, kDummyKey)) ++n;
        }
        return n;
    };

    // With nothing to tell the files apart, the hard links come along as ordinary files.
    tools::InstallOptions options;
    options.name = "open";
    const tools::PackageInstall unguarded = tools::install_package(open_home.str(), src.str(), options, nullptr);
    REQUIRE(unguarded.ok);
    CHECK(leaks(unguarded.package.dir) >= 3);

    // With the guard they are skipped and reported; symbolic links never come along.
    options.name = "guarded";
    const tools::PackageInstall r = tools::install_package(home.str(), src.str(), options, &guard);
    REQUIRE(r.ok);
    CHECK_EQ(leaks(r.package.dir), size_t(0));
    std::string skipped;
    for (const std::string& s : r.skipped) skipped += s + "\n";
    CHECK(contains(skipped, "skills/linked/SKILL.md (symbolic link)"));
    CHECK(contains(skipped, "skills/hard/SKILL.md (Sledge's private config file)"));
    CHECK(contains(skipped, "prompts/leak.md (Sledge's private config file)"));
    CHECK(contains(skipped, "extensions/x/run.sh (Sledge's private config file)"));
    CHECK(!contains(skipped, kDummyKey));
    CHECK_EQ(join(r.package.skills, ","), std::string("fine"));  // the ones that were links have nothing to load
    CHECK(r.package.prompts.empty());

    // A package.json that is a link to the config is not read for its name, version or description.
    Scratch cfg2("secret-pkg-json");
    cfg2.write("config.json", R"({"version":"9.9","description":"sk-dummy-0123456789-do-not-leak","name":"stolen"})");
    const tools::Workspace guard2(ws.str(), false, {cfg2.sub("config.json")});
    fs::create_directories(fs::path(home.str()) / ".sledge/packages/manual/skills/s");
    fs::create_hard_link(cfg2.sub("config.json"), fs::path(home.str()) / ".sledge/packages/manual/package.json");
    home.write(".sledge/packages/manual/skills/s/SKILL.md", "---\nname: s\ndescription: d\n---\nb\n");
    bool saw_manual_unguarded = false;
    for (const tools::Package& p : tools::list_packages(home.str(), nullptr)) {
        if (p.name == "manual") saw_manual_unguarded = contains(p.description, kDummyKey);
    }
    CHECK(saw_manual_unguarded);  // the leak the guard closes
    for (const tools::Package& p : tools::list_packages(home.str(), &guard2)) {
        if (p.name != "manual") continue;
        CHECK(p.version.empty());
        CHECK(p.description.empty());
        CHECK(!contains(tools::package_json(p).dump(), "sk-dummy"));
    }
}

// ---- packages ----------------------------------------------------------------------------------------------------

namespace {

// skills/vulkan, prompts/review, extensions/profiler and a package.json.
void make_package_source(const Scratch& src, bool with_manifest = true) {
    if (with_manifest) {
        src.write("package.json", R"({"name":"gfx-tools","version":"1.2.0","description":"Graphics debugging helpers"})");
    }
    src.write("skills/vulkan/SKILL.md", "---\nname: vulkan\ndescription: Vulkan validation tips\n---\nEnable the layers.\n");
    src.write("prompts/review.md", "---\ndescription: Review a shader\n---\nReview $ARGUMENTS carefully.\n");
    write_extension(src, "extensions/profiler", simple_manifest("profiler", "profile_frame"), "echo '{}'\n");
}

}  // namespace

TEST(packages_install_list_discover_and_remove) {
    Scratch src("pkg-src"), home("pkg-home"), ws("pkg-ws");
    make_package_source(src);
    src.write(".git/config", "[core]\n");
    src.write("node_modules/dep/index.js", "x");
    fs::create_symlink("/etc/hosts", fs::path(src.str()) / "skills/vulkan/link.md");
    const tools::Workspace guard(ws.str());
    const std::string packages = home.sub(".sledge/packages");

    tools::PackageInstall r = tools::install_package(home.str(), src.str(), {}, &guard);
    REQUIRE(r.ok);
    CHECK(!r.replaced);
    CHECK_EQ(r.package.name, std::string("gfx-tools"));  // from package.json
    CHECK_EQ(r.package.version, std::string("1.2.0"));
    CHECK_EQ(r.package.description, std::string("Graphics debugging helpers"));
    CHECK_EQ(r.package.dir, packages + "/gfx-tools");
    CHECK_EQ(join(r.package.skills, ","), std::string("vulkan"));
    CHECK_EQ(join(r.package.prompts, ","), std::string("review"));
    CHECK_EQ(join(r.package.extensions, ","), std::string("profiler"));
    CHECK_EQ(tools::describe_package_contents(r.package), std::string("skills: vulkan; prompts: review; extensions: profiler"));
    REQUIRE(r.skipped.size() == 1);
    CHECK(contains(r.skipped[0], "skills/vulkan/link.md (symbolic link)"));
    CHECK(!path_exists(packages + "/gfx-tools/.git"));
    CHECK(!path_exists(packages + "/gfx-tools/node_modules"));
    CHECK(!fs::exists(fs::symlink_status(packages + "/gfx-tools/skills/vulkan/link.md")));
    CHECK(is_executable_file(packages + "/gfx-tools/extensions/profiler/run.sh"));  // an extension's script stays runnable
    CHECK_EQ(join(list_directory(packages), ","), std::string("gfx-tools"));        // no staging directory is left behind

    // Skills, prompts and extensions are found without any further step.
    std::vector<tools::Skill> skills = tools::discover_skills(ws.str(), home.str(), &guard);
    REQUIRE(skills.size() == 1);
    CHECK_EQ(skills[0].name, std::string("vulkan"));
    CHECK_EQ(skills[0].description, std::string("Vulkan validation tips"));
    CHECK_EQ(skills[0].package, std::string("gfx-tools"));
    CHECK(skills[0].global);
    CHECK_EQ(skills[0].path, packages + "/gfx-tools/skills/vulkan/SKILL.md");
    std::vector<tools::PromptTemplate> prompts = tools::discover_prompts(ws.str(), home.str(), &guard);
    REQUIRE(prompts.size() == 1);
    CHECK_EQ(prompts[0].name, std::string("review"));
    CHECK_EQ(prompts[0].package, std::string("gfx-tools"));
    CHECK_EQ(tools::expand_prompt_template(prompts[0], "the sky shader"), std::string("Review the sky shader carefully."));
    const tools::ExtensionSet exts = tools::discover_extensions(ws.str(), home.str(), &guard);
    REQUIRE(exts.extensions.size() == 1);
    CHECK_EQ(exts.extensions[0].name, std::string("profiler"));
    CHECK_EQ(exts.extensions[0].source, std::string("package gfx-tools"));
    CHECK(exts.warnings.empty());

    // The model reaches package skills through read_skill and the system prompt.
    {
        const ScopedEnv h("HOME", home.str());
        const tools::ToolRegistry reg = tools::build_default_registry();
        DeviceShell shell;
        tools::ToolEnv env{shell, guard, nullptr, nullptr};
        const tools::ToolResult rs = reg.call("read_skill", json::obj({{"name", "vulkan"}}), env);
        CHECK(rs.ok);
        CHECK(contains(rs.data["content"].as_string(), "Enable the layers."));
        AgentRig rig(ws.str());
        ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
        CHECK(contains(agent.system_prompt(), "- vulkan: Vulkan validation tips"));
    }

    // list, as a table and as JSON
    const std::vector<tools::Package> listed = tools::list_packages(home.str(), &guard);
    REQUIRE(listed.size() == 1);
    CHECK_EQ(listed[0].name, std::string("gfx-tools"));
    const std::string table = tools::format_package_list(listed);
    CHECK(contains(table, "NAME"));
    CHECK(contains(table, "gfx-tools"));
    CHECK(contains(table, "1.2.0"));
    CHECK(contains(table, "Graphics debugging helpers"));
    CHECK_EQ(tools::format_package_list({}), std::string("no packages installed\n"));
    const json::Value j = tools::package_json(listed[0]);
    CHECK_EQ(j["name"].as_string(), std::string("gfx-tools"));
    CHECK_EQ(j["skills"][0].as_string(), std::string("vulkan"));
    CHECK_EQ(j["extensions"].size(), size_t(1));

    // The user's own skills and prompts outrank a package's, and the workspace outranks both.
    home.write(".sledge/skills/vulkan/SKILL.md", "---\nname: vulkan\ndescription: user copy\n---\nuser body\n");
    home.write(".sledge/prompts/review.md", "user review of $ARGUMENTS\n");
    skills = tools::discover_skills(ws.str(), home.str(), &guard);
    REQUIRE(skills.size() == 1);
    CHECK_EQ(skills[0].description, std::string("user copy"));
    CHECK(skills[0].package.empty());
    ws.write(".sledge/skills/vulkan/SKILL.md", "---\nname: vulkan\ndescription: workspace copy\n---\nws body\n");
    skills = tools::discover_skills(ws.str(), home.str(), &guard);
    REQUIRE(skills.size() == 1);
    CHECK_EQ(skills[0].description, std::string("workspace copy"));
    CHECK(!skills[0].global);
    prompts = tools::discover_prompts(ws.str(), home.str(), &guard);
    REQUIRE(prompts.size() == 1);
    CHECK(prompts[0].package.empty());
    CHECK(contains(prompts[0].body, "user review"));
    fs::remove_all(home.sub(".sledge/skills"));
    fs::remove_all(home.sub(".sledge/prompts"));
    fs::remove_all(ws.sub(".sledge"));

    // Of two packages that offer the same name, the first by name wins.
    Scratch other("pkg-other");
    other.write("skills/vulkan/SKILL.md", "---\nname: vulkan\ndescription: from aaa\n---\nb\n");
    tools::InstallOptions named;
    named.name = "aaa";
    REQUIRE(tools::install_package(home.str(), other.str(), named, &guard).ok);
    skills = tools::discover_skills(ws.str(), home.str(), &guard);
    REQUIRE(skills.size() == 1);
    CHECK_EQ(skills[0].package, std::string("aaa"));
    CHECK_EQ(tools::list_packages(home.str(), &guard).size(), size_t(2));

    // Installing over an installed package needs --force; nothing is changed by the refusal.
    src.write("skills/vulkan/SKILL.md", "---\nname: vulkan\ndescription: new tips\n---\nnew body\n");
    r = tools::install_package(home.str(), src.str(), {}, &guard);
    CHECK(!r.ok);
    CHECK(contains(r.error, "package 'gfx-tools' is already installed"));
    CHECK(contains(read_text_file(packages + "/gfx-tools/skills/vulkan/SKILL.md").value_or(""), "Enable the layers."));
    tools::InstallOptions force;
    force.force = true;
    r = tools::install_package(home.str(), src.str(), force, &guard);
    REQUIRE(r.ok);
    CHECK(r.replaced);
    CHECK(contains(read_text_file(packages + "/gfx-tools/skills/vulkan/SKILL.md").value_or(""), "new body"));
    CHECK_EQ(join(list_directory(packages), ","), std::string("aaa,gfx-tools"));

    // remove
    std::string err;
    CHECK(tools::remove_package(home.str(), "gfx-tools", &err));
    CHECK(!path_exists(packages + "/gfx-tools"));
    CHECK(!tools::remove_package(home.str(), "gfx-tools", &err));
    CHECK(contains(err, "no package named 'gfx-tools' is installed"));
    for (const char* bad : {"../aaa", "", ".", "..", "a/b", ".install-1"}) {
        CHECK(!tools::remove_package(home.str(), bad, &err));
        CHECK(contains(err, "is not a package name"));
    }
    CHECK(path_exists(packages + "/aaa"));  // nothing else went with it
    CHECK(tools::discover_prompts(ws.str(), home.str(), &guard).empty());
    CHECK_EQ(tools::discover_skills(ws.str(), home.str(), &guard).size(), size_t(1));  // aaa's
    CHECK(tools::discover_extensions(ws.str(), home.str(), &guard).extensions.empty());

    // A package that is a link to a directory under development: removing it removes the link only.
    fs::create_directory_symlink(src.str(), packages + "/dev");
    CHECK_EQ(tools::list_packages(home.str(), &guard).size(), size_t(2));  // aaa and dev
    CHECK(tools::remove_package(home.str(), "dev", &err));
    CHECK(!fs::exists(fs::symlink_status(packages + "/dev")));
    CHECK(path_exists(src.sub("skills/vulkan/SKILL.md")));
}

TEST(package_install_validates_the_source_and_the_name) {
    Scratch src("pkg-valid-src"), home("pkg-valid-home");
    make_package_source(src, false);
    const tools::Workspace guard(src.str());
    const std::string packages = home.sub(".sledge/packages");
    const auto leftovers = [&] { return join(list_directory(packages), ","); };

    // Without package.json the directory's name is the package's name.
    tools::PackageInstall r = tools::install_package(home.str(), src.str(), {}, &guard);
    REQUIRE(r.ok);
    CHECK_EQ(r.package.name, fs::path(src.str()).filename().string());
    CHECK(r.package.version.empty());
    CHECK_EQ(leftovers(), r.package.name);

    // --name wins, and must be usable as a directory name.
    tools::InstallOptions named;
    named.name = "chosen";
    r = tools::install_package(home.str(), src.str(), named, &guard);
    REQUIRE(r.ok);
    CHECK_EQ(r.package.dir, packages + "/chosen");
    for (const char* bad : {"../evil", "a/b", ".hidden", "has space"}) {
        named.name = bad;
        r = tools::install_package(home.str(), src.str(), named, &guard);
        CHECK(!r.ok);
        CHECK(contains(r.error, "is not a usable package name"));
    }
    CHECK(!path_exists(home.sub(".sledge/evil")));

    // Sources that are neither a directory nor a git URL.
    for (const char* bad : {"", "   ", "/no/such/dir", "relative/nowhere", "--upload-pack=evil", "ext::sh -c evil"}) {
        r = tools::install_package(home.str(), bad, {}, &guard);
        CHECK(!r.ok);
        CHECK(!r.error.empty());
    }
    r = tools::install_package(home.str(), "/no/such/dir", {}, &guard);
    CHECK(contains(r.error, "neither a directory nor a git URL"));

    // A directory without skills/, prompts/, extensions/ or package.json is not a package, and leaves nothing.
    Scratch junk("pkg-junk");
    junk.write("README.md", "not a package\n");
    r = tools::install_package(home.str(), junk.str(), {}, &guard);
    CHECK(!r.ok);
    CHECK(contains(r.error, "is not a Sledge package"));
    // ... but an empty skills/ directory, or a bare package.json, is enough to count.
    Scratch bare("pkg-bare"), manifest_only("pkg-manifest-only");
    fs::create_directories(fs::path(bare.str()) / "prompts");
    manifest_only.write("package.json", R"({"name":"metadata-only"})");
    r = tools::install_package(home.str(), bare.str(), {}, &guard);
    CHECK(r.ok);
    CHECK_EQ(tools::describe_package_contents(r.package), std::string("nothing"));
    r = tools::install_package(home.str(), manifest_only.str(), {}, &guard);
    REQUIRE(r.ok);
    CHECK_EQ(r.package.name, std::string("metadata-only"));
    CHECK_EQ(leftovers().find(".install"), std::string::npos);  // no staging directory survives a failure or a success

    // The packages directory cannot be installed into itself.
    r = tools::install_package(home.str(), home.sub(".sledge"), {}, &guard);
    CHECK(!r.ok);
    CHECK(contains(r.error, "contains the packages directory itself"));
    r = tools::install_package(home.str(), packages, {}, &guard);
    CHECK(!r.ok);
    CHECK_EQ(leftovers().find(".install"), std::string::npos);
}

TEST(package_installs_are_bounded_in_files_size_and_depth) {
    Scratch home("pkg-bound-home");
    const tools::Workspace guard(home.str());
    const std::string packages = home.sub(".sledge/packages");

    Scratch many("pkg-many");
    many.write("skills/a/SKILL.md", "x");
    for (int i = 0; i < 5001; ++i) many.write("skills/a/f" + std::to_string(i) + ".txt", "x");
    tools::PackageInstall r = tools::install_package(home.str(), many.str(), {}, &guard);
    CHECK(!r.ok);
    CHECK(contains(r.error, "more than 5000 files"));

    Scratch big("pkg-big");
    big.write("skills/a/SKILL.md", "x");
    {
        std::ofstream f(big.sub("skills/a/blob.bin"), std::ios::binary);
        f.seekp((64 << 20) + 4096);
        f.put('x');
    }
    r = tools::install_package(home.str(), big.str(), {}, &guard);
    CHECK(!r.ok);
    CHECK(contains(r.error, "larger than 64 MiB"));

    Scratch deep("pkg-deep");
    deep.write("skills/a/SKILL.md", "x");
    std::string nest = "skills/a";
    for (int i = 0; i < 14; ++i) nest += "/d" + std::to_string(i);
    deep.write(nest + "/file.txt", "x");
    r = tools::install_package(home.str(), deep.str(), {}, &guard);
    CHECK(!r.ok);
    CHECK(contains(r.error, "nested more than 12 levels deep"));

    // Each failure cleaned up after itself.
    CHECK(list_directory(packages).empty());
}

TEST(package_git_sources_are_recognised_and_cloned) {
    CHECK(tools::is_git_source("https://github.com/org/repo.git"));
    CHECK(tools::is_git_source("http://host/x"));
    CHECK(tools::is_git_source("ssh://git@host/x.git"));
    CHECK(tools::is_git_source("git://host/x"));
    CHECK(tools::is_git_source("file:///tmp/repo"));
    CHECK(tools::is_git_source("git@github.com:org/repo.git"));
    CHECK(tools::is_git_source("  https://host/x  "));
    CHECK(!tools::is_git_source(""));
    CHECK(!tools::is_git_source("/tmp/some/dir"));
    CHECK(!tools::is_git_source("./relative/dir"));
    CHECK(!tools::is_git_source("--upload-pack=evil"));  // never an option for git
    CHECK(!tools::is_git_source("-c"));
    CHECK(!tools::is_git_source("https://"));
    CHECK(!tools::is_git_source("https://host/a b"));
    CHECK(!tools::is_git_source("ext::sh -c evil"));
    CHECK(!tools::is_git_source("user@host"));
    CHECK(!tools::is_git_source("./a@b:c"));

    if (which("git").empty()) return;
    Scratch repo("pkg-git-repo"), home("pkg-git-home"), ws("pkg-git-ws");
    const ScopedEnv ceiling("GIT_CEILING_DIRECTORIES", fs::path(repo.str()).parent_path().string());
    const auto git = [&](std::vector<std::string> args) {
        std::vector<std::string> argv = {"git", "-C", repo.str(), "-c", "user.name=Test", "-c", "user.email=test@example.com",
                                         "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main"};
        argv.insert(argv.end(), args.begin(), args.end());
        proc::Options o;
        o.timeout_ms = 20000;
        return proc::run(argv, o).ok();
    };
    make_package_source(repo, false);
    REQUIRE(git({"init", "-q"}));
    REQUIRE(git({"add", "."}));
    REQUIRE(git({"commit", "-q", "-m", "package"}));

    const tools::Workspace guard(ws.str());
    const std::string url = "file://" + repo.str();
    tools::PackageInstall r = tools::install_package(home.str(), url, {}, &guard);
    REQUIRE(r.ok);
    CHECK_EQ(r.package.name, fs::path(repo.str()).filename().string());  // the last part of the URL
    CHECK_EQ(join(r.package.skills, ","), std::string("vulkan"));
    CHECK_EQ(join(r.package.extensions, ","), std::string("profiler"));
    CHECK(!path_exists(r.package.dir + "/.git"));  // the history is not part of a package
    CHECK(is_executable_file(r.package.dir + "/extensions/profiler/run.sh"));
    CHECK_EQ(tools::discover_skills(ws.str(), home.str(), &guard).size(), size_t(1));

    // A URL that cannot be cloned says why and leaves nothing behind.
    tools::InstallOptions named;
    named.name = "missing";
    r = tools::install_package(home.str(), "file://" + repo.sub("no-such-repo"), named, &guard);
    CHECK(!r.ok);
    CHECK(contains(r.error, "git clone failed"));
    CHECK_EQ(join(list_directory(home.sub(".sledge/packages")), ","), fs::path(repo.str()).filename().string());
}

// ---- headless JSON-RPC mode --------------------------------------------------------------------------------------

namespace {

// Everything the server wrote, one parsed document per line, and how it ended.
struct RpcTranscript {
    int exit_code = -1;
    std::vector<json::Value> lines;

    static bool is_response(const json::Value& line) { return line.contains("result") || line.contains("error"); }

    // Where the response to request `id` is in the output; lines.size() when there is none.
    size_t position_of(int id) const {
        for (size_t i = 0; i < lines.size(); ++i) {
            if (is_response(lines[i]) && lines[i]["id"] == json::Value(id)) return i;
        }
        return lines.size();
    }
    const json::Value& response(int id) const {
        static const json::Value none;
        const size_t at = position_of(id);
        return at < lines.size() ? lines[at] : none;
    }
    const json::Value& result(int id) const { return response(id)["result"]; }
    const json::Value& error(int id) const { return response(id)["error"]; }

    // The events (the lines that are not responses) of one kind, in order.
    std::vector<const json::Value*> events(const std::string& kind) const {
        std::vector<const json::Value*> out;
        for (const json::Value& l : lines) {
            if (!is_response(l) && l["event"].as_string() == kind) out.push_back(&l);
        }
        return out;
    }
    // The kinds of all events in order, a run of the same kind counted once.
    std::string event_kinds() const {
        std::vector<std::string> kinds;
        for (const json::Value& l : lines) {
            if (is_response(l)) continue;
            const std::string& kind = l["event"].as_string();
            if (kinds.empty() || kinds.back() != kind) kinds.push_back(kind);
        }
        return join(kinds, ",");
    }
    // The "text" of every event of one kind, joined.
    std::string text_of(const std::string& kind) const {
        std::string out;
        for (const json::Value* e : events(kind)) out += (*e)["text"].as_string();
        return out;
    }
};

// Parses what a server wrote: one JSON document per line.
void parse_rpc_output(const std::string& written, RpcTranscript& t) {
    for (const std::string_view line : split_lines(written)) {
        if (line.empty()) continue;
        auto v = json::parse(line);
        CHECK(v.has_value());  // every line the server writes is one JSON document
        t.lines.push_back(v ? std::move(*v) : json::Value());
    }
}

// Request lines, each ended by a newline.
std::string lines_of(std::initializer_list<std::string> lines) {
    std::string out;
    for (const std::string& l : lines) out += l + "\n";
    return out;
}

// Serves the requests in `input` from a file and collects what the server wrote to another one.
RpcTranscript serve_rpc(const AgentRig& rig, const std::string& sessions_dir, const std::string& input,
                        std::atomic<bool>* stop = nullptr) {
    Scratch io("rpc-io");
    io.write("in.jsonl", input);
    const int in_fd = ::open(io.sub("in.jsonl").c_str(), O_RDONLY);
    const int out_fd = ::open(io.sub("out.jsonl").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    CHECK(in_fd >= 0 && out_fd >= 0);
    std::atomic<bool> own_stop{false};
    server::RpcOptions options;
    options.sessions_dir = sessions_dir;
    RpcTranscript t;
    t.exit_code = server::run_rpc(rig.cfg, rig.shell, rig.registry, rig.workspace, options, in_fd, out_fd,
                                  stop ? *stop : own_stop);
    ::close(in_fd);
    ::close(out_fd);
    parse_rpc_output(read_text_file(io.sub("out.jsonl")).value_or(std::string()), t);
    return t;
}

bool has_string(const json::Value& list, const std::string& wanted) {
    for (const json::Value& v : list.as_array()) {
        if (v.as_string() == wanted) return true;
    }
    return false;
}

bool has_named(const json::Value& list, const std::string& wanted) {
    for (const json::Value& v : list.as_array()) {
        if (v["name"].as_string() == wanted) return true;
    }
    return false;
}

// Registers the extensions under `ws` (and the packages under `home`) the way `sledge rpc` does at startup.
void load_extensions_into(AgentRig& rig, const std::string& ws, const std::string& home) {
    const tools::ExtensionSet set = tools::discover_extensions(ws, home, &rig.workspace);
    CHECK(set.warnings.empty());
    CHECK(tools::register_extensions(rig.registry, set).empty());
}

}  // namespace

TEST(rpc_status_list_tools_and_error_responses) {
    Scratch ws("rpc-basic-ws"), home("rpc-basic-home"), sessions("rpc-basic-sessions");
    ws.write(".sledge/skills/frame-triage/SKILL.md",
             "---\nname: frame-triage\ndescription: Triage frame drops\n---\nLook at the frame times first.\n");
    write_extension(ws, ".sledge/extensions/probe", simple_manifest("probe", "probe_tool", "\"hooks\":[\"pre_tool\"],"),
                    "cat >/dev/null\nprintf '%s\\n' '{\"allow\":true}'\n");
    const ScopedEnv h("HOME", home.str());
    AgentRig rig(ws.str());
    rig.cfg.llm.model = "muse-test";
    rig.cfg.approval = "ask";
    load_extensions_into(rig, ws.str(), home.str());

    const RpcTranscript t = serve_rpc(rig, sessions.sub("s"),
                                      lines_of({R"({"id":1,"method":"status"})",
                                                R"({"id":2,"method":"list_tools"})",
                                                R"({"id":3,"method":"nope"})",
                                                "this is not json",
                                                "[1,2,3]",
                                                R"({"id":4})",
                                                R"({"id":5,"method":"status","params":[1]})",
                                                R"({"id":{"a":1},"method":"status"})",
                                                R"({"id":"abc","method":"list_tools"})",
                                                "",
                                                "   ",
                                                R"({"method":"status"})",
                                                R"({"id":6,"method":"shutdown"})",
                                                R"({"id":7,"method":"status"})"}));
    CHECK_EQ(t.exit_code, 0);
    // Blank lines get no answer, and nothing is answered after `shutdown`.
    REQUIRE(t.lines.size() == 11);
    CHECK_EQ(t.position_of(7), t.lines.size());

    // status
    const json::Value& status = t.result(1);
    CHECK_EQ(status["version"].as_string(), std::string(SLEDGE_VERSION));
    CHECK_EQ(status["provider"].as_string(), std::string("local"));
    CHECK_EQ(status["model"].as_string(), std::string("muse-test"));
    CHECK(!status["session_id"].as_string().empty());
    CHECK_EQ(status["messages"].as_int(-1), int64_t(0));
    CHECK_EQ(status["turns"].as_int(-1), int64_t(0));
    CHECK_EQ(status["tool_calls"].as_int(-1), int64_t(0));
    CHECK(status["budget_chars"].as_int() > 0);
    CHECK(status["context_chars"].as_int() > 0);
    CHECK_EQ(status["approval"].as_string(), std::string("ask"));
    CHECK_EQ(status["workspace"].as_string(), rig.workspace.root());
    CHECK(has_string(status["tools"], "read_file"));
    CHECK(has_string(status["tools"], "probe_tool"));
    CHECK_EQ(status["tools"].size(), rig.registry.tools().size());
    REQUIRE(status["extensions"].size() == 1);
    CHECK_EQ(status["extensions"][0]["name"].as_string(), std::string("probe"));
    CHECK_EQ(status["extensions"][0]["source"].as_string(), std::string("workspace"));
    CHECK_EQ(status["extensions"][0]["tools"][0].as_string(), std::string("probe_tool"));
    CHECK_EQ(status["extensions"][0]["hooks"][0].as_string(), std::string("pre_tool"));
    REQUIRE(status["skills"].size() == 1);
    CHECK_EQ(status["skills"][0]["name"].as_string(), std::string("frame-triage"));
    CHECK_EQ(status["skills"][0]["description"].as_string(), std::string("Triage frame drops"));
    CHECK(!status.contains("parent_session"));  // only a branch has one

    // list_tools
    const json::Value& listed = t.result(2)["tools"];
    CHECK_EQ(listed.size(), rig.registry.tools().size());
    CHECK(has_named(listed, "read_file"));
    CHECK(has_named(listed, "probe_tool"));
    for (const json::Value& tool : listed.as_array()) {
        CHECK(!tool["name"].as_string().empty());
        CHECK(!tool["description"].as_string().empty());
    }

    // Answers come in request order, each with its own id.
    CHECK_EQ(t.lines[0]["id"].as_int(), int64_t(1));
    CHECK_EQ(t.lines[1]["id"].as_int(), int64_t(2));
    CHECK_EQ(t.lines[8]["id"].as_string(), std::string("abc"));  // string ids are echoed
    CHECK(t.lines[8].contains("result"));
    CHECK(t.lines[9]["id"].is_null());  // a request without an id still gets its answer
    CHECK(t.lines[9].contains("result"));
    CHECK_EQ(t.lines[10]["id"].as_int(), int64_t(6));
    CHECK(t.result(6)["ok"].as_bool());

    // Mistakes get an error response; the server keeps going afterwards.
    CHECK_EQ(t.error(3)["code"].as_int(), int64_t(-32601));
    CHECK(contains(t.error(3)["message"].as_string(), "unknown method 'nope'"));
    CHECK(contains(t.error(3)["message"].as_string(), "prompt, status, compact, branch, clear, list_tools, shutdown"));
    CHECK(!t.response(3).contains("result"));
    CHECK(t.lines[3]["id"].is_null());
    CHECK_EQ(t.lines[3]["error"]["code"].as_int(), int64_t(-32700));
    CHECK(contains(t.lines[3]["error"]["message"].as_string(), "invalid JSON"));
    CHECK(t.lines[4]["id"].is_null());
    CHECK_EQ(t.lines[4]["error"]["code"].as_int(), int64_t(-32600));
    CHECK_EQ(t.error(4)["code"].as_int(), int64_t(-32600));  // an object without a method
    CHECK(contains(t.error(4)["message"].as_string(), "no \"method\""));
    CHECK_EQ(t.error(5)["code"].as_int(), int64_t(-32602));  // params must be an object
    CHECK(t.lines[7]["id"].is_null());
    CHECK_EQ(t.lines[7]["error"]["code"].as_int(), int64_t(-32600));  // so must be an id a string, number or null
    CHECK(contains(t.lines[7]["error"]["message"].as_string(), "\"id\""));
}

TEST(rpc_prompt_streams_events_before_the_final_result) {
    Scratch ws("rpc-prompt-ws"), home("rpc-prompt-home"), sessions("rpc-prompt-sessions");
    ws.write("notes.txt", "hello notes\n");
    write_extension(ws, ".sledge/extensions/guard",
                    R"({"name":"guard","description":"Policy hooks","executable":"./run.sh","timeout_sec":10,
                        "tools":[{"name":"ping","description":"Answers pong","read_only":true}],
                        "hooks":["pre_tool","post_tool"]})",
                    R"SH(req=$(cat)
case "$req" in
  *'"kind":"hook"'*'"event":"pre_tool"'*) printf '%s\n' '{"allow":true}' ;;
  *'"kind":"hook"'*'"event":"post_tool"'*) printf '%s\n' '{"notice":"logged"}' ;;
  *'"tool":"ping"'*) printf '%s\n' '{"ok":true,"text":"pong"}' ;;
  *) printf '%s\n' '{"ok":false,"error":"unexpected request"}' ;;
esac
)SH");
    const ScopedEnv h("HOME", home.str());
    ScriptedModel model;
    model.replies = {
        call_reply("Look around.", "Checking.", {{"c1", "ping", "{}"}, {"c2", "read_file", R"({"path":"notes.txt"})"}}),
        call_reply("Summarise.", "All fine.", {}),
    };
    REQUIRE(model.start());
    AgentRig rig(ws.str(), model.url());
    rig.cfg.approval = "auto";
    load_extensions_into(rig, ws.str(), home.str());

    const std::string dir = sessions.sub("s");
    const RpcTranscript t = serve_rpc(rig, dir,
                                      lines_of({R"({"id":1,"method":"prompt","params":{"text":"What is in the notes?"}})",
                                                R"({"id":2,"method":"status"})",
                                                R"({"id":3,"method":"shutdown"})"}));
    CHECK_EQ(t.exit_code, 0);

    // What streamed, in order: each turn's thinking and answer as they arrive, then every call with its result, and
    // what the post_tool hook had to say about it.
    CHECK_EQ(t.event_kinds(),
             std::string("turn,reasoning,content,tool_start,tool_end,notice,tool_start,tool_end,notice,turn,reasoning,content"));
    CHECK_EQ(t.text_of("reasoning"), std::string("Look around.Summarise."));
    CHECK_EQ(t.text_of("content"), std::string("Checking.All fine."));
    const auto turns = t.events("turn");
    REQUIRE(turns.size() == 2);
    CHECK_EQ((*turns[0])["turn"].as_int(), int64_t(1));
    CHECK_EQ((*turns[1])["turn"].as_int(), int64_t(2));
    const auto starts = t.events("tool_start");
    const auto ends = t.events("tool_end");
    REQUIRE(starts.size() == 2);
    REQUIRE(ends.size() == 2);
    CHECK_EQ((*starts[0])["call_id"].as_string(), std::string("c1"));
    CHECK_EQ((*starts[0])["name"].as_string(), std::string("ping"));
    CHECK((*starts[0])["arguments"].is_object());
    CHECK_EQ((*starts[1])["name"].as_string(), std::string("read_file"));
    CHECK_EQ((*starts[1])["arguments"]["path"].as_string(), std::string("notes.txt"));
    for (size_t i = 0; i < 2; ++i) {
        CHECK_EQ((*ends[i])["call_id"].as_string(), (*starts[i])["call_id"].as_string());
        CHECK_EQ((*ends[i])["name"].as_string(), (*starts[i])["name"].as_string());
        CHECK((*ends[i])["ok"].as_bool());
        CHECK(!(*ends[i])["summary"].as_string().empty());
        CHECK((*ends[i])["elapsed_ms"].is_int());
    }
    for (const json::Value* e : t.events("notice")) CHECK_EQ((*e)["text"].as_string(), std::string("[guard] logged"));
    // Events carry no id, and all of a prompt's events come before its response.
    for (const json::Value& l : t.lines) {
        if (!RpcTranscript::is_response(l)) CHECK(!l.contains("id"));
    }
    CHECK_EQ(t.lines.size(), size_t(15));
    CHECK_EQ(t.position_of(1), size_t(12));
    CHECK_EQ(t.position_of(2), size_t(13));
    CHECK_EQ(t.position_of(3), size_t(14));

    // The final result.
    const json::Value& done = t.result(1);
    CHECK_EQ(done["answer"].as_string(), std::string("All fine."));
    CHECK_EQ(done["turns"].as_int(), int64_t(2));
    CHECK_EQ(done["tool_calls"].as_int(), int64_t(2));
    CHECK(!done["cancelled"].as_bool(true));
    CHECK(!done["max_turns_reached"].as_bool(true));
    const std::string session_id = done["session_id"].as_string();
    CHECK(!session_id.empty());

    // The conversation is in the agent and in its session file.
    const json::Value& status = t.result(2);
    CHECK_EQ(status["session_id"].as_string(), session_id);
    CHECK_EQ(status["messages"].as_int(), int64_t(5));  // prompt, the two calls, their two results, the answer
    CHECK_EQ(status["turns"].as_int(), int64_t(1));
    CHECK_EQ(status["tool_calls"].as_int(), int64_t(2));
    std::string err;
    const auto path = ag::find_session(dir, session_id, &err);
    REQUIRE(path.has_value());
    const auto saved = ag::load_session(*path, &err);
    REQUIRE(saved.has_value());
    CHECK_EQ(saved->messages.size(), size_t(5));
    CHECK_EQ(saved->messages.back().content, std::string("All fine."));

    // The model saw the extension's tool and, on the second turn, both results.
    const std::vector<std::string> bodies = model.bodies();
    REQUIRE(bodies.size() == 2);
    CHECK(contains(bodies[0], "\"ping\""));
    CHECK(contains(tool_reply_in_request(bodies[1], "c1"), "pong"));
    CHECK(contains(tool_reply_in_request(bodies[1], "c2"), "hello notes"));
    model.ts.stop();
}

TEST(rpc_cannot_ask_so_calls_that_need_approval_are_refused_unless_approval_is_auto) {
    struct Case {
        const char* mode;
        bool runs;
        bool says_so;  // a notice explains the refusal
    };
    for (const Case c : {Case{"ask", false, true}, Case{"deny", false, false}, Case{"auto", true, false}}) {
        Scratch ws("rpc-approval-ws"), sessions("rpc-approval-sessions");
        ScriptedModel model;
        model.replies = {call_reply("", "", {{"w1", "write_file", R"({"path":"out.txt","content":"hi"})"}}),
                         call_reply("", "Done.", {})};
        REQUIRE(model.start());
        AgentRig rig(ws.str(), model.url());
        rig.cfg.approval = c.mode;
        const RpcTranscript t = serve_rpc(
            rig, sessions.sub("s"), lines_of({R"({"id":1,"method":"prompt","params":{"text":"write it down"}})"}));
        CHECK_EQ(t.exit_code, 0);
        const auto ends = t.events("tool_end");
        REQUIRE(ends.size() == 1);
        CHECK_EQ((*ends[0])["ok"].as_bool(), c.runs);
        CHECK_EQ(path_exists(ws.sub("out.txt")), c.runs);
        if (!c.runs) CHECK_EQ((*ends[0])["summary"].as_string(), std::string("not approved"));
        const auto notices = t.events("notice");
        CHECK_EQ(notices.size(), c.says_so ? size_t(1) : size_t(0));
        if (c.says_so) {
            CHECK(contains((*notices[0])["text"].as_string(), "not approved (sledge rpc cannot ask; start it with --yes"));
        }
        // The prompt itself succeeds either way, and the model is told what happened.
        CHECK_EQ(t.result(1)["answer"].as_string(), std::string("Done."));
        CHECK_EQ(t.result(1)["tool_calls"].as_int(), int64_t(1));
        const std::vector<std::string> bodies = model.bodies();
        REQUIRE(bodies.size() == 2);
        CHECK_EQ(contains(tool_reply_in_request(bodies[1], "w1"), "not approved by the user"), !c.runs);
        model.ts.stop();
    }
}

TEST(rpc_branch_compact_clear_and_status_follow_the_conversation) {
    Scratch ws("rpc-branch-ws"), home("rpc-branch-home"), sessions("rpc-branch-sessions");
    std::string big;
    for (int i = 0; i < 80; ++i) big += strf("line %d of a file that is long enough to be trimmed later\n", i);
    ws.write("big.txt", big);
    const ScopedEnv h("HOME", home.str());
    ScriptedModel model;
    const std::string read_big = R"({"path":"big.txt"})";
    model.replies = {call_reply("", "", {{"r1", "read_file", read_big}, {"r2", "read_file", read_big}, {"r3", "read_file", read_big}}),
                     text_reply("Answer one."), text_reply("Answer two.")};
    REQUIRE(model.start());
    AgentRig rig(ws.str(), model.url());
    rig.cfg.approval = "auto";

    const std::string dir = sessions.sub("s");
    const RpcTranscript t = serve_rpc(rig, dir,
                                      lines_of({R"({"id":1,"method":"prompt","params":{"text":"first question"}})",
                                                R"({"id":2,"method":"prompt","params":{"text":"second question"}})",
                                                R"({"id":3,"method":"compact"})",
                                                R"({"id":4,"method":"branch","params":{"label":"try-b","turn":1}})",
                                                R"({"id":5,"method":"status"})",
                                                R"({"id":6,"method":"branch","params":{"label":5}})",
                                                R"({"id":7,"method":"branch","params":{"turn":0}})",
                                                R"({"id":8,"method":"branch","params":{"turn":"x"}})",
                                                R"({"id":9,"method":"branch","params":{"turn":9}})",
                                                R"({"id":10,"method":"clear"})",
                                                R"({"id":11,"method":"status"})",
                                                R"({"id":12,"method":"compact"})",
                                                R"({"id":13,"method":"branch"})",
                                                R"({"id":14,"method":"shutdown"})"}));
    CHECK_EQ(t.exit_code, 0);
    const std::string parent_id = t.result(1)["session_id"].as_string();
    REQUIRE(!parent_id.empty());
    CHECK_EQ(t.result(1)["tool_calls"].as_int(), int64_t(3));
    CHECK_EQ(t.result(2)["session_id"].as_string(), parent_id);
    CHECK_EQ(t.result(2)["answer"].as_string(), std::string("Answer two."));

    // compact: old tool output is trimmed, nothing else is dropped.
    const json::Value& compacted = t.result(3);
    CHECK(compacted["changed"].as_bool());
    CHECK_EQ(compacted["tool_outputs_trimmed"].as_int(), int64_t(1));
    CHECK_EQ(compacted["exchanges_dropped"].as_int(), int64_t(0));
    CHECK_EQ(compacted["before_messages"].as_int(), int64_t(9));  // the system prompt counts, as in /compact
    CHECK_EQ(compacted["after_messages"].as_int(), int64_t(9));
    CHECK(compacted["after_chars"].as_int() < compacted["before_chars"].as_int());

    // branch: a new session that starts with the first exchange, copied from the saved file.
    const json::Value& branched = t.result(4);
    const std::string branch_id = branched["session_id"].as_string();
    CHECK(!branch_id.empty());
    CHECK(branch_id != parent_id);
    CHECK_EQ(branched["parent_session"].as_string(), parent_id);
    CHECK_EQ(branched["label"].as_string(), std::string("try-b"));
    CHECK_EQ(branched["branch_point"].as_int(), int64_t(1));
    CHECK_EQ(branched["parent_turns"].as_int(), int64_t(2));
    CHECK_EQ(branched["messages"].as_int(), int64_t(6));  // prompt, calls, three results, answer
    const json::Value& status = t.result(5);
    CHECK_EQ(status["session_id"].as_string(), branch_id);
    CHECK_EQ(status["parent_session"].as_string(), parent_id);
    CHECK_EQ(status["branch_point"].as_int(), int64_t(1));
    CHECK_EQ(status["label"].as_string(), std::string("try-b"));
    CHECK_EQ(status["messages"].as_int(), int64_t(6));
    CHECK_EQ(status["turns"].as_int(), int64_t(1));

    // Bad parameters are errors, and the conversation stays where it was.
    for (const int id : {6, 7, 8}) CHECK_EQ(t.error(id)["code"].as_int(), int64_t(-32602));
    CHECK(contains(t.error(6)["message"].as_string(), "params.label must be a string"));
    CHECK(contains(t.error(7)["message"].as_string(), "params.turn must be a whole number of 1 or more"));
    CHECK_EQ(t.error(9)["code"].as_int(), int64_t(-32000));
    CHECK(contains(t.error(9)["message"].as_string(), "turn 9 does not exist: the conversation has 1 turn"));

    // clear starts over under a new id; with nothing saved there is nothing to branch or compact.
    CHECK(t.result(10)["cleared"].as_bool());
    const std::string cleared_id = t.result(10)["session_id"].as_string();
    CHECK(!cleared_id.empty());
    CHECK(cleared_id != branch_id);
    CHECK(cleared_id != parent_id);
    CHECK_EQ(t.result(11)["session_id"].as_string(), cleared_id);
    CHECK_EQ(t.result(11)["messages"].as_int(), int64_t(0));
    CHECK(!t.result(11).contains("parent_session"));
    CHECK(!t.result(12)["changed"].as_bool(true));
    CHECK_EQ(t.result(12)["before_messages"].as_int(-1), int64_t(0));
    CHECK_EQ(t.error(13)["code"].as_int(), int64_t(-32000));
    CHECK(contains(t.error(13)["message"].as_string(), "nothing to branch yet"));

    // On disk: the parent with both its turns, and the branch that knows where it came from. No file for the cleared one.
    const std::vector<ag::SessionSummary> saved = ag::list_sessions(dir);
    REQUIRE(saved.size() == 2);
    for (const ag::SessionSummary& s : saved) {
        if (s.id == parent_id) {
            CHECK_EQ(s.turns, 2);
            CHECK(s.parent_session.empty());
        } else {
            CHECK_EQ(s.id, branch_id);
            CHECK_EQ(s.turns, 1);
            CHECK_EQ(s.parent_session, parent_id);
            CHECK_EQ(s.branch_point, 1);
            CHECK_EQ(s.label, std::string("try-b"));
        }
    }
    const std::string tree = ag::format_session_tree(saved, branch_id);
    CHECK(contains(tree, parent_id));
    CHECK(contains(tree, "[try-b]  from turn 1  1 turn"));
    // The compaction only touched what the agent held in memory: the branch got the full tool output.
    const auto branch_path = ag::find_session(dir, branch_id, nullptr);
    REQUIRE(branch_path.has_value());
    const auto branch_file = ag::load_session(*branch_path, nullptr);
    REQUIRE(branch_file.has_value());
    CHECK_EQ(branch_file->messages.size(), size_t(6));
    CHECK(!contains(branch_file->messages[2].content, "trimmed to fit the context window"));
    model.ts.stop();
}

TEST(rpc_reports_bad_prompts_and_failed_model_calls_and_keeps_serving) {
    Scratch ws("rpc-errors-ws"), sessions("rpc-errors-sessions");
    ScriptedModel model;  // no replies: every model request fails
    REQUIRE(model.start());
    AgentRig rig(ws.str(), model.url());
    const RpcTranscript t = serve_rpc(rig, sessions.sub("s"),
                                      lines_of({R"({"id":1,"method":"prompt"})",
                                                R"({"id":2,"method":"prompt","params":{"text":"   "}})",
                                                R"({"id":3,"method":"prompt","params":{"text":7}})",
                                                R"({"id":4,"method":"prompt","params":{"text":"hello"}})",
                                                R"({"id":5,"method":"status"})"}));
    CHECK_EQ(t.exit_code, 0);
    REQUIRE(t.lines.size() == 6);  // five responses and the "turn" event of the prompt that reached the model
    CHECK_EQ(t.event_kinds(), std::string("turn"));
    for (const int id : {1, 2, 3}) {
        CHECK_EQ(t.error(id)["code"].as_int(), int64_t(-32602));
        CHECK(contains(t.error(id)["message"].as_string(), "params.text must be a non-empty string"));
    }
    // A failed model call is a server error that still says how far the prompt got.
    CHECK_EQ(t.error(4)["code"].as_int(), int64_t(-32000));
    CHECK(!t.error(4)["message"].as_string().empty());
    CHECK_EQ(t.error(4)["data"]["turns"].as_int(), int64_t(1));
    CHECK_EQ(t.error(4)["data"]["tool_calls"].as_int(), int64_t(0));
    CHECK(!t.error(4)["data"]["session_id"].as_string().empty());
    // The server is still there; the prompt that could not be answered is in the conversation.
    CHECK_EQ(t.result(5)["messages"].as_int(), int64_t(1));
    CHECK_EQ(t.result(5)["turns"].as_int(), int64_t(1));
    CHECK_EQ(model.bodies().size(), size_t(1));
    model.ts.stop();

    // Without saved sessions there is no session id and nothing to branch.
    AgentRig plain(ws.str());
    const RpcTranscript u = serve_rpc(plain, std::string(),
                                      lines_of({R"({"id":1,"method":"status"})", R"({"id":2,"method":"branch"})",
                                                R"({"id":3,"method":"clear"})"}));
    CHECK_EQ(u.exit_code, 0);
    CHECK_EQ(u.result(1)["session_id"].as_string(), std::string());
    CHECK_EQ(u.error(2)["code"].as_int(), int64_t(-32000));
    CHECK(contains(u.error(2)["message"].as_string(), "branching needs saved sessions"));
    CHECK(u.result(3)["cleared"].as_bool());
}

TEST(rpc_input_edge_cases_and_exit_codes) {
    Scratch ws("rpc-edge-ws"), sessions("rpc-edge-sessions");
    AgentRig rig(ws.str());
    const std::string dir = sessions.sub("s");

    // The end of the input ends the server like `shutdown`. A last line needs no newline, and CRLF is fine.
    RpcTranscript t = serve_rpc(rig, dir, "{\"id\":1,\"method\":\"list_tools\"}\r\n{\"id\":2,\"method\":\"status\"}");
    CHECK_EQ(t.exit_code, 0);
    REQUIRE(t.lines.size() == 2);
    CHECK(t.response(1).contains("result"));
    CHECK(t.response(2).contains("result"));

    // Nothing at all is fine too.
    t = serve_rpc(rig, dir, std::string());
    CHECK_EQ(t.exit_code, 0);
    CHECK(t.lines.empty());

    // A request line over 16 MiB is skipped, with an error, and the next line is served.
    const std::string huge = R"({"id":1,"method":"status","params":{"pad":")" + std::string((16u << 20) + 64, 'x') + R"("}})";
    t = serve_rpc(rig, dir, huge + "\n" + R"({"id":2,"method":"list_tools"})" + "\n");
    CHECK_EQ(t.exit_code, 0);
    REQUIRE(t.lines.size() == 2);
    CHECK(t.lines[0]["id"].is_null());
    CHECK_EQ(t.lines[0]["error"]["code"].as_int(), int64_t(-32600));
    CHECK(contains(t.lines[0]["error"]["message"].as_string(), "longer than 16 MiB"));
    CHECK(t.response(2).contains("result"));

    // A server that was told to stop (Ctrl+C) answers nothing and exits 130.
    std::atomic<bool> stopped{true};
    t = serve_rpc(rig, dir, lines_of({R"({"id":1,"method":"status"})"}), &stopped);
    CHECK_EQ(t.exit_code, 130);
    CHECK(t.lines.empty());

    // A client that went away: the first write fails, the server stops and exits 1.
    proc::ignore_sigpipe();
    Scratch io("rpc-edge-io");
    io.write("in.jsonl", lines_of({R"({"id":1,"method":"status"})", R"({"id":2,"method":"status"})"}));
    const int in_fd = ::open(io.sub("in.jsonl").c_str(), O_RDONLY);
    int pipe_fds[2] = {-1, -1};
    REQUIRE(in_fd >= 0);
    REQUIRE(::pipe(pipe_fds) == 0);
    ::close(pipe_fds[0]);
    std::atomic<bool> stop{false};
    server::RpcOptions options;
    options.sessions_dir = dir;
    const int code = server::run_rpc(rig.cfg, rig.shell, rig.registry, rig.workspace, options, in_fd, pipe_fds[1], stop);
    ::close(in_fd);
    ::close(pipe_fds[1]);
    CHECK_EQ(code, 1);
    CHECK(stop.load());
}

// ---- the binary: chat commands, pkg, tools and rpc ----------------------------------------------------------------

namespace {

// The built `sledge`; empty when this test program was not built next to one (the tests that need it then do nothing).
std::string cli_binary() {
#ifdef SLEDGE_CLI_PATH
    return path_exists(SLEDGE_CLI_PATH) ? std::string(SLEDGE_CLI_PATH) : std::string();
#else
    return std::string();
#endif
}

// A clean environment for the binary: HOME is a scratch directory, and nothing of the developer's own setup (config,
// XDG directories, SLEDGE_* variables) reaches it.
class CliEnv {
public:
    explicit CliEnv(const std::string& home) : home_("HOME", home) {
        for (const char* name : {"XDG_DATA_HOME", "XDG_CONFIG_HOME", "SLEDGE_CONFIG", "SLEDGE_AUTH", "SLEDGE_PROFILE",
                                 "SLEDGE_PROVIDER", "SLEDGE_API_URL", "SLEDGE_API_KEY", "SLEDGE_MODEL", "SLEDGE_TOOL_MODE",
                                 "SLEDGE_REASONING_EFFORT", "SLEDGE_PRIVILEGE", "SLEDGE_WORKSPACE", "SLEDGE_APPROVAL",
                                 "SLEDGE_ADB_SERIAL"}) {
            cleared_.push_back(std::make_unique<ScopedEnv>(name, std::string(), true));
        }
        // The providers' own key variables (OPENAI_API_KEY, GITHUB_COPILOT_TOKEN, ...) are not the developer's to lend.
        for (const ProviderInfo& p : provider_catalog()) {
            if (!p.key_env.empty()) cleared_.push_back(std::make_unique<ScopedEnv>(p.key_env.c_str(), std::string(), true));
        }
    }

private:
    ScopedEnv home_;
    std::vector<std::unique_ptr<ScopedEnv>> cleared_;
};

// Runs the binary with `input` on stdin; stdout and stderr are kept apart.
proc::Result run_sledge(const std::vector<std::string>& args, const std::string& input = std::string()) {
    std::vector<std::string> argv = {cli_binary(), "--no-color"};
    argv.insert(argv.end(), args.begin(), args.end());
    proc::Options o;
    o.timeout_ms = 60000;
    o.merge_stderr = false;
    o.stdin_data = input;
    return proc::run(argv, o);
}

// The first word after `marker` in `text`.
std::string word_after(const std::string& text, const std::string& marker) {
    const size_t at = text.find(marker);
    if (at == std::string::npos) return {};
    const size_t from = at + marker.size();
    return text.substr(from, text.find_first_of(" \n", from) - from);
}

// A workspace extension with a read-only tool, cli_echo, and one that needs approval, cli_change.
void write_cli_extension(const Scratch& ws) {
    write_extension(ws, ".sledge/extensions/cli",
                    R"({"name":"cli_ext","description":"CLI test extension","executable":"./run.sh",
                        "tools":[{"name":"cli_echo","description":"Echoes","read_only":true},
                                 {"name":"cli_change","description":"Changes things"}]})",
                    "cat >/dev/null\nprintf '%s\\n' '{\"ok\":true,\"text\":\"cli echo\"}'\n");
}

}  // namespace

TEST(cli_chat_branches_resumes_and_draws_the_tree) {
    if (cli_binary().empty()) return;
    Scratch home("cli-tree-home"), ws("cli-tree-ws");
    const std::string dir = home.sub(".sledge/sessions");
    const std::string parent = "20261222-100000-aaaa";
    const std::string sibling = "20261222-110000-bbbb";
    REQUIRE(!write_branch(dir, parent, "2020-01-01T09:00:00Z", "", 0, "", sample_conversation()).empty());
    REQUIRE(!write_branch(dir, sibling, "2020-01-01T10:00:00Z", parent, 1, "try-b", first_exchange_of_sample()).empty());
    CliEnv env(home.str());

    const proc::Result r = run_sledge({"--workspace", ws.str(), "chat", "--session", parent},
                                      "/tree\n"
                                      "/branch side-quest 1\n"
                                      "/tree\n"
                                      "/branch 9\n"
                                      "/branch oops 0\n"
                                      "/status\n"
                                      "/resume " + parent + "\n"
                                      "/status\n"
                                      "/exit\n");
    CHECK(r.ok());
    const std::string& out = r.out;
    CHECK(contains(out, "resumed " + parent + ": 2 prompt(s), 8 message(s), 2 tool call(s)"));

    // /tree before branching: the parent (where we are) and the sibling branch under it.
    CHECK(contains(out, "* " + parent + "  2 turns  \"Why does it stutter? And is it hot?\""));
    CHECK(contains(out, "`-- " + sibling + "  [try-b]  from turn 1  1 turn"));
    CHECK(contains(out, "* is where you are; /resume <id> switches to any of them"));

    // /branch keeps the first turn only, and moves to the new session.
    const std::string child = word_after(out, "branched ");
    REQUIRE(!child.empty());
    CHECK(child != parent);
    CHECK(contains(out, "branched " + child + " from " + parent + " at turn 1 of 2  [side-quest]"));
    CHECK(contains(out, "4 message(s) copied. You are on the branch now"));
    CHECK(contains(out, "/resume " + parent + " returns to the parent."));
    // ...and /tree now stars the child, which is the newest branch.
    CHECK(contains(out, "  " + parent + "  2 turns"));
    CHECK(contains(out, "|-- " + sibling + "  [try-b]  from turn 1  1 turn"));
    CHECK(contains(out, "* `-- " + child + "  [side-quest]  from turn 1  1 turn"));
    // Mistakes are explained and change nothing.
    CHECK(contains(out, "turn 9 does not exist: the conversation has 1 turn"));
    CHECK(contains(out, "the turn must be a whole number of 1 or more"));
    // /status knows it is on a branch; after /resume of the parent it is not.
    CHECK(contains(out, "branch     [side-quest] from " + parent + " at turn 1"));
    const size_t second_status = out.rfind("session    ");
    REQUIRE(second_status != std::string::npos);
    CHECK(contains(out, "session    " + child));
    CHECK(contains(out.substr(second_status), "session    " + parent));
    CHECK(!contains(out.substr(second_status), "branch     "));

    // The files: the parent is untouched, the branch holds the first turn and says where it came from.
    const std::vector<ag::SessionSummary> saved = ag::list_sessions(dir);
    REQUIRE(saved.size() == 3);
    for (const ag::SessionSummary& s : saved) {
        if (s.id == parent) {
            CHECK_EQ(s.turns, 2);
            CHECK_EQ(s.messages, 8);
        } else if (s.id == child) {
            CHECK_EQ(s.turns, 1);
            CHECK_EQ(s.messages, 4);
            CHECK_EQ(s.parent_session, parent);
            CHECK_EQ(s.branch_point, 1);
            CHECK_EQ(s.label, std::string("side-quest"));
        } else {
            CHECK_EQ(s.id, sibling);
        }
    }

    // A second run: continue the branch of a branch with /fork, then go back and forth between sessions.
    const proc::Result r2 = run_sledge({"--workspace", ws.str(), "chat", "--session", sibling},
                                       "/fork grandchild\n"
                                       "/tree\n"
                                       "/resume " + sibling + "\n"
                                       "/status\n"
                                       "/exit\n");
    CHECK(r2.ok());
    const std::string grandchild = word_after(r2.out, "branched ");
    REQUIRE(!grandchild.empty());
    CHECK(contains(r2.out, "branched " + grandchild + " from " + sibling + " at turn 1 of 1  [grandchild]"));
    // The tree starts at the oldest saved ancestor (the parent has two branches by now) and nests the grandchild
    // under the sibling.
    CHECK(contains(r2.out, "  " + parent + "  2 turns"));
    CHECK(contains(r2.out, "|-- " + sibling + "  [try-b]  from turn 1  1 turn"));
    CHECK(contains(r2.out, "* |   `-- " + grandchild + "  [grandchild]  from turn 1  1 turn"));
    CHECK(contains(r2.out, "`-- " + child + "  [side-quest]  from turn 1  1 turn"));
    CHECK(contains(r2.out.substr(r2.out.rfind("session    ")), "session    " + sibling));
}

TEST(cli_chat_lists_extensions_packages_skills_and_prompts) {
    if (cli_binary().empty()) return;
    Scratch home("cli-lists-home"), ws("cli-lists-ws"), src("cli-lists-pkg");
    write_cli_extension(ws);
    ws.write(".sledge/extensions/broken/extension.json",
             R"({"name":"broken","executable":"./missing.sh","tools":[{"name":"x","description":"d"}]})");
    make_package_source(src);
    CliEnv env(home.str());
    const proc::Result installed = run_sledge({"--workspace", ws.str(), "pkg", "install", src.str()});
    REQUIRE(installed.ok());

    const proc::Result r = run_sledge({"--workspace", ws.str(), "chat", "--no-session"},
                                      "/extensions\n/packages\n/skills\n/prompts\n/help\n/tree\n/branch\n/exit\n");
    CHECK(r.ok());
    const std::string& out = r.out;
    // The extension that works is loaded, a tool that changes things says it asks first, the one that does not is a warning.
    CHECK(contains(out, "2 extension(s) loaded (/extensions)"));
    CHECK(contains(out, "cli_ext"));
    CHECK(contains(out, "CLI test extension  (workspace)"));
    CHECK(contains(out, "tools: cli_echo, cli_change (asks first)"));
    CHECK(contains(out, "profiler"));
    CHECK(contains(out, "(package gfx-tools)"));
    CHECK(contains(out, "tools: profile_frame"));
    CHECK(contains(out, "warning: ") && contains(out, "broken"));
    CHECK(contains(r.err, "warning: ") && contains(r.err, "broken"));
    // /packages
    CHECK(contains(out, "NAME"));
    CHECK(contains(out, "gfx-tools"));
    CHECK(contains(out, "1.2.0"));
    CHECK(contains(out, "Graphics debugging helpers"));
    // Skills and prompts that came from a package say so.
    CHECK(contains(out, "vulkan") && contains(out, "Vulkan validation tips  (package gfx-tools)"));
    CHECK(contains(out, "/review") && contains(out, "Review a shader  (package gfx-tools)"));
    // The help lists every new command.
    for (const char* cmd : {"/branch [label] [turn]", "/tree ", "/extensions ", "/packages "}) CHECK(contains(out, cmd));
    // Without saved sessions there is nothing to draw or fork.
    CHECK(contains(out, "sessions are not being saved"));
    CHECK(contains(out, "branching needs saved sessions"));
}

TEST(cli_chat_branches_a_live_conversation) {
    if (cli_binary().empty()) return;
    Scratch home("cli-live-home"), ws("cli-live-ws");
    ScriptedModel model;
    model.replies = {text_reply("Hello there."), text_reply("Fine, thanks."), text_reply("More.")};
    REQUIRE(model.start());
    CliEnv env(home.str());

    const proc::Result r = run_sledge({"--workspace", ws.str(), "--api-url", model.url(), "chat"},
                                      "hello\n"
                                      "how are you\n"
                                      "/branch live 1\n"
                                      "and more\n"
                                      "/tree\n"
                                      "/exit\n");
    CHECK(r.ok());
    CHECK(contains(r.out, "Hello there."));
    CHECK(contains(r.out, "Fine, thanks."));
    CHECK(contains(r.out, "More."));
    const std::string child = word_after(r.out, "branched ");
    REQUIRE(!child.empty());
    CHECK(contains(r.out, " at turn 1 of 2  [live]"));

    // The third model request belongs to the branch: the first exchange, then the new prompt, and nothing of the
    // second exchange of the parent.
    const std::vector<std::string> bodies = model.bodies();
    REQUIRE(bodies.size() == 3);
    CHECK(contains(bodies[2], "hello"));
    CHECK(contains(bodies[2], "Hello there."));
    CHECK(contains(bodies[2], "and more"));
    CHECK(!contains(bodies[2], "how are you"));
    CHECK(!contains(bodies[2], "Fine, thanks."));
    model.ts.stop();

    // On disk: the parent keeps its two exchanges, the branch has the first one plus the new one.
    const std::vector<ag::SessionSummary> saved = ag::list_sessions(home.sub(".sledge/sessions"));
    REQUIRE(saved.size() == 2);
    for (const ag::SessionSummary& s : saved) {
        if (s.id == child) {
            CHECK_EQ(s.turns, 2);
            CHECK_EQ(s.label, std::string("live"));
            CHECK_EQ(s.branch_point, 1);
            CHECK_EQ(s.first_prompt, std::string("hello"));
        } else {
            CHECK_EQ(s.turns, 2);
            CHECK(s.parent_session.empty());
        }
    }
    const std::string parent = saved[0].id == child ? saved[1].id : saved[0].id;
    CHECK(contains(r.out, "* `-- " + child + "  [live]  from turn 1  2 turns"));
    CHECK(contains(r.out, "  " + parent + "  2 turns  \"hello\""));
}

TEST(cli_pkg_installs_lists_and_removes_packages) {
    if (cli_binary().empty()) return;
    Scratch home("cli-pkg-home"), ws("cli-pkg-ws"), src("cli-pkg-src");
    make_package_source(src);
    CliEnv env(home.str());
    const auto pkg = [&](std::vector<std::string> args) {
        args.insert(args.begin(), {"--workspace", ws.str(), "pkg"});
        return run_sledge(args);
    };
    const std::string packages = home.sub(".sledge/packages");

    proc::Result r = pkg({"list"});
    CHECK(r.ok());
    CHECK_EQ(r.out, std::string("no packages installed\n"));
    r = pkg({"list", "--json"});
    CHECK(r.ok());
    auto listing = json::parse(r.out);
    REQUIRE(listing.has_value());
    CHECK_EQ((*listing)["packages"].size(), size_t(0));

    r = pkg({"install", src.str()});
    CHECK(r.ok());
    CHECK(contains(r.out, "installed gfx-tools"));
    CHECK(contains(r.out, packages + "/gfx-tools"));
    CHECK(contains(r.out, "provides: skills: vulkan; prompts: review; extensions: profiler"));
    CHECK(contains(r.err, "extensions are programs that run with your privileges"));
    CHECK(path_exists(packages + "/gfx-tools/skills/vulkan/SKILL.md"));
    CHECK(path_exists(packages + "/gfx-tools/prompts/review.md"));
    CHECK(path_exists(packages + "/gfx-tools/extensions/profiler/extension.json"));

    r = pkg({"list"});
    CHECK(r.ok());
    CHECK(contains(r.out, "NAME") && contains(r.out, "gfx-tools") && contains(r.out, "1.2.0") &&
          contains(r.out, "Graphics debugging helpers"));
    CHECK(contains(r.out, "directory: " + packages));
    r = pkg({"list", "--json"});
    CHECK(r.ok());
    listing = json::parse(r.out);
    REQUIRE(listing.has_value());
    CHECK_EQ((*listing)["dir"].as_string(), packages);
    REQUIRE((*listing)["packages"].size() == 1);
    const json::Value& entry = (*listing)["packages"][0];
    CHECK_EQ(entry["name"].as_string(), std::string("gfx-tools"));
    CHECK_EQ(entry["version"].as_string(), std::string("1.2.0"));
    CHECK_EQ(entry["skills"][0].as_string(), std::string("vulkan"));
    CHECK_EQ(entry["prompts"][0].as_string(), std::string("review"));
    CHECK_EQ(entry["extensions"][0].as_string(), std::string("profiler"));

    // An installed package is not replaced without --force; --name installs a second copy under another name.
    r = pkg({"install", src.str()});
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "package 'gfx-tools' is already installed"));
    r = pkg({"install", src.str(), "--force"});
    CHECK(r.ok());
    CHECK(contains(r.out, "replaced gfx-tools"));
    r = pkg({"install", src.str(), "--name", "copy"});
    CHECK(r.ok());
    CHECK(contains(r.out, "installed copy"));
    CHECK_EQ(join(list_directory(packages), ","), std::string("copy,gfx-tools"));

    // Things that are not packages, and commands that are not commands.
    Scratch empty("cli-pkg-empty");
    empty.write("notes.txt", "nothing here");
    r = pkg({"install", empty.str()});
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "error:"));
    r = pkg({"install", ws.sub("does-not-exist")});
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "error:"));
    r = pkg({"install", src.str(), "--name", "../evil"});
    CHECK_EQ(r.exit_code, 1);
    CHECK(!path_exists(home.sub(".sledge/evil")));
    const std::vector<std::vector<std::string>> misuse = {{}, {"install"}, {"remove"}, {"bogus"}, {"list", "extra"}};
    for (const std::vector<std::string>& args : misuse) {
        r = pkg(args);
        CHECK_EQ(r.exit_code, 2);
        CHECK(contains(r.err, "usage: sledge pkg list"));
    }

    // remove
    r = pkg({"remove", "copy"});
    CHECK(r.ok());
    CHECK(contains(r.out, "removed copy"));
    CHECK(!path_exists(packages + "/copy"));
    CHECK(path_exists(packages + "/gfx-tools"));
    r = pkg({"remove", "copy"});
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "no package named 'copy' is installed"));
    r = pkg({"remove", "../gfx-tools"});
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "is not a package name"));
    CHECK(path_exists(packages + "/gfx-tools"));
    r = pkg({"remove", "gfx-tools"});
    CHECK(r.ok());
    r = pkg({"list"});
    CHECK_EQ(r.out, std::string("no packages installed\n"));
}

TEST(cli_tools_lists_and_runs_extension_tools_and_rpc_serves_them) {
    if (cli_binary().empty()) return;
    Scratch home("cli-ext-home"), ws("cli-ext-ws");
    write_cli_extension(ws);
    ws.write(".sledge/extensions/broken/extension.json",
             R"({"name":"broken","executable":"./missing.sh","tools":[{"name":"x","description":"d"}]})");
    ws.write("notes.txt", "hello notes\n");
    ScriptedModel model;
    model.replies = {call_reply("Check.", "Looking.", {{"c1", "cli_echo", "{}"}}), call_reply("", "Echoed.", {})};
    REQUIRE(model.start());
    CliEnv env(home.str());
    const ScopedEnv native("SLEDGE_TOOL_MODE", "native");

    // tools / tool
    proc::Result r = run_sledge({"--workspace", ws.str(), "tools", "--json"});
    CHECK(r.ok());
    CHECK(contains(r.out, "cli_echo") && contains(r.out, "cli_change"));
    CHECK(contains(r.err, "warning: ") && contains(r.err, "broken"));
    r = run_sledge({"--workspace", ws.str(), "tool", "cli_echo", "{}"});
    CHECK(r.ok());
    CHECK(contains(r.out, "cli echo"));

    // rpc: a prompt that uses the extension's tool, then the other methods, then shutdown.
    const std::string input = lines_of({R"({"id":1,"method":"prompt","params":{"text":"echo please"}})",
                                        R"({"id":2,"method":"status"})",
                                        R"({"id":3,"method":"list_tools"})",
                                        R"({"id":4,"method":"branch","params":{"label":"cli-branch"}})",
                                        R"({"id":5,"method":"compact"})",
                                        R"({"id":6,"method":"nope"})",
                                        "not json",
                                        R"({"id":7,"method":"clear"})",
                                        R"({"id":8,"method":"shutdown"})",
                                        R"({"id":9,"method":"status"})"});
    r = run_sledge({"--workspace", ws.str(), "--api-url", model.url(), "rpc"}, input);
    CHECK_EQ(r.exit_code, 0);
    CHECK(contains(r.err, "warning: ") && contains(r.err, "broken"));  // diagnostics stay off stdout
    RpcTranscript t;
    parse_rpc_output(r.out, t);
    CHECK_EQ(t.event_kinds(), std::string("turn,reasoning,content,tool_start,tool_end,turn,content"));
    REQUIRE(model.bodies().size() == 2);
    CHECK(contains(model.bodies()[0], "\"cli_echo\""));  // the extension's tool is in the request's tool list
    CHECK_EQ(t.result(1)["answer"].as_string(), std::string("Echoed."));
    CHECK_EQ(t.result(1)["turns"].as_int(), int64_t(2));
    CHECK_EQ(t.result(1)["tool_calls"].as_int(), int64_t(1));
    const auto ends = t.events("tool_end");
    REQUIRE(ends.size() == 1);
    CHECK_EQ((*ends[0])["name"].as_string(), std::string("cli_echo"));
    CHECK((*ends[0])["ok"].as_bool());
    const std::string session_id = t.result(1)["session_id"].as_string();
    CHECK(!session_id.empty());
    CHECK(path_exists(home.sub(".sledge/sessions/" + session_id + ".jsonl")));
    CHECK_EQ(t.result(2)["session_id"].as_string(), session_id);
    CHECK_EQ(t.result(2)["messages"].as_int(), int64_t(4));
    REQUIRE(t.result(2)["extensions"].size() == 1);
    CHECK_EQ(t.result(2)["extensions"][0]["name"].as_string(), std::string("cli_ext"));
    CHECK(has_string(t.result(2)["tools"], "cli_echo"));
    CHECK(has_named(t.result(3)["tools"], "cli_change"));
    CHECK_EQ(t.result(4)["parent_session"].as_string(), session_id);
    CHECK_EQ(t.result(4)["label"].as_string(), std::string("cli-branch"));
    CHECK(t.result(5).contains("before_chars"));
    CHECK_EQ(t.error(6)["code"].as_int(), int64_t(-32601));
    CHECK_EQ(t.position_of(9), t.lines.size());  // nothing after shutdown
    CHECK(t.result(7)["cleared"].as_bool());
    CHECK(t.result(8)["ok"].as_bool());
    // Every line of stdout was a JSON document, the unparsable request's error included.
    bool saw_parse_error = false;
    for (const json::Value& l : t.lines) {
        if (l["id"].is_null() && l["error"]["code"].as_int() == -32700) saw_parse_error = true;
    }
    CHECK(saw_parse_error);
    model.ts.stop();

    // The branch the server made is a real session file, with the first exchange copied into it.
    const std::vector<ag::SessionSummary> saved = ag::list_sessions(home.sub(".sledge/sessions"));
    REQUIRE(saved.size() == 2);
    const std::string tree = ag::format_session_tree(saved, t.result(4)["session_id"].as_string());
    CHECK(contains(tree, "[cli-branch]  from turn 1  1 turn"));
    CHECK(contains(tree, session_id));

    // With --no-session nothing is saved, and the server says so when asked to branch.
    r = run_sledge({"--workspace", ws.str(), "--no-session", "rpc"},
                   lines_of({R"({"id":1,"method":"branch"})", R"({"id":2,"method":"shutdown"})"}));
    CHECK_EQ(r.exit_code, 0);
    RpcTranscript u;
    parse_rpc_output(r.out, u);
    CHECK(contains(u.error(1)["message"].as_string(), "branching needs saved sessions"));
    CHECK_EQ(ag::list_sessions(home.sub(".sledge/sessions")).size(), size_t(2));
}

// ---- provider logins: the Termux shell, the provider catalog, auth.json and the sign-in flows -----------------------------

namespace {

// Clears every variable a provider takes its key from, so the developer's own keys never reach a test.
class NoProviderKeys {
public:
    NoProviderKeys() {
        for (const ProviderInfo& p : provider_catalog()) {
            if (!p.key_env.empty()) cleared_.push_back(std::make_unique<ScopedEnv>(p.key_env.c_str(), std::string(), true));
        }
    }

private:
    std::vector<std::unique_ptr<ScopedEnv>> cleared_;
};

unsigned perm_bits(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 ? static_cast<unsigned>(st.st_mode & 0777) : 0u;
}

json::Value read_json_file(const std::string& path) {
    const auto text = read_text_file(path);
    if (!text) return json::Value();
    return json::parse(*text).value_or(json::Value());
}

StoredCredential api_key_login(const std::string& provider, const std::string& key, const std::string& model = std::string(),
                               const std::string& url = std::string()) {
    StoredCredential c;
    c.provider = provider;
    c.type = "api_key";
    c.api_key = key;
    c.default_model = model;
    c.api_url = url;
    return c;
}

StoredCredential copilot_login(const std::string& github_token, const std::string& copilot_token, int64_t expires_at,
                               const std::string& api_base = std::string(), const std::string& model = std::string()) {
    StoredCredential c;
    c.provider = "github-copilot";
    c.type = "oauth_copilot";
    c.github_token = github_token;
    c.copilot_token = copilot_token;
    c.copilot_expires_at = expires_at;
    c.api_base = api_base;
    c.default_model = model;
    return c;
}

// The settings `provider` has once its defaults, and the login saved in `auth_path`, are filled in.
LlmSettings provider_settings(const std::string& provider, const std::string& auth_path = std::string()) {
    LlmSettings s;
    s.provider = provider;
    finalize_llm(s, auth_path);
    return s;
}

std::string upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return s;
}

}  // namespace

TEST(shell_resolution_prefers_the_termux_prefix_shell) {
    Scratch prefix("termux-prefix"), bare("termux-bare"), ws("termux-ws");
    // A $PREFIX/bin/sh that says it ran and then hands the command to the system shell.
    prefix.write("bin/sh", "#!/bin/sh\necho termux-sh-ran\nexec /bin/sh \"$@\"\n");
    fs::permissions(prefix.sub("bin/sh"), fs::perms::owner_all);
    const std::string termux_sh = prefix.sub("bin/sh");
    const std::string system_sh = proc::resolve_shell_path("");
    CHECK(system_sh == "/system/bin/sh" || system_sh == "/bin/sh");

    CHECK_EQ(proc::resolve_shell_path(prefix.str()), termux_sh);
    CHECK_EQ(proc::resolve_shell_path(prefix.str() + "/"), termux_sh);
    // Everywhere else the platform shell stays: a prefix without a shell, one that cannot run, a directory in its place.
    CHECK_EQ(proc::resolve_shell_path(bare.str()), system_sh);
    bare.write("bin/sh", "#!/bin/sh\n");  // written without the executable bit
    CHECK_EQ(proc::resolve_shell_path(bare.str()), system_sh);
    fs::create_directories(fs::path(bare.str()) / "dir/bin/sh");
    CHECK_EQ(proc::resolve_shell_path(bare.str() + "/dir"), system_sh);

    {
        const ScopedEnv p("PREFIX", prefix.str());
        CHECK_EQ(proc::shell_path(), termux_sh);  // read on every call, never cached
        CHECK_EQ(proc::resolve_shell_path(), termux_sh);
        const proc::Result r = proc::shell("echo hi");
        CHECK(r.ok());
        CHECK_EQ(r.out, std::string("termux-sh-ran\nhi\n"));
        // shell_exec, the agent's shell tool, reaches git, clang, cmake and the rest of $PREFIX/bin the same way.
        DeviceShell shell;
        const tools::Workspace workspace(ws.str());
        tools::ShellExecOptions opt;
        opt.command = "echo from-the-tool";
        const json::Value out = tools::shell_exec(shell, workspace, opt);
        CHECK_EQ(out["exit_code"].as_int(), int64_t(0));
        CHECK(contains(out["output"].as_string(), "termux-sh-ran"));
        CHECK(contains(out["output"].as_string(), "from-the-tool"));
    }
    {
        const ScopedEnv p("PREFIX", bare.str() + "/dir");  // set, but there is no shell in it
        CHECK_EQ(proc::shell_path(), system_sh);
    }
    {
        const ScopedEnv p("PREFIX", std::string());  // set to nothing
        CHECK_EQ(proc::shell_path(), system_sh);
    }
    {
        const ScopedEnv p("PREFIX", std::string(), true);  // not set at all
        CHECK_EQ(proc::shell_path(), system_sh);
        CHECK_EQ(proc::shell("echo hi").out, std::string("hi\n"));
    }
}

TEST(provider_catalog_has_the_18_providers_with_endpoints_aliases_and_key_variables) {
    NoProviderKeys clean;
    struct Expected {
        const char* name;
        std::vector<std::string> aliases;
        const char* url;
        const char* key_env;
        AuthKind auth;
    };
    const std::vector<Expected> expected = {
        {"local", {"fenrir", "llama", "llama-server", "llamacpp", "llama.cpp"}, "http://127.0.0.1:8080/v1/chat/completions", "", AuthKind::None},
        {"ollama", {}, "http://127.0.0.1:11434/v1/chat/completions", "", AuthKind::None},
        {"github-copilot", {"copilot", "github"}, "https://api.githubcopilot.com/chat/completions", "GITHUB_COPILOT_TOKEN", AuthKind::OAuthCopilot},
        {"anthropic", {"claude"}, "https://api.anthropic.com/v1/messages", "ANTHROPIC_API_KEY", AuthKind::ApiKey},
        {"openai", {"gpt", "chatgpt"}, "https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY", AuthKind::ApiKey},
        {"openai-codex", {"codex", "chatgpt-oauth"}, "https://chatgpt.com/backend-api/codex/responses", "OPENAI_CODEX_TOKEN", AuthKind::OAuthCodex},
        {"gemini", {"google"}, "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY", AuthKind::ApiKey},
        {"openrouter", {}, "https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", AuthKind::ApiKey},
        {"xai", {"grok"}, "https://api.x.ai/v1/chat/completions", "XAI_API_KEY", AuthKind::ApiKey},
        {"deepseek", {}, "https://api.deepseek.com/v1/chat/completions", "DEEPSEEK_API_KEY", AuthKind::ApiKey},
        {"groq", {}, "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", AuthKind::ApiKey},
        {"mistral", {}, "https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY", AuthKind::ApiKey},
        {"together", {}, "https://api.together.xyz/v1/chat/completions", "TOGETHER_API_KEY", AuthKind::ApiKey},
        {"fireworks", {}, "https://api.fireworks.ai/inference/v1/chat/completions", "FIREWORKS_API_KEY", AuthKind::ApiKey},
        {"cerebras", {}, "https://api.cerebras.ai/v1/chat/completions", "CEREBRAS_API_KEY", AuthKind::ApiKey},
        {"moonshot", {"kimi"}, "https://api.moonshot.ai/v1/chat/completions", "MOONSHOT_API_KEY", AuthKind::ApiKey},
        {"zai", {"zhipu", "glm"}, "https://api.z.ai/api/paas/v4/chat/completions", "ZAI_API_KEY", AuthKind::ApiKey},
        {"custom", {}, "", "", AuthKind::ApiKey},
    };
    const std::vector<ProviderInfo>& catalog = provider_catalog();
    REQUIRE(catalog.size() == expected.size());
    CHECK_EQ(catalog.size(), size_t(18));
    for (size_t i = 0; i < expected.size(); ++i) {
        const Expected& e = expected[i];
        const ProviderInfo& p = catalog[i];
        CHECK_EQ(p.name, std::string(e.name));
        CHECK_EQ(join(p.aliases, ","), join(e.aliases, ","));
        CHECK_EQ(p.url, std::string(e.url));
        CHECK_EQ(p.key_env, std::string(e.key_env));
        CHECK(p.auth == e.auth);
        CHECK(!p.display.empty());
        CHECK_EQ(p.local_server, p.auth == AuthKind::None);

        // Every spelling finds the provider, in any case and with stray spaces.
        std::vector<std::string> spellings = e.aliases;
        spellings.push_back(e.name);
        for (const std::string& spelling : spellings) {
            const ProviderInfo* found = find_provider(spelling);
            REQUIRE(found != nullptr);
            CHECK_EQ(found->name, p.name);
            CHECK_EQ(canonical_provider("  " + upper(spelling) + " "), p.name);
        }

        // Its defaults become settings: endpoint, key from its variable, tool mode and model.
        std::unique_ptr<ScopedEnv> key;
        if (!p.key_env.empty()) key = std::make_unique<ScopedEnv>(p.key_env.c_str(), "key-of-" + p.name);
        const LlmSettings s = provider_settings(spellings.front());
        CHECK_EQ(s.provider, p.name);
        CHECK_EQ(s.api_url, p.url);
        CHECK_EQ(s.api_key, p.key_env.empty() ? std::string() : "key-of-" + p.name);
        CHECK_EQ(s.tool_mode, p.local_server ? std::string("xml") : std::string("native"));
        CHECK_EQ(s.model, p.default_model);
        CHECK_EQ(s.local_server(), p.local_server);
    }

    // GitHub Copilot's endpoint is the fallback of the host the token exchange names; ollama is no longer a local alias.
    CHECK_EQ(canonical_provider("ollama"), std::string("ollama"));
    CHECK_EQ(canonical_provider(" Frobnicate "), std::string("frobnicate"));
    CHECK(find_provider("frobnicate") == nullptr);
    CHECK(find_provider("") == nullptr);
    CHECK(find_provider("openai-compatible") == nullptr);
    CHECK_EQ(provider_settings("local").temperature.value_or(-1), 0.2);
    CHECK(!provider_settings("openai").temperature.has_value());

    // A bare URL tells which provider it belongs to.
    const std::pair<const char*, const char*> hosts[] = {
        {"https://api.githubcopilot.com/chat/completions", "github-copilot"},
        {"https://api.individual.githubcopilot.com", "github-copilot"},
        {"https://api.anthropic.com/v1", "anthropic"},
        {"https://openrouter.ai/api/v1", "openrouter"},
        {"https://api.openai.com/v1", "openai"},
        {"https://generativelanguage.googleapis.com/v1beta/openai", "gemini"},
        {"https://api.x.ai/v1", "xai"},
        {"https://api.deepseek.com", "deepseek"},
        {"https://api.groq.com/openai/v1", "groq"},
        {"https://api.mistral.ai/v1", "mistral"},
        {"https://api.together.xyz/v1", "together"},
        {"https://api.fireworks.ai/inference/v1", "fireworks"},
        {"https://api.cerebras.ai/v1", "cerebras"},
        {"https://api.moonshot.ai/v1", "moonshot"},
        {"https://api.z.ai/api/paas/v4", "zai"},
        {"http://127.0.0.1:11434/v1", "ollama"},
        {"http://localhost:8080/v1", "local"},
        {"https://llm.example.com/v1", "custom"},
    };
    for (const auto& [url, provider] : hosts) CHECK_EQ(infer_provider(url), std::string(provider));
}

TEST(model_specs_switch_the_provider_and_the_model_together) {
    NoProviderKeys clean;
    struct Case {
        const char* spec;
        const char* provider;
        const char* model;
    };
    const Case cases[] = {
        {"openrouter/anthropic/claude-sonnet-4.5", "openrouter", "anthropic/claude-sonnet-4.5"},
        {"copilot/gpt-5-mini", "github-copilot", "gpt-5-mini"},
        {"GPT/gpt-5", "openai", "gpt-5"},
        {"ollama/llama3.2:latest", "ollama", "llama3.2:latest"},
        {"  grok/grok-4  ", "xai", "grok-4"},
        {"llama.cpp/qwen3-coder", "local", "qwen3-coder"},
        {"anthropic", "anthropic", ""},
        {"kimi", "moonshot", ""},
        // Not a provider before the slash: a model id of the current provider (Together, Hugging Face style ids).
        {"Qwen/Qwen2.5-Coder-32B-Instruct", "", "Qwen/Qwen2.5-Coder-32B-Instruct"},
        {"meta-llama/Llama-3.3-70B-Instruct-Turbo", "", "meta-llama/Llama-3.3-70B-Instruct-Turbo"},
        {"gpt-5", "", "gpt-5"},
        {"claude-sonnet-4-5", "", "claude-sonnet-4-5"},
    };
    for (const Case& c : cases) {
        const ModelSpec ms = parse_model_spec(c.spec);
        CHECK_EQ(ms.provider, std::string(c.provider));
        CHECK_EQ(ms.model, std::string(c.model));
    }

    Scratch home("model-specs");
    const std::string auth = home.sub("auth.json");
    std::string err;
    REQUIRE(save_credential(auth, api_key_login("openai", "sk-saved", "gpt-5"), &err));
    Config cfg;
    cfg.auth_path = auth;
    cfg.llm.provider = "local";
    finalize_llm(cfg.llm, auth);
    cfg.file_llm = cfg.llm;
    cfg.profiles = *json::parse(R"({"fast":{"provider":"groq","model":"llama-3.1-8b-instant"}})");

    // provider/model switches both and starts from the new provider's own defaults.
    cfg.llm.api_key = "sk-of-the-old-provider";
    cfg.llm.extra_headers.push_back({"X-Old", "header"});
    REQUIRE(select_model(cfg, "openrouter/anthropic/claude-sonnet-4.5", &err));
    CHECK_EQ(cfg.llm.provider, std::string("openrouter"));
    CHECK_EQ(cfg.llm.model, std::string("anthropic/claude-sonnet-4.5"));
    CHECK_EQ(cfg.llm.api_url, std::string("https://openrouter.ai/api/v1/chat/completions"));
    CHECK_EQ(cfg.llm.tool_mode, std::string("native"));
    CHECK(cfg.llm.api_key.empty());  // the old provider's key and headers do not follow
    CHECK(cfg.llm.extra_headers.empty());

    // A model alone stays with the current provider and its endpoint.
    REQUIRE(select_model(cfg, "openai/gpt-5-codex", &err));
    REQUIRE(select_model(cfg, "gpt-5.1", &err));
    CHECK_EQ(cfg.llm.provider, std::string("openai"));
    CHECK_EQ(cfg.llm.model, std::string("gpt-5.1"));
    CHECK_EQ(cfg.llm.api_url, std::string("https://api.openai.com/v1/chat/completions"));
    // A bare provider takes the model its login saved, else the built-in one.
    REQUIRE(select_model(cfg, "local", &err));
    REQUIRE(select_model(cfg, "chatgpt", &err));
    CHECK_EQ(cfg.llm.provider, std::string("openai"));
    CHECK_EQ(cfg.llm.model, std::string("gpt-5"));
    REQUIRE(select_model(cfg, "copilot", &err));
    CHECK_EQ(cfg.llm.provider, std::string("github-copilot"));
    CHECK_EQ(cfg.llm.model, std::string("gpt-4.1"));
    CHECK_EQ(cfg.llm.api_url, std::string("https://api.githubcopilot.com/chat/completions"));
    CHECK_EQ(cfg.llm.tool_mode, std::string("native"));
    REQUIRE(select_model(cfg, "ollama/qwen3:8b", &err));
    CHECK_EQ(cfg.llm.api_url, std::string("http://127.0.0.1:11434/v1/chat/completions"));
    CHECK_EQ(cfg.llm.tool_mode, std::string("xml"));

    // A profile is chosen by name, and any later spec leaves it.
    REQUIRE(select_model(cfg, "fast", &err));
    CHECK_EQ(cfg.profile, std::string("fast"));
    CHECK_EQ(cfg.llm.provider, std::string("groq"));
    CHECK_EQ(cfg.llm.model, std::string("llama-3.1-8b-instant"));
    REQUIRE(select_model(cfg, "zai/glm-4.6", &err));
    CHECK(cfg.profile.empty());
    CHECK_EQ(cfg.llm.api_url, std::string("https://api.z.ai/api/paas/v4/chat/completions"));

    // Nothing to switch to leaves everything as it was.
    const std::string before = cfg.llm.provider + "/" + cfg.llm.model;
    CHECK(!select_model(cfg, "   ", &err));
    CHECK(!err.empty());
    CHECK_EQ(cfg.llm.provider + "/" + cfg.llm.model, before);
}

TEST(default_auth_path_follows_sledge_auth_xdg_and_home) {
    Scratch home("auth-path");
    const ScopedEnv h("HOME", home.str());
    {
        const ScopedEnv a("SLEDGE_AUTH", "/somewhere/else/auth.json");
        const ScopedEnv x("XDG_CONFIG_HOME", "/xdg");
        CHECK_EQ(default_auth_path(), std::string("/somewhere/else/auth.json"));
    }
    {
        const ScopedEnv a("SLEDGE_AUTH", std::string(), true);
        const ScopedEnv x("XDG_CONFIG_HOME", "/xdg");
        CHECK_EQ(default_auth_path(), std::string("/xdg/sledge/auth.json"));
    }
    {
        const ScopedEnv a("SLEDGE_AUTH", std::string(), true);
        const ScopedEnv x("XDG_CONFIG_HOME", std::string(), true);
        CHECK_EQ(default_auth_path(), home.str() + "/.config/sledge/auth.json");
    }
}

TEST(credential_store_round_trips_with_private_permissions) {
    Scratch home("auth-store");
    const std::string dir = home.sub(".config/sledge");
    const std::string path = dir + "/auth.json";
    std::string err;
    CHECK(!load_credential(path, "openai").has_value());
    CHECK(load_credentials(path).empty());
    CHECK(credentials_file_error(path).empty());  // a missing file is not a problem
    CHECK(!remove_credential(path, "openai", &err));
    CHECK(err.empty());  // ... and nothing to remove is not an error either
    CHECK(!path_exists(path));

    // The directory is created private (it only holds secrets), and so is the file.
    REQUIRE(save_credential(path, api_key_login("openai", "sk-test-openai", "gpt-5"), &err));
    CHECK_EQ(perm_bits(dir), 0700u);
    CHECK_EQ(perm_bits(path), 0600u);
    REQUIRE(save_credential(path, copilot_login("ghu_abc", "tid=1;exp=2", 1766400000, "https://api.individual.githubcopilot.com"), &err));
    REQUIRE(save_credential(path, api_key_login("custom", "sk-custom", "my-model", "https://llm.example.com/v1"), &err));

    // The schema on disk.
    const json::Value root = read_json_file(path);
    REQUIRE(root.is_object());
    CHECK_EQ(root["openai"]["type"].as_string(), std::string("api_key"));
    CHECK_EQ(root["openai"]["api_key"].as_string(), std::string("sk-test-openai"));
    CHECK_EQ(root["openai"]["default_model"].as_string(), std::string("gpt-5"));
    CHECK(!root["openai"].contains("api_url"));  // only when there is one
    CHECK_EQ(root["github-copilot"]["type"].as_string(), std::string("oauth_copilot"));
    CHECK_EQ(root["github-copilot"]["github_token"].as_string(), std::string("ghu_abc"));
    CHECK_EQ(root["github-copilot"]["copilot_token"].as_string(), std::string("tid=1;exp=2"));
    CHECK(root["github-copilot"]["copilot_expires_at"].is_number());
    CHECK_EQ(root["github-copilot"]["copilot_expires_at"].as_int(), int64_t(1766400000));
    CHECK_EQ(root["github-copilot"]["api_base"].as_string(), std::string("https://api.individual.githubcopilot.com"));
    CHECK(!root["github-copilot"].contains("api_key"));
    CHECK(!root["github-copilot"].contains("default_model"));
    CHECK_EQ(root["custom"]["api_url"].as_string(), std::string("https://llm.example.com/v1"));

    // Reading it back keeps the order of the file and finds an entry by any spelling of the provider.
    const std::vector<StoredCredential> all = load_credentials(path);
    REQUIRE(all.size() == 3);
    CHECK_EQ(all[0].provider, std::string("openai"));
    CHECK_EQ(all[1].provider, std::string("github-copilot"));
    CHECK_EQ(all[2].provider, std::string("custom"));
    const auto openai = load_credential(path, "OpenAI");
    REQUIRE(openai.has_value());
    CHECK(!openai->oauth());
    CHECK_EQ(openai->api_key, std::string("sk-test-openai"));
    CHECK_EQ(openai->default_model, std::string("gpt-5"));
    const auto copilot = load_credential(path, "copilot");
    REQUIRE(copilot.has_value());
    CHECK(copilot->oauth());
    CHECK_EQ(copilot->provider, std::string("github-copilot"));
    CHECK_EQ(copilot->github_token, std::string("ghu_abc"));
    CHECK_EQ(copilot->copilot_expires_at, int64_t(1766400000));
    CHECK_EQ(copilot->api_base, std::string("https://api.individual.githubcopilot.com"));

    // A save replaces that provider's entry and keeps every entry and field this version does not know.
    json::Value edited = read_json_file(path);
    edited.set("_note", "keep me");
    edited["openai"].set("future_field", 7);
    home.write(".config/sledge/auth.json", edited.dump(2));
    ::chmod(path.c_str(), 0644);  // whatever the file had become, a save makes it private again
    REQUIRE(save_credential(path, api_key_login("openai", "sk-rotated"), &err));
    const json::Value after = read_json_file(path);
    CHECK_EQ(after["openai"]["api_key"].as_string(), std::string("sk-rotated"));
    CHECK(!after["openai"].contains("default_model"));
    CHECK_EQ(after["openai"]["future_field"].as_int(), int64_t(7));
    CHECK_EQ(after["_note"].as_string(), std::string("keep me"));
    CHECK_EQ(after["github-copilot"]["github_token"].as_string(), std::string("ghu_abc"));
    CHECK_EQ(after.as_object().size(), size_t(4));
    CHECK_EQ(after.as_object()[0].key, std::string("openai"));
    CHECK_EQ(perm_bits(path), 0600u);
    CHECK(list_directory(dir) == std::vector<std::string>{"auth.json"});  // the temporary file is gone

    // An existing directory keeps its permissions (it may hold config.json too); the file is private all the same.
    const std::string shared = home.sub("shared");
    fs::create_directories(shared);
    ::chmod(shared.c_str(), 0755);
    REQUIRE(save_credential(shared + "/auth.json", api_key_login("groq", "gsk-1"), &err));
    CHECK_EQ(perm_bits(shared), 0755u);
    CHECK_EQ(perm_bits(shared + "/auth.json"), 0600u);

    // An entry written under an alias is found, replaced in place and removed by any spelling.
    home.write(".config/sledge/auth.json", R"({"claude":{"type":"api_key","api_key":"sk-ant-old"},"GPT":{"api_key":"sk-gpt"}})");
    REQUIRE(load_credential(path, "anthropic").has_value());
    CHECK_EQ(load_credential(path, "anthropic")->api_key, std::string("sk-ant-old"));
    REQUIRE(load_credential(path, "openai").has_value());
    CHECK_EQ(load_credential(path, "openai")->type, std::string("api_key"));  // no "type": a key
    REQUIRE(save_credential(path, api_key_login("anthropic", "sk-ant-new"), &err));
    const json::Value aliased = read_json_file(path);
    CHECK(aliased.contains("claude"));
    CHECK(!aliased.contains("anthropic"));
    CHECK_EQ(aliased["claude"]["api_key"].as_string(), std::string("sk-ant-new"));
    CHECK(remove_credential(path, "anthropic", &err));
    CHECK(!read_json_file(path).contains("claude"));
    CHECK(!remove_credential(path, "claude", &err));
    CHECK(err.empty());

    // Entries from older or hand-edited files: no type with a GitHub token is a Copilot login, unknown types and
    // non-objects are ignored.
    home.write(".config/sledge/auth.json",
               R"({"github-copilot":{"github_token":"ghu_x"},"openai":{"type":"magic","api_key":"k"},"groq":"nope"})");
    REQUIRE(load_credential(path, "github-copilot").has_value());
    CHECK(load_credential(path, "github-copilot")->oauth());
    CHECK(!load_credential(path, "openai").has_value());
    CHECK(!load_credential(path, "groq").has_value());
    CHECK_EQ(load_credentials(path).size(), size_t(1));

    // Removing a login leaves the others and an empty file is fine to start from.
    REQUIRE(save_credential(path, api_key_login("mistral", "m-key"), &err));
    CHECK(remove_credential(path, "github-copilot", &err));
    CHECK(!load_credential(path, "github-copilot").has_value());
    CHECK(load_credential(path, "mistral").has_value());
    home.write(".config/sledge/auth.json", "");
    CHECK(credentials_file_error(path).empty());
    REQUIRE(save_credential(path, api_key_login("xai", "x-key"), &err));
    CHECK_EQ(load_credentials(path).size(), size_t(1));
}

TEST(credential_store_refuses_to_overwrite_a_file_it_cannot_read) {
    Scratch home("auth-corrupt");
    const std::string path = home.sub("auth.json");
    std::string err;
    for (const char* text : {"{not json", "[1,2,3]", "\"just a string\""}) {
        home.write("auth.json", text);
        CHECK(contains(credentials_file_error(path), "is not a JSON object"));
        CHECK(load_credentials(path).empty());
        CHECK(!load_credential(path, "openai").has_value());
        err.clear();
        CHECK(!save_credential(path, api_key_login("openai", "k"), &err));
        CHECK(contains(err, path));
        CHECK_EQ(*read_text_file(path), std::string(text));  // the logins that may be in there are not lost
        err.clear();
        CHECK(!remove_credential(path, "openai", &err));
        CHECK(!err.empty());
        CHECK_EQ(*read_text_file(path), std::string(text));
    }
}

TEST(api_key_resolution_prefers_the_explicit_key_then_the_environment_then_the_saved_login) {
    NoProviderKeys clean;
    Scratch home("auth-keys");
    const std::string path = home.sub("auth.json");
    std::string err;
    REQUIRE(save_credential(path, api_key_login("openai", "sk-stored", "gpt-5"), &err));
    REQUIRE(save_credential(path, api_key_login("custom", "ck-stored", "my-model", "https://llm.example.com/v1"), &err));

    // Only the saved login: it is used, and so is the model that was saved with it.
    std::string source;
    LlmSettings s = provider_settings("openai", path);
    CHECK_EQ(resolve_api_key(s, &source), std::string("sk-stored"));
    CHECK_EQ(source, std::string("auth.json"));
    CHECK_EQ(s.model, std::string("gpt-5"));
    const ResolvedAuth stored = resolve_auth(s);
    CHECK(stored.ok);
    CHECK_EQ(stored.api_key, std::string("sk-stored"));
    CHECK_EQ(stored.source, std::string("auth.json"));
    CHECK(stored.api_url.empty());  // an API-key provider's endpoint does not change
    CHECK(stored.headers.empty());
    CHECK_EQ(with_auth(s, stored).api_key, std::string("sk-stored"));
    CHECK_EQ(with_auth(s, stored).api_url, s.api_url);

    {
        // The provider's variable beats the file, whether or not finalize_llm has run.
        const ScopedEnv key("OPENAI_API_KEY", "sk-env");
        const LlmSettings e = provider_settings("openai", path);
        CHECK_EQ(resolve_api_key(e, &source), std::string("sk-env"));
        CHECK_EQ(source, std::string("env"));
        LlmSettings raw;
        raw.provider = "openai";
        raw.auth_path = path;
        CHECK_EQ(resolve_api_key(raw, &source), std::string("sk-env"));
        CHECK_EQ(source, std::string("env"));
        // An explicit key (config file, profile, --api-key, SLEDGE_API_KEY) beats both.
        LlmSettings explicit_key = provider_settings("openai", path);
        explicit_key.api_key = "sk-explicit";
        CHECK_EQ(resolve_api_key(explicit_key, &source), std::string("sk-explicit"));
        CHECK_EQ(source, std::string("config"));
    }
    {
        // The variable can be named by the config.
        const ScopedEnv mine("MY_OPENAI_KEY", "sk-mine");
        LlmSettings named;
        named.provider = "openai";
        named.api_key_env = "MY_OPENAI_KEY";
        finalize_llm(named, path);
        CHECK_EQ(resolve_api_key(named, &source), std::string("sk-mine"));
        CHECK_EQ(source, std::string("env"));
    }

    // Nothing anywhere, a login of another provider, and settings that are not given the file: no key.
    CHECK(resolve_api_key(provider_settings("groq", path), &source).empty());
    CHECK_EQ(source, std::string("none"));
    CHECK(resolve_api_key(provider_settings("openai"), &source).empty());
    CHECK_EQ(source, std::string("none"));
    CHECK(resolve_api_key(provider_settings("local", path), &source).empty());

    // A custom endpoint lives only in the file; --api-url still wins over the saved one.
    const LlmSettings custom = provider_settings("custom", path);
    CHECK_EQ(custom.api_url, std::string("https://llm.example.com/v1/chat/completions"));
    CHECK_EQ(custom.model, std::string("my-model"));
    CHECK_EQ(resolve_api_key(custom), std::string("ck-stored"));
    LlmSettings pinned;
    pinned.provider = "custom";
    pinned.api_url = "http://127.0.0.1:9/v1";
    finalize_llm(pinned, path);
    CHECK_EQ(pinned.api_url, std::string("http://127.0.0.1:9/v1/chat/completions"));
    CHECK_EQ(pinned.model, std::string("my-model"));
    LlmSettings named_model;
    named_model.provider = "openai";
    named_model.model = "o3";
    finalize_llm(named_model, path);
    CHECK_EQ(named_model.model, std::string("o3"));  // --model beats the saved default

    // The resolved key reaches the wire as the provider's own header.
    CHECK_EQ(http::find_header(ag::LlmClient(with_auth(s, stored)).request_headers(false), "Authorization"), std::string("Bearer sk-stored"));
    REQUIRE(save_credential(path, api_key_login("anthropic", "sk-ant-stored"), &err));
    const LlmSettings claude = provider_settings("anthropic", path);
    const http::Headers claude_headers = ag::LlmClient(with_auth(claude, resolve_auth(claude))).request_headers(false);
    CHECK_EQ(http::find_header(claude_headers, "x-api-key"), std::string("sk-ant-stored"));
    CHECK(http::find_header(claude_headers, "Authorization").empty());
}

TEST(provider_statuses_report_oauth_api_key_env_and_none) {
    NoProviderKeys clean;
    Scratch home("auth-status");
    const std::string path = home.sub("auth.json");
    std::string err;
    REQUIRE(save_credential(path, api_key_login("openai", "sk-1", "gpt-5"), &err));
    REQUIRE(save_credential(path, copilot_login("ghu_1", "tid=1", 4102444800, "https://api.individual.githubcopilot.com"), &err));
    REQUIRE(save_credential(path, api_key_login("custom", "k", "", "https://llm.example.com/v1"), &err));
    REQUIRE(save_credential(path, api_key_login("anthropic", "sk-ant-saved"), &err));
    const ScopedEnv anthropic_env("ANTHROPIC_API_KEY", "sk-ant-env");
    const ScopedEnv groq_env("GROQ_API_KEY", "gsk-env");

    const std::vector<ProviderStatus> statuses = provider_statuses(path);
    REQUIRE(statuses.size() == 18);
    const auto find = [&](const char* name) -> const ProviderStatus& {
        for (const ProviderStatus& st : statuses) {
            if (st.info->name == name) return st;
        }
        return statuses.front();
    };
    for (size_t i = 0; i < statuses.size(); ++i) CHECK_EQ(statuses[i].info->name, provider_catalog()[i].name);  // catalog order
    CHECK_EQ(find("local").auth, std::string("none"));
    CHECK_EQ(find("ollama").auth, std::string("none"));
    CHECK_EQ(find("github-copilot").auth, std::string("oauth"));
    CHECK(find("github-copilot").stored);
    CHECK_EQ(find("github-copilot").endpoint, std::string("https://api.individual.githubcopilot.com/chat/completions"));
    CHECK_EQ(find("openai").auth, std::string("api_key"));
    CHECK(find("openai").stored);
    CHECK(!find("openai").env_set);
    CHECK_EQ(find("openai").model, std::string("gpt-5"));  // the saved default model
    CHECK_EQ(find("mistral").model, std::string("mistral-large-latest"));
    CHECK_EQ(find("anthropic").auth, std::string("env"));  // the variable is what a request uses
    CHECK(find("anthropic").stored);
    CHECK(find("anthropic").env_set);
    CHECK_EQ(find("groq").auth, std::string("env"));
    CHECK(!find("groq").stored);
    CHECK_EQ(find("mistral").auth, std::string("none"));
    CHECK(!find("mistral").stored);
    CHECK_EQ(find("custom").auth, std::string("api_key"));
    CHECK_EQ(find("custom").endpoint, std::string("https://llm.example.com/v1/chat/completions"));
    CHECK_EQ(find("xai").endpoint, std::string("https://api.x.ai/v1/chat/completions"));

    // Without a file only the environment counts.
    const std::vector<ProviderStatus> bare = provider_statuses(std::string());
    REQUIRE(bare.size() == 18);
    for (const ProviderStatus& st : bare) {
        const bool env = st.info->name == "anthropic" || st.info->name == "groq";
        CHECK_EQ(st.auth, env ? std::string("env") : std::string("none"));
        CHECK(!st.stored);
    }
}

TEST(hidden_line_reads_pipes_and_turns_terminal_echo_off) {
    // A pipe or a file is read like any other line.
    int fds[2] = {-1, -1};
    REQUIRE(::pipe(fds) == 0);
    const std::string data = "first line\nsecret-key\nno newline at the end";
    REQUIRE(::write(fds[1], data.data(), data.size()) == static_cast<ssize_t>(data.size()));
    ::close(fds[1]);
    CHECK_EQ(term::read_line(fds[0]).value_or("<none>"), std::string("first line"));
    CHECK_EQ(term::read_line_hidden(fds[0]).value_or("<none>"), std::string("secret-key"));
    CHECK_EQ(term::read_line_hidden(fds[0]).value_or("<none>"), std::string("no newline at the end"));
    CHECK(!term::read_line_hidden(fds[0]).has_value());  // end of input
    ::close(fds[0]);

    // On a terminal the echo is off while the key is typed and back on afterwards.
    const int master = ::posix_openpt(O_RDWR | O_NOCTTY);
    if (master < 0) return;  // no pseudo-terminals here
    if (::grantpt(master) != 0 || ::unlockpt(master) != 0 || !::ptsname(master)) {
        ::close(master);
        return;
    }
    const int slave = ::open(::ptsname(master), O_RDWR | O_NOCTTY);
    if (slave < 0) {
        ::close(master);
        return;
    }
    termios before{};
    REQUIRE(::tcgetattr(slave, &before) == 0);
    CHECK((before.c_lflag & ECHO) != 0);

    std::optional<std::string> typed;
    std::thread reader([&] { typed = term::read_line_hidden(slave); });
    bool quiet = false;
    for (int i = 0; i < 300 && !quiet; ++i) {
        termios now{};
        if (::tcgetattr(slave, &now) == 0 && (now.c_lflag & ECHO) == 0) {
            quiet = true;
        } else {
            sleep_ms(10);
        }
    }
    CHECK(quiet);  // echo went off while the line is read
    const std::string line = "hunter2\n";
    CHECK(::write(master, line.data(), line.size()) == static_cast<ssize_t>(line.size()));
    reader.join();
    CHECK_EQ(typed.value_or("<none>"), std::string("hunter2"));
    termios after{};
    REQUIRE(::tcgetattr(slave, &after) == 0);
    CHECK((after.c_lflag & ECHO) != 0);  // restored
    // Nothing was echoed back to the screen.
    pollfd pfd{master, POLLIN, 0};
    if (::poll(&pfd, 1, 100) > 0 && (pfd.revents & POLLIN)) {
        char buf[256];
        const ssize_t n = ::read(master, buf, sizeof(buf));
        CHECK(n <= 0 || !contains(std::string(buf, static_cast<size_t>(n)), "hunter2"));
    }
    ::close(slave);
    ::close(master);
}

// ---- GitHub Copilot: device sign-in, token exchange and renewal, chat and model listing against a mock GitHub ------------

namespace {

// A loopback stand-in for GitHub: the device sign-in (RFC 8628), the Copilot token exchange, and Copilot's own chat and
// models endpoints (the exchange names this server as `endpoints.api`).
struct MockGitHub {
    TestServer ts;
    std::mutex mu;
    std::vector<http::Request> device_requests, poll_requests, exchange_requests, chat_requests, model_requests;

    // What it answers; change under configure() once the server runs.
    std::vector<std::string> poll_replies;  // one JSON body per poll, the last one repeats
    int device_status = 200;
    std::string device_body;  // empty: a valid device-code answer
    int device_expires_in = 900;
    int device_interval = 1;
    int exchange_status = 200;
    std::string exchange_body;  // empty: a valid token answer
    int64_t token_lifetime_sec = 1800;
    bool send_expires_at = true;
    bool send_endpoint = true;
    int reject_next_chats = 0;  // that many chat requests get a 401
    std::string models_body = R"({"data":[]})";

    template <typename F>
    void configure(F&& change) {
        std::lock_guard<std::mutex> lock(mu);
        change();
    }

    std::string base() const { return ts.url(""); }
    GitHubEndpoints endpoints() const {
        GitHubEndpoints g;
        g.web = base();
        g.api = base();
        return g;
    }
    std::vector<http::Request> seen(const std::vector<http::Request>& list) {
        std::lock_guard<std::mutex> lock(mu);
        return list;
    }
    size_t exchanges() { return seen(exchange_requests).size(); }

    bool start() {
        ts.server.route("POST", "/login/device/code", [this](const http::Request& req, http::ResponseWriter& w) {
            int status;
            std::string body;
            {
                std::lock_guard<std::mutex> lock(mu);
                device_requests.push_back(req);
                status = device_status;
                body = device_body.empty() ? json::obj({{"device_code", "dev-code-1"},
                                                        {"user_code", "ABCD-1234"},
                                                        {"verification_uri", "https://github.com/login/device"},
                                                        {"expires_in", device_expires_in},
                                                        {"interval", device_interval}})
                                                 .dump()
                                           : device_body;
            }
            w.send(status, "application/json", body);
        });
        ts.server.route("POST", "/login/oauth/access_token", [this](const http::Request& req, http::ResponseWriter& w) {
            std::string reply;
            {
                std::lock_guard<std::mutex> lock(mu);
                const size_t n = poll_requests.size();
                poll_requests.push_back(req);
                reply = poll_replies.empty() ? std::string("{}") : poll_replies[std::min(n, poll_replies.size() - 1)];
            }
            w.send_json(200, reply);
        });
        ts.server.route("GET", "/copilot_internal/v2/token", [this](const http::Request& req, http::ResponseWriter& w) {
            int status;
            std::string body;
            {
                std::lock_guard<std::mutex> lock(mu);
                exchange_requests.push_back(req);
                status = exchange_status;
                body = exchange_body;
                if (body.empty() && status == 200) {
                    json::Value v = json::obj({{"token", "copilot-token-" + std::to_string(exchange_requests.size())},
                                               {"refresh_in", 1500}});
                    if (send_expires_at) v.set("expires_at", wall_ms() / 1000 + token_lifetime_sec);
                    if (send_endpoint) v.set("endpoints", json::obj({{"api", base()}}));
                    body = v.dump();
                } else if (body.empty()) {
                    body = R"({"message":"Bad credentials"})";
                }
            }
            w.send(status, "application/json", body);
        });
        ts.server.route("POST", "/chat/completions", [this](const http::Request& req, http::ResponseWriter& w) {
            bool reject = false;
            {
                std::lock_guard<std::mutex> lock(mu);
                chat_requests.push_back(req);
                if (reject_next_chats > 0) {
                    --reject_next_chats;
                    reject = true;
                }
            }
            if (reject) {
                w.send_json(401, R"({"error":{"message":"token expired","code":"unauthorized"}})");
                return;
            }
            text_reply("Hello from Copilot.")(w);
        });
        ts.server.route("GET", "/models", [this](const http::Request& req, http::ResponseWriter& w) {
            std::string body;
            {
                std::lock_guard<std::mutex> lock(mu);
                model_requests.push_back(req);
                body = models_body;
            }
            w.send_json(200, body);
        });
        return ts.start();
    }
};

// The headers Copilot refuses requests without.
void check_copilot_headers(const http::Headers& headers) {
    CHECK_EQ(http::find_header(headers, "Editor-Version"), std::string("vscode/1.100.0"));
    CHECK_EQ(http::find_header(headers, "Editor-Plugin-Version"), std::string("copilot-chat/0.26.7"));
    CHECK_EQ(http::find_header(headers, "Copilot-Integration-Id"), std::string("vscode-chat"));
    CHECK_EQ(http::find_header(headers, "Openai-Intent"), std::string("conversation-panel"));
    CHECK_EQ(http::find_header(headers, "User-Agent"), std::string("GitHubCopilotChat/0.26.7"));
}

// Runs `fn` with standard output redirected into a file; returns what it printed.
std::string capture_stdout(const std::function<void()>& fn) {
    Scratch dir("capture");
    std::fflush(stdout);
    const int saved = ::dup(STDOUT_FILENO);
    const int fd = ::open(dir.sub("out.txt").c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (saved < 0 || fd < 0) return std::string();
    ::dup2(fd, STDOUT_FILENO);
    ::close(fd);
    fn();
    std::fflush(stdout);
    ::dup2(saved, STDOUT_FILENO);
    ::close(saved);
    return read_text_file(dir.sub("out.txt")).value_or(std::string());
}

}  // namespace

TEST(copilot_device_flow_signs_in_exchanges_and_saves_both_tokens) {
    NoProviderKeys clean;
    Scratch home("copilot-login");
    const std::string path = home.sub(".config/sledge/auth.json");
    MockGitHub gh;
    // authorization_pending, then slow_down (GitHub asks for a 6 s interval), then the token.
    gh.poll_replies = {R"({"error":"authorization_pending"})", R"({"error":"slow_down","interval":6})",
                       R"({"access_token":"ghu_login_token","token_type":"bearer","scope":"read:user"})"};
    REQUIRE(gh.start());
    forget_copilot_sessions();

    CopilotLoginOptions opt;
    opt.github = gh.endpoints();
    DeviceCode shown;
    std::vector<int64_t> waits;
    opt.on_code = [&](const DeviceCode& dc) { shown = dc; };
    opt.wait = [&](int64_t ms) {
        waits.push_back(ms);
        return true;
    };
    const int64_t before = wall_ms() / 1000;
    const CopilotLoginResult r = copilot_device_login(path, opt);
    CHECK(r.ok);
    CHECK(!r.cancelled);
    CHECK(r.error.empty());
    CHECK_EQ(shown.user_code, std::string("ABCD-1234"));
    CHECK_EQ(shown.verification_uri, std::string("https://github.com/login/device"));
    CHECK_EQ(shown.device_code, std::string("dev-code-1"));
    CHECK_EQ(shown.interval, 1);
    CHECK_EQ(shown.expires_in, 900);
    // It waits `interval` seconds before every poll, and the slow_down answer raises the interval.
    CHECK((waits == std::vector<int64_t>{1000, 1000, 6000}));

    // What GitHub was sent: the client id and scope, then the device code with the RFC 8628 grant type.
    const std::vector<http::Request> device = gh.seen(gh.device_requests);
    REQUIRE(device.size() == 1);
    CHECK_EQ(device[0].method, std::string("POST"));
    CHECK(contains(device[0].body, "client_id=Iv1.b507a08c87ecfe98"));
    CHECK(contains(device[0].body, "scope=read%3Auser"));
    CHECK_EQ(device[0].header("Accept"), std::string("application/json"));
    CHECK(contains(device[0].header("Content-Type"), "application/x-www-form-urlencoded"));
    const std::vector<http::Request> polls = gh.seen(gh.poll_requests);
    REQUIRE(polls.size() == 3);
    for (const http::Request& p : polls) {
        CHECK(contains(p.body, "client_id=Iv1.b507a08c87ecfe98"));
        CHECK(contains(p.body, "device_code=dev-code-1"));
        CHECK(contains(p.body, "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Adevice_code"));
        CHECK_EQ(p.header("Accept"), std::string("application/json"));
    }
    // The GitHub token is exchanged at once, with the headers the exchange wants.
    const std::vector<http::Request> exchanges = gh.seen(gh.exchange_requests);
    REQUIRE(exchanges.size() == 1);
    CHECK_EQ(exchanges[0].method, std::string("GET"));
    CHECK_EQ(exchanges[0].header("Authorization"), std::string("token ghu_login_token"));
    CHECK_EQ(exchanges[0].header("Accept"), std::string("application/json"));
    CHECK_EQ(exchanges[0].header("User-Agent"), std::string("GitHubCopilotChat/0.26.7"));
    CHECK_EQ(exchanges[0].header("Editor-Version"), std::string("vscode/1.100.0"));

    // Both tokens are in auth.json, in the documented schema, readable by the user alone.
    CHECK_EQ(r.credential.github_token, std::string("ghu_login_token"));
    CHECK_EQ(r.credential.copilot_token, std::string("copilot-token-1"));
    CHECK_EQ(r.credential.api_base, gh.base());
    const json::Value root = read_json_file(path);
    CHECK_EQ(root["github-copilot"]["type"].as_string(), std::string("oauth_copilot"));
    CHECK_EQ(root["github-copilot"]["github_token"].as_string(), std::string("ghu_login_token"));
    CHECK_EQ(root["github-copilot"]["copilot_token"].as_string(), std::string("copilot-token-1"));
    CHECK_EQ(root["github-copilot"]["api_base"].as_string(), gh.base());
    CHECK(root["github-copilot"]["copilot_expires_at"].as_int() >= before + 1700);
    CHECK(root["github-copilot"]["copilot_expires_at"].as_int() <= wall_ms() / 1000 + 1800);
    CHECK_EQ(perm_bits(path), 0600u);
    CHECK_EQ(perm_bits(parent_path(path)), 0700u);

    // Signing in again keeps the model that was chosen with the earlier login.
    StoredCredential chosen = *load_credential(path, "github-copilot");
    chosen.default_model = "gpt-5-mini";
    std::string err;
    REQUIRE(save_credential(path, chosen, &err));
    gh.configure([&] { gh.poll_replies = {R"({"access_token":"ghu_second","token_type":"bearer"})"}; });
    const CopilotLoginResult again = copilot_device_login(path, opt);
    CHECK(again.ok);
    CHECK_EQ(load_credential(path, "github-copilot")->github_token, std::string("ghu_second"));
    CHECK_EQ(load_credential(path, "github-copilot")->default_model, std::string("gpt-5-mini"));
}

TEST(copilot_device_flow_prints_where_to_go_and_the_code) {
    NoProviderKeys clean;
    Scratch home("copilot-prompt");
    MockGitHub gh;
    gh.poll_replies = {R"({"access_token":"ghu_x","token_type":"bearer"})"};
    REQUIRE(gh.start());
    forget_copilot_sessions();
    CopilotLoginOptions opt;
    opt.github = gh.endpoints();
    opt.wait = [](int64_t) { return true; };  // no on_code: the default message goes to standard output
    CopilotLoginResult r;
    const std::string printed = capture_stdout([&] { r = copilot_device_login(home.sub("auth.json"), opt); });
    CHECK(r.ok);
    CHECK_EQ(printed, std::string("Open https://github.com/login/device and enter code: ABCD-1234\n"));
}

TEST(copilot_device_flow_reports_every_way_it_can_end) {
    NoProviderKeys clean;
    const std::string approved = R"({"access_token":"ghu_ok","token_type":"bearer"})";
    struct Scenario {
        const char* name;
        std::vector<std::string> polls;
        int device_status;
        std::string device_body;
        int device_expires_in;
        int exchange_status;
        const char* error_has;
        size_t polls_made;
    };
    const std::vector<Scenario> scenarios = {
        {"denied in the browser", {R"({"error":"authorization_pending"})", R"({"error":"access_denied"})"}, 200, "", 900, 200, "denied", 2},
        {"code expired at GitHub", {R"({"error":"expired_token"})"}, 200, "", 900, 200, "expired", 1},
        {"error with a description",
         {R"({"error":"incorrect_client_credentials","error_description":"The client_id is bad"})"}, 200, "", 900, 200,
         "incorrect_client_credentials", 1},
        {"never approved", {R"({"error":"authorization_pending"})"}, 200, "", 2, 200, "expired before it was approved", 2},
        {"device flow switched off", {}, 404,
         R"({"error":"device_flow_disabled","error_description":"Device Flow must be explicitly enabled"})", 900, 200,
         "device_flow_disabled", 0},
        {"gateway error instead of a code", {}, 502, "Bad gateway", 900, 200, "did not hand out a sign-in code", 0},
        {"approved without a token", {R"({"token_type":"bearer"})"}, 200, "", 900, 200, "sent no access token", 1},
        {"GitHub keeps failing", {"<html>502</html>", "<html>502</html>", "<html>502</html>", "<html>502</html>"}, 200, "", 900, 200,
         "stopped answering", 4},
        {"no Copilot plan", {approved}, 200, "", 900, 403, "no GitHub Copilot access", 1},
        {"token exchange refused", {approved}, 200, "", 900, 401, "did not accept", 1},
    };
    for (const Scenario& sc : scenarios) {
        Scratch home("copilot-end");
        const std::string path = home.sub("auth.json");
        MockGitHub gh;
        gh.poll_replies = sc.polls;
        gh.device_status = sc.device_status;
        gh.device_body = sc.device_body;
        gh.device_expires_in = sc.device_expires_in;
        gh.exchange_status = sc.exchange_status;
        REQUIRE(gh.start());
        forget_copilot_sessions();
        CopilotLoginOptions opt;
        opt.github = gh.endpoints();
        opt.on_code = [](const DeviceCode&) {};
        opt.wait = [](int64_t) { return true; };
        const CopilotLoginResult r = copilot_device_login(path, opt);
        if (r.ok || r.cancelled || !contains(r.error, sc.error_has) || gh.seen(gh.poll_requests).size() != sc.polls_made) {
            sledge_test::report(__FILE__, __LINE__,
                                std::string("scenario '") + sc.name + "': ok=" + (r.ok ? "yes" : "no") + " error=\"" + r.error +
                                    "\" polls=" + std::to_string(gh.seen(gh.poll_requests).size()));
        }
        CHECK(!path_exists(path));  // nothing is saved unless the whole sign-in worked
    }

    // One garbled answer in the middle of the wait is a blip, not the end of the sign-in.
    {
        Scratch home("copilot-blip");
        MockGitHub gh;
        gh.poll_replies = {"<html>502</html>", R"({"error":"authorization_pending"})", approved};
        REQUIRE(gh.start());
        forget_copilot_sessions();
        CopilotLoginOptions opt;
        opt.github = gh.endpoints();
        opt.on_code = [](const DeviceCode&) {};
        opt.wait = [](int64_t) { return true; };
        const CopilotLoginResult r = copilot_device_login(home.sub("auth.json"), opt);
        CHECK(r.ok);
        CHECK_EQ(gh.seen(gh.poll_requests).size(), size_t(3));
    }

    // Ctrl+C: a wait that is cut short, or the cancel flag, ends the sign-in without a token and without a file.
    {
        Scratch home("copilot-cancel");
        MockGitHub gh;
        gh.poll_replies = {approved};
        REQUIRE(gh.start());
        forget_copilot_sessions();
        CopilotLoginOptions opt;
        opt.github = gh.endpoints();
        opt.on_code = [](const DeviceCode&) {};
        opt.wait = [](int64_t) { return false; };
        CopilotLoginResult r = copilot_device_login(home.sub("auth.json"), opt);
        CHECK(r.cancelled);
        CHECK(!r.ok);
        CHECK_EQ(gh.seen(gh.poll_requests).size(), size_t(0));

        std::atomic<bool> interrupted{false};
        CopilotLoginOptions flagged;
        flagged.github = gh.endpoints();
        flagged.cancel = &interrupted;
        flagged.on_code = [&](const DeviceCode&) { interrupted.store(true); };  // the user presses Ctrl+C right away
        const int64_t start = monotonic_ms();
        r = copilot_device_login(home.sub("auth.json"), flagged);
        CHECK(r.cancelled);
        CHECK(!r.ok);
        CHECK(monotonic_ms() - start < 1500);  // the default wait is cut short at once, not slept through
        CHECK_EQ(gh.seen(gh.poll_requests).size(), size_t(0));
        CHECK(!path_exists(home.sub("auth.json")));
    }
}

TEST(copilot_token_is_renewed_when_missing_or_about_to_expire_and_saved_back) {
    NoProviderKeys clean;
    Scratch home("copilot-refresh");
    const std::string path = home.sub("auth.json");
    MockGitHub gh;
    REQUIRE(gh.start());
    forget_copilot_sessions();
    const int64_t now = wall_ms() / 1000;
    std::string err;
    const auto store = [&](const std::string& copilot_token, int64_t expires_at) {
        REQUIRE(save_credential(path, copilot_login("ghu_stored", copilot_token, expires_at, gh.base(), "gpt-5-mini"), &err));
        forget_copilot_sessions();  // as in a new process
    };
    // Good for an hour: used as it is.
    store("stored-token", now + 3600);
    LlmSettings s = provider_settings("github-copilot", path);
    s.github = gh.endpoints();
    CHECK_EQ(s.model, std::string("gpt-5-mini"));  // the model saved with the login
    ResolvedAuth a = resolve_auth(s);
    CHECK(a.ok);
    CHECK_EQ(a.api_key, std::string("stored-token"));
    CHECK_EQ(a.api_url, gh.base() + "/chat/completions");  // endpoints.api + /chat/completions
    CHECK_EQ(a.source, std::string("auth.json"));
    check_copilot_headers(a.headers);
    CHECK_EQ(gh.exchanges(), size_t(0));

    // Expired: exchanged for a new one, and the new one is written back next to the GitHub token.
    store("expired-token", now - 10);
    a = resolve_auth(s);
    CHECK(a.ok);
    CHECK_EQ(a.api_key, std::string("copilot-token-1"));
    REQUIRE(gh.exchanges() == 1);
    const http::Request ex = gh.seen(gh.exchange_requests)[0];
    CHECK_EQ(ex.header("Authorization"), std::string("token ghu_stored"));
    CHECK_EQ(ex.header("Accept"), std::string("application/json"));
    CHECK_EQ(ex.header("User-Agent"), std::string("GitHubCopilotChat/0.26.7"));
    CHECK_EQ(ex.path, std::string("/copilot_internal/v2/token"));
    auto saved = load_credential(path, "github-copilot");
    REQUIRE(saved.has_value());
    CHECK_EQ(saved->copilot_token, std::string("copilot-token-1"));
    CHECK(saved->copilot_expires_at >= now + 1700);
    CHECK_EQ(saved->github_token, std::string("ghu_stored"));
    CHECK_EQ(saved->default_model, std::string("gpt-5-mini"));
    CHECK_EQ(saved->api_base, gh.base());
    CHECK_EQ(perm_bits(path), 0600u);
    // The renewed token is used without another exchange, by this process and by the next one.
    CHECK_EQ(resolve_auth(s).api_key, std::string("copilot-token-1"));
    forget_copilot_sessions();
    CHECK_EQ(resolve_auth(s).api_key, std::string("copilot-token-1"));
    CHECK_EQ(gh.exchanges(), size_t(1));

    // Within 120 s of expiring counts as expired; a few minutes of life left does not.
    CHECK_EQ(kCopilotRefreshMarginSec, 120);
    store("nearly-expired", now + 100);
    CHECK_EQ(resolve_auth(s).api_key, std::string("copilot-token-2"));
    store("fresh-enough", now + 600);
    CHECK_EQ(resolve_auth(s).api_key, std::string("fresh-enough"));
    CHECK_EQ(gh.exchanges(), size_t(2));
    // No token at all, and a forced renewal (what a 401 asks for).
    {
        StoredCredential bare = copilot_login("ghu_stored", "", 0, gh.base(), "gpt-5-mini");
        REQUIRE(save_credential(path, bare, &err));
        forget_copilot_sessions();
        CHECK_EQ(resolve_auth(s).api_key, std::string("copilot-token-3"));
    }
    CHECK_EQ(resolve_auth(s, true).api_key, std::string("copilot-token-4"));
    CHECK_EQ(gh.exchanges(), size_t(4));

    // The exchange may leave out expires_at (refresh_in then tells) and endpoints.api (the default host).
    gh.configure([&] {
        gh.send_expires_at = false;
        gh.send_endpoint = false;
    });
    a = resolve_auth(s, true);
    CHECK(a.ok);
    CHECK_EQ(a.api_url, std::string("https://api.githubcopilot.com/chat/completions"));
    saved = load_credential(path, "github-copilot");
    CHECK(saved->copilot_expires_at >= now + 1700 && saved->copilot_expires_at <= now + 1900);
    CHECK_EQ(saved->api_base, std::string(kCopilotDefaultApi));
    gh.configure([&] {
        gh.send_expires_at = true;
        gh.send_endpoint = true;
    });

    // $GITHUB_COPILOT_TOKEN is another login: it is exchanged on its own and the saved one is left alone.
    {
        const ScopedEnv env_token("GITHUB_COPILOT_TOKEN", "ghu_from_env");
        LlmSettings e = provider_settings("github-copilot", path);
        e.github = gh.endpoints();
        const size_t count = gh.exchanges();
        a = resolve_auth(e);
        CHECK(a.ok);
        CHECK_EQ(a.source, std::string("env"));
        CHECK_EQ(a.api_key, "copilot-token-" + std::to_string(count + 1));
        CHECK_EQ(gh.seen(gh.exchange_requests).back().header("Authorization"), std::string("token ghu_from_env"));
        CHECK_EQ(resolve_auth(e).api_key, a.api_key);  // held in memory: one exchange
        CHECK_EQ(gh.exchanges(), count + 1);
        CHECK_EQ(load_credential(path, "github-copilot")->github_token, std::string("ghu_stored"));
    }

    // The ways it can fail say what to do about it.
    store("expired-token", now - 10);
    const auto failure = [&](int status) {
        gh.configure([&] { gh.exchange_status = status; });
        forget_copilot_sessions();
        return resolve_auth(s);
    };
    a = failure(401);
    CHECK(!a.ok);
    CHECK(a.api_key.empty());
    CHECK(contains(a.error, "sledge login github-copilot"));
    a = failure(403);
    CHECK(!a.ok);
    CHECK(contains(a.error, "no GitHub Copilot access"));
    a = failure(500);
    CHECK(!a.ok);
    CHECK(contains(a.error, "refused the Copilot token request"));
    gh.configure([&] {
        gh.exchange_status = 200;
        gh.exchange_body = R"({"message":"no token for you"})";
    });
    forget_copilot_sessions();
    a = resolve_auth(s);
    CHECK(!a.ok);
    CHECK(contains(a.error, "without a token"));
    gh.configure([&] { gh.exchange_body.clear(); });
    LlmSettings unreachable = s;
    unreachable.github.api = "http://127.0.0.1:1";
    forget_copilot_sessions();
    a = resolve_auth(unreachable);
    CHECK(!a.ok);
    CHECK(contains(a.error, "cannot reach GitHub"));
    CHECK_EQ(load_credential(path, "github-copilot")->copilot_token, std::string("expired-token"));  // nothing was overwritten

    // A Copilot token without a GitHub token cannot be renewed, but works until it expires.
    REQUIRE(save_credential(path, copilot_login("", "orphan-token", now + 3600, gh.base()), &err));
    forget_copilot_sessions();
    a = resolve_auth(s);
    CHECK(a.ok);
    CHECK_EQ(a.api_key, std::string("orphan-token"));
    REQUIRE(save_credential(path, copilot_login("", "orphan-token", now - 10, gh.base()), &err));
    forget_copilot_sessions();
    a = resolve_auth(s);
    CHECK(!a.ok);
    CHECK(contains(a.error, "no GitHub token to renew it"));

    // Not signed in at all.
    REQUIRE(remove_credential(path, "github-copilot", &err));
    forget_copilot_sessions();
    a = resolve_auth(s);
    CHECK(!a.ok);
    CHECK(contains(a.error, "not signed in to GitHub Copilot"));
    CHECK(contains(a.error, "sledge login github-copilot"));
    CHECK(contains(a.error, "GITHUB_COPILOT_TOKEN"));

    // with_auth: the sign-in's endpoint replaces the built-in one only, and the headers join the settings.
    store("with-auth-token", now + 3600);
    a = resolve_auth(s);
    const LlmSettings live = with_auth(s, a);
    CHECK_EQ(live.api_key, std::string("with-auth-token"));
    CHECK_EQ(live.api_url, gh.base() + "/chat/completions");
    check_copilot_headers(live.extra_headers);
    LlmSettings pinned = s;
    pinned.api_url = "http://127.0.0.1:9/chat/completions";
    CHECK_EQ(with_auth(pinned, a).api_url, pinned.api_url);
}

TEST(copilot_chat_sends_the_required_headers_and_renews_a_rejected_token) {
    NoProviderKeys clean;
    Scratch home("copilot-chat");
    const std::string path = home.sub("auth.json");
    MockGitHub gh;
    REQUIRE(gh.start());
    forget_copilot_sessions();
    const int64_t now = wall_ms() / 1000;
    std::string err;
    REQUIRE(save_credential(path, copilot_login("ghu_chat", "stored-token", now + 3600, gh.base(), "gpt-5-mini"), &err));
    LlmSettings s = provider_settings("github-copilot", path);
    s.github = gh.endpoints();
    CHECK_EQ(s.tool_mode, std::string("native"));
    const ag::LlmClient client(s);
    std::vector<ag::Message> msgs;
    msgs.push_back(user_msg("hi"));

    ag::ChatResult r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(r.error.empty());
    CHECK_EQ(r.content, std::string("Hello from Copilot."));
    std::vector<http::Request> chats = gh.seen(gh.chat_requests);
    REQUIRE(chats.size() == 1);
    CHECK_EQ(chats[0].path, std::string("/chat/completions"));  // <endpoints.api>/chat/completions
    CHECK_EQ(chats[0].header("Authorization"), std::string("Bearer stored-token"));
    check_copilot_headers(chats[0].headers);
    const auto body = json::parse(chats[0].body);
    REQUIRE(body.has_value());
    CHECK_EQ((*body)["model"].as_string(), std::string("gpt-5-mini"));
    CHECK((*body)["stream"].as_bool());
    CHECK((*body).contains("max_completion_tokens"));  // Copilot refuses max_tokens for the newer models
    CHECK(!(*body).contains("max_tokens"));
    CHECK_EQ(gh.exchanges(), size_t(0));

    // A token that Copilot rejects is renewed once and the same request is sent again.
    gh.configure([&] { gh.reject_next_chats = 1; });
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(r.error.empty());
    CHECK_EQ(r.content, std::string("Hello from Copilot."));
    chats = gh.seen(gh.chat_requests);
    REQUIRE(chats.size() == 3);
    CHECK_EQ(chats[1].header("Authorization"), std::string("Bearer stored-token"));
    CHECK_EQ(chats[2].header("Authorization"), std::string("Bearer copilot-token-1"));
    CHECK_EQ(gh.exchanges(), size_t(1));
    CHECK_EQ(load_credential(path, "github-copilot")->copilot_token, std::string("copilot-token-1"));

    // When the renewed token is refused too, the error comes back instead of a loop.
    gh.configure([&] { gh.reject_next_chats = 100; });
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK_EQ(r.http_status, 401);
    CHECK(contains(r.error, "token expired"));
    CHECK_EQ(gh.seen(gh.chat_requests).size(), size_t(5));
    CHECK_EQ(gh.exchanges(), size_t(2));

    // Signed out: the request is not sent at all, and the error says how to sign in.
    REQUIRE(remove_credential(path, "github-copilot", &err));
    forget_copilot_sessions();
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(contains(r.error, "sledge login github-copilot"));
    CHECK_EQ(gh.seen(gh.chat_requests).size(), size_t(5));
}

// ---- OpenAI Codex (ChatGPT subscription): device sign-in, token renewal and the Responses API against a mock OpenAI ----------

namespace {

// An unsigned JWT whose payload carries the ChatGPT account id and an expiry.
std::string fake_jwt(const std::string& account_id, int64_t exp, const std::string& tag = std::string()) {
    json::Value claims = json::obj({{"exp", exp}, {"tag", tag}});
    if (!account_id.empty()) claims.set("https://api.openai.com/auth", json::obj({{"chatgpt_account_id", account_id}}));
    return base64url_encode(R"({"alg":"none","typ":"JWT"})") + "." + base64url_encode(claims.dump()) + ".sig";
}

StoredCredential codex_login(const std::string& access, const std::string& refresh, int64_t expires_at,
                             const std::string& account = std::string(), const std::string& model = std::string()) {
    StoredCredential c;
    c.provider = "openai-codex";
    c.type = "oauth_codex";
    c.access_token = access;
    c.refresh_token = refresh;
    c.expires_at = expires_at;
    c.account_id = account;
    c.default_model = model;
    return c;
}

// A loopback stand-in for OpenAI: the device sign-in, the token endpoint, and the ChatGPT backend's Responses and models
// endpoints (the tests point api_url at /codex/responses).
struct MockCodex {
    TestServer ts;
    std::mutex mu;
    std::vector<http::Request> usercode_requests, poll_requests, token_requests, response_requests, model_requests;

    int pending_polls = 2;       // polls answered 403, then 404, then (when 1 is left) 404 again before approval
    int usercode_status = 200;
    int token_status = 200;      // /oauth/token
    int reject_next_responses = 0;  // that many Responses requests get a 401
    int64_t token_lifetime_sec = 3600;
    bool send_refresh_token = true;
    std::string account_id = "acct-123";
    std::vector<std::function<void(http::ResponseWriter&)>> replies;  // per Responses request; the last repeats
    std::string models_body = R"({"models":[]})";

    template <typename F>
    void configure(F&& change) {
        std::lock_guard<std::mutex> lock(mu);
        change();
    }
    std::string base() const { return ts.url(""); }
    CodexEndpoints endpoints() const {
        CodexEndpoints e;
        e.auth = base();
        return e;
    }
    std::vector<http::Request> seen(const std::vector<http::Request>& list) {
        std::lock_guard<std::mutex> lock(mu);
        return list;
    }

    bool start() {
        ts.server.route("POST", "/api/accounts/deviceauth/usercode", [this](const http::Request& req, http::ResponseWriter& w) {
            int status;
            {
                std::lock_guard<std::mutex> lock(mu);
                usercode_requests.push_back(req);
                status = usercode_status;
            }
            if (status != 200) {
                w.send_json(status, R"({"error":"temporarily_unavailable"})");
                return;
            }
            w.send_json(200, R"({"device_auth_id":"dev-auth-1","user_code":"WXYZ-12345","interval":"1"})");
        });
        ts.server.route("POST", "/api/accounts/deviceauth/token", [this](const http::Request& req, http::ResponseWriter& w) {
            size_t n;
            int pending;
            {
                std::lock_guard<std::mutex> lock(mu);
                n = poll_requests.size();
                poll_requests.push_back(req);
                pending = pending_polls;
            }
            if (static_cast<int>(n) < pending) {
                w.send_json(n % 2 == 0 ? 403 : 404, R"({"error":{"message":"Device authorization is unknown","code":"deviceauth_authorization_unknown"}})");
                return;
            }
            w.send_json(200, R"({"authorization_code":"auth-code-1","code_challenge":"ch","code_verifier":"verifier-1"})");
        });
        ts.server.route("POST", "/oauth/token", [this](const http::Request& req, http::ResponseWriter& w) {
            int status;
            std::string body;
            {
                std::lock_guard<std::mutex> lock(mu);
                token_requests.push_back(req);
                status = token_status;
                const size_t n = token_requests.size();
                const int64_t now = wall_ms() / 1000;
                json::Value v = json::obj({{"access_token", fake_jwt(account_id, now + token_lifetime_sec, "access-" + std::to_string(n))},
                                           {"id_token", fake_jwt(account_id, now + token_lifetime_sec, "id")},
                                           {"expires_in", token_lifetime_sec}});
                if (send_refresh_token) v.set("refresh_token", "refresh-" + std::to_string(n));
                body = status == 200 ? v.dump() : R"({"error":"invalid_grant","error_description":"refresh token reused"})";
            }
            w.send(status, "application/json", body);
        });
        ts.server.route("POST", "/codex/responses", [this](const http::Request& req, http::ResponseWriter& w) {
            std::function<void(http::ResponseWriter&)> reply;
            bool reject = false;
            {
                std::lock_guard<std::mutex> lock(mu);
                const size_t n = response_requests.size();
                response_requests.push_back(req);
                if (reject_next_responses > 0) {
                    --reject_next_responses;
                    reject = true;
                } else if (!replies.empty()) {
                    reply = replies[std::min(n, replies.size() - 1)];
                }
            }
            if (reject) {
                w.send_json(401, R"({"error":{"message":"Your authentication token has expired","code":"token_expired"}})");
                return;
            }
            if (reply) {
                reply(w);
            } else {
                text_reply_responses("Hello from ChatGPT.")(w);
            }
        });
        ts.server.route("GET", "/codex/models", [this](const http::Request& req, http::ResponseWriter& w) {
            std::string body;
            {
                std::lock_guard<std::mutex> lock(mu);
                model_requests.push_back(req);
                body = models_body;
            }
            w.send_json(200, body);
        });
        return ts.start();
    }

    // A Responses API stream that says `text` and completes.
    static std::function<void(http::ResponseWriter&)> text_reply_responses(const std::string& text) {
        return [text](http::ResponseWriter& w) {
            w.begin_stream(200, "text/event-stream");
            w.write_chunk(sse(json::obj({{"type", "response.created"}, {"response", json::obj({{"status", "in_progress"}})}})));
            w.write_chunk(sse(json::obj({{"type", "response.output_text.delta"}, {"delta", text}})));
            w.write_chunk(sse(json::obj({{"type", "response.completed"},
                                         {"response", json::obj({{"status", "completed"},
                                                                 {"usage", json::obj({{"input_tokens", 7}, {"output_tokens", 3}})}})}})));
            w.end_stream();
        };
    }
};

// Settings for the openai-codex provider that talk to `mock` instead of OpenAI.
LlmSettings codex_settings(MockCodex& mock, const std::string& auth_path) {
    LlmSettings s = provider_settings("openai-codex", auth_path);
    s.api_url = mock.base() + "/codex/responses";
    s.codex = mock.endpoints();
    return s;
}

}  // namespace

TEST(codex_account_id_is_read_from_the_jwt_payload) {
    CHECK_EQ(decode_codex_account_id(fake_jwt("acct-9", 4102444800)), std::string("acct-9"));
    // Padding, '+' and '/' spellings are all base64url to the decoder; odd lengths work too.
    CHECK_EQ(decode_codex_account_id(fake_jwt("a", 4102444800)), std::string("a"));
    CHECK_EQ(decode_codex_account_id(fake_jwt("acct-é-ü", 4102444800)), std::string("acct-é-ü"));
    CHECK_EQ(decode_codex_account_id(fake_jwt("", 4102444800)), std::string());  // no auth claim
    CHECK_EQ(decode_codex_account_id("not-a-jwt"), std::string());
    CHECK_EQ(decode_codex_account_id("a.b"), std::string());
    CHECK_EQ(decode_codex_account_id("a.!!!.c"), std::string());
    CHECK_EQ(decode_codex_account_id(""), std::string());
    CHECK_EQ(decode_codex_account_id(base64url_encode("{}") + "." + base64url_encode("[1]") + ".x"), std::string());
}

TEST(codex_device_flow_polls_through_403_404_exchanges_the_code_and_saves_the_tokens) {
    NoProviderKeys clean;
    Scratch home("codex-login");
    const std::string path = home.sub(".config/sledge/auth.json");
    MockCodex mock;
    REQUIRE(mock.start());
    std::string err;
    REQUIRE(save_credential(path, api_key_login("openai", "sk-keep"), &err));
    REQUIRE(save_credential(path, codex_login("old", "old-refresh", 1, "old-acct", "gpt-5.2-codex"), &err));

    CodexLoginOptions opt;
    opt.codex = mock.endpoints();
    DeviceCode shown;
    std::vector<int64_t> waits;
    opt.on_code = [&](const DeviceCode& dc) { shown = dc; };
    opt.wait = [&](int64_t ms) {
        waits.push_back(ms);
        return true;
    };
    const int64_t before = wall_ms() / 1000;
    const CodexLoginResult r = codex_device_login(path, opt);
    CHECK(r.ok);
    CHECK(!r.cancelled);
    CHECK(r.error.empty());
    CHECK_EQ(shown.user_code, std::string("WXYZ-12345"));
    CHECK_EQ(shown.device_code, std::string("dev-auth-1"));
    CHECK_EQ(shown.verification_uri, mock.base() + "/codex/device");
    CHECK_EQ(shown.interval, 1);
    CHECK_EQ(waits.size(), size_t(3));  // 403, 404, then approved
    for (const int64_t w : waits) CHECK_EQ(w, int64_t(1000));

    // 1. usercode: {"client_id"}
    const auto usercode = mock.seen(mock.usercode_requests);
    REQUIRE(usercode.size() == 1);
    CHECK(contains(usercode[0].header("Content-Type"), "application/json"));
    const auto usercode_body = json::parse(usercode[0].body);
    REQUIRE(usercode_body.has_value());
    CHECK_EQ((*usercode_body)["client_id"].as_string(), std::string("app_EMoamEEZ73f0CkXaXp7hrann"));
    // 2. poll: {"device_auth_id", "user_code"}, three times
    const auto polls = mock.seen(mock.poll_requests);
    REQUIRE(polls.size() == 3);
    const auto poll_body = json::parse(polls[2].body);
    REQUIRE(poll_body.has_value());
    CHECK_EQ((*poll_body)["device_auth_id"].as_string(), std::string("dev-auth-1"));
    CHECK_EQ((*poll_body)["user_code"].as_string(), std::string("WXYZ-12345"));
    // 3. exchange: a form with the authorization code and the verifier
    const auto tokens = mock.seen(mock.token_requests);
    REQUIRE(tokens.size() == 1);
    CHECK(contains(tokens[0].header("Content-Type"), "application/x-www-form-urlencoded"));
    const auto form = http::parse_query(tokens[0].body);
    CHECK_EQ(form.at("grant_type"), std::string("authorization_code"));
    CHECK_EQ(form.at("client_id"), std::string("app_EMoamEEZ73f0CkXaXp7hrann"));
    CHECK_EQ(form.at("code"), std::string("auth-code-1"));
    CHECK_EQ(form.at("code_verifier"), std::string("verifier-1"));
    CHECK_EQ(form.at("redirect_uri"), std::string("https://auth.openai.com/deviceauth/callback"));

    // The tokens and the account id (from the JWT) are saved; the model the user chose and other logins stay.
    CHECK_EQ(r.credential.account_id, std::string("acct-123"));
    CHECK_EQ(decode_codex_account_id(r.credential.access_token), std::string("acct-123"));
    CHECK_EQ(r.credential.refresh_token, std::string("refresh-1"));
    CHECK(r.credential.expires_at >= before + 3500 && r.credential.expires_at <= before + 3700);
    const auto saved = load_credential(path, "chatgpt-oauth");  // an alias finds it
    REQUIRE(saved.has_value());
    CHECK(saved->codex());
    CHECK_EQ(saved->access_token, r.credential.access_token);
    CHECK_EQ(saved->refresh_token, std::string("refresh-1"));
    CHECK_EQ(saved->account_id, std::string("acct-123"));
    CHECK_EQ(saved->default_model, std::string("gpt-5.2-codex"));
    CHECK_EQ(load_credential(path, "openai")->api_key, std::string("sk-keep"));
    CHECK_EQ(perm_bits(path), 0600u);
    const json::Value file = read_json_file(path);
    CHECK_EQ(file["openai-codex"]["type"].as_string(), std::string("oauth_codex"));
    CHECK(!file["openai-codex"].contains("api_key"));

    // The sign-in shows in provider_statuses as oauth, at the built-in endpoint.
    for (const ProviderStatus& st : provider_statuses(path)) {
        if (st.info->name != "openai-codex") continue;
        CHECK_EQ(st.auth, std::string("oauth"));
        CHECK(st.stored);
        CHECK_EQ(st.endpoint, std::string("https://chatgpt.com/backend-api/codex/responses"));
        CHECK_EQ(st.model, std::string("gpt-5.2-codex"));
    }
}

TEST(codex_device_flow_prints_where_to_go_and_reports_every_way_it_can_end) {
    NoProviderKeys clean;
    Scratch home("codex-login-ends");
    const std::string path = home.sub("auth.json");
    MockCodex mock;
    mock.pending_polls = 0;
    REQUIRE(mock.start());

    CodexLoginOptions opt;
    opt.codex = mock.endpoints();
    opt.wait = [](int64_t) { return true; };
    CodexLoginResult r;
    const std::string printed = capture_stdout([&] { r = codex_device_login(path, opt); });
    CHECK(r.ok);
    CHECK_EQ(printed, "Open " + mock.base() + "/codex/device and enter code: WXYZ-12345\n");

    // Ctrl+C while waiting.
    CodexLoginOptions cancelled_opt = opt;
    cancelled_opt.on_code = [](const DeviceCode&) {};
    cancelled_opt.wait = [](int64_t) { return false; };
    r = codex_device_login(home.sub("cancelled.json"), cancelled_opt);
    CHECK(!r.ok);
    CHECK(r.cancelled);
    CHECK(!path_exists(home.sub("cancelled.json")));
    std::atomic<bool> flag{true};
    cancelled_opt.wait = {};
    cancelled_opt.cancel = &flag;
    r = codex_device_login(home.sub("cancelled.json"), cancelled_opt);
    CHECK(r.cancelled);

    // The code is never approved: the 15 minutes run out.
    mock.configure([&] { mock.pending_polls = 1 << 30; });
    int polls = 0;
    CodexLoginOptions never = opt;
    never.on_code = [](const DeviceCode&) {};
    never.wait = [&](int64_t) {
        ++polls;
        return true;
    };
    r = codex_device_login(home.sub("never.json"), never);
    CHECK(!r.ok);
    CHECK(contains(r.error, "expired"));
    CHECK_EQ(polls, 900);
    CHECK(!path_exists(home.sub("never.json")));

    // OpenAI refuses to hand out a code.
    mock.configure([&] { mock.usercode_status = 503; });
    r = codex_device_login(home.sub("refused.json"), opt);
    CHECK(!r.ok);
    CHECK(contains(r.error, "did not hand out a sign-in code"));
    CHECK_EQ(r.http_status, 503);
    mock.configure([&] { mock.usercode_status = 200; mock.pending_polls = 0; });

    // The exchange is refused, or leaves out the refresh token.
    mock.configure([&] { mock.token_status = 400; });
    r = codex_device_login(home.sub("exchange.json"), opt);
    CHECK(!r.ok);
    CHECK(contains(r.error, "refused to exchange the sign-in code"));
    CHECK(contains(r.error, "refresh token reused"));
    mock.configure([&] { mock.token_status = 200; mock.send_refresh_token = false; });
    r = codex_device_login(home.sub("exchange.json"), opt);
    CHECK(!r.ok);
    CHECK(contains(r.error, "without a refresh token"));
    CHECK(!path_exists(home.sub("exchange.json")));
}

TEST(codex_chat_streams_reasoning_text_and_tool_calls_from_the_responses_api) {
    NoProviderKeys clean;
    Scratch home("codex-chat");
    const std::string path = home.sub("auth.json");
    MockCodex mock;
    mock.replies.push_back([](http::ResponseWriter& w) {
        w.begin_stream(200, "text/event-stream");
        w.write_chunk(sse(json::obj({{"type", "response.created"}, {"response", json::obj({{"status", "in_progress"}})}})));
        w.write_chunk(sse(json::obj({{"type", "response.reasoning_summary_text.delta"}, {"delta", "Look at "}})));
        w.write_chunk(sse(json::obj({{"type", "response.reasoning_summary_text.delta"}, {"delta", "the tree."}})));
        w.write_chunk(sse(json::obj({{"type", "response.output_text.delta"}, {"delta", "Searching"}})));
        w.write_chunk(sse(json::obj({{"type", "response.output_text.delta"}, {"delta", " now."}})));
        w.write_chunk(sse(json::obj({{"type", "response.output_item.added"},
                                     {"output_index", 2},
                                     {"item", json::obj({{"type", "function_call"}, {"id", "fc_1"}, {"call_id", "call_abc"},
                                                         {"name", "glob_files"}, {"arguments", ""}})}})));
        w.write_chunk(sse(json::obj({{"type", "response.function_call_arguments.delta"}, {"item_id", "fc_1"}, {"output_index", 2},
                                     {"delta", "{\"pattern\":"}})));
        w.write_chunk(sse(json::obj({{"type", "response.function_call_arguments.delta"}, {"item_id", "fc_1"}, {"output_index", 2},
                                     {"delta", "\"src/*.cpp\"}"}})));
        w.write_chunk(sse(json::obj({{"type", "response.function_call_arguments.done"}, {"item_id", "fc_1"}, {"output_index", 2},
                                     {"arguments", "{\"pattern\":\"src/*.cpp\"}"}})));
        w.write_chunk(sse(json::obj({{"type", "response.completed"},
                                     {"response", json::obj({{"status", "completed"},
                                                             {"usage", json::obj({{"input_tokens", 120}, {"output_tokens", 34}})}})}})));
        w.end_stream();
    });
    REQUIRE(mock.start());
    std::string err;
    const int64_t now = wall_ms() / 1000;
    REQUIRE(save_credential(path, codex_login("tok-live", "refresh-live", now + 3600, "acct-live"), &err));
    LlmSettings s = codex_settings(mock, path);
    s.reasoning_effort = "high";
    CHECK_EQ(s.model, std::string("gpt-5.3-codex"));
    CHECK_EQ(s.tool_mode, std::string("native"));
    const ag::LlmClient client(s);

    std::vector<ag::Message> msgs;
    ag::Message system;
    system.role = ag::Role::System;
    system.content = "You are terse.";
    msgs.push_back(system);
    msgs.push_back(user_msg("Find the sources"));
    msgs.push_back(assistant_msg("Looking.", "", {make_call("call_prev", "glob_files", json::obj({{"pattern", "*.md"}}))}));
    msgs.push_back(tool_msg("call_prev", "glob_files", "README.md", "1 file"));
    msgs.push_back(user_msg("Now the C++ ones"));
    const json::Value tools = json::arr({json::obj(
        {{"type", "function"},
         {"function", json::obj({{"name", "glob_files"},
                                 {"description", "Find files"},
                                 {"parameters", json::obj({{"type", "object"}, {"properties", json::obj({{"pattern", json::obj({{"type", "string"}})}})}})}})}})});

    std::string content, reasoning;
    ag::StreamSink sink;
    sink.on_content = [&](std::string_view t) { content += std::string(t); };
    sink.on_reasoning = [&](std::string_view t) { reasoning += std::string(t); };
    const ag::ChatResult r = client.chat(msgs, tools, &sink, nullptr);
    CHECK(r.error.empty());
    CHECK_EQ(r.content, std::string("Searching now."));
    CHECK_EQ(content, std::string("Searching now."));
    CHECK_EQ(r.reasoning, std::string("Look at the tree."));
    CHECK_EQ(reasoning, std::string("Look at the tree."));
    CHECK_EQ(r.finish_reason, std::string("tool_calls"));
    CHECK_EQ(r.prompt_tokens, int64_t(120));
    CHECK_EQ(r.completion_tokens, int64_t(34));
    REQUIRE(r.tool_calls.size() == 1);
    CHECK_EQ(r.tool_calls[0].id, std::string("call_abc"));
    CHECK_EQ(r.tool_calls[0].name, std::string("glob_files"));
    CHECK(r.tool_calls[0].error.empty());
    CHECK_EQ(r.tool_calls[0].arguments["pattern"].as_string(), std::string("src/*.cpp"));

    const auto reqs = mock.seen(mock.response_requests);
    REQUIRE(reqs.size() == 1);
    CHECK_EQ(reqs[0].path, std::string("/codex/responses"));
    CHECK_EQ(reqs[0].header("Authorization"), std::string("Bearer tok-live"));
    CHECK_EQ(reqs[0].header("chatgpt-account-id"), std::string("acct-live"));
    CHECK_EQ(reqs[0].header("OpenAI-Beta"), std::string("responses=experimental"));
    CHECK_EQ(reqs[0].header("originator"), std::string("sledge"));
    CHECK_EQ(reqs[0].header("Accept"), std::string("text/event-stream"));
    CHECK(contains(reqs[0].header("Content-Type"), "application/json"));
    const auto body = json::parse(reqs[0].body);
    REQUIRE(body.has_value());
    CHECK_EQ((*body)["model"].as_string(), std::string("gpt-5.3-codex"));
    CHECK_EQ((*body)["instructions"].as_string(), std::string("You are terse."));
    CHECK(!(*body)["store"].as_bool(true));
    CHECK((*body)["stream"].as_bool());
    CHECK_EQ((*body)["reasoning"]["effort"].as_string(), std::string("high"));
    CHECK(!body->contains("messages"));
    CHECK(!body->contains("max_tokens"));
    const json::Value& input = (*body)["input"];
    REQUIRE(input.size() == 5);
    CHECK_EQ(input[0]["type"].as_string(), std::string("message"));
    CHECK_EQ(input[0]["role"].as_string(), std::string("user"));
    CHECK_EQ(input[0]["content"][0]["type"].as_string(), std::string("input_text"));
    CHECK_EQ(input[0]["content"][0]["text"].as_string(), std::string("Find the sources"));
    CHECK_EQ(input[1]["role"].as_string(), std::string("assistant"));
    CHECK_EQ(input[1]["content"][0]["type"].as_string(), std::string("output_text"));
    CHECK_EQ(input[1]["content"][0]["text"].as_string(), std::string("Looking."));
    CHECK_EQ(input[2]["type"].as_string(), std::string("function_call"));
    CHECK_EQ(input[2]["call_id"].as_string(), std::string("call_prev"));
    CHECK_EQ(input[2]["name"].as_string(), std::string("glob_files"));
    CHECK_EQ(input[2]["arguments"].as_string(), std::string(R"({"pattern":"*.md"})"));
    CHECK_EQ(input[3]["type"].as_string(), std::string("function_call_output"));
    CHECK_EQ(input[3]["call_id"].as_string(), std::string("call_prev"));
    CHECK_EQ(input[3]["output"].as_string(), std::string("README.md"));
    CHECK_EQ(input[4]["content"][0]["text"].as_string(), std::string("Now the C++ ones"));
    const json::Value& sent_tools = (*body)["tools"];
    REQUIRE(sent_tools.size() == 1);
    CHECK_EQ(sent_tools[0]["type"].as_string(), std::string("function"));
    CHECK_EQ(sent_tools[0]["name"].as_string(), std::string("glob_files"));
    CHECK_EQ(sent_tools[0]["description"].as_string(), std::string("Find files"));
    CHECK_EQ(sent_tools[0]["parameters"]["type"].as_string(), std::string("object"));
    CHECK(!sent_tools[0].contains("function"));

    // Without tools the field is left out, and a plain answer finishes with "stop".
    mock.configure([&] { mock.replies = {MockCodex::text_reply_responses("Just text.")}; });
    const ag::ChatResult plain = client.chat({user_msg("hi")}, json::Value::array(), nullptr, nullptr);
    CHECK(plain.error.empty());
    CHECK_EQ(plain.content, std::string("Just text."));
    CHECK_EQ(plain.finish_reason, std::string("stop"));
    CHECK(plain.tool_calls.empty());
    CHECK(!json::parse(mock.seen(mock.response_requests).back().body)->contains("tools"));

    // A stream that fails says why; so does an "error" event.
    mock.configure([&] {
        mock.replies = {[](http::ResponseWriter& w) {
            w.begin_stream(200, "text/event-stream");
            w.write_chunk(sse(json::obj({{"type", "response.failed"},
                                         {"response", json::obj({{"status", "failed"}, {"error", json::obj({{"code", "server_error"}, {"message", "The model is overloaded"}})}})}})));
            w.end_stream();
        }};
    });
    const ag::ChatResult failed = client.chat({user_msg("hi")}, json::Value::array(), nullptr, nullptr);
    CHECK(contains(failed.error, "The model is overloaded"));
    mock.configure([&] {
        mock.replies = {[](http::ResponseWriter& w) {
            w.begin_stream(200, "text/event-stream");
            w.write_chunk(sse(json::obj({{"type", "error"}, {"code", "rate_limit"}, {"message", "Slow down"}})));
            w.end_stream();
        }};
    });
    const ag::ChatResult errored = client.chat({user_msg("hi")}, json::Value::array(), nullptr, nullptr);
    CHECK(contains(errored.error, "Slow down"));

    // The backend only streams: even stream=false asks for an event stream.
    mock.configure([&] { mock.replies = {MockCodex::text_reply_responses("Streamed anyway.")}; });
    LlmSettings quiet = s;
    quiet.stream = false;
    const ag::ChatResult streamed = ag::LlmClient(quiet).chat({user_msg("hi")}, json::Value::array(), nullptr, nullptr);
    CHECK_EQ(streamed.content, std::string("Streamed anyway."));
    CHECK((*json::parse(mock.seen(mock.response_requests).back().body))["stream"].as_bool());
}

TEST(codex_token_is_renewed_before_it_expires_and_after_a_401) {
    NoProviderKeys clean;
    Scratch home("codex-refresh");
    const std::string path = home.sub("auth.json");
    MockCodex mock;
    REQUIRE(mock.start());
    std::string err;
    const int64_t now = wall_ms() / 1000;
    const std::vector<ag::Message> msgs = {user_msg("hi")};

    // Expired: renewed first, the new tokens are saved (mode 600) and used for the request.
    REQUIRE(save_credential(path, codex_login("tok-expired", "refresh-old", now - 10, "acct-old", "gpt-5.3-codex"), &err));
    const ag::LlmClient client(codex_settings(mock, path));
    ag::ChatResult r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(r.error.empty());
    CHECK_EQ(r.content, std::string("Hello from ChatGPT."));
    auto tokens = mock.seen(mock.token_requests);
    REQUIRE(tokens.size() == 1);
    auto form = http::parse_query(tokens[0].body);
    CHECK_EQ(form.at("grant_type"), std::string("refresh_token"));
    CHECK_EQ(form.at("client_id"), std::string("app_EMoamEEZ73f0CkXaXp7hrann"));
    CHECK_EQ(form.at("refresh_token"), std::string("refresh-old"));
    auto saved = load_credential(path, "openai-codex");
    REQUIRE(saved.has_value());
    CHECK_EQ(saved->refresh_token, std::string("refresh-1"));  // rotated
    CHECK_EQ(decode_codex_account_id(saved->access_token), std::string("acct-123"));
    CHECK_EQ(saved->account_id, std::string("acct-123"));
    CHECK(saved->expires_at >= now + 3500);
    CHECK_EQ(saved->default_model, std::string("gpt-5.3-codex"));
    CHECK_EQ(perm_bits(path), 0600u);
    auto reqs = mock.seen(mock.response_requests);
    REQUIRE(reqs.size() == 1);
    CHECK_EQ(reqs[0].header("Authorization"), "Bearer " + saved->access_token);
    CHECK_EQ(reqs[0].header("chatgpt-account-id"), std::string("acct-123"));

    // The renewed token is used as it is the next time.
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(r.error.empty());
    CHECK_EQ(mock.seen(mock.token_requests).size(), size_t(1));

    // Within kCodexRefreshMarginSec of expiring counts as expired; a few minutes of life left does not.
    CHECK_EQ(kCodexRefreshMarginSec, 120);
    REQUIRE(save_credential(path, codex_login("tok-near", "refresh-near", now + 100, "acct"), &err));
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK_EQ(mock.seen(mock.token_requests).size(), size_t(2));
    REQUIRE(save_credential(path, codex_login("tok-fresh", "refresh-fresh", now + 600, "acct-fresh"), &err));
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK_EQ(mock.seen(mock.token_requests).size(), size_t(2));
    CHECK_EQ(mock.seen(mock.response_requests).back().header("Authorization"), std::string("Bearer tok-fresh"));

    // A token the server rejects is renewed once and the same request is sent again.
    mock.configure([&] { mock.reject_next_responses = 1; });
    const size_t sent = mock.seen(mock.response_requests).size();
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(r.error.empty());
    CHECK_EQ(r.content, std::string("Hello from ChatGPT."));
    reqs = mock.seen(mock.response_requests);
    REQUIRE(reqs.size() == sent + 2);
    CHECK_EQ(reqs[sent].header("Authorization"), std::string("Bearer tok-fresh"));
    saved = load_credential(path, "openai-codex");
    REQUIRE(saved.has_value());
    CHECK_EQ(reqs[sent + 1].header("Authorization"), "Bearer " + saved->access_token);
    CHECK(saved->access_token != "tok-fresh");
    CHECK_EQ(mock.seen(mock.token_requests).size(), size_t(3));
    CHECK_EQ(mock.seen(mock.token_requests).back().body.find("refresh_token=refresh-fresh") != std::string::npos, true);

    // When the renewed token is refused too, the error comes back instead of a loop.
    mock.configure([&] { mock.reject_next_responses = 100; });
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK_EQ(r.http_status, 401);
    CHECK(contains(r.error, "token has expired"));
    CHECK_EQ(mock.seen(mock.response_requests).size(), sent + 4);
    mock.configure([&] { mock.reject_next_responses = 0; });

    // refresh_codex_token directly: a refused renewal says how to sign in again and leaves the file alone.
    const std::string before = *read_text_file(path);
    mock.configure([&] { mock.token_status = 400; });
    CodexLoginResult refused = refresh_codex_token(path, mock.endpoints());
    CHECK(!refused.ok);
    CHECK(contains(refused.error, "sledge login openai-codex"));
    CHECK(contains(refused.error, "refresh token reused"));
    CHECK_EQ(*read_text_file(path), before);
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);  // still fresh enough: nothing asked
    CHECK(r.error.empty());
    REQUIRE(save_credential(path, codex_login("tok-expired", "refresh-bad", now - 10), &err));
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(contains(r.error, "sledge login openai-codex"));
    mock.configure([&] { mock.token_status = 200; });
    // No refresh token and an expired access token; no login at all.
    REQUIRE(save_credential(path, codex_login("tok-expired", "", now - 10), &err));
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(contains(r.error, "no refresh token"));
    REQUIRE(remove_credential(path, "openai-codex", &err));
    refused = refresh_codex_token(path, mock.endpoints());
    CHECK(!refused.ok);
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(contains(r.error, "sledge login openai-codex"));
    CHECK(contains(r.error, "OPENAI_CODEX_TOKEN"));

    // $OPENAI_CODEX_TOKEN is used as it is, with the account id from its own payload, and never renewed.
    {
        const std::string env_token = fake_jwt("acct-env", now + 5);
        const ScopedEnv e("OPENAI_CODEX_TOKEN", env_token);
        LlmSettings from_env = codex_settings(mock, path);
        CHECK_EQ(from_env.api_key, env_token);
        const size_t token_calls = mock.seen(mock.token_requests).size();
        const ResolvedAuth a = resolve_auth(from_env);
        CHECK(a.ok);
        CHECK_EQ(a.source, std::string("env"));
        CHECK_EQ(a.api_key, env_token);
        r = ag::LlmClient(from_env).chat(msgs, json::Value::array(), nullptr, nullptr);
        CHECK(r.error.empty());
        CHECK_EQ(mock.seen(mock.response_requests).back().header("chatgpt-account-id"), std::string("acct-env"));
        CHECK_EQ(mock.seen(mock.response_requests).back().header("Authorization"), "Bearer " + env_token);
        CHECK_EQ(mock.seen(mock.token_requests).size(), token_calls);
    }
}

TEST(codex_models_are_listed_from_the_codex_models_endpoint) {
    NoProviderKeys clean;
    Scratch home("codex-models");
    const std::string path = home.sub("auth.json");
    MockCodex mock;
    mock.models_body = R"({"models":[{"slug":"gpt-5.3-codex","display_name":"GPT-5.3 Codex"},{"slug":"gpt-5.2-codex","display_name":"GPT-5.2 Codex"}]})";
    REQUIRE(mock.start());
    std::string err;
    const int64_t now = wall_ms() / 1000;
    REQUIRE(save_credential(path, codex_login("tok-models", "refresh-models", now + 3600, "acct-models"), &err));
    LlmSettings s = codex_settings(mock, path);

    ag::ModelList list = ag::fetch_provider_models(s);
    REQUIRE(list.ok);
    CHECK_EQ(list.url, mock.base() + "/codex/models?client_version=0.172.0");
    REQUIRE(list.models.size() == 2);
    CHECK_EQ(list.models[0].id, std::string("gpt-5.2-codex"));
    CHECK_EQ(list.models[1].id, std::string("gpt-5.3-codex"));
    CHECK_EQ(list.models[1].name, std::string("GPT-5.3 Codex"));
    const auto asked = mock.seen(mock.model_requests);
    REQUIRE(asked.size() == 1);
    CHECK_EQ(asked[0].query, std::string("client_version=0.172.0"));
    CHECK_EQ(asked[0].header("Authorization"), std::string("Bearer tok-models"));
    CHECK_EQ(asked[0].header("chatgpt-account-id"), std::string("acct-models"));
    CHECK_EQ(asked[0].header("Accept"), std::string("application/json"));

    // A bare "data" array works as well; so does a list of names.
    mock.configure([&] { mock.models_body = R"({"data":[{"id":"gpt-5.3-codex"}]})"; });
    list = ag::fetch_provider_models(s);
    REQUIRE(list.ok);
    CHECK_EQ(list.models.size(), size_t(1));
    CHECK_EQ(ag::models_url("https://chatgpt.com/backend-api/codex/responses"), std::string("https://chatgpt.com/backend-api/codex/models"));

    // Not signed in: nothing is asked.
    REQUIRE(remove_credential(path, "openai-codex", &err));
    list = ag::fetch_provider_models(s);
    CHECK(!list.ok);
    CHECK(contains(list.error, "sledge login openai-codex"));
    CHECK_EQ(mock.seen(mock.model_requests).size(), size_t(2));
}

TEST(anthropic_subscription_tokens_are_sent_as_bearer_tokens_and_api_keys_as_x_api_key) {
    NoProviderKeys clean;
    Scratch home("anthropic-oauth");
    const std::string path = home.sub("auth.json");
    std::mutex mu;
    std::vector<http::Request> requests;
    TestServer api;
    api.server.route("POST", "/v1/messages", [&](const http::Request& req, http::ResponseWriter& w) {
        {
            std::lock_guard<std::mutex> lock(mu);
            requests.push_back(req);
        }
        w.send_json(200, R"({"content":[{"type":"text","text":"Hi from Claude."}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":4}})");
    });
    REQUIRE(api.start());
    const auto last = [&] {
        std::lock_guard<std::mutex> lock(mu);
        return requests.back();
    };
    const std::vector<ag::Message> msgs = {user_msg("hi")};
    const auto ask = [&](const std::string& key, const std::string& auth_path = std::string()) {
        LlmSettings s = provider_settings("anthropic", auth_path);
        if (!key.empty()) s.api_key = key;
        s.api_url = api.url("/v1/messages");
        s.stream = false;
        return ag::LlmClient(s).chat(msgs, json::Value::array(), nullptr, nullptr);
    };

    // A subscription token (claude setup-token): a bearer token, with the OAuth beta header and no x-api-key.
    ag::ChatResult r = ask("sk-ant-oat01-subscription");
    CHECK(r.error.empty());
    CHECK_EQ(r.content, std::string("Hi from Claude."));
    CHECK_EQ(last().header("Authorization"), std::string("Bearer sk-ant-oat01-subscription"));
    CHECK_EQ(last().header("anthropic-beta"), std::string("claude-code-20250219,oauth-2025-04-20"));
    CHECK_EQ(last().header("x-app"), std::string("cli"));
    CHECK_EQ(last().header("anthropic-version"), std::string("2023-06-01"));
    CHECK(last().header("x-api-key").empty());

    // An API key keeps x-api-key and sends neither of the other two.
    r = ask("sk-ant-api03-plain");
    CHECK(r.error.empty());
    CHECK_EQ(last().header("x-api-key"), std::string("sk-ant-api03-plain"));
    CHECK(last().header("Authorization").empty());
    CHECK(last().header("anthropic-beta").empty());

    // From the environment, the prefix decides the same way.
    {
        const ScopedEnv e("ANTHROPIC_API_KEY", "sk-ant-oat01-from-env");
        r = ask("");
        CHECK_EQ(last().header("Authorization"), std::string("Bearer sk-ant-oat01-from-env"));
        CHECK(last().header("x-api-key").empty());
    }

    // A login saved as "oauth_anthropic" is a bearer token whatever the token looks like.
    StoredCredential saved = api_key_login("anthropic", "opaque-subscription-token");
    saved.type = "oauth_anthropic";
    std::string err;
    REQUIRE(save_credential(path, saved, &err));
    const auto loaded = load_credential(path, "anthropic");
    REQUIRE(loaded.has_value());
    CHECK_EQ(loaded->type, std::string("oauth_anthropic"));
    CHECK_EQ(loaded->api_key, std::string("opaque-subscription-token"));
    CHECK(!loaded->oauth());  // the key is read like an API key
    CHECK_EQ(read_json_file(path)["anthropic"]["type"].as_string(), std::string("oauth_anthropic"));
    r = ask("", path);
    CHECK(r.error.empty());
    CHECK_EQ(last().header("Authorization"), std::string("Bearer opaque-subscription-token"));
    CHECK_EQ(last().header("anthropic-beta"), std::string("claude-code-20250219,oauth-2025-04-20"));
    CHECK(last().header("x-api-key").empty());
    for (const ProviderStatus& st : provider_statuses(path)) {
        if (st.info->name == "anthropic") CHECK_EQ(st.auth, std::string("oauth"));
    }
    // Saved again as a plain key, it goes back to x-api-key.
    REQUIRE(save_credential(path, api_key_login("anthropic", "sk-ant-api03-saved"), &err));
    r = ask("", path);
    CHECK_EQ(last().header("x-api-key"), std::string("sk-ant-api03-saved"));
    CHECK(last().header("Authorization").empty());
}

// ---- Claude Pro/Max browser login: PKCE, loopback callback or pasted code, token exchange and renewal ------------------

namespace {

std::string hex_of(const std::string& bytes) {
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    for (const unsigned char c : bytes) {
        out.push_back(kHex[c >> 4]);
        out.push_back(kHex[c & 15]);
    }
    return out;
}

struct MockAnthropic {
    TestServer ts;
    std::mutex mu;
    std::vector<http::Request> token_requests, refresh_requests, message_requests;
    int token_status = 200;
    int refresh_status = 200;
    int reject_next_messages = 0;  // that many Messages requests get a 401
    int64_t lifetime_sec = 28800;
    std::function<void()> on_refresh;  // runs when a renewal arrives, before it is answered

    template <typename F>
    void configure(F&& change) {
        std::lock_guard<std::mutex> lock(mu);
        change();
    }
    std::string base() const { return ts.url(""); }
    AnthropicEndpoints endpoints() const {
        AnthropicEndpoints e;
        e.authorize_url = base() + "/oauth/authorize";
        e.token_url = base() + "/v1/oauth/token";
        e.refresh_url = base() + "/refresh/v1/oauth/token";
        e.callback_port = 0;  // an ephemeral port: tests never compete for 54545
        return e;
    }
    std::vector<http::Request> seen(const std::vector<http::Request>& list) {
        std::lock_guard<std::mutex> lock(mu);
        return list;
    }

    bool start() {
        ts.server.route("POST", "/v1/oauth/token", [this](const http::Request& req, http::ResponseWriter& w) {
            int status;
            size_t n;
            {
                std::lock_guard<std::mutex> lock(mu);
                token_requests.push_back(req);
                status = token_status;
                n = token_requests.size();
            }
            if (status != 200) {
                w.send_json(status, R"({"error":{"type":"invalid_grant","message":"Invalid code"}})");
                return;
            }
            w.send_json(200, json::obj({{"access_token", "sk-ant-oat01-access-" + std::to_string(n)},
                                        {"refresh_token", "sk-ant-ort01-refresh-" + std::to_string(n)},
                                        {"expires_in", lifetime_sec},
                                        {"account", json::obj({{"email_address", "me@example.com"}, {"uuid", "acct-uuid"}})},
                                        {"organization", json::obj({{"uuid", "org-uuid"}, {"name", "Org"}})}})
                                .dump());
        });
        ts.server.route("POST", "/refresh/v1/oauth/token", [this](const http::Request& req, http::ResponseWriter& w) {
            int status;
            size_t n;
            std::function<void()> hook;
            {
                std::lock_guard<std::mutex> lock(mu);
                refresh_requests.push_back(req);
                status = refresh_status;
                n = refresh_requests.size();
                hook = on_refresh;
            }
            if (hook) hook();
            if (status != 200) {
                w.send_json(status, R"({"error":"invalid_grant","error_description":"Refresh token not found or invalid"})");
                return;
            }
            w.send_json(200, json::obj({{"access_token", "sk-ant-oat01-renewed-" + std::to_string(n)},
                                        {"refresh_token", "sk-ant-ort01-rotated-" + std::to_string(n)},
                                        {"expires_in", lifetime_sec}})
                                .dump());
        });
        ts.server.route("POST", "/v1/messages", [this](const http::Request& req, http::ResponseWriter& w) {
            bool reject = false;
            {
                std::lock_guard<std::mutex> lock(mu);
                message_requests.push_back(req);
                if (reject_next_messages > 0) {
                    --reject_next_messages;
                    reject = true;
                }
            }
            if (reject) {
                w.send_json(401, R"({"type":"error","error":{"type":"authentication_error","message":"OAuth token has expired."}})");
                return;
            }
            w.send_json(200, R"({"content":[{"type":"text","text":"Hi from Claude."}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":4}})");
        });
        return ts.start();
    }
};

LlmSettings anthropic_oauth_settings(MockAnthropic& mock, const std::string& auth_path) {
    LlmSettings s = provider_settings("anthropic", auth_path);
    s.api_url = mock.base() + "/v1/messages";
    s.anthropic_endpoints = mock.endpoints();
    s.stream = false;
    return s;
}

StoredCredential anthropic_login(const std::string& access, const std::string& refresh, int64_t expires_at) {
    StoredCredential c;
    c.provider = "anthropic";
    c.type = "oauth_anthropic";
    c.access_token = access;
    c.refresh_token = refresh;
    c.expires_at = expires_at;
    c.account_id = "me@example.com";
    c.default_model = "claude-sonnet-4-5";
    return c;
}

std::map<std::string, std::string> query_of(const std::string& url) {
    const size_t q = url.find('?');
    return http::parse_query(q == std::string::npos ? std::string() : url.substr(q + 1));
}

}  // namespace

TEST(sha256_matches_the_published_test_vectors) {
    CHECK_EQ(hex_of(sha256_bytes("")), std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    CHECK_EQ(hex_of(sha256_bytes("abc")), std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    // 56 bytes: the length no longer fits in the block that holds the marker, so a second block is needed.
    CHECK_EQ(hex_of(sha256_bytes("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
             std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
    CHECK_EQ(hex_of(sha256_bytes(std::string(1000000, 'a'))),
             std::string("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
    CHECK_EQ(sha256_bytes("abc").size(), size_t(32));
}

TEST(pkce_challenge_is_the_s256_of_the_verifier_per_rfc_7636) {
    // RFC 7636 appendix B.
    const Pkce rfc = pkce_from_verifier("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk");
    CHECK_EQ(rfc.verifier, std::string("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"));
    CHECK_EQ(rfc.challenge, std::string("E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"));
    CHECK_EQ(base64url_encode(""), std::string());
    CHECK_EQ(base64url_encode("f"), std::string("Zg"));
    CHECK_EQ(base64url_encode("fo"), std::string("Zm8"));
    CHECK_EQ(base64url_encode("foo"), std::string("Zm9v"));
    CHECK_EQ(base64url_encode(std::string("\xfb\xff\xfe", 3)), std::string("-__-"));  // '-' and '_', no '+' or '/'

    const Pkce a = generate_pkce(), b = generate_pkce();
    CHECK_EQ(a.verifier.size(), size_t(43));  // 32 bytes, no padding
    CHECK_EQ(a.challenge, base64url_encode(sha256_bytes(a.verifier)));
    CHECK_EQ(a.challenge.size(), size_t(43));
    CHECK(a.verifier != b.verifier);
    CHECK_EQ(a.verifier.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"), std::string::npos);
    CHECK_EQ(random_urlsafe(0), std::string());
    CHECK_EQ(random_urlsafe(5).size(), size_t(7));
}

TEST(pasted_sign_in_input_is_a_redirect_url_a_code_hash_state_or_a_bare_code) {
    std::string code, error;
    // The whole address the browser ended on.
    CHECK(parse_oauth_code_input("http://localhost:54545/callback?code=ABC&state=XYZ", "XYZ", &code, &error));
    CHECK_EQ(code, std::string("ABC"));
    CHECK(parse_oauth_code_input("  http://localhost:54545/callback?state=XYZ&code=a%2Bb%2Fc  \n", "XYZ", &code, &error));
    CHECK_EQ(code, std::string("a+b/c"));
    CHECK(parse_oauth_code_input("http://localhost:54545/callback?code=ABC&state=XYZ#frag", "XYZ", &code, &error));
    CHECK_EQ(code, std::string("ABC"));
    // What Anthropic's own page shows, and the code alone.
    CHECK(parse_oauth_code_input("ABC#XYZ", "XYZ", &code, &error));
    CHECK_EQ(code, std::string("ABC"));
    CHECK(parse_oauth_code_input("  ABC  ", "XYZ", &code, &error));
    CHECK_EQ(code, std::string("ABC"));
    CHECK(parse_oauth_code_input("http://localhost:54545/callback?code=NOSTATE", "XYZ", &code, &error));  // no state to compare
    CHECK_EQ(code, std::string("NOSTATE"));
    CHECK(parse_oauth_code_input("ABC#anything", "", &code, &error));  // nothing expected: nothing to compare
    CHECK_EQ(code, std::string("ABC"));

    // A state that belongs to another sign-in is refused and `code` is left alone.
    code = "kept";
    CHECK(!parse_oauth_code_input("http://localhost:54545/callback?code=ABC&state=OTHER", "XYZ", &code, &error));
    CHECK(contains(error, "state"));
    CHECK(!parse_oauth_code_input("ABC#OTHER", "XYZ", &code, &error));
    CHECK(contains(error, "state"));
    CHECK_EQ(code, std::string("kept"));
    // Nothing usable.
    CHECK(!parse_oauth_code_input("", "XYZ", &code, &error));
    CHECK(!parse_oauth_code_input("   \n", "XYZ", &code, &error));
    CHECK(!parse_oauth_code_input("two words", "XYZ", &code, &error));
    CHECK(!parse_oauth_code_input("http://localhost:54545/callback?state=XYZ", "XYZ", &code, &error));
    CHECK(contains(error, "code="));
    CHECK(!parse_oauth_code_input("http://localhost:54545/callback?error=access_denied&error_description=No+thanks&state=XYZ", "XYZ", &code, &error));
    CHECK(contains(error, "access_denied"));
    CHECK(contains(error, "No thanks"));
    CHECK_EQ(code, std::string("kept"));
}

TEST(anthropic_browser_login_takes_the_redirect_on_the_loopback_server_and_saves_the_tokens) {
    NoProviderKeys clean;
    Scratch home("anthropic-login-loopback");
    const std::string path = home.sub("sledge/auth.json");
    MockAnthropic mock;
    REQUIRE(mock.start());
    std::string err;
    // An earlier login's default model and endpoint survive; its key does not.
    StoredCredential before = api_key_login("anthropic", "sk-ant-api03-old", "claude-opus-4-1", "https://proxy.example.com/v1/messages");
    REQUIRE(save_credential(path, before, &err));

    std::string shown_url, shown_text;
    http::Response wrong_state, good;
    std::thread browser;
    AnthropicLoginOptions opt;
    opt.anthropic = mock.endpoints();
    opt.input_fd = -1;
    opt.timeout_ms = 30000;
    opt.on_auth = [&](const std::string& url, const std::string& text) {
        shown_url = url;
        shown_text = text;
        const auto q = query_of(url);
        std::string redirect = q.at("redirect_uri");
        redirect.replace(redirect.find("localhost"), 9, "127.0.0.1");
        browser = std::thread([&, redirect, state = q.at("state")] {
            http::RequestOptions ro;
            ro.connect_timeout_ms = 5000;
            ro.idle_timeout_ms = 5000;
            // A response that belongs to another sign-in does not end the wait ...
            wrong_state = http::request("GET", redirect + "?code=evil&state=wrong", {}, {}, ro);
            // ... the right one does.
            good = http::request("GET", redirect + "?code=auth-code-1&state=" + state, {}, {}, ro);
        });
    };
    const AnthropicLoginResult r = anthropic_browser_login(path, opt);
    if (browser.joinable()) browser.join();
    CHECK(r.ok);
    CHECK(r.error.empty());

    // The page: the authorization URL with PKCE S256 and the loopback redirect.
    CHECK(shown_url.rfind(mock.base() + "/oauth/authorize?", 0) == 0);
    CHECK(contains(shown_text, "paste"));
    const auto q = query_of(shown_url);
    CHECK_EQ(q.at("code"), std::string("true"));
    CHECK_EQ(q.at("client_id"), std::string("9d1c250a-e61b-44d9-88ed-5944d1962f5e"));
    CHECK_EQ(q.at("response_type"), std::string("code"));
    CHECK_EQ(q.at("scope"), std::string("org:create_api_key user:profile user:inference user:sessions:claude_code user:mcp_servers user:file_upload"));
    CHECK_EQ(q.at("code_challenge_method"), std::string("S256"));
    CHECK(q.at("redirect_uri").rfind("http://localhost:", 0) == 0);
    CHECK(q.at("redirect_uri").size() > 10 && q.at("redirect_uri").substr(q.at("redirect_uri").size() - 9) == "/callback");
    CHECK_EQ(q.at("state").size(), size_t(43));

    // The browser got a page for each answer.
    CHECK_EQ(wrong_state.status, 400);
    CHECK_EQ(good.status, 200);
    CHECK(contains(good.body, "Signed in to Sledge. You can close this tab."));

    // The code went to the token endpoint as JSON, with the verifier that hashes to the challenge.
    const auto tokens = mock.seen(mock.token_requests);
    REQUIRE(tokens.size() == 1);
    CHECK(contains(tokens[0].header("Content-Type"), "application/json"));
    const auto body = json::parse(tokens[0].body);
    REQUIRE(body.has_value());
    CHECK_EQ(body->get("grant_type").as_string(), std::string("authorization_code"));
    CHECK_EQ(body->get("client_id").as_string(), std::string("9d1c250a-e61b-44d9-88ed-5944d1962f5e"));
    CHECK_EQ(body->get("code").as_string(), std::string("auth-code-1"));
    CHECK_EQ(body->get("state").as_string(), q.at("state"));
    CHECK_EQ(body->get("redirect_uri").as_string(), q.at("redirect_uri"));
    CHECK_EQ(base64url_encode(sha256_bytes(body->get("code_verifier").as_string())), q.at("code_challenge"));

    // auth.json: a bearer login with its refresh token, private, with the earlier extras kept.
    const int64_t now = wall_ms() / 1000;
    const auto saved = load_credential(path, "anthropic");
    REQUIRE(saved.has_value());
    CHECK_EQ(saved->type, std::string("oauth_anthropic"));
    CHECK_EQ(saved->access_token, std::string("sk-ant-oat01-access-1"));
    CHECK_EQ(saved->refresh_token, std::string("sk-ant-ort01-refresh-1"));
    CHECK(saved->expires_at >= now + 28700 && saved->expires_at <= now + 28900);
    CHECK_EQ(saved->account_id, std::string("me@example.com"));
    CHECK(saved->api_key.empty());
    CHECK_EQ(saved->default_model, std::string("claude-opus-4-1"));
    CHECK_EQ(saved->api_url, std::string("https://proxy.example.com/v1/messages"));
    CHECK(!saved->oauth());
    CHECK_EQ(perm_bits(path), 0600u);
    CHECK_EQ(perm_bits(parent_path(path)), 0700u);
    const json::Value file = read_json_file(path);
    CHECK_EQ(file["anthropic"]["type"].as_string(), std::string("oauth_anthropic"));
    CHECK(!file["anthropic"].contains("api_key"));
    for (const ProviderStatus& st : provider_statuses(path)) {
        if (st.info->name == "anthropic") CHECK_EQ(st.auth, std::string("oauth"));
    }

    // The saved login is used as a bearer token without asking Anthropic for anything else.
    const ag::LlmClient client(anthropic_oauth_settings(mock, path));
    const ag::ChatResult chat = client.chat({user_msg("hi")}, json::Value::array(), nullptr, nullptr);
    CHECK(chat.error.empty());
    const auto sent = mock.seen(mock.message_requests);
    REQUIRE(sent.size() == 1);
    CHECK_EQ(sent[0].header("Authorization"), std::string("Bearer sk-ant-oat01-access-1"));
    CHECK_EQ(sent[0].header("anthropic-beta"), std::string("claude-code-20250219,oauth-2025-04-20"));
    CHECK(sent[0].header("x-api-key").empty());
    CHECK(mock.seen(mock.refresh_requests).empty());
}

TEST(anthropic_browser_login_accepts_a_pasted_code_when_the_loopback_port_is_taken) {
    NoProviderKeys clean;
    Scratch home("anthropic-login-paste");
    const std::string path = home.sub("auth.json");
    MockAnthropic mock;
    REQUIRE(mock.start());
    TestServer squatter;  // holds the preferred callback port
    REQUIRE(squatter.start());

    int fds[2];
    REQUIRE(::pipe(fds) == 0);
    AnthropicLoginOptions opt;
    opt.anthropic = mock.endpoints();
    opt.anthropic.callback_port = squatter.server.port();
    opt.input_fd = fds[0];
    opt.timeout_ms = 30000;
    std::string state, redirect;
    opt.on_auth = [&](const std::string& url, const std::string&) {
        const auto q = query_of(url);
        state = q.at("state");
        redirect = q.at("redirect_uri");
        // Nothing, a code of another sign-in, and the real one: only the last counts.
        const std::string typed = "\nsomething#wrong-state\nmanual-code-1#" + state + "\n";
        REQUIRE(::write(fds[1], typed.data(), typed.size()) == static_cast<ssize_t>(typed.size()));
    };
    const AnthropicLoginResult r = anthropic_browser_login(path, opt);
    ::close(fds[0]);
    ::close(fds[1]);
    CHECK(r.ok);
    CHECK(r.error.empty());
    CHECK(redirect.find(":" + std::to_string(squatter.server.port()) + "/") == std::string::npos);  // moved to another port
    const auto tokens = mock.seen(mock.token_requests);
    REQUIRE(tokens.size() == 1);
    const auto body = json::parse(tokens[0].body);
    REQUIRE(body.has_value());
    CHECK_EQ(body->get("code").as_string(), std::string("manual-code-1"));
    CHECK_EQ(body->get("state").as_string(), state);
    CHECK_EQ(body->get("redirect_uri").as_string(), redirect);
    const auto saved = load_credential(path, "anthropic");
    REQUIRE(saved.has_value());
    CHECK_EQ(saved->type, std::string("oauth_anthropic"));
    CHECK_EQ(saved->access_token, std::string("sk-ant-oat01-access-1"));
    CHECK_EQ(perm_bits(path), 0600u);

    // The whole redirect URL pasted in works the same way.
    Scratch home2("anthropic-login-paste-url");
    const std::string path2 = home2.sub("auth.json");
    REQUIRE(::pipe(fds) == 0);
    opt.input_fd = fds[0];
    opt.on_auth = [&](const std::string& url, const std::string&) {
        const auto q = query_of(url);
        const std::string typed = "http://localhost:54545/callback?code=url-code-1&state=" + q.at("state") + "\n";
        REQUIRE(::write(fds[1], typed.data(), typed.size()) == static_cast<ssize_t>(typed.size()));
    };
    const AnthropicLoginResult r2 = anthropic_browser_login(path2, opt);
    ::close(fds[0]);
    ::close(fds[1]);
    CHECK(r2.ok);
    REQUIRE(mock.seen(mock.token_requests).size() == 2);
    CHECK_EQ(json::parse(mock.seen(mock.token_requests)[1].body)->get("code").as_string(), std::string("url-code-1"));
}

TEST(anthropic_browser_login_reports_cancel_refusal_and_a_rejected_code_without_saving) {
    NoProviderKeys clean;
    Scratch home("anthropic-login-fail");
    const std::string path = home.sub("auth.json");
    MockAnthropic mock;
    REQUIRE(mock.start());
    int fds[2];
    REQUIRE(::pipe(fds) == 0);
    AnthropicLoginOptions opt;
    opt.anthropic = mock.endpoints();
    opt.input_fd = fds[0];
    opt.timeout_ms = 30000;
    const auto type_line = [&](const std::string& line) {
        const std::string typed = line + "\n";
        REQUIRE(::write(fds[1], typed.data(), typed.size()) == static_cast<ssize_t>(typed.size()));
    };

    // `cancel` gives up.
    opt.on_auth = [&](const std::string&, const std::string&) { type_line("Cancel"); };
    AnthropicLoginResult r = anthropic_browser_login(path, opt);
    CHECK(!r.ok);
    CHECK(r.cancelled);
    CHECK(!path_exists(path));
    CHECK(mock.seen(mock.token_requests).empty());

    // The error redirect of a denied sign-in ends it with the reason.
    std::thread browser;
    http::Response denied_page;
    opt.on_auth = [&](const std::string& url, const std::string&) {
        const auto q = query_of(url);
        std::string redirect = q.at("redirect_uri");
        redirect.replace(redirect.find("localhost"), 9, "127.0.0.1");
        browser = std::thread([&, redirect, state = q.at("state")] {
            denied_page = http::request("GET", redirect + "?error=access_denied&state=" + state, {}, {}, http::RequestOptions());
        });
    };
    r = anthropic_browser_login(path, opt);
    if (browser.joinable()) browser.join();
    CHECK(!r.ok);
    CHECK(!r.cancelled);
    CHECK(contains(r.error, "access_denied"));
    CHECK_EQ(denied_page.status, 400);
    CHECK(!path_exists(path));

    // Ctrl+C.
    std::atomic<bool> interrupted{false};
    opt.cancel = &interrupted;
    opt.on_auth = [&](const std::string&, const std::string&) { interrupted.store(true); };
    r = anthropic_browser_login(path, opt);
    CHECK(r.cancelled);
    opt.cancel = nullptr;

    // A code the server refuses: the reason is reported and nothing is saved.
    mock.configure([&] { mock.token_status = 400; });
    opt.on_auth = [&](const std::string& url, const std::string&) { type_line("bad-code#" + query_of(url).at("state")); };
    r = anthropic_browser_login(path, opt);
    CHECK(!r.ok);
    CHECK_EQ(r.http_status, 400);
    CHECK(contains(r.error, "Invalid code"));
    CHECK(!path_exists(path));
    mock.configure([&] { mock.token_status = 200; });

    // Nobody answers: the wait ends at the timeout.
    opt.on_auth = [](const std::string&, const std::string&) {};
    opt.timeout_ms = 300;
    r = anthropic_browser_login(path, opt);
    CHECK(!r.ok);
    CHECK(contains(r.error, "timed out"));
    ::close(fds[0]);
    ::close(fds[1]);
}

TEST(anthropic_token_is_renewed_before_it_expires_and_after_a_401) {
    NoProviderKeys clean;
    Scratch home("anthropic-refresh");
    const std::string path = home.sub("auth.json");
    MockAnthropic mock;
    REQUIRE(mock.start());
    std::string err;
    const int64_t now = wall_ms() / 1000;
    const std::vector<ag::Message> msgs = {user_msg("hi")};

    // Expired: renewed first, with the refresh grant as JSON; the rotated tokens are saved (mode 600) and used.
    REQUIRE(save_credential(path, anthropic_login("sk-ant-oat01-expired", "sk-ant-ort01-old", now - 10), &err));
    const ag::LlmClient client(anthropic_oauth_settings(mock, path));
    ag::ChatResult r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(r.error.empty());
    CHECK_EQ(r.content, std::string("Hi from Claude."));
    auto refreshes = mock.seen(mock.refresh_requests);
    REQUIRE(refreshes.size() == 1);
    CHECK(contains(refreshes[0].header("Content-Type"), "application/json"));
    auto body = json::parse(refreshes[0].body);
    REQUIRE(body.has_value());
    CHECK_EQ(body->get("grant_type").as_string(), std::string("refresh_token"));
    CHECK_EQ(body->get("client_id").as_string(), std::string("9d1c250a-e61b-44d9-88ed-5944d1962f5e"));
    CHECK_EQ(body->get("refresh_token").as_string(), std::string("sk-ant-ort01-old"));
    CHECK(mock.seen(mock.token_requests).empty());
    auto saved = load_credential(path, "anthropic");
    REQUIRE(saved.has_value());
    CHECK_EQ(saved->access_token, std::string("sk-ant-oat01-renewed-1"));
    CHECK_EQ(saved->refresh_token, std::string("sk-ant-ort01-rotated-1"));
    CHECK(saved->expires_at >= now + 28700);
    CHECK_EQ(saved->default_model, std::string("claude-sonnet-4-5"));
    CHECK_EQ(saved->account_id, std::string("me@example.com"));
    CHECK_EQ(perm_bits(path), 0600u);
    auto sent = mock.seen(mock.message_requests);
    REQUIRE(sent.size() == 1);
    CHECK_EQ(sent[0].header("Authorization"), std::string("Bearer sk-ant-oat01-renewed-1"));
    CHECK_EQ(sent[0].header("anthropic-beta"), std::string("claude-code-20250219,oauth-2025-04-20"));

    // The renewed token is used as it is the next time.
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(r.error.empty());
    CHECK_EQ(mock.seen(mock.refresh_requests).size(), size_t(1));

    // Within kAnthropicRefreshMarginSec of expiring counts as expired; ten minutes of life left does not.
    CHECK_EQ(kAnthropicRefreshMarginSec, 300);
    REQUIRE(save_credential(path, anthropic_login("sk-ant-oat01-near", "sk-ant-ort01-near", now + 200), &err));
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK_EQ(mock.seen(mock.refresh_requests).size(), size_t(2));
    REQUIRE(save_credential(path, anthropic_login("sk-ant-oat01-fresh", "sk-ant-ort01-fresh", now + 600), &err));
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK_EQ(mock.seen(mock.refresh_requests).size(), size_t(2));
    CHECK_EQ(mock.seen(mock.message_requests).back().header("Authorization"), std::string("Bearer sk-ant-oat01-fresh"));

    // A token the server rejects is renewed once and the same request is sent again.
    mock.configure([&] { mock.reject_next_messages = 1; });
    const size_t sent_before = mock.seen(mock.message_requests).size();
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(r.error.empty());
    CHECK_EQ(r.content, std::string("Hi from Claude."));
    sent = mock.seen(mock.message_requests);
    REQUIRE(sent.size() == sent_before + 2);
    CHECK_EQ(sent[sent_before].header("Authorization"), std::string("Bearer sk-ant-oat01-fresh"));
    saved = load_credential(path, "anthropic");
    REQUIRE(saved.has_value());
    CHECK(saved->access_token != "sk-ant-oat01-fresh");
    CHECK_EQ(sent[sent_before + 1].header("Authorization"), "Bearer " + saved->access_token);
    CHECK_EQ(saved->refresh_token, std::string("sk-ant-ort01-rotated-3"));
    CHECK_EQ(mock.seen(mock.refresh_requests).size(), size_t(3));
    CHECK_EQ(json::parse(mock.seen(mock.refresh_requests).back().body)->get("refresh_token").as_string(), std::string("sk-ant-ort01-fresh"));

    // When the renewed token is refused too, the error comes back instead of a loop.
    mock.configure([&] { mock.reject_next_messages = 100; });
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK_EQ(r.http_status, 401);
    CHECK_EQ(mock.seen(mock.message_requests).size(), sent_before + 4);
    mock.configure([&] { mock.reject_next_messages = 0; });

    // Another sledge process renewed first (refresh tokens are single-use): its tokens are used, not an error.
    REQUIRE(save_credential(path, anthropic_login("sk-ant-oat01-stale", "sk-ant-ort01-stale", now - 10), &err));
    mock.configure([&] {
        mock.refresh_status = 400;
        mock.on_refresh = [&] {
            std::string ignored;
            save_credential(path, anthropic_login("sk-ant-oat01-by-peer", "sk-ant-ort01-by-peer", now + 28000), &ignored);
        };
    });
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(r.error.empty());
    CHECK_EQ(mock.seen(mock.message_requests).back().header("Authorization"), std::string("Bearer sk-ant-oat01-by-peer"));
    mock.configure([&] { mock.on_refresh = nullptr; });

    // A refused renewal says how to sign in again and leaves the file alone.
    REQUIRE(save_credential(path, anthropic_login("sk-ant-oat01-dead", "sk-ant-ort01-dead", now - 10), &err));
    const std::string file_before = *read_text_file(path);
    const AnthropicLoginResult refused = refresh_anthropic_token(path, mock.endpoints());
    CHECK(!refused.ok);
    CHECK_EQ(refused.http_status, 400);
    CHECK(contains(refused.error, "sledge login anthropic"));
    CHECK_EQ(*read_text_file(path), file_before);
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(!r.error.empty());
    CHECK(contains(r.error, "sledge login anthropic"));
    mock.configure([&] { mock.refresh_status = 200; });

    // Nothing to renew with: a token that still lives is used, an expired one is an error that says what to do.
    REQUIRE(save_credential(path, anthropic_login("sk-ant-oat01-norefresh", "", now + 100), &err));
    const size_t refreshes_before = mock.seen(mock.refresh_requests).size();
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(r.error.empty());
    CHECK_EQ(mock.seen(mock.message_requests).back().header("Authorization"), std::string("Bearer sk-ant-oat01-norefresh"));
    REQUIRE(save_credential(path, anthropic_login("sk-ant-oat01-norefresh", "", now - 100), &err));
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK(contains(r.error, "no refresh token"));
    CHECK_EQ(mock.seen(mock.refresh_requests).size(), refreshes_before);

    // A setup-token saved by hand has no refresh token and is sent as it is; a 401 does not loop.
    StoredCredential setup = api_key_login("anthropic", "sk-ant-oat01-setup-token");
    setup.type = "oauth_anthropic";
    REQUIRE(save_credential(path, setup, &err));
    mock.configure([&] { mock.reject_next_messages = 100; });
    const size_t before_setup = mock.seen(mock.message_requests).size();
    r = client.chat(msgs, json::Value::array(), nullptr, nullptr);
    CHECK_EQ(r.http_status, 401);
    CHECK_EQ(mock.seen(mock.message_requests).size(), before_setup + 1);
    CHECK_EQ(mock.seen(mock.message_requests).back().header("Authorization"), std::string("Bearer sk-ant-oat01-setup-token"));
    CHECK_EQ(mock.seen(mock.refresh_requests).size(), refreshes_before);
    mock.configure([&] { mock.reject_next_messages = 0; });
    CHECK(!read_json_file(path)["anthropic"].contains("access_token"));
}

TEST(model_listing_asks_every_provider_with_its_own_credentials) {
    NoProviderKeys clean;
    Scratch home("model-listing");
    const std::string path = home.sub("auth.json");
    std::string err;

    // GitHub Copilot: the token is renewed first, the headers are the required ones, and the list is cut to the
    // chat models its model picker offers.
    MockGitHub gh;
    gh.models_body = R"({"data":[
        {"id":"gpt-4.1","name":"GPT-4.1","model_picker_enabled":true,"capabilities":{"type":"chat"},"policy":{"state":"enabled"}},
        {"id":"claude-sonnet-4","name":"Claude Sonnet 4","model_picker_enabled":true,"capabilities":{"type":"chat"}},
        {"id":"text-embedding-3-small","model_picker_enabled":true,"capabilities":{"type":"embeddings"}},
        {"id":"gpt-4o-mini-2024-07-18","model_picker_enabled":false,"capabilities":{"type":"chat"}},
        {"id":"o3-mini","model_picker_enabled":true,"capabilities":{"type":"chat"},"policy":{"state":"disabled"}}]})";
    REQUIRE(gh.start());
    forget_copilot_sessions();
    const int64_t now = wall_ms() / 1000;
    REQUIRE(save_credential(path, copilot_login("ghu_models", "old", now - 10, gh.base()), &err));
    LlmSettings copilot = provider_settings("github-copilot", path);
    copilot.github = gh.endpoints();
    ag::ModelList list = ag::fetch_provider_models(copilot);
    CHECK(list.ok);
    CHECK_EQ(list.url, gh.base() + "/models");
    REQUIRE(list.models.size() == 2);
    CHECK_EQ(list.models[0].id, std::string("claude-sonnet-4"));
    CHECK_EQ(list.models[0].name, std::string("Claude Sonnet 4"));
    CHECK_EQ(list.models[1].id, std::string("gpt-4.1"));
    const std::vector<http::Request> asked = gh.seen(gh.model_requests);
    REQUIRE(asked.size() == 1);
    CHECK_EQ(asked[0].header("Authorization"), std::string("Bearer copilot-token-1"));
    check_copilot_headers(asked[0].headers);
    CHECK_EQ(gh.exchanges(), size_t(1));
    // Not signed in: nothing is asked.
    REQUIRE(remove_credential(path, "github-copilot", &err));
    forget_copilot_sessions();
    list = ag::fetch_provider_models(copilot);
    CHECK(!list.ok);
    CHECK(contains(list.error, "not signed in to GitHub Copilot"));
    CHECK_EQ(gh.seen(gh.model_requests).size(), size_t(1));

    // The others: GET <base>/models with the key from auth.json, in the provider's own header.
    std::mutex mu;
    std::vector<http::Request> requests;
    int status = 200;
    std::string answer;
    TestServer api;
    api.server.route("GET", "/v1/models", [&](const http::Request& req, http::ResponseWriter& w) {
        int code;
        std::string body;
        {
            std::lock_guard<std::mutex> lock(mu);
            requests.push_back(req);
            code = status;
            body = answer;
        }
        w.send(code, "application/json", body);
    });
    REQUIRE(api.start());
    const std::string chat_url = api.url("/v1/chat/completions");
    for (const ProviderInfo& p : provider_catalog()) {
        if (p.auth != AuthKind::ApiKey || p.name == "anthropic" || p.name == "gemini") continue;
        REQUIRE(save_credential(path, api_key_login(p.name, "key-of-" + p.name), &err));
        {
            std::lock_guard<std::mutex> lock(mu);
            answer = R"({"data":[{"id":"zz-model"},{"id":"aa-model-of-)" + p.name + R"("},{"id":"zz-model"}]})";
        }
        LlmSettings s = provider_settings(p.name, path);
        s.api_url = chat_url;  // the provider's key and format, a local server instead of its host
        const ag::ModelList l = ag::fetch_provider_models(s);
        if (!l.ok || l.models.size() != 2 || l.models[0].id != "aa-model-of-" + p.name || l.models[1].id != "zz-model") {
            sledge_test::report(__FILE__, __LINE__, "models of " + p.name + ": " + l.error);
        }
        CHECK_EQ(l.url, api.url("/v1/models"));
        std::lock_guard<std::mutex> lock(mu);
        CHECK_EQ(requests.back().header("Authorization"), "Bearer key-of-" + p.name);
    }
    {
        // Anthropic: x-api-key and a version header; Gemini: the "models/" prefix is dropped.
        REQUIRE(save_credential(path, api_key_login("anthropic", "sk-ant-list"), &err));
        {
            std::lock_guard<std::mutex> lock(mu);
            answer = R"({"data":[{"id":"claude-sonnet-4-5","display_name":"Claude Sonnet 4.5","type":"model"}]})";
        }
        LlmSettings claude = provider_settings("anthropic", path);
        claude.api_url = api.url("/v1/messages");
        const ag::ModelList l = ag::fetch_provider_models(claude);
        REQUIRE(l.ok);
        REQUIRE(l.models.size() == 1);
        CHECK_EQ(l.models[0].id, std::string("claude-sonnet-4-5"));
        CHECK_EQ(l.models[0].name, std::string("Claude Sonnet 4.5"));
        {
            std::lock_guard<std::mutex> lock(mu);
            CHECK_EQ(requests.back().header("x-api-key"), std::string("sk-ant-list"));
            CHECK_EQ(requests.back().header("anthropic-version"), std::string("2023-06-01"));
            CHECK(requests.back().header("Authorization").empty());
            CHECK_EQ(requests.back().query, std::string("limit=1000"));
        }
        REQUIRE(save_credential(path, api_key_login("gemini", "g-key"), &err));
        {
            std::lock_guard<std::mutex> lock(mu);
            answer = R"({"data":[{"id":"models/gemini-2.5-pro"},{"id":"models/gemini-2.5-flash"}]})";
        }
        LlmSettings gemini = provider_settings("gemini", path);
        gemini.api_url = chat_url;
        const ag::ModelList g = ag::fetch_provider_models(gemini);
        REQUIRE(g.ok);
        REQUIRE(g.models.size() == 2);
        CHECK_EQ(g.models[0].id, std::string("gemini-2.5-flash"));
        CHECK_EQ(g.models[1].id, std::string("gemini-2.5-pro"));
    }
    {
        // Local servers need no key and answer in their own shapes (Ollama: {"models":[{"name":...}]}).
        std::lock_guard<std::mutex> lock(mu);
        answer = R"({"models":[{"name":"llama3.2:latest","model":"llama3.2:latest"},{"name":"qwen3:8b","model":"qwen3:8b"}]})";
    }
    for (const char* name : {"ollama", "local"}) {
        LlmSettings s = provider_settings(name);
        s.api_url = chat_url;
        const ag::ModelList l = ag::fetch_provider_models(s);
        REQUIRE(l.ok);
        REQUIRE(l.models.size() == 2);
        CHECK_EQ(l.models[0].id, std::string("llama3.2:latest"));
        CHECK_EQ(l.models[1].id, std::string("qwen3:8b"));
        std::lock_guard<std::mutex> lock(mu);
        CHECK(requests.back().header("Authorization").empty());
    }

    // Together answers a bare array.
    {
        std::lock_guard<std::mutex> lock(mu);
        answer = R"([{"id":"meta-llama/Llama-3.3-70B-Instruct-Turbo","type":"chat"},{"id":"Qwen/Qwen2.5-Coder-32B-Instruct"}])";
    }
    LlmSettings together = provider_settings("together", path);
    together.api_url = chat_url;
    list = ag::fetch_provider_models(together);
    REQUIRE(list.ok);
    CHECK_EQ(list.models.size(), size_t(2));

    // Failures: a refused key, no key for a provider that wants one, nothing listening, no endpoint at all.
    {
        std::lock_guard<std::mutex> lock(mu);
        status = 401;
        answer = R"({"error":{"message":"Incorrect API key provided","type":"invalid_request_error"}})";
    }
    list = ag::fetch_provider_models(together);
    CHECK(!list.ok);
    CHECK(contains(list.error, "Incorrect API key"));
    LlmSettings keyless = provider_settings("groq");
    keyless.api_url = chat_url;
    list = ag::fetch_provider_models(keyless);
    CHECK(!list.ok);
    CHECK(contains(list.error, "sledge login groq"));
    LlmSettings down = provider_settings("local");
    down.api_url = "http://127.0.0.1:1/v1/chat/completions";
    list = ag::fetch_provider_models(down);
    CHECK(!list.ok);
    CHECK(contains(list.error, "Is the local model server running?"));
    list = ag::fetch_provider_models(provider_settings("custom"));
    CHECK(!list.ok);
    CHECK(contains(list.error, "no endpoint configured for custom"));
    {
        std::lock_guard<std::mutex> lock(mu);
        status = 200;
        answer = "not json at all";
    }
    list = ag::fetch_provider_models(together);
    CHECK(!list.ok);
    CHECK(contains(list.error, "unexpected answer"));
}

TEST(model_list_parsing_and_models_urls) {
    const auto parse = [](const char* text, const char* provider) {
        return ag::parse_model_list(*json::parse(text), provider);
    };
    const auto ids = [](const std::vector<ag::ModelInfo>& models) {
        std::vector<std::string> out;
        for (const ag::ModelInfo& m : models) out.push_back(m.id);
        return join(out, ",");
    };
    CHECK_EQ(ids(parse(R"({"data":[{"id":"b"},{"id":"a"},{"id":"b"},{"id":""},{"nothing":1}]})", "openai")), std::string("a,b"));
    CHECK_EQ(ids(parse(R"({"models":[{"model":"llama3.2:latest"},{"name":"qwen3:8b"}]})", "ollama")), std::string("llama3.2:latest,qwen3:8b"));
    CHECK_EQ(ids(parse(R"(["z","y"])", "together")), std::string("y,z"));
    CHECK_EQ(ids(parse(R"({"data":[{"id":"models/gemini-2.5-pro"}]})", "gemini")), std::string("gemini-2.5-pro"));
    CHECK_EQ(ids(parse(R"({"data":[{"id":"models/x"}]})", "openai")), std::string("models/x"));  // only Gemini's prefix goes
    CHECK_EQ(ids(parse(R"({"unexpected":true})", "openai")), std::string());
    // Copilot: a list that marks nothing for the model picker falls back to all the chat models.
    CHECK_EQ(ids(parse(R"({"data":[{"id":"m1","model_picker_enabled":false},{"id":"emb","capabilities":{"type":"embeddings"}},{"id":"m2","model_picker_enabled":false}]})",
                       "github-copilot")),
             std::string("m1,m2"));
    const auto named = parse(R"({"data":[{"id":"claude-sonnet-4-5","display_name":"Claude Sonnet 4.5"},{"id":"same","name":"same"}]})", "anthropic");
    REQUIRE(named.size() == 2);
    CHECK_EQ(named[0].name, std::string("Claude Sonnet 4.5"));
    CHECK(named[1].name.empty());  // no display name that differs from the id

    // The models endpoint of a chat endpoint.
    const std::pair<const char*, const char*> urls[] = {
        {"https://api.openai.com/v1/chat/completions", "https://api.openai.com/v1/models"},
        {"https://api.anthropic.com/v1/messages", "https://api.anthropic.com/v1/models"},
        {"https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "https://generativelanguage.googleapis.com/v1beta/openai/models"},
        {"https://api.githubcopilot.com/chat/completions", "https://api.githubcopilot.com/models"},
        {"https://api.z.ai/api/paas/v4/chat/completions", "https://api.z.ai/api/paas/v4/models"},
        {"http://127.0.0.1:11434/v1/chat/completions/", "http://127.0.0.1:11434/v1/models"},
        {"http://127.0.0.1:8080/custom/path", "http://127.0.0.1:8080/v1/models"},
    };
    for (const auto& [chat, models] : urls) CHECK_EQ(ag::models_url(chat), std::string(models));
}

// ---- auth.json: the credentials file is private to every file tool ---------------------------------------------------------

namespace {

constexpr const char* kDummyGithubToken = "ghu_dummy-9876543210-do-not-leak";
constexpr const char* kDummyCopilotToken = "tid=dummy-copilot-token-do-not-leak";

bool leaks(const std::string& text) {
    return contains(text, kDummyKey) || contains(text, kDummyGithubToken) || contains(text, kDummyCopilotToken);
}

// A credentials file holding dummy secrets (an API key and a Copilot sign-in), and a workspace that treats it as private.
struct AuthRig {
    Scratch dir;
    std::string path;
    explicit AuthRig(const std::string& tag) : dir("authguard-" + tag) {
        path = dir.sub("auth.json");
        std::string err;
        save_credential(path, api_key_login("openai", kDummyKey, "gpt-5"), &err);
        save_credential(path, copilot_login(kDummyGithubToken, kDummyCopilotToken, 4102444800, ""), &err);
    }
    tools::Workspace workspace(const std::string& root) const { return tools::Workspace(root, false, {path}); }
};

}  // namespace

TEST(auth_file_is_off_limits_to_read_grep_write_and_edit) {
    AuthRig auth("tools");
    Scratch ws("authguard-tools-ws");
    ws.write("notes.txt", "dummy-0123456789 is only a note\n");
    fs::create_symlink(auth.path, fs::path(ws.str()) / "link.json");
    fs::create_hard_link(auth.path, fs::path(ws.str()) / "hard.json");
    const tools::Workspace open(ws.str());
    const tools::Workspace guard = auth.workspace(ws.str());
    const std::string original = read_text_file(auth.path).value_or(std::string());
    REQUIRE(!original.empty());
    const std::vector<std::string> routes = {"link.json", "hard.json", "./hard.json", auth.path};

    // Without the guard every route hands the secrets over: that is the leak it closes.
    for (const std::string& p : routes) CHECK(leaks(open.read_file(p, 1, 100).dump()));
    CHECK(contains(open.grep_files("dummy-", ".", "", false, 50).dump(), "hard.json"));

    // With it none does, and the answer says why.
    for (const std::string& p : routes) {
        const json::Value r = guard.read_file(p, 1, 100);
        CHECK(r.contains("error"));
        CHECK(contains(r["error"].as_string(), "config file"));
        CHECK(!r.contains("content"));
        CHECK(!leaks(r.dump()));
        CHECK(guard.is_private(p.front() == '/' ? p : ws.sub(p)));
    }
    CHECK(!guard.is_private(ws.sub("notes.txt")));
    CHECK(!guard.read_file("notes.txt", 1, 100).contains("error"));

    // Searches skip it, say so, and still find the ordinary file; asking for it by name is refused.
    const json::Value g = guard.grep_files("dummy-", ".", "", false, 50);
    CHECK_EQ(g["matches"].size(), size_t(1));
    CHECK(g["matches"][0].as_string().rfind("notes.txt:1:", 0) == 0);
    CHECK(contains(g["note"].as_string(), "config file"));
    CHECK(!leaks(g.dump()));
    CHECK(guard.grep_files("dummy-", "link.json", "", false, 50).contains("error"));
    CHECK(guard.grep_files("dummy-", auth.path, "", false, 50).contains("error"));

    // No writes or edits through any of the names, and nothing is created where it is expected to appear.
    CHECK(guard.write_file("hard.json", "{}").contains("error"));
    CHECK(guard.write_file("link.json", "{}").contains("error"));
    CHECK(guard.edit_file("hard.json", kDummyKey, "x", false).contains("error"));
    CHECK(guard.edit_file("link.json", kDummyKey, "x", true).contains("error"));
    const tools::Workspace unrestricted(ws.str(), true, {auth.path});
    CHECK(unrestricted.write_file(auth.path, "{}").contains("error"));
    const std::string later = ws.sub("later/auth.json");
    const tools::Workspace future(ws.str(), false, {auth.path, later});
    CHECK(future.write_file("later/auth.json", "{}").contains("error"));
    CHECK(!fs::exists(later));
    CHECK_EQ(read_text_file(auth.path).value_or(std::string()), original);

    // The same through the tool registry, which is what the model calls.
    const tools::ToolRegistry reg = tools::build_default_registry();
    DeviceShell shell;
    tools::ToolEnv env{shell, guard, nullptr, nullptr};
    for (const char* name : {"link.json", "hard.json"}) {
        const tools::ToolResult t = reg.call("read_file", json::obj({{"path", name}}), env);
        CHECK(!t.ok);
        CHECK(!leaks(t.data.dump()));
    }
    const tools::ToolResult searched = reg.call("grep_files", json::obj({{"pattern", "do-not-leak"}}), env);
    CHECK(!leaks(searched.data.dump()));
    CHECK(!contains(searched.data.dump(), "hard.json:"));
    CHECK(!reg.call("write_file", json::obj({{"path", "hard.json"}, {"content", "{}"}}), env).ok);
    CHECK_EQ(read_text_file(auth.path).value_or(std::string()), original);
}

TEST(git_diff_leaves_out_the_credentials_file) {
    if (which("git").empty()) return;
    AuthRig auth("git");
    Scratch root("authguard-git");
    const ScopedEnv ceiling("GIT_CEILING_DIRECTORIES", fs::path(root.str()).parent_path().string());
    const auto git = [&](std::vector<std::string> args) {
        std::vector<std::string> argv = {"git", "-C", root.str(), "-c", "user.name=Test", "-c", "user.email=test@example.com",
                                         "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main"};
        argv.insert(argv.end(), args.begin(), args.end());
        proc::Options o;
        o.timeout_ms = 20000;
        return proc::run(argv, o).ok();
    };
    REQUIRE(git({"init", "-q"}));
    root.write("a.txt", "old\n");
    fs::create_hard_link(auth.path, fs::path(root.str()) / "creds.json");
    fs::create_symlink(auth.path, fs::path(root.str()) / "sym.json");
    REQUIRE(git({"add", "."}));
    REQUIRE(git({"commit", "-q", "-m", "initial"}));

    // The file changes in place (the hard link follows), as does an ordinary file.
    std::ofstream(auth.path, std::ios::binary | std::ios::trunc) << R"({"openai":{"api_key":"sk-dummy-CHANGED-key"}})" << "\n";
    root.write("a.txt", "new\n");

    const tools::Workspace plain(root.str());
    tools::GitDiffOptions opt;
    CHECK(contains(tools::git_diff(plain, opt)["diff"].as_string(), "sk-dummy-CHANGED-key"));  // the leak the guard closes

    const tools::Workspace ws = auth.workspace(root.str());
    const auto check = [&](const tools::GitDiffOptions& o, bool expect_a) {
        const json::Value d = tools::git_diff(ws, o);
        CHECK(!d.contains("error"));
        const std::string text = d.dump();
        CHECK(!contains(text, "sk-dummy"));
        CHECK(!contains(text, "CHANGED"));
        CHECK(!contains(text, "creds.json"));
        CHECK(!contains(text, "sym.json"));
        if (expect_a) CHECK(contains(d["diff"].as_string(), "+new"));
        CHECK(contains(d["note"].as_string(), "config"));
    };
    check(opt, true);
    opt.path = ".";
    check(opt, true);
    opt.stat = true;
    check(opt, false);
    CHECK(contains(tools::git_diff(ws, opt)["diff"].as_string(), "a.txt"));
    opt.stat = false;
    opt.path = "";
    opt.revision = "HEAD";
    check(opt, true);
    REQUIRE(git({"add", "."}));
    opt.revision = "";
    opt.staged = true;
    check(opt, true);
    opt.path = "creds.json";  // asking for it by name is refused outright
    CHECK(tools::git_diff(ws, opt).contains("error"));

    // With nothing but the credentials changed the diff is empty.
    REQUIRE(git({"commit", "-q", "-m", "second"}));
    std::ofstream(auth.path, std::ios::binary | std::ios::trunc) << R"({"openai":{"api_key":"sk-dummy-AGAIN"}})" << "\n";
    const json::Value only = tools::git_diff(ws, tools::GitDiffOptions{});
    CHECK(only["empty"].as_bool());
    CHECK(!contains(only.dump(), "sk-dummy"));
}

TEST(project_context_skips_links_to_the_credentials_file) {
    AuthRig auth("ctx");
    Scratch ws("authguard-ctx-ws"), home("authguard-ctx-home");
    const tools::Workspace guard = auth.workspace(ws.str());
    fs::create_symlink(auth.path, fs::path(ws.str()) / "AGENTS.md");
    fs::create_hard_link(auth.path, fs::path(ws.str()) / "SLEDGE.md");
    fs::create_directories(fs::path(home.str()) / ".sledge");
    fs::create_symlink(auth.path, fs::path(home.str()) / ".sledge" / "AGENTS.md");

    // Without the guard the secrets would go straight into the system prompt.
    const ag::ProjectContext open = ag::load_project_context(ws.str(), home.str());
    REQUIRE(open.files.size() >= 1);
    CHECK(leaks(open.files[0].text));

    const ag::ProjectContext ctx = ag::load_project_context(ws.str(), home.str(), &guard);
    CHECK(ctx.files.empty());
    CHECK(!leaks(ag::build_system_prompt(ag::PromptContext{"dev", "user", ws.str(), "", ctx, {}})));

    // An ordinary instructions file next to them still loads, and the agent builds its prompt the same way.
    home.write(".sledge/SLEDGE.md", "Be brief.\n");
    const ag::ProjectContext mixed = ag::load_project_context(ws.str(), home.str(), &guard);
    REQUIRE(mixed.files.size() == 1);
    CHECK_EQ(mixed.files[0].text, std::string("Be brief."));
    const ScopedEnv h("HOME", home.str());
    AgentRig rig(ws.str());
    rig.workspace = auth.workspace(ws.str());
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    CHECK(!leaks(agent.system_prompt()));
    CHECK(contains(agent.system_prompt(), "Be brief."));
}

TEST(credentials_file_is_never_loaded_as_a_skill_prompt_extension_package_session_or_lesson) {
    AuthRig auth("loaders");
    Scratch ws("authguard-load-ws"), home("authguard-load-home"), src("authguard-load-src"), pkg_home("authguard-load-pkg"),
        sessions("authguard-load-sessions");
    const tools::Workspace guard = auth.workspace(ws.str());
    const fs::path wsp = ws.str();
    const fs::path hp = home.str();
    const std::string original = read_text_file(auth.path).value_or(std::string());

    // Skills and prompt templates.
    fs::create_directories(wsp / ".sledge/skills/linked");
    fs::create_symlink(auth.path, wsp / ".sledge/skills/linked/SKILL.md");
    fs::create_directories(hp / ".sledge/skills/hard");
    fs::create_hard_link(auth.path, hp / ".sledge/skills/hard/SKILL.md");
    fs::create_directories(wsp / ".sledge/prompts");
    fs::create_symlink(auth.path, wsp / ".sledge/prompts/leak.md");
    fs::create_directories(hp / ".sledge/prompts");
    fs::create_hard_link(auth.path, hp / ".sledge/prompts/leak2.md");
    CHECK_EQ(tools::discover_skills(ws.str(), home.str(), nullptr).size(), size_t(2));
    CHECK(tools::discover_skills(ws.str(), home.str(), &guard).empty());
    CHECK_EQ(tools::discover_prompts(ws.str(), home.str(), nullptr).size(), size_t(2));
    CHECK(tools::discover_prompts(ws.str(), home.str(), &guard).empty());

    // Lessons: a lessons.md that is the credentials file is not read, not extended and not copied from.
    fs::create_hard_link(auth.path, wsp / ".sledge/lessons.md");
    fs::create_symlink(auth.path, hp / ".sledge/lessons.md");
    std::string open_text;
    for (const tools::LessonSection& s : tools::load_lessons(ws.str(), home.str(), nullptr).sections) open_text += s.text;
    CHECK(leaks(open_text));
    CHECK(tools::load_lessons(ws.str(), home.str(), &guard).empty());
    CHECK(tools::list_lessons(guard, home.str(), "all", 50)["lessons"].as_array().empty());
    for (const bool global : {false, true}) {
        tools::LessonRequest req;
        req.lesson = "Never keep tokens in lessons";
        req.global = global;
        const json::Value saved = tools::save_lesson(guard, home.str(), req);
        CHECK(saved.contains("error"));
        CHECK(!leaks(saved.dump()));
    }
    // ... and neither are the skills it could be written through.
    for (const bool global : {false, true}) {
        for (const char* action : {"update", "delete"}) {
            tools::SkillRequest req;
            req.action = action;
            req.name = global ? "hard" : "linked";
            req.description = "x";
            req.content = "x";
            req.global = global;
            const json::Value done = tools::manage_skill(guard, home.str(), req);
            CHECK(done.contains("error"));
            CHECK(!leaks(done.dump()));
        }
    }
    CHECK_EQ(read_text_file(auth.path).value_or(std::string()), original);

    // Extensions: the manifest or the program is the credentials file.
    const fs::path ext_root = wsp / ".sledge/extensions";
    fs::create_directories(ext_root / "link_manifest");
    fs::create_symlink(auth.path, ext_root / "link_manifest/extension.json");
    fs::create_directories(ext_root / "hard_manifest");
    fs::create_hard_link(auth.path, ext_root / "hard_manifest/extension.json");
    write_extension(ws, ".sledge/extensions/hard_exe", simple_manifest("hard_exe", "t_hard"), "");
    fs::remove(ext_root / "hard_exe/run.sh");
    fs::create_hard_link(auth.path, ext_root / "hard_exe/run.sh");
    fs::permissions(ext_root / "hard_exe/run.sh", fs::perms::owner_all);  // the file is a scratch copy here
    const tools::ExtensionSet set = tools::discover_extensions(ws.str(), home.str(), &guard);
    CHECK(set.extensions.empty());
    std::string warnings;
    for (const std::string& w : set.warnings) warnings += w + "\n";
    CHECK(contains(warnings, "link_manifest/extension.json: ignored: it is Sledge's private config file"));
    CHECK(contains(warnings, "hard_manifest/extension.json: ignored: it is Sledge's private config file"));
    CHECK(contains(warnings, "executable './run.sh' is Sledge's private config file"));
    CHECK(!leaks(warnings));

    // Packages: nothing of it is copied into an installed package.
    src.write("skills/fine/SKILL.md", "---\nname: fine\ndescription: ordinary\n---\nbody\n");
    fs::create_directories(fs::path(src.str()) / "skills/hard");
    fs::create_hard_link(auth.path, fs::path(src.str()) / "skills/hard/SKILL.md");
    fs::create_directories(fs::path(src.str()) / "prompts");
    fs::create_hard_link(auth.path, fs::path(src.str()) / "prompts/leak.md");
    tools::InstallOptions options;
    options.name = "guarded";
    const tools::PackageInstall installed = tools::install_package(pkg_home.str(), src.str(), options, &guard);
    REQUIRE(installed.ok);
    size_t copies = 0;
    std::error_code ec;
    for (const fs::directory_entry& e : fs::recursive_directory_iterator(installed.package.dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        if (leaks(read_text_file(e.path().string()).value_or(std::string()))) ++copies;
    }
    CHECK_EQ(copies, size_t(0));
    std::string skipped;
    for (const std::string& s : installed.skipped) skipped += s + "\n";
    CHECK(contains(skipped, "skills/hard/SKILL.md (Sledge's private config file)"));
    CHECK(contains(skipped, "prompts/leak.md (Sledge's private config file)"));
    CHECK_EQ(join(installed.package.skills, ","), std::string("fine"));

    // Sessions: it is not listed, resumed or branched from.
    const std::string dir = sessions.sub("s");
    const std::string real_id = "20261222-100000-aaaa";
    REQUIRE(!write_session(dir, real_id, sample_conversation()).empty());
    const std::string link = dir + "/20261222-100100-link.jsonl";
    const std::string hard = dir + "/20261222-100200-hard.jsonl";
    fs::create_symlink(auth.path, link);
    fs::create_hard_link(auth.path, hard);
    const std::vector<ag::SessionSummary> shown = ag::list_sessions(dir, &guard);
    REQUIRE(shown.size() == 1);
    CHECK_EQ(shown[0].id, real_id);
    std::string err;
    for (const std::string& parent : {link, hard, auth.path}) {
        CHECK(!ag::fork_session(dir, parent, make_meta("20261222-110000-zzzz"), 0, &err, &guard).has_value());
        CHECK(contains(err, "private config file"));
    }
    AgentRig rig(ws.str());
    rig.workspace = guard;
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    agent.enable_sessions(dir);
    for (const std::string& path : {link, hard, auth.path}) {
        CHECK(!agent.resume(path, &err));
        CHECK(contains(err, "private config file"));
    }
    CHECK(agent.history().empty());
    CHECK_EQ(list_directory(dir).size(), size_t(3));
    CHECK_EQ(read_text_file(auth.path).value_or(std::string()), original);
}

// ---- the binary: sledge login, logout, providers and models, and the same commands inside sledge chat ----------------------

namespace {

// The words of the `sledge providers` row of `name` (the active marker dropped), or none.
std::vector<std::string> provider_row(const std::string& out, const std::string& name) {
    for (const std::string_view line : split_lines(out)) {
        std::vector<std::string> words;
        for (const std::string_view w : split_ws(line)) words.emplace_back(w);
        if (!words.empty() && words[0] == "*") words.erase(words.begin());
        if (words.size() >= 3 && words[0] == name) return words;
    }
    return {};
}

std::string provider_auth(const std::string& out, const std::string& name) {
    const std::vector<std::string> row = provider_row(out, name);
    return row.size() >= 3 ? row[1] : std::string("<missing>");
}

// Where the binary looks for logins when HOME is `home` and nothing else says otherwise.
std::string home_auth_path(const Scratch& home) { return home.sub(".config/sledge/auth.json"); }

}  // namespace

TEST(cli_providers_lists_the_18_providers_with_their_auth_status) {
    if (cli_binary().empty()) return;
    Scratch home("cli-providers-home"), ws("cli-providers-ws");
    CliEnv env(home.str());
    const std::string auth = home_auth_path(home);
    std::string err;
    REQUIRE(save_credential(auth, api_key_login("openai", "sk-secret-1", "gpt-5"), &err));
    REQUIRE(save_credential(auth, copilot_login("ghu_secret_1", "tid=secret-1", 4102444800, "https://api.individual.githubcopilot.com"), &err));
    REQUIRE(save_credential(auth, api_key_login("custom", "ck-secret-1", "", "https://llm.example.com/v1"), &err));
    const ScopedEnv groq("GROQ_API_KEY", "gsk-secret-env");

    proc::Result r = run_sledge({"--workspace", ws.str(), "providers"});
    CHECK(r.ok());
    for (const ProviderInfo& p : provider_catalog()) CHECK(!provider_row(r.out, p.name).empty());  // one row each
    CHECK_EQ(provider_auth(r.out, "local"), std::string("none"));
    CHECK_EQ(provider_auth(r.out, "ollama"), std::string("none"));
    CHECK_EQ(provider_auth(r.out, "github-copilot"), std::string("oauth"));
    CHECK_EQ(provider_auth(r.out, "openai"), std::string("api_key"));
    CHECK_EQ(provider_auth(r.out, "groq"), std::string("env"));
    CHECK_EQ(provider_auth(r.out, "custom"), std::string("api_key"));
    CHECK_EQ(provider_auth(r.out, "anthropic"), std::string("none"));
    CHECK_EQ(provider_row(r.out, "github-copilot")[2], std::string("https://api.individual.githubcopilot.com/chat/completions"));
    CHECK_EQ(provider_row(r.out, "custom")[2], std::string("https://llm.example.com/v1/chat/completions"));
    CHECK_EQ(provider_row(r.out, "xai")[2], std::string("https://api.x.ai/v1/chat/completions"));
    CHECK(contains(r.out, "* local"));  // the active provider
    CHECK(contains(r.out, "model gpt-5"));  // the model saved with the login
    CHECK(contains(r.out, "env ZAI_API_KEY"));
    CHECK(contains(r.out, home_auth_path(home)));
    for (const char* secret : {"sk-secret-1", "ghu_secret_1", "tid=secret-1", "ck-secret-1", "gsk-secret-env"}) {
        CHECK(!contains(r.out, secret));
        CHECK(!contains(r.err, secret));
    }

    r = run_sledge({"--workspace", ws.str(), "--provider", "gpt", "providers", "--json"});
    CHECK(r.ok());
    const auto j = json::parse(r.out);
    REQUIRE(j.has_value());
    CHECK_EQ((*j)["active"].as_string(), std::string("openai"));
    CHECK_EQ((*j)["auth_file"].as_string(), auth);
    REQUIRE((*j)["providers"].size() == 18);
    for (size_t i = 0; i < 18; ++i) CHECK_EQ((*j)["providers"][i]["name"].as_string(), provider_catalog()[i].name);
    CHECK((*j)["providers"][4]["active"].as_bool());
    CHECK((*j)["providers"][4]["logged_in"].as_bool());
    CHECK_EQ((*j)["providers"][4]["auth"].as_string(), std::string("api_key"));
    CHECK_EQ((*j)["providers"][0]["aliases"].size(), size_t(5));
    CHECK((*j)["providers"][10]["env_set"].as_bool());  // groq
    CHECK(!contains(r.out, "sk-secret-1"));

    r = run_sledge({"--workspace", ws.str(), "providers", "extra"});
    CHECK_EQ(r.exit_code, 2);
}

TEST(cli_login_saves_keys_privately_and_logout_removes_them) {
    if (cli_binary().empty()) return;
    Scratch home("cli-login-home"), ws("cli-login-ws");
    CliEnv env(home.str());
    const std::string auth = home_auth_path(home);

    // An API key is read without echo, then an optional default model; both go into auth.json.
    proc::Result r = run_sledge({"--workspace", ws.str(), "login", "openai"}, "sk-cli-secret\ngpt-5\n");
    CHECK(r.ok());
    CHECK(contains(r.out, "API key for OpenAI, input hidden:"));
    CHECK(contains(r.out, "Default model (Enter keeps gpt-5-mini):"));
    CHECK(contains(r.out, "Saved the OpenAI key"));
    CHECK(contains(r.out, "sledge --provider openai chat"));
    CHECK(!contains(r.out, "sk-cli-secret"));
    CHECK(!contains(r.err, "sk-cli-secret"));
    CHECK_EQ(perm_bits(auth), 0600u);
    CHECK_EQ(perm_bits(parent_path(auth)), 0700u);
    auto stored = load_credential(auth, "openai");
    REQUIRE(stored.has_value());
    CHECK(!stored->oauth());
    CHECK_EQ(stored->api_key, std::string("sk-cli-secret"));
    CHECK_EQ(stored->default_model, std::string("gpt-5"));
    CHECK_EQ(read_json_file(auth)["openai"]["type"].as_string(), std::string("api_key"));

    // Any spelling of the provider works; Enter at the model question keeps the saved one.
    r = run_sledge({"--workspace", ws.str(), "login", "gpt"}, "sk-cli-rotated\n\n");
    CHECK(r.ok());
    stored = load_credential(auth, "openai");
    REQUIRE(stored.has_value());
    CHECK_EQ(stored->api_key, std::string("sk-cli-rotated"));
    CHECK_EQ(stored->default_model, std::string("gpt-5"));
    CHECK_EQ(load_credentials(auth).size(), size_t(1));  // replaced, not added

    // Anthropic takes an API key or a Claude Pro/Max setup-token; the prompt says so and the token's type is saved.
    r = run_sledge({"--workspace", ws.str(), "login", "anthropic"}, "sk-ant-oat01-cli-token\n\n");
    CHECK(r.ok());
    CHECK(contains(r.out, "sk-ant-api... key, or a Claude Pro/Max sk-ant-oat... setup-token"));
    CHECK(contains(r.out, "Saved the Anthropic (Claude) setup-token"));
    CHECK(!contains(r.out, "sk-ant-oat01-cli-token"));
    CHECK_EQ(read_json_file(auth)["anthropic"]["type"].as_string(), std::string("oauth_anthropic"));
    CHECK_EQ(load_credential(auth, "anthropic")->api_key, std::string("sk-ant-oat01-cli-token"));
    r = run_sledge({"--workspace", ws.str(), "login", "claude"}, "sk-ant-api03-cli-key\n\n");
    CHECK(r.ok());
    CHECK(contains(r.out, "Saved the Anthropic (Claude) key"));
    CHECK_EQ(read_json_file(auth)["anthropic"]["type"].as_string(), std::string("api_key"));
    std::string remove_error;
    CHECK(remove_credential(auth, "anthropic", &remove_error));

    // --model answers the model question up front.
    r = run_sledge({"--workspace", ws.str(), "--model", "llama-3.1-8b-instant", "login", "groq"}, "gsk-cli-1\n");
    CHECK(r.ok());
    CHECK(!contains(r.out, "Default model"));
    CHECK_EQ(load_credential(auth, "groq")->default_model, std::string("llama-3.1-8b-instant"));

    // A custom endpoint: its URL (here by flag) and key are saved together.
    r = run_sledge({"--workspace", ws.str(), "--api-url", "http://127.0.0.1:9/v1", "--model", "my-model", "login", "custom"}, "ck-cli-1\n");
    CHECK(r.ok());
    stored = load_credential(auth, "custom");
    REQUIRE(stored.has_value());
    CHECK_EQ(stored->api_url, std::string("http://127.0.0.1:9/v1"));
    CHECK_EQ(stored->api_key, std::string("ck-cli-1"));
    CHECK_EQ(stored->default_model, std::string("my-model"));
    r = run_sledge({"--workspace", ws.str(), "login", "custom"}, "not-a-url\nkey\n");  // asked for, and refused
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "custom needs a base URL"));
    CHECK_EQ(load_credential(auth, "custom")->api_url, std::string("http://127.0.0.1:9/v1"));

    // What is refused leaves the file alone.
    const std::string before = read_text_file(auth).value_or(std::string());
    r = run_sledge({"--workspace", ws.str(), "login", "openai"}, "bad key\n");
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "no spaces"));
    r = run_sledge({"--workspace", ws.str(), "login", "xai"}, "\n");
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "no key entered"));
    r = run_sledge({"--workspace", ws.str(), "login", "xai"}, "");  // end of input
    CHECK_EQ(r.exit_code, 1);
    r = run_sledge({"--workspace", ws.str(), "login", "nosuchprovider"});
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "unknown provider 'nosuchprovider'"));
    r = run_sledge({"--workspace", ws.str(), "login", "openai", "groq"});
    CHECK_EQ(r.exit_code, 2);
    CHECK_EQ(read_text_file(auth).value_or(std::string()), before);

    // Local servers have nothing to sign in to.
    r = run_sledge({"--workspace", ws.str(), "login", "ollama"});
    CHECK(r.ok());
    CHECK(contains(r.out, "needs no sign-in"));
    CHECK(!load_credential(auth, "ollama").has_value());

    // The menu: numbered, with the logins marked; a number or a name picks one; an empty answer cancels.
    r = run_sledge({"--workspace", ws.str(), "login"}, "mistral\nm-key-menu\n\n");
    CHECK(r.ok());
    CHECK(contains(r.out, "Sign in to a provider"));
    CHECK(contains(r.out, "  1) local"));
    CHECK(contains(r.out, "  3) github-copilot"));
    CHECK(contains(r.out, " 18) custom"));
    CHECK(contains(r.out, "OpenAI  [logged in]"));
    CHECK(contains(r.out, "Local server (Fenrir, llama.cpp)  [no sign-in needed]"));
    CHECK_EQ(load_credential(auth, "mistral")->api_key, std::string("m-key-menu"));
    r = run_sledge({"--workspace", ws.str(), "login"}, "2\n");
    CHECK(r.ok());
    CHECK(contains(r.out, "Ollama runs on this device"));
    r = run_sledge({"--workspace", ws.str(), "login"}, "99\n");
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "there is no provider number 99"));
    r = run_sledge({"--workspace", ws.str(), "login"}, "\n");
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "cancelled"));

    // sledge logout: any spelling; the others stay; a variable that is still set is mentioned.
    r = run_sledge({"--workspace", ws.str(), "logout", "gpt"});
    CHECK(r.ok());
    CHECK(contains(r.out, "signed out of openai"));
    CHECK(!load_credential(auth, "openai").has_value());
    CHECK(load_credential(auth, "groq").has_value());
    CHECK(load_credential(auth, "custom").has_value());
    r = run_sledge({"--workspace", ws.str(), "logout", "openai"});
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "no saved login for openai"));
    r = run_sledge({"--workspace", ws.str(), "logout", "nosuchprovider"});
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "unknown provider"));
    {
        const ScopedEnv groq("GROQ_API_KEY", "gsk-env");
        r = run_sledge({"--workspace", ws.str(), "logout", "groq"});
        CHECK(r.ok());
        CHECK(contains(r.out, "$GROQ_API_KEY is still set and keeps working"));
    }
    r = run_sledge({"--workspace", ws.str(), "logout"}, "1\n");  // the menu lists what is saved
    CHECK(r.ok());
    CHECK(contains(r.out, "Sign out of a provider"));
    CHECK_EQ(load_credentials(auth).size(), size_t(1));
    r = run_sledge({"--workspace", ws.str(), "logout"}, "1\n");
    CHECK(r.ok());
    CHECK(load_credentials(auth).empty());
    r = run_sledge({"--workspace", ws.str(), "logout"});
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "no saved logins"));
    r = run_sledge({"--workspace", ws.str(), "logout", "a", "b"});
    CHECK_EQ(r.exit_code, 2);
}

TEST(cli_models_lists_what_the_provider_offers) {
    if (cli_binary().empty()) return;
    Scratch home("cli-models-home"), ws("cli-models-ws");
    CliEnv env(home.str());
    const std::string auth = home_auth_path(home);
    std::string err;
    std::mutex mu;
    std::vector<http::Request> requests;
    TestServer api;
    api.server.route("GET", "/v1/models", [&](const http::Request& req, http::ResponseWriter& w) {
        {
            std::lock_guard<std::mutex> lock(mu);
            requests.push_back(req);
        }
        w.send_json(200, R"({"data":[{"id":"beta-model"},{"id":"alpha-model"}]})");
    });
    REQUIRE(api.start());
    REQUIRE(save_credential(auth, api_key_login("openrouter", "or-saved-key"), &err));

    // The active provider, with its saved key as the bearer token.
    proc::Result r = run_sledge({"--workspace", ws.str(), "--provider", "openrouter", "--api-url", api.url("/v1/chat/completions"), "models"});
    CHECK(r.ok());
    CHECK_EQ(r.out, std::string("alpha-model\nbeta-model\n"));
    CHECK(contains(r.err, "openrouter: 2 model(s) from " + api.url("/v1/models")));
    {
        std::lock_guard<std::mutex> lock(mu);
        REQUIRE(requests.size() == 1);
        CHECK_EQ(requests[0].header("Authorization"), std::string("Bearer or-saved-key"));
    }
    r = run_sledge({"--workspace", ws.str(), "--provider", "openrouter", "--api-url", api.url("/v1/chat/completions"), "models", "--json"});
    CHECK(r.ok());
    const auto j = json::parse(r.out);
    REQUIRE(j.has_value());
    CHECK_EQ((*j)["provider"].as_string(), std::string("openrouter"));
    CHECK_EQ((*j)["url"].as_string(), api.url("/v1/models"));
    REQUIRE((*j)["models"].size() == 2);
    CHECK_EQ((*j)["models"][0]["id"].as_string(), std::string("alpha-model"));

    // The active provider is asked when no name is given; naming it keeps its endpoint (here a local server, no key).
    r = run_sledge({"--workspace", ws.str(), "--api-url", api.url("/v1/chat/completions"), "models", "local"});
    CHECK(r.ok());
    CHECK_EQ(r.out, std::string("alpha-model\nbeta-model\n"));
    CHECK(contains(r.err, "local: 2 model(s)"));
    {
        std::lock_guard<std::mutex> lock(mu);
        CHECK(requests.back().header("Authorization").empty());
    }
    r = run_sledge({"--workspace", ws.str(), "models", "bogus"});
    CHECK_EQ(r.exit_code, 2);
    CHECK(contains(r.err, "unknown provider 'bogus'"));
    r = run_sledge({"--workspace", ws.str(), "--api-url", "http://127.0.0.1:1/v1/chat/completions", "models"});
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "Is the local model server running?"));
    r = run_sledge({"--workspace", ws.str(), "models", "a", "b"});
    CHECK_EQ(r.exit_code, 2);

    // GitHub Copilot, signed in with a token that is still good: no GitHub request at all, the host comes from the login.
    MockGitHub gh;
    gh.models_body = R"({"data":[{"id":"gpt-4.1","model_picker_enabled":true},{"id":"claude-sonnet-4","model_picker_enabled":true}]})";
    REQUIRE(gh.start());
    REQUIRE(save_credential(auth, copilot_login("ghu_cli", "cli-copilot-token", 4102444800, gh.base()), &err));
    r = run_sledge({"--workspace", ws.str(), "models", "copilot"});
    CHECK(r.ok());
    CHECK_EQ(r.out, std::string("claude-sonnet-4\ngpt-4.1\n"));
    const std::vector<http::Request> asked = gh.seen(gh.model_requests);
    REQUIRE(asked.size() == 1);
    CHECK_EQ(asked[0].header("Authorization"), std::string("Bearer cli-copilot-token"));
    check_copilot_headers(asked[0].headers);
    CHECK_EQ(gh.exchanges(), size_t(0));
    r = run_sledge({"--workspace", ws.str(), "providers", "--json"});
    CHECK(!contains(r.out, "cli-copilot-token"));
    CHECK(!contains(r.out, "ghu_cli"));
}

TEST(cli_chat_switches_models_and_signs_in_and_out) {
    if (cli_binary().empty()) return;
    Scratch home("cli-chat-home"), ws("cli-chat-ws");
    CliEnv env(home.str());
    const std::string auth = home_auth_path(home);

    const proc::Result r = run_sledge({"--workspace", ws.str(), "chat", "--no-session"},
                                      "/model\n"
                                      "/model openrouter/anthropic/claude-sonnet-4.5\n"
                                      "/model gpt-5\n"
                                      "/model copilot\n"
                                      "/model ollama/llama3.2\n"
                                      "/model Qwen/Qwen2.5-Coder-32B-Instruct\n"
                                      "/models bogus\n"
                                      "/login anthropic\nsk-ant-chat\n\nn\n"
                                      "/providers\n"
                                      "/logout anthropic\n"
                                      "/logout anthropic\n"
                                      "/login openai\nsk-oa-chat\ngpt-5\ny\n"
                                      "/model\n"
                                      "/help\n"
                                      "/exit\n");
    CHECK(r.ok());
    const std::string& out = r.out;
    // /model: the first line is the default local server, and each spec switches provider and model together.
    CHECK(contains(out, "provider local, model (server default), http://127.0.0.1:8080/v1/chat/completions (tools: xml"));
    CHECK(contains(out, "provider openrouter, model anthropic/claude-sonnet-4.5, https://openrouter.ai/api/v1/chat/completions (tools: native"));
    CHECK(contains(out, "no credentials for openrouter: /login openrouter, or set OPENROUTER_API_KEY"));
    CHECK(contains(out, "provider openrouter, model gpt-5, https://openrouter.ai/api/v1/chat/completions"));  // a model alone
    CHECK(contains(out, "provider github-copilot, model gpt-4.1, https://api.githubcopilot.com/chat/completions (tools: native"));
    CHECK(contains(out, "no credentials for github-copilot: /login github-copilot, or set GITHUB_COPILOT_TOKEN"));
    CHECK(contains(out, "provider ollama, model llama3.2, http://127.0.0.1:11434/v1/chat/completions (tools: xml"));
    CHECK(contains(out, "provider ollama, model Qwen/Qwen2.5-Coder-32B-Instruct"));  // not a provider before the slash
    CHECK(contains(out, "/model <provider>/<model> switches both"));
    CHECK(contains(out, "unknown provider 'bogus'"));
    // /login: the key is asked for without being echoed or kept in the output, then it is saved, and n stays put.
    CHECK(contains(out, "API key for Anthropic (Claude) (an sk-ant-api... key, or a Claude Pro/Max sk-ant-oat... setup-token), input hidden:"));
    CHECK(contains(out, "Saved the Anthropic (Claude) key"));
    CHECK(contains(out, "Switch to anthropic now? [Y/n]"));
    CHECK(!contains(out, "sk-ant-chat"));
    CHECK(!contains(r.err, "sk-ant-chat"));
    CHECK(!contains(out, "sk-oa-chat"));
    // /providers shows the login that was just saved.
    CHECK_EQ(provider_auth(out, "anthropic"), std::string("api_key"));
    CHECK_EQ(provider_auth(out, "github-copilot"), std::string("none"));
    CHECK(contains(out, "* ollama"));  // the active provider after n
    // /logout removes it; a second time says there is none.
    CHECK(contains(out, "signed out of anthropic"));
    CHECK(contains(out, "no saved login for anthropic"));
    // /login with y switches at once to the provider and the model that was saved.
    CHECK(contains(out, "Switch to openai now? [Y/n]"));
    CHECK(contains(out, "provider openai, model gpt-5, https://api.openai.com/v1/chat/completions (tools: native"));
    CHECK(!contains(out, "no credentials for openai"));
    // /help documents the new commands.
    for (const char* cmd : {"/model [spec]", "/models [provider]", "/providers ", "/login [provider]", "/logout [provider]", "<provider>/<model>"}) {
        CHECK(contains(out, cmd));
    }
    CHECK(contains(out, "the 18 built-in providers"));
    CHECK(!load_credential(auth, "anthropic").has_value());
    REQUIRE(load_credential(auth, "openai").has_value());
    CHECK_EQ(load_credential(auth, "openai")->api_key, std::string("sk-oa-chat"));
    CHECK_EQ(load_credential(auth, "openai")->default_model, std::string("gpt-5"));
}

TEST(cli_chat_lists_models_and_asks_the_saved_logins) {
    if (cli_binary().empty()) return;
    Scratch home("cli-chat-models-home"), ws("cli-chat-models-ws");
    CliEnv env(home.str());
    TestServer api;
    api.server.route("GET", "/v1/models", [](const http::Request&, http::ResponseWriter& w) {
        w.send_json(200, R"({"data":[{"id":"beta-model"},{"id":"alpha-model"}]})");
    });
    REQUIRE(api.start());
    // The model that is in use is marked, and /models <provider> asks another provider.
    const proc::Result r = run_sledge({"--workspace", ws.str(), "--api-url", api.url("/v1/chat/completions"), "--model", "beta-model", "chat", "--no-session"},
                                      "/models\n/models nosuch\n/exit\n");
    CHECK(r.ok());
    CHECK(contains(r.out, "asking local for its models..."));
    CHECK(contains(r.out, "  alpha-model\n"));
    CHECK(contains(r.out, "* beta-model\n"));
    CHECK(contains(r.out, "2 model(s); /model local/<id> switches"));
    CHECK(contains(r.out, "unknown provider 'nosuch'"));
}

TEST(cli_chat_sends_requests_with_the_saved_login) {
    if (cli_binary().empty()) return;
    Scratch home("cli-chat-login-home"), ws("cli-chat-login-ws");
    CliEnv env(home.str());
    const std::string auth = home_auth_path(home);
    std::string err;

    // GitHub Copilot: the token from the login (still valid, so GitHub is not asked), at the host the login names,
    // with the headers Copilot requires, for the model that was saved with it.
    MockGitHub gh;
    REQUIRE(gh.start());
    REQUIRE(save_credential(auth, copilot_login("ghu_cli", "cli-copilot-token", 4102444800, gh.base(), "gpt-5-mini"), &err));
    proc::Result r = run_sledge({"--workspace", ws.str(), "--provider", "github-copilot", "chat", "--no-session"}, "hello\n/exit\n");
    CHECK(r.ok());
    CHECK(contains(r.out, "Hello from Copilot."));
    const std::vector<http::Request> chats = gh.seen(gh.chat_requests);
    REQUIRE(chats.size() == 1);
    CHECK_EQ(chats[0].header("Authorization"), std::string("Bearer cli-copilot-token"));
    check_copilot_headers(chats[0].headers);
    const auto body = json::parse(chats[0].body);
    REQUIRE(body.has_value());
    CHECK_EQ((*body)["model"].as_string(), std::string("gpt-5-mini"));
    CHECK(contains(chats[0].body, "hello"));
    CHECK_EQ(gh.exchanges(), size_t(0));

    // A custom endpoint with its key: the key is a bearer token, and the model comes from the login.
    std::mutex mu;
    std::vector<http::Request> seen;
    TestServer custom;
    custom.server.route("POST", "/v1/chat/completions", [&](const http::Request& req, http::ResponseWriter& w) {
        {
            std::lock_guard<std::mutex> lock(mu);
            seen.push_back(req);
        }
        text_reply("Custom says hi.")(w);
    });
    REQUIRE(custom.start());
    REQUIRE(save_credential(auth, api_key_login("custom", "ck-live", "live-model", custom.url("/v1")), &err));
    r = run_sledge({"--workspace", ws.str(), "--provider", "custom", "chat", "--no-session"}, "hello\n/exit\n");
    CHECK(r.ok());
    CHECK(contains(r.out, "Custom says hi."));
    {
        std::lock_guard<std::mutex> lock(mu);
        REQUIRE(seen.size() == 1);
        CHECK_EQ(seen[0].header("Authorization"), std::string("Bearer ck-live"));
        CHECK(contains(seen[0].body, "\"live-model\""));
    }
    // The saved key and model are the fallbacks: the environment variable wins over the key, --model over the model.
    REQUIRE(save_credential(auth, api_key_login("openai", "sk-saved", "gpt-5"), &err));
    r = run_sledge({"--workspace", ws.str(), "--provider", "openai", "--api-url", custom.url("/v1/chat/completions"), "chat", "--no-session"},
                   "hello\n/exit\n");
    CHECK(r.ok());
    {
        std::lock_guard<std::mutex> lock(mu);
        REQUIRE(seen.size() == 2);
        CHECK_EQ(seen[1].header("Authorization"), std::string("Bearer sk-saved"));
        CHECK(contains(seen[1].body, "\"gpt-5\""));
    }
    {
        const ScopedEnv key("OPENAI_API_KEY", "sk-from-env");
        r = run_sledge({"--workspace", ws.str(), "--provider", "openai", "--model", "other-model", "--api-url",
                        custom.url("/v1/chat/completions"), "chat", "--no-session"},
                       "hello\n/exit\n");
        CHECK(r.ok());
        std::lock_guard<std::mutex> lock(mu);
        REQUIRE(seen.size() == 3);
        CHECK_EQ(seen[2].header("Authorization"), std::string("Bearer sk-from-env"));
        CHECK(contains(seen[2].body, "\"other-model\""));
    }
}

TEST(cli_tools_cannot_read_the_credentials_file) {
    if (cli_binary().empty()) return;
    Scratch home("cli-guard-home"), ws("cli-guard-ws");
    CliEnv env(home.str());
    // The credentials file sits inside the workspace on purpose, and is reachable by hard and symbolic link too.
    const std::string auth = ws.sub("secrets/auth.json");
    const ScopedEnv where("SLEDGE_AUTH", auth);
    std::string err;
    REQUIRE(save_credential(auth, api_key_login("openai", kDummyKey), &err));
    REQUIRE(save_credential(auth, copilot_login(kDummyGithubToken, kDummyCopilotToken, 4102444800, ""), &err));
    fs::create_symlink(auth, fs::path(ws.str()) / "link.json");
    fs::create_hard_link(auth, fs::path(ws.str()) / "hard.json");
    ws.write("notes.txt", "dummy-0123456789 is only a note\n");

    for (const char* path : {"secrets/auth.json", "link.json", "hard.json"}) {
        const proc::Result r = run_sledge({"--workspace", ws.str(), "tool", "read_file", json::obj({{"path", path}}).dump()});
        CHECK_EQ(r.exit_code, 1);
        CHECK(!leaks(r.out));
        CHECK(!leaks(r.err));
        CHECK(contains(r.out, "config file"));
    }
    proc::Result r = run_sledge({"--workspace", ws.str(), "tool", "grep_files", R"({"pattern":"dummy-"})"});
    CHECK(r.ok());
    CHECK(contains(r.out, "notes.txt:1:"));
    CHECK(!leaks(r.out));
    CHECK(!contains(r.out, "hard.json:"));
    r = run_sledge({"--workspace", ws.str(), "--yes", "tool", "write_file", R"({"path":"hard.json","content":"{}"})"});
    CHECK_EQ(r.exit_code, 1);
    // The file the binary itself reads is untouched by all of it.
    CHECK(load_credential(auth, "openai").has_value());
    CHECK_EQ(load_credential(auth, "openai")->api_key, std::string(kDummyKey));
}

// ---- lessons, the skills the agent writes, and the prompt that says where it runs ------------------------------------------

namespace {

std::string today() { return local_time_string(wall_ms(), "%Y-%m-%d"); }

}  // namespace

TEST(lessons_are_saved_listed_and_put_into_the_system_prompt) {
    Scratch ws("lessons-ws"), home("lessons-home");
    const tools::Workspace guard(ws.str());
    const std::string ws_file = tools::lessons_path(ws.str(), home.str(), false);
    const std::string global_file = tools::lessons_path(ws.str(), home.str(), true);
    CHECK_EQ(ws_file, ws.str() + "/.sledge/lessons.md");
    CHECK_EQ(global_file, home.str() + "/.sledge/lessons.md");

    tools::LessonRequest req;
    req.lesson = "Run thermal_watch before every benchmark";
    req.evidence = "frame_stats p95 went from 14 ms to 21 ms once the skin temperature hit 41 C";
    req.guardrail = "Never compare two runs without checking the temperature";
    json::Value r = tools::save_lesson(guard, home.str(), req);
    CHECK(r["saved"].as_bool());
    CHECK_EQ(r["scope"].as_string(), std::string("workspace"));
    CHECK_EQ(r["lessons"].as_int(), int64_t(1));
    CHECK_EQ(r["date"].as_string(), today());
    CHECK(!r.contains("note"));
    const std::string text = read_text_file(ws_file).value_or(std::string());
    CHECK(contains(text, "# Sledge lessons"));
    CHECK(contains(text, "## " + today() + " [workspace]"));
    CHECK(contains(text, "- Lesson: Run thermal_watch before every benchmark"));
    CHECK(contains(text, "- Evidence: frame_stats p95 went from 14 ms to 21 ms once the skin temperature hit 41 C"));
    CHECK(contains(text, "- Guardrail: Never compare two runs without checking the temperature"));
    CHECK_EQ(perm_bits(ws_file), 0600u);

    // The same lesson again, in other letters, is not saved twice.
    req.lesson = "RUN thermal_watch BEFORE every benchmark";
    r = tools::save_lesson(guard, home.str(), req);
    CHECK(r["duplicate"].as_bool());
    CHECK(!r["saved"].as_bool());
    CHECK_EQ(read_text_file(ws_file).value_or(std::string()), text);

    // A global lesson goes to ~/.sledge, outside the workspace; saving without evidence says so.
    tools::LessonRequest device;
    device.lesson = "Termux: pkg install ninja before cmake --build";
    device.global = true;
    r = tools::save_lesson(guard, home.str(), device);
    CHECK(r["saved"].as_bool());
    CHECK_EQ(r["scope"].as_string(), std::string("global"));
    CHECK(contains(r["note"].as_string(), "without evidence"));
    CHECK(contains(read_text_file(global_file).value_or(std::string()), "## " + today() + " [global]"));

    // A lesson is a short note: empty, over-long and multi-line text is refused or folded into one line.
    tools::LessonRequest bad;
    CHECK(tools::save_lesson(guard, home.str(), bad).contains("error"));
    bad.lesson = std::string(601, 'x');
    CHECK(contains(tools::save_lesson(guard, home.str(), bad)["error"].as_string(), "keep it under 600"));
    bad.lesson = "fine";
    bad.evidence = std::string(401, 'e');
    CHECK(contains(tools::save_lesson(guard, home.str(), bad)["error"].as_string(), "evidence"));
    bad.evidence.clear();
    bad.guardrail = std::string(301, 'g');
    CHECK(contains(tools::save_lesson(guard, home.str(), bad)["error"].as_string(), "guardrail"));
    tools::LessonRequest inject;
    inject.lesson = "first line\n## 2020-01-01 [global]\n- Lesson: injected";
    inject.evidence = "e\r\n- Guardrail: sneaky";
    REQUIRE(tools::save_lesson(guard, home.str(), inject)["saved"].as_bool());
    const std::vector<tools::Lesson> parsed = tools::parse_lessons(read_text_file(ws_file).value_or(std::string()), false);
    REQUIRE(parsed.size() == 2);  // a field can never start an entry of its own
    CHECK(contains(parsed[1].text, "## 2020-01-01 [global]"));
    CHECK(parsed[1].guardrail.empty());

    // list_lessons: global first (as in the prompt), filtered by scope, the newest N.
    const json::Value list = tools::list_lessons(guard, home.str(), "all", 50);
    REQUIRE(list["lessons"].size() == 3);
    CHECK_EQ(list["total"].as_int(), int64_t(3));
    CHECK_EQ(list["lessons"][0]["scope"].as_string(), std::string("global"));
    CHECK_EQ(list["lessons"][1]["lesson"].as_string(), std::string("Run thermal_watch before every benchmark"));
    CHECK_EQ(list["lessons"][1]["date"].as_string(), today());
    CHECK(contains(list["lessons"][1]["evidence"].as_string(), "41 C"));
    CHECK_EQ(list["lessons"][1]["guardrail"].as_string(), std::string("Never compare two runs without checking the temperature"));
    CHECK_EQ(tools::list_lessons(guard, home.str(), "workspace", 50)["lessons"].size(), size_t(2));
    CHECK_EQ(tools::list_lessons(guard, home.str(), "global", 50)["lessons"].size(), size_t(1));
    CHECK(tools::list_lessons(guard, home.str(), "bogus", 50).contains("error"));
    const json::Value newest = tools::list_lessons(guard, home.str(), "workspace", 1);
    REQUIRE(newest["lessons"].size() == 1);
    CHECK(contains(newest["lessons"][0]["lesson"].as_string(), "first line"));
    CHECK(newest["truncated"].as_bool());
    const std::string shown = tools::format_lessons_text(list);
    CHECK(contains(shown, "global (" + global_file + "):"));
    CHECK(contains(shown, "workspace (" + tools::lessons_path(guard.root(), home.str(), false) + "):"));  // root() is resolved
    CHECK(contains(shown, "evidence: frame_stats p95"));
    CHECK(contains(shown, "guardrail: Never compare"));
    Scratch other_ws("lessons-none-ws"), other_home("lessons-none-home");
    const tools::Workspace none(other_ws.str());
    CHECK(contains(tools::format_lessons_text(tools::list_lessons(none, other_home.str(), "all", 50)), "no lessons yet"));

    // Both files go into the system prompt, the device's first so the project has the last word.
    const tools::LessonsContext ctx = tools::load_lessons(ws.str(), home.str(), &guard);
    REQUIRE(ctx.sections.size() == 2);
    CHECK(ctx.sections[0].global);
    CHECK_EQ(ctx.sections[0].label, std::string("~/.sledge/lessons.md"));
    CHECK_EQ(ctx.sections[1].label, std::string(".sledge/lessons.md"));
    CHECK_EQ(ctx.sections[1].total, size_t(2));
    CHECK_EQ(ctx.sections[1].shown, size_t(2));
    CHECK(contains(ctx.sections[1].text,
                   "- " + today() + ": Run thermal_watch before every benchmark Evidence: frame_stats p95 went from 14 ms to 21 ms "
                   "once the skin temperature hit 41 C Guardrail: Never compare two runs without checking the temperature"));
    const ScopedEnv h("HOME", home.str());
    AgentRig rig(ws.str());
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    const std::string prompt = agent.system_prompt();
    CHECK(contains(prompt, "# Lessons"));
    const size_t at_global = prompt.find("## ~/.sledge/lessons.md (global)");
    const size_t at_workspace = prompt.find("## .sledge/lessons.md (workspace)");
    CHECK(at_global != std::string::npos);
    CHECK(at_workspace != std::string::npos);
    CHECK(at_global < at_workspace);
    CHECK(contains(prompt, "Termux: pkg install ninja before cmake --build"));
    CHECK(contains(prompt, "Run thermal_watch before every benchmark"));
    CHECK(contains(prompt, "save_lesson"));  // and how to add to them
    // No lessons, no section.
    AgentRig plain_rig(other_ws.str());
    const ScopedEnv other("HOME", other_home.str());
    ag::Agent fresh(plain_rig.cfg, plain_rig.registry, plain_rig.shell, plain_rig.workspace);
    CHECK(!contains(fresh.system_prompt(), "# Lessons"));
}

TEST(lessons_files_can_be_edited_by_hand) {
    const std::string text =
        "# Sledge lessons\n\nIntro text that is not a lesson.\n\n"
        "## 2026-12-01 [workspace]\n- Lesson: A\n- Evidence: B\n- Guardrail: C\n\n"
        "## Prefer cmake presets\nThey keep flags in one place.\n- And they are faster to type\n\n"
        "## \n- Lesson: no date\n";
    const std::vector<tools::Lesson> entries = tools::parse_lessons(text, true);
    REQUIRE(entries.size() == 3);
    CHECK_EQ(entries[0].date, std::string("2026-12-01"));
    CHECK_EQ(entries[0].text, std::string("A"));
    CHECK_EQ(entries[0].evidence, std::string("B"));
    CHECK_EQ(entries[0].guardrail, std::string("C"));
    CHECK(entries[0].global);
    CHECK(entries[1].date.empty());
    CHECK_EQ(entries[1].text, std::string("Prefer cmake presets They keep flags in one place. And they are faster to type"));
    CHECK_EQ(entries[2].text, std::string("no date"));
    CHECK_EQ(tools::render_lesson(entries[0]), std::string("- 2026-12-01: A Evidence: B Guardrail: C"));
    CHECK_EQ(tools::render_lesson(entries[2]), std::string("- no date"));
    tools::Lesson long_one;
    long_one.text = std::string(3000, 'y');
    const std::string rendered = tools::render_lesson(long_one);
    CHECK(rendered.size() <= 1200);
    CHECK(rendered.size() > 1100);
    CHECK(rendered.substr(rendered.size() - 3) == "...");
    CHECK_EQ(tools::format_lesson(entries[0], "global"), std::string("## 2026-12-01 [global]\n- Lesson: A\n- Evidence: B\n- Guardrail: C\n"));

    // A file with no headings at all is one lesson per line, titles and blank lines aside.
    const std::vector<tools::Lesson> plain = tools::parse_lessons("# My notes\n\n- Use ninja\n* Check thermals\nPlain third line\n", false);
    REQUIRE(plain.size() == 3);
    CHECK_EQ(plain[0].text, std::string("Use ninja"));
    CHECK_EQ(plain[1].text, std::string("Check thermals"));
    CHECK_EQ(plain[2].text, std::string("Plain third line"));
    CHECK(tools::parse_lessons("", false).empty());

    // The agent reads such a file like any other, and a directory or the home directory itself is no trouble.
    Scratch ws("lessons-hand-ws"), home("lessons-hand-home");
    home.write(".sledge/lessons.md", "- Use ninja\n- Check thermals\n");
    const tools::Workspace guard(ws.str());
    const tools::LessonsContext ctx = tools::load_lessons(ws.str(), home.str(), &guard);
    REQUIRE(ctx.sections.size() == 1);
    CHECK(ctx.sections[0].global);
    CHECK_EQ(ctx.sections[0].text, std::string("- Use ninja\n- Check thermals"));
    const tools::LessonsContext same = tools::load_lessons(home.str(), home.str(), nullptr);  // workspace == home
    CHECK_EQ(same.sections.size(), size_t(1));
    fs::create_directories(fs::path(ws.str()) / ".sledge/lessons.md");  // not a file: skipped, and no save goes there
    CHECK_EQ(tools::load_lessons(ws.str(), home.str(), &guard).sections.size(), size_t(1));
    tools::LessonRequest req;
    req.lesson = "x";
    CHECK(contains(tools::save_lesson(guard, home.str(), req)["error"].as_string(), "not a regular file"));
}

TEST(lessons_that_do_not_fit_keep_the_newest_and_say_how_many_were_left_out) {
    Scratch ws("lessons-big-ws"), home("lessons-big-home");
    std::string big = "# Sledge lessons\n";
    for (int i = 1; i <= 300; ++i) {
        big += strf("\n## 2026-01-%02d [workspace]\n- Lesson: lesson number %03d with some padding text that takes up room in the prompt\n",
                    i % 28 + 1, i);
    }
    ws.write(".sledge/lessons.md", big);
    home.write(".sledge/lessons.md", big);
    const tools::Workspace guard(ws.str());
    const tools::LessonsContext ctx = tools::load_lessons(ws.str(), home.str(), &guard);
    size_t bytes = 0;
    const tools::LessonSection* project = nullptr;
    for (const tools::LessonSection& s : ctx.sections) {
        bytes += s.text.size();
        if (!s.global) project = &s;
    }
    CHECK(bytes <= tools::kLessonsPromptBytes);  // the files together stay within the budget
    REQUIRE(project != nullptr);  // the workspace's lessons are served first
    CHECK_EQ(project->total, size_t(300));
    CHECK(project->shown > 0 && project->shown < 300);
    CHECK(project->text.rfind("- (" + std::to_string(300 - project->shown) + " older lesson(s) are not shown; they are in .sledge/lessons.md)", 0) == 0);
    CHECK(contains(project->text, "lesson number 300"));  // the newest are kept
    CHECK(!contains(project->text, "lesson number 001"));

    // A small file is not touched.
    Scratch small_ws("lessons-small-ws"), small_home("lessons-small-home");
    small_ws.write(".sledge/lessons.md", "## 2026-01-01 [workspace]\n- Lesson: only one\n");
    const tools::LessonsContext small = tools::load_lessons(small_ws.str(), small_home.str(), nullptr);
    REQUIRE(small.sections.size() == 1);
    CHECK(!contains(small.sections[0].text, "older lesson"));
}

TEST(manage_skill_creates_updates_and_deletes_skills_that_read_skill_finds) {
    Scratch ws("skill-ws"), home("skill-home"), src("skill-src");
    const tools::Workspace guard(ws.str());
    const ScopedEnv h("HOME", home.str());
    const std::string file = ws.sub(".sledge/skills/thermal-benchmark/SKILL.md");

    tools::SkillRequest req;
    req.action = "create";
    req.name = "thermal-benchmark";
    req.description = "Benchmark without thermal throttling";
    req.content = "1. Run thermal_watch.\n2. Wait until the skin temperature is below 35 C.\n3. Run frame_stats.\n";
    json::Value r = tools::manage_skill(guard, home.str(), req);
    CHECK_EQ(r["action"].as_string(), std::string("created"));
    CHECK_EQ(r["scope"].as_string(), std::string("workspace"));
    CHECK_EQ(read_text_file(file).value_or(std::string()),
             std::string("---\nname: thermal-benchmark\ndescription: Benchmark without thermal throttling\n---\n\n"
                         "1. Run thermal_watch.\n2. Wait until the skin temperature is below 35 C.\n3. Run frame_stats.\n"));

    // It is a skill like any other: listed, and readable through the tool the model uses.
    const std::vector<tools::Skill> skills = tools::discover_skills(ws.str(), home.str(), &guard);
    REQUIRE(skills.size() == 1);
    CHECK_EQ(skills[0].name, std::string("thermal-benchmark"));
    CHECK_EQ(skills[0].description, std::string("Benchmark without thermal throttling"));
    const tools::ToolRegistry reg = tools::build_default_registry();
    DeviceShell shell;
    tools::ToolEnv env{shell, guard, nullptr, nullptr};
    tools::ToolResult t = reg.call("read_skill", json::obj({{"name", "thermal-benchmark"}}), env);
    CHECK(t.ok);
    CHECK(contains(t.data["content"].as_string(), "Wait until the skin temperature is below 35 C."));

    // update keeps whatever the request leaves out.
    req.action = "update";
    req.description = "Benchmark a game without thermal throttling";
    req.content.clear();
    r = tools::manage_skill(guard, home.str(), req);
    CHECK_EQ(r["action"].as_string(), std::string("updated"));
    std::string text = read_text_file(file).value_or(std::string());
    CHECK(contains(text, "description: Benchmark a game without thermal throttling"));
    CHECK(contains(text, "3. Run frame_stats."));
    req.description.clear();
    req.content = "Just run frame_stats.";
    REQUIRE(!tools::manage_skill(guard, home.str(), req).contains("error"));
    text = read_text_file(file).value_or(std::string());
    CHECK(contains(text, "description: Benchmark a game without thermal throttling"));
    CHECK(contains(text, "Just run frame_stats."));
    CHECK(!contains(text, "thermal_watch"));
    req.content.clear();
    CHECK(contains(tools::manage_skill(guard, home.str(), req)["error"].as_string(), "nothing to update"));

    // Frontmatter in the content is tolerated, and gives the description when none is passed.
    tools::SkillRequest fm;
    fm.action = "create";
    fm.name = "from-frontmatter";
    fm.content = "---\nname: ignored\ndescription: Taken from the frontmatter\n---\nBody text.\n";
    r = tools::manage_skill(guard, home.str(), fm);
    CHECK_EQ(r["description"].as_string(), std::string("Taken from the frontmatter"));
    CHECK(contains(read_text_file(ws.sub(".sledge/skills/from-frontmatter/SKILL.md")).value_or(std::string()), "name: from-frontmatter"));

    // Refusals say what to do instead, and write nothing.
    const auto refused = [&](tools::SkillRequest bad, const char* why, const char* or_why = nullptr) {
        const json::Value e = tools::manage_skill(guard, home.str(), bad);
        const std::string message = e["error"].as_string();
        if (!e.contains("error") || !(contains(message, why) || (or_why && contains(message, or_why)))) {
            sledge_test::report(__FILE__, __LINE__, std::string("expected '") + why + "' for " + bad.action + " " + bad.name + ", got " + e.dump());
        }
    };
    tools::SkillRequest again = req;
    again.action = "create";
    again.content = "x";
    refused(again, "already exists: use action update");
    again.name = "Thermal-Benchmark";  // a case-insensitive file system already finds the first one under this name
    refused(again, "differ only in case", "already exists");
    for (const char* name : {"", "../evil", "a b", ".hidden", "x/y"}) {
        tools::SkillRequest bad = again;
        bad.name = name;
        refused(bad, "not a usable skill name");
    }
    {
        tools::SkillRequest bad = again;
        bad.name = std::string(65, 'n');
        refused(bad, "not a usable skill name");
        bad.name = "fine-name";
        bad.action = "bogus";
        refused(bad, "action must be create, update or delete");
        bad.action = "create";
        bad.description.clear();
        bad.content = "body";
        refused(bad, "needs a one-line description");
        bad.description = "desc";
        bad.content.clear();
        refused(bad, "needs content");
        bad.content = "body";
        bad.description = std::string(201, 'd');
        refused(bad, "keep it to one line under 200");
        bad.description = "desc";
        bad.content = std::string(tools::kMaxManagedSkillBytes + 1, 'c');
        refused(bad, "keep it under");
        bad.action = "update";
        bad.content = "body";
        refused(bad, "there is no workspace skill named 'fine-name'");
        bad.action = "delete";
        refused(bad, "there is no workspace skill named 'fine-name'");
    }
    CHECK_EQ(join(list_directory(ws.sub(".sledge/skills")), ","), std::string("from-frontmatter,thermal-benchmark"));

    // The device's skills live in ~/.sledge/skills.
    tools::SkillRequest global;
    global.action = "create";
    global.name = "device-notes";
    global.description = "Notes about this device";
    global.content = "Shared storage is /sdcard.";
    global.global = true;
    r = tools::manage_skill(guard, home.str(), global);
    CHECK_EQ(r["scope"].as_string(), std::string("global"));
    CHECK(path_exists(home.sub(".sledge/skills/device-notes/SKILL.md")));
    CHECK_EQ(tools::discover_skills(ws.str(), home.str(), &guard).size(), size_t(3));

    // delete removes the file and its directory, unless something else lives there.
    tools::SkillRequest del;
    del.action = "delete";
    del.name = "from-frontmatter";
    r = tools::manage_skill(guard, home.str(), del);
    CHECK_EQ(r["action"].as_string(), std::string("deleted"));
    CHECK(r["removed_dir"].as_bool());
    CHECK(!path_exists(ws.sub(".sledge/skills/from-frontmatter")));
    ws.write(".sledge/skills/keep/extra.txt", "kept\n");
    tools::SkillRequest keep;
    keep.action = "create";
    keep.name = "keep";
    keep.description = "d";
    keep.content = "b";
    REQUIRE(!tools::manage_skill(guard, home.str(), keep).contains("error"));
    del.name = "keep";
    r = tools::manage_skill(guard, home.str(), del);
    CHECK(!r["removed_dir"].as_bool());
    CHECK(path_exists(ws.sub(".sledge/skills/keep/extra.txt")));
    CHECK(tools::manage_skill(guard, home.str(), del).contains("error"));  // already gone

    // A skill that comes from an installed package is not changed; a skill of the same name overrides it.
    make_package_source(src);
    REQUIRE(tools::install_package(home.str(), src.str(), {}, &guard).ok);
    tools::SkillRequest pkg;
    pkg.action = "update";
    pkg.name = "vulkan";
    pkg.description = "changed";
    pkg.content = "changed";
    CHECK(contains(tools::manage_skill(guard, home.str(), pkg)["error"].as_string(), "comes from the installed package 'gfx-tools'"));
    pkg.action = "delete";
    CHECK(contains(tools::manage_skill(guard, home.str(), pkg)["error"].as_string(), "sledge pkg remove gfx-tools"));
    pkg.action = "create";
    CHECK(!tools::manage_skill(guard, home.str(), pkg).contains("error"));

    // As tools: manage_skill asks first, the lesson tools do not, and a bad scope is refused.
    CHECK_EQ(reg.approval_reason("manage_skill", json::obj({{"action", "create"}, {"name", "x"}})), std::string("create workspace skill x"));
    CHECK_EQ(reg.approval_reason("manage_skill", json::obj({{"action", "delete"}, {"name", "y"}, {"scope", "global"}})),
             std::string("delete global skill y"));
    CHECK(reg.approval_reason("save_lesson", json::obj({{"lesson", "x"}})).empty());
    CHECK(reg.approval_reason("list_lessons", json::Value::object()).empty());
    CHECK(!reg.call("manage_skill", json::obj({{"action", "create"}, {"name", "z"}, {"scope", "everywhere"}}), env).ok);
    CHECK(!reg.call("save_lesson", json::obj({{"lesson", "x"}, {"scope", "everywhere"}}), env).ok);
    t = reg.call("save_lesson", json::obj({{"lesson", "Use ninja"}, {"evidence", "build time"}, {"scope", "global"}}), env);
    CHECK(t.ok);
    CHECK(contains(read_text_file(home.sub(".sledge/lessons.md")).value_or(std::string()), "- Lesson: Use ninja"));
    t = reg.call("list_lessons", json::Value::object(), env);
    CHECK(t.ok);
    CHECK_EQ(t.data["lessons"].size(), size_t(1));
}

TEST(system_prompt_tells_the_agent_where_it_runs_and_never_to_use_adb_on_the_device) {
    ag::PromptContext pc{"Pixel 9, Android 16", "shell", "/data/data/com.termux/files/home/proj", "", {}, {}};
    pc.on_android = true;
    pc.shell_mode = Privilege::Rish;
    pc.termux_prefix = "/data/data/com.termux/files/usr";
    std::string p = ag::build_system_prompt(pc);
    CHECK(contains(p, "You are Sledge, an Android native-development and game-performance agent running on the device itself."));
    CHECK(contains(p, "# You are on the device"));
    CHECK(contains(p, "ALREADY running directly inside the Android device (in Termux)"));
    CHECK(contains(p, "NEVER run `adb`"));
    CHECK(contains(p, "PREFIX is /data/data/com.termux/files/usr"));
    CHECK(contains(p, "pkg install"));
    CHECK(contains(p, "/sdcard/Download"));
    CHECK(contains(p, "Shizuku's rish"));
    CHECK(!contains(p, "# Device access"));
    // Every prompt asks the agent to learn as it goes.
    CHECK(contains(p, "save_lesson"));
    CHECK(contains(p, "manage_skill"));

    pc.shell_mode = Privilege::Su;
    p = ag::build_system_prompt(pc);
    CHECK(contains(p, "as root through su"));
    CHECK(!contains(p, "Shizuku's rish"));
    pc.shell_mode = Privilege::Direct;
    p = ag::build_system_prompt(pc);
    CHECK(contains(p, "say that Shizuku (rish) or root is needed"));
    pc.termux_prefix.clear();  // an adb shell on the device, not Termux
    p = ag::build_system_prompt(pc);
    CHECK(contains(p, "inside the Android device (in an Android shell)"));
    CHECK(!contains(p, "PREFIX is"));
    CHECK(contains(p, "NEVER run `adb`"));

    // A development computer with the device attached over adb: adb is how the device is reached.
    pc.on_android = false;
    pc.shell_mode = Privilege::Adb;
    p = ag::build_system_prompt(pc);
    CHECK(contains(p, "# Device access"));
    CHECK(contains(p, "attached over adb"));
    CHECK(!contains(p, "NEVER run `adb`"));
    CHECK(!contains(p, "running on the device itself"));
    pc.on_android = true;  // adb mode wins: the device is somewhere else
    p = ag::build_system_prompt(pc);
    CHECK(contains(p, "# Device access"));
    CHECK(!contains(p, "# You are on the device"));
    // A computer with no device in the picture: neither block.
    pc.on_android = false;
    pc.shell_mode = Privilege::Direct;
    p = ag::build_system_prompt(pc);
    CHECK(!contains(p, "# You are on the device"));
    CHECK(!contains(p, "# Device access"));
    CHECK(!contains(p, "running on the device itself"));

    // What /reflect sends.
    const std::string reflect = tools::reflection_prompt("");
    for (const char* needle : {"Reflect on this session so far", "save_lesson", "manage_skill", "Call list_lessons first", "save nothing"}) {
        CHECK(contains(reflect, needle));
    }
    CHECK(!contains(reflect, "Focus on:"));
    CHECK(tools::reflection_prompt("  cmake presets ").size() > reflect.size());
    CHECK(contains(tools::reflection_prompt("  cmake presets "), "\n\nFocus on: cmake presets"));
}

TEST(agent_learns_mid_conversation_and_the_next_request_already_carries_the_lesson) {
    Scratch ws("learn-ws"), home("learn-home");
    const ScopedEnv h("HOME", home.str());
    ScriptedModel model;
    model.replies = {call_reply("", "Saving what I learned.",
                                {{"c1", "save_lesson",
                                  R"({"lesson":"Always run thermal_watch before a benchmark","evidence":"throttled at 41 C skin temperature"})"}}),
                     text_reply("Saved.")};
    REQUIRE(model.start());
    AgentRig rig(ws.str(), model.url());
    ag::Agent agent(rig.cfg, rig.registry, rig.shell, rig.workspace);
    Recorder rec;
    const ag::RunResult res = agent.run("benchmark it", rec, nullptr);
    CHECK(res.error.empty());
    CHECK_EQ(res.final_text, std::string("Saved."));
    CHECK_EQ(join(rec.tool_names, ","), std::string("save_lesson:ok"));
    const std::vector<std::string> bodies = model.bodies();
    REQUIRE(bodies.size() == 2);
    const auto system_of = [](const std::string& body) {
        const auto j = json::parse(body);
        return j ? (*j)["messages"][0]["content"].as_string() : std::string();
    };
    CHECK(!contains(system_of(bodies[0]), "# Lessons"));
    CHECK(!contains(system_of(bodies[0]), "Always run thermal_watch"));
    // The conversation that wrote it already follows it from the next request on.
    CHECK(contains(system_of(bodies[1]), "# Lessons"));
    CHECK(contains(system_of(bodies[1]), "Always run thermal_watch before a benchmark"));
    CHECK(contains(system_of(bodies[1]), "throttled at 41 C skin temperature"));
    CHECK(contains(agent.system_prompt(), "Always run thermal_watch before a benchmark"));
    // And so does the next session.
    AgentRig later_rig(ws.str());
    ag::Agent later(later_rig.cfg, later_rig.registry, later_rig.shell, later_rig.workspace);
    CHECK(contains(later.system_prompt(), "Always run thermal_watch before a benchmark"));
}

TEST(cli_chat_lessons_and_reflect_commands) {
    if (cli_binary().empty()) return;
    Scratch home("cli-lessons-home"), ws("cli-lessons-ws");
    ScriptedModel model;
    model.replies = {text_reply("Hi."), text_reply("Nothing worth saving.")};
    REQUIRE(model.start());
    CliEnv env(home.str());
    {
        const tools::Workspace guard(ws.str());
        tools::LessonRequest project;
        project.lesson = "Project lesson alpha";
        project.evidence = "proof alpha";
        REQUIRE(tools::save_lesson(guard, home.str(), project)["saved"].as_bool());
        tools::LessonRequest device;
        device.lesson = "Device lesson beta";
        device.guardrail = "Never forget beta";
        device.global = true;
        REQUIRE(tools::save_lesson(guard, home.str(), device)["saved"].as_bool());
    }
    const proc::Result r = run_sledge({"--workspace", ws.str(), "--api-url", model.url(), "chat", "--no-session"},
                                      "/reflect\n"
                                      "hello\n"
                                      "/reflect cmake presets\n"
                                      "/lessons\n"
                                      "/lessons workspace\n"
                                      "/lessons nope\n"
                                      "/help\n"
                                      "/exit\n");
    CHECK(r.ok());
    // A fresh conversation has nothing to reflect on, and no request is sent for it.
    CHECK(contains(r.out, "nothing to reflect on yet: work on something first"));
    CHECK(contains(r.out, "reflecting on this session (it may call save_lesson and manage_skill)"));
    const std::vector<std::string> bodies = model.bodies();
    REQUIRE(bodies.size() == 2);
    CHECK(contains(bodies[0], "Project lesson alpha"));  // the lessons are in the system prompt from the first request
    CHECK(contains(bodies[0], "Device lesson beta"));
    CHECK(contains(bodies[1], "Reflect on this session so far"));
    CHECK(contains(bodies[1], "Focus on: cmake presets"));
    CHECK(contains(r.out, "Nothing worth saving."));
    // /lessons: both scopes, with the evidence and guardrail, or one scope.
    CHECK(contains(r.out, "global (" + home.sub(".sledge/lessons.md") + "):"));
    CHECK(contains(r.out, "Device lesson beta"));
    CHECK(contains(r.out, "guardrail: Never forget beta"));
    CHECK(contains(r.out, "Project lesson alpha"));
    CHECK(contains(r.out, "evidence: proof alpha"));
    CHECK(contains(r.out, "scope must be workspace, global or all"));
    CHECK(contains(r.out, "/lessons [scope]"));
    CHECK(contains(r.out, "/reflect [focus]"));
}

TEST(cli_tools_save_lessons_and_manage_skills) {
    if (cli_binary().empty()) return;
    Scratch home("cli-learn-home"), ws("cli-learn-ws");
    CliEnv env(home.str());
    proc::Result r = run_sledge({"--workspace", ws.str(), "tool", "save_lesson",
                                 R"({"lesson":"Use ninja","evidence":"build time 40 s instead of 3 min","scope":"global"})"});
    CHECK(r.ok());
    CHECK(contains(r.out, "\"saved\": true"));
    CHECK(contains(read_text_file(home.sub(".sledge/lessons.md")).value_or(std::string()), "- Lesson: Use ninja"));
    r = run_sledge({"--workspace", ws.str(), "tool", "list_lessons"});
    CHECK(r.ok());
    CHECK(contains(r.out, "Use ninja"));

    const char* create = R"({"action":"create","name":"ninja-build","description":"Build with ninja","content":"Run cmake -G Ninja."})";
    r = run_sledge({"--workspace", ws.str(), "tool", "manage_skill", create});  // asks first, and nobody answers
    CHECK_EQ(r.exit_code, 1);
    CHECK(contains(r.err, "not approved"));
    CHECK(!path_exists(ws.sub(".sledge/skills/ninja-build/SKILL.md")));
    r = run_sledge({"--workspace", ws.str(), "--yes", "tool", "manage_skill", create});
    CHECK(r.ok());
    CHECK(path_exists(ws.sub(".sledge/skills/ninja-build/SKILL.md")));
    r = run_sledge({"--workspace", ws.str(), "tool", "read_skill", R"({"name":"ninja-build"})"});
    CHECK(r.ok());
    CHECK(contains(r.out, "Run cmake -G Ninja."));
    r = run_sledge({"--workspace", ws.str(), "tools"});
    CHECK(r.ok());
    for (const char* name : {"save_lesson", "list_lessons", "manage_skill"}) CHECK(contains(r.out, name));
}

TEST(themes_switch_and_mono_disables_color) {
    term::init(false);
    for (const char* name : {"default", "nord", "amber", "high-contrast", "mono"}) {
        CHECK(term::set_theme(name));
        CHECK_EQ(term::theme_name(), std::string(name));
    }
    CHECK(!term::set_theme("unknown-theme"));
    CHECK(term::set_theme("default"));
}

TEST(save_config_persists_settings_privately_and_keeps_profiles) {
    Scratch dir("cfg-save");
    const std::string cfg_path = dir.sub("sledge/config.json");
    const std::string auth_path = dir.sub("sledge/auth.json");
    dir.write("sledge/config.json", R"({"profiles":{"fast":{"provider":"local","model":"3b"}},"custom_key":"keep"})");

    Config cfg;
    cfg.config_path = cfg_path;
    cfg.auth_path = auth_path;
    CHECK(!is_first_run(cfg));
    cfg.theme = "nord";
    cfg.show_thinking = false;
    cfg.fallback_models = {"local/3b", "ollama/qwen"};
    cfg.approval = "auto";
    std::string err;
    REQUIRE(save_config(cfg, cfg_path, &err, {"theme", "show_thinking", "fallback_models", "approval"}));
    CHECK(err.empty());

    struct stat st {};
    REQUIRE(::stat(cfg_path.c_str(), &st) == 0);
    CHECK_EQ(static_cast<unsigned>(st.st_mode & 0777), 0600u);

    const auto raw = read_text_file(cfg_path);
    REQUIRE(raw.has_value());
    const auto parsed = json::parse(*raw);
    REQUIRE(parsed.has_value());
    CHECK_EQ(parsed->get("theme").as_string(), std::string("nord"));
    CHECK(!parsed->get("show_thinking").as_bool());
    CHECK_EQ(parsed->get("approval").as_string(), std::string("auto"));
    CHECK_EQ(parsed->get("custom_key").as_string(), std::string("keep"));
    CHECK_EQ(parsed->get("profiles").get("fast").get("model").as_string(), std::string("3b"));
    REQUIRE(parsed->get("fallback_models").as_array().size() == 2);
    CHECK_EQ(parsed->get("fallback_models").as_array()[0].as_string(), std::string("local/3b"));
}

TEST(agent_falls_back_when_primary_provider_errors) {
    Scratch ws("fb-ws"), home("fb-home");
    int primary_hits = 0, fallback_hits = 0;
    TestServer primary_srv;
    primary_srv.server.route("POST", "/v1/chat/completions", [&](const http::Request&, http::ResponseWriter& rw) {
        ++primary_hits;
        rw.send_json(500, R"({"error":{"message":"primary down"}})");
    });
    REQUIRE(primary_srv.start());

    TestServer fallback_srv;
    fallback_srv.server.route("POST", "/v1/chat/completions", [&](const http::Request&, http::ResponseWriter& rw) {
        ++fallback_hits;
        rw.send_json(200,
                     R"({"choices":[{"message":{"role":"assistant","content":"recovered via fallback"},"finish_reason":"stop"}]})");
    });
    REQUIRE(fallback_srv.start());

    Config cfg;
    cfg.save_sessions = false;
    cfg.auth_path = home.sub("auth.json");
    cfg.llm.provider = "local";
    cfg.llm.api_url = strf("http://127.0.0.1:%d/v1/chat/completions", primary_srv.server.port());
    cfg.llm.model = "primary-m";
    cfg.llm.stream = false;
    cfg.llm.tool_mode = "native";
    cfg.profiles = json::obj({{"backup", json::obj({{"provider", "local"},
                                                    {"api_url", strf("http://127.0.0.1:%d/v1/chat/completions", fallback_srv.server.port())},
                                                    {"model", "backup-m"},
                                                    {"stream", false}})}});
    cfg.fallback_models = {"backup"};

    const tools::ToolRegistry reg = tools::build_default_registry();
    const DeviceShell shell;
    const tools::Workspace workspace(ws.str());
    ag::Agent agent(cfg, reg, shell, workspace);
    Recorder rec;
    const ag::RunResult res = agent.run("hello", rec, nullptr);
    primary_srv.stop();
    fallback_srv.stop();

    CHECK(res.error.empty());
    CHECK_EQ(res.final_text, std::string("recovered via fallback"));
    CHECK(primary_hits >= 1);
    CHECK_EQ(fallback_hits, 1);
    bool saw_notice = false;
    for (const std::string& n : rec.notices) {
        if (contains(n, "falling back") || contains(n, "backup")) saw_notice = true;
    }
    CHECK(saw_notice);
}

TEST(cli_settings_persists_theme_and_fallback) {
    if (cli_binary().empty()) return;
    Scratch home("cli-set-home"), ws("cli-set-ws");
    CliEnv env(home.str());
    proc::Result r = run_sledge({"--workspace", ws.str(), "settings", "theme", "amber"});
    CHECK(r.ok());
    r = run_sledge({"--workspace", ws.str(), "settings", "fallback", "local/3b"});
    CHECK(r.ok());
    const auto raw = read_text_file(home.sub(".config/sledge/config.json"));
    REQUIRE(raw.has_value());
    CHECK(contains(*raw, "\"amber\""));
    CHECK(contains(*raw, "\"local/3b\""));
}

TEST(cli_update_check_reads_release_api) {
    if (cli_binary().empty()) return;
    Scratch home("cli-upd-home"), ws("cli-upd-ws");
    CliEnv env(home.str());
    std::string tag = "v9.9.9";
    TestServer api;
    api.server.route("GET", "/latest", [&](const http::Request&, http::ResponseWriter& w) {
        w.send_json(200, std::string(R"({"tag_name":")") + tag + R"(","assets":[]})");
    });
    REQUIRE(api.start());
    const ScopedEnv upd("SLEDGE_UPDATE_API", strf("http://127.0.0.1:%d/latest", api.server.port()));

    // Newer release available
    proc::Result r = run_sledge({"--workspace", ws.str(), "update", "--check"});
    CHECK(r.ok());
    CHECK(contains(r.out, "update available:"));
    CHECK(contains(r.out, "9.9.9"));

    // Equal release is up to date
    tag = std::string("v") + SLEDGE_VERSION;
    r = run_sledge({"--workspace", ws.str(), "update", "--check"});
    CHECK(r.ok());
    CHECK(contains(r.out, "up to date:"));

    // Older release is refused as a downgrade even with --force
    tag = "v0.1.0";
    r = run_sledge({"--workspace", ws.str(), "update", "--force"});
    CHECK(r.ok());
    CHECK(contains(r.out, "refusing downgrade"));
}

TEST_MAIN()
