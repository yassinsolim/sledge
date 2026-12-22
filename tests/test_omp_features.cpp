// Agent harness features: Muse Glimmer tool calls and reasoning, persistent sessions, project context
// (AGENTS.md / SLEDGE.md), glob_files, todo_list, read_file ranges, the git tools, the /compact and /undo history
// operations, session branches (/branch, /tree), executable extensions, packages and the headless JSON-RPC mode.
// The agent-loop tests run against a scripted local model server; the CLI tests run the built `sledge` binary.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "agent/agent_loop.hpp"
#include "agent/config.hpp"
#include "agent/llm_client.hpp"
#include "agent/prompts.hpp"
#include "agent/session.hpp"
#include "agent/tool_calls.hpp"
#include "core/device_shell.hpp"
#include "core/http.hpp"
#include "core/process.hpp"
#include "core/util.hpp"
#include "server/rpc.hpp"
#include "server/web_ui.hpp"
#include "test_framework.hpp"
#include "tools/extensions.hpp"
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
    CHECK(!cfg.show_reasoning);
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
  "timeout_sec": 1,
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
    CHECK(contains(r.data["error"].as_string(), "extension proto timed out after 1 s"));
    CHECK(monotonic_ms() - before < 4000);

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
        for (const char* name : {"XDG_DATA_HOME", "XDG_CONFIG_HOME", "SLEDGE_CONFIG", "SLEDGE_PROFILE", "SLEDGE_PROVIDER",
                                 "SLEDGE_API_URL", "SLEDGE_API_KEY", "SLEDGE_MODEL", "SLEDGE_TOOL_MODE",
                                 "SLEDGE_REASONING_EFFORT", "SLEDGE_PRIVILEGE", "SLEDGE_WORKSPACE", "SLEDGE_APPROVAL",
                                 "SLEDGE_ADB_SERIAL"}) {
            cleared_.push_back(std::make_unique<ScopedEnv>(name, std::string(), true));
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

TEST_MAIN()
