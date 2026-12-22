// Agent harness features: Muse Glimmer tool calls and reasoning, persistent sessions, project context
// (AGENTS.md / SLEDGE.md), glob_files, todo_list, read_file ranges, the git tools, and the /compact and /undo
// history operations. The agent-loop tests run against a scripted local model server.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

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
#include "server/web_ui.hpp"
#include "test_framework.hpp"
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

TEST_MAIN()
