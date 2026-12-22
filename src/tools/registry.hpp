// Tool catalog shared by the agent loop, `sledge tool`, and the web UI.
#pragma once

#include <atomic>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "core/device_shell.hpp"
#include "core/json.hpp"
#include "tools/todo.hpp"
#include "tools/workspace.hpp"

namespace sledge::tools {

struct ToolEnv {
    const DeviceShell& shell;
    const Workspace& workspace;
    const std::atomic<bool>* cancel = nullptr;
    TodoList* todos = nullptr;  // the conversation's checklist (todo_list); null outside an agent conversation
};

struct ToolResult {
    bool ok = true;
    json::Value data;
    std::string summary;  // one line for terminal/web display
    int64_t elapsed_ms = 0;
};

struct ToolSpec {
    std::string name;
    std::string description;
    json::Value parameters;  // JSON Schema object
    std::function<json::Value(const json::Value& args, ToolEnv& env)> run;
    std::function<std::string(const json::Value& result)> summarize;
    // Returns a description of the side effect when the call needs user approval.
    std::function<std::string(const json::Value& args)> approval;
};

// ---- extensions: tools and hooks that come from executables (tools/extensions.hpp) ----------------------------

// A tool call as a hook sees it. `event` is "pre_tool" (before the call is approved and run) or "post_tool" (after
// it ran; `result` is what it returned).
struct HookEvent {
    std::string event;
    std::string tool;
    json::Value arguments;
    const ToolResult* result = nullptr;
};

struct HookReply {
    bool failed = false;  // the hook could not run or its answer made no sense; `error` says why
    std::string error;
    bool allow = true;  // pre_tool: false stops the call
    std::string reason;
    std::string notice;  // a line for the user
};

struct ToolHook {
    std::string extension;  // for messages
    std::string event;      // "pre_tool" or "post_tool"
    std::function<HookReply(const HookEvent& event, ToolEnv& env)> run;
};

// What the pre_tool hooks decided about one call.
struct HookVerdict {
    bool allow = true;
    std::string extension;  // who refused
    std::string reason;
    std::vector<std::string> notices;
};

// What an extension added to the registry (for /extensions and the RPC status).
struct ExtensionInfo {
    std::string name;
    std::string description;
    std::string source;  // "workspace", "global" or "package <name>"
    std::string dir;
    std::vector<std::string> tools;
    std::vector<std::string> hooks;
};

class ToolRegistry {
public:
    void add(ToolSpec spec);
    const ToolSpec* find(std::string_view name) const;
    const std::vector<ToolSpec>& tools() const { return tools_; }

    // [{"type":"function","function":{name, description, parameters}}]
    json::Value openai_tools() const;
    // Empty when the call needs no approval.
    std::string approval_reason(std::string_view name, const json::Value& args) const;
    ToolResult call(std::string_view name, const json::Value& args, ToolEnv& env) const;

    void add_hook(ToolHook hook);
    void add_extension(ExtensionInfo info);
    const std::vector<ExtensionInfo>& extensions() const { return extensions_; }
    // The pre_tool hooks in the order their extensions were added. The first one that refuses ends the check, and
    // so does one that fails to run: a gate that cannot answer does not wave calls through.
    HookVerdict run_pre_tool_hooks(std::string_view tool, const json::Value& args, ToolEnv& env) const;
    // The post_tool hooks; returns their notices (a hook that fails to run is reported as one).
    std::vector<std::string> run_post_tool_hooks(std::string_view tool, const json::Value& args,
                                                 const ToolResult& result, ToolEnv& env) const;

private:
    std::vector<ToolSpec> tools_;
    std::vector<ToolHook> hooks_;
    std::vector<ExtensionInfo> extensions_;
};

ToolRegistry build_default_registry();

// Validates `args` against a schema's required fields and coerces loosely typed
// values ("5" -> 5, "true" -> true, a JSON array in a string -> the array) that small local models tend to emit.
json::Value coerce_arguments(const json::Value& schema, const json::Value& args, std::string* error);

}  // namespace sledge::tools
