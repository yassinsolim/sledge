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

private:
    std::vector<ToolSpec> tools_;
};

ToolRegistry build_default_registry();

// Validates `args` against a schema's required fields and coerces loosely typed
// values ("5" -> 5, "true" -> true, a JSON array in a string -> the array) that small local models tend to emit.
json::Value coerce_arguments(const json::Value& schema, const json::Value& args, std::string* error);

}  // namespace sledge::tools
