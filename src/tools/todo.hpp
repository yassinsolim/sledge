// The agent's task checklist (the `todo_list` tool): a plan the model writes down, starts item by item and
// ticks off, so multi-step work on a small model does not drift. The list lives in the conversation.
#pragma once

#include <string>
#include <vector>

#include "core/json.hpp"

namespace sledge::tools {

enum class TodoStatus { Pending, InProgress, Done };

struct TodoItem {
    int id = 0;
    std::string text;
    TodoStatus status = TodoStatus::Pending;
};

class TodoList {
public:
    // One todo_list call: {"action": "init" | "add" | "start" | "done" | "view", ...}. Returns the list (see
    // to_json) plus the action and, after "done", the next pending task; or {"error": ...} with the list unchanged.
    json::Value apply(const json::Value& args);

    // {"items": [{"id", "text", "status": "pending" | "in_progress" | "done"}], "done": n, "total": n}
    json::Value to_json() const;
    // Restores a list from to_json() output (a resumed session). False when `v` is not a todo list.
    bool from_json(const json::Value& v);

    void clear();
    bool empty() const { return items_.empty(); }
    size_t total() const { return items_.size(); }
    size_t done() const;
    const std::vector<TodoItem>& items() const { return items_; }

private:
    TodoItem* find(const json::Value& args, std::string* error);

    std::vector<TodoItem> items_;
    int next_id_ = 1;
};

// A checklist for terminals ("  [x] 1. ..." lines under a "todo 1/3" heading) from to_json() output.
std::string format_todos(const json::Value& list);
// The same as a Markdown task list.
std::string todos_markdown(const json::Value& list);

}  // namespace sledge::tools
