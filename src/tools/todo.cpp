#include "tools/todo.hpp"

#include <algorithm>
#include <cctype>
#include <optional>

#include "core/term.hpp"
#include "core/util.hpp"

namespace sledge::tools {

namespace {

constexpr size_t kMaxItems = 50;
constexpr size_t kMaxText = 200;

json::Value error(std::string msg) { return json::obj({{"error", std::move(msg)}}); }

const char* status_name(TodoStatus s) {
    switch (s) {
        case TodoStatus::Pending: return "pending";
        case TodoStatus::InProgress: return "in_progress";
        case TodoStatus::Done: return "done";
    }
    return "pending";
}

TodoStatus status_from(std::string_view s) {
    if (s == "done" || s == "completed") return TodoStatus::Done;
    if (s == "in_progress" || s == "started") return TodoStatus::InProgress;
    return TodoStatus::Pending;
}

// One line with collapsed whitespace, capped in length.
std::string clean_text(std::string_view raw) {
    std::string out;
    bool space = false;
    for (char c : trim(raw)) {
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        if (c == ' ' && space) continue;
        space = c == ' ';
        out.push_back(c);
    }
    return std::string(utf8_prefix(out, kMaxText));
}

// "- task", "1. task", "[ ] task" and combinations such as "- [x] task".
std::string_view strip_list_marker(std::string_view line) {
    line = trim(line);
    while (true) {
        if (line.size() >= 2 && (line[0] == '-' || line[0] == '*' || line[0] == '+') && line[1] == ' ') {
            line = trim(line.substr(2));
            continue;
        }
        if (line.size() >= 3 && line[0] == '[' && line[2] == ']' && (line[1] == ' ' || line[1] == 'x' || line[1] == 'X')) {
            line = trim(line.substr(3));
            continue;
        }
        size_t digits = 0;
        while (digits < line.size() && std::isdigit(static_cast<unsigned char>(line[digits]))) ++digits;
        if (digits > 0 && digits + 1 < line.size() && (line[digits] == '.' || line[digits] == ')') && line[digits + 1] == ' ') {
            line = trim(line.substr(digits + 1));
            continue;
        }
        return line;
    }
}

// Task texts from `items`: an array of strings (or of {"text": ...} objects), or one string with a task per line.
std::vector<std::string> texts_from(const json::Value& v) {
    std::vector<std::string> out;
    const auto add = [&](std::string_view s) {
        std::string t = clean_text(strip_list_marker(s));
        if (!t.empty()) out.push_back(std::move(t));
    };
    if (v.is_array()) {
        for (const json::Value& item : v.as_array()) {
            if (item.is_string()) {
                add(item.as_string());
            } else if (item.is_object()) {
                for (const char* key : {"text", "task", "title", "content"}) {
                    if (item.get(key).is_string()) {
                        add(item.get(key).as_string());
                        break;
                    }
                }
            }
        }
    } else if (v.is_string()) {
        for (std::string_view line : split_lines(v.as_string())) add(line);
    }
    return out;
}

}  // namespace

size_t TodoList::done() const {
    size_t n = 0;
    for (const TodoItem& it : items_) n += it.status == TodoStatus::Done ? 1 : 0;
    return n;
}

void TodoList::clear() {
    items_.clear();
    next_id_ = 1;
}

TodoItem* TodoList::find(const json::Value& args, std::string* err) {
    const json::Value& idv = args.get("id");
    std::optional<int64_t> id;
    if (idv.is_number()) {
        id = idv.as_int();
    } else if (idv.is_string()) {
        id = parse_int(idv.as_string());
    }
    if (id) {
        for (TodoItem& it : items_) {
            if (it.id == *id) return &it;
        }
        *err = strf("there is no task %lld (the list has tasks 1-%d)", static_cast<long long>(*id), next_id_ - 1);
        return nullptr;
    }
    const std::string text = clean_text(args.get("text").is_string() ? args.get("text").as_string()
                                                                     : args.get("item").as_string());
    if (text.empty()) {
        *err = "name the task with `id` (its number) or `text`";
        return nullptr;
    }
    const std::string needle = to_lower(text);
    TodoItem* partial = nullptr;
    int partials = 0;
    for (TodoItem& it : items_) {
        const std::string hay = to_lower(it.text);
        if (hay == needle) return &it;
        if (hay.find(needle) != std::string::npos) {
            partial = &it;
            ++partials;
        }
    }
    if (partials == 1) return partial;
    *err = partials > 1 ? "`text` matches several tasks; use `id`" : "no task matches '" + text + "'; use `id`";
    return nullptr;
}

json::Value TodoList::apply(const json::Value& args) {
    const std::string action = to_lower(trim(args.get("action").as_string()));
    if (action == "init") {
        const std::vector<std::string> texts = texts_from(args.get("items"));
        if (texts.empty()) return error("init needs `items`: the tasks of the plan, in order");
        if (texts.size() > kMaxItems) return error(strf("at most %zu tasks: merge small steps", kMaxItems));
        items_.clear();
        next_id_ = 1;
        for (const std::string& t : texts) items_.push_back(TodoItem{next_id_++, t, TodoStatus::Pending});
    } else if (action == "add") {
        const std::string text = clean_text(args.get("text").is_string() ? args.get("text").as_string()
                                                                         : args.get("item").as_string());
        if (text.empty()) return error("add needs `text`: the new task");
        if (items_.size() >= kMaxItems) return error(strf("at most %zu tasks: finish or merge some first", kMaxItems));
        items_.push_back(TodoItem{next_id_++, text, TodoStatus::Pending});
    } else if (action == "start" || action == "done") {
        if (items_.empty()) return error("there is no todo list yet: call todo_list with action=init and items first");
        std::string err;
        TodoItem* item = find(args, &err);
        if (!item) return error(err);
        item->status = action == "start" ? TodoStatus::InProgress : TodoStatus::Done;
    } else if (action != "view") {
        return error("unknown action '" + action + "' (use init, add, start, done or view)");
    }
    json::Value out = to_json();
    out.set("action", action);
    if (action == "done") {
        bool found = false;
        for (const TodoItem& it : items_) {
            if (it.status == TodoStatus::Done) continue;
            out.set("next", json::obj({{"id", it.id}, {"text", it.text}}));
            found = true;
            break;
        }
        if (!found) out.set("all_done", true);
    }
    return out;
}

json::Value TodoList::to_json() const {
    json::Value items = json::Value::array();
    for (const TodoItem& it : items_) {
        items.push_back(json::obj({{"id", it.id}, {"text", it.text}, {"status", status_name(it.status)}}));
    }
    return json::obj({{"items", std::move(items)},
                      {"done", static_cast<int64_t>(done())},
                      {"total", static_cast<int64_t>(items_.size())}});
}

bool TodoList::from_json(const json::Value& v) {
    if (!v.get("items").is_array()) return false;
    std::vector<TodoItem> items;
    int next = 1;
    for (const json::Value& it : v.get("items").as_array()) {
        if (!it.get("text").is_string()) return false;
        TodoItem item;
        item.id = it.get("id").is_number() ? static_cast<int>(it.get("id").as_int()) : next;
        item.text = it.get("text").as_string();
        item.status = status_from(it.get("status").as_string());
        next = std::max(next, item.id) + 1;
        items.push_back(std::move(item));
    }
    items_ = std::move(items);
    next_id_ = next;
    return true;
}

std::string format_todos(const json::Value& list) {
    const json::Value& items = list.get("items");
    size_t done = 0;
    for (const json::Value& it : items.as_array()) done += it.get("status").as_string() == "done" ? 1 : 0;
    std::string out = "  " + term::bold(strf("todo %zu/%zu", done, items.size())) + "\n";
    for (const json::Value& it : items.as_array()) {
        const std::string& status = it.get("status").as_string();
        const std::string line = strf("[%c] %lld. %s", status == "done" ? 'x' : status == "in_progress" ? '>' : ' ',
                                      static_cast<long long>(it.get("id").as_int()), it.get("text").as_string().c_str());
        out += "    " + (status == "done" ? term::dim(line) : status == "in_progress" ? term::yellow(line) : line) + "\n";
    }
    return out;
}

std::string todos_markdown(const json::Value& list) {
    std::string out;
    for (const json::Value& it : list.get("items").as_array()) {
        const std::string& status = it.get("status").as_string();
        out += strf("- [%c] %lld. %s%s\n", status == "done" ? 'x' : ' ', static_cast<long long>(it.get("id").as_int()),
                    it.get("text").as_string().c_str(), status == "in_progress" ? " (in progress)" : "");
    }
    return out;
}

}  // namespace sledge::tools
