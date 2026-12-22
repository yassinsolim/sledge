#include "agent/tool_calls.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <random>

#include "core/util.hpp"

namespace sledge::agent {

namespace {

std::string strip_fences(std::string_view s) {
    s = trim(s);
    if (s.rfind("<|python_tag|>", 0) == 0) s = trim(s.substr(14));
    if (s.rfind("```", 0) == 0) {
        const size_t nl = s.find('\n');
        s = nl == std::string_view::npos ? std::string_view() : s.substr(nl + 1);
        const size_t close = s.rfind("```");
        if (close != std::string_view::npos) s = s.substr(0, close);
    }
    return std::string(trim(s));
}

// First balanced {...} or [...] in `s`, honoring JSON strings.
std::string_view first_balanced(std::string_view s) {
    const size_t start = s.find_first_of("{[");
    if (start == std::string_view::npos) return {};
    int depth = 0;
    bool in_string = false;
    bool escape = false;
    for (size_t i = start; i < s.size(); ++i) {
        const char c = s[i];
        if (in_string) {
            if (escape) {
                escape = false;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            if (--depth == 0) return s.substr(start, i - start + 1);
        }
    }
    return {};
}

std::string pythonish_to_json(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        auto word_at = [&](std::string_view w) {
            if (s.substr(i, w.size()) != w) return false;
            const bool left_ok = i == 0 || !(std::isalnum(static_cast<unsigned char>(s[i - 1])) || s[i - 1] == '_');
            const size_t e = i + w.size();
            const bool right_ok = e >= s.size() || !(std::isalnum(static_cast<unsigned char>(s[e])) || s[e] == '_');
            return left_ok && right_ok;
        };
        if (c == '\'') {
            out.push_back('"');
        } else if (word_at("True")) {
            out += "true";
            i += 3;
        } else if (word_at("False")) {
            out += "false";
            i += 4;
        } else if (word_at("None")) {
            out += "null";
            i += 3;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

json::Value scalar_or_string(std::string_view raw) {
    const std::string_view t = trim(raw);
    if (t == "true") return json::Value(true);
    if (t == "false") return json::Value(false);
    if (t == "null") return json::Value();
    if (!t.empty() && (std::isdigit(static_cast<unsigned char>(t[0])) || t[0] == '-')) {
        if (auto v = json::parse(t); v && v->is_number()) return *v;
    }
    return json::Value(std::string(raw));
}

ToolCall parse_function_block(std::string_view block) {
    // <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>
    ToolCall call;
    call.id = new_call_id();
    call.arguments = json::Value::object();
    const size_t start = block.find("<function=");
    if (start == std::string_view::npos) {
        call.error = "malformed <function=...> block";
        return call;
    }
    const size_t name_end = block.find('>', start);
    if (name_end == std::string_view::npos) {
        call.error = "malformed <function=...> block";
        return call;
    }
    call.name = std::string(trim(block.substr(start + 10, name_end - start - 10)));
    size_t pos = name_end + 1;
    while (true) {
        const size_t p = block.find("<parameter=", pos);
        if (p == std::string_view::npos) break;
        const size_t key_end = block.find('>', p);
        if (key_end == std::string_view::npos) break;
        const std::string key(trim(block.substr(p + 11, key_end - p - 11)));
        size_t value_end = block.find("</parameter>", key_end);
        const size_t next_param = block.find("<parameter=", key_end);
        const size_t fn_end = block.find("</function>", key_end);
        if (value_end == std::string_view::npos || (next_param != std::string_view::npos && next_param < value_end)) {
            value_end = std::min(next_param, fn_end);
        }
        if (value_end == std::string_view::npos) value_end = block.size();
        std::string_view value = block.substr(key_end + 1, value_end - key_end - 1);
        if (!value.empty() && value.front() == '\n') value.remove_prefix(1);
        if (!value.empty() && value.back() == '\n') value.remove_suffix(1);
        call.arguments.set(key, scalar_or_string(value));
        pos = value_end;
    }
    if (call.name.empty()) call.error = "tool call without a function name";
    return call;
}

void append_json_calls(const json::Value& v, std::vector<ToolCall>& out) {
    if (v.is_array()) {
        for (const json::Value& item : v.as_array()) append_json_calls(item, out);
        return;
    }
    ToolCall call;
    call.id = new_call_id();
    if (!v.is_object()) {
        call.error = "tool call is not a JSON object";
        out.push_back(std::move(call));
        return;
    }
    const json::Value& fn = v.get("function");
    call.name = v.get("name").is_string() ? v.get("name").as_string() : fn.get("name").as_string();
    const json::Value* args = v.find("arguments");
    if (!args) args = v.find("parameters");
    if (!args && fn.is_object()) args = fn.find("arguments");
    if (!args || args->is_null()) {
        call.arguments = json::Value::object();
    } else if (args->is_string()) {
        std::string err;
        const std::string& s = args->as_string();
        auto parsed = trim(s).empty() ? std::optional<json::Value>(json::Value::object()) : parse_lenient_json(s, &err);
        if (parsed && parsed->is_object()) {
            call.arguments = *parsed;
        } else {
            call.error = "arguments are not a JSON object: " + (err.empty() ? s : err);
        }
    } else if (args->is_object()) {
        call.arguments = *args;
    } else {
        call.error = "arguments must be a JSON object";
    }
    if (call.name.empty() && call.error.empty()) call.error = "tool call without a name";
    out.push_back(std::move(call));
}

void parse_call_body(std::string_view inner, std::vector<ToolCall>& out) {
    if (inner.find("<function=") != std::string_view::npos) {
        out.push_back(parse_function_block(inner));
        return;
    }
    std::string err;
    auto v = parse_lenient_json(inner, &err);
    if (!v) {
        ToolCall call;
        call.id = new_call_id();
        call.error = "could not parse <tool_call> JSON: " + err;
        out.push_back(std::move(call));
        return;
    }
    append_json_calls(*v, out);
}

}  // namespace

std::string new_call_id() {
    static std::atomic<uint64_t> counter{0};
    thread_local std::mt19937_64 rng{std::random_device{}() ^ (static_cast<uint64_t>(monotonic_ns()) << 1)};
    return strf("call_%08llx%04llx", static_cast<unsigned long long>(rng() & 0xFFFFFFFFull),
                static_cast<unsigned long long>(counter.fetch_add(1) & 0xFFFF));
}

std::optional<json::Value> parse_lenient_json(std::string_view text, std::string* error) {
    const std::string cleaned = strip_fences(text);
    json::ParseOptions opt;
    opt.allow_trailing_commas = true;
    opt.allow_comments = true;
    json::ParseError err;
    if (auto v = json::parse(cleaned, &err, opt)) return v;
    const std::string_view inner = first_balanced(cleaned);
    if (!inner.empty()) {
        if (auto v = json::parse(inner, nullptr, opt)) return v;
    }
    if (cleaned.find('"') == std::string::npos && cleaned.find('\'') != std::string::npos) {
        if (auto v = json::parse(pythonish_to_json(inner.empty() ? std::string_view(cleaned) : inner), nullptr, opt)) {
            return v;
        }
    }
    if (error) *error = err.to_string();
    return std::nullopt;
}

std::vector<ToolCall> parse_openai_tool_calls(const json::Value& tool_calls) {
    std::vector<ToolCall> out;
    for (const json::Value& tc : tool_calls.as_array()) {
        const size_t before = out.size();
        append_json_calls(tc, out);
        if (out.size() > before && tc.get("id").is_string() && !tc.get("id").as_string().empty()) {
            out.back().id = tc.get("id").as_string();
        }
    }
    return out;
}

bool has_tool_call_markup(std::string_view content) {
    return content.find("<tool_call>") != std::string_view::npos || content.find("<function=") != std::string_view::npos;
}

std::pair<std::string, std::string> split_think(std::string_view content) {
    const size_t open = content.find("<think>");
    const size_t close = content.find("</think>");
    if (close != std::string_view::npos && (open == std::string_view::npos || open > close)) {
        // The chat template opened <think> in the prompt; only the close tag is in the output.
        return {std::string(trim(content.substr(0, close))), std::string(trim(content.substr(close + 8)))};
    }
    if (open == std::string_view::npos) return {std::string(), std::string(content)};
    const size_t end = content.find("</think>", open);
    if (end == std::string_view::npos) {
        return {std::string(trim(content.substr(open + 7))), std::string(trim(content.substr(0, open)))};
    }
    std::string rest(content.substr(0, open));
    rest.append(content.substr(end + 8));
    return {std::string(trim(content.substr(open + 7, end - open - 7))), std::string(trim(rest))};
}

XmlExtraction extract_xml_tool_calls(std::string_view content, const std::vector<std::string>& known_tools) {
    XmlExtraction out;
    auto [reasoning, rest] = split_think(content);
    out.reasoning = std::move(reasoning);
    std::string text;
    size_t pos = 0;
    while (pos < rest.size()) {
        const size_t tc = rest.find("<tool_call>", pos);
        const size_t fn = rest.find("<function=", pos);
        const size_t start = std::min(tc, fn);
        if (start == std::string::npos) {
            text.append(rest, pos, std::string::npos);
            break;
        }
        text.append(rest, pos, start - pos);
        if (start == tc) {
            const size_t inner_start = tc + 11;
            const size_t end = rest.find("</tool_call>", inner_start);
            const std::string_view inner =
                std::string_view(rest).substr(inner_start, end == std::string::npos ? std::string::npos : end - inner_start);
            parse_call_body(inner, out.calls);
            pos = end == std::string::npos ? rest.size() : end + 12;
        } else {
            const size_t end = rest.find("</function>", fn);
            const size_t stop = end == std::string::npos ? rest.size() : end + 11;
            out.calls.push_back(parse_function_block(std::string_view(rest).substr(fn, stop - fn)));
            pos = stop;
            // Swallow a dangling </tool_call> that closes an unopened wrapper.
            const size_t next = rest.find_first_not_of(" \t\r\n", pos);
            if (next != std::string::npos && rest.compare(next, 12, "</tool_call>") == 0) pos = next + 12;
        }
    }
    out.text = std::string(trim(text));

    if (out.calls.empty() && !known_tools.empty()) {
        const std::string candidate = strip_fences(out.text);
        if (!candidate.empty() && (candidate.front() == '{' || candidate.front() == '[')) {
            if (auto v = parse_lenient_json(candidate)) {
                std::vector<ToolCall> calls;
                append_json_calls(*v, calls);
                bool all_known = !calls.empty();
                for (const ToolCall& c : calls) {
                    bool known = false;
                    for (const std::string& k : known_tools) known = known || c.name == k;
                    all_known = all_known && known && c.error.empty();
                }
                if (all_known) {
                    out.calls = std::move(calls);
                    out.text.clear();
                }
            }
        }
    }
    return out;
}

StreamFilter::StreamFilter(Sink content, Sink reasoning) : content_(std::move(content)), reasoning_(std::move(reasoning)) {}

void StreamFilter::emit(std::string_view s) {
    if (!s.empty() && content_) content_(s);
}

void StreamFilter::feed(std::string_view text) {
    static const std::pair<std::string_view, std::string_view> kTags[] = {
        {"<think>", "</think>"},
        {"<tool_call>", "</tool_call>"},
        {"<function=", "</function>"},
    };
    pending_.append(text);
    while (!pending_.empty()) {
        if (mode_ == Mode::Text) {
            const size_t lt = pending_.find('<');
            if (lt == std::string::npos) {
                emit(pending_);
                pending_.clear();
                return;
            }
            emit(std::string_view(pending_).substr(0, lt));
            pending_.erase(0, lt);
            bool matched = false;
            bool partial = false;
            for (const auto& [open, close] : kTags) {
                if (pending_.compare(0, open.size(), open) == 0) {
                    pending_.erase(0, open.size());
                    mode_ = open == "<think>" ? Mode::Think : Mode::ToolCall;
                    close_tag_ = std::string(close);
                    matched = true;
                    break;
                }
                if (pending_.size() < open.size() && open.compare(0, pending_.size(), pending_) == 0) partial = true;
            }
            if (matched) continue;
            constexpr std::string_view kStrayClose = "</think>";
            if (pending_.compare(0, kStrayClose.size(), kStrayClose) == 0) {
                pending_.erase(0, kStrayClose.size());
                continue;
            }
            if (pending_.size() < kStrayClose.size() && kStrayClose.compare(0, pending_.size(), pending_) == 0) {
                partial = true;
            }
            if (partial) return;  // wait for more bytes
            emit("<");
            pending_.erase(0, 1);
            continue;
        }
        const size_t end = pending_.find(close_tag_);
        if (end != std::string::npos) {
            if (mode_ == Mode::Think && reasoning_ && end > 0) reasoning_(std::string_view(pending_).substr(0, end));
            pending_.erase(0, end + close_tag_.size());
            mode_ = Mode::Text;
            continue;
        }
        const size_t keep = std::min(pending_.size(), close_tag_.size() - 1);
        const size_t flush = pending_.size() - keep;
        if (mode_ == Mode::Think && reasoning_ && flush > 0) reasoning_(std::string_view(pending_).substr(0, flush));
        pending_.erase(0, flush);
        return;
    }
}

void StreamFilter::finish() {
    if (mode_ == Mode::Text) {
        emit(pending_);
    } else if (mode_ == Mode::Think && reasoning_ && !pending_.empty()) {
        reasoning_(pending_);
    }
    pending_.clear();
    mode_ = Mode::Text;
}

std::string render_tools_prompt(const json::Value& openai_tools) {
    std::string out =
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const json::Value& t : openai_tools.as_array()) out += t.dump() + "\n";
    out +=
        "</tools>\n\nFor each function call, return a json object with function name and arguments within "
        "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
        "</tool_call>\n\nTool results come back inside <tool_response></tool_response> tags. When you have what you "
        "need, answer the user directly without a tool call.";
    return out;
}

std::string render_tool_call_xml(const ToolCall& call) {
    json::Value v = json::obj({{"name", call.name}, {"arguments", call.arguments.is_null() ? json::Value::object() : call.arguments}});
    return "<tool_call>\n" + v.dump() + "\n</tool_call>";
}

}  // namespace sledge::agent
