#include "agent/tool_calls.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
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

// JSON Schema "type" of parameter `param` of `tool`, or "" when the schema does not say.
std::string param_type(const json::Value& schemas, std::string_view tool, std::string_view param) {
    for (const json::Value& t : schemas.as_array()) {
        const json::Value& fn = t.get("function");
        if (fn.get("name").as_string() != tool) continue;
        const json::Value& type = fn.get("parameters").get("properties").get(param).get("type");
        if (type.is_string()) return type.as_string();
        for (const json::Value& alt : type.as_array()) {  // ["string", "null"]
            if (alt.is_string() && alt.as_string() != "null") return alt.as_string();
        }
        return {};
    }
    return {};
}

// A parameter written as text inside an XML-style call. The schema type decides how to read it; without
// one the value is guessed (see parse_inline_tool_calls). Text that does not fit its type stays a string,
// and the registry reports the mismatch when the call runs.
json::Value interpret_value(std::string_view raw, std::string_view type) {
    const std::string_view t = trim(raw);
    if (type == "string") return json::Value(std::string(raw));
    if (type == "boolean") {
        const std::string lower = to_lower(t);
        if (lower == "true" || lower == "yes" || lower == "1") return json::Value(true);
        if (lower == "false" || lower == "no" || lower == "0") return json::Value(false);
    } else if (type == "integer" || type == "number") {
        const auto d = parse_double(t);
        if (d && std::isfinite(*d)) {
            if (*d == std::floor(*d) && std::fabs(*d) < 9e15) return json::Value(static_cast<int64_t>(*d));
            return json::Value(*d);
        }
    } else if (type == "array" || type == "object") {
        auto v = parse_lenient_json(t);
        if (v && (type == "array" ? v->is_array() : v->is_object())) return *v;
    } else {
        if (t == "true") return json::Value(true);
        if (t == "false") return json::Value(false);
        if (t == "null") return json::Value();
        if (!t.empty() && (std::isdigit(static_cast<unsigned char>(t[0])) || t[0] == '-')) {
            auto v = json::parse(t);
            if (v && v->is_number() && v->dump() == t) return *v;  // "3.10" is text, not 3.1
        }
        if (!t.empty() && (t[0] == '[' || t[0] == '{')) {
            auto v = parse_lenient_json(t);
            if (v && (v->is_array() || v->is_object())) return *v;
        }
    }
    return json::Value(std::string(raw));
}

ToolCall parse_function_block(std::string_view block, const json::Value& schemas) {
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
        call.arguments.set(key, interpret_value(value, param_type(schemas, call.name, key)));
        pos = value_end;
    }
    if (call.name.empty()) call.error = "tool call without a function name";
    return call;
}

// ---- Muse Glimmer: <atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...

constexpr std::string_view kAtemCalls = "<atem:function_calls>";
constexpr std::string_view kAtemCallsEnd = "</atem:function_calls>";
constexpr std::string_view kAtemInvoke = "<atem:invoke";
constexpr std::string_view kAtemInvokeEnd = "</atem:invoke>";
constexpr std::string_view kAtemParam = "<atem:parameter";
constexpr std::string_view kAtemParamEnd = "</atem:parameter>";

bool starts_at(std::string_view s, size_t pos, std::string_view tag) {
    return s.size() >= pos + tag.size() && s.compare(pos, tag.size(), tag) == 0;
}

size_t skip_space(std::string_view s, size_t pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    return pos;
}

bool is_name_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-' || c == ':';
}

// Index of the '>' that ends the opening tag starting at `from`, skipping quoted attribute values.
size_t find_tag_end(std::string_view s, size_t from) {
    char quote = 0;
    for (size_t i = from; i < s.size(); ++i) {
        const char c = s[i];
        if (quote) {
            if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '>') {
            return i;
        }
    }
    return std::string_view::npos;
}

// Value of attribute `attr` in an opening tag, XML entities decoded.
std::optional<std::string> tag_attribute(std::string_view tag, std::string_view attr) {
    for (size_t at = tag.find(attr); at != std::string_view::npos; at = tag.find(attr, at + 1)) {
        if (at == 0 || !std::isspace(static_cast<unsigned char>(tag[at - 1]))) continue;
        size_t i = skip_space(tag, at + attr.size());
        if (i >= tag.size() || tag[i] != '=') continue;
        i = skip_space(tag, i + 1);
        if (i >= tag.size() || (tag[i] != '"' && tag[i] != '\'')) continue;
        const char quote = tag[i++];
        const size_t close = tag.find(quote, i);
        if (close == std::string_view::npos) return std::nullopt;
        return xml_unescape(tag.substr(i, close - i));
    }
    return std::nullopt;
}

// `text` has "<atem:invoke" at `start`. Appends the call and returns the index after the element.
size_t parse_atem_invoke(std::string_view text, size_t start, const json::Value& schemas, std::vector<ToolCall>& out) {
    ToolCall call;
    call.id = new_call_id();
    call.arguments = json::Value::object();
    const auto finish = [&](size_t end) {
        if (call.name.empty() && call.error.empty()) call.error = "tool call without a name";
        out.push_back(std::move(call));
        return end;
    };
    const size_t tag_end = find_tag_end(text, start);
    if (tag_end == std::string_view::npos) {
        call.error = "unterminated <atem:invoke> tag; the reply was probably cut off";
        return finish(text.size());
    }
    const std::string_view tag = text.substr(start, tag_end - start);
    if (auto name = tag_attribute(tag, "name")) call.name = std::string(trim(*name));
    size_t pos = tag_end + 1;
    if (!tag.empty() && tag.back() == '/') return finish(pos);  // <atem:invoke name="x"/>
    while (true) {
        pos = skip_space(text, pos);
        if (pos >= text.size()) break;
        if (starts_at(text, pos, kAtemInvokeEnd)) {
            pos += kAtemInvokeEnd.size();
            break;
        }
        if (!starts_at(text, pos, kAtemParam)) {
            if (starts_at(text, pos, kAtemCallsEnd) || starts_at(text, pos, kAtemInvoke)) break;  // invoke left open
            const size_t next = text.find('<', pos + 1);  // stray text between parameters
            pos = next == std::string_view::npos ? text.size() : next;
            continue;
        }
        const size_t ptag_end = find_tag_end(text, pos);
        if (ptag_end == std::string_view::npos) {
            call.error = "unterminated <atem:parameter> tag; the reply was probably cut off";
            pos = text.size();
            break;
        }
        const std::string_view ptag = text.substr(pos, ptag_end - pos);
        const std::optional<std::string> key = tag_attribute(ptag, "name");
        const size_t value_start = ptag_end + 1;
        std::string_view raw;
        if (!ptag.empty() && ptag.back() == '/') {  // <atem:parameter name="x"/>: empty value
            pos = value_start;
        } else {
            size_t value_end = text.find(kAtemParamEnd, value_start);
            size_t next = value_end == std::string_view::npos ? value_end : value_end + kAtemParamEnd.size();
            if (value_end == std::string_view::npos) {
                // A forgotten closing tag ends at the next tag; running off the end means a cut-off reply.
                value_end = std::min(text.find(kAtemParam, value_start), text.find(kAtemInvokeEnd, value_start));
                next = value_end;
            }
            if (value_end == std::string_view::npos) {
                call.error = "<atem:parameter name=\"" + key.value_or("?") +
                             "\"> is never closed; the reply was probably cut off (max_tokens). Repeat the call with "
                             "less text per call";
                pos = text.size();
                break;
            }
            raw = text.substr(value_start, value_end - value_start);
            pos = next;
        }
        if (!key || key->empty()) {
            if (call.error.empty()) call.error = "<atem:parameter> without a name";
        } else {
            call.arguments.set(*key, interpret_value(xml_unescape(raw), param_type(schemas, call.name, *key)));
        }
    }
    return finish(pos);
}

// `start` points at "<atem:function_calls>" or at a bare "<atem:invoke". Returns the index after the block.
size_t parse_atem_region(std::string_view text, size_t start, const json::Value& schemas, std::vector<ToolCall>& out) {
    size_t pos = starts_at(text, start, kAtemCalls) ? start + kAtemCalls.size() : start;
    const bool wrapped = pos != start;
    while (true) {
        pos = skip_space(text, pos);
        if (pos >= text.size()) return text.size();
        if (starts_at(text, pos, kAtemCallsEnd)) return pos + kAtemCallsEnd.size();
        if (!starts_at(text, pos, kAtemInvoke)) return pos;  // text we do not understand stays visible
        pos = parse_atem_invoke(text, pos, schemas, out);
        if (!wrapped) return pos;
    }
}

// After a call block: the end-of-message tokens Muse writes, and a closing tag left over from a missing opener.
size_t skip_end_tokens(const std::string& s, size_t pos) {
    static constexpr std::string_view kTokens[] = {"<|eom|>", "<|eot|>", kAtemCallsEnd};
    while (true) {
        const size_t next = s.find_first_not_of(" \t\r\n", pos);
        if (next == std::string::npos) return pos;
        bool matched = false;
        for (const std::string_view tok : kTokens) {
            if (s.compare(next, tok.size(), tok) == 0) {
                pos = next + tok.size();
                matched = true;
                break;
            }
        }
        if (!matched) return pos;
    }
}

// Drops the "<|start|>assistant to=NAME<|message|>" header a raw Muse reply puts in front of a call.
void strip_call_header(std::string& text) {
    constexpr std::string_view kMessage = "<|message|>";
    constexpr std::string_view kStart = "<|start|>assistant";
    size_t end = text.size();
    while (end > 0 && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    if (end < kMessage.size() || text.compare(end - kMessage.size(), kMessage.size(), kMessage) != 0) return;
    size_t name = end - kMessage.size();
    while (name > 0 && is_name_char(text[name - 1])) --name;
    if (name < 3 || text.compare(name - 3, 3, "to=") != 0) return;
    size_t at = name - 3;
    while (at > 0 && text[at - 1] == ' ') --at;
    if (at >= kStart.size() && text.compare(at - kStart.size(), kStart.size(), kStart) == 0) at -= kStart.size();
    text.erase(at);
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

void parse_call_body(std::string_view inner, const json::Value& schemas, std::vector<ToolCall>& out) {
    if (inner.find("<function=") != std::string_view::npos) {
        out.push_back(parse_function_block(inner, schemas));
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
    return content.find("<tool_call>") != std::string_view::npos || content.find("<function=") != std::string_view::npos ||
           content.find(kAtemCalls) != std::string_view::npos || content.find(kAtemInvoke) != std::string_view::npos;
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

InlineExtraction parse_inline_tool_calls(std::string_view content, const std::vector<std::string>& known_tools,
                                         const json::Value& tool_schemas) {
    InlineExtraction out;
    auto [reasoning, rest] = split_think(content);
    out.reasoning = std::move(reasoning);
    std::string text;
    size_t pos = 0;
    while (pos < rest.size()) {
        const size_t tc = rest.find("<tool_call>", pos);
        const size_t fn = rest.find("<function=", pos);
        const size_t atem = std::min(rest.find(kAtemCalls, pos), rest.find(kAtemInvoke, pos));
        const size_t start = std::min({tc, fn, atem});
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
            parse_call_body(inner, tool_schemas, out.calls);
            pos = end == std::string::npos ? rest.size() : end + 12;
        } else if (start == fn) {
            const size_t end = rest.find("</function>", fn);
            const size_t stop = end == std::string::npos ? rest.size() : end + 11;
            out.calls.push_back(parse_function_block(std::string_view(rest).substr(fn, stop - fn), tool_schemas));
            pos = stop;
            // Swallow a dangling </tool_call> that closes an unopened wrapper.
            const size_t next = rest.find_first_not_of(" \t\r\n", pos);
            if (next != std::string::npos && rest.compare(next, 12, "</tool_call>") == 0) pos = next + 12;
        } else {
            strip_call_header(text);
            pos = skip_end_tokens(rest, parse_atem_region(rest, start, tool_schemas, out.calls));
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
        {kAtemCalls, kAtemCallsEnd},
        {kAtemInvoke, kAtemInvokeEnd},
    };
    // Closing tags whose opener the model left out.
    static constexpr std::string_view kStrayCloses[] = {"</think>", kAtemCallsEnd};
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
            bool stray = false;
            for (const std::string_view close : kStrayCloses) {
                if (pending_.compare(0, close.size(), close) == 0) {
                    pending_.erase(0, close.size());
                    stray = true;
                    break;
                }
                if (pending_.size() < close.size() && close.compare(0, pending_.size(), pending_) == 0) partial = true;
            }
            if (stray) continue;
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
