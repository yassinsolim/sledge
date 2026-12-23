#include "agent/llm_client.hpp"

#include <algorithm>

#include "agent/auth.hpp"
#include "core/http.hpp"
#include "core/util.hpp"

namespace sledge::agent {

namespace {

std::string text_of(const json::Value& content) {
    if (content.is_string()) return content.as_string();
    std::string out;
    for (const json::Value& part : content.as_array()) {
        if (part.get("type").as_string() == "text") out += part.get("text").as_string();
    }
    return out;
}

ToolCall finish_call(std::string id, std::string name, const std::string& raw_args) {
    ToolCall call;
    call.id = id.empty() ? new_call_id() : std::move(id);
    call.name = std::move(name);
    if (trim(raw_args).empty()) {
        call.arguments = json::Value::object();
    } else {
        std::string err;
        auto v = parse_lenient_json(raw_args, &err);
        if (v && v->is_object()) {
            call.arguments = *v;
        } else {
            call.arguments = json::Value::object();
            call.error = "arguments are not valid JSON: " + (err.empty() ? std::string("expected an object") : err);
        }
    }
    if (call.name.empty() && call.error.empty()) call.error = "tool call without a name";
    return call;
}

}  // namespace

const char* role_name(Role r) {
    switch (r) {
        case Role::System: return "system";
        case Role::User: return "user";
        case Role::Assistant: return "assistant";
        case Role::Tool: return "tool";
    }
    return "user";
}

std::string api_error_message(int status, std::string_view body) {
    std::string msg;
    if (auto v = json::parse(body)) {
        const json::Value& e = v->get("error");
        if (e.is_object()) {
            msg = e.get("message").as_string();
            if (msg.empty()) msg = e.dump();
        } else if (e.is_string()) {
            msg = e.as_string();
        } else if (v->get("message").is_string()) {
            msg = v->get("message").as_string();
        } else if (v->get("detail").is_string()) {
            msg = v->get("detail").as_string();
        }
    }
    if (msg.empty()) msg = std::string(utf8_prefix(trim(body), 500));
    return strf("HTTP %d: ", status) + msg;
}

// ---- streaming assembly --------------------------------------------------------------

void OpenAiStream::feed(const json::Value& chunk, const StreamSink* sink) {
    if (chunk.contains("error")) {
        const json::Value& e = chunk.get("error");
        result_.error = e.is_object() ? e.get("message").string_or(e.dump()) : e.dump();
        return;
    }
    for (const json::Value& choice : chunk.get("choices").as_array()) {
        const json::Value& delta = choice.contains("delta") ? choice.get("delta") : choice.get("message");
        const std::string content = text_of(delta.get("content"));
        if (!content.empty()) {
            result_.content += content;
            if (sink && sink->on_content) sink->on_content(content);
        }
        for (const char* key : {"reasoning_content", "reasoning", "reasoning_text"}) {
            const json::Value& r = delta.get(key);
            if (r.is_string() && !r.as_string().empty()) {
                result_.reasoning += r.as_string();
                if (sink && sink->on_reasoning) sink->on_reasoning(r.as_string());
                break;
            }
        }
        for (const json::Value& tc : delta.get("tool_calls").as_array()) {
            int64_t index;
            if (tc.get("index").is_number()) {
                index = tc.get("index").as_int();
            } else if (!tc.get("id").as_string().empty() || calls_.empty()) {
                index = static_cast<int64_t>(calls_.size());
            } else {
                index = calls_.rbegin()->first;
            }
            PartialCall& pc = calls_[index];
            if (!tc.get("id").as_string().empty()) pc.id = tc.get("id").as_string();
            const json::Value& fn = tc.get("function");
            if (fn.get("name").is_string() && pc.name.empty()) pc.name = fn.get("name").as_string();
            const json::Value& args = fn.get("arguments");
            if (args.is_string()) {
                pc.args += args.as_string();
            } else if (args.is_object()) {
                pc.args = args.dump();
            }
        }
        if (choice.get("finish_reason").is_string()) result_.finish_reason = choice.get("finish_reason").as_string();
    }
    const json::Value& usage = chunk.get("usage");
    if (usage.is_object()) {
        if (usage.get("prompt_tokens").is_number()) result_.prompt_tokens = usage.get("prompt_tokens").as_int();
        if (usage.get("completion_tokens").is_number()) result_.completion_tokens = usage.get("completion_tokens").as_int();
    }
}

ChatResult OpenAiStream::finish() {
    for (auto& [index, pc] : calls_) result_.tool_calls.push_back(finish_call(pc.id, pc.name, pc.args));
    calls_.clear();
    return std::move(result_);
}

void AnthropicStream::feed(const json::Value& event, const StreamSink* sink) {
    const std::string& type = event.get("type").as_string();
    if (type == "message_start") {
        const json::Value& usage = event.get("message").get("usage");
        if (usage.get("input_tokens").is_number()) result_.prompt_tokens = usage.get("input_tokens").as_int();
    } else if (type == "content_block_start") {
        const json::Value& cb = event.get("content_block");
        Block b;
        b.type = cb.get("type").as_string();
        b.id = cb.get("id").as_string();
        b.name = cb.get("name").as_string();
        b.text = cb.get("text").as_string();
        if (!b.text.empty()) {
            result_.content += b.text;
            if (sink && sink->on_content) sink->on_content(b.text);
        }
        blocks_[event.get("index").as_int()] = std::move(b);
    } else if (type == "content_block_delta") {
        Block& b = blocks_[event.get("index").as_int()];
        const json::Value& d = event.get("delta");
        const std::string& dtype = d.get("type").as_string();
        if (dtype == "text_delta") {
            const std::string& t = d.get("text").as_string();
            b.text += t;
            result_.content += t;
            if (sink && sink->on_content && !t.empty()) sink->on_content(t);
        } else if (dtype == "input_json_delta") {
            b.json += d.get("partial_json").as_string();
        } else if (dtype == "thinking_delta") {
            const std::string& t = d.get("thinking").as_string();
            result_.reasoning += t;
            if (sink && sink->on_reasoning && !t.empty()) sink->on_reasoning(t);
        }
    } else if (type == "message_delta") {
        if (event.get("delta").get("stop_reason").is_string()) {
            result_.finish_reason = event.get("delta").get("stop_reason").as_string();
        }
        const json::Value& usage = event.get("usage");
        if (usage.get("output_tokens").is_number()) result_.completion_tokens = usage.get("output_tokens").as_int();
    } else if (type == "error") {
        result_.error = event.get("error").get("message").string_or("stream error");
    }
}

ChatResult AnthropicStream::finish() {
    for (auto& [index, b] : blocks_) {
        if (b.type == "tool_use") result_.tool_calls.push_back(finish_call(b.id, b.name, b.json));
    }
    blocks_.clear();
    return std::move(result_);
}

// ---- the Responses API (openai-codex) ---------------------------------------------------------------------------

OpenAiResponsesStream::PartialCall* OpenAiResponsesStream::call_for(const json::Value& event) {
    const json::Value& idx = event.get("output_index");
    if (idx.is_number()) {
        auto it = calls_.find(idx.as_int());
        return it == calls_.end() ? nullptr : &it->second;
    }
    const std::string item_id = event.get("item_id").as_string();
    for (auto& [index, pc] : calls_) {
        if (!item_id.empty() && pc.item_id == item_id) return &pc;
    }
    return calls_.empty() ? nullptr : &calls_.rbegin()->second;
}

void OpenAiResponsesStream::feed(const json::Value& event, const StreamSink* sink) {
    const std::string& type = event.get("type").as_string();
    if (type == "response.output_text.delta") {
        const std::string& t = event.get("delta").as_string();
        if (t.empty()) return;
        result_.content += t;
        if (sink && sink->on_content) sink->on_content(t);
    } else if (type == "response.reasoning_summary_text.delta" || type == "response.reasoning_text.delta") {
        const std::string& t = event.get("delta").as_string();
        if (t.empty()) return;
        result_.reasoning += t;
        if (sink && sink->on_reasoning) sink->on_reasoning(t);
    } else if (type == "response.reasoning_summary_part.added") {
        // A new summary paragraph: keep it apart from the one before.
        if (!result_.reasoning.empty() && result_.reasoning.back() != '\n') {
            result_.reasoning += "\n\n";
            if (sink && sink->on_reasoning) sink->on_reasoning("\n\n");
        }
    } else if (type == "response.output_item.added") {
        const json::Value& item = event.get("item");
        if (item.get("type").as_string() != "function_call") return;
        const int64_t index = event.get("output_index").is_number() ? event.get("output_index").as_int() : next_index_++;
        PartialCall& pc = calls_[index];
        pc.item_id = item.get("id").as_string();
        pc.call_id = item.get("call_id").as_string();
        if (pc.call_id.empty()) pc.call_id = pc.item_id;
        pc.name = item.get("name").as_string();
        if (item.get("arguments").is_string()) pc.args = item.get("arguments").as_string();
    } else if (type == "response.function_call_arguments.delta") {
        if (PartialCall* pc = call_for(event)) pc->args += event.get("delta").as_string();
    } else if (type == "response.function_call_arguments.done") {
        if (PartialCall* pc = call_for(event); pc && event.get("arguments").is_string()) pc->args = event.get("arguments").as_string();
    } else if (type == "response.output_item.done") {
        const json::Value& item = event.get("item");
        if (item.get("type").as_string() != "function_call") return;
        if (PartialCall* pc = call_for(event)) {
            if (pc->name.empty()) pc->name = item.get("name").as_string();
            if (item.get("arguments").is_string() && !item.get("arguments").as_string().empty()) pc->args = item.get("arguments").as_string();
        }
    } else if (type == "response.completed" || type == "response.incomplete" || type == "response.done") {
        const json::Value& response = event.get("response");
        const json::Value& usage = response.get("usage");
        if (usage.get("input_tokens").is_number()) result_.prompt_tokens = usage.get("input_tokens").as_int();
        if (usage.get("output_tokens").is_number()) result_.completion_tokens = usage.get("output_tokens").as_int();
        const std::string incomplete = response.get("incomplete_details").get("reason").as_string();
        if (type == "response.incomplete") {
            result_.finish_reason = incomplete == "max_output_tokens" ? "length" : (incomplete.empty() ? "incomplete" : incomplete);
        } else {
            result_.finish_reason = calls_.empty() ? "stop" : "tool_calls";
        }
    } else if (type == "response.failed") {
        const json::Value& e = event.get("response").get("error");
        result_.error = e.get("message").string_or(e.is_object() ? e.dump() : "the response failed");
    } else if (type == "error") {
        const json::Value& e = event.get("error").is_object() ? event.get("error") : event;
        result_.error = e.get("message").string_or(event.dump());
    }
}

ChatResult OpenAiResponsesStream::finish() {
    for (auto& [index, pc] : calls_) result_.tool_calls.push_back(finish_call(pc.call_id, pc.name, pc.args));
    calls_.clear();
    return std::move(result_);
}

// ---- client ---------------------------------------------------------------------------

LlmClient::LlmClient(LlmSettings settings) : s_(std::move(settings)) {}

ChatResult LlmClient::parse_openai_response(const json::Value& body) {
    ChatResult r;
    if (body.contains("error")) {
        const json::Value& e = body.get("error");
        r.error = e.is_object() ? e.get("message").string_or(e.dump()) : e.dump();
        return r;
    }
    const json::Value& choice = body.get("choices")[0];
    const json::Value& msg = choice.get("message");
    r.content = text_of(msg.get("content"));
    for (const char* key : {"reasoning_content", "reasoning", "reasoning_text"}) {
        if (msg.get(key).is_string() && !msg.get(key).as_string().empty()) {
            r.reasoning = msg.get(key).as_string();
            break;
        }
    }
    r.tool_calls = parse_openai_tool_calls(msg.get("tool_calls"));
    r.finish_reason = choice.get("finish_reason").as_string();
    const json::Value& usage = body.get("usage");
    if (usage.get("prompt_tokens").is_number()) r.prompt_tokens = usage.get("prompt_tokens").as_int();
    if (usage.get("completion_tokens").is_number()) r.completion_tokens = usage.get("completion_tokens").as_int();
    return r;
}

ChatResult LlmClient::parse_anthropic_response(const json::Value& body) {
    ChatResult r;
    if (body.get("type").as_string() == "error") {
        r.error = body.get("error").get("message").string_or("API error");
        return r;
    }
    for (const json::Value& block : body.get("content").as_array()) {
        const std::string& type = block.get("type").as_string();
        if (type == "text") {
            r.content += block.get("text").as_string();
        } else if (type == "thinking") {
            r.reasoning += block.get("thinking").as_string();
        } else if (type == "tool_use") {
            ToolCall call;
            call.id = block.get("id").as_string();
            call.name = block.get("name").as_string();
            call.arguments = block.get("input").is_object() ? block.get("input") : json::Value::object();
            r.tool_calls.push_back(std::move(call));
        }
    }
    r.finish_reason = body.get("stop_reason").as_string();
    const json::Value& usage = body.get("usage");
    if (usage.get("input_tokens").is_number()) r.prompt_tokens = usage.get("input_tokens").as_int();
    if (usage.get("output_tokens").is_number()) r.completion_tokens = usage.get("output_tokens").as_int();
    return r;
}

ChatResult LlmClient::parse_responses_response(const json::Value& response) {
    ChatResult r;
    if (response.contains("error") && !response.get("error").is_null()) {
        const json::Value& e = response.get("error");
        r.error = e.is_object() ? e.get("message").string_or(e.dump()) : e.dump();
        return r;
    }
    for (const json::Value& item : response.get("output").as_array()) {
        const std::string& type = item.get("type").as_string();
        if (type == "message") {
            for (const json::Value& part : item.get("content").as_array()) {
                if (part.get("type").as_string() == "output_text") r.content += part.get("text").as_string();
            }
        } else if (type == "reasoning") {
            for (const json::Value& part : item.get("summary").as_array()) {
                r.reasoning += (r.reasoning.empty() ? "" : "\n\n") + part.get("text").as_string();
            }
        } else if (type == "function_call") {
            std::string id = item.get("call_id").as_string();
            if (id.empty()) id = item.get("id").as_string();
            r.tool_calls.push_back(finish_call(std::move(id), item.get("name").as_string(), item.get("arguments").as_string()));
        }
    }
    r.finish_reason = r.tool_calls.empty() ? "stop" : "tool_calls";
    const json::Value& usage = response.get("usage");
    if (usage.get("input_tokens").is_number()) r.prompt_tokens = usage.get("input_tokens").as_int();
    if (usage.get("output_tokens").is_number()) r.completion_tokens = usage.get("output_tokens").as_int();
    return r;
}

json::Value LlmClient::build_codex_responses_body(const std::vector<Message>& messages, const json::Value& tools) const {
    std::string instructions;
    json::Value input = json::Value::array();
    for (const Message& m : messages) {
        switch (m.role) {
            case Role::System:
                instructions += (instructions.empty() ? "" : "\n\n") + m.content;
                break;
            case Role::User:
                input.push_back(json::obj({{"type", "message"},
                                           {"role", "user"},
                                           {"content", json::arr({json::obj({{"type", "input_text"}, {"text", m.content}})})}}));
                break;
            case Role::Assistant:
                if (!m.content.empty()) {
                    input.push_back(json::obj({{"type", "message"},
                                               {"role", "assistant"},
                                               {"content", json::arr({json::obj({{"type", "output_text"}, {"text", m.content}})})}}));
                }
                for (const ToolCall& tc : m.tool_calls) {
                    input.push_back(json::obj({{"type", "function_call"},
                                               {"call_id", tc.id},
                                               {"name", tc.name},
                                               {"arguments", tc.arguments.is_null() ? std::string("{}") : tc.arguments.dump()}}));
                }
                break;
            case Role::Tool:
                input.push_back(json::obj({{"type", "function_call_output"},
                                           {"call_id", m.tool_call_id},
                                           {"output", m.content.empty() ? std::string("(no output)") : m.content}}));
                break;
        }
    }
    json::Value req = json::Value::object();
    if (!s_.model.empty()) req.set("model", s_.model);
    req.set("instructions", instructions);
    req.set("input", std::move(input));
    if (!tools.empty()) {
        json::Value list = json::Value::array();
        for (const json::Value& t : tools.as_array()) {
            const json::Value& fn = t.get("function");
            list.push_back(json::obj({{"type", "function"},
                                      {"name", fn.get("name")},
                                      {"description", fn.get("description")},
                                      {"parameters", fn.get("parameters")}}));
        }
        req.set("tools", std::move(list));
        req.set("tool_choice", "auto");
    }
    req.set("store", false);
    req.set("stream", true);  // the ChatGPT backend only answers as an event stream
    json::Value reasoning = json::obj({{"summary", "auto"}});
    if (!s_.reasoning_effort.empty()) reasoning.set("effort", s_.reasoning_effort);
    req.set("reasoning", std::move(reasoning));
    return req;
}

json::Value LlmClient::build_request(const std::vector<Message>& messages, const json::Value& tools, bool stream) const {
    if (s_.codex_provider()) return build_codex_responses_body(messages, tools);
    return s_.anthropic() ? build_anthropic(messages, tools, stream) : build_openai(messages, tools, stream);
}

json::Value LlmClient::build_openai(const std::vector<Message>& messages, const json::Value& tools, bool stream) const {
    const bool xml = xml_tools();
    const std::string tools_prompt = xml && !tools.empty() ? render_tools_prompt(tools) : std::string();
    json::Value msgs = json::Value::array();
    bool system_done = false;
    bool last_is_tool_response = false;
    for (const Message& m : messages) {
        switch (m.role) {
            case Role::System: {
                std::string content = m.content;
                if (!system_done && !tools_prompt.empty()) content += "\n\n" + tools_prompt;
                system_done = true;
                msgs.push_back(json::obj({{"role", "system"}, {"content", content}}));
                last_is_tool_response = false;
                break;
            }
            case Role::User:
                msgs.push_back(json::obj({{"role", "user"}, {"content", m.content}}));
                last_is_tool_response = false;
                break;
            case Role::Assistant: {
                if (xml) {
                    std::string text = m.content;
                    for (const ToolCall& tc : m.tool_calls) text += (text.empty() ? "" : "\n") + render_tool_call_xml(tc);
                    msgs.push_back(json::obj({{"role", "assistant"}, {"content", text}}));
                } else {
                    json::Value a = json::obj({{"role", "assistant"}, {"content", m.content}});
                    if (!m.tool_calls.empty()) {
                        json::Value calls = json::Value::array();
                        for (const ToolCall& tc : m.tool_calls) {
                            calls.push_back(json::obj({{"id", tc.id},
                                                       {"type", "function"},
                                                       {"function", json::obj({{"name", tc.name},
                                                                               {"arguments", tc.arguments.is_null()
                                                                                                 ? std::string("{}")
                                                                                                 : tc.arguments.dump()}})}}));
                        }
                        a.set("tool_calls", std::move(calls));
                    }
                    msgs.push_back(std::move(a));
                }
                last_is_tool_response = false;
                break;
            }
            case Role::Tool: {
                if (xml) {
                    const std::string block = "<tool_response>\n" + m.content + "\n</tool_response>";
                    if (last_is_tool_response) {
                        json::Value& prev = msgs[msgs.size() - 1];
                        prev.set("content", prev.get("content").as_string() + "\n" + block);
                    } else {
                        msgs.push_back(json::obj({{"role", "user"}, {"content", block}}));
                    }
                    last_is_tool_response = true;
                } else {
                    msgs.push_back(json::obj({{"role", "tool"}, {"tool_call_id", m.tool_call_id}, {"content", m.content}}));
                }
                break;
            }
        }
    }
    if (!system_done && !tools_prompt.empty()) {
        json::Value with_system = json::Value::array();
        with_system.push_back(json::obj({{"role", "system"}, {"content", tools_prompt}}));
        for (json::Value& v : msgs.as_array()) with_system.push_back(std::move(v));
        msgs = std::move(with_system);
    }

    json::Value req = json::Value::object();
    if (!s_.model.empty()) req.set("model", s_.model);
    req.set("messages", std::move(msgs));
    req.set("stream", stream);
    if (s_.temperature) req.set("temperature", *s_.temperature);
    // OpenAI's newer models and GitHub Copilot (which rejects `max_tokens` for them) want max_completion_tokens;
    // everything else still speaks max_tokens.
    req.set(s_.provider == "openai" || s_.provider == "github-copilot" ? "max_completion_tokens" : "max_tokens",
            s_.max_tokens);
    // Only servers known to take stream_options: Mistral and Cerebras, among others, refuse fields they do not know.
    if (stream && (s_.local_server() || s_.provider == "openai" || s_.provider == "openrouter")) {
        req.set("stream_options", json::obj({{"include_usage", true}}));
    }
    if (!s_.reasoning_effort.empty()) req.set("reasoning_effort", s_.reasoning_effort);
    if (!xml && !tools.empty()) {
        req.set("tools", tools);
        req.set("tool_choice", "auto");
    }
    return req;
}

json::Value LlmClient::build_anthropic(const std::vector<Message>& messages, const json::Value& tools, bool stream) const {
    std::string system;
    json::Value msgs = json::Value::array();
    auto push_block = [&](const char* role, json::Value block) {
        if (!msgs.empty()) {
            json::Value& last = msgs[msgs.size() - 1];
            if (last.get("role").as_string() == role) {
                last["content"].push_back(std::move(block));
                return;
            }
        }
        json::Value content = json::Value::array();
        content.push_back(std::move(block));
        msgs.push_back(json::obj({{"role", role}, {"content", std::move(content)}}));
    };
    for (const Message& m : messages) {
        switch (m.role) {
            case Role::System:
                system += (system.empty() ? "" : "\n\n") + m.content;
                break;
            case Role::User:
                if (!trim(m.content).empty()) push_block("user", json::obj({{"type", "text"}, {"text", m.content}}));
                break;
            case Role::Assistant:
                if (!trim(m.content).empty()) push_block("assistant", json::obj({{"type", "text"}, {"text", m.content}}));
                for (const ToolCall& tc : m.tool_calls) {
                    push_block("assistant", json::obj({{"type", "tool_use"},
                                                       {"id", tc.id},
                                                       {"name", tc.name},
                                                       {"input", tc.arguments.is_object() ? tc.arguments : json::Value::object()}}));
                }
                break;
            case Role::Tool:
                push_block("user", json::obj({{"type", "tool_result"},
                                              {"tool_use_id", m.tool_call_id},
                                              {"content", m.content.empty() ? std::string("(no output)") : m.content}}));
                break;
        }
    }
    if (!msgs.empty() && msgs[0].get("role").as_string() != "user") {
        json::Value fixed = json::Value::array();
        fixed.push_back(json::obj({{"role", "user"}, {"content", json::arr({json::obj({{"type", "text"}, {"text", "Continue."}})})}}));
        for (json::Value& v : msgs.as_array()) fixed.push_back(std::move(v));
        msgs = std::move(fixed);
    }
    const bool is_oauth = s_.anthropic_oauth || s_.api_key.rfind("sk-ant-oat", 0) == 0;
    json::Value req = json::obj({{"model", s_.model}, {"max_tokens", s_.max_tokens}});
    if (is_oauth) {
        json::Value sys_blocks = json::Value::array();
        sys_blocks.push_back(json::obj({{"type", "text"}, {"text", "You are Claude Code, Anthropic's official CLI for Claude."}}));
        if (!system.empty()) sys_blocks.push_back(json::obj({{"type", "text"}, {"text", system}}));
        req.set("system", std::move(sys_blocks));
    } else if (!system.empty()) {
        req.set("system", system);
    }
    req.set("messages", std::move(msgs));
    req.set("stream", stream);
    if (s_.temperature) req.set("temperature", *s_.temperature);
    if (!tools.empty()) {
        json::Value list = json::Value::array();
        for (const json::Value& t : tools.as_array()) {
            const json::Value& fn = t.get("function");
            list.push_back(json::obj({{"name", fn.get("name")},
                                      {"description", fn.get("description")},
                                      {"input_schema", fn.get("parameters")}}));
        }
        req.set("tools", std::move(list));
    }
    return req;
}

http::Headers LlmClient::request_headers(bool stream) const {
    http::Headers h;
    auto add_default = [&](const char* name, std::string value) {
        if (http::find_header(s_.extra_headers, name).empty()) h.push_back(http::Header{name, std::move(value)});
    };
    add_default("Content-Type", "application/json");
    add_default("Accept", stream ? "text/event-stream" : "application/json");
    if (s_.anthropic()) {
        // A Claude subscription token (`claude setup-token`, sk-ant-oat...) is a bearer token and says so in a beta
        // header; an API key (sk-ant-api...) goes in x-api-key.
        if (!s_.api_key.empty()) {
            if (s_.anthropic_oauth || s_.api_key.rfind("sk-ant-oat", 0) == 0) {
                add_default("Authorization", "Bearer " + s_.api_key);
                add_default("anthropic-beta", "claude-code-20250219,oauth-2025-04-20");
                add_default("User-Agent", "claude-cli/2.1.336 (external, cli)");
                add_default("x-app", "cli");
                add_default("anthropic-dangerous-direct-browser-access", "true");
            } else {
                add_default("x-api-key", s_.api_key);
            }
        }
        add_default("anthropic-version", "2023-06-01");
    } else {
        if (!s_.api_key.empty()) add_default("Authorization", "Bearer " + s_.api_key);
        if (s_.provider == "openrouter") {
            add_default("HTTP-Referer", "https://github.com/yassinsolim/sledge");
            add_default("X-Title", "Sledge");
        }
    }
    for (const http::Header& e : s_.extra_headers) h.push_back(e);
    return h;
}

void LlmClient::postprocess(ChatResult& r, const json::Value& tools) const {
    if (r.content.find("<think>") != std::string::npos || r.content.find("</think>") != std::string::npos) {
        auto [reasoning, rest] = split_think(r.content);
        if (!reasoning.empty()) r.reasoning += (r.reasoning.empty() ? "" : "\n") + reasoning;
        r.content = std::move(rest);
    }
    if (!r.tool_calls.empty()) return;
    if (!xml_tools() && !has_tool_call_markup(r.content)) return;
    std::vector<std::string> known;
    if (xml_tools()) {
        for (const json::Value& t : tools.as_array()) known.push_back(t.get("function").get("name").as_string());
    }
    InlineExtraction ext = parse_inline_tool_calls(r.content, known, tools);
    if (ext.calls.empty()) return;
    r.tool_calls = std::move(ext.calls);
    r.content = std::move(ext.text);
    if (!ext.reasoning.empty()) r.reasoning += (r.reasoning.empty() ? "" : "\n") + ext.reasoning;
}

ChatResult LlmClient::chat_once(const std::string& body, const StreamSink* sink, const std::atomic<bool>* cancel,
                                bool* streamed_output) const {
    const int64_t start = monotonic_ms();
    const bool stream = s_.stream || s_.codex_provider();
    StreamFilter filter(
        [&](std::string_view s) {
            *streamed_output = true;
            if (sink && sink->on_content) sink->on_content(s);
        },
        [&](std::string_view s) {
            *streamed_output = true;
            if (sink && sink->on_reasoning) sink->on_reasoning(s);
        });
    StreamSink filtered{[&](std::string_view s) { filter.feed(s); },
                        [&](std::string_view s) {
                            *streamed_output = true;
                            if (sink && sink->on_reasoning) sink->on_reasoning(s);
                        }};
    OpenAiStream openai_stream;
    AnthropicStream anthropic_stream;
    OpenAiResponsesStream responses_stream;
    http::SseParser sse;
    std::string raw;
    bool got_event = false;

    http::RequestOptions opt;
    opt.connect_timeout_ms = 15000;
    opt.idle_timeout_ms = s_.timeout_sec * 1000;
    opt.cancel = cancel;
    if (stream) {
        opt.on_body = [&](std::string_view chunk) {
            if (raw.size() < (8u << 20)) raw.append(chunk);
            return sse.feed(chunk, [&](const http::SseEvent& ev) {
                if (ev.data.empty() || ev.data == "[DONE]") return true;
                auto j = json::parse(ev.data);
                if (!j) return true;
                got_event = true;
                if (s_.anthropic()) {
                    anthropic_stream.feed(*j, &filtered);
                } else if (s_.codex_provider()) {
                    responses_stream.feed(*j, &filtered);
                } else {
                    openai_stream.feed(*j, &filtered);
                }
                return !(cancel && cancel->load());
            });
        };
    }
    http::Response resp = http::request("POST", s_.api_url, request_headers(stream), body, opt);

    const auto finish_stream = [&] {
        return s_.anthropic() ? anthropic_stream.finish() : s_.codex_provider() ? responses_stream.finish() : openai_stream.finish();
    };
    ChatResult r;
    r.http_status = resp.status;
    if (resp.cancelled || (cancel && cancel->load())) {
        filter.finish();
        r = finish_stream();
        r.cancelled = true;
        r.error = "cancelled";
        return r;
    }
    if (!resp.error.empty()) {
        r.error = resp.error;
        if (s_.local_server() && (contains(resp.error, "cannot connect") || contains(resp.error, "refused"))) {
            r.error += s_.provider == "ollama"
                           ? std::string(". Is the local model server running? Start Ollama (`ollama serve`), or choose "
                                         "another provider with --provider / SLEDGE_PROVIDER.")
                           : std::string(". Is the local model server running? Start Fenrir or llama-server on that "
                                         "port, or choose another provider with --profile / SLEDGE_PROVIDER.");
        }
        return r;
    }
    if (resp.status < 200 || resp.status >= 300) {
        r.error = api_error_message(resp.status, resp.body);
        return r;
    }

    const std::string& plain = stream ? raw : resp.body;
    if (stream && got_event) {
        filter.finish();
        r = finish_stream();
    } else {
        // Non-streaming request, or a server that ignored "stream": true.
        json::ParseError err;
        auto j = json::parse(plain, &err);
        if (!j) {
            r.error = "unexpected response from " + s_.api_url + ": " + std::string(utf8_prefix(trim(plain), 300));
            return r;
        }
        r = s_.anthropic() ? parse_anthropic_response(*j)
            : s_.codex_provider()   ? parse_responses_response(j->contains("response") ? j->get("response") : *j)
                           : parse_openai_response(*j);
        if (r.error.empty()) {
            if (!r.reasoning.empty() && sink && sink->on_reasoning) sink->on_reasoning(r.reasoning);
            filter.feed(r.content);
            filter.finish();
        }
    }
    r.http_status = resp.status;
    r.elapsed_s = static_cast<double>(monotonic_ms() - start) / 1000.0;
    return r;
}

ChatResult LlmClient::chat(const std::vector<Message>& messages, const json::Value& tools, const StreamSink* sink,
                           const std::atomic<bool>* cancel) const {
    ResolvedAuth auth = resolve_auth(s_, false, cancel);
    if (!auth.ok) {
        ChatResult r;
        r.cancelled = cancel && cancel->load();
        r.error = auth.error;
        return r;
    }
    ChatResult r = LlmClient(with_auth(s_, auth)).send(messages, tools, sink, cancel);
    const ProviderInfo* info = find_provider(s_.provider);
    if (r.http_status == 401 &&
        ((info && (info->auth == AuthKind::OAuthCopilot || info->auth == AuthKind::OAuthCodex)) || auth.anthropic_oauth) &&
        r.content.empty() && !r.cancelled) {
        // A Copilot, ChatGPT or Claude token the server no longer accepts (revoked, or the clock is off): renew it once
        // and try again.
        const ResolvedAuth renewed = resolve_auth(s_, true, cancel);
        if (renewed.ok && renewed.api_key != auth.api_key) r = LlmClient(with_auth(s_, renewed)).send(messages, tools, sink, cancel);
    }
    if ((r.http_status == 401 || r.http_status == 403) && auth.api_key.empty() && info && info->auth == AuthKind::ApiKey) {
        std::string hint = "run `sledge login " + info->name + "`";
        if (!info->key_env.empty()) hint += " or set " + info->key_env;
        r.error += " (no API key was sent: " + hint + ")";
    }
    return r;
}

ChatResult LlmClient::send(const std::vector<Message>& messages, const json::Value& tools, const StreamSink* sink,
                           const std::atomic<bool>* cancel) const {
    if (s_.api_url.empty()) {
        ChatResult r;
        r.error = "no API URL configured (set api_url in the config, SLEDGE_API_URL, or --api-url; `sledge login custom` "
                  "saves one)";
        return r;
    }
    if ((s_.anthropic() || s_.provider == "ollama") && s_.model.empty()) {
        ChatResult r;
        r.error = s_.anthropic() ? "the anthropic provider needs a model name (SLEDGE_MODEL or --model)"
                                 : "Ollama needs a model name: `sledge models ollama` lists the ones you have pulled; "
                                   "pass one with --model NAME (or /model ollama/NAME in chat)";
        return r;
    }
    const std::string body = build_request(messages, tools, s_.stream).dump();
    const bool remote = s_.api_url.rfind("https://", 0) == 0;
    const int attempts = remote ? 3 : 1;
    ChatResult r;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        bool streamed = false;
        r = chat_once(body, sink, cancel, &streamed);
        if (r.error.empty() || r.cancelled || streamed) break;
        const bool retryable = r.http_status == 429 || r.http_status == 529 || r.http_status >= 500 ||
                               (r.http_status == 0 && !contains(r.error, "curl, which was not found"));
        if (!retryable || attempt + 1 == attempts) break;
        if (!sleep_cancellable(2000LL * (attempt + 1) * (attempt + 1), cancel)) {
            r.cancelled = true;
            r.error = "cancelled";
            break;
        }
    }
    if (r.error.empty()) postprocess(r, tools);
    return r;
}

// ---- listing models ---------------------------------------------------------------------------------------------

std::string models_url(const std::string& chat_url) {
    std::string u(trim(chat_url));
    while (!u.empty() && u.back() == '/') u.pop_back();
    for (const std::string_view leaf : {"/chat/completions", "/messages", "/responses"}) {
        if (u.size() > leaf.size() && u.compare(u.size() - leaf.size(), leaf.size(), leaf) == 0) {
            u.resize(u.size() - leaf.size());
            return u + "/models";
        }
    }
    if (auto parsed = http::parse_url(u)) return parsed->origin() + "/v1/models";
    return u + "/models";
}

std::vector<ModelInfo> parse_model_list(const json::Value& body, std::string_view provider) {
    const json::Value* list = nullptr;
    if (body.is_array()) {
        list = &body;
    } else if (body.get("data").is_array()) {
        list = &body.get("data");
    } else if (body.get("models").is_array()) {
        list = &body.get("models");
    }
    std::vector<ModelInfo> all;
    std::vector<ModelInfo> offered;  // GitHub Copilot: what its model picker shows
    if (list) {
        for (const json::Value& item : list->as_array()) {
            ModelInfo m;
            if (item.is_string()) {
                m.id = item.as_string();
            } else {
                for (const char* key : {"id", "slug", "model", "name"}) {
                    if (item.get(key).is_string() && !item.get(key).as_string().empty()) {
                        m.id = item.get(key).as_string();
                        break;
                    }
                }
                for (const char* key : {"display_name", "name"}) {
                    if (item.get(key).is_string() && item.get(key).as_string() != m.id) {
                        m.name = item.get(key).as_string();
                        break;
                    }
                }
            }
            if (provider == "gemini" && m.id.rfind("models/", 0) == 0) m.id.erase(0, 7);
            m.id = std::string(trim(m.id));
            if (m.id.empty()) continue;
            if (provider == "github-copilot") {
                const std::string type = item.get("capabilities").get("type").as_string();
                if (type == "embeddings" || item.get("policy").get("state").as_string() == "disabled") continue;
                all.push_back(m);
                if (item.get("model_picker_enabled").as_bool(true)) offered.push_back(std::move(m));
                continue;
            }
            all.push_back(std::move(m));
        }
    }
    std::vector<ModelInfo> out = provider == "github-copilot" && !offered.empty() ? std::move(offered) : std::move(all);
    std::sort(out.begin(), out.end(), [](const ModelInfo& a, const ModelInfo& b) { return a.id < b.id; });
    out.erase(std::unique(out.begin(), out.end(), [](const ModelInfo& a, const ModelInfo& b) { return a.id == b.id; }), out.end());
    return out;
}

ModelList fetch_provider_models(const LlmSettings& settings, const std::atomic<bool>* cancel) {
    ModelList out;
    const ResolvedAuth auth = resolve_auth(settings, false, cancel);
    if (!auth.ok) {
        out.error = auth.error;
        return out;
    }
    const LlmSettings live = with_auth(settings, auth);
    if (live.api_url.empty()) {
        out.error = "no endpoint configured for " + live.provider + " (`sledge login custom` saves one, or pass --api-url)";
        return out;
    }
    out.url = models_url(live.api_url);
    if (live.anthropic()) out.url += "?limit=1000";  // the default page is 20
    if (live.codex_provider()) out.url += std::string("?client_version=") + kCodexClientVersion;
    http::RequestOptions opt;
    opt.connect_timeout_ms = 15000;
    opt.idle_timeout_ms = 30000;
    opt.cancel = cancel;
    const http::Response resp = http::request("GET", out.url, LlmClient(live).request_headers(false), {}, opt);
    if (resp.cancelled) {
        out.error = "cancelled";
        return out;
    }
    if (!resp.error.empty()) {
        out.error = resp.error;
        if (live.local_server() && (contains(resp.error, "cannot connect") || contains(resp.error, "refused"))) {
            out.error += ". Is the local model server running?";
        }
        return out;
    }
    if (!resp.ok()) {
        out.error = api_error_message(resp.status, resp.body);
        if ((resp.status == 401 || resp.status == 403) && auth.api_key.empty() && live.provider != "local") {
            out.error += " (no credentials were sent: run `sledge login " + live.provider + "`)";
        }
        return out;
    }
    auto body = json::parse(resp.body);
    if (!body) {
        out.error = "unexpected answer from " + out.url + ": " + std::string(utf8_prefix(trim(resp.body), 200));
        return out;
    }
    out.models = parse_model_list(*body, live.provider);
    out.ok = true;
    return out;
}

}  // namespace sledge::agent
