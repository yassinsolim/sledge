// Tool-call wire formats: OpenAI `tool_calls`, Qwen/Hermes `<tool_call>` JSON blocks, Qwen3-Coder
// `<function=...>` blocks, Muse Glimmer `<atem:function_calls>` blocks and bare JSON calls from small
// local models, plus a streaming filter that keeps those blocks and <think> reasoning out of the
// visible answer.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/json.hpp"

namespace sledge::agent {

struct ToolCall {
    std::string id;
    std::string name;
    json::Value arguments;  // object
    std::string error;      // set when the arguments could not be parsed
};

std::string new_call_id();

// Accepts code-fenced JSON, trailing commas, and Python-style literals.
std::optional<json::Value> parse_lenient_json(std::string_view text, std::string* error = nullptr);

// OpenAI `tool_calls` array (arguments as a JSON string or an object).
std::vector<ToolCall> parse_openai_tool_calls(const json::Value& tool_calls);

struct InlineExtraction {
    std::vector<ToolCall> calls;
    std::string text;       // content with tool-call blocks and reasoning removed
    std::string reasoning;  // <think> content
};

// Finds the tool calls a model wrote into its reply text: `<tool_call>` JSON, `<function=...>` blocks and
// Muse Glimmer `<atem:function_calls>` blocks (XML entities decoded; scalars, arrays and objects typed).
//
// `known_tools` enables recognizing a bare {"name": ..., "arguments": ...} object as a call when the model
// forgot the tags. `tool_schemas` is the OpenAI tool list the model was offered: it types the parameters
// of the XML-style formats, so a `string` parameter keeps its text verbatim even when that text looks like
// a number or like JSON. Without a schema a value is guessed: true/false/null, numbers that survive a
// round trip, and JSON arrays or objects are parsed, everything else stays a string.
InlineExtraction parse_inline_tool_calls(std::string_view content, const std::vector<std::string>& known_tools,
                                         const json::Value& tool_schemas = json::Value());
bool has_tool_call_markup(std::string_view content);

// (reasoning, answer) from text that may contain <think>...</think>.
std::pair<std::string, std::string> split_think(std::string_view content);

class StreamFilter {
public:
    using Sink = std::function<void(std::string_view)>;
    StreamFilter(Sink content, Sink reasoning);
    void feed(std::string_view text);
    void finish();

private:
    enum class Mode { Text, Think, ToolCall };
    void emit(std::string_view s);
    Sink content_;
    Sink reasoning_;
    Mode mode_ = Mode::Text;
    std::string pending_;
    std::string close_tag_;
};

// System-prompt section describing tools for `tool_mode: xml`.
std::string render_tools_prompt(const json::Value& openai_tools);
std::string render_tool_call_xml(const ToolCall& call);

}  // namespace sledge::agent
