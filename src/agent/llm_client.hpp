// Chat client for OpenAI-compatible servers (Fenrir, llama-server, Ollama, OpenAI, OpenRouter, Gemini, GitHub Copilot,
// xAI, DeepSeek, Groq, Mistral, Together, Fireworks, Cerebras, Moonshot, Z.AI, any custom endpoint) and the Anthropic
// Messages API, with SSE streaming.
#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "agent/config.hpp"
#include "agent/tool_calls.hpp"
#include "core/json.hpp"

namespace sledge::agent {

enum class Role { System, User, Assistant, Tool };
const char* role_name(Role r);

struct Message {
    Role role = Role::User;
    std::string content;
    std::string reasoning;             // assistant: the model's thinking, kept for display and transcripts only
    std::vector<ToolCall> tool_calls;  // assistant
    std::string tool_call_id;          // tool result
    std::string tool_name;             // tool result
    std::string summary;               // tool result: the one-line summary shown to the user
    bool ok = true;                    // tool result: false when the tool reported an error
};

struct ChatResult {
    std::string content;
    std::string reasoning;
    std::string finish_reason;
    std::vector<ToolCall> tool_calls;
    int64_t prompt_tokens = -1;
    int64_t completion_tokens = -1;
    std::string error;
    int http_status = 0;
    bool cancelled = false;
    double elapsed_s = 0;
};

struct StreamSink {
    std::function<void(std::string_view)> on_content;
    std::function<void(std::string_view)> on_reasoning;
};

// Incremental assembly of streamed chunks (unit-tested).
class OpenAiStream {
public:
    void feed(const json::Value& chunk, const StreamSink* sink);
    ChatResult finish();

private:
    struct PartialCall {
        std::string id, name, args;
    };
    ChatResult result_;
    std::map<int64_t, PartialCall> calls_;
};

class AnthropicStream {
public:
    void feed(const json::Value& event, const StreamSink* sink);
    ChatResult finish();

private:
    struct Block {
        std::string type, text, id, name, json;
    };
    ChatResult result_;
    std::map<int64_t, Block> blocks_;
};

class LlmClient {
public:
    explicit LlmClient(LlmSettings settings);

    const LlmSettings& settings() const { return s_; }
    bool xml_tools() const { return s_.tool_mode == "xml"; }

    // `tools` is the OpenAI-style tool list (sent natively or rendered into the
    // system prompt for tool_mode "xml").
    ChatResult chat(const std::vector<Message>& messages, const json::Value& tools, const StreamSink* sink,
                    const std::atomic<bool>* cancel) const;

    json::Value build_request(const std::vector<Message>& messages, const json::Value& tools, bool stream) const;
    http::Headers request_headers(bool stream) const;

    static ChatResult parse_openai_response(const json::Value& body);
    static ChatResult parse_anthropic_response(const json::Value& body);
    // Normalizes tool calls and reasoning after a response (XML extraction etc.).
    void postprocess(ChatResult& r, const json::Value& tools) const;

private:
    json::Value build_openai(const std::vector<Message>& messages, const json::Value& tools, bool stream) const;
    json::Value build_anthropic(const std::vector<Message>& messages, const json::Value& tools, bool stream) const;
    ChatResult chat_once(const std::string& body, const StreamSink* sink, const std::atomic<bool>* cancel,
                         bool* streamed_output) const;
    // The request itself, with the settings this client was built from taken as final (credentials resolved).
    ChatResult send(const std::vector<Message>& messages, const json::Value& tools, const StreamSink* sink,
                    const std::atomic<bool>* cancel) const;

    LlmSettings s_;
};

// Extracts a readable message from an API error body.
std::string api_error_message(int status, std::string_view body);

// ---- listing models ---------------------------------------------------------------------------------------------

struct ModelInfo {
    std::string id;    // what to pass as the model name
    std::string name;  // a display name, when the provider gives one that differs from the id
};

struct ModelList {
    bool ok = false;
    std::string error;
    std::string url;  // the /models endpoint that was asked
    std::vector<ModelInfo> models;  // sorted by id
};

// The /models endpoint that belongs to a chat endpoint: ".../v1/chat/completions" -> ".../v1/models",
// ".../v1/messages" -> ".../v1/models"; any other path falls back to <origin>/v1/models.
std::string models_url(const std::string& chat_url);
// The models in a /models answer: OpenAI's {"data": [...]}, Ollama and Fenrir's {"models": [...]}, Together's bare
// array. Gemini's "models/" prefix is dropped, and GitHub Copilot's list is cut to the chat models its model picker
// offers. Sorted by id, without duplicates.
std::vector<ModelInfo> parse_model_list(const json::Value& body, std::string_view provider);
// GET <base>/models with the provider's credentials (renewing a Copilot token first): github-copilot, openai,
// openrouter, xai, deepseek, groq, mistral, together, local, ollama and the rest.
ModelList fetch_provider_models(const LlmSettings& settings, const std::atomic<bool>* cancel = nullptr);

}  // namespace sledge::agent
