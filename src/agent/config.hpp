// Configuration: ~/.config/sledge/config.json, named profiles, environment
// variables (SLEDGE_*) and command-line overrides, in that order.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/device_shell.hpp"
#include "core/http.hpp"
#include "core/json.hpp"

namespace sledge {

struct LlmSettings {
    std::string provider;  // local, openai, anthropic, openrouter, gemini, custom
    std::string api_url;   // full endpoint URL
    std::string api_key;
    std::string api_key_env;  // read the key from this variable when api_key is empty
    std::string model;
    std::optional<double> temperature;  // unset: 0.2 for local models, provider default otherwise
    int max_tokens = 4096;
    bool stream = true;
    int timeout_sec = 900;
    std::string tool_mode;  // auto, native, xml (empty: xml for local, native otherwise)
    // "" (the model's default), low, medium, high or xhigh. Sent as `reasoning_effort` to OpenAI-compatible
    // servers (Fenrir, llama-server, OpenAI, OpenRouter, Gemini); the Anthropic provider ignores it.
    std::string reasoning_effort;
    http::Headers extra_headers;

    bool anthropic() const { return provider == "anthropic"; }
};

struct Config {
    LlmSettings llm;
    LlmSettings file_llm;  // llm settings from the file alone (base for profile switches)
    std::string privilege = "auto";
    ShellConfig shell;  // privilege resolved to a concrete mode
    std::string approval = "ask";  // ask, auto, deny
    std::string workspace;
    bool unrestricted_fs = false;
    int max_turns = 24;
    size_t max_tool_output_chars = 12000;
    size_t context_budget_chars = 160000;
    std::string system_prompt_extra;
    bool show_reasoning = true;  // whether chat/ask/the dashboard start with the model's thinking visible
    bool save_sessions = true;   // append every conversation to ~/.sledge/sessions/<id>.jsonl
    std::string config_path;  // the file that was loaded, if any
    std::string profile;
    json::Value profiles;
    std::vector<std::string> warnings;
};

struct ConfigOverrides {
    std::string config_path;
    std::string profile;
    std::string provider;
    std::string api_url;
    std::string api_key;
    std::string model;
    std::string privilege;
    std::string workspace;
    std::string approval;
    std::string tool_mode;
    std::string reasoning_effort;
};

std::string default_config_path();
Config load_config(const ConfigOverrides& overrides);

// Re-derives cfg.llm from the file settings plus profile `name`.
bool apply_profile(Config& cfg, std::string_view name, std::string* error);
// Fills provider-specific defaults: endpoint URL, key variable, tool mode.
void finalize_llm(LlmSettings& llm);
// Lower-cases `value`; false when it is not "" (the model's default), low, medium, high or xhigh.
bool normalize_reasoning_effort(std::string& value);
std::string infer_provider(std::string_view url);
std::string normalize_endpoint(std::string_view url, bool anthropic);

json::Value config_json(const Config& cfg, bool redact = true);
std::string config_template();

}  // namespace sledge
