// Configuration: ~/.config/sledge/config.json, named profiles, environment
// variables (SLEDGE_*) and command-line overrides, in that order. Also the catalog of built-in model providers.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/device_shell.hpp"
#include "core/http.hpp"
#include "core/json.hpp"

namespace sledge {

// ---- providers ---------------------------------------------------------------------------------------------

enum class AuthKind {
    None,          // no sign-in: a model server on this device (local, ollama)
    ApiKey,        // an API key, from the environment or from `sledge login`
    OAuthCopilot,  // GitHub's device sign-in, exchanged for short-lived Copilot tokens (agent/auth.hpp)
    OAuthCodex,    // OpenAI's device sign-in for ChatGPT Plus/Pro/Team subscriptions, refreshed tokens (agent/auth.hpp)
};

struct ProviderInfo {
    std::string name;                  // canonical name, e.g. "github-copilot"
    std::string display;               // "GitHub Copilot"
    std::vector<std::string> aliases;  // other (lower-case) names for the same provider
    std::string url;                   // default chat endpoint; empty for custom
    std::string key_env;               // environment variable that holds the key (or, for Copilot, a GitHub token)
    std::string default_model;         // used when nothing else names a model; empty: the server's own default
    AuthKind auth = AuthKind::ApiKey;
    bool local_server = false;  // a server on this device: XML tool calls and temperature 0.2 by default
};

// The 18 built-in providers, in the order `sledge login` and `sledge providers` list them.
const std::vector<ProviderInfo>& provider_catalog();
// By canonical name or alias, in any case; null when it is none of them.
const ProviderInfo* find_provider(std::string_view name_or_alias);
// The canonical name of `name` when it is a provider or an alias, else `name` trimmed and lower-cased.
std::string canonical_provider(std::string_view name);

// Where the GitHub Copilot sign-in talks to. Always GitHub itself; tests point it at a mock server.
struct GitHubEndpoints {
    std::string web = "https://github.com";      // device flow: /login/device/code, /login/oauth/access_token
    std::string api = "https://api.github.com";  // token exchange: /copilot_internal/v2/token
};

// Where the ChatGPT (OpenAI Codex) sign-in talks to. Always OpenAI itself; tests point it at a mock server.
struct CodexEndpoints {
    // device flow: /api/accounts/deviceauth/usercode, /api/accounts/deviceauth/token; token exchange and renewal:
    // /oauth/token; the page the user opens: /codex/device
    std::string auth = "https://auth.openai.com";
};

// Where the Claude Pro/Max browser sign-in (Anthropic OAuth, PKCE) talks to. Always Anthropic itself; tests point it at
// a mock server.
struct AnthropicEndpoints {
    std::string authorize_url = "https://claude.ai/oauth/authorize";  // the page the user opens
    std::string token_url = "https://api.anthropic.com/v1/oauth/token";      // authorization code exchange
    std::string refresh_url = "https://platform.claude.com/v1/oauth/token";  // renewal with the refresh token
    int callback_port = 54545;  // loopback port of the redirect (127.0.0.1); another free one when it is busy
};

// ---- model settings ----------------------------------------------------------------------------------------

struct LlmSettings {
    std::string provider;  // a name from provider_catalog()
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
    // The credentials file (agent/auth.hpp) that stored logins are read from and refreshed Copilot tokens are written
    // to. Empty: no stored logins are consulted. The program sets it; tests leave it empty and stay independent of
    // the developer's own auth.json.
    std::string auth_path;
    GitHubEndpoints github;
    CodexEndpoints codex;
    AnthropicEndpoints anthropic_endpoints;
    // Anthropic: the key is a Claude subscription token (`sledge login anthropic` saved it as "oauth_anthropic"); sent
    // as a bearer token. Keys that start with sk-ant-oat are treated the same without this flag.
    bool anthropic_oauth = false;

    bool anthropic() const { return provider == "anthropic"; }
    bool codex_provider() const { return provider == "openai-codex"; }  // ChatGPT subscription: the Responses API
    bool local_server() const;  // runs on this device (local, ollama)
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
    bool show_thinking = true;  // whether chat/ask/the dashboard start with the model's thinking visible
    bool save_sessions = true;  // append every conversation to ~/.sledge/sessions/<id>.jsonl
    std::string theme = "default";  // the terminal colors: a name from term::theme_names() (core/term.hpp)
    // Models to try, in order, when the main one fails (rate limit, server error, no connection): each is what
    // `/model` takes, "provider/model", a profile name, a provider alone, or a model of the main provider. See
    // Agent::run().
    std::vector<std::string> fallback_models;
    std::string config_path;  // the file that was loaded, if any
    std::string auth_path;    // credentials file for stored logins; empty: none (see LlmSettings::auth_path)
    std::string profile;
    json::Value profiles;
    std::vector<std::string> warnings;
};

struct ConfigOverrides {
    std::string config_path;
    std::string auth_path;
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

// The file `cfg` was loaded from, or default_config_path() when there was none: where saving goes.
std::string config_file_path(const Config& cfg);
// True when neither the config file nor the credentials file exists yet: this machine has never been through
// `sledge setup`.
bool is_first_run(const Config& cfg);
// Writes settings of `cfg` into the config file at `path`, creating it (mode 600, in a mode 700 directory when that is
// new) and replacing it atomically. Everything else in the file (profiles, endpoints, keys this version does not
// know) stays as it is; comments and trailing commas do not survive, since the file is written back as plain JSON.
// A file that is not a JSON object is left alone and reported in `error`.
//
// `keys` names the settings to write: theme, show_thinking, fallback_models, approval, max_turns,
// context_budget_chars, save_sessions, stream, reasoning_effort, provider, model and profile; empty means all of them.
// `/settings` and `sledge setup` pass only what the user changed, so a flag or an environment variable that applies to
// one run (`--approval auto`, SLEDGE_MODEL) never ends up in the file. Writing "provider" for another provider than the
// file has also drops the endpoint, key, tool mode, temperature and headers that belonged to the old one.
bool save_config(const Config& cfg, const std::string& path, std::string* error,
                 const std::vector<std::string>& keys = {});

// Re-derives cfg.llm from the file settings plus profile `name`.
bool apply_profile(Config& cfg, std::string_view name, std::string* error);

// What `/model <spec>` and `--model` can name: "openrouter/anthropic/claude-sonnet-4.5" is provider "openrouter" and
// model "anthropic/claude-sonnet-4.5". The text before the first '/' counts as a provider only when it is one of the
// built-in providers or an alias (a Together model such as "Qwen/Qwen2.5-Coder-32B-Instruct" stays a model name),
// and a bare provider name ("ollama") selects that provider with its default model. Otherwise only `model` is set.
struct ModelSpec {
    std::string provider;  // canonical; empty when the spec names no provider
    std::string model;     // empty: the provider's default
};
ModelSpec parse_model_spec(std::string_view spec);
// Switches cfg.llm: to the profile `spec` names, else to the provider and model of parse_model_spec(), else to that
// model of the current provider. A new provider starts from its own defaults (endpoint, key variable, tool mode,
// model), as when it is chosen with --provider. False, with `error` set, when `spec` is empty.
bool select_model(Config& cfg, std::string_view spec, std::string* error);
// Switches cfg.llm to `provider` and `model` (empty: the provider's default, or the one `sledge login` saved), as
// --provider and --model do, and never to a profile that happens to have the provider's name, which select_model()
// would take ("gemini" is a profile of the config template). A different provider starts from its own endpoint, key
// variable, tool mode and model; the same one keeps the endpoint it has.
void select_provider(Config& cfg, std::string_view provider, std::string_view model);

// Fills provider-specific defaults: endpoint URL, key variable, tool mode, model. With `auth_path` (agent/auth.hpp's
// credentials file) the endpoint and model that `sledge login` saved for the provider come before the built-in ones.
void finalize_llm(LlmSettings& llm, const std::string& auth_path = std::string());
// Lower-cases `value`; false when it is not "" (the model's default), low, medium, high or xhigh.
bool normalize_reasoning_effort(std::string& value);
std::string infer_provider(std::string_view url);
std::string normalize_endpoint(std::string_view url, bool anthropic);

json::Value config_json(const Config& cfg, bool redact = true);
std::string config_template();

}  // namespace sledge
