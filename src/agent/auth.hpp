// Credentials for the model providers: the file `sledge login` writes, GitHub Copilot's device sign-in with its
// short-lived token refresh, and the resolution of what a request needs (key, endpoint, required headers).
//
// The credentials file is ~/.config/sledge/auth.json ($SLEDGE_AUTH, or $XDG_CONFIG_HOME/sledge/auth.json). It maps a
// provider name to one login:
//
//   "anthropic":      {"type": "api_key", "api_key": "...", "api_url": "...", "default_model": "..."}
//   "github-copilot": {"type": "oauth_copilot", "github_token": "ghu_...", "copilot_token": "...",
//                      "copilot_expires_at": 1766400000, "api_base": "https://api.githubcopilot.com",
//                      "default_model": "..."}
//   "openai-codex":   {"type": "oauth_codex", "access_token": "eyJ...", "refresh_token": "...",
//                      "expires_at": 1766400000, "account_id": "...", "default_model": "..."}
//
// (`api_url` and `default_model` are optional.) The file is mode 0600 in a 0700 directory and is replaced atomically.
// Sledge's file tools never see it: the program passes default_auth_path() to the Workspace as a private file.
//
// Where a request gets its key, first match wins: the key given explicitly (config file, profile, SLEDGE_API_KEY),
// the provider's environment variable (OPENAI_API_KEY, ...), then the login saved here. GitHub Copilot works with
// two tokens: the long-lived GitHub token from the device sign-in, and the Copilot token it is exchanged for, which
// lasts about half an hour. resolve_auth() renews the latter when it is missing or about to expire, and keeps the
// renewed token in this file. A ChatGPT subscription login (openai-codex) works the same way with one access token
// and a refresh token, renewed by resolve_auth() when it is within kCodexRefreshMarginSec of expiring.
#pragma once

#include <atomic>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "agent/config.hpp"
#include "core/http.hpp"

namespace sledge {

// The public client id of GitHub's Copilot editor plugins (the same one VS Code, JetBrains and `gh copilot` use),
// and the only scope its device flow needs.
constexpr const char* kCopilotClientId = "Iv1.b507a08c87ecfe98";
constexpr const char* kCopilotScope = "read:user";
constexpr const char* kCopilotDefaultApi = "https://api.githubcopilot.com";
// A Copilot token that expires within this many seconds is renewed before it is used.
constexpr int kCopilotRefreshMarginSec = 120;

// The public client id of OpenAI's Codex CLI sign-in (the one every Codex client uses for the ChatGPT device flow).
constexpr const char* kCodexClientId = "app_EMoamEEZ73f0CkXaXp7hrann";
constexpr const char* kCodexRedirectUri = "https://auth.openai.com/deviceauth/callback";
// A Codex access token that expires within this many seconds is renewed before it is used.
constexpr int kCodexRefreshMarginSec = 120;
// The Codex client version the ChatGPT backend's model list is asked for (GET .../codex/models?client_version=...).
constexpr const char* kCodexClientVersion = "0.172.0";

// $SLEDGE_AUTH, else $XDG_CONFIG_HOME/sledge/auth.json, else ~/.config/sledge/auth.json.
std::string default_auth_path();

// ---- the credentials file -------------------------------------------------------------------------------------

struct StoredCredential {
    std::string provider;  // canonical name
    std::string type;      // "api_key", "oauth_copilot" or "oauth_codex"
    std::string api_key;
    std::string api_url;        // optional: replaces the provider's endpoint (a custom endpoint lives only here)
    std::string default_model;  // optional
    std::string github_token;   // oauth_copilot: the long-lived GitHub token
    std::string copilot_token;  // oauth_copilot: the short-lived Copilot token
    int64_t copilot_expires_at = 0;  // unix seconds
    std::string api_base;            // oauth_copilot: endpoints.api of the token exchange
    std::string access_token;        // oauth_codex: the bearer token for the ChatGPT backend
    std::string refresh_token;       // oauth_codex: renews the access token
    int64_t expires_at = 0;          // oauth_codex: unix seconds the access token expires
    std::string account_id;          // oauth_codex: chatgpt_account_id, sent as the chatgpt-account-id header

    bool copilot() const { return type == "oauth_copilot"; }
    bool codex() const { return type == "oauth_codex"; }
    bool oauth() const { return copilot() || codex(); }
};

// Every call reads the file afresh: it is tiny, and another sledge process may have changed it.
std::optional<StoredCredential> load_credential(const std::string& path, std::string_view provider);
std::vector<StoredCredential> load_credentials(const std::string& path);  // in file order
// Empty when the file is missing or readable JSON; otherwise why it cannot be used (saving refuses to overwrite it).
std::string credentials_file_error(const std::string& path);
// Adds or replaces the login of `cred.provider`, leaving every other entry (and any key this version does not know)
// as it was. Creates the directory (mode 0700) and the file (mode 0600), then renames over the old file.
bool save_credential(const std::string& path, const StoredCredential& cred, std::string* error);
// True when a login was removed; false with an empty `error` when there was none.
bool remove_credential(const std::string& path, std::string_view provider, std::string* error);

// ---- GitHub Copilot ---------------------------------------------------------------------------------------------

// The headers Copilot's API insists on: it refuses requests that do not say which editor they come from.
http::Headers copilot_headers();

struct CopilotSession {
    std::string token;       // the short-lived Copilot token
    int64_t expires_at = 0;  // unix seconds
    std::string api_base;    // endpoints.api of the exchange (https://api.individual.githubcopilot.com, ...)
};

struct CopilotExchange {
    bool ok = false;
    std::string error;
    int http_status = 0;
    CopilotSession session;
};
// GET <github.api>/copilot_internal/v2/token with the GitHub token.
CopilotExchange exchange_copilot_token(std::string_view github_token, const GitHubEndpoints& github,
                                       const std::atomic<bool>* cancel = nullptr);

// What GitHub's device-code endpoint answers (RFC 8628).
struct DeviceCode {
    std::string device_code;
    std::string user_code;          // what the user types, "ABCD-1234"
    std::string verification_uri;   // where, "https://github.com/login/device"
    int expires_in = 900;           // seconds the code stays valid
    int interval = 5;               // seconds between polls
};

struct CopilotLoginOptions {
    GitHubEndpoints github;
    // Shows the user where to go and what to type. Default: prints
    // "Open https://github.com/login/device and enter code: ABCD-1234" to standard output.
    std::function<void(const DeviceCode&)> on_code;
    // Waits `wait_ms` between two polls; false when the login was cancelled meanwhile. Default: a sleep that ends
    // when `cancel` becomes true.
    std::function<bool(int64_t wait_ms)> wait;
    const std::atomic<bool>* cancel = nullptr;  // Ctrl+C
};

struct CopilotLoginResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    StoredCredential credential;  // what was saved
};
// RFC 8628 device flow: asks for a device code, shows it, polls every `interval` seconds (adding 5 s on slow_down)
// until the user approves, exchanges the GitHub token for a Copilot token at once, and saves both to `auth_path`.
CopilotLoginResult copilot_device_login(const std::string& auth_path, const CopilotLoginOptions& options = {});

// Forgets the Copilot tokens this process holds (after a logout).
void forget_copilot_sessions();

// ---- ChatGPT subscription (OpenAI Codex) --------------------------------------------------------------------------

// The `chatgpt_account_id` of a ChatGPT JWT: base64url-decodes the payload and reads
// ["https://api.openai.com/auth"]["chatgpt_account_id"]. Empty when `jwt` is not a JWT or carries no account id.
std::string decode_codex_account_id(std::string_view jwt);

struct CodexLoginOptions {
    CodexEndpoints codex;
    // Shows the user where to go and what to type (DeviceCode::device_code is the device_auth_id). Default: prints
    // "Open https://auth.openai.com/codex/device and enter code: ABCD-12345" to standard output.
    std::function<void(const DeviceCode&)> on_code;
    // Waits `wait_ms` between two polls; false when the login was cancelled meanwhile. Default: a sleep that ends
    // when `cancel` becomes true.
    std::function<bool(int64_t wait_ms)> wait;
    const std::atomic<bool>* cancel = nullptr;  // Ctrl+C
};

struct CodexLoginResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    int http_status = 0;
    StoredCredential credential;  // what was saved
};
// OpenAI's device flow: asks for a user code, shows it, polls until the user approves (HTTP 403/404 mean "not yet"),
// exchanges the authorization code for tokens and saves them to `auth_path` (type "oauth_codex").
CodexLoginResult codex_device_login(const std::string& auth_path, const CodexLoginOptions& options = {});
// Renews the saved "openai-codex" login with its refresh token and saves the new tokens (a refresh token the server
// leaves out is kept). Fails when nothing is saved, the login has no refresh token, or the server refuses.
CodexLoginResult refresh_codex_token(const std::string& auth_path, const CodexEndpoints& endpoints = {},
                                     const std::atomic<bool>* cancel = nullptr);

// ---- what a request needs --------------------------------------------------------------------------------------------

struct ResolvedAuth {
    bool ok = true;
    std::string error;  // why the credentials could not be had (not signed in, renewal refused)
    std::string api_key;      // sent as the bearer token (x-api-key for Anthropic); empty: none
    std::string api_url;      // the endpoint the sign-in dictates (Copilot: <endpoints.api>/chat/completions); may be empty
    http::Headers headers;    // headers the provider requires
    bool anthropic_oauth = false;  // Anthropic: `api_key` is a Claude subscription token (sent as a bearer token)
    std::string source;       // "config", "env", "auth.json", "github" or "none"
};

// The key by the order above. `source` (may be null) says where it came from: "config" (given explicitly),
// "env", "auth.json" or "none".
std::string resolve_api_key(const LlmSettings& s, std::string* source = nullptr);
// Everything a request to `s.provider` needs now. For Copilot that means renewing the token when it is missing or
// within kCopilotRefreshMarginSec of expiring (or when `force_refresh` is set after a 401), and saving the new one;
// a saved ChatGPT login is renewed the same way (kCodexRefreshMarginSec) and brings its required headers.
ResolvedAuth resolve_auth(const LlmSettings& s, bool force_refresh = false, const std::atomic<bool>* cancel = nullptr);
// `s` with the key, the endpoint (when `s` still has the provider's built-in one) and the required headers of `auth`.
LlmSettings with_auth(const LlmSettings& s, const ResolvedAuth& auth);

// ---- who is signed in -----------------------------------------------------------------------------------------------

struct ProviderStatus {
    const ProviderInfo* info = nullptr;
    std::string auth;       // "oauth", "api_key", "env" or "none": where the credentials come from
    bool stored = false;    // the credentials file holds a login for it
    bool env_set = false;   // its environment variable is set
    std::string endpoint;   // where requests go: the saved URL, else the built-in one
    std::string model;      // the saved default model, else the built-in one ("": the server's own)
};
// One entry per provider_catalog() provider, in that order. `auth_path` empty: nothing is stored.
std::vector<ProviderStatus> provider_statuses(const std::string& auth_path);

}  // namespace sledge
