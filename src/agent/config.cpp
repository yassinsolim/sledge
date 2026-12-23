#include "agent/config.hpp"

#include <algorithm>
#include <filesystem>

#include <sys/stat.h>

#include "agent/auth.hpp"
#include "core/term.hpp"
#include "core/util.hpp"

namespace sledge {

namespace {

// The Copilot endpoint is only the fallback: the token exchange names the host for the account.
constexpr const char* kCopilotChatUrl = "https://api.githubcopilot.com/chat/completions";
// ChatGPT's Responses endpoint for subscription logins: not a chat-completions URL, so it is used exactly as written.
constexpr const char* kCodexResponsesUrl = "https://chatgpt.com/backend-api/codex/responses";

std::vector<ProviderInfo> build_catalog() {
    std::vector<ProviderInfo> c;
    const auto add = [&](const char* name, const char* display, std::vector<std::string> aliases, const char* url,
                         const char* key_env, const char* model, AuthKind auth, bool local_server = false) {
        ProviderInfo p;
        p.name = name;
        p.display = display;
        p.aliases = std::move(aliases);
        p.url = url;
        p.key_env = key_env;
        p.default_model = model;
        p.auth = auth;
        p.local_server = local_server;
        c.push_back(std::move(p));
    };
    add("local", "Local server (Fenrir, llama.cpp)", {"fenrir", "llama", "llama-server", "llamacpp", "llama.cpp"},
        "http://127.0.0.1:8080/v1/chat/completions", "", "", AuthKind::None, true);
    add("ollama", "Ollama", {}, "http://127.0.0.1:11434/v1/chat/completions", "", "", AuthKind::None, true);
    add("github-copilot", "GitHub Copilot", {"copilot", "github"}, kCopilotChatUrl, "GITHUB_COPILOT_TOKEN", "gpt-4.1",
        AuthKind::OAuthCopilot);
    add("anthropic", "Anthropic (Claude)", {"claude"}, "https://api.anthropic.com/v1/messages", "ANTHROPIC_API_KEY",
        "claude-sonnet-4-5", AuthKind::ApiKey);
    add("openai", "OpenAI", {"gpt", "chatgpt"}, "https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY",
        "gpt-5-mini", AuthKind::ApiKey);
    add("openai-codex", "OpenAI Codex (ChatGPT subscription)", {"codex", "chatgpt-oauth"}, kCodexResponsesUrl,
        "OPENAI_CODEX_TOKEN", "gpt-5.3-codex", AuthKind::OAuthCodex);
    add("gemini", "Google Gemini", {"google"},
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY",
        "gemini-2.5-flash", AuthKind::ApiKey);
    add("openrouter", "OpenRouter", {}, "https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY",
        "anthropic/claude-sonnet-4.5", AuthKind::ApiKey);
    add("xai", "xAI (Grok)", {"grok"}, "https://api.x.ai/v1/chat/completions", "XAI_API_KEY", "grok-4",
        AuthKind::ApiKey);
    add("deepseek", "DeepSeek", {}, "https://api.deepseek.com/v1/chat/completions", "DEEPSEEK_API_KEY",
        "deepseek-chat", AuthKind::ApiKey);
    add("groq", "Groq", {}, "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY",
        "llama-3.3-70b-versatile", AuthKind::ApiKey);
    add("mistral", "Mistral", {}, "https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY",
        "mistral-large-latest", AuthKind::ApiKey);
    add("together", "Together AI", {}, "https://api.together.xyz/v1/chat/completions", "TOGETHER_API_KEY",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo", AuthKind::ApiKey);
    add("fireworks", "Fireworks AI", {}, "https://api.fireworks.ai/inference/v1/chat/completions",
        "FIREWORKS_API_KEY", "accounts/fireworks/models/llama-v3p3-70b-instruct", AuthKind::ApiKey);
    add("cerebras", "Cerebras", {}, "https://api.cerebras.ai/v1/chat/completions", "CEREBRAS_API_KEY",
        "gpt-oss-120b", AuthKind::ApiKey);
    add("moonshot", "Moonshot (Kimi)", {"kimi"}, "https://api.moonshot.ai/v1/chat/completions", "MOONSHOT_API_KEY",
        "kimi-k2-0905-preview", AuthKind::ApiKey);
    add("zai", "Z.AI (GLM)", {"zhipu", "glm"}, "https://api.z.ai/api/paas/v4/chat/completions", "ZAI_API_KEY",
        "glm-4.6", AuthKind::ApiKey);
    add("custom", "Custom endpoint", {}, "", "", "", AuthKind::ApiKey);
    return c;
}

void apply_llm_object(LlmSettings& llm, const json::Value& o) {
    if (!o.is_object()) return;
    if (o.get("provider").is_string()) llm.provider = canonical_provider(o.get("provider").as_string());
    if (o.get("api_url").is_string()) llm.api_url = o.get("api_url").as_string();
    if (o.get("api_key").is_string()) llm.api_key = o.get("api_key").as_string();
    if (o.get("api_key_env").is_string()) llm.api_key_env = o.get("api_key_env").as_string();
    if (o.get("model").is_string()) llm.model = o.get("model").as_string();
    if (o.get("temperature").is_number()) llm.temperature = o.get("temperature").as_double();
    if (o.get("max_tokens").is_number()) llm.max_tokens = static_cast<int>(o.get("max_tokens").as_int());
    if (o.get("stream").is_bool()) llm.stream = o.get("stream").as_bool();
    if (o.get("timeout_sec").is_number()) llm.timeout_sec = static_cast<int>(o.get("timeout_sec").as_int());
    if (o.get("tool_mode").is_string()) llm.tool_mode = to_lower(o.get("tool_mode").as_string());
    if (o.get("reasoning_effort").is_string()) llm.reasoning_effort = std::string(trim(o.get("reasoning_effort").as_string()));
    if (o.get("headers").is_object()) {
        llm.extra_headers.clear();
        for (const json::Member& m : o.get("headers").as_object()) {
            if (m.value.is_string()) llm.extra_headers.push_back(http::Header{m.key, m.value.as_string()});
        }
    }
}

// Switching providers through env/flags drops endpoint details that belonged
// to the previous provider. That includes its custom headers: they can carry credentials, which must not be sent to
// another provider's host.
void set_provider(LlmSettings& llm, std::string_view provider) {
    const std::string p = canonical_provider(provider);
    if (p == llm.provider) return;
    llm.provider = p;
    llm.api_url.clear();
    llm.api_key.clear();
    llm.api_key_env.clear();
    llm.model.clear();
    llm.tool_mode.clear();
    llm.temperature.reset();
    llm.reasoning_effort.clear();
    llm.extra_headers.clear();
}

void apply_overrides(LlmSettings& llm, const std::string& provider, const std::string& url, const std::string& key,
                     const std::string& model, const std::string& tool_mode, const std::string& reasoning_effort) {
    if (!provider.empty()) set_provider(llm, provider);
    if (!url.empty()) llm.api_url = url;
    if (!key.empty()) llm.api_key = key;
    if (!model.empty()) llm.model = model;
    if (!tool_mode.empty()) llm.tool_mode = to_lower(tool_mode);
    if (!reasoning_effort.empty()) llm.reasoning_effort = std::string(trim(reasoning_effort));
}

// "ignoring ..." message for a reasoning_effort that normalize_reasoning_effort rejected.
std::string bad_effort_message(const std::string& value) {
    return "unknown reasoning_effort '" + value + "' (use low, medium, high or xhigh)";
}

// "fallback_models": ["openai/gpt-5-mini", "local"]; one string is a list of one. Blank entries are dropped.
std::vector<std::string> parse_fallback_models(const json::Value& v, std::vector<std::string>& warnings) {
    std::vector<std::string> out;
    const auto add = [&](const json::Value& item) {
        if (!item.is_string()) {
            warnings.push_back("ignoring an entry of fallback_models that is not a string");
            return;
        }
        const std::string spec(trim(item.as_string()));
        if (!spec.empty()) out.push_back(spec);
    };
    if (v.is_array()) {
        for (const json::Value& item : v.as_array()) add(item);
    } else if (!v.is_null()) {
        add(v);
    }
    return out;
}

}  // namespace

const std::vector<ProviderInfo>& provider_catalog() {
    static const std::vector<ProviderInfo> catalog = build_catalog();
    return catalog;
}

const ProviderInfo* find_provider(std::string_view name_or_alias) {
    const std::string n = to_lower(trim(name_or_alias));
    if (n.empty()) return nullptr;
    for (const ProviderInfo& p : provider_catalog()) {
        if (n == p.name || std::find(p.aliases.begin(), p.aliases.end(), n) != p.aliases.end()) return &p;
    }
    return nullptr;
}

std::string canonical_provider(std::string_view name) {
    if (const ProviderInfo* p = find_provider(name)) return p->name;
    return to_lower(trim(name));
}

bool LlmSettings::local_server() const {
    const ProviderInfo* p = find_provider(provider);
    return p && p->local_server;
}

std::string default_config_path() {
    std::string p = env("SLEDGE_CONFIG");
    if (!p.empty()) return p;
    const std::string xdg = env("XDG_CONFIG_HOME");
    if (!xdg.empty()) return xdg + "/sledge/config.json";
    return home_dir() + "/.config/sledge/config.json";
}

std::string infer_provider(std::string_view url) {
    const std::string u = to_lower(url);
    // Hosted providers by their host name, most specific first.
    static const std::pair<const char*, const char*> kHosts[] = {
        {"githubcopilot.com", "github-copilot"},
        {"anthropic.com", "anthropic"},
        {"openrouter.ai", "openrouter"},
        {"chatgpt.com/backend-api/codex", "openai-codex"},
        {"api.openai.com", "openai"},
        {"generativelanguage.googleapis.com", "gemini"},
        {"api.x.ai", "xai"},
        {"deepseek.com", "deepseek"},
        {"groq.com", "groq"},
        {"mistral.ai", "mistral"},
        {"together.xyz", "together"},
        {"fireworks.ai", "fireworks"},
        {"cerebras.ai", "cerebras"},
        {"moonshot.ai", "moonshot"},
        {"moonshot.cn", "moonshot"},
        {"api.z.ai", "zai"},
        {"bigmodel.cn", "zai"},
    };
    for (const auto& [host, provider] : kHosts) {
        if (contains(u, host)) return provider;
    }
    if (contains(u, "127.0.0.1") || contains(u, "localhost") || contains(u, "[::1]") || u.rfind("http://", 0) == 0) {
        // Ollama's own port.
        return contains(u, ":11434") ? "ollama" : "local";
    }
    return "custom";
}

namespace {

// "/v1", "/v4", "/api/v1": a path that ends in a version segment is a base URL.
bool ends_with_version_segment(std::string_view path) {
    const size_t slash = path.find_last_of('/');
    const std::string_view last = slash == std::string_view::npos ? path : path.substr(slash + 1);
    if (last.size() < 2 || last.front() != 'v') return false;
    return std::all_of(last.begin() + 1, last.end(), [](char c) { return c >= '0' && c <= '9'; });
}

}  // namespace

std::string normalize_endpoint(std::string_view url, bool anthropic) {
    std::string u(trim(url));
    while (!u.empty() && u.back() == '/') u.pop_back();
    if (u.empty()) return u;
    const std::string leaf = anthropic ? "/messages" : "/chat/completions";
    if (u.size() >= leaf.size() && u.compare(u.size() - leaf.size(), leaf.size(), leaf) == 0) return u;
    auto parsed = http::parse_url(u);
    if (!parsed) return u;
    const std::string path = parsed->target;
    if (path == "/" || path.empty()) return u + "/v1" + leaf;
    if (ends_with_version_segment(path)) return u + leaf;
    for (const char* base : {"/openai", "/v1beta/openai"}) {
        const std::string b(base);
        if (path.size() >= b.size() && path.compare(path.size() - b.size(), b.size(), b) == 0) return u + leaf;
    }
    return u;
}

void finalize_llm(LlmSettings& llm, const std::string& auth_path) {
    if (llm.provider.empty()) llm.provider = llm.api_url.empty() ? "local" : infer_provider(llm.api_url);
    llm.provider = canonical_provider(llm.provider);
    const ProviderInfo* d = find_provider(llm.provider);
    if (!d) {
        d = find_provider("custom");
        llm.provider = "custom";
    }
    if (!auth_path.empty()) llm.auth_path = auth_path;
    // What `sledge login` saved for this provider: the endpoint (custom endpoints live only here) and the model.
    std::optional<StoredCredential> stored;
    if (!llm.auth_path.empty() && d->auth != AuthKind::None) stored = load_credential(llm.auth_path, llm.provider);
    if (llm.api_url.empty()) llm.api_url = stored && !stored->api_url.empty() ? stored->api_url : d->url;
    llm.api_url = normalize_endpoint(llm.api_url, llm.anthropic());
    if (llm.api_key.empty()) {
        const std::string var = !llm.api_key_env.empty() ? llm.api_key_env : d->key_env;
        if (!var.empty()) llm.api_key = env(var.c_str());
    }
    // "auto" picks by provider: local servers get the XML protocol, which works
    // whether or not the server implements native tool calling.
    if (llm.tool_mode != "native" && llm.tool_mode != "xml") {
        llm.tool_mode = d->local_server ? "xml" : "native";
    }
    if (!llm.temperature && d->local_server) llm.temperature = 0.2;
    if (llm.model.empty()) llm.model = stored && !stored->default_model.empty() ? stored->default_model : d->default_model;
    if (llm.max_tokens <= 0) llm.max_tokens = 4096;
    if (llm.timeout_sec <= 0) llm.timeout_sec = 900;
}

bool normalize_reasoning_effort(std::string& value) {
    value = to_lower(trim(value));
    return value.empty() || value == "low" || value == "medium" || value == "high" || value == "xhigh";
}

bool apply_profile(Config& cfg, std::string_view name, std::string* error) {
    const json::Value* p = cfg.profiles.find(name);
    if (!p || !p->is_object()) {
        if (error) {
            std::string names;
            for (const json::Member& m : cfg.profiles.as_object()) names += (names.empty() ? "" : ", ") + m.key;
            *error = "no profile named '" + std::string(name) + "'" + (names.empty() ? "" : " (have: " + names + ")");
        }
        return false;
    }
    LlmSettings llm = cfg.file_llm;
    // A profile that names a provider starts from that provider's defaults.
    if (p->get("provider").is_string()) set_provider(llm, p->get("provider").as_string());
    apply_llm_object(llm, *p);
    if (!normalize_reasoning_effort(llm.reasoning_effort)) {
        if (error) *error = "profile '" + std::string(name) + "': " + bad_effort_message(llm.reasoning_effort);
        return false;
    }
    finalize_llm(llm, cfg.auth_path);
    cfg.llm = std::move(llm);
    cfg.profile = std::string(name);
    return true;
}

ModelSpec parse_model_spec(std::string_view spec) {
    spec = trim(spec);
    ModelSpec out;
    const size_t slash = spec.find('/');
    if (slash != std::string_view::npos) {
        if (const ProviderInfo* p = find_provider(spec.substr(0, slash))) {
            out.provider = p->name;
            out.model = std::string(trim(spec.substr(slash + 1)));
            return out;
        }
    } else if (const ProviderInfo* p = find_provider(spec)) {
        out.provider = p->name;
        return out;
    }
    out.model = std::string(spec);
    return out;
}

bool select_model(Config& cfg, std::string_view spec, std::string* error) {
    const std::string name(trim(spec));
    if (name.empty()) {
        if (error) *error = "no model given";
        return false;
    }
    if (cfg.profiles.find(name)) return apply_profile(cfg, name, error);
    const ModelSpec ms = parse_model_spec(name);
    LlmSettings llm = cfg.llm;
    if (!ms.provider.empty()) set_provider(llm, ms.provider);
    if (!ms.model.empty()) llm.model = ms.model;
    finalize_llm(llm, cfg.auth_path);
    cfg.llm = std::move(llm);
    cfg.profile.clear();
    return true;
}

void select_provider(Config& cfg, std::string_view provider, std::string_view model) {
    LlmSettings llm = cfg.llm;
    set_provider(llm, provider);
    llm.model = std::string(trim(model));
    finalize_llm(llm, cfg.auth_path);
    cfg.llm = std::move(llm);
    cfg.profile.clear();
}

Config load_config(const ConfigOverrides& ov) {
    Config cfg;
    cfg.config_path = !ov.config_path.empty() ? ov.config_path : default_config_path();
    cfg.auth_path = ov.auth_path;
    std::string requested_profile;
    if (auto text = read_text_file(cfg.config_path, 1u << 20)) {
        json::ParseError err;
        json::ParseOptions popt;
        popt.allow_comments = true;
        popt.allow_trailing_commas = true;
        auto root = json::parse(*text, &err, popt);
        if (!root || !root->is_object()) {
            cfg.warnings.push_back("ignoring " + cfg.config_path + ": " + (root ? "not a JSON object" : err.to_string()));
        } else {
            apply_llm_object(cfg.llm, *root);
            if (!normalize_reasoning_effort(cfg.llm.reasoning_effort)) {
                cfg.warnings.push_back("ignoring " + bad_effort_message(cfg.llm.reasoning_effort));
                cfg.llm.reasoning_effort.clear();
            }
            const json::Value& r = *root;
            if (r.get("privilege").is_string()) cfg.privilege = r.get("privilege").as_string();
            if (r.get("rish_path").is_string()) cfg.shell.rish_path = r.get("rish_path").as_string();
            if (r.get("su_path").is_string()) cfg.shell.su_path = r.get("su_path").as_string();
            if (r.get("adb_path").is_string()) cfg.shell.adb_path = r.get("adb_path").as_string();
            if (r.get("adb_serial").is_string()) cfg.shell.adb_serial = r.get("adb_serial").as_string();
            if (r.get("approval").is_string()) cfg.approval = to_lower(r.get("approval").as_string());
            if (r.get("workspace").is_string()) cfg.workspace = r.get("workspace").as_string();
            if (r.get("unrestricted_fs").is_bool()) cfg.unrestricted_fs = r.get("unrestricted_fs").as_bool();
            if (r.get("max_turns").is_number()) cfg.max_turns = static_cast<int>(r.get("max_turns").as_int());
            if (r.get("max_tool_output_chars").is_number()) {
                cfg.max_tool_output_chars = static_cast<size_t>(std::max<int64_t>(1000, r.get("max_tool_output_chars").as_int()));
            }
            if (r.get("context_budget_chars").is_number()) {
                cfg.context_budget_chars = static_cast<size_t>(std::max<int64_t>(8000, r.get("context_budget_chars").as_int()));
            }
            if (r.get("system_prompt_extra").is_string()) cfg.system_prompt_extra = r.get("system_prompt_extra").as_string();
            if (r.get("show_thinking").is_bool()) {
                cfg.show_thinking = r.get("show_thinking").as_bool();
            } else if (r.get("show_reasoning").is_bool()) {
                cfg.show_thinking = r.get("show_reasoning").as_bool();  // what config files called it before show_thinking
            }
            if (r.get("theme").is_string()) {
                const std::string theme = term::canonical_theme(r.get("theme").as_string());
                if (theme.empty()) {
                    cfg.warnings.push_back("unknown theme '" + r.get("theme").as_string() + "' (use " +
                                           join(term::theme_names(), ", ") + "); using default");
                } else {
                    cfg.theme = theme;
                }
            }
            if (r.contains("fallback_models")) cfg.fallback_models = parse_fallback_models(r.get("fallback_models"), cfg.warnings);
            if (r.get("save_sessions").is_bool()) cfg.save_sessions = r.get("save_sessions").as_bool();
            if (r.get("profiles").is_object()) cfg.profiles = r.get("profiles");
            if (r.get("profile").is_string()) requested_profile = r.get("profile").as_string();
        }
    } else if (!ov.config_path.empty()) {
        cfg.warnings.push_back("config file not found: " + ov.config_path);
    } else {
        cfg.config_path.clear();
    }
    cfg.file_llm = cfg.llm;

    if (!env("SLEDGE_PROFILE").empty()) requested_profile = env("SLEDGE_PROFILE");
    if (!ov.profile.empty()) requested_profile = ov.profile;
    if (!requested_profile.empty()) {
        std::string err;
        if (!apply_profile(cfg, requested_profile, &err)) cfg.warnings.push_back(err);
    }

    apply_overrides(cfg.llm, env("SLEDGE_PROVIDER"), env("SLEDGE_API_URL"), env("SLEDGE_API_KEY"), env("SLEDGE_MODEL"),
                    env("SLEDGE_TOOL_MODE"), env("SLEDGE_REASONING_EFFORT"));
    apply_overrides(cfg.llm, ov.provider, ov.api_url, ov.api_key, ov.model, ov.tool_mode, ov.reasoning_effort);
    if (!normalize_reasoning_effort(cfg.llm.reasoning_effort)) {
        cfg.warnings.push_back("ignoring " + bad_effort_message(cfg.llm.reasoning_effort));
        cfg.llm.reasoning_effort.clear();
    }
    finalize_llm(cfg.llm, cfg.auth_path);

    if (!env("SLEDGE_PRIVILEGE").empty()) cfg.privilege = env("SLEDGE_PRIVILEGE");
    if (!ov.privilege.empty()) cfg.privilege = ov.privilege;
    if (!env("SLEDGE_WORKSPACE").empty()) cfg.workspace = env("SLEDGE_WORKSPACE");
    if (!ov.workspace.empty()) cfg.workspace = ov.workspace;
    if (!env("SLEDGE_APPROVAL").empty()) cfg.approval = to_lower(env("SLEDGE_APPROVAL"));
    if (!ov.approval.empty()) cfg.approval = to_lower(ov.approval);
    if (!env("SLEDGE_ADB_SERIAL").empty()) cfg.shell.adb_serial = env("SLEDGE_ADB_SERIAL");

    cfg.privilege = to_lower(trim(cfg.privilege));
    if (cfg.privilege.empty() || cfg.privilege == "auto") {
        cfg.shell.mode = auto_privilege(cfg.shell);
    } else if (auto p = parse_privilege(cfg.privilege)) {
        cfg.shell.mode = *p;
    } else {
        cfg.warnings.push_back("unknown privilege '" + cfg.privilege + "' (use auto, direct, rish, su or adb); using direct");
        cfg.shell.mode = Privilege::Direct;
    }
    if (cfg.approval != "ask" && cfg.approval != "auto" && cfg.approval != "deny") {
        cfg.warnings.push_back("unknown approval '" + cfg.approval + "' (use ask, auto or deny); using ask");
        cfg.approval = "ask";
    }
    if (cfg.workspace.empty()) {
        std::error_code ec;
        cfg.workspace = std::filesystem::current_path(ec).string();
    }
    cfg.max_turns = std::clamp(cfg.max_turns, 1, 200);
    return cfg;
}

std::string config_file_path(const Config& cfg) { return cfg.config_path.empty() ? default_config_path() : cfg.config_path; }

bool is_first_run(const Config& cfg) {
    return !path_exists(config_file_path(cfg)) && (cfg.auth_path.empty() || !path_exists(cfg.auth_path));
}

namespace {

// The settings save_config() can write, under the names the file has for them.
constexpr const char* kSavedKeys[] = {
    "theme",         "show_thinking", "fallback_models", "approval", "max_turns",  "context_budget_chars",
    "save_sessions", "stream",        "reasoning_effort", "provider", "model",     "profile",
};

// The file keys that only make sense for the provider they were written for.
constexpr const char* kProviderKeys[] = {"api_url", "api_key", "api_key_env", "tool_mode", "temperature", "headers"};

// The provider a config file selects: the one it names, else the one its endpoint belongs to, else the local server.
std::string provider_of_file(const json::Value& root) {
    if (root.get("provider").is_string() && !trim(root.get("provider").as_string()).empty()) {
        return canonical_provider(root.get("provider").as_string());
    }
    const std::string url = root.get("api_url").is_string() ? root.get("api_url").as_string() : std::string();
    return url.empty() ? std::string("local") : infer_provider(url);
}

// Sets `key` to `value`, or removes it when `keep` is false.
void set_or_erase(json::Value& root, const char* key, bool keep, json::Value value) {
    if (keep) {
        root.set(key, std::move(value));
    } else {
        root.erase(key);
    }
}

}  // namespace

bool save_config(const Config& cfg, const std::string& path, std::string* error, const std::vector<std::string>& keys) {
    const auto fail = [&](std::string message) {
        if (error) *error = std::move(message);
        return false;
    };
    for (const std::string& key : keys) {
        if (std::find(std::begin(kSavedKeys), std::end(kSavedKeys), key) == std::end(kSavedKeys)) {
            return fail("not a setting that is saved: " + key);
        }
    }
    const auto wanted = [&](const char* key) { return keys.empty() || std::find(keys.begin(), keys.end(), key) != keys.end(); };

    // A config file that is a symbolic link (a dotfiles repository) is written through, not replaced by a plain file.
    std::string target = path;
    std::error_code ec;
    if (std::filesystem::is_symlink(path, ec)) {
        const std::filesystem::path resolved = std::filesystem::weakly_canonical(path, ec);
        if (!ec) target = resolved.string();
    }

    json::Value root = json::Value::object();
    if (auto text = read_text_file(target, 1u << 20)) {
        if (!trim(*text).empty()) {
            json::ParseError parse_error;
            json::ParseOptions options;
            options.allow_comments = true;
            options.allow_trailing_commas = true;
            auto parsed = json::parse(*text, &parse_error, options);
            if (!parsed || !parsed->is_object()) {
                return fail(target + " is not a JSON object (" + (parsed ? std::string("another type") : parse_error.to_string()) +
                            "); fix or delete it");
            }
            root = std::move(*parsed);
        }
    } else if (path_exists(target)) {
        return fail("cannot read " + target);
    }

    if (wanted("theme")) root.set("theme", cfg.theme);
    if (wanted("show_thinking")) {
        root.set("show_thinking", cfg.show_thinking);
        root.erase("show_reasoning");  // its name in older files
    }
    if (wanted("fallback_models")) {
        json::Value list = json::Value::array();
        for (const std::string& spec : cfg.fallback_models) list.push_back(spec);
        set_or_erase(root, "fallback_models", !cfg.fallback_models.empty(), std::move(list));
    }
    if (wanted("approval")) root.set("approval", cfg.approval);
    if (wanted("max_turns")) root.set("max_turns", cfg.max_turns);
    if (wanted("context_budget_chars")) root.set("context_budget_chars", static_cast<int64_t>(cfg.context_budget_chars));
    if (wanted("save_sessions")) root.set("save_sessions", cfg.save_sessions);
    if (wanted("stream")) root.set("stream", cfg.llm.stream);
    if (wanted("reasoning_effort")) {
        set_or_erase(root, "reasoning_effort", !cfg.llm.reasoning_effort.empty(), cfg.llm.reasoning_effort);
    }
    if (wanted("provider")) {
        const std::string provider = canonical_provider(cfg.llm.provider);
        if (!provider.empty() && provider != provider_of_file(root)) {
            for (const char* key : kProviderKeys) root.erase(key);
        }
        set_or_erase(root, "provider", !provider.empty(), provider);
    }
    if (wanted("model")) set_or_erase(root, "model", !cfg.llm.model.empty(), cfg.llm.model);
    if (wanted("profile")) set_or_erase(root, "profile", !cfg.profile.empty(), cfg.profile);

    // A directory made for the file may end up next to credentials (auth.json), so it is private like theirs.
    const std::string dir = parent_path(target);
    if (!dir.empty() && !is_directory(dir)) {
        if (!make_dirs(dir)) return fail("cannot create " + dir);
        ::chmod(dir.c_str(), 0700);
    }
    return write_file_atomic(target, root.dump(2) + "\n", error, 0600);
}

json::Value config_json(const Config& cfg, bool redact) {
    std::string key = cfg.llm.api_key;
    if (redact && !key.empty()) key = key.size() > 8 ? "****" + key.substr(key.size() - 4) : std::string("****");
    json::Value headers = json::Value::object();
    for (const http::Header& h : cfg.llm.extra_headers) headers.set(h.name, redact ? std::string("****") : h.value);
    json::Value profiles = json::Value::array();
    for (const json::Member& m : cfg.profiles.as_object()) profiles.push_back(m.key);
    json::Value warnings = json::Value::array();
    for (const std::string& w : cfg.warnings) warnings.push_back(w);
    json::Value fallbacks = json::Value::array();
    for (const std::string& spec : cfg.fallback_models) fallbacks.push_back(spec);
    return json::obj({
        {"config_path", cfg.config_path.empty() ? json::Value() : json::Value(cfg.config_path)},
        {"profile", cfg.profile.empty() ? json::Value() : json::Value(cfg.profile)},
        {"profiles", std::move(profiles)},
        {"llm", json::obj({{"provider", cfg.llm.provider},
                           {"api_url", cfg.llm.api_url},
                           {"api_key", key.empty() ? json::Value() : json::Value(key)},
                           {"model", cfg.llm.model.empty() ? json::Value() : json::Value(cfg.llm.model)},
                           {"tool_mode", cfg.llm.tool_mode},
                           {"reasoning_effort",
                            cfg.llm.reasoning_effort.empty() ? json::Value() : json::Value(cfg.llm.reasoning_effort)},
                           {"temperature", cfg.llm.temperature ? json::Value(*cfg.llm.temperature) : json::Value()},
                           {"max_tokens", cfg.llm.max_tokens},
                           {"stream", cfg.llm.stream},
                           {"timeout_sec", cfg.llm.timeout_sec},
                           {"headers", std::move(headers)}})},
        {"privilege", cfg.privilege},
        {"privilege_mode", privilege_name(cfg.shell.mode)},
        {"approval", cfg.approval},
        {"workspace", cfg.workspace},
        {"unrestricted_fs", cfg.unrestricted_fs},
        {"max_turns", cfg.max_turns},
        {"max_tool_output_chars", static_cast<int64_t>(cfg.max_tool_output_chars)},
        {"context_budget_chars", static_cast<int64_t>(cfg.context_budget_chars)},
        {"show_thinking", cfg.show_thinking},
        {"save_sessions", cfg.save_sessions},
        {"theme", cfg.theme},
        {"fallback_models", std::move(fallbacks)},
        {"warnings", std::move(warnings)},
    });
}

std::string config_template() {
    return R"JSON({
  // Model endpoint. "local" talks to an OpenAI-compatible server on the device
  // (Fenrir or llama-server). Other providers: ollama, github-copilot, anthropic,
  // openai, gemini, openrouter, xai, deepseek, groq, mistral, together, fireworks,
  // cerebras, moonshot, zai, custom (`sledge providers` lists them with their
  // endpoints). `sledge login` signs in to any of them and keeps the key or token
  // in ~/.config/sledge/auth.json, so this file needs none. HTTPS endpoints are
  // reached through `curl`.
  "provider": "local",
  "api_url": "http://127.0.0.1:8080/v1/chat/completions",
  // Keep API keys out of this file: sign in with `sledge login`, or set the
  // provider's environment variable (OPENAI_API_KEY, ...) and name it with
  // "api_key_env" (as the profiles below do) instead of writing "api_key" here.
  "model": "",
  // "xml" puts tool schemas in the system prompt and reads <tool_call> blocks
  // (works with any local server); "native" uses the API's tools/tool_calls;
  // "auto" picks xml for local servers and native for hosted APIs.
  "tool_mode": "xml",
  "max_tokens": 4096,
  "stream": true,
  "timeout_sec": 900,
  // How hard the model thinks: low, medium, high or xhigh. Servers that support
  // it (Fenrir, llama-server, OpenAI, OpenRouter) receive it as `reasoning_effort`.
  // Change it live with `/reasoning high` in chat.
  // "reasoning_effort": "high",

  // How device commands run: auto, direct (adb shell / root), rish (Shizuku),
  // su (root), adb (from a computer over USB).
  "privilege": "auto",
  "rish_path": "rish",

  // Shell commands and file writes: ask, auto, or deny.
  "approval": "ask",
  "workspace": "",
  "max_turns": 24,
  "max_tool_output_chars": 12000,
  // Every conversation is appended to ~/.sledge/sessions/<id>.jsonl (list them
  // with `sledge sessions`, continue with `sledge chat --continue`).
  "save_sessions": true,
  // The terminal's colors: default, nord, amber, mono (no color) or high-contrast.
  // `sledge setup` walks through the choices; `/settings theme nord` changes it live.
  "theme": "default",
  // Show the model's thinking while it works (`/thinking off` folds it).
  "show_thinking": true,
  // Models to move to, in order, when the main one fails (rate limit, server error,
  // no connection). Same names as `/model`: "provider/model", a profile below, or
  // a provider alone. `/fallback add openai/gpt-5-mini` sets one from chat.
  // "fallback_models": ["copilot", "local"],

  // Switch with `sledge --profile NAME ...` or `/model NAME` in chat. `/model
  // provider/model` (for example `/model github-copilot/gpt-4.1`) needs no profile.
  "profiles": {
    "fenrir": { "provider": "local", "api_url": "http://127.0.0.1:8080/v1/chat/completions", "tool_mode": "xml" },
    "llama-server": { "provider": "local", "api_url": "http://127.0.0.1:8081/v1/chat/completions", "tool_mode": "native" },
    "copilot": { "provider": "github-copilot", "model": "gpt-4.1" },
    "claude": { "provider": "anthropic", "model": "claude-sonnet-4-5", "api_key_env": "ANTHROPIC_API_KEY" },
    "gpt": { "provider": "openai", "model": "gpt-5-mini", "api_key_env": "OPENAI_API_KEY" },
    "gemini": { "provider": "gemini", "model": "gemini-2.5-flash", "api_key_env": "GEMINI_API_KEY" },
    "openrouter": { "provider": "openrouter", "model": "anthropic/claude-sonnet-4.5", "api_key_env": "OPENROUTER_API_KEY" }
  }
}
)JSON";
}

}  // namespace sledge
