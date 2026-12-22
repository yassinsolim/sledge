#include "agent/auth.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>

#include <sys/stat.h>

#include "core/util.hpp"

namespace sledge {

namespace {

constexpr const char* kCopilotUserAgent = "GitHubCopilotChat/0.26.7";
constexpr const char* kDeviceGrant = "urn:ietf:params:oauth:grant-type:device_code";

std::string trim_slashes(std::string_view url) {
    std::string u(trim(url));
    while (!u.empty() && u.back() == '/') u.pop_back();
    return u;
}

// ---- the credentials file -----------------------------------------------------------------------------------

// The file as a JSON object: an empty one when it does not exist; nullopt, with `error` set, when it cannot be read
// or is not a JSON object (saving must not overwrite what it cannot understand).
std::optional<json::Value> read_root(const std::string& path, std::string* error) {
    auto text = read_text_file(path, 1u << 20);
    if (!text) {
        if (path_exists(path)) {
            if (error) *error = "cannot read " + path;
            return std::nullopt;
        }
        return json::Value::object();
    }
    if (trim(*text).empty()) return json::Value::object();
    json::ParseError parse_error;
    auto root = json::parse(*text, &parse_error);
    if (!root || !root->is_object()) {
        if (error) {
            *error = path + " is not a JSON object (" + (root ? std::string("another type") : parse_error.to_string()) +
                     "); fix or delete it";
        }
        return std::nullopt;
    }
    return root;
}

std::optional<StoredCredential> credential_from_json(std::string_view provider, const json::Value& o) {
    if (!o.is_object()) return std::nullopt;
    StoredCredential c;
    c.provider = std::string(provider);
    c.type = o.get("type").as_string();
    if (c.type.empty()) c.type = o.contains("github_token") ? "oauth_copilot" : "api_key";
    if (c.type != "api_key" && c.type != "oauth_copilot") return std::nullopt;
    c.api_key = o.get("api_key").as_string();
    c.api_url = o.get("api_url").as_string();
    c.default_model = o.get("default_model").as_string();
    c.github_token = o.get("github_token").as_string();
    c.copilot_token = o.get("copilot_token").as_string();
    c.copilot_expires_at = o.get("copilot_expires_at").as_int();
    c.api_base = o.get("api_base").as_string();
    return c;
}

// Sets the fields `c` carries on `entry`; keys that are empty are removed, keys this version does not know stay.
void fill_entry(json::Value& entry, const StoredCredential& c) {
    const auto put = [&](const char* key, const std::string& value) {
        if (value.empty()) {
            entry.erase(key);
        } else {
            entry.set(key, value);
        }
    };
    entry.set("type", c.type);
    if (c.oauth()) {
        entry.erase("api_key");
        entry.erase("api_url");
        entry.set("github_token", c.github_token);
        put("copilot_token", c.copilot_token);
        if (c.copilot_token.empty()) {
            entry.erase("copilot_expires_at");
        } else {
            entry.set("copilot_expires_at", c.copilot_expires_at);
        }
        put("api_base", c.api_base);
    } else {
        for (const char* key : {"github_token", "copilot_token", "copilot_expires_at", "api_base"}) entry.erase(key);
        entry.set("api_key", c.api_key);
        put("api_url", c.api_url);
    }
    put("default_model", c.default_model);
}

bool write_root(const std::string& path, const json::Value& root, std::string* error) {
    const std::string dir = parent_path(path);
    if (!dir.empty() && !is_directory(dir)) {
        if (!make_dirs(dir)) {
            if (error) *error = "cannot create " + dir;
            return false;
        }
        ::chmod(dir.c_str(), 0700);  // a new directory that only holds secrets
    }
    return write_file_atomic(path, root.dump(2) + "\n", error, 0600);
}

// The key of `root` that names `provider`: the exact name, else any alias spelling of it.
std::string entry_key(const json::Value& root, std::string_view provider) {
    if (root.contains(provider)) return std::string(provider);
    for (const json::Member& m : root.as_object()) {
        if (canonical_provider(m.key) == provider) return m.key;
    }
    return {};
}

// ---- GitHub requests ------------------------------------------------------------------------------------------

http::RequestOptions github_options(const std::atomic<bool>* cancel) {
    http::RequestOptions o;
    o.connect_timeout_ms = 15000;
    o.idle_timeout_ms = 30000;
    o.cancel = cancel;
    return o;
}

std::optional<json::Value> json_body(const http::Response& r) {
    if (!r.error.empty() || r.body.empty()) return std::nullopt;
    auto v = json::parse(r.body);
    if (!v || !v->is_object()) return std::nullopt;
    return v;
}

// "HTTP 401: Bad credentials", or the transport error.
std::string describe_failure(const http::Response& r) {
    if (!r.error.empty()) return r.error;
    std::string detail;
    if (auto v = json::parse(r.body); v && v->is_object()) {
        for (const char* key : {"error_description", "message", "error"}) {
            if (v->get(key).is_string() && !v->get(key).as_string().empty()) {
                detail = v->get(key).as_string();
                break;
            }
        }
    }
    if (detail.empty()) detail = std::string(utf8_prefix(trim(r.body), 200));
    return strf("HTTP %d", r.status) + (detail.empty() ? std::string() : ": " + detail);
}

// ---- Copilot tokens held by this process --------------------------------------------------------------------------

std::mutex g_sessions_mutex;
std::map<std::string, CopilotSession>& sessions() {
    static std::map<std::string, CopilotSession> by_github_token;
    return by_github_token;
}

void remember_session(const std::string& github_token, const CopilotSession& session) {
    std::lock_guard<std::mutex> lock(g_sessions_mutex);
    sessions()[github_token] = session;
}

std::optional<CopilotSession> remembered_session(const std::string& github_token) {
    std::lock_guard<std::mutex> lock(g_sessions_mutex);
    auto it = sessions().find(github_token);
    if (it == sessions().end()) return std::nullopt;
    return it->second;
}

CopilotSession session_of(const StoredCredential& c) {
    return CopilotSession{c.copilot_token, c.copilot_expires_at, c.api_base.empty() ? std::string(kCopilotDefaultApi) : c.api_base};
}

ResolvedAuth resolve_copilot(const LlmSettings& s, bool force_refresh, const std::atomic<bool>* cancel) {
    ResolvedAuth r;
    r.headers = copilot_headers();
    const int64_t now = wall_ms() / 1000;

    std::optional<StoredCredential> stored;
    if (!s.auth_path.empty()) {
        stored = load_credential(s.auth_path, "github-copilot");
        if (stored && !stored->oauth()) stored.reset();
    }
    // The GitHub token: given explicitly or through $GITHUB_COPILOT_TOKEN (finalize_llm put either in api_key), else
    // the one the device sign-in saved.
    std::string github = s.api_key;
    r.source = github.empty() ? "" : (env("GITHUB_COPILOT_TOKEN") == github ? "env" : "config");
    if (github.empty() && stored && !stored->github_token.empty()) {
        github = stored->github_token;
        r.source = "auth.json";
    }

    CopilotSession session;
    bool have = false;
    if (!github.empty()) {
        if (auto cached = remembered_session(github)) {
            session = *cached;
            have = true;
        } else if (stored && stored->github_token == github && !stored->copilot_token.empty()) {
            session = session_of(*stored);
            have = true;
        }
    } else if (stored && !stored->copilot_token.empty()) {
        session = session_of(*stored);  // nothing to renew it with, but it works until it expires
        have = true;
        r.source = "auth.json";
    } else {
        r.ok = false;
        r.error = "not signed in to GitHub Copilot: run `sledge login github-copilot` (or set GITHUB_COPILOT_TOKEN to "
                  "a GitHub token)";
        return r;
    }

    if (force_refresh || !have || session.expires_at - now <= kCopilotRefreshMarginSec) {
        if (github.empty()) {
            r.ok = false;
            r.error = "the saved Copilot token has expired and there is no GitHub token to renew it: run `sledge login "
                      "github-copilot`";
            return r;
        }
        const CopilotExchange ex = exchange_copilot_token(github, s.github, cancel);
        if (!ex.ok) {
            r.ok = false;
            r.error = ex.error;
            return r;
        }
        session = ex.session;
        remember_session(github, session);
        // Keep the renewed token next to the login it belongs to (read again: another process may have saved meanwhile).
        if (!s.auth_path.empty()) {
            if (auto latest = load_credential(s.auth_path, "github-copilot"); latest && latest->oauth() && latest->github_token == github) {
                latest->copilot_token = session.token;
                latest->copilot_expires_at = session.expires_at;
                latest->api_base = session.api_base;
                std::string ignored;  // a failed save only costs another exchange next time
                save_credential(s.auth_path, *latest, &ignored);
            }
        }
    }
    r.api_key = session.token;
    r.api_url = trim_slashes(session.api_base) + "/chat/completions";
    return r;
}

}  // namespace

std::string default_auth_path() {
    const std::string p = env("SLEDGE_AUTH");
    if (!p.empty()) return p;
    const std::string xdg = env("XDG_CONFIG_HOME");
    if (!xdg.empty()) return xdg + "/sledge/auth.json";
    return home_dir() + "/.config/sledge/auth.json";
}

// ---- the credentials file -------------------------------------------------------------------------------------

std::optional<StoredCredential> load_credential(const std::string& path, std::string_view provider) {
    auto root = read_root(path, nullptr);
    if (!root) return std::nullopt;
    const std::string name = canonical_provider(provider);
    const std::string key = entry_key(*root, name);
    if (key.empty()) return std::nullopt;
    return credential_from_json(name, root->get(key));
}

std::vector<StoredCredential> load_credentials(const std::string& path) {
    std::vector<StoredCredential> out;
    auto root = read_root(path, nullptr);
    if (!root) return out;
    for (const json::Member& m : root->as_object()) {
        if (auto c = credential_from_json(canonical_provider(m.key), m.value)) out.push_back(std::move(*c));
    }
    return out;
}

std::string credentials_file_error(const std::string& path) {
    std::string error;
    read_root(path, &error);
    return error;
}

bool save_credential(const std::string& path, const StoredCredential& cred, std::string* error) {
    std::string err;
    auto root = read_root(path, &err);
    if (!root) {
        if (error) *error = err;
        return false;
    }
    std::string key = entry_key(*root, cred.provider);
    if (key.empty()) key = cred.provider;
    json::Value& entry = (*root)[key];
    if (!entry.is_object()) entry = json::Value::object();
    fill_entry(entry, cred);
    return write_root(path, *root, error);
}

bool remove_credential(const std::string& path, std::string_view provider, std::string* error) {
    std::string err;
    auto root = read_root(path, &err);
    if (!root) {
        if (error) *error = err;
        return false;
    }
    const std::string key = entry_key(*root, canonical_provider(provider));
    if (key.empty()) return false;
    root->erase(key);
    return write_root(path, *root, error);
}

// ---- GitHub Copilot ---------------------------------------------------------------------------------------------

http::Headers copilot_headers() {
    return {{"User-Agent", kCopilotUserAgent},
            {"Editor-Version", "vscode/1.100.0"},
            {"Editor-Plugin-Version", "copilot-chat/0.26.7"},
            {"Copilot-Integration-Id", "vscode-chat"},
            {"Openai-Intent", "conversation-panel"}};
}

CopilotExchange exchange_copilot_token(std::string_view github_token, const GitHubEndpoints& github,
                                       const std::atomic<bool>* cancel) {
    CopilotExchange out;
    http::Headers headers = copilot_headers();
    headers.push_back({"Authorization", "token " + std::string(github_token)});
    headers.push_back({"Accept", "application/json"});
    const http::Response resp =
        http::request("GET", trim_slashes(github.api) + "/copilot_internal/v2/token", headers, {}, github_options(cancel));
    out.http_status = resp.status;
    if (resp.cancelled) {
        out.error = "cancelled";
        return out;
    }
    if (!resp.error.empty()) {
        out.error = "cannot reach GitHub to renew the Copilot token: " + resp.error;
        return out;
    }
    if (resp.status == 401) {
        out.error = "GitHub did not accept the saved sign-in (" + describe_failure(resp) +
                    "): run `sledge login github-copilot` to sign in again";
        return out;
    }
    if (resp.status == 403 || resp.status == 404) {
        out.error = "this GitHub account has no GitHub Copilot access (" + describe_failure(resp) +
                    "): check that a Copilot plan is active for it";
        return out;
    }
    if (!resp.ok()) {
        out.error = "GitHub refused the Copilot token request (" + describe_failure(resp) + ")";
        return out;
    }
    auto body = json_body(resp);
    if (!body || body->get("token").as_string().empty()) {
        out.error = "GitHub answered the Copilot token request without a token";
        return out;
    }
    out.session.token = body->get("token").as_string();
    out.session.expires_at = body->get("expires_at").as_int();
    if (out.session.expires_at <= 0) {
        const int64_t refresh_in = body->get("refresh_in").as_int();
        out.session.expires_at = wall_ms() / 1000 + (refresh_in > 0 ? refresh_in + 300 : 1500);
    }
    std::string api = trim_slashes(body->get("endpoints").get("api").as_string());
    if (api.rfind("https://", 0) != 0 && api.rfind("http://", 0) != 0) api = kCopilotDefaultApi;
    out.session.api_base = std::move(api);
    out.ok = true;
    return out;
}

CopilotLoginResult copilot_device_login(const std::string& auth_path, const CopilotLoginOptions& opt) {
    CopilotLoginResult out;
    const auto fail = [&](std::string message) {
        out.error = std::move(message);
        return out;
    };
    const auto cancelled = [&] {
        out.cancelled = true;
        out.error = "cancelled";
        return out;
    };
    const std::string web = trim_slashes(opt.github.web);
    const http::Headers form_headers = {{"Accept", "application/json"},
                                        {"Content-Type", "application/x-www-form-urlencoded"}};

    // 1. Ask for a device code.
    const std::string code_body = "client_id=" + http::url_encode(kCopilotClientId) + "&scope=" + http::url_encode(kCopilotScope);
    const http::Response code_resp =
        http::request("POST", web + "/login/device/code", form_headers, code_body, github_options(opt.cancel));
    if (code_resp.cancelled) return cancelled();
    auto code_json = json_body(code_resp);
    if (!code_json) return fail("GitHub did not hand out a sign-in code (" + describe_failure(code_resp) + ")");
    if (!code_json->get("error").as_string().empty()) {
        return fail("GitHub refused the sign-in: " + code_json->get("error").as_string() +
                    (code_json->get("error_description").as_string().empty() ? std::string()
                                                                              : " (" + code_json->get("error_description").as_string() + ")"));
    }
    DeviceCode dc;
    dc.device_code = code_json->get("device_code").as_string();
    dc.user_code = code_json->get("user_code").as_string();
    dc.verification_uri = code_json->get("verification_uri").as_string();
    if (dc.verification_uri.empty()) dc.verification_uri = web + "/login/device";
    if (code_json->get("expires_in").is_number()) dc.expires_in = static_cast<int>(code_json->get("expires_in").as_int());
    if (code_json->get("interval").is_number()) dc.interval = static_cast<int>(code_json->get("interval").as_int());
    if (dc.device_code.empty() || dc.user_code.empty()) return fail("GitHub's sign-in code answer was incomplete");

    // 2. Tell the user where to go.
    if (opt.on_code) {
        opt.on_code(dc);
    } else {
        std::fputs(("Open " + dc.verification_uri + " and enter code: " + dc.user_code + "\n").c_str(), stdout);
        std::fflush(stdout);
    }

    // 3. Poll until the user approves (RFC 8628 section 3.5).
    int64_t interval_ms = std::max(1, dc.interval) * 1000LL;
    int64_t waited_ms = 0;
    const int64_t limit_ms = std::max(1, dc.expires_in) * 1000LL;
    int transient_failures = 0;
    const std::string poll_body = "client_id=" + http::url_encode(kCopilotClientId) +
                                  "&device_code=" + http::url_encode(dc.device_code) +
                                  "&grant_type=" + http::url_encode(kDeviceGrant);
    std::string github_token;
    while (github_token.empty()) {
        if (waited_ms >= limit_ms) return fail("the sign-in code expired before it was approved; run the login again");
        const bool waited = opt.wait ? opt.wait(interval_ms) : sleep_cancellable(interval_ms, opt.cancel);
        if (!waited || (opt.cancel && opt.cancel->load())) return cancelled();
        waited_ms += interval_ms;
        const http::Response poll =
            http::request("POST", web + "/login/oauth/access_token", form_headers, poll_body, github_options(opt.cancel));
        if (poll.cancelled) return cancelled();
        auto j = json_body(poll);
        if (!j) {
            // A network blip or a gateway error page: GitHub is polled again a few times before giving up.
            if (++transient_failures > 3) return fail("GitHub stopped answering the sign-in poll (" + describe_failure(poll) + ")");
            continue;
        }
        transient_failures = 0;
        const std::string error = j->get("error").as_string();
        if (error.empty()) {
            github_token = j->get("access_token").as_string();
            if (github_token.empty()) return fail("GitHub approved the sign-in but sent no access token");
            break;
        }
        if (error == "authorization_pending") continue;
        if (error == "slow_down") {
            interval_ms = std::max(interval_ms + 5000, j->get("interval").as_int() * 1000);
            continue;
        }
        if (error == "expired_token") return fail("the sign-in code expired before it was approved; run the login again");
        if (error == "access_denied") return fail("the sign-in was denied in the browser");
        const std::string description = j->get("error_description").as_string();
        return fail("GitHub refused the sign-in: " + error + (description.empty() ? std::string() : " (" + description + ")"));
    }

    // 4. Exchange the GitHub token for a Copilot token right away, so a missing Copilot plan shows up now.
    const CopilotExchange ex = exchange_copilot_token(github_token, opt.github, opt.cancel);
    if (!ex.ok) {
        if (opt.cancel && opt.cancel->load()) return cancelled();
        return fail(ex.error);
    }
    remember_session(github_token, ex.session);

    StoredCredential cred;
    cred.provider = "github-copilot";
    cred.type = "oauth_copilot";
    cred.github_token = github_token;
    cred.copilot_token = ex.session.token;
    cred.copilot_expires_at = ex.session.expires_at;
    cred.api_base = ex.session.api_base;
    if (auto previous = load_credential(auth_path, "github-copilot")) cred.default_model = previous->default_model;
    std::string save_error;
    if (!save_credential(auth_path, cred, &save_error)) return fail("signed in, but the login could not be saved: " + save_error);
    out.ok = true;
    out.credential = std::move(cred);
    return out;
}

void forget_copilot_sessions() {
    std::lock_guard<std::mutex> lock(g_sessions_mutex);
    sessions().clear();
}

// ---- what a request needs --------------------------------------------------------------------------------------------

std::string resolve_api_key(const LlmSettings& s, std::string* source) {
    const auto found = [&](const char* where, std::string key) {
        if (source) *source = where;
        return key;
    };
    const ProviderInfo* info = find_provider(s.provider);
    const std::string var = !s.api_key_env.empty() ? s.api_key_env : (info ? info->key_env : std::string());
    if (!s.api_key.empty()) {
        // finalize_llm copies the provider's variable into api_key, so tell the two apart by value.
        const bool from_env = !var.empty() && env(var.c_str()) == s.api_key;
        return found(from_env ? "env" : "config", s.api_key);
    }
    if (!var.empty()) {
        std::string value = env(var.c_str());
        if (!value.empty()) return found("env", std::move(value));
    }
    if (info && info->auth == AuthKind::ApiKey && !s.auth_path.empty()) {
        auto stored = load_credential(s.auth_path, s.provider);
        if (stored && !stored->oauth() && !stored->api_key.empty()) return found("auth.json", stored->api_key);
    }
    return found("none", {});
}

ResolvedAuth resolve_auth(const LlmSettings& s, bool force_refresh, const std::atomic<bool>* cancel) {
    const ProviderInfo* info = find_provider(s.provider);
    if (info && info->auth == AuthKind::OAuthCopilot) return resolve_copilot(s, force_refresh, cancel);
    ResolvedAuth r;
    r.api_key = resolve_api_key(s, &r.source);
    return r;
}

LlmSettings with_auth(const LlmSettings& s, const ResolvedAuth& auth) {
    LlmSettings out = s;
    out.api_key = auth.api_key;
    const ProviderInfo* info = find_provider(s.provider);
    // The endpoint the sign-in dictates replaces only the built-in one: an explicit api_url stays.
    if (!auth.api_url.empty() && (!info || s.api_url == normalize_endpoint(info->url, s.anthropic()))) out.api_url = auth.api_url;
    for (const http::Header& h : auth.headers) {
        if (http::find_header(out.extra_headers, h.name).empty()) out.extra_headers.push_back(h);
    }
    return out;
}

// ---- who is signed in -----------------------------------------------------------------------------------------------

std::vector<ProviderStatus> provider_statuses(const std::string& auth_path) {
    std::vector<StoredCredential> creds;
    if (!auth_path.empty()) creds = load_credentials(auth_path);
    std::vector<ProviderStatus> out;
    for (const ProviderInfo& p : provider_catalog()) {
        ProviderStatus st;
        st.info = &p;
        const auto it = std::find_if(creds.begin(), creds.end(), [&](const StoredCredential& c) { return c.provider == p.name; });
        const StoredCredential* cred = it == creds.end() ? nullptr : &*it;
        st.stored = cred != nullptr;
        st.env_set = !p.key_env.empty() && !env(p.key_env.c_str()).empty();
        if (p.auth == AuthKind::None) {
            st.auth = "none";
        } else if (st.env_set) {
            st.auth = "env";
        } else if (cred) {
            st.auth = cred->oauth() ? "oauth" : "api_key";
        } else {
            st.auth = "none";
        }
        st.endpoint = p.url;
        if (cred && cred->oauth() && !cred->api_base.empty()) {
            st.endpoint = trim_slashes(cred->api_base) + "/chat/completions";
        } else if (cred && !cred->api_url.empty()) {
            st.endpoint = normalize_endpoint(cred->api_url, p.name == "anthropic");
        }
        st.model = cred && !cred->default_model.empty() ? cred->default_model : p.default_model;
        out.push_back(std::move(st));
    }
    return out;
}

}  // namespace sledge
