#include "agent/auth.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <thread>

#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/process.hpp"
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
    if (c.type != "api_key" && c.type != "oauth_copilot" && c.type != "oauth_codex" && c.type != "oauth_anthropic") {
        return std::nullopt;
    }
    c.api_key = o.get("api_key").as_string();
    c.api_url = o.get("api_url").as_string();
    c.default_model = o.get("default_model").as_string();
    c.github_token = o.get("github_token").as_string();
    c.copilot_token = o.get("copilot_token").as_string();
    c.copilot_expires_at = o.get("copilot_expires_at").as_int();
    c.api_base = o.get("api_base").as_string();
    c.access_token = o.get("access_token").as_string();
    c.refresh_token = o.get("refresh_token").as_string();
    c.expires_at = o.get("expires_at").as_int();
    c.account_id = o.get("account_id").as_string();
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
    constexpr const char* kCopilotKeys[] = {"github_token", "copilot_token", "copilot_expires_at", "api_base"};
    constexpr const char* kCodexKeys[] = {"access_token", "refresh_token", "expires_at", "account_id"};
    if (c.copilot()) {
        entry.erase("api_key");
        entry.erase("api_url");
        for (const char* key : kCodexKeys) entry.erase(key);
        entry.set("github_token", c.github_token);
        put("copilot_token", c.copilot_token);
        if (c.copilot_token.empty()) {
            entry.erase("copilot_expires_at");
        } else {
            entry.set("copilot_expires_at", c.copilot_expires_at);
        }
        put("api_base", c.api_base);
    } else if (c.anthropic_oauth()) {
        // A browser login has tokens; a setup-token pasted by hand has only `api_key`.
        for (const char* key : kCopilotKeys) entry.erase(key);
        put("api_key", c.api_key);
        put("api_url", c.api_url);
        put("access_token", c.access_token);
        put("refresh_token", c.refresh_token);
        if (c.access_token.empty()) {
            entry.erase("expires_at");
        } else {
            entry.set("expires_at", c.expires_at);
        }
        put("account_id", c.account_id);
    } else if (c.codex()) {
        entry.erase("api_key");
        entry.erase("api_url");
        for (const char* key : kCopilotKeys) entry.erase(key);
        entry.set("access_token", c.access_token);
        put("refresh_token", c.refresh_token);
        entry.set("expires_at", c.expires_at);
        put("account_id", c.account_id);
    } else {
        for (const char* key : kCopilotKeys) entry.erase(key);
        for (const char* key : kCodexKeys) entry.erase(key);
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
        if (stored && !stored->copilot()) stored.reset();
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
            if (auto latest = load_credential(s.auth_path, "github-copilot"); latest && latest->copilot() && latest->github_token == github) {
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

// ---- ChatGPT (OpenAI Codex) helpers ---------------------------------------------------------------------------------

std::optional<std::string> base64url_decode(std::string_view in) {
    std::string out;
    out.reserve(in.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (const char ch : in) {
        int v;
        if (ch >= 'A' && ch <= 'Z') v = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') v = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9') v = ch - '0' + 52;
        else if (ch == '-' || ch == '+') v = 62;
        else if (ch == '_' || ch == '/') v = 63;
        else if (ch == '=') break;
        else return std::nullopt;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

// The claims of a JWT (its second, base64url-encoded segment); null when `jwt` is not one.
std::optional<json::Value> jwt_claims(std::string_view jwt) {
    const size_t a = jwt.find('.');
    if (a == std::string_view::npos) return std::nullopt;
    const size_t b = jwt.find('.', a + 1);
    if (b == std::string_view::npos) return std::nullopt;
    auto payload = base64url_decode(jwt.substr(a + 1, b - a - 1));
    if (!payload) return std::nullopt;
    auto claims = json::parse(*payload);
    if (!claims || !claims->is_object()) return std::nullopt;
    return claims;
}

// A JSON number or a numeric string ("5"), as OpenAI's device endpoints send `interval`.
int64_t number_or_string(const json::Value& v, int64_t fallback) {
    if (v.is_number()) return v.as_int();
    if (v.is_string()) {
        if (auto n = parse_int(v.as_string())) return *n;
    }
    return fallback;
}

http::RequestOptions codex_options(const std::atomic<bool>* cancel) { return github_options(cancel); }

struct CodexTokens {
    std::string access_token, refresh_token, id_token, account_id;
    int64_t expires_at = 0;
};

struct CodexTokenReply {
    bool ok = false;
    bool cancelled = false;
    int http_status = 0;
    std::string error;
    CodexTokens tokens;
};

// POST <auth>/oauth/token with a form body (authorization_code or refresh_token grant).
CodexTokenReply codex_token_request(const CodexEndpoints& endpoints, const std::string& form,
                                    const std::atomic<bool>* cancel, const std::string& what) {
    CodexTokenReply out;
    const http::Response resp =
        http::request("POST", trim_slashes(endpoints.auth) + "/oauth/token",
                      {{"Accept", "application/json"}, {"Content-Type", "application/x-www-form-urlencoded"}}, form,
                      codex_options(cancel));
    out.http_status = resp.status;
    if (resp.cancelled) {
        out.cancelled = true;
        out.error = "cancelled";
        return out;
    }
    if (!resp.error.empty()) {
        out.error = "cannot reach OpenAI to " + what + ": " + resp.error;
        return out;
    }
    if (!resp.ok()) {
        out.error = "OpenAI refused to " + what + " (" + describe_failure(resp) + ")";
        return out;
    }
    auto body = json_body(resp);
    if (!body || body->get("access_token").as_string().empty()) {
        out.error = "OpenAI answered the token request without an access token";
        return out;
    }
    CodexTokens& t = out.tokens;
    t.access_token = body->get("access_token").as_string();
    t.refresh_token = body->get("refresh_token").as_string();
    t.id_token = body->get("id_token").as_string();
    t.account_id = decode_codex_account_id(t.access_token);
    if (t.account_id.empty()) t.account_id = decode_codex_account_id(t.id_token);
    const int64_t lifetime = number_or_string(body->get("expires_in"), 0);
    if (lifetime > 0) {
        t.expires_at = wall_ms() / 1000 + lifetime;
    } else if (auto claims = jwt_claims(t.access_token); claims && claims->get("exp").is_number()) {
        t.expires_at = claims->get("exp").as_int();
    } else {
        t.expires_at = wall_ms() / 1000 + 3600;
    }
    out.ok = true;
    return out;
}

ResolvedAuth resolve_codex(const LlmSettings& s, bool force_refresh, const std::atomic<bool>* cancel) {
    ResolvedAuth r;
    r.headers = {{"OpenAI-Beta", "responses=experimental"}, {"originator", "sledge"}};
    const int64_t now = wall_ms() / 1000;
    const auto finish = [&](const std::string& token, const std::string& account) {
        r.api_key = token;
        if (!account.empty()) r.headers.push_back({"chatgpt-account-id", account});
        return r;
    };

    // A token given explicitly or through $OPENAI_CODEX_TOKEN: used as it is (it cannot be renewed).
    if (!s.api_key.empty()) {
        r.source = env("OPENAI_CODEX_TOKEN") == s.api_key ? "env" : "config";
        return finish(s.api_key, decode_codex_account_id(s.api_key));
    }
    std::optional<StoredCredential> stored;
    if (!s.auth_path.empty()) {
        stored = load_credential(s.auth_path, "openai-codex");
        if (stored && !stored->codex()) stored.reset();
    }
    if (!stored || (stored->access_token.empty() && stored->refresh_token.empty())) {
        r.ok = false;
        r.error = "not signed in to OpenAI Codex: run `sledge login openai-codex` (or set OPENAI_CODEX_TOKEN to a "
                  "ChatGPT access token)";
        return r;
    }
    r.source = "auth.json";
    const bool stale = stored->access_token.empty() || stored->expires_at - now <= kCodexRefreshMarginSec;
    if (!force_refresh && !stale) return finish(stored->access_token, stored->account_id);
    if (stored->refresh_token.empty()) {
        // Nothing to renew it with, but a token that has not expired yet still works.
        if (!force_refresh && !stored->access_token.empty() && stored->expires_at > now) {
            return finish(stored->access_token, stored->account_id);
        }
        r.ok = false;
        r.error = "the saved ChatGPT token has expired and there is no refresh token to renew it: run `sledge login "
                  "openai-codex`";
        return r;
    }
    const CodexLoginResult renewed = refresh_codex_token(s.auth_path, s.codex, cancel);
    if (renewed.ok) return finish(renewed.credential.access_token, renewed.credential.account_id);
    // Another sledge process may have renewed it first (refresh tokens are single-use): use what it saved.
    if (auto latest = load_credential(s.auth_path, "openai-codex");
        latest && latest->codex() && latest->access_token != stored->access_token && !latest->access_token.empty() &&
        latest->expires_at - now > kCodexRefreshMarginSec) {
        return finish(latest->access_token, latest->account_id);
    }
    r.ok = false;
    r.error = renewed.error;
    return r;
}


// ---- Claude Pro/Max (Anthropic browser login) helpers ---------------------------------------------------------------

constexpr uint32_t kSha256K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

void sha256_block(uint32_t h[8], const unsigned char* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t{p[4 * i]} << 24) | (uint32_t{p[4 * i + 1]} << 16) | (uint32_t{p[4 * i + 2]} << 8) | uint32_t{p[4 * i + 3]};
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t t1 = hh + (rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)) + ((e & f) ^ (~e & g)) + kSha256K[i] + w[i];
        const uint32_t t2 = (rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        hh = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
    }
    h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
}

// The OAuth pages the loopback server shows the browser.
std::string callback_page(const std::string& message) {
    return "<!doctype html><html><head><meta charset=\"utf-8\"><title>Sledge</title></head>"
           "<body style=\"font-family:system-ui,sans-serif;max-width:32em;margin:4em auto;text-align:center\">"
           "<h2>" + message + "</h2></body></html>\n";
}

// Opens `url` in the default browser without waiting for it: termux-open-url (Termux), open (macOS) or xdg-open. Nothing
// happens, quietly, when none of them exists.
void open_in_browser(const std::string& url) {
    const char* const candidates[] = {"termux-open-url", "open", "xdg-open"};
    for (const char* name : candidates) {
        if (std::string(name) == "termux-open-url" && !running_in_termux()) continue;
        const std::string tool = which(name);
        if (tool.empty()) continue;
        proc::Options o;
        o.timeout_ms = 3000;
        proc::shell(shell_quote(tool) + " " + shell_quote(url) + " >/dev/null 2>&1 &", o);
        return;
    }
}

// What the loopback server hands over to the waiting login.
struct CallbackResult {
    std::mutex mu;
    bool done = false;
    std::string code;
    std::string error;
};

// 127.0.0.1:<port>/callback, served on a thread of its own for as long as the object lives.
class LoopbackCallback {
public:
    LoopbackCallback(int preferred_port, std::string expected_state) : result_(std::make_shared<CallbackResult>()) {
        std::shared_ptr<CallbackResult> result = result_;
        server_.route("GET", "/callback", [result, state = std::move(expected_state)](const http::Request& req, http::ResponseWriter& w) {
            const std::string code = req.param("code"), got_state = req.param("state"), error = req.param("error");
            if (!error.empty()) {
                const std::string description = req.param("error_description");
                w.send(400, "text/html; charset=utf-8", callback_page("The sign-in was not completed. Go back to Sledge."));
                std::lock_guard<std::mutex> lock(result->mu);
                result->error = "the sign-in was refused in the browser: " + error + (description.empty() ? std::string() : " (" + description + ")");
                result->done = true;
                return;
            }
            if (code.empty() || got_state != state) {
                w.send(400, "text/html; charset=utf-8", callback_page("This response does not belong to the sign-in Sledge started."));
                return;
            }
            w.send(200, "text/html; charset=utf-8", callback_page("Signed in to Sledge. You can close this tab."));
            std::lock_guard<std::mutex> lock(result->mu);
            result->code = code;
            result->done = true;
        });
        std::string ignored;
        up_ = server_.listen("127.0.0.1", preferred_port, &ignored) || server_.listen("127.0.0.1", 0, &ignored);
        if (up_) thread_ = std::thread([this] { server_.run(stop_); });
    }
    ~LoopbackCallback() {
        stop_.store(true);
        if (thread_.joinable()) thread_.join();
    }
    LoopbackCallback(const LoopbackCallback&) = delete;
    LoopbackCallback& operator=(const LoopbackCallback&) = delete;

    bool up() const { return up_; }
    int port() const { return server_.port(); }
    // True once the browser came back; `code` or `error` says how.
    bool take(std::string* code, std::string* error) {
        std::lock_guard<std::mutex> lock(result_->mu);
        if (!result_->done) return false;
        *code = result_->code;
        *error = result_->error;
        return true;
    }

private:
    std::shared_ptr<CallbackResult> result_;
    http::Server server_;
    std::atomic<bool> stop_{false};
    std::thread thread_;
    bool up_ = false;
};

struct AnthropicTokens {
    std::string access_token, refresh_token, account_id;
    int64_t expires_at = 0;
};

struct AnthropicTokenReply {
    bool ok = false;
    bool cancelled = false;
    int http_status = 0;
    std::string error;
    AnthropicTokens tokens;
};

// POST `url` with a JSON body (authorization_code or refresh_token grant).
AnthropicTokenReply anthropic_token_request(const std::string& url, const json::Value& body, const std::atomic<bool>* cancel,
                                            const std::string& what) {
    AnthropicTokenReply out;
    const http::Response resp = http::request(
        "POST", url, {{"Content-Type", "application/json"}, {"Accept", "application/json, text/plain, */*"}}, body.dump(),
        github_options(cancel));
    out.http_status = resp.status;
    if (resp.cancelled) {
        out.cancelled = true;
        out.error = "cancelled";
        return out;
    }
    if (!resp.error.empty()) {
        out.error = "cannot reach Anthropic to " + what + ": " + resp.error;
        return out;
    }
    if (!resp.ok()) {
        out.error = "Anthropic refused to " + what + " (" + describe_failure(resp) + ")";
        return out;
    }
    auto reply = json_body(resp);
    if (!reply || reply->get("access_token").as_string().empty()) {
        out.error = "Anthropic answered the token request without an access token";
        return out;
    }
    AnthropicTokens& t = out.tokens;
    t.access_token = reply->get("access_token").as_string();
    t.refresh_token = reply->get("refresh_token").as_string();
    t.account_id = reply->get("account").get("email_address").as_string();
    if (t.account_id.empty()) t.account_id = reply->get("account").get("uuid").as_string();
    t.expires_at = wall_ms() / 1000 + number_or_string(reply->get("expires_in"), 3600);
    out.ok = true;
    return out;
}

ResolvedAuth resolve_anthropic_oauth(const LlmSettings& s, const StoredCredential& stored, bool force_refresh,
                                     const std::atomic<bool>* cancel) {
    ResolvedAuth r;
    r.source = "auth.json";
    r.anthropic_oauth = true;
    const int64_t now = wall_ms() / 1000;
    const auto finish = [&](const std::string& token) {
        r.api_key = token;
        return r;
    };
    const bool stale = stored.access_token.empty() || stored.expires_at - now <= kAnthropicRefreshMarginSec;
    if (!force_refresh && !stale) return finish(stored.access_token);
    if (stored.refresh_token.empty()) {
        // Nothing to renew it with, but a token that has not expired yet still works.
        if (!force_refresh && !stored.access_token.empty() && stored.expires_at > now) return finish(stored.access_token);
        r.ok = false;
        r.error = "the saved Claude token has expired and there is no refresh token to renew it: run `sledge login anthropic`";
        return r;
    }
    const AnthropicLoginResult renewed = refresh_anthropic_token(s.auth_path, s.anthropic_endpoints, cancel);
    if (renewed.ok) return finish(renewed.credential.access_token);
    // Another sledge process may have renewed it first (refresh tokens are single-use): use what it saved.
    if (auto latest = load_credential(s.auth_path, "anthropic");
        latest && latest->anthropic_oauth() && !latest->access_token.empty() && latest->access_token != stored.access_token &&
        latest->expires_at - now > kAnthropicRefreshMarginSec) {
        return finish(latest->access_token);
    }
    r.ok = false;
    r.error = renewed.error;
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

// ---- ChatGPT subscription (OpenAI Codex) --------------------------------------------------------------------------

std::string decode_codex_account_id(std::string_view jwt) {
    auto claims = jwt_claims(jwt);
    if (!claims) return {};
    return claims->get("https://api.openai.com/auth").get("chatgpt_account_id").as_string();
}

CodexLoginResult codex_device_login(const std::string& auth_path, const CodexLoginOptions& opt) {
    CodexLoginResult out;
    const auto fail = [&](std::string message) {
        out.error = std::move(message);
        return out;
    };
    const auto cancelled = [&] {
        out.cancelled = true;
        out.error = "cancelled";
        return out;
    };
    const std::string base = trim_slashes(opt.codex.auth);
    const http::Headers json_headers = {{"Accept", "application/json"}, {"Content-Type", "application/json"}};

    // 1. Ask for a user code.
    const http::Response code_resp =
        http::request("POST", base + "/api/accounts/deviceauth/usercode", json_headers,
                      json::obj({{"client_id", kCodexClientId}}).dump(), codex_options(opt.cancel));
    if (code_resp.cancelled) return cancelled();
    out.http_status = code_resp.status;
    auto code_json = code_resp.ok() ? json_body(code_resp) : std::nullopt;
    if (!code_json) return fail("OpenAI did not hand out a sign-in code (" + describe_failure(code_resp) + ")");
    DeviceCode dc;
    dc.device_code = code_json->get("device_auth_id").as_string();
    dc.user_code = code_json->get("user_code").as_string();
    if (dc.user_code.empty()) dc.user_code = code_json->get("usercode").as_string();
    dc.verification_uri = base + "/codex/device";
    dc.interval = static_cast<int>(number_or_string(code_json->get("interval"), 5));
    dc.expires_in = 900;  // the device code lives 15 minutes
    if (dc.device_code.empty() || dc.user_code.empty()) return fail("OpenAI's sign-in code answer was incomplete");

    // 2. Tell the user where to go.
    if (opt.on_code) {
        opt.on_code(dc);
    } else {
        std::fputs(("Open " + dc.verification_uri + " and enter code: " + dc.user_code + "\n").c_str(), stdout);
        std::fflush(stdout);
    }

    // 3. Poll until the user approves: 403 and 404 mean "not yet".
    const int64_t interval_ms = std::max(1, dc.interval) * 1000LL;
    const int64_t limit_ms = dc.expires_in * 1000LL;
    int64_t waited_ms = 0;
    int transient_failures = 0;
    const std::string poll_body =
        json::obj({{"device_auth_id", dc.device_code}, {"user_code", dc.user_code}}).dump();
    std::string authorization_code, code_verifier;
    while (authorization_code.empty()) {
        if (waited_ms >= limit_ms) return fail("the sign-in code expired before it was approved; run the login again");
        const bool waited = opt.wait ? opt.wait(interval_ms) : sleep_cancellable(interval_ms, opt.cancel);
        if (!waited || (opt.cancel && opt.cancel->load())) return cancelled();
        waited_ms += interval_ms;
        const http::Response poll = http::request("POST", base + "/api/accounts/deviceauth/token", json_headers,
                                                  poll_body, codex_options(opt.cancel));
        if (poll.cancelled) return cancelled();
        if (poll.error.empty() && (poll.status == 403 || poll.status == 404)) {
            transient_failures = 0;
            continue;
        }
        if (!poll.ok()) {
            // A network blip or a gateway error: polled again a few times before giving up.
            const bool transient = !poll.error.empty() || poll.status >= 500 || poll.status == 429;
            if (!transient || ++transient_failures > 3) {
                out.http_status = poll.status;
                return fail("OpenAI refused the sign-in (" + describe_failure(poll) + ")");
            }
            continue;
        }
        auto j = json_body(poll);
        if (!j) {
            if (++transient_failures > 3) return fail("OpenAI stopped answering the sign-in poll (" + describe_failure(poll) + ")");
            continue;
        }
        authorization_code = j->get("authorization_code").as_string();
        code_verifier = j->get("code_verifier").as_string();
        if (authorization_code.empty()) return fail("OpenAI approved the sign-in but sent no authorization code");
    }

    // 4. Exchange the authorization code for tokens.
    const std::string form = "grant_type=authorization_code&client_id=" + http::url_encode(kCodexClientId) +
                             "&code=" + http::url_encode(authorization_code) +
                             "&code_verifier=" + http::url_encode(code_verifier) +
                             "&redirect_uri=" + http::url_encode(kCodexRedirectUri);
    const CodexTokenReply ex = codex_token_request(opt.codex, form, opt.cancel, "exchange the sign-in code");
    out.http_status = ex.http_status;
    if (ex.cancelled) return cancelled();
    if (!ex.ok) return fail(ex.error);
    if (ex.tokens.refresh_token.empty()) return fail("OpenAI answered the token request without a refresh token");

    StoredCredential cred;
    cred.provider = "openai-codex";
    cred.type = "oauth_codex";
    cred.access_token = ex.tokens.access_token;
    cred.refresh_token = ex.tokens.refresh_token;
    cred.expires_at = ex.tokens.expires_at;
    cred.account_id = ex.tokens.account_id;
    if (auto previous = load_credential(auth_path, "openai-codex")) cred.default_model = previous->default_model;
    std::string save_error;
    if (!save_credential(auth_path, cred, &save_error)) return fail("signed in, but the login could not be saved: " + save_error);
    out.ok = true;
    out.credential = std::move(cred);
    return out;
}

CodexLoginResult refresh_codex_token(const std::string& auth_path, const CodexEndpoints& endpoints,
                                     const std::atomic<bool>* cancel) {
    CodexLoginResult out;
    auto stored = load_credential(auth_path, "openai-codex");
    if (!stored || !stored->codex()) {
        out.error = "not signed in to OpenAI Codex: run `sledge login openai-codex`";
        return out;
    }
    if (stored->refresh_token.empty()) {
        out.error = "the saved ChatGPT login has no refresh token: run `sledge login openai-codex`";
        return out;
    }
    const std::string form = "grant_type=refresh_token&client_id=" + http::url_encode(kCodexClientId) +
                             "&refresh_token=" + http::url_encode(stored->refresh_token);
    const CodexTokenReply rep = codex_token_request(endpoints, form, cancel, "renew the ChatGPT token");
    out.http_status = rep.http_status;
    out.cancelled = rep.cancelled;
    if (!rep.ok) {
        out.error = rep.error;
        if (rep.http_status == 400 || rep.http_status == 401) out.error += ": run `sledge login openai-codex` to sign in again";
        return out;
    }
    stored->access_token = rep.tokens.access_token;
    if (!rep.tokens.refresh_token.empty()) stored->refresh_token = rep.tokens.refresh_token;
    stored->expires_at = rep.tokens.expires_at;
    if (!rep.tokens.account_id.empty()) stored->account_id = rep.tokens.account_id;
    std::string save_error;
    if (!save_credential(auth_path, *stored, &save_error)) {
        out.error = "renewed the ChatGPT token, but it could not be saved: " + save_error;
        return out;
    }
    out.ok = true;
    out.credential = std::move(*stored);
    return out;
}

// ---- Claude Pro/Max subscription (Anthropic browser login) -------------------------------------------------------------

std::string sha256_bytes(std::string_view data) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const auto* p = reinterpret_cast<const unsigned char*>(data.data());
    const size_t full = data.size() / 64;
    for (size_t i = 0; i < full; ++i) sha256_block(h, p + 64 * i);
    // The last partial block, the 0x80 marker and the bit length fit in one or two more blocks.
    unsigned char tail[128] = {};
    const size_t rest = data.size() - full * 64;
    if (rest > 0) std::memcpy(tail, p + full * 64, rest);
    tail[rest] = 0x80;
    const size_t tail_len = rest < 56 ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(data.size()) * 8;
    for (int i = 0; i < 8; ++i) tail[tail_len - 1 - i] = static_cast<unsigned char>(bits >> (8 * i));
    sha256_block(h, tail);
    if (tail_len == 128) sha256_block(h, tail + 64);
    std::string out(32, '\0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 4; ++j) out[static_cast<size_t>(4 * i + j)] = static_cast<char>(h[i] >> (24 - 8 * j));
    }
    return out;
}

std::string base64url_encode(std::string_view bytes) {
    static const char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::string out;
    out.reserve((bytes.size() * 4 + 2) / 3);
    uint32_t acc = 0;
    int bits = 0;
    for (const char ch : bytes) {
        acc = (acc << 8) | static_cast<unsigned char>(ch);
        bits += 8;
        while (bits >= 6) {
            bits -= 6;
            out.push_back(kAlphabet[(acc >> bits) & 63]);
        }
    }
    if (bits > 0) out.push_back(kAlphabet[(acc << (6 - bits)) & 63]);
    return out;
}

std::string random_urlsafe(size_t bytes) {
    std::string raw(bytes, '\0');
    size_t got = 0;
    const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        while (got < bytes) {
            const ssize_t n = ::read(fd, &raw[got], bytes - got);
            if (n > 0) {
                got += static_cast<size_t>(n);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        ::close(fd);
    }
    if (got < bytes) {
        std::random_device rd;
        for (; got < bytes; ++got) raw[got] = static_cast<char>(rd() & 0xFF);
    }
    return base64url_encode(raw);
}

Pkce pkce_from_verifier(std::string_view verifier) {
    return Pkce{std::string(verifier), base64url_encode(sha256_bytes(verifier))};
}

Pkce generate_pkce() { return pkce_from_verifier(random_urlsafe(32)); }

bool parse_oauth_code_input(std::string_view input, std::string_view expected_state, std::string* code, std::string* error) {
    const auto fail = [&](std::string message) {
        if (error) *error = std::move(message);
        return false;
    };
    const std::string text(trim(input));
    if (text.empty()) return fail("nothing was entered");
    std::string got_code, got_state;
    const size_t question = text.find('?');
    if (question != std::string::npos || text.find("://") != std::string::npos) {
        // The redirect URL (or just its query): code= and state= are in the query, before any #fragment.
        std::string_view query = question == std::string::npos ? std::string_view() : std::string_view(text).substr(question + 1);
        if (const size_t hash = query.find('#'); hash != std::string_view::npos) query = query.substr(0, hash);
        const auto params = http::parse_query(query);
        const auto param = [&](const char* name) {
            const auto it = params.find(name);
            return it == params.end() ? std::string() : it->second;
        };
        if (!param("error").empty()) {
            const std::string description = param("error_description");
            return fail("the sign-in was refused: " + param("error") + (description.empty() ? std::string() : " (" + description + ")"));
        }
        got_code = param("code");
        got_state = param("state");
        if (got_code.empty()) return fail("that address has no code=... in it");
    } else if (const size_t hash = text.find('#'); hash != std::string::npos) {
        got_code = text.substr(0, hash);  // code#state, as Anthropic's own page shows it
        got_state = text.substr(hash + 1);
    } else {
        got_code = text;
    }
    if (got_code.empty() || got_code.find_first_of(" \t\r\n") != std::string::npos) return fail("that is not an authorization code");
    if (!expected_state.empty() && !got_state.empty() && got_state != expected_state) {
        return fail("the state in it does not match this sign-in (was it started by another login?)");
    }
    if (code) *code = std::move(got_code);
    return true;
}

AnthropicLoginResult anthropic_browser_login(const std::string& auth_path, const AnthropicLoginOptions& opt) {
    AnthropicLoginResult out;
    const auto fail = [&](std::string message) {
        out.error = std::move(message);
        return out;
    };
    const auto cancelled = [&] {
        out.cancelled = true;
        out.error = "cancelled";
        return out;
    };
    const Pkce pkce = generate_pkce();
    const std::string state = random_urlsafe(32);

    LoopbackCallback loopback(opt.anthropic.callback_port, state);
    const int port = loopback.up() ? loopback.port() : opt.anthropic.callback_port;
    const std::string redirect_uri = "http://localhost:" + std::to_string(port) + "/callback";
    const std::string url = opt.anthropic.authorize_url + "?code=true&client_id=" + http::url_encode(kAnthropicClientId) +
                            "&response_type=code&redirect_uri=" + http::url_encode(redirect_uri) +
                            "&scope=" + http::url_encode(kAnthropicScopes) + "&code_challenge=" + pkce.challenge +
                            "&code_challenge_method=S256&state=" + state;
    const std::string instructions =
        loopback.up() ? "Sign in with your Claude account in the browser. If it cannot reach this machine, copy the address "
                        "it ends on (http://localhost:" + std::to_string(port) + "/callback?code=...) or the code and paste it here; "
                        "type cancel to give up."
                      : "Sign in with your Claude account in the browser, then copy the address it ends on "
                        "(http://localhost:" + std::to_string(port) + "/callback?code=...) or the code and paste it here; "
                        "type cancel to give up.";
    if (opt.on_auth) {
        opt.on_auth(url, instructions);
    } else {
        std::fputs(("Open this URL to sign in to your Claude account:\n\n" + url + "\n\n" + instructions + "\n").c_str(), stdout);
        std::fflush(stdout);
        open_in_browser(url);
    }

    // Wait for the browser to come back to the loopback server, or for a code (or the redirect URL) pasted in.
    std::string code, input;
    bool watch_input = opt.input_fd >= 0;
    const int64_t deadline = monotonic_ms() + opt.timeout_ms;
    const auto take_line = [&](const std::string& raw_line, bool* give_up) {
        const std::string line(trim(raw_line));
        if (line.empty()) return false;
        std::string lower = line;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower == "cancel") {
            *give_up = true;
            return false;
        }
        std::string parse_error;
        if (parse_oauth_code_input(line, state, &code, &parse_error)) return true;
        std::fputs(("Not accepted: " + parse_error + ". Paste the code or the address again, or type cancel.\n").c_str(), stderr);
        return false;
    };
    while (code.empty()) {
        if (opt.cancel && opt.cancel->load()) return cancelled();
        std::string browser_code, browser_error;
        if (loopback.take(&browser_code, &browser_error)) {
            if (!browser_error.empty()) return fail(browser_error);
            code = std::move(browser_code);
            break;
        }
        if (monotonic_ms() >= deadline) return fail("timed out waiting for the browser sign-in; run the login again");
        if (!watch_input) {
            if (!loopback.up()) return fail("cannot listen for the browser's redirect and there is no input to paste the code into");
            sleep_ms(100);
            continue;
        }
        pollfd p{opt.input_fd, POLLIN, 0};
        const int rc = ::poll(&p, 1, 200);
        if (rc <= 0 || !(p.revents & (POLLIN | POLLHUP | POLLERR))) continue;
        char buf[4096];
        const ssize_t n = ::read(opt.input_fd, buf, sizeof(buf));
        bool give_up = false;
        if (n > 0) {
            input.append(buf, static_cast<size_t>(n));
            for (size_t nl; (nl = input.find('\n')) != std::string::npos && code.empty() && !give_up;) {
                const std::string line = input.substr(0, nl);
                input.erase(0, nl + 1);
                take_line(line, &give_up);
            }
        } else if (n == 0 || errno != EINTR) {
            watch_input = false;  // end of input: only the browser can answer now
            if (!input.empty()) take_line(input, &give_up);
        }
        if (give_up) return cancelled();
    }

    // Exchange the code for tokens.
    const AnthropicTokenReply ex = anthropic_token_request(
        opt.anthropic.token_url,
        json::obj({{"grant_type", "authorization_code"},
                   {"client_id", kAnthropicClientId},
                   {"code", code},
                   {"state", state},
                   {"redirect_uri", redirect_uri},
                   {"code_verifier", pkce.verifier}}),
        opt.cancel, "exchange the sign-in code");
    out.http_status = ex.http_status;
    if (ex.cancelled) return cancelled();
    if (!ex.ok) return fail(ex.error);

    StoredCredential cred;
    cred.provider = "anthropic";
    cred.type = "oauth_anthropic";
    cred.access_token = ex.tokens.access_token;
    cred.refresh_token = ex.tokens.refresh_token;
    cred.expires_at = ex.tokens.expires_at;
    cred.account_id = ex.tokens.account_id;
    if (auto previous = load_credential(auth_path, "anthropic")) {
        cred.default_model = previous->default_model;
        cred.api_url = previous->api_url;
    }
    std::string save_error;
    if (!save_credential(auth_path, cred, &save_error)) return fail("signed in, but the login could not be saved: " + save_error);
    out.ok = true;
    out.credential = std::move(cred);
    return out;
}

AnthropicLoginResult refresh_anthropic_token(const std::string& auth_path, const AnthropicEndpoints& endpoints,
                                             const std::atomic<bool>* cancel) {
    AnthropicLoginResult out;
    auto stored = load_credential(auth_path, "anthropic");
    if (!stored || !stored->anthropic_oauth() || stored->access_token.empty()) {
        out.error = "not signed in to Claude with a browser login: run `sledge login anthropic`";
        return out;
    }
    if (stored->refresh_token.empty()) {
        out.error = "the saved Claude login has no refresh token: run `sledge login anthropic`";
        return out;
    }
    const AnthropicTokenReply rep = anthropic_token_request(
        endpoints.refresh_url,
        json::obj({{"grant_type", "refresh_token"}, {"client_id", kAnthropicClientId}, {"refresh_token", stored->refresh_token}}),
        cancel, "renew the Claude token");
    out.http_status = rep.http_status;
    out.cancelled = rep.cancelled;
    if (!rep.ok) {
        out.error = rep.error;
        if (rep.http_status == 400 || rep.http_status == 401) out.error += ": run `sledge login anthropic` to sign in again";
        return out;
    }
    stored->access_token = rep.tokens.access_token;
    if (!rep.tokens.refresh_token.empty()) stored->refresh_token = rep.tokens.refresh_token;
    stored->expires_at = rep.tokens.expires_at;
    if (!rep.tokens.account_id.empty()) stored->account_id = rep.tokens.account_id;
    std::string save_error;
    if (!save_credential(auth_path, *stored, &save_error)) {
        out.error = "renewed the Claude token, but it could not be saved: " + save_error;
        return out;
    }
    out.ok = true;
    out.credential = std::move(*stored);
    return out;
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
    if (info && info->auth == AuthKind::OAuthCodex) return resolve_codex(s, force_refresh, cancel);
    ResolvedAuth r;
    r.api_key = resolve_api_key(s, &r.source);
    if (s.anthropic() && (r.source == "auth.json" || r.source == "none") && !s.auth_path.empty()) {
        auto stored = load_credential(s.auth_path, s.provider);
        // A browser login (access and refresh token) is renewed when it is about to expire.
        if (r.source == "none" && stored && stored->anthropic_oauth() && !stored->access_token.empty()) {
            return resolve_anthropic_oauth(s, *stored, force_refresh, cancel);
        }
        // A setup-token saved by `sledge login anthropic` goes out as a bearer token as it is.
        if (r.source == "auth.json") r.anthropic_oauth = stored && stored->anthropic_oauth();
    }
    return r;
}

LlmSettings with_auth(const LlmSettings& s, const ResolvedAuth& auth) {
    LlmSettings out = s;
    out.api_key = auth.api_key;
    out.anthropic_oauth = auth.anthropic_oauth;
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
            st.auth = cred->type == "api_key" ? "api_key" : "oauth";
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
