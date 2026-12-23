// sledge: on-device Android native development and game optimization agent.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <unistd.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include "agent/agent_loop.hpp"
#include "agent/auth.hpp"
#include "agent/config.hpp"
#include "agent/llm_client.hpp"
#include "agent/prompts.hpp"
#include "agent/session.hpp"
#include "core/device_shell.hpp"
#include "core/json.hpp"
#include "core/term.hpp"
#include "core/util.hpp"
#include "server/rpc.hpp"
#include "server/web_ui.hpp"
#include "tools/device_probe.hpp"
#include "tools/extensions.hpp"
#include "tools/frame_stats.hpp"
#include "tools/gpu_info.hpp"
#include "tools/learn.hpp"
#include "tools/logcat_inspect.hpp"
#include "tools/packages.hpp"
#include "tools/perfetto_capture.hpp"
#include "tools/registry.hpp"
#include "tools/skills.hpp"
#include "tools/thermal_watch.hpp"
#include "tools/todo.hpp"
#include "tools/workspace.hpp"

using namespace sledge;

namespace {

std::atomic<bool> g_interrupted{false};

extern "C" void on_interrupt(int) { g_interrupted.store(true); }

// Ctrl+C sets a flag instead of killing the process, so long measurements stop
// early with partial results and the chat REPL can abort a single request.
void install_interrupt_handler() {
    struct sigaction sa {};
    sa.sa_handler = on_interrupt;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  // no SA_RESTART: blocking reads return EINTR
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
}

const char* platform_name() {
#if defined(__ANDROID__)
    return "android";
#elif defined(__APPLE__)
    return "macos";
#else
    return "linux";
#endif
}

const char* arch_name() {
#if defined(__aarch64__)
    return "arm64";
#elif defined(__x86_64__)
    return "x86_64";
#else
    return "unknown";
#endif
}

void eprint(const std::string& s) {
    std::fputs(s.c_str(), stderr);
    std::fflush(stderr);
}

void print(const std::string& s) {
    std::fputs(s.c_str(), stdout);
    std::fflush(stdout);
}

// ---- command line ------------------------------------------------------------------

struct Cli {
    std::string command;
    bool bare = false;  // no command was given
    std::vector<std::string> pos;
    std::map<std::string, std::string> opt;
    std::set<std::string> flags;
    std::string error;

    bool has(const char* f) const { return flags.count(f) > 0; }
    std::string get(const char* key, std::string fallback = {}) const {
        auto it = opt.find(key);
        return it == opt.end() ? fallback : it->second;
    }
    std::optional<double> number(const char* key) const {
        auto it = opt.find(key);
        if (it == opt.end()) return std::nullopt;
        return parse_double(it->second);
    }
};

const std::set<std::string> kBoolFlags = {"json",       "reset",        "errors-only", "yes",         "no-color",
                                          "no-token",   "open",         "no-gpu-api",  "print-config", "help",
                                          "version",    "force",        "unrestricted", "continue",   "no-session",
                                          "check"};
const std::set<std::string> kGlobalOptions = {"config",    "profile",   "privilege", "provider",         "api-url",
                                              "model",     "workspace", "approval",  "tool-mode",        "adb-serial",
                                              "reasoning-effort"};
const std::set<std::string> kGlobalFlags = {"yes", "no-color", "help", "unrestricted"};

const std::map<std::string, std::pair<std::set<std::string>, std::set<std::string>>> kCommandOptions = {
    {"probe", {{}, {"json", "no-gpu-api"}}},
    {"fps", {{"wait-sec", "source", "pkg"}, {"json", "reset"}}},
    {"thermals", {{"duration", "interval-ms"}, {"json"}}},
    {"trace", {{"duration", "out", "buffer-mb", "pkg"}, {"json", "print-config"}}},
    {"logcat", {{"pkg", "tag", "priority", "lines"}, {"json", "errors-only"}}},
    {"ask", {{}, {"json", "no-session"}}},
    {"chat", {{"session"}, {"continue", "no-session"}}},
    {"setup", {{}, {}}},
    {"settings", {{}, {}}},
    {"rpc", {{}, {"no-session"}}},
    {"serve", {{"host", "port", "token", "display"}, {"no-token", "open", "no-session"}}},
    {"sessions", {{}, {"json"}}},
    {"tools", {{}, {"json"}}},
    {"tool", {{}, {}}},
    {"pkg", {{"name"}, {"json", "force"}}},
    {"login", {{}, {}}},
    {"logout", {{}, {}}},
    {"providers", {{}, {"json"}}},
    {"models", {{}, {"json"}}},
    {"config", {{}, {"force"}}},
    {"update", {{}, {"force", "check"}}},
    {"version", {{}, {}}},
    {"help", {{}, {}}},
};

// Without a command, a terminal gets the chat (`interactive`) and a pipe gets the usage text, so a script that calls
// plain `sledge` never waits for input.
Cli parse_cli(int argc, char** argv, bool interactive) {
    Cli c;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--") {
            for (++i; i < argc; ++i) c.pos.emplace_back(argv[i]);
            break;
        }
        if (a == "-h") {
            c.flags.insert("help");
            continue;
        }
        if (a == "-y") {
            c.flags.insert("yes");
            continue;
        }
        if (a == "-V") {
            c.flags.insert("version");
            continue;
        }
        if (a.size() > 2 && a[0] == '-' && a[1] == '-') {
            std::string key = a.substr(2);
            std::string value;
            bool has_value = false;
            if (const size_t eq = key.find('='); eq != std::string::npos) {
                value = key.substr(eq + 1);
                key = key.substr(0, eq);
                has_value = true;
            }
            if (kBoolFlags.count(key)) {
                if (has_value) {
                    c.error = "--" + key + " does not take a value";
                    return c;
                }
                c.flags.insert(key);
                continue;
            }
            if (!has_value) {
                if (i + 1 >= argc) {
                    c.error = "--" + key + " needs a value";
                    return c;
                }
                value = argv[++i];
            }
            c.opt[key] = value;
            continue;
        }
        if (c.command.empty()) {
            c.command = a;
        } else {
            c.pos.push_back(a);
        }
    }
    if (c.command.empty() && c.has("version")) c.command = "version";
    c.bare = c.command.empty();
    if (c.command.empty()) c.command = interactive ? "chat" : "help";
    auto it = kCommandOptions.find(c.command);
    if (it == kCommandOptions.end()) {
        if (c.command != "__gpu-probe") c.error = "unknown command '" + c.command + "' (see sledge help)";
        return c;
    }
    for (const auto& [key, value] : c.opt) {
        if (!kGlobalOptions.count(key) && !it->second.first.count(key)) {
            c.error = "unknown option --" + key + " for '" + c.command + "'";
            return c;
        }
    }
    for (const std::string& f : c.flags) {
        if (!kGlobalFlags.count(f) && !it->second.second.count(f) && f != "version") {
            c.error = "unknown flag --" + f + " for '" + c.command + "'";
            return c;
        }
    }
    return c;
}

const char* kUsage = R"(sledge - Android native development and game optimization agent

Usage: sledge [command] [options]

With no command, in a terminal, sledge opens the chat (after the guided setup, the first time).

Device tools
  probe [--json] [--no-gpu-api]              device, SoC, clocks, GPU drivers, memory, thermals
  fps [package] [--reset] [--wait-sec N] [--source auto|gfxinfo|surfaceflinger] [--json]
                                             frame pacing: FPS, p50/p90/p95/p99, jank >16.67/>8.33 ms
  thermals [--duration N] [--interval-ms M] [--json]
                                             temperatures, clock caps and throttling over time
  trace [package] [--duration N] [--out file.pftrace] [--buffer-mb N] [--print-config]
                                             Perfetto system trace for game profiling
  logcat [--pkg P] [--tag T] [--priority V|D|I|W|E|F] [--lines N] [--errors-only] [--json]
                                             filtered logcat with crash/ANR/Vulkan/GLES extraction

Agent
  ask "<prompt>" [--json] [--no-session]     one-shot agent run with all tools ("-" reads stdin)
  chat [--continue | --session ID] [--no-session]
                                             interactive agent (/help inside for commands); same as plain `sledge`
  setup                                      guided setup: theme, provider sign-in, model, fallback model, approvals;
                                             saved to ~/.config/sledge/config.json (/setup inside the chat)
  settings [key value]                       show the settings, or change one and save it: theme, thinking, reasoning,
                                             approval, fallback, sessions, budget, max_turns, stream (/settings inside)
  rpc [--no-session]                         headless JSON-RPC: one JSON request per line on stdin; events and
                                             responses, one JSON document per line, on stdout
  sessions [--json]                          saved conversations: id, time, model, turns, first prompt
  serve [--host 127.0.0.1] [--port 8787] [--open] [--display N] [--no-token] [--no-session]
                                             dashboard + chat in the browser (dual-screen friendly)

Providers
  login [provider] [--api-url URL] [--model NAME]
                                             sign in: GitHub Copilot or OpenAI Codex (ChatGPT plan; browser code),
                                             Anthropic (Claude Pro/Max browser login, or an sk-ant-api... key or
                                             sk-ant-oat... setup-token), or an API key for OpenAI,
                                             Gemini, OpenRouter, xAI, DeepSeek, Groq, Mistral, Together, Fireworks,
                                             Cerebras, Moonshot, Z.AI or a custom endpoint. No name: pick from a menu
  logout [provider]                          forget a saved login
  providers [--json]                         the 18 built-in providers: auth (oauth, api_key, env, none) and endpoint
  models [provider] [--json]                 ask the provider which models it offers

Other
  pkg list [--json]                          installed packages: skills, prompts and extensions
  pkg install <dir-or-git-url> [--name NAME] [--force]
                                             install a package into ~/.sledge/packages
  pkg remove <name>                          uninstall a package
  tools [--json]                             list agent tools
  tool <name> ['{"json":"args"}']            run one tool directly and print its JSON
  config [show|init|path] [--force]          show or create ~/.config/sledge/config.json
  update [--check] [--force]                 check for or install the latest GitHub release binary in place
  version

Global options
  --privilege auto|direct|rish|su|adb        how device commands run (SLEDGE_PRIVILEGE)
  --profile NAME                             named model profile from the config (SLEDGE_PROFILE)
  --provider NAME                            local, ollama, github-copilot, anthropic, openai, openai-codex, gemini,
                                             openrouter, xai, deepseek, groq, mistral, together, fireworks, cerebras,
                                             moonshot, zai or custom
                                             (SLEDGE_PROVIDER; `sledge providers` lists them)
  --api-url URL  --model NAME                model endpoint (SLEDGE_API_URL, SLEDGE_MODEL; key: SLEDGE_API_KEY)
  --tool-mode auto|native|xml                tool calling format (SLEDGE_TOOL_MODE)
  --reasoning-effort low|medium|high|xhigh   how hard the model thinks (SLEDGE_REASONING_EFFORT)
  --workspace DIR                            files the agent may edit (default: current directory)
  --unrestricted                             allow file writes outside the workspace
  --approval ask|auto|deny  -y/--yes         approval for shell commands and file writes
  --config FILE  --adb-serial SERIAL  --no-color
)";

// ---- terminal agent observer ----------------------------------------------------------

class TerminalObserver : public agent::AgentObserver {
public:
    explicit TerminalObserver(bool show_tools = true, bool show_thinking = true)
        : show_tools_(show_tools), show_thinking_(show_thinking) {}

    // The model's thinking is shown dimmed under a "thinking" heading, or folded into a single line.
    void set_show_thinking(bool on) { show_thinking_ = on; }
    bool show_thinking() const { return show_thinking_; }

    void on_content(std::string_view text) override {
        end_reasoning();
        std::fwrite(text.data(), 1, text.size(), stdout);
        std::fflush(stdout);
        if (!text.empty()) at_line_start_ = text.back() == '\n';
    }
    void on_reasoning(std::string_view text) override {
        for (const char c : text) reasoning_chars_ += (static_cast<unsigned char>(c) & 0xC0) != 0x80 ? 1 : 0;
        if (!in_reasoning_) {
            in_reasoning_ = true;
            if (show_thinking_) {
                finish_line();
                std::fputs(term::code_dim(), stderr);
                std::fputs("thinking\n", stderr);
            }
        }
        if (!show_thinking_) return;
        std::fwrite(text.data(), 1, text.size(), stderr);
        std::fflush(stderr);
    }
    void on_assistant_done(const agent::ChatResult&) override {
        end_reasoning();
        finish_line();
    }
    void on_tool_start(const agent::ToolCall& call) override {
        end_reasoning();
        finish_line();
        if (!show_tools_) return;
        std::string args = call.arguments.dump();
        if (args.size() > 160) args = std::string(utf8_prefix(args, 157)) + "...";
        eprint(term::dim("  > " + call.name + " " + args) + "\n");
    }
    void on_tool_end(const agent::ToolCall& call, const tools::ToolResult& r) override {
        if (!show_tools_) return;
        const std::string head = strf("  %s %s (%.1fs) ", r.ok ? "ok" : "!!", call.name.c_str(),
                                      static_cast<double>(r.elapsed_ms) / 1000.0);
        eprint((r.ok ? term::green(head) : term::red(head)) + term::dim(r.summary) + "\n");
        if (r.ok && call.name == "todo_list") eprint(tools::format_todos(r.data));
    }
    bool approve(const agent::ToolCall&, const std::string& action) override {
        if (always_) return true;
        if (!term::stdin_is_tty()) {
            eprint(term::yellow("  not approved (no terminal to ask; pass --yes or set approval to auto): " + action) + "\n");
            return false;
        }
        eprint(term::yellow("  allow: " + action) + term::bold("  [y]es / [n]o / [a]lways ? "));
        bool interrupted = false;
        auto line = term::read_line(STDIN_FILENO, &interrupted);
        if (interrupted || !line) {
            eprint("\n");
            return false;
        }
        const std::string answer = to_lower(trim(*line));
        if (answer == "a" || answer == "always") {
            always_ = true;
            return true;
        }
        return answer == "y" || answer == "yes";
    }
    void on_notice(std::string_view text) override {
        end_reasoning();
        finish_line();
        eprint(term::yellow("  note: " + std::string(text)) + "\n");
    }

    void finish_line() {
        if (!at_line_start_) {
            std::fputs("\n", stdout);
            std::fflush(stdout);
            at_line_start_ = true;
        }
    }

private:
    void end_reasoning() {
        if (!in_reasoning_) return;
        in_reasoning_ = false;
        if (show_thinking_) {
            std::fputs(term::code_reset(), stderr);
            std::fputs("\n", stderr);
        } else {
            finish_line();
            eprint(term::dim(strf("  thinking... (%zu chars hidden; /thinking on shows it)", reasoning_chars_)) + "\n");
        }
        std::fflush(stderr);
        reasoning_chars_ = 0;
    }

    bool show_tools_;
    bool show_thinking_;
    bool in_reasoning_ = false;
    size_t reasoning_chars_ = 0;
    bool at_line_start_ = true;
    bool always_ = false;
};

// Tool progress and approvals only; the answer is printed by the caller.
class StatusObserver : public TerminalObserver {
public:
    void on_content(std::string_view) override {}
    void on_reasoning(std::string_view) override {}
    void on_assistant_done(const agent::ChatResult&) override {}
};

// ---- commands ------------------------------------------------------------------------

struct Env {
    Config cfg;
    DeviceShell shell;
    tools::Workspace workspace;
    tools::ToolRegistry registry;
    std::string sessions_dir;  // where conversations are saved; empty when saving is off
    std::vector<std::string> extension_warnings;  // manifests and tools that could not be used
};

// Executable extensions add tools and hooks to the registry. A manifest that cannot be used, or a tool whose name is
// taken, is a warning on stderr; everything else keeps working.
void load_extensions(Env& env) {
    tools::ExtensionSet found = tools::discover_extensions(env.workspace.root(), home_dir(), &env.workspace);
    env.extension_warnings = std::move(found.warnings);
    for (std::string& w : tools::register_extensions(env.registry, found)) env.extension_warnings.push_back(std::move(w));
    for (const std::string& w : env.extension_warnings) eprint(term::yellow("warning: ") + w + "\n");
}

int cmd_probe(const Cli& cli, Env& env) {
    json::Value p = tools::probe_device(env.shell, tools::ProbeOptions{!cli.has("no-gpu-api")});
    print(cli.has("json") ? p.dump(2) + "\n" : tools::format_probe(p));
    return 0;
}

int cmd_fps(const Cli& cli, Env& env) {
    tools::FrameStatsOptions o;
    o.package = cli.pos.empty() ? cli.get("pkg") : cli.pos[0];
    o.reset = cli.has("reset");
    o.wait_sec = cli.number("wait-sec").value_or(5);
    o.source = cli.get("source", "auto");
    o.cancel = &g_interrupted;
    if (!cli.has("json") && env.shell.has_android()) {
        eprint(term::dim(strf("measuring %s for %.1f s (Ctrl+C stops early)...",
                              o.package.empty() ? "the foreground app" : o.package.c_str(), o.wait_sec)) +
               "\n");
    }
    json::Value r = tools::frame_stats(env.shell, o);
    print(cli.has("json") ? r.dump(2) + "\n" : tools::format_frame_stats(r));
    return r.contains("error") ? 1 : 0;
}

int cmd_thermals(const Cli& cli, Env& env) {
    tools::WatchOptions o;
    o.duration_sec = cli.number("duration").value_or(10);
    o.interval_ms = static_cast<int>(cli.number("interval-ms").value_or(1000));
    o.cancel = &g_interrupted;
    const bool json_out = cli.has("json");
    if (!json_out) {
        o.on_sample = [](const tools::ThermalSample& s, const tools::ThermalTopology& topo) {
            const json::Value snap = tools::snapshot_json(s, topo);
            std::string line = strf("  t=%5.1fs", static_cast<double>(s.t_ms) / 1000.0);
            for (const char* k : {"cpu", "gpu", "skin"}) {
                const json::Value& v = snap.get(std::string(k) + "_c");
                if (!v.is_null()) line += strf("  %s %s", k, term::temp(v.as_double()).c_str());
            }
            line += "  |";
            for (const json::Value& c : snap.get("clusters").as_array()) {
                line += strf(" %lld", static_cast<long long>(c.get("cur_mhz").as_int()));
                if (c.get("capped").as_bool()) line += term::yellow(strf("/%lld", static_cast<long long>(c.get("max_mhz").as_int())));
            }
            const json::Value& g = snap.get("gpu");
            if (g.is_object()) {
                line += strf("  gpu %lld MHz", static_cast<long long>(g.get("cur_mhz").as_int()));
                if (!g.get("busy_pct").is_null()) line += strf(" %lld%%", static_cast<long long>(g.get("busy_pct").as_int()));
            }
            eprint(line + "\n");
        };
    }
    json::Value r = tools::thermal_watch(env.shell, o);
    print(json_out ? r.dump(2) + "\n" : tools::format_thermal_report(r));
    return r.contains("error") ? 1 : 0;
}

int cmd_trace(const Cli& cli, Env& env) {
    tools::PerfettoOptions o;
    o.package = cli.pos.empty() ? cli.get("pkg") : cli.pos[0];
    o.duration_sec = static_cast<int>(cli.number("duration").value_or(10));
    o.buffer_mb = static_cast<int>(cli.number("buffer-mb").value_or(64));
    o.out_path = cli.get("out");
    o.cancel = &g_interrupted;
    if (cli.has("print-config")) {
        print(tools::build_perfetto_config(o));
        return 0;
    }
    if (!cli.has("json")) eprint(term::dim(strf("tracing for %d s...", o.duration_sec)) + "\n");
    json::Value r = tools::perfetto_capture(env.shell, o);
    print(cli.has("json") ? r.dump(2) + "\n" : tools::format_perfetto_result(r));
    return r.get("status").as_string() == "ok" ? 0 : 1;
}

int cmd_logcat(const Cli& cli, Env& env) {
    tools::LogcatOptions o;
    o.package = cli.get("pkg");
    o.tag = cli.get("tag");
    const std::string prio = cli.get("priority", "V");
    o.min_priority = prio.empty() ? 'V' : static_cast<char>(std::toupper(static_cast<unsigned char>(prio[0])));
    o.lines = static_cast<int>(cli.number("lines").value_or(200));
    o.errors_only = cli.has("errors-only");
    json::Value r = tools::logcat_inspect(env.shell, o);
    print(cli.has("json") ? r.dump(2) + "\n" : tools::format_logcat(r));
    return r.contains("error") ? 1 : 0;
}

std::string read_all_stdin() {
    std::string out;
    char buf[4096];
    while (true) {
        const ssize_t n = ::read(STDIN_FILENO, buf, sizeof(buf));
        if (n > 0) {
            out.append(buf, static_cast<size_t>(n));
        } else if (n < 0 && errno == EINTR) {
            if (g_interrupted.load()) break;
        } else {
            break;
        }
    }
    return out;
}

int cmd_ask(const Cli& cli, Env& env) {
    std::string prompt;
    for (const std::string& p : cli.pos) prompt += (prompt.empty() ? "" : " ") + p;
    if (prompt == "-" || (prompt.empty() && !term::stdin_is_tty())) prompt = read_all_stdin();
    if (trim(prompt).empty()) {
        eprint("usage: sledge ask \"<prompt>\"\n");
        return 2;
    }
    agent::Agent ag(env.cfg, env.registry, env.shell, env.workspace);
    ag.enable_sessions(env.sessions_dir);
    if (cli.has("json")) {
        StatusObserver status;  // tool progress on stderr, JSON alone on stdout
        agent::RunResult r = ag.run(prompt, status, &g_interrupted);
        json::Value out = json::obj({{"answer", r.final_text},
                                     {"turns", r.turns},
                                     {"tool_calls", r.tool_calls},
                                     {"cancelled", r.cancelled},
                                     {"max_turns_reached", r.hit_max_turns}});
        if (!r.error.empty()) out.set("error", r.error);
        if (!ag.session_id().empty()) out.set("session", ag.session_id());
        print(out.dump(2) + "\n");
        return !r.error.empty() ? 1 : r.cancelled ? 130 : 0;
    }
    TerminalObserver obs(true, env.cfg.show_thinking);
    agent::RunResult r = ag.run(prompt, obs, &g_interrupted);
    obs.finish_line();
    if (!r.error.empty()) {
        eprint(term::red("error: ") + r.error + "\n");
        return 1;
    }
    if (r.cancelled) {
        eprint(term::yellow("stopped") + "\n");
        return 130;
    }
    return 0;
}

void print_tool_list(const tools::ToolRegistry& reg) {
    for (const tools::ToolSpec& t : reg.tools()) {
        print(term::heading(strf("%-17s", t.name.c_str())) + " " + t.description + "\n");
    }
}

// One line, cut at `max_bytes`.
std::string preview(std::string_view text, size_t max_bytes) {
    std::string out;
    for (const char c : trim(text)) out.push_back(c == '\n' || c == '\r' || c == '\t' ? ' ' : c);
    if (out.size() > max_bytes) out = std::string(utf8_prefix(out, max_bytes)) + "...";
    return out;
}

// 1234567 -> "1,234,567"
std::string grouped(size_t n) {
    const std::string digits = std::to_string(n);
    std::string out;
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (digits.size() - i) % 3 == 0) out.push_back(',');
        out.push_back(digits[i]);
    }
    return out;
}

// "[#######-------------]", colored by how full the context is.
std::string context_bar(double fraction, int width) {
    const int filled = static_cast<int>(std::clamp(fraction, 0.0, 1.0) * width + 0.5);
    const std::string bar = "[" + std::string(static_cast<size_t>(filled), '#') +
                            std::string(static_cast<size_t>(width - filled), '-') + "]";
    return fraction >= 0.85 ? term::red(bar) : fraction >= 0.6 ? term::yellow(bar) : term::green(bar);
}

// A path typed into the chat: ~ is the home directory, relative paths are relative to the current directory.
std::string user_path(const std::string& p) {
    return p == "~" || p.rfind("~/", 0) == 0 ? home_dir() + p.substr(1) : p;
}

// "AGENTS.md, ~/.sledge/AGENTS.md" for the files that went into the system prompt.
std::string context_files_text(const agent::ProjectContext& ctx) {
    std::string out;
    for (const agent::ContextFile& f : ctx.files) out += (out.empty() ? "" : ", ") + f.label + (f.truncated ? " (cut)" : "");
    return out;
}

void print_status(const agent::Agent& ag, const TerminalObserver& obs) {
    const agent::AgentStats st = ag.stats();
    const LlmSettings& llm = ag.config().llm;
    const double fraction = st.budget_chars ? static_cast<double>(st.context_chars) / static_cast<double>(st.budget_chars) : 0.0;
    const auto row = [](const char* name, const std::string& value) {
        print(term::heading(strf("%-10s", name)) + " " + value + "\n");
    };
    row("model", strf("%s %s", llm.provider.c_str(), llm.model.empty() ? "(server default)" : llm.model.c_str()) +
                     term::dim("  tools: " + llm.tool_mode));
    row("reasoning", llm.reasoning_effort.empty() ? std::string("(model default)")
                                                  : llm.reasoning_effort + (llm.anthropic() ? " (ignored by anthropic)" : ""));
    row("thinking", obs.show_thinking() ? "shown" : "hidden");
    std::string session = "not saved (--no-session or save_sessions: false)";
    if (ag.sessions_enabled()) {
        session = ag.session_path().empty() ? ag.session_id() + " (saved with the first message)"
                                            : ag.session_id() + term::dim("  " + ag.session_path());
    }
    row("session", session);
    if (!ag.parent_session().empty()) {
        row("branch", (ag.branch_label().empty() ? std::string() : "[" + ag.branch_label() + "] ") +
                          strf("from %s at turn %d", ag.parent_session().c_str(), ag.branch_point()));
    }
    row("context", context_bar(fraction, 20) + strf(" %.0f%%  %s / %s chars, %zu messages", fraction * 100.0,
                                                    grouped(st.context_chars).c_str(), grouped(st.budget_chars).c_str(),
                                                    st.messages));
    row("turns", strf("%d prompt(s), %d tool call(s)", st.turns, st.tool_calls));
    if (st.last_prompt_tokens >= 0) {
        row("last reply", strf("%lld prompt tokens, %lld completion tokens", static_cast<long long>(st.last_prompt_tokens),
                               static_cast<long long>(std::max<int64_t>(0, st.last_completion_tokens))));
    }
    if (!ag.todos().empty()) row("todo", strf("%zu/%zu done", ag.todos().done(), ag.todos().total()));
    const std::string files = context_files_text(ag.project_context());
    if (!files.empty()) row("context md", files);
    if (!ag.config().fallback_models.empty()) row("fallback", join(ag.config().fallback_models, ", "));
    row("approval", ag.config().approval);
}

void print_resumed(const agent::Agent& ag) {
    const agent::AgentStats st = ag.stats();
    print(term::heading("resumed ") + (ag.session_id().empty() ? std::string("session") : ag.session_id()) +
          strf(": %d prompt(s), %zu message(s), %d tool call(s)\n", st.turns, st.messages, st.tool_calls));
    if (ag.repaired_tool_calls() > 0) {
        print(term::yellow(strf("%d tool call(s) never finished before the session ended; marked interrupted, not re-run",
                                ag.repaired_tool_calls())) + "\n");
    }
    for (size_t i = ag.history().size(); i-- > 0;) {
        if (ag.history()[i].role != agent::Role::User) continue;
        print(term::dim("last prompt: " + preview(ag.history()[i].content, 100)) + "\n");
        break;
    }
}

// ---- providers, logins and models ----------------------------------------------------------------------------------

// One answer to a prompt. Nullopt at the end of input (callers treat that as an empty answer); `*cancelled` is set
// when Ctrl+C interrupted the read.
std::optional<std::string> ask(const std::string& prompt, bool secret, bool* cancelled) {
    print(prompt);
    bool interrupted = false;
    auto line = secret ? term::read_line_hidden(STDIN_FILENO, &interrupted) : term::read_line(STDIN_FILENO, &interrupted);
    if (interrupted) {
        print("\n");
        *cancelled = true;
        return std::nullopt;
    }
    if (!line) {
        print("\n");
        return std::nullopt;
    }
    if (!term::stdin_is_tty()) print("\n");  // a terminal echoes the Enter key; a pipe does not
    return std::string(trim(*line));
}

// A list entry of `sledge login`, /login and the setup wizard (`featured` highlights the providers it recommends,
// `current` marks the one in use).
std::string menu_line(size_t number, const ProviderStatus& st, bool featured = false, bool current = false) {
    const ProviderInfo& p = *st.info;
    std::string mark;
    if (st.stored) {
        mark = term::green("[logged in]");
    } else if (st.env_set) {
        mark = term::accent("[env: " + p.key_env + "]");
    } else if (p.auth == AuthKind::None) {
        mark = term::dim("[no sign-in needed]");
    }
    const std::string name = strf("%-15s", p.name.c_str());
    return strf("%3zu)%c", number, current ? '*' : ' ') + (featured ? term::accent(name) : name) + " " + p.display +
           (mark.empty() ? std::string() : "  " + mark);
}

// A provider row of `sledge providers` and /providers; `*` marks the active provider.
std::string provider_row(const ProviderStatus& st, bool active) {
    const ProviderInfo& p = *st.info;
    std::vector<std::string> notes;
    if (!st.model.empty()) notes.push_back("model " + st.model);
    if (!p.aliases.empty()) notes.push_back("aka " + join(p.aliases, ", "));
    if (!p.key_env.empty()) notes.push_back("env " + p.key_env + (st.env_set ? " (set)" : ""));
    if (st.stored && st.auth == "env") notes.push_back("login also saved");
    if (p.auth == AuthKind::None) notes.push_back("no key needed");
    return strf("%c %-15s %-8s ", active ? '*' : ' ', p.name.c_str(), st.auth.c_str()) +
           (st.endpoint.empty() ? std::string("(a login or --api-url sets it)") : st.endpoint) +
           (notes.empty() ? std::string() : term::dim("  " + join(notes, "; ")));
}

std::string providers_text(const std::string& auth_path, const std::string& active_provider) {
    std::string out = term::heading("  PROVIDER        AUTH     ENDPOINT") + "\n";
    for (const ProviderStatus& st : provider_statuses(auth_path)) out += provider_row(st, st.info->name == active_provider) + "\n";
    const std::string problem = credentials_file_error(auth_path);
    if (!problem.empty()) out += term::yellow("warning: " + problem) + "\n";
    out += term::dim("* is the active provider  |  logins: " + auth_path + "  |  sledge login <provider> signs in") + "\n";
    return out;
}

json::Value providers_json(const std::string& auth_path, const std::string& active_provider) {
    json::Value list = json::Value::array();
    for (const ProviderStatus& st : provider_statuses(auth_path)) {
        const ProviderInfo& p = *st.info;
        json::Value aliases = json::Value::array();
        for (const std::string& a : p.aliases) aliases.push_back(a);
        list.push_back(json::obj({{"name", p.name},
                                  {"display", p.display},
                                  {"aliases", std::move(aliases)},
                                  {"auth", st.auth},
                                  {"logged_in", st.stored},
                                  {"env_var", p.key_env.empty() ? json::Value() : json::Value(p.key_env)},
                                  {"env_set", st.env_set},
                                  {"endpoint", st.endpoint},
                                  {"default_model", st.model},
                                  {"active", p.name == active_provider}}));
    }
    return json::obj({{"auth_file", auth_path}, {"active", active_provider}, {"providers", std::move(list)}});
}

struct LoginOutcome {
    bool ok = false;
    bool cancelled = false;
    std::string provider;  // canonical name of the provider that was chosen
    std::string error;
};

LoginOutcome login_failed(LoginOutcome out, std::string error) {
    out.error = std::move(error);
    return out;
}

// `sledge login` and /login: pick a provider (the menu when `requested` is empty) and sign in to it. GitHub
// Copilot and OpenAI Codex run the browser device flow, Anthropic offers a Claude Pro/Max browser login (PKCE, at a
// terminal) next to its API key; the API-key providers ask for the key with echo off, then for an optional
// default model (`url_flag` and `model_flag` answer those questions up front, `ask_for_model` false skips it: the setup
// wizard asks for the model itself); local servers need nothing.
LoginOutcome run_login(const std::string& auth_path, const std::string& requested, const std::string& url_flag,
                       const std::string& model_flag, bool ask_for_model = true) {
    LoginOutcome out;
    bool cancelled = false;
    const auto stop = [&] {
        out.cancelled = true;
        return out;
    };
    const std::vector<ProviderStatus> statuses = provider_statuses(auth_path);
    std::string choice = requested;
    if (choice.empty()) {
        print(term::heading("Sign in to a provider") + term::dim("  (Ctrl+C cancels)") + "\n");
        for (size_t i = 0; i < statuses.size(); ++i) print(menu_line(i + 1, statuses[i]) + "\n");
        auto answer = ask("Provider (number or name): ", false, &cancelled);
        if (cancelled || !answer || answer->empty()) return stop();
        choice = *answer;
    }
    const ProviderInfo* info = nullptr;
    if (choice.find_first_not_of("0123456789") == std::string::npos) {
        const auto n = parse_int(choice);
        if (!n || *n < 1 || static_cast<size_t>(*n) > statuses.size()) {
            return login_failed(out, "there is no provider number " + choice + " (sledge providers lists them)");
        }
        info = statuses[static_cast<size_t>(*n - 1)].info;
    } else {
        info = find_provider(choice);
    }
    if (!info) return login_failed(out, "unknown provider '" + choice + "' (sledge providers lists them)");
    out.provider = info->name;

    if (info->auth == AuthKind::None) {
        print(info->display + " runs on this device and needs no sign-in: start its server, then use it with --provider " +
              info->name + "\n");
        out.ok = true;
        return out;
    }

    const std::optional<StoredCredential> existing = load_credential(auth_path, info->name);
    StoredCredential cred;
    cred.provider = info->name;
    if (existing) cred.default_model = existing->default_model;
    cred.default_model = !model_flag.empty() ? model_flag : cred.default_model;
    const auto ask_model = [&]() {
        if (!model_flag.empty() || !ask_for_model) return true;
        const std::string keeps = !cred.default_model.empty() ? cred.default_model
                                  : info->default_model.empty() ? std::string("the server's default")
                                                                : info->default_model;
        auto answer = ask("Default model (Enter keeps " + keeps + "): ", false, &cancelled);
        if (cancelled) return false;
        if (answer && !answer->empty()) cred.default_model = *answer;
        return true;
    };

    // Anthropic: a Claude Pro/Max subscription signs in through the browser, an API key (or setup-token) is typed in. The
    // question is only asked at a terminal: with input piped in, the key is read as before.
    bool anthropic_browser = false;
    if (info->name == "anthropic" && term::stdin_is_tty()) {
        print("How do you want to sign in to Anthropic?\n"
              "  1) Claude Pro/Max subscription (browser login, no API key needed)\n"
              "  2) API key (sk-ant-api... or setup-token)\n");
        auto method = ask("Method [1]: ", false, &cancelled);
        if (cancelled) return stop();
        const std::string picked = method && !method->empty() ? *method : std::string("1");
        if (picked != "1" && picked != "2") return login_failed(out, "choose 1 or 2 for the sign-in method; nothing was saved");
        anthropic_browser = picked == "1";
    }

    if (info->auth == AuthKind::OAuthCopilot || info->auth == AuthKind::OAuthCodex || anthropic_browser) {
        const auto show_code = [](const DeviceCode& dc) {
            print("Open " + term::accent(dc.verification_uri) + " and enter code: " + term::accent(dc.user_code) + "\n");
            print(term::dim("Waiting for you to approve it in the browser (Ctrl+C cancels)...") + "\n");
        };
        bool signed_in = false, login_cancelled = false;
        std::string login_error;
        StoredCredential login;
        if (info->auth == AuthKind::OAuthCopilot) {
            CopilotLoginOptions opt;
            opt.cancel = &g_interrupted;
            opt.on_code = show_code;
            CopilotLoginResult r = copilot_device_login(auth_path, opt);
            signed_in = r.ok, login_cancelled = r.cancelled, login_error = std::move(r.error), login = std::move(r.credential);
        } else if (info->auth == AuthKind::OAuthCodex) {
            CodexLoginOptions opt;
            opt.cancel = &g_interrupted;
            opt.on_code = show_code;
            CodexLoginResult r = codex_device_login(auth_path, opt);
            signed_in = r.ok, login_cancelled = r.cancelled, login_error = std::move(r.error), login = std::move(r.credential);
        } else {
            AnthropicLoginOptions opt;
            opt.cancel = &g_interrupted;
            AnthropicLoginResult r = anthropic_browser_login(auth_path, opt);
            signed_in = r.ok, login_cancelled = r.cancelled, login_error = std::move(r.error), login = std::move(r.credential);
        }
        if (login_cancelled) return stop();
        if (!signed_in) return login_failed(out, login_error);
        print(term::green("Signed in to " + info->display) + term::dim("  (saved to " + auth_path + ")") + "\n");
        // The device sign-in saved the tokens; a default model is a second, optional write.
        const std::string saved_model = login.default_model;
        cred = login;
        if (!model_flag.empty()) cred.default_model = model_flag;
        if (!ask_model()) return stop();
        if (cred.default_model != saved_model) {
            std::string err;
            if (!save_credential(auth_path, cred, &err)) return login_failed(out, "the default model was not saved: " + err);
        }
        out.ok = true;
        return out;
    }

    // API key.
    cred.type = "api_key";
    cred.api_url = !url_flag.empty() ? url_flag : (existing ? existing->api_url : std::string());
    if (info->name == "custom") {
        if (url_flag.empty()) {
            auto url = ask("Base URL of the OpenAI-compatible server" +
                               (cred.api_url.empty() ? std::string() : " (Enter keeps " + cred.api_url + ")") +
                               " (e.g. https://host/v1): ",
                           false, &cancelled);
            if (cancelled) return stop();
            if (url && !url->empty()) cred.api_url = *url;
        }
        std::string url_error;
        if (cred.api_url.empty() || !http::parse_url(cred.api_url, &url_error)) {
            return login_failed(out, "custom needs a base URL that starts with http:// or https://");
        }
    }
    const std::string key_hint = info->name == "custom" ? " (Enter for none)"
                                 : info->name == "anthropic" ? " (an sk-ant-api... key, or a Claude Pro/Max sk-ant-oat... setup-token)"
                                                             : "";
    auto key = ask("API key for " + info->display + key_hint + ", input hidden: ", true, &cancelled);
    if (cancelled) return stop();
    cred.api_key = key ? *key : std::string();
    if (cred.api_key.find_first_of(" \t\r\n") != std::string::npos) return login_failed(out, "an API key has no spaces; nothing was saved");
    if (cred.api_key.empty() && info->name != "custom") return login_failed(out, "no key entered; nothing was saved");
    if (info->name == "anthropic" && cred.api_key.rfind("sk-ant-oat", 0) == 0) cred.type = "oauth_anthropic";
    if (!ask_model()) return stop();
    std::string err;
    if (!save_credential(auth_path, cred, &err)) return login_failed(out, err);
    print(term::green(std::string("Saved the ") + info->display + (cred.type == "oauth_anthropic" ? " setup-token" : " key")) + term::dim("  (" + auth_path + ", mode 600)") + "\n");
    out.ok = true;
    return out;
}

// `sledge logout` and /logout. Returns false (with `error`) when there was nothing to remove or the file is unusable.
bool run_logout(const std::string& auth_path, const std::string& requested, std::string* provider, std::string* error,
                bool* cancelled) {
    std::string choice = requested;
    if (choice.empty()) {
        const std::vector<StoredCredential> stored = load_credentials(auth_path);
        if (stored.empty()) {
            *error = "no saved logins in " + auth_path;
            return false;
        }
        print(term::heading("Sign out of a provider") + term::dim("  (Ctrl+C cancels)") + "\n");
        for (size_t i = 0; i < stored.size(); ++i) {
            const ProviderInfo* p = find_provider(stored[i].provider);
            print(strf("%3zu) %-15s ", i + 1, stored[i].provider.c_str()) + (p ? p->display : std::string()) + "\n");
        }
        auto answer = ask("Provider (number or name): ", false, cancelled);
        if (*cancelled || !answer || answer->empty()) {
            *cancelled = true;
            return false;
        }
        choice = *answer;
        if (choice.find_first_not_of("0123456789") == std::string::npos) {
            const auto n = parse_int(choice);
            if (!n || *n < 1 || static_cast<size_t>(*n) > stored.size()) {
                *error = "there is no entry number " + choice;
                return false;
            }
            choice = stored[static_cast<size_t>(*n - 1)].provider;
        }
    }
    const ProviderInfo* info = find_provider(choice);
    if (!info) {
        *error = "unknown provider '" + choice + "' (sledge providers lists them)";
        return false;
    }
    *provider = info->name;
    std::string remove_error;
    if (!remove_credential(auth_path, info->name, &remove_error)) {
        *error = remove_error.empty() ? "no saved login for " + info->name + " in " + auth_path : remove_error;
        return false;
    }
    forget_copilot_sessions();  // a signed-out process must not keep using the token it already holds
    return true;
}

// The provider (or profile) `name` names, as settings: the active ones when `name` is empty. Null when it is neither.
std::optional<LlmSettings> settings_for(const Config& cfg, const std::string& name, std::string* error) {
    if (name.empty()) return cfg.llm;
    if (!find_provider(name) && !cfg.profiles.find(name)) {
        *error = "unknown provider '" + name + "' (sledge providers lists them)";
        return std::nullopt;
    }
    Config next = cfg;
    if (!select_model(next, name, error)) return std::nullopt;
    return next.llm;
}

// The model ids one per line (`*` marks the active model when `active` is not empty), or the error.
std::string models_text(const agent::ModelList& list, const std::string& active) {
    std::string out;
    for (const agent::ModelInfo& m : list.models) {
        out += (active.empty() ? std::string() : (m.id == active ? "* " : "  ")) + m.id +
               (m.name.empty() ? std::string() : term::dim("  " + m.name)) + "\n";
    }
    return out;
}

json::Value models_json(const LlmSettings& llm, const agent::ModelList& list) {
    json::Value models = json::Value::array();
    for (const agent::ModelInfo& m : list.models) {
        json::Value item = json::obj({{"id", m.id}});
        if (!m.name.empty()) item.set("name", m.name);
        models.push_back(std::move(item));
    }
    return json::obj({{"provider", llm.provider}, {"url", list.url}, {"models", std::move(models)}});
}

// After /model switched providers: say so when it has no credentials yet.
void warn_if_signed_out(const std::string& auth_path, const LlmSettings& llm) {
    for (const ProviderStatus& st : provider_statuses(auth_path)) {
        if (st.info->name != llm.provider || st.info->auth == AuthKind::None || st.auth != "none") continue;
        if (st.info->name == "custom" && !llm.api_url.empty()) return;
        print(term::yellow("no credentials for " + st.info->name + ": /login " + st.info->name +
                           (st.info->key_env.empty() ? std::string() : ", or set " + st.info->key_env)) +
              "\n");
        return;
    }
}

// ---- settings and guided setup -------------------------------------------------------------------------------------

// The settings that `sledge setup`, `sledge settings`, /setup and /settings change, in force for this process. `cfg` is
// Env::cfg, or inside a chat the agent's own copy (`ag.mutable_config()`); `ag` and `obs` exist in a chat only, and hold
// a few settings themselves.
struct Live {
    Config& cfg;
    agent::Agent* ag = nullptr;
    TerminalObserver* obs = nullptr;

    // A new model: provider, model, reasoning effort or streaming. The agent also rebuilds its client.
    void set_llm(const LlmSettings& llm) {
        if (ag) {
            ag->set_llm(llm);
        } else {
            cfg.llm = llm;
        }
    }
    bool thinking() const { return obs ? obs->show_thinking() : cfg.show_thinking; }
    void set_thinking(bool on) {
        cfg.show_thinking = on;
        if (obs) obs->set_show_thinking(on);
    }
};

struct SettingInfo {
    const char* name;     // what `/settings <name> <value>` takes
    const char* key;      // its key in config.json
    const char* choices;  // the values it takes, for the list and for mistakes (the themes come from term::)
};

const SettingInfo kSettings[] = {
    {"theme", "theme", ""},
    {"thinking", "show_thinking", "on, off"},
    {"reasoning", "reasoning_effort", "low, medium, high, xhigh, off"},
    {"approval", "approval", "ask, auto, deny"},
    {"fallback", "fallback_models", "provider/model, ...  (clear removes them)"},
    {"sessions", "save_sessions", "on, off"},
    {"budget", "context_budget_chars", "characters of conversation kept, 8000 or more"},
    {"max_turns", "max_turns", "model turns per prompt, 1 to 200"},
    {"stream", "stream", "on, off"},
};

std::string setting_choices(const SettingInfo& s) {
    return std::strcmp(s.name, "theme") == 0 ? join(term::theme_names(), ", ") : std::string(s.choices);
}

std::string setting_names() {
    std::vector<std::string> names;
    for (const SettingInfo& s : kSettings) names.emplace_back(s.name);
    return join(names, ", ");
}

// By the name `/settings` uses or the config file's, in any case ("max-turns" and "show_thinking" work too).
const SettingInfo* find_setting(std::string_view name) {
    static const std::pair<const char*, const char*> kAliases[] = {
        {"show_thinking", "thinking"},     {"reasoning_effort", "reasoning"},     {"fallback_models", "fallback"},
        {"save_sessions", "sessions"},     {"context_budget", "budget"},          {"context_budget_chars", "budget"},
    };
    std::string wanted = to_lower(trim(name));
    std::replace(wanted.begin(), wanted.end(), '-', '_');
    for (const auto& [alias, canonical] : kAliases) {
        if (wanted == alias) {
            wanted = canonical;
            break;
        }
    }
    for (const SettingInfo& s : kSettings) {
        if (wanted == s.name) return &s;
    }
    return nullptr;
}

std::optional<bool> parse_switch(std::string_view text) {
    const std::string v = to_lower(trim(text));
    if (v == "on" || v == "true" || v == "yes" || v == "y" || v == "1") return true;
    if (v == "off" || v == "false" || v == "no" || v == "n" || v == "0") return false;
    return std::nullopt;
}

std::string on_off(bool on) { return on ? "on" : "off"; }

std::string setting_value(const Live& live, std::string_view name) {
    const Config& cfg = live.cfg;
    if (name == "theme") return cfg.theme;
    if (name == "thinking") return on_off(live.thinking());
    if (name == "reasoning") return cfg.llm.reasoning_effort.empty() ? std::string("(model default)") : cfg.llm.reasoning_effort;
    if (name == "approval") return cfg.approval;
    if (name == "fallback") return cfg.fallback_models.empty() ? std::string("(none)") : join(cfg.fallback_models, ", ");
    if (name == "sessions") return on_off(cfg.save_sessions);
    if (name == "budget") return grouped(cfg.context_budget_chars) + " chars";
    if (name == "max_turns") return std::to_string(cfg.max_turns);
    if (name == "stream") return on_off(cfg.llm.stream);
    return std::string();
}

// Model names as people type them: commas and spaces both separate.
std::vector<std::string> split_specs(std::string_view text) {
    std::vector<std::string> out;
    std::string spec;
    for (const char c : text) {
        if (c == ',' || c == ' ' || c == '\t') {
            if (!spec.empty()) out.push_back(spec);
            spec.clear();
        } else {
            spec.push_back(c);
        }
    }
    if (!spec.empty()) out.push_back(spec);
    return out;
}

// "clear", "none", "off" or "-": the answer that empties the list of fallback models.
bool clears_list(std::string_view text) {
    const std::string v = to_lower(trim(text));
    return v == "clear" || v == "none" || v == "off" || v == "-";
}

// What the fallback `spec` comes to when the agent resolves it (provider and model), or why it cannot be used.
std::string fallback_target(const Config& cfg, const std::string& spec, bool* usable) {
    Config probe = cfg;
    std::string err;
    *usable = select_model(probe, spec, &err);
    if (!*usable) return err;
    return "provider " + probe.llm.provider + ", model " + (probe.llm.model.empty() ? std::string("(server default)") : probe.llm.model);
}

// Puts one setting in force (the agent hears about it in a chat) and saves it to the config file. False, with `error`,
// when the value is no good, or when it is in force but could not be saved.
bool change_setting(Live& live, const SettingInfo& info, std::string_view value, std::string* error) {
    Config& cfg = live.cfg;
    const std::string v(trim(value));
    const std::string name = info.name;
    const auto bad = [&](std::string message) {
        *error = std::move(message);
        return false;
    };
    if (v.empty()) return bad("no value given (" + setting_choices(info) + ")");
    if (name == "theme") {
        const std::string theme = term::canonical_theme(v);
        if (theme.empty()) return bad("unknown theme '" + v + "' (use " + join(term::theme_names(), ", ") + ")");
        cfg.theme = theme;
        term::set_theme(theme);
    } else if (name == "thinking") {
        const auto on = parse_switch(v);
        if (!on) return bad("use on or off");
        live.set_thinking(*on);
    } else if (name == "reasoning") {
        std::string level = to_lower(v);
        if (level == "off" || level == "default" || level == "none") level.clear();
        if (!normalize_reasoning_effort(level)) return bad("use low, medium, high or xhigh (off returns to the model's default)");
        LlmSettings llm = cfg.llm;
        llm.reasoning_effort = level;
        live.set_llm(llm);
    } else if (name == "approval") {
        const std::string mode = to_lower(v);
        if (mode != "ask" && mode != "auto" && mode != "deny") return bad("use ask, auto or deny");
        cfg.approval = mode;
    } else if (name == "fallback") {
        const std::vector<std::string> specs = clears_list(v) ? std::vector<std::string>() : split_specs(v);
        if (specs.empty() && !clears_list(v)) return bad("name a model, such as openai/gpt-5-mini or local (clear removes them)");
        for (const std::string& spec : specs) {
            bool usable = false;
            const std::string target = fallback_target(cfg, spec, &usable);
            if (!usable) return bad("fallback " + spec + ": " + target);
        }
        cfg.fallback_models = specs;
    } else if (name == "sessions") {
        const auto on = parse_switch(v);
        if (!on) return bad("use on or off");
        if (live.ag && *on != live.ag->sessions_enabled()) {
            live.ag->enable_sessions(*on ? agent::default_sessions_dir() : std::string());  // saving starts or stops here
        }
        cfg.save_sessions = *on;
    } else if (name == "budget") {
        const auto n = parse_int(v);
        if (!n || *n < 8000) return bad("the budget is a number of characters, 8000 or more");
        cfg.context_budget_chars = static_cast<size_t>(*n);
    } else if (name == "max_turns") {
        const auto n = parse_int(v);
        if (!n || *n < 1 || *n > 200) return bad("max_turns is a whole number from 1 to 200");
        cfg.max_turns = static_cast<int>(*n);
    } else if (name == "stream") {
        const auto on = parse_switch(v);
        if (!on) return bad("use on or off");
        LlmSettings llm = cfg.llm;
        llm.stream = *on;
        live.set_llm(llm);
    }
    std::string save_error;
    if (!save_config(cfg, config_file_path(cfg), &save_error, {info.key})) {
        return bad("changed for this session, but not saved: " + save_error);
    }
    return true;
}

void print_settings(const Live& live) {
    const Config& cfg = live.cfg;
    print(term::heading("Settings") + term::dim("  /settings <name> <value> changes one and saves it to " + config_file_path(cfg)) + "\n");
    size_t number = 0;
    for (const SettingInfo& s : kSettings) {
        print(strf("%3zu) ", ++number) + term::heading(strf("%-10s", s.name)) + strf(" %-18s", setting_value(live, s.name).c_str()) + " " +
              term::dim(setting_choices(s)) + "\n");
    }
    const LlmSettings& llm = cfg.llm;
    print("     " + term::heading(strf("%-10s", "model")) +
          strf(" %s %s", llm.provider.c_str(), llm.model.empty() ? "(server default)" : llm.model.c_str()) +
          term::dim("  /model switches it for this chat, /setup saves a default") + "\n");
}

// In a terminal, after the list: pick a setting by number or name and type its new value, until Enter.
void settings_menu(Live& live) {
    const size_t count = sizeof(kSettings) / sizeof(kSettings[0]);
    bool cancelled = false;
    while (true) {
        const auto which = ask("Change which setting? (number or name, Enter to finish): ", false, &cancelled);
        if (cancelled || !which || which->empty()) return;
        const SettingInfo* info = nullptr;
        if (which->find_first_not_of("0123456789") == std::string::npos) {
            const auto n = parse_int(*which);
            if (n && *n >= 1 && static_cast<size_t>(*n) <= count) info = &kSettings[*n - 1];
        } else {
            info = find_setting(*which);
        }
        if (!info) {
            print(term::red("there is no setting '" + *which + "'") + "\n");
            continue;
        }
        const auto value = ask(strf("%s (%s) [%s]: ", info->name, setting_choices(*info).c_str(), setting_value(live, info->name).c_str()),
                               false, &cancelled);
        if (cancelled || !value) return;
        if (value->empty()) continue;
        std::string err;
        if (change_setting(live, *info, *value, &err)) {
            print(term::green("saved ") + strf("%s: %s", info->name, setting_value(live, info->name).c_str()) + "\n");
        } else {
            print(term::red(err) + "\n");
        }
    }
}

// `/settings` and `sledge settings`. No arguments: list the settings (and, in a terminal, offer to change one). A name:
// show that setting. A name and a value: change it and save it. False, with `error`, when something was wrong.
bool run_settings(Live& live, const std::vector<std::string>& args, std::string* error) {
    if (args.empty()) {
        print_settings(live);
        if (term::stdin_is_tty()) settings_menu(live);
        return true;
    }
    const SettingInfo* info = find_setting(args[0]);
    if (!info) {
        *error = "there is no setting '" + args[0] + "' (" + setting_names() + ")";
        return false;
    }
    if (args.size() == 1) {
        print(strf("%s: %s", info->name, setting_value(live, info->name).c_str()) + term::dim("  (" + setting_choices(*info) + ")") + "\n");
        return true;
    }
    std::string value;
    for (size_t i = 1; i < args.size(); ++i) value += (i > 1 ? " " : "") + args[i];
    if (!change_setting(live, *info, value, error)) return false;
    print(strf("%s: %s", info->name, setting_value(live, info->name).c_str()) +
          term::dim("  (saved to " + config_file_path(live.cfg) + ")") + "\n");
    return true;
}

// `/fallback`: show the models that take over when the main one fails, add one, or clear them.
bool run_fallback(Live& live, const std::vector<std::string>& args, std::string* error) {
    const SettingInfo* info = find_setting("fallback");
    const std::string sub = args.empty() ? std::string() : to_lower(args[0]);
    if (sub.empty()) {
        print("fallback: " + setting_value(live, "fallback") + "\n");
        print(term::dim("/fallback add <provider/model | profile> adds one, /fallback clear removes them; they are tried in order when " "the main model fails") + "\n");
        return true;
    }
    std::string value;
    if (sub == "clear") {
        value = "clear";
    } else if (sub == "add" && args.size() > 1) {
        std::vector<std::string> list = live.cfg.fallback_models;
        for (size_t i = 1; i < args.size(); ++i) {
            for (const std::string& spec : split_specs(args[i])) {
                if (std::find(list.begin(), list.end(), spec) == list.end()) list.push_back(spec);
            }
        }
        value = join(list, ", ");
    } else {
        *error = "usage: /fallback [add <provider/model> | clear]";
        return false;
    }
    if (!change_setting(live, *info, value, error)) return false;
    print("fallback: " + setting_value(live, "fallback") + term::dim("  (saved to " + config_file_path(live.cfg) + ")") + "\n");
    for (const std::string& spec : live.cfg.fallback_models) {
        bool usable = false;
        print(term::dim("  " + spec + ": " + fallback_target(live.cfg, spec, &usable)) + "\n");
    }
    return true;
}

struct SetupOutcome {
    bool saved = false;
    bool cancelled = false;
    std::string error;  // why the settings were not saved
};

// Asks `prompt` until `problem` has nothing to say about the answer (it returns "" for a good one, else what is wrong),
// three tries at most. Enter, the end of input and too many bad answers all leave the answer empty: keep what there is.
// `*cancelled` is set by Ctrl+C.
std::string ask_until(const std::string& prompt, const std::function<std::string(const std::string&)>& problem, bool* cancelled) {
    for (int tries = 0; tries < 3; ++tries) {
        const auto answer = ask(prompt, false, cancelled);
        if (*cancelled || !answer || answer->empty()) return std::string();
        const std::string why = problem(*answer);
        if (why.empty()) return *answer;
        print(term::red(why) + "\n");
    }
    return std::string();
}

// A theme by its number in the menu or by name; empty when it is neither.
std::string resolve_theme(const std::string& answer) {
    const std::vector<std::string>& names = term::theme_names();
    if (answer.find_first_not_of("0123456789") == std::string::npos) {
        const auto n = parse_int(answer);
        return n && *n >= 1 && static_cast<size_t>(*n) <= names.size() ? names[static_cast<size_t>(*n - 1)] : std::string();
    }
    return term::canonical_theme(answer);
}

// A provider by its number in `statuses` or by name or alias; null when it is neither.
const ProviderInfo* resolve_provider(const std::string& answer, const std::vector<ProviderStatus>& statuses) {
    if (answer.find_first_not_of("0123456789") == std::string::npos) {
        const auto n = parse_int(answer);
        if (!n || *n < 1 || static_cast<size_t>(*n) > statuses.size()) return nullptr;
        return statuses[static_cast<size_t>(*n - 1)].info;
    }
    return find_provider(answer);
}

// "1", "2", "ask", "auto" or "deny" as an approval mode; empty for anything else.
std::string resolve_approval(const std::string& answer) {
    const std::string v = to_lower(trim(answer));
    if (v == "1") return "ask";
    if (v == "2") return "auto";
    return v == "ask" || v == "auto" || v == "deny" ? v : std::string();
}

// Up to ten of the provider's models to offer: its default first, then the ones that can be chat models (the lists of
// OpenAI and others hold embedding, speech and image models too).
std::vector<std::string> model_choices(const agent::ModelList& list, const std::string& default_model) {
    static const char* const kNotChat[] = {"embed", "whisper", "tts", "dall-e", "image", "moderation", "audio",
                                           "realtime", "transcribe", "babbage", "davinci", "rerank"};
    std::vector<std::string> out;
    const auto add = [&](const std::string& id) {
        if (out.size() < 10 && std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
    };
    for (const agent::ModelInfo& m : list.models) {
        if (m.id == default_model) add(m.id);
    }
    for (const agent::ModelInfo& m : list.models) {
        const std::string lower = to_lower(m.id);
        const bool other = std::any_of(std::begin(kNotChat), std::end(kNotChat), [&](const char* w) { return contains(lower, w); });
        if (!other) add(m.id);
    }
    return out;
}

// The guided setup: theme and thinking, provider (signing in when it needs it), model, fallback models and the approval
// mode. What was answered goes into the config file (only those settings) and into force at once. Ctrl+C anywhere
// cancels it with nothing saved; Enter keeps the value in [brackets].
SetupOutcome run_setup(Live& live) {
    SetupOutcome out;
    Config& cfg = live.cfg;
    bool cancelled = false;
    const std::string path = config_file_path(cfg);
    const auto stop = [&] {
        term::set_theme(cfg.theme);  // a theme picked a moment ago is not in force after all
        out.cancelled = true;
        return out;
    };

    print(term::heading("Sledge setup") + term::dim("  Enter keeps what is in [brackets], Ctrl+C cancels") + "\n");

    // 1. The look: each theme drawn in its own colors.
    print("\n" + term::heading("1/5  Look") + "\n");
    const std::vector<std::string>& theme_list = term::theme_names();
    const std::string in_force = term::theme_name();
    for (size_t i = 0; i < theme_list.size(); ++i) {
        term::set_theme(theme_list[i]);
        print(strf("%3zu) ", i + 1) + term::heading(strf("%-14s", theme_list[i].c_str())) + term::accent("> prompt") + "  " +
              term::green("ok") + "  " + term::yellow("warning") + "  " + term::red("error") + "  " + term::dim("secondary") + "\n");
    }
    term::set_theme(in_force);
    std::string theme = cfg.theme;
    std::string answer = ask_until("Theme [" + theme + "]: ", [](const std::string& text) {
        return resolve_theme(text).empty() ? std::string("pick a number from the list, or a theme name") : std::string();
    }, &cancelled);
    if (cancelled) return stop();
    if (!answer.empty()) theme = resolve_theme(answer);
    term::set_theme(theme);  // the rest of the questions already look the way it was chosen
    bool thinking = live.thinking();
    {
        const auto reply = ask(std::string("Show the model's thinking while it works? [") + (thinking ? "Y/n" : "y/N") + "]: ", false, &cancelled);
        if (cancelled) return stop();
        if (reply) {
            if (const auto on = parse_switch(*reply)) thinking = *on;
        }
    }

    // 2. The provider, and signing in to it.
    print("\n" + term::heading("2/5  AI provider") + "\n");
    std::vector<ProviderStatus> statuses = provider_statuses(cfg.auth_path);
    const auto recommended = [](const std::string& name) {
        for (const char* r : {"github-copilot", "openai-codex", "anthropic", "openai", "gemini", "openrouter", "local"}) {
            if (name == r) return true;
        }
        return false;
    };
    for (size_t i = 0; i < statuses.size(); ++i) {
        const std::string& name = statuses[i].info->name;
        print(menu_line(i + 1, statuses[i], recommended(name), name == cfg.llm.provider) + "\n");
    }
    print(term::dim("github-copilot and openai-codex sign in with a code you enter in a browser, anthropic with a Claude Pro/Max browser login or a key; the others take an API key") + "\n");
    std::string provider = cfg.llm.provider;
    answer = ask_until("Provider (number or name) [" + provider + "]: ", [&](const std::string& text) {
        return resolve_provider(text, statuses) ? std::string() : std::string("pick a number from the list, or a provider name");
    }, &cancelled);
    if (cancelled) return stop();
    if (!answer.empty()) provider = resolve_provider(answer, statuses)->name;
    const ProviderInfo* info = find_provider(provider);
    if (!info) info = find_provider("local");
    provider = info->name;
    const auto status = std::find_if(statuses.begin(), statuses.end(), [&](const ProviderStatus& s) { return s.info == info; });
    if (info->auth == AuthKind::None) {
        print(term::dim(info->display + " runs on this device and needs no sign-in") + "\n");
    } else if (status != statuses.end() && status->auth != "none") {
        print(term::dim("already signed in to " + info->display + (status->auth == "env" ? " ($" + info->key_env + ")" : std::string())) + "\n");
    } else {
        const LoginOutcome login = run_login(cfg.auth_path, info->name, std::string(), std::string(), false);
        if (login.cancelled) {
            g_interrupted.store(false);  // only the sign-in was cancelled
            print(term::yellow("(sign-in cancelled)") + term::dim("  /login " + info->name + " signs in later") + "\n");
        } else if (!login.ok) {
            print(term::red("error: " + login.error) + term::dim("  /login " + info->name + " signs in later") + "\n");
        }
    }

    // 3. The model: what the provider offers, when it says.
    print("\n" + term::heading("3/5  Model") + "\n");
    Config chosen = cfg;  // what the chosen provider would be, for listing its models and resolving fallbacks
    select_provider(chosen, provider, std::string());
    const std::string default_model = chosen.llm.model;
    const std::string current_model = provider == cfg.llm.provider ? cfg.llm.model : default_model;
    print(term::dim("asking " + provider + " for its models...") + "\n");
    const agent::ModelList list = agent::fetch_provider_models(chosen.llm, &g_interrupted);
    if (list.error == "cancelled") return stop();
    std::vector<std::string> choices;
    if (list.ok) {
        choices = model_choices(list, default_model);
        for (size_t i = 0; i < choices.size(); ++i) {
            print(strf("%3zu) ", i + 1) + choices[i] + (choices[i] == default_model ? term::dim("  (default)") : std::string()) + "\n");
        }
        if (list.models.size() > choices.size()) {
            print(term::dim(strf("     and %zu more; /models lists them all", list.models.size() - choices.size())) + "\n");
        }
    } else {
        print(term::dim("could not list the models (" + preview(list.error, 120) + "); type a model id, or Enter") + "\n");
    }
    std::string model = current_model;
    {
        const auto reply = ask("Model (number or id) [" + (current_model.empty() ? std::string("provider default") : current_model) + "]: ",
                               false, &cancelled);
        if (cancelled) return stop();
        if (reply && !reply->empty()) {
            model = *reply;
            if (reply->find_first_not_of("0123456789") == std::string::npos) {
                const auto n = parse_int(*reply);
                if (n && *n >= 1 && static_cast<size_t>(*n) <= choices.size()) model = choices[static_cast<size_t>(*n - 1)];
            }
        }
    }
    if (model == default_model) model.clear();  // the provider's own default is not worth pinning in the file

    // 4. Fallback models.
    print("\n" + term::heading("4/5  Fallback model") + "\n");
    print(term::dim("Takes over automatically when the main model fails: rate limit, server error or no connection") + "\n");
    statuses = provider_statuses(cfg.auth_path);  // a sign-in just now counts
    std::vector<std::string> ready;
    for (const ProviderStatus& s : statuses) {
        if (s.info->name != provider && (s.stored || s.env_set || s.info->auth == AuthKind::None)) ready.push_back(s.info->name);
    }
    if (!ready.empty()) print("Ready to use: " + join(ready, ", ") + term::dim("  (or provider/model, such as openai/gpt-5-mini)") + "\n");
    std::vector<std::string> fallbacks = cfg.fallback_models;
    answer = ask_until("Fallback, comma separated, - for none [" + (fallbacks.empty() ? std::string("none") : join(fallbacks, ", ")) + "]: ",
                       [&](const std::string& text) {
                           if (clears_list(text)) return std::string();
                           for (const std::string& spec : split_specs(text)) {
                               bool usable = false;
                               const std::string target = fallback_target(chosen, spec, &usable);
                               if (!usable) return spec + ": " + target;
                           }
                           return std::string();
                       },
                       &cancelled);
    if (cancelled) return stop();
    if (!answer.empty()) fallbacks = clears_list(answer) ? std::vector<std::string>() : split_specs(answer);

    // 5. Approvals.
    print("\n" + term::heading("5/5  Tool approval") + "\n");
    print("  1) ask   confirm shell commands and file writes before they run\n");
    print("  2) auto  run them without asking\n");
    std::string approval = cfg.approval;
    answer = ask_until("Approval [" + approval + "]: ", [](const std::string& text) {
        return resolve_approval(text).empty() ? std::string("use 1, 2, ask, auto or deny") : std::string();
    }, &cancelled);
    if (cancelled) return stop();
    if (!answer.empty()) approval = resolve_approval(answer);

    // Save what was asked, and nothing else of what is in force.
    Config saved = cfg;
    saved.theme = theme;
    saved.show_thinking = thinking;
    saved.fallback_models = fallbacks;
    saved.approval = approval;
    saved.llm.provider = provider;
    saved.llm.model = model;
    saved.profile.clear();
    out.saved = save_config(saved, path, &out.error,
                            {"theme", "show_thinking", "fallback_models", "approval", "provider", "model", "profile"});

    // ...and put it in force now, saved or not.
    cfg.theme = theme;
    term::set_theme(theme);
    live.set_thinking(thinking);
    cfg.fallback_models = fallbacks;
    cfg.approval = approval;
    Config next = cfg;
    select_provider(next, provider, model);
    live.set_llm(next.llm);
    cfg.profile.clear();

    print("\n");
    print(out.saved ? term::green("Saved") + term::dim("  " + path) : term::red("Not saved: " + out.error)) ;
    print("\n");
    print(strf("  theme %s, thinking %s, model %s %s, fallback %s, approval %s\n", theme.c_str(), on_off(thinking).c_str(),
               next.llm.provider.c_str(), next.llm.model.empty() ? "(server default)" : next.llm.model.c_str(),
               fallbacks.empty() ? "none" : join(fallbacks, ", ").c_str(), approval.c_str()));
    return out;
}

// Where a skill or prompt template came from, for /skills and /prompts.
std::string source_label(bool global, const std::string& package) {
    if (!package.empty()) return "  (package " + package + ")";
    return global ? "  (global)" : "  (workspace)";
}

bool run_slash_command(const std::string& line, agent::Agent& ag, Env& env, TerminalObserver& obs, bool* quit) {
    const auto words = split_ws(line);
    const std::string cmd = words.empty() ? std::string() : to_lower(words[0]);
    auto arg = [&](size_t i) { return i < words.size() ? std::string(words[i]) : std::string(); };
    // Everything after the command word (a path may contain spaces).
    const size_t rest_at = line.find_first_of(" \t");
    const std::string rest = rest_at == std::string::npos ? std::string() : std::string(trim(line.substr(rest_at)));
    const std::string sessions_dir = agent::default_sessions_dir();
    if (cmd == "/quit" || cmd == "/exit" || cmd == "/q") {
        *quit = true;
    } else if (cmd == "/clear") {
        ag.clear();
        print(term::dim("conversation cleared (the previous one stays in /sessions)") + "\n");
    } else if (cmd == "/sessions") {
        print(agent::format_session_list(agent::list_sessions(sessions_dir, &env.workspace), ag.session_id()));
        print(term::dim("/resume <id> continues one; a unique start of the id is enough") + "\n");
    } else if (cmd == "/resume") {
        std::string err;
        if (rest.empty()) {
            print("usage: /resume <id>   (/sessions lists them)\n");
        } else if (auto path = agent::find_session(sessions_dir, rest, &err); path && ag.resume(*path, &err)) {
            print_resumed(ag);
        } else {
            print(term::red(err) + "\n");
        }
    } else if (cmd == "/save") {
        std::string err;
        if (rest.empty()) {
            print("usage: /save <path>   (writes the conversation as JSONL; /resume <path> loads it)\n");
        } else if (ag.save_transcript(user_path(rest), &err)) {
            print(term::dim("saved to " + user_path(rest)) + "\n");
        } else {
            print(term::red(err) + "\n");
        }
    } else if (cmd == "/export") {
        std::string err;
        if (rest.empty()) {
            print("usage: /export <path.md>\n");
        } else if (write_file_atomic(user_path(rest), ag.export_markdown(), &err, 0644)) {
            print(term::dim("exported to " + user_path(rest)) + "\n");
        } else {
            print(term::red(err) + "\n");
        }
    } else if (cmd == "/compact") {
        const agent::CompactionStats st = ag.compact_now();
        if (!st.changed()) {
            print(term::dim(strf("nothing to compact: %s chars in %zu messages", grouped(st.chars_before).c_str(),
                                 st.messages_before)) +
                  "\n");
        } else {
            print(strf("compacted: %s -> %s chars, %zu -> %zu messages", grouped(st.chars_before).c_str(),
                       grouped(st.chars_after).c_str(), st.messages_before, st.messages_after) +
                  term::dim(strf("  (%zu tool output(s) trimmed, %zu exchange(s) dropped)", st.tool_outputs_trimmed,
                                 st.exchanges_dropped)) +
                  "\n");
        }
    } else if (cmd == "/undo") {
        const agent::UndoResult r = ag.undo();
        if (!r.undone) {
            print(term::dim("nothing to undo") + "\n");
        } else {
            print("undid: " + preview(r.prompt, 80) + term::dim(strf("  (%zu message(s) removed)", r.messages)) + "\n");
        }
    } else if (cmd == "/thinking") {
        const std::string mode = to_lower(arg(1));
        if (mode == "on" || mode == "off") {
            obs.set_show_thinking(mode == "on");
        } else if (mode.empty()) {
            obs.set_show_thinking(!obs.show_thinking());
        } else {
            print("usage: /thinking [on|off]\n");
        }
        print(std::string("thinking: ") + (obs.show_thinking() ? "shown" : "hidden (a one-line summary stays)") + "\n");
    } else if (cmd == "/reasoning") {
        std::string level = to_lower(arg(1));
        LlmSettings llm = ag.config().llm;
        if (!level.empty()) {
            if (level == "off" || level == "default" || level == "none") level.clear();
            if (normalize_reasoning_effort(level)) {
                llm.reasoning_effort = level;
                ag.set_llm(llm);
            } else {
                print(term::red("use /reasoning low|medium|high|xhigh (off returns to the model's default)") + "\n");
            }
        }
        const std::string& now = ag.config().llm.reasoning_effort;
        print("reasoning effort: " + (now.empty() ? std::string("(model default)") : now) +
              (ag.config().llm.anthropic() ? term::dim("  (the anthropic provider ignores it)") : std::string()) + "\n");
    } else if (cmd == "/status") {
        print_status(ag, obs);
    } else if (cmd == "/probe") {
        print(tools::format_probe(tools::probe_device(env.shell, tools::ProbeOptions{true})));
    } else if (cmd == "/fps") {
        tools::FrameStatsOptions o;
        o.package = arg(1);
        o.wait_sec = parse_double(arg(2)).value_or(5);
        o.cancel = &g_interrupted;
        print(tools::format_frame_stats(tools::frame_stats(env.shell, o)));
    } else if (cmd == "/thermals") {
        tools::WatchOptions o;
        o.duration_sec = parse_double(arg(1)).value_or(10);
        o.cancel = &g_interrupted;
        print(tools::format_thermal_report(tools::thermal_watch(env.shell, o)));
    } else if (cmd == "/logcat") {
        tools::LogcatOptions o;
        o.package = arg(1);
        o.errors_only = true;
        print(tools::format_logcat(tools::logcat_inspect(env.shell, o)));
    } else if (cmd == "/model") {
        const std::string name = arg(1);
        if (!name.empty()) {
            // A profile, provider/model (the text before the first '/' is a provider), a provider alone, or a model of
            // the current provider.
            Config next = ag.config();
            std::string err;
            if (select_model(next, name, &err)) {
                ag.set_llm(next.llm);
                ag.mutable_config().profile = next.profile;
            } else {
                print(term::red(err) + "\n");
            }
        }
        const LlmSettings& llm = ag.config().llm;
        std::string profiles;
        for (const json::Member& m : ag.config().profiles.as_object()) profiles += " " + m.key;
        print(strf("provider %s, model %s, %s (tools: %s, reasoning: %s)\n", llm.provider.c_str(),
                   llm.model.empty() ? "(server default)" : llm.model.c_str(), llm.api_url.c_str(), llm.tool_mode.c_str(),
                   llm.reasoning_effort.empty() ? "model default" : llm.reasoning_effort.c_str()));
        warn_if_signed_out(ag.config().auth_path, llm);
        print(term::dim("/model <provider>/<model> switches both (/providers lists the providers, /models the models)" +
                        (profiles.empty() ? std::string() : "; profiles:" + profiles)) +
              "\n");
    } else if (cmd == "/providers") {
        print(providers_text(ag.config().auth_path, ag.config().llm.provider));
    } else if (cmd == "/models") {
        std::string err;
        auto llm = settings_for(ag.config(), arg(1), &err);
        if (!llm) {
            print(term::red(err) + "\n");
        } else {
            print(term::dim("asking " + llm->provider + " for its models...") + "\n");
            const agent::ModelList list = agent::fetch_provider_models(*llm, &g_interrupted);
            if (!list.ok) {
                print(term::red("error: " + list.error) + "\n");
            } else {
                print(models_text(list, llm->provider == ag.config().llm.provider ? ag.config().llm.model : std::string()));
                print(term::dim(strf("%zu model(s); /model %s/<id> switches", list.models.size(), llm->provider.c_str())) + "\n");
            }
        }
    } else if (cmd == "/login") {
        const LoginOutcome r = run_login(ag.config().auth_path, arg(1), std::string(), std::string());
        if (r.cancelled) {
            print(term::yellow("(cancelled)") + "\n");
        } else if (!r.ok) {
            print(term::red("error: " + r.error) + "\n");
        } else {
            bool cancelled = false;
            auto answer = ask("Switch to " + r.provider + " now? [Y/n] ", false, &cancelled);
            if (!cancelled && answer && (answer->empty() || to_lower(*answer) == "y" || to_lower(*answer) == "yes")) {
                Config next = ag.config();
                std::string err;
                if (select_model(next, r.provider, &err)) {
                    ag.set_llm(next.llm);
                    ag.mutable_config().profile = next.profile;
                    print("provider " + next.llm.provider + ", model " +
                          (next.llm.model.empty() ? std::string("(server default)") : next.llm.model) + "\n");
                } else {
                    print(term::red(err) + "\n");
                }
            }
        }
    } else if (cmd == "/logout") {
        std::string provider, err;
        bool cancelled = false;
        if (run_logout(ag.config().auth_path, arg(1), &provider, &err, &cancelled)) {
            print("signed out of " + provider + term::dim("  (removed from " + ag.config().auth_path + ")") + "\n");
            const ProviderInfo* info = find_provider(provider);
            if (info && !info->key_env.empty() && !sledge::env(info->key_env.c_str()).empty()) {
                print(term::yellow("$" + info->key_env + " is still set and keeps working") + "\n");
            }
            if (provider == ag.config().llm.provider) print(term::dim("this conversation's provider has no login now: /model switches") + "\n");
        } else if (cancelled) {
            print(term::yellow("(cancelled)") + "\n");
        } else {
            print(term::red(err) + "\n");
        }
    } else if (cmd == "/lessons") {
        print(tools::format_lessons_text(tools::list_lessons(env.workspace, home_dir(), arg(1), 50)));
        print(term::dim("the agent saves lessons with save_lesson; /reflect asks it to review this session") + "\n");
    } else if (cmd == "/approve" || cmd == "/approval") {
        const std::string mode = to_lower(arg(1));
        if (mode == "ask" || mode == "auto" || mode == "deny") ag.mutable_config().approval = mode;
        print("approval: " + ag.config().approval + "\n");
    } else if (cmd == "/branch" || cmd == "/fork") {
        const agent::BranchArgs args = agent::parse_branch_args(rest);
        if (!args.error.empty()) {
            print(term::red(args.error) + "\n");
        } else {
            const agent::BranchResult b = ag.branch(args.label, args.turn);
            if (!b.ok) {
                print(term::red(b.error) + "\n");
            } else {
                print(term::heading("branched ") + b.session_id +
                      strf(" from %s at turn %d of %d", b.parent_id.c_str(), b.branch_point, b.parent_turns) +
                      (b.label.empty() ? std::string() : "  [" + b.label + "]") + "\n");
                print(term::dim(strf("%zu message(s) copied. You are on the branch now; /tree shows the branches and "
                                     "/resume %s returns to the parent.",
                                     b.messages, b.parent_id.c_str())) +
                      "\n");
            }
        }
    } else if (cmd == "/tree") {
        if (!ag.sessions_enabled()) {
            print(term::dim("sessions are not being saved (--no-session or save_sessions: false), so there is nothing to branch") +
                  "\n");
        } else {
            const std::string tree =
                agent::format_session_tree(agent::list_sessions(sessions_dir, &env.workspace), ag.session_id());
            if (tree.empty()) {
                print(term::dim("nothing to show yet: /tree draws a conversation and its branches once it has a saved turn") +
                      "\n");
            } else {
                print(tree);
                const bool alone = std::count(tree.begin(), tree.end(), '\n') == 1;
                print(term::dim(alone ? "no branches yet: /branch [label] [turn] forks this conversation"
                                      : "* is where you are; /resume <id> switches to any of them, /branch [label] [turn] forks again") +
                      "\n");
            }
        }
    } else if (cmd == "/extensions") {
        const std::vector<tools::ExtensionInfo>& extensions = env.registry.extensions();
        if (extensions.empty()) {
            print(term::dim("no extensions: add <workspace>/.sledge/extensions/<name>/extension.json or "
                            "~/.sledge/extensions/<name>/extension.json (see the README)") +
                  "\n");
        }
        for (const tools::ExtensionInfo& e : extensions) {
            print(term::heading(strf("%-20s", e.name.c_str())) + " " + e.description + term::dim("  (" + e.source + ")") + "\n");
            if (!e.tools.empty()) {
                std::vector<std::string> shown;
                for (const std::string& name : e.tools) {
                    const tools::ToolSpec* spec = env.registry.find(name);
                    shown.push_back(spec && spec->approval ? name + " (asks first)" : name);
                }
                print("    tools: " + join(shown, ", ") + "\n");
            }
            if (!e.hooks.empty()) print("    hooks: " + join(e.hooks, ", ") + "\n");
        }
        for (const std::string& w : env.extension_warnings) print(term::yellow("warning: " + w) + "\n");
    } else if (cmd == "/packages") {
        const std::vector<tools::Package> packages = tools::list_packages(home_dir(), &env.workspace);
        print(tools::format_package_list(packages));
        if (packages.empty()) {
            print(term::dim("sledge pkg install <dir-or-git-url> adds one (skills/, prompts/ and extensions/)") + "\n");
        }
    } else if (cmd == "/tools") {
        print_tool_list(env.registry);
    } else if (cmd == "/skills") {
        const std::vector<tools::Skill> skills = tools::discover_skills(env.workspace.root(), home_dir(), &env.workspace);
        if (skills.empty()) {
            print(term::dim("no skills: add ~/.sledge/skills/<name>/SKILL.md or <workspace>/.sledge/skills/<name>/SKILL.md "
                            "with `name:` and `description:` frontmatter, or install a package (sledge pkg install)") + "\n");
        }
        for (const tools::Skill& sk : skills) {
            print(term::heading(strf("%-20s", sk.name.c_str())) + " " + sk.description +
                  term::dim(source_label(sk.global, sk.package)) + "\n");
        }
    } else if (cmd == "/prompts") {
        const std::vector<tools::PromptTemplate> prompts =
            tools::discover_prompts(env.workspace.root(), home_dir(), &env.workspace);
        if (prompts.empty()) {
            print(term::dim("no prompt templates: add ~/.sledge/prompts/<name>.md or <workspace>/.sledge/prompts/<name>.md, "
                            "or install a package (sledge pkg install)") + "\n");
        }
        for (const tools::PromptTemplate& t : prompts) {
            print(term::heading(strf("/%-19s", t.name.c_str())) + " " + t.description +
                  term::dim(source_label(t.global, t.package)) + "\n");
        }
    } else if (cmd == "/setup") {
        Live live{ag.mutable_config(), &ag, &obs};
        const SetupOutcome r = run_setup(live);
        if (r.cancelled) {
            print(term::yellow("(setup cancelled; nothing was saved)") + "\n");
        } else if (!r.saved) {
            print(term::red("error: the settings are in force for this session but were not saved: " + r.error) + "\n");
        }
    } else if (cmd == "/settings" || cmd == "/fallback") {
        Live live{ag.mutable_config(), &ag, &obs};
        std::vector<std::string> args;
        for (size_t i = 1; i < words.size(); ++i) args.emplace_back(words[i]);
        std::string err;
        if (!(cmd == "/settings" ? run_settings(live, args, &err) : run_fallback(live, args, &err))) {
            print(term::red("error: " + err) + "\n");
        }
    } else if (cmd == "/help" || cmd == "/?") {
        print("/status                model, session, context use, turns and tool calls\n"
              "/sessions              list saved conversations\n"
              "/resume <id>           continue a saved conversation (unique id prefix or file path)\n"
              "/save <path>           write the conversation as JSONL\n"
              "/export <path.md>      write a Markdown transcript\n"
              "/compact               shrink the context now (trims old tool output, drops old exchanges)\n"
              "/undo                  remove the last prompt and everything after it\n"
              "/branch [label] [turn] fork the conversation into a new session (/fork too); turn = turns to keep\n"
              "/tree                  the branches of this conversation, * marks the active session\n"
              "/thinking [on|off]     show or fold the model's reasoning\n"
              "/reasoning [level]     low|medium|high|xhigh (off: the model's default)\n"
              "/probe                 device inventory\n"
              "/fps [pkg] [sec]       frame pacing of an app (default: foreground, 5 s)\n"
              "/thermals [sec]        temperatures and throttling\n"
              "/logcat [pkg]          errors, crashes and graphics problems\n"
              "/model [spec]          show or switch the model: a name, a profile, or <provider>/<model>\n"
              "/models [provider]     ask the provider which models it offers\n"
              "/providers             the 18 built-in providers with auth status and endpoint\n"
              "/login [provider]      sign in (GitHub Copilot or OpenAI Codex in the browser, or an API key); no name shows a menu\n"
              "/logout [provider]     forget a saved login\n"
              "/lessons [scope]       lessons the agent saved (workspace, global or all)\n"
              "/reflect [focus]       ask the agent to review this session and save lessons and skills\n"
              "/approve ask|auto|deny approval for shell commands and file writes\n"
              "/setup                 guided setup: theme, sign-in, model, fallback model, approvals (saved to config.json)\n"
              "/settings [name value] show the settings, or change one and save it: theme, thinking, reasoning, approval,\n"
              "                       fallback, sessions, budget, max_turns, stream\n"
              "/fallback [add|clear]  models that take over when the main one fails; add <provider/model> appends one\n"
              "/tools                 list agent tools\n"
              "/skills                list skills (the model loads them with read_skill)\n"
              "/extensions            list executable extensions with their tools and hooks\n"
              "/packages              list installed packages (sledge pkg manages them)\n"
              "/prompts               list prompt templates\n"
              "/prompt <name> [args]  run a prompt template (or just /<name> [args])\n"
              "/clear                 start a new conversation (the old one stays saved)\n"
              "/quit                  exit (Ctrl+D also works)\n"
              "Ctrl+C stops the current answer.\n");
    } else {
        return false;
    }
    return true;
}

// `/prompt <name> [args]` or `/<name> [args]` with the name of a prompt template: the user message the template
// expands to. Empty `message` and `error` when `text` is neither. `explicit_command` is true for /prompt.
std::string expand_template_command(const std::string& text, const Env& env, bool explicit_command, std::string* error) {
    const size_t split_at = text.find_first_of(" \t");
    std::string name = text.substr(1, split_at == std::string::npos ? std::string::npos : split_at - 1);
    std::string args = split_at == std::string::npos ? std::string() : std::string(trim(text.substr(split_at)));
    if (explicit_command) {
        const size_t name_end = args.find_first_of(" \t");
        name = args.substr(0, name_end);
        args = name_end == std::string::npos ? std::string() : std::string(trim(args.substr(name_end)));
        if (name.empty()) {
            *error = "usage: /prompt <name> [args]   (/prompts lists them)";
            return {};
        }
    }
    const std::string wanted = to_lower(name);
    for (const tools::PromptTemplate& t : tools::discover_prompts(env.workspace.root(), home_dir(), &env.workspace)) {
        if (to_lower(t.name) == wanted) return tools::expand_prompt_template(t, args);
    }
    if (explicit_command) *error = "no prompt template '" + name + "' (/prompts lists them)";
    return {};
}

int cmd_chat(const Cli& cli, Env& env) {
    const std::string session_arg = cli.get("session");
    if (cli.has("continue") && !session_arg.empty()) {
        eprint("--continue and --session cannot be combined\n");
        return 2;
    }
    if (cli.has("no-session") && (cli.has("continue") || !session_arg.empty())) {
        eprint("--no-session cannot be combined with --continue or --session\n");
        return 2;
    }
    agent::Agent ag(env.cfg, env.registry, env.shell, env.workspace);
    ag.enable_sessions(env.sessions_dir);
    TerminalObserver obs(true, env.cfg.show_thinking);
    const LlmSettings& llm = env.cfg.llm;
    print(term::heading("Sledge " SLEDGE_VERSION) + term::dim("  " + tools::device_summary(env.shell)) + "\n");
    print(term::dim(strf("model: %s %s  |  device commands: %s  |  /help for commands", llm.provider.c_str(),
                         llm.model.empty() ? llm.api_url.c_str() : llm.model.c_str(), privilege_name(env.shell.mode()))) +
          "\n");

    const std::string sessions_dir = agent::default_sessions_dir();
    std::string resume_path;
    if (!session_arg.empty()) {
        std::string err;
        auto path = agent::find_session(sessions_dir, session_arg, &err);
        if (!path) {
            eprint(term::red("error: ") + err + "\n");
            return 2;
        }
        resume_path = *path;
    } else if (cli.has("continue")) {
        bool other_workspace = false;
        const auto latest =
            agent::latest_session(agent::list_sessions(sessions_dir, &env.workspace), env.workspace.root(), &other_workspace);
        if (!latest) {
            print(term::dim("no saved sessions yet; starting a new one") + "\n");
        } else {
            resume_path = latest->path;
            if (other_workspace) {
                print(term::yellow("no session for this workspace; continuing the newest one, started in " +
                                   latest->workspace) +
                      "\n");
            }
        }
    }
    if (!resume_path.empty()) {
        std::string err;
        if (!ag.resume(resume_path, &err)) {
            eprint(term::red("error: ") + err + "\n");
            return 1;
        }
        print_resumed(ag);
    } else if (ag.sessions_enabled()) {
        print(term::dim("session " + ag.session_id() + " (saved as you go; sledge chat --continue resumes it)") + "\n");
    }
    const std::string context_files = context_files_text(ag.project_context());
    if (!context_files.empty()) print(term::dim("project instructions: " + context_files) + "\n");
    if (!ag.skills().empty()) print(term::dim(strf("%zu skill(s) available (/skills)", ag.skills().size())) + "\n");
    if (!env.registry.extensions().empty()) {
        print(term::dim(strf("%zu extension(s) loaded (/extensions)", env.registry.extensions().size())) + "\n");
    }

    int64_t last_interrupt = 0;
    while (true) {
        print(term::accent("> "));
        g_interrupted.store(false);
        bool interrupted = false;
        auto line = term::read_line(STDIN_FILENO, &interrupted);
        if (interrupted) {
            const int64_t now = monotonic_ms();
            print("\n");
            if (now - last_interrupt < 1500) break;
            last_interrupt = now;
            print(term::dim("(Ctrl+C again or /quit to exit)") + "\n");
            continue;
        }
        if (!line) {
            print("\n");
            break;
        }
        const std::string text(trim(*line));
        if (text.empty()) continue;
        std::string message = text;
        if (text[0] == '/') {
            const auto words = split_ws(text);
            if (to_lower(words[0]) == "/reflect") {
                // Not a prompt template: the agent reviews the session and saves what is reusable.
                if (ag.stats().turns == 0) {
                    print(term::dim("nothing to reflect on yet: work on something first") + "\n");
                    continue;
                }
                const size_t focus_at = text.find_first_of(" \t");
                message = tools::reflection_prompt(focus_at == std::string::npos ? std::string() : text.substr(focus_at));
                print(term::dim("reflecting on this session (it may call save_lesson and manage_skill)") + "\n");
            } else {
                std::string expand_error;
                std::string expanded;
                if (to_lower(words[0]) == "/prompt") {
                    expanded = expand_template_command(text, env, true, &expand_error);
                } else {
                    bool quit = false;
                    if (run_slash_command(text, ag, env, obs, &quit)) {
                        if (quit) break;
                        continue;
                    }
                    expanded = expand_template_command(text, env, false, &expand_error);
                    if (expanded.empty()) expand_error = "unknown command; /help lists them";
                }
                if (expanded.empty()) {
                    print(term::yellow(expand_error) + "\n");
                    continue;
                }
                print(term::dim("prompt template: " + preview(expanded, 100)) + "\n");
                message = std::move(expanded);
            }
        }
        const int64_t start = monotonic_ms();
        agent::RunResult r = ag.run(message, obs, &g_interrupted);
        obs.finish_line();
        if (!r.error.empty()) {
            print(term::red("error: ") + r.error + term::dim("  (/undo removes the prompt so you can retry)") + "\n");
        } else if (r.cancelled) {
            print(term::yellow("(stopped)") + "\n");
        }
        print(term::dim(strf("[%.1fs, %d turn(s), %d tool call(s)]", static_cast<double>(monotonic_ms() - start) / 1000.0,
                             r.turns, r.tool_calls)) +
              "\n");
    }
    return 0;
}

int cmd_sessions(const Cli& cli, Env& env) {
    const std::string dir = agent::default_sessions_dir();
    const std::vector<agent::SessionSummary> sessions = agent::list_sessions(dir, &env.workspace);
    if (cli.has("json")) {
        json::Value list = json::Value::array();
        for (const agent::SessionSummary& s : sessions) list.push_back(agent::session_json(s));
        print(json::obj({{"dir", dir}, {"sessions", std::move(list)}}).dump(2) + "\n");
        return 0;
    }
    print(agent::format_session_list(sessions, ""));
    if (!sessions.empty()) print(term::dim("directory: " + dir + "  |  sledge chat --continue or --session <id> resumes one") + "\n");
    return 0;
}

int cmd_pkg(const Cli& cli, Env& env) {
    const std::string sub = cli.pos.empty() ? std::string() : cli.pos[0];
    const std::string home = home_dir();
    if (sub == "list" && cli.pos.size() == 1) {
        const std::vector<tools::Package> packages = tools::list_packages(home, &env.workspace);
        if (cli.has("json")) {
            json::Value list = json::Value::array();
            for (const tools::Package& p : packages) list.push_back(tools::package_json(p));
            print(json::obj({{"dir", tools::packages_dir(home)}, {"packages", std::move(list)}}).dump(2) + "\n");
            return 0;
        }
        print(tools::format_package_list(packages));
        if (!packages.empty()) print(term::dim("directory: " + tools::packages_dir(home)) + "\n");
        return 0;
    }
    if (sub == "install" && cli.pos.size() == 2) {
        tools::InstallOptions options;
        options.name = cli.get("name");
        options.force = cli.has("force");
        options.cancel = &g_interrupted;
        const tools::PackageInstall r = tools::install_package(home, cli.pos[1], options, &env.workspace);
        if (!r.ok) {
            eprint(term::red("error: ") + r.error + "\n");
            return 1;
        }
        print(term::heading(r.replaced ? "replaced " : "installed ") + r.package.name + term::dim("  " + r.package.dir) + "\n");
        print("  provides: " + tools::describe_package_contents(r.package) + "\n");
        for (const std::string& s : r.skipped) eprint(term::yellow("  skipped " + s) + "\n");
        if (!r.package.extensions.empty()) {
            eprint(term::dim("  extensions are programs that run with your privileges; read them before you rely on them") + "\n");
        }
        return 0;
    }
    if (sub == "remove" && cli.pos.size() == 2) {
        std::string err;
        if (!tools::remove_package(home, cli.pos[1], &err)) {
            eprint(term::red("error: ") + err + "\n");
            return 1;
        }
        print("removed " + cli.pos[1] + "\n");
        return 0;
    }
    eprint("usage: sledge pkg list [--json]\n"
           "       sledge pkg install <dir-or-git-url> [--name NAME] [--force]\n"
           "       sledge pkg remove <name>\n");
    return 2;
}

int cmd_login(const Cli& cli, Env& env) {
    if (cli.pos.size() > 1) {
        eprint("usage: sledge login [provider] [--api-url URL] [--model NAME]\n");
        return 2;
    }
    // `sledge --provider openai login` works too.
    const std::string requested = cli.pos.empty() ? cli.get("provider") : cli.pos[0];
    const LoginOutcome r = run_login(env.cfg.auth_path, requested, cli.get("api-url"), cli.get("model"));
    if (r.cancelled) {
        eprint(term::yellow("cancelled") + "\n");
        return g_interrupted.load() ? 130 : 1;
    }
    if (!r.ok) {
        eprint(term::red("error: ") + r.error + "\n");
        return 1;
    }
    const ProviderInfo* info = find_provider(r.provider);
    print(term::dim("use it:  sledge --provider " + r.provider + " chat    (or /model " + r.provider + " inside sledge chat)") + "\n");
    if (info && info->auth != AuthKind::None) {
        print(term::dim("models:  sledge models " + r.provider + "    |  sign out:  sledge logout " + r.provider) + "\n");
    }
    return 0;
}

int cmd_logout(const Cli& cli, Env& env) {
    if (cli.pos.size() > 1) {
        eprint("usage: sledge logout [provider]\n");
        return 2;
    }
    std::string provider, err;
    bool cancelled = false;
    if (!run_logout(env.cfg.auth_path, cli.pos.empty() ? cli.get("provider") : cli.pos[0], &provider, &err, &cancelled)) {
        if (cancelled) {
            eprint(term::yellow("cancelled") + "\n");
            return g_interrupted.load() ? 130 : 1;
        }
        eprint(term::red("error: ") + err + "\n");
        return 1;
    }
    print("signed out of " + provider + term::dim("  (removed from " + env.cfg.auth_path + ")") + "\n");
    const ProviderInfo* info = find_provider(provider);
    if (info && !info->key_env.empty() && !sledge::env(info->key_env.c_str()).empty()) {
        print(term::yellow("$" + info->key_env + " is still set and keeps working") + "\n");
    }
    return 0;
}

int cmd_providers(const Cli& cli, Env& env) {
    if (!cli.pos.empty()) {
        eprint("usage: sledge providers [--json]\n");
        return 2;
    }
    if (cli.has("json")) {
        print(providers_json(env.cfg.auth_path, env.cfg.llm.provider).dump(2) + "\n");
    } else {
        print(providers_text(env.cfg.auth_path, env.cfg.llm.provider));
    }
    return 0;
}

int cmd_models(const Cli& cli, Env& env) {
    if (cli.pos.size() > 1) {
        eprint("usage: sledge models [provider] [--json]\n");
        return 2;
    }
    std::string err;
    auto llm = settings_for(env.cfg, cli.pos.empty() ? cli.get("provider") : cli.pos[0], &err);
    if (!llm) {
        eprint(term::red("error: ") + err + "\n");
        return 2;
    }
    const agent::ModelList list = agent::fetch_provider_models(*llm, &g_interrupted);
    if (!list.ok) {
        eprint(term::red("error: ") + list.error + "\n");
        return list.error == "cancelled" ? 130 : 1;
    }
    if (cli.has("json")) {
        print(models_json(*llm, list).dump(2) + "\n");
        return 0;
    }
    print(models_text(list, std::string()));
    eprint(term::dim(strf("%s: %zu model(s) from %s", llm->provider.c_str(), list.models.size(), list.url.c_str())) + "\n");
    return 0;
}

int cmd_rpc(const Cli&, Env& env) {
    server::RpcOptions o;
    o.sessions_dir = env.sessions_dir;
    return server::run_rpc(env.cfg, env.shell, env.registry, env.workspace, o, STDIN_FILENO, STDOUT_FILENO, g_interrupted);
}

int cmd_serve(const Cli& cli, Env& env) {
    server::WebOptions o;
    o.host = cli.get("host", "127.0.0.1");
    o.port = static_cast<int>(cli.number("port").value_or(8787));
    o.token = cli.get("token");
    o.require_token = !cli.has("no-token");
    o.open_browser = cli.has("open");
    o.display = static_cast<int>(cli.number("display").value_or(-1));
    o.sessions_dir = env.sessions_dir;
    return server::run_web_ui(env.cfg, env.shell, env.registry, env.workspace, o, g_interrupted);
}

int cmd_tools(const Cli& cli, Env& env) {
    if (cli.has("json")) {
        print(env.registry.openai_tools().dump(2) + "\n");
    } else {
        print_tool_list(env.registry);
    }
    return 0;
}

int cmd_tool(const Cli& cli, Env& env) {
    if (cli.pos.empty()) {
        eprint("usage: sledge tool <name> ['{\"arg\": \"value\"}']\n");
        return 2;
    }
    json::Value args = json::Value::object();
    if (cli.pos.size() > 1) {
        json::ParseError err;
        auto parsed = json::parse(cli.pos[1], &err);
        if (!parsed || !parsed->is_object()) {
            eprint("arguments must be a JSON object: " + (parsed ? std::string("got another type") : err.to_string()) + "\n");
            return 2;
        }
        args = *parsed;
    }
    const std::string action = env.registry.approval_reason(cli.pos[0], args);
    if (!action.empty() && env.cfg.approval != "auto") {
        TerminalObserver obs;
        agent::ToolCall call;
        call.name = cli.pos[0];
        if (env.cfg.approval == "deny" || !obs.approve(call, action)) {
            eprint("not approved\n");
            return 1;
        }
    }
    tools::ToolEnv tenv{env.shell, env.workspace, &g_interrupted};
    tools::ToolResult r = env.registry.call(cli.pos[0], args, tenv);
    print(r.data.dump(2) + "\n");
    eprint(term::dim(r.summary) + "\n");
    return r.ok ? 0 : 1;
}

int cmd_config(const Cli& cli, Env& env) {
    const std::string sub = cli.pos.empty() ? "show" : cli.pos[0];
    const std::string path = config_file_path(env.cfg);
    if (sub == "path") {
        print(path + "\n");
        return 0;
    }
    if (sub == "init") {
        if (path_exists(path) && !cli.has("force")) {
            eprint(path + " already exists (use --force to overwrite)\n");
            return 1;
        }
        std::string err;
        if (!write_file_atomic(path, config_template(), &err, 0600)) {
            eprint("cannot write " + path + ": " + err + "\n");
            return 1;
        }
        print("wrote " + path + "\n");
        return 0;
    }
    if (sub == "show") {
        print(config_json(env.cfg, true).dump(2) + "\n");
        return 0;
    }
    eprint("usage: sledge config [show|init|path]\n");
    return 2;
}

int cmd_setup(const Cli& cli, Env& env) {
    if (!cli.pos.empty()) {
        eprint("usage: sledge setup\n");
        return 2;
    }
    Live live{env.cfg};
    const SetupOutcome r = run_setup(live);
    if (r.cancelled) {
        eprint(term::yellow("cancelled; nothing was saved") + "\n");
        return g_interrupted.load() ? 130 : 1;
    }
    if (!r.saved) {
        eprint(term::red("error: ") + "the settings could not be saved: " + r.error + "\n");
        return 1;
    }
    print(term::dim("`sledge` starts the chat; `sledge settings` changes a setting later, `sledge setup` runs this again") + "\n");
    return 0;
}

int cmd_settings(const Cli& cli, Env& env) {
    Live live{env.cfg};
    std::string err;
    if (!run_settings(live, cli.pos, &err)) {
        eprint(term::red("error: ") + err + "\n");
        return 1;
    }
    return 0;
}

std::string self_executable_path(const char* argv0) {
#if defined(__APPLE__)
    uint32_t sz = 0;
    ::_NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (::_NSGetExecutablePath(buf.data(), &sz) == 0) {
            char real[4096];
            if (::realpath(buf.c_str(), real)) return std::string(real);
            return std::string(buf.c_str());
        }
    }
#else
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::string(buf);
    }
#endif
    if (argv0 && *argv0) {
        char real[4096];
        if (::realpath(argv0, real)) return std::string(real);
        return std::string(argv0);
    }
    return {};
}

std::string release_target_name() {
    const std::string os = std::string(platform_name()) == "macos" ? "darwin" : std::string(platform_name());
    return os + "-" + arch_name();
}

int cmd_update(const Cli& cli, const char* argv0) {
    const std::string target = release_target_name();
    const std::string api_base = env("SLEDGE_UPDATE_API");
    const std::string release_api =
        api_base.empty() ? "https://api.github.com/repos/yassinsolim/sledge/releases/latest" : api_base;

    http::RequestOptions ro;
    ro.connect_timeout_ms = 10000;
    ro.idle_timeout_ms = 20000;
    ro.cancel = &g_interrupted;
    const http::Response meta =
        http::request("GET", release_api, {{"Accept", "application/vnd.github+json"}, {"User-Agent", "sledge-updater"}}, {}, ro);
    if (!meta.ok()) {
        eprint(term::red("error: ") + "could not check latest release: " +
               (meta.error.empty() ? strf("HTTP %d", meta.status) : meta.error) + "\n");
        return 1;
    }
    const auto parsed = json::parse(meta.body);
    if (!parsed || !parsed->is_object()) {
        eprint(term::red("error: ") + "unexpected release metadata\n");
        return 1;
    }
    const std::string tag = parsed->get("tag_name").as_string();
    std::string latest = tag;
    if (!latest.empty() && (latest[0] == 'v' || latest[0] == 'V')) latest.erase(0, 1);
    if (latest.empty()) {
        eprint(term::red("error: ") + "release metadata has no tag_name\n");
        return 1;
    }

    const std::string asset_name = "sledge-" + target;
    std::string download_url;
    for (const json::Value& a : parsed->get("assets").as_array()) {
        if (a.get("name").as_string() == asset_name && a.get("browser_download_url").is_string()) {
            download_url = a.get("browser_download_url").as_string();
            break;
        }
    }
    if (download_url.empty()) {
        download_url = "https://github.com/yassinsolim/sledge/releases/download/" + tag + "/" + asset_name;
    }

    auto parse_semver = [](std::string_view s, int out[3]) -> bool {
        if (!s.empty() && (s[0] == 'v' || s[0] == 'V')) s.remove_prefix(1);
        const size_t dash = s.find_first_of("-+");
        if (dash != std::string_view::npos) s = s.substr(0, dash);
        int parts = 0;
        size_t pos = 0;
        while (pos <= s.size() && parts < 3) {
            const size_t dot = s.find('.', pos);
            const std::string_view seg = dot == std::string_view::npos ? s.substr(pos) : s.substr(pos, dot - pos);
            if (seg.empty()) return false;
            int val = 0;
            for (char ch : seg) {
                if (ch < '0' || ch > '9') return false;
                val = val * 10 + (ch - '0');
            }
            out[parts++] = val;
            if (dot == std::string_view::npos) break;
            pos = dot + 1;
        }
        while (parts < 3) out[parts++] = 0;
        return true;
    };
    int cur_v[3] = {0, 0, 0}, lat_v[3] = {0, 0, 0};
    const bool parsed_ok = parse_semver(SLEDGE_VERSION, cur_v) && parse_semver(latest, lat_v);
    int cmp = 0;  // >0: latest is newer, 0: equal, <0: latest is older (downgrade)
    if (parsed_ok) {
        for (int i = 0; i < 3 && cmp == 0; ++i) cmp = (lat_v[i] > cur_v[i]) ? 1 : (lat_v[i] < cur_v[i] ? -1 : 0);
    } else if (latest != SLEDGE_VERSION) {
        cmp = 1;
    }

    if (cmp < 0) {
        print(term::green("up to date: ") + "installed sledge " + SLEDGE_VERSION + " is newer than latest release " + latest +
              " (refusing downgrade)\n");
        return 0;
    }
    if (cli.has("check")) {
        if (cmp == 0) {
            print(term::green("up to date: ") + "sledge " + SLEDGE_VERSION + " (" + target + ")\n");
        } else {
            print(term::yellow("update available: ") + SLEDGE_VERSION + " -> " + latest + " (" + tag + ")\n");
            print(term::dim("run `sledge update` to install it") + "\n");
        }
        return 0;
    }
    if (cmp == 0 && !cli.has("force")) {
        print(term::green("already up to date: ") + "sledge " + SLEDGE_VERSION + " (" + target + ")\n");
        print(term::dim("pass --force to re-download " + tag) + "\n");
        return 0;
    }

    const std::string exe_path = self_executable_path(argv0);
    if (exe_path.empty()) {
        eprint(term::red("error: ") + "could not locate the running sledge binary\n");
        return 1;
    }
    const std::string tmp_path = exe_path + ".update." + std::to_string(::getpid());

    print("Downloading " + asset_name + " (" + tag + ")...\n");
    proc::Options po;
    po.timeout_ms = 120000;
    po.cancel = &g_interrupted;
    const proc::Result dl = proc::run({"curl", "-fsSL", "--retry", "2", "-o", tmp_path, download_url}, po);
    if (!dl.ok()) {
        ::unlink(tmp_path.c_str());
        eprint(term::red("error: ") + "download failed (" + dl.describe() + "): " + std::string(trim(dl.err)) + "\n");
        return 1;
    }
    if (::chmod(tmp_path.c_str(), 0755) != 0) {
        ::unlink(tmp_path.c_str());
        eprint(term::red("error: ") + "chmod failed: " + std::strerror(errno) + "\n");
        return 1;
    }

    // Smoke-check the downloaded binary before replacing the running one.
    proc::Options vo;
    vo.timeout_ms = 10000;
    const proc::Result chk = proc::run({tmp_path, "--version"}, vo);
    if (!chk.ok() || chk.out.rfind("sledge ", 0) != 0) {
        ::unlink(tmp_path.c_str());
        eprint(term::red("error: ") + "downloaded binary failed verification (" + chk.describe() + ")\n");
        return 1;
    }
    if (::rename(tmp_path.c_str(), exe_path.c_str()) != 0) {
        const int e = errno;
        ::unlink(tmp_path.c_str());
        eprint(term::red("error: ") + "cannot replace " + exe_path + ": " + std::strerror(e) + "\n");
        return 1;
    }
    print(term::green("Updated ") + exe_path + "\n  " + std::string(trim(chk.out)) + "\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    proc::ignore_sigpipe();
    if (argc >= 2 && std::strcmp(argv[1], "__gpu-probe") == 0) return tools::run_gpu_probe_child();

    Cli cli = parse_cli(argc, argv, term::stdin_is_tty());
    term::init(cli.has("no-color"));
    if (!cli.error.empty()) {
        eprint(term::red("error: ") + cli.error + "\n");
        return 2;
    }
    if (cli.command == "help" || cli.has("help")) {
        print(kUsage);
        return 0;
    }
    if (cli.command == "version") {
        print(strf("sledge %s (%s %s)\n", SLEDGE_VERSION, platform_name(), arch_name()));
        return 0;
    }

    ConfigOverrides ov;
    ov.config_path = cli.get("config");
    ov.profile = cli.get("profile");
    ov.provider = cli.get("provider");
    ov.api_url = cli.get("api-url");
    ov.model = cli.get("model");
    ov.privilege = cli.get("privilege");
    ov.workspace = cli.get("workspace");
    ov.approval = cli.has("yes") ? std::string("auto") : cli.get("approval");
    ov.tool_mode = cli.get("tool-mode");
    ov.reasoning_effort = cli.get("reasoning-effort");
    ov.auth_path = default_auth_path();
    if (!normalize_reasoning_effort(ov.reasoning_effort)) {
        eprint(term::red("error: ") + "unknown --reasoning-effort '" + ov.reasoning_effort +
               "' (use low, medium, high or xhigh)\n");
        return 2;
    }
    Config cfg = load_config(ov);
    term::set_theme(cfg.theme);
    if (!cli.get("adb-serial").empty()) cfg.shell.adb_serial = cli.get("adb-serial");
    if (cli.has("unrestricted")) cfg.unrestricted_fs = true;
    for (const std::string& w : cfg.warnings) eprint(term::yellow("warning: ") + w + "\n");

    const std::set<std::string> cancellable = {"fps",   "thermals", "trace", "ask",   "chat",   "serve", "tool",
                                               "rpc",   "pkg",      "login", "models", "setup", "settings", "update"};
    if (cancellable.count(cli.command)) install_interrupt_handler();

    // The agent's file tools never see Sledge's own config or its credentials file: they hold API keys and tokens.
    Env env{cfg, DeviceShell(cfg.shell),
            tools::Workspace(cfg.workspace, cfg.unrestricted_fs, {cfg.config_path, default_config_path(), default_auth_path()}),
            tools::build_default_registry(),
            cfg.save_sessions && !cli.has("no-session") ? agent::default_sessions_dir() : std::string(),
            {}};
    const std::string& c = cli.command;
    if (c == "ask" || c == "chat" || c == "serve" || c == "tools" || c == "tool" || c == "rpc") load_extensions(env);
    // The first time, plain `sledge` begins with the guided setup and then goes straight on into the chat.
    if (cli.bare && c == "chat" && is_first_run(env.cfg)) {
        Live live{env.cfg};
        const SetupOutcome r = run_setup(live);
        if (r.cancelled) {
            print(term::dim("(setup skipped: /setup runs it any time)") + "\n");
        } else if (!r.saved) {
            eprint(term::red("error: ") + "the settings could not be saved: " + r.error + "\n");
        }
        print("\n");
    }
    if (c == "probe") return cmd_probe(cli, env);
    if (c == "fps") return cmd_fps(cli, env);
    if (c == "thermals") return cmd_thermals(cli, env);
    if (c == "trace") return cmd_trace(cli, env);
    if (c == "logcat") return cmd_logcat(cli, env);
    if (c == "ask") return cmd_ask(cli, env);
    if (c == "chat") return cmd_chat(cli, env);
    if (c == "sessions") return cmd_sessions(cli, env);
    if (c == "serve") return cmd_serve(cli, env);
    if (c == "tools") return cmd_tools(cli, env);
    if (c == "tool") return cmd_tool(cli, env);
    if (c == "pkg") return cmd_pkg(cli, env);
    if (c == "login") return cmd_login(cli, env);
    if (c == "logout") return cmd_logout(cli, env);
    if (c == "providers") return cmd_providers(cli, env);
    if (c == "models") return cmd_models(cli, env);
    if (c == "rpc") return cmd_rpc(cli, env);
    if (c == "config") return cmd_config(cli, env);
    if (c == "setup") return cmd_setup(cli, env);
    if (c == "settings") return cmd_settings(cli, env);
    if (c == "update") return cmd_update(cli, argv[0]);
    print(kUsage);
    return 2;
}
