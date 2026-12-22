// sledge: on-device Android native development and game optimization agent.
#include <atomic>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <unistd.h>

#include "agent/agent_loop.hpp"
#include "agent/config.hpp"
#include "agent/prompts.hpp"
#include "core/device_shell.hpp"
#include "core/json.hpp"
#include "core/term.hpp"
#include "core/util.hpp"
#include "server/web_ui.hpp"
#include "tools/device_probe.hpp"
#include "tools/frame_stats.hpp"
#include "tools/gpu_info.hpp"
#include "tools/logcat_inspect.hpp"
#include "tools/perfetto_capture.hpp"
#include "tools/registry.hpp"
#include "tools/thermal_watch.hpp"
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

const std::set<std::string> kBoolFlags = {"json",  "reset",    "errors-only", "yes",          "no-color",
                                          "no-token", "open",  "no-gpu-api",  "print-config", "help",
                                          "version", "force",  "unrestricted"};
const std::set<std::string> kGlobalOptions = {"config",    "profile",  "privilege", "provider", "api-url",
                                              "model",     "workspace", "approval", "tool-mode", "adb-serial"};
const std::set<std::string> kGlobalFlags = {"yes", "no-color", "help", "unrestricted"};

const std::map<std::string, std::pair<std::set<std::string>, std::set<std::string>>> kCommandOptions = {
    {"probe", {{}, {"json", "no-gpu-api"}}},
    {"fps", {{"wait-sec", "source", "pkg"}, {"json", "reset"}}},
    {"thermals", {{"duration", "interval-ms"}, {"json"}}},
    {"trace", {{"duration", "out", "buffer-mb", "pkg"}, {"json", "print-config"}}},
    {"logcat", {{"pkg", "tag", "priority", "lines"}, {"json", "errors-only"}}},
    {"ask", {{}, {"json"}}},
    {"chat", {{}, {}}},
    {"serve", {{"host", "port", "token", "display"}, {"no-token", "open"}}},
    {"tools", {{}, {"json"}}},
    {"tool", {{}, {}}},
    {"config", {{}, {"force"}}},
    {"version", {{}, {}}},
    {"help", {{}, {}}},
};

Cli parse_cli(int argc, char** argv) {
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
    if (c.command.empty()) c.command = "help";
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

Usage: sledge <command> [options]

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
  ask "<prompt>" [--json]                    one-shot agent run with all tools ("-" reads stdin)
  chat                                       interactive agent (/help inside for commands)
  serve [--host 127.0.0.1] [--port 8787] [--open] [--display N] [--no-token]
                                             dashboard + chat in the browser (dual-screen friendly)

Other
  tools [--json]                             list agent tools
  tool <name> ['{"json":"args"}']            run one tool directly and print its JSON
  config [show|init|path] [--force]          show or create ~/.config/sledge/config.json
  version

Global options
  --privilege auto|direct|rish|su|adb        how device commands run (SLEDGE_PRIVILEGE)
  --profile NAME                             named model profile from the config (SLEDGE_PROFILE)
  --provider local|openai|anthropic|openrouter|gemini|custom   (SLEDGE_PROVIDER)
  --api-url URL  --model NAME                model endpoint (SLEDGE_API_URL, SLEDGE_MODEL; key: SLEDGE_API_KEY)
  --tool-mode auto|native|xml                tool calling format (SLEDGE_TOOL_MODE)
  --workspace DIR                            files the agent may edit (default: current directory)
  --unrestricted                             allow file writes outside the workspace
  --approval ask|auto|deny  -y/--yes         approval for shell commands and file writes
  --config FILE  --adb-serial SERIAL  --no-color
)";

// ---- terminal agent observer ----------------------------------------------------------

std::optional<std::string> read_line_fd(int fd, bool* interrupted) {
    std::string line;
    char c;
    while (true) {
        const ssize_t n = ::read(fd, &c, 1);
        if (n == 1) {
            if (c == '\n') return line;
            line.push_back(c);
            continue;
        }
        if (n == 0) {
            if (line.empty()) return std::nullopt;
            return line;
        }
        if (errno == EINTR) {
            if (interrupted) *interrupted = true;
            return std::nullopt;
        }
        return std::nullopt;
    }
}

class TerminalObserver : public agent::AgentObserver {
public:
    explicit TerminalObserver(bool show_tools = true) : show_tools_(show_tools) {}

    void on_content(std::string_view text) override {
        end_reasoning();
        std::fwrite(text.data(), 1, text.size(), stdout);
        std::fflush(stdout);
        if (!text.empty()) at_line_start_ = text.back() == '\n';
    }
    void on_reasoning(std::string_view text) override {
        if (!in_reasoning_) {
            finish_line();
            std::fputs(term::code_dim(), stderr);
            in_reasoning_ = true;
        }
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
    }
    bool approve(const agent::ToolCall&, const std::string& action) override {
        if (always_) return true;
        if (!term::stdin_is_tty()) {
            eprint(term::yellow("  not approved (no terminal to ask; pass --yes or set approval to auto): " + action) + "\n");
            return false;
        }
        eprint(term::yellow("  allow: " + action) + term::bold("  [y]es / [n]o / [a]lways ? "));
        bool interrupted = false;
        auto line = read_line_fd(STDIN_FILENO, &interrupted);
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
        if (in_reasoning_) {
            std::fputs(term::code_reset(), stderr);
            std::fputs("\n", stderr);
            std::fflush(stderr);
            in_reasoning_ = false;
        }
    }

    bool show_tools_;
    bool in_reasoning_ = false;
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
};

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
    if (cli.has("json")) {
        StatusObserver status;  // tool progress on stderr, JSON alone on stdout
        agent::RunResult r = ag.run(prompt, status, &g_interrupted);
        json::Value out = json::obj({{"answer", r.final_text},
                                     {"turns", r.turns},
                                     {"tool_calls", r.tool_calls},
                                     {"cancelled", r.cancelled},
                                     {"max_turns_reached", r.hit_max_turns}});
        if (!r.error.empty()) out.set("error", r.error);
        print(out.dump(2) + "\n");
        return !r.error.empty() ? 1 : r.cancelled ? 130 : 0;
    }
    TerminalObserver obs;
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
        print(term::bold(strf("%-17s", t.name.c_str())) + " " + t.description + "\n");
    }
}

bool run_slash_command(const std::string& line, agent::Agent& ag, Env& env, bool* quit) {
    const auto words = split_ws(line);
    const std::string cmd = words.empty() ? std::string() : to_lower(words[0]);
    auto arg = [&](size_t i) { return i < words.size() ? std::string(words[i]) : std::string(); };
    if (cmd == "/quit" || cmd == "/exit" || cmd == "/q") {
        *quit = true;
    } else if (cmd == "/clear") {
        ag.clear();
        print(term::dim("conversation cleared") + "\n");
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
            Config& cfg = ag.mutable_config();
            std::string err;
            if (cfg.profiles.find(name)) {
                if (apply_profile(cfg, name, &err)) {
                    ag.set_llm(cfg.llm);
                } else {
                    print(term::red(err) + "\n");
                }
            } else {
                LlmSettings llm = cfg.llm;
                llm.model = name;
                ag.set_llm(llm);
            }
        }
        const LlmSettings& llm = ag.config().llm;
        std::string profiles;
        for (const json::Member& m : ag.config().profiles.as_object()) profiles += " " + m.key;
        print(strf("provider %s, model %s, %s (tools: %s)\n", llm.provider.c_str(),
                   llm.model.empty() ? "(server default)" : llm.model.c_str(), llm.api_url.c_str(), llm.tool_mode.c_str()));
        if (!profiles.empty()) print(term::dim("profiles:" + profiles + "  (/model NAME switches)") + "\n");
    } else if (cmd == "/approve" || cmd == "/approval") {
        const std::string mode = to_lower(arg(1));
        if (mode == "ask" || mode == "auto" || mode == "deny") ag.mutable_config().approval = mode;
        print("approval: " + ag.config().approval + "\n");
    } else if (cmd == "/tools") {
        print_tool_list(env.registry);
    } else if (cmd == "/help" || cmd == "/?") {
        print("/probe                 device inventory\n"
              "/fps [pkg] [sec]       frame pacing of an app (default: foreground, 5 s)\n"
              "/thermals [sec]        temperatures and throttling\n"
              "/logcat [pkg]          errors, crashes and graphics problems\n"
              "/model [name|profile]  show or switch the model\n"
              "/approve ask|auto|deny approval for shell commands and file writes\n"
              "/tools                 list agent tools\n"
              "/clear                 start a new conversation\n"
              "/quit                  exit (Ctrl+D also works)\n"
              "Ctrl+C stops the current answer.\n");
    } else {
        return false;
    }
    return true;
}

int cmd_chat(const Cli&, Env& env) {
    agent::Agent ag(env.cfg, env.registry, env.shell, env.workspace);
    TerminalObserver obs;
    const LlmSettings& llm = env.cfg.llm;
    print(term::bold("Sledge " SLEDGE_VERSION) + term::dim("  " + tools::device_summary(env.shell)) + "\n");
    print(term::dim(strf("model: %s %s  |  device commands: %s  |  /help for commands", llm.provider.c_str(),
                         llm.model.empty() ? llm.api_url.c_str() : llm.model.c_str(), privilege_name(env.shell.mode()))) +
          "\n");
    int64_t last_interrupt = 0;
    while (true) {
        print(term::bold(term::cyan("> ")));
        g_interrupted.store(false);
        bool interrupted = false;
        auto line = read_line_fd(STDIN_FILENO, &interrupted);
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
        if (text[0] == '/') {
            bool quit = false;
            if (!run_slash_command(text, ag, env, &quit)) print(term::yellow("unknown command; /help lists them") + "\n");
            if (quit) break;
            continue;
        }
        const int64_t start = monotonic_ms();
        agent::RunResult r = ag.run(text, obs, &g_interrupted);
        obs.finish_line();
        if (!r.error.empty()) {
            print(term::red("error: ") + r.error + "\n");
        } else if (r.cancelled) {
            print(term::yellow("(stopped)") + "\n");
        }
        print(term::dim(strf("[%.1fs, %d turn(s), %d tool call(s)]", static_cast<double>(monotonic_ms() - start) / 1000.0,
                             r.turns, r.tool_calls)) +
              "\n");
    }
    return 0;
}

int cmd_serve(const Cli& cli, Env& env) {
    server::WebOptions o;
    o.host = cli.get("host", "127.0.0.1");
    o.port = static_cast<int>(cli.number("port").value_or(8787));
    o.token = cli.get("token");
    o.require_token = !cli.has("no-token");
    o.open_browser = cli.has("open");
    o.display = static_cast<int>(cli.number("display").value_or(-1));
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
    const std::string path = env.cfg.config_path.empty() ? default_config_path() : env.cfg.config_path;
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

}  // namespace

int main(int argc, char** argv) {
    proc::ignore_sigpipe();
    if (argc >= 2 && std::strcmp(argv[1], "__gpu-probe") == 0) return tools::run_gpu_probe_child();

    Cli cli = parse_cli(argc, argv);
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
    Config cfg = load_config(ov);
    if (!cli.get("adb-serial").empty()) cfg.shell.adb_serial = cli.get("adb-serial");
    if (cli.has("unrestricted")) cfg.unrestricted_fs = true;
    for (const std::string& w : cfg.warnings) eprint(term::yellow("warning: ") + w + "\n");

    const std::set<std::string> cancellable = {"fps", "thermals", "trace", "ask", "chat", "serve", "tool"};
    if (cancellable.count(cli.command)) install_interrupt_handler();

    // The agent's file tools never see Sledge's own config: it can hold API keys.
    Env env{cfg, DeviceShell(cfg.shell),
            tools::Workspace(cfg.workspace, cfg.unrestricted_fs, {cfg.config_path, default_config_path()}),
            tools::build_default_registry()};
    const std::string& c = cli.command;
    if (c == "probe") return cmd_probe(cli, env);
    if (c == "fps") return cmd_fps(cli, env);
    if (c == "thermals") return cmd_thermals(cli, env);
    if (c == "trace") return cmd_trace(cli, env);
    if (c == "logcat") return cmd_logcat(cli, env);
    if (c == "ask") return cmd_ask(cli, env);
    if (c == "chat") return cmd_chat(cli, env);
    if (c == "serve") return cmd_serve(cli, env);
    if (c == "tools") return cmd_tools(cli, env);
    if (c == "tool") return cmd_tool(cli, env);
    if (c == "config") return cmd_config(cli, env);
    print(kUsage);
    return 2;
}
