#include "tools/extensions.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>
#include <memory>

#include <sys/stat.h>
#include <unistd.h>

#include "core/process.hpp"
#include "core/util.hpp"
#include "tools/packages.hpp"

namespace sledge::tools {

namespace fs = std::filesystem;

namespace {

constexpr size_t kMaxManifestBytes = 256u << 10;
constexpr size_t kMaxReplyBytes = 4u << 20;
constexpr size_t kMaxHookResultBytes = 256u << 10;
constexpr size_t kMaxToolDescription = 1000;

// Starts in the workspace, tells the program where things are, and replaces the shell with it, so the process we
// wait for (and kill on a timeout) is the extension itself.
constexpr const char* kLauncher =
    "cd \"$1\" || exit 126; SLEDGE_WORKSPACE=$1; SLEDGE_EXTENSION_DIR=$3; "
    "export SLEDGE_WORKSPACE SLEDGE_EXTENSION_DIR; exec \"$2\"";

// One line of printable text, cut at `max_bytes`.
std::string clean_text(std::string_view text, size_t max_bytes) {
    std::string out;
    bool space = true;
    for (const unsigned char c : text) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            if (!space) out.push_back(' ');
            space = true;
        } else if (c >= 0x20 && c != 0x7f) {
            out.push_back(static_cast<char>(c));
            space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    out = sanitize_utf8(out);
    if (out.size() > max_bytes) out = std::string(utf8_prefix(out, max_bytes)) + "...";
    return out;
}

bool valid_tool_name(std::string_view name) {
    if (name.empty() || name.size() > 64) return false;
    for (const char c : name) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-') return false;
    }
    return true;
}

bool is_within(const std::string& path, const std::string& dir) {
    return path.size() > dir.size() && path.compare(0, dir.size(), dir) == 0 && (dir == "/" || path[dir.size()] == '/');
}

const char* type_name(const json::Value& v) {
    switch (v.type()) {
        case json::Type::Null: return "null";
        case json::Type::Bool: return "a boolean";
        case json::Type::Int:
        case json::Type::Double: return "a number";
        case json::Type::String: return "a string";
        case json::Type::Array: return "an array";
        case json::Type::Object: return "an object";
    }
    return "something else";
}

// The JSON a program wrote: all of its output, or else its last line (a program may log before it answers). No
// output at all is an empty object.
std::optional<json::Value> parse_reply(std::string_view text, json::ParseError* error) {
    text = trim(text);
    if (text.empty()) return json::Value::object();
    if (auto v = json::parse(text, error)) return v;
    const size_t eol = text.find_last_of('\n');
    if (eol != std::string_view::npos) {
        if (auto v = json::parse(trim(text.substr(eol + 1)))) return v;
    }
    return std::nullopt;
}

std::string last_line(std::string_view text) {
    const std::vector<std::string_view> lines = split_lines(trim(text));
    return lines.empty() ? std::string() : clean_text(lines.back(), 300);
}

// A tool declares what it does to the world; only an explicit statement that it changes nothing skips approval.
// "mutating": true or "read_only": false on the tool wins over everything; then "mutating": false or
// "read_only": true on the tool; then "read_only": true on the extension.
bool tool_mutates(const json::Value& tool, bool extension_read_only) {
    const auto flag = [&](const char* key) { return tool.get(key).is_bool() ? (tool.get(key).as_bool() ? 1 : 0) : -1; };
    if (flag("mutating") == 1 || flag("read_only") == 0) return true;
    if (flag("mutating") == 0 || flag("read_only") == 1) return false;
    return !extension_read_only;
}

std::optional<Extension> parse_manifest(const std::string& dir, const std::string& entry, const std::string& source,
                                        const Workspace* guard, std::vector<std::string>& warnings) {
    const std::string manifest = path_join(dir, "extension.json");
    struct stat st {};
    if (::stat(manifest.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return std::nullopt;  // not an extension directory
    const auto warn = [&](const std::string& message) { warnings.push_back(manifest + ": " + message); };
    if (guard && guard->is_private(manifest)) {
        warn("ignored: it is Sledge's private config file");
        return std::nullopt;
    }
    auto text = read_text_file(manifest, kMaxManifestBytes);
    if (!text) {
        warn("cannot be read");
        return std::nullopt;
    }
    json::ParseError err;
    json::ParseOptions popt;
    popt.allow_comments = true;
    popt.allow_trailing_commas = true;
    auto root = json::parse(*text, &err, popt);
    if (!root || !root->is_object()) {
        warn(root ? std::string("not a JSON object") : err.to_string());
        return std::nullopt;
    }

    Extension ext;
    ext.dir = dir;
    ext.manifest = manifest;
    ext.source = source;
    const std::string declared = sanitize_utf8(root->get("name").as_string());
    ext.name = valid_entry_name(declared) ? declared : entry;
    if (!valid_entry_name(ext.name)) {
        warn("needs a \"name\" of letters, digits, '-', '_' or '.'");
        return std::nullopt;
    }
    ext.description = clean_text(root->get("description").as_string(), 200);
    ext.executable = root->get("executable").as_string();
    if (root->get("timeout_sec").is_number()) {
        ext.timeout_sec = static_cast<int>(std::clamp<int64_t>(root->get("timeout_sec").as_int(), 1, kExtensionMaxTimeoutSec));
    }
    const bool extension_read_only = root->get("read_only").is_bool() && root->get("read_only").as_bool();

    const json::Value& tool_array = root->get("tools");
    if (!tool_array.is_null() && !tool_array.is_array()) warn("\"tools\" must be an array");
    for (const json::Value& t : tool_array.as_array()) {
        const std::string name = t.get("name").as_string();
        if (!valid_tool_name(name)) {
            warn("tool '" + clean_text(name, 64) + "' skipped: tool names are letters, digits, '_' and '-' (at most 64)");
            continue;
        }
        if (std::any_of(ext.tools.begin(), ext.tools.end(), [&](const ExtensionTool& o) { return o.name == name; })) {
            warn("tool '" + name + "' is declared twice; the first one is used");
            continue;
        }
        ExtensionTool tool;
        tool.name = name;
        tool.description = clean_text(t.get("description").as_string(), kMaxToolDescription);
        if (tool.description.empty()) {
            tool.description = ext.description.empty() ? "Tool " + name + " from extension " + ext.name : ext.description;
        }
        tool.parameters = json::obj({{"type", "object"}, {"properties", json::Value::object()}});
        if (t.get("parameters").is_object()) {
            tool.parameters = t.get("parameters");
            if (!tool.parameters.contains("type")) tool.parameters.set("type", "object");
            if (!tool.parameters.contains("properties")) tool.parameters.set("properties", json::Value::object());
        } else if (!t.get("parameters").is_null()) {
            warn("tool '" + name + "': \"parameters\" must be a JSON Schema object; it takes no arguments");
        }
        tool.mutating = tool_mutates(t, extension_read_only);
        ext.tools.push_back(std::move(tool));
    }

    const json::Value& hook_array = root->get("hooks");
    if (!hook_array.is_null() && !hook_array.is_array()) warn("\"hooks\" must be an array");
    for (const json::Value& h : hook_array.as_array()) {
        const std::string& event = h.as_string();
        if (event != kHookPreTool && event != kHookPostTool) {
            warn("unknown hook " + clean_text(h.dump(), 40) + " (use \"pre_tool\" or \"post_tool\")");
            continue;
        }
        if (std::find(ext.hooks.begin(), ext.hooks.end(), event) == ext.hooks.end()) ext.hooks.push_back(event);
    }
    if (ext.tools.empty() && ext.hooks.empty()) {
        warn("declares no tools or hooks");
        return std::nullopt;
    }
    std::string exe_error;
    if (resolve_extension_executable(dir, ext.executable, guard, &exe_error).empty()) {
        warn(exe_error);
        return std::nullopt;
    }
    return ext;
}

// What the model sees for a finished tool call.
json::Value tool_result(const std::string& extension, const ExtensionReply& reply) {
    if (!reply.ok) return json::obj({{"error", reply.error}});
    const json::Value& body = reply.body;
    if (!body.is_object()) {
        return json::obj({{"error", "extension " + extension + " answered with " + type_name(body) + ", not a JSON object"}});
    }
    const bool ok = body.get("ok").is_bool() ? body.get("ok").as_bool() : !body.contains("error");
    if (!ok) {
        std::string message = "the tool reported a failure";
        if (body.get("error").is_string() && !body.get("error").as_string().empty()) {
            message = body.get("error").as_string();
        } else if (body.get("text").is_string() && !body.get("text").as_string().empty()) {
            message = body.get("text").as_string();
        }
        json::Value out = json::obj({{"error", std::move(message)}});
        if (body.contains("data")) out.set("data", body.get("data"));
        return out;
    }
    const json::Value& text = body.get("text");
    json::Value out = json::obj({{"text", text.is_string() ? text.as_string() : (text.is_null() ? std::string() : text.dump())}});
    if (body.contains("data")) out.set("data", body.get("data"));
    return out;
}

ToolSpec make_tool_spec(const std::shared_ptr<const Extension>& ext, const ExtensionTool& tool) {
    ToolSpec spec;
    spec.name = tool.name;
    spec.description = tool.description;
    spec.parameters = tool.parameters;
    const std::string tool_name = tool.name;
    spec.run = [ext, tool_name](const json::Value& args, ToolEnv& env) {
        const json::Value request = json::obj({{"kind", "tool"},
                                               {"tool", tool_name},
                                               {"arguments", args.is_null() ? json::Value::object() : args},
                                               {"workspace", env.workspace.root()}});
        return tool_result(ext->name, call_extension(*ext, request, env));
    };
    spec.summarize = [](const json::Value& result) {
        if (result.contains("error")) return "error: " + result.get("error").as_string();
        const std::string text = last_line(result.get("text").as_string());  // the end of the text usually says how it went
        return text.empty() ? std::string("done") : text;
    };
    if (tool.mutating) {
        spec.approval = [ext, tool_name](const json::Value& args) {
            return "run extension tool " + tool_name + " (" + ext->name + ", from " + ext->source + ") with " +
                   clean_text(args.is_null() ? std::string("{}") : args.dump(), 160);
        };
    }
    return spec;
}

json::Value hook_request(const HookEvent& event, const ToolEnv& env) {
    json::Value request = json::obj({{"kind", "hook"},
                                     {"event", event.event},
                                     {"tool", event.tool},
                                     {"arguments", event.arguments.is_null() ? json::Value::object() : event.arguments},
                                     {"workspace", env.workspace.root()}});
    if (event.result) {
        const std::string text = event.result->data.dump();
        if (text.size() <= kMaxHookResultBytes) {
            request.set("result", event.result->data);
        } else {
            request.set("result", truncate_middle(text, kMaxHookResultBytes));
            request.set("result_truncated", true);
        }
        request.set("ok", event.result->ok);
        request.set("summary", event.result->summary);
    }
    return request;
}

HookReply hook_reply(const std::string& extension, const ExtensionReply& reply) {
    HookReply out;
    if (!reply.ok) {
        out.failed = true;
        out.error = reply.error;
        return out;
    }
    const json::Value& body = reply.body;
    if (!body.is_object()) {
        out.failed = true;
        out.error = "extension " + extension + " answered with " + type_name(body) + ", not a JSON object";
        return out;
    }
    const json::Value& allow = body.get("allow");
    if (!allow.is_null() && !allow.is_bool()) {
        out.failed = true;
        out.error = "extension " + extension + ": \"allow\" must be true or false";
        return out;
    }
    out.allow = allow.as_bool(true);
    if (!out.allow) out.reason = clean_text(body.get("reason").as_string(), 300);
    out.notice = clean_text(body.get("notice").as_string(), 300);
    return out;
}

}  // namespace

std::string resolve_extension_executable(const std::string& dir, const std::string& declared, const Workspace* guard,
                                         std::string* error) {
    const auto fail = [&](const std::string& message) {
        if (error) *error = message;
        return std::string();
    };
    const std::string rel(trim(declared));
    if (rel.empty()) return fail("the manifest has no \"executable\"");
    std::error_code ec;
    const fs::path real_dir = fs::canonical(dir, ec);
    if (ec) return fail("cannot read the extension directory " + dir);
    const fs::path real = fs::canonical(rel.front() == '/' ? rel : path_join(dir, rel), ec);
    if (ec) return fail("executable '" + rel + "' not found in " + dir);
    if (!is_within(real.string(), real_dir.string())) {
        return fail("executable '" + rel + "' resolves outside the extension directory (" + real.string() + ")");
    }
    struct stat st {};
    if (::stat(real.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return fail("executable '" + rel + "' is not a regular file");
    if (guard && guard->is_private(real.string())) return fail("executable '" + rel + "' is Sledge's private config file");
    if (::access(real.c_str(), X_OK) != 0) return fail("executable '" + rel + "' is not executable (chmod +x it)");
    return real.string();
}

ExtensionSet discover_extensions(const std::string& workspace_root, const std::string& home, const Workspace* guard) {
    struct Root {
        std::string dir;
        std::string source;
    };
    std::vector<Root> roots;
    roots.push_back({path_join(path_join(workspace_root, ".sledge"), "extensions"), "workspace"});
    roots.push_back({path_join(path_join(home, ".sledge"), "extensions"), "global"});
    for (const std::string& pkg : package_dirs(home)) {
        roots.push_back({path_join(pkg, "extensions"), "package " + pkg.substr(pkg.find_last_of('/') + 1)});
    }

    ExtensionSet out;
    std::map<std::string, std::string> taken;  // extension name -> the source that has it
    for (const Root& root : roots) {
        for (const std::string& entry : list_directory(root.dir)) {
            std::error_code ec;
            const fs::path real = fs::canonical(path_join(root.dir, entry), ec);
            if (ec || !is_directory(real.string())) continue;
            auto ext = parse_manifest(real.string(), entry, root.source, guard, out.warnings);
            if (!ext) continue;
            const auto prior = taken.find(ext->name);
            if (prior != taken.end()) {
                // An extension from an earlier source overrides this one; two in the same place is a mistake.
                if (prior->second == root.source) {
                    out.warnings.push_back(ext->manifest + ": another " + root.source + " extension is already named '" +
                                           ext->name + "'");
                }
                continue;
            }
            taken.emplace(ext->name, root.source);
            out.extensions.push_back(std::move(*ext));
        }
    }
    return out;
}

ExtensionReply call_extension(const Extension& ext, const json::Value& request, const ToolEnv& env) {
    ExtensionReply out;
    const std::string who = "extension " + ext.name;
    std::string err;
    const std::string exe = resolve_extension_executable(ext.dir, ext.executable, &env.workspace, &err);
    if (exe.empty()) {
        out.error = who + ": " + err;
        return out;
    }
    proc::Options o;
    o.timeout_ms = ext.timeout_sec * 1000;
    o.merge_stderr = false;  // stdout is the answer; stderr is for the program's own diagnostics
    o.stdin_data = request.dump() + "\n";
    o.max_output = kMaxReplyBytes;
    o.cancel = env.cancel;
    const proc::Result r = proc::run(
        {proc::shell_path(), "-c", kLauncher, "sledge-extension", env.workspace.root(), exe, ext.dir}, o);
    if (r.spawn_failed) {
        out.error = who + " could not start: " + r.err;
    } else if (r.cancelled) {
        out.error = who + ": cancelled";
    } else if (r.timed_out) {
        out.error = strf("%s timed out after %d s", who.c_str(), ext.timeout_sec);
    } else if (r.truncated) {
        out.error = strf("%s: the answer is larger than %zu MiB", who.c_str(), kMaxReplyBytes >> 20);
    } else {
        json::ParseError parse_error;
        std::optional<json::Value> body = parse_reply(r.out, &parse_error);
        if (r.exit_code != 0) {
            // A failing program may still say why in JSON; otherwise its stderr will.
            std::string why;
            if (body && body->is_object()) {
                why = body->get("error").is_string() ? body->get("error").as_string() : body->get("text").as_string();
            }
            if (why.empty()) why = last_line(r.err);
            out.error = who + " failed (" + (r.signal ? strf("killed by signal %d", r.signal) : strf("exit %d", r.exit_code)) +
                        ")" + (why.empty() ? std::string() : ": " + clean_text(why, 300));
        } else if (!body) {
            out.error = who + " answered with invalid JSON (" + parse_error.to_string() + "): " + clean_text(r.out, 120);
        } else {
            out.ok = true;
            out.body = std::move(*body);
        }
    }
    return out;
}

std::vector<std::string> register_extensions(ToolRegistry& registry, const ExtensionSet& set) {
    std::vector<std::string> warnings;
    for (const Extension& e : set.extensions) {
        const auto ext = std::make_shared<const Extension>(e);
        ExtensionInfo info;
        info.name = e.name;
        info.description = e.description;
        info.source = e.source;
        info.dir = e.dir;
        for (const ExtensionTool& tool : e.tools) {
            if (registry.find(tool.name)) {
                warnings.push_back("extension " + e.name + ": tool '" + tool.name +
                                   "' skipped because a tool with that name already exists");
                continue;
            }
            registry.add(make_tool_spec(ext, tool));
            info.tools.push_back(tool.name);
        }
        for (const std::string& event : e.hooks) {
            registry.add_hook(ToolHook{e.name, event, [ext](const HookEvent& hook, ToolEnv& env) {
                                           return hook_reply(ext->name, call_extension(*ext, hook_request(hook, env), env));
                                       }});
            info.hooks.push_back(event);
        }
        if (!info.tools.empty() || !info.hooks.empty()) registry.add_extension(std::move(info));
    }
    return warnings;
}

}  // namespace sledge::tools
