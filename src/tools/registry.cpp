#include "tools/registry.hpp"

#include <algorithm>
#include <cctype>
#include <map>

#include "core/util.hpp"
#include "tools/device_probe.hpp"
#include "tools/frame_stats.hpp"
#include "tools/learn.hpp"
#include "tools/logcat_inspect.hpp"
#include "tools/perfetto_capture.hpp"
#include "tools/skills.hpp"
#include "tools/thermal_watch.hpp"

namespace sledge::tools {

namespace {

json::Value prop(const char* type, const char* description) {
    return json::obj({{"type", type}, {"description", description}});
}

json::Value enum_prop(std::initializer_list<const char*> values, const char* description) {
    json::Value e = json::Value::array();
    for (const char* v : values) e.push_back(v);
    return json::obj({{"type", "string"}, {"enum", std::move(e)}, {"description", description}});
}

json::Value array_prop(const char* item_type, const char* description) {
    return json::obj({{"type", "array"}, {"items", json::obj({{"type", item_type}})}, {"description", description}});
}

json::Value schema(json::Value properties, std::initializer_list<const char*> required = {}) {
    json::Value req = json::Value::array();
    for (const char* r : required) req.push_back(r);
    json::Value s = json::obj({{"type", "object"}, {"properties", std::move(properties)}});
    if (!req.empty()) s.set("required", std::move(req));
    return s;
}

std::string str(const json::Value& args, const char* key, std::string_view fallback = {}) {
    const json::Value& v = args.get(key);
    return v.is_string() ? v.as_string() : std::string(fallback);
}

int64_t integer(const json::Value& args, const char* key, int64_t fallback) {
    const json::Value& v = args.get(key);
    return v.is_number() ? v.as_int() : fallback;
}

double number(const json::Value& args, const char* key, double fallback) {
    const json::Value& v = args.get(key);
    return v.is_number() ? v.as_double() : fallback;
}

bool boolean(const json::Value& args, const char* key, bool fallback) {
    const json::Value& v = args.get(key);
    return v.is_bool() ? v.as_bool() : fallback;
}

std::string error_or(const json::Value& r, std::string ok_text) {
    if (r.contains("error")) return "error: " + r.get("error").as_string();
    return ok_text;
}

}  // namespace

json::Value coerce_arguments(const json::Value& schema_value, const json::Value& args_in, std::string* error) {
    json::Value args = args_in;
    if (args.is_null()) args = json::Value::object();
    if (args.is_string()) {
        auto parsed = json::parse(args.as_string());
        if (parsed && parsed->is_object()) args = *parsed;
    }
    if (!args.is_object()) {
        if (error) *error = "arguments must be a JSON object";
        return json::Value();
    }
    const json::Value& props = schema_value.get("properties");
    for (json::Member& m : args.as_object()) {
        const json::Value& spec = props.get(m.key);
        const std::string& type = spec.get("type").as_string();
        json::Value& v = m.value;
        if ((type == "integer" || type == "number") && v.is_string()) {
            if (auto d = parse_double(v.as_string())) {
                v = type == "integer" ? json::Value(static_cast<int64_t>(*d)) : json::Value(*d);
            }
        } else if (type == "integer" && v.is_double()) {
            v = json::Value(v.as_int());
        } else if (type == "boolean" && v.is_string()) {
            const std::string s = to_lower(v.as_string());
            if (s == "true" || s == "1" || s == "yes") v = json::Value(true);
            if (s == "false" || s == "0" || s == "no") v = json::Value(false);
        } else if (type == "boolean" && v.is_number()) {
            v = json::Value(v.as_double() != 0.0);
        } else if (type == "string" && (v.is_number() || v.is_bool())) {
            v = json::Value(v.dump());
        } else if (type == "string" && (v.is_array() || v.is_object())) {
            v = json::Value(v.dump(2));  // JSON file content sent as a JSON value instead of as text
        } else if (type == "array" && v.is_string()) {
            json::ParseOptions lenient;
            lenient.allow_trailing_commas = true;
            auto parsed = json::parse(trim(v.as_string()), nullptr, lenient);
            if (parsed && parsed->is_array()) v = std::move(*parsed);
        }
    }
    for (const json::Value& r : schema_value.get("required").as_array()) {
        const json::Value* v = args.find(r.as_string());
        if (!v || v->is_null()) {
            if (error) *error = "missing required argument '" + r.as_string() + "'";
            return json::Value();
        }
    }
    return args;
}

void ToolRegistry::add(ToolSpec spec) { tools_.push_back(std::move(spec)); }

const ToolSpec* ToolRegistry::find(std::string_view name) const {
    for (const ToolSpec& t : tools_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

json::Value ToolRegistry::openai_tools() const {
    json::Value list = json::Value::array();
    for (const ToolSpec& t : tools_) {
        list.push_back(json::obj({{"type", "function"},
                                  {"function", json::obj({{"name", t.name},
                                                          {"description", t.description},
                                                          {"parameters", t.parameters}})}}));
    }
    return list;
}

std::string ToolRegistry::approval_reason(std::string_view name, const json::Value& args) const {
    const ToolSpec* t = find(name);
    if (!t || !t->approval) return {};
    std::string err;
    json::Value coerced = coerce_arguments(t->parameters, args, &err);
    return t->approval(coerced.is_null() ? args : coerced);
}

ToolResult ToolRegistry::call(std::string_view name, const json::Value& args, ToolEnv& env) const {
    ToolResult result;
    const int64_t start = monotonic_ms();
    const ToolSpec* t = find(name);
    if (!t) {
        std::string names;
        for (const ToolSpec& s : tools_) names += (names.empty() ? "" : ", ") + s.name;
        result.ok = false;
        result.data = json::obj({{"error", "unknown tool '" + std::string(name) + "'. Available: " + names}});
        result.summary = "unknown tool";
        return result;
    }
    std::string err;
    json::Value coerced = coerce_arguments(t->parameters, args, &err);
    if (!err.empty()) {
        result.ok = false;
        result.data = json::obj({{"error", err}});
        result.summary = "error: " + err;
        return result;
    }
    try {
        result.data = t->run(coerced, env);
    } catch (const std::exception& e) {
        result.data = json::obj({{"error", std::string("tool failed: ") + e.what()}});
    }
    result.ok = !result.data.contains("error");
    result.summary = t->summarize ? t->summarize(result.data) : error_or(result.data, "done");
    result.elapsed_ms = monotonic_ms() - start;
    return result;
}

void ToolRegistry::add_hook(ToolHook hook) { hooks_.push_back(std::move(hook)); }

void ToolRegistry::add_extension(ExtensionInfo info) { extensions_.push_back(std::move(info)); }

namespace {

// A hook that throws is a hook that failed, whatever it was written to do.
HookReply run_hook(const ToolHook& hook, const HookEvent& event, ToolEnv& env) {
    try {
        return hook.run(event, env);
    } catch (const std::exception& e) {
        HookReply r;
        r.failed = true;
        r.error = e.what();
        return r;
    }
}

}  // namespace

HookVerdict ToolRegistry::run_pre_tool_hooks(std::string_view tool, const json::Value& args, ToolEnv& env) const {
    HookVerdict verdict;
    const HookEvent event{"pre_tool", std::string(tool), args, nullptr};
    for (const ToolHook& hook : hooks_) {
        if (hook.event != event.event) continue;
        const HookReply r = run_hook(hook, event, env);
        if (!r.notice.empty()) verdict.notices.push_back("[" + hook.extension + "] " + r.notice);
        if (r.failed || !r.allow) {
            verdict.allow = false;
            verdict.extension = hook.extension;
            verdict.reason = r.failed ? "its pre_tool hook failed: " + r.error
                                      : (r.reason.empty() ? std::string("no reason given") : r.reason);
            break;
        }
    }
    return verdict;
}

std::vector<std::string> ToolRegistry::run_post_tool_hooks(std::string_view tool, const json::Value& args,
                                                           const ToolResult& result, ToolEnv& env) const {
    std::vector<std::string> notices;
    const HookEvent event{"post_tool", std::string(tool), args, &result};
    for (const ToolHook& hook : hooks_) {
        if (hook.event != event.event) continue;
        const HookReply r = run_hook(hook, event, env);
        if (r.failed) {
            notices.push_back("[" + hook.extension + "] its post_tool hook failed: " + r.error);
        } else if (!r.notice.empty()) {
            notices.push_back("[" + hook.extension + "] " + r.notice);
        }
    }
    return notices;
}

ToolRegistry build_default_registry() {
    ToolRegistry reg;

    reg.add({"device_probe",
             "Inventory of the Android device: model/SoC/build, CPU clusters with clocks and caps, Adreno GPU clocks, "
             "OpenCL/Vulkan/GLES driver versions, memory, storage, battery, thermals, displays and privilege mode.",
             schema(json::obj({{"gpu_api", prop("boolean", "Query OpenCL/Vulkan drivers (default true)")}})),
             [](const json::Value& a, ToolEnv& env) {
                 return probe_device(env.shell, ProbeOptions{boolean(a, "gpu_api", true)});
             },
             [](const json::Value& r) {
                 const json::Value& d = r.get("device");
                 std::string s = d.is_object() ? d.get("model").as_string() + ", " + d.get("soc_model").as_string() +
                                                     ", Android " + d.get("android").as_string()
                                               : std::string("host (no Android device)");
                 s += strf("; %lld cores", static_cast<long long>(r.get("cpu").get("cores").as_int()));
                 const json::Value& m = r.get("memory");
                 if (m.is_object()) {
                     s += strf("; %.1f/%.1f GiB RAM free", static_cast<double>(m.get("available_mb").as_int()) / 1024.0,
                               static_cast<double>(m.get("total_mb").as_int()) / 1024.0);
                 }
                 return s;
             },
             {}});

    reg.add({"frame_stats",
             "Measure real frame pacing of an app or game over a sample window: average FPS, frame-time "
             "p50/p90/p95/p99, jank over 16.67 ms and 8.33 ms (120 Hz), plus a thermal/clock snapshot. Uses dumpsys "
             "gfxinfo framestats, or SurfaceFlinger present times for Vulkan/GLES games.",
             schema(json::obj({{"package", prop("string", "Package name; default is the foreground app")},
                               {"wait_sec", prop("number", "Sample window in seconds (default 5)")},
                               {"reset", prop("boolean", "Reset gfxinfo counters first (default true)")},
                               {"source", enum_prop({"auto", "gfxinfo", "surfaceflinger"}, "Frame source (default auto)")}})),
             [](const json::Value& a, ToolEnv& env) {
                 FrameStatsOptions o;
                 o.package = str(a, "package");
                 o.wait_sec = number(a, "wait_sec", 5);
                 o.reset = boolean(a, "reset", true);
                 o.source = str(a, "source", "auto");
                 o.cancel = env.cancel;
                 return frame_stats(env.shell, o);
             },
             [](const json::Value& r) {
                 if (r.contains("error") && !r.get("frames").as_int()) return "error: " + r.get("error").as_string();
                 const json::Value& ft = r.get("frame_time_ms");
                 return strf("%s %.1f fps, p50 %.2f / p95 %.2f / p99 %.2f ms, jank>8.33 %.1f%%, >16.67 %.1f%% (%s)",
                             r.get("package").as_string().c_str(), r.get("fps_avg").as_double(), ft.get("p50").as_double(),
                             ft.get("p95").as_double(), ft.get("p99").as_double(),
                             r.get("jank").get("over_8_33ms_pct").as_double(),
                             r.get("jank").get("over_16_67ms_pct").as_double(), r.get("source").as_string().c_str());
             },
             {}});

    reg.add({"thermal_watch",
             "Sample thermal zones plus CPU cluster and GPU clocks/caps at an interval; reports peak and mean "
             "temperatures per category and throttling (clock-cap drops, GPU thermal power level, cooling devices).",
             schema(json::obj({{"duration_sec", prop("number", "How long to watch (default 10, max 600)")},
                               {"interval_ms", prop("integer", "Sampling interval in ms (default 1000, min 200)")}})),
             [](const json::Value& a, ToolEnv& env) {
                 WatchOptions o;
                 o.duration_sec = std::clamp(number(a, "duration_sec", 10), 1.0, 600.0);
                 o.interval_ms = static_cast<int>(std::clamp<int64_t>(integer(a, "interval_ms", 1000), 200, 60000));
                 o.cancel = env.cancel;
                 return thermal_watch(env.shell, o);
             },
             [](const json::Value& r) { return error_or(r, r.get("verdict").as_string()); },
             {}});

    reg.add({"perfetto_capture",
             "Record a Perfetto system trace for N seconds (sched, CPU/GPU frequency, gfx/view/dalvik atrace, "
             "SurfaceFlinger frame timeline, memory, power). Returns the trace path and size for ui.perfetto.dev.",
             schema(json::obj({{"package", prop("string", "App to trace (enables its atrace tags)")},
                               {"duration_sec", prop("integer", "Trace length in seconds (default 10)")},
                               {"out_path", prop("string", "Optional local copy destination")}})),
             [](const json::Value& a, ToolEnv& env) {
                 PerfettoOptions o;
                 o.package = str(a, "package");
                 o.duration_sec = static_cast<int>(integer(a, "duration_sec", 10));
                 std::string out = str(a, "out_path");
                 if (!out.empty()) {
                     std::string err;
                     auto resolved = env.workspace.resolve(out, true, &err);
                     if (!resolved) return json::obj({{"status", "failed"}, {"error", err}});
                     o.out_path = *resolved;
                 }
                 o.cancel = env.cancel;
                 json::Value r = perfetto_capture(env.shell, o);
                 if (r.get("status").as_string() != "ok" && !r.contains("error")) r.set("error", "capture failed");
                 return r;
             },
             [](const json::Value& r) {
                 if (r.contains("error")) return "error: " + r.get("error").as_string();
                 return "trace " + human_bytes(static_cast<uint64_t>(r.get("bytes").as_int())) + " at " +
                        r.get("local_path").string_or(r.get("device_path").as_string());
             },
             {}});

    reg.add({"logcat_inspect",
             "Recent logcat filtered by package/tag/priority, with extracted incidents: native crashes (SIGSEGV/SIGABRT "
             "with backtrace), Java crashes, ANRs, Vulkan/GLES errors, GPU faults and low-memory kills.",
             schema(json::obj({{"package", prop("string", "Only lines from this app's processes")},
                               {"tag", prop("string", "Only this log tag")},
                               {"priority", enum_prop({"V", "D", "I", "W", "E", "F"}, "Minimum priority (default V)")},
                               {"lines", prop("integer", "Max lines returned (default 200)")},
                               {"errors_only", prop("boolean", "Only E/F lines (default false)")}})),
             [](const json::Value& a, ToolEnv& env) {
                 LogcatOptions o;
                 o.package = str(a, "package");
                 o.tag = str(a, "tag");
                 const std::string prio = str(a, "priority", "V");
                 o.min_priority = prio.empty() ? 'V' : static_cast<char>(std::toupper(static_cast<unsigned char>(prio[0])));
                 o.lines = static_cast<int>(integer(a, "lines", 200));
                 o.errors_only = boolean(a, "errors_only", false);
                 return logcat_inspect(env.shell, o);
             },
             [](const json::Value& r) {
                 if (r.contains("error")) return "error: " + r.get("error").as_string();
                 std::map<std::string, int> kinds;
                 for (const json::Value& i : r.get("incidents").as_array()) ++kinds[i.get("kind").as_string()];
                 std::string s = strf("%lld lines, %zu incident(s)", static_cast<long long>(r.get("lines_matched").as_int()),
                                      r.get("incidents").size());
                 for (const auto& [k, n] : kinds) s += strf(" %s=%d", k.c_str(), n);
                 return s;
             },
             {}});

    reg.add({"read_file",
             "Read a text file with line numbers. offset is the first line (1-based; negative counts from the end, "
             "-50 reads the last 50 lines) and limit the number of lines; pass next_offset from the result to continue.",
             schema(json::obj({{"path", prop("string", "File path (relative to the workspace or absolute)")},
                               {"offset", prop("integer", "First line, 1-based (default 1)")},
                               {"limit", prop("integer", "Max lines (default 400)")}}),
                    {"path"}),
             [](const json::Value& a, ToolEnv& env) {
                 return env.workspace.read_file(str(a, "path"), integer(a, "offset", 1), integer(a, "limit", 400));
             },
             [](const json::Value& r) {
                 return error_or(r, strf("%s lines %lld-%lld of %lld", r.get("path").as_string().c_str(),
                                         static_cast<long long>(r.get("start_line").as_int()),
                                         static_cast<long long>(r.get("end_line").as_int()),
                                         static_cast<long long>(r.get("total_lines").as_int())));
             },
             {}});

    reg.add({"write_file",
             "Create or overwrite a file inside the workspace with the given content.",
             schema(json::obj({{"path", prop("string", "File path")}, {"content", prop("string", "Full file content")}}),
                    {"path", "content"}),
             [](const json::Value& a, ToolEnv& env) { return env.workspace.write_file(str(a, "path"), str(a, "content")); },
             [](const json::Value& r) {
                 return error_or(r, strf("wrote %lld bytes to %s", static_cast<long long>(r.get("bytes").as_int()),
                                         r.get("path").as_string().c_str()));
             },
             [](const json::Value& a) {
                 return strf("write %zu bytes to %s", str(a, "content").size(), str(a, "path").c_str());
             }});

    reg.add({"edit_file",
             "Replace an exact string in a file. old_string must match exactly once unless replace_all is true; include "
             "enough surrounding lines to make it unique.",
             schema(json::obj({{"path", prop("string", "File path")},
                               {"old_string", prop("string", "Exact text to replace")},
                               {"new_string", prop("string", "Replacement text")},
                               {"replace_all", prop("boolean", "Replace every occurrence (default false)")}}),
                    {"path", "old_string", "new_string"}),
             [](const json::Value& a, ToolEnv& env) {
                 return env.workspace.edit_file(str(a, "path"), str(a, "old_string"), str(a, "new_string"),
                                                boolean(a, "replace_all", false));
             },
             [](const json::Value& r) {
                 return error_or(r, strf("%lld replacement(s) in %s at line %lld",
                                         static_cast<long long>(r.get("replacements").as_int()),
                                         r.get("path").as_string().c_str(),
                                         static_cast<long long>(r.get("first_line").as_int())));
             },
             [](const json::Value& a) { return "edit " + str(a, "path"); }});

    reg.add({"list_files",
             "List a directory (sizes in bytes; directories end with '/'). recursive=true walks the tree and skips "
             ".git, build* and similar.",
             schema(json::obj({{"path", prop("string", "Directory (default workspace root)")},
                               {"recursive", prop("boolean", "Walk subdirectories (default false)")},
                               {"max_entries", prop("integer", "Limit (default 300)")}})),
             [](const json::Value& a, ToolEnv& env) {
                 return env.workspace.list_files(str(a, "path", "."), boolean(a, "recursive", false),
                                                 integer(a, "max_entries", 300));
             },
             [](const json::Value& r) { return error_or(r, strf("%zu entries", r.get("entries").size())); },
             {}});

    reg.add({"glob_files",
             "Find files by glob pattern, newest first. A pattern without '/' (*.cpp) matches file names at any depth; "
             "one with '/' (src/**/*.glsl) matches paths below path, where ** is any number of directories; {a,b} "
             "alternatives work (*.{cpp,h}). Skips .git, build*, node_modules and similar.",
             schema(json::obj({{"pattern", prop("string", "Glob, e.g. *.cpp or src/**/*.glsl")},
                               {"path", prop("string", "Directory to search (default workspace root)")},
                               {"max_results", prop("integer", "Limit (default 200)")}}),
                    {"pattern"}),
             [](const json::Value& a, ToolEnv& env) {
                 return env.workspace.glob_files(str(a, "pattern"), str(a, "path", "."), integer(a, "max_results", 200));
             },
             [](const json::Value& r) {
                 return error_or(r, strf("%lld file(s)%s", static_cast<long long>(r.get("total_matches").as_int()),
                                         r.get("truncated").as_bool() ? " (list truncated)" : ""));
             },
             {}});

    reg.add({"grep_files",
             "Search file contents with a regex (ECMAScript syntax). Returns file:line: text matches.",
             schema(json::obj({{"pattern", prop("string", "Regular expression")},
                               {"path", prop("string", "File or directory (default workspace root)")},
                               {"glob", prop("string", "File name filter, comma separated, e.g. *.cpp,*.h")},
                               {"ignore_case", prop("boolean", "Case-insensitive (default false)")},
                               {"max_results", prop("integer", "Limit (default 100)")}}),
                    {"pattern"}),
             [](const json::Value& a, ToolEnv& env) {
                 return env.workspace.grep_files(str(a, "pattern"), str(a, "path", "."), str(a, "glob"),
                                                 boolean(a, "ignore_case", false), integer(a, "max_results", 100));
             },
             [](const json::Value& r) {
                 return error_or(r, strf("%zu match(es) in %lld files scanned", r.get("matches").size(),
                                         static_cast<long long>(r.get("files_scanned").as_int())));
             },
             {}});

    reg.add({"git_status",
             "Repository state of the workspace (read-only): branch, ahead/behind and the changed files as `XY path` "
             "lines (X = staged change, Y = unstaged change, ?? = untracked).",
             schema(json::Value::object()),
             [](const json::Value&, ToolEnv& env) { return git_status(env.workspace, env.cancel); },
             [](const json::Value& r) {
                 if (r.contains("error")) return "error: " + r.get("error").as_string();
                 if (r.get("clean").as_bool()) return r.get("branch").as_string() + ": clean";
                 return strf("%s: %lld staged, %lld unstaged, %lld untracked", r.get("branch").as_string().c_str(),
                             static_cast<long long>(r.get("staged").as_int()),
                             static_cast<long long>(r.get("unstaged").as_int()),
                             static_cast<long long>(r.get("untracked").as_int()));
             },
             {}});

    reg.add({"git_diff",
             "Show changes as a unified diff (read-only): the working tree against the index by default, staged=true "
             "for the index against HEAD, revision for a commit or range (HEAD~1, main..HEAD). path limits it to a "
             "file or directory; stat=true prints only the per-file summary.",
             schema(json::obj({{"path", prop("string", "File or directory to limit the diff to")},
                               {"staged", prop("boolean", "Diff the index against HEAD (default false)")},
                               {"revision", prop("string", "Commit or range, e.g. HEAD~1 or main..HEAD")},
                               {"stat", prop("boolean", "Only the per-file change summary (default false)")}})),
             [](const json::Value& a, ToolEnv& env) {
                 GitDiffOptions o;
                 o.path = str(a, "path");
                 o.revision = str(a, "revision");
                 o.staged = boolean(a, "staged", false);
                 o.stat = boolean(a, "stat", false);
                 o.cancel = env.cancel;
                 return git_diff(env.workspace, o);
             },
             [](const json::Value& r) {
                 if (r.contains("error")) return "error: " + r.get("error").as_string();
                 if (r.get("empty").as_bool()) return std::string("no changes");
                 return strf("%zu bytes of diff%s", r.get("diff").as_string().size(),
                             r.get("truncated").as_bool() ? " (truncated)" : "");
             },
             {}});

    reg.add({"todo_list",
             "Checklist for multi-step work; the user sees it live. init sets the plan (items, in order), start marks a "
             "task in progress, done marks it finished, add appends a task you discovered, view shows the list. Tasks "
             "are named by id.",
             schema(json::obj({{"action", enum_prop({"init", "add", "start", "done", "view"}, "What to do")},
                               {"items", array_prop("string", "Tasks for init, in order")},
                               {"text", prop("string", "New task for add, or the task's name for start/done")},
                               {"id", prop("integer", "Task number for start/done")}}),
                    {"action"}),
             [](const json::Value& a, ToolEnv& env) {
                 if (!env.todos) {
                     return json::obj({{"error", "todo_list keeps its list inside an agent conversation (chat, ask or "
                                                 "the dashboard)"}});
                 }
                 return env.todos->apply(a);
             },
             [](const json::Value& r) {
                 if (r.contains("error")) return "error: " + r.get("error").as_string();
                 std::string s = strf("%lld/%lld done", static_cast<long long>(r.get("done").as_int()),
                                      static_cast<long long>(r.get("total").as_int()));
                 for (const json::Value& it : r.get("items").as_array()) {
                     if (it.get("status").as_string() == "in_progress") {
                         s += ", working on: " + it.get("text").as_string();
                         break;
                     }
                 }
                 return s;
             },
             {}});

    reg.add({"read_skill",
             "Load a skill: written instructions for a particular job, from <workspace>/.sledge/skills/<name>/SKILL.md, "
             "~/.sledge/skills/<name>/SKILL.md or an installed package's skills/<name>/SKILL.md. The system prompt "
             "lists the available skills; call this with a name before starting a task that matches one. Without a "
             "name it lists them.",
             schema(json::obj({{"name", prop("string", "Skill name as listed in the system prompt")}})),
             [](const json::Value& a, ToolEnv& env) {
                 const std::vector<Skill> skills = discover_skills(env.workspace.root(), home_dir(), &env.workspace);
                 json::Value list = json::Value::array();
                 for (const Skill& s : skills) {
                     list.push_back(json::obj({{"name", s.name}, {"description", s.description}}));
                 }
                 const std::string name(trim(str(a, "name")));
                 if (name.empty()) return json::obj({{"skills", std::move(list)}});
                 for (const Skill& s : skills) {
                     if (to_lower(s.name) != to_lower(name)) continue;
                     bool truncated = false;
                     std::string err;
                     std::string text = read_skill_text(s, &env.workspace, 64u << 10, &truncated, &err);
                     if (!err.empty()) return json::obj({{"error", err}});
                     json::Value out = json::obj({{"name", s.name},
                                                  {"path", s.path},
                                                  {"dir", s.path.substr(0, s.path.size() - std::string("/SKILL.md").size())},
                                                  {"content", std::move(text)}});
                     if (truncated) out.set("truncated", true);
                     return out;
                 }
                 std::string names;
                 for (const Skill& s : skills) names += (names.empty() ? "" : ", ") + s.name;
                 return json::obj({{"error", "no skill named '" + name + "'" +
                                                 (names.empty() ? std::string(" (none are installed)") : "; available: " + names)}});
             },
             [](const json::Value& r) {
                 if (r.contains("error")) return "error: " + r.get("error").as_string();
                 if (r.contains("skills")) return strf("%zu skill(s)", r.get("skills").size());
                 return "skill " + r.get("name").as_string() + strf(" (%zu bytes)", r.get("content").as_string().size());
             },
             {}});

    reg.add({"save_lesson",
             "Save a durable lesson for future sessions: something you verified in this session that will matter again "
             "(a device quirk, a build step that works, a trap that cost you turns). It is appended to "
             "<workspace>/.sledge/lessons.md (scope workspace, the default) or ~/.sledge/lessons.md (scope global: every "
             "project on this device), and later conversations start with it in their system prompt. Keep it to a "
             "sentence or two, put the proof in evidence (the measurement, error text or command result), and add a "
             "guardrail when a rule would have prevented the mistake. Never save guesses, one-off facts, or anything "
             "that is already in AGENTS.md or the lessons.",
             schema(json::obj({{"lesson", prop("string", "The lesson in one or two sentences (at most 600 bytes)")},
                               {"evidence", prop("string", "What proves it: a measurement, error or command result (at most 400 bytes)")},
                               {"guardrail", prop("string", "Optional rule that prevents the mistake, e.g. \"Never ...\" (at most 300 bytes)")},
                               {"scope", enum_prop({"workspace", "global"},
                                                   "workspace: this project (default); global: every project on this device")}}),
                    {"lesson"}),
             [](const json::Value& a, ToolEnv& env) {
                 const std::string scope = to_lower(trim(str(a, "scope", "workspace")));
                 if (!scope.empty() && scope != "workspace" && scope != "global") {
                     return json::obj({{"error", "scope must be workspace or global"}});
                 }
                 LessonRequest r;
                 r.lesson = str(a, "lesson");
                 r.evidence = str(a, "evidence");
                 r.guardrail = str(a, "guardrail");
                 r.global = scope == "global";
                 return save_lesson(env.workspace, home_dir(), r);
             },
             [](const json::Value& r) {
                 if (r.contains("error")) return "error: " + r.get("error").as_string();
                 if (r.get("duplicate").as_bool()) return std::string("already saved");
                 return strf("saved a %s lesson (%lld in %s)", r.get("scope").as_string().c_str(),
                             static_cast<long long>(r.get("lessons").as_int()), r.get("path").as_string().c_str());
             },
             {}});

    reg.add({"list_lessons",
             "List the lessons saved so far, oldest first: date, scope, lesson, evidence and guardrail. Check them "
             "before you save a new one so you do not repeat yourself.",
             schema(json::obj({{"scope", enum_prop({"all", "workspace", "global"}, "Which lessons (default all)")},
                               {"limit", prop("integer", "Newest N per scope (default 50)")}})),
             [](const json::Value& a, ToolEnv& env) {
                 return list_lessons(env.workspace, home_dir(), str(a, "scope", "all"), integer(a, "limit", 50));
             },
             [](const json::Value& r) {
                 if (r.contains("error")) return "error: " + r.get("error").as_string();
                 return strf("%zu lesson(s)", r.get("lessons").size());
             },
             {}});

    reg.add({"manage_skill",
             "Write down a procedure you worked out as a skill, so that later sessions can load it with read_skill: "
             "create, update or delete <workspace>/.sledge/skills/<name>/SKILL.md (scope workspace, the default) or "
             "~/.sledge/skills/<name>/SKILL.md (scope global). A skill is a one-line description plus Markdown "
             "instructions (when to use it, the exact steps and commands, how to verify). Create one only for a "
             "repeatable, multi-step job you have actually done; use save_lesson for a single fact. update keeps the "
             "description or the content you leave out. Skills from installed packages cannot be changed here.",
             schema(json::obj({{"action", enum_prop({"create", "update", "delete"}, "What to do")},
                               {"name", prop("string", "Skill name: letters, digits, '-', '_' and '.', at most 64")},
                               {"scope", enum_prop({"workspace", "global"},
                                                   "workspace: this project (default); global: every project on this device")},
                               {"description", prop("string", "One line: what the skill is for and when to use it")},
                               {"content", prop("string", "The instructions as Markdown, without frontmatter")}}),
                    {"action", "name"}),
             [](const json::Value& a, ToolEnv& env) {
                 const std::string scope = to_lower(trim(str(a, "scope", "workspace")));
                 if (!scope.empty() && scope != "workspace" && scope != "global") {
                     return json::obj({{"error", "scope must be workspace or global"}});
                 }
                 SkillRequest r;
                 r.action = str(a, "action");
                 r.name = str(a, "name");
                 r.description = str(a, "description");
                 r.content = str(a, "content");
                 r.global = scope == "global";
                 return manage_skill(env.workspace, home_dir(), r);
             },
             [](const json::Value& r) {
                 if (r.contains("error")) return "error: " + r.get("error").as_string();
                 return r.get("action").as_string() + " " + r.get("scope").as_string() + " skill " + r.get("name").as_string();
             },
             // It changes what later conversations are told, like a file write: it asks first unless approval is auto.
             [](const json::Value& a) {
                 const std::string scope = to_lower(trim(str(a, "scope", "workspace")));
                 return to_lower(str(a, "action")) + " " + (scope == "global" ? "global" : "workspace") + " skill " + str(a, "name");
             }});

    reg.add({"shell_exec",
             "Run a shell command (sh -c) in the workspace: builds (cmake, ninja, ndk-build, gradle), git, scripts. "
             "privileged=true runs it through the device privilege wrapper (rish/su/adb) for pm, am, cmd, dumpsys, "
             "settings, setprop. Background processes must redirect their output.",
             schema(json::obj({{"command", prop("string", "Command line")},
                               {"cwd", prop("string", "Working directory (default workspace root)")},
                               {"timeout_sec", prop("integer", "Timeout in seconds (default 120, max 3600)")},
                               {"privileged", prop("boolean", "Run with device shell privileges (default false)")}}),
                    {"command"}),
             [](const json::Value& a, ToolEnv& env) {
                 ShellExecOptions o;
                 o.command = str(a, "command");
                 o.cwd = str(a, "cwd");
                 o.timeout_sec = static_cast<int>(integer(a, "timeout_sec", 120));
                 o.privileged = boolean(a, "privileged", false);
                 o.cancel = env.cancel;
                 return shell_exec(env.shell, env.workspace, o);
             },
             [](const json::Value& r) {
                 if (r.contains("error")) return "error: " + r.get("error").as_string();
                 if (r.get("timed_out").as_bool()) return std::string("timed out");
                 return strf("exit %lld in %.1fs", static_cast<long long>(r.get("exit_code").as_int()),
                             static_cast<double>(r.get("elapsed_ms").as_int()) / 1000.0);
             },
             [](const json::Value& a) {
                 return std::string(boolean(a, "privileged", false) ? "run privileged: " : "run: ") + str(a, "command");
             }});

    reg.add({"app_control",
             "Manage apps for the build/test loop: launch (reports cold-start time), stop, install an APK (streams it, "
             "works from Termux), uninstall, clear data, info (version, SDKs, ABI, debuggable), list third-party apps.",
             schema(json::obj({{"action", enum_prop({"launch", "stop", "install", "uninstall", "clear", "info", "list"},
                                                    "What to do")},
                               {"package", prop("string", "Package name")},
                               {"apk", prop("string", "APK path for install")},
                               {"activity", prop("string", "Activity for launch (default: launcher activity)")}}),
                    {"action"}),
             [](const json::Value& a, ToolEnv& env) {
                 AppControlOptions o;
                 o.action = str(a, "action");
                 o.package = str(a, "package");
                 o.apk = str(a, "apk");
                 o.activity = str(a, "activity");
                 o.cancel = env.cancel;
                 return app_control(env.shell, env.workspace, o);
             },
             [](const json::Value& r) {
                 if (r.contains("error") && !r.get("launched").as_bool()) return "error: " + r.get("error").as_string();
                 if (r.contains("packages")) return strf("%zu packages", r.get("packages").size());
                 if (r.contains("total_time_ms")) {
                     return strf("launched %s in %lld ms (%s)", r.get("package").as_string().c_str(),
                                 static_cast<long long>(r.get("total_time_ms").as_int()),
                                 r.get("launch_state").string_or("?").c_str());
                 }
                 if (r.get("installed").as_bool()) return "installed " + r.get("apk").as_string();
                 if (r.contains("version_name")) {
                     return r.get("package").as_string() + " " + r.get("version_name").as_string();
                 }
                 return std::string("done");
             },
             [](const json::Value& a) -> std::string {
                 const std::string action = to_lower(str(a, "action"));
                 if (action == "install") return "install " + str(a, "apk");
                 if (action == "uninstall" || action == "clear") return action + " " + str(a, "package");
                 return {};
             }});

    return reg;
}

}  // namespace sledge::tools
