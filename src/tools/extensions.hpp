// Executable extensions: tools and hooks written as programs, in any language.
//
// An extension is a directory with an `extension.json` manifest and an executable:
//
//   <workspace>/.sledge/extensions/<name>/extension.json
//   ~/.sledge/extensions/<name>/extension.json
//   ~/.sledge/packages/<package>/extensions/<name>/extension.json
//
// An extension with the same name as one found earlier in that list is ignored, so the workspace overrides ~/.sledge
// and both override packages. A tool whose name is already taken (a built-in, or an extension that came first) is
// skipped with a warning; extensions can add tools but never replace one.
//
//   {
//     "name": "my_ext",                         // default: the directory name
//     "description": "One-line description",
//     "executable": "./run.sh",                 // relative to the extension directory
//     "timeout_sec": 30,                        // per call, 1-600 (default 30)
//     "tools": [{
//       "name": "my_tool",
//       "description": "What it does",
//       "parameters": { "type": "object", "properties": { ... } },   // JSON Schema
//       "mutating": true                        // see below
//     }],
//     "hooks": ["pre_tool", "post_tool"]
//   }
//
// Protocol. For every call the executable is started in the workspace directory (SLEDGE_WORKSPACE and
// SLEDGE_EXTENSION_DIR are set), receives one JSON request on stdin and answers with one JSON document on stdout
// (the whole output, or its last line when the program logs before answering; an empty answer is `{}`):
//
//   {"kind":"tool","tool":"my_tool","arguments":{...},"workspace":"/path"}
//     -> {"ok":true,"text":"...","data":{...}}  or  {"ok":false,"error":"..."}
//   {"kind":"hook","event":"pre_tool","tool":"read_file","arguments":{...},"workspace":"/path"}
//     -> {"allow":false,"reason":"..."} refuses the call; {"allow":true} or nothing lets it through
//   {"kind":"hook","event":"post_tool","tool":"read_file","arguments":{...},"result":{...},"ok":true,"summary":"..."}
//     -> ignored, except an optional {"notice":"..."} that is shown to the user
//
// A tool needs the user's approval unless the manifest says it does not change anything: "mutating": false or
// "read_only": true on the tool (or "read_only": true on the extension, for all its tools). A tool that says it
// mutates, or says both, needs approval, and approval mode `deny` refuses it like any other call that needs one.
// pre_tool and post_tool hooks run for every tool call, built-in tools included. A pre_tool hook that fails (cannot
// start, times out, answers nonsense) refuses the call.
//
// The executable must resolve, after following symbolic links, to a regular executable file inside the extension
// directory, and must not be one of the private files (Sledge's config with the API keys), also through a hard
// link. The manifest is held to the private-file rule too. Both checks run again before every start.
#pragma once

#include <string>
#include <vector>

#include "core/json.hpp"
#include "tools/registry.hpp"
#include "tools/workspace.hpp"

namespace sledge::tools {

inline constexpr const char* kHookPreTool = "pre_tool";
inline constexpr const char* kHookPostTool = "post_tool";
inline constexpr int kExtensionDefaultTimeoutSec = 30;
inline constexpr int kExtensionMaxTimeoutSec = 600;

struct ExtensionTool {
    std::string name;
    std::string description;
    json::Value parameters;  // JSON Schema object
    bool mutating = true;    // needs approval; false only when the manifest says so
};

struct Extension {
    std::string name;
    std::string description;
    std::string dir;         // the extension directory, symbolic links resolved
    std::string manifest;    // its extension.json
    std::string executable;  // as written in the manifest
    std::string source;      // "workspace", "global" or "package <name>"
    int timeout_sec = kExtensionDefaultTimeoutSec;
    std::vector<ExtensionTool> tools;
    std::vector<std::string> hooks;  // "pre_tool" and/or "post_tool"
};

struct ExtensionSet {
    std::vector<Extension> extensions;  // workspace first, then ~/.sledge, then packages
    std::vector<std::string> warnings;  // manifests that could not be used, and why
};

// Finds the usable extensions. `home` is the directory that holds `.sledge`; `guard` (may be null) supplies the
// private files. Reads manifests only; nothing is started.
ExtensionSet discover_extensions(const std::string& workspace_root, const std::string& home, const Workspace* guard);

// The path to start for `declared` in extension directory `dir`, after the checks above; empty, with `*error` set,
// when it fails them.
std::string resolve_extension_executable(const std::string& dir, const std::string& declared, const Workspace* guard,
                                         std::string* error);

struct ExtensionReply {
    bool ok = false;  // the program ran and left a usable answer
    std::string error;
    json::Value body;  // the JSON it answered with
};
// Starts the extension once with `request` on stdin and waits for its answer, within its timeout.
ExtensionReply call_extension(const Extension& ext, const json::Value& request, const ToolEnv& env);

// Adds the tools and hooks of `set` to `registry` and lists the extensions in it. Returns warnings for tools that
// had to be skipped.
std::vector<std::string> register_extensions(ToolRegistry& registry, const ExtensionSet& set);

}  // namespace sledge::tools
