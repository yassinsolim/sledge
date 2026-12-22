// Headless mode: `sledge rpc` serves the agent over standard input and output, one JSON document per line, for
// editors, scripts and other programs that want to drive Sledge without a terminal.
//
// Requests, one per line on stdin:      {"id": 1, "method": "prompt", "params": {"text": "..."}}
// Responses, one per line on stdout:    {"id": 1, "result": {...}}  or  {"id": 1, "error": {"code": -32601, "message": "..."}}
// While a `prompt` runs, events stream before its response (they carry no "id"; requests are handled in order):
//
//   {"event":"turn","turn":1}
//   {"event":"reasoning","text":"..."}                  the model's thinking, as it arrives
//   {"event":"content","text":"..."}                    the answer, as it arrives
//   {"event":"tool_start","call_id":"...","name":"read_file","arguments":{...}}
//   {"event":"tool_end","call_id":"...","name":"read_file","ok":true,"summary":"...","elapsed_ms":12}
//   {"event":"notice","text":"..."}                     warnings: not saved, not approved, stopped at max_turns
//
// Methods:
//   prompt     {"text": "..."}                  -> {"answer","turns","tool_calls","session_id","cancelled","max_turns_reached"}
//   status                                      -> model, session_id, messages, tools, extensions, skills, ...
//   compact                                     -> characters and messages before and after
//   branch     {"label": "...", "turn": N}      -> forks the session (both parameters optional); {"session_id", "parent_session", ...}
//   clear                                       -> a new conversation; {"session_id"}
//   list_tools                                  -> {"tools": [{"name", "description"}]}
//   shutdown                                    -> {"ok": true}, then the process exits
//
// A line that is not JSON, not an object with a "method", or names an unknown method gets an error response
// (id null when the request had none). End of input exits cleanly, like `shutdown`.
//
// The server never asks questions: with approval mode `ask` a tool call that needs approval is refused (and
// announced in a notice); start it with --yes (or approval `auto`) to let the agent run them.
#pragma once

#include <atomic>
#include <string>

#include "agent/config.hpp"
#include "core/device_shell.hpp"
#include "tools/registry.hpp"
#include "tools/workspace.hpp"

namespace sledge::server {

struct RpcOptions {
    std::string sessions_dir;  // where conversations are saved; empty: not saved
};

// Serves requests read from `in_fd` until end of input, a `shutdown` request, or `stop`. Responses and events go to
// `out_fd`. `stop` is also the agent's cancel flag, so setting it (Ctrl+C) ends a running prompt; it is set here when
// the client stops reading. Returns the process exit code: 0 after `shutdown` or end of input, 130 when stopped, 1
// when the output could not be written.
int run_rpc(const Config& cfg, const DeviceShell& shell, const tools::ToolRegistry& registry,
            const tools::Workspace& workspace, const RpcOptions& options, int in_fd, int out_fd,
            std::atomic<bool>& stop);

}  // namespace sledge::server
