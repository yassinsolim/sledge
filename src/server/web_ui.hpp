// Embedded dashboard: live thermals/clocks, FPS percentiles and agent chat in
// one page sized for a phone or the AYN Thor's 3.92" bottom screen.
#pragma once

#include <atomic>
#include <string>

#include "agent/config.hpp"
#include "core/device_shell.hpp"
#include "tools/registry.hpp"
#include "tools/workspace.hpp"

namespace sledge::server {

struct WebOptions {
    std::string host = "127.0.0.1";
    int port = 8787;
    std::string token;          // generated when empty and required
    bool require_token = true;
    bool open_browser = false;  // launch a browser on the device
    int display = -1;           // Android display id for the browser (dual-screen devices)
    std::string sessions_dir;   // where conversations are saved and resumed from; empty: not saved
};

// Blocks until `stop` becomes true. Returns a process exit code.
int run_web_ui(const Config& cfg, const DeviceShell& shell, const tools::ToolRegistry& registry,
               const tools::Workspace& workspace, const WebOptions& options, const std::atomic<bool>& stop);

// The single-page dashboard (HTML, CSS and JS in one document).
const char* index_html();

// Hosts allowed in the Host header for a server bound to `bind_host:port`
// (DNS-rebinding protection). Exposed for tests.
bool host_header_allowed(std::string_view host_header, std::string_view bind_host, int port);

}  // namespace sledge::server
