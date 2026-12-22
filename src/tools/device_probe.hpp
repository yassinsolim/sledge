// Device inventory: build props, CPU clusters, Adreno GPU and driver APIs,
// memory, storage, battery, thermals, displays and privilege mode.
#pragma once

#include <string>
#include <string_view>

#include "core/device_shell.hpp"
#include "core/json.hpp"

namespace sledge::tools {

struct ProbeOptions {
    bool gpu_api = true;  // OpenCL/Vulkan driver queries (in a child process)
};

json::Value probe_device(const DeviceShell& sh, const ProbeOptions& options = {});
std::string format_probe(const json::Value& probe);

// Short one-line description for prompts and dashboards ("AYN Thor, SM8550, Android 13").
std::string device_summary(const DeviceShell& sh);

// Parsers exposed for tests.
json::Value parse_meminfo(std::string_view text);
json::Value parse_display_info(std::string_view dumpsys_display);
std::string identity_name(int uid, bool termux, bool via_rish);
// "196610" -> "3.2"
std::string decode_gles_version(std::string_view prop);

}  // namespace sledge::tools
