// OpenCL and Vulkan driver details, loaded with dlopen so the build needs no
// vendor SDKs. Probing runs in a child process (`sledge __gpu-probe`) so a
// misbehaving driver cannot take the agent down.
#pragma once

#include "core/json.hpp"

namespace sledge::tools {

json::Value probe_opencl();
json::Value probe_vulkan();

// Runs probe_opencl() + probe_vulkan() in a subprocess of this executable.
json::Value probe_gpu_apis_isolated(int timeout_ms = 20000);

// Entry point for the hidden `__gpu-probe` subcommand.
int run_gpu_probe_child();

}  // namespace sledge::tools
