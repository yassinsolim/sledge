// System prompt for Android native development and game optimization.
#pragma once

#include <string>

#include "agent/config.hpp"

namespace sledge::agent {

struct PromptContext {
    std::string device;     // "AYN Thor, SM8550, Android 13"
    std::string privilege;  // how device commands run
    std::string workspace;
    std::string extra;      // user additions from the config
};

std::string build_system_prompt(const PromptContext& ctx);
std::string describe_privilege(const ShellConfig& shell);

}  // namespace sledge::agent
