// Runs commands on the Android device with the configured privilege:
//
//   direct  run as the current user (adb shell = uid 2000, root, or an app uid)
//   rish    Shizuku's `rish -c` wrapper: shell-uid access from Termux, no root
//   su      `su -c` on rooted devices
//   adb     development mode on macOS/Linux: every command and file read goes
//           through `adb shell` to an attached device
#pragma once

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/process.hpp"

namespace sledge {

enum class Privilege { Direct, Rish, Su, Adb };

std::optional<Privilege> parse_privilege(std::string_view name);
const char* privilege_name(Privilege p);

struct ShellConfig {
    Privilege mode = Privilege::Direct;
    std::string rish_path = "rish";
    std::string su_path = "su";
    std::string adb_path = "adb";
    std::string adb_serial;
};

// Picks a mode for "auto": direct when already root/shell, rish when Shizuku's
// wrapper is installed, otherwise direct.
Privilege auto_privilege(const ShellConfig& cfg);

class DeviceShell {
public:
    explicit DeviceShell(ShellConfig cfg = {});

    const ShellConfig& config() const { return cfg_; }
    Privilege mode() const { return cfg_.mode; }
    bool remote() const { return cfg_.mode == Privilege::Adb; }
    // True when an Android userspace is reachable (running on Android, or adb mode).
    bool has_android() const;

    // The full local command line for `command` under the configured privilege.
    std::string wrap(std::string_view command) const;
    proc::Result run(std::string_view command, proc::Options options = {}) const;

    std::optional<std::string> read_file(const std::string& path) const;
    // Reads many small sysfs/procfs files: direct reads first, then one batched
    // privileged `cat` for whatever the current uid could not open.
    std::map<std::string, std::string> read_files(const std::vector<std::string>& paths) const;
    std::vector<std::string> list_dir(const std::string& path) const;

    std::string getprop(std::string_view name) const;
    std::vector<std::pair<std::string, std::string>> getprops() const;

    // uid of commands run through run() (0 root, 2000 shell, >=10000 app).
    int effective_uid() const;

private:
    bool can_escalate() const { return cfg_.mode != Privilege::Direct; }

    ShellConfig cfg_;
};

// Parses `getprop` output lines of the form "[key]: [value]".
std::vector<std::pair<std::string, std::string>> parse_getprop_output(std::string_view text);

}  // namespace sledge
