# Contributing to Sledge

Thanks for helping. Sledge is meant to stay small, dependency-free and honest about what it measures, and these notes explain how to keep it that way.

## Building and testing

```sh
cmake --preset host-release
cmake --build --preset host-release
ctest --test-dir build-host --output-on-failure

cmake --preset host-debug            # AddressSanitizer + UndefinedBehaviorSanitizer
cmake --build --preset host-debug
ctest --test-dir build-host-debug --output-on-failure

scripts/build-android.sh             # arm64-v8a, NDK r27+, API 33
scripts/deploy-adb.sh --tests        # run the unit tests on a connected device
```

Every change should build without warnings on both the host and the Android preset. `-DSLEDGE_WERROR=ON` turns warnings into errors.

## Ground rules

- **No third-party dependencies.** The C++ standard library, POSIX and the Android NDK system libraries only. OpenCL and Vulkan stay behind `dlopen`, so the build never needs vendor libraries.
- **Portable ARM64 baseline.** Keep `-march=armv8.2-a+dotprod+fp16`. Code that needs newer instructions such as `i8mm` goes in its own file with a function-level target attribute and a runtime `getauxval(AT_HWCAP2)` check.
- **Measurements must be real.** Parsers work on actual `dumpsys`, sysfs and logcat output. When a value cannot be read, report it as unknown (`null` in JSON) instead of guessing, and say why when it helps.
- **Expect locked-down devices.** Vendors restrict different nodes. Read files directly first, fall back to other nodes, and use the privileged path (`DeviceShell`) only for what needs it.
- **Keep the safety boundaries.** Tools with side effects need an approval rule in the registry (an extension's tools ask unless their manifest says they only read), file writes go through `Workspace::resolve`, Sledge's config file stays off limits to file tools and is never loaded as a skill, prompt, extension or package file, and the dashboard keeps its token and `Host` checks. Anything new that reads a file the user or a package supplies goes through `Workspace::is_private` first.

## Code style

- C++20, four-space indentation, lines up to about 120 columns, `snake_case` for functions and variables, `PascalCase` for types.
- Put pure parsing and analysis in functions that take strings and return values or JSON, and cover them in `tests/test_parsers.cpp` with real captured output. Sessions and branches, project instructions, the glob, git and todo tools, history operations, extensions, packages, the JSON-RPC server and agent-loop behavior against a scripted model server belong in `tests/test_omp_features.cpp`; the tests there that drive the command line run the built `sledge` binary with `HOME` pointed at a scratch directory.
- Comments explain why, not what. Keep headers short and focused.
- Errors that reach the model or the user should say what failed and what to do about it.

## Adding a tool

1. Write the function in `src/tools/`, returning `json::Value`. Put an `"error"` key in the result on failure.
2. Register it in `src/tools/registry.cpp` with a description written for the model, a JSON schema, a one-line summary for the terminal, and an approval rule if it changes anything.
3. Add tests for its parsing and analysis.
4. Mention it in the README if users can call it directly.

## Reporting device issues

Open an issue with the device model, Android version, how Sledge was run (`adb shell`, Termux, Termux with `rish`, root) and the output of:

```sh
sledge probe --json
```

For frame pacing or thermal problems, also attach `sledge fps <package> --json` or `sledge thermals --json`.

## Pull requests

Keep each pull request to one topic, describe how you tested it (host, device model) and include before/after numbers for anything that affects measurements.

By contributing, you agree that your work is released under the MIT License in `LICENSE`.
