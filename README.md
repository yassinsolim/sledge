# Sledge

Sledge is an Android native development and game optimization agent that runs on the device itself. It is one C++20 binary with no third-party dependencies, so it works from Termux, from `adb shell`, or through Shizuku's `rish`, with no computer, Node or Python involved.

It measures what a game is actually doing on a handheld (frame pacing percentiles, temperatures and clock caps, Perfetto traces, crash logs) and gives those measurements to a language model, local or hosted, that can also edit your C++/GLSL/Vulkan code, rebuild it with the NDK, reinstall the APK and measure again.

Sledge is developed on an AYN Thor Max (Snapdragon 8 Gen 2, Adreno 740, Android 13) and also targets the Retroid Pocket Flip 2 (Snapdragon 865, Adreno 650). Other arm64 devices on Android 13 or newer should work.

- **One binary.** About 1.6 MB for arm64, stripped, with libc++ linked in. OpenCL and Vulkan are loaded with `dlopen` at runtime, so building needs no vendor libraries.
- **No dependencies.** Its own JSON parser and HTTP/1.1 client and server on POSIX sockets. HTTPS requests go through the system `curl`, so the binary carries no TLS stack or CA bundle.
- **Real measurements.** Frame times from `gfxinfo` or SurfaceFlinger with exact p50/p90/p95/p99, jank against both the 60 Hz and 120 Hz budgets, thermal zones with throttling detection, Perfetto traces set up for games, and logcat with crashes, ANRs and Vulkan/GLES errors pulled out.
- **Any model.** A local OpenAI-compatible server such as [Fenrir](https://github.com/yassinsolim/fenrir) or `llama-server`, or Claude, GPT, Gemini and OpenRouter. Native `tool_calls`, Qwen-style `<tool_call>` XML and Muse Glimmer's `<atem:function_calls>` blocks all work, and the model's thinking (`reasoning_content` or `<think>`) is shown apart from its answer.
- **A coding-agent harness.** Conversations are saved as JSONL and can be resumed, `AGENTS.md` and `SLEDGE.md` instructions go into the system prompt, and the agent finds files with `glob_files`, reads them by line range, edits them, checks `git_status` and `git_diff`, and keeps a `todo_list` checklist that you watch live in the terminal and on the dashboard.
- **Dual-screen dashboard.** `sledge serve` puts live thermals, clocks, FPS percentiles and the chat on the Thor's 3.92" bottom screen while the game runs on the 6" top screen.

## Contents

- [Architecture](#architecture)
- [Build](#build)
- [Run it on the device](#run-it-on-the-device)
- [Commands](#commands)
- [Sessions, project instructions and the checklist](#sessions-project-instructions-and-the-checklist)
- [Models](#models)
- [Dual-screen workflow on the AYN Thor](#dual-screen-workflow-on-the-ayn-thor)
- [Configuration](#configuration)
- [Safety](#safety)
- [Tests](#tests)
- [Project layout](#project-layout)

## Architecture

```text
  sledge probe, fps,     sledge serve                    sledge ask
  thermals, trace,       web dashboard                   sledge chat
  logcat, tool           HTTP/1.1 + SSE                       |
        |                     |                               v
        |                     |   chat            +-------------------------+
        |                     +------------------>|       Agent loop        |
        |                     |                   |  tool calls, approvals  |
        |                     |                   |     context budget      |
        |                     | live telemetry    +---+---------------+-----+
        |                     |                       |               |
        |                     |           tool calls  |               | messages
        |                     |                       |               |
        v                     v                       |               v
  +---------------------------------------------+     |   +----------------------------+
  | Tools                                       |<----+   | LLM client                 |
  |   device_probe     frame_stats              |         |   OpenAI tool_calls + SSE  |
  |   thermal_watch    perfetto_capture         |         |   Qwen <tool_call> XML     |
  |   logcat_inspect   app_control              |         |   Muse <atem:...> XML      |
  |   read/write/edit/list/glob/grep, shell_exec|         |   Anthropic Messages       |
  |   git_status, git_diff, todo_list           |         +-----+---------------+------+
  +----------------------+----------------------+               |               |
                         v                               http:// socket   https:// curl
      +-------------------------------------+                   |               |
      |             DeviceShell             |                   v               v
      |      direct | rish | su | adb       |            Fenrir or        OpenAI, Anthropic,
      +------------------+------------------+            llama-server     Gemini, OpenRouter
                         |                               127.0.0.1:8080
                         v
          getprop, dumpsys, /sys, /proc,
             perfetto, logcat, am, pm
```

The measurement commands call the tools directly. `ask`, `chat` and the dashboard's chat run the agent loop, which sends the conversation and tool schemas to the model, runs the tool calls it gets back, and repeats until the model answers without calling a tool. Every device command goes through `DeviceShell`, which adds `rish -c`, `su -c` or `adb shell` as configured. See [docs/architecture.md](docs/architecture.md) for the details.

## Build

Requirements: CMake 3.25 or newer, Ninja, a C++20 compiler, and the Android NDK r27 or newer for the device build.

### macOS or Linux (development)

```sh
cmake --preset host-release
cmake --build --preset host-release
ctest --test-dir build-host --output-on-failure
```

The host build runs every parser, the agent loop and the dashboard. With `--privilege adb` it also drives a USB-connected device through `adb shell`, which is handy while developing. `cmake --preset host-debug` builds with AddressSanitizer and UndefinedBehaviorSanitizer.

### Android arm64

```sh
scripts/build-android.sh
# or, equivalently:
cmake --preset android-arm64
cmake --build --preset android-arm64
```

The result is `build-android/sledge`. The NDK comes from `--ndk PATH`, `ANDROID_NDK_HOME`, or the newest NDK in the usual Android SDK, Homebrew and Android Studio locations. The build targets `arm64-v8a` at API 33 with `-march=armv8.2-a+dotprod+fp16`, a baseline that covers both the Snapdragon 865 and the 8 Gen 2.

## Run it on the device

There are three ways to run Sledge on Android. They differ in what the device tools are allowed to see.

### adb shell

```sh
scripts/deploy-adb.sh                          # pushes build-android/sledge to /data/local/tmp
adb shell /data/local/tmp/sledge probe
adb shell -t /data/local/tmp/sledge chat       # -t gives chat a terminal
```

`adb shell` runs as the shell user (uid 2000), which can read `dumpsys`, run `perfetto` and see most of `/sys`. `deploy-adb.sh --tests` also runs the unit tests on the device, `--forward` forwards the dashboard port to your computer, and `--build` cross-compiles first.

### Termux, no computer

Install Termux from F-Droid or its GitHub releases, then:

```sh
pkg install git
git clone https://github.com/yassinsolim/sledge
cd sledge
bash scripts/install-termux.sh
```

The script installs `clang`, `cmake`, `ninja` and `curl`, builds Sledge with Termux's own compiler, runs the tests and installs `sledge` into `$PREFIX/bin`. To skip compiling on the phone, push a cross-compiled binary from a computer with `scripts/deploy-adb.sh --sdcard`, then run `bash scripts/install-termux.sh --binary /sdcard/Download/sledge` in Termux.

On its own, Termux runs as an ordinary app. Android hides most thermal and clock nodes, `dumpsys` and `perfetto` from apps, so most device tools need Shizuku.

### Termux with Shizuku

[Shizuku](https://shizuku.rikka.app/) runs a shell-user service that you can start on the device with wireless debugging, with no root and no computer. Its `rish` command gives Termux the same access as `adb shell`. Once `rish` is on Termux's `PATH`, Sledge uses it automatically. Setup takes a few minutes: [docs/shizuku-setup.md](docs/shizuku-setup.md).

> **Status:** the `rish` mode is supported by design (device commands are wrapped in `rish -c` and run as the same shell user as the `adb shell` path), but it has not been tested on live Shizuku hardware yet. Reports are welcome.

### Privilege modes

| `--privilege` | Device commands run as | Use it for |
| --- | --- | --- |
| `auto` (default) | `direct` when already root or shell, `rish` when it is on `PATH`, otherwise `direct` | everyday use |
| `direct` | the current user | `adb shell`, a root shell |
| `rish` | shell (uid 2000) through Shizuku | Termux without root |
| `su` | root through `su -c` | rooted devices |
| `adb` | shell on a device attached to this computer | developing on macOS or Linux |

Sledge reads sysfs and procfs files directly first and only sends what the current user cannot open through the privileged wrapper, batched into one call.

## Commands

```text
sledge probe [--json] [--no-gpu-api]
sledge fps [package] [--reset] [--wait-sec N] [--source auto|gfxinfo|surfaceflinger] [--json]
sledge thermals [--duration N] [--interval-ms M] [--json]
sledge trace [package] [--duration N] [--out file.pftrace] [--buffer-mb N] [--print-config]
sledge logcat [--pkg P] [--tag T] [--priority V|D|I|W|E|F] [--lines N] [--errors-only] [--json]
sledge ask "<prompt>" [--json] [--no-session]
sledge chat [--continue | --session ID] [--no-session]
sledge sessions [--json]
sledge serve [--host 127.0.0.1] [--port 8787] [--open] [--display N] [--no-token] [--no-session]
sledge tools [--json]
sledge tool <name> ['{"json":"args"}']
sledge config [show|init|path]
```

Global options: `--privilege`, `--profile`, `--provider`, `--api-url`, `--model`, `--tool-mode`, `--reasoning-effort low|medium|high|xhigh`, `--workspace`, `--unrestricted`, `--approval ask|auto|deny` (`-y` is `--approval auto`), `--config`, `--adb-serial`, `--no-color`. Run `sledge help` for the full list.

**`probe`** prints the device inventory: model, SoC and build, CPU clusters with core types and their minimum, maximum, current and capped clocks, Adreno GPU clocks and load, OpenCL, Vulkan and GLES driver versions, memory, storage, battery and charging state, thermal zones, displays, and the privilege mode. The OpenCL and Vulkan queries run in a child process, so a misbehaving driver cannot take Sledge down; `--no-gpu-api` skips them.

**`fps`** samples an app for `--wait-sec` seconds (default 5) and reports the frame count, average FPS, frame-time p50, p90, p95 and p99, and the share of frames over 16.67 ms (the 60 Hz budget) and over 8.33 ms (the 120 Hz budget, which is what matters on a 120 Hz handheld), plus a thermal and clock snapshot taken at the end. Without a package it measures the app on screen. Frames come from `dumpsys gfxinfo <package> framestats` for regular UI, or from SurfaceFlinger present timestamps for Vulkan and GLES games that draw to a `SurfaceView`, which gfxinfo cannot see. `--source auto` switches to SurfaceFlinger when it sees clearly more frames than gfxinfo, which is the case for most games. `--reset` clears both counters first.

**`thermals`** samples every thermal zone and the CPU and GPU clocks every `--interval-ms` (default 1000) for `--duration` seconds (default 10), printing each sample as it goes. The report has peak and mean temperatures per sensor group (CPU, GPU, skin, battery and others) and flags throttling: a cluster's `scaling_max_freq` dropping during the window, the Adreno thermal power level rising, or active CPU and GPU cooling devices.

**`trace`** records a Perfetto system trace for `--duration` seconds (default 10) with scheduling, CPU and GPU frequency, CPU idle, the `gfx`, `view`, `dalvik` and related atrace categories for the target app, SurfaceFlinger frame timeline, process memory and power counters. The trace is written to `/data/misc/perfetto-traces` and copied to `--out`, or to `~/sledge-traces/` when running through `rish`, `su` or `adb`. Open it at [ui.perfetto.dev](https://ui.perfetto.dev). `--print-config` prints the trace config without recording.

**`logcat`** reads the recent log (`logcat -d`), filtered by package, tag and priority, and lists what it found: native crashes with their signal and backtrace (`SIGSEGV`, `SIGABRT`), Java crashes, ANRs, Vulkan and GLES errors, GPU faults and low-memory kills.

**`ask`** runs the agent once on a prompt (`-` reads the prompt from standard input) with all tools available. **`chat`** is the interactive version. The model's thinking appears dimmed under a `thinking` heading while it streams, the `todo_list` checklist is redrawn whenever the agent changes it, and these commands work inside:

| Command | Does |
| --- | --- |
| `/status` | model and tool mode, reasoning effort, session id and file, context use with a bar, turns, tool calls, todo progress, loaded `AGENTS.md` files |
| `/sessions` | list saved conversations |
| `/resume <id>` | continue a saved conversation (a unique start of the id or a file path will do) |
| `/save <path>` | write the conversation as JSONL |
| `/export <path.md>` | write a Markdown transcript: prompts, thinking in collapsed blocks, tool calls with their summaries, the todo list |
| `/compact` | shrink the context now and report characters and messages before and after |
| `/skills` | list the skills the model can load with `read_skill` |
| `/prompts` | list prompt templates |
| `/prompt <name> [args]` | run a prompt template as your message (`/<name> [args]` works too when no built-in command has that name) |
| `/undo` | remove the last prompt and everything after it; the todo list goes back with it |
| `/thinking [on\|off]` | show the model's thinking, or fold it into a one-line summary |
| `/reasoning [low\|medium\|high\|xhigh]` | show or set the reasoning effort (`off` returns to the model's default) |
| `/probe` | device inventory |
| `/fps [package] [seconds]` | frame pacing of an app (default: the app on screen, 5 s) |
| `/thermals [seconds]` | temperatures and throttling |
| `/logcat [package]` | errors, crashes and graphics problems |
| `/model [name or profile]` | show or switch the model |
| `/approve ask\|auto\|deny` | approval for shell commands and file writes |
| `/tools` | list the agent's tools |
| `/clear` | start a new conversation (the old one stays saved) |
| `/quit` | exit (Ctrl+D works too) |

**`serve`** starts the dashboard; see the [dual-screen workflow](#dual-screen-workflow-on-the-ayn-thor).

**`tool`** runs a single agent tool and prints its JSON, which is useful for scripts:

```sh
sledge tool frame_stats '{"package":"com.example.game","wait_sec":10}'
sledge tool thermal_watch '{"duration_sec":60,"interval_ms":500}'
```

The agent's tools are `device_probe`, `frame_stats`, `thermal_watch`, `perfetto_capture`, `logcat_inspect`, `read_file`, `write_file`, `edit_file`, `list_files`, `glob_files`, `grep_files`, `git_status`, `git_diff`, `todo_list`, `shell_exec` and `app_control` (launch with cold-start time, stop, install, uninstall, clear data, package info). `sledge tools` describes each one.

- **`read_file`** takes `offset` (1-based, negative counts from the end: `-50` is the last 50 lines) and `limit`, and returns `next_offset` to continue where it stopped.
- **`glob_files`** finds files by pattern, newest first. A pattern without a `/` (`*.cpp`) matches names at any depth; one with a `/` (`src/**/*.glsl`) matches paths below the search directory, where `**` stands for any number of directories. `{a,b}` alternatives work (`*.{cpp,h}`). `.git`, `build*`, `node_modules` and similar directories are skipped.
- **`git_status`** and **`git_diff`** are read-only views of the workspace repository (branch, ahead and behind, changed files; unified diff or `--stat`, staged, against a revision or limited to a path), so the model can look at its own changes without a shell command that needs approval.
- **`todo_list`** is the agent's checklist: `init` writes the plan, `start` and `done` move a task along (by id or by name), `add` appends a task it discovered, `view` shows the list. Small local models stay on track with a plan they wrote down; you see it live.

## Sessions, project instructions and the checklist

### Sessions

Every conversation is saved as it happens, one JSONL file per session, in `~/.sledge/sessions/<id>.jsonl` (`$XDG_DATA_HOME/sledge/sessions/` when that variable is set). The directory is mode 700 and the files mode 600, because transcripts hold tool output. The first line describes the session and every message, tool result, `/undo` and model change is appended after it, so a crash costs at most the last line. Ids are the local start time plus four hex digits, such as `20261222-153045-a1b2`.

```sh
sledge sessions                  # id, last change, model, turns and first prompt of every session
sledge chat --continue           # resume the newest session of this workspace (else the newest overall, with a note)
sledge chat --session 20261222   # resume by id; a unique start of the id is enough
sledge chat --no-session         # do not save this conversation
```

`--no-session` (also on `ask` and `serve`) or `"save_sessions": false` turns saving off. The dashboard saves its conversation the same way and lists the saved ones under **Sessions**.

### Project instructions

Sledge reads `AGENTS.md` and `SLEDGE.md` from the workspace root, and the same names from `~/.sledge/`, and adds them to the system prompt under a `Project context` heading. The global files come first, so the project has the last word. Together they are capped at 16 KiB: a longer file is cut at a line boundary with a note, and files that no longer fit are left out. A file that is reachable under both names (a symlink) is loaded once. `/status` lists what was loaded, and `chat` names the files when it starts. Sledge's own config file, which holds API keys, is never loaded this way, not even through a symlink or hard link named `AGENTS.md`; `git_diff` leaves it out of diffs for the same reason.

### Skills and prompt templates

`~/.sledge/skills/<name>/SKILL.md` and `<workspace>/.sledge/skills/<name>/SKILL.md` are skills: Markdown with `name:` and `description:` frontmatter. The system prompt lists them in a compact `<skills>` catalog (name and one line), and the model loads one with the `read_skill` tool when a task matches. A workspace skill replaces a global one of the same name; `/skills` lists them.

`~/.sledge/prompts/<name>.md` and `<workspace>/.sledge/prompts/<name>.md` are prompt templates (optional `description:` frontmatter). `/prompt <name> [args]`, or just `/<name> [args]`, sends the template as your message with `$ARGUMENTS` replaced by the arguments, or the arguments appended when the template has no `$ARGUMENTS`. Both kinds skip Sledge's private config file, links to it included.

A resumed session whose last turn was cut off mid tool call (the process was killed) gets an `[interrupted: ...]` result for every call that has none, so the next request is valid; the tools are not run again.

### The checklist

For multi-step work the system prompt tells the model to write a plan with `todo_list`, mark each task `start` and `done` as it goes, and `add` tasks it discovers. The list lives in the conversation: `/undo` and `/resume` restore it from the saved tool results. The terminal prints it after every change, and the dashboard shows a progress pill (`1/3 · Fix the shader`) that expands to the full list.


## Models

### Fenrir on the device

With no configuration, Sledge talks to `http://127.0.0.1:8080/v1/chat/completions`, which is where [Fenrir](https://github.com/yassinsolim/fenrir) listens by default. Start Fenrir's server in one Termux session and Sledge in another:

```sh
sledge chat
```

The local provider defaults to `tool_mode: xml`, which works with any server: the tool schemas go into the system prompt and the model answers with `<tool_call>{"name": ..., "arguments": ...}</tool_call>` blocks. Sledge also accepts Qwen3-Coder `<function=...>` blocks, Muse Glimmer `<atem:function_calls>` blocks, fenced or bare JSON calls, and strips `<think>` reasoning from the answer, which covers the formats small local models tend to produce. A server that implements the OpenAI `tools` field (`llama-server --jinja`, or a Fenrir build with tool support) can use `--tool-mode native` instead. Fenrir loads its model on the first request, so the first reply includes the load time.

### Muse Glimmer 1.5 and reasoning models

Muse Glimmer 1.5 writes tool calls as `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">value</atem:parameter></atem:invoke></atem:function_calls>`. Sledge parses that wherever it appears in a reply, in either tool mode: several `invoke` elements in one block, a block that arrives split across streamed chunks, and the `<|start|>assistant to=...<|message|>` header and `<|eom|>` token that Muse puts around it. XML entities in values are decoded (`&lt;`, `&amp;`, `&#47;`). When the request offered the tool schemas, a parameter typed `string` keeps its text exactly, even if that text looks like a number or like JSON, and `integer`, `boolean`, `array` and `object` parameters are read as those types. Without a schema a value is guessed: `true`, `false`, `null`, numbers that survive a round trip, and JSON arrays and objects are typed, everything else stays text. A reply that stops in the middle of a call (`max_tokens`) goes back to the model as an error that says so, so it can repeat the call with less text.

The model's thinking is read from `reasoning_content` (streamed deltas and whole messages) or from `<think>...</think>` in the text, including output where the chat template opened the tag in the prompt and only `</think>` appears. The terminal shows it dimmed, the dashboard in a collapsible block, and sessions and Markdown exports keep it. It is never sent back to the model. `/thinking off` folds it into a one-line summary.

`--reasoning-effort low|medium|high|xhigh` (also `SLEDGE_REASONING_EFFORT`, the `reasoning_effort` key in the config file or a profile, `/reasoning` in chat, and the selector on the dashboard) is sent as `reasoning_effort` in OpenAI-style requests. Most servers ignore a field they do not know; leave it unset for one that rejects it. The Anthropic provider does not send it.

### llama-server

`llama-server` from llama.cpp supports native tool calls when started with `--jinja`:

```sh
llama-server -m model.gguf --port 8081 --jinja
sledge --profile llama-server chat
```

### Hosted APIs

```sh
export ANTHROPIC_API_KEY=...
sledge --profile claude chat

export OPENAI_API_KEY=...
sledge --profile gpt ask "Why does com.example.game stutter after five minutes?"

# Any OpenAI-compatible endpoint:
SLEDGE_API_URL=https://example.com/v1 SLEDGE_API_KEY=... SLEDGE_MODEL=my-model sledge chat
```

The `claude`, `gpt`, `gemini` and `openrouter` profiles come from the config template that `sledge config init` writes; edit their model names there. Providers: `local`, `openai`, `anthropic` (Messages API), `openrouter`, `gemini` (through its OpenAI-compatible endpoint) and `custom`. HTTPS requests run through `curl`, which Termux provides (`pkg install curl`). Plain `adb shell` usually has no `curl`, so use a local model there, or run Sledge on your computer with `--privilege adb`.

## Dual-screen workflow on the AYN Thor

The AYN Thor has a 6" screen on top and a 3.92" screen on the bottom. The idea is to play on the top screen and watch the game's numbers on the bottom one.

1. Start the model server if you use a local model, for example Fenrir in a Termux session.
2. Find the bottom screen's display id. `sledge probe` lists every display as `#<id> <name> <width>x<height> @ <rate> Hz`.
3. Start the dashboard and open it on that display:

   ```sh
   sledge serve --open --display <id>
   ```

   Without `--open`, open the printed `http://127.0.0.1:8787/#token=...` URL in any browser yourself.
4. Launch the game on the top screen.

The **Live** tab detects the game on screen (or takes a package name), and **Start** begins a rolling FPS measurement with p50, p95 and p99 frame times, jank over 8.33 ms and 16.67 ms, and a frame-time graph. Below that are CPU, GPU, skin and battery temperatures with a short history, throttling status, and per-cluster and GPU clocks, refreshed every second. The **Chat** tab is the agent, with shortcuts such as "Is it thermal throttling?" and "Why is it stuttering?", and buttons to approve or deny commands and file edits. The model's thinking appears in collapsible blocks that fold once the answer starts. A pill above the chat shows the agent's `todo_list` progress and the task in flight (tap it for the whole checklist). Next to it are the reasoning-effort selector, a **Thinking** toggle, **Compact** (shrinks the context and reports what it removed), **Sessions** (lists saved conversations and resumes one) and **Clear**. Reloading the page restores the conversation and the checklist.

The page has no external fonts, scripts or images, so it works offline. To watch from a computer instead, run `scripts/deploy-adb.sh --forward`, start `adb shell /data/local/tmp/sledge serve`, and open the printed URL on the computer.

## Configuration

`sledge config init` writes a commented template to `~/.config/sledge/config.json` (or `$XDG_CONFIG_HOME/sledge/config.json`, or `$SLEDGE_CONFIG`). When `$HOME` is not writable, as under `adb shell`, Sledge uses `/data/local/tmp` as its home. Comments and trailing commas are allowed in the file. `sledge config show` prints the effective settings with keys redacted.

Settings are applied in this order, later ones winning: the config file, the selected profile, environment variables, command-line flags.

| Environment variable | Meaning |
| --- | --- |
| `SLEDGE_PROVIDER` | `local`, `openai`, `anthropic`, `openrouter`, `gemini` or `custom` |
| `SLEDGE_API_URL` | chat endpoint; a base URL such as `http://127.0.0.1:8080` is completed |
| `SLEDGE_API_KEY` | API key (otherwise `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` or `GEMINI_API_KEY`, by provider) |
| `SLEDGE_MODEL` | model name |
| `SLEDGE_TOOL_MODE` | `xml`, `native` or `auto` (xml for local servers, native for hosted APIs) |
| `SLEDGE_REASONING_EFFORT` | `low`, `medium`, `high` or `xhigh`, sent as `reasoning_effort` |
| `SLEDGE_PROFILE` | named profile from the config file |
| `SLEDGE_PRIVILEGE` | `auto`, `direct`, `rish`, `su` or `adb` |
| `SLEDGE_WORKSPACE` | directory the agent may write to |
| `SLEDGE_APPROVAL` | `ask`, `auto` or `deny` |
| `SLEDGE_ADB_SERIAL` | device for `--privilege adb` |
| `SLEDGE_CONFIG` | config file path |
| `XDG_DATA_HOME` | where sessions are saved: `$XDG_DATA_HOME/sledge/sessions` (default `~/.sledge/sessions`) |
| `NO_COLOR` | disable colored output |

API keys belong in the environment: set `api_key_env` to the variable's name rather than putting `api_key` in the file. Other config file keys: `max_tokens`, `temperature`, `stream`, `timeout_sec`, `headers` (extra HTTP headers), `reasoning_effort`, `rish_path`, `su_path`, `adb_path`, `max_turns` (default 24), `max_tool_output_chars`, `context_budget_chars`, `system_prompt_extra` (added to the system prompt), `show_reasoning` (show the model's thinking, default true), `save_sessions` (default true), `unrestricted_fs` and `profiles`.

## Safety

- **Approvals.** In the default `ask` mode, Sledge asks before running shell commands, writing or editing files, and installing, uninstalling or clearing apps. Measurements, file reads and app launches run without asking. `--approval auto` (or `-y`) runs everything, and `deny` refuses those calls and tells the model so.
- **Workspace.** File writes stay inside the workspace (the current directory, or `--workspace`) unless you pass `--unrestricted`. Reads may go anywhere, since the agent needs `/proc` and `/sys`.
- **Dashboard.** The server binds to `127.0.0.1` and requires a random token. The printed URL carries it in the fragment (`#token=...`), which browsers do not send to the server; the page moves it into session storage and clears it from the address bar. The server also checks the `Host` header to block DNS rebinding. Binding to any other address always requires the token, even with `--no-token`.
- **Keys.** Keep API keys in environment variables and point to them with `api_key_env` in the config file, as the template's profiles do. An inline `api_key` works too: `config init` creates the file with mode 600 and `config show` redacts keys. Either way, the agent's file tools (`read_file`, `grep_files`, `write_file`, `edit_file`) refuse to read, search or change Sledge's config file, including through symlinks and hard links, so a prompt injected through a log line or a source file cannot make the model print a stored key.

## Tests

```sh
ctest --test-dir build-host --output-on-failure
scripts/deploy-adb.sh --build --tests       # the same tests on the device
```

- `test_json`: parser and serializer round trips, escapes and UTF-8, number formats, malformed input, depth limits.
- `test_parsers`: gfxinfo framestats and SurfaceFlinger latency parsing with percentile and jank math, thermal zones and throttling detection, logcat crash, ANR and graphics error extraction, OpenAI and Anthropic request building, Qwen XML and OpenAI JSON tool-call parsing, config handling and the workspace tools.
- `test_net`: HTTP client and server, chunked encoding, Server-Sent Events, cancellation and timeouts, subprocesses, and the agent loop end to end against a scripted model server.
- `test_omp_features`: Muse Glimmer `<atem:function_calls>` parsing (scalars, multi-line strings, JSON arrays and objects, XML entities, damaged and split calls), `reasoning_effort` in config and requests, session JSONL save, load, undo, listing and lookup, `AGENTS.md` discovery and the 16 KiB cap, skills and prompt templates, interrupted tool-call repair on resume, the private-config guard for context files, skills, prompts and `git_diff`, `glob_files`, `read_file` ranges, `git_status` and `git_diff` in a real repository, `todo_list` state transitions, `/compact` and `/undo` on a resumed conversation, and the agent loop against a scripted model that streams `reasoning_content` and writes Muse-style calls.

## Project layout

```text
src/core/      JSON, HTTP/1.1 client and server, SSE, subprocesses, DeviceShell, terminal output
src/tools/     device_probe, gpu_info, frame_stats, thermal_watch, perfetto_capture,
               logcat_inspect, workspace (files, glob, git, shell, apps), todo, registry (tool schemas)
src/agent/     config, llm_client, tool_calls, prompts (system prompt, AGENTS.md), session, agent_loop
src/server/    web_ui (HTTP routes) and web_assets (the embedded page)
src/main.cpp   command line
tests/         unit and integration tests with a small built-in test harness
scripts/       build-android.sh, deploy-adb.sh, install-termux.sh
docs/          architecture.md, shizuku-setup.md
```

## License

MIT. See [LICENSE](LICENSE).
