# Sledge

Sledge is an Android native development and game optimization agent that runs on the device itself. It is one C++20 binary with no third-party dependencies, so it works from Termux, from `adb shell`, or through Shizuku's `rish`, with no computer, Node or Python involved.

It measures what a game is actually doing on a handheld (frame pacing percentiles, temperatures and clock caps, Perfetto traces, crash logs) and gives those measurements to a language model, local or hosted, that can also edit your C++/GLSL/Vulkan code, rebuild it with the NDK, reinstall the APK and measure again.

Sledge is developed on an AYN Thor Max (Snapdragon 8 Gen 2, Adreno 740, Android 13) and also targets the Retroid Pocket Flip 2 (Snapdragon 865, Adreno 650). Other arm64 devices on Android 13 or newer should work.

- **One binary.** About 1.6 MB for arm64, stripped, with libc++ linked in. OpenCL and Vulkan are loaded with `dlopen` at runtime, so building needs no vendor libraries.
- **No dependencies.** Its own JSON parser and HTTP/1.1 client and server on POSIX sockets. HTTPS requests go through the system `curl`, so the binary carries no TLS stack or CA bundle.
- **Real measurements.** Frame times from `gfxinfo` or SurfaceFlinger with exact p50/p90/p95/p99, jank against both the 60 Hz and 120 Hz budgets, thermal zones with throttling detection, Perfetto traces set up for games, and logcat with crashes, ANRs and Vulkan/GLES errors pulled out.
- **Any model, any provider.** A local OpenAI-compatible server such as [Fenrir](https://github.com/yassinsolim/fenrir), `llama-server` or Ollama, or 16 hosted providers: GitHub Copilot and OpenAI Codex (ChatGPT plan), both signed in with a code in the browser, Claude (API key or Pro/Max setup-token), GPT, Gemini, OpenRouter, Grok, DeepSeek, Groq, Mistral, Together, Fireworks, Cerebras, Kimi, GLM and any endpoint of your own. `sledge login` signs in right on the handheld and `/model provider/model` switches in the middle of a chat. Native `tool_calls`, Qwen-style `<tool_call>` XML and Muse Glimmer's `<atem:function_calls>` blocks all work, and the model's thinking (`reasoning_content` or `<think>`) is shown apart from its answer.
- **A coding-agent harness.** Conversations are saved as JSONL and can be resumed, `AGENTS.md` and `SLEDGE.md` instructions go into the system prompt, and the agent finds files with `glob_files`, reads them by line range, edits them, checks `git_status` and `git_diff`, and keeps a `todo_list` checklist that you watch live in the terminal and on the dashboard.
- **It learns.** The agent saves what it verified (a device quirk, a build step that works) as lessons that every later conversation starts with, turns procedures it worked out into skills, and knows it already runs on the device, so it never tries to reach it with `adb`.
- **Branches, extensions and packages.** `/branch` forks a conversation at any turn and `/tree` draws the family of branches, executable extensions add your own tools and `pre_tool` / `post_tool` hooks written in any language, and `sledge pkg install` brings skills, prompt templates and extensions from a directory or a git repository. `sledge rpc` serves the same agent over standard input and output, one JSON document per line, for editors and scripts.
- **Dual-screen dashboard.** `sledge serve` puts live thermals, clocks, FPS percentiles and the chat on the Thor's 3.92" bottom screen while the game runs on the 6" top screen.

## Quick Install (One Command, No PC Needed)

On Android (**Termux**), Linux, or macOS:

```sh
curl -fsSL https://raw.githubusercontent.com/yassinsolim/sledge/main/scripts/install.sh | bash
```

It downloads the prebuilt binary from the latest GitHub release (or builds from source if none matches), then launches the interactive **`sledge setup`** wizard (theme, provider login, model, fallback model, approval mode) and drops you straight into chat. After setup, just type **`sledge`** to start chatting, `/model` to switch models, `/setup` to change providers, `/settings` to tune preferences, or `/fallback` to configure automatic failover models.

## Contents

- [Architecture](#architecture)
- [Build](#build)
- [Run it on the device](#run-it-on-the-device)
- [Commands](#commands)
- [Sessions, project instructions and the checklist](#sessions-project-instructions-and-the-checklist)
- [Extensions and packages](#extensions-and-packages)
- [Headless mode](#headless-mode)
- [Models](#models)
- [Providers and sign-in](#providers-and-sign-in)
- [Dual-screen workflow on the AYN Thor](#dual-screen-workflow-on-the-ayn-thor)
- [Configuration](#configuration)
- [Safety](#safety)
- [Tests](#tests)
- [Project layout](#project-layout)

## Architecture

```text
  sledge probe, fps,     sledge serve                    sledge ask
  thermals, trace,       web dashboard                   sledge chat
  logcat, tool, pkg      HTTP/1.1 + SSE                  sledge rpc
                                                              |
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
  |   read_skill, extension tools               |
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

The measurement commands call the tools directly. `ask`, `chat`, `rpc` and the dashboard's chat run the agent loop, which sends the conversation and tool schemas to the model, runs the tool calls it gets back, and repeats until the model answers without calling a tool. Executable extensions add their tools to the same registry, and their `pre_tool` and `post_tool` hooks see every call. Every device command goes through `DeviceShell`, which adds `rish -c`, `su -c` or `adb shell` as configured. See [docs/architecture.md](docs/architecture.md) for the details.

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

Local development works out of the box: inside Termux, `shell_exec` runs commands with `$PREFIX/bin/sh`, so `git`, `clang`, `cmake`, `ninja`, `python`, `cargo`, `npm` and everything else `pkg install` brings are on its `PATH`. Outside Termux (`adb shell`, a root shell) it uses `/system/bin/sh`, and `/bin/sh` on a computer. The agent is told where it runs: on the device, in Termux or in an adb shell, it knows no computer is attached and never reaches for `adb`; with `--privilege adb` from a computer it is told the opposite.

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
sledge rpc [--no-session]
sledge sessions [--json]
sledge serve [--host 127.0.0.1] [--port 8787] [--open] [--display N] [--no-token] [--no-session]
sledge tools [--json]
sledge tool <name> ['{"json":"args"}']
sledge pkg list [--json]
sledge pkg install <dir-or-git-url> [--name NAME] [--force]
sledge pkg remove <name>
sledge login [provider] [--api-url URL] [--model NAME]
sledge logout [provider]
sledge providers [--json]
sledge models [provider] [--json]
sledge config [show|init|path]
sledge update [--check] [--force]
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
| `/extensions` | list executable extensions with their tools (marked when they ask for approval) and hooks, and the manifests that could not be loaded |
| `/packages` | list installed packages and what each provides |
| `/prompt <name> [args]` | run a prompt template as your message (`/<name> [args]` works too when no built-in command has that name) |
| `/undo` | remove the last prompt and everything after it; the todo list goes back with it |
| `/branch [label] [turn]` | fork the conversation into a new session that starts with the first `turn` exchanges (default: all) and continue there; `/fork` is the same |
| `/tree` | the branches of this conversation as a tree; `*` marks the active session, `/resume <id>` switches to any of them |
| `/thinking [on\|off]` | show the model's thinking, or fold it into a one-line summary |
| `/reasoning [low\|medium\|high\|xhigh]` | show or set the reasoning effort (`off` returns to the model's default) |
| `/probe` | device inventory |
| `/fps [package] [seconds]` | frame pacing of an app (default: the app on screen, 5 s) |
| `/thermals [seconds]` | temperatures and throttling |
| `/logcat [package]` | errors, crashes and graphics problems |
| `/model [name, profile or provider/model]` | show or switch the model; `/model openrouter/anthropic/claude-sonnet-4.5` switches provider and model in one go |
| `/models [provider]` | ask the provider which models it offers (`*` marks the one in use) |
| `/providers` | the 18 built-in providers with their auth status (`oauth`, `api_key`, `env`, `none`) and endpoint |
| `/login [provider]` | sign in: GitHub Copilot or OpenAI Codex with a code in the browser, or an API key; no name shows a numbered menu |
| `/logout [provider]` | forget a saved login |
| `/lessons [workspace\|global\|all]` | the lessons the agent saved |
| `/reflect [focus]` | ask the agent to review the session and save the lessons and skills worth keeping |
| `/approve ask\|auto\|deny` | approval for shell commands and file writes |
| `/tools` | list the agent's tools |
| `/clear` | start a new conversation (the old one stays saved) |
| `/quit` | exit (Ctrl+D works too) |

**`serve`** starts the dashboard; see the [dual-screen workflow](#dual-screen-workflow-on-the-ayn-thor).

**`rpc`** serves the agent over standard input and output; see [Headless mode](#headless-mode). **`pkg`** installs, lists and removes packages of skills, prompt templates and extensions; see [Packages](#packages).

**`tool`** runs a single agent tool and prints its JSON, which is useful for scripts:

```sh
sledge tool frame_stats '{"package":"com.example.game","wait_sec":10}'
sledge tool thermal_watch '{"duration_sec":60,"interval_ms":500}'
```

The agent's tools are `device_probe`, `frame_stats`, `thermal_watch`, `perfetto_capture`, `logcat_inspect`, `read_file`, `write_file`, `edit_file`, `list_files`, `glob_files`, `grep_files`, `git_status`, `git_diff`, `todo_list`, `shell_exec` and `app_control` (launch with cold-start time, stop, install, uninstall, clear data, package info), plus `read_skill` and the self-improvement tools `save_lesson`, `list_lessons` and `manage_skill`. `sledge tools` describes each one.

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

### Branches

`/branch [label] [turn]` (or `/fork`) forks the conversation into a new session and continues there. The branch starts with the first `turn` exchanges (user prompts) of the saved conversation: a trailing whole number is the turn, and without one the branch takes everything; the other words are the label. The new session records where it came from and becomes the active session. The parent file is only read, so it stays exactly as it was, `/resume <id>` brings it back, and either side can be continued without touching the other.

```text
> /branch try-vulkan 2
branched 20261222-153045-a1b2 from 20261222-100000-aaaa at turn 2 of 5  [try-vulkan]
```

The copy comes from the saved file, so a `/compact` in the running conversation does not shorten what the branch starts with. `/tree` draws the family of the active session from its oldest saved ancestor down, with each branch's label, the turn it started from and its number of turns, and a `*` in front of where you are:

```text
  20261222-100000-aaaa  5 turns  "Why does it stutter?"
  |-- 20261222-110000-bbbb  [lower-res]  from turn 1  3 turns
* `-- 20261222-153045-a1b2  [try-vulkan]  from turn 2  2 turns
```

Branching needs saved sessions (not `--no-session`) and at least one turn, and `/status` shows the branch you are on. A branch is an ordinary session file whose header has three more optional keys: `parent_session`, `branch_point` (how many of the parent's exchanges were copied) and `label`. Files written before branching existed do not have them and load unchanged. `sledge sessions --json` lists them, and the `branch` method of [headless mode](#headless-mode) does what `/branch` does.

### Project instructions

Sledge reads `AGENTS.md` and `SLEDGE.md` from the workspace root, and the same names from `~/.sledge/`, and adds them to the system prompt under a `Project context` heading. The global files come first, so the project has the last word. Together they are capped at 16 KiB: a longer file is cut at a line boundary with a note, and files that no longer fit are left out. A file that is reachable under both names (a symlink) is loaded once. `/status` lists what was loaded, and `chat` names the files when it starts. Sledge's own config file, which holds API keys, is never loaded this way, not even through a symlink or hard link named `AGENTS.md`; `git_diff` leaves it out of diffs for the same reason.

### Skills and prompt templates

`~/.sledge/skills/<name>/SKILL.md` and `<workspace>/.sledge/skills/<name>/SKILL.md` are skills: Markdown with `name:` and `description:` frontmatter. The system prompt lists them in a compact `<skills>` catalog (name and one line), and the model loads one with the `read_skill` tool when a task matches. A workspace skill replaces a global one of the same name, and both outrank a skill from an installed [package](#packages); `/skills` lists them and says where each one came from.

`~/.sledge/prompts/<name>.md` and `<workspace>/.sledge/prompts/<name>.md` are prompt templates (optional `description:` frontmatter). `/prompt <name> [args]`, or just `/<name> [args]`, sends the template as your message with `$ARGUMENTS` replaced by the arguments, or the arguments appended when the template has no `$ARGUMENTS`. Both kinds skip Sledge's private config file, links to it included. Packages can bring both (`~/.sledge/packages/<name>/skills/` and `prompts/`); the order is the workspace, then `~/.sledge`, then packages.

A resumed session whose last turn was cut off mid tool call (the process was killed) gets an `[interrupted: ...]` result for every call that has none, so the next request is valid; the tools are not run again.

### Lessons and self-written skills

The agent keeps what it learns. `save_lesson` appends a short entry (the date, the lesson, the evidence for it and, when a rule would have prevented the mistake, a guardrail) to `<workspace>/.sledge/lessons.md` for this project, or to `~/.sledge/lessons.md` for every project on this device. `list_lessons` reads them back. Both files go into the system prompt of every later conversation under a `Lessons` heading, the device's first so the project has the last word, within 8 KiB in total: when there are more, the newest are kept and a note counts the older ones. A saved lesson counts at once, so the conversation that wrote it follows it from its next request on.

A lesson is a short note: at most 600 bytes, 400 for its evidence and 300 for its guardrail. Newlines and runs of spaces are folded into one line, so a field can never start an entry of its own, and the same lesson is never saved twice. The files are plain Markdown (`## 2026-12-22 [workspace]` and `- Lesson:`, `- Evidence:`, `- Guardrail:` lines): edit or delete entries freely, or write a bare list with one lesson per line.

`manage_skill` turns a procedure the agent worked out into a skill: `create`, `update` or `delete` of `<workspace>/.sledge/skills/<name>/SKILL.md` (or `~/.sledge/skills/<name>/SKILL.md` for the whole device), which `read_skill` finds at once. `update` keeps the description or the content the call leaves out, and a skill that comes from an installed [package](#packages) is left alone (create one with the same name to override it). Because it changes what later conversations are told, it asks for approval like a file write.

`/lessons [workspace|global|all]` lists the lessons, and `/reflect [focus]` sends the agent a prompt to review the conversation so far and save only what is reusable and backed by evidence (it may call `list_lessons`, `save_lesson` and `manage_skill`). Lessons and skills are read and written through the same guard as every other file: Sledge's private config and credentials files are never loaded as one, and never written to through one, not even through a symlink or hard link.

### The checklist

For multi-step work the system prompt tells the model to write a plan with `todo_list`, mark each task `start` and `done` as it goes, and `add` tasks it discovers. The list lives in the conversation: `/undo` and `/resume` restore it from the saved tool results. The terminal prints it after every change, and the dashboard shows a progress pill (`1/3 · Fix the shader`) that expands to the full list.


## Extensions and packages

### Executable extensions

An extension adds tools and hooks to the agent with a program written in anything that can read standard input: a shell script, Python, a small C++ binary. It is a directory with an `extension.json` manifest and the program the manifest names. Sledge looks in three places:

| Directory | Source |
| --- | --- |
| `<workspace>/.sledge/extensions/<name>/` | `workspace` |
| `~/.sledge/extensions/<name>/` | `global` |
| `~/.sledge/packages/<package>/extensions/<name>/` | `package <package>` |

An extension with the same name as one found earlier in that list is ignored, so the workspace overrides `~/.sledge` and both override packages. A tool whose name is taken, by a built-in tool or by an earlier extension, is skipped with a warning: extensions add tools, they never replace one. Anything that cannot be used (invalid JSON, a missing or non-executable program, an unknown hook) is a warning on stderr and in `/extensions`, and the rest keeps working.

```json
{
  "name": "my_ext",
  "description": "One-line description",
  "executable": "./run.sh",
  "timeout_sec": 30,
  "tools": [
    {
      "name": "my_tool",
      "description": "What it does",
      "parameters": { "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] },
      "mutating": true
    }
  ],
  "hooks": ["pre_tool", "post_tool"]
}
```

`name` defaults to the directory's name. `executable` is relative to the extension directory. `timeout_sec` (1 to 600, default 30) bounds every call. `parameters` is the JSON Schema the model sees; Sledge checks its `required` fields and converts loosely typed values (`"5"` for an integer) as it does for the built-in tools. Comments and trailing commas are allowed in the manifest. An extension needs at least one tool or hook.

**Protocol.** For every call Sledge starts the executable in the workspace directory, with `SLEDGE_WORKSPACE` and `SLEDGE_EXTENSION_DIR` in its environment, writes one JSON request and a newline to its standard input, and reads the answer from its standard output: all of it, or its last line when the program logs before answering (no output is `{}`). Standard error belongs to the program.

```text
tool call   {"kind":"tool","tool":"my_tool","arguments":{...},"workspace":"/path/to/workspace"}
answer      {"ok":true,"text":"...","data":{...}}     or     {"ok":false,"error":"..."}

pre_tool    {"kind":"hook","event":"pre_tool","tool":"write_file","arguments":{...},"workspace":"..."}
answer      {"allow":false,"reason":"writes are frozen"}     ({"allow":true}, or nothing, lets the call through)

post_tool   {"kind":"hook","event":"post_tool","tool":"read_file","arguments":{...},"workspace":"...",
             "result":{...},"ok":true,"summary":"..."}
answer      {"notice":"one line for the user"}     (optional; anything else is ignored)
```

The model gets the `text` and `data` of a successful tool call, or the `error` of a failed one: `"ok": false`, an `error` key, a non-zero exit, a timeout or an answer that is not a JSON object all count as failures. Hooks run for every tool call, the built-in tools included. A `pre_tool` hook that refuses a call stops it before it is approved or run, and the model is told `blocked by extension <name>: <reason>`. A `pre_tool` hook that cannot answer (it does not start, times out or answers nonsense) refuses the call too, because a gate that does not answer should not wave calls through. A `post_tool` hook runs after a call that ran; a notice from either hook is shown as `[<extension>] <text>`.

**Approval.** An extension tool asks for approval like `shell_exec` does, unless the manifest says it changes nothing: `"read_only": true` or `"mutating": false` on the tool, or `"read_only": true` on the extension for all its tools. A tool that says `"mutating": true` or `"read_only": false` asks even when another key says otherwise. Approval mode `deny` refuses such calls, and so does [headless mode](#headless-mode), which cannot ask, unless it runs with `--yes`.

**Where a program may live.** The executable has to resolve, after following symbolic links, to a regular executable file inside the extension directory, and neither it nor the manifest may be Sledge's private config file (API keys), also through a symlink or hard link. Both checks run again before every start.

`/extensions` in `chat` lists what is loaded, with each extension's tools (marked `(asks first)` when they need approval) and hooks, and repeats the warnings.

### Packages

A package is a directory with any mix of `skills/<name>/SKILL.md`, `prompts/<name>.md` and `extensions/<name>/extension.json`, and an optional `package.json` with `name`, `version` and `description`. Installed packages live in `~/.sledge/packages/<name>/` and need no further setup: their skills, prompt templates and extensions are found by the same discovery as everything else, and rank below the workspace's and `~/.sledge`'s own. Of two packages that offer the same name, the one that sorts first wins.

```sh
sledge pkg install ~/src/gfx-tools                    # a local directory
sledge pkg install https://github.com/you/gfx-tools   # a git repository, cloned with --depth 1
sledge pkg install ./gfx --name gfx-dev --force       # under another name, replacing an installed package
sledge pkg list [--json]
sledge pkg remove gfx-tools
```

`install` needs a source with at least one of `skills/`, `prompts/`, `extensions/` or `package.json`. The package is named by `package.json`, else the directory (or the repository), unless `--name` says otherwise, and an installed package is only replaced with `--force`. It prints what the package provides. Git sources are `https://`, `http://`, `ssh://`, `git://` and `file://` URLs and `user@host:path`. Only regular files and directories are copied: symbolic links are skipped and listed, `.git` and `node_modules` are left out, a package can have at most 5000 files, 64 MiB and 12 levels of directories, and a failed install leaves nothing behind. `remove` deletes one package; if the package directory is a symbolic link to a checkout you are developing, only the link goes. `/packages` lists them inside `chat`.

Extensions are programs that run with your privileges. Read a package's `extensions/` before you install it; its tools ask for approval unless they say they only read.

## Headless mode

`sledge rpc` serves the agent over standard input and output for editors, scripts and other programs: one JSON document per line in, one per line out, no terminal involved. It takes the global options of `chat` (`--workspace`, `--model`, `--api-url`, `--approval`, ...) and `--no-session`. Conversations are saved like any other, so a `session_id` it returns works with `sledge chat --session`.

```sh
printf '%s\n' '{"id":1,"method":"prompt","params":{"text":"Why does it stutter?"}}' '{"id":2,"method":"shutdown"}' | sledge rpc
```

A request is `{"id": 1, "method": "...", "params": {...}}`, where `id` is a string, a number or null and `params` is optional. Requests are handled in order. The response is `{"id": 1, "result": {...}}` or `{"id": 1, "error": {"code": -32601, "message": "..."}}`. Warnings (a broken extension manifest, say) go to stderr, so standard output is JSON and nothing else.

| Method | Params | Result |
| --- | --- | --- |
| `prompt` | `text` | `answer`, `turns`, `tool_calls`, `session_id`, `cancelled`, `max_turns_reached` |
| `status` | | `version`, `provider`, `model`, `reasoning_effort`, `session_id`, `messages`, `turns`, `tool_calls`, `context_chars`, `budget_chars`, `approval`, `workspace`, `tools` (names), `extensions` (`name`, `description`, `source`, `tools`, `hooks`), `skills` (`name`, `description`); on a branch also `parent_session`, `branch_point` and `label` |
| `compact` | | `changed`, `before_chars`, `after_chars`, `before_messages`, `after_messages`, `tool_outputs_trimmed`, `exchanges_dropped` |
| `branch` | `label`, `turn` (both optional) | `session_id` of the new branch, which is now the active session, `parent_session`, `label`, `branch_point`, `parent_turns`, `messages` |
| `clear` | | `cleared` and the `session_id` of the new conversation |
| `list_tools` | | `tools`: the `name` and `description` of every tool, extension tools included |
| `shutdown` | | `{"ok": true}`, after which the process exits |

While a `prompt` runs, events stream before its response. They carry no `id`, and they come in the order things happen:

```text
{"event":"turn","turn":1}
{"event":"reasoning","text":"Check the frame stats first."}
{"event":"content","text":"Looking at the frame times."}
{"event":"tool_start","call_id":"call_1","name":"frame_stats","arguments":{"package":"com.example.game"}}
{"event":"tool_end","call_id":"call_1","name":"frame_stats","ok":true,"summary":"58.2 fps","elapsed_ms":5043}
{"event":"notice","text":"[guard] checked"}
{"event":"turn","turn":2}
{"event":"content","text":"It averages 58 fps."}
{"id":1,"result":{"answer":"It averages 58 fps.","turns":2,"tool_calls":1,"session_id":"20261222-153045-a1b2","cancelled":false,"max_turns_reached":false}}
```

`reasoning` and `content` arrive in as many pieces as the model streams. `notice` carries what the user would be told: a call that was not approved, hook notices, a reply cut off at `max_tokens`, a stop at `max_turns`, a session file that cannot be written.

Errors use JSON-RPC's codes. `-32700` is text that is not JSON. `-32600` is a request that is not an object with a `method`, has an `id` that is not a string, number or null, or is a line longer than 16 MiB (which is skipped). `-32601` is an unknown method, `-32602` bad `params`, and `-32000` work that failed: a model error (its `data` says how many `turns` and `tool_calls` the prompt got through), or nothing to branch yet. The server keeps going after an error.

The server never asks questions. With the default approval mode `ask`, a call that needs approval (a shell command, a file write, an extension tool that changes things) is refused, the model is told so, and a `notice` says how to allow it: run `sledge rpc --yes` (or `--approval auto`). `--approval deny` refuses those calls without a notice. End of input exits with status 0, like `shutdown`. Ctrl+C ends a running prompt (its response says `cancelled`) and exits with 130, and a closed standard output exits with 1.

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

The `copilot`, `claude`, `gpt`, `gemini` and `openrouter` profiles come from the config template that `sledge config init` writes; edit their model names there. `sledge login` is the easier way in: see [Providers and sign-in](#providers-and-sign-in) for all 18 providers (Anthropic uses its Messages API, Gemini its OpenAI-compatible endpoint). HTTPS requests run through `curl`, which Termux provides (`pkg install curl`). Plain `adb shell` usually has no `curl`, so use a local model there, or run Sledge on your computer with `--privilege adb`.

## Providers and sign-in

Sledge has 18 built-in providers, and `sledge providers` lists them with how each one is signed in and where requests go. Any name or alias works wherever a provider is expected (`--provider`, `SLEDGE_PROVIDER`, `login`, `/model`).

| Provider | Also called | Sign-in | Endpoint |
| --- | --- | --- | --- |
| `local` | `fenrir`, `llama`, `llama-server`, `llamacpp`, `llama.cpp` | none | `http://127.0.0.1:8080/v1/chat/completions` |
| `ollama` | | none | `http://127.0.0.1:11434/v1/chat/completions` |
| `github-copilot` | `copilot`, `github` | code in the browser, or `GITHUB_COPILOT_TOKEN` | `<endpoints.api>/chat/completions` (`https://api.githubcopilot.com` unless the account says otherwise) |
| `anthropic` | `claude` | `ANTHROPIC_API_KEY` (an `sk-ant-api...` key or an `sk-ant-oat...` setup-token) | `https://api.anthropic.com/v1/messages` |
| `openai` | `gpt`, `chatgpt` | `OPENAI_API_KEY` | `https://api.openai.com/v1/chat/completions` |
| `openai-codex` | `codex`, `chatgpt-oauth` | ChatGPT Plus/Pro/Team code in the browser, or `OPENAI_CODEX_TOKEN` | `https://chatgpt.com/backend-api/codex/responses` (Responses API; default model `gpt-5.3-codex`) |
| `gemini` | `google` | `GEMINI_API_KEY` | `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions` |
| `openrouter` | | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1/chat/completions` |
| `xai` | `grok` | `XAI_API_KEY` | `https://api.x.ai/v1/chat/completions` |
| `deepseek` | | `DEEPSEEK_API_KEY` | `https://api.deepseek.com/v1/chat/completions` |
| `groq` | | `GROQ_API_KEY` | `https://api.groq.com/openai/v1/chat/completions` |
| `mistral` | | `MISTRAL_API_KEY` | `https://api.mistral.ai/v1/chat/completions` |
| `together` | | `TOGETHER_API_KEY` | `https://api.together.xyz/v1/chat/completions` |
| `fireworks` | | `FIREWORKS_API_KEY` | `https://api.fireworks.ai/inference/v1/chat/completions` |
| `cerebras` | | `CEREBRAS_API_KEY` | `https://api.cerebras.ai/v1/chat/completions` |
| `moonshot` | `kimi` | `MOONSHOT_API_KEY` | `https://api.moonshot.ai/v1/chat/completions` |
| `zai` | `zhipu`, `glm` | `ZAI_API_KEY` | `https://api.z.ai/api/paas/v4/chat/completions` |
| `custom` | | the key you give it, if any | the base URL you give it |

The hosted ones are reached through `curl` (`pkg install curl` in Termux). Tool calls are native everywhere except `local` and `ollama`, which default to the XML protocol.

### Signing in

```sh
sledge login                   # a numbered menu of the providers; [logged in] marks the ones with a saved login
sledge login github-copilot    # GitHub Copilot: approve a code in the browser
sledge login openai-codex      # ChatGPT Plus/Pro/Team: approve a code in the browser
sledge login anthropic         # Claude Pro/Max browser login (no API key), or an sk-ant-api... key / sk-ant-oat... setup-token
sledge login openai            # an API key typed without echo, then an optional default model
sledge login custom --api-url https://llm.example.com/v1 --model my-model
sledge logout openai           # forget a login
sledge providers               # what is signed in, and where requests go (--json for scripts)
sledge models openai           # ask the provider which models it offers (--json for scripts)
```

`/login`, `/logout`, `/providers` and `/models` do the same inside `sledge chat`, and `/login` offers to switch to the provider it just signed in to. Everything works from a phone or handheld with no computer: the browser step only needs any browser, on any device.

**GitHub Copilot** uses GitHub's OAuth device flow (RFC 8628). Sledge asks GitHub for a code, prints where to enter it, and waits:

```text
Open https://github.com/login/device and enter code: ABCD-1234
Waiting for you to approve it in the browser (Ctrl+C cancels)...
Signed in to GitHub Copilot  (saved to ~/.config/sledge/auth.json)
```

It polls at the interval GitHub names (slowing down by 5 seconds when GitHub says so) until you approve, the code expires, access is denied, or you press Ctrl+C, then exchanges the GitHub token for a Copilot token at once, so a missing Copilot plan shows up while you are signing in. The Copilot token lasts about half an hour: Sledge renews it by itself when it is missing or within 120 seconds of expiring (and once more if Copilot answers a request with 401), and writes the new one back to the file. Requests go to the host the exchange names, with the headers Copilot requires (`Editor-Version`, `Editor-Plugin-Version`, `Copilot-Integration-Id` and `Openai-Intent`). `GITHUB_COPILOT_TOKEN` can hold a GitHub token instead; it is exchanged on its own and never saved.

**OpenAI Codex** (`sledge login openai-codex`, aliases `codex`, `chatgpt-oauth`) signs in with a ChatGPT Plus, Pro or Team subscription through OpenAI's device flow: Sledge asks `auth.openai.com` for a code, prints `Open https://auth.openai.com/codex/device and enter code: ...`, polls until you approve (or Ctrl+C), exchanges the result for an access token and a refresh token, and saves both with the `chatgpt_account_id` read from the token. Requests go to ChatGPT's Responses API (`/backend-api/codex/responses`, streamed, `store: false`) with `Authorization`, `chatgpt-account-id`, `OpenAI-Beta: responses=experimental` and `originator: sledge`. The token is renewed by itself when it is within 120 seconds of expiring (and once more after a 401), and the new tokens are written back to `auth.json` (mode 600). `sledge models openai-codex` lists the models the subscription offers. `OPENAI_CODEX_TOKEN` can hold an access token instead; it is used as it is and not renewed.

**Anthropic (Claude Pro/Max).** At a terminal, `sledge login anthropic` (also `/login anthropic` and step 2 of `sledge setup`) asks how to sign in: `1)` a Claude Pro/Max subscription through the browser (the default, no API key needed) or `2)` an API key. The browser login is OAuth with PKCE (S256): Sledge listens on `127.0.0.1:54545` (another free port when that one is busy), prints the authorization URL at `claude.ai` and opens it with `termux-open-url`, `open` or `xdg-open` when one exists, and waits for either the browser's redirect to `/callback` (the page then says "Signed in to Sledge. You can close this tab.") or something you paste into the terminal: the whole address the browser ended on (`http://localhost:54545/callback?code=...&state=...`), `code#state`, or the bare code. That is how it works when the browser is on another device (SSH, Termux); `cancel` or Ctrl+C gives up. The code is exchanged for an access token and a refresh token, saved with `"type": "oauth_anthropic"` (mode 600). Requests send `Authorization: Bearer ...` with `anthropic-beta: oauth-2025-04-20`; the token is renewed by itself when it is within 300 seconds of expiring (and once more after a 401), and the rotated tokens are written back to the file. With input piped in (no terminal) the question is skipped and the key is read as before. Option 2 takes an API key (`sk-ant-api...`, sent as `x-api-key`) or a setup-token from `claude setup-token` (`sk-ant-oat...`, saved as `oauth_anthropic` too, sent as a bearer token and not renewable); an `sk-ant-oat...` token in `ANTHROPIC_API_KEY` is treated the same.

**API-key providers** ask for the key with the terminal's echo turned off, then for a default model (Enter keeps the built-in one, or the one saved earlier; `--model` answers it up front). `custom` also asks for the base URL (or takes `--api-url`), which is completed to `/v1/chat/completions` like any other endpoint, and accepts an empty key for a server without one. The local providers need no sign-in: start their server and use `--provider local` or `--provider ollama`. Ollama needs a model name, and `sledge models ollama` lists the ones you have pulled.

### Where it is kept

Logins are saved in `~/.config/sledge/auth.json` (`$XDG_CONFIG_HOME/sledge/auth.json`, or the path in `$SLEDGE_AUTH`), one entry per provider. The directory is created with mode 700 and the file with mode 600, and every change is written to a temporary file and renamed over the old one, so a crash never leaves half a file. A file that is not a JSON object is reported and never overwritten, and entries or fields this version does not know are kept.

```json
{
  "github-copilot": {
    "type": "oauth_copilot",
    "github_token": "ghu_...",
    "copilot_token": "tid=...",
    "copilot_expires_at": 1766400000,
    "api_base": "https://api.githubcopilot.com",
    "default_model": "gpt-4.1"
  },
  "openai-codex": {
    "type": "oauth_codex",
    "access_token": "eyJ...",
    "refresh_token": "...",
    "expires_at": 1766400000,
    "account_id": "...",
    "default_model": "gpt-5.3-codex"
  },
  "openai": { "type": "api_key", "api_key": "sk-...", "default_model": "gpt-5" },
  "custom": { "type": "api_key", "api_key": "...", "api_url": "https://llm.example.com/v1" }
}
```

`api_url` and `default_model` are optional. A request takes its key from the first of these that exists: the key given explicitly (`api_key` in the config file or a profile, or `SLEDGE_API_KEY`), the provider's environment variable from the table, then the login saved here. The saved `default_model` is used when no model is named (`--model`, `SLEDGE_MODEL` and the config file win), and a saved `api_url` is the endpoint when none is given. `sledge providers` shows `oauth` or `api_key` for a saved login, `env` when the variable is set (it wins over the file), and `none`.

Like the config file, `auth.json` is invisible to the agent: `read_file`, `grep_files`, `write_file`, `edit_file`, `git_diff`, the project context (`AGENTS.md`), skills, prompt templates, lessons, extensions, packages and sessions all refuse it, also through a symbolic or hard link.

### Switching models

`/model <provider>/<model>` switches both at once, as `--model` does for a single run:

```text
> /model openrouter/anthropic/claude-sonnet-4.5
provider openrouter, model anthropic/claude-sonnet-4.5, https://openrouter.ai/api/v1/chat/completions (tools: native, reasoning: model default)
> /model ollama/llama3.2
> /model copilot            # a provider alone takes its saved or default model
> /model gpt-5.1            # a model alone stays with the current provider
```

A profile name wins; otherwise the text before the first `/` counts as a provider only when it is a provider name or alias, so `Qwen/Qwen2.5-Coder-32B-Instruct` stays a model id of the current provider, and an OpenRouter or Together model such as `anthropic/claude-sonnet-4.5` needs the provider in front (`openrouter/anthropic/claude-sonnet-4.5`). Switching providers starts from the new provider's own endpoint, key, tool mode and model, and never carries the previous provider's key or headers along. A provider without credentials is flagged right away (`no credentials for openrouter: /login openrouter, or set OPENROUTER_API_KEY`), and `/models` shows what the active provider offers, straight from its `/models` endpoint.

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
| `SLEDGE_PROVIDER` | any provider or alias from [Providers and sign-in](#providers-and-sign-in) (`local`, `ollama`, `github-copilot`, `anthropic`, `openai`, `gemini`, `openrouter`, `xai`, `deepseek`, `groq`, `mistral`, `together`, `fireworks`, `cerebras`, `moonshot`, `zai`, `custom`) |
| `SLEDGE_API_URL` | chat endpoint; a base URL such as `http://127.0.0.1:8080` is completed |
| `SLEDGE_API_KEY` | API key (otherwise the provider's own variable, such as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GROQ_API_KEY`, then the login saved by `sledge login`) |
| `GITHUB_COPILOT_TOKEN` | a GitHub token for the `github-copilot` provider, exchanged for Copilot tokens (instead of `sledge login github-copilot`) |
| `OPENAI_CODEX_TOKEN` | a ChatGPT access token for the `openai-codex` provider (instead of `sledge login openai-codex`) |
| `SLEDGE_AUTH` | credentials file written by `sledge login` (default `~/.config/sledge/auth.json`) |
| `SLEDGE_MODEL` | model name |
| `SLEDGE_TOOL_MODE` | `xml`, `native` or `auto` (xml for local servers, native for hosted APIs) |
| `SLEDGE_REASONING_EFFORT` | `low`, `medium`, `high` or `xhigh`, sent as `reasoning_effort` |
| `SLEDGE_PROFILE` | named profile from the config file |
| `SLEDGE_PRIVILEGE` | `auto`, `direct`, `rish`, `su` or `adb` |
| `SLEDGE_WORKSPACE` | directory the agent may write to |
| `SLEDGE_APPROVAL` | `ask`, `auto` or `deny` |
| `SLEDGE_ADB_SERIAL` | device for `--privilege adb` |
| `SLEDGE_CONFIG` | config file path |
| `XDG_CONFIG_HOME` | where `config.json` and `auth.json` live: `$XDG_CONFIG_HOME/sledge/` (default `~/.config/sledge/`) |
| `XDG_DATA_HOME` | where sessions are saved: `$XDG_DATA_HOME/sledge/sessions` (default `~/.sledge/sessions`) |
| `NO_COLOR` | disable colored output |

API keys belong in the environment: set `api_key_env` to the variable's name rather than putting `api_key` in the file. Other config file keys: `max_tokens`, `temperature`, `stream`, `timeout_sec`, `headers` (extra HTTP headers), `reasoning_effort`, `rish_path`, `su_path`, `adb_path`, `max_turns` (default 24), `max_tool_output_chars`, `context_budget_chars`, `system_prompt_extra` (added to the system prompt), `show_reasoning` (show the model's thinking, default true), `save_sessions` (default true), `unrestricted_fs` and `profiles`.

## Safety

- **Approvals.** In the default `ask` mode, Sledge asks before running shell commands, writing or editing files, and installing, uninstalling or clearing apps. Measurements, file reads and app launches run without asking. `--approval auto` (or `-y`) runs everything, and `deny` refuses those calls and tells the model so.
- **Workspace.** File writes stay inside the workspace (the current directory, or `--workspace`) unless you pass `--unrestricted`. Reads may go anywhere, since the agent needs `/proc` and `/sys`.
- **Dashboard.** The server binds to `127.0.0.1` and requires a random token. The printed URL carries it in the fragment (`#token=...`), which browsers do not send to the server; the page moves it into session storage and clears it from the address bar. The server also checks the `Host` header to block DNS rebinding. Binding to any other address always requires the token, even with `--no-token`.
- **Keys.** Keep API keys in environment variables and point to them with `api_key_env` in the config file, as the template's profiles do. An inline `api_key` works too: `config init` creates the file with mode 600 and `config show` redacts keys. `sledge login` keeps keys and tokens in `~/.config/sledge/auth.json` (mode 600, in a mode 700 directory), and GitHub Copilot's tokens are renewed there. Either way, the agent's file tools (`read_file`, `grep_files`, `write_file`, `edit_file`) refuse to read, search or change Sledge's config file and `auth.json`, including through symlinks and hard links, so a prompt injected through a log line or a source file cannot make the model print a stored key.
- **Extensions and packages.** An extension is a program that runs with your privileges, so a tool of one asks for approval unless its manifest says it only reads, `deny` refuses it, and `sledge rpc` does not run it without `--yes`. A program must stay inside its extension directory, packages are copied without symbolic links, and Sledge's config file and credentials file (`auth.json`) are never loaded or copied as a manifest, executable, skill, prompt, lesson, package or session file (they are not listed, resumed or branched from), also through a symlink or hard link. Read a package before you install it.

## Tests

```sh
ctest --test-dir build-host --output-on-failure
scripts/deploy-adb.sh --build --tests       # the same tests on the device
```

- `test_json`: parser and serializer round trips, escapes and UTF-8, number formats, malformed input, depth limits.
- `test_parsers`: gfxinfo framestats and SurfaceFlinger latency parsing with percentile and jank math, thermal zones and throttling detection, logcat crash, ANR and graphics error extraction, OpenAI and Anthropic request building, Qwen XML and OpenAI JSON tool-call parsing, config handling and the workspace tools.
- `test_net`: HTTP client and server, chunked encoding, Server-Sent Events, cancellation and timeouts, subprocesses, and the agent loop end to end against a scripted model server.
- `test_omp_features`: Muse Glimmer `<atem:function_calls>` parsing (scalars, multi-line strings, JSON arrays and objects, XML entities, damaged and split calls), `reasoning_effort` in config and requests, session JSONL save, load, undo, listing and lookup, `AGENTS.md` discovery and the 16 KiB cap, skills and prompt templates, interrupted tool-call repair on resume, the private-config guard for context files, skills, prompts and `git_diff`, `glob_files`, `read_file` ranges, `git_status` and `git_diff` in a real repository, `todo_list` state transitions, `/compact` and `/undo` on a resumed conversation, session branches (`fork_session`, `/branch` and `/tree` through the agent, the CLI and a live conversation, resuming parent and branch separately), executable extensions (discovery precedence, manifest errors, the stdin and stdout protocol, approvals, timeouts, a `pre_tool` hook blocking a call), packages (install from a directory and a git repository, limits, discovery of skills, prompts and extensions, `pkg list` and `pkg remove`), the private-config guard for extensions and packages, the JSON-RPC server (streamed events, every method, error responses, exit codes, oversized lines), and the agent loop against a scripted model that streams `reasoning_content` and writes Muse-style calls. The tests that drive the CLI run the built `sledge` binary and skip themselves when it is not next to them.
- `test_omp_features` also covers provider logins and what the agent keeps for itself: the 18-provider catalog with aliases, endpoints and key variables, `/model <provider>/<model>` parsing and switching, `auth.json` round trips (mode 600 in a mode 700 directory, atomic writes, unknown fields kept, unreadable files never overwritten), key resolution (explicit key, environment, saved login), hidden key input on a pseudo-terminal, GitHub Copilot's RFC 8628 device flow against a mock GitHub, OpenAI Codex's device sign-in, token renewal and Responses API stream against a mock OpenAI, Anthropic `sk-ant-oat` bearer tokens versus `x-api-key`, and the Claude Pro/Max browser login (SHA-256 and the RFC 7636 PKCE vector, pasted code/URL parsing, the loopback `/callback` and manual-paste logins against a mock Anthropic, renewal before expiry and after a 401) (`authorization_pending`, `slow_down`, `access_denied`, `expired_token`, Ctrl+C, the token exchange, renewal before expiry and after a 401, the required Copilot headers), model listing for every provider, the private-file guard for `auth.json` in the file tools, `git_diff`, project context, skills, prompts, extensions, packages, sessions and lessons, `sledge login`, `logout`, `providers` and `models` through the built binary, lessons, `manage_skill`, `/reflect`, the on-device system prompt, and the Termux `$PREFIX/bin/sh` shell.

## Project layout

```text
src/core/      JSON, HTTP/1.1 client and server, SSE, subprocesses, DeviceShell, terminal output
src/tools/     device_probe, gpu_info, frame_stats, thermal_watch, perfetto_capture,
               logcat_inspect, workspace (files, glob, git, shell, apps), todo, skills, registry (tool schemas),
               extensions (executable tools and hooks), packages (pkg install, list, remove), learn (lessons, manage_skill)
src/agent/     config (settings, the provider catalog), auth (auth.json, GitHub Copilot and OpenAI Codex sign-in), llm_client, tool_calls,
               prompts (system prompt, AGENTS.md, lessons), session (JSONL, branches), agent_loop
src/server/    web_ui (HTTP routes), web_assets (the embedded page) and rpc (headless JSON-RPC)
src/main.cpp   command line
tests/         unit and integration tests with a small built-in test harness
scripts/       build-android.sh, deploy-adb.sh, install-termux.sh
docs/          architecture.md, shizuku-setup.md
```

## License

MIT. See [LICENSE](LICENSE).
