# Architecture

Sledge is one C++20 executable with no third-party dependencies. Everything below lives in `src/` and builds into a static library, `sledge_core`, that the CLI and the tests link against.

```text
src/main.cpp          CLI: argument parsing, subcommands, chat REPL and slash commands, terminal rendering
src/server/           dashboard: HTTP routes, chat over Server-Sent Events, embedded page
src/agent/            config, model client, tool-call formats, system prompt and project context, sessions, agent loop
src/tools/            device measurements and workspace tools, plus the tool registry
src/core/             JSON, HTTP/1.1, subprocesses, DeviceShell, terminal, utilities
```

Dependencies point downward only: `core` knows nothing about tools, tools know nothing about the agent, and the agent reaches tools only through the registry.

## Core

**JSON** (`core/json.*`). A value type with null, bool, int64, double, string, array and object. Objects keep insertion order and duplicate keys resolve to the last one. The parser follows RFC 8259, reports line and column on errors, limits nesting depth (512 by default), and optionally accepts comments and trailing commas, which the config file uses. The serializer writes the shortest double that round-trips and replaces invalid UTF-8 with U+FFFD, so arbitrary tool output can always be sent to an API.

**HTTP** (`core/http.*`). A blocking HTTP/1.1 client over POSIX sockets with connect and idle timeouts, chunked transfer decoding, streaming body callbacks, and cancellation through an atomic flag. `https://` URLs go through a `curl` subprocess instead, so the Android binary needs no TLS library or CA bundle. The whole curl configuration, including headers with API keys and the request body, is written to curl's standard input (`-K -`), never to its arguments or to disk. The same module has an incremental Server-Sent Events parser and the server: one thread per connection, a connection cap, a body size cap, routing by method and path, and a stop hook. The server closes its listening socket as soon as it stops, so new clients get a refusal instead of hanging in the backlog.

**Processes** (`core/process.*`). `posix_spawn` with a new process group, captured or redirected output with size caps, a streaming output tap, stdin data, timeouts and cancellation that kill the whole group. SIGPIPE is ignored process-wide.

**DeviceShell** (`core/device_shell.*`). Runs device commands under the configured privilege: directly, through `rish -c`, through `su -c`, or through `adb shell` from a computer. `read_files()` reads many small sysfs and procfs files the cheap way first and sends only the ones the current user cannot open to a single privileged `cat` loop, so one telemetry sample costs at most one extra process.

## Tools

Each tool is a plain function that returns JSON; the registry (`tools/registry.cpp`) adds a JSON schema, a one-line summary for terminal output, and an approval rule. The CLI subcommands call the same functions directly.

**device_probe** gathers build properties, kernel, privilege, CPU clusters, GPU, memory, storage, battery, thermals and displays. CPU clusters come from cpufreq policies. Vendors lock some nodes down (on the AYN Thor, `cpuinfo_min_freq` and `scaling_min_freq` are not readable by the shell user), so the clock range falls back to `scaling_available_frequencies` and `stats/time_in_state`. The hardware maximum is the larger of `cpuinfo_max_freq` and the table, because the available list leaves out boost levels. An unreadable `scaling_max_freq` means the cap is unknown, not that the cluster is throttled. OpenCL and Vulkan are opened with `dlopen` in a child process (`sledge __gpu-probe`), so a crashing driver cannot take Sledge down and the build needs no vendor libraries.

**frame_stats** measures frame pacing over a window. For regular UI it polls `dumpsys gfxinfo <package> framestats` every 500 ms (the buffer holds only about 120 frames, roughly one second at 120 Hz) and keeps the frames it has not seen, keyed by their intended vsync time. Frame time is `FrameCompleted - IntendedVsync`, and frames Android flags as invalid are dropped. Games that draw to a `SurfaceView` with Vulkan or GLES never reach gfxinfo, so the tool also reads present timestamps from `dumpsys SurfaceFlinger --latency <layer>` and uses the intervals between presents. `auto` picks SurfaceFlinger when it saw clearly more frames. Percentiles use linear interpolation between the closest ranks over the sorted frame times (the same definition as NumPy's default). Jank is counted against both the 16.67 ms budget of 60 Hz and the 8.33 ms budget of 120 Hz. A thermal and clock snapshot is attached at the end. For the dashboard, `LiveFrameMonitor` keeps a rolling window with the same math.

**thermal_watch** discovers thermal zones, cooling devices, cpufreq policies and the Adreno `kgsl` nodes once, then samples temperatures, clocks, caps, GPU load and the GPU thermal power level at a fixed interval. Zones are grouped by name into CPU, GPU, skin, battery, NPU, DDR and modem. Throttling detection is a pure function over the samples: caps already below the hardware maximum at the start, cap drops and restores during the window, GPU power level changes, and active CPU or GPU cooling devices.

**perfetto_capture** builds a text trace config tuned for games: `sched_switch` and wakeups, CPU frequency and idle, GPU frequency, GPU memory, RSS changes, the `gfx`, `view`, `dalvik` and related atrace categories for the target app, the SurfaceFlinger frame timeline, process stats, `sys_stats` memory counters and battery counters. The config travels to `perfetto` in a here-document so it works the same in every privilege mode. The trace is written under `/data/misc/perfetto-traces` and copied wherever the caller can open it.

**logcat_inspect** parses `logcat -d -v threadtime` from the main, system and crash buffers, filters by package (by process id, including processes that already died, found through the log itself), tag and priority, and groups incidents: native crashes with signal and backtrace, Java crashes, ANRs, Vulkan and GLES errors, GPU faults and low-memory kills.

**workspace** gives the agent `read_file`, `write_file`, `edit_file`, `list_files`, `glob_files`, `grep_files`, `git_status`, `git_diff`, `shell_exec` and `app_control`. Writes must resolve inside the workspace directory, after following symlinks, unless the user passes `--unrestricted`. Reads may go anywhere, since the agent needs `/proc`, `/sys` and NDK headers, with one exception: Sledge's own config file, which can hold API keys, is refused for reading, searching and writing. The check compares device and inode numbers, so symlinks and hard links to the file are refused too. `app_control` launches apps and reports cold-start time, installs APKs by streaming them to `pm install`, and reads package details from `dumpsys package`.

`read_file` returns numbered lines from `offset` (1-based; negative counts from the end) for `limit` lines and a `next_offset` to continue with. `glob_files` walks the tree once, skips `.git`, `build*`, `node_modules` and similar directories, and matches each file against the pattern: a pattern without a `/` is matched against file names at any depth, one with a `/` against the path below the search directory with `**` standing for any number of directories (`glob_match_path` in `core/util.*`), and `{a,b}` alternatives are expanded first. Results are sorted newest first and capped. `git_status` and `git_diff` run `git` in the workspace root with `--no-optional-locks`, no external diff or textconv programs and no color, parse `status --porcelain=v1 --branch` into counts and `XY path` lines, and refuse a revision that could be read as an option, so they are read-only and need no approval.

**todo_list** (`tools/todo.*`) is the agent's checklist. One `TodoList` lives in each conversation and `todo_list` calls apply `init`, `add`, `start`, `done` or `view` to it, naming tasks by id or by a case-insensitive part of their text. List markers (`- [ ]`, `2.`) are stripped from task text, a task is one line of at most 200 characters, and a list holds at most 50 tasks. Mistakes come back as errors that say what to do, with the list unchanged. The result carries the whole list, so the terminal and the dashboard render it from the tool result, and the agent rebuilds the list from the newest `todo_list` result when a conversation is resumed or an exchange is undone. Compaction never trims `todo_list` results.

## Agent

**Config** (`agent/config.*`). Settings come from `~/.config/sledge/config.json`, then a named profile, then `SLEDGE_*` environment variables, then command-line flags. Provider presets fill in the endpoint and the environment variable that holds the key.

**Model client** (`agent/llm_client.*`). Builds OpenAI-style chat requests for local servers, OpenAI, OpenRouter, Gemini and custom endpoints, and Messages API requests for Anthropic. OpenAI-style requests carry `reasoning_effort` when one is set. It streams both kinds of SSE responses and assembles text, reasoning (`reasoning_content`, `reasoning`, Anthropic thinking blocks), tool calls and token usage; a non-streamed reply is delivered to the same callbacks, so observers see one interface. Errors are turned into short messages, including a hint to start the local server when nothing is listening.

**Tool-call formats** (`agent/tool_calls.*`). With `tool_mode: native` the tool schemas go in the request's `tools` field and calls come back as `tool_calls`. With `tool_mode: xml`, which local servers such as Fenrir need, the schemas are rendered into the system prompt, the model answers with `<tool_call>{"name": ..., "arguments": ...}</tool_call>` blocks, and tool results go back as `<tool_response>` user messages. The parser also accepts Qwen3-Coder `<function=name><parameter=...>` blocks, Muse Glimmer `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>` blocks and bare or fenced JSON calls, and repairs common slips from small models (trailing commas, Python literals, arguments as a JSON string). A streaming filter keeps tool-call markup and `<think>` reasoning out of the visible answer as tokens arrive. Arguments are coerced to the schema's types before a tool runs, so `"5"` becomes `5` where a number is expected.

**Agent loop** (`agent/agent_loop.*`). Each turn sends the history and the tool list, streams the answer, runs the requested tool calls in order, appends their results and loops until the model answers without tools or `max_turns` (24) is reached. Calls with side effects ask the observer for approval in `ask` mode. Tool results longer than `max_tool_output_chars` are cut in the middle. Before each turn, `compact_history` keeps the conversation under `context_budget_chars` by trimming old tool output first and then dropping the oldest exchanges, always keeping the system prompt and the current request. The system prompt describes the device, the privilege mode and the workspace, asks the model to measure before and after every change it makes and to keep a `todo_list` for multi-step work, and ends with the project context.

**Project context** (`agent/prompts.*`). `load_project_context` reads `AGENTS.md` and `SLEDGE.md` from the workspace root and from `~/.sledge`, skips empty files, non-regular files and a file that is the same inode as one already read, replaces invalid UTF-8, and spends one 16 KiB budget: the workspace files first, then the global ones. A file that does not fit is cut at a line boundary with a note, one that cannot get even a useful slice is listed as omitted. The result goes under a `Project context` heading, global files first so the workspace has the last word.

**History operations** (`agent/agent_loop.*`). `compact_now` runs `compact_history` with half the budget and trimming forced on, and returns before and after character and message counts. `undo` removes the last user message and everything after it (`pop_last_exchange`) and rebuilds the todo list. Neither touches the session file except that an undo appends a marker, so the file stays a complete append-only record.

**Sessions** (`agent/session.*`). A session is a JSONL file, `<id>.jsonl`, under `$XDG_DATA_HOME/sledge/sessions` or `~/.sledge/sessions` (directory mode 700, file mode 600). Line one is a header (id, start time, workspace, provider, model); after it come `message` lines (user, assistant with `reasoning` and `tool_calls`, tool results with `tool_call_id`, `name`, `summary` and `ok`), `undo` markers and `model` changes. The system prompt is not stored; it is rebuilt on resume, so a new `AGENTS.md` applies to an old conversation. Files are only ever appended to, one `write` per line, so a crash costs at most the last line; loading skips malformed lines, and appending to a file that ends in a half line starts on a fresh one. Loading replays the file (an `undo` marker removes the last exchange). Listings read only the header, user lines and markers, so a long session costs little to list. The file appears with the first message of a conversation, and `clear` starts a new session instead of reusing the file. `export_markdown` renders a transcript with thinking in `<details>` blocks, tool calls with their summaries and trimmed output in fenced blocks (the fence is longer than any backtick run in the output), and the todo list.

The terminal (`ask`, `chat`) and the dashboard implement the same observer interface for streaming text, reasoning, tool progress and approvals. The terminal prints thinking dimmed under a heading (or a one-line summary with `/thinking off`) and redraws the checklist after each `todo_list` call.

## Dashboard

`sledge serve` serves one self-contained page (`server/web_assets.cpp`: HTML, CSS and JavaScript, no external requests) and a small JSON API:

| Route | Purpose |
| --- | --- |
| `GET /api/status` | device, model and session state |
| `GET /api/telemetry` | temperatures, clocks, caps and throttling (one sample) |
| `GET /api/foreground` | apps currently on screen |
| `GET /api/fps`, `POST /api/fps/reset` | rolling frame metrics for a package |
| `GET /api/probe` | full device probe |
| `POST /api/chat` | runs the agent; the response is an SSE stream of `turn`, `content`, `reasoning`, `tool_start`, `tool_end`, `todo`, `approval`, `notice`, `error` and `done` events |
| `POST /api/chat/approve`, `/cancel`, `/reset`, `GET /api/chat/history` | approvals, stop, new conversation, transcript with the checklist |
| `POST /api/chat/compact` | shrink the context now; returns characters and messages before and after |
| `POST /api/chat/reasoning` | set the reasoning effort (`low`, `medium`, `high`, `xhigh`, or empty for the model's default) |
| `GET /api/sessions`, `POST /api/chat/resume` | list saved conversations; continue one and get its transcript and checklist back |

Every API call needs the session token in an `X-Sledge-Token` header. The page receives the token through the URL fragment, which is never sent to the server, and keeps it in session storage. The server compares tokens in constant time, accepts only `Host` headers that match the bound address (against DNS rebinding), and checks `Origin` and `Content-Type` on writes. A non-loopback bind always requires the token. Approval requests wait up to ten minutes for an answer from the page and are refused if the page goes away.

The server keeps one conversation. Everything that changes it (a chat request, clear, compact, resume, a new reasoning effort) takes the same lock and answers `409` while the agent is running; stopping the run comes first. The page's view of the conversation (messages, thinking, tool lines and the checklist) is kept separately so a reload, or a resume, rebuilds it from the server. Thinking arrives as `reasoning` events and is shown in a collapsible block per run of reasoning that folds when the answer or a tool call starts; the checklist arrives as a `todo` event with the same JSON the tool returned.

## Tests

`tests/test_framework.hpp` is a small self-registering harness. `test_json` covers the JSON layer, `test_parsers` covers every parser and pure analysis function with captured device output, and `test_net` runs the HTTP stack, subprocesses and the full agent loop against a scripted local model server on a loopback port, and `test_omp_features` covers Muse Glimmer call parsing, sessions, project context, the glob, git and todo tools, and the compact and undo operations, with agent-loop tests against a scripted server that streams `reasoning_content` and writes Muse-style calls. The Android build produces the same test binaries; `scripts/deploy-adb.sh --tests` runs them on a device.
