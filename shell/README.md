<p align="center">
  <sub>
    <a href="#kv-cache">KV CACHE</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#pipeline">PIPELINE</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#desktop">DESKTOP</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#launcher">LAUNCHER</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#quick-start">QUICK START</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#tools">TOOLS</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#reference">REFERENCE</a>
  </sub>
</p>

<br />

<p align="center">
  <strong>Apsis Shell — the agent runtime and desktop console of the Apsis platform.</strong><br />
  A KV-cache-first Rust harness and native Blood GPU console built for local single-slot inference.
</p>

Apsis Shell pairs a compact, event-sourced Rust agent core (`apsis-shell-core`) and an HTTP/1.1 + SSE daemon (`apsis-shelld`) with three thin surfaces: an interactive CLI/TUI (`apsis-shell`), an editor-ready ACP v1 stdio server, and a native **Blood** GPU desktop console (`apsis-shell-gui`). Every design choice protects the single KV-cache slot of **`apsis-core`** (`127.0.0.1:8789`, Qwen4-35B-A3B on a 6 GB RTX 2060 at up to **`104.8 tok/s` `p12k` / `103.1 tok/s` `p36k`** under default `--profile 256k-turbo`) — keeping cold prefills short, reasoning round-trips bit-exact, and warm turns fast across multi-step engineering sessions.

> [!NOTE]
> **Prefix budget verified (`./bin/apsis-shell bench-prefix`):** **`7,927 chars` (`~1,982 est tok`)** across the immutable system prompt (`852 chars`) and **20 canonical tools** (`7,075 chars`) — **2.95× smaller and ~15.5 s faster cold start** than OpenCode's `dummy_req.jsonl` (`23,399 chars / ~5,850 tok / 23.40 s @ 250 tok/s`). Codebase at HEAD `f82542d`: **56,130 LOC** (3 Rust crates + 12-file Blood GUI), **`196 passed; 0 failed`** (`cargo test --release --workspace`).

Part of the **Apsis** platform: **Apsis Core** serves local Qwen4-35B-A3B inference, and **Apsis Forge** handles hardware calibration, model downloads, and profile setup. This repository is the agent runtime, daemon, CLI/TUI, ACP server, and desktop console that sit on top.

<br />

<a id="kv-cache"></a>

### KV-Cache-First by Design

**On a single-slot local GPU, one mutated prefix byte turns a 170 ms turn into an 8-second cold prefill.**

<p align="center">
  <img src="../docs/assets/shell-kv-cache.svg" alt="Apsis Shell static KV-cache prefix vs OpenCode baseline and six cache invariants" width="100%" />
</p>

General-purpose coding harnesses rebuild system prompts dynamically, sort tool arrays loosely, or fire hidden title-generation calls into the same slot. Apsis Shell treats the KV cache as a first-class invariant audited on every step by `CacheGuard`:

| # | Invariant | How Apsis Shell enforces it |
|---:|---|---|
| **1** | **Stable leading prefix** | Fixed `STATIC_SYSTEM_PROMPT` (`852 chars`) + **20 canonical tools** (`7,075 chars`) serialized in strict alphabetical order (`preserve_order`). Dynamic context (`cwd`, git branch, `AGENTS.md` up to 8 KiB, digest-gated skills catalog, memory) is injected only into the first user message. |
| **2** | **Verbatim round-trip** | `reasoning_content` and raw `tool_calls[].function.arguments` are persisted and replayed to `apsis-core` verbatim — zero repacking, zero whitespace normalization. |
| **3** | **No side requests in the slot** | Session titles are derived locally and deterministically. Parallel subagents target the optional `secondary_engine_url` so the primary slot is never evicted. |
| **4** | **Turbo / MTP / `dmax`-friendly defaults** | Requests always carry non-empty `tools[]`, `effort != off`, and `temperature = 0.0` by default — unlocking DFlash2 `turbo-universal` Q8 (`256k-turbo`, `104.8 tok/s` @ `p12k`) or native `blk.40` speculative decoding (`256k-zs`) and GPU argmax. |
| **5** | **Append-only history + insert-time spill** | Oversized tool outputs spill to disk once at insertion time with a compact head/tail notice. Prior messages are never rewritten retroactively. |
| **6** | **Cache-safe compaction** | Summarization replays the exact prefix plus a trailing instruction (`live` hit), then replaces the active slice with `<compacted-summary>` and `<recent-messages>` (`base` hit). |

<br />

<a id="pipeline"></a>

### Agent Loop, Safety &amp; Tools

**Every tool call — direct, `run_code`, or `cua.*` — passes through the same deterministic safety gate.**

<p align="center">
  <img src="../docs/assets/shell-pipeline.svg" alt="Apsis Shell tool execution pipeline from model output through Permissions 2.0, Shell AST, hooks, execution, and spill" width="100%" />
</p>

Independent read-only tool calls batch in parallel while mutating calls execute serially with pre-edit file snapshots for instant `/undo` and `/rewind`. Between model output and disk/process side effects sit four layered mechanisms:

- **Permissions 2.0 &amp; modes** — sandbox presets (`read_only`, `workspace_write`, `full_access`) paired with approval policies (`ask`, `auto`, `never`, `unattended`) and named presets (`safe`, `default`, `auto`, `never`, `yolo`). Wildcard `Tool(pattern)` rules honor strict `deny &gt; ask &gt; allow` precedence and persist with mode `0600` in `.apsis/permissions.local.json`. `Plan` mode blocks mutating tools until `exit_plan_mode` or `/build`.
- **Shell AST &amp; auto classifier** — `shell_ast.rs` parses shell commands with quote, heredoc, redirection, pipe, substitution (`$(...)`, backticks, `<(...)`, `$'...'`), and wrapper (`env`, `sudo`, `nohup`, `timeout`, `xargs`, `sh -c`, `find -exec`) awareness. In `auto` policy, risky non-destructive commands escalate to `Ask` with a concrete reason (`auto_classifier = false` or `APSIS_AUTO_CLASSIFIER=0` disables).
- **13 lifecycle hooks** — `SessionStart`, `SessionEnd`, `UserPromptSubmit`, `PreToolUse`, `PermissionRequest`, `PostToolUse`, `PostToolUseFailure`, `Stop`, `PreCompact`, `PostCompact`, `Notification`, `SubagentStart`, and `SubagentStop`. Supports `command` (exit `2` blocks) and `http` (`url`, `headers`, `allowedEnvVars`) hooks with fail-closed `onError: "deny"`, plus `updatedInput`, `updatedToolOutput`, and `additionalContext`.
- **Insert-time spill &amp; lazy MCP** — outputs exceeding `spill_max_bytes` (default `12 KiB`) spill once to session storage with a head/tail pointer. External MCP tool schemas stay behind the single lazy `mcp` meta-tool so connecting ten MCP servers adds **0 tokens** to the static prefix.

<br />

<a id="desktop"></a>

### Desktop Console, TUI &amp; Live Streaming

**Built natively in Blood over Vulkan/wgpu with live argument streaming and zero browser bloat.**

The desktop console (`apsis-shell-gui`) uses a monochrome **1.618fr : 1fr** golden-ratio split (`55 px` header, `680 px` reading column, IBM Plex fonts) across three focused screens: **Agent**, **Monitor**, and a redesigned **MCP &amp; Skills** view (4-KPI strip + lazy token-savings table).

- **Live `apsis-core` streaming extensions** — the engine emits `apsis_tool_progress` during `tool_prep` (`index`, `call_id`, `name`, `path`, `arguments_bytes`) so running `write`/`edit`/`patch` cards display the target path and growing byte count *while the model is still generating arguments*. During long prefills, `apsis_prefill_progress` (`percent`, `read_tokens`, `total_tokens`, `reused_tokens`, `new_tokens`, `prefill_tok_s`, `elapsed_ms`) drives a minimalist smoothed progress strip that appears **only** when estimated or actual prefill is `>= 5 s` and fades out on the first decoded token.
- **Rich Agent transcript** — streaming Markdown (headings, emphasis, inline/fenced code, tables, lists, blockquotes, rules), clickable links (`xdg-open`), drag text selection with `Ctrl+C` clipboard copy (`selection.blood`), left scroll-invariant turn-navigation tick rail, and smooth auto-follow with a "Jump to latest" pill.
- **Per-session working directory (`DIR` picker)** — `POST /api/sessions/:id/cwd` rebinds permissions, MCP, skills, hooks, and the subagent runner, injects a `<system-reminder>` notice without rewriting history, and refreshes dynamic daemon endpoints (`/api/files`, `/api/vcs/diff`, `/api/skills`, `/api/agents`, `/api/commands`, `/api/plugins`, `/api/mcp`).
- **Interactive workflow controls** — command palette (`Ctrl+K`, fuzzy search with All / Actions / Sessions tabs), per-session draft preservation, durable prompt queue (`manual?` flag for client-owned items) with click-to-edit + mid-turn **Steer**, inline approval cards (`y` / `a` / `n` + reject feedback audited in `approvals.jsonl`), multi-select questions with custom "Other", two-source `/diff` overlay (last turn vs working tree) with per-file review marks and rewind, double-Esc stop, explicit autonomy confirmation with risk checkbox, context meter (85% warning + inline Compact), and grouped shortcut help (`Ctrl+/`).
- **Themes &amp; locales** — Dark + English defaults; `Ctrl+T` toggles Light/Dark and `Ctrl+L` toggles EN/RU live (persisted in `~/.apsis/gui.prefs`; `APSIS_THEME` / `APSIS_LANG` override at startup).
- **TUI &amp; ACP v1** — running `apsis-shell` with no subcommand opens the full terminal UI (palette, session picker, transcript filter, reasoning toggle, metrics table, modal questions). `apsis-shell acp` serves Agent Client Protocol v1 over stdio for editor integrations.

<br />

<a id="launcher"></a>

### One-Click Launcher

`launcher/apsis-app` installs desktop entries for **Apsis Shell** (and **Apsis Forge**) and manages the stack while reusing an already-running engine. Runtime binaries live in `bin/`, logs in `~/.apsis/logs/{engine,daemon,gui}.log`.

```bash
apsis start      # start engine (if needed) + daemon + GUI (X11/XWayland)
apsis restart    # restart daemon and GUI, keep the engine loaded
apsis stop       # stop GUI and daemon (engine stays loaded)
apsis stop-all   # stop everything, including the engine
apsis status     # engine / daemon / GUI health summary
apsis logs       # print log directory and list log files
apsis forge      # launch the Apsis Forge desktop console
```

Reinstall desktop shortcuts and icons with `./launcher/install.sh`.

<br />

<a id="quick-start"></a>

### Quick Start

Global flags accepted by every command: `--workspace <DIR>`, `--engine-url <URL>`, `--daemon <ADDR>`.

```bash
# Interactive TUI (default)
./bin/apsis-shell

# Headless single prompt (text | json | stream-json; modes: build | plan | goal)
./bin/apsis-shell run "explain the crates/apsis-shell-core layout"
./bin/apsis-shell run --output-format json --permission-mode safe "list project files"
./bin/apsis-shell run --output-format stream-json --mode plan --effort high "design a refactor"

# HTTP/1.1 + SSE daemon (default 127.0.0.1:8790) and native Blood GUI
./bin/apsis-shell daemon --bind 127.0.0.1:8790     # add --remote for bearer-auth remote bind
./bin/apsis-shell gui                              # auto-spawns daemon; add --demo or --bind
./bin/apsis-shell acp                              # ACP v1 stdio server for editors

# Prefix audit (optional --compare <req.json> and --live GET /v1/stats)
./bin/apsis-shell bench-prefix
./bin/apsis-shell bench-prefix --live

# Sessions, MCP (with OAuth 2.0 PKCE), skills, plugins, memory, export & diagnostics
./bin/apsis-shell sessions
./bin/apsis-shell export active
./bin/apsis-shell mcp [--reload]
./bin/apsis-shell mcp auth <server>
./bin/apsis-shell skills
./bin/apsis-shell plugins [--json] list|search|install|remove|scaffold
./bin/apsis-shell memory [list|search|add|forget|consolidate]
./bin/apsis-shell doctor | status | config

# Scheduled prompts, DAG workflows & remote control plane
./bin/apsis-shell schedule list|add|remove|run
./bin/apsis-shell workflow list|validate|run|runs
./bin/apsis-shell remote status | token [--rotate] | url
```

<br />

<a id="tools"></a>

### Reference

<a id="reference"></a>

<details>
  <summary><strong>All 20 Canonical Tools (strict alphabetical order)</strong></summary>

  <br />

| Tool | Purpose | Key Contract |
|---|---|---|
| `agent` | Subagent orchestration | `spawn\|fork\|send\|wait\|list`; serial on single slot, parallel via `secondary_engine_url` |
| `bash` | Shell execution | Quote-aware AST checks, timeout-to-background, `workdir`, `background` |
| `edit` | Targeted text replacement | Fuzzy-tolerant quotes/whitespace/CRLF, diff metadata, rewind snapshot |
| `exit_plan_mode` | Submit plan for approval | Leaves `Plan` mode and switches to `Build` mode on approval |
| `job` | Background shell jobs | `start\|status\|list\|output\|kill` |
| `lsp` | Language Server Protocol | Read-only `diagnostics\|definition\|references\|implementation\|hover` (1-based UTF-16) |
| `mcp` | Lazy MCP meta-tool | `list\|describe\|call\|resources\|read_resource\|prompts\|prompt` (0-token schema cost) |
| `patch` | Multi-hunk patching | `*** Begin Patch` format with snapshot and unified diff metadata |
| `question` | Clarifying prompt | Blocking multiple-choice card surfaced to TUI / GUI / ACP |
| `read` | File / directory read | Line-numbered slice (`offset`, `limit`) or directory listing |
| `run_code` | JavaScript Code Mode (PTC) | Node.js `--permission` sandbox with `await tools.*` and `cua.*` bridges |
| `search` | Code search | Regex or glob search with bounded result caps |
| `skill` | Skills loader | List/load digest-gated skills; `allowed-tools` grants scoped session rules |
| `task` | Persistent task board | `create\|update\|get\|list\|delete` in `<session_dir>/tasks.json` (`/tasks`, `blocks`/`blocked_by`) |
| `todo` | Session checklist | Structured checklist with `active_form` and `blocked_by` |
| `view_image` | Images &amp; PDF inspection | Dimensions/EXIF/OCR; PDF metadata, `pdftotext -layout`, Tesseract OCR fallback |
| `web_fetch` | HTTP fetch | Returns `text`, `markdown` (default), or `html` |
| `web_search` | Web search | Returns titles, URLs, and snippets |
| `workflow` | Local DAG workflows | `.apsis/workflows/*.toml\|json`: `list\|validate\|run` |
| `write` | Create or overwrite file | Full write with parent dir creation, diff metadata, rewind snapshot |

</details>

<details>
  <summary><strong>Power Subsystems (`run_code`, `cua.*`, `lsp`, PDF+OCR, `task`, workflows, plugins, memory, skills)</strong></summary>

  <br />

- **Code Mode / PTC (`run_code`)** — executes JavaScript on Node.js (`PATH` or `APSIS_JS_RUNTIME`) with `await tools.<name>(args)` returning string content (throws on `is_error`), top-level `await`, and `[console]` capture. Nested `run_code` is forbidden. Runs under Node `--permission` with a scrubbed env and dedicated process group (`process`, `fetch`, `WebSocket`, `EventSource`, `XMLHttpRequest` hidden). Limits: 120 s default / 600 s max, 128 tool calls, code `<= 64 KB`, output `<= 48 KB` + spill. Mutating tool: blocked in `Plan` mode and `read_only` sandbox.
- **Computer use (`cua.*` inside `run_code`)** — `help`, `list_windows`, `get_state`, `focus_window`, `move`, `click`, `drag`, `scroll`, `type`, `key`, `screenshot({ocr?,lang?,path?})`, `ocr({path,lang?})`. Linux X11/XWayland via `wmctrl`, `xdotool`, ImageMagick `import`, and Tesseract. Every call goes through permissions, hooks, and approvals as `toolName="cua"`.
- **LSP (`lsp`)** — configured via `[lsp.servers.<id>]` or auto-detected (`rust-analyzer`, `pyright-langserver`/`pylsp`, `typescript-language-server`, `gopls`, `clangd`, etc.). Bounded stdio JSON-RPC session opens files transiently and shuts down cleanly. Disable with `lsp.enabled = false` or `APSIS_LSP=0`.
- **PDF &amp; OCR (`view_image`)** — `%PDF-` files return `pdfinfo` metadata, `pdftotext -layout` (`pages: "1-3,5"`, default first 8, max 8), and `pdftoppm` (150 dpi) + Tesseract OCR fallback when no text layer exists or `ocr: true`. Raster images report dimensions/format/EXIF and optional EN/RU OCR.
- **Task board (`task`)** — persistent per-session task board (`create|update|get|list|delete`) stored in `<session_dir>/tasks.json` with `owner`, `active_form`, `status` (`pending|in_progress|completed|cancelled`), and `blocks`/`blocked_by` dependencies; view anytime with `/tasks`.
- **Workflows (`workflow`)** — `.apsis/workflows/*.toml|json` DAGs supporting `depends_on`, `{{steps.<id>.output}}` / `{{args.key}}` templates, `max_parallel` `1..16`, timeouts/output caps, and persisted run history (`apsis-shell workflow list|validate|run|runs`, `/api/workflows`).
- **Plugins &amp; marketplace** — `.apsis/plugins/<name>/plugin.json` (or `.claude-plugin/plugin.json`) bundles `commands`, `agents`, `skills`, `hooks`, `mcp`/`mcpServers`, and `instructions` with root-containment validation and `${APSIS_PLUGIN_ROOT}` / `${CLAUDE_PLUGIN_ROOT}` expansion. Local marketplace (`~/.apsis/marketplace.json` and `<workspace>/.apsis/marketplace.json`) powers `plugins search|install|remove|scaffold`. Arbitrary plugin UI widgets are intentionally excluded so the Blood GUI stays a crisp 1:1 design.
- **Auto-memory** — `.apsis/memory/{user,feedback,project,reference}.md` + generated `MEMORY.md` index. Explicit `Remember that ...` phrases persist automatically (`auto_memory = false` or `APSIS_AUTO_MEMORY=0` disables), deduplicated with `24`/type and `64` total caps; `/memory consolidate` compacts on demand.
- **Skills isolation** — six discovery roots with frontmatter `when_to_use`, `paths`, `context`, and `allowed-tools`, SHA-256 digest-gated catalog, and hot reload. Set `skills_include_home_agents = false` in `.apsis/config.toml` to hide `~/.agents/skills` while keeping `~/.apsis/skills` and workspace roots.

</details>

<details>
  <summary><strong>All 32 Built-In Slash Commands</strong></summary>

  <br />

| Command | Purpose |
|---|---|
| `/help` | Show command list |
| `/new`, `/clear` | Start a new session (preserves `base` KV) |
| `/compact [instructions]` | Cache-safe compaction; optional focus instructions |
| `/prune [keep]` | Locally stub old large tool outputs (opt-in microcompact) |
| `/plan [show\|view\|set <text>\|clear\|msg]` | Inspect/update `plan.md` or enter `Plan` mode |
| `/build` | Switch to `Build` (execution) mode |
| `/goal <goal\|off>` | Autonomous goal loop until `GOAL_COMPLETE` |
| `/effort <off\|low\|high\|xhigh>` | Change `reasoning_effort` (warns about KV miss) |
| `/temp <0..2>` | Set sampling temperature |
| `/permission [safe\|default\|auto\|never\|yolo]` | Set sandbox/approval preset (also `sandbox` / `approval`) |
| `/permissions [list\|add\|remove ...]` | Manage wildcard `allow\|ask\|deny` rules |
| `/autonomy [on\|off\|status]` | Toggle full autonomy (`full_access` + `unattended`) |
| `/mcp [reload]` | Inspect or reload configured MCP servers |
| `/skills` | List discovered skills |
| `/sessions` | List saved sessions |
| `/resume <id>` | Open an existing session |
| `/fork` (`/branch`) | Branch current session lineage |
| `/undo` | Undo the last turn and restore file snapshots |
| `/rewind [N]` | Rewind `N` turns and restore snapshots |
| `/diff` | Inspect last-turn file changes |
| `/rename <title>` | Rename the active session |
| `/remember [type] <fact>` | Save a fact into project auto-memory |
| `/memory [list\|search\|add\|forget\|consolidate\|auto]` | Manage project auto-memory |
| `/plugins` | List installed plugins and validation errors |
| `/init` | Generate starter `AGENTS.md` |
| `/context` | Show token/context breakdown |
| `/doctor` | Diagnose workspace, tools, MCP, skills, hooks, engine |
| `/stats` | Open the per-step metrics view |
| `/hooks` | List configured hook events and handler counts |
| `/tasks` | Render the persisted task board (`tasks.json`) |
| `/exit` | Exit the TUI |

</details>

<details>
  <summary><strong>TUI &amp; Blood GUI Keyboard Shortcuts</strong></summary>

  <br />

**Blood Desktop GUI**

| Key | Action |
|---|---|
| `Ctrl+K` | Command palette (fuzzy search; All / Actions / Sessions tabs) |
| `Ctrl+T` | Toggle Dark / Light theme (persisted in `~/.apsis/gui.prefs`) |
| `Ctrl+L` | Toggle English / Russian locale (persisted in `~/.apsis/gui.prefs`) |
| `Ctrl+C` | Copy active drag-selected transcript text to clipboard |
| `Ctrl+/` | Grouped shortcut help overlay |
| `Esc` (×2) | Arm "Esc again to stop", then cancel active turn |
| `y` / `a` / `n` | Inline approval card: approve / always allow in session / reject with feedback |
| `Up` / `Down` / `Enter` | Navigate session picker and command palette |

**Interactive TUI**

| Key | Action |
|---|---|
| `F1`, `Ctrl+G`, `Ctrl+/` | Keyboard shortcut help |
| `Ctrl+P`, `Ctrl+K` | Command palette |
| `Ctrl+R` | Saved sessions picker (`Enter` runs `/resume <id>`) |
| `Ctrl+F` | Transcript filter (`Enter` apply, `Esc` clear) |
| `Ctrl+L` | Clear transcript view (session preserved) |
| `Ctrl+S` | Toggle per-step metrics table (`/stats`) |
| `Shift+Tab` | Toggle `Build` / `Plan` mode |
| `F2`, `Ctrl+B` | Show/hide telemetry sidebar |
| `Ctrl+T` | Expand/collapse `reasoning_content` block |
| `Tab` | Complete slash command |
| `Up` / `Down` | Input history or completion selection |
| `PgUp` / `PgDn`, mouse wheel | Scroll transcript |
| `Ctrl+U` / `Ctrl+W` | Clear input / delete previous word |
| `Esc` | Cancel active turn / clear filter / close modal |
| `Ctrl+C` | Interrupt generation or return to idle |

</details>

<details>
  <summary><strong>Environment Variables &amp; Config Keys</strong></summary>

  <br />

Precedence: **CLI flags &gt; environment variables &gt; `<workspace>/.apsis/config.toml` &gt; `~/.apsis/config.toml` &gt; defaults**.

| Variable | Purpose |
|---|---|
| `APSIS_API` | Override `engine_url` (default `http://127.0.0.1:8789`) |
| `APSIS_MODEL` | Override model id (default `qwen4-35b-a3b`) |
| `APSIS_EFFORT` | Override `reasoning_effort` (`off\|low\|high\|xhigh`) |
| `APSIS_DAEMON` | Override daemon bind/target (`127.0.0.1:8790`) |
| `APSIS_REMOTE_BIND` / `APSIS_REMOTE_TOKEN` | Override `[remote]` bind address and bearer token |
| `APSIS_THEME` / `APSIS_LANG` (`APSIS_LOCALE`) | Override GUI theme (`dark\|light`) and locale (`en\|ru`) |
| `APSIS_DEMO` / `APSIS_SHELL_VIEW` | Launch GUI in synthetic demo mode / initial tab (`agent\|monitor\|extensions`) |
| `APSIS_GUI_PORT` / `APSIS_SHELL_PORT` | Override GUI/daemon loopback port |
| `APSIS_JS_RUNTIME` | Explicit JS runtime path for `run_code` (defaults to `node` in `PATH`) |
| `APSIS_LSP` | Set `0` to disable `lsp` tool |
| `APSIS_AUTO_CLASSIFIER` | Set `0` to disable deterministic shell auto-mode classifier |
| `APSIS_AUTO_MEMORY` | Set `0` to disable automatic memory capture &amp; consolidation |

Key `.apsis/config.toml` fields: `engine_url`, `secondary_engine_url`, `model`, `profile` (`256k-turbo` default recommended; `256k-zs` for native MTP), `effort` (`high`), `temperature` (`0.0`), `context_window` (`262144`), `compact_threshold_ratio` (`0.85`), `compact_headroom_tokens` (`24576`), `compact_quote_tokens` (`3072`), `microcompact_ratio` (`0.0`), `microcompact_keep_last` (`4`), `spill_max_bytes` (`12288`), `read_default_lines` (`300`), `read_max_bytes` (`24576`), `bash_timeout_ms` (`60000`), `max_parallel_tool_calls` (`10`), `sandbox_mode` (`workspace_write`), `approval_policy` (`auto`), `daemon_bind` (`127.0.0.1:8790`), `sessions_dir`, `skills_dirs`, `skills_include_home_agents` (`true`), `auto_memory` (`true`), `auto_classifier` (`true`), `[permissions]`, `[lsp]`, `[remote]`, `engine_bin`, `engine_script`.

</details>

<details>
  <summary><strong>Repository Layout &amp; Build / Test Commands</strong></summary>

  <br />

```text
shell/
├── crates/
│   ├── apsis-shell-core/     24 modules + 9 tool modules: prefix, CacheGuard, EngineClient,
│   │                         sessions, permissions, shell_ast, hooks, MCP, skills, plugins,
│   │                         memory, code_mode, cua, lsp, workflow, subagent, agent
│   ├── apsis-shell-daemon/   `apsis-shelld`: HTTP/1.1 + SSE API, schedules, remote auth (4 files)
│   └── apsis-shell-cli/      `apsis-shell`: TUI, headless run, ACP v1, GUI launch, bench-prefix
├── gui/                      12-file native Blood GPU console (Agent / Monitor / MCP & Skills)
└── launcher/                 `apsis-app`, `install.sh`, SVG icons
```

```bash
# Rust workspace tests (196 passed; 0 failed)
cargo test --release --workspace

# Blood desktop GUI check & build
./gui/build.sh check apsis_shell.main
./gui/build.sh build apsis_shell.main -o bin/apsis-shell-gui

# Companion Blood console test suite
cd ../forge && BLOOD_OFFLINE=1 ./build.sh test apps/apsis-forge/console_tests.blood
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for Mermaid diagrams, the complete daemon API reference, core wire quirks, and headless GUI rendering instructions.

</details>

<br />

<p align="center">
  <sub>MIT License &middot; See <a href="../LICENSE"><code>LICENSE</code></a> &middot; <a href="ARCHITECTURE.md">Architecture</a> &middot; <a href="../core/README.md">Apsis Core</a> &middot; <a href="../forge/README.md">Apsis Forge</a></sub>
</p>
