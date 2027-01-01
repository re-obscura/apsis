# Apsis Shell

A lightweight, KV-cache-first agent harness for the local single-slot `apsis-core` engine
(`127.0.0.1:8789`, Qwen4-35B-A3B on an RTX 2060 6 GB). It is split into a Rust core
(`apsis-shell-core`), an HTTP/1.1 + SSE daemon (`apsis-shelld`), a CLI/TUI (`apsis-shell`),
and a native GPU desktop console built with Blood (`gui/`).

The immutable static prefix (system prompt + 20 canonical tool schemas) is **7,927 chars
(~1,982 estimated tokens)**, keeping cold prefill short and warm KV-cache reuse high.

## One-click launcher

The launcher installs desktop entries for **Apsis Shell** and starts the whole stack while
reusing an already-running engine:

```bash
apsis start      # engine (if needed) + daemon + GUI
apsis restart    # restart daemon and GUI, keep the engine loaded
apsis stop       # stop GUI and daemon (engine stays loaded)
apsis stop-all   # stop everything, including the engine
apsis status     # engine / daemon / GUI status
apsis logs       # log directory
```

Sources and icons are in `launcher/`; `launcher/install.sh` reinstalls the shortcut.
Runtime binaries live in `bin/` (`apsis-shelld`, `apsis-shell`, `apsis-shell-gui`), logs in
`~/.apsis/logs/{engine,daemon,gui}.log`. The GUI is started through X11/XWayland so the window
is visible to the window manager and computer-use tools.

## Quick start

```bash
# Interactive TUI
./target/release/apsis-shell

# Headless single prompt (text | json | stream-json; modes build/plan/goal)
./target/release/apsis-shell run "explain the crates/apsis-shell-core layout"
./target/release/apsis-shell run --output-format json --permission-mode safe "list project files"
./target/release/apsis-shell run --output-format stream-json --mode plan "design a refactor"

# HTTP/1.1 + SSE daemon (default 127.0.0.1:8790)
./target/release/apsis-shell daemon --bind 127.0.0.1:8790
./target/release/apsis-shelld --bind 127.0.0.1:8790

# Native Blood GPU GUI (starts the embedded daemon when needed)
./target/release/apsis-shell gui
./target/release/apsis-shell gui --demo

# Static prefix size report
./target/release/apsis-shell bench-prefix

# ACP v1 stdio server for editor integrations
./target/release/apsis-shell acp

# Sessions, MCP, skills, plugins, memory, diagnostics
./target/release/apsis-shell sessions
./target/release/apsis-shell mcp
./target/release/apsis-shell mcp --reload
./target/release/apsis-shell mcp auth <server>     # Authorization Code + PKCE
./target/release/apsis-shell skills
./target/release/apsis-shell plugins [--json]
./target/release/apsis-shell plugins search [q]
./target/release/apsis-shell plugins scaffold my-pack
./target/release/apsis-shell plugins install <path|git-url|marketplace-name> [--force]
./target/release/apsis-shell plugins remove <name>
./target/release/apsis-shell memory [list|search|add|forget|consolidate]
./target/release/apsis-shell doctor | ./target/release/apsis-shell status | ./target/release/apsis-shell config
./target/release/apsis-shell workflow list|validate|run|runs
./target/release/apsis-shell remote token|show
```

Addresses and profile can be overridden with `APSIS_API` (default `http://127.0.0.1:8789`),
`APSIS_MODEL`, `APSIS_EFFORT`, `APSIS_DAEMON`, and global `--workspace` / `--engine-url` flags.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the engine wire protocol, subsystem contracts, and
daemon API.

```text
shell/
├── crates/
│   ├── apsis-shell-core/     # Static prefix (20 tools), CacheGuard, EngineClient, sessions, permissions,
│   │                         # hooks, MCP, skills, plugins, memory, code mode, LSP, CUA, workflows, agent
│   ├── apsis-shell-daemon/   # `apsis-shelld`: REST + SSE API on 127.0.0.1:8790
│   └── apsis-shell-cli/      # `apsis-shell`: CLI, TUI, ACP stdio, daemon/GUI launch, bench-prefix
└── gui/                      # Native Blood GPU console (Agent / Monitor / MCP & Skills)
```

GUI build:

```bash
./gui/build.sh check apsis_shell.main
./gui/build.sh build apsis_shell.main -o /tmp/apsis-shell-gui
```

### Themes and locales

- Dark theme and English are the defaults; light theme and Russian can be toggled live.
- `Ctrl+T` toggles the theme (dark/light), `Ctrl+L` toggles the language (English/Russian);
  both are also available in the command palette (`Ctrl+K`). Full shortcut help: `Ctrl+/`.
- Preferences are persisted in `~/.apsis/gui.prefs` (`theme=dark|light`, `lang=ru|en`).
  `APSIS_THEME=light|dark` and `APSIS_LANG=en|ru` override the file at startup.
- On language change, interface text, demo fixtures, and daemon-sourced data are reloaded in
  the selected language; the theme swaps the monochrome palette and native window theme.

### Desktop console capabilities

- **Command palette (`Ctrl+K`)**: fuzzy search, All / Actions / Sessions scope tabs, grouped
  results, direct session entries, and session plan / working-tree diff actions.
- **Sessions**: per-session draft preservation, `Up/Down/Enter` picker navigation, search,
  rename, fork, delete, resume.
- **Agent transcript**: streaming Markdown rendering (headings, emphasis, inline and fenced
  code, tables, lists, blockquotes, links, rules), clickable links that open in the browser,
  drag selection with `Ctrl+C` copy, live progress while file tool arguments stream
  (`Write`/`Edit`/`Patch` path and size), automatic smooth follow with a
  "Jump to latest" button and pause on manual scroll.
- **Approvals**: inline card with call details; `y` run, `a` always allow in session, `n`
  reject with optional feedback that is passed back to the model. Denied approvals are
  audited in `<session>/approvals.jsonl`.
- **Questions**: option descriptions, multi-select, custom "Other" answer, and skip.
- **Queue**: queued prompts in the composer dock with click-to-edit and remove; backed by a
  durable per-session queue. While busy, typing and pressing **Steer** injects the message
  into the active turn instead of waiting for it to finish.
- **Diff overlay (`/diff`)**: switch between last turn and working tree sources, per-file
  review marks and collapsing, hunks, `+added/-removed` stats, and turn rewind.
- **Context meter**: right-panel percentage with an 85% warning and inline Compact action.
- **Double-Esc stop**: the first Esc arms "Esc again to stop", avoiding accidental cancels.
- **Autonomy**: an explicit confirmation dialog with a risk checkbox before enabling.
- **Grouped shortcut help (`Ctrl+/`)**: navigation, input/modes, approvals/queue, changes/view.

### Plan, queue, permissions, and hooks

- **Session plan**: `<session_dir>/plan.md`, `/plan show|view|set <text>|clear`
  (`/plan <task>` enters plan mode), `GET/PUT/POST /api/sessions/:id/plan`. In plan mode the
  agent can call `exit_plan_mode` to submit the plan for approval and switch to build mode.
- **Durable queue**: `POST /api/sessions/:id/queue` (`manual?: bool`),
  `PATCH /api/sessions/:id/queue/:qid`, `DELETE` (one or all), persisted in
  `<session_dir>/queue.json` so it survives restarts. Regular queued prompts auto-drain;
  `manual` items are owned by the GUI client. **Steering**: `POST /api/sessions/:id/steer`
  or `/prompt` with `steer: true` while busy.
- **Permissions**: `/permission safe|default|auto|never|yolo` (plus `sandbox` / `approval`
  subcommands), `/permissions list|add|remove <allow|ask|deny> <pattern>`; saved rules use
  mode `0600` in `.apsis/permissions.local.json`; approvals are logged to
  `<session_dir>/approvals.jsonl`.
- **Hooks**: events `SessionStart`, `SessionEnd`, `UserPromptSubmit`, `PreToolUse`,
  `PermissionRequest`, `PostToolUse`, `PostToolUseFailure`, `Stop`, `PreCompact`,
  `PostCompact`, `Notification`, `SubagentStart`, `SubagentStop`. Types: `command` and `http`
  (`url`, `headers`, `allowedEnvVars`); `onError: "deny"` makes failures fail-closed;
  `updatedInput`, `updatedToolOutput`, and `additionalContext` are honored; `/hooks` lists
  configured hooks.
- **Skills**: six discovery roots, frontmatter `when_to_use`, `paths`, `context`,
  `allowed-tools`, SHA-256 digest-gated catalog, and hot reload. Set
  `skills_include_home_agents = false` in `.apsis/config.toml` to hide the shared
  `~/.agents/skills` compatibility root while keeping `~/.apsis/skills` and workspace skills.
- **Agents and commands**: `.apsis/agents/*.md` and `.apsis/commands/*.md` join the built-in
  registries and `/api/agents`, `/api/commands`.
- **Todo**: `active_form` and `blocked_by` fields in the checklist tool and GUI panel.
- **Task board**: `task` tool with `create|update|get|list|delete` actions, persistent
  `<session_dir>/tasks.json`, owner/dependency fields (`blocks`, `blocked_by`), statuses
  `pending|in_progress|completed|cancelled`, and `/tasks` to print the board.
- **CLI run**: `--output-format text|json|stream-json`, `--mode build|plan|goal`, `--effort`,
  `--permission-mode safe|default|auto|never|yolo`; JSON modes end with a single
  `{"type":"result","ok":...}` line.
- **Workflows**: `.apsis/workflows/*.toml|json` DAGs with `depends_on`, `{{steps.<id>.output}}`
  templates, `max_parallel` 1..16, timeouts/output caps, persisted runs; exposed via the
  `workflow` tool, CLI, and `/api/workflows`.
- **Remote**: `[remote]` bind/token configuration, bearer authentication for non-loopback
  peers, `apsis-shell remote token|show`, and `--remote` daemon mode.

## Six KV-cache invariants

1. **Stable leading prefix** — fixed `STATIC_SYSTEM_PROMPT` (852 chars) and 20 canonical tools
   (`agent`, `bash`, `edit`, `exit_plan_mode`, `job`, `lsp`, `mcp`, `patch`, `question`, `read`,
   `run_code`, `search`, `skill`, `task`, `todo`, `view_image`, `web_fetch`, `web_search`, `workflow`,
   `write`) in strict alphabetical order; dynamic context (`cwd`, git branch, `AGENTS.md` up to
   8 KiB, skills catalog, memory) is injected only into the first user message.
2. **Verbatim round-trip** — `reasoning_content` and raw `tool_calls[].function.arguments` are
   returned to the engine without repacking or normalization.
3. **No side requests in the same slot** — session titles are generated locally and
   deterministically; parallel subagents use the optional `secondary_engine_url`.
4. **MTP / `dmax` unlock** — non-empty `tools[]`, `effort != off`, and `temperature = 0.0` by default.
5. **Append-only history + insert-time spill** — large tool outputs are spilled to disk once at
   insertion time; past messages are never rewritten retroactively.
6. **Cache-safe compaction** — summarization replays the same prefix with a trailing user
   instruction (`live` hit), then replaces the active slice with `<compacted-summary>` and
   `<recent-messages>` (`base` hit).

## Slash commands and TUI keys

| Command | Purpose |
|---|---|
| `/help` | Show command list |
| `/new`, `/clear` | Start a new session (keeps `base` KV) |
| `/compact [instructions]` | Cache-safe compaction; optional instructions guide the summary |
| `/plan [show\|view\|set <text>\|clear\|msg]`, `/build`, `/goal` | Plan mode and `plan.md` artifact, build mode, autonomous goal |
| `/effort` | Change `reasoning_effort` (warns about KV miss) |
| `/temp` | Set sampling temperature |
| `/permission [safe\|default\|auto\|never\|yolo]` | Sandbox and approval preset |
| `/permissions [list\|add\|remove ...]` | Manage wildcard permission rules |
| `/autonomy [on\|off\|status]` | Full autonomy: FullAccess + Unattended |
| `/hooks` | List configured hook events and counts |
| `/tasks` | Show the persisted task board |
| `/mcp`, `/skills` | Show/reload MCP servers and discovered skills |
| `/sessions`, `/resume`, `/fork` (`/branch`) | Session management and branching |
| `/undo`, `/rewind [N]`, `/diff` | Rewind turns and inspect/compare changes |
| `/rename`, `/init`, `/context`, `/doctor` | Session metadata, AGENTS.md, context breakdown, diagnostics |
| `/remember [type] <fact>`, `/memory [list\|search\|add\|forget\|consolidate\|auto]` | Project auto-memory |
| `/plugins` | List plugins and validation errors |
| `/prune` | Locally stub old large tool outputs (opt-in microcompact) |
| `/stats` | Open the per-step metrics view |
| `/exit`, `/quit` | Exit the TUI |

| Key | Action |
|---|---|
| `F1`, `Ctrl+G`, `Ctrl+/` | Keyboard shortcut help |
| `Ctrl+P`, `Ctrl+K` | Command palette (filter by name/description, `Up/Down`, `Enter`) |
| `Ctrl+R` | Saved sessions picker (`Enter` runs `/resume <id>`) |
| `Ctrl+F` | Transcript filter (`Enter` apply, `Esc` clear) |
| `Ctrl+L` | Clear the transcript view (session preserved) |
| `Ctrl+S` | Toggle the metrics table (`/stats`) |
| `Shift+Tab` | Toggle `Build` / `Plan` mode |
| `F2`, `Ctrl+B` | Show/hide the telemetry sidebar |
| `Ctrl+T` | Expand/collapse the `reasoning_content` block |
| `Tab` | Complete slash command |
| `Up`, `Down` | Input history (or completion selection) |
| `PgUp`, `PgDn`, mouse wheel | Scroll transcript |
| `Ctrl+U`, `Ctrl+W` | Clear input / delete previous word |
| `Esc` | Cancel the active turn / clear filter / close modal |
| `Ctrl+C` | Interrupt generation or return to idle |

## Code Mode / PTC (`run_code`)

The canonical `run_code({ code, timeout_ms? })` tool executes a JavaScript program on Node.js
(requires `node` in `PATH`, or an explicit `APSIS_JS_RUNTIME`; Node's permission model is only
used for Node) and lets the model call a chain of tools in one step through
`await tools.<name>(args)`. Methods resolve to the string content and throw on `is_error`.
The result is the program's `return` value (top-level `await` works); `console.log` is
collected under `[console]`.

Tool calls go through the same pipeline as direct calls: permissions, hooks, plan mode,
approvals, spill, `question`, snapshots/undo, todo, and diff metadata. Nested `run_code` is
forbidden. Limits: 120 s default / 600 s max, 128 tool calls per program, code <= 64 KB, output
<= 48 KB plus spill. Node runs with `--permission`, a scrubbed environment, and its own
process group killed on timeout/cancel; `process`, `fetch`, `WebSocket`, `EventSource`, and
`XMLHttpRequest` are hidden from user code. `run_code` is a mutating tool: blocked in plan mode
and read-only sandbox, subject to approval policy.

- **LSP (`lsp`)**: read-only tool with `diagnostics | definition | references | implementation | hover`.
  Positions use 1-based line/character with UTF-16 offsets. Servers are configured under
  `[lsp.servers.<id>]` (`command`, `args`, `extensions`, `language_id`, `env`,
  `initialization_options`) or auto-detected from `PATH` (`rust-analyzer`, `pyright-langserver`/
  `pylsp`, `typescript-language-server`, `gopls`, `clangd`, etc.). Each call runs a bounded
  stdio JSON-RPC session, opens the file transiently, answers server requests, and shuts down
  cleanly. Disable with `lsp.enabled = false` or `APSIS_LSP=0`.
- **PDF and images in `view_image`**: `%PDF-` input returns `pdfinfo` metadata, text extracted
  with `pdftotext -layout` for the selected pages (`pages: "1-3,5"`, first 8 pages by default,
  max 8), and OCR via `pdftoppm` (150 dpi) + Tesseract when no text layer exists or
  `ocr: true`. Raster images report dimensions/format/EXIF and optional OCR (`lang` en/rus).
- **Shell AST and auto-mode classifier**: `shell_ast.rs` is a quote-aware tokenizer/parser
  (pipes, lists, redirections, heredocs, `$(...)`, backticks, `<(...)`, ANSI-C `$'...'`,
  nested substitutions, wrappers such as `env`/`sudo`/`nohup`/`timeout`/`xargs`/`sh -c`/
  `find -exec`). Read-only fast paths, destructive/catastrophic detectors, and the
  deterministic auto-mode classifier are built on it. In `approval_policy = "auto"`, risky
  non-destructive commands become `Ask` with a reason; explicit allow/deny rules take
  precedence, `Unattended` auto-approves, and plan mode blocks mutations. Disable with
  `auto_classifier = false` or `APSIS_AUTO_CLASSIFIER=0`.
- **Computer use (`cua.*` inside `run_code`)**: `cua.help()`, `list_windows`, `get_state`,
  `focus_window`, `move`, `click`, `drag`, `scroll`, `type`, `key`,
  `screenshot({ocr?,lang?,path?})`, `ocr({path,lang?})`. Linux X11/XWayland via `wmctrl`,
  `xdotool`, ImageMagick `import`, and Tesseract. Every call passes through the permission,
  hook, and approval pipeline as `toolName="cua"`.

## Plugins and auto-memory

- **Plugins**: `.apsis/plugins/<name>/plugin.json` (or `.claude-plugin/plugin.json`, project
  and user roots) can combine `commands`, `agents`, `skills`, `hooks`, `mcp`/`mcpServers`, and
  `instructions`; paths must stay inside the plugin root; hooks can use
  `${APSIS_PLUGIN_ROOT}`/`${CLAUDE_PLUGIN_ROOT}`. Inspect with `apsis-shell plugins [--json]`,
  `/plugins`, or `GET /api/plugins`.
- **Local marketplace**: `~/.apsis/marketplace.json` and `<workspace>/.apsis/marketplace.json`
  (`{"plugins":[{"name","version","description","source"|"path"|"url"}]}`).
  `apsis-shell plugins search [q]` lists installed and catalog entries;
  `apsis-shell plugins install <name|dir|git-url> [--name N] [--force]` copies and validates a
  plugin into `.apsis/plugins/`; `remove` and `scaffold <name>` manage them. Arbitrary plugin
  UI widgets are intentionally not loaded: the Blood GUI remains a fixed 1:1 design; plugin
  commands appear in the palette and skills/agents in the registries.
- **Auto-memory**: `.apsis/memory/{user,feedback,project,reference}.md` plus a generated
  `MEMORY.md` index. Explicit `Remember that ...` directives (including the localized Russian
  phrase accepted by the parser) are saved automatically (`auto_memory = false` or
  `APSIS_AUTO_MEMORY=0` disables), deduplicated and consolidated with 24-per-type / 64-total
  limits; `/memory consolidate` triggers manually.

## Build and test

```bash
cargo test --release --workspace
cd ../forge && BLOOD_OFFLINE=1 ./build.sh test apps/apsis-forge/console_tests.blood
```
