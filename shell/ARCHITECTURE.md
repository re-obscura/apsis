# Apsis Shell — Architecture

Apsis Shell is a lightweight, KV-cache-first agent runtime and telemetry console for the
local single-slot Apsis Core inference engine. It is implemented as a Rust workspace plus a
native Blood GPU desktop application.

```text
apsis-core (OpenAI-compatible API, 127.0.0.1:8789)
        │
        ├── apsis-shell-core      agent loop, sessions, tools, permissions, hooks, MCP, skills, ...
        │        │
        │        ├── apsis-shell-daemon   HTTP/1.1 + SSE API on 127.0.0.1:8790
        │        └── apsis-shell-cli      TUI, headless run, ACP stdio, CLI utilities
        │
        └── apsis-shell-gui (Blood)       desktop console: Agent, Monitor, MCP & Skills, States
```

## 1. KV-cache-first invariants

1. **Immutable leading prefix** — `STATIC_SYSTEM_PROMPT` (852 chars) and 20 canonical tool
   schemas serialized in strict alphabetical order (7,927 chars total, ~1,982 estimated
   tokens). Session-specific data (`cwd`, git branch, `AGENTS.md`/`CLAUDE.md`, skills catalog,
   memory) is injected only into the first user message.
2. **Verbatim round-trip** — `reasoning_content` and raw `tool_calls[].function.arguments`
   are returned to the engine unchanged.
3. **No side requests in the single slot** — titles are generated locally; parallel subagents
   use the optional `secondary_engine_url`.
4. **MTP/dmax-friendly defaults** — non-empty `tools[]`, `effort != off`, `temperature = 0.0`.
5. **Append-only history with insert-time spill** — large tool outputs are written to files
   once and represented by a compact head/tail notice in the transcript.
6. **Cache-safe compaction** — the summarization call replays the exact prefix plus a trailing
   user instruction (`live` cache hit), then replaces the active slice with
   `<compacted-summary>` plus `<recent-messages>` (`base` cache hit).

`CacheGuard` records usage and audits each step, reporting cold/live/base tiers and hit
percentage.

## 2. Engine contract (`apsis-core`)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Engine liveness |
| `GET` | `/v1/models` | Available/loaded models |
| `GET` | `/v1/stats` | Live telemetry: tok/s, TTFT, cache, VRAM, slots, state |
| `POST` | `/v1/model/load` | Load the configured model/profile |
| `POST` | `/v1/model/unload` | Unload the model |
| `POST` | `/v1/chat/completions` | Streaming SSE chat completions (OpenAI-compatible) |

Requests include `model`, `messages`, `tools`, `reasoning_effort`, `temperature`,
`max_tokens`, and `stream`. Responses are parsed from SSE `data:` chunks with usage details
(`prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`) and timing.
`503` responses honor `Retry-After` and cancellation.

## 3. Canonical tools

The 20 tools exposed to the model:

`agent`, `bash`, `edit`, `exit_plan_mode`, `job`, `lsp`, `mcp`, `patch`, `question`, `read`,
`run_code`, `search`, `skill`, `task`, `todo`, `view_image`, `web_fetch`, `web_search`,
`workflow`, `write`.

Key implementation details:

- **`read`/`write`/`edit`/`patch`** — path-scoped file operations with fuzzy edit matching,
  CRLF preservation, unified diff metadata, and file snapshots for rewind.
- **`bash`/`job`** — timeout-to-background shell execution, background job output and kill.
- **`search`** — regex/glob file search with result caps.
- **`view_image`** — image metadata/EXIF plus OCR; PDF text extraction via `pdftotext` and
  OCR fallback via `pdftoppm` + Tesseract.
- **`lsp`** — language-server diagnostics, definition, references, implementation, hover over
  stdio JSON-RPC with 1-based UTF-16 positions.
- **`run_code`** — JavaScript code mode on Node.js with `await tools.*` and `cua.*` bridges,
  permission pipeline integration, timeouts, and call limits.
- **`mcp`** — lazy meta-tool (`list`, `describe`, `call`, `resources`, `read_resource`,
  `prompts`, `prompt`) that keeps MCP schemas out of the static prefix.
- **`agent`** — subagent management (`spawn`, `fork`, `send`, `wait`, `list`) with serial
  execution on single-slot engines and parallel execution with a secondary engine.
- **`question`** — blocking multiple-choice questions surfaced to UI/ACP clients.
- **`skill`** — skills listing and loading; `allowed-tools` frontmatter grants temporary
  allow rules for the loaded skill.
- **`task`** — persistent per-session task board (`create`, `update`, `get`, `list`, `delete`)
  stored in `<session_dir>/tasks.json` with owner, active form, status, and dependency fields.
- **`todo`** — per-session checklist with `active_form` and `blocked_by`.
- **`workflow`** — local DAG workflow execution (`.apsis/workflows/*.toml|json`).
- **`exit_plan_mode`** — plan-mode tool that submits the plan for approval and switches the
  session to build mode.

## 4. Core modules (`crates/apsis-shell-core/src`)

| Module | Responsibility |
|---|---|
| `agent.rs` | Agent session loop, step/tool orchestration, modes (build/plan/goal), slash commands, approvals, hooks integration, subagent bridge |
| `config.rs` | Config loading from `~/.apsis/config.toml`, workspace config, and environment overrides |
| `cache_guard.rs` | Prefix accounting, step cache audit, token estimation |
| `session.rs` | Event-sourced JSONL sessions, derivation to chat messages, fork/undo/rewind/snapshots, search, compaction/pruning events |
| `compaction.rs` | Cache-safe summarization and overflow retry |
| `spill.rs` | Head/tail spill of large tool outputs to disk |
| `tools/` | Built-in tool implementations (`fs`, `patch`, `search`, `shell`, `todo`, `web`, `image`) |
| `engine_client.rs` | HTTP/SSE client for `apsis-core`, retries, cancellation, stats polling |
| `permissions.rs` | Sandbox modes, approval policies, wildcard allow/ask/deny rules, persistent rules, shell command checks |
| `shell_ast.rs` | Quote-aware shell tokenizer/parser and risk classification |
| `hooks.rs` | Claude-compatible hook loader/runner (`command` and `http` hooks, matchers, fail-closed `onError`) |
| `mcp.rs` / `oauth.rs` | MCP stdio/HTTP clients, lazy meta-tool, OAuth 2.0/PKCE token handling |
| `skills.rs` | Six-root skill discovery, frontmatter parsing, digest-gated catalog, reload |
| `plugins.rs` | Plugin manifests (`plugin.json`), validation, marketplace discovery/install |
| `custom.rs` | Custom commands and agents from Markdown files |
| `memory.rs` | Project auto-memory (`user`/`feedback`/`project`/`reference`) and consolidation |
| `code_mode.rs` | Node.js runner for `run_code` with permission sandbox |
| `cua.rs` | X11/XWayland computer-use helpers (`wmctrl`, `xdotool`, ImageMagick, OCR) |
| `lsp.rs` | LSP client/session management |
| `workflow.rs` | DAG workflow parser, template rendering, parallel execution, run persistence |
| `subagent.rs` | Subagent lifecycle manager and runner trait |
| `prompt.rs` / `types.rs` | Static prompt, canonical tool schemas, shared data types and events |

## 5. Session storage

Each session directory (`~/.apsis/sessions/<session-id>/`) holds:

- `session.jsonl` — append-only event log (meta, messages, assistant turns, tool calls and
  results, mode/permission changes, compaction summaries, snapshots, undo marks).
- `artifacts/` or spill files — full large tool outputs.
- `plan.md` — persisted plan artifact.
- `queue.json` — durable prompt queue (`manual` items stay owned by the client).
- `approvals.jsonl` — approval audit records (`asked`/`decided`, mode `0600`).
- `tasks.json` — persistent task board state.

Forking copies the event lineage with a new root pointer; undo/rewind uses recorded file
snapshots and marks events undone without deleting history.

## 6. Permissions and modes

- **Sandbox modes**: `read_only`, `workspace_write`, `full_access`.
- **Approval policies**: `ask`, `auto`, `never`, `unattended`.
- **Presets**: `safe` (read-only + ask), `default` (workspace-write + ask), `auto`
  (workspace-write + auto), `never`, `yolo` (full-access + unattended).
- **Rules**: `[permissions] allow/ask/deny` in config and `.apsis/permissions.local.json`
  with precedence `deny > ask > allow`; wildcard `Tool(pattern)` matching.
- **Plan mode** is strictly read-only for mutating tools; only `exit_plan_mode` and `/build`
  can leave it.
- **Auto classifier**: deterministic shell AST analysis escalates risky commands to `Ask`
  with a reason.
- **Approval feedback**: rejected tool calls can include user feedback returned to the model.

## 7. Hooks

Configured in `~/.apsis/hooks.json` and `<workspace>/.apsis/hooks.json` (plus plugin hooks):
`{ "hooks": { "<Event>": [{ "matcher": "...", "hooks": [ ... ] }] } }`.

Events: `SessionStart`, `SessionEnd`, `UserPromptSubmit`, `PreToolUse`, `PermissionRequest`,
`PostToolUse`, `PostToolUseFailure`, `Stop`, `PreCompact`, `PostCompact`, `Notification`,
`SubagentStart`, `SubagentStop`.

Hook types: `command` (shell process, stdin JSON payload, exit code 2 = block) and `http`
(POST JSON, configurable headers and `allowedEnvVars`). Hook output may return
`decision: "block"`, `systemMessage`, and `hookSpecificOutput` with `permissionDecision`,
`updatedInput`, `updatedToolOutput`, or `additionalContext`. `onError: "deny"` makes spawn
errors/timeouts/non-zero exits fail closed.

## 8. Daemon API (`apsis-shell-daemon`)

Default bind `127.0.0.1:8790`. Main routes:

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Daemon liveness and version |
| `GET` | `/api/telemetry` | Engine snapshot plus local step ledger |
| `GET`/`POST` | `/api/sessions` | List/create sessions |
| `GET`/`DELETE` | `/api/sessions/:id` | Session state/delete |
| `PATCH` | `/api/sessions/:id` | Rename (`POST /rename` alias) |
| `GET` | `/api/sessions/:id/messages` | Projected session history |
| `POST` | `/api/sessions/:id/prompt` | Run a prompt (`steer?: bool` while busy) |
| `POST` | `/api/sessions/:id/command` | Execute a slash command |
| `POST` | `/api/sessions/:id/cancel` | Cancel the active turn |
| `POST` | `/api/sessions/:id/approval` | Resolve approval (`approved`, `always?`, `feedback?`) |
| `POST` | `/api/sessions/:id/answer` | Answer a pending `question` |
| `POST` | `/api/sessions/:id/steer` | Inject a steering message into the running turn |
| `GET`/`POST`/`DELETE` | `/api/sessions/:id/queue` | Inspect, enqueue, or clear queued prompts |
| `PATCH`/`DELETE` | `/api/sessions/:id/queue/:qid` | Edit or remove one queued prompt |
| `GET` | `/api/sessions/:id/plan` | Read persisted plan artifact |
| `PUT`/`POST` | `/api/sessions/:id/plan` | Save plan artifact |
| `POST` | `/api/sessions/:id/fork` | Fork session |
| `POST` | `/api/sessions/:id/undo`, `/rewind` | Undo turns and restore snapshots |
| `GET` | `/api/sessions/:id/diff` | Structured changes of the last turn |
| `GET` | `/api/vcs/diff` | Working-tree diff in the same shape |
| `GET` | `/api/sessions/:id/events` | SSE stream of agent events |
| `GET` | `/api/sessions/search` | Full-text session search |
| `GET` | `/api/files` | Workspace file index for mentions |
| `POST` | `/api/sessions/:id/select` | Resume/select a session |
| `GET`/`POST` | `/api/mcp`, `/api/mcp/reload` | MCP status and reload |
| `GET` | `/api/skills` | Discovered skills |
| `GET` | `/api/commands`, `/api/agents` | Custom and built-in command/agent catalogs |
| `GET` | `/api/plugins` | Plugin manifests and validation errors |
| `GET`/`POST`/`DELETE` | `/api/schedules` | Daemon scheduled prompts |
| `GET`/`POST` | `/api/workflows` | Workflow catalog and runs |
| `POST` | `/api/engine/start`, `/stop`, `/load`, `/unload` | Engine lifecycle proxy |

Remote mode (`--remote` or `[remote]` config) binds the configured address and requires a
bearer token from `remote.token` or `remote.token_file` (mode `0600`) for non-loopback peers.

## 9. CLI, TUI, and GUI

- **CLI (`apsis-shell`)** — interactive TUI, `run` (headless, `--output-format
  text/json/stream-json`, `--mode build/plan/goal`, `--effort`, `--permission-mode`),
  `daemon`, `gui`, `sessions`, `mcp`, `skills`, `plugins`, `memory`, `doctor`, `status`,
  `config`, `export`, `schedule`, `workflow`, `remote`, `acp`, `bench-prefix`.
- **TUI** — command palette, session picker, transcript filter, shortcut help, mode toggle,
  reasoning block toggle, input history, modal question cards, metrics view.
- **ACP** — Agent Client Protocol v1 over stdio (initialize, new session, prompt, cancel,
  set mode, streaming session updates, permission requests).
- **Blood GUI** — fixed monochrome layout with golden-ratio split (`1.618fr 1fr`), header
  height 55, content max width 680, IBM Plex fonts. Screens: Agent, Monitor, MCP & Skills,
  States. Agent features: palette with fuzzy search and scope tabs, per-session drafts,
  double-Esc stop, approval card with reject feedback, multi-select questions, queue editing,
  steering, two-source diff overlay with reviewed markers, context usage meter, autonomy
  confirmation, grouped shortcut help, Markdown rendering, and smooth auto-follow.
  Theme/localization: dark + English defaults; `Ctrl+T` toggles light/dark, `Ctrl+L` toggles
  English/Russian; persisted in `~/.apsis/gui.prefs` and overridable with `APSIS_THEME` /
  `APSIS_LANG`.

## 10. Build and verification

```bash
cargo test --release --workspace
./gui/build.sh check apsis_shell.main
./gui/build.sh build apsis_shell.main -o bin/apsis-shell-gui
cd ../forge && BLOOD_OFFLINE=1 ./build.sh test apps/apsis-forge/console_tests.blood
```

Headless GUI render (for visual checks):

```bash
flock /tmp/apsis-gpu.lock env WGPU_ADAPTER_NAME="AMD Radeon" APSIS_DEMO=1 \
  APSIS_SHELL_VIEW=agent ./bin/apsis-shell-gui --headless-render out.png --frames 20
```
