<p align="center">
  <sub>
    <a href="#topology">TOPOLOGY</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#turn-lifecycle">TURN LIFECYCLE</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#compaction">COMPACTION</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#wire-protocol">WIRE PROTOCOL</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#modules">MODULES</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#storage">STORAGE</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#safety">SAFETY</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#daemon-api">DAEMON API</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#verify">VERIFY</a>
  </sub>
</p>

<br />

<p align="center">
  <strong>Apsis Shell — Architecture Reference</strong><br />
  System topology, KV-cache invariants, engine wire protocol, module map, and complete daemon API (HEAD <code>f82542d</code>).
</p>

Apsis Shell is a **56,130 LOC** KV-cache-first agent runtime consisting of three Rust crates (`apsis-shell-core`, `apsis-shell-daemon`, `apsis-shell-cli`), a 12-file native **Blood** GPU desktop console (`gui/`), and a unified launcher (`launcher/`). Every architectural boundary preserves the single KV-cache slot of **`apsis-core`** (`127.0.0.1:8789`, default `--profile 256k-turbo`: **`104.8 tok/s` `p12k` / `103.1 tok/s` `p36k`** on RTX 2060 6 GB) while exposing rich streaming telemetry to local and bearer-authenticated remote clients (**`196 passed; 0 failed`** via `cargo test --release --workspace`).

<br />

<a id="topology"></a>

### 1. System Topology

```mermaid
flowchart LR
    Core["apsis-core (127.0.0.1:8789)"]
    SecCore["secondary_engine_url (optional)"]
    EngineCli["EngineClient (HTTP/1.1 + SSE)"]
    ShellCore["apsis-shell-core (agent, tools, CacheGuard)"]
    Daemon["apsis-shelld (127.0.0.1:8790)"]
    Cli["apsis-shell (TUI, run, ACP v1)"]
    Gui["apsis-shell-gui (Blood GPU)"]
    Remote["Remote Client (Bearer token)"]

    Core -- "SSE: tokens, usage, apsis_tool_progress, apsis_prefill_progress" --> EngineCli
    EngineCli -- "POST /v1/chat/completions (Content-Length, no Origin)" --> Core
    ShellCore -. "parallel subagents" .-> SecCore
    EngineCli --> ShellCore
    ShellCore --> Daemon
    ShellCore --> Cli
    Daemon -- "REST + SSE /api/sessions/:id/events" --> Gui
    Daemon -- "REST + SSE (remote auth)" --> Remote
```

- **Static prefix verified (`./bin/apsis-shell bench-prefix`)**: `STATIC_SYSTEM_PROMPT` (`852 chars`, `~225 est tok`) + **20 canonical tools** (`7,075 chars`, `~1,862 est tok`) = **`7,927 chars` (`~1,982 est tok`)**, est. cold prefill **`7.93 s`** @ 250 tok/s (2.95× smaller than OpenCode `dummy_req.jsonl` at `23,399 chars / ~5,850 tok / 23.40 s`).
- **Live SSE seam**: `apsis_tool_progress` and `apsis_prefill_progress` flow unmodified from `apsis-core` through `EngineClient` → `AgentEvent` → `apsis-shelld` SSE → Blood GUI without adding tokens to the prompt.

<br />

<a id="turn-lifecycle"></a>

### 2. Turn &amp; Step Lifecycle

```mermaid
sequenceDiagram
    participant UI as Surface (GUI / TUI / ACP)
    participant Ag as AgentSession
    participant CG as CacheGuard
    participant EC as EngineClient
    participant Core as apsis-core
    participant PG as Permissions + Hooks
    participant Tools as ToolRegistry + Snapshots

    UI->>Ag: submit prompt (or steer mid-turn)
    Ag->>CG: build prefix (static prompt + 20 tools + verbatim history)
    Ag->>EC: stream chat completion (effort != off, temp = 0.0)
    EC->>Core: POST /v1/chat/completions (Content-Length, no chunked POST)
    Core-->>EC: SSE apsis_prefill_progress (if long prefill)
    EC-->>UI: prefill strip (shown only if >= 5 s)
    Core-->>EC: SSE tokens, reasoning_content, apsis_tool_progress
    EC-->>UI: streaming Markdown + live write/edit/patch path & bytes
    Core-->>EC: SSE final usage (cached_tokens, timing)
    EC-->>CG: record step audit (cold / live / base tier + hit %)
    loop each tool call (read-only parallel, mutating serial)
        Ag->>PG: PreToolUse hook + Permissions 2.0 + Shell AST / auto classifier
        alt approval required
            PG-->>UI: inline approval card (y / a / n + feedback)
            UI-->>PG: decision (logged to approvals.jsonl)
        end
        PG->>Tools: snapshot (if mutating) + execute + spill (> spill_max_bytes)
        Tools-->>Ag: result + diff metadata + PostToolUse / PostToolUseFailure hook
    end
    Ag-->>UI: append verbatim assistant turn + tool results to session.jsonl
```

<br />

<a id="compaction"></a>

### 3. Cache-Safe Compaction Flow

```mermaid
flowchart TD
    Check["Context >= compact_threshold_ratio (0.85)"] --> Replay["Replay exact prefix + trailing summary prompt"]
    Replay --> LiveHit["apsis-core: live KV-cache hit"]
    LiveHit --> Summary["Model emits structured summary"]
    Summary --> Replace["Replace active slice with compacted-summary + recent-messages"]
    Replace --> BaseHit["Next turn: base KV-cache hit (static prefix intact)"]
    BaseHit --> Log["Append compaction event to session.jsonl"]
```

Old history is never mutated retroactively in-place for previous turns; compaction appends an event-sourced replacement marker so `/undo`, `/fork`, and session projection stay deterministic.

<br />

<a id="wire-protocol"></a>

### 4. Core Engine Wire Protocol (`apsis-core`)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Engine liveness |
| `GET` | `/v1/models` | Available and loaded models |
| `GET` | `/v1/stats` | Live telemetry (`tok/s`, TTFT, cache, VRAM, expert slots, state) |
| `POST` | `/v1/model/load` | Load the configured model/profile |
| `POST` | `/v1/model/unload` | Unload the model |
| `POST` | `/v1/chat/completions` | OpenAI-compatible streaming SSE chat completions |

**Required wire invariants enforced by `engine_client.rs`:**

- **Explicit `Content-Length`, no `Origin`, no chunked POST** — custom HTTP/1.1 framing guarantees compatibility with `apsis-core`'s minimal parser (with `ureq` fallback for reads).
- **SSE framing &amp; keepalives** — handles both `Content-Length` and `Transfer-Encoding: chunked` responses, ignores blank lines and SSE comments including `: keepalive`, and parses `prompt_tokens`, `completion_tokens`, and `prompt_tokens_details.cached_tokens`.
- **`503` backoff &amp; cancellation** — honors `Retry-After` on busy/loading responses and checks the turn's atomic cancel flag between reads.
- **Verbatim tool round-trip** — preserves `reasoning_content` and raw `tool_calls[].function.arguments` strings without re-serialization.

**Apsis streaming SSE extensions (piggybacked on `delta` chunks):**

| JSON Field | Payload Fields | Purpose |
|---|---|---|
| `apsis_tool_progress` | `index`, `call_id`, `name`, `path`, `arguments_bytes` | Emitted during `tool_prep` so UIs display target file paths and growing byte counts while arguments stream |
| `apsis_prefill_progress` | `percent`, `read_tokens`, `total_tokens`, `reused_tokens`, `new_tokens`, `prefill_tok_s`, `elapsed_ms` | Emitted during long prefills; GUI renders a minimalist smoothed progress strip **only** when estimated/actual prefill `>= 5 s`, fading out on first decoded token |

<br />

<a id="modules"></a>

### 5. Canonical Tools &amp; Module Map

#### 20 Canonical Tools (strict alphabetical order)

| # | Tool | Mode / Mutability | Key Behavior |
|---:|---|---|---|
| 1 | `agent` | Orchestration | Subagents (`spawn\|fork\|send\|wait\|list`); serial on single slot, parallel with `secondary_engine_url` |
| 2 | `bash` | Mutating (AST-checked) | Shell execution with quote-aware AST analysis and timeout-to-background |
| 3 | `edit` | Mutating (snapshot) | Fuzzy-tolerant exact replacement, CRLF preservation, diff metadata |
| 4 | `exit_plan_mode` | Plan exit | Submits `plan.md` for user approval and switches session to `Build` mode |
| 5 | `job` | Job control | Background shell jobs (`start\|status\|list\|output\|kill`) |
| 6 | `lsp` | Read-only | Stdio JSON-RPC (`diagnostics\|definition\|references\|implementation\|hover`, 1-based UTF-16) |
| 7 | `mcp` | Lazy meta-tool | `list\|describe\|call\|resources\|read_resource\|prompts\|prompt` (0-token schema overhead) |
| 8 | `patch` | Mutating (snapshot) | Multi-hunk `*** Begin Patch` application with diff metadata |
| 9 | `question` | Interactive | Blocking multiple-choice question surfaced to TUI / GUI / ACP |
| 10 | `read` | Read-only | Line-numbered file slices (`offset`, `limit`) or directory listings |
| 11 | `run_code` | Mutating (sandboxed) | Node.js `--permission` JS runner with `await tools.*` and `cua.*` bridges |
| 12 | `search` | Read-only | Bounded regex/glob file search |
| 13 | `skill` | Catalog / loader | Loads digest-gated skills; `allowed-tools` grants scoped session rules |
| 14 | `task` | Task board | Persistent `<session_dir>/tasks.json` (`create\|update\|get\|list\|delete`, `owner`, `blocks`, `blocked_by`); inspect via `/tasks` |
| 15 | `todo` | Checklist | Per-session checklist with `active_form` and `blocked_by` |
| 16 | `view_image` | Read-only | Image metadata/EXIF/OCR; PDF `pdfinfo`, `pdftotext -layout`, `pdftoppm` + Tesseract fallback |
| 17 | `web_fetch` | Read-only | Fetch URL as `text`, `markdown` (default), or `html` |
| 18 | `web_search` | Read-only | Search web and return titles, URLs, snippets |
| 19 | `workflow` | Local DAG runner | `.apsis/workflows/*.toml\|json` (`list\|validate\|run`) |
| 20 | `write` | Mutating (snapshot) | Create/overwrite file with diff metadata and rewind snapshot |

#### Core Crate (`crates/apsis-shell-core/src/` — 24 modules + 9 tool files)

| Module | Responsibility |
|---|---|
| `lib.rs` | Public crate exports and module wiring |
| `agent.rs` | `AgentSession` loop, parallel read-only / serial mutating dispatch, build/plan/goal modes, 32 built-in slash commands, approvals, hooks, subagent bridge, live `cwd` rebinding |
| `config.rs` | Layered config (`~/.apsis/config.toml`, workspace, env overrides), `skills_include_home_agents`, `[permissions]`, `[lsp]`, `[remote]` |
| `cache_guard.rs` | Prefix byte/token accounting, step audit (`cold`/`live`/`base` tier, hit %), base fingerprint |
| `session.rs` | Event-sourced `session.jsonl`, message projection, fork/undo/rewind/snapshots, search, compaction/pruning events |
| `compaction.rs` | Cache-safe summarization replay and overflow retry |
| `spill.rs` | Insert-time head/tail spill of oversized tool outputs to disk |
| `engine_client.rs` | Custom HTTP/1.1 + SSE client (`Content-Length`, no `Origin`, `: keepalive`, `503 Retry-After`, `apsis_tool_progress`, `apsis_prefill_progress`) |
| `permissions.rs` | Sandbox modes, approval policies, wildcard rules (`deny > ask > allow`), `0600` `.apsis/permissions.local.json`, shell checks |
| `shell_ast.rs` | Quote-aware tokenizer/parser (pipes, redirections, heredocs, substitutions, wrappers) and deterministic auto-mode risk classifier |
| `hooks.rs` | 13-event hook loader/runner (`command` and `http`, matchers, fail-closed `onError`, input/output/context mutation) |
| `mcp.rs` | MCP stdio &amp; Streamable HTTP clients, lazy meta-tool, hot reload |
| `oauth.rs` | OAuth 2.0 Authorization Code + PKCE token management for MCP HTTP servers |
| `skills.rs` | Six-root discovery (`~/.agents/skills` toggleable), frontmatter parsing, SHA-256 digest-gated catalog, hot reload |
| `plugins.rs` | Plugin manifest loader (`plugin.json` / `.claude-plugin/plugin.json`), root-containment validation, marketplace discovery/install/scaffold |
| `custom.rs` | `BUILTIN_COMMAND_META`, custom `.apsis/commands/*.md` and `.apsis/agents/*.md` catalogs |
| `memory.rs` | Project auto-memory (`user`/`feedback`/`project`/`reference`), deduplication, 24/64 consolidation, `MEMORY.md` index |
| `code_mode.rs` | Node.js `--permission` runner for `run_code`, scrubbed env, process-group kill, call/output limits |
| `cua.rs` | Linux X11/XWayland computer-use helpers (`wmctrl`, `xdotool`, ImageMagick `import`, Tesseract OCR) |
| `lsp.rs` | Bounded stdio JSON-RPC LSP client/session manager, auto-detection, UTF-16 positioning |
| `workflow.rs` | DAG workflow parser (TOML/JSON), template engine, `max_parallel` `1..16`, run persistence |
| `subagent.rs` | Subagent lifecycle manager and runner trait (single-slot serial / secondary parallel) |
| `prompt.rs` | `STATIC_SYSTEM_PROMPT` (`852 chars`) and `canonical_tools()` (20 tools, strict alphabetical order) |
| `types.rs` | Shared domain types, `AgentEvent` enum, progress structs, telemetry snapshots |
| `tools/` | 9 built-in tool modules: `mod.rs`, `fs.rs`, `patch.rs`, `search.rs`, `shell.rs`, `task.rs`, `todo.rs`, `web.rs`, `image.rs` |

#### Daemon &amp; CLI Crates

| Crate | Files | Responsibility |
|---|---|---|
| `apsis-shell-daemon` | `lib.rs`, `main.rs`, `routes.rs`, `server.rs` | HTTP/1.1 + SSE server (`127.0.0.1:8790`), schedule runner, remote bearer auth, dynamic `cwd`-bound endpoints |
| `apsis-shell-cli` | `main.rs`, `acp.rs`, `tui/` | Unified CLI (`run`, `daemon`, `gui`, `remote`, `workflow`, `schedule`, `plugins`, `memory`, `bench-prefix`, ...), TUI, ACP v1 stdio |

#### Blood Desktop GUI (`gui/` — 12 `.blood` files)

| File | Responsibility |
|---|---|
| `package.blood` | Blood package manifest (`apsis-shell`, entry `apsis_shell.main`) |
| `main.blood` | Shell chrome, `55 px` header, `Ctrl+K` palette, overlays, event pump, daemon wiring |
| `state.blood` | App state, messages, queue, demo fixtures, `DEFAULT_PORT = 8790`, helpers |
| `client.blood` | Loopback HTTP/1.1 + SSE client and JSON parsers for `apsis-shelld` |
| `theme.blood` | Dark/Light monochrome tokens, IBM Plex fonts, layout constants (`1440 px`, `680 px` column) |
| `prefs.blood` | `UiPrefs` service (`dark\|light`, `en\|ru`), persisted in `~/.apsis/gui.prefs` |
| `markdown.blood` | Dependency-free streaming Markdown renderer (headings, tables, code blocks, links, rules) |
| `selection.blood` | Drag text selection across transcript/questions, `Ctrl+C` clipboard copy, link hit-testing |
| `optics.blood` | Vector/canvas visuals: context spiral, dot meters, step chart, window icons |
| `view_agent.blood` | Screen 1 — **Agent**: transcript, live tool/prefill progress strips, left turn-nav tick rail, queue, steering, inline approvals, questions |
| `view_monitor.blood` | Screen 2 — **Monitor**: engine/slot telemetry, step metrics, cache audit breakdown |
| `view_extensions.blood` | Screen 3 — **MCP &amp; Skills**: 4-KPI strip and lazy token-savings table |

<br />

<a id="storage"></a>

### 6. Session &amp; Workspace Storage

#### Per-session directory (`~/.apsis/sessions/<session-id>/`)

| File / Dir | Purpose |
|---|---|
| `session.jsonl` | Append-only event log (meta, messages, turns, tool calls/results, mode/permission changes, compaction, snapshots, undo marks) |
| `artifacts/` (spill files) | Full tool outputs spilled at insertion time |
| `plan.md` | Persisted plan artifact managed by `/plan` and `exit_plan_mode` |
| `queue.json` | Durable prompt queue (`manual` items remain owned by the GUI client across restarts) |
| `approvals.jsonl` | Approval audit trail (`asked`/`decided`, mode `0600`) |
| `tasks.json` | Persistent `task` board state (`owner`, `active_form`, `status`, `blocks`, `blocked_by`) |

#### Workspace configuration (`<workspace>/.apsis/`)

`config.toml`, `permissions.local.json` (mode `0600`), `hooks.json`, `mcp.json`, `skills/`, `agents/*.md`, `commands/*.md`, `workflows/*.toml|json`, `plugins/<name>/plugin.json`, `marketplace.json`, `memory/{user,feedback,project,reference}.md` + `MEMORY.md`.

<br />

<a id="safety"></a>

### 7. Permissions 2.0, Shell AST &amp; 13 Lifecycle Hooks

- **Sandbox modes**: `read_only`, `workspace_write`, `full_access`.
- **Approval policies**: `ask`, `auto`, `never`, `unattended`.
- **Presets**: `safe` (`read_only` + `ask`), `default` (`workspace_write` + `ask`), `auto` (`workspace_write` + `auto`), `never`, `yolo` (`full_access` + `unattended`).
- **Rule precedence**: `deny > ask > allow` with wildcard `Tool(pattern)` syntax in `[permissions]` and `.apsis/permissions.local.json` (`0600`).
- **`Plan` mode**: strictly blocks mutating tools; only `exit_plan_mode` or `/build` exits it.
- **Auto classifier**: deterministic `shell_ast.rs` analysis escalates risky non-destructive commands to `Ask` with a reason; explicit allow/deny rules win; `APSIS_AUTO_CLASSIFIER=0` disables.
- **Hook events (13)**: `SessionStart`, `SessionEnd`, `UserPromptSubmit`, `PreToolUse`, `PermissionRequest`, `PostToolUse`, `PostToolUseFailure`, `Stop`, `PreCompact`, `PostCompact`, `Notification`, `SubagentStart`, `SubagentStop`.
- **Hook types**: `command` (stdin JSON, exit code `2` blocks) and `http` (POST JSON with `headers` and `allowedEnvVars`). Supports `decision: "block"`, `systemMessage`, `hookSpecificOutput` (`permissionDecision`, `updatedInput`, `updatedToolOutput`, `additionalContext`), and fail-closed `onError: "deny"`.

<br />

<a id="daemon-api"></a>

### 8. Daemon HTTP/1.1 + SSE API (`apsis-shelld`)

Default bind: **`127.0.0.1:8790`**. Every route below is verified directly against `crates/apsis-shell-daemon/src/routes.rs`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Daemon liveness and version |
| `GET` | `/api/telemetry` | Engine snapshot plus local step ledger |
| `GET` / `POST` | `/api/sessions` | List or create sessions |
| `GET` | `/api/sessions/search` | Full-text session search (`?q=`) |
| `GET` / `PATCH` / `DELETE` | `/api/sessions/:id` | Read state, rename, or delete a session |
| `POST` / `PATCH` | `/api/sessions/:id/rename` | Rename session alias |
| `POST` | `/api/sessions/:id/select` | Resume / select active session |
| `POST` | `/api/sessions/:id/cwd` | Rebind per-session working directory (permissions, MCP, skills, hooks, subagents; injects `<system-reminder>` without rewriting history; updates dynamic endpoints) |
| `GET` | `/api/sessions/:id/messages` | Projected session history (alias: `/api/sessions/:id/history`) |
| `GET` | `/api/sessions/:id/events` | SSE stream of `AgentEvent` updates (`: keepalive`) |
| `POST` | `/api/sessions/:id/prompt` | Execute prompt (`steer?: bool` when busy) |
| `POST` | `/api/sessions/:id/command` | Execute a slash command |
| `POST` | `/api/sessions/:id/cancel` | Cancel active turn |
| `POST` | `/api/sessions/:id/steer` | Inject steering message mid-turn |
| `POST` | `/api/sessions/:id/approval` | Resolve pending approval (`approved`, `always?`, `feedback?`) |
| `POST` | `/api/sessions/:id/answer` | Answer pending `question` tool |
| `GET` / `POST` / `DELETE` | `/api/sessions/:id/queue` | List, enqueue (`manual?: bool`), or clear durable queue |
| `PATCH` / `DELETE` | `/api/sessions/:id/queue/:qid` | Edit or remove a single queued prompt |
| `GET` / `PUT` / `POST` | `/api/sessions/:id/plan` | Read or save `plan.md` artifact |
| `POST` | `/api/sessions/:id/fork` | Fork session lineage |
| `POST` | `/api/sessions/:id/undo` | Undo last turn and restore snapshots |
| `POST` | `/api/sessions/:id/rewind` | Rewind `N` turns and restore snapshots |
| `GET` | `/api/sessions/:id/diff` | Structured diff of last turn |
| `GET` | `/api/vcs/diff` | Working-tree diff in same shape (follows active `cwd`) |
| `GET` | `/api/files` | Workspace file index for mentions (`?q=`, follows active `cwd`) |
| `GET` | `/api/mcp` | MCP status and lazy catalog (follows active `cwd`) |
| `POST` | `/api/mcp/reload` | Reload MCP servers (follows active `cwd`) |
| `GET` | `/api/skills` | Discovered skills (follows active `cwd`) |
| `GET` | `/api/commands` | Built-in and custom command catalog (follows active `cwd`) |
| `GET` | `/api/agents` | Built-in and custom agent catalog (follows active `cwd`) |
| `GET` | `/api/plugins` | Plugin manifests and validation errors (follows active `cwd`) |
| `GET` / `POST` | `/api/schedules` | List or create daemon-level scheduled prompts |
| `PATCH` / `DELETE` | `/api/schedules/:id` | Update or remove a scheduled prompt |
| `POST` | `/api/schedules/:id/run` | Trigger a scheduled prompt immediately |
| `GET` | `/api/workflows` | List discovered DAG workflows |
| `GET` | `/api/workflows/runs` | Recent persisted workflow runs (`?limit=`) |
| `GET` | `/api/workflows/:name` | Inspect a single workflow definition |
| `POST` | `/api/workflows/:name/run` | Run a workflow DAG with optional args |
| `POST` | `/api/engine/start` | Proxy: start `apsis-core` |
| `POST` | `/api/engine/stop` | Proxy: stop `apsis-core` |
| `POST` | `/api/engine/load` | Proxy: load configured model/profile |
| `POST` | `/api/engine/unload` | Proxy: unload model |

**Remote control-plane auth:** launching with `--remote` (or `[remote]` config / `APSIS_REMOTE_BIND`) enforces constant-time bearer authentication (`Authorization: Bearer <token>` or `?token=<token>`) for all non-loopback peers using `remote.token` / `remote.token_file` (`~/.apsis/remote.token`, mode `0600`). Manage with `apsis-shell remote status | token [--rotate] | url`.

<br />

<a id="verify"></a>

### 9. Build, Test &amp; Headless GUI Verification

```bash
# Rust workspace (196 passed; 0 failed)
cargo test --release --workspace

# Prefix budget check
./bin/apsis-shell bench-prefix

# Blood GUI check & build
./gui/build.sh check apsis_shell.main
./gui/build.sh build apsis_shell.main -o bin/apsis-shell-gui

# Headless Blood GUI screenshot (keeps RTX 2060 VRAM untouched on AMD iGPU)
flock /tmp/apsis-gpu.lock env WGPU_ADAPTER_NAME="AMD Radeon" APSIS_DEMO=1 \
  APSIS_SHELL_VIEW=agent ./bin/apsis-shell-gui --headless-render out.png --frames 20

# Companion Forge console tests
cd ../forge && BLOOD_OFFLINE=1 ./build.sh test apps/apsis-forge/console_tests.blood
```

<br />

<p align="center">
  <sub>MIT License &middot; See <a href="../LICENSE"><code>LICENSE</code></a> &middot; <a href="README.md">README</a> &middot; <a href="../core/README.md">Apsis Core</a> &middot; <a href="../forge/README.md">Apsis Forge</a></sub>
</p>
