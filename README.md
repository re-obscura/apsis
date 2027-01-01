# Apsis

**Apsis** is a local-first platform for running large language models and driving an agentic engineering workflow on your own hardware. It pairs a hardware-aware Vulkan inference engine with a monochrome agent console and a first-run calibration app — one coherent stack, no cloud, no CUDA, no Python runtime.

The name comes from orbital mechanics: the *apsis* is the point of closest approach. It is where the model meets your machine.

## The platform

| Component | Directory | Primary binary | What it is |
|---|---|---|---|
| **Apsis Core** | `core/` | `apsis-core` | Rust + Vulkan 1.3 inference server with hybrid VRAM / host-RAM memory. Hot MoE experts stay pinned in VRAM behind INT8 DP4A shaders; cold experts run on AVX2 CPU threads; long-context Q8 KV pages live in RAM. OpenAI-compatible HTTP API. |
| **Apsis Shell** | `shell/` | `apsis-shell` · `apsis-shelld` · `apsis-shell-gui` | Agent runtime, daemon, terminal TUI, and monochrome desktop console: tool execution, permissions, sessions, telemetry, MCP, skills, plugins and hooks. One-click launcher (`apsis`) starts the whole stack. |
| **Apsis Forge** | `forge/` | `apsis-forge` | First-run app for hardware calibration, resumable model/drafter shard downloads, and profile generation. It turns a machine into a tuned Apsis deployment. |

**Flow:** Forge probes the machine and writes a profile + model layout → Core serves the model on localhost → Shell connects the agent/console to Core and streams telemetry and tools through the daemon. Every surface shares the same warm monochrome palette (`#000` ground, `#f4f2ec` / `#cfcdc7` ink, `#ee7b63` coral accent, `#86c486` green confirmation) and IBM Plex typography.

## Why it is different

- **Runs big models on small GPUs.** Qwen4-35B-A3B at 252K context on a 6 GB RTX 2060: **55.2 tok/s warm decode** (62.1 tok/s @ 36.5K, 68.9 tok/s @ 11.7K under `--profile 256k-zs`), with **KL = 0.000e+00** against the synchronous baseline. Full 512K context is one profile flag away.
- **Hybrid memory by design.** Only the active working set lives in VRAM. Hot experts are selected by usage hysteresis (2,420 slots on a clean RTX 2060), cold misses execute on parallel AVX2 threads without crossing PCIe, and KV pages sit in host RAM.
- **Zero-stall speculative execution.** MTP draft/verify runs deterministically; CPU expert misses are hidden behind the GPU pipeline rather than in front of it.
- **No vendor lock-in.** Vulkan 1.3 compute shaders only — no CUDA, no ROCm, no Python runtime in the serving path.
- **A serious agent surface.** Apsis Shell brings a compact static prompt prefix (20 canonical tools, ~7.9k chars), permissions 2.0 with wildcard allow/ask/deny rules, prompt presets, reject-with-feedback approvals and an audit log, plus a deterministic auto-mode shell classifier over a quote-aware shell AST, LSP navigation + diagnostics (`lsp`), PDF/document text via `pdftotext` with automatic OCR fallback (`view_image`), lifecycle hooks (`command` + `http`, fail-closed `onError`, `PermissionRequest`, subagent hooks), MCP with OAuth/prompts/resources, skills, plugins + marketplace, DAG workflows, remote control-plane, ACP v1, `run_code` / computer-use, durable prompt queue, persistent sessions, plan artifacts, a persistent task board, rewind, diff with two sources, memory, a keyboard-driven TUI (palette, sessions picker, transcript filter, shortcut help), and a desktop GUI built in Blood. The GUI ships with the reference dark interface in English by default, plus a light theme and Russian locale: `Ctrl+T` toggles theme, `Ctrl+L` toggles language (or use the command palette), persisted in `~/.apsis/gui.prefs` and overridable with `APSIS_THEME` / `APSIS_LANG`.

## Repository layout

```
apsis/
├── core/        Apsis Core — Rust + Vulkan 1.3 inference engine
├── shell/       Apsis Shell — Rust daemon/CLI + Blood desktop GUI + launcher
└── forge/       Apsis Forge — hardware calibration, shard download, profiles
```

## Quick start

```bash
# 1. Build and run Apsis Core
cd core
cargo build --release
./scripts/run-api.sh --profile 256k-zs       # serves on http://127.0.0.1:8789

# 2. Build Apsis Shell (daemon + CLI + desktop GUI)
cd ../shell
cargo build --release
mkdir -p bin
cp target/release/apsis-shell target/release/apsis-shelld bin/
./gui/build.sh build apsis_shell.main -o "$PWD/bin/apsis-shell-gui"

# 3. Build Apsis Forge (Blood desktop app)
cd ../forge
./build.sh build apsis_forge.main -o "$PWD/build/apsis-forge"

# 4. Install and start everything from one shortcut
cd ../shell
./launcher/install.sh                       # installs ~/.local/bin/apsis + desktop entries
apsis start                                 # starts Core + daemon + GUI; reuses a healthy Core
```

## Engineering standards

- Determinism is a product feature: zero-stall and synchronous paths must stay bit-identical (`KL = 0.000e+00`).
- New optimizations are opt-in behind environment flags or held to parity (`KL ≤ 0.005`); default behaviour stays exact.
- `LMX_*` environment knobs remain the low-level engine tuning interface.
- The desktop and CLI surfaces stay local: loopback HTTP only, no telemetry leaves the machine.
- License: [MIT](LICENSE).

---

**Apsis** · Core · Shell · Forge — *the closest point to your own machine.*

