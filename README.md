# Apsis

**Apsis** is a local-first platform for running large language models and driving an agentic engineering workflow on your own hardware. It pairs a hardware-aware Vulkan inference engine with a monochrome agent console and a first-run calibration app — one coherent stack, no cloud, no CUDA, no Python runtime.

The name comes from orbital mechanics: the *apsis* is the point of closest approach. It is where the model meets your machine.

Everything runs over loopback HTTP — no cloud, no CUDA, no ROCm, and no Python runtime in the serving path.

> [!NOTE]
> **Flagship reference result (`--profile 256k-turbo`, default):** **`104.8 tok/s` (`p12k`) / `103.1 tok/s` (`p36k`, `103.7` cold) / `76.7 tok/s` (`short`)** on a single **RTX 2060 6 GB** (`DFlash2 turbo-universal` Q8 + Zero-Stall, `2,262` expert slots, `5.53 GB` + `356.8 MiB` reserve). Native `blk.40` MTP (`--profile 256k-zs`) delivers **`83.5 tok/s` (`p36k`) / `76.6 tok/s` (`p12k`) / `70.9 tok/s` (`short`)** and reached the historical **`55.2 tok/s` at 252K context** (`KL = 0.000e+00`). Full 512K context is one flag away via `--profile 512k`.

<br />

<a id="platform"></a>

### The Platform

| Pillar | Directory | Binary / Port | Role |
|---|---|---|---|
| [**Apsis Core**](core/README.md) | `core/` | `apsis-core` &middot; `:8789` | Rust + Vulkan 1.3 inference server for **Qwen4-35B-A3B** (`qwen4exp`, 30 GDN + 10 QSA + native `blk.40` MTP). Hot MoE experts stay pinned in VRAM behind INT8 DP4A shaders; cold experts run asynchronously on AVX2 CPU threads; Q8 KV pages live in host RAM. OpenAI-compatible HTTP API. |
| [**Apsis Shell**](shell/README.md) | `shell/` | `apsis-shell` &middot; `apsis-shelld` &middot; `apsis-shell-gui` &middot; `:8790` | KV-cache-first agent harness (`56.1K LOC` across 3 Rust crates + 12-file Blood desktop GUI + `launcher/`). Immutable **7,927-char** prefix across **20 canonical tools**, permissions 2.0, MCP, skills, plugins, DAG workflows, `run_code`, X11/XWayland computer use, LSP, TUI, CLI, ACP v1 stdio, and bearer-auth Remote mode. |
| [**Apsis Forge**](forge/README.md) | `forge/` | `apsis-forge` | Native Blood first-run calibration app. Probes CPU (AVX2/AVX-512/VNNI), RAM, all GPUs (dGPU/iGPU display routing), VRAM, disk, and OS; previews expected tok/s live; manages resumable SHA-256 shard downloads via `apsis-core download`; writes tuned profiles and launches Core + Shell. |

<br />

<a id="topology"></a>

### Platform Topology

<p align="center"><img src="docs/assets/apsis-stack.svg" alt="Apsis Platform Topology" width="100%" /></p>

**Forge** inspects your hardware and writes a calibrated profile alongside verified model shards under `$LMX_MODELS/<model>/<variant>/`. **Core** binds `127.0.0.1:8789` and serves OpenAI-compatible completions, DFlash2 Turbo / native MTP speculative decoding, and live `/v1/stats` telemetry. **Shell** connects on `127.0.0.1:8790`, preserves Core's single-slot KV prefix byte-for-byte, and streams live tool and prefill progress into the desktop console, TUI, CLI, or editor via ACP v1.

<br />

<a id="why-apsis"></a>

### Why Apsis

#### Small-GPU Long Context

**Half a million tokens never belonged inside 6 GB of VRAM — only the active working set does.**

Q8 KV pages live permanently in host RAM while dedicated Vulkan `kvc_copy_fast` shaders pull only the top-k working set into VRAM. Hot experts stay resident behind usage-based hysteresis (**2,262 slots** under `256k-turbo`, **2,557 slots** under `256k-zs` on a clean RTX 2060), while cold misses evaluate on parallel AVX2 threads without pulling weights over PCIe. With `qwen4exp`, `--profile 256k-turbo` delivers **`104.8 tok/s` (`p12k`) / `103.1 tok/s` (`p36k`)**, `--profile 256k-zs` reached **`55.2 tok/s` warm decode at 252K context**, and `--profile 512k` unlocks the full 524,288-token window.

#### KV-Cache-First Agent Loop

**Every prompt byte above the conversation turn is treated as an immutable contract.**

Apsis Shell keeps its static system prompt and **20 canonical tool schemas** locked at **7,927 chars (~1,982 est tok)**. Reasoning traces, raw tool arguments, and prefix replay survive compaction cleanly, keeping cold prefills short and warm cache reuse high across long engineering sessions.

#### Zero-Stall Determinism

**Speed never comes at the expense of reproducibility.**

Cold CPU expert misses hide asynchronously behind the GPU pipeline under `--profile 256k-turbo` and `--profile 256k-zs`, paired with INT8 DP4A MoE kernels across **40/40 (100%)** layers, fused glue/epilogue shaders, QSA indexer DP4A, and DFlash2 `turbo-universal` Q8 (default) or native `blk.40` MTP speculative decoding. The zero-stall path matches the synchronous baseline bit-for-bit (`KL = 0.000e+00`) and replays rare late steps safely with zero errors.

#### Live Cross-Stack Telemetry

**Long-running local work should never look frozen.**

Core exposes real-time timing and residency metrics; Shell forwards live `apsis_tool_progress` and long-prefill `apsis_prefill_progress` SSE events straight to the console and TUI; Forge visualizes VRAM/RAM/disk routing and streams live tok/s previews calibrated to your exact GPU and drafter.

#### Local-First Cohesion

**One stack, one design language, zero external runtime dependencies.**

Core requires no CUDA, no ROCm, and no Python runtime — only standard Vulkan 1.3 + SPIR-V. Shell layers permissions 2.0 (quote-aware shell AST + deterministic auto classifier), 13 lifecycle hooks (`command`/`http`, fail-closed `onError`), MCP (stdio/HTTP/OAuth/resources/prompts), 6-root skills, plugins + marketplace, DAG workflows, `run_code` (Node.js PTC), Linux X11/XWayland computer use (`cua.*`), LSP, PDF/OCR `view_image`, persistent `task` board, auto-memory, and a per-session working directory picker into a single loopback daemon.

<br />

<a id="benchmarks"></a>

### At a Glance

Verified measurements on **Ryzen 7 5700G (8C/16T AVX2), 30 GiB RAM, RTX 2060 6 GB (Vulkan 1.3/1.4)** with display routed through the AMD iGPU so the entire dGPU stays free (`sc117-gsq-iq3_s`, `--max-tokens 160 --repeats 2`, warm repeat 2/2):

| Pillar | Metric | Verified Result |
|---|---|---:|
| **Apsis Core** (`256k-turbo`, default) | Warm decode `p12k` (15.9K) / `p36k` (46.1K) | **104.8 tok/s** / **103.1 tok/s** (`103.7` cold) |
| **Apsis Core** (`256k-turbo`, default) | Warm decode `short` (1.7K) (`2,262` slots) | **76.7 tok/s** (`fw 11.3 ms`, `2.49 tok/v`, `92%` hit) |
| **Apsis Core** (`256k-zs`) | Warm decode `p36k` (46.1K) / `p12k` (15.9K) / `short` (1.7K) | **83.5** / **76.6** / **70.9 tok/s** (`2,557` slots) |
| **Apsis Core** (`256k-zs`, historical) | Warm decode @ 252K (`p256.txt`, `2,420` slots) | **55.2 tok/s** (`KL = 0.000e+00`) |
| **Apsis Core** | Runtime dependencies | **0 CUDA &middot; 0 ROCm &middot; 0 Python** |
| **Apsis Core** | Test suite + GPU accuracy gate | **`154 passed; 0 failed`** (CPU) + **`21/21 passed`** (GPU) |
| **Apsis Shell** | Immutable static prefix | **7,927 chars (~1,982 est tok)** |
| **Apsis Shell** | Canonical tool surface | **20 tools** |
| **Apsis Shell** | Codebase scale | **56.1K LOC** (3 Rust crates + 12-file Blood GUI + `launcher/`) |
| **Apsis Shell** | Test suite (`cargo test --release --workspace`) | **`196 passed; 0 failed`** |

<br />

<a id="design"></a>

### One Design Language

Every graphical surface — **Apsis Shell** (Dark/Light via `Ctrl+T`, EN/RU via `Ctrl+L`, streaming Markdown with clickable links and drag text selection `Ctrl+C`, persisted in `~/.apsis/gui.prefs`) and **Apsis Forge** — shares one warm-monochrome palette, **IBM Plex Sans** &amp; **IBM Plex Mono** typography, and **Golden Ratio (`1.618:1`)** spatial proportions.

| Token | Hex | Role |
|---|---|---|
| **Ground** | `#000000` | Primary negative space canvas |
| **Surface** | `#0a0a09` | Elevated panels, rails, and cards |
| **Well** | `#121211` | Recessed inputs, code blocks, and wells |
| **Rule** | `#222220` | Hairline structural dividers and frames |
| **Primary Ink** | `#f4f2ec` | Headlines, active values, and primary prose |
| **Secondary Ink** | `#cfcdc7` | Body copy, labels, and hover emphasis |
| **Muted Ink** | `#97968f` | Metadata, timestamps, and quiet keys |
| **Sage / Leaf** | `#a9cda4` / `#5b9b65` | Diff additions, progress traces, and active state |
| **Confirmation** | `#86c486` | Healthy checks, optimal verdicts, and completion |
| **Coral** | `#ee7b63` | Warnings, errors, and destructive actions |

<br />

<a id="quick-start"></a>

### Quick Start

Build each pillar once, install the one-click `apsis` shortcut, and launch the entire stack. Core compiles its SPIR-V shaders in parallel via `glslang` (`APSIS_GLSLANG`); Shell and Forge build their native Blood desktop apps via `./build.sh`.

```bash
# 1. Build Apsis Core (Rust + Vulkan 1.3 + glslang)
cd core
APSIS_GLSLANG=/usr/bin/glslang cargo build --release
# binary: core/target/release/apsis-core

# 2. Build Apsis Shell (daemon + CLI/TUI + Blood desktop GUI)
cd ../shell
cargo build --release
mkdir -p bin
cp target/release/apsis-shell target/release/apsis-shelld bin/
./gui/build.sh build apsis_shell.main -o "$PWD/bin/apsis-shell-gui"

# 3. Build Apsis Forge (Blood first-run calibration app)
cd ../forge
./build.sh build apsis_forge.main -o "$PWD/build/apsis-forge"

# 4. Install the one-click launcher (~/.local/bin/apsis + desktop entries)
cd ../shell
./launcher/install.sh
```

> [!TIP]
> **One-click lifecycle control:** `install.sh` installs `~/.local/bin/apsis` along with **Apsis Shell** and (when built) **Apsis Forge** desktop entries. It reuses an already-healthy Core process on `:8789` so restarting the UI never drops your warm KV cache.

```bash
apsis start       # start Core (if needed) + daemon + GUI
apsis restart     # restart daemon + GUI, keeping Core loaded
apsis stop        # stop GUI + daemon (Core stays warm)
apsis stop-all    # stop everything, including Core
apsis status      # show Core / daemon / GUI status
apsis logs        # print ~/.apsis/logs/ directory
apsis forge       # launch Apsis Forge calibration app
```

Headless Core can also be started directly:

```bash
./core/scripts/run-api.sh --profile 256k-turbo   # default fastest: DFlash2 Q8 + zero-stall (104.8 tok/s @ p12k)
./core/scripts/run-api.sh --profile 256k-zs      # 256K zero-stall + native blk.40 MTP (83.5 tok/s @ p36k; 55.2 @ 252K)
./core/scripts/run-api.sh --profile 256k         # 256K synchronous path + MTP
./core/scripts/run-api.sh --profile 512k         # 512K safe synchronous path
```

<br />

<a id="standards"></a>

### Repository Layout

```text
apsis/
├── core/        Apsis Core — Rust + Vulkan 1.3 inference engine (apsis-core, :8789)
├── shell/       Apsis Shell — Rust daemon/CLI/TUI + Blood GUI + launcher (:8790)
├── forge/       Apsis Forge — Blood hardware calibration & shard downloads (apsis-forge)
├── docs/assets/ Shared vector diagrams (platform topology & shell architecture)
├── models/      Local model & drafter shards ($LMX_MODELS)
└── LICENSE      MIT License
```

<details>
  <summary><strong>Engineering Standards &amp; Environment Conventions</strong></summary>

  <br />

- **Determinism as a product contract.** Zero-stall and synchronous inference paths stay bit-identical (`KL = 0.000e+00`); new optimizations are either gated behind explicit env flags or held to exact parity (`KL ≤ 0.005`).
- **Low-level tuning via `LMX_*`.** Engine knobs keep the `LMX_` prefix with clear precedence: CLI flags &gt; explicit `LMX_*` env &gt; `--profile` preset &gt; default. Built-in Linux OOM protection (`LMX_MEM_GUARD=1`) ensures only `apsis-core` exits if host memory runs tight.
- **Model &amp; state paths.** Verified model shards live under `$LMX_MODELS/<model>/<variant>/`; runtime config, logs (`~/.apsis/logs/{engine,daemon,gui}.log`), GUI preferences (`~/.apsis/gui.prefs`), and Forge download jobs (`~/.apsis/forge/downloads/`) live under `~/.apsis/`.
- **UI overrides.** `APSIS_THEME` (`dark` / `light`) and `APSIS_LANG` (`en` / `ru`) override persisted GUI preferences; `Ctrl+T` and `Ctrl+L` toggle them live.
- **Strict locality.** Core, Shell, and Forge communicate over loopback HTTP (`127.0.0.1:8789`, `127.0.0.1:8790`) with zero outbound telemetry. Optional Remote mode uses explicit bearer auth.
- **Source &amp; license.** Hosted at [`re-obscura/apsis`](https://github.com/re-obscura/apsis) under the [MIT License](LICENSE).

</details>

<br />

<p align="center">
  <sub>MIT License &middot; See <a href="LICENSE"><code>LICENSE</code></a>. Apsis &mdash; Core &middot; Shell &middot; Forge.</sub>
</p>
