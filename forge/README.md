<p align="center">
  <sub>
    <a href="#flow">FLOW</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#calibration">CALIBRATION</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#downloads">DOWNLOADS</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#launch">LAUNCH</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#design">DESIGN</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#build">BUILD</a>
  </sub>
</p>

<br />

<p align="center">
  <strong>Apsis Forge — the first-run calibration app of the Apsis platform.</strong><br />
  A native Blood desktop tool that probes your hardware, verifies model shards, and launches a tuned local stack.
</p>

**Apsis Forge** turns any desktop machine into a calibrated Apsis deployment in three focused screens. It detects CPU vector extensions, RAM, every discrete and integrated GPU, active display routing, VRAM, disk space, and OS; previews expected generation speed live; delegates resumable SHA-256 downloads to `apsis-core download`; and starts [**Apsis Core**](../core/README.md) (`:8789`) alongside [**Apsis Shell**](../shell/README.md) (`:8790`). For full product requirements, see [`SPEC.md`](SPEC.md).

<br />

<a id="flow"></a>

### Three-Step First-Run Flow

#### 1. System Scan

**Know what fits — and how much speed is left on the table — before downloading a single gigabyte.**

On startup, Forge runs a live hardware probe covering CPU (model, cores/threads, AVX2/AVX-512/VNNI), total and available RAM, all GPUs (dGPU and iGPU), usable VRAM, which GPU drives the display, free disk space, and OS. A proportional optical flow diagram visualizes VRAM, RAM, and NVMe data routing honestly (zero spill strands when nothing touches disk), paired with a compatibility verdict and machine-specific optimization tips.

#### 2. Model &amp; Drafter

**Pick by feel, not by spreadsheet.**

Forge recommends a Qwen4 variant and compatible drop-in drafter (default **`--profile 256k-turbo` + DFlash2 `turbo-universal` Q8**, or native **`blk.40` MTP** under `256k-zs`) for the detected hardware. A live chat theater streams a sample answer at the exact estimated tokens/second for your current selection (calibrated to Wave 4 RTX 2060 measurements: **`104.8 tok/s` `p12k` / `103.1 tok/s` `p36k` / `76.7 tok/s` `short`** at **`2,262` expert slots**); switching model, quantization, or drafter recalculates speed, memory fit, and preview pacing immediately. Variants exceeding VRAM, RAM, or disk display clear coral warnings without unnecessarily locking selection.

#### 3. Launch

**Go from calibration to a live OpenAI-compatible endpoint in one click.**

Start or stop `apsis-core` on `http://127.0.0.1:8789`, inspect live `/v1/stats` and `/v1/models` telemetry, copy the connection URL with one click, and launch **Apsis Shell** directly against the running server. Active shard downloads, cached models, and generated profile output remain accessible right from the Launch screen.

<br />

<a id="calibration"></a>

### Calibration &amp; Verdicts

**Compatibility is communicated by color, shape, and one actionable sentence.**

| Verdict | Color | Meaning |
|---|---|---|
| **Optimal** | Green (`#86c486`) | Selected model and profile fit cleanly with display off the dGPU and target decode speed met (`≥ 50 tok/s`). |
| **Supported** | Primary Ink (`#f4f2ec`) | Model fits in memory, though display reservation or hardware headroom leaves speed below the optimal tier. |
| **Limited** | Coral (`#ee7b63`) | Selected profile exceeds available memory; pick a smaller variant or adjust context on the next step. |
| **Unsupported** | Coral (`#ee7b63`) | Machine cannot meet minimum requirements for local Vulkan execution (shown alongside explicit probe errors). |

> [!TIP]
> **Free VRAM with iGPU display routing:** On dual-GPU desktops (such as Ryzen G-series + RTX 2060 6 GB), Forge detects when the monitor is plugged into the discrete card. Driving the desktop on the motherboard iGPU frees **~0.7 GB of VRAM** on the dGPU — unlocking **`2,262` expert slots** under default `--profile 256k-turbo` (`turbo-universal` Q8, **`104.8 tok/s` `p12k` / `103.1 tok/s` `p36k`**) or **`2,557` slots** under `256k-zs` — with step-by-step guidance shown inline.

<br />

<a id="downloads"></a>

### Resumable SHA-256 Downloads

**Large GGUF shards should survive interrupted connections without starting over.**

Forge stores verified Hugging Face repository revisions, byte sizes, and SHA-256 checksums for every shard, then delegates the transfer to `apsis-core download <job.json>` rather than reimplementing HTTP downloading in the UI.

- **Job manifest:** `~/.apsis/forge/downloads/<variant>.job.json`
- **Live progress sidecar:** `<variant>.job.json.status` (polled for byte progress, speed, and verification state)
- **Graceful stop sidecar:** `<variant>.job.json.stop` (clean cancellation with resumable partial shards)
- **Target layout:** `$LMX_MODELS/<model>/<variant>/` (e.g., `qwen4-35b-a3b/sc117-gsq-iq3_s/`)

Already-installed variants are detected automatically and marked directly in the Model &amp; Drafter picker.

<br />

<a id="launch"></a>

### Module Layout

Built as a modular **Blood** package (`apsis-forge` `0.2.0`, entry `apsis_forge.main`) with `motion`, `ui`, and `ui.tokens` dependencies.

| Module | Lines | Responsibility |
|---|---:|---|
| `main.blood` | 849 | Application shell, spring-animated top rail, background event pump, and entrypoint |
| `view_system.blood` | 482 | Screen 1 (System Scan): proportional routing view, hardware ledger, verdict, and model selector |
| `view_model.blood` | 575 | Screen 2 (Model &amp; Drafter): live tok/s chat theater, filters, sorting, and golden-ratio picker |
| `view_launch.blood` | 317 | Screen 3 (Launch): OpenAI-compatible server controls, Apsis Shell launcher, and telemetry cards |
| `flow.blood` | 903 | Optical flow engine: 96 C¹ B-spline hair strands across 2 canvas layers (`Ctx.dropped() == 0`) |
| `optics.blood` | 524 | Precision vector instruments rendered via `ui.canvas` within strict draw budgets |
| `theme.blood` | 344 | Shared warm-monochrome tokens, IBM Plex registration, Golden Ratio grid constants, and formatters |
| `state.blood` | 1,152 | Domain types, calibrated slot/speed estimator, verdict logic, and message dispatch |
| `backend.blood` | 828 | Hardware probe JSON parser, loopback HTTP/1.1, SSE preview streaming, downloads, and process lifecycle |
| `console_tests.blood` | 571 | Unit tests for probe parsing, estimation math, download manifests, and command generation |

<br />

<a id="design"></a>

### Visual Design

Apsis Forge shares the exact surface hierarchy, typography, and restraint of **Apsis Shell**:

- **Palette:** `#000000` ground, `#0a0a09` surface, `#121211` recessed well, `#222220` frame rules, `#f4f2ec` primary ink, `#cfcdc7` secondary ink, `#97968f` muted metadata, `#86c486` confirmation green, and `#ee7b63` coral warnings/errors.
- **Typography:** IBM Plex Sans (Regular / SemiBold / Bold + Italic) and IBM Plex Mono (Light / Regular / Medium / SemiBold) with tabular digits for live metrics.
- **Motion &amp; Grid:** Golden Ratio (`1.618:1`) proportions, `42 px` Swiss grid module, default `1320 × 820` window (minimum `1040 × 680`), spring-animated navigation and hover transitions, and bounded vector budgets with zero dropped draw primitives.

<br />

<a id="build"></a>

### Build &amp; Test

`build.sh` syncs the package into `../tools/blood-src/apps/apsis-forge` and invokes the local Blood toolchain (`wgpu-clang`).

```bash
cd forge

# Type-check
./build.sh check apsis_forge.main

# Build native binary -> forge/build/apsis-forge
./build.sh build apsis_forge.main -o "$PWD/build/apsis-forge"

# Run offline unit tests
BLOOD_OFFLINE=1 ./build.sh test apps/apsis-forge/console_tests.blood
```

Once built, running `../shell/launcher/install.sh` automatically registers the **Apsis Forge** desktop entry and enables `apsis forge` from the CLI.

<br />

<p align="center">
  <sub>MIT License &middot; See <a href="../LICENSE"><code>LICENSE</code></a>. Back to <a href="../README.md"><strong>Apsis</strong></a>.</sub>
</p>
