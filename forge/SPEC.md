# Apsis Forge — Product Specification

## Overview

Apsis Forge is the native first-run app for the Apsis platform. It probes the machine,
calibrates an optimal local inference profile, manages model and drafter downloads, and
launches the OpenAI-compatible Apsis Core server together with Apsis Shell. It shares the
visual language of the platform: warm monochrome surfaces, IBM Plex Sans and Mono, a single
coral accent for warnings/errors, and green for confirmation.

## Design principles

1. **Visual first, minimal text.** Each screen answers one question. Avoid log walls,
   decorative technical prose, and advice without an action.
2. **One palette.** Ground `#000000`, surfaces `#0A0A09` / `#121211`, primary ink `#F4F2EC`,
   secondary `#CFCDC7` / `#97968F`, lines `#222220` / `#30302D`, coral `#EE7B63`, green
   `#86C486`.
3. **Fluid feedback.** Spring transitions, animated gauges and fills, live diagrams instead
   of static snapshots — enough motion to feel alive without getting in the way.
4. **Complete states.** Every action has loading, waiting, success, and error states; controls
   are responsive and adapt to window size.
5. **Self-explanatory verdicts.** Compatibility is communicated by color, shape, and short
   actionable text.

## First-run flow

### 1. System scan

- Probes CPU (model, cores/threads, AVX2/AVX-512/VNNI), RAM, all GPUs (dGPU and iGPU),
  VRAM, which GPU drives the display, free disk space, and OS.
- Shows a compact hardware card (VRAM/RAM/disk bars, CPU threads) and a verdict:
  **Optimal**, **Supported**, **Limited**, or **Unsupported**, with the reason and impact.
- Recommends profile parameters (expert slots, context size, zero-stall/MTP flags) from the
  calibration table.
- If an iGPU is present, explains whether moving the display to the motherboard frees VRAM
  and how that changes slots/speed, with concrete steps.
- Provides 2–3 machine-specific tips ("max out this setup") and a **Next** action.

### 2. Model and drafter

- Recommends a model plus drop-in drafter(s) for the detected configuration.
- Live chat preview streams a sample answer at the expected tokens/second for the selected
  model and drafter.
- Full model catalog with quantization, drafter mapping, requirements, and warnings for
  variants that exceed RAM, VRAM, or disk; selection is never blocked unnecessarily.
- Downloaded models are marked; downloads are resumable with live progress and status
  (using `apsis-core download <job.json>` with sidecar `.status` and `.stop` control files).
- Changing model or drafter recalculates the preview and speed estimate immediately.

### 3. Launch

- **OpenAI-compatible server**: start/stop `apsis-core` on the configured port, show model
  and endpoint address (`http://127.0.0.1:8789`), copy the connection URL with one click.
- **Apsis Shell**: launch the desktop agent console against the running server.
- **Download / maintenance**: active shard downloads, cached model list, and profile output
  remain reachable from the launch screen.

## Models and profiles

- Model layout: `$LMX_MODELS/<model>/<variant>/`; user configuration and runtime state live
  under `~/.apsis`.
- Verified model manifests include SHA-256 checksums for each shard.
- Profile generation writes the calibration result consumed by `apsis-core` and the launcher.

## Visual assets

The app bundles its own icons/theme sources in `theme.blood`, `optics.blood`, and the compiled
Blood package. Screenshots are intentionally not stored in the repository.

## Technical integration

- **Language/UI**: Blood desktop app (`main.blood`, `view_system.blood`, `view_model.blood`,
  `view_launch.blood`, `state.blood`, `backend.blood`), built with `./build.sh check|build`.
- **Engine**: spawns `core/target/release/apsis-core` or `core/scripts/run-api.sh`; reads
  `/v1/stats` and `/v1/models` for live state.
- **Downloads**: delegates to `apsis-core download` jobs and displays progress from status
  sidecars.
- **Shell**: launches `apsis-shell-gui` (or the `apsis` launcher) with the selected server.
