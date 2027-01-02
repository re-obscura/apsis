<p align="center">
  <sub>
    <a href="#topology">TOPOLOGY</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#zero-stall">ZERO-STALL</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#dp4a">DP4A</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#indexer">INDEXER</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#mtp">MTP</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#performance">PERFORMANCE</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#quick-start">QUICK START</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#reference">REFERENCE</a>
  </sub>
</p>

<br />

<p align="center">
  <strong>Apsis Core — the inference engine of the Apsis platform.</strong><br />
  A precision Rust + Vulkan 1.3 inference engine built to make 35B MoE models fly on desktop GPUs.
</p>

Apsis Core runs **Qwen4-35B-A3B** (`qwen4exp` — 30 Gated DeltaNet + 10 QSA sparse-attention layers, native `blk.40` MTP head) across **252K–512K tokens** on a single **6–8 GB GPU**. Hot experts stay pinned in VRAM behind custom INT8 DP4A compute shaders, cold experts hide asynchronously behind AVX2 threads on the CPU, and long-context KV pages rest quietly in system RAM — served through a clean OpenAI-compatible HTTP API with zero CUDA, zero ROCm, and zero Python runtime.

> [!NOTE]
> **Milestone reached (Wave 1–4, default `--profile 256k-turbo`):** **`104.75 tok/s` (`p12k`) / `103.06 tok/s` (`p36k`, `103.67` cold) / `76.65 tok/s` (`short`)** on an **RTX 2060 6 GB** (`DFlash2 turbo-universal` Q8 + Zero-Stall, `2,262` expert slots, `5.53 GB` + `356.8 MiB` reserve) — with byte-identical `p36k` SHA-256 (`8245f37d5b67`) vs Wave 3. Native `blk.40` MTP (`--profile 256k-zs`) reaches **`83.46 tok/s` (`p36k`) / `76.62 tok/s` (`p12k`) / `70.87 tok/s` (`short`)** (`2,557` slots, `5.94 GB`) and achieved the historical **`55.2 tok/s` at 252K context** (`KL = 0.000e+00`). Full 512K context remains one flag away via `--profile 512k`.

Part of the **Apsis** platform: **Apsis Shell** provides the agent/telemetry UI, and **Apsis Forge** handles hardware calibration, model downloads and profile setup. This repository is the headless Rust + Vulkan engine (`apsis-core`) that serves them.

<br />

<a id="topology"></a>

### Memory &amp; Dual-Path Execution

**Half a million tokens never belonged inside 6 GB of VRAM — only the active working set does.**

Q8 KV pages live permanently in host RAM (`LMX_KV_HOST=1`). On every forward pass, dedicated Vulkan `kvc_lookup_fast` / `kvc_copy_fast` shaders pull only the narrow top-k working set into VRAM. Meanwhile, hot experts execute directly on the GPU behind usage-based hysteresis residency (**2,262 slots** under `256k-turbo`, **2,557 slots** under `256k-zs` on a clean RTX 2060), while cold misses never drag megabytes of weights across PCIe (`LMX_STREAM=0`). Only the tiny activation vector crosses to parallel AVX2 threads on the CPU, and both partial sums converge seamlessly before the next layer begins.

<a id="zero-stall"></a>

### Zero-Stall CPU Experts &amp; Fused Epilogue

**Cold misses hide *behind* the GPU pipeline — never in front of it.**

In synchronous mode (`LMX_NOZS=1`, default in `512k` / `256k`), every layer pauses until its CPU experts return. Under `--profile 256k-turbo` and `--profile 256k-zs`, the GPU submits the entire pass in one shot: it routes in `route_share1.comp` (or `route1.comp`), writes the routing header and hidden state `m` straight into a **`HOST_CACHED` sysmem readback buffer (`zsm`)** (skipping `m` altogether whenever a token has zero misses), launches `wait2`, and keeps issuing subsequent layers while the CPU service thread resolves misses in parallel and posts partial results back through BAR.

Wave 1–4 strip both the CPU handshake and inter-layer glue down to the bone:

- **Lock-free `pool.rs` &amp; `zs.rs` (`later=1`)** — `hot_guard()` keeps worker threads spinning hot across active verify steps without locking; 3-phase `experts_batch` + `later=1` deferral + now-mask BAR1 copy shrink `wait2` stalls from **`2.86 → 0.43 ms/ver` (−85%)** (down from `29.9 ms/ver` before `zsm`).
- **Fused glue &amp; epilogue (`LMX_FUSE_GLUE=1`)** — folds routing + shared-expert prep into `route_share1` (**`49.0 → 24.5 us/call`, −50.0%**), fuses hyper-connection / shared-expert / norm chains via `hc_up_combine_q8`, `hc_down_ew_q8`, `shexp_gu_ew_q8`, `rmsnorm_q8`, `ew_q8`, `hc_combine_q8`, and `gated_norm_q8`. Verified lossless A/B on `p12k`: **`104.75` vs `81.16 tok/s` (+23.6 tok/s, +29.1%)** at identical `ng=64/57`.
- **Lazy DeltaNet replay (`LMX_GDN_LAZY=1`)** — `gdn_step_lazy` + `gdn_replay` stay bit-exact (`max_abs = 0.0`) while reclaiming **`−176 MiB` of VRAM** for extra expert slots.
- **Fast KV-cache gather &amp; DP4A attention (`LMX_KVC_FAST=1`, `LMX_ATTN_DP4A=1`)** — `kvc_lookup_fast` (`41.9 → 27.0 us`, **−35.6%**), `kvc_copy_fast` (`78.0 → 53.6 us`, **−31.3%**), and `attn_batch_dp4a` deliver **`104.75` vs `94.52 tok/s` (+10.2 tok/s, +10.8%)** A/B at identical `ng=64/57`.
- **Guard-free replay (`LMX_ZS_NOGUARD=1`)** — reclaims **~66 MiB of VRAM (+51 expert slots)** by letting the API loop safely replay rare late steps via `GpuState::again()`.

The zero-stall path is deterministic across runs, matches the synchronous engine bit-for-bit (`KL = 0.000e+00`), and recovers cleanly under forced doom-stress (`LMX_ZS_POLLS=1`: `2 redone`, `0` errors).

<br />

<a id="dp4a"></a>

### All-Layer INT8 DP4A MoE Kernels

**Turn a bandwidth-starved dequant loop into packed hardware dot products across 40/40 layers.**

Profiling revealed that FP32-dequantized experts (`moen_gu_k8` / `moen_down_k8`) consumed **31% of total GPU time** while achieving only ~17.5% of the RTX 2060's GDDR6 peak bandwidth. Apsis Core replaces both hot kernels with custom Vulkan 1.3 INT8 DP4A shaders (`moen_gu_dp4a.comp` / `moen_down_dp4a.comp`, shared helpers in `iq_dp4a.glsl` and `iq3s_dp4a.glsl`) covering **40/40 (100%) MoE layers across all 6 IQ kinds (`IQ1_M..IQ3_S`)**:

- **Branchless `IQ3_S` `subgroupShuffle` loader &amp; carry-free SWAR** — because every byte of the 512-entry `IQ3S_GRID` codebook is strictly odd (`{1, 3, 5, 7, 9, 11, 13, 15}`), negating any signed lane reduces to `(g ^ (add1 * 255u)) + add1` with zero inter-byte carry across all 512 entries × 16 sign nibbles; Wave 3 adds branchless `subgroupShuffle` decoding and 6-kind dispatch.
- **Phase-split `moen_gu_dp4a`** — overlaps `q8rows` activation quantization with `share1` down to **1 barrier**, trimming register pressure to **~36–44 regs** for **2 WGs/SM** occupancy.
- **`moen_down_dp4a` with `subgroupClusteredAdd(16)`** — quantizes `hh` in-shader via coalesced `subgroupShuffleXor` sweeps and reduces via `subgroupClusteredAdd(16)`, reaching **4 WGs/SM** occupancy.
- **Proven accuracy** — verified across all 6 IQ kinds, `pc = 3, 4, 5, 8`, empty trailing items (`pc = 0`), zero-input sub-blocks, and SiLU/GeLU/OAI activations (`w3_moen_dp4a_multirow_all_kinds`: **`rel = 0.0`, `cos = 1.000000`**; `mviq6_l64_n5 248320×2048` head matvec: **`2224.2 → 1948.5 us`, −12.4%**).

<br />

<a id="indexer"></a>

### Long-Context Indexer

**At quarter- to half-million-token horizons, memory layout decides everything.**

Two complementary optimizations eliminate the QSA sparse-attention scoring bottleneck while leaving the baseline path intact when disabled:

- **`LMX_KBLK_SOA=1`** transposes indexer K-blocks from strided AoS into contiguous Structure-of-Arrays (**~9× faster score pass** on 500K-scale microbench), turning fragmented pointer hops into a single coalesced sweep.
- **`LMX_IDX_DP4A=1`** pairs SoA layout with packed INT8 `dotPacked4x8EXT` scoring (`idx_prep_dp` + `idx_score*_q8dp_soa`), cutting long-context indexer time sharply with **`bit_eq=True`, `KL = 0.000e+00`** on parity tests.
- **`LMX_TOPK_COMPACT=1`** compacts surviving candidates exactly on the GPU with safe overflow fallback.

<br />

<a id="mtp"></a>

### Speculative Decoding (DFlash2 Turbo &amp; Native MTP)

**Verify a full burst of future tokens in one forward pass — `3.83–3.92 tok/v` on `p12k`/`p36k`.**

Apsis Core supports two lossless speculative decoding paths, both preserving exact greedy outputs and residual rejection sampling for `temperature > 0`:

- **DFlash2 Turbo (`--profile 256k-turbo`, default fastest)** — pairs `turbo-universal` Q8 drafting with **FP16 ring KV** (`LMX_RING_F16=1`), **`LMX_DVOCAB=65536`** draft head (`LMX_DRAFT_Q4=0`), and exact GPU **`dtopk16`** (`dtopk16_part` + `dtopk16_merge`, 100% exact match incl. ties &amp; `-0.0/+0.0`). Pre-Turbo **`NgramPool`** bypass emits exact n-gram continuations without running the drafter, while adaptive **`Fit::many`** picks the optimal verify width dynamically. On RTX 2060 (`2,262` expert slots, `5.53 GB` + `356.8 MiB` reserve): **`104.75 tok/s` (`p12k`, `3.92 tok/v`)**, **`103.06 tok/s` (`p36k`, `3.83 tok/v`, `103.67` cold)**, and **`76.65 tok/s` (`short`, `2.49 tok/v`)**.
- **Native `blk.40` MTP (`--profile 256k-zs`)** — attaches Qwen4's built-in multi-token-prediction head automatically (`LMX_MTP_N=2`, `LMX_MTP_NGRAM=1`, GPU `dmax` on both draft and verify, resident RAM warming for `blk.40`, optional `LMX_MTP_SLOTS` for 8 GB+ GPUs). Leaves more slots for main layers (**`2,557` slots**, `5.94 GB`) and hits **`83.46 tok/s` (`p36k`, `2.50 tok/v`)**, **`76.62 tok/s` (`p12k`, `2.41 tok/v`)**, **`70.87 tok/s` (`short`, `2.22 tok/v`)**, and the historical **`55.2 tok/s` at 252K**.

<a id="performance"></a>

### Measured Performance

**Clean end-to-end HTTP numbers from OpenCode-shaped requests on a 6 GB desktop card.**

Measured un-profiled (`LMX_PROF` unset) on **Ryzen 7 5700G (8C/16T AVX2), 30 GiB RAM, RTX 2060 6 GB (Vulkan 1.3/1.4)** with display routed through the AMD iGPU so the entire dGPU stays free (`sc117-gsq-iq3_s`, `--max-tokens 160 --repeats 2`, warm repeat 2/2).

| Profile | Speculative Head | Slots / VRAM | `short` (1.7K) | `p12k` (15.9K) | `p36k` (46.1K) | Notes |
|---|---|---:|---:|---:|---:|---|
| **`256k-turbo`** *(default)* | DFlash2 `turbo-universal` Q8 | 2,262 / 5.53 GB (+356.8 MiB reserve) | **76.65 tok/s** (`fw 11.3 ms`, `2.49 tok/v`, `92%` hit) | **104.75 tok/s** (`fw 8.7 ms`, `3.92 tok/v`, `88%` hit) | **103.06 tok/s** (`fw 8.8 ms`, `3.83 tok/v`, `89%` hit) | `p36k` cold **`103.67 tok/s`**; SHA-256 `8245f37d5b67` vs W3 |
| **`256k-zs`** | Native `blk.40` MTP | 2,557 / 5.94 GB | **70.87 tok/s** (`fw 11.7 ms`, `ver 25.92 ms`, `2.22 tok/v`, `92%` hit) | **76.62 tok/s** (`fw 10.7 ms`, `ver 25.93 ms`, `2.41 tok/v`, `87%` hit) | **83.46 tok/s** (`fw 10.4 ms`, `ver 26.01 ms`, `2.50 tok/v`, `88%` hit) | W3 `p12k` peaked at `88.16 tok/s` (`2.74 tok/v`) |

Historical ultra-long-context milestone (`256k-zs`, `p256.txt` @ **252,368 tokens**, `2,420` slots): **`55.2 tok/s` warm decode** (`TTFT 170.6 ms`, `ver 34.09 ms`, `draft 6.46 ms`, `2.27 tok/ver`, `95.4%` hit, **`0` redone**, **`KL = 0.000e+00`**).

<details>
  <summary><strong>Wave 1–4 Optimization Journey (`short` / `p12k` / `p36k`, warm tok/s)</strong></summary>

  <br />

| Wave / Config | Slots | `short` (1.7K) | `p12k` (15.9K) | `p36k` (46.1K) | Key Wins |
|---|---:|---:|---:|---:|---|
| Baseline (`256k-zs`) | 2,357 | 52.03 | 52.83 | 60.80 | Initial Wave 0 baseline |
| **W1** (`256k-zs`) | 2,512 | 50.00 | 70.41 | 67.74 | `gdn_step_lazy`/`replay` (`−176 MiB` VRAM), `attn_batch_dp4a` |
| **W2** (`256k-turbo`) | 2,151 | 70.06 | 68.41 | 65.44 | DFlash2 `turbo-universal` Q8 + FP16 ring KV + `NgramPool` bypass |
| **W3** (`256k-turbo`) | 2,268 | **77.73** | 80.38 | 77.20 | 40/40 DP4A (`IQ1_M..IQ3_S`), `dtopk16`, phase-split `moen_*` (`p12k` hit `101.51` w/ `LMX_DVOCAB=131072`) |
| **W4** (`256k-turbo`, **default**) | 2,262 | **76.65** | **104.75** | **103.06** | `route_share1`, `hc_up_combine_q8`, `hc_down_ew_q8`, `shexp_gu_ew_q8`, `kvc_lookup_fast`/`kvc_copy_fast`, `pool.rs` lock-free + `later=1` |

**Verified lossless A/B &amp; microbench wins:**

- `LMX_FUSE_GLUE=1` vs `0`: **`104.75` vs `81.16 tok/s` (+23.6 tok/s, +29.1%)** at identical `ng=64/57`
- `LMX_KVC_FAST=1` vs `0`: **`104.75` vs `94.52 tok/s` (+10.2 tok/s, +10.8%)** at identical `ng=64/57`
- `route_share1`: **`49.0 → 24.5 us/call`** (−50.0%) · `kvc_lookup_fast`: **`41.9 → 27.0 us`** (−35.6%) · `kvc_copy_fast`: **`78.0 → 53.6 us`** (−31.3%)
- `mviq6_l64_n5 248320×2048`: **`2224.2 → 1948.5 us`** (−12.4%) · `wait2`: **`2.86 → 0.43 ms/ver`** (−85%)

**Verification gate:** `cargo build --release` → **`0 warnings`** · CPU tests → **`154 passed; 0 failed`** · GPU accuracy tests (`flock /tmp/apsis-gpu.lock`) → **`21/21 passed`** (incl. `gdn_step_lazy/replay` `max_abs=0.0`, `dtopk16` exact incl. ties, `w4_hc_up_combine_q8` bit-exact `max_y=0.0, qdiff=0`, `w4_hc_down_ew_q8` `cos_a=1.0000000, qdiff=0`, `w4_shexp_gu_ew_q8` `rel<=1.46e-7, qdiff=0`, `w4_kvc_copy_fast` byte-for-byte, `w3_moen_dp4a_multirow_all_kinds` `rel=0.0, cos=1.000000`).

</details>

<a id="quick-start"></a>

### Quick Start

Build once with Rust and `glslang` (`build.rs` compiles every SPIR-V shader in parallel with an mtime cache), place a Qwen4 variant under `$LMX_MODELS/qwen4-35b-a3b/<variant>/`, and launch with a single `--profile` flag.

```bash
# 1. Build (parallel mtime-cached shader compilation)
cd core
APSIS_GLSLANG=/usr/bin/glslang cargo build --release
# binary: target/release/apsis-core

# 2. Launch headless OpenAI-compatible API (port 8789)
./scripts/run-api.sh --profile 256k-turbo   # default fastest: DFlash2 Q8 + zero-stall (104.8 tok/s @ p12k)
./scripts/run-api.sh --profile 256k-zs      # 256K zero-stall + native blk.40 MTP (83.5 tok/s @ p36k; 55.2 @ 252K)
./scripts/run-api.sh --profile 256k         # 256K synchronous path + MTP
./scripts/run-api.sh --profile 512k         # 512K safe synchronous path
```

| Profile | Context | Mode | Key Preset Defaults |
|---|---:|---|---|
| **`256k-turbo`** *(default)* | 262,144 | Zero-Stall + DFlash2 Q8 + Wave 1–4 Fusion | `LMX_NOZS=0`, `LMX_MTP_API=0`, `LMX_NOTURBO=0`, `LMX_DVOCAB=65536`, `LMX_DTOPK16=1`, `LMX_RING_F16=1`, `LMX_NGRAM=1`, `LMX_FUSE_GLUE=1`, `LMX_GDN_LAZY=1`, `LMX_ATTN_DP4A=1`, `LMX_ROUTE_SHARE=1`, `LMX_KVC_FAST=1`, `LMX_DECAY=0.996`, `LMX_MARGIN_MB=120` |
| **`256k-zs`** | 262,144 | Zero-Stall + Native MTP + Wave 1–4 Fusion | `LMX_NOZS=0`, `LMX_MTP_API=1`, `LMX_MTP_N=2`, `LMX_MTP_NGRAM=1`, `LMX_NOTURBO=1`, `LMX_ZS_BAR=1`, `LMX_ZS_NOGUARD=1`, `LMX_ZS_BATCH=1`, `LMX_IDX_DP4A=1`, `LMX_MOE_DP4A=1`, `LMX_FUSE_GLUE=1`, `LMX_GDN_LAZY=1`, `LMX_ATTN_DP4A=1`, `LMX_ROUTE_SHARE=1`, `LMX_KVC_FAST=1`, `LMX_DECAY=0.996`, `LMX_MARGIN_MB=120` |
| **`256k`** | 262,144 | Sync + MTP | `LMX_NOZS=1`, `LMX_MTP_API=1`, `LMX_MTP_N=2`, `LMX_KBLK_SOA=1`, `LMX_TOPK_COMPACT=1`, `LMX_MARGIN_MB=160` |
| **`512k`** | 524,288 | Safe Sync | `LMX_NOZS=1`, `LMX_KVC_BLOCKS=32768`, `LMX_MARGIN_MB=200` |

Explicit `LMX_*` environment variables always override `--profile` presets, and `APSIS_PROFILE` / `PROFILE` work as aliases for `--profile`.

> [!TIP]
> **Built-in Linux OOM protection:** on startup, `api` and `generate` invoke `os::install_oom_guard()`, pinning `/proc/self/oom_score_adj = 1000` and spawning a 500 ms `MemAvailable` / `VmRSS+VmSwap` watchdog (`LMX_MEM_GUARD=0` disables; defaults: min avail `2048 MiB`, max RSS+swap `24576 MiB`). If memory ever gets tight, only `apsis-core` exits cleanly (`137`) — never your desktop or editor.

Verify the endpoint with `curl`:

```bash
curl http://127.0.0.1:8789/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hi."}],"max_tokens":16}'
```

Or connect coding agents such as **OpenCode** directly:

```jsonc
{
  "provider": {
    "apsis": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8789/v1", "apiKey": "local" },
      "models": {
        "qwen4-35b-a3b": { "name": "Qwen4 35B-A3B (Apsis Core)", "limit": { "context": 262144, "output": 16384 } }
      }
    }
  }
}
```

<br />

<a id="reference"></a>

### Reference

<details>
  <summary><strong>Requirements &amp; Hardware Portability</strong></summary>

  <br />

Apsis Core contains **zero CUDA/ROCm code and zero GPU-model hardcoding** — everything runs on standard **Vulkan 1.3 + SPIR-V**. VRAM slot budgets, memory types (`HOST_CACHED` vs write-combining BAR), `waitf`/`wait2` poll timing, and kernel selection auto-calibrate at startup.

| Component | Specification |
|---|---|
| **GPU** | Vulkan 1.3, 6 GB VRAM minimum (8 GB+ recommended — RTX 3070 automatically gets ~4,000 slots and higher hit rates). Works on RTX 20/30/40/50, AMD RDNA2+, and Intel Arc; GPUs without `VK_KHR_shader_integer_dot_product` fall back cleanly to FP32 shaders (`g.dot8 = false`). |
| **RAM** | 16 GiB minimum for 64K; 32 GiB recommended for 252K–512K (keeps GGUF shards in page cache). |
| **Storage** | NVMe SSD recommended (Qwen4 IQ3_S shards total ~28 GB). |
| **Build** | Rust toolchain + `glslang` (16.x). |

</details>

<details>
  <summary><strong>Features (full summary)</strong></summary>

  <br />

- **Multi-architecture core** — built around `qwen4exp` (30 Gated DeltaNet + 10 QSA sparse-attention layers + native `blk.40` MTP), with reusable support for `qwen35moe`, `qwen3moe`, `lfm2moe`, `gpt-oss`, and `gemma4` (MLA, ShortConv, Hyper-Connections, PLE, 14 quantization formats from IQ1 to Q8_0).
- **Host-RAM KV cache** — Q8 KV pages live in system memory while `kvc_lookup_fast` / `kvc_copy_fast` pull only active top-k pages into VRAM.
- **Hybrid VRAM/CPU MoE cache** — dynamic slot sizing, density-aware hysteresis residency (`LMX_DECAY=0.996`), startup warming via `expert-usage.bin`, lock-free `pool.rs` (`hot_guard()`, 3-phase `experts_batch`), and parallel AVX2 cold-expert execution.
- **Zero-stall overlap + Wave 1–4 fusion** — `HOST_CACHED` `zsm`, `later=1` deferral, `route_share1`, `hc_up_combine_q8`, `hc_down_ew_q8`, `shexp_gu_ew_q8`, `rmsnorm_q8`/`ew_q8`/`hc_combine_q8`/`gated_norm_q8`, `gdn_step_lazy`/`gdn_replay` (`−176 MiB` VRAM), optional guard-free replay (`LMX_ZS_NOGUARD=1`), deterministic and bit-exact (`KL = 0.000e+00`).
- **All-layer INT8 DP4A kernels** — 40/40 MoE layers across all 6 IQ kinds (`IQ1_M..IQ3_S`) in `moen_gu_dp4a` / `moen_down_dp4a`, `attn_batch_dp4a`, and `idx_score*_q8dp_soa`.
- **DFlash2 Turbo &amp; native MTP speculative decoding** — default `256k-turbo` (`turbo-universal` Q8, FP16 ring KV, `dtopk16`, `LMX_DVOCAB=65536`, `NgramPool` bypass, adaptive `Fit::many`) plus auto-attached `blk.40` MTP (`256k-zs`), with exact residual rejection sampling for `temperature > 0`.
- **OpenAI-compatible headless API** — streaming/non-streaming chat completions, tool calls, `/v1/models`, `/stats`, idle-load control, and built-in Linux OOM protection.

</details>

<details>
  <summary><strong>Configuration Reference</strong></summary>

  <br />

All variables keep the `LMX_` prefix for compatibility with existing scripts and benchmark harnesses. Precedence: **CLI flags &gt; explicit `LMX_*` env &gt; `--profile` preset &gt; default**.

| Group | Variable | Default | Description |
|---|---|---|---|
| **Server** | `PORT` | `8789` | HTTP listen port (`run-api.sh`) |
| | `MODEL` / `VARIANT` | `qwen4-35b-a3b` / `sc117-gsq-iq3_s` | Model ID and variant folder under `$LMX_MODELS` |
| | `CTX` / `LMX_IDX_CTX` | `524288` (`262144` in `256k*`) | Context window and indexer scratch cap |
| | `LMX_MODELS` | auto-detected | Model root directory |
| **Memory** | `LMX_KV_HOST` | `1` | Store long-context Q8 KV pages in host RAM |
| | `LMX_MARGIN_MB` | `200` (`120` in `256k-zs`) | VRAM safety margin reserved during slot planning |
| | `LMX_KVC_BLOCKS` | `32768` (`16384` in `256k*`) | Paged KV table capacity |
| | `LMX_STREAM` | `0` | `0` = cold experts on CPU; `&gt;0` streams over PCIe |
| | `LMX_DECAY` | `0.995` (`0.996` in `256k-turbo`/`256k-zs`) | Per-token residency decay (`0.9..=1.0`) |
| | `LMX_PREFILL_SWAPS` | `4` (`0.5` in `256k*`) | Expert swaps per prefill token |
| | `LMX_NESTED` / `LMX_LCNU` | off | Optional nested slot classes / LCNU priority |
| **Zero-Stall** | `LMX_NOZS` | `1` (`0` in `256k-turbo`/`256k-zs`) | `0` enables zero-stall CPU-expert overlap |
| | `LMX_ZS_BAR` | off (`1` in `256k-turbo`/`256k-zs`) | Place mailbox flags/headers/`y` in BAR1 |
| | `LMX_ZS_NOGUARD` | off (`1` in `256k-turbo`/`256k-zs`) | Omit VRAM guard snapshots (+51 slots; API replays) |
| | `LMX_ZS_BATCH` | off (`1` in `256k-turbo`/`256k-zs`) | Batched hit-expert dispatch (`route_share1` → `moen_*`) |
| | `LMX_LATE_SHARE` / `LMX_LAG` | `0.2` / `3` | Share of misses deferred to late queue &amp; layer lag |
| **Compute &amp; Fusion** | `LMX_MOE_DP4A` | off (`1` in `256k-turbo`/`256k-zs`) | 40/40 INT8 DP4A MoE kernels across `IQ1_M..IQ3_S` |
| | `LMX_FUSE_GLUE` | off (`1` in `256k-turbo`/`256k-zs`) | Fused `hc_up_combine_q8`, `hc_down_ew_q8`, `shexp_gu_ew_q8`, `*_q8` norms (+29.1% A/B) |
| | `LMX_ROUTE_SHARE` | off (`1` in `256k-turbo`/`256k-zs`) | Fused `route_share1` (`49.0 → 24.5 us/call`) |
| | `LMX_GDN_LAZY` | off (`1` in `256k-turbo`/`256k-zs`) | Bit-exact `gdn_step_lazy` + `gdn_replay` (`−176 MiB` VRAM) |
| | `LMX_ATTN_DP4A` | off (`1` in `256k-turbo`/`256k-zs`) | `attn_batch_dp4a` quantized attention kernel |
| | `LMX_KVC_FAST` / `LMX_KVC_COPY_FAST` | off (`1` in `256k-turbo`/`256k-zs`) / on | Fast `kvc_lookup_fast` &amp; `kvc_copy_fast` (+10.8% A/B) |
| | `LMX_IDX_DP4A` | off (`1` in `256k-turbo`/`256k-zs`) | INT8 DP4A QSA indexer scoring |
| | `LMX_KBLK_SOA` | off (`1` in `256k*`) | SoA layout for indexer K-blocks (~9× faster) |
| | `LMX_TOPK_COMPACT` | off (`1` in `256k*`) | Exact GPU top-k candidate compaction |
| | `LMX_Q6K_NATIVE` | off (`1` in `256k-turbo`/`256k-zs`) | Native Q6_K matvec specialization (`mviq6_*`) |
| | `LMX_MOE_CB8` / `LMX_MOE_CBK` / `LMX_MOE_M4` | on | Codebook &amp; `MAXPC=4` kernel specializations |
| **Spec Decode** | `LMX_MTP_API` | off (`0` in `256k-turbo`, `1` in `256k-zs`/`256k`) | Enable native `blk.40` MTP in API path |
| | `LMX_MTP` / `LMX_MTP_N` / `LMX_MTP_NGRAM` | auto / `2` / off (`1` in `256k-zs`) | `blk.40` path, draft depth (`1..=7`), MTP n-gram bypass |
| | `LMX_MTP_SLOTS` | `0` | Dedicated GPU slots for `blk.40` (opt-in for 8 GB+) |
| | `LMX_NOTURBO` / `LMX_DRAFT_Q4` | auto (`0`/`0` in `256k-turbo`, `1` in `256k-zs`) | Enable DFlash2 `turbo-universal` Q8 drafter |
| | `LMX_DVOCAB` / `LMX_DTOPK16` / `LMX_RING_F16` | `65536` / `1` / `1` (`256k-turbo`) | Draft vocab cap, exact GPU `dtopk16`, FP16 ring KV |
| | `LMX_NGRAM` / `LMX_VERIFY_ARGMAX` | `1` (`256k-turbo`/`256k-zs`) / on | Pre-Turbo `NgramPool` bypass / GPU `dmax` argmax |
| **Safety &amp; Diag** | `LMX_MEM_GUARD` | `1` | Linux `MemAvailable`/RSS watchdog (`0` disables) |
| | `LMX_MEM_GUARD_MIN_AVAIL_MB` | `2048` | Exit cleanly (`137`) if `MemAvailable` drops below |
| | `LMX_MEM_GUARD_MAX_MB` | `24576` | Exit cleanly (`137`) if `VmRSS+VmSwap` exceeds |
| | `LMX_MTP_STATS` / `LMX_PROF` | off | Per-phase MTP timing / Vulkan timestamp profiling |

</details>

<details>
  <summary><strong>Verification &amp; Benchmarks</strong></summary>

  <br />

```bash
# Full CPU unit suite (154 passed; 0 failed, 0 warnings)
cargo test --release

# GPU accuracy suite (21/21 passed, serialized on /tmp/apsis-gpu.lock)
flock /tmp/apsis-gpu.lock cargo test --release -- --ignored --nocapture
```

</details>

<details>
  <summary><strong>Architecture Layout</strong></summary>

  <br />

```text
core/
  Cargo.toml           Package apsis-core (binary: target/release/apsis-core)
  build.rs             Parallel mtime-cached glslang SPIR-V compiler (APSIS_GLSLANG)
  src/
    config.rs          Profile presets (512k / 256k / 256k-zs / 256k-turbo) & OnceLock env flags
    cli_bench.rs       CLI benchmark and diagnostic subcommands
    gmodel/            mod, config, state, layers, kv, indexer, cache, moe, zs, mtp, turbo, tests
    gpu.rs             Vulkan 1.3/1.4 device, memory arena, compute pipelines
    pool.rs, ngpool.rs Lock-free hot worker pool (hot_guard / experts_batch) & pre-Turbo NgramPool
    runtime/           mod, gpu_state, turn, out, tool_parse (incl. adaptive Fit::many)
    posix.rs           Linux OOM guard (oom_score_adj=1000 + MemAvailable/RSS watchdog)
    tokenizer.rs       GGUF tokenizer + chat templates (Qwen4, Qwen3, Harmony, ...)
    kq.rs, kernels.rs, quant.rs, simd.rs   quantization & AVX2/NEON CPU kernels
    moe_dp4a_tests.rs  All-kind IQ1_M..IQ3_S DP4A, dtopk16 & Wave 4 fusion GPU accuracy tests
    main.rs            CLI: api, generate, inspect, tokenize, download, ...
  shaders/             Vulkan GLSL compute shaders (iq_dp4a, moen_*_dp4a, route_share1,
                       hc_up_combine_q8, hc_down_ew_q8, shexp_gu_ew_q8, rmsnorm_q8, ew_q8,
                       hc_combine_q8, gated_norm_q8, gdn_step_lazy, gdn_replay,
                       attn_batch_dp4a, kvc_lookup_fast, kvc_copy_fast, dtopk16_*)
  scripts/             Headless launcher and model downloader
```

</details>

<br />

<p align="center">
  <sub>MIT License &middot; See <a href="LICENSE"><code>LICENSE</code></a>. Apsis Core is focused on Qwen4-35B-A3B.</sub>
</p>

