# Prefill Optimization Handoff — `apsis-core` (for GPT 6.3 Astra)

**Target:** `/home/reobscura/apsis/core/`  
**Owned Baseline:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`sc117-gsq-iq3_s`) on **NVIDIA GeForce RTX 2060 6 GB (TU106)**  
**Goal:** Dramatically accelerate **cold prefill** (from `~193–206 tok/s` net / `~237 s` on 46K toward multi-× higher TTFT throughput) with **zero quality regression** and **zero disruption** to Wave 1+2(+3) decode paths (`n <= 8`).

> [!IMPORTANT]
> **Read §4 (Profiler Bug) and §6 (VRAM & Decode Invariants) before writing a single shader.** Under `LMX_PROF=1`, the single shared `vk::QueryPool` currently breaks `forward_pipe` double-buffering (`166.6 s` profiled cold TTFT vs `75.0 s` unprofiled), and VRAM is packed to `5.87 / 6.03 GB` (`256k-turbo`) / `5.93 / 6.03 GB` (`256k-zs`).

---

## 1. Executive Summary & Mission

`apsis-core` decode is fast and lossless (`68.4 tok/s` warm @ 15.9K and `65.4 tok/s` warm @ 46.1K on `256k-turbo`; `60.4` / `63.9 tok/s` on `256k-zs`; `55.2 tok/s` @ 252K). **Cold prefill is the dominant remaining latency wall:**

- **15,869-token prompt (`p12k`, `433` cached):** `75.0 s` (`205.7 tok/s` net) on `256k-turbo`, `83.2 s` (`185.5 tok/s` net) on `256k-zs`.
- **46,147-token prompt (`p36k`, `433` cached):** `236.8 s` (`193.1 tok/s` net) on `256k-turbo`, `255.3 s` (`179.1 tok/s` net) on `256k-zs`.

Unlike decode, prefill is **compute- and barrier-bound on `n = 256` sub-chunks** (`prefill_chunk = 512`, split into two `256`-token halves inside `forward_pipe`), and it is **not** using Turing Tensor Cores (`VK_KHR_cooperative_matrix`), is running sparse host-KV attention in `ZT = 8` micro-chunks (>120,000 barriers), is falling back to `cnt = 8` GEMV loops for `mv_q6k` (25,766 `q8rows` calls), and is writing `hout_copy` to PCIe `HOST_CACHED` sysmem via a compute shader at `~1.13 GiB/s`.

**Mission for Astra:** Optimize the `n > 8` prefill execution path (§5, ranked #1–#7) while keeping every `n <= 8` decode path, accuracy gate, and VRAM slot count intact.

---

## 2. Hardware & Live Vulkan Capabilities (RTX 2060 6 GB, TU106)

### System & GPU

| Component | Verified Value |
|---|---|
| Discrete GPU (Device 1) | `NVIDIA GeForce RTX 2060` (`0x10de:0x1e89`), driver `620.73.04`, Vulkan `1.4.357` |
| Display GPU (Device 0) | AMD Radeon Renoir iGPU (keeps RTX 2060 free for compute) |
| Compute Topology | **30 SMs**, 1,920 CUDA cores, **240 Turing Tensor Cores** |
| VRAM | 6,144 MiB GDDR6 (**6.03 GB usable engine budget**), 336 GB/s peak |
| Host Link / BAR | PCIe Gen3 x16 (~12–13 GB/s DMA), **BAR1 = 256 MiB** (`resizable_bar: false`) |
| CPU / RAM | AMD Ryzen 7 5700G (8C/16T, AVX2), 30 GiB RAM |
| Vulkan Compute Limits | `maxComputeSharedMemorySize = 49,152 B` · `subgroupSize = 32` · `maxComputeWorkGroupInvocations = 1024` · `maxPushConstantsSize = 256 B` (`src/gpu.rs:106` sets `PUSH_MAX = 128`) |

### Live-Queried `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`

All modes below are `SCOPE_SUBGROUP` (32 lanes):

| Multiplicands (`A × B → C/D`) | Supported `M × N × K` Shapes | Turing Recommendation |
|---|---|---|
| **`SINT8 × SINT8 → SINT32`** | **`16×16×32`**, **`16×8×32`** | **Primary pick for Q8/Q6_K/K-quant** (`K = 32` matches `Q8_0` block size 1:1!) |
| `UINT8` / mixed `INT8 × INT8 → INT32 / UINT32` | `16×16×32`, `16×8×32` | Available if unsigned unpacking simplifies K-quants |
| **`FP16 × FP16 → FP32` / `FP16`** | **`16×16×16`**, **`16×8×16`**, `16×8×8` | **Primary pick for attention QK/PV & FFN/FP16 fallback** |
| `BF16 × BF16 → FP32` | `16×16×16` | Driver exposes it, **avoid** — Turing lacks native BF16 tensor cores |

### Current Extension Setup (`src/gpu.rs:176-226`)

Right now `Gpu::open()` does **not** enable cooperative matrices or 8/16-bit storage/shader types:

- `f11` (`PhysicalDeviceVulkan11Features`, line 183): all fields default `false` (no `storage_buffer16_bit_access`).
- `f12` (`PhysicalDeviceVulkan12Features`, line 184): only `.buffer_device_address(true)` (plus `.timeline_semaphore(true)` on macOS). Missing `shader_float16`, `shader_int8`, `storage_buffer8_bit_access`, `vulkan_memory_model`.
- `f13` (`PhysicalDeviceVulkan13Features`, line 204): only `.shader_integer_dot_product(true)` when `dot8` is true.
- `VK_KHR_cooperative_matrix`: **not queried or enabled**.

**Recipe to enable `VK_KHR_cooperative_matrix` cleanly with runtime fallback:**

1. Check `has_ext(vk::KHR_COOPERATIVE_MATRIX_NAME)` and query `vk::PhysicalDeviceVulkan11Features`, `Vulkan12Features`, and `vk::PhysicalDeviceCooperativeMatrixFeaturesKHR` inside `get_physical_device_features2` (`src/gpu.rs:191-198`).
2. Gate on `std::env::var("LMX_NOCOOP").is_err()`, API ≥ 1.3, `has_ext(KHR_COOPERATIVE_MATRIX)`, `q_coop.cooperative_matrix == vk::TRUE`, `q12.shader_int8`, `q12.shader_float16`, `q12.storage_buffer8_bit_access`, `q12.vulkan_memory_model` (and `q11.storage_buffer16_bit_access` if using FP16 buffers).
3. Query `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` (via `ash::khr::cooperative_matrix::Instance`) and confirm `SINT8×SINT8→SINT32` `16×16×32` (and/or `FP16×FP16→FP32` `16×16×16`) at `SCOPE_SUBGROUP` before setting `coop_mat = true`.
4. Push `vk::KHR_COOPERATIVE_MATRIX_NAME` into `ext_names`, chain `PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true)`, and set the required `f11`/`f12` flags **only when `coop_mat` is enabled** (preserves compatibility on GPUs without coop-mat).
5. Store `pub coop_mat: bool` (and optionally `pub coop_fp16: bool` / `pub coop_i8: bool`) on `Gpu`.
6. In `build.rs`, compile coop-mat `.comp` shaders with `--target-env vulkan1.3` (or `spv1.6`) and skip loading them when `!g.coop_mat` — following the exact pattern used for `moen_gu_dp4a` / `moen_down_dp4a` (`build.rs:73-76`).

---

## 3. Measured Prefill Baseline (`p12k` & `p36k`)

### Model Architecture (`Qwen4-35B-A3B-GSQ-RCO-IQ3_S`)

- `n_layer = 40` (**30 Gated DeltaNet + 10 Full Sparse Attention**), plus native `blk.40` MTP head
- `hidden = 2048`, `hc = 4` (`r = 8192`), `hc_rank = 256` (`al = 260`)
- Attention: `nh = 16`, `nkv = 2`, `hd = 256`, `rope = 64` (group = 8)
- Indexer: `ih = 4`, `ihd = 128`, `NSEL = 512` (`2,048` selected tokens), `ZT = 8` (`src/gmodel/mod.rs:36-37`)
- MoE: `ne = 256`, `nu = 8`, `ff = 512`
- Batching: `NB = 256` (`src/gmodel/mod.rs:9`), `prefill_chunk = 512` (split into two `256`-token banks inside `forward_pipe`, `src/gmodel/layers.rs:774`)

### End-to-End Unprofiled Benchmarks (`/tmp/core-bench-w2-*.json`)

| Profile | Case | Prompt / Cached | Cold TTFT | Gross / Net Prefill | Warm Decode | Slots Used / Total |
|---|---|---:|---:|---:|---:|---:|
| **`256k-turbo`** | `short` | 1,683 / 0 | 19,288.4 ms | 87.3 / 87.3 tok/s | 70.06 tok/s | 942 / 2,151 (cold), 2,075 / 2,151 (warm) |
| **`256k-turbo`** | **`p12k`** | 15,869 / 433 | **75,039.1 ms** | **211.5 / 205.7 tok/s** | 68.41 tok/s | 2,143 / 2,151 (cold), 2,144 / 2,151 (warm) |
| **`256k-turbo`** | **`p36k`** | 46,147 / 433 | **236,769.4 ms** | **194.9 / 193.1 tok/s** | 65.44 tok/s | 2,146 / 2,151 (cold), 2,149 / 2,151 (warm) |
| **`256k-zs`** | `short` | 1,683 / 0 | 23,469.7 ms | 71.7 / 71.7 tok/s | 63.86 tok/s | 978 / 2,512 (cold), 2,006 / 2,512 (warm) |
| **`256k-zs`** | **`p12k`** | 15,869 / 433 | **83,226.7 ms** | **190.7 / 185.5 tok/s** | 60.35 tok/s | 2,424 / 2,512 (cold), 2,493 / 2,512 (warm) |
| **`256k-zs`** | **`p36k`** | 46,147 / 433 | **255,293.7 ms** | **180.8 / 179.1 tok/s** | 63.86 tok/s | 2,500 / 2,512 (cold), 2,505 / 2,512 (warm) |

### GPU Category Breakdown (`/tmp/prof-w2-turbo-p12k.log`, **87,201.2 ms GPU busy**)

*Note: Profiled `p12k` cold run had `cached = 0` and `ttft_ms = 166,577.8 ms` due to the profiler bug in §4. Kernel durations themselves are valid GPU timestamps.*

| Category | GPU Busy (ms) | Share (%) | Primary Kernels |
|---|---:|---:|---|
| **Attention + Host-KV** | **32,559.4** | **37.34%** | `attn_batch_part`, `kvc_lookup`, `attn_comb`, `kv_gather`, `attn_gqa_g256`, `kvc_copy_t64`, `dattn`, `dattn_part`, `attn_dec_g`, `attn_join` |
| **Dense Q8 GEMM** | **14,918.3** | **17.11%** | `mm8`, `mm8s` |
| **Activation Quantization** | **10,833.7** | **12.42%** | `q8rows` (`7,735.8 ms`), `q8rows2` (`3,097.9 ms`) |
| **Native K-Quant Tiled GEMM** | **6,225.4** | **7.14%** | `kqm8_64_q5k`, `kqm8_64_iq4xs` |
| **Q6_K GEMV Fallback (`n=8`)** | **5,952.5** | **6.83%** | `mviq6_l64_n8`, `mviq6_l128_n8` |
| **Host Readback Copy** | **5,023.8** | **5.76%** | `hout_copy` |
| **Elementwise / HC / Norm** | **4,177.9** | **4.79%** | `ew`, `hc_write`, `hc_combine`, `rmsnorm`, `gated_norm`, `l2norm_heads`, `qk_rope`, `ple_conv`, `ple_gate`, `copy`, `drope` |
| **Legacy FP32 `mm.comp`** | **2,946.9** | **3.38%** | `mm 12288x2048`, `mm 2048x4096`, `mm 1x2048`, `mm 8192x2048` |
| **DeltaNet** | **1,788.7** | **2.05%** | `gdn_step`, `conv_silu` |
| **MoE GPU** | **1,630.2** | **1.87%** | `moe_gu_k*`, `moe_down_k*`, `moe1_*`, `iq1_moe1_*`, `moe_combine`, `moen_*_dp4a*`, `share1`, `route1`, `moe_fin_late` |
| **Indexer** | **821.5** | **0.94%** | `idx_topk`, `idx_prep_dp`, `idx_score8_q8dp_soa`, `idx_pool`, `idx_blk_q8_soa`, `itopk_*` |

### Top-20 Prefill Kernels (`/tmp/prof-w2-turbo-p12k.log`, 126 entries total)

| # | Kernel / Shape | Time (ms) | % | Calls | Avg (µs) | Shader | Rust Caller (`file:line`) |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | `attn_batch_part` | 13,449.3 | 15.42% | 17,280 | 778.3 | `shaders/attn_batch_part.comp` | `src/gmodel/kv.rs:126` |
| 2 | `kvc_lookup` | 10,448.0 | 11.98% | 51,840 | 201.5 | `shaders/kvc_lookup.comp` | `src/gmodel/kv.rs:49` |
| 3 | `q8rows` | 7,735.8 | 8.87% | 28,932 | 267.4 | `shaders/q8rows.comp` | `src/gpu.rs:1612` (`mm_q6k`), `src/gpu.rs:1765` (`mm_kq_tiled`) |
| 4 | `mm8 2048x512` | 5,479.8 | 6.28% | 2,528 | 2,167.6 | `shaders/mm8.comp` | `src/gpu.rs:1920` |
| 5 | `hout_copy` | 5,023.8 | 5.76% | 2,528 | 1,987.2 | `shaders/hout_copy.comp` | `src/gpu.rs:659` (via `src/gmodel/layers.rs:728`) |
| 6 | `mviq6_l64_n8 12288x2048` | 3,907.6 | 4.48% | 5,946 | 657.2 | `shaders/mviq6_*.comp` | `src/gpu.rs:1623` (loop at `src/gpu.rs:1833-1843`) |
| 7 | `attn_comb` | 3,850.6 | 4.42% | 17,290 | 222.7 | `shaders/attn_comb.comp` | `src/gmodel/kv.rs:131,142` |
| 8 | `mm8s 512x2048` | 3,252.3 | 3.73% | 6,896 | 471.6 | `shaders/mm8s.comp` | `src/gpu.rs:1917` |
| 9 | `q8rows2` | 3,097.9 | 3.55% | 18,208 | 170.1 | `shaders/q8rows2.comp` | `src/gpu.rs:1894` |
| 10 | `kqm8_64_q5k 12288x2048` | 2,983.9 | 3.42% | 1,088 | 2,742.6 | `shaders/kqm8_64_q5k.comp` → `kqm8.glsl` | `src/gpu.rs:1789` |
| 11 | `mm8s 260x8192` | 2,631.9 | 3.02% | 5,056 | 520.5 | `shaders/mm8s.comp` | `src/gpu.rs:1917` |
| 12 | `kv_gather` | 2,381.7 | 2.73% | 2,580 | 923.1 | `shaders/kv_gather.comp` | `src/gmodel/kv.rs:99` |
| 13 | `mviq6_l128_n8 2048x4096` | 1,872.6 | 2.15% | 17,838 | 105.0 | `shaders/mviq6_*.comp` | `src/gpu.rs:1623` (loop at `src/gpu.rs:1833-1843`) |
| 14 | `mm8 8192x256` | 1,842.6 | 2.11% | 5,056 | 364.4 | `shaders/mm8.comp` | `src/gpu.rs:1920` |
| 15 | `attn_gqa_g256` | 1,718.9 | 1.97% | 2,570 | 668.8 | `shaders/attn_gqa_g256.comp` | `src/gmodel/kv.rs:150` |
| 16 | `ew` | 1,490.7 | 1.71% | 10,145 | 146.9 | `shaders/ew.comp` | `src/gmodel/layers.rs` |
| 17 | `kqm8_64_q5k 2048x4096` | 1,139.7 | 1.31% | 1,088 | 1,047.6 | `shaders/kqm8_64_q5k.comp` → `kqm8.glsl` | `src/gpu.rs:1789` |
| 18 | `mm 12288x2048` | 1,069.2 | 1.23% | 256 | 4,176.5 | `shaders/mm.comp` | `src/gpu.rs:1845+` (`mm_tiled`) |
| 19 | `gdn_step` | 1,049.0 | 1.20% | 1,918 | 546.9 | `shaders/gdn_step.comp` | `src/gmodel/layers.rs` |
| 20 | `kqm8_64_q5k 8192x2048` | 906.4 | 1.04% | 320 | 2,832.4 | `shaders/kqm8_64_q5k.comp` → `kqm8.glsl` | `src/gpu.rs:1789` |

*(Honorable mentions just outside Top-20: #21 `mm 2048x4096` `869.6 ms`, #22 `kqm8_64_iq4xs 12288x2048` `783.4 ms`, #23 `hc_write` `771.2 ms`, #24 `hc_combine` `747.2 ms`, #25 `conv_silu` `739.7 ms`, #26 `kvc_copy_t64` `645.3 ms`, #27 **`mm 1x2048` `630.3 ms`**, #28 `rmsnorm` `592.8 ms`.)*

---

## 4. CRITICAL FIRST FIX — Profiler Bug in `Gpu::prof`

**Where:** `src/gpu.rs:250-254`, `src/gpu.rs:758-817`, `src/gpu.rs:1101-1126`.

**Bug:**
1. `Gpu::prof` allocates **one** `vk::QueryPool` and **one** `p.names: Vec<&'static str>`, even though `forward_pipe` (`src/gmodel/layers.rs:774-865`) alternates across **two** command buffers (`self.cmd` and `self.alt.0`) via `submit_flip()` (`src/gpu.rs:1101-1111`).
2. `begin()` (`src/gpu.rs:758-771`) calls `p.names.clear()` and `cmd_reset_query_pool(self.cmd, p.pool, 0, p.cap)` on whichever CB starts recording next — clobbering the in-flight timestamps of the other CB and serializing execution (`166.6 s` profiled cold TTFT vs `75.0 s` unprofiled).
3. `wait_slot()` (`src/gpu.rs:1113-1126`) never calls `collect()`, so flipped-slot query results are dropped or overwritten.
4. `pick_moe()` (`src/gmodel/mod.rs:1185`) startup microbenchmark dispatches pollute `p.totals` before the first request starts.

**Fix (do this before profiling any change):**
- Give `Prof` **two** `(vk::QueryPool, Vec<&'static str>)` entries indexed by `self.slot` (`0` and `1`), and call `collect_slot(s)` inside `wait_slot(s)` (and `collect_slot(self.slot)` inside `wait()`).
- Add `g.prof_reset()` and call it after model load + `pick_moe()` (and before timing any benchmark phase).

---

## 5. Ranked Optimization Roadmap (7 Prefill Bottlenecks)

### #1 — Sparse Host-KV Attention (`attn_batch_part` + `kvc_lookup` + `attn_comb` + `kvc_copy_t64`)
- **Current cost:** `13,449.3 + 10,448.0 + 3,850.6 + 645.3 =` **`28,393.2 ms` (`32.56%`)**
- **Root causes:**
  1. **`ZT = 8` micro-chunking** (`src/gmodel/mod.rs:36`, `src/gmodel/kv.rs:20-21`): each `256`-token half executes `32` sequential sub-chunks per attention layer (`32 × 10 = 320` loops/chunk), causing **17,280 `attn_batch_part` + 51,840 `kvc_lookup` + 17,290 `attn_comb` + 17,280 `kvc_copy_t64` dispatches** and >120,000 barriers.
  2. **3-phase `kvc_lookup` atomic contention** (`shaders/kvc_lookup.comp:48-171`, `src/gmodel/kv.rs:43-51`): 3 separate dispatches + barriers per sub-chunk, spinning on `atomicCompSwap` / `atomicOr` per `(token, block)` slot instead of deduplicating within a larger batch or using a warp/subgroup filter.
  3. **Scalar FP32 dequant in `attn_batch_part.comp`**: line 95 calls scalar `kv_q4()` (`shaders/kvpage.glsl:26-28`) and dot-products FP32 `qs` against unpacked `vec4` instead of INT8 DP4A (`dotPacked4x8EXT`) or FP16/coop-mat `16×16×16`! Line 136 calls scalar `kv_val()` (`shaders/kvpage.glsl:20-24`) inside the V loop, re-reading scale bytes on every `k` iteration!
  4. **`part` buffer traffic & 3× redundant loop in `attn_comb.comp`** (`shaders/attn_comb.comp:28-36`): `attn_batch_part` writes huge FP32 partials (~75 GB across `p12k`), then `attn_comb` loops `s = 0..ns` **three separate times** (max, `l`, weighted sum) with scalar FP32 reads.
- **Fixes:**
  - Increase prefill attention sub-chunk (`ZT_PREFILL = 32` or `64`, keeping `ZT = 8` for decode/scratch sizing or dynamically using existing free scratch within the budget). Immediately cuts dispatches/barriers by `4×–8×` and improves K/V block sharing across tokens.
  - Pre-quantize or pack `Q` to FP16/Q8 inside shared memory; replace scalar `kv_val()` in the V loop with vectorized `uint` loads + hoisted scale per 32-dim block (or tile `QK^T` and `PV` with `FP16` coop-mat `16×16×16`).
  - Fuse `attn_comb` softmax reduction with `subgroupMax`/`subgroupAdd` or single-pass online rescale; avoid re-reading `part` 3× (and consider `attn_batch_part` writing FP16 partials or online-reducing larger `TK`/`ATTN_SPLIT` blocks so `ns` shrinks dramatically!).
  - Coalesce `kvc_lookup`: deduplicate `(blk)` hits in shared memory or larger batches, and skip phase 1/2 launches when `phase 0` records zero misses (via a single indirect/early-exit flag or fused single-dispatch cache probe for common hits).
- **Expected ROI:** **Highest overall** — `3×–6×` reduction (`~19–24 s` saved on `p12k`).

### #2 — Dense Q8 GEMM (`mm8` / `mm8s` + `q8rows2` + `mm 1x2048`)
- **Current cost:** `14,918.3` (`mm8`/`mm8s`) `+ 3,097.9` (`q8rows2`) `+ 630.3` (`mm 1x2048`) `=` **`18,646.5 ms` (`21.38%`)**
- **Root causes:**
  1. **No Tensor Cores:** `mm8.comp` / `mm8s.comp` run scalar-thread `dp4a` with `28.4 KB` shared memory (`ws`, `xs1`, `xs2`, `wd`, `xd1`, `xd2`), which limits TU106 (`49,152 B`/SM) to **1 workgroup per SM**!
  2. **`q8rows2` overhead & cache thrashing:** `src/gpu.rs:1894-1899` calls `q8rows2` (18,208 calls, 3.10 s) with `128 B` uncoalesced per-thread block stride (`shaders/q8rows2.comp:30-31`) and `g.barrier()` clears `mm8_cache` / `mm8_s_valid` (`src/gpu.rs:956-957`), forcing repeated re-quantization of the exact same activation buffer.
  3. **`mm 1×2048` (`ffn_gate_inp_shexp.weight`, `src/gmodel/layers.rs:713`)** falls through to legacy `mm.comp` (`64×64` tile), **wasting 98.4% of every tile** (`630.3 ms` for 2,528 calls!).
  4. **FP32 Q8 weight scales:** storing Q8 scales as `f16` instead of `f32` halves scale bandwidth during prefill and saves **`~30.7 MiB` VRAM** (+~23 expert cache slots).
- **Fixes:**
  - Add a **`VK_KHR_cooperative_matrix` `16×16×32` SINT8 → SINT32** GEMM shader for `n >= 32` (`mm8_coop.comp`), matching `Q8_0`'s block size `K = 32` directly! Two-pass residual `x ≈ d1*q1 + d2*q2` fits cleanly as two `coopMatMulAdd` passes over the same `ws` tile with double-buffered or half-size smem (enabling ≥2 WG/SM), OR validate whether single-pass `SINT8` (`q8rows`) meets the accuracy gate (§6).
  - Replace `mm 1×2048` (`mv_f32` with `rows == 1`) with a tiny dot-product/gemv-batch kernel (`1` row × `256` tokens) — turns `630 ms` into `<10 ms`.
  - Coalesce `q8rows2` across a subgroup (each warp cooperates across contiguous `vec4` rows/blocks) and cache `mm8_cache` across consecutive non-clobbering projections (e.g., key by buffer address + generation/barrier counter rather than wiping unconditionally when only `y` was written).
- **Expected ROI:** `3×–5×` faster dense Q8 (`~12–15 s` saved on `p12k`).

### #3 — Missing Tiled `Q6_K` Prefill GEMM (`q8rows` + `mviq6_*_n8`)
- **Current cost:** `5,952.5` (`mviq6_*_n8`) `+ ~6,890` (89% of `q8rows`) `≈` **`12,840 ms` (`14.7%`)**
- **Root cause:** `src/gpu.rs:1833-1843` handles `w.kind == "mv_q6k"` by looping `cnt = 8` — firing **32 sequential GEMV dispatches per 256-token chunk**! That alone generates **`25,766` of the `28,932` `q8rows` calls (`89.06%`)** (`5,946` for `12288×2048`, `17,838` for `2048×4096`, `1,982` for `8192×2048`).
- **Fix:** Write `mm_q6k_tiled` (ideally sharing the `SINT8 16×16×32` coop-mat skeleton from #2, or at minimum a `kqm8`-style tiled DP4A kernel for `n > 8`) so each projection quantizes `x` **once** per chunk and reuses unpacked `Q6_K` weights across `T = 64` or `128` tokens.
- **Expected ROI:** `5×–10×` faster `Q6_K` prefill (`~10–11.5 s` saved on `p12k`).

### #4 — Narrow `kqm8_64_*` & Legacy FP32 `mm.comp` (`Q4_K`)
- **Current cost:** `6,225.4` (`kqm8_64_*`) `+ 2,316.6` (`mm` excluding `1×2048`) `=` **`8,542.0 ms` (`9.80%`)**
- **Root causes:**
  1. **`kqm8.glsl`** uses a narrow **`R = 16` row tile** (`shaders/kqm8.glsl:36`), forcing `12288 / 16 = 768×` redundant reads of `x`!
  2. **`fh()` software FP16 decode** (`shaders/kqm8.glsl:72-93`) performs a bit-loop instead of hardware `unpackHalf2x16`.
  3. **`Q4_K` falls through to FP32 `mm.comp`** (`src/gpu.rs:1853-1860`, `mm_q4k` only handles `n <= 8`!). That explains `mm 12288x2048` (`1,069.2 ms`), `mm 2048x4096` (`869.6 ms`), and `mm 8192x2048` (`377.8 ms`).
- **Fixes:**
  - Replace `fh()` in `kqm8.glsl` with `unpackHalf2x16`.
  - Add **`Q4_K`, `Q5_K`, and `IQ4_XS` tiled `coop-mat 16×16×32` GEMMs** (or wider `R = 64, T = 64` DP4A tiles as non-coop fallback), eliminating `mm.comp` from prefill completely.
- **Expected ROI:** `3×–6×` speedup (`~6–7 s` saved on `p12k`).

### #5 — `hout_copy` PCIe Readback (`5,023.8 ms / 5.76%`)
- **Current cost:** **`5,023.8 ms`** (`2,528` calls, `1,987.2 µs` avg)
- **Root cause:** `src/gmodel/layers.rs:728` → `Gpu::copy2()` (`src/gpu.rs:651-660`) launches a **compute shader** (`shaders/hout_copy.comp`) that writes `m` (`n × 2048 × f32`) + `logits` (`n × 256 × f32`) across PCIe directly into `HOST_CACHED` sysmem at **~`1.16–1.19 GB/s` (~`1.13 GiB/s`)** — 10× slower than the PCIe Gen3 x16 DMA engine!
- **Fixes:**
  1. Replace `hout_copy` with **`vkCmdCopyBuffer` DMA transfers** (two `BufferCopy` calls directly into `self.hout.0`) — approaches ~10–12 GB/s PCIe DMA without occupying SMs.
  2. Read back `m` as **FP16 or Q8** (2×–4× less PCIe payload for CPU cold experts).
  3. **Skip copying `m` for rows with zero CPU misses** (or write `logits` first and copy only missed rows — mirrors the zero-stall decode win).
- **Expected ROI:** `5×–10×` (`~4.0–4.5 s` saved on `p12k`).

### #6 — Dense Prefix Host-KV (`kv_gather` + `attn_gqa_g256`)
- **Current cost:** `2,381.7 + 1,718.9 =` **`4,100.6 ms` (`4.70%`)**
- **Root causes:**
  1. **`kv_gather`** (`src/gmodel/kv.rs:99`, `shaders/kv_gather.comp:29-43`): runs per `ZT = 8` sub-chunk (`2,580` calls), doing **8× redundant PCIe copies** of the same prefix rows using scalar `uint` loads!
  2. **`attn_gqa_g256`** (`src/gmodel/kv.rs:150`, `shaders/attn_gqa_g256.comp:55-56`): launches only **`sub × nkv = 8 × 2 = 16` workgroups on 30 SMs** (~47% GPU idle!) because `attn_dense_part` (`src/gmodel/kv.rs:134`) is gated on `n <= ZT`.
- **Fixes:**
  - Gather the dense prefix KV range **once per layer** (or once per `256`-token chunk) using `uvec4` loads.
  - Lift the `n <= ZT` gate on `attn_dense_part` (or use a FlashAttention-2 / coop-mat causal prefill kernel over the contiguous gathered KV prefix) so all 30 SMs stay saturated.
- **Expected ROI:** `3×–5×` (`~3.0–3.3 s` saved on `p12k`).

### #7 — Indexer & MoE Prefill (`idx_topk`, `idx_pool`, `moe_gu_k*`/`moe_down_k*`)
- **Current cost:** Indexer `821.5 ms` (`0.94%`) + MoE GPU `1,630.2 ms` (`1.87%`) = **`2,451.7 ms` (`2.81%`)** — grows much larger at `p36k+` / `252K`!
- **Root causes:**
  1. **`idx_topk`** (`249.5 ms`, `src/gmodel/indexer.rs:13`): bypasses the fast split-radix `itopk_*` / `itopk_compact_*` path because of `m_n <= 8`.
  2. **`idx_pool`** (`93.8 ms`, `src/gmodel/layers.rs:331`, `shaders/idx_pool.comp:21-38`): runs as **1 workgroup** iterating sequentially over all `n_tok`!
  3. **MoE prefill** (`src/gmodel/moe.rs:433-436`, `moe_gu_k*`/`moe_down_k*`): uses legacy FP32 dequant instead of DP4A/coop-mat, suffers CPU misses during cold prompt ingestion, and calls `self.g.update_bytes(rt.b, 0, routed_bytes)` (`src/gmodel/moe.rs:451`, `vkCmdUpdateBuffer`) for ~2 MiB `routed` payloads (split into 32 × 64 KiB inline command-buffer updates!).
- **Fixes:**
  - Extend `itopk_*` scratch to handle `m_n = 32/64` or loop in groups of 8 on GPU; parallelize `idx_pool` across `n_tok / 4` workgroups (with a separate `ck` snapshot write).
  - Switch `routed` > 64 KiB to `self.g.stage()` (DMA staging copy) instead of `vkCmdUpdateBuffer`.
  - Reuse `iq_dp4a.glsl` DP4A helpers inside prefill `moe_gu` / `moe_down` once items #1–#6 are complete.

### Note on Resizable BAR
Currently `BAR1 = 256 MiB` (`resizable_bar: false`). Enabling ReBAR in BIOS may modestly speed host-to-device uploads and BAR writes, but items **#1–#7 completely dominate** cold prefill runtime and require no BIOS change.

---

## 6. VRAM Budget & Strict DO-NOT-BREAK Decode Invariants

### VRAM Budget (`6.03 GB` usable, post-Wave 4)

- **`256k-turbo`:** `5.53 GB` main + `356.8 MiB` turbo drafter reserve (GDN lazy replay `ck=4` saved `176.2 MiB`, FP16 ring KV saved `20 MiB`) → **`2,262` expert slots**.
- **`256k-zs`:** `5.94 GB` used (GDN lazy replay `ck=2` saved `58.1 MiB`) → **`2,557` expert slots**.
- **Rule:** New prefill scratch buffers must **reuse existing `self.bank` / `mm8_*` / `mm_part` scratch** (`src/gmodel/layers.rs:763-772`, `src/gpu.rs:530,1373`) rather than shrinking decode expert cache slots. (Bonus: switching Q8 weight scales from FP32 → FP16 frees `~30.7 MiB` ≈ `+23` expert slots.)

### Strict Decode Invariants (`n <= 8`) — Do Not Modify Behavior

All Wave 1–4 decode optimizations (**`256k-turbo` warm decode: `short 76.65` · `p12k 104.75` · `p36k 103.06 tok/s`**, `103.67` cold `p36k` with byte-identical SHA-256 to W3) must stay intact and bit-compatible when prefill shaders change:

- **MoE DP4A (`LMX_MOE_DP4A=1`, `ROWS_GU=32` / `ROWS_DN=64`):** `shaders/iq_dp4a.glsl`, `shaders/moen_gu_dp4a.comp` (32 lanes/row, phase-split, 1 barrier, branchless `IQ3_S` `subgroupShuffle` loader), `shaders/moen_down_dp4a.comp` (`uvec2` smem, cached `spw[]`, `subgroupClusteredAdd(16)`)
- **Fused Glue & Q8 GEMV+Epilogue (`LMX_FUSE_GLUE=1`):** `rmsnorm_q8.comp`, `ew_q8.comp`, `hc_combine_q8.comp`, `gated_norm_q8.comp`, `hc_up_combine_q8.comp`, `hc_down_ew_q8.comp`, `shexp_gu_ew_q8.comp` (strictly `n in 1..=8`, `w.kind == "mv_q8"`)
- **Routing & Speculative Drafting:** `route_share1.comp` (`LMX_ROUTE_SHARE=1`, fused 1-WG route1+share1 + indirect dispatch args), `dtopk16_part.comp` / `dtopk16_merge.comp` (`LMX_DTOPK16=1`), `dattn_f16.comp` / `dattn_part_f16.comp` / `drope_f16.comp` (`LMX_RING_F16=1`), `LMX_DVOCAB=65536`, `LMX_NGRAM=1` (pre-Turbo exact-match bypass + post-Turbo tail extension)
- **Attention & Host-KV (`n <= ZT`):** `attn_dense_part.comp`, `attn_batch_dp4a.comp` (`LMX_ATTN_DP4A=1`), `kvc_lookup_fast.comp` (`LMX_KVC_FAST=1`), `kvc_copy_fast.comp` (`LMX_KVC_COPY_FAST=1`)
- **GDN Lossless Lazy Replay (`LMX_GDN_LAZY=1`):** `gdn_step_lazy.comp`, `gdn_replay.comp` (bit-exact `max_abs=0.0` vs legacy `gdn_step` checkpoints)
- **Compact Indexer Top-K:** `itopk_compact_cnt.comp`, `itopk_compact_scat.comp`
- **Other decode flags & paths:** `LMX_COLD_HOST=1`, `LMX_Q6K_NATIVE=1`, `LMX_DECAY=0.996`, `LMX_GLOBAL_SLOTS=0`, `LMX_MVIG=512`, `kqv_q5k_*`, `kqv_iq4xs_*`, `mviq6_*` (`n <= 8`, `LPR<=32` 0-barrier / `LPR>32` double-buffered 1-barrier), `q4kg_*` (`n <= 8`), lock-free `pool.rs` (`hot_guard()`, 3-phase `experts_batch`), `zs.rs` (`LMX_LATER_CHUNK=1`, now-mask BAR1 copy), `cache.rs` (`warm_picks_w` full-slot fill fix)

> [!NOTE]
> **Wave 1–4 decode work is complete and verified:** `cargo build --release` passes with **0 warnings**, **154/154 CPU unit tests** pass in parallel, and **21/21 GPU accuracy tests** pass under `flock /tmp/apsis-gpu.lock`. Before starting prefill work, run `git diff --stat` and `git status -s` in `/home/reobscura/apsis/core`, keep `n <= 8` / `n <= ZT` branches untouched, and re-run the full GPU test suite (§7) after every milestone.

### Prefill Accuracy Gate

- Maintain near-FP32 accuracy on prefill hidden states and logits.
- **If replacing 2-pass residual `mm8` (`d1*q1 + d2*q2`)** with 1-pass `SINT8` or `FP16` coop-mat: measure max-abs error, cosine similarity (`> 0.9999`), and greedy/KL divergence against the current `256k-turbo` baseline on `short`, `p12k`, and `p36k` before defaulting it on. Keep `LMX_NOCOOP=1` and `LMX_NOMM8=1` fallbacks working.

---

## 7. Build, Shader Compile, Test & Benchmark Playbook

### Build (with local `glslang`)

```bash
cd /home/reobscura/apsis/core
APSIS_GLSLANG=/home/reobscura/apsis/core/toolchain/glslang/bin/glslang cargo build --release
```

*Note:* `build.rs` skips parameterized base shaders (`kqv_q5k`, `kqv_iq4xs`) and conditional `dot8` shaders (`moen_gu_dp4a`, `moen_down_dp4a`, `build.rs:73-76`). Follow the same skip pattern for any new `coop_mat` shaders.

### Unit & GPU Tests

```bash
# CPU / unit tests (must stay 0 warnings, 154/154 passed in parallel)
cargo test --release --bin apsis-core

# All 21 ignored Vulkan GPU tests & microbench (serialize via flock!)
flock /tmp/apsis-gpu.lock cargo test --release -- --ignored --test-threads=1
```

Verified `#[ignore]` GPU tests currently in the tree (**21 total**, all passing):
- **Core / pre-W2 shader tests (4):**
  - `idx_dp4a_prep_and_score_match_cpu_reference` (`src/idx_dp4a_tests.rs`)
  - `idx_blk_soa_layout_matches_aos` (`src/kblk_soa_tests.rs`)
  - `idx_score_soa_matches_aos_bit_exact` (`src/kblk_soa_tests.rs`)
  - `topk_compact_matches_legacy_on_gpu` (`src/topk_gpu_tests.rs`)
- **Microbench (1):**
  - `bench_idx_score_soa_500k` (`src/kblk_soa_tests.rs`)
- **Wave 1/2 MoE, glue & attention tests (4):**
  - `moe_dp4a_iq3s_matches_fp32_and_cpu_q8` (`src/moe_dp4a_tests.rs`)
  - `moe_dp4a_all_kinds_match_fp32_and_cpu_q8` (`src/moe_dp4a_tests.rs`)
  - `fuse_glue_matches_unfused_reference` (`src/moe_dp4a_tests.rs`)
  - `attn_dense_part_matches_gqa_g256` (`src/moe_dp4a_tests.rs`)
- **Wave 3 decode shader tests (8, `src/moe_dp4a_tests.rs`):**
  - `w3_attn_batch_dp4a_matches_ref` (`cos=0.999973`)
  - `w3_dtopk16_matches_top_of` (100% exact incl. ties & `-0.0/+0.0`)
  - `w3_gdn_step_lazy_and_replay_bit_exact` (`max_abs=0.0`)
  - `w3_kqv_iq4xs_and_q4kg_match_ref` (`cos >= 0.999993`)
  - `w3_kvc_lookup_fast_matches_3phase` (exact tag/ver/pin/task/remap & steady-state `cnt`)
  - `w3_moen_dp4a_multirow_all_kinds` (all k=4,5,6,7,8,17 `rel=0.000e0 cos=1.000000`)
  - `w3_ring_f16_drope_and_dattn_match_f32` (`cos=1.000000`)
  - `w3_route_share1_matches_route1_plus_share1` (exact `tab/zsm/o[0..704]/ind[0..6]`)
- **Wave 4 fused decode shader tests (4, `src/moe_dp4a_tests.rs`):**
  - `w4_hc_up_combine_q8_matches_ref` (`8192x256` bit-exact `max_y=0.0, qdiff=0`)
  - `w4_hc_down_ew_q8_matches_ref` (`cos_a=1.0000000, qdiff=0`)
  - `w4_shexp_gu_ew_q8_matches_ref` (`rel<=1.461e-7, cos=1.0000000, qdiff=0`)
  - `w4_kvc_copy_fast_matches_new` (byte-for-byte exact K+V copy)

*(Always add matching GPU parity tests for every new prefill kernel — e.g., `mm8_coop`, `mm_q6k_tiled`, `attn_batch_part`, `hout_copy` DMA.)*

### End-to-End Benchmarks (`scripts/run-api.sh` + `/tmp/bench_100.py`)

```bash
# Terminal 1: launch API server (example: 256k-turbo on port 8799)
cd /home/reobscura/apsis/core
PORT=8799 ./scripts/run-api.sh --profile 256k-turbo
# (or --profile 256k-zs)

# Terminal 2: benchmark and compare against Wave 4 baseline (no /v1 suffix — script appends /v1/chat/completions)
python3 /tmp/bench_100.py \
  --url http://127.0.0.1:8799 \
  --cases short,p12k,p36k \
  --max-tokens 160 \
  --repeats 2 \
  --out /tmp/core-bench-prefill.json \
  --compare /tmp/core-bench-w4-turbo.json
```

*(For profiling after fixing §4, launch with `LMX_PROF=1` on a single `p12k` run and verify profiled wall time tracks unprofiled wall time closely.)*

---

## First 5 Moves Checklist

1. **Fix `Gpu::prof` dual-slot QueryPool** (`src/gpu.rs:250,758-817,1101-1126`) + reset totals after `pick_moe()`, then re-run a clean `LMX_PROF=1` baseline on `p12k`.
2. **Replace `hout_copy` (`src/gpu.rs:651-660`) with `vkCmdCopyBuffer` DMA** (and skip `m` when zero misses) — fast, low-risk **~4+ s win** on `p12k`.
3. **Replace `mm 1×2048` (`src/gmodel/layers.rs:713`) + fix `fh()` in `shaders/kqm8.glsl`** + lift `kv_gather`/`attn_dense_part` prefix inefficiencies (`src/gmodel/kv.rs:99,134`).
4. **Enable `VK_KHR_cooperative_matrix`** (`src/gpu.rs:176-226`, `g.coop_mat`, `LMX_NOCOOP` fallback) and ship tiled **`SINT8 16×16×32`** GEMMs for **`Q6_K`** (#3), **`Q8`** (#2), and **`Q4_K`/`Q5_K`/`IQ4_XS`** (#4).
5. **Overhaul sparse host-KV attention (#1):** raise prefill `ZT`, vectorize `kv_val()` / DP4A or FP16 coop-mat `QK^T`/`PV`, cut `attn_comb` 3× loop, and coalesce `kvc_lookup`.
