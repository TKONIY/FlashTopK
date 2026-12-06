# FlashTopK PR #9 Full B200 (SM100) Benchmark & Code-Audit Report

Complete 4-way evaluation of [Tencent-Hunyuan/FlashTopK#9](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9) across **464 workloads** (232 FP8 + 232 BF16), tracking performance, bit-exactness, recovery behavior, and register usage across all four revisions:

| Label | Revision | Key Changes |
|---|---|---|
| **`main`** | [`a5c9a27`](https://github.com/Tencent-Hunyuan/FlashTopK/commit/a5c9a27) | Baseline `1.000×` (merged PR #6 SM100/SM103 optimizations) |
| **`PR #9 v1`** | `d0eaa81` | Residual Gram bound in `plan.py`; `ScanSm100` math refactor (regressed BF16 Scan) |
| **`PR #9 v2`** | `db6571e` | Reverted `ScanSm100`; Blackwell TMA `gather4` (`cutlass >= 4.8`), conditional CUDA Graph (`recovery_mode.cubin`), `FINISH` FP8 planner, `GATE_SLACK=1.45` + `SHARED_MIN_SAMPLES=4096`, cost-table 24-col disable |
| **`PR #9 v3` (latest)** | [`512d700`](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9/commits/512d70017e35d46acc5db5be2de77b7a8da1e587) | Pure-source rewrite (7 files, `+328 / -218`, zero binaries, zero SKU hardcodes): 2-anchor orthogonal residual projection + exact linear/abs split bound, 4-lane coalesced 64B `cp.async` FP8 refine gather + SMEM mask/tile-block cache, unified UMMA + runtime-verified `packed_clamp` `ScanSm100`, SWAR 16-bit `Select`, `GATE_SLACK=1.80` |

---

## Executive Summary

- **Bit-Exactness**: **464 / 464 workloads 100% SHA-256 bit-exact** (`main == v1 == v2 == v3`, and eager == CUDA Graph on all 32 graph workloads).
- **Overall Speedup (All 464 Workloads Geomean)**:
  - `main (a5c9a27)`: `1.000×`
  - `v1 (d0eaa81)`: `1.010×` (+1.0%)
  - `v2 (db6571e)`: `1.021×` (+2.1%)
  - **`v3 (512d700)`: `1.045×` (+4.5%, 378 / 464 wins)**
- **FP8 (232 Workloads)**: `v1 1.030×` → `v2 1.039×` → **`v3 1.078×` (+7.8%, 218 / 232 wins = 94% win rate)**, including **30 / 30 straight wins** on Full-Prefill (`1.061×`) and **`1.101×`** Geomean (`1.089×` whole-model sum, max `1.394×`) across all 21 GLM-5.1 layers (`L0..L77`).
- **BF16 (232 Workloads)**: `v1 0.991×` → `v2 1.004×` → **`v3 1.012×` (+1.2%, 160 / 232 wins)**, with every suite positive (`>= 1.006×`).
- **Pre-Merge Code Audit**: `512d700` eliminated all major regressions from `v1`/`v2` (no binaries, no SKU hardcoding, no `256K` recovery avalanche, no `768K–1M` crossover regression). One compatibility blocker remains under the repository's pinned `nvidia-cutlass-dsl==4.5.2` (`scan_sm100.py` uses `nvvm.ReductionKind`, renamed from `ReductionOp`), plus one silent `interior` fast-path disable in `scan_sm100.py:422-423` (details in [Pre-Merge Review Checklist](#pre-merge-code-review-checklist-512d700)).

| Suite | Workloads | FP8 `v1` | FP8 `v2` | **FP8 `v3 (512d)`** | BF16 `v1` | BF16 `v2` | **BF16 `v3 (512d)`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CUDA Graph (16 shapes)** | 16 / dtype | `1.014×` | `1.007×` | **`1.051×`** (14/16) | `0.966×` | `1.003×` | **`1.006×`** (13/16) |
| **Full-Prefill (128K–1M, L24/L48 + Init + Rand)** | 30 / dtype | `1.024×` | `1.022×` | **`1.061×`** (**30/30**) | `0.978×` | `0.988×` | **`1.012×`** (24/30) |
| **All 21 GLM-5.1 Layers (`L0..L77`, 32K chunk)** | 126 / dtype | `1.042×` | `1.076×` | **`1.101×`** (117/126) | `1.002×` | `1.015×` | `1.014×` (85/126) |
| **All 10 Untrained Init Layers (`L0..L72`, 32K chunk)** | 60 / dtype | `1.010×` | `0.980×` | **`1.047×`** (57/60) | `0.979×` | `0.989×` | **`1.010×`** (38/60) |
| **All 232 per dtype (Geomean)** | 232 / dtype | `1.030×` | `1.039×` | **`1.078×`** (**218/232**) | `0.991×` | `1.004×` | **`1.012×`** (160/232) |
| **ALL 464 Workloads (Geomean)** | **464** | `1.010×` | `1.021×` | **`1.045×`** (**378/464**) | — | — | — |

---

## Test Environment, Methodology & Cubin Verification

- **Hardware**: NVIDIA B200 (SM100, `sm_100a`), single dedicated GPU.
- **Software**: CUDA Driver 13.3, PyTorch `2.14.1+cu130`, `nvidia-cutlass-dsl==4.8.0` (used for the 4-way benchmark because `v2` uses `CopyBulkTensor2DGather4G2SOp` and `v3` uses `nvvm.ReductionKind`; `v3` was also tested separately under pinned `nvidia-cutlass-dsl==4.5.2`).
- **Timing Protocol**:
  - **CUDA Graph (32 shapes)**: True same-session rotating 4-way (`main`, `v1`, `v2`, `v3`), median of 10 graph replays after 3 warmup replays, plus eager-vs-graph SHA-256 verification.
  - **Full-Prefill (60 calls) & All-Layer (372 calls)**: Each commit paired against its own same-session `main` (rotating worker order, median of 3 timed runs after 1 warmup). Cross-session `main` clock drift across all 8 suites stayed within **`0.9958×–1.0045×`** (`±0.45%`).
- **Cubin Resource Audit (`cuobjdump -res-usage` on `512d700`, CUTLASS DSL 4.8.0)**:
  - **9 / 10 cubins have `STACK:0, LOCAL:0`**: `ScanSm100` (FP8 & BF16: `REG:128`), `RefineSm100` (FP8 & BF16: `REG:128`), `PruneSm100` (BF16 16-col & 24-col, FP8 16-col: `REG:168`), `SeedPrep` (`REG:32`), `Select` (`REG:64`).
  - **1 cubin has a minor spill**: `PruneSm100` FP8 24-col (`REG:168, STACK:8, LOCAL:0`).

---

## 1. CUDA Graph (16 Shapes × FP8 & BF16, True 4-Way)

![FlashTopK PR #9 4-Way B200 CUDA Graph](results/b200_pr9_4way/figures/pr9_4way_b200_cuda_graph.png)

### Key Takeaways
- **FP8 24-col Regime (`n=5`) — Huge Turnaround**: `v2` fell to `0.892×` because its cost table disabled 24-col FP8; `v3` re-enabled 24-col and tightened the 16-col bound via 2-anchor orthogonal projection, flipping `1M×16K` and `1M l64K` cleanly into `16col` and lifting the regime Geomean to **`1.126×`** (peak **`1.196×`** on `glm24_1m_l64k`, `217.1 ms → 181.5 ms`).
- **Scan Regime (`n=7`)**: Unified UMMA pipeline + `packed_clamp` (FP8) puts `v3` ahead of both `v1` and `v2` on FP8 (**`1.035×`**) and BF16 (**`1.030×`**).
- **Single Outlier (`glm24_256k_3276`)**: Both FP8 (`0.724×`, `2.166 → 2.993 ms`) and BF16 (`0.840×`, `3.205 → 3.814 ms`) regressed on this single 3,276-row 256K tail chunk (in both eager and graph replay) because `GATE_SLACK=1.80` pushed 1+ row into `per_row` recovery (`~0.6–0.8 ms` fixed cost on a 2–3 ms call).

### Full 16-Shape CUDA Graph Table (Median of 10 Graph Replays)

| Shape | FP8 Mode (`main→v3`) | FP8 `main` | FP8 `v1` | FP8 `v2` | **FP8 `v3`** | BF16 `main` | BF16 `v1` | BF16 `v2` | **BF16 `v3`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `synth_8k_4k` | `scan` | 0.240 ms | 1.000× | 0.995× | **1.027×** | 0.283 ms | 1.004× | 1.002× | **1.034×** |
| `glm24_32k_4k` | `scan` | 0.676 ms | 1.007× | 1.000× | **1.048×** | 0.855 ms | 0.945× | 0.982× | **1.022×** |
| `glm48_32k_4k` | `scan` | 0.695 ms | 1.015× | 0.990× | **1.058×** | 0.863 ms | 0.932× | 0.978× | **1.021×** |
| `glm24_256k_16` | `scan` | 0.070 ms | 0.991× | 1.050× | **1.040×** | 0.075 ms | 0.919× | 1.012× | **1.071×** |
| `glm24_256k_64` | `scan` | 0.130 ms | 0.998× | 1.041× | **1.034×** | 0.140 ms | 0.885× | 1.019× | **1.032×** |
| `glm24_256k_256` | `scan` | 0.337 ms | 1.001× | 1.090× | **1.048×** | 0.401 ms | 0.920× | 1.046× | **1.031×** |
| `glm24_1m_f64k` | `scan` | 10.437 ms | 1.005× | 1.013× | **0.991×** | 14.448 ms | 0.942× | 1.016× | **1.003×** |
| `glm24_128k_4k` | `16col` | 1.692 ms | 1.042× | 1.212× | **1.154×** | 2.355 ms | 1.014× | 1.061× | **1.033×** |
| `glm24_256k_3276` | `16col` | 2.166 ms | 1.051× | 1.192× | **0.724×** | 3.205 ms | 1.004× | 0.945× | **0.840×** |
| `glm24_256k_8k` | `16col` | 4.891 ms | 1.040× | 1.071× | **1.071×** | 7.413 ms | 0.971× | 0.973× | **1.000×** |
| `glm24_512k_4k` | `16col` | 5.152 ms | 1.036× | 1.070× | **1.075×** | 8.011 ms | 1.002× | 0.996× | **1.006×** |
| `glm24_1m_4k` | `24col` | 13.794 ms | 1.033× | 0.888× | **1.127×** | 20.384 ms | 1.008× | 1.015× | **1.013×** |
| `glm24_1m_16k` | `24col→16col` | 54.504 ms | 1.013× | 0.871× | **1.141×** | 85.156 ms | 1.009× | 1.002× | **1.032×** |
| `glm24_1m_l64k` | `24col→16col` | 217.052 ms | 1.009× | 0.868× | **1.196×** | 326.444 ms | 0.999× | 0.986× | **0.999×** |
| `init_1m_4k` | `24col` | 14.554 ms | 0.977× | 0.913× | **1.092×** | 21.872 ms | 0.964× | 1.011× | **1.019×** |
| `rand_1m_4k` | `24col` | 16.067 ms | 1.005× | 0.923× | **1.075×** | 22.826 ms | 0.954× | 1.004× | **0.959×** |
| **Geomean (All 16)** | — | — | **1.014×** | **1.007×** | **1.051×** | — | **0.966×** | **1.003×** | **1.006×** |

---

## 2. Full-Prefill Sweep (60 Calls, `128K–1M`, Trained / Untrained / Random)

![FlashTopK PR #9 4-Way B200 Full Prefill](results/b200_pr9_4way/figures/pr9_4way_b200_full_prefill.png)

### Key Takeaways
- **FP8 30/30 Sweep**: Every single call across Trained (`12/12`), Untrained Init (`12/12`), and Random (`6/6`) beats `main`, with Geomean **`1.061×`** (`min = 1.008×`, `max = 1.165×`).
- **Recovery Avalanche Resolved**: In `v2`, `GATE_SLACK=1.45` + `SHARED_MIN_SAMPLES=4096` pushed `256K` past `K_MIN=32` down to `+2.54σ`, exploding `bad_rows` up to `942` and triggering `whole_call` recovery (`-12%` to `-16%`). Raising `GATE_SLACK` to `1.80` (with `SHARED_MIN_SAMPLES=2048` restored) cut total `bad_rows` by **72%–77%**, turning `init_256k/call48` from `0.876× → 1.030×` and `rand_256k/call0` from `0.868× → 1.060×`.
- **BF16 Turns Positive Across All Subsets**: `Trained` 12/12 wins (**`1.026×`**), `Init` **`1.002×`**, `Random` **`1.002×`**, overall **`1.012×`**.

| Subset | Calls | FP8 `v1` | FP8 `v2` | **FP8 `v3`** (`min–max`) | FP8 `bad_rows` (`main / v2 / v3`) | BF16 `v1` | BF16 `v2` | **BF16 `v3`** (`min–max`) | BF16 `bad_rows` (`main / v2 / v3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Trained GLM-5.1 (`L24/L48`)** | 12 | `1.041×` | `1.081×` | **`1.085×`** (`1.026–1.165×`) | `105 / 478 / 135` | `0.988×` | `1.003×` | **`1.026×`** (`1.003–1.120×`) | `107 / 428 / 149` |
| **Untrained Init (`L24/L48`)** | 12 | `1.014×` | `0.985×` | **`1.043×`** (`1.008–1.105×`) | `260 / 1655 / 386` | `0.973×` | `0.979×` | **`1.002×`** (`0.980–1.016×`) | `277 / 1652 / 387` |
| **Random** | 6 | `1.011×` | `0.983×` | **`1.049×`** (`1.031–1.080×`) | `299 / 1464 / 410` | `0.967×` | `0.978×` | **`1.002×`** (`0.959–1.045×`) | `319 / 1515 / 422` |
| **All 30 Full-Prefill** | **30** | `1.024×` | `1.022×` | **`1.061×`** (**30/30**) | `664 / 3597 / 931` | `0.978×` | `0.988×` | **`1.012×`** (24/30) | `703 / 3595 / 958` |

---

## 3. All-Layers Whole-Model Summary (372 Calls: 21 GLM-5.1 + 10 Init Layers)

![FlashTopK PR #9 4-Way Whole-Model Summary](results/b200_pr9_4way/figures/pr9_4way_all_layers_whole_model.png)

### Key Takeaways
- **No More Long-Context Crossover in FP8**: Whereas `v2` surged at `128K–192K` (`1.16×`) but faded behind `v1` at `768K–1M` (`1.008×` vs `1.029×`, leaving 6-length total sum flat at `1.035×`), **`v3` delivers strong, uniform speedups across every single sequence length (`1.072×–1.159×`)**, doubling total whole-model savings from **`1.035×` → `1.089×`** (126-call Geomean **`1.101×`**)!
- **Untrained Init All-10-Layer FP8**: Flips from `v2`'s `0.962×` total-sum regression to **`1.051×`** total-sum gain (`1M`: `0.928× → 1.061×`, `256K bad_rows`: `912 → 33`).

### Trained GLM-5.1 — All 21 Layers (`L0..L77`, Last 32K Query Chunk)

| SeqLen | FP8 `main` Sum | FP8 `v3` Sum | FP8 `v1` | FP8 `v2` | **FP8 `v3`** (`min–max`) | FP8 `bad` (`m/v2/v3`) | BF16 `v1` | BF16 `v2` | **BF16 `v3`** | BF16 `bad` (`m/v2/v3`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 286.5 ms | 252.9 ms | `1.058×` | **`1.163×`** | `1.133×` (`0.93–1.35×`) | `0 / 2 / 0` | `0.989×` | **`1.020×`** | `1.017×` | `0 / 2 / 0` |
| **192K** | 378.0 ms | 326.0 ms | `1.054×` | **`1.164×`** | `1.159×` (`1.01–1.39×`) | `0 / 65 / 3` | `0.985×` | `1.029×` | **`1.032×`** | `0 / 63 / 6` |
| **256K** | 481.8 ms | 434.9 ms | `1.049×` | `1.074×` | **`1.108×`** (`1.03–1.32×`) | `6 / 312 / 9` | `1.023×` | **`1.033×`** | `1.000×` | `6 / 307 / 9` |
| **512K** | 854.0 ms | 789.0 ms | `1.027×` | `1.022×` | **`1.082×`** (`0.96–1.35×`) | `5 / 16 / 16` | `1.000×` | `1.009×` | **`1.016×`** | `8 / 12 / 12` |
| **768K** | 1314.7 ms | 1218.3 ms | `1.034×` | `1.009×` | **`1.079×`** (`1.00–1.32×`) | `18 / 24 / 24` | `1.010×` | `1.011×` | **`1.015×`** | `20 / 32 / 32` |
| **1M** | 1682.4 ms | 1568.8 ms | `1.029×` | `1.008×` | **`1.072×`** (`0.98–1.39×`) | `4 / 5 / 5` | `0.999×` | `0.989×` | **`1.006×`** | `2 / 2 / 2` |
| **Total Sum** | 4997.4 ms | 4589.9 ms | `1.035×` | `1.035×` | **`1.089×`** | `33 / 424 / 57` | `1.003×` | `1.007×` | **`1.012×`** | `36 / 418 / 61` |

### Untrained Init — All 10 Layers (`L0..L72`, Last 32K Query Chunk)

| SeqLen | FP8 `main` Sum | FP8 `v3` Sum | FP8 `v1` | FP8 `v2` | **FP8 `v3`** | FP8 `bad` (`m/v2/v3`) | BF16 `v1` | BF16 `v2` | **BF16 `v3`** | BF16 `bad` (`m/v2/v3`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 155.0 ms | 145.8 ms | `1.020×` | `1.002×` | **`1.063×`** | `0 / 22 / 1` | `0.952×` | `0.997×` | **`0.999×`** | `0 / 16 / 2` |
| **192K** | 237.5 ms | 233.1 ms | **`1.032×`** | `1.022×` | `1.019×` | `2 / 222 / 48` | `0.961×` | `0.982×` | **`1.007×`** | `2 / 228 / 47` |
| **256K** | 325.4 ms | 311.7 ms | `1.007×` | `0.974×` | **`1.044×`** | `20 / 912 / 33` | `0.976×` | `0.960×` | **`1.006×`** | `19 / 921 / 32` |
| **512K** | 652.6 ms | 625.5 ms | `1.004×` | `0.993×` | **`1.043×`** | `22 / 31 / 31` | `0.984×` | `0.999×` | **`1.013×`** | `21 / 30 / 30` |
| **768K** | 936.1 ms | 891.1 ms | `1.003×` | `0.963×` | **`1.051×`** | `25 / 36 / 36` | `1.002×` | `0.994×` | **`1.014×`** | `39 / 51 / 51` |
| **1M** | 1211.9 ms | 1141.8 ms | `0.997×` | `0.928×` | **`1.061×`** | `28 / 39 / 39` | `1.000×` | `1.003×` | **`1.015×`** | `28 / 33 / 33` |
| **Total Sum** | 3518.5 ms | 3349.0 ms | `1.004×` | `0.962×` | **`1.051×`** | `97 / 1262 / 188` | `0.991×` | `0.994×` | **`1.013×`** | `109 / 1279 / 195` |

---

## 4. Per-Layer Breakdown Across All 21 GLM-5.1 Layers (`L0 → L77`)

### FP8 (`126 / 126` SHA-256 bit-exact, `117 / 126` wins, Geomean `1.101×`)

![FlashTopK PR #9 4-Way Per-Layer GLM-5.1 FP8](results/b200_pr9_4way/figures/pr9_4way_all_layers_glm51_fp8.png)

### BF16 (`126 / 126` SHA-256 bit-exact, `85 / 126` wins, Geomean `1.014×`)

![FlashTopK PR #9 4-Way Per-Layer GLM-5.1 BF16](results/b200_pr9_4way/figures/pr9_4way_all_layers_glm51_bf16.png)

### Architectural Insight Across Depth (`L0 → L77`)
- **`L0`, `L4`, `L38`, `L42` (Hard-to-Prune Layers)**: Using $\mathrm{ReLU}(x) = \frac{1}{2}x + \frac{1}{2}|x|$ to fold the linear half of omitted positive heads exactly into `q_lin` and projecting the absolute half onto **two orthogonal kept anchors** (allowing negative correlations $|\alpha|, |\beta|$) shrinks the pruning allowance dramatically on dense/correlated layers, delivering **`1.32×–1.39×`** on `L0` and `L4` from `192K` through `1M` and converting `256K–768K` to **21/21 `16col`** across the full model depth.

---

## Pre-Merge Code Review Checklist (`512d700`)

`512d700` is clean, pure-source (7 files, `+328 / -218`), and resolves every major architectural issue from earlier iterations. Before merging into `main`, address the following items:

1. **[Blocker] `nvidia-cutlass-dsl==4.5.2` Compatibility (`flashtopk/kernels/scan_sm100.py:164, 409`)**
   - Running `pytest` under the repository's pinned `nvidia-cutlass-dsl==4.5.2` fails **120 / 126** GPU tests with:
     `AttributeError: module 'cutlass._mlir.dialects.nvvm' has no attribute 'ReductionKind'. Did you mean: 'ReductionOp'?`
   - **Fix**: Replace the private `nvvm.redux_sync(..., nvvm.ReductionKind.*)` helper `reduce_bound` with the public `cute.arch.warp_redux_sync(value, "min" / "max")` already used in `flashtopk/kernels/prune_sm100.py:310-314` (compatible with both `4.5.2` and `4.8.0`).
2. **[Bug — Non-Blocking Performance] `interior` Fast Path Silently Disabled in `ScanSm100` (`flashtopk/kernels/scan_sm100.py:422-423`)**
   - Lanes `8..31` (outside `next_n = 8`) have `nonempty = False`, so `select_i32(nonempty, s, seq_len_kv)` feeds `seq_len_kv` into `MAX` (`cover_lo == seq_len_kv`) and `select_i32(nonempty, e, 0)` feeds `0` into `MIN` (`cover_hi == 0`), forcing `interior = False` on every tile.
   - **Fix**: Guard out-of-tile lanes with neutral values matching `prune_sm100.py:313-314`:
     ```python
     in_tile = lane < next_n
     cover_lo = cute.arch.warp_redux_sync(select_i32(in_tile, select_i32(nonempty, s, seq_len_kv), 0), "max")
     cover_hi = cute.arch.warp_redux_sync(select_i32(in_tile, select_i32(nonempty, e, 0), seq_len_kv), "min")
     ```
3. **[Minor Observations]**
   - `PruneSm100` FP8 24-col compiles with `STACK:8` (`REG:168`); all other 9 cubins are `STACK:0`.
   - `GATE_SLACK=1.80` eliminates the `v2` recovery avalanche across Full-Prefill and All-Layer suites, while causing one short 256K tail chunk (`glm24_256k_3276`) to trigger `per_row` recovery (`0.724×` FP8 / `0.840×` BF16). Evaluate whether `1.85–1.90` avoids that single-chunk dip while keeping the throughput gain.
