# FlashTopK PR #9 Full B200 (SM100) Benchmark & Code-Audit Report

Complete 5-way evaluation of [Tencent-Hunyuan/FlashTopK#9](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9) across **464 workloads** (232 FP8 + 232 BF16), tracking performance, bit-exactness, compatibility, recovery behavior, and register usage across all five revisions:

| Label | Revision | Key Changes |
|---|---|---|
| **`main`** | [`a5c9a27`](https://github.com/Tencent-Hunyuan/FlashTopK/commit/a5c9a27) | Baseline `1.000×` (merged PR #6 SM100/SM103 optimizations) |
| **`PR #9 v1`** | `d0eaa81` | Residual Gram bound in `plan.py`; `ScanSm100` math refactor (regressed BF16 Scan) |
| **`PR #9 v2`** | `db6571e` | Reverted `ScanSm100`; Blackwell TMA `gather4` (`cutlass >= 4.8`), conditional CUDA Graph (`recovery_mode.cubin`), `FINISH` FP8 planner, `GATE_SLACK=1.45` + `SHARED_MIN_SAMPLES=4096`, cost-table 24-col disable |
| **`PR #9 v3`** | `512d700` | Pure-source rewrite (7 files, zero binaries, zero SKU hardcodes): 2-anchor orthogonal residual projection + exact linear/abs split bound, 4-lane coalesced 64B `cp.async` FP8 refine gather + SMEM mask/tile-block cache, unified UMMA + `packed_clamp` `ScanSm100`, SWAR 16-bit `Select`, `GATE_SLACK=1.80` (broke `cutlass 4.5.2` via `nvvm.ReductionKind`; `PruneSm100` 24-col `STACK:8`; `ScanSm100` `interior` disabled) |
| **`PR #9 v4` (latest)** | [`4f18667`](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9/commits/4f18667e18d54500fe0b6f761de299991eddd249) | Fixed `cutlass 4.5.2` compatibility (`cute.arch.warp_redux_sync` + `make_warp_uniform`), restored `ScanSm100` `in_tile` `interior` guard, eliminated `PruneSm100` FP8 24-col `STACK:8` spill → **10/10 SM100 cubins `STACK:0`** and **125/125 GPU `pytest` passed on `4.5.2`** |

---

## Executive Summary

- **Bit-Exactness**: **464 / 464 workloads 100% SHA-256 bit-exact** (`main == v1 == v2 == v3 == v4`, and eager == CUDA Graph on all 32 graph workloads).
- **Dual-Version Compatibility (`cutlass 4.5.2` & `4.8.0`)**:
  - `pytest` GPU suite under pinned `nvidia-cutlass-dsl==4.5.2`: **125 / 125 passed, 0 failed** (fixed `v3`'s `nvvm.ReductionKind` failure).
  - `cuobjdump -res-usage` under `4.8.0`: **10 / 10 SM100 cubins `STACK:0, LOCAL:0`** (zero register spills).
- **Overall Speedup (All 464 Workloads Geomean)**:
  - `main (a5c9a27)`: `1.000×`
  - `v1 (d0eaa81)`: `1.011×` (+1.1%)
  - `v2 (db6571e)`: `1.021×` (+2.1%)
  - `v3 (512d700)`: `1.044×` (+4.4%)
  - **`v4 (4f18667)`: `1.040×` (+4.0%, 362 / 464 wins)**
- **FP8 (232 Workloads)**: `v1 1.030×` → `v2 1.038×` → `v3 1.078×` → **`v4 1.072×` (+7.2%, 215 / 232 wins = 93% win rate)**, with **16 / 16 straight wins** on CUDA Graph FP8 (`1.066×`) and **30 / 30 straight wins** on Full-Prefill FP8 (`1.052×`).
- **BF16 (232 Workloads)**: `v1 0.992×` → `v2 1.005×` → `v3 1.012×` → **`v4 1.010×` (+1.0%, 147 / 232 wins)**, with **15 / 16 wins** on CUDA Graph BF16 (`1.022×`, up from `v3`'s `1.007×`).
- **One Minor Code-Audit Bug Left in `4f18667`**: `flashtopk/kernels/prune_sm100.py:1159` still checks `Uint32(kv_idx - sWin[(r, 0)]) < Uint32(sWin[(r, 1)])` after `_load_windows` reverted `sWin[(tidx, 1)]` back to `e` instead of `max(e - s, 0)` (see [Pre-Merge Checklist](#pre-merge-code-review-checklist-4f18667)).

| Suite | Workloads | FP8 `v1` | FP8 `v2` | FP8 `v3` | **FP8 `v4 (4f18)`** | BF16 `v1` | BF16 `v2` | BF16 `v3` | **BF16 `v4 (4f18)`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CUDA Graph (16 shapes)** | 16 / dtype | `1.019×` | `1.001×` | `1.045×` | **`1.066×`** (**16/16**) | `0.982×` | `1.010×` | `1.007×` | **`1.022×`** (**15/16**) |
| **Full-Prefill (128K–1M)** | 30 / dtype | `1.024×` | `1.022×` | `1.061×` | **`1.052×`** (**30/30**) | `0.978×` | `0.988×` | `1.012×` | **`1.005×`** (22/30) |
| **All 21 GLM-5.1 Layers (`L0..L77`)** | 126 / dtype | `1.042×` | `1.076×` | `1.101×` | **`1.093×`** (115/126) | `1.002×` | `1.015×` | `1.014×` | **`1.009×`** (72/126) |
| **All 10 Init Layers (`L0..L72`)** | 60 / dtype | `1.010×` | `0.980×` | `1.047×` | **`1.039×`** (54/60) | `0.979×` | `0.989×` | `1.010×` | **`1.012×`** (38/60) |
| **All 232 per dtype (Geomean)** | 232 / dtype | `1.030×` | `1.038×` | `1.078×` | **`1.072×`** (**215/232**) | `0.992×` | `1.005×` | `1.012×` | **`1.010×`** (147/232) |
| **ALL 464 Workloads (Geomean)** | **464** | `1.011×` | `1.021×` | `1.044×` | **`1.040×`** (**362/464**) | — | — | — | — |

---

## Test Environment, Methodology & Cubin Verification

- **Hardware**: NVIDIA B200 (SM100, `sm_100a`), single dedicated GPU.
- **Software**: CUDA Driver 13.3, PyTorch `2.14.1+cu130`, `nvidia-cutlass-dsl==4.8.0` (used for the 5-way benchmark so `v2` and `v3` can be measured side by side; `v4` additionally passed **125 / 125** GPU `pytest` tests under repo-pinned `nvidia-cutlass-dsl==4.5.2`).
- **Timing Protocol**:
  - **CUDA Graph (32 shapes)**: True same-session rotating 5-way (`main`, `v1`, `v2`, `v3`, `v4`), median of 10 graph replays after 3 warmup replays, plus eager-vs-graph SHA-256 verification.
  - **Full-Prefill (60 calls) & All-Layer (372 calls)**: Each commit paired against its own same-session `main` (rotating worker order, median of 3 timed runs after 1 warmup). Cross-session `main` drift stayed within `0.993×–1.007×`.
- **Cubin Resource Audit (`cuobjdump -res-usage` on `4f18667`, CUTLASS DSL 4.8.0)**:
  - **10 / 10 cubins `STACK:0, LOCAL:0`**: `ScanSm100` (FP8 & BF16: `REG:128`), `RefineSm100` (FP8 & BF16: `REG:128`), `PruneSm100` (BF16 16-col & 24-col, FP8 16-col & 24-col: `REG:168`), `SeedPrep` (`REG:32`), `Select` (`REG:64`).

---

## 1. CUDA Graph (16 Shapes × FP8 & BF16, True 5-Way)

![FlashTopK PR #9 5-Way B200 CUDA Graph](results/b200_pr9_5way/figures/pr9_5way_b200_cuda_graph.png)

### Key Takeaways
- **`v4 (4f18667)` Wins Every Single FP8 CUDA Graph Shape (16 / 16)** and **15 / 16 BF16 Shapes**:
  - Restoring `make_warp_uniform` on `warp_redux_sync` and `in_tile` interior coverage in `ScanSm100` completely cleared `v3`'s `glm24_256k_3276` dip (FP8: `0.717× → 1.081×`; BF16: `0.848× → 1.014×`) and lifted `glm24_1m_f64k` BF16 from `0.963× → 1.022×`.
  - Overall CUDA Graph Geomean jumped to **`1.066×` (FP8)** and **`1.022×` (BF16)** — the best of all five revisions on both precisions.

### Full 16-Shape CUDA Graph Table (Median of 10 Graph Replays)

| Shape | FP8 Mode (`main→v4`) | FP8 `main` | FP8 `v1` | FP8 `v2` | FP8 `v3` | **FP8 `v4`** | BF16 `main` | BF16 `v1` | BF16 `v2` | BF16 `v3` | **BF16 `v4`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `synth_8k_4k` | `scan` | 0.240 ms | 1.001× | 1.000× | 1.027× | **1.030×** | 0.283 ms | 1.002× | 1.003× | 1.035× | **1.038×** |
| `glm24_32k_4k` | `scan` | 0.677 ms | 1.008× | 1.000× | 1.045× | **1.043×** | 0.855 ms | 0.944× | 0.983× | 1.020× | **1.020×** |
| `glm48_32k_4k` | `scan` | 0.694 ms | 1.014× | 0.988× | 1.056× | **1.054×** | 0.863 ms | 0.931× | 0.979× | 1.019× | **1.019×** |
| `glm24_256k_16` | `scan` | 0.068 ms | 0.987× | 1.040× | 1.041× | **1.045×** | 0.073 ms | 0.932× | 1.020× | 1.012× | **1.022×** |
| `glm24_256k_64` | `scan` | 0.128 ms | 0.994× | 1.038× | 0.939× | **1.034×** | 0.140 ms | 0.892× | 1.016× | 1.022× | **1.015×** |
| `glm24_256k_256` | `scan` | 0.334 ms | 0.998× | 1.081× | 1.039× | **1.044×** | 0.398 ms | 0.918× | 1.034× | 1.023× | **1.018×** |
| `glm24_1m_f64k` | `scan` | 10.920 ms | 1.051× | 1.072× | 1.045× | **1.046×** | 14.458 ms | 0.936× | 0.985× | 0.963× | **1.022×** |
| `glm24_128k_4k` | `16col` | 1.698 ms | 1.048× | 1.214× | 1.159× | **1.150×** | 2.352 ms | 1.011× | 1.063× | 1.031× | **1.030×** |
| `glm24_256k_3276` | `16col` | 2.147 ms | 1.040× | 1.182× | 0.717× | **1.081×** | 3.206 ms | 1.008× | 0.961× | 0.848× | **1.014×** |
| `glm24_256k_8k` | `16col` | 4.893 ms | 1.039× | 1.071× | 1.071× | **1.057×** | 7.497 ms | 1.012× | 1.000× | 1.005× | **1.005×** |
| `glm24_512k_4k` | `16col` | 5.145 ms | 1.041× | 1.054× | 1.074× | **1.066×** | 8.042 ms | 1.006× | 0.983× | 0.995× | **1.015×** |
| `glm24_1m_4k` | `24col` | 13.095 ms | 1.013× | 0.829× | 1.025× | **1.036×** | 20.719 ms | 1.054× | 1.038× | 1.048× | **0.984×** |
| `glm24_1m_16k` | `24col→16col` | 54.883 ms | 1.027× | 0.874× | 1.148× | **1.140×** | 84.414 ms | 1.017× | 1.035× | 1.001× | **1.022×** |
| `glm24_1m_l64k` | `24col→16col` | 217.059 ms | 1.006× | 0.870× | 1.186× | **1.188×** | 328.614 ms | 1.003× | 0.997× | 1.006× | **1.006×** |
| `init_1m_4k` | `24col` | 14.840 ms | 1.027× | 0.892× | 1.135× | **1.021×** | 22.617 ms | 1.035× | 1.007× | 1.035× | **1.089×** |
| `rand_1m_4k` | `24col` | 15.934 ms | 1.006× | 0.906× | 1.104× | **1.040×** | 24.948 ms | 1.029× | 1.067× | 1.071× | **1.032×** |
| **Geomean (All 16)** | — | — | **1.019×** | **1.001×** | **1.045×** | **1.066×** | — | **0.982×** | **1.010×** | **1.007×** | **1.022×** |

---

## 2. Full-Prefill Sweep (60 Calls, `128K–1M`, Trained / Untrained / Random)

![FlashTopK PR #9 5-Way B200 Full Prefill](results/b200_pr9_5way/figures/pr9_5way_b200_full_prefill.png)

| Subset | Calls | FP8 `v1` | FP8 `v2` | FP8 `v3` | **FP8 `v4`** (`min–max`) | BF16 `v1` | BF16 `v2` | BF16 `v3` | **BF16 `v4`** (`min–max`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Trained GLM-5.1 (`L24/L48`)** | 12 | `1.041×` | `1.081×` | `1.085×` | **`1.075×`** (`1.016–1.184×`) | `0.988×` | `1.003×` | `1.026×` | **`1.009×`** (`0.978–1.059×`) |
| **Untrained Init (`L24/L48`)** | 12 | `1.014×` | `0.985×` | `1.043×` | **`1.033×`** (`1.013–1.063×`) | `0.973×` | `0.979×` | `1.002×` | **`1.001×`** (`0.958–1.010×`) |
| **Random** | 6 | `1.011×` | `0.983×` | `1.049×` | **`1.045×`** (`1.032–1.059×`) | `0.967×` | `0.978×` | `1.002×` | **`1.005×`** (`0.975–1.021×`) |
| **All 30 Full-Prefill** | **30** | `1.024×` | `1.022×` | `1.061×` | **`1.052×`** (**30/30**) | `0.978×` | `0.988×` | `1.012×` | **`1.005×`** (22/30) |

---

## 3. All-Layers Whole-Model Summary (372 Calls: 21 GLM-5.1 + 10 Init Layers)

![FlashTopK PR #9 5-Way Whole-Model Summary](results/b200_pr9_5way/figures/pr9_5way_all_layers_whole_model.png)

### Trained GLM-5.1 — All 21 Layers (`L0..L77`, Last 32K Query Chunk)

| SeqLen | FP8 `main` Sum | FP8 `v4` Sum | FP8 `v1` | FP8 `v2` | FP8 `v3` | **FP8 `v4`** (`min–max`) | BF16 `v1` | BF16 `v2` | BF16 `v3` | **BF16 `v4`** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 283.1 ms | 252.6 ms | `1.058×` | `1.163×` | `1.133×` | **`1.121×`** (`0.99–1.30×`) | `0.989×` | `1.020×` | `1.017×` | **`1.014×`** |
| **192K** | 377.6 ms | 325.2 ms | `1.054×` | `1.164×` | `1.159×` | **`1.161×`** (`1.10–1.38×`) | `0.985×` | `1.029×` | `1.032×` | **`1.020×`** |
| **256K** | 479.9 ms | 438.4 ms | `1.049×` | `1.074×` | `1.108×` | **`1.095×`** (`1.03–1.31×`) | `1.023×` | `1.033×` | `1.000×` | **`1.008×`** |
| **512K** | 851.6 ms | 801.1 ms | `1.027×` | `1.022×` | `1.082×` | **`1.063×`** (`0.92–1.26×`) | `1.000×` | `1.009×` | `1.016×` | **`1.006×`** |
| **768K** | 1325.6 ms | 1225.8 ms | `1.034×` | `1.009×` | `1.079×` | **`1.081×`** (`0.99–1.37×`) | `1.010×` | `1.011×` | `1.015×` | **`0.999×`** |
| **1M** | 1683.0 ms | 1592.1 ms | `1.029×` | `1.008×` | `1.072×` | **`1.057×`** (`0.96–1.42×`) | `0.999×` | `0.989×` | `1.006×` | **`1.008×`** |
| **Total Sum** | 5000.8 ms | 4635.1 ms | `1.035×` | `1.035×` | `1.089×` | **`1.079×`** | `1.003×` | `1.007×` | `1.012×` | **`1.006×`** |

### Untrained Init — All 10 Layers (`L0..L72`, Last 32K Query Chunk)

| SeqLen | FP8 `main` Sum | FP8 `v4` Sum | FP8 `v1` | FP8 `v2` | FP8 `v3` | **FP8 `v4`** | BF16 `v1` | BF16 `v2` | BF16 `v3` | **BF16 `v4`** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 152.7 ms | 145.7 ms | `1.020×` | `1.002×` | `1.063×` | **`1.048×`** | `0.952×` | `0.997×` | `0.999×` | **`1.019×`** |
| **192K** | 235.0 ms | 225.9 ms | `1.032×` | `1.022×` | `1.019×` | **`1.041×`** | `0.961×` | `0.982×` | `1.007×` | **`0.997×`** |
| **256K** | 323.5 ms | 311.8 ms | `1.007×` | `0.974×` | `1.044×` | **`1.037×`** | `0.976×` | `0.960×` | `1.006×` | **`1.018×`** |
| **512K** | 648.2 ms | 630.0 ms | `1.004×` | `0.993×` | `1.043×` | **`1.029×`** | `0.984×` | `0.999×` | `1.013×` | **`1.005×`** |
| **768K** | 933.0 ms | 905.6 ms | `1.003×` | `0.963×` | `1.051×` | **`1.030×`** | `1.002×` | `0.994×` | `1.014×` | **`1.020×`** |
| **1M** | 1211.4 ms | 1153.6 ms | `0.997×` | `0.928×` | `1.061×` | **`1.050×`** | `1.000×` | `1.003×` | `1.015×` | **`1.010×`** |
| **Total Sum** | 3503.8 ms | 3372.7 ms | `1.004×` | `0.962×` | `1.051×` | **`1.039×`** | `0.991×` | `0.994×` | `1.013×` | **`1.012×`** |

---

## 4. Per-Layer Breakdown Across All 21 GLM-5.1 Layers (`L0 → L77`)

### FP8 (`126 / 126` SHA-256 bit-exact, `115 / 126` wins, Geomean `1.093×`, max `1.421×` on `1M/L4`)

![FlashTopK PR #9 5-Way Per-Layer GLM-5.1 FP8](results/b200_pr9_5way/figures/pr9_5way_all_layers_glm51_fp8.png)

### BF16 (`126 / 126` SHA-256 bit-exact, `72 / 126` wins, Geomean `1.009×`)

![FlashTopK PR #9 5-Way Per-Layer GLM-5.1 BF16](results/b200_pr9_5way/figures/pr9_5way_all_layers_glm51_bf16.png)

---

## Pre-Merge Code Review Checklist (`4f18667`)

`4f18667` resolved **all three** issues raised on `512d700` (100% `cutlass 4.5.2` + `4.8.x` compatibility, `10/10` SM100 cubins `STACK:0`, and `ScanSm100` `in_tile` interior fast path restored — turning CUDA Graph FP8 to `16/16` wins and BF16 to `15/16` wins!).

One remaining 1-line partial-revert bug was caught in the `512d700 → 4f18667` diff:

1. **[Minor Bug — Partial Revert] `flashtopk/kernels/prune_sm100.py:1159`**
   - In `_load_windows` (`prune_sm100.py:830`), `4f18667` reverted `sWin[(tidx, 1)]` from `max(e - s, 0)` back to `e`, and updated `_eval_pair` (`lines 816–817`) accordingly.
   - However, `_run_math_24` at **`prune_sm100.py:1159`** still computes:
     ```python
     in_win = interior | (cutlass.Uint32(kv_idx - sWin[(r, 0)]) < cutlass.Uint32(sWin[(r, 1)]))
     ```
   - For packed sequences / non-zero `ks` (`s > 0`), `kv_idx ∈ [e, s + e)` satisfies `kv_idx - s < e` and is falsely marked in-window in the prune mask (correctness is preserved because `RefineSm100` re-checks exact windows, so it only wastes Refine compute on packed 24-col calls).
   - **1-Line Fix**: revert line 1159 to match lines 816–817:
     ```python
     in_win = interior | ((kv_idx >= sWin[(r, 0)]) & (kv_idx < sWin[(r, 1)]))
     ```
   - Once that 1-line fix is applied, **PR #9 is ready to merge**.


---

## Addendum: Verification of `4f18667` + `prune_sm100.py:1159` 1-Line Fix (`v4_fix1159`)

Applied the 1-line fix in `flashtopk/kernels/prune_sm100.py:1159` (`in_win = interior | ((kv_idx >= sWin[(r, 0)]) & (kv_idx < sWin[(r, 1)]))`) on top of `4f18667` and verified both **packed BF16 sequences (`ks > 0`)** and the **full 464-workload suite** on B200 (SM100):

- **Dual-version `pytest` (`nvidia-cutlass-dsl==4.5.2`)**: **125 / 125 GPU tests passed**.
- **Cubin audit (`cuobjdump -res-usage`, `cutlass 4.8.0`)**: **10 / 10 SM100 cubins `STACK:0, LOCAL:0`** (`PruneSm100` BF16 24-col stays `REG:168, STACK:0`).
- **Bit-Exactness**: **470 / 470 workloads 100% SHA-256 bit-exact** (6 packed BF16 + 464 full-suite workloads).

### Packed BF16 Sequences (`ks > 0`, 1M KV Packed as `2×512K`, `4×256K`, `8×128K`)

Every packed sequence confirms false-positive survivor mask bits in `4f18667` that disappear after the 1-line fix, speeding up adaptive latency across **6 / 6** packed cases (`+2.4%` Geomean over `4f18667`, up to `+7.3%` adaptive and `+9.6%` direct 24-col prune+refine):

| Packed Workload (`rows=8192, nk=1M, BF16`) | False-Positive Mask Bits Removed (`v4 − fix`) | 24-col Prune+Refine (`main / v4 / fix`) | Adaptive End-to-End (`main / v4 / fix`) | `fix / v4` |
|---|---:|---:|---:|---:|
| `glm24_1m_pack4x256k_r8k` (`24col`) | **−42,586** | `8.96 / 9.14 / 9.03 ms` | `10.16 / 9.98 / 9.95 ms` | **`1.003×`** |
| `glm24_1m_pack8x128k_r8k` (`24col`) | **−52,865** | `4.86 / 4.86 / 4.85 ms` | `5.90 / 5.85 / 5.80 ms` | **`1.008×`** |
| `glm24_1m_pack2x512k_r8k` (`24col`) | **−11** | `18.71 / 19.06 / 20.49 ms` | `19.55 / 22.11 / 20.60 ms` | **`1.073×`** |
| `init24_1m_pack4x256k_r8k` (`scan`) | **−9,626** | `13.53 / 13.22 / 13.21 ms` | `11.91 / 12.46 / 11.93 ms` | **`1.044×`** |
| `init24_1m_pack8x128k_r8k` (`scan`) | **−20,568** | `8.53 / 7.93 / 7.91 ms` | `6.14 / 6.38 / 6.37 ms` | **`1.002×`** |
| `init24_1m_pack2x512k_r8k` (`scan`) | **−3,629** | `24.06 / 24.87 / 22.70 ms` | `25.61 / 25.61 / 25.21 ms` | **`1.016×`** |
| **Geomean (6 Packed BF16)** | **6 / 6 reduced** | — | `v4: 0.971×` → **`fix: 0.994×`** | **`1.024×`** |

### Full 464-Workload Verification (`v4_fix1159` vs `main`, 464 / 464 SHA-256 Exact)

| Suite | Calls | FP8 `v4_fix1159` | BF16 `v4_fix1159` |
|---|---:|---:|---:|
| **CUDA Graph (16 shapes)** | 16 / dtype | **`1.068×`** (16/16 wins, min `1.021×`) | **`1.021×`** (12/16 wins, min `0.989×`) |
| **Full-Prefill (128K–1M)** | 30 / dtype | **`1.055×`** (30/30 wins, min `1.019×`) | **`1.009×`** (21/30 wins) |
| **All 21 GLM-5.1 Layers (`L0..L77`)** | 126 / dtype | **`1.097×`** (116/126 wins, max `1.411×`) | **`1.011×`** (77/126 wins) |
| **All 10 Init Layers (`L0..L72`)** | 60 / dtype | **`1.043×`** (57/60 wins) | **`1.007×`** (36/60 wins) |
| **All 232 per dtype / ALL 464** | 232 / 464 | **`1.076×`** (219/232) | **`1.010×`** (146/232) · **ALL 464: `1.042×`** (365/464) |
