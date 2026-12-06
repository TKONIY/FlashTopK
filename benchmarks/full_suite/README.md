# FlashTopK Full SM100 Benchmark Suite (CUDA Graph + Full-Prefill + All-Layers)

Reusable rotating N-way benchmark harness, plotting scripts, raw results, and figures covering **464 workloads** (232 FP8 + 232 BF16) with **100% SHA-256 bit-exactness verification** across every run.

## Directory Layout

- **[`REPORT.md`](REPORT.md)**: Complete 4-way B200 (SM100) experiment report, full per-shape/per-layer tables, all 5 embedded figures, root-cause evolution analysis (`main` → `d0eaa81` → `db6571e` → `512d700`), cubin audit, and pre-merge code review checklist.
- [`run_suite.py`](run_suite.py): Parameterized rotating N-way benchmark runner supporting all 8 suites (`graph_{fp8,bf16}`, `full_{fp8,bf16}`, `stage2_{fp8,bf16}`, `init_{fp8,bf16}`) with isolated worker subprocesses and per-call SHA-256 verification.
- [`plot_suite.py`](plot_suite.py): Regenerates all 5 4-way evolution figures directly from a results JSON directory.
- [`results/b200_pr9_4way/`](results/b200_pr9_4way/): Sanitized raw JSON records (464 workloads) and generated figures comparing:
  - `main` (`a5c9a27`) — 1.00× baseline
  - `PR #9 v1` (`d0eaa81`) — 1st benchmarked commit on [Tencent-Hunyuan/FlashTopK#9](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9)
  - `PR #9 v2` (`db6571e`) — 2nd benchmarked commit on [Tencent-Hunyuan/FlashTopK#9](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9)
  - `PR #9 v3` (`512d700`) — latest commit on [Tencent-Hunyuan/FlashTopK#9](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9)

## Quick Start

### 1. Obtain Benchmark Inputs (`.pt`)

No `.pt` tensor files are committed to this repository (~311 GB on disk across all suites). Use the repository's existing [`reproduce/get_inputs.py`](../../reproduce/get_inputs.py) to fetch and build inputs:

1. **For `graph_{fp8,bf16}` and `full_{fp8,bf16}` (92 workloads — publicly downloadable):**
   ```bash
   # Download published 1M BF16 prefills (layers 24 & 48 for GLM-5.1 trained & untrained init, 36 GB)
   # from HuggingFace dataset YangshenDeng/flashtopk-reproduce-inputs, cut 128K..768K prefixes, and quantize FP8:
   python reproduce/get_inputs.py hf

   # Generate the random set (128K..1M, BF16 + FP8, seed 0):
   python reproduce/get_inputs.py random
   ```
   All outputs are written into `reproduce/inputs/full_{bf16,fp8}/`, ready to pass directly via `--data-root reproduce/inputs`. (For a smaller quick check with layer 24 only at 128K & 1M, pass `--quick`.)

2. **For `stage2_{fp8,bf16}` (21 GLM-5.1 layers `L0..L77`) and `init_{fp8,bf16}` (10 Init layers `L0..L72`):**
   - Coverage note: `stage2` samples **21 evenly spaced layers** across GLM-5.1's 78 layers (`0, 4, 8, 12, 15, 19, 23, 27, 31, 35, 38, 42, 46, 50, 54, 58, 62, 65, 69, 73, 77`), and `init` samples **10 evenly spaced layers** (`0, 8, 16, ..., 72`). Each file stores the **last 32K query chunk** (`rows = 32,768`) over full KV lengths `128K–1M`.
   - These multi-layer `.pt` dumps (~113 GB) are not yet published in the HuggingFace dataset. If `stage2_*` / `init_*` subdirectories are absent under `--data-root`, `run_suite.py` automatically skips them (`[SKIP]`) and still runs `graph_*` and `full_*`.
   - To regenerate multi-layer dumps locally from GLM-5.1 weights (or Megatron-LM random initialization), update `dump.layers` in [`reproduce/pins.toml`](../../reproduce/pins.toml) and run [`reproduce/dump_sglang.py`](../../reproduce/dump_sglang.py) (`glm51` / `init`), then slice the last 32,768 query rows into `stage2_{bf16,fp8}/` or `init_{bf16,fp8}/`.

### 2. Run the Benchmark Suite

```bash
python benchmarks/full_suite/run_suite.py \
  --data-root reproduce/inputs \
  --out-dir benchmarks/full_suite/results/my_run \
  --variant main=/path/to/flashtopk_main \
  --variant v1=/path/to/flashtopk_v1 \
  --variant v2=/path/to/flashtopk_v2 \
  --variant v3=/path/to/flashtopk_v3 \
  --suites graph_fp8 graph_bf16 full_fp8 full_bf16 stage2_fp8 stage2_bf16 init_fp8 init_bf16
```

### 3. Regenerate Figures

```bash
python benchmarks/full_suite/plot_suite.py \
  --results-dir benchmarks/full_suite/results/b200_pr9_4way \
  --out-dir benchmarks/full_suite/results/b200_pr9_4way/figures
```

---

## Reference Run: B200 (SM100) 4-Way Comparison (`a5c9a27` vs `d0eaa81` vs `db6571e` vs `512d700`)

- **Hardware & Runtime**: NVIDIA B200 (SM100), CUDA Driver 13.3, PyTorch 2.14.1+cu130, CUTLASS DSL 4.8.0.
- **Protocol**:
  - CUDA Graph suites (32 shapes): true same-session rotating 4-way (`main`, `v1`, `v2`, `v3`), median of 10 graph replays after 3 warmups (plus eager vs graph digest check).
  - Full-Prefill (60 calls) & All-Layer (372 calls) suites: each commit paired against its same-session `main` (`main` cross-session drift verified within `0.996×–1.005×`), median of 3 timed runs after 1 warmup.
- **Exactness**: **464 / 464 workloads 100% SHA-256 bit-exact** (`main == v1 == v2 == v3`).

### Overall Summary Table

| Suite | Calls | FP8 `v1 (d0ea)` | FP8 `v2 (db65)` | FP8 `v3 (512d)` | BF16 `v1 (d0ea)` | BF16 `v2 (db65)` | BF16 `v3 (512d)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CUDA Graph (16 shapes)** | 16 / dtype | `1.014×` | `1.007×` | **`1.051×`** | `0.966×` | `1.003×` | **`1.006×`** |
| **Full-Prefill (128K–1M, L24/L48 + Init + Rand)** | 30 / dtype | `1.024×` | `1.022×` | **`1.061×`** (30/30) | `0.978×` | `0.988×` | **`1.012×`** |
| **All 21 GLM-5.1 Layers (`L0..L77`, 32K chunk)** | 126 / dtype | `1.042×` | `1.076×` | **`1.101×`** (117/126) | `1.002×` | `1.015×` | `1.014×` |
| **All 10 Untrained Init Layers (`L0..L72`, 32K chunk)** | 60 / dtype | `1.010×` | `0.980×` | **`1.047×`** (57/60) | `0.979×` | `0.989×` | **`1.010×`** |
| **All 232 per dtype (Geomean)** | 232 / dtype | `1.030×` | `1.039×` | **`1.078×`** (218/232) | `0.991×` | `1.004×` | **`1.012×`** (160/232) |
| **ALL 464 Workloads (Geomean)** | 464 total | `1.010×` | `1.021×` | **`1.045×`** (378/464) | — | — | — |

#### Whole-Model Summed Speedup Across All 21 GLM-5.1 Layers (`stage2`, `rows=32K`)

| SeqLen | FP8 `v1` | FP8 `v2` | FP8 `v3 (512d)` | BF16 `v1` | BF16 `v2` | BF16 `v3 (512d)` |
|---:|---:|---:|---:|---:|---:|---:|
| **128K** | `1.058×` | **`1.163×`** | `1.133×` | `0.989×` | **`1.020×`** | `1.017×` |
| **192K** | `1.054×` | **`1.164×`** | `1.159×` | `0.985×` | `1.029×` | **`1.032×`** |
| **256K** | `1.049×` | `1.074×` | **`1.108×`** | `1.023×` | **`1.033×`** | `1.000×` |
| **512K** | `1.027×` | `1.022×` | **`1.082×`** | `1.000×` | `1.009×` | **`1.016×`** |
| **768K** | `1.034×` | `1.009×` | **`1.079×`** | `1.010×` | `1.011×` | **`1.015×`** |
| **1M** | `1.029×` | `1.008×` | **`1.072×`** | `0.999×` | `0.989×` | **`1.006×`** |
| **Total Sum** | `1.035×` | `1.035×` | **`1.089×`** | `1.003×` | `1.007×` | **`1.012×`** |

### Figures

#### 1. CUDA Graph (16 Shapes, FP8 & BF16, 4-Way)
![CUDA Graph 4-Way B200](results/b200_pr9_4way/figures/pr9_4way_b200_cuda_graph.png)

#### 2. Full-Prefill Sweep (60 Calls, 128K–1M, FP8 & BF16, 4-Way)
![Full-Prefill 4-Way B200](results/b200_pr9_4way/figures/pr9_4way_b200_full_prefill.png)

#### 3. All-Layers Whole-Model Summary (21 GLM-5.1 + 10 Init Layers, 4-Way)
![All-Layers Whole-Model Summary 4-Way](results/b200_pr9_4way/figures/pr9_4way_all_layers_whole_model.png)

#### 4. Per-Layer Breakdown — All 21 GLM-5.1 Layers (`L0..L77`, FP8, 4-Way)
![Per-Layer GLM-5.1 FP8 4-Way](results/b200_pr9_4way/figures/pr9_4way_all_layers_glm51_fp8.png)

#### 5. Per-Layer Breakdown — All 21 GLM-5.1 Layers (`L0..L77`, BF16, 4-Way)
![Per-Layer GLM-5.1 BF16 4-Way](results/b200_pr9_4way/figures/pr9_4way_all_layers_glm51_bf16.png)
