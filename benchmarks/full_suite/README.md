# FlashTopK Full SM100 Benchmark Suite (CUDA Graph + Full-Prefill + All-Layers)

Reusable rotating N-way benchmark harness, plotting scripts, raw results, and figures covering **464 workloads** (FP8 & BF16) with **100% SHA-256 bit-exactness verification** across every run.

## Directory Layout

- [`run_suite.py`](run_suite.py): Parameterized rotating N-way benchmark runner supporting all 8 suites (`graph_{fp8,bf16}`, `full_{fp8,bf16}`, `stage2_{fp8,bf16}`, `init_{fp8,bf16}`) with isolated worker subprocesses and per-call SHA-256 verification.
- [`plot_suite.py`](plot_suite.py): Regenerates all 5 figures directly from a results JSON directory.
- [`results/b200_pr9_3way/`](results/b200_pr9_3way/): Sanitized raw JSON records (464 workloads) and generated figures comparing:
  - `main` (`a5c9a27`) — 1.00× baseline
  - `PR #9 prev` (`d0eaa81`) — earlier commit on [Tencent-Hunyuan/FlashTopK#9](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9)
  - `PR #9 latest` (`db6571e`) — latest commit on [Tencent-Hunyuan/FlashTopK#9](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9)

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
  --variant prev=/path/to/flashtopk_prev \
  --variant latest=/path/to/flashtopk_latest \
  --suites graph_fp8 graph_bf16 full_fp8 full_bf16 stage2_fp8 stage2_bf16 init_fp8 init_bf16
```

Expected input layout under `--data-root`:

- `full_{fp8,bf16}/{glm51,init,rand}_{128k,192k,256k,512k,768k,1m}/call*.pt` (full causal prefills, 30 calls per dtype — created by `reproduce/get_inputs.py hf` + `random`)
- `stage2_{fp8,bf16}/glm51_{128k,256k_first192k,256k,512k,1m_first768k,1m}/final.call*.pt` (21 GLM-5.1 layers `L0..L77`, last 32K query chunk, 126 calls per dtype — optional, auto-skipped if missing)
- `init_{fp8,bf16}/init_{128k,192k,256k,512k,768k,1m}/final.call*.pt` (10 untrained Init layers `L0..L72`, last 32K query chunk, 60 calls per dtype — optional, auto-skipped if missing)

### 3. Regenerate Figures

```bash
python benchmarks/full_suite/plot_suite.py \
  --results-dir benchmarks/full_suite/results/b200_pr9_3way \
  --out-dir benchmarks/full_suite/results/b200_pr9_3way/figures
```

---

## Reference Run: B200 (SM100) 3-Way Comparison (`a5c9a27` vs `d0eaa81` vs `db6571e`)

- **Hardware & Runtime**: NVIDIA B200 (SM100), CUDA Driver 13.3, PyTorch 2.14.1+cu130, CUTLASS DSL 4.8.0 (required because `db6571e` uses `cpasync.CopyBulkTensor2DGather4G2SOp`, which is unavailable in `nvidia-cutlass-dsl==4.5.2`).
- **Protocol**: Same-session rotating 3-way execution order `(A,B,C) -> (B,C,A) -> (C,A,B)` on a dedicated GPU.
  - CUDA Graph suites: 3 warmup + median of 10 graph replays (plus eager vs graph digest check).
  - Full-Prefill & All-Layer suites: 1 warmup + median of 3 timed runs.
- **Exactness**: **464 / 464 workloads 100% SHA-256 bit-exact** (`main == prev == latest`).

### Summary Table

| Suite | Calls | FP8 `prev` Geomean | FP8 `latest` Geomean | BF16 `prev` Geomean | BF16 `latest` Geomean |
|---|---:|---:|---:|---:|---:|
| **CUDA Graph (16 shapes)** | 16 / dtype | `1.011×` (+1.1%) | `0.986×` (-1.4%) | `0.975×` (-2.5%) | **`1.007×` (+0.7%)** |
| **Full-Prefill (128K–1M, L24/L48 + Init + Rand)** | 30 / dtype | `1.024×` (+2.4%) | `1.022×` (+2.2%) | `0.978×` (-2.2%) | `0.988×` (-1.2%) |
| **All 21 GLM-5.1 Layers (`L0..L77`, 32K chunk)** | 126 / dtype | `1.042×` (+4.2%) | **`1.076×` (+7.6%)** | `1.002×` (+0.2%) | **`1.015×` (+1.5%)** |
| **All 10 Untrained Init Layers (`L0..L72`, 32K chunk)** | 60 / dtype | `1.010×` (+1.0%) | `0.980×` (-2.0%) | `0.979×` (-2.1%) | `0.989×` (-1.1%) |

#### Whole-Model Summed Latency Across All 21 GLM-5.1 Layers (`stage2`, `rows=32K`)

| SeqLen | FP8 `main` | FP8 `prev (d0eaa81)` | FP8 `latest (db6571e)` | BF16 `main` | BF16 `prev (d0eaa81)` | BF16 `latest (db6571e)` |
|---:|---:|---:|---:|---:|---:|---:|
| **128K** | 284.6 ms | 268.9 ms (`1.058×`) | **244.7 ms (`1.163×`)** | 398.7 ms | 403.2 ms (`0.989×`) | **390.8 ms (`1.020×`)** |
| **192K** | 378.0 ms | 358.5 ms (`1.054×`) | **324.8 ms (`1.164×`)** | 568.1 ms | 576.7 ms (`0.985×`) | **552.1 ms (`1.029×`)** |
| **256K** | 479.1 ms | 456.9 ms (`1.049×`) | **446.1 ms (`1.074×`)** | 775.7 ms | 758.2 ms (`1.023×`) | **750.8 ms (`1.033×`)** |
| **512K** | 850.7 ms | **828.5 ms (`1.027×`)** | 832.1 ms (`1.022×`) | 1426.3 ms | 1426.0 ms (`1.000×`) | **1413.5 ms (`1.009×`)** |
| **768K** | 1337.0 ms | **1292.8 ms (`1.034×`)** | 1324.8 ms (`1.009×`) | 2185.5 ms | 2163.2 ms (`1.010×`) | **2161.8 ms (`1.011×`)** |
| **1M** | 1690.0 ms | **1642.6 ms (`1.029×`)** | 1676.3 ms (`1.008×`) | 2812.2 ms | **2815.1 ms (`0.999×`)** | 2843.4 ms (`0.989×`) |
| **Total Sum** | 5019.4 ms | 4848.1 ms (`1.035×`) | 4848.7 ms (`1.035×`) | 8166.5 ms | 8142.4 ms (`1.003×`) | **8112.5 ms (`1.007×`)** |

### Figures

#### 1. CUDA Graph (16 Shapes, FP8 & BF16)
![CUDA Graph 3-Way B200](results/b200_pr9_3way/figures/pr9_3way_b200_cuda_graph.png)

#### 2. Full-Prefill Sweep (60 Calls, 128K–1M, FP8 & BF16)
![Full-Prefill 3-Way B200](results/b200_pr9_3way/figures/pr9_3way_b200_full_prefill.png)

#### 3. All-Layers Whole-Model Summary (21 GLM-5.1 + 10 Init Layers)
![All-Layers Whole-Model Summary](results/b200_pr9_3way/figures/pr9_all_layers_whole_model.png)

#### 4. Per-Layer Breakdown — All 21 GLM-5.1 Layers (`L0..L77`, FP8)
![Per-Layer GLM-5.1 FP8](results/b200_pr9_3way/figures/pr9_all_layers_glm51_fp8.png)

#### 5. Per-Layer Breakdown — All 21 GLM-5.1 Layers (`L0..L77`, BF16)
![Per-Layer GLM-5.1 BF16](results/b200_pr9_3way/figures/pr9_all_layers_glm51_bf16.png)
