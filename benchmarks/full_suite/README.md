# FlashTopK Full SM100 Benchmark Suite (CUDA Graph + Full-Prefill + All-Layers)

Reusable rotating N-way benchmark harness, plotting scripts, raw results, and figures covering **464 workloads** (232 FP8 + 232 BF16) with **100% SHA-256 bit-exactness verification** across every run.

## Directory Layout

- **[`REPORT.md`](REPORT.md)**: Complete 5-way B200 (SM100) experiment report, full per-shape/per-layer tables, all 5 embedded figures, evolution analysis (`main` → `d0eaa81` → `db6571e` → `512d700` → `4f18667`), cubin audit, and pre-merge code review checklist.
- [`run_suite.py`](run_suite.py): Parameterized rotating N-way benchmark runner supporting all 8 suites (`graph_{fp8,bf16}`, `full_{fp8,bf16}`, `stage2_{fp8,bf16}`, `init_{fp8,bf16}`) with isolated worker subprocesses and per-call SHA-256 verification.
- [`plot_suite.py`](plot_suite.py): Regenerates all 5 5-way evolution figures directly from a results JSON directory.
- [`results/b200_pr9_5way/`](results/b200_pr9_5way/): Sanitized raw JSON records (464 workloads) and generated figures comparing:
  - `main` (`a5c9a27`) — 1.00× baseline
  - `PR #9 v1` (`d0eaa81`) — 1st benchmarked commit on [Tencent-Hunyuan/FlashTopK#9](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9)
  - `PR #9 v2` (`db6571e`) — 2nd benchmarked commit on [Tencent-Hunyuan/FlashTopK#9](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9)
  - `PR #9 v3` (`512d700`) — 3rd benchmarked commit on [Tencent-Hunyuan/FlashTopK#9](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9)
  - `PR #9 v4` (`4f18667`) — latest commit on [Tencent-Hunyuan/FlashTopK#9](https://github.com/Tencent-Hunyuan/FlashTopK/pull/9)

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
  --variant v4=/path/to/flashtopk_v4 \
  --suites graph_fp8 graph_bf16 full_fp8 full_bf16 stage2_fp8 stage2_bf16 init_fp8 init_bf16
```

### 3. Regenerate Figures

```bash
python benchmarks/full_suite/plot_suite.py \
  --results-dir benchmarks/full_suite/results/b200_pr9_5way \
  --out-dir benchmarks/full_suite/results/b200_pr9_5way/figures
```

---

## Reference Run Summary (B200 SM100, 464 Workloads, 5-Way)

Full tables, per-layer breakdowns, cubin audit, and code review notes are in **[`REPORT.md`](REPORT.md)**.

| Suite | Calls | FP8 `v1` | FP8 `v2` | FP8 `v3` | **FP8 `v4 (4f18)`** | BF16 `v1` | BF16 `v2` | BF16 `v3` | **BF16 `v4 (4f18)`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CUDA Graph (16 shapes)** | 16 / dtype | `1.019×` | `1.001×` | `1.045×` | **`1.066×`** (16/16) | `0.982×` | `1.010×` | `1.007×` | **`1.022×`** (15/16) |
| **Full-Prefill (128K–1M)** | 30 / dtype | `1.024×` | `1.022×` | `1.061×` | **`1.052×`** (30/30) | `0.978×` | `0.988×` | `1.012×` | **`1.005×`** (22/30) |
| **All 21 GLM-5.1 Layers (`L0..L77`)** | 126 / dtype | `1.042×` | `1.076×` | `1.101×` | **`1.093×`** (115/126) | `1.002×` | `1.015×` | `1.014×` | **`1.009×`** (72/126) |
| **All 10 Init Layers (`L0..L72`)** | 60 / dtype | `1.010×` | `0.980×` | `1.047×` | **`1.039×`** (54/60) | `0.979×` | `0.989×` | `1.010×` | **`1.012×`** (38/60) |
| **All 232 per dtype (Geomean)** | 232 / dtype | `1.030×` | `1.038×` | `1.078×` | **`1.072×`** (215/232) | `0.992×` | `1.005×` | `1.012×` | **`1.010×`** (147/232) |
| **ALL 464 Workloads (Geomean)** | **464** | `1.011×` | `1.021×` | `1.044×` | **`1.040×`** (362/464) | — | — | — | — |

- **Exactness**: **464 / 464 SHA-256 bit-exact** (`main == v1 == v2 == v3 == v4`).
- **Compatibility**: **125 / 125** GPU `pytest` passed on `nvidia-cutlass-dsl==4.5.2`; **10 / 10** SM100 cubins `STACK:0`.
