#!/usr/bin/env python3
"""Generate publication-grade 5-way B200 performance charts comparing:
  - main (a5c9a27)       [1.00x baseline]
  - PR #9 v1 (d0eaa81)   [commit 1]
  - PR #9 v2 (db6571e)   [commit 2]
  - PR #9 v3 (512d700)   [commit 3]
  - PR #9 v4 (4f18667)   [latest commit]

Outputs:
  1. pr9_5way_b200_cuda_graph.png        : 16-shape CUDA Graph (FP8 top, BF16 bottom)
  2. pr9_5way_b200_full_prefill.png      : 60-call Full-Prefill 128K-1M (FP8 top, BF16 bottom)
  3. pr9_5way_all_layers_whole_model.png : 2x2 Whole-Model Summed Speedup (21 GLM-5.1 + 10 Init layers)
  4. pr9_5way_all_layers_glm51_fp8.png   : 3x2 Per-Layer Breakdown across all 21 GLM-5.1 layers (FP8)
  5. pr9_5way_all_layers_glm51_bf16.png  : 3x2 Per-Layer Breakdown across all 21 GLM-5.1 layers (BF16)
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np


LENGTHS = ["128k", "192k", "256k", "512k", "768k", "1m"]
LEN_LABELS = ["128K", "192K", "256K", "512K", "768K", "1M"]

# Colorblind-safe 5-commit progression palette
C_MAIN = "#CBD5E1"
C_MAIN_EDGE = "#94A3B8"
C_V1 = "#7EB0DF"        # Soft sky blue — PR #9 v1 (d0eaa81)
C_V1_EDGE = "#4E82B4"
C_V2 = "#E5954A"        # Warm amber — PR #9 v2 (db6571e)
C_V2_EDGE = "#B36723"
C_V3 = "#2A9D8F"        # Medium teal — PR #9 v3 (512d700)
C_V3_EDGE = "#1D7368"
C_V4 = "#1D3557"        # Deep navy/indigo — PR #9 v4 (4f18667, latest)
C_V4_EDGE = "#102038"

C_REG_TXT = "#B91C1C"
C_WIN_TXT = "#0F5132"
C_DARK = "#1E293B"
C_MUTED = "#475569"
C_GRID = "#E2E8F0"
C_SHADE_16 = "#F0FDF4"
C_SHADE_SCAN = "#F8FAFC"
TEXT_HALO = [pe.withStroke(linewidth=2.2, foreground="#FFFFFF")]


def gmean(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def fmt_ms(ms):
    if ms < 1.0:
        return f"{ms*1000:.0f}us"
    if ms < 10.0:
        return f"{ms:.2f}ms"
    if ms < 100.0:
        return f"{ms:.1f}ms"
    return f"{ms:.0f}ms"


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": C_DARK,
        "ytick.color": C_DARK,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def load_json(results_dir: Path, name: str):
    with open(results_dir / name) as f:
        return json.load(f)


def paired_speedups(r, ms_key):
    """Return (sp_v1, sp_v2, sp_v3, sp_v4, ref_main_ms) using each commit's same-session main."""
    mc = r["main"][ms_key]
    m1 = r["main_r1"][ms_key] if r.get("main_r1") else mc
    m2 = r["main_r2"][ms_key] if r.get("main_r2") else mc
    return (
        m1 / r["v1_d0eaa81"][ms_key],
        m1 / r["v2_db6571e"][ms_key],
        m2 / r["v3_512d700"][ms_key],
        mc / r["v4_4f18667"][ms_key],
        mc,
    )


def legend_handles():
    return [
        mpatches.Patch(facecolor=C_MAIN, edgecolor=C_MAIN_EDGE, label="main (a5c9a27) — 1.00x"),
        mpatches.Patch(facecolor=C_V1, edgecolor=C_V1_EDGE, label="PR #9 v1 (d0eaa81)"),
        mpatches.Patch(facecolor=C_V2, edgecolor=C_V2_EDGE, label="PR #9 v2 (db6571e)"),
        mpatches.Patch(facecolor=C_V3, edgecolor=C_V3_EDGE, label="PR #9 v3 (512d700)"),
        mpatches.Patch(facecolor=C_V4, edgecolor=C_V4_EDGE, label="PR #9 v4 (4f18667, latest)"),
    ]


# =============================================================================
# Chart 1: 16-shape 5-Way CUDA Graph (FP8 top, BF16 bottom)
# =============================================================================
def plot_cuda_graph(results_dir: Path, out_dir: Path):
    fp8_rows = {r["name"]: r for r in load_json(results_dir, "graph_fp8.json")}
    bf16_rows = {r["name"]: r for r in load_json(results_dir, "graph_bf16.json")}

    order = [
        ("synth_8k_4k",      "8K x 4K\n(synth)"),
        ("glm24_32k_4k",     "32K x 4K\n(L24)"),
        ("glm48_32k_4k",     "32K x 4K\n(L48)"),
        ("glm24_256k_16",    "256K x 16\n(L24)"),
        ("glm24_256k_64",    "256K x 64\n(L24)"),
        ("glm24_256k_256",   "256K x 256\n(L24)"),
        ("glm24_1m_f64k",    "1M f64K\n(L24)"),
        ("glm24_128k_4k",    "128K x 4K\n(L24)"),
        ("glm24_256k_3276",  "256K x 3276\n(L24)"),
        ("glm24_256k_8k",    "256K x 8K\n(L24)"),
        ("glm24_512k_4k",    "512K x 4K\n(L24)"),
        ("glm24_1m_4k",      "1M x 4K\n(L24)"),
        ("glm24_1m_16k",     "1M x 16K\n(L24)"),
        ("glm24_1m_l64k",    "1M l64K\n(L24)"),
        ("init_1m_4k",       "1M x 4K\n(init)"),
        ("rand_1m_4k",       "1M x 4K\n(rand)"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(21.5, 11.0), gridspec_kw={"hspace": 0.42})
    panels = [
        (axes[0], fp8_rows, "FP8 — CUDA Graph (16 Shapes, B200 SM100, True Same-Session 5-Way)", True),
        (axes[1], bf16_rows, "BF16 — CUDA Graph (16 Shapes, B200 SM100, True Same-Session 5-Way)", False),
    ]

    w = 0.162
    n_shapes = len(order)
    x_shapes = np.arange(n_shapes, dtype=float)
    offsets = np.zeros(n_shapes)
    offsets[7:11] += 0.42
    offsets[11:16] += 0.84
    x_shapes = x_shapes + offsets
    x_gm = x_shapes[-1] + 1.48
    x_all = np.append(x_shapes, x_gm)

    for ax, data_map, panel_title, is_fp8 in panels:
        m_vals, v1_vals, v2_vals, v3_vals, v4_vals, xlabels = [], [], [], [], [], []
        modes_m, modes_v4 = [], []
        for key, short in order:
            r = data_map[key]
            s1, s2, s3, s4, mm = paired_speedups(r, "graph_ms")
            m_vals.append(1.0); v1_vals.append(s1); v2_vals.append(s2); v3_vals.append(s3); v4_vals.append(s4)
            modes_m.append(r["main"]["mode"])
            modes_v4.append(r["v4_4f18667"]["mode"])
            xlabels.append(f"{short}\n[{fmt_ms(mm)}]")

        gm1, gm2, gm3, gm4 = gmean(v1_vals), gmean(v2_vals), gmean(v3_vals), gmean(v4_vals)
        m_all = m_vals + [1.0]
        v1_all, v2_all, v3_all, v4_all = v1_vals + [gm1], v2_vals + [gm2], v3_vals + [gm3], v4_vals + [gm4]
        xlabels.append("Geomean\n(16 shapes)")

        ax.axvspan(x_shapes[0] - 0.56, x_shapes[6] + 0.56, color=C_SHADE_SCAN, zorder=0)
        ax.axvspan(x_shapes[7] - 0.53, x_shapes[10] + 0.53, color=C_SHADE_16, zorder=0)
        ax.axvspan(x_shapes[11] - 0.53, x_shapes[15] + 0.53, color="#F0F9FF" if is_fp8 else "#F8FAFC", zorder=0)
        ax.axvspan(x_gm - 0.60, x_gm + 0.60, color="#EFF6FF", zorder=0)

        for div_x in [(x_shapes[6] + x_shapes[7]) / 2, (x_shapes[10] + x_shapes[11]) / 2, (x_shapes[15] + x_gm) / 2]:
            ax.axvline(div_x, color="#CBD5E1", lw=1.0, ls=":", zorder=1)

        ax.yaxis.grid(True, color=C_GRID, lw=0.8, zorder=1)
        ax.set_axisbelow(True)
        ax.axhline(1.0, color="#475569", lw=1.25, ls="--", zorder=2)

        ax.bar(x_all - 2 * w, m_all,  width=w, color=C_MAIN, edgecolor=C_MAIN_EDGE, lw=0.55, zorder=3)
        ax.bar(x_all - 1 * w, v1_all, width=w, color=C_V1,   edgecolor=C_V1_EDGE,   lw=0.55, zorder=3)
        ax.bar(x_all + 0 * w, v2_all, width=w, color=C_V2,   edgecolor=C_V2_EDGE,   lw=0.55, zorder=3)
        ax.bar(x_all + 1 * w, v3_all, width=w, color=C_V3,   edgecolor=C_V3_EDGE,   lw=0.55, zorder=3)
        ax.bar(x_all + 2 * w, v4_all, width=w, color=C_V4,   edgecolor=C_V4_EDGE,   lw=0.55, zorder=3)

        y_lo = 0.65 if is_fp8 else 0.78
        y_hi = 1.33 if is_fp8 else 1.18
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(x_shapes[0] - 0.66, x_gm + 0.70)
        span = y_hi - y_lo

        for i in range(len(x_all)):
            s1, s2, s3, s4 = v1_all[i], v2_all[i], v3_all[i], v4_all[i]
            is_gm = (i == len(x_all) - 1)
            if is_gm:
                for xoff, sv, col in [
                    (-1 * w, s1, "#1E40AF"),
                    ( 0 * w, s2, "#9A3412"),
                    ( 1 * w, s3, "#0F766E"),
                    ( 2 * w, s4, C_V4_EDGE),
                ]:
                    ax.text(x_all[i] + xoff, sv + span * 0.014, f"{sv:.3f}x", ha="center", va="bottom",
                            fontsize=7.2, color=col, fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)
            else:
                col4 = C_REG_TXT if s4 < 0.96 else (C_WIN_TXT if s4 >= 1.05 else C_V4_EDGE)
                ax.text(x_all[i] + 2 * w, s4 + span * 0.014, f"{s4:.2f}x", ha="center", va="bottom",
                        fontsize=7.5, color=col4, fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)
                if s3 < 0.90:
                    ax.text(x_all[i] + 1 * w, s3 + span * 0.014, f"{s3:.2f}x", ha="center", va="bottom",
                            fontsize=6.5, color=C_REG_TXT, fontweight="medium", rotation=90, path_effects=TEXT_HALO, zorder=5)
                if s2 < 0.92:
                    ax.text(x_all[i] + 0 * w, s2 + span * 0.014, f"{s2:.2f}x", ha="center", va="bottom",
                            fontsize=6.5, color=C_REG_TXT, fontweight="medium", rotation=90, path_effects=TEXT_HALO, zorder=5)

                if is_fp8 and modes_m[i] != modes_v4[i]:
                    tag = f"{modes_m[i].replace('col', '')}->{modes_v4[i].replace('col', '')}"
                    ax.text(x_all[i] + 2 * w, y_lo + span * 0.02, tag, ha="center", va="bottom",
                            fontsize=6.4, color=C_WIN_TXT, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.13", fc="#FFFFFF", ec="#86EFAC", lw=0.6, alpha=0.95), zorder=5)

        banner_y = y_hi - span * 0.038
        regimes = [
            ((x_shapes[0] + x_shapes[6]) / 2,
             f"Scan (n=7) | v1 {gmean(v1_vals[:7]):.3f}x · v2 {gmean(v2_vals[:7]):.3f}x · v3 {gmean(v3_vals[:7]):.3f}x · v4 {gmean(v4_vals[:7]):.3f}x", C_MUTED),
            ((x_shapes[7] + x_shapes[10]) / 2,
             f"16-col (n=4) | v1 {gmean(v1_vals[7:11]):.3f}x · v2 {gmean(v2_vals[7:11]):.3f}x · v3 {gmean(v3_vals[7:11]):.3f}x · v4 {gmean(v4_vals[7:11]):.3f}x",
             C_WIN_TXT if gmean(v4_vals[7:11]) >= 1.05 else C_MUTED),
            ((x_shapes[11] + x_shapes[15]) / 2,
             f"24-col (n=5) | v1 {gmean(v1_vals[11:16]):.3f}x · v2 {gmean(v2_vals[11:16]):.3f}x · v3 {gmean(v3_vals[11:16]):.3f}x · v4 {gmean(v4_vals[11:16]):.3f}x",
             C_WIN_TXT if gmean(v4_vals[11:16]) >= 1.05 else C_MUTED),
        ]
        for rx, rtxt, rcol in regimes:
            ax.text(rx, banner_y, rtxt, ha="center", va="top", fontsize=7.8, fontweight="bold", color=rcol,
                    bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec="#CBD5E1", lw=0.7, alpha=0.94))

        ax.set_xticks(x_all)
        ax.set_xticklabels(xlabels, fontsize=7.9, linespacing=1.18)
        ax.set_ylabel("Throughput vs. main\n(higher = faster)", fontsize=9.8, fontweight="bold", color=C_DARK)
        ax.set_title(panel_title, loc="left", fontsize=11.6, fontweight="bold", color=C_DARK, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        badge = f"Geomean:  v1 {gm1:.3f}x | v2 {gm2:.3f}x | v3 {gm3:.3f}x | v4 {gm4:.3f}x ({(gm4-1)*100:+.1f}%)"
        ax.text(1.0, 1.03, badge, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.9, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.26", fc="#F1F5F9", ec="#CBD5E1", lw=0.8))

    fig.suptitle(
        "FlashTopK PR #9 Evolution on B200 (CUDA Graph, 5-Way): main vs. v1 vs. v2 vs. v3 vs. v4 (4f18667)",
        fontsize=14.2, fontweight="bold", color=C_DARK, y=0.978
    )
    fig.text(
        0.5, 0.946,
        "Same-session rotating 5-way median (10 CUDA Graph replays, 3 warmup)  ·  NVIDIA B200 (SM100)  ·  CUTLASS DSL 4.8.0  ·  32/32 SHA-256 bit-exact",
        ha="center", fontsize=9.7, color=C_MUTED
    )
    fig.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, 0.930),
               ncol=5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.3)

    fig.subplots_adjust(left=0.050, right=0.986, top=0.865, bottom=0.085)
    out = out_dir / "pr9_5way_b200_cuda_graph.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# Chart 2: 60-call 5-Way Full-Prefill Sweep (FP8 top, BF16 bottom)
# =============================================================================
def plot_full_prefill(results_dir: Path, out_dir: Path):
    fp8_rows = load_json(results_dir, "full_fp8.json")
    bf16_rows = load_json(results_dir, "full_bf16.json")

    def split_subsets(rows):
        return (
            [r for r in rows if r["name"].startswith("glm51")],
            [r for r in rows if r["name"].startswith("init")],
            [r for r in rows if r["name"].startswith("rand")],
        )

    def short_label(name, ms):
        base, call = name.split("/")
        seq = base.split("_")[1].upper()
        sub = "L24" if "call24" in call else ("L48" if "call48" in call else "")
        return f"{seq}\n{sub}\n[{fmt_ms(ms)}]" if sub else f"{seq}\n[{fmt_ms(ms)}]"

    fig = plt.figure(figsize=(22.5, 11.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[12.8, 12.8, 6.8], hspace=0.40, wspace=0.13)
    col_titles = [
        "Trained GLM-5.1 (L24 / L48, 12 calls)",
        "Untrained Init (L24 / L48, 12 calls)",
        "Random (6 calls)",
    ]
    w = 0.162

    for r_idx, (rows, dtype_name, is_fp8) in enumerate([(fp8_rows, "FP8", True), (bf16_rows, "BF16", False)]):
        subsets = split_subsets(rows)
        all_s = [[], [], [], []]
        for r in rows:
            s1, s2, s3, s4, _ = paired_speedups(r, "median_ms")
            for k, v in enumerate((s1, s2, s3, s4)):
                all_s[k].append(v)

        for c_idx, sub in enumerate(subsets):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            n = len(sub)
            x = np.arange(n, dtype=float)
            x_gm = x[-1] + 1.35
            x_all = np.append(x, x_gm)

            m_vals, v1_vals, v2_vals, v3_vals, v4_vals, xlabels = [], [], [], [], [], []
            for r in sub:
                s1, s2, s3, s4, mm = paired_speedups(r, "median_ms")
                m_vals.append(1.0); v1_vals.append(s1); v2_vals.append(s2); v3_vals.append(s3); v4_vals.append(s4)
                xlabels.append(short_label(r["name"], mm))

            gm1, gm2, gm3, gm4 = gmean(v1_vals), gmean(v2_vals), gmean(v3_vals), gmean(v4_vals)
            m_all = m_vals + [1.0]
            v1_all, v2_all, v3_all, v4_all = v1_vals + [gm1], v2_vals + [gm2], v3_vals + [gm3], v4_vals + [gm4]
            xlabels.append("Geomean")

            ax.axvspan(x_gm - 0.56, x_gm + 0.56, color="#EFF6FF", zorder=0)
            ax.axvline((x[-1] + x_gm) / 2, color="#CBD5E1", lw=1.0, ls=":", zorder=1)
            ax.yaxis.grid(True, color=C_GRID, lw=0.8, zorder=1)
            ax.set_axisbelow(True)
            ax.axhline(1.0, color="#475569", lw=1.2, ls="--", zorder=2)

            ax.bar(x_all - 2 * w, m_all,  width=w, color=C_MAIN, edgecolor=C_MAIN_EDGE, lw=0.45, zorder=3)
            ax.bar(x_all - 1 * w, v1_all, width=w, color=C_V1,   edgecolor=C_V1_EDGE,   lw=0.45, zorder=3)
            ax.bar(x_all + 0 * w, v2_all, width=w, color=C_V2,   edgecolor=C_V2_EDGE,   lw=0.45, zorder=3)
            ax.bar(x_all + 1 * w, v3_all, width=w, color=C_V3,   edgecolor=C_V3_EDGE,   lw=0.45, zorder=3)
            ax.bar(x_all + 2 * w, v4_all, width=w, color=C_V4,   edgecolor=C_V4_EDGE,   lw=0.45, zorder=3)

            y_lo = 0.80 if is_fp8 else 0.78
            y_hi = 1.28 if is_fp8 else 1.18
            ax.set_ylim(y_lo, y_hi)
            ax.set_xlim(-0.62, x_gm + 0.64)
            span = y_hi - y_lo

            for i in range(len(x_all)):
                s1, s2, s3, s4 = v1_all[i], v2_all[i], v3_all[i], v4_all[i]
                is_gm = (i == len(x_all) - 1)
                if is_gm:
                    for xoff, sv, col in [
                        (-1 * w, s1, "#1E40AF"), (0 * w, s2, "#9A3412"),
                        ( 1 * w, s3, "#0F766E"), (2 * w, s4, C_V4_EDGE),
                    ]:
                        ax.text(x_all[i] + xoff, sv + span * 0.015, f"{sv:.2f}x", ha="center", va="bottom",
                                fontsize=6.6, color=col, fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)
                else:
                    col4 = C_REG_TXT if s4 < 0.96 else (C_WIN_TXT if s4 >= 1.05 else C_V4_EDGE)
                    ax.text(x_all[i] + 2 * w, s4 + span * 0.014, f"{s4:.2f}x", ha="center", va="bottom",
                            fontsize=6.9, color=col4, fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)
                    if s2 < 0.90:
                        ax.text(x_all[i] + 0 * w, s2 + span * 0.014, f"{s2:.2f}x", ha="center", va="bottom",
                                fontsize=6.2, color=C_REG_TXT, fontweight="medium", rotation=90, path_effects=TEXT_HALO, zorder=5)

            ax.set_xticks(x_all)
            ax.set_xticklabels(xlabels, fontsize=7.4, linespacing=1.15)
            if c_idx == 0:
                ax.set_ylabel(f"{dtype_name}\nThroughput vs. main\n(higher = faster)", fontsize=9.8, fontweight="bold", color=C_DARK)
            else:
                ax.set_yticklabels([])

            ax.set_title(f"{dtype_name} · {col_titles[c_idx]}", loc="left", fontsize=10.4, fontweight="bold", color=C_DARK, pad=7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.text(0.99, 0.96, f"v1 {gm1:.3f}x · v2 {gm2:.3f}x · v3 {gm3:.3f}x · v4 {gm4:.3f}x",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.5, fontweight="bold", color=C_DARK,
                    bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec="#CBD5E1", lw=0.7, alpha=0.94))

        ax_mid = fig.axes[-2]
        ax_mid.text(1.0, 1.035,
                    f"All 30 {dtype_name}: v1 {gmean(all_s[0]):.3f}x · v2 {gmean(all_s[1]):.3f}x · v3 {gmean(all_s[2]):.3f}x · v4 {gmean(all_s[3]):.3f}x",
                    transform=ax_mid.transAxes, ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=C_DARK,
                    bbox=dict(boxstyle="round,pad=0.20", fc="#F1F5F9", ec="#CBD5E1", lw=0.75))

    fig.suptitle(
        "FlashTopK PR #9 Full-Prefill Sweep (60 Calls, 128K–1M, 5-Way) on B200: main vs. v1 vs. v2 vs. v3 vs. v4 (4f18667)",
        fontsize=14.2, fontweight="bold", color=C_DARK, y=0.978
    )
    fig.text(
        0.5, 0.946,
        "Paired against same-session main (1 warmup + 3 timed calls)  ·  NVIDIA B200 (SM100)  ·  CUTLASS DSL 4.8.0  ·  60/60 SHA-256 bit-exact",
        ha="center", fontsize=9.6, color=C_MUTED
    )
    fig.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, 0.930),
               ncol=5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.3)

    fig.subplots_adjust(left=0.045, right=0.988, top=0.865, bottom=0.088)
    out = out_dir / "pr9_5way_b200_full_prefill.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# Chart 3: 2x2 Whole-Model Summed Speedup Across All Layers (5-Way)
# =============================================================================
def plot_whole_model(results_dir: Path, out_dir: Path):
    suites = [
        ("stage2_fp8.json",  "Trained GLM-5.1 (All 21 Layers L0..L77) — FP8",  True,  True),
        ("stage2_bf16.json", "Trained GLM-5.1 (All 21 Layers L0..L77) — BF16", False, True),
        ("init_fp8.json",    "Untrained Init (All 10 Layers L0..L72) — FP8",   True,  False),
        ("init_bf16.json",   "Untrained Init (All 10 Layers L0..L72) — BF16",  False, False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(20.5, 11.2), gridspec_kw={"hspace": 0.38, "wspace": 0.14})
    w = 0.162

    for idx, (fname, title, is_fp8, is_trained) in enumerate(suites):
        ax = axes[idx // 2][idx % 2]
        rows = load_json(results_dir, fname)

        x = np.arange(len(LENGTHS), dtype=float)
        x_gm = x[-1] + 1.35
        x_all = np.append(x, x_gm)

        m_vals, v1_vals, v2_vals, v3_vals, v4_vals, xlabels = [], [], [], [], [], []
        for L, lbl in zip(LENGTHS, LEN_LABELS):
            sub = [r for r in rows if r["length"] == L]
            sm1 = sum(r["main_r1"]["median_ms"] for r in sub)
            sp1 = sum(r["v1_d0eaa81"]["median_ms"] for r in sub)
            sp2 = sum(r["v2_db6571e"]["median_ms"] for r in sub)
            sm2 = sum(r["main_r2"]["median_ms"] for r in sub)
            sp3 = sum(r["v3_512d700"]["median_ms"] for r in sub)
            sm3 = sum(r["main"]["median_ms"] for r in sub)
            sp4 = sum(r["v4_4f18667"]["median_ms"] for r in sub)
            m_vals.append(1.0)
            v1_vals.append(sm1 / sp1); v2_vals.append(sm1 / sp2)
            v3_vals.append(sm2 / sp3); v4_vals.append(sm3 / sp4)
            xlabels.append(f"{lbl}\n[{sm3:.0f}ms]")

        all_s = [[], [], [], []]
        for r in rows:
            s1, s2, s3, s4, _ = paired_speedups(r, "median_ms")
            for k, v in enumerate((s1, s2, s3, s4)):
                all_s[k].append(v)
        gm1, gm2, gm3, gm4 = [gmean(s) for s in all_s]

        tm1 = sum(r["main_r1"]["median_ms"] for r in rows); tp1 = sum(r["v1_d0eaa81"]["median_ms"] for r in rows); tp2 = sum(r["v2_db6571e"]["median_ms"] for r in rows)
        tm2 = sum(r["main_r2"]["median_ms"] for r in rows); tp3 = sum(r["v3_512d700"]["median_ms"] for r in rows)
        tm3 = sum(r["main"]["median_ms"] for r in rows); tp4 = sum(r["v4_4f18667"]["median_ms"] for r in rows)

        m_all = m_vals + [1.0]
        v1_all, v2_all, v3_all, v4_all = v1_vals + [gm1], v2_vals + [gm2], v3_vals + [gm3], v4_vals + [gm4]
        xlabels.append(f"Geomean\n({len(rows)} calls)")

        ax.axvspan(x_gm - 0.56, x_gm + 0.56, color="#EFF6FF", zorder=0)
        ax.axvline((x[-1] + x_gm) / 2, color="#CBD5E1", lw=1.0, ls=":", zorder=1)
        ax.yaxis.grid(True, color=C_GRID, lw=0.8, zorder=1)
        ax.set_axisbelow(True)
        ax.axhline(1.0, color="#475569", lw=1.25, ls="--", zorder=2)

        ax.bar(x_all - 2 * w, m_all,  width=w, color=C_MAIN, edgecolor=C_MAIN_EDGE, lw=0.55, zorder=3)
        ax.bar(x_all - 1 * w, v1_all, width=w, color=C_V1,   edgecolor=C_V1_EDGE,   lw=0.55, zorder=3)
        ax.bar(x_all + 0 * w, v2_all, width=w, color=C_V2,   edgecolor=C_V2_EDGE,   lw=0.55, zorder=3)
        ax.bar(x_all + 1 * w, v3_all, width=w, color=C_V3,   edgecolor=C_V3_EDGE,   lw=0.55, zorder=3)
        ax.bar(x_all + 2 * w, v4_all, width=w, color=C_V4,   edgecolor=C_V4_EDGE,   lw=0.55, zorder=3)

        y_lo, y_hi = (0.94, 1.24) if (is_trained and is_fp8) else (
            (0.94, 1.09) if is_trained else ((0.89, 1.12) if is_fp8 else (0.91, 1.07))
        )
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(-0.62, x_gm + 0.64)
        span = y_hi - y_lo

        for i in range(len(x_all)):
            for xoff, sv, base_col, bold in [
                (-1 * w, v1_all[i], "#1E40AF", False),
                ( 0 * w, v2_all[i], "#9A3412", False),
                ( 1 * w, v3_all[i], "#0F766E", False),
                ( 2 * w, v4_all[i], C_WIN_TXT if v4_all[i] >= 1.04 else C_V4_EDGE, True),
            ]:
                col = C_REG_TXT if sv < 0.97 else base_col
                ax.text(x_all[i] + xoff, sv + span * 0.014, f"{sv:.3f}x", ha="center", va="bottom",
                        fontsize=6.8 if not bold else 7.3, color=col,
                        fontweight="bold" if (bold or i == len(x_all) - 1) else "medium",
                        rotation=90, path_effects=TEXT_HALO, zorder=5)

        ax.set_xticks(x_all)
        ax.set_xticklabels(xlabels, fontsize=8.6, linespacing=1.18)
        if idx % 2 == 0:
            ax.set_ylabel("Whole-Model Throughput vs. main\n(higher = faster)", fontsize=9.8, fontweight="bold", color=C_DARK)
        ax.set_title(title, loc="left", fontsize=11.2, fontweight="bold", color=C_DARK, pad=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.text(1.0, 1.025,
                f"Sum: v1 {tm1/tp1:.3f}x · v2 {tm1/tp2:.3f}x · v3 {tm2/tp3:.3f}x · v4 {tm3/tp4:.3f}x",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.1, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.20", fc="#F1F5F9", ec="#CBD5E1", lw=0.75))

    fig.suptitle(
        "FlashTopK PR #9 All-Layers Whole-Model Summary on B200 (372 Calls, 5-Way): main vs. v1 vs. v2 vs. v3 vs. v4 (4f18667)",
        fontsize=14.0, fontweight="bold", color=C_DARK, y=0.976
    )
    fig.text(
        0.5, 0.945,
        "Last 32K query chunk across ALL 21 GLM-5.1 layers (L0..L77) & ALL 10 Init layers (L0..L72)  ·  CUTLASS DSL 4.8.0  ·  372/372 SHA-256 bit-exact",
        ha="center", fontsize=9.6, color=C_MUTED
    )
    fig.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, 0.928),
               ncol=5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.3)

    fig.subplots_adjust(left=0.054, right=0.986, top=0.862, bottom=0.075)
    out = out_dir / "pr9_5way_all_layers_whole_model.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# Charts 4 & 5: 3x2 Per-Layer Breakdown Across ALL 21 GLM-5.1 Layers (5-Way)
# =============================================================================
def plot_per_layer_glm51(results_dir: Path, out_dir: Path, fname: str, dtype_name: str, out_name: str):
    rows = load_json(results_dir, fname)
    is_fp8 = (dtype_name == "FP8")
    fig, axes = plt.subplots(3, 2, figsize=(22.5, 14.2), gridspec_kw={"hspace": 0.40, "wspace": 0.10})
    w = 0.162

    for idx, (L, lbl) in enumerate(zip(LENGTHS, LEN_LABELS)):
        ax = axes[idx // 2][idx % 2]
        sub = sorted([r for r in rows if r["length"] == L], key=lambda r: r["layer"])

        x = np.arange(len(sub), dtype=float)
        x_sum = x[-1] + 1.45
        x_all = np.append(x, x_sum)

        m_vals, v1_vals, v2_vals, v3_vals, v4_vals = [], [], [], [], []
        for r in sub:
            s1, s2, s3, s4, _ = paired_speedups(r, "median_ms")
            m_vals.append(1.0); v1_vals.append(s1); v2_vals.append(s2); v3_vals.append(s3); v4_vals.append(s4)

        sm1 = sum(r["main_r1"]["median_ms"] for r in sub); sp1 = sum(r["v1_d0eaa81"]["median_ms"] for r in sub); sp2 = sum(r["v2_db6571e"]["median_ms"] for r in sub)
        sm2 = sum(r["main_r2"]["median_ms"] for r in sub); sp3 = sum(r["v3_512d700"]["median_ms"] for r in sub)
        sm3 = sum(r["main"]["median_ms"] for r in sub);    sp4 = sum(r["v4_4f18667"]["median_ms"] for r in sub)
        sum1, sum2, sum3, sum4 = sm1/sp1, sm1/sp2, sm2/sp3, sm3/sp4

        m_all = m_vals + [1.0]
        v1_all, v2_all, v3_all, v4_all = v1_vals + [sum1], v2_vals + [sum2], v3_vals + [sum3], v4_vals + [sum4]
        xlabels = [f"L{r['layer']}" for r in sub] + ["All 21\nSum"]

        ax.axvspan(x_sum - 0.58, x_sum + 0.58, color="#EFF6FF", zorder=0)
        ax.axvline((x[-1] + x_sum) / 2, color="#CBD5E1", lw=1.0, ls=":", zorder=1)
        ax.yaxis.grid(True, color=C_GRID, lw=0.75, zorder=1)
        ax.set_axisbelow(True)
        ax.axhline(1.0, color="#475569", lw=1.2, ls="--", zorder=2)

        ax.bar(x_all - 2 * w, m_all,  width=w, color=C_MAIN, edgecolor=C_MAIN_EDGE, lw=0.38, zorder=3)
        ax.bar(x_all - 1 * w, v1_all, width=w, color=C_V1,   edgecolor=C_V1_EDGE,   lw=0.38, zorder=3)
        ax.bar(x_all + 0 * w, v2_all, width=w, color=C_V2,   edgecolor=C_V2_EDGE,   lw=0.38, zorder=3)
        ax.bar(x_all + 1 * w, v3_all, width=w, color=C_V3,   edgecolor=C_V3_EDGE,   lw=0.38, zorder=3)
        ax.bar(x_all + 2 * w, v4_all, width=w, color=C_V4,   edgecolor=C_V4_EDGE,   lw=0.38, zorder=3)

        peak = max(max(v1_vals), max(v2_vals), max(v3_vals), max(v4_vals))
        if is_fp8:
            y_lo = 0.84
            y_hi = max(1.30, math.ceil((peak + 0.09) * 20) / 20.0)
        else:
            y_lo = 0.82
            y_hi = max(1.16, math.ceil((peak + 0.06) * 20) / 20.0)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(-0.66, x_sum + 0.70)
        span = y_hi - y_lo

        for xoff, sv, col in [
            (-1 * w, sum1, "#1E40AF"), (0 * w, sum2, "#9A3412"),
            ( 1 * w, sum3, "#0F766E"), (2 * w, sum4, C_V4_EDGE),
        ]:
            ax.text(x_sum + xoff, sv + span * 0.015, f"{sv:.2f}x", ha="center", va="bottom",
                    fontsize=6.6, color=col, fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)

        max_i, min_i = int(np.argmax(v4_vals)), int(np.argmin(v4_vals))
        labeled = set()
        for i, (r, s4) in enumerate(zip(sub, v4_vals)):
            if i == max_i or s4 >= (1.24 if is_fp8 else 1.10) or (i == min_i and s4 < 0.96) or s4 < 0.92:
                if (i - 1) in labeled and i not in (max_i, min_i):
                    continue
                labeled.add(i)
                col = C_REG_TXT if s4 < 0.96 else C_WIN_TXT
                ax.text(x[i] + 2 * w, s4 + span * 0.015, f"{s4:.2f}x", ha="center", va="bottom",
                        fontsize=6.8, color=col, fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)

        ax.set_xticks(x_all)
        ax.set_xticklabels(xlabels, fontsize=7.5)
        if idx % 2 == 0:
            ax.set_ylabel("Throughput vs. main", fontsize=9.4, fontweight="bold", color=C_DARK)

        n_win = sum(1 for v in v4_vals if v > 1.01)
        n_loss = sum(1 for v in v4_vals if v < 0.99)
        ax.set_title(
            f"SeqLen {lbl} (rows=32K, main sum={sm3:.0f}ms) | v4: {n_win} faster / {21-n_win-n_loss} tied / {n_loss} slower",
            loc="left", fontsize=9.9, fontweight="bold", color=C_DARK, pad=7
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.text(1.0, 1.02,
                f"21-layer sum: v1 {sum1:.3f}x · v2 {sum2:.3f}x · v3 {sum3:.3f}x · v4 {sum4:.3f}x",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.18", fc="#F1F5F9", ec="#CBD5E1", lw=0.7))

    all_s = [[], [], [], []]
    for r in rows:
        s1, s2, s3, s4, _ = paired_speedups(r, "median_ms")
        for k, v in enumerate((s1, s2, s3, s4)):
            all_s[k].append(v)

    fig.suptitle(
        f"FlashTopK PR #9 Per-Layer Breakdown (5-Way) — All 21 GLM-5.1 Layers (L0..L77) · {dtype_name} on B200",
        fontsize=14.6, fontweight="bold", color=C_DARK, y=0.980
    )
    fig.text(
        0.5, 0.955,
        f"126-call geomean:  v1 {gmean(all_s[0]):.3f}x  ·  v2 {gmean(all_s[1]):.3f}x  ·  v3 {gmean(all_s[2]):.3f}x  ·  v4 (4f18667) {gmean(all_s[3]):.3f}x  ·  126/126 SHA-256 bit-exact",
        ha="center", fontsize=9.8, color=C_MUTED
    )
    fig.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, 0.941),
               ncol=5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.3)

    fig.subplots_adjust(left=0.044, right=0.988, top=0.892, bottom=0.048)
    out = out_dir / out_name
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(description="Plot 5-way B200 FlashTopK PR #9 evolution figures.")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    results_dir, out_dir = Path(args.results_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_rc()

    plot_cuda_graph(results_dir, out_dir)
    plot_full_prefill(results_dir, out_dir)
    plot_whole_model(results_dir, out_dir)
    plot_per_layer_glm51(results_dir, out_dir, "stage2_fp8.json",  "FP8",  "pr9_5way_all_layers_glm51_fp8.png")
    plot_per_layer_glm51(results_dir, out_dir, "stage2_bf16.json", "BF16", "pr9_5way_all_layers_glm51_bf16.png")


if __name__ == "__main__":
    main()
