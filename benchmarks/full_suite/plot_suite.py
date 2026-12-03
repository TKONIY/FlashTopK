#!/usr/bin/env python3
"""Generate publication-grade 3-way B200 performance charts from suite JSON files:
  1. pr9_3way_b200_cuda_graph.png    : 16-shape CUDA Graph (FP8 top, BF16 bottom)
  2. pr9_3way_b200_full_prefill.png  : 60-call Full-Prefill 128K-1M (FP8 top, BF16 bottom)
  3. pr9_all_layers_whole_model.png  : 2x2 Whole-Model Summed Speedup (21 GLM-5.1 + 10 Init layers)
  4. pr9_all_layers_glm51_fp8.png    : 3x2 Per-Layer Breakdown across all 21 GLM-5.1 layers (FP8)
  5. pr9_all_layers_glm51_bf16.png   : 3x2 Per-Layer Breakdown across all 21 GLM-5.1 layers (BF16)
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

C_MAIN = "#CBD5E1"
C_MAIN_EDGE = "#94A3B8"
C_PREV = "#4C86C6"
C_PREV_EDGE = "#33669E"
C_LATEST = "#0F766E"
C_LATEST_EDGE = "#0A524D"
C_REG_TXT = "#B91C1C"
C_WIN_TXT = "#0F5132"
C_DARK = "#1E293B"
C_MUTED = "#475569"
C_GRID = "#E2E8F0"
C_SHADE_16 = "#F0FDF4"
C_SHADE_24 = "#FEF2F2"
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

    fig, axes = plt.subplots(2, 1, figsize=(19.5, 10.6), gridspec_kw={"hspace": 0.40})
    panels = [
        (axes[0], fp8_rows, "FP8 — CUDA Graph (16 Shapes, B200 SM100)", True),
        (axes[1], bf16_rows, "BF16 — CUDA Graph (16 Shapes, B200 SM100)", False),
    ]

    w = 0.255
    n_shapes = len(order)
    x_shapes = np.arange(n_shapes, dtype=float)
    offsets = np.zeros(n_shapes)
    offsets[7:11] += 0.35
    offsets[11:16] += 0.70
    x_shapes = x_shapes + offsets
    x_gm = x_shapes[-1] + 1.35
    x_all = np.append(x_shapes, x_gm)

    for ax, data_map, panel_title, is_fp8 in panels:
        m_vals, p_vals, l_vals, xlabels, modes_main, modes_lat = [], [], [], [], [], []
        for key, short in order:
            r = data_map[key]
            mm, pm, lm = r["main"]["graph_ms"], r["prev"]["graph_ms"], r["latest"]["graph_ms"]
            m_vals.append(1.0)
            p_vals.append(mm / pm)
            l_vals.append(mm / lm)
            modes_main.append(r["main"]["mode"])
            modes_lat.append(r["latest"]["mode"])
            xlabels.append(f"{short}\n[{fmt_ms(mm)}]")

        gm_p, gm_l = gmean(p_vals), gmean(l_vals)
        gm_scan_p, gm_scan_l = gmean(p_vals[:7]), gmean(l_vals[:7])
        gm_16_p, gm_16_l = gmean(p_vals[7:11]), gmean(l_vals[7:11])
        gm_24_p, gm_24_l = gmean(p_vals[11:16]), gmean(l_vals[11:16])

        m_all = m_vals + [1.0]
        p_all = p_vals + [gm_p]
        l_all = l_vals + [gm_l]
        xlabels.append("Geomean\n(16 shapes)")

        ax.axvspan(x_shapes[0] - 0.55, x_shapes[6] + 0.55, color=C_SHADE_SCAN, zorder=0)
        ax.axvspan(x_shapes[7] - 0.50, x_shapes[10] + 0.50, color=C_SHADE_16, zorder=0)
        ax.axvspan(x_shapes[11] - 0.50, x_shapes[15] + 0.50, color=C_SHADE_24 if is_fp8 else "#F8FAFC", zorder=0)
        ax.axvspan(x_gm - 0.55, x_gm + 0.55, color="#EFF6FF", zorder=0)

        for div_x in [(x_shapes[6] + x_shapes[7]) / 2, (x_shapes[10] + x_shapes[11]) / 2, (x_shapes[15] + x_gm) / 2]:
            ax.axvline(div_x, color="#CBD5E1", lw=1.0, ls=":", zorder=1)

        ax.yaxis.grid(True, color=C_GRID, lw=0.8, zorder=1)
        ax.set_axisbelow(True)
        ax.axhline(1.0, color="#475569", lw=1.25, ls="--", zorder=2)

        ax.bar(x_all - w, m_all, width=w, color=C_MAIN, edgecolor=C_MAIN_EDGE, lw=0.7, zorder=3)
        ax.bar(x_all, p_all, width=w, color=C_PREV, edgecolor=C_PREV_EDGE, lw=0.7, zorder=3)
        ax.bar(x_all + w, l_all, width=w, color=C_LATEST, edgecolor=C_LATEST_EDGE, lw=0.7, zorder=3)

        y_lo = 0.65 if is_fp8 else 0.80
        y_hi = 1.33 if is_fp8 else 1.18
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(x_shapes[0] - 0.65, x_gm + 0.65)

        for i in range(len(x_all)):
            pv, lv = p_all[i], l_all[i]
            is_gm = (i == len(x_all) - 1)
            fsize = 7.4 if not is_gm else 8.2

            p_color = C_REG_TXT if pv < 0.96 else "#1E40AF"
            ax.text(x_all[i], pv + (0.008 if is_fp8 else 0.005), f"{pv:.2f}x",
                    ha="center", va="bottom", fontsize=fsize, color=p_color,
                    fontweight="bold" if is_gm else "medium", rotation=90, path_effects=TEXT_HALO, zorder=5)

            l_color = C_REG_TXT if lv < 0.96 else (C_WIN_TXT if lv >= 1.05 else C_LATEST_EDGE)
            ax.text(x_all[i] + w, lv + (0.008 if is_fp8 else 0.005), f"{lv:.2f}x",
                    ha="center", va="bottom", fontsize=fsize, color=l_color,
                    fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)

            if is_fp8 and i < n_shapes and modes_main[i] != modes_lat[i]:
                tag = f"{modes_main[i].replace('col', '')}->{modes_lat[i].replace('col', '')}"
                ax.text(x_all[i] + w, y_lo + 0.014, tag,
                        ha="center", va="bottom", fontsize=6.8, color=C_REG_TXT, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#FCA5A5", lw=0.6, alpha=0.94), zorder=5)

        banner_y = y_hi - (0.032 if is_fp8 else 0.018)
        regimes = [
            ((x_shapes[0] + x_shapes[6]) / 2, f"Scan (n=7)  |  prev {gm_scan_p:.3f}x  ·  latest {gm_scan_l:.3f}x", C_MUTED),
            ((x_shapes[7] + x_shapes[10]) / 2, f"16-col Pruned (n=4)  |  prev {gm_16_p:.3f}x  ·  latest {gm_16_l:.3f}x",
             C_WIN_TXT if gm_16_l >= 1.05 else C_MUTED),
            ((x_shapes[11] + x_shapes[15]) / 2,
             f"24-col on main (n=5)  |  prev {gm_24_p:.3f}x  ·  latest {gm_24_l:.3f}x"
             + ("  [24-col disabled in plan.py]" if is_fp8 else ""),
             C_REG_TXT if (is_fp8 and gm_24_l < 0.95) else C_MUTED),
        ]
        for rx, rtxt, rcol in regimes:
            ax.text(rx, banner_y, rtxt, ha="center", va="top", fontsize=8.4, fontweight="bold", color=rcol,
                    bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", lw=0.7, alpha=0.92))

        ax.set_xticks(x_all)
        ax.set_xticklabels(xlabels, fontsize=8.0, linespacing=1.18)
        ax.set_ylabel("Throughput vs. main\n(higher = faster)", fontsize=9.8, fontweight="bold", color=C_DARK)
        ax.set_title(panel_title, loc="left", fontsize=11.8, fontweight="bold", color=C_DARK, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        badge = f"Overall Geomean:  prev = {gm_p:.3f}x ({(gm_p-1)*100:+.1f}%)   |   latest = {gm_l:.3f}x ({(gm_l-1)*100:+.1f}%)"
        ax.text(1.0, 1.03, badge, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9.2, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.28", fc="#F1F5F9", ec="#CBD5E1", lw=0.8))

    fig.suptitle(
        "FlashTopK PR #9 on B200 (SM100, CUDA Graph): main (a5c9a27) vs. PR #9 prev (d0eaa81) vs. PR #9 latest (db6571e)",
        fontsize=14.2, fontweight="bold", color=C_DARK, y=0.978
    )
    fig.text(
        0.5, 0.946,
        "Same-session rotating 3-way median (10 CUDA Graph replays, 3 warmup)  ·  NVIDIA B200 (SM100)  ·  CUTLASS DSL 4.8.0  ·  32/32 SHA-256 bit-exact",
        ha="center", fontsize=9.8, color=C_MUTED
    )

    handles = [
        mpatches.Patch(facecolor=C_MAIN, edgecolor=C_MAIN_EDGE, label="main (a5c9a27) — 1.00x baseline"),
        mpatches.Patch(facecolor=C_PREV, edgecolor=C_PREV_EDGE, label="PR #9 prev (d0eaa81)"),
        mpatches.Patch(facecolor=C_LATEST, edgecolor=C_LATEST_EDGE, label="PR #9 latest (db6571e) — TMA gather4 + cond-graph + planner"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.930),
               ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.6)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.865, bottom=0.085)
    out = out_dir / "pr9_3way_b200_cuda_graph.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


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

    fig = plt.figure(figsize=(21.5, 11.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[12.5, 12.5, 6.8], hspace=0.40, wspace=0.14)
    col_titles = [
        "Trained GLM-5.1 (L24 / L48, 12 calls)",
        "Untrained Init (L24 / L48, 12 calls)",
        "Random (6 calls)",
    ]
    w = 0.255

    for r_idx, (rows, dtype_name, is_fp8) in enumerate([(fp8_rows, "FP8", True), (bf16_rows, "BF16", False)]):
        subsets = split_subsets(rows)
        all_p = [r["main"]["median_ms"] / r["prev"]["median_ms"] for r in rows]
        all_l = [r["main"]["median_ms"] / r["latest"]["median_ms"] for r in rows]

        for c_idx, sub in enumerate(subsets):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            n = len(sub)
            x = np.arange(n, dtype=float)
            x_gm = x[-1] + 1.25
            x_all = np.append(x, x_gm)

            m_vals = [1.0] * n
            p_vals = [r["main"]["median_ms"] / r["prev"]["median_ms"] for r in sub]
            l_vals = [r["main"]["median_ms"] / r["latest"]["median_ms"] for r in sub]
            xlabels = [short_label(r["name"], r["main"]["median_ms"]) for r in sub]

            gm_p, gm_l = gmean(p_vals), gmean(l_vals)
            m_all, p_all, l_all = m_vals + [1.0], p_vals + [gm_p], l_vals + [gm_l]
            xlabels.append("Geomean")

            ax.axvspan(x_gm - 0.52, x_gm + 0.52, color="#EFF6FF", zorder=0)
            ax.axvline((x[-1] + x_gm) / 2, color="#CBD5E1", lw=1.0, ls=":", zorder=1)
            for i, r in enumerate(sub):
                if r["latest"].get("bad_rows", 0) >= 200:
                    ax.axvspan(x[i] - 0.45, x[i] + 0.45, color="#FEF2F2", zorder=0)

            ax.yaxis.grid(True, color=C_GRID, lw=0.8, zorder=1)
            ax.set_axisbelow(True)
            ax.axhline(1.0, color="#475569", lw=1.2, ls="--", zorder=2)

            ax.bar(x_all - w, m_all, width=w, color=C_MAIN, edgecolor=C_MAIN_EDGE, lw=0.65, zorder=3)
            ax.bar(x_all, p_all, width=w, color=C_PREV, edgecolor=C_PREV_EDGE, lw=0.65, zorder=3)
            ax.bar(x_all + w, l_all, width=w, color=C_LATEST, edgecolor=C_LATEST_EDGE, lw=0.65, zorder=3)

            y_lo = 0.80 if is_fp8 else 0.78
            y_hi = 1.28 if is_fp8 else 1.13
            ax.set_ylim(y_lo, y_hi)
            ax.set_xlim(-0.60, x_gm + 0.60)

            for i in range(len(x_all)):
                pv, lv = p_all[i], l_all[i]
                is_gm = (i == len(x_all) - 1)
                fsize = 7.1 if not is_gm else 7.8

                p_col = C_REG_TXT if pv < 0.96 else "#1E40AF"
                ax.text(x_all[i], pv + (0.007 if is_fp8 else 0.005), f"{pv:.2f}x",
                        ha="center", va="bottom", fontsize=fsize, color=p_col,
                        fontweight="bold" if is_gm else "medium", rotation=90, path_effects=TEXT_HALO, zorder=5)

                l_col = C_REG_TXT if lv < 0.96 else (C_WIN_TXT if lv >= 1.05 else C_LATEST_EDGE)
                ax.text(x_all[i] + w, lv + (0.007 if is_fp8 else 0.005), f"{lv:.2f}x",
                        ha="center", va="bottom", fontsize=fsize, color=l_col,
                        fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)

                if i < n:
                    r = sub[i]
                    bad_l = r["latest"].get("bad_rows", 0)
                    mm, ml = r["main"]["mode"], r["latest"]["mode"]
                    if bad_l >= 200:
                        ax.text(x_all[i] + w, y_lo + 0.008, f"bad\n{bad_l}",
                                ha="center", va="bottom", fontsize=6.0, color=C_REG_TXT, fontweight="bold",
                                linespacing=0.95,
                                bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="#FCA5A5", lw=0.55, alpha=0.95), zorder=5)
                    elif is_fp8 and mm != ml:
                        tag_col = C_WIN_TXT if lv >= 1.05 else C_REG_TXT
                        ec_col = "#86EFAC" if lv >= 1.05 else "#FCA5A5"
                        ax.text(x_all[i] + w, y_lo + 0.008, f"{mm.replace('col', '')}->\n{ml.replace('col', '')}",
                                ha="center", va="bottom", fontsize=6.0, color=tag_col, fontweight="bold",
                                linespacing=0.95,
                                bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec=ec_col, lw=0.55, alpha=0.95), zorder=5)

            ax.set_xticks(x_all)
            ax.set_xticklabels(xlabels, fontsize=7.5, linespacing=1.15)
            if c_idx == 0:
                ax.set_ylabel(f"{dtype_name}\nThroughput vs. main\n(higher = faster)", fontsize=9.8, fontweight="bold", color=C_DARK)
            else:
                ax.set_yticklabels([])

            ax.set_title(f"{dtype_name} · {col_titles[c_idx]}", loc="left", fontsize=10.6, fontweight="bold", color=C_DARK, pad=7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.text(0.99, 0.96, f"prev {gm_p:.3f}x  |  latest {gm_l:.3f}x", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8.2, fontweight="bold", color=C_DARK,
                    bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", lw=0.7, alpha=0.93))

        row_gp, row_gl = gmean(all_p), gmean(all_l)
        ax.text(1.0, 1.04, f"All 30 {dtype_name}: prev {row_gp:.3f}x · latest {row_gl:.3f}x",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.6, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec="#CBD5E1", lw=0.75))

    fig.suptitle(
        "FlashTopK PR #9 Full-Prefill Sweep (60 Calls, 128K–1M) on B200: main (a5c9a27) vs. prev (d0eaa81) vs. latest (db6571e)",
        fontsize=14.4, fontweight="bold", color=C_DARK, y=0.978
    )
    fig.text(
        0.5, 0.946,
        "Same-session rotating 3-way median (1 warmup + 3 timed calls)  ·  CUTLASS DSL 4.8.0  ·  60/60 SHA-256 bit-exact  ·  Red tags mark GATE_SLACK=1.45 recovery spikes (bad>=200) or 24-col fallback",
        ha="center", fontsize=9.6, color=C_MUTED
    )

    handles = [
        mpatches.Patch(facecolor=C_MAIN, edgecolor=C_MAIN_EDGE, label="main (a5c9a27) — 1.00x baseline"),
        mpatches.Patch(facecolor=C_PREV, edgecolor=C_PREV_EDGE, label="PR #9 prev (d0eaa81)"),
        mpatches.Patch(facecolor=C_LATEST, edgecolor=C_LATEST_EDGE, label="PR #9 latest (db6571e) — TMA gather4 + cond-graph + GATE_SLACK=1.45 + planner"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.930),
               ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.6)

    fig.subplots_adjust(left=0.048, right=0.988, top=0.865, bottom=0.088)
    out = out_dir / "pr9_3way_b200_full_prefill.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def plot_whole_model(results_dir: Path, out_dir: Path):
    suites = [
        ("stage2_fp8.json",  "Trained GLM-5.1 (All 21 Layers L0..L77) — FP8",  True,  True),
        ("stage2_bf16.json", "Trained GLM-5.1 (All 21 Layers L0..L77) — BF16", False, True),
        ("init_fp8.json",    "Untrained Init (All 10 Layers L0..L72) — FP8",   True,  False),
        ("init_bf16.json",   "Untrained Init (All 10 Layers L0..L72) — BF16",  False, False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(18.5, 10.6), gridspec_kw={"hspace": 0.36, "wspace": 0.16})
    w = 0.255

    for idx, (fname, title, is_fp8, is_trained) in enumerate(suites):
        ax = axes[idx // 2][idx % 2]
        rows = load_json(results_dir, fname)
        n_layers = len(set(r["layer"] for r in rows))

        x = np.arange(len(LENGTHS), dtype=float)
        x_gm = x[-1] + 1.25
        x_all = np.append(x, x_gm)

        m_vals, p_vals, l_vals, xlabels, notes = [], [], [], [], []
        for L, lbl in zip(LENGTHS, LEN_LABELS):
            sub = [r for r in rows if r["length"] == L]
            sm = sum(r["main"]["median_ms"] for r in sub)
            sp = sum(r["prev"]["median_ms"] for r in sub)
            sl = sum(r["latest"]["median_ms"] for r in sub)
            m_vals.append(1.0)
            p_vals.append(sm / sp)
            l_vals.append(sm / sl)
            xlabels.append(f"{lbl}\n[{sm:.0f}ms]")

            bad_l = sum(r["latest"]["bad_rows"] for r in sub)
            n24_lost = sum(1 for r in sub if r["main"]["mode"] == "24col" and r["latest"]["mode"] != "24col")
            note = ""
            if L == "256k" and bad_l >= 200:
                note = f"bad={bad_l}"
            elif is_fp8 and n24_lost >= 2:
                note = f"{n24_lost}/{n_layers} lost 24col"
            notes.append(note)

        all_gp = gmean([r["main"]["median_ms"] / r["prev"]["median_ms"] for r in rows])
        all_gl = gmean([r["main"]["median_ms"] / r["latest"]["median_ms"] for r in rows])
        tot_m = sum(r["main"]["median_ms"] for r in rows)
        tot_p = sum(r["prev"]["median_ms"] for r in rows)
        tot_l = sum(r["latest"]["median_ms"] for r in rows)

        m_all, p_all, l_all = m_vals + [1.0], p_vals + [all_gp], l_vals + [all_gl]
        xlabels.append(f"Geomean\n({len(rows)} calls)")

        ax.axvspan(x_gm - 0.52, x_gm + 0.52, color="#EFF6FF", zorder=0)
        ax.axvline((x[-1] + x_gm) / 2, color="#CBD5E1", lw=1.0, ls=":", zorder=1)
        ax.yaxis.grid(True, color=C_GRID, lw=0.8, zorder=1)
        ax.set_axisbelow(True)
        ax.axhline(1.0, color="#475569", lw=1.25, ls="--", zorder=2)

        ax.bar(x_all - w, m_all, width=w, color=C_MAIN, edgecolor=C_MAIN_EDGE, lw=0.75, zorder=3)
        ax.bar(x_all, p_all, width=w, color=C_PREV, edgecolor=C_PREV_EDGE, lw=0.75, zorder=3)
        ax.bar(x_all + w, l_all, width=w, color=C_LATEST, edgecolor=C_LATEST_EDGE, lw=0.75, zorder=3)

        y_lo, y_hi = (0.90, 1.24) if (is_trained and is_fp8) else (
            (0.92, 1.10) if is_trained else ((0.88, 1.09) if is_fp8 else (0.90, 1.06))
        )
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(-0.60, x_gm + 0.60)
        span = y_hi - y_lo

        for i in range(len(x_all)):
            pv, lv = p_all[i], l_all[i]
            is_gm = (i == len(x_all) - 1)
            p_col = C_REG_TXT if pv < 0.97 else "#1E40AF"
            l_col = C_REG_TXT if lv < 0.97 else (C_WIN_TXT if lv >= 1.04 else C_LATEST_EDGE)

            ax.text(x_all[i], pv + span * 0.015, f"{pv:.3f}x", ha="center", va="bottom",
                    fontsize=8.1, color=p_col, fontweight="bold" if is_gm else "medium",
                    rotation=90, path_effects=TEXT_HALO, zorder=5)
            ax.text(x_all[i] + w, lv + span * 0.015, f"{lv:.3f}x", ha="center", va="bottom",
                    fontsize=8.1, color=l_col, fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)

            if i < len(notes) and notes[i]:
                ax.text(x_all[i] + w, y_lo + span * 0.03, notes[i], ha="center", va="bottom",
                        fontsize=7.0, color=C_REG_TXT, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="#FCA5A5", lw=0.65, alpha=0.95), zorder=5)

        ax.set_xticks(x_all)
        ax.set_xticklabels(xlabels, fontsize=8.8, linespacing=1.18)
        if idx % 2 == 0:
            ax.set_ylabel("Whole-Model Throughput vs. main\n(higher = faster)", fontsize=9.8, fontweight="bold", color=C_DARK)
        ax.set_title(title, loc="left", fontsize=11.4, fontweight="bold", color=C_DARK, pad=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.text(1.0, 1.025, f"All-call sum: prev {tot_m/tot_p:.3f}x  |  latest {tot_m/tot_l:.3f}x",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.6, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec="#CBD5E1", lw=0.75))

    fig.suptitle(
        "FlashTopK PR #9 All-Layers Whole-Model Summary on B200 (372 Calls, 128K–1M): main vs. prev (d0eaa81) vs. latest (db6571e)",
        fontsize=14.0, fontweight="bold", color=C_DARK, y=0.976
    )
    fig.text(
        0.5, 0.945,
        "Last 32K query chunk across ALL 21 GLM-5.1 layers (L0..L77) & ALL 10 Init layers (L0..L72)  ·  Rotating 3-way median  ·  CUTLASS DSL 4.8.0  ·  372/372 SHA-256 bit-exact",
        ha="center", fontsize=9.6, color=C_MUTED
    )

    handles = [
        mpatches.Patch(facecolor=C_MAIN, edgecolor=C_MAIN_EDGE, label="main (a5c9a27) — 1.00x baseline"),
        mpatches.Patch(facecolor=C_PREV, edgecolor=C_PREV_EDGE, label="PR #9 prev (d0eaa81)"),
        mpatches.Patch(facecolor=C_LATEST, edgecolor=C_LATEST_EDGE, label="PR #9 latest (db6571e) — TMA gather4 + cond-graph + GATE_SLACK=1.45 + planner"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.928),
               ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.5)

    fig.subplots_adjust(left=0.058, right=0.985, top=0.862, bottom=0.075)
    out = out_dir / "pr9_all_layers_whole_model.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def plot_per_layer_glm51(results_dir: Path, out_dir: Path, fname: str, dtype_name: str, out_name: str):
    rows = load_json(results_dir, fname)
    is_fp8 = (dtype_name == "FP8")
    fig, axes = plt.subplots(3, 2, figsize=(21.5, 13.8), gridspec_kw={"hspace": 0.38, "wspace": 0.11})
    w = 0.26

    for idx, (L, lbl) in enumerate(zip(LENGTHS, LEN_LABELS)):
        ax = axes[idx // 2][idx % 2]
        sub = sorted([r for r in rows if r["length"] == L], key=lambda r: r["layer"])

        x = np.arange(len(sub), dtype=float)
        x_sum = x[-1] + 1.35
        x_all = np.append(x, x_sum)

        m_vals = [1.0] * len(sub)
        p_vals = [r["main"]["median_ms"] / r["prev"]["median_ms"] for r in sub]
        l_vals = [r["main"]["median_ms"] / r["latest"]["median_ms"] for r in sub]

        sm = sum(r["main"]["median_ms"] for r in sub)
        sp = sum(r["prev"]["median_ms"] for r in sub)
        sl = sum(r["latest"]["median_ms"] for r in sub)
        sum_p, sum_l = sm / sp, sm / sl

        m_all, p_all, l_all = m_vals + [1.0], p_vals + [sum_p], l_vals + [sum_l]
        xlabels = [f"L{r['layer']}" for r in sub] + ["All 21\nSum"]

        ax.axvspan(x_sum - 0.55, x_sum + 0.55, color="#EFF6FF", zorder=0)
        ax.axvline((x[-1] + x_sum) / 2, color="#CBD5E1", lw=1.0, ls=":", zorder=1)
        for i, r in enumerate(sub):
            if r["latest"]["bad_rows"] >= 100 or (is_fp8 and r["main"]["mode"] == "24col" and r["latest"]["mode"] == "scan"):
                ax.axvspan(x[i] - 0.45, x[i] + 0.45, color="#FEF2F2", zorder=0)

        ax.yaxis.grid(True, color=C_GRID, lw=0.75, zorder=1)
        ax.set_axisbelow(True)
        ax.axhline(1.0, color="#475569", lw=1.2, ls="--", zorder=2)

        ax.bar(x_all - w, m_all, width=w, color=C_MAIN, edgecolor=C_MAIN_EDGE, lw=0.55, zorder=3)
        ax.bar(x_all, p_all, width=w, color=C_PREV, edgecolor=C_PREV_EDGE, lw=0.55, zorder=3)
        ax.bar(x_all + w, l_all, width=w, color=C_LATEST, edgecolor=C_LATEST_EDGE, lw=0.55, zorder=3)

        if is_fp8:
            y_lo = 0.82
            y_hi = 1.36 if L in ("128k", "192k") else (1.26 if L in ("256k", "512k") else 1.20)
        else:
            y_lo = 0.80
            y_hi = 1.24 if L == "256k" else 1.16
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(-0.65, x_sum + 0.65)
        span = y_hi - y_lo

        p_col = C_REG_TXT if sum_p < 0.97 else "#1E40AF"
        l_col = C_REG_TXT if sum_l < 0.97 else (C_WIN_TXT if sum_l >= 1.04 else C_LATEST_EDGE)
        ax.text(x_sum, sum_p + span * 0.015, f"{sum_p:.2f}x", ha="center", va="bottom",
                fontsize=7.8, color=p_col, fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)
        ax.text(x_sum + w, sum_l + span * 0.015, f"{sum_l:.2f}x", ha="center", va="bottom",
                fontsize=7.8, color=l_col, fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)

        max_i, min_i = int(np.argmax(l_vals)), int(np.argmin(l_vals))
        labeled_top = set()
        for i, (r, lv) in enumerate(zip(sub, l_vals)):
            is_bad = r["latest"]["bad_rows"] >= 100
            is_lost24 = is_fp8 and r["main"]["mode"] == "24col" and r["latest"]["mode"] == "scan"
            is_gain16 = is_fp8 and r["main"]["mode"] == "scan" and r["latest"]["mode"] == "16col"

            if i == max_i or lv >= (1.25 if is_fp8 else 1.12) or (i == min_i and lv < 0.95) or is_bad or is_lost24 or lv < 0.92:
                if (i - 1) in labeled_top and i not in (max_i, min_i) and not is_bad and not is_lost24:
                    continue
                labeled_top.add(i)
                col = C_REG_TXT if lv < 0.96 else C_WIN_TXT
                ax.text(x[i] + w, lv + span * 0.015, f"{lv:.2f}x", ha="center", va="bottom",
                        fontsize=7.0, color=col, fontweight="bold", rotation=90, path_effects=TEXT_HALO, zorder=5)

            if is_bad:
                ax.text(x[i] + w, y_lo + span * 0.02, f"bad={r['latest']['bad_rows']}", ha="center", va="bottom",
                        fontsize=6.4, color=C_REG_TXT, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.13", fc="#FFFFFF", ec="#FCA5A5", lw=0.6, alpha=0.95), zorder=5)
            elif is_lost24:
                ax.text(x[i] + w, y_lo + span * 0.02, "24->scan", ha="center", va="bottom",
                        fontsize=6.3, color=C_REG_TXT, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.13", fc="#FFFFFF", ec="#FCA5A5", lw=0.6, alpha=0.95), zorder=5)
            elif is_gain16 and L == "128k":
                ax.text(x[i] + w, y_lo + span * 0.02, "s->16", ha="center", va="bottom",
                        fontsize=6.2, color=C_WIN_TXT, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="#86EFAC", lw=0.6, alpha=0.95), zorder=5)

        ax.set_xticks(x_all)
        ax.set_xticklabels(xlabels, fontsize=7.6)
        if idx % 2 == 0:
            ax.set_ylabel("Throughput vs. main", fontsize=9.4, fontweight="bold", color=C_DARK)

        n_win = sum(1 for v in l_vals if v > 1.01)
        n_loss = sum(1 for v in l_vals if v < 0.99)
        ax.set_title(
            f"SeqLen {lbl}  (rows=32K, main sum={sm:.0f}ms)   |   latest: {n_win} faster / {21-n_win-n_loss} tied / {n_loss} slower",
            loc="left", fontsize=10.2, fontweight="bold", color=C_DARK, pad=7
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.text(1.0, 1.02, f"21-layer sum: prev {sum_p:.3f}x  |  latest {sum_l:.3f}x  (min {min(l_vals):.2f}x, max {max(l_vals):.2f}x)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.20", fc="#F1F5F9", ec="#CBD5E1", lw=0.7))

    gm_p = gmean([r["main"]["median_ms"] / r["prev"]["median_ms"] for r in rows])
    gm_l = gmean([r["main"]["median_ms"] / r["latest"]["median_ms"] for r in rows])
    fig.suptitle(
        f"FlashTopK PR #9 Per-Layer Breakdown — All 21 GLM-5.1 Layers (L0..L77) · {dtype_name} on B200",
        fontsize=14.6, fontweight="bold", color=C_DARK, y=0.980
    )
    fig.text(
        0.5, 0.955,
        f"main (a5c9a27) vs. PR #9 prev (d0eaa81, 126-call geomean {gm_p:.3f}x) vs. PR #9 latest (db6571e, 126-call geomean {gm_l:.3f}x)  ·  CUTLASS DSL 4.8.0  ·  126/126 SHA-256 bit-exact",
        ha="center", fontsize=9.8, color=C_MUTED
    )

    handles = [
        mpatches.Patch(facecolor=C_MAIN, edgecolor=C_MAIN_EDGE, label="main (a5c9a27) — 1.00x baseline"),
        mpatches.Patch(facecolor=C_PREV, edgecolor=C_PREV_EDGE, label="PR #9 prev (d0eaa81)"),
        mpatches.Patch(facecolor=C_LATEST, edgecolor=C_LATEST_EDGE, label="PR #9 latest (db6571e)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.941),
               ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.6)

    fig.subplots_adjust(left=0.045, right=0.988, top=0.892, bottom=0.048)
    out = out_dir / out_name
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(description="Plot 3-way B200 FlashTopK benchmark figures.")
    parser.add_argument("--results-dir", required=True, help="Directory containing suite JSON files.")
    parser.add_argument("--out-dir", required=True, help="Directory to write PNG figures.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_rc()

    if (results_dir / "graph_fp8.json").exists() and (results_dir / "graph_bf16.json").exists():
        plot_cuda_graph(results_dir, out_dir)
    if (results_dir / "full_fp8.json").exists() and (results_dir / "full_bf16.json").exists():
        plot_full_prefill(results_dir, out_dir)
    if all((results_dir / f).exists() for f in ("stage2_fp8.json", "stage2_bf16.json", "init_fp8.json", "init_bf16.json")):
        plot_whole_model(results_dir, out_dir)
    if (results_dir / "stage2_fp8.json").exists():
        plot_per_layer_glm51(results_dir, out_dir, "stage2_fp8.json", "FP8", "pr9_all_layers_glm51_fp8.png")
    if (results_dir / "stage2_bf16.json").exists():
        plot_per_layer_glm51(results_dir, out_dir, "stage2_bf16.json", "BF16", "pr9_all_layers_glm51_bf16.png")


if __name__ == "__main__":
    main()
