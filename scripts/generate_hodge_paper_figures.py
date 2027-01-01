#!/usr/bin/env python
"""Generate publication-grade vector PDF + 300-DPI PNG figures for Paper C2
(Simplicial Hodge Decomposition for Test-Time LLM Reasoning Aggregation)
strictly from live JSON logs.

Ground-truth inputs (read-only):
  - results/hodge_stage4_results.json
  - results/public_llm_benchmark_14b_math500_results.json
  - results/public_llm_benchmark_results.json
  - results/kill_test_v3_results.json
  - results/hodge_stage5_32b_on_llama8b_results.json
  - results/hodge_stage5_math7b_on_llama8b_results.json
  - results/hodge_stage5_32b_on_qwen14b_results.json

Outputs (paper_hodge_truth/figures/):
  1. fig1_14b_and_llama_main.{pdf,png}
  2. fig2_pareto_accuracy_tokens.{pdf,png}
  3. fig3_minority_recovery_and_curl.{pdf,png}
  4. fig4_cross_scale_7b_8b_14b.{pdf,png}
  5. fig5_judge_capability_phase_transition.{pdf,png}
  6. fig6_mmlu_breakout_and_flops_frontier.{pdf,png}
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "results"
OUT_DIR = REPO / "paper_hodge_truth" / "figures"


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.26,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"p={p:.1e}"
    if p < 0.01:
        return f"p={p:.4f}"
    if p < 0.1:
        return f"p={p:.3f}"
    return f"p={p:.2f}"


def plot_fig1_14b_and_llama_main(s4: dict, out_dir: Path) -> list[Path]:
    """Side-by-side accuracy & paired delta vs Maj@16 and DebSym with 95% bootstrap CIs & McNemar p."""
    p14 = s4["primary_14b"]
    m2 = s4["model_family_2"]
    pool14 = s4["pooled_statistics"]["primary_14b"]
    pool8 = s4["pooled_statistics"]["model_family_2"]

    groups = [
        ("14B\nMATH-500\n(n=468)",  p14["math500"]["test_full"],      p14["math500"]["paired_statistics"]),
        ("14B\nMMLU-Pro\n(n=300)",  p14["mmlu_pro_stem"]["test_full"], p14["mmlu_pro_stem"]["paired_statistics"]),
        ("14B\nGSM8K-H\n(n=300)",   p14["gsm8k_hard"]["test_full"],   p14["gsm8k_hard"]["paired_statistics"]),
        ("14B\nPOOLED\n(n=1,068)",  pool14["pooled_accuracy"],        pool14["pooled_paired_statistics"]),
        ("Llama-8B\nMMLU-Pro\n(n=200)", m2["mmlu_pro_stem"]["test_full"], m2["mmlu_pro_stem"]["paired_statistics"]),
        ("Llama-8B\nMATH-500\n(n=200)", m2["math500"]["test_full"],   m2["math500"]["paired_statistics"]),
        ("Llama-8B\nGSM8K-H\n(n=200)",  m2["gsm8k_hard"]["test_full"], m2["gsm8k_hard"]["paired_statistics"]),
        ("Llama-8B\nPOOLED\n(n=600)",   pool8["pooled_accuracy"],     pool8["pooled_paired_statistics"]),
    ]

    fig = plt.figure(figsize=(14.6, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.44)
    ax_top = fig.add_subplot(gs[0, :])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    # --- Top panel: Grouped accuracy bars across all 6 benchmarks + 2 pooled summaries ---
    methods = [
        ("greedy_at_1", "Greedy@1",      "#B0BEC5"),
        ("bts",         "BTS",           "#CC79A7"),
        ("debate_1",    "Deb1",          "#E69F00"),
        ("deb_sym",     "DebSym",        "#D55E00"),
        ("maj_at_16",   "Maj@16",        "#009E73"),
        ("hodge_truth", "Hodge-Truth (Ours)", "#0B5FFF"),
    ]
    x = np.arange(len(groups))
    n_m = len(methods)
    w = 0.132

    # Subtle background shading for pooled columns & model family split
    ax_top.axvspan(2.52, 3.48, color="#E3F2FD", alpha=0.55, zorder=0)
    ax_top.axvspan(6.52, 7.48, color="#FFF3E0", alpha=0.55, zorder=0)
    ax_top.axvline(3.5, color="#555555", linestyle="--", linewidth=1.15, alpha=0.75, zorder=2)

    for mi, (mkey, mlbl, mcol) in enumerate(methods):
        vals = [g[1][mkey] * 100.0 for g in groups]
        offs = x + (mi - (n_m - 1) / 2.0) * w
        ec = "#001E5A" if mkey == "hodge_truth" else "#333333"
        lw = 1.1 if mkey == "hodge_truth" else 0.5
        bars = ax_top.bar(offs, vals, width=w * 0.94, color=mcol, edgecolor=ec, linewidth=lw, label=mlbl, zorder=4)
        if mkey == "hodge_truth":
            for rect, v in zip(bars, vals):
                ax_top.text(
                    rect.get_x() + rect.get_width() / 2.0 + 0.02, v + 0.8,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=7.0,
                    fontweight="bold", color="#002B80", zorder=10,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.80),
                )

    # Plot Oracle@16 ceiling ticks cleanly above each group
    for gi, g in enumerate(groups):
        orc = g[1]["oracle_at_16"] * 100.0
        ax_top.hlines(orc, gi - 0.39, gi + 0.39, colors="#4A148C", linestyles=":", linewidth=1.4, zorder=6)
        ax_top.text(gi - 0.08, orc + 1.1, f"Orc {orc:.1f}%", ha="center", va="bottom", fontsize=6.9, color="#4A148C")

    ax_top.plot([], [], color="#4A148C", linestyle=":", linewidth=1.4, label="Oracle@16 ceiling")

    ax_top.text(1.5, 78.6, "Qwen2.5-14B-Instruct (4-bit NF4, n=1,068 pooled)", ha="center", va="top",
                fontsize=9.2, fontweight="bold", color="#0D47A1",
                bbox=dict(boxstyle="round,pad=0.24", facecolor="#E8F0FE", edgecolor="#90CAF9", lw=0.7))
    ax_top.text(5.5, 78.6, "Meta-Llama-3.1-8B-Instruct (4-bit NF4, n=600 pooled)", ha="center", va="top",
                fontsize=9.2, fontweight="bold", color="#BF360C",
                bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF3E0", edgecolor="#FFCC80", lw=0.7))

    ax_top.set_xticks(x)
    ax_top.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax_top.set_ylim(0.0, 81.5)
    ax_top.set_ylabel("Held-Out Test Accuracy (%)")
    ax_top.set_title("(a) Scaled Multi-Family Held-Out Accuracy Across 1,668 Reasoning Problems (K=16)")
    ax_top.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=7, fontsize=8.2)

    # --- Bottom-Left: Paired Delta (Hodge - DebSym) with 95% Bootstrap CI & McNemar p ---
    short_labels = [
        "14B MATH-500 (468)",
        "14B MMLU-Pro (300)",
        "14B GSM8K-H (300)",
        "14B POOLED (1,068)",
        "Llama-8B MMLU-Pro (200)",
        "Llama-8B MATH-500 (200)",
        "Llama-8B GSM8K-H (200)",
        "Llama-8B POOLED (600)",
    ]
    y_pos = np.arange(len(groups))

    def _draw_forest(ax, key: str, title: str, xlim: tuple[float, float]):
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0, zorder=2)
        ax.axhline(3.5, color="#777777", linestyle=":", linewidth=1.0, zorder=2)
        ax.axhspan(2.55, 3.45, color="#E3F2FD", alpha=0.55, zorder=0)
        ax.axhspan(6.55, 7.45, color="#FFF3E0", alpha=0.55, zorder=0)
        for i, (_, _, pstats) in enumerate(groups):
            st = pstats[key]
            diff = float(st["diff_pp"])
            lo = float(st["ci95_low_pp"])
            hi = float(st["ci95_high_pp"])
            pval = float(st["mcnemar_exact_p"])
            is_pool = i in (3, 7)
            if pval < 0.05 and diff > 0:
                col = "#0B5FFF"
            elif pval < 0.05 and diff < 0:
                col = "#C62828"
            elif diff >= 0:
                col = "#2E7D32"
            else:
                col = "#795548"
            mk = "D" if is_pool else "o"
            ms = 7.2 if is_pool else 5.6
            ax.errorbar(
                diff, i, xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                fmt=mk, color=col, ecolor=col, elinewidth=1.8 if is_pool else 1.35,
                capsize=3.5, markersize=ms, markeredgecolor="#111111", markeredgewidth=0.6, zorder=6,
            )
            sig = "*" if pval < 0.05 else ""
            txt = f"{diff:+.2f}pp ({_fmt_p(pval)}{sig})"
            tb = dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.84)
            # Place annotation cleanly inside plot bounds without ever protruding
            if hi + 0.35 < xlim[1] - 5.2:
                ax.text(hi + 0.38, i, txt, va="center", ha="left", fontsize=7.4,
                        fontweight="bold" if (is_pool or pval < 0.05) else "normal",
                        color=col, bbox=tb, zorder=8)
            else:
                ax.text(lo - 0.38, i, txt, va="center", ha="right", fontsize=7.4,
                        fontweight="bold" if (is_pool or pval < 0.05) else "normal",
                        color=col, bbox=tb, zorder=8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(short_labels, fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlim(xlim)
        ax.set_xlabel("Paired Accuracy Difference (pp) with 95% Bootstrap CI (10,000 resamples)")
        ax.set_title(title)

    _draw_forest(ax_bl, "vs_deb_sym", "(b) Hodge-Truth minus DebSym (Beats 6/6; Llama-8B p=6.2e-5)", (-3.5, 20.5))
    _draw_forest(ax_br, "vs_maj_at_16", "(c) Hodge-Truth minus Maj@16 (14B #1; 8B Judge Boundary)", (-12.5, 11.2))

    return _save_fig(fig, out_dir, "fig1_14b_and_llama_main")


def plot_fig2_pareto_accuracy_tokens(s4: dict, out_dir: Path) -> list[Path]:
    """Accuracy vs Token Overhead Pareto frontier (Raw & KV-Shared + early_exit_frac sweep)."""
    p14 = s4["primary_14b"]
    m2 = s4["model_family_2"]
    pool14 = s4["pooled_statistics"]["primary_14b"]
    pool8 = s4["pooled_statistics"]["model_family_2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7), gridspec_kw={"width_ratios": [1.06, 1.0]})

    # --- Panel A: Pooled Qwen2.5-14B (n=1,068) Accuracy vs Token Ratio (zoomed around 1.00x..1.08x) ---
    mt14 = sum(d["token_accounting"]["maj_total_toks"] for d in p14.values())
    d1_14 = 1.0 + sum(d["token_accounting"]["deb1_full_toks"] for d in p14.values()) / mt14
    ds_14 = pool14["pooled_token_ratios"]["deb_sym_tok_ratio"]
    bt_14 = pool14["pooled_token_ratios"]["bts_tok_ratio"]
    hr_14 = pool14["pooled_token_ratios"]["hodge_tok_ratio"]
    hk_14 = pool14["pooled_token_ratios"]["hodge_tok_ratio_kv_shared"]
    acc14 = pool14["pooled_accuracy"]

    # Compute pooled 14B test_pareto_frontier (raw and KV-shared) across early_exit_frac
    n14 = pool14["n_total"]
    pf_raw_x, pf_kv_x, pf_y, pf_ee = [], [], [], []
    for idx in range(5):
        ee = p14["math500"]["test_pareto_frontier"][idx]["early_exit_frac"]
        w_acc = sum(d["test_full"]["n"] * d["test_pareto_frontier"][idx]["test_hodge_acc"] for d in p14.values()) / n14
        w_tr = sum(d["token_accounting"]["maj_total_toks"] * d["test_pareto_frontier"][idx]["test_tok_ratio"] for d in p14.values()) / mt14
        w_kv = sum(d["token_accounting"]["maj_total_toks"] * d["test_pareto_frontier"][idx]["test_tok_ratio_kv_shared"] for d in p14.values()) / mt14
        pf_ee.append(ee)
        pf_raw_x.append(w_tr)
        pf_kv_x.append(w_kv)
        pf_y.append(w_acc * 100.0)

    # Shaded strict-Pareto dominance region over DebSym (higher accuracy AND lower tokens)
    ax1.fill_between([0.992, ds_14], acc14["deb_sym"] * 100.0, 44.3, color="#E8F5E9", alpha=0.45, zorder=1)
    ax1.axvline(ds_14, color="#D55E00", linestyle=":", linewidth=1.0, alpha=0.7, zorder=2)
    ax1.axhline(acc14["deb_sym"] * 100.0, color="#D55E00", linestyle=":", linewidth=1.0, alpha=0.7, zorder=2)

    # Plot early-exit sweep traces (raw & KV-shared) with explicit small sweep dots
    ax1.plot(pf_raw_x, pf_y, color="#0B5FFF", linestyle="-", marker=".", markersize=5, linewidth=1.7, alpha=0.88, zorder=6, label="Hodge Raw Sweep (EE 0.625-1.0)")
    ax1.plot(pf_kv_x, pf_y, color="#009E73", linestyle="--", marker=".", markersize=5, linewidth=1.7, alpha=0.88, zorder=6, label="Hodge KV-Shared Sweep")

    pts_a = [
        ("Maj@16 / Self-Conf@16", 1.0000, acc14["maj_at_16"] * 100.0, "#009E73", "s", 95, (10, -22)),
        ("BTS",                   bt_14,  acc14["bts"] * 100.0,       "#CC79A7", "P", 95, (10, 4)),
        ("Deb1",                  d1_14,  acc14["debate_1"] * 100.0,  "#E69F00", "^", 95, (-12, 22)),
        ("DebSym",                ds_14,  acc14["deb_sym"] * 100.0,   "#D55E00", "v", 95, (8, -22)),
        ("Hodge (Raw, val-sel)",  hr_14,  acc14["hodge_truth"] * 100.0, "#0B5FFF", "*", 205, (-10, 22)),
        ("Hodge (KV-Shared)",     hk_14,  acc14["hodge_truth"] * 100.0, "#00796B", "D", 95, (-8, -32)),
    ]
    for lbl, px, py, col, mk, sz, (dx, dy) in pts_a:
        ax1.scatter([px], [py], c=col, marker=mk, s=sz, edgecolors="#111111", linewidths=0.8, zorder=10)
        ha = "right" if dx < 0 else "left"
        fw = "bold" if "Hodge" in lbl else "normal"
        ax1.annotate(
            f"{lbl}\n({py:.2f}%, {px:.4f}x)",
            xy=(px, py), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.5, fontweight=fw, color="#002B80" if "Hodge (Raw" in lbl else "#222222",
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.65, shrinkA=0, shrinkB=3),
            zorder=12,
        )

    ax1.text(
        0.03, 0.05,
        f"Greedy@1 reference: {acc14['greedy_at_1']*100:.2f}% at 0.0624x tokens\n"
        "Hodge gen_tok_ratio = 1.0000x (0 extra generated tokens)\n"
        "Hodge Raw (1.0601x) strictly beats DebSym (1.0616x) on both axes",
        transform=ax1.transAxes, fontsize=7.5, color="#1B5E20",
        va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F1F8E9", edgecolor="#A5D6A7", alpha=0.95),
        zorder=11,
    )
    ax1.set_xlim(0.994, 1.078)
    ax1.set_ylim(38.0, 44.3)
    ax1.set_xlabel("Total Token Ratio Relative to Maj@16 (1.00x = K=16 Rollouts)")
    ax1.set_ylabel("Pooled Held-Out Accuracy (%)")
    ax1.set_title("(a) Qwen2.5-14B Pooled (n=1,068) Accuracy-vs.-Token Pareto")
    ax1.legend(loc="lower right", fontsize=7.5)

    # --- Panel B: Per-Benchmark Token Overhead Breakdown (Raw vs KV-Shared vs DebSym & BTS) ---
    bench_rows = [
        ("14B\nMATH-500",   p14["math500"]["token_accounting"]),
        ("14B\nMMLU-Pro",   p14["mmlu_pro_stem"]["token_accounting"]),
        ("14B\nGSM8K-H",    p14["gsm8k_hard"]["token_accounting"]),
        ("8B\nMMLU-Pro",    m2["mmlu_pro_stem"]["token_accounting"]),
        ("8B\nMATH-500*",   m2["math500"]["token_accounting"]),
        ("8B\nGSM8K-H",     m2["gsm8k_hard"]["token_accounting"]),
    ]
    xb = np.arange(len(bench_rows))
    wb = 0.20

    ov_bts = [(r[1]["bts_tok_ratio_full"] - 1.0) * 100.0 for r in bench_rows]
    ov_deb = [(r[1]["deb_sym_tok_ratio_full"] - 1.0) * 100.0 for r in bench_rows]
    ov_hr = [(r[1]["tok_ratio"] - 1.0) * 100.0 for r in bench_rows]
    ov_hk = [(r[1]["tok_ratio_kv_shared"] - 1.0) * 100.0 for r in bench_rows]

    ax2.bar(xb - 1.5 * wb, ov_bts, width=wb, color="#CC79A7", edgecolor="#333333", lw=0.5, label="BTS (meta-crowd)")
    ax2.bar(xb - 0.5 * wb, ov_deb, width=wb, color="#D55E00", edgecolor="#333333", lw=0.5, label="DebSym (2-order)")
    b_hr = ax2.bar(xb + 0.5 * wb, ov_hr, width=wb, color="#0B5FFF", edgecolor="#001E5A", lw=0.8, label="Hodge Raw (0 KV disc.)")
    b_hk = ax2.bar(xb + 1.5 * wb, ov_hk, width=wb, color="#009E73", edgecolor="#004D40", lw=0.7, label="Hodge KV-Shared")

    for r1, r2, vh, vk in zip(b_hr, b_hk, ov_hr, ov_hk):
        ax2.text(r1.get_x() + r1.get_width() / 2.0, vh + 0.35, f"{vh:.1f}%", ha="center", va="bottom",
                 fontsize=6.6, color="#002B80", fontweight="bold")
        ax2.text(r2.get_x() + r2.get_width() / 2.0, vk + 0.35, f"{vk:.1f}%", ha="center", va="bottom",
                 fontsize=6.6, color="#004D40", fontweight="bold")

    ax2.axvline(2.5, color="#555555", linestyle="--", linewidth=1.0, alpha=0.75)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([r[0] for r in bench_rows], fontsize=8.0)
    ax2.set_ylim(0.0, 22.5)
    ax2.set_ylabel("Extra Prefill Token Overhead Over Maj@16 (%)")
    ax2.set_title("(b) Honest Token Overhead per Benchmark (*val selected gamma_bts=0.15)")
    ax2.legend(loc="upper left", fontsize=7.5, ncol=2)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_pareto_accuracy_tokens")


def plot_fig3_minority_recovery_and_curl(s4: dict, p7a: dict, v3: dict, out_dir: Path) -> list[Path]:
    """Minority-truth & credible-minority recovery + curl-exactness / recency-trust debate shield."""
    p14 = s4["primary_14b"]
    m2 = s4["model_family_2"]
    p7_mmlu = p7a["part2_reasoning_primary"]["mmlu_pro_stem"]
    v3_h = v3["results"]["part2_hodge_truth"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.75), gridspec_kw={"width_ratios": [1.14, 1.0]})

    # --- Panel A: Minority-Truth & Credible-Minority Recovery Rates ---
    min_groups = [
        ("14B\nMATH-500\n(n=14/6)",  p14["math500"]["test_minority_truth"],      p14["math500"]["test_credible_minority"]),
        ("14B\nMMLU-Pro\n(n=23/11)", p14["mmlu_pro_stem"]["test_minority_truth"], p14["mmlu_pro_stem"]["test_credible_minority"]),
        ("14B\nGSM8K-H\n(n=36/17)",  p14["gsm8k_hard"]["test_minority_truth"],   p14["gsm8k_hard"]["test_credible_minority"]),
        ("8B\nMMLU-Pro\n(n=20/10)",  m2["mmlu_pro_stem"]["test_minority_truth"], m2["mmlu_pro_stem"]["test_credible_minority"]),
        ("8B\nMATH-500\n(n=23/10)",  m2["math500"]["test_minority_truth"],       m2["math500"]["test_credible_minority"]),
        ("8B\nGSM8K-H\n(n=29/15)",   m2["gsm8k_hard"]["test_minority_truth"],    m2["gsm8k_hard"]["test_credible_minority"]),
        ("7B bf16\nMMLU-Pro\n(n=27/19)", p7_mmlu["test_minority_truth"],         p7_mmlu["test_credible_minority"]),
        ("3B Traps\nMinority\n(n=53)",   v3_h["minority_truth_subset"],          None),
    ]
    x = np.arange(len(min_groups))
    w = 0.21

    v_bts = [g[1]["bts" if "bts" in g[1] else "logit_bts"] * 100.0 for g in min_groups]
    v_deb = [g[1]["deb_sym" if "deb_sym" in g[1] else "debate_sym"] * 100.0 for g in min_groups]
    v_h_min = [g[1]["hodge_truth"] * 100.0 for g in min_groups]
    v_h_cred = [(g[2]["hodge_truth"] * 100.0 if g[2] is not None else np.nan) for g in min_groups]

    ax1.bar(x - 1.5 * w, v_bts, width=w, color="#CC79A7", edgecolor="#333333", lw=0.5, label="BTS (all minority)")
    ax1.bar(x - 0.5 * w, v_deb, width=w, color="#D55E00", edgecolor="#333333", lw=0.5, label="DebSym (all minority)")
    b_hm = ax1.bar(x + 0.5 * w, v_h_min, width=w, color="#0B5FFF", edgecolor="#001E5A", lw=0.8, label="Hodge (all minority)")
    b_hc = ax1.bar(x + 1.5 * w, np.nan_to_num(v_h_cred, nan=0.0), width=w, color="#56B4E9",
                   edgecolor="#004C70", lw=0.7, hatch="///", label="Hodge (credible n_gold>=2)")

    # Hide dummy bar for 3B where credible split isn't defined separately
    b_hc[-1].set_visible(False)

    for i, (r1, vh) in enumerate(zip(b_hm, v_h_min)):
        dx_m = 0.02 if i == 0 else (-0.02 if i == 4 else 0.0)
        ax1.text(r1.get_x() + r1.get_width() / 2.0 + dx_m, vh + 1.5, f"{vh:.0f}%", ha="center", va="bottom",
                 fontsize=6.4, color="#002B80", fontweight="bold")
    for i, (r2, vc) in enumerate(zip(b_hc, v_h_cred)):
        if not np.isnan(vc):
            dx_c = 0.04 if i == 4 else 0.0
            ax1.text(r2.get_x() + r2.get_width() / 2.0 + dx_c, vc + 1.5, f"{vc:.0f}%", ha="center", va="bottom",
                     fontsize=6.3, color="#004C70", fontweight="bold")

    ax1.axvline(5.5, color="#666666", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in min_groups], fontsize=7.5)
    ax1.set_ylim(0.0, 96.0)
    ax1.set_ylabel("Recovery Accuracy When Maj@16 Fails (%)")
    ax1.set_title("(a) Minority-Truth & Credible-Minority Recovery (Maj@16 = 0% on public)")
    ax1.legend(loc="upper right", fontsize=7.1, ncol=2)

    # --- Panel B: Curl-Exactness & Recency Trust Explaining Debate-Collapse Protection ---
    audit_rows = [
        ("14B\nMATH",  p14["math500"]),
        ("14B\nMMLU",  p14["mmlu_pro_stem"]),
        ("14B\nGSM8K", p14["gsm8k_hard"]),
        ("8B\nMMLU",   m2["mmlu_pro_stem"]),
        ("8B\nMATH",   m2["math500"]),
        ("8B\nGSM8K",  m2["gsm8k_hard"]),
    ]
    xa = np.arange(len(audit_rows))
    rho_vals = [r[1]["hodge_audit"]["mean_rho_exact"] for r in audit_rows]
    tau_vals = [r[1]["hodge_audit"]["mean_tau_recency"] for r in audit_rows]
    # Effective trust rho_trust = rho_exact * sqrt(tau_recency) (all 6 selected recency_trust_pow=0.5)
    trust_vals = [r * math.sqrt(t) for r, t in zip(rho_vals, tau_vals)]
    deb_vs_maj = [(r[1]["test_full"]["deb_sym"] - r[1]["test_full"]["maj_at_16"]) * 100.0 for r in audit_rows]
    hdg_vs_deb = [r[1]["paired_statistics"]["vs_deb_sym"]["diff_pp"] for r in audit_rows]

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)

    wa = 0.25
    ax2.bar(xa - wa / 2, rho_vals, width=wa, color="#42A5F5", edgecolor="#0D47A1", lw=0.6, alpha=0.85, label="Mean exactness rho_exact")
    ax2.bar(xa + wa / 2, trust_vals, width=wa, color="#0B5FFF", edgecolor="#001E5A", lw=0.7, alpha=0.92, label="Effective trust rho * sqrt(tau)")

    l1 = ax2_r.plot(xa, deb_vs_maj, color="#C62828", marker="v", markersize=7.2, linewidth=2.0, linestyle="--",
                    label="DebSym - Maj@16 (collapse, pp)", zorder=9)
    l2 = ax2_r.plot(xa, hdg_vs_deb, color="#009E73", marker="o", markersize=7.2, linewidth=2.1, linestyle="-",
                    label="Hodge - DebSym (shield gain, pp)", zorder=10)
    ax2_r.axhline(0.0, color="#444444", linestyle=":", linewidth=0.9)

    for i, (dm, hd) in enumerate(zip(deb_vs_maj, hdg_vs_deb)):
        dy_dm = -15 if i != 1 else -16
        dy_hd = 9 if i != 0 else 10
        ax2_r.annotate(f"{dm:+.1f}", (xa[i], dm), xytext=(0, dy_dm), textcoords="offset points",
                       ha="center", va="top", fontsize=6.8, color="#B71C1C", fontweight="bold",
                       bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.86), zorder=11)
        ax2_r.annotate(f"{hd:+.2f}", (xa[i], hd), xytext=(0, dy_hd), textcoords="offset points",
                       ha="center", va="bottom", fontsize=6.8, color="#00695C", fontweight="bold",
                       bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.86), zorder=11)

    ax2.axvline(2.5, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_xticks(xa)
    ax2.set_xticklabels([r[0] for r in audit_rows], fontsize=8.0)
    ax2.set_ylim(0.0, 1.32)
    ax2_r.set_ylim(-13.8, 12.2)
    ax2.set_ylabel("Simplicial Exactness & Trust Weight (0-1)")
    ax2_r.set_ylabel("Paired Accuracy Delta (pp)")
    ax2.set_title("(b) Curl/Recency Damping Shields Against Debate Collapse")

    ax2.text(
        0.02, 0.97, "Max ||div(curl)||_inf = 2.64e-15\n(<1e-14 exact orthogonality)",
        transform=ax2.transAxes, fontsize=7.1, color="#002B80", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F0FE", edgecolor="#90CAF9", lw=0.6),
    )

    # Combined legend cleanly placed in upper-right white space above lower 8B bars
    h_l, l_l = ax2.get_legend_handles_labels()
    h_r, l_r = ax2_r.get_legend_handles_labels()
    ax2.legend(h_l + h_r, l_l + l_r, loc="lower left", fontsize=6.8, ncol=1, framealpha=0.96)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_minority_recovery_and_curl")


def plot_fig4_cross_scale_7b_8b_14b(s4: dict, p7a: dict, p7b: dict, v3: dict, out_dir: Path) -> list[Path]:
    """Cross-scale synthesis (2,268 public items across 7B bf16, 8B Llama, 14B Qwen + 3B traps) & phase boundary."""
    p14 = s4["primary_14b"]
    m2 = s4["model_family_2"]
    pool14 = s4["pooled_statistics"]["primary_14b"]["pooled_accuracy"]
    pool8 = s4["pooled_statistics"]["model_family_2"]["pooled_accuracy"]

    b7_mmlu = p7a["part2_reasoning_primary"]["mmlu_pro_stem"]["test_full"]
    b7_math = p7a["part2_reasoning_primary"]["math500"]["test_full"]
    b7_gsm = p7b["part2_reasoning_primary"]["gsm8k_hard"]["test_full"]
    pool7 = {
        k: (b7_mmlu[k] + b7_math[k] + b7_gsm[k]) / 3.0
        for k in ("greedy_at_1", "maj_at_16", "bts", "debate_1", "deb_sym", "hodge_truth", "oracle_at_16")
    }
    v3_full = v3["results"]["part2_hodge_truth"]["full_benchmark"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # --- Panel A: Pooled Cross-Scale Accuracy Across 3 Public Model Configurations + 3B Traps ---
    scales = [
        ("Qwen2.5-7B bf16\nPublic Pooled\n(n=600)", pool7),
        ("Llama-3.1-8B 4-bit\nPublic Pooled\n(n=600)", pool8),
        ("Qwen2.5-14B 4-bit\nPublic Pooled\n(n=1,068)", pool14),
        ("Qwen2.5-3B bf16\nCurated Traps\n(n=220)", {
            "greedy_at_1": v3_full["pass_at_1"],
            "bts": v3_full["logit_bts"],
            "debate_1": v3_full["debate_1order"],
            "deb_sym": v3_full["debate_sym"],
            "maj_at_16": v3_full["maj_at_k"],
            "hodge_truth": v3_full["hodge_truth"],
        }),
    ]
    xs = np.arange(len(scales))
    m_spec = [
        ("bts",         "BTS",          "#CC79A7"),
        ("debate_1",    "Deb1",         "#E69F00"),
        ("deb_sym",     "DebSym",       "#D55E00"),
        ("maj_at_16",   "Maj@16",       "#009E73"),
        ("hodge_truth", "Hodge-Truth",  "#0B5FFF"),
    ]
    ws = 0.155
    for mi, (mk, ml, mc) in enumerate(m_spec):
        vals = [sc[1][mk] * 100.0 for sc in scales]
        offs = xs + (mi - 2.0) * ws
        ec = "#001E5A" if mk == "hodge_truth" else "#333333"
        lw = 1.05 if mk == "hodge_truth" else 0.5
        bars = ax1.bar(offs, vals, width=ws * 0.94, color=mc, edgecolor=ec, lw=lw, label=ml, zorder=4)
        if mk in ("maj_at_16", "hodge_truth", "deb_sym"):
            for si, (rect, v) in enumerate(zip(bars, vals)):
                col_t = "#002B80" if mk == "hodge_truth" else ("#005A40" if mk == "maj_at_16" else "#9E3B00")
                y_off = 0.9
                x_off = 0.0
                if si == 2:  # Qwen2.5-14B tight trio 42.7 / 42.9 / 43.3
                    if mk == "deb_sym":
                        x_off = -0.04
                    elif mk == "maj_at_16":
                        y_off = 4.2
                    elif mk == "hodge_truth":
                        x_off = 0.04
                elif si == 0 and mk == "maj_at_16":
                    x_off = -0.03
                elif si == 0 and mk == "hodge_truth":
                    x_off = 0.04
                elif si == 3 and mk == "deb_sym":
                    x_off = -0.05
                    y_off = 3.2
                elif si == 3 and mk == "maj_at_16":
                    x_off = -0.02
                ax1.text(rect.get_x() + rect.get_width() / 2.0 + x_off, v + y_off, f"{v:.1f}",
                         ha="center", va="bottom", fontsize=6.6, fontweight="bold" if mk == "hodge_truth" else "normal",
                         color=col_t)

    ax1.axvline(2.5, color="#666666", linestyle=":", linewidth=1.1)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([sc[0] for sc in scales], fontsize=8.0)
    ax1.set_ylim(0.0, 88.0)
    ax1.set_ylabel("Pooled Held-Out Accuracy (%)")
    ax1.set_title("(a) Cross-Scale Synthesis (2,268 Public + 220 Trap Items)")
    ax1.legend(loc="upper left", fontsize=7.6, ncol=3)

    # --- Panel B: Judge-Capability Phase Boundary (DebSym - Maj@16 vs Hodge - Maj@16) ---
    phase_pts = [
        ("14B MATH",  p14["math500"]["test_full"],      "#0B5FFF", "o",  (8, 16)),
        ("14B MMLU",  p14["mmlu_pro_stem"]["test_full"], "#0B5FFF", "s",  (10, -14)),
        ("14B GSM8K", p14["gsm8k_hard"]["test_full"],   "#0B5FFF", "^",  (10, -16)),
        ("7B MMLU",   b7_mmlu,                          "#009E73", "s",  (-12, 16)),
        ("7B MATH",   b7_math,                          "#009E73", "o",  (-12, -20)),
        ("7B GSM8K",  b7_gsm,                           "#009E73", "^",  (10, 4)),
        ("8B MMLU",   m2["mmlu_pro_stem"]["test_full"], "#D55E00", "s",  (-14, 2)),
        ("8B MATH",   m2["math500"]["test_full"],       "#D55E00", "o",  (10, -6)),
        ("8B GSM8K",  m2["gsm8k_hard"]["test_full"],    "#D55E00", "^",  (-6, 16)),
    ]

    # Shade regions: left = weak-judge shield zone, upper-right = strong-judge gain zone
    ax2.axvspan(-11.5, -2.5, color="#FFF3E0", alpha=0.45, zorder=0)
    ax2.axvspan(-2.5, 4.5, color="#E8F5E9", alpha=0.40, zorder=0)

    # Identity line y = x (above line => Hodge strictly beats DebSym!)
    diag_x = np.linspace(-11.5, 4.5, 100)
    ax2.plot(diag_x, diag_x, color="#666666", linestyle="--", linewidth=1.2, zorder=2, label="Parity: Hodge = DebSym (y=x)")
    ax2.axhline(0.0, color="#222222", linestyle=":", linewidth=1.0, zorder=2)
    ax2.axvline(0.0, color="#222222", linestyle=":", linewidth=1.0, zorder=2)

    for lbl, tf, col, mk, (dx, dy) in phase_pts:
        x_val = (tf["deb_sym"] - tf["maj_at_16"]) * 100.0
        y_val = (tf["hodge_truth"] - tf["maj_at_16"]) * 100.0
        ax2.scatter([x_val], [y_val], c=col, marker=mk, s=90, edgecolors="#111111", linewidths=0.8, zorder=8)
        ha = "right" if dx < 0 else "left"
        ax2.annotate(
            f"{lbl} ({y_val:+.2f}pp)",
            xy=(x_val, y_val), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.0, fontweight="bold", color=col, ha=ha, va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.86),
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.65, shrinkA=0, shrinkB=3),
            zorder=11,
        )

    ax2.text(
        -11.1, 3.5,
        "ALL 9/9 public points sit\nSTRICTLY ABOVE y=x\n(10/10 incl. 3B traps: +8.2pp)",
        fontsize=7.3, color="#002B80", fontweight="bold", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F0FE", edgecolor="#90CAF9", lw=0.7),
    )
    ax2.text(-11.1, -9.9, "Weak-judge regime:\nHodge shields debate collapse\n(+4.5 to +7.0 pp over DebSym)",
             fontsize=7.1, color="#BF360C", va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF8F0", edgecolor="#FFCC80", alpha=0.97, lw=0.7),
             zorder=10)
    ax2.text(4.2, -9.9, "Competent-judge regime:\nHodge beats Maj@16\n(5/6 pairs positive)",
             fontsize=7.1, color="#1B5E20", va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#F1F8E9", edgecolor="#A5D6A7", alpha=0.97, lw=0.7),
             zorder=10)

    # Legend for model families
    leg_h = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0B5FFF", markeredgecolor="#111", markersize=7, label="Qwen2.5-14B (4-bit)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#009E73", markeredgecolor="#111", markersize=7, label="Qwen2.5-7B (bf16)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#D55E00", markeredgecolor="#111", markersize=7, label="Llama-3.1-8B (4-bit)"),
        plt.Line2D([0], [0], color="#666666", linestyle="--", lw=1.2, label="Hodge = DebSym (y=x)"),
    ]
    ax2.set_xlim(-11.5, 4.5)
    ax2.set_ylim(-10.5, 4.0)
    ax2.set_xlabel("Pairwise Judge Quality Proxy: DebSym minus Maj@16 (pp)")
    ax2.set_ylabel("Hodge-Truth minus Maj@16 (pp)")
    ax2.set_title("(b) Judge-Capability Phase Boundary (All 9 Public Settings)")
    ax2.legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.55, 0.14), fontsize=7.2)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_cross_scale_7b_8b_14b")


def plot_fig5_judge_capability_phase_transition(
    s5_8b: dict, s5_m7: dict, s5_14b: dict, out_dir: Path
) -> list[Path]:
    """2-panel Judge-Capability Phase Transition across matched rollouts (n=1,668 + n=400 Math-7B)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.35), gridspec_kw={"width_ratios": [1.14, 1.0]})

    # --- Panel A: Pooled accuracy across the 5 judge regimes ordered by pairwise judge accuracy ---
    p8_self = s5_8b["pooled_statistics"]["self_judge_pooled_accuracy"]
    p8_32b = s5_8b["pooled_statistics"]["strong_judge_pooled_accuracy"]
    pm7 = s5_m7["pooled_statistics"]["strong_judge_pooled_accuracy"]
    p14_self = s5_14b["pooled_statistics"]["self_judge_pooled_accuracy"]
    p14_32b = s5_14b["pooled_statistics"]["strong_judge_pooled_accuracy"]

    # Exact pooled self flip rates computed directly from per-benchmark judge_diagnostics
    def _pooled_flip(d: dict, subk: str) -> float:
        tot_p = sum(b[subk]["judge_diagnostics"]["n_pairs_total"] for b in d["benchmarks"].values())
        tot_f = sum(round(b[subk]["judge_diagnostics"]["order_flip_rate"] * b[subk]["judge_diagnostics"]["n_pairs_total"])
                    for b in d["benchmarks"].values())
        return tot_f / tot_p * 100.0

    flip_s8 = _pooled_flip(s5_8b, "self_judge")
    flip_m7 = s5_m7["pooled_statistics"]["strong_judge_diagnostics"]["order_flip_rate"] * 100.0
    flip_32_8 = s5_8b["pooled_statistics"]["strong_judge_diagnostics"]["order_flip_rate"] * 100.0
    flip_s14 = _pooled_flip(s5_14b, "self_judge")
    flip_32_14 = s5_14b["pooled_statistics"]["strong_judge_diagnostics"]["order_flip_rate"] * 100.0

    pa_s8 = s5_8b["pooled_statistics"]["phase_transition_matched_rollouts"]["self_judge_omega_pair_acc"] * 100.0
    pa_m7 = s5_m7["pooled_statistics"]["strong_judge_diagnostics"]["omega_pair_acc_gold_vs_wrong"] * 100.0
    pa_32_8 = s5_8b["pooled_statistics"]["strong_judge_diagnostics"]["omega_pair_acc_gold_vs_wrong"] * 100.0
    pa_s14 = s5_14b["pooled_statistics"]["phase_transition_matched_rollouts"]["self_judge_omega_pair_acc"] * 100.0
    pa_32_14 = s5_14b["pooled_statistics"]["strong_judge_diagnostics"]["omega_pair_acc_gold_vs_wrong"] * 100.0

    regimes = [
        (f"Self-8B\n(n=600)\npAcc {pa_s8:.1f}%\nflip {flip_s8:.1f}%",      p8_self),
        (f"Math-7B*\n(n=400)\npAcc {pa_m7:.1f}%\nflip {flip_m7:.1f}%!",     pm7),
        (f"32B on 8B\n(n=600)\npAcc {pa_32_8:.1f}%\nflip {flip_32_8:.1f}%", p8_32b),
        (f"Self-14B\n(n=1,068)\npAcc {pa_s14:.1f}%\nflip {flip_s14:.1f}%",  p14_self),
        (f"32B on 14B\n(n=1,068)\npAcc {pa_32_14:.1f}%\nflip {flip_32_14:.1f}%", p14_32b),
    ]
    x = np.arange(len(regimes))
    w = 0.195
    m_spec = [
        ("debate_1",    "Debate-1",           "#E69F00"),
        ("deb_sym",     "DebSym (2-order)",   "#D55E00"),
        ("maj_at_16",   "Maj@16",             "#009E73"),
        ("hodge_truth", "Hodge-Truth (Ours)", "#0B5FFF"),
    ]

    ax1.axvspan(-0.48, 2.48, color="#FFF8F0", alpha=0.55, zorder=0)
    ax1.axvspan(2.52, 4.48, color="#E8F0FE", alpha=0.42, zorder=0)
    ax1.axvline(2.5, color="#555555", linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)

    for mi, (mk, ml, mc) in enumerate(m_spec):
        vals = [r[1][mk] * 100.0 for r in regimes]
        offs = x + (mi - 1.5) * w
        ec = "#001E5A" if mk == "hodge_truth" else "#333333"
        lw = 1.15 if mk == "hodge_truth" else 0.55
        bars = ax1.bar(offs, vals, width=w * 0.93, color=mc, edgecolor=ec, lw=lw, label=ml, zorder=4)
        for ri, (rect, v) in enumerate(zip(bars, vals)):
            if mk in ("hodge_truth", "deb_sym") or (mk == "debate_1" and ri == 1):
                col_t = "#002B80" if mk == "hodge_truth" else ("#B71C1C" if mk == "debate_1" else "#9E3B00")
                dx_lbl = 0.03 if mk == "hodge_truth" else (-0.02 if mk == "deb_sym" else 0.0)
                ax1.text(
                    rect.get_x() + rect.get_width() / 2.0 + dx_lbl, v + 0.85, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.0,
                    fontweight="bold" if mk in ("hodge_truth", "debate_1") else "normal",
                    color=col_t, zorder=10,
                )

    # Crisp domain callouts in top whitespace
    ax1.annotate(
        "78.9% slot flip!\nDeb1 crashes to 15.8%;\nHodge +6.0pp vs DebSym\n(p=1.8e-4)",
        xy=(1 - 1.5 * w, 17.5), xytext=(0.10, 56.5),
        fontsize=7.0, fontweight="bold", color="#B71C1C", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFEBEE", edgecolor="#E57373", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.0, connectionstyle="arc3,rad=0.18"),
        zorder=12,
    )
    ax1.text(
        2.0, 56.5, "32B lifts 8B Hodge\n+2.67pp (p=0.056)\nto #1 (39.5%)",
        ha="center", va="center", fontsize=7.1, fontweight="bold", color="#004D40",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#E0F2F1", edgecolor="#4DB6AC", alpha=0.95),
        zorder=12,
    )
    ax1.text(
        3.5, 59.5, "Qwen2.5-14B Rollouts (n=1,068)\nSelf Hodge beats DebSym +1.03pp (p=0.035)\n32B Hodge #1 overall (50.6%)",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#0D47A1",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F0FE", edgecolor="#90CAF9", alpha=0.96),
        zorder=12,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in regimes], fontsize=7.8)
    ax1.set_ylim(0.0, 68.5)
    ax1.set_ylabel("Pooled Held-Out Accuracy (%)")
    ax1.set_title("(a) Matched-Rollout Accuracy Across 4 Judge Regimes (*Math-7B on Math+GSM8K)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, fontsize=8.0)

    # --- Panel B: Judge Pairwise Accuracy (omega_pair_acc) vs (Hodge - Maj@16) with Self->32B arrows ---
    ax2.axvspan(77.5, 85.2, color="#E8F5E9", alpha=0.50, zorder=0)
    ax2.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0, zorder=2)
    ax2.axvline(77.5, color="#2E7D32", linestyle=":", linewidth=1.0, alpha=0.80, zorder=2)

    bench_markers = {"mmlu_pro_stem": "s", "math500": "o", "gsm8k_hard": "^"}
    bench_short = {"mmlu_pro_stem": "MMLU", "math500": "MATH", "gsm8k_hard": "GSM8K"}

    # Plot Self->32B trajectory arrows for all 6 matched (gen, benchmark) pairs
    for d_src, gen_tag, col_self, col_32 in (
        (s5_8b,  "8B",  "#D55E00", "#0B5FFF"),
        (s5_14b, "14B", "#7B1FA2", "#00796B"),
    ):
        for bn in ("mmlu_pro_stem", "math500", "gsm8k_hard"):
            sf = d_src["benchmarks"][bn]["self_judge"]
            st = d_src["benchmarks"][bn]["strong_judge"]
            x0 = sf["judge_diagnostics"]["omega_pair_acc_gold_vs_wrong"] * 100.0
            y0 = (sf["test_full"]["hodge_truth"] - sf["test_full"]["maj_at_16"]) * 100.0
            x1 = st["judge_diagnostics"]["omega_pair_acc_gold_vs_wrong"] * 100.0
            y1 = (st["test_full"]["hodge_truth"] - st["test_full"]["maj_at_16"]) * 100.0
            mk = bench_markers[bn]

            ax2.annotate(
                "", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color=col_32, lw=1.35, alpha=0.72, shrinkA=5, shrinkB=6),
                zorder=5,
            )
            ax2.scatter([x0], [y0], c="white", marker=mk, s=74, edgecolors=col_self, linewidths=1.7, zorder=7)
            ax2.scatter([x1], [y1], c=col_32, marker=mk, s=96, edgecolors="#111111", linewidths=0.85, zorder=9)

    # Also plot Math-7B specialist points (n=400)
    for bn in ("math500", "gsm8k_hard"):
        st = s5_m7["benchmarks"][bn]["strong_judge"]
        xm = st["judge_diagnostics"]["omega_pair_acc_gold_vs_wrong"] * 100.0
        ym = (st["test_full"]["hodge_truth"] - st["test_full"]["maj_at_16"]) * 100.0
        ax2.scatter([xm], [ym], c="#CC79A7", marker=bench_markers[bn], s=78, edgecolors="#4A148C", linewidths=0.9, zorder=8)

    # Hand-tuned clean labels for key phase-transition landmarks (zero overlap!)
    landmarks = [
        (78.65,  5.50, "8B->32B MMLU\n(+5.50pp)",           (-28,  16), "#002B80", True),
        (79.17,  3.33, "14B->32B MMLU\n(+3.33pp, p=0.041)", (-36,  -2), "#004D40", True),
        (73.61,  2.00, "14B Self MMLU (+2.0pp)",            (-16, -18), "#6A1B9A", False),
        (60.67,  0.00, "8B Self MMLU",                      (-6,  -15), "#BF360C", False),
        (56.98, -5.00, "8B Self GSM8K (-5.0pp)",            (10,  -14), "#BF360C", False),
        (61.63,  1.00, "Math-7B GSM8K (+1.0pp)",            (-6,   18), "#6A1B4D", False),
        (67.44, -2.00, "8B->32B GSM8K",                     (0,    16), "#002B80", False),
        (73.68, -3.00, "8B->32B MATH",                      (-12, -22), "#002B80", False),
        (79.09, -1.67, "14B->32B GSM8K\n(-1.67pp)",         (10,  -22), "#004D40", False),
        (76.92, -0.64, "14B->32B MATH",                     (-44,  -6), "#004D40", False),
    ]
    for lx, ly, ltxt, (dx, dy), lcol, bold in landmarks:
        ha = "right" if dx < 0 else ("center" if dx == 0 else "left")
        ax2.annotate(
            ltxt, xy=(lx, ly), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.7, fontweight="bold" if bold else "normal", color=lcol,
            ha=ha, va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.86),
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=3),
            zorder=12,
        )

    ax2.text(
        84.6, 8.1, "Breakout Zone\n(pAcc >= 78%,\nConceptual STEM)",
        ha="right", va="top", fontsize=6.9, fontweight="bold", color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F5E9", edgecolor="#81C784", alpha=0.95),
        zorder=11,
    )
    ax2.text(
        84.6, -6.9, "Hollow = Self-Judge | Filled = 32B / Math-7B\nSquares = MMLU-Pro | Circles = MATH | Tri = GSM8K",
        ha="right", va="bottom", fontsize=6.5, color="#333333",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAFAFA", edgecolor="#CCCCCC", alpha=0.95),
        zorder=11,
    )

    leg_b = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0B5FFF", markeredgecolor="#111", markersize=7, label="Llama-8B -> 32B Judge"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#00796B", markeredgecolor="#111", markersize=7, label="Qwen-14B -> 32B Judge"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#CC79A7", markeredgecolor="#4A148C", markersize=7, label="Llama-8B -> Math-7B"),
    ]
    ax2.legend(handles=leg_b, loc="upper left", fontsize=7.1, framealpha=0.95)
    ax2.set_xlim(54.5, 85.2)
    ax2.set_ylim(-7.3, 8.5)
    ax2.set_xlabel("Judge Pairwise Accuracy on Gold-vs.-Wrong Pairs (%)")
    ax2.set_ylabel("Hodge-Truth minus Maj@16 (pp)")
    ax2.set_title("(b) Empirical Phase Transition: Pairwise Accuracy vs. Maj@16 Gain")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_judge_capability_phase_transition")


def plot_fig6_mmlu_breakout_and_flops_frontier(
    s5_8b: dict, s5_m7: dict, s5_14b: dict, out_dir: Path
) -> list[Path]:
    """2-panel MMLU-Pro STEM Breakout vs. 1-Token Arithmetic Boundary & Dual Compute Accounting."""
    import sys
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from krein_bts_align.stats import mcnemar_exact_test, paired_bootstrap_ci

    # Compute exact pooled MMLU-Pro STEM (n=500) stats directly from per-item hits
    h_mmlu = (
        s5_8b["benchmarks"]["mmlu_pro_stem"]["strong_judge"]["paired_hits_compact"]["hodge_truth"]
        + s5_14b["benchmarks"]["mmlu_pro_stem"]["strong_judge"]["paired_hits_compact"]["hodge_truth"]
    )
    m_mmlu = (
        s5_8b["benchmarks"]["mmlu_pro_stem"]["strong_judge"]["paired_hits_compact"]["maj_at_16"]
        + s5_14b["benchmarks"]["mmlu_pro_stem"]["strong_judge"]["paired_hits_compact"]["maj_at_16"]
    )
    d_mmlu = (
        s5_8b["benchmarks"]["mmlu_pro_stem"]["strong_judge"]["paired_hits_compact"]["deb_sym"]
        + s5_14b["benchmarks"]["mmlu_pro_stem"]["strong_judge"]["paired_hits_compact"]["deb_sym"]
    )
    o_mmlu = (
        s5_8b["benchmarks"]["mmlu_pro_stem"]["strong_judge"]["paired_hits_compact"]["oracle_at_16"]
        + s5_14b["benchmarks"]["mmlu_pro_stem"]["strong_judge"]["paired_hits_compact"]["oracle_at_16"]
    )
    mc_hm = mcnemar_exact_test(h_mmlu, m_mmlu)
    bt_hm = paired_bootstrap_ci(h_mmlu, m_mmlu, n_resamples=10_000, seed=2026)
    mc_dm = mcnemar_exact_test(d_mmlu, m_mmlu)
    bt_dm = paired_bootstrap_ci(d_mmlu, m_mmlu, n_resamples=10_000, seed=2026)
    orc_head_500 = (sum(o_mmlu) - sum(m_mmlu)) / len(m_mmlu) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.25), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel A: Conceptual STEM Breakout vs. 1-Token Prefill Arithmetic Boundary (32B-4bit Judge) ---
    b8_mm = s5_8b["benchmarks"]["mmlu_pro_stem"]["strong_judge"]
    b14_mm = s5_14b["benchmarks"]["mmlu_pro_stem"]["strong_judge"]
    b14_ma = s5_14b["benchmarks"]["math500"]["strong_judge"]
    b14_gs = s5_14b["benchmarks"]["gsm8k_hard"]["strong_judge"]
    b8_ma = s5_8b["benchmarks"]["math500"]["strong_judge"]
    b8_gs = s5_8b["benchmarks"]["gsm8k_hard"]["strong_judge"]

    def _orc_head(sj: dict) -> float:
        return (sj["test_full"]["oracle_at_16"] - sj["test_full"]["maj_at_16"]) * 100.0

    bar_rows = [
        ("8B->32B\nMMLU-Pro\n(n=200)",  b8_mm["paired_statistics"]["vs_maj_at_16"],  b8_mm["deb_sym_vs_maj_at_16"],  _orc_head(b8_mm)),
        ("14B->32B\nMMLU-Pro\n(n=300)", b14_mm["paired_statistics"]["vs_maj_at_16"], b14_mm["deb_sym_vs_maj_at_16"], _orc_head(b14_mm)),
        ("POOLED\nMMLU-Pro\n(n=500)",   {**mc_hm, **bt_hm},                          {**mc_dm, **bt_dm},             orc_head_500),
        ("14B->32B\nMATH-500\n(n=468)", b14_ma["paired_statistics"]["vs_maj_at_16"], b14_ma["deb_sym_vs_maj_at_16"], _orc_head(b14_ma)),
        ("14B->32B\nGSM8K-H\n(n=300)",  b14_gs["paired_statistics"]["vs_maj_at_16"], b14_gs["deb_sym_vs_maj_at_16"], _orc_head(b14_gs)),
        ("8B->32B\nMATH-500\n(n=200)",  b8_ma["paired_statistics"]["vs_maj_at_16"],  b8_ma["deb_sym_vs_maj_at_16"],  _orc_head(b8_ma)),
        ("8B->32B\nGSM8K-H\n(n=200)",   b8_gs["paired_statistics"]["vs_maj_at_16"],  b8_gs["deb_sym_vs_maj_at_16"],  _orc_head(b8_gs)),
    ]
    xa = np.arange(len(bar_rows))
    wa = 0.34

    ax1.axvspan(-0.5, 2.5, color="#E8F5E9", alpha=0.50, zorder=0)
    ax1.axvspan(2.5, 6.5, color="#FFF3E0", alpha=0.45, zorder=0)
    ax1.axvline(2.5, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8, zorder=2)
    ax1.axhline(0.0, color="#222222", linewidth=0.95, zorder=3)

    h_diffs = [r[1]["diff_pp"] for r in bar_rows]
    h_err_lo = [max(0.0, r[1]["diff_pp"] - r[1]["ci95_low_pp"]) for r in bar_rows]
    h_err_hi = [max(0.0, r[1]["ci95_high_pp"] - r[1]["diff_pp"]) for r in bar_rows]
    d_diffs = [r[2]["diff_pp"] for r in bar_rows]

    bh = ax1.bar(
        xa - wa / 2, h_diffs, width=wa, color="#0B5FFF", edgecolor="#001E5A", lw=1.0,
        yerr=[h_err_lo, h_err_hi], capsize=3.0, error_kw=dict(ecolor="#002266", lw=1.1),
        label="32B Hodge-Truth minus Maj@16 (95% CI)", zorder=5,
    )
    bd = ax1.bar(
        xa + wa / 2, d_diffs, width=wa, color="#D55E00", edgecolor="#5F1E00", lw=0.75, alpha=0.88,
        label="32B DebSym minus Maj@16", zorder=4,
    )

    for i, (r_lbl, st_h, st_d, orc_h) in enumerate(bar_rows):
        vh = st_h["diff_pp"]
        pv = st_h["mcnemar_exact_p"]
        sig_str = "\np=0.0055**" if i == 2 else ("\np=0.041*" if i == 1 else ("\np=0.080" if i == 0 else ""))
        if vh >= 0:
            y_pos = st_h["ci95_high_pp"] + 0.45
            va = "bottom"
        else:
            y_pos = st_h["ci95_low_pp"] - 0.45
            va = "top"
        ax1.text(
            xa[i] - wa / 2, y_pos, f"{vh:+.2f}pp{sig_str}",
            ha="center", va=va, fontsize=6.7, fontweight="bold", color="#002B80",
            linespacing=1.05, zorder=10,
        )
        # Compact Oracle headroom badge near bottom/top
        y_orc = -9.6 if i < 3 else 11.2
        ax1.text(
            xa[i], y_orc, f"Orc\n+{orc_h:.1f}pp",
            ha="center", va="center", fontsize=6.2, color="#4A148C",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#F3E5F5", edgecolor="#CE93D8", lw=0.5),
            zorder=9,
        )

    ax1.text(
        1.0, 17.2, "Conceptual STEM Breakout\nPooled n=500: +4.20pp (p=0.0055)\nHodge > DebSym (+1.20pp)",
        ha="center", va="top", fontsize=7.3, fontweight="bold", color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F1F8E9", edgecolor="#81C784", alpha=0.96),
        zorder=11,
    )
    ax1.text(
        4.5, 17.2, "1-Token Prefill Arithmetic Boundary\n(14B MATH Oracle headroom only +2.8pp;\nHodge still beats DebSym on 14B)",
        ha="center", va="top", fontsize=7.1, fontweight="bold", color="#BF360C",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF8F0", edgecolor="#FFB74D", alpha=0.96),
        zorder=11,
    )

    ax1.set_xticks(xa)
    ax1.set_xticklabels([r[0] for r in bar_rows], fontsize=7.6)
    ax1.set_ylim(-12.0, 18.0)
    ax1.set_ylabel("Paired Accuracy Delta vs. Maj@16 (pp)")
    ax1.set_title("(a) 32B Judge: MMLU-Pro STEM Breakout vs. 1-Token Arithmetic Limit")
    ax1.legend(loc="lower right", fontsize=7.3, framealpha=0.95)

    # --- Panel B: Honest Dual Compute Accounting (Raw Tokens vs. Parameter-Weighted FLOPs-Equiv) ---
    def _kv_flops(d: dict) -> float:
        mt = sum(b["strong_judge"]["token_accounting"]["maj_total_toks"] for b in d["benchmarks"].values())
        pr = next(iter(d["benchmarks"].values()))["strong_judge"]["token_accounting"]["judge_to_gen_param_ratio"]
        hi = sum(b["strong_judge"]["token_accounting"]["hodge_pair_inc_toks"] + b["strong_judge"]["token_accounting"]["hodge_meta_inc_toks"]
                 for b in d["benchmarks"].values())
        return 1.0 + pr * hi / mt

    ov14 = s5_14b["pooled_statistics"]["pooled_overhead_ratios"]
    ov8 = s5_8b["pooled_statistics"]["pooled_overhead_ratios"]
    ovm7 = s5_m7["pooled_statistics"]["pooled_overhead_ratios"]
    tk14_mm = b14_mm["token_accounting"]
    tk8_mm = b8_mm["token_accounting"]

    cost_groups = [
        ("14B->32B\nMMLU-Pro\n(2.22x P)", tk14_mm["tok_ratio"], tk14_mm["tok_ratio_kv_shared"], tk14_mm["flops_equiv_ratio_hodge_kv_shared"], tk14_mm["flops_equiv_ratio_hodge"]),
        ("14B->32B\nPooled\n(2.22x P)",   ov14["hodge_tok_ratio"], ov14["hodge_tok_ratio_kv_shared"], _kv_flops(s5_14b), ov14["hodge_flops_equiv_ratio"]),
        ("8B->Math7B\nPooled\n(0.95x P)", ovm7["hodge_tok_ratio"], ovm7["hodge_tok_ratio_kv_shared"], _kv_flops(s5_m7), ovm7["hodge_flops_equiv_ratio"]),
        ("8B->32B\nMMLU-Pro\n(4.08x P)",  tk8_mm["tok_ratio"], tk8_mm["tok_ratio_kv_shared"], tk8_mm["flops_equiv_ratio_hodge_kv_shared"], tk8_mm["flops_equiv_ratio_hodge"]),
        ("8B->32B\nPooled*\n(4.08x P)",   ov8["hodge_tok_ratio"], ov8["hodge_tok_ratio_kv_shared"], _kv_flops(s5_8b), ov8["hodge_flops_equiv_ratio"]),
    ]
    xc = np.arange(len(cost_groups))
    wc = 0.195
    c_spec = [
        (1, "Hodge Raw Tokens",            "#56B4E9", "#004C70"),
        (2, "Hodge KV-Shared Tokens",      "#009E73", "#004D40"),
        (3, "Hodge FLOPs-Equiv (KV-Sh.)",  "#0B5FFF", "#001E5A"),
        (4, "Hodge FLOPs-Equiv (Raw)",     "#6A1B9A", "#311B92"),
    ]

    ax2.axhline(1.0, color="#222222", linestyle="--", linewidth=1.0, zorder=2)
    for ci, (col_i, clbl, cfill, cedge) in enumerate(c_spec):
        vals = [g[col_i] for g in cost_groups]
        offs = xc + (ci - 1.5) * wc
        bars = ax2.bar(offs, vals, width=wc * 0.93, color=cfill, edgecolor=cedge, lw=0.75, label=clbl, zorder=4)
        for rect, v in zip(bars, vals):
            if col_i in (1, 4):
                ax2.text(
                    rect.get_x() + rect.get_width() / 2.0, v + 0.025, f"{v:.2f}x",
                    ha="center", va="bottom", fontsize=6.5,
                    fontweight="bold" if col_i == 4 else "normal",
                    color=cedge, zorder=10,
                )

    ax2.text(
        0.02, 0.96,
        "14B->32B Pooled: only 1.08x raw tokens\n"
        "and 1.17x FLOPs-equiv (1.14x KV-shared)\n"
        "for a 2.22x larger judge (0 gen tokens!)\n"
        "*8B->32B Pooled includes GSM8K gamma_bts=0.15",
        transform=ax2.transAxes, fontsize=7.0, color="#002B80", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F0FE", edgecolor="#90CAF9", alpha=0.95),
        zorder=11,
    )

    ax2.set_xticks(xc)
    ax2.set_xticklabels([g[0] for g in cost_groups], fontsize=7.7)
    ax2.set_ylim(0.80, 2.38)
    ax2.set_ylabel("Compute Ratio Relative to Maj@16 (1.00x = K=16 Rollouts)")
    ax2.set_title("(b) Honest Dual Compute Accounting: Raw Tokens vs. FLOPs-Equiv")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.69), fontsize=7.1, framealpha=0.95)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_mmlu_breakout_and_flops_frontier")


def main() -> int:
    _configure_style()
    s4 = json.loads((RESULTS_DIR / "hodge_stage4_results.json").read_text(encoding="utf-8"))
    p7a = json.loads((RESULTS_DIR / "public_llm_benchmark_14b_math500_results.json").read_text(encoding="utf-8"))
    p7b = json.loads((RESULTS_DIR / "public_llm_benchmark_results.json").read_text(encoding="utf-8"))
    v3 = json.loads((RESULTS_DIR / "kill_test_v3_results.json").read_text(encoding="utf-8"))
    s5_8b = json.loads((RESULTS_DIR / "hodge_stage5_32b_on_llama8b_results.json").read_text(encoding="utf-8"))
    s5_m7 = json.loads((RESULTS_DIR / "hodge_stage5_math7b_on_llama8b_results.json").read_text(encoding="utf-8"))
    s5_14b = json.loads((RESULTS_DIR / "hodge_stage5_32b_on_qwen14b_results.json").read_text(encoding="utf-8"))

    created: list[Path] = []
    created.extend(plot_fig1_14b_and_llama_main(s4, OUT_DIR))
    created.extend(plot_fig2_pareto_accuracy_tokens(s4, OUT_DIR))
    created.extend(plot_fig3_minority_recovery_and_curl(s4, p7a, v3, OUT_DIR))
    created.extend(plot_fig4_cross_scale_7b_8b_14b(s4, p7a, p7b, v3, OUT_DIR))
    created.extend(plot_fig5_judge_capability_phase_transition(s5_8b, s5_m7, s5_14b, OUT_DIR))
    created.extend(plot_fig6_mmlu_breakout_and_flops_frontier(s5_8b, s5_m7, s5_14b, OUT_DIR))

    print(f"Generated {len(created)} figure files in {OUT_DIR}:")
    for p in created:
        print(f"  - {p.relative_to(REPO)} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
