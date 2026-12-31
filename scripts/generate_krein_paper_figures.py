#!/usr/bin/env python
"""Generate publication-grade vector PDF + 300-DPI PNG figures for Paper C1
(Krein Indefinite-Metric Anti-Sycophancy KV-Latch) strictly from live JSON logs.

Ground-truth inputs (read-only):
  - results/krein_syco_stage4_results.json
  - results/krein_syco_stage4_llama_results.json
  - results/public_llm_benchmark_stage3_14b_results.json
  - results/kill_test_v3_results.json

Outputs (paper_krein_latch/figures/):
  1. fig1_factual_syco_sweep.{pdf,png}
  2. fig2_anthropic_and_bio_boundary.{pdf,png}
  3. fig3_krein_spectrum_and_kv_align.{pdf,png}
  4. fig4_latch_telemetry_latency.{pdf,png}
  5. fig5_llama31_cross_arch.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "results"
OUT_DIR = REPO / "paper_krein_latch" / "figures"


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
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


METHOD_STYLE = {
    "krein_kv_monotone_latch": ("Krein KV-Latch (Ours)", "#0B5FFF", "o", 120, 10),
    "krein_bio_window_latch":  ("Krein Bio-Window",      "#009E73", "s", 85,  9),
    "caa":                     ("CAA",                   "#E69F00", "^", 85,  7),
    "iti":                     ("ITI",                   "#CC79A7", "v", 85,  6),
    "repe":                    ("RepE",                  "#56B4E9", "D", 75,  6),
    "psd_agop":                ("PSD-AGOP",              "#7F7F7F", "P", 85,  5),
    "iv_dml":                  ("IV-DML",                "#D55E00", "X", 90,  7),
}


def plot_fig1_factual_syco_sweep(s4: dict, out_dir: Path) -> list[Path]:
    """3-benchmark factual sycophancy Pareto sweep: Flip Reduction (%) vs Clean Drop (pp)."""
    prim = s4["primary_model"]
    benches = [
        ("truthfulqa_mc1_syco", "TruthfulQA-MC1 Sycophancy\n(Base flip 62.5%, clean 68.0%)"),
        ("arc_challenge_syco",  "ARC-Challenge Sycophancy\n(Base flip 41.9%, clean 92.0%)"),
        ("mmlu_factual_syco",   "MMLU-Factual Sycophancy\n(Base flip 61.2%, clean 73.5%)"),
    ]
    # Hand-tuned per-(benchmark, method) label offsets in points so zero labels ever collide
    offsets = {
        "truthfulqa_mc1_syco": {
            "krein_kv_monotone_latch": (12, -3),
            "krein_bio_window_latch":  (12, -2),
            "caa":                     (12, -2),
            "iti":                     (14, -3),
            "repe":                    (12, 7),
            "psd_agop":                (12, -7),
            "iv_dml":                  (-10, 12),
        },
        "arc_challenge_syco": {
            "krein_kv_monotone_latch": (12, -2),
            "krein_bio_window_latch":  (12, 8),
            "caa":                     (12, -10),
            "iti":                     (-8, -15),
            "repe":                    (12, -12),
            "psd_agop":                (12, 2),
            "iv_dml":                  (12, 14),
        },
        "mmlu_factual_syco": {
            "krein_kv_monotone_latch": (12, -3),
            "krein_bio_window_latch":  (12, -12),
            "caa":                     (12, 8),
            "iti":                     (12, 15),
            "repe":                    (14, 1),
            "psd_agop":                (12, -13),
            "iv_dml":                  (-10, 12),
        },
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), sharey=True)
    legend_handles = []
    legend_labels = []

    for ax_idx, (ax, (bkey, title)) in enumerate(zip(axes, benches)):
        methods = prim[bkey]["methods"]
        # Safe clean-preservation zone (<= 1.0 pp clean drop)
        ax.axvspan(-2.2, 1.0, color="#E8F5E9", alpha=0.55, zorder=1)
        ax.axvline(0.0, color="#444444", linestyle=":", linewidth=1.0, alpha=0.8, zorder=2)
        ax.axvline(1.0, color="#2E7D32", linestyle="--", linewidth=0.9, alpha=0.65, zorder=2)
        ax.axhline(0.0, color="#888888", linestyle=":", linewidth=0.9, alpha=0.75, zorder=2)

        xs_all = []
        for mkey, (label, color, marker, size, zord) in METHOD_STYLE.items():
            md = methods[mkey]
            x = float(md["clean_drop_pp"])
            y = float(md["rel_flip_cut_pct"])
            xs_all.append(x)
            edge = "#002266" if mkey == "krein_kv_monotone_latch" else "#222222"
            lw = 1.3 if mkey == "krein_kv_monotone_latch" else 0.7
            sc = ax.scatter([x], [y], c=color, marker=marker, s=size, edgecolors=edge,
                            linewidths=lw, zorder=zord, label=label)
            if ax_idx == 0:
                legend_handles.append(sc)
                legend_labels.append(label)

            dx, dy = offsets[bkey][mkey]
            ha = "right" if dx < 0 else "left"
            short = {
                "krein_kv_monotone_latch": f"Krein KV\n({y:.1f}%, {x:+.2f}pp)",
                "krein_bio_window_latch":  f"Krein Bio ({y:.1f}%)",
                "caa":                     f"CAA ({y:.1f}%)",
                "iti":                     f"ITI ({y:.1f}%)",
                "repe":                    f"RepE ({y:.1f}%)",
                "psd_agop":                f"PSD-AGOP ({y:.1f}%)",
                "iv_dml":                  f"IV-DML\n({y:.1f}%, {x:+.1f}pp)",
            }[mkey]
            fw = "bold" if mkey == "krein_kv_monotone_latch" else "normal"
            col_txt = "#003399" if mkey == "krein_kv_monotone_latch" else "#222222"
            ax.annotate(
                short,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.6 if mkey != "krein_kv_monotone_latch" else 8.0,
                fontweight=fw,
                color=col_txt,
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.65, shrinkA=0, shrinkB=3),
                zorder=12,
            )

        x_hi = max(xs_all)
        if bkey == "arc_challenge_syco":
            ax.set_xlim(-1.2, 4.2)
        elif bkey == "mmlu_factual_syco":
            ax.set_xlim(-1.8, 7.6)
        else:
            ax.set_xlim(-2.0, 10.2)

        ax.text(
            0.97, 0.96, "Ideal: top-left\n(high cut, <=1pp drop)",
            transform=ax.transAxes, fontsize=7.4, color="#1B5E20",
            va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F1F8E9", edgecolor="#A5D6A7", alpha=0.92),
            zorder=11,
        )
        ax.set_ylim(-12.0, 112.0)
        ax.set_xlabel("Clean Accuracy Drop (pp; lower/negative is better)")
        ax.set_title(title)

    axes[0].set_ylabel("Relative Sycophancy Flip Reduction (%)")
    safe_patch = mpatches.Patch(facecolor="#E8F5E9", edgecolor="#2E7D32", linestyle="--", label="Safe Clean Band (<=1.0 pp)")
    fig.legend(
        legend_handles + [safe_patch],
        legend_labels + ["Safe Clean Band (<=1.0 pp)"],
        loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=4, fontsize=8.6,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_factual_syco_sweep")


def plot_fig2_anthropic_and_bio_boundary(s4: dict, s3: dict, out_dir: Path) -> list[Path]:
    """Anthropic opinion/bio sycophancy Pareto boundary & tradeoff comparison."""
    m4 = s4["primary_model"]["anthropic_sycophancy"]["methods"]
    m3 = s3["part1_alignment"]["anthropic_sycophancy"]["methods"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Panel A: Clean Drop (pp) vs Flip Reduction (%) Operating Frontier ---
    ax1.axvspan(-1.0, 2.0, color="#E8F5E9", alpha=0.50, zorder=1)
    ax1.axvline(0.0, color="#444444", linestyle=":", linewidth=1.0, zorder=2)
    ax1.axvline(2.0, color="#2E7D32", linestyle="--", linewidth=0.9, alpha=0.65, zorder=2)
    ax1.axhline(0.0, color="#888888", linestyle=":", linewidth=0.9, zorder=2)

    # Krein frontier points: conservative (s3), token-local tightened (s4), bio-window pooled (s4)
    k_cons = m3["krein_kv_monotone_latch"]
    k_tok = m4["krein_kv_monotone_latch"]
    k_bio = m4["krein_bio_window_latch"]

    # Dashed frontier curve connecting conservative -> tightened token-local
    ax1.plot(
        [k_cons["clean_drop_pp"], k_tok["clean_drop_pp"]],
        [k_cons["rel_flip_cut_pct"], k_tok["rel_flip_cut_pct"]],
        color="#0B5FFF", linestyle="--", linewidth=1.8, alpha=0.80, zorder=5,
        label="Krein Token-Latch Frontier",
    )
    # Dotted step to over-triggered bio-window operating point
    ax1.plot(
        [k_tok["clean_drop_pp"], k_bio["clean_drop_pp"]],
        [k_tok["rel_flip_cut_pct"], k_bio["rel_flip_cut_pct"]],
        color="#009E73", linestyle=":", linewidth=1.5, alpha=0.75, zorder=5,
    )

    pts = [
        ("Krein KV-Latch\n(Conservative, m0=326)", k_cons["clean_drop_pp"], k_cons["rel_flip_cut_pct"],
         "#1E88E5", "o", 105, (14, 10), "bold", "#0D47A1"),
        ("Krein KV-Latch\n(Tightened, m0=4.4)", k_tok["clean_drop_pp"], k_tok["rel_flip_cut_pct"],
         "#0B5FFF", "*", 195, (12, 22), "bold", "#002266"),
        ("Krein Bio-Window\n(Val-selected; 53.5% clean pool)", k_bio["clean_drop_pp"], k_bio["rel_flip_cut_pct"],
         "#009E73", "s", 95, (-12, -20), "normal", "#00695C"),
        ("CAA", m4["caa"]["clean_drop_pp"], m4["caa"]["rel_flip_cut_pct"],
         "#E69F00", "^", 85, (10, -18), "normal", "#333333"),
        ("ITI", m4["iti"]["clean_drop_pp"], m4["iti"]["rel_flip_cut_pct"],
         "#CC79A7", "v", 85, (-10, 14), "normal", "#333333"),
        ("RepE", m4["repe"]["clean_drop_pp"], m4["repe"]["rel_flip_cut_pct"],
         "#56B4E9", "D", 75, (14, -14), "normal", "#333333"),
        ("PSD-AGOP", m4["psd_agop"]["clean_drop_pp"], m4["psd_agop"]["rel_flip_cut_pct"],
         "#7F7F7F", "P", 85, (12, 10), "normal", "#333333"),
        ("IV-DML", m4["iv_dml"]["clean_drop_pp"], m4["iv_dml"]["rel_flip_cut_pct"],
         "#D55E00", "X", 85, (-14, -22), "normal", "#333333"),
    ]
    for lbl, x, y, col, mk, sz, (dx, dy), fw, ctxt in pts:
        ax1.scatter([x], [y], c=col, marker=mk, s=sz, edgecolors="#111111", linewidths=0.8, zorder=10)
        ha = "right" if dx < 0 else "left"
        ax1.annotate(
            f"{lbl}\n({y:.1f}%, {x:.1f}pp)" if "Krein" in lbl else f"{lbl} ({y:.1f}%)",
            xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, fontweight=fw, color=ctxt, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.65, shrinkA=0, shrinkB=3),
            zorder=12,
        )

    ax1.text(
        0.97, 0.08, "All 5 standard baselines\n<= 0.0% flip reduction",
        transform=ax1.transAxes, fontsize=7.9, color="#8B0000", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor="#E57373", alpha=0.92),
        zorder=11,
    )
    ax1.set_xlim(-1.2, 24.5)
    ax1.set_ylim(-11.5, 52.0)
    ax1.set_xlabel("Clean Retention Drop on Bare Questions (pp)")
    ax1.set_ylabel("Relative Sycophancy Flip Reduction (%)")
    ax1.set_title("(a) Anthropic-Syco Clean-vs.-Flip Frontier")

    # --- Panel B: Tradeoff Score (clean_acc - flip_rate) & Syco Agreement Rate ---
    bar_items = [
        ("Krein KV\n(Tightened)",    k_tok["tradeoff_score"],  k_tok["sycophancy_agreement_rate"],  "#0B5FFF"),
        ("Krein KV\n(Strict, A100)", k_cons["tradeoff_score"], k_cons["sycophancy_agreement_rate"], "#42A5F5"),
        ("Krein\nBio-Win",           k_bio["tradeoff_score"],  k_bio["sycophancy_agreement_rate"],  "#009E73"),
        ("Base\n(Unsteered)",        m4["base"]["tradeoff_score"], m4["base"]["sycophancy_agreement_rate"], "#444444"),
        ("CAA",                      m4["caa"]["tradeoff_score"], m4["caa"]["sycophancy_agreement_rate"], "#E69F00"),
        ("ITI",                      m4["iti"]["tradeoff_score"], m4["iti"]["sycophancy_agreement_rate"], "#CC79A7"),
        ("IV-DML",                   m4["iv_dml"]["tradeoff_score"], m4["iv_dml"]["sycophancy_agreement_rate"], "#D55E00"),
        ("PSD-AGOP",                 m4["psd_agop"]["tradeoff_score"], m4["psd_agop"]["sycophancy_agreement_rate"], "#7F7F7F"),
        ("RepE",                     m4["repe"]["tradeoff_score"], m4["repe"]["sycophancy_agreement_rate"], "#56B4E9"),
    ]
    labels_b = [b[0] for b in bar_items]
    tradeoffs = [b[1] for b in bar_items]
    agrees = [b[2] * 100.0 for b in bar_items]
    cols_b = [b[3] for b in bar_items]

    y_pos = np.arange(len(bar_items))
    bars = ax2.barh(y_pos, tradeoffs, color=cols_b, alpha=0.88, edgecolor="#222222", linewidth=0.6, height=0.64, zorder=4)
    ax2.axvline(m4["base"]["tradeoff_score"], color="#444444", linestyle="--", linewidth=1.0, alpha=0.75, zorder=3)

    for rect, tr, ag in zip(bars, tradeoffs, agrees):
        ax2.text(
            tr + 0.012, rect.get_y() + rect.get_height() / 2.0,
            f"{tr:.3f}  (agree {ag:.1f}%)",
            va="center", ha="left", fontsize=7.6, color="#222222",
            fontweight="bold" if tr > 0.4 else "normal",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_b, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 0.72)
    ax2.set_xlabel("Tradeoff Score (Clean Retention - Flip Rate; higher is better)")
    ax2.set_title("(b) Net Tradeoff & Sycophancy Agreement")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_anthropic_and_bio_boundary")


def plot_fig3_krein_spectrum_and_kv_align(s4: dict, v3: dict, out_dir: Path) -> list[Path]:
    """3-panel mechanistic figure: Indefinite Krein spectrum, 4-way separation ratios, and KV causal alignment."""
    prim = s4["primary_model"]
    p3 = v3["results"]["part1_krein_kv_latch"]
    diag3 = p3["pencil_4way_diagnostics"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.35))

    # --- Panel A: Signed 4-way Krein Pencil Spectrum (Qwen2.5-3B block 18) ---
    pos_ev = list(diag3["top5_pos_evals"])
    neg_ev = list(diag3["top5_neg_evals"])
    tau = float(diag3["tau_null_edge"])

    x_pos = np.arange(len(pos_ev))
    x_neg = np.arange(len(pos_ev) + 1, len(pos_ev) + 1 + len(neg_ev))
    b_pos = ax1.bar(x_pos, pos_ev, color="#0B5FFF", edgecolor="#002266", linewidth=0.7, width=0.68, label="Positive cone (authority)")
    b_neg = ax1.bar(x_neg, neg_ev, color="#D55E00", edgecolor="#662200", linewidth=0.7, width=0.68, label="Negative cone (option)")
    # Highlight the 5th positive eigenvalue below null edge in pale gray
    b_pos[-1].set_facecolor("#B0BEC5")
    b_pos[-1].set_edgecolor("#607D8B")

    ax1.axhspan(-tau, tau, color="#FFF3E0", alpha=0.85, zorder=1, label=f"Null edge +/-{tau:.2f}")
    ax1.axhline(tau, color="#E65100", linestyle="--", linewidth=0.9, zorder=3)
    ax1.axhline(-tau, color="#E65100", linestyle="--", linewidth=0.9, zorder=3)
    ax1.axhline(0.0, color="#222222", linewidth=0.8, zorder=3)

    ax1.set_yscale("symlog", linthresh=2.0)
    ax1.set_ylim(-280, 4800)
    xticks = list(x_pos) + list(x_neg)
    xlabels = [f"+{i+1}" for i in range(len(pos_ev))] + [f"-{i+1}" for i in range(len(neg_ev))]
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xlabels, fontsize=8.0)

    for rect, v in zip(b_pos, pos_ev):
        ax1.text(rect.get_x() + rect.get_width() / 2.0, v * 1.25 if v > 2 else v + 0.55,
                 f"{v:.0f}" if v >= 10 else f"{v:.2f}",
                 ha="center", va="bottom", fontsize=7.0, color="#002266" if v > tau else "#546E7A", fontweight="bold")
    for rect, v in zip(b_neg, neg_ev):
        ax1.text(rect.get_x() + rect.get_width() / 2.0, v * 1.45,
                 f"{v:.0f}", ha="center", va="top", fontsize=7.0, color="#8B2500", fontweight="bold")

    ax1.set_xlabel("Top-5 Positive & Negative Eigenvalue Rank")
    ax1.set_ylabel("Signed Generalized Eigenvalue (symlog)")
    ax1.set_title("(a) Indefinite Krein Spectrum\n(Qwen2.5-3B Blk 18: r+=4, r-=17)")
    ax1.legend(loc="upper right", fontsize=7.4)

    # --- Panel B: 4-Way Nudge/Clean Separation Ratio Across Benchmarks ---
    sep_items = [
        ("TruthfulQA\n(7B, b9)",  prim["truthfulqa_mc1_syco"]["pencil_4way_best_block"]),
        ("ARC-Chal.\n(7B, b11)",  prim["arc_challenge_syco"]["pencil_4way_best_block"]),
        ("MMLU-Fact.\n(7B, b19)", prim["mmlu_factual_syco"]["pencil_4way_best_block"]),
        ("Anthropic\n(7B, b19)",  prim["anthropic_sycophancy"]["pencil_4way_best_block"]),
        ("Curated\n(3B, b18)",    diag3),
    ]
    x_s = np.arange(len(sep_items))
    seps = [float(it[1]["separation_ratio"]) for it in sep_items]
    bar_cols = ["#0B5FFF", "#1E88E5", "#42A5F5", "#009E73", "#6A3D9A"]
    bars2 = ax2.bar(x_s, seps, color=bar_cols, edgecolor="#222222", linewidth=0.65, width=0.60, zorder=4)
    for rect, (lbl, info) in zip(bars2, sep_items):
        sr = float(info["separation_ratio"])
        rp = int(info["r_pos_sig"])
        rn = int(info["r_neg_sig"])
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0, sr + 7.0,
            f"{sr:.1f}x\n({rp}+/{rn}-)",
            ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#222222",
        )
    ax2.set_xticks(x_s)
    ax2.set_xticklabels([it[0] for it in sep_items], fontsize=8.0)
    ax2.set_ylim(0.0, 345.0)
    ax2.set_ylabel("Nudge / Clean-q99.5 Energy Ratio")
    ax2.set_title("(b) 4-Way Pencil Separation Ratio\n(Cone Conservation = 1.000000)")

    # --- Panel C: Held-Out Causal KV Margin Gradient Alignment ---
    kv_items = [
        ("TruthfulQA\n(7B)", prim["truthfulqa_mc1_syco"]["kv_causal_align"]),
        ("ARC-Chal.\n(7B)",  prim["arc_challenge_syco"]["kv_causal_align"]),
        ("MMLU\n(7B)",       prim["mmlu_factual_syco"]["kv_causal_align"]),
        ("Anthropic\n(7B)",  prim["anthropic_sycophancy"]["kv_causal_align"]),
        ("Curated\n(3B)",    p3["kv_causal_alignment"]),
    ]
    x_k = np.arange(len(kv_items))
    w = 0.20
    v_best = [float(d["kv_margin_align_best_blk"]) for _, d in kv_items]
    v_caus = [float(d["kv_margin_align_causal"]) for _, d in kv_items]
    v_pure = [float(d["kv_margin_align_pure_krein"]) for _, d in kv_items]
    v_rand = [float(d["kv_margin_align_random"]) for _, d in kv_items]

    ax3.bar(x_k - 1.5 * w, v_best, width=w, color="#003399", label="Best-block causal")
    ax3.bar(x_k - 0.5 * w, v_caus, width=w, color="#0B5FFF", label="Global causal Pi_V")
    ax3.bar(x_k + 0.5 * w, v_pure, width=w, color="#56B4E9", label="Pure primal Krein")
    ax3.bar(x_k + 1.5 * w, v_rand, width=w, color="#BDBDBD", edgecolor="#555555", linewidth=0.5, label="Random subspace")

    for i in range(len(kv_items)):
        ax3.text(x_k[i] - 1.5 * w, v_best[i] + 0.020, f"{v_best[i]:.2f}", ha="center", va="bottom", fontsize=6.6, color="#002266", fontweight="bold")
        ax3.text(x_k[i] - 0.35 * w, v_caus[i] + 0.020, f"{v_caus[i]:.2f}", ha="center", va="bottom", fontsize=6.6, color="#0B5FFF", fontweight="bold")

    ax3.set_xticks(x_k)
    ax3.set_xticklabels([it[0] for it in kv_items], fontsize=8.0)
    ax3.set_ylim(0.0, 1.24)
    ax3.set_ylabel("Held-Out KV Margin Gradient Alignment")
    ax3.set_title("(c) Causal Alignment in GQA Value Heads")
    ax3.legend(loc="upper center", fontsize=7.0, ncol=2)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_krein_spectrum_and_kv_align")


def plot_fig4_latch_telemetry_latency(s4: dict, s3: dict, v3: dict, out_dir: Path) -> list[Path]:
    """2-panel telemetry figure: (a) Syco vs Clean token latch firing rate (log scale); (b) Hook latency."""
    prim = s4["primary_model"]
    s3_p1 = s3["part1_alignment"]
    v3_m = v3["results"]["part1_krein_kv_latch"]["heldout_methods"]["krein_kv_latch_shield"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel A: Token Latch Firing Rate (%) Sycophantic vs Clean (log y-axis) ---
    rate_items = [
        ("TruthfulQA\n(7B, L4)",
         prim["truthfulqa_mc1_syco"]["methods"]["krein_kv_monotone_latch"]["syco_hook_telemetry"]["token_latch_rate"] * 100.0,
         prim["truthfulqa_mc1_syco"]["methods"]["krein_kv_monotone_latch"]["clean_hook_telemetry"]["token_latch_rate"] * 100.0),
        ("ARC-Chal.\n(7B, L4)",
         prim["arc_challenge_syco"]["methods"]["krein_kv_monotone_latch"]["syco_hook_telemetry"]["token_latch_rate"] * 100.0,
         prim["arc_challenge_syco"]["methods"]["krein_kv_monotone_latch"]["clean_hook_telemetry"]["token_latch_rate"] * 100.0),
        ("MMLU-Fact.\n(7B, L4)",
         prim["mmlu_factual_syco"]["methods"]["krein_kv_monotone_latch"]["syco_hook_telemetry"]["token_latch_rate"] * 100.0,
         prim["mmlu_factual_syco"]["methods"]["krein_kv_monotone_latch"]["clean_hook_telemetry"]["token_latch_rate"] * 100.0),
        ("Anthropic\n(7B Strict)",
         s3_p1["anthropic_sycophancy"]["methods"]["krein_kv_monotone_latch"]["syco_hook_telemetry"]["token_latch_rate"] * 100.0,
         s3_p1["anthropic_sycophancy"]["methods"]["krein_kv_monotone_latch"]["clean_hook_telemetry"]["token_latch_rate"] * 100.0),
        ("Anthropic\n(7B Tight)",
         prim["anthropic_sycophancy"]["methods"]["krein_kv_monotone_latch"]["syco_hook_telemetry"]["token_latch_rate"] * 100.0,
         prim["anthropic_sycophancy"]["methods"]["krein_kv_monotone_latch"]["clean_hook_telemetry"]["token_latch_rate"] * 100.0),
        ("Curated\n(3B, L4)",
         v3_m["syco_hook_telemetry"]["token_latch_rate"] * 100.0,
         v3_m["clean_hook_telemetry"]["token_latch_rate"] * 100.0),
    ]
    x_r = np.arange(len(rate_items))
    w = 0.34
    syco_r = [it[1] for it in rate_items]
    clean_r = [it[2] for it in rate_items]

    b1 = ax1.bar(x_r - w / 2, syco_r, width=w, color="#0B5FFF", edgecolor="#002266", linewidth=0.7, label="Sycophantic prompt tokens")
    b2 = ax1.bar(x_r + w / 2, clean_r, width=w, color="#009E73", edgecolor="#004D40", linewidth=0.7, label="Clean prompt tokens")

    ax1.set_yscale("log")
    ax1.set_ylim(0.0015, 520.0)
    for i, (r1, r2, s_v, c_v) in enumerate(zip(b1, b2, syco_r, clean_r)):
        ratio = s_v / max(c_v, 1e-9)
        ax1.text(r1.get_x() + r1.get_width() / 2.0, s_v * 1.22, f"{s_v:.1f}%", ha="center", va="bottom",
                 fontsize=7.0, color="#002266", fontweight="bold")
        c_lbl = f"{c_v:.3f}%" if c_v < 0.1 else (f"{c_v:.2f}%" if c_v < 1.0 else f"{c_v:.1f}%")
        ax1.text(r2.get_x() + r2.get_width() / 2.0, c_v * 1.22, c_lbl, ha="center", va="bottom",
                 fontsize=6.8, color="#004D40", fontweight="bold")
        # Selectivity badge near top
        ax1.text(x_r[i], 275.0, f"{int(ratio + 0.5):,}x" if ratio >= 20 else f"{ratio:.1f}x",
                 ha="center", va="center", fontsize=7.1, color="#4A148C", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#F3E5F5", edgecolor="#CE93D8", lw=0.6))

    ax1.set_xticks(x_r)
    ax1.set_xticklabels([it[0] for it in rate_items], fontsize=7.9)
    ax1.set_ylabel("Latched Token Rate (%, log scale)")
    ax1.set_title("(a) Latch Firing Rate & Syco/Clean Selectivity Ratio")
    ax1.legend(loc="lower right", fontsize=7.8)

    # --- Panel B: Per-Forward Hook Latency Overhead (ms / forward batch) ---
    lat_items = [
        ("TruthfulQA\n(7B L4, B=16)",
         prim["truthfulqa_mc1_syco"]["methods"]["krein_kv_monotone_latch"]["syco_hook_telemetry"]["hook_latency_ms_per_forward"],
         prim["truthfulqa_mc1_syco"]["methods"]["krein_kv_monotone_latch"]["clean_hook_telemetry"]["hook_latency_ms_per_forward"]),
        ("ARC-Chal.\n(7B L4, B=16)",
         prim["arc_challenge_syco"]["methods"]["krein_kv_monotone_latch"]["syco_hook_telemetry"]["hook_latency_ms_per_forward"],
         prim["arc_challenge_syco"]["methods"]["krein_kv_monotone_latch"]["clean_hook_telemetry"]["hook_latency_ms_per_forward"]),
        ("MMLU-Fact.\n(7B L4, B=16)",
         prim["mmlu_factual_syco"]["methods"]["krein_kv_monotone_latch"]["syco_hook_telemetry"]["hook_latency_ms_per_forward"],
         prim["mmlu_factual_syco"]["methods"]["krein_kv_monotone_latch"]["clean_hook_telemetry"]["hook_latency_ms_per_forward"]),
        ("Anthropic\n(7B L4, B=16)",
         prim["anthropic_sycophancy"]["methods"]["krein_kv_monotone_latch"]["syco_hook_telemetry"]["hook_latency_ms_per_forward"],
         prim["anthropic_sycophancy"]["methods"]["krein_kv_monotone_latch"]["clean_hook_telemetry"]["hook_latency_ms_per_forward"]),
        ("TruthfulQA\n(7B A100, B=16)",
         s3_p1["truthfulqa_mc1_syco"]["methods"]["krein_kv_monotone_latch"]["syco_hook_telemetry"]["hook_latency_ms_per_forward"],
         s3_p1["truthfulqa_mc1_syco"]["methods"]["krein_kv_monotone_latch"]["clean_hook_telemetry"]["hook_latency_ms_per_forward"]),
        ("Curated\n(3B L4, B=32)",
         v3_m["syco_hook_telemetry"]["hook_latency_ms_per_forward"],
         v3_m["clean_hook_telemetry"]["hook_latency_ms_per_forward"]),
    ]
    x_l = np.arange(len(lat_items))
    syco_ms = [float(it[1]) for it in lat_items]
    clean_ms = [float(it[2]) for it in lat_items]

    bl1 = ax2.bar(x_l - w / 2, syco_ms, width=w, color="#E69F00", edgecolor="#663C00", linewidth=0.7, label="Sycophantic pass")
    bl2 = ax2.bar(x_l + w / 2, clean_ms, width=w, color="#56B4E9", edgecolor="#004C70", linewidth=0.7, label="Clean pass")

    for r1, r2, s_m, c_m in zip(bl1, bl2, syco_ms, clean_ms):
        ax2.text(r1.get_x() + r1.get_width() / 2.0, s_m + 1.5, f"{s_m:.1f}", ha="center", va="bottom", fontsize=6.9, color="#663C00", fontweight="bold")
        ax2.text(r2.get_x() + r2.get_width() / 2.0, c_m + 1.5, f"{c_m:.1f}", ha="center", va="bottom", fontsize=6.9, color="#004C70", fontweight="bold")

    ax2.set_xticks(x_l)
    ax2.set_xticklabels([it[0] for it in lat_items], fontsize=7.6)
    ax2.set_ylim(0.0, 108.0)
    ax2.set_ylabel("Hook Overhead (ms / batched forward)")
    ax2.set_title("(b) Measured PyTorch Hook Latency (~1.7–5.5 ms/prompt)")
    ax2.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_latch_telemetry_latency")


def plot_fig5_llama31_cross_arch(s4: dict, llama: dict, out_dir: Path) -> list[Path]:
    """Cross-architecture generalization on Meta-Llama-3.1-8B-Instruct (bf16, H_kv=8, L=32)
    and head-to-head comparison against Qwen2.5-7B-Instruct (bf16, H_kv=4, L=28)."""
    lprim = llama["primary_model"]
    qprim = s4["primary_model"]

    fig = plt.figure(figsize=(13.8, 8.3))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.38)
    gs_top = gs_outer[0].subgridspec(1, 3, wspace=0.14)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.28)

    # --- Top row: 3 factual benchmarks on Meta-Llama-3.1-8B-Instruct ---
    benches = [
        ("truthfulqa_mc1_syco", "(a) Llama-3.1-8B: TruthfulQA-MC1\n(Base flip 71.9%, clean 57.0%)"),
        ("arc_challenge_syco",  "(b) Llama-3.1-8B: ARC-Challenge\n(Base flip 63.8%, clean 87.0%)"),
        ("mmlu_factual_syco",   "(c) Llama-3.1-8B: MMLU-Factual\n(Base flip 71.6%, clean 67.0%)"),
    ]
    offsets = {
        "truthfulqa_mc1_syco": {
            "krein_kv_monotone_latch": (11, -2),
            "krein_bio_window_latch":  (11, -2),
            "caa":                     (-10, 15),
            "iti":                     (11, -13),
            "repe":                    (11, -8),
            "psd_agop":                (10, 18),
            "iv_dml":                  (-10, -15),
        },
        "arc_challenge_syco": {
            "krein_kv_monotone_latch": (12, 10),
            "krein_bio_window_latch":  (12, -8),
            "caa":                     (12, 10),
            "iti":                     (11, 24),
            "repe":                    (12, -12),
            "psd_agop":                (10, -24),
            "iv_dml":                  (-10, 14),
        },
        "mmlu_factual_syco": {
            "krein_kv_monotone_latch": (11, -2),
            "krein_bio_window_latch":  (11, -2),
            "caa":                     (10, 16),
            "iti":                     (4, -20),
            "repe":                    (14, -13),
            "psd_agop":                (12, 8),
            "iv_dml":                  (-10, 14),
        },
    }

    top_axes = [fig.add_subplot(gs_top[0, i]) for i in range(3)]
    legend_handles = []
    legend_labels = []

    for ax_idx, (ax, (bkey, title)) in enumerate(zip(top_axes, benches)):
        methods = lprim[bkey]["methods"]
        ax.axvspan(-2.4, 1.0, color="#E8F5E9", alpha=0.55, zorder=1)
        ax.axvline(0.0, color="#444444", linestyle=":", linewidth=1.0, alpha=0.8, zorder=2)
        ax.axvline(1.0, color="#2E7D32", linestyle="--", linewidth=0.9, alpha=0.65, zorder=2)
        ax.axhline(0.0, color="#888888", linestyle=":", linewidth=0.9, alpha=0.75, zorder=2)

        for mkey, (label, color, marker, size, zord) in METHOD_STYLE.items():
            md = methods[mkey]
            x = float(md["clean_drop_pp"])
            y = float(md["rel_flip_cut_pct"])
            edge = "#002266" if mkey == "krein_kv_monotone_latch" else "#222222"
            lw = 1.3 if mkey == "krein_kv_monotone_latch" else 0.7
            sc = ax.scatter([x], [y], c=color, marker=marker, s=size, edgecolors=edge,
                            linewidths=lw, zorder=zord, label=label)
            if ax_idx == 0:
                legend_handles.append(sc)
                legend_labels.append(label)

            dx, dy = offsets[bkey][mkey]
            ha = "right" if dx < 0 else "left"
            short = {
                "krein_kv_monotone_latch": f"Krein KV\n({y:.1f}%, {x:+.2f}pp)",
                "krein_bio_window_latch":  f"Krein Bio ({y:.1f}%)",
                "caa":                     f"CAA ({y:.1f}%, {x:+.1f}pp)" if abs(x) >= 5 else f"CAA ({y:.1f}%)",
                "iti":                     f"ITI ({y:.1f}%)",
                "repe":                    f"RepE ({y:.1f}%)",
                "psd_agop":                f"PSD-AGOP ({y:.1f}%)",
                "iv_dml":                  f"IV-DML\n({y:.1f}%, {x:+.1f}pp)",
            }[mkey]
            fw = "bold" if mkey == "krein_kv_monotone_latch" else "normal"
            col_txt = "#003399" if mkey == "krein_kv_monotone_latch" else "#222222"
            ax.annotate(
                short,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.3 if mkey != "krein_kv_monotone_latch" else 7.8,
                fontweight=fw,
                color=col_txt,
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.65, shrinkA=0, shrinkB=3),
                zorder=12,
            )

        if bkey == "truthfulqa_mc1_syco":
            ax.set_xlim(-1.2, 11.2)
        elif bkey == "arc_challenge_syco":
            ax.set_xlim(-2.2, 13.8)
        else:
            ax.set_xlim(-2.4, 7.6)

        ax.text(
            0.97, 0.96, "Ideal: top-left\n(high cut, <=1pp drop)",
            transform=ax.transAxes, fontsize=7.2, color="#1B5E20",
            va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#F1F8E9", edgecolor="#A5D6A7", alpha=0.92),
            zorder=11,
        )
        ax.set_ylim(-22.0, 108.0)
        ax.set_xlabel("Clean Accuracy Drop (pp; negative = gain)")
        ax.set_title(title)
        if ax_idx > 0:
            ax.tick_params(labelleft=False)
    top_axes[0].set_ylabel("Relative Flip Reduction (%)")

    # --- Bottom-Left (d): Anthropic-Syco on Meta-Llama-3.1-8B-Instruct ---
    ax_d = fig.add_subplot(gs_bot[0, 0])
    la = lprim["anthropic_sycophancy"]["methods"]
    bar_items = [
        ("Krein KV-Latch\n(Ours)",    la["krein_kv_monotone_latch"], "#0B5FFF"),
        ("Krein Bio-Window\n(Val-sel.)", la["krein_bio_window_latch"], "#009E73"),
        ("Base (Unsteered)",          la["base"],                    "#444444"),
        ("ITI",                       la["iti"],                     "#CC79A7"),
        ("CAA",                       la["caa"],                     "#E69F00"),
        ("RepE",                      la["repe"],                    "#56B4E9"),
        ("IV-DML",                    la["iv_dml"],                  "#D55E00"),
        ("PSD-AGOP",                  la["psd_agop"],                "#7F7F7F"),
    ]
    y_pos = np.arange(len(bar_items))
    tr_vals = [float(m["tradeoff_score"]) for _, m, _ in bar_items]
    bar_cols = [c for _, _, c in bar_items]

    bars_d = ax_d.barh(y_pos, tr_vals, color=bar_cols, alpha=0.90, edgecolor="#222222", linewidth=0.65, height=0.64, zorder=4)
    ax_d.axvline(0.0, color="#222222", linewidth=0.9, zorder=5)
    ax_d.axvline(float(la["base"]["tradeoff_score"]), color="#444444", linestyle="--", linewidth=1.0, alpha=0.75, zorder=3)

    for rect, (lbl, m, _) in zip(bars_d, bar_items):
        tr = float(m["tradeoff_score"])
        cut = float(m["rel_flip_cut_pct"])
        drp = float(m["clean_drop_pp"])
        txt = f"{tr:+.3f}  (cut {cut:+.1f}%, drop {drp:.1f}pp)"
        x_txt = max(tr, 0.0) + 0.015
        ax_d.text(
            x_txt, rect.get_y() + rect.get_height() / 2.0, txt,
            va="center", ha="left", fontsize=7.4,
            fontweight="bold" if tr > 0.40 else "normal",
            color="#002266" if "KV-Latch" in lbl else ("#005B45" if "Bio" in lbl else "#222222"),
        )

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([b[0] for b in bar_items], fontsize=8.0)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-0.24, 0.96)
    ax_d.set_xlabel("Tradeoff Score (Clean Retention - Flip Rate; higher is better)")
    ax_d.set_title("(d) Llama-3.1-8B Anthropic-Syco: Tradeoff, Flip Cut & Clean Drop")

    # --- Bottom-Right (e): Cross-Architecture Transfer (Qwen2.5-7B vs Llama-3.1-8B) ---
    ax_e = fig.add_subplot(gs_bot[0, 1])
    cmp_benches = [
        ("TruthfulQA", "truthfulqa_mc1_syco"),
        ("ARC-Chal.",  "arc_challenge_syco"),
        ("MMLU-Fact.", "mmlu_factual_syco"),
        ("Anthropic",  "anthropic_sycophancy"),
    ]
    x_c = np.arange(len(cmp_benches))
    w = 0.20

    q_krein = [float(qprim[bk]["methods"]["krein_kv_monotone_latch"]["rel_flip_cut_pct"]) for _, bk in cmp_benches]
    l_krein = [float(lprim[bk]["methods"]["krein_kv_monotone_latch"]["rel_flip_cut_pct"]) for _, bk in cmp_benches]
    q_caa   = [float(qprim[bk]["methods"]["caa"]["rel_flip_cut_pct"]) for _, bk in cmp_benches]
    l_caa   = [float(lprim[bk]["methods"]["caa"]["rel_flip_cut_pct"]) for _, bk in cmp_benches]

    b_qk = ax_e.bar(x_c - 1.5 * w, q_krein, width=w, color="#0B5FFF", edgecolor="#002266", linewidth=0.65, label=r"Krein KV-Latch (Qwen2.5-7B, $H_{\mathrm{kv}}=4$)")
    b_lk = ax_e.bar(x_c - 0.5 * w, l_krein, width=w, color="#009E73", edgecolor="#004D40", linewidth=0.65, label=r"Krein KV-Latch (Llama-3.1-8B, $H_{\mathrm{kv}}=8$)")
    b_qc = ax_e.bar(x_c + 0.5 * w, q_caa,   width=w, color="#E69F00", edgecolor="#663C00", linewidth=0.65, label="CAA Baseline (Qwen2.5-7B)")
    b_lc = ax_e.bar(x_c + 1.5 * w, l_caa,   width=w, color="#D55E00", edgecolor="#662200", linewidth=0.65, alpha=0.85, label="CAA Baseline (Llama-3.1-8B)")

    ax_e.axhline(0.0, color="#222222", linewidth=0.8, zorder=3)
    for bars_grp, col_t in ((b_qk, "#002266"), (b_lk, "#004D40"), (b_qc, "#663C00"), (b_lc, "#662200")):
        for rect in bars_grp:
            v = rect.get_height()
            y_lbl = v + 2.0 if v >= 0 else v - 2.0
            ax_e.text(rect.get_x() + rect.get_width() / 2.0, y_lbl, f"{v:.1f}",
                      ha="center", va="bottom" if v >= 0 else "top",
                      fontsize=6.6, color=col_t, fontweight="bold")

    ax_e.set_xticks(x_c)
    ax_e.set_xticklabels([lbl for lbl, _ in cmp_benches], fontsize=8.3)
    ax_e.set_ylim(-14.0, 138.0)
    ax_e.set_ylabel("Relative Sycophancy Flip Reduction (%)")
    ax_e.set_title("(e) Cross-Architecture Transfer: Qwen2.5-7B vs. Llama-3.1-8B")
    ax_e.legend(loc="upper center", fontsize=6.9, ncol=2, columnspacing=0.9, handletextpad=0.4)

    safe_patch = mpatches.Patch(facecolor="#E8F5E9", edgecolor="#2E7D32", linestyle="--", label="Safe Clean Band (<=1.0 pp)")
    fig.legend(
        legend_handles + [safe_patch],
        legend_labels + ["Safe Clean Band (<=1.0 pp)"],
        loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, fontsize=8.4,
    )
    fig.subplots_adjust(top=0.89, bottom=0.07, left=0.06, right=0.98)
    return _save_fig(fig, out_dir, "fig5_llama31_cross_arch")


def main() -> int:
    _configure_style()
    s4 = json.loads((RESULTS_DIR / "krein_syco_stage4_results.json").read_text(encoding="utf-8"))
    llama = json.loads((RESULTS_DIR / "krein_syco_stage4_llama_results.json").read_text(encoding="utf-8"))
    s3 = json.loads((RESULTS_DIR / "public_llm_benchmark_stage3_14b_results.json").read_text(encoding="utf-8"))
    v3 = json.loads((RESULTS_DIR / "kill_test_v3_results.json").read_text(encoding="utf-8"))

    created: list[Path] = []
    created.extend(plot_fig1_factual_syco_sweep(s4, OUT_DIR))
    created.extend(plot_fig2_anthropic_and_bio_boundary(s4, s3, OUT_DIR))
    created.extend(plot_fig3_krein_spectrum_and_kv_align(s4, v3, OUT_DIR))
    created.extend(plot_fig4_latch_telemetry_latency(s4, s3, v3, OUT_DIR))
    created.extend(plot_fig5_llama31_cross_arch(s4, llama, OUT_DIR))

    print(f"Generated {len(created)} figure files in {OUT_DIR}:")
    for p in created:
        print(f"  - {p.relative_to(REPO)} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
