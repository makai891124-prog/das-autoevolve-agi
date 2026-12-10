"""Regenerates publication-grade, non-overlapping symlog figures for the `DAS-AutoEvolve-AGI` monograph."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_JSON = ROOT / "results" / "autoevolve_campaign_report.json"
FIG_DIR = ROOT / "paper" / "figures"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(RES_JSON.read_text(encoding="utf-8"))
    gens = summary["generations"]

    labels = [f"G{g['spec']['generation']}" for g in gens]
    test_ppls = [g["eval"]["heldout_test_ppl"] for g in gens]
    pre_ood = [g["eval"]["ood_pre_adapt_loss"] for g in gens]
    ood_losses = [g["eval"]["ood_post_adapt_loss"] for g in gens]
    forget_ppls = [g["eval"]["anchor_forgetting_delta_ppl"] for g in gens]
    accepted_flags = [g["accepted"] for g in gens]
    colors = ["#15803d" if ok else "#d97706" for ok in accepted_flags]

    # ------------------------------------------------------------------
    # Figure 1: 4-Panel 11-Generation (`G0..G10`) Evolutionary Trajectory
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.0), dpi=240)
    fig.patch.set_facecolor("white")

    # Panel A: Held-Out WikiText-103 Test Perplexity
    ax = axes[0, 0]
    bars = ax.bar(labels, test_ppls, color=colors, edgecolor="#1e293b", linewidth=0.9)
    ax.set_title("(A) Held-Out WikiText-103 Test PPL (Green=Accepted, Amber=Falsified)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Held-Out Test Perplexity (Lower is Better)")
    ax.set_ylim(520, 1020)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, test_ppls):
        ax.text(b.get_x() + b.get_width() / 2, v + 7.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel B: Continual Lifelong OOD Stream Adaptation Loss
    ax = axes[0, 1]
    x = np.arange(len(labels))
    w = 0.37
    capped_post = [min(v, 7.35) for v in ood_losses]
    ax.bar(x - w / 2, pre_ood, width=w, color="#94a3b8", edgecolor="#1e293b", linewidth=0.8, label="Pre-TTT Static Loss")
    bars_o = ax.bar(x + w / 2, capped_post, width=w, color=colors, edgecolor="#1e293b", linewidth=0.8, label="Post-TTT Adapted Loss")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("(B) Continual Unseen Distant Monograph NLL (G10: 6.39 -> 5.98 nats)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Unseen Continuation NLL (nats)")
    ax.set_ylim(5.65, 7.45)
    ax.annotate("G2: 16.02\n(exploded)", xy=(2 + w / 2, 7.33), xytext=(2.45, 7.18),
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0), fontsize=7.5, color="#b91c1c", fontweight="bold")
    ax.annotate("G10: 5.98\n(+6.37% gain)", xy=(10 + w / 2, 5.98), xytext=(7.6, 5.76),
                arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.2), fontsize=8.0, color="#15803d", fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Symlog Catastrophic Forgetting Across 10 Orders of Magnitude!
    ax = axes[1, 0]
    bars_f = ax.bar(labels, forget_ppls, color=colors, edgecolor="#1e293b", linewidth=0.9)
    ax.set_yscale("symlog", linthresh=0.05)
    ax.axhline(1.5, color="#dc2626", linestyle="--", linewidth=1.4, label="Anti-Goodhart Gate Limit (+1.50 PPL)")
    ax.set_ylim(0.0, 2.5e9)
    ax.set_title("(C) Protected Anchor Forgetting ΔPPL (Symlog Across 10 Orders of Magnitude)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Anchor Validation ΔPPL (Symlog Scale)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars_f, forget_ppls):
        lbl = "4.85e8" if v > 1e6 else (f"{v:.1f}" if v >= 10 else f"{v:.3f}")
        y_pos = v * 1.38 if v >= 0.05 else v + 0.008
        ax.text(b.get_x() + b.get_width() / 2, y_pos, lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    # Panel D: OpenEvolve 2D Quality-Diversity MAP-Elites Projection (Symlog Y + Non-Overlapping Labels)
    ax = axes[1, 1]
    offsets = {
        0: (-18, -13),
        1: (-18, 8),
        2: (8, 4),
        3: (-22, 6),
        4: (-20, -14),
        5: (7, -11),
        6: (7, 6),
        7: (-22, 9),
        8: (7, -12),
        9: (-22, -13),
        10: (-26, 8),
    }
    ax.set_yscale("symlog", linthresh=1.0)
    for g in gens:
        gi = g["spec"]["generation"]
        met_eff = 100.0 * (1.0 - g["eval"]["active_strut_compute_fraction"])
        p_gain = g["eval"]["ood_plasticity_gain_pct"]
        ok = g["accepted"]
        mk = "o" if ok else "X"
        col = "#15803d" if ok else "#d97706"
        sz = 135 if ok else 95
        ax.scatter(met_eff, p_gain, s=sz, c=col, marker=mk, edgecolors="#0f172a", linewidths=1.0, zorder=4)
        dx, dy = offsets.get(gi, (6, 5))
        ax.annotate(f"G{gi}", (met_eff, p_gain), textcoords="offset points", xytext=(dx, dy), fontsize=8.2, fontweight="bold")
    ax.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax.set_xlim(83.5, 98.5)
    ax.set_ylim(-250, 20)
    ax.set_title("(D) OpenEvolve 2D QD Grid (Compute Saved vs OOD Plasticity)", fontsize=9.6, fontweight="bold")
    ax.set_xlabel("Dense FFN Strut Compute Eliminated (%)")
    ax.set_ylabel("Continual OOD Plasticity Gain (%, Symlog)")
    ax.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "autoevolve_trajectory.pdf")
    fig.savefig(FIG_DIR / "autoevolve_trajectory.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Porter-Thomas Spectral Entropy & Levy S^511 Separation
    # ------------------------------------------------------------------
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2), dpi=240)
    fig2.patch.set_facecolor("white")

    # Left: Walsh Spectral Entropy (No-Free-Lunch Honesty Separation)
    cats = ["1-Term Parity\n(x0⊕x3⊕x7)", "4-Term Sparse\nComposition", "12-Term Sparse\nCircuit", "Cryptographic\nRandom Noise"]
    entropies = [0.000, 0.200, 0.358, 0.894]
    c_bars = ["#0d9488", "#0d9488", "#0d9488", "#dc2626"]
    b1 = ax1.bar(cats, entropies, color=c_bars, edgecolor="#1e293b", width=0.52)
    ax1.axhline(0.80, color="#1d4ed8", linestyle="--", linewidth=1.5, label="Calibrated NFL Epistemic Gate (H_norm = 0.80)")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Normalized Walsh Spectral Entropy (H / n)")
    ax1.set_title("(A) Porter-Thomas Walsh Entropy & No-Free-Lunch Gate", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8.2, loc="upper left")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(b1, entropies):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Right: 3-Round Continual Plasticity vs Forgetting Discovery Cascade
    mechanisms = [
        "G2: Naive\nUnprojected",
        "G3: 90%-Quantile\nSoft Orthogonal",
        "G7: Isotropic S^511\nNorm Dead-Zone",
        "G10: 1D Levy\nDirectional Dead-Zone",
    ]
    gains = [-134.97, 4.45, 0.00, 6.37]
    forgets = [4.85e8, 250.71, 0.025, 0.025]
    x2 = np.arange(len(mechanisms))
    ax2_r = ax2.twinx()
    p1 = ax2.bar(x2 - 0.18, [max(g, -15.0) for g in gains], width=0.34, color="#15803d", edgecolor="#1e293b", label="OOD Plasticity Gain (%)")
    p2 = ax2_r.bar(x2 + 0.18, forgets, width=0.34, color="#ea580c", edgecolor="#1e293b", alpha=0.88, label="Anchor Forgetting ΔPPL")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(mechanisms, fontsize=8.2)
    ax2.set_ylim(-18, 9.0)
    ax2.axhline(0, color="#475569", linewidth=0.8)
    ax2_r.set_yscale("symlog", linthresh=0.05)
    ax2_r.set_ylim(0, 2e9)
    ax2.set_ylabel("OOD Plasticity Gain (%)", color="#15803d", fontweight="bold")
    ax2_r.set_ylabel("Protected Anchor Forgetting ΔPPL (Symlog)", color="#ea580c", fontweight="bold")
    ax2.set_title("(B) 3-Round Continual Learning Mechanism Evolution", fontsize=10, fontweight="bold")
    ax2.annotate("-135% (collapsed)", xy=(0 - 0.18, -14.8), xytext=(0.05, -13.5), fontsize=7.5, color="#b91c1c", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.30)

    plt.tight_layout()
    fig2.savefig(FIG_DIR / "levy_and_nfl_mechanisms.pdf")
    fig2.savefig(FIG_DIR / "levy_and_nfl_mechanisms.png")
    plt.close(fig2)
    print("REGENERATED_POLISHED_FIGURES_OK")


if __name__ == "__main__":
    main()
