"""Generate publication-grade ICML figures (with exact source CSVs) for:
  - Figure 1: Method-independent failure of standard LT-GCD hosts (E1: pre-clustering Novel purity & margin collapse + 4-way error decomposition, zero mention of SW-GCD).
  - Figure 2: Causal mechanism interventions — (a) E2-H3 single-step & 5-epoch gradient replay vs norm-matched random control; (b) E3 Known-subspace 8-transform comparison & gamma-quantile Fisher SNR.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(r"D:\gcd-hosts\icml_investigation_20261228\results")
FIG = Path(r"D:\gcd-hosts\icml_investigation_20261228\figures")
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def make_fig1_e1() -> None:
    df = pd.read_csv(RES / "e1_decomposition.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: IN100-LT pre-clustering pur@5 (Old vs New) across epochs for BaCon & SimGCD
    ax = axes[0]
    stages = ["frozen_lr0", "ep010_lr10", "ep030_lr10", "final_lr10"]
    x = np.arange(len(stages))
    xlabels = ["ep0\n(Frozen)", "ep10", "ep30", "ep50\n(Final)"]
    for grp, ls, name in [("IN100_BaCon", "-", "BaCon-V2"), ("IN100_SimGCD", "--", "SimGCD")]:
        sub = df[(df["group"] == grp) & (df["decoder"] == "RAW_KM")].set_index("stage").loc[stages]
        ax.plot(x, sub["pur@5_old"], ls=ls, marker="o", color="#2563EB", lw=2, label=f"{name} Known")
        ax.plot(x, sub["pur@5_new"], ls=ls, marker="s", color="#DC2626", lw=2, label=f"{name} Novel")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Raw Pre-Clustering Purity@5 (%)")
    ax.set_title("(a) IN100-LT: Asymmetric Novel Drift\n(Before Any Clustering)")
    ax.set_ylim(81, 93)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, loc="lower left", ncol=2)

    # Panel B: Decoder Separation on IN100-LT (Frozen vs Final lr=1.0, BaCon & SimGCD)
    ax = axes[1]
    decs = ["HEAD", "RAW_KM", "RAW_AW"]
    dlabels = ["Native\nHEAD", "Raw\nK-Means", "Raw\nAnchored-Ward"]
    w = 0.25
    xd = np.arange(len(decs))
    f_vals = [df[(df["group"] == "IN100_SimGCD") & (df["stage"] == "frozen_lr0") & (df["decoder"] == d)]["new_acc"].values[0] for d in decs]
    b_vals = [df[(df["group"] == "IN100_BaCon") & (df["stage"] == "final_lr10") & (df["decoder"] == d)]["new_acc"].values[0] for d in decs]
    s_vals = [df[(df["group"] == "IN100_SimGCD") & (df["stage"] == "final_lr10") & (df["decoder"] == d)]["new_acc"].values[0] for d in decs]
    ax.bar(xd - w, f_vals, width=w, color="#64748B", label="Frozen DINOv2 (ep0)")
    ax.bar(xd, b_vals, width=w, color="#EA580C", label="BaCon-V2 (final)")
    ax.bar(xd + w, s_vals, width=w, color="#DC2626", label="SimGCD (final)")
    for i in range(len(decs)):
        ax.text(xd[i] - w, f_vals[i] + 1.2, f"{f_vals[i]:.1f}", ha="center", fontsize=8)
        ax.text(xd[i], b_vals[i] + 1.2, f"{b_vals[i]:.1f}", ha="center", fontsize=8)
        ax.text(xd[i] + w, s_vals[i] + 1.2, f"{s_vals[i]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xd)
    ax.set_xticklabels(dlabels)
    ax.set_ylabel("Unseen Novel Accuracy (%)")
    ax.set_title("(b) Novel Collapse Persists Across\nAll Independent Decoders (IN100-LT)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, loc="upper left")

    # Panel C: Regime Flip — Near-Pretrain (IN100) vs Domain-Shift (Aircraft) LOO Margin N-vs-K
    ax = axes[2]
    cats = ["IN100\nFrozen", "IN100\nBaCon lr1", "IN100\nSimGCD lr1", "Aircraft\nFrozen", "Aircraft\nBaCon lr0.3", "Aircraft\nBaCon lr1"]
    lookups = [
        ("IN100_BaCon", "frozen_lr0"), ("IN100_BaCon", "final_lr10"), ("IN100_SimGCD", "final_lr10"),
        ("AIR_BaCon", "frozen_lr0"), ("AIR_BaCon", "lr03_opt"), ("AIR_BaCon", "final_lr10"),
    ]
    margins = [df[(df["group"] == g) & (df["stage"] == s) & (df["decoder"] == "RAW_KM")]["margin_N_vs_K"].values[0] for g, s in lookups]
    colors = ["#475569", "#DC2626", "#B91C1C", "#475569", "#16A34A", "#F59E0B"]
    bars = ax.bar(np.arange(len(cats)), margins, color=colors, width=0.62)
    ax.axhline(0.0, color="black", lw=0.8)
    for bar, v in zip(bars, margins):
        ax.text(bar.get_x() + bar.get_width() / 2, v + (0.015 if v >= 0 else -0.03), f"{v:+.3f}", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("LOO Cosine Margin (Novel vs Nearest Known)")
    ax.set_title("(c) Regime Reversal in Raw Margin\n(Near-Pretrain vs Domain-Shift)")
    ax.set_ylim(-0.07, 0.50)
    ax.grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    fig.savefig(FIG / "fig1_e1_host_failure_independent_of_method.png", dpi=220)
    plt.close(fig)
    print("[FIG1 OK]", FIG / "fig1_e1_host_failure_independent_of_method.png")


def make_fig2_e2_e3() -> None:
    h3 = pd.read_csv(RES / "e2_h3_gradient_replay.csv")
    e3b = pd.read_csv(RES / "e3_8transform_comparison.csv")
    e3a = pd.read_csv(RES / "e3_pseudo_novel_intervention.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4))

    # Panel A: E2-H3 Gradient Replay (Novel purity@5 vs step across 6 branches)
    ax = axes[0]
    styles = {
        "random_norm_ctrl": ("#64748B", "--", "o", "Random Update (Same L2 Norm)"),
        "swgcd_dual_pow": ("#16A34A", "-", "D", "Full + SW-GCD (Norm 25.0)"),
        "unsup_only": ("#2563EB", "-.", "^", "Unsup Only (No Known CE/SupCon)"),
        "no_memax": ("#9333EA", ":", "v", "Full w/o Me-Max"),
        "sup_only": ("#EA580C", "-", "s", "Supervised Known Only"),
        "full_simgcd": ("#DC2626", "-", "X", "Full SimGCD (Norm 24.1)"),
    }
    for br, (col, ls, mk, lbl) in styles.items():
        sub = h3[h3["branch"] == br].sort_values("step")
        ax.plot(sub["step"], sub["pur5_new"], color=col, ls=ls, marker=mk, lw=2, markersize=5, label=lbl)
    ax.set_xlabel("Gradient Steps (CIFAR-100 IR50, Locked Batch & RNG)")
    ax.set_ylabel("Held-Out Novel Purity@5 (%)")
    ax.set_title("(a) E2-H3: Causal Loss-Term Replay\n(Directional Known Pull vs Random Drift)")
    ax.set_ylim(38, 82)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel B: E3 Part A — Unseen Pseudo-Novel Fisher SNR across gamma quartiles (Q1..Q4)
    ax = axes[1]
    qs = ["Q1_fisher", "Q2_fisher", "Q3_fisher", "Q4_fisher"]
    xq = np.arange(4)
    w = 0.25
    for idx_d, (ds, col, lbl) in enumerate([
        ("IN100-LT_ep0", "#2563EB", "IN100-LT (ep0)"),
        ("Aircraft_ep0", "#DC2626", "Aircraft (ep0)"),
        ("C100-IR50_plain", "#16A34A", "C100-IR50"),
    ]):
        sub = e3a[e3a["dataset"] == ds]
        means = [sub[q].mean() for q in qs]
        sds = [sub[q].std() for q in qs]
        ax.bar(xq + (idx_d - 1) * w, means, yerr=sds, width=w, capsize=3, color=col, label=lbl)
    ax.set_xticks(xq)
    ax.set_xticklabels(["Q1\n(Lowest γ)", "Q2", "Q3", "Q4\n(Highest γ)"])
    ax.set_ylabel("Unseen Pseudo-Novel Fisher SNR")
    ax.set_title("(b) E3-A: Unseen Class Signal Concentrates\n23x–31x in High-γ Subspace (Zero Novel GT)")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(fontsize=8)

    # Panel C: E3 Part B — 8-Transform Paired Comparison on True Test (Cap-Ward All Acc)
    ax = axes[2]
    order = ["1_Raw", "3_Total_Whiten", "7_Shuffled_Known", "8_Random_Basis", "4_Within_Only", "5_Wiener_b0", "6_DualPow_b02"]
    short = ["Raw", "Total\nZCA", "Shuffled\nKnown", "Random\nBasis", "Within\nOnly", "Wiener\n(β=0)", "Dual-Pow\n(β=0.2)"]
    xt = np.arange(len(order))
    w = 0.25
    for idx_d, (ds, col, lbl) in enumerate([
        ("IN100-LT_ep0", "#2563EB", "IN100-LT"),
        ("C100-IR50_plain", "#16A34A", "C100-IR50"),
        ("Aircraft_ep0", "#DC2626", "Aircraft"),
    ]):
        sub = e3b[e3b["dataset"] == ds].set_index("transform").loc[order]
        ax.bar(xt + (idx_d - 1) * w, sub["CW_all"], width=w, color=col, label=lbl)
    ax.set_xticks(xt)
    ax.set_xticklabels(short, fontsize=7.5)
    ax.set_ylabel("Test All Accuracy (%) [Cap-Ward]")
    ax.set_title("(c) E3-B: Semantic Known Alignment vs\nWhitening / Shuffled / Random-Basis")
    ax.set_ylim(15, 95)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG / "fig2_e2h3_and_e3_causal_interventions.png", dpi=220)
    plt.close(fig)
    print("[FIG2 OK]", FIG / "fig2_e2h3_and_e3_causal_interventions.png")


if __name__ == "__main__":
    make_fig1_e1()
    make_fig2_e2_e3()
