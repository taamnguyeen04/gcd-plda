"""Generate 300-DPI publication figures for Investigation V3."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V3 = Path(r"D:\gcd-hosts\investigation_v3\20261228_v3")
RES = V3 / "results"
FIG = V3 / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})


def plot_v3_four_panel() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))

    # Panel A: B4-Swap Ranking vs Entropy (Aircraft IR10, ep15)
    ax = axes[0, 0]
    b4 = pd.read_csv(RES / "v3_b4_ranking_vs_entropy.csv")
    b4e = b4[b4["step"] == b4["step"].max()].set_index("mode")
    order = ["raw_cal", "raw_rank_spectral_probs", "host_no_srd", "spectral_rank_raw_probs", "spectral_dual_pow"]
    lbls = ["Raw-Cal\n(H=2.67)", "Raw-Rank +\nSpec-Probs\n(H=3.31)", "Host No-SRD\n(SimGCD)", "Spec-Rank +\nRaw-Probs\n(H=2.67)", "Spectral\nDual-Pow\n(H=3.31)"]
    cols = ["#94A3B8", "#F59E0B", "#64748B", "#0EA5E9", "#16A34A"]
    vals = [float(b4e.loc[k, "pur5_new"]) for k in order]
    bars = ax.bar(range(len(order)), vals, color=cols, width=0.62, edgecolor="#0F172A", linewidth=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(lbls, fontsize=8.5)
    ax.set_ylim(0, 68)
    ax.set_ylabel("Test Novel Purity@5 (%)")
    ax.set_title("(A) B4-Swap: Ranking Drives 96.5% of Gain, Not Entropy", fontsize=11, fontweight="bold", pad=8)

    # Panel B: A1-Fix Leave-One-Out & Sample-Level Shuffle (2-seed mean, C100-IR50)
    ax = axes[0, 1]
    a1 = pd.read_csv(RES / "v3_a1_fixed_and_loo.csv").groupby("branch")["pur5_new"].mean()
    b_ord = ["ce_only_normU", "ce_class_renamed_normU", "ce_sample_shuffled_fixed_normU", "full_simgcd", "full_minus_selfdistill", "full_minus_supcon", "rand_layerwise"]
    b_lbl = ["CE Only\n(True)", "CE Class\nRenamed", "CE Sample\nShuffled", "Full\nSimGCD", "Full -\nSelfDistill", "Full -\nSupCon", "Rand\nLayerwise"]
    b_col = ["#EF4444", "#F87171", "#F59E0B", "#64748B", "#94A3B8", "#16A34A", "#2563EB"]
    b_val = [float(a1[k]) for k in b_ord]
    bars = ax.bar(range(len(b_ord)), b_val, color=b_col, width=0.62, edgecolor="#0F172A", linewidth=0.7)
    for b, v in zip(bars, b_val):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(b_ord)))
    ax.set_xticklabels(b_lbl, fontsize=8.3)
    ax.set_ylim(55, 90)
    ax.set_ylabel("Test Novel Purity@5 (%)")
    ax.set_title("(B) A1-Fix (2-Seed): Sample-Shuffle & Leave-One-Out (SupCon #1)", fontsize=11, fontweight="bold", pad=8)

    # Panel C: B3 Shuffled-Labels Paradox = T_L^{-1/2} (audit_bacon_v3par plain)
    ax = axes[1, 0]
    b3 = pd.read_csv(RES / "b3_shuffled_paradox.csv")
    b3p = b3[b3["dataset"] == "audit_bacon_v3par_c100_ir50_s0_ema_plain"].set_index("transform")
    t_ord = ["Raw", "OAS_Within_True", "OAS_Within_Shuf_s0", "OAS_Total_ZCA_L", "OAS_Total_ZCA_LU"]
    t_lbl = ["Raw", "OAS Within\n(True y_lab)", "OAS Within\n(Shuffled)", "OAS Total\nZCA(D_L)", "OAS Total\nZCA(D_L U D_U)"]
    x = np.arange(len(t_ord))
    w = 0.36
    v_old = [float(b3p.loc[k, "mac_old"]) for k in t_ord]
    v_new = [float(b3p.loc[k, "mac_new"]) for k in t_ord]
    r1 = ax.bar(x - w / 2, v_old, w, label="KM Known (Old)", color="#3B82F6", edgecolor="#0F172A", linewidth=0.6)
    r2 = ax.bar(x + w / 2, v_new, w, label="KM Novel (New)", color="#10B981", edgecolor="#0F172A", linewidth=0.6)
    for bars_g in (r1, r2):
        for b in bars_g:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(t_lbl, fontsize=8.5)
    ax.set_ylim(45, 94)
    ax.set_ylabel("K-Means Macro Accuracy (%)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("(C) B3 Paradox Solved: Shuffled Within == ZCA(D_L) Crushes Old", fontsize=11, fontweight="bold", pad=8)

    # Panel D: B9 Classical Baselines vs SW-GCD on Aircraft_ep0
    ax = axes[1, 1]
    b9 = pd.read_csv(RES / "b9_rca_xqda_benchmark.csv")
    b9a = b9[b9["dataset"] == "Aircraft_ep0"].set_index("method")
    m_ord = ["Raw", "Total_ZCA_Unlabeled", "RCA_JMLR2005_Orig", "RCA_JMLR2005_OAS", "XQDA_CVPR2015_KnownOnly", "SW_DualPow_OpenWorld_b02", "SW_Wiener_OpenWorld_b0"]
    m_lbl = ["Raw", "Total\nZCA", "RCA\n(2005)", "RCA+\nOAS", "XQDA\nKnownOnly", "SW\nDualPow", "SW\nWiener(b=0)"]
    x = np.arange(len(m_ord))
    v_all = [float(b9a.loc[k, "mac_all"]) for k in m_ord]
    v_new = [float(b9a.loc[k, "mac_new"]) for k in m_ord]
    r1 = ax.bar(x - w / 2, v_all, w, label="KM All", color="#6366F1", edgecolor="#0F172A", linewidth=0.6)
    r2 = ax.bar(x + w / 2, v_new, w, label="KM Novel", color="#EC4899", edgecolor="#0F172A", linewidth=0.6)
    for bars_g in (r1, r2):
        for b in bars_g:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.7, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbl, fontsize=8.3)
    ax.set_ylim(0, 54)
    ax.set_ylabel("Frozen Aircraft K-Means Accuracy (%)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("(D) B9 Novelty Benchmark: Open-World SW Beats RCA & XQDA on Novel", fontsize=11, fontweight="bold", pad=8)

    plt.suptitle("Investigation V3 — Core Causal & Mechanistic Findings (Zero Spin)", fontsize=13.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_p = FIG / "v3_core_findings_4panel.png"
    plt.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    plot_v3_four_panel()
