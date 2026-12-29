"""Generate Figure 3: Controlled 100-Epoch E4 Training Ablations on Modal L4
(Left: FGVC-Aircraft-100 SimGCD 4 arms; Right: CIFAR-100-LT IR=50 BaCon-V2 8 arms including LR=0.2 tuned control).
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
    "figure.dpi": 220,
})


def main() -> None:
    df = pd.read_csv(RES / "e4_modal_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), gridspec_kw={"width_ratios": [1.0, 1.55]})

    # Panel A: FGVC-Aircraft-100 IR=10 (SimGCD, 100 ep, Domain-Shift)
    ax = axes[0]
    air_order = [
        ("e4_air_simgcd_random_basis", "Random\nBasis"),
        ("e4_air_simgcd_shuffled_known", "Shuffled\nKnown"),
        ("e4_air_simgcd_within_only", "Within\nOnly"),
        ("e4_air_simgcd_dual_pow", "Dual-Pow\n(SW-GCD)"),
    ]
    sub_a = df.set_index("run_name").loc[[k for k, _ in air_order]]
    x = np.arange(len(air_order))
    w = 0.26
    b1 = ax.bar(x - w, sub_a["raw_te_km"], width=w, color="#2563EB", label="Test RAW+KM")
    b2 = ax.bar(x, sub_a["plda_te_cw"], width=w, color="#16A34A", label="Test PLDA+CW")
    b3 = ax.bar(x + w, sub_a["plda_du_cw_mac"], width=w, color="#F59E0B", label="D_U PLDA+CW")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in air_order], fontsize=8.5)
    ax.set_ylabel("Macro All Accuracy (%)")
    ax.set_title("(a) FGVC-Aircraft-100 (Domain-Shift, SimGCD 100ep)\nBoth Σ_W Alignment & Σ_T Spectral Gain Essential")
    ax.set_ylim(15, 64)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: CIFAR-100-LT IR=50 (BaCon-V2, 100 ep, Near-Pretrain Golden Counterexample)
    ax = axes[1]
    c100_order = [
        ("e4_c100ir50_bacon_shuffled_known", "Shuffled\nKnown"),
        ("e4_c100ir50_bacon_random_basis", "Random\nBasis"),
        ("e4_c100ir50_bacon_raw_cal", "Raw\nCal."),
        ("e4_c100ir50_bacon_zca_total", "Total\nZCA"),
        ("e4_c100ir50_bacon_wiener", "Wiener\n(β=0)"),
        ("e4_c100ir50_bacon_within_only", "Within\nOnly"),
        ("e4_c100ir50_bacon_lr02_tuned", "Host\nLR=0.2"),
        ("e4_c100ir50_bacon_dual_pow", "Dual-Pow\n(SW-GCD)"),
    ]
    sub_c = df.set_index("run_name").loc[[k for k, _ in c100_order]]
    xc = np.arange(len(c100_order))
    b1 = ax.bar(xc - w, sub_c["raw_te_km"], width=w, color="#2563EB", label="Test RAW+KM")
    b2 = ax.bar(xc, sub_c["plda_te_cw"], width=w, color="#16A34A", label="Test PLDA+CW")
    b3 = ax.bar(xc + w, sub_c["plda_du_cw_mac"], width=w, color="#F59E0B", label="D_U PLDA+CW")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", fontsize=6.8)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in c100_order], fontsize=7.8)
    ax.set_ylabel("Macro All Accuracy (%)")
    ax.set_title("(b) CIFAR-100-LT IR=50 (Near-Pretrain, BaCon-V2 100ep)\nΣ_W Lifts RAW+KM +7.3 pp; LR=0.2 Matches on Near-Pretrain Only")
    ax.set_ylim(58, 87)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out = FIG / "fig3_e4_training_ablations.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("[FIG3 OK]", out)


if __name__ == "__main__":
    main()
