"""ICML Investigation — Unknown-K Robustness Stress Test (CPU-only, zero training needed).

Evaluates RAW+KM, RAW+CW (Cap-Ward on raw features), and PLDA+CW (Cap-Ward on Dual-Pow SOWF features)
across mis-specified cluster budgets K_hat in {0.8K, 0.9K, 1.0K, 1.1K, 1.2K} on saved frozen & adapted
`.npz` caches (IN100-LT, FGVC-Aircraft-100, CIFAR-100-LT IR=50, Stanford Cars-196).

Reports:
  - Standard GCD Hungarian Accuracy (All / Old / New) with unequal clusters (pad cost matrix to max(C, K_hat))
  - NMI (Normalized Mutual Information — invariant to cluster count)
  - ARI (Adjusted Rand Index — invariant to cluster count)
  - Mean ± SD across 3 clustering seeds (0, 1, 2)

Saves: `D:\gcd-hosts\icml_investigation_20261228\results\e5_unknown_k_stress.csv`
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

WORKTREE = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from sowf_a6000.ebward_plugin import eb_ward_merge
from sowf_a6000.eval_suite import run_greedy_kmeans_gpu
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, l2_norm

OUT_DIR = Path(r"D:\gcd-hosts\icml_investigation_20261228\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_ROOT = Path(r"D:\gcd-hosts\research_redesign\evidence")


def load_npz_unified(p: Path) -> Dict[str, object]:
    d = np.load(p, allow_pickle=False)
    def _get(*names):
        for n in names:
            if n in d:
                return d[n]
        return None
    return dict(
        xl=_get("x_lab", "xl").astype(np.float32),
        yl=_get("y_lab", "yl").astype(np.int64),
        xu=_get("x_du", "xu").astype(np.float32),
        yu=_get("y_du", "yu").astype(np.int64),
        xt=_get("x_test", "xt").astype(np.float32),
        yt=_get("y_test", "yt").astype(np.int64),
        K=int(_get("num_known")),
        C=int(_get("num_classes")),
    )


def eval_clustering_unequal_k(y_true: np.ndarray, y_pred: np.ndarray, K_known: int) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    # Remap arbitrary pred labels to 0..M-1
    _, y_pred = np.unique(y_pred, return_inverse=True)
    D = max(int(y_true.max()) + 1, int(y_pred.max()) + 1)
    w = np.zeros((D, D), dtype=np.int64)
    np.add.at(w, (y_pred, y_true), 1)
    r, c = linear_sum_assignment(w.max() - w)
    mp = {int(ri): int(ci) for ri, ci in zip(r, c)}
    mapped = np.array([mp.get(int(p), -1) for p in y_pred], dtype=np.int64)
    cor = mapped == y_true
    is_k = y_true < K_known
    return {
        "all_acc": 100.0 * float(cor.mean()),
        "old_acc": 100.0 * float(cor[is_k].mean()) if is_k.any() else np.nan,
        "new_acc": 100.0 * float(cor[~is_k].mean()) if (~is_k).any() else np.nan,
        "nmi": 100.0 * float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": 100.0 * float(adjusted_rand_score(y_true, y_pred)),
    }


def main() -> None:
    targets: List[Tuple[str, Path]] = [
        ("IN100-LT (ep0)", EVIDENCE_ROOT / "ijcai_step23_modal/dr_bacon_in100_s0_50ep_lr00/final_features.npz"),
        ("Aircraft (adapted)", EVIDENCE_ROOT / "ijcai_step23_modal/dr_bacon_air_s0_60ep_lr03/final_features.npz"),
        ("C100-IR50 (plain)", EVIDENCE_ROOT / "modal_bacon_v2/bacon_v2_c100_ir50_s1_100ep_plain/final_features.npz"),
        ("Cars-196 (plain)", EVIDENCE_ROOT / "kaggle_wave5/cars_s1_200ep_plain/final_features.npz"),
    ]
    ratios = [0.8, 0.9, 1.0, 1.1, 1.2]
    seeds = [0, 1, 2]
    rows: List[Dict] = []

    for ds_name, npz_path in targets:
        if not npz_path.is_file():
            print(f"[SKIP] missing {npz_path}", flush=True)
            continue
        u = load_npz_unified(npz_path)
        xl, yl = l2_norm(u["xl"]), u["yl"]
        xu = l2_norm(u["xu"])
        xt, yt = l2_norm(u["xt"]), u["yt"]
        K, C = u["K"], u["C"]

        tr = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", dual_beta=0.20, class_balanced_w=True).fit(xl, yl, xu)
        zl = l2_norm(tr.transform(xl))
        zt = l2_norm(tr.transform(xt))

        print(f"\n=== Unknown-K Stress Test: {ds_name} (True C={C}, K={K}) ===", flush=True)
        for r in ratios:
            k_hat = max(K + 1, int(round(C * r)))
            for method, feats_t, feats_l, kind in [
                ("RAW+KM", xt, xl, "km"),
                ("RAW+CW", xt, xl, "cw"),
                ("PLDA+CW", zt, zl, "cw"),
            ]:
                mets = []
                for sd in seeds:
                    if kind == "km":
                        pred = run_greedy_kmeans_gpu(feats_t, k_hat, seed=sd)
                    else:
                        pred = eb_ward_merge(feats_t, num_classes=k_hat, xl=feats_l, yl=yl, mode="eb_ward", seed=sd)["pred"]
                    mets.append(eval_clustering_unequal_k(yt, pred, K))
                agg = {k: float(np.mean([m[k] for m in mets])) for k in mets[0]}
                agg_sd = {f"{k}_sd": float(np.std([m[k] for m in mets], ddof=0)) for k in mets[0]}
                rows.append({
                    "dataset": ds_name,
                    "true_C": C,
                    "ratio": r,
                    "k_hat": k_hat,
                    "method": method,
                    **agg,
                    **agg_sd,
                })
            # Print compact row for ratio r
            sub_r = [x for x in rows if x["dataset"] == ds_name and x["ratio"] == r]
            s_str = " | ".join(f"{x['method']}: All={x['all_acc']:.2f} NMI={x['nmi']:.2f}" for x in sub_r)
            print(f"  K_hat={k_hat:3d} ({r:.1f}x) -> {s_str}", flush=True)

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "e5_unknown_k_stress.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv} ({len(df)} rows)", flush=True)


if __name__ == "__main__":
    main()
