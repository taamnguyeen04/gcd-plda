"""ICML Investigation — E3: Direct Intervention on Known Within-Class Covariance (Sigma_W) Subspace.

Tests the deepest scientific assumption of Open-World PLDA / SW-GCD strictly on pretrained (ep0 / frozen)
DINOv2 features BEFORE any SW-GCD training:

  Part A — Pseudo-Novel Class Split (Zero True-Novel Labels Used):
    Split the K Known classes into `Source` (half) and `Pseudo-Novel` (half) across 3 random class splits.
    Fit Sigma_W ONLY on Source classes, Sigma_T on Source U Pseudo-Novel (unlabeled).
    Evaluate on held-out Test queries of Pseudo-Novel:
      1. Do high-Sigma_W / low-gamma (gamma <= 1) directions actually have higher within-class variance
         and lower between/within SNR in unseen Pseudo-Novel classes?
      2. Direct subspace intervention: drop gamma <= 1 (and quantile bins Q1..Q4), compare against
         matched-dimension random direction removal, then RESTORE dropped directions to verify reversal.

  Part B — Paired 8-Transform Comparison on True Unseen Novel Classes (Test & D_U):
    Compare 8 transforms on identical queries:
      1. Raw (L2)
      2. Center-only
      3. Total Whitening (ZCA on Sigma_T)
      4. Within-Only Whitening (Sigma_W^{-1/2})
      5. Wiener (beta=0)
      6. Dual-Pow (beta=0.20)
      7. Shuffled-Known (class-count-preserving label shuffle before Sigma_W — killer semantic control!)
      8. Random-Basis (exact matched singular-value spectrum of Dual-Pow T, random orthogonal basis!)

  Part C — Long-Tail Frequency Perturbation (Fix W vary T frequency; Fix T vary W source):
    Tests whether LT causes Sigma_W estimation noise OR suppresses Novel-tail directions in Sigma_T.

Saves:
  - `results/e3_pseudo_novel_intervention.csv`
  - `results/e3_8transform_comparison.csv`
  - `results/e3_lt_perturbation.csv`
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

WORKTREE = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from scipy.optimize import linear_sum_assignment
from sowf_a6000.ebward_plugin import eb_ward_merge
from sowf_a6000.eval_suite import run_greedy_kmeans_gpu
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, l2_norm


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


def cluster_acc_all_old_new(y_true: np.ndarray, y_pred: np.ndarray, K: int) -> Tuple[float, float, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    D = max(int(y_true.max()), int(y_pred.max())) + 1
    w = np.zeros((D, D), dtype=np.int64)
    np.add.at(w, (y_pred, y_true), 1)
    r, c = linear_sum_assignment(w.max() - w)
    mp = {int(ri): int(ci) for ri, ci in zip(r, c)}
    mapped = np.array([mp.get(int(p), -1) for p in y_pred], dtype=np.int64)
    cor = mapped == y_true
    is_k = y_true < K
    return (
        100.0 * float(cor.mean()),
        100.0 * float(cor[is_k].mean()) if is_k.any() else np.nan,
        100.0 * float(cor[~is_k].mean()) if (~is_k).any() else np.nan,
    )

OUT_DIR = Path(r"D:\gcd-hosts\icml_investigation_20261228\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_ROOT = Path(r"D:\gcd-hosts\research_redesign\evidence")


def knn_purity(x: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    xn = l2_norm(x).astype(np.float32)
    S = xn @ xn.T
    np.fill_diagonal(S, -1e9)
    idx = np.argpartition(-S, kth=min(k, len(y) - 2), axis=1)[:, :k]
    return 100.0 * float((y[idx] == y[:, None]).mean())


def subspace_snr(x: np.ndarray, y: np.ndarray, basis: np.ndarray) -> Tuple[float, float, float]:
    """Measure within-class scatter, between-class scatter, and Fisher ratio of (x, y) projected onto `basis` [D, m]."""
    proj = x @ basis  # [N, m]
    uniq = np.unique(y)
    mus, ws = [], []
    for c in uniq:
        m = y == c
        if m.sum() < 2:
            continue
        xc = proj[m]
        mu = xc.mean(axis=0)
        mus.append(mu)
        ws.append(float(np.mean(np.sum((xc - mu) ** 2, axis=1))))
    if len(mus) < 2:
        return np.nan, np.nan, np.nan
    mus_arr = np.asarray(mus)
    g_mu = mus_arr.mean(axis=0)
    sb = float(np.mean(np.sum((mus_arr - g_mu) ** 2, axis=1)))
    sw = float(np.mean(ws))
    return sw, sb, sb / max(sw, 1e-12)


def fit_eigensystem(xl: np.ndarray, yl: np.ndarray, xu: np.ndarray):
    """Returns mu, sw_inv_half, gamma, U (ascending gamma) using exact SOWF OAS class-balanced Sigma_W."""
    from sowf_a6000.spectral_filter import _oas_shrinkage_alpha

    xl = l2_norm(xl).astype(np.float64)
    xu = l2_norm(xu).astype(np.float64)
    D = xl.shape[1]
    xa = np.concatenate([xl, xu], axis=0)
    mu = xa.mean(axis=0, keepdims=True)
    st = ((xa - mu).T @ (xa - mu)) / max(len(xa) - 1, 1)

    sw = np.zeros((D, D), dtype=np.float64)
    tot_w = 0.0
    n_eff = 0.0
    for k in np.unique(yl):
        m = yl == k
        nk = int(m.sum())
        if nk < 2:
            continue
        xk = xl[m]
        dk = xk - xk.mean(axis=0, keepdims=True)
        wk = (nk - 1.0) / ((nk - 1.0) + 5.0)
        sw += wk * ((dk.T @ dk) / float(nk - 1))
        tot_w += wk
        n_eff += float(nk - 1)
    sw /= max(tot_w, 1e-12)
    tr_w = float(np.trace(sw)) / D
    tr_t = float(np.trace(st)) / D
    rho_w = _oas_shrinkage_alpha(sw, max(n_eff, 2.0))
    sw_reg = (1.0 - rho_w) * sw + rho_w * max(tr_w, 1e-8) * np.eye(D)
    st_reg = st + 1e-6 * max(tr_t, 1e-8) * np.eye(D)

    ew, vw = np.linalg.eigh(sw_reg)
    ew = np.maximum(ew, 1e-12)
    sw_ih = (vw * (ew ** -0.5)[None, :]) @ vw.T
    M = 0.5 * (sw_ih @ st_reg @ sw_ih + (sw_ih @ st_reg @ sw_ih).T)
    gamma, U = np.linalg.eigh(M)
    gamma = np.maximum(gamma, 1e-12)
    return mu, sw_ih, gamma, U, st_reg, tr_t


def run_part_a_pseudo_novel(datasets: List[Tuple[str, Path]]) -> pd.DataFrame:
    """Part A: Split Known classes into Source vs Pseudo-Novel; intervene by dropping & restoring gamma quantiles."""
    rows = []
    for ds_name, npz_path in datasets:
        if not npz_path.is_file():
            continue
        u = load_npz_unified(npz_path)
        xl, yl = u["xl"], u["yl"]
        xt, yt = u["xt"], u["yt"]
        K = u["K"]
        kn_classes = np.arange(K)

        for split_seed in (0, 1, 2):
            rng = np.random.default_rng(split_seed)
            perm = rng.permutation(kn_classes)
            src_cls = set(perm[: K // 2].tolist())
            pnov_cls = set(perm[K // 2 :].tolist())

            m_src_l = np.isin(yl, list(src_cls))
            m_pnov_l = np.isin(yl, list(pnov_cls))
            m_pnov_t = np.isin(yt, list(pnov_cls))

            xl_src, yl_src = xl[m_src_l], yl[m_src_l]
            # Unlabeled pool for Sigma_T contains Source + Pseudo-Novel train samples (ZERO Pseudo-Novel labels!)
            xu_pool = xl[m_pnov_l]
            xq, yq = xt[m_pnov_t], yt[m_pnov_t]
            if len(yq) < 50:
                continue

            mu, sw_ih, gamma, U, _, _ = fit_eigensystem(xl_src, yl_src, xu_pool)
            D = U.shape[0]
            # Whitened query features in U basis
            zq_w = (l2_norm(xq).astype(np.float64) - mu) @ sw_ih  # [N, D]
            pur_raw = knn_purity(xq, yq, k=5)
            pur_whiten = knn_purity(zq_w, yq, k=5)

            # 1. Measure true Pseudo-Novel Fisher SNR in 4 gamma-quantile subspaces (Q1 lowest gamma .. Q4 highest gamma)
            q_edges = np.linspace(0, D, 5, dtype=int)
            q_snrs = {}
            for qi in range(4):
                U_q = U[:, q_edges[qi] : q_edges[qi + 1]]
                sw_q, sb_q, f_q = subspace_snr(zq_w, yq, U_q)
                q_snrs[f"Q{qi+1}_fisher"] = f_q
                q_snrs[f"Q{qi+1}_gamma_med"] = float(np.median(gamma[q_edges[qi] : q_edges[qi + 1]]))

            # 2. Direct intervention on gamma <= 1 directions (drop vs matched random drop vs restore)
            n_le1 = int((gamma <= 1.0).sum())
            n_drop = n_le1 if (10 <= n_le1 <= D - 20) else D // 4
            keep_mask = np.ones(D, dtype=bool)
            keep_mask[:n_drop] = False  # drop lowest-gamma (highest within-class nuisance) directions
            z_drop_low = zq_w @ U[:, keep_mask]
            pur_drop_low = knn_purity(z_drop_low, yq, k=5)

            # Drop HIGHEST-gamma (predicted useful) directions of same count
            keep_no_high = np.ones(D, dtype=bool)
            keep_no_high[D - n_drop :] = False
            z_drop_high = zq_w @ U[:, keep_no_high]
            pur_drop_high = knn_purity(z_drop_high, yq, k=5)

            # Matched random orthogonal direction removal (3 trials average)
            rand_purs = []
            for r_i in range(3):
                Q_r, _ = np.linalg.qr(np.random.default_rng(100 * split_seed + r_i).standard_normal((D, D)))
                z_drop_rand = zq_w @ Q_r[:, n_drop:]
                rand_purs.append(knn_purity(z_drop_rand, yq, k=5))
            pur_drop_rand = float(np.mean(rand_purs))

            # Restore half of dropped low-gamma directions (dose-response reversal check)
            keep_half = np.ones(D, dtype=bool)
            keep_half[: n_drop // 2] = False
            pur_restore_half = knn_purity(zq_w @ U[:, keep_half], yq, k=5)

            rows.append({
                "dataset": ds_name,
                "split_seed": split_seed,
                "n_pnov_queries": len(yq),
                "n_gamma_le1": n_le1,
                "n_dropped": n_drop,
                "pur5_raw": pur_raw,
                "pur5_within_whiten": pur_whiten,
                "pur5_drop_low_gamma": pur_drop_low,
                "pur5_restore_half_low": pur_restore_half,
                "pur5_drop_random_matched": pur_drop_rand,
                "pur5_drop_high_gamma": pur_drop_high,
                "gain_drop_low_vs_rand": pur_drop_low - pur_drop_rand,
                **q_snrs,
            })
        print(f"[E3 Part A OK] {ds_name}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "e3_pseudo_novel_intervention.csv", index=False)
    return df


def run_part_b_8transforms(datasets: List[Tuple[str, Path]]) -> pd.DataFrame:
    """Part B: Paired 8-transform comparison on TRUE unseen Novel & All Test queries (no SW-GCD training)."""
    rows = []
    for ds_name, npz_path in datasets:
        if not npz_path.is_file():
            continue
        u = load_npz_unified(npz_path)
        xl, yl = u["xl"], u["yl"]
        xu, xt, yt = u["xu"], u["xt"], u["yt"]
        K, C = u["K"], u["C"]
        D = xt.shape[1]

        # Precompute exact Dual-Pow SVD once for Random-Basis spectral matching
        tr_dp = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", class_balanced_w=True).fit(xl, yl, xu)
        _, dp_svals, _ = np.linalg.svd(tr_dp.T.astype(np.float64), full_matrices=False)

        # Build all 8 transforms strictly on (xl, yl, xu)
        xa = np.concatenate([l2_norm(xl), l2_norm(xu)], axis=0)
        mu_all = xa.mean(axis=0, keepdims=True).astype(np.float32)

        def _apply(x: np.ndarray, mu: np.ndarray, T: np.ndarray) -> np.ndarray:
            return l2_norm((l2_norm(x) - mu) @ T)

        transforms: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        transforms["1_Raw"] = (np.zeros((1, D), dtype=np.float32), np.eye(D, dtype=np.float32))
        transforms["2_Center"] = (mu_all, np.eye(D, dtype=np.float32))

        tr_zca = SpectralOpenWorldFilter(mode="zca_total", shrinkage="oas", class_balanced_w=True).fit(xl, yl, xu)
        transforms["3_Total_Whiten"] = (tr_zca.mu, tr_zca.T)

        tr_wn = SpectralOpenWorldFilter(mode="w_nuis", shrinkage="oas", class_balanced_w=True).fit(xl, yl, xu)
        transforms["4_Within_Only"] = (tr_wn.mu, tr_wn.T)

        tr_w0 = SpectralOpenWorldFilter(mode="wiener", shrinkage="oas", class_balanced_w=True).fit(xl, yl, xu)
        transforms["5_Wiener_b0"] = (tr_w0.mu, tr_w0.T)

        transforms["6_DualPow_b02"] = (tr_dp.mu, tr_dp.T)

        # 7. Shuffled Known Labels (exact class counts preserved!)
        yl_shuf = np.random.default_rng(12345).permutation(yl)
        tr_shuf = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", class_balanced_w=True).fit(xl, yl_shuf, xu)
        transforms["7_Shuffled_Known"] = (tr_shuf.mu, tr_shuf.T)

        # 8. Random Orthogonal Basis with EXACT matched singular-value spectrum of Dual-Pow T
        Q_rand, _ = np.linalg.qr(np.random.default_rng(54321).standard_normal((D, D)))
        T_rand = ((Q_rand * dp_svals[None, :]) @ Q_rand.T).astype(np.float32)
        transforms["8_Random_Basis"] = (tr_dp.mu, T_rand)

        m_nov = yt >= K
        m_kn = ~m_nov
        for t_name, (mu_t, T_t) in transforms.items():
            zt = _apply(xt, mu_t, T_t)
            zl = _apply(xl, mu_t, T_t)
            pur_all = knn_purity(zt, yt, k=5)
            pur_old = knn_purity(zt[m_kn], yt[m_kn], k=5)
            pur_new = knn_purity(zt[m_nov], yt[m_nov], k=5)
            pred_km = run_greedy_kmeans_gpu(zt, C, seed=0)
            km_all, km_old, km_new = cluster_acc_all_old_new(yt, pred_km, K)
            pred_cw = eb_ward_merge(zt, num_classes=C, xl=zl, yl=yl, mode="eb_ward", seed=0)["pred"]
            cw_all, cw_old, cw_new = cluster_acc_all_old_new(yt, pred_cw, K)

            rows.append({
                "dataset": ds_name,
                "transform": t_name,
                "pur5_all": pur_all,
                "pur5_old": pur_old,
                "pur5_new": pur_new,
                "KM_all": km_all, "KM_old": km_old, "KM_new": km_new,
                "CW_all": cw_all, "CW_old": cw_old, "CW_new": cw_new,
            })
        print(f"[E3 Part B OK] {ds_name}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "e3_8transform_comparison.csv", index=False)
    return df


def run_part_c_lt_perturbation(datasets: List[Tuple[str, Path]]) -> pd.DataFrame:
    """Part C: Fix W vary T (balanced vs LT unlabeled pool); Fix T vary W (subsample Known classes to mimic LT)."""
    rows = []
    for ds_name, npz_path in datasets:
        if not npz_path.is_file():
            continue
        u = load_npz_unified(npz_path)
        xl, yl = u["xl"], u["yl"]
        xu, yu = u["xu"], u["yu"]
        xt, yt = u["xt"], u["yt"]
        K, C = u["K"], u["C"]
        m_nov = yt >= K

        # Baseline full (xl, yl, xu)
        tr_full = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", class_balanced_w=True).fit(xl, yl, xu)
        p_full = knn_purity(tr_full.transform(xt)[m_nov], yt[m_nov], k=5)

        # (1) Fix W, vary T: compare T from full LT xu vs T from class-balanced subsample of xu (oracle diagnostic!)
        rng = np.random.default_rng(0)
        bal_idx = []
        for c in np.unique(yu):
            idx_c = np.where(yu == c)[0]
            take = rng.choice(idx_c, size=min(10, len(idx_c)), replace=False)
            bal_idx.extend(take.tolist())
        xu_bal = xu[bal_idx]
        tr_balT = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", class_balanced_w=True).fit(xl, yl, xu_bal)
        p_balT = knn_purity(tr_balT.transform(xt)[m_nov], yt[m_nov], k=5)

        # (2) Fix T, vary W: cap Known samples per class to 5 (simulate severe LT in D_L) vs unweighted W
        cap_idx = []
        for c in np.unique(yl):
            idx_c = np.where(yl == c)[0]
            take = rng.choice(idx_c, size=min(5, len(idx_c)), replace=False)
            cap_idx.extend(take.tolist())
        tr_lowW = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", class_balanced_w=True).fit(xl[cap_idx], yl[cap_idx], xu)
        p_lowW = knn_purity(tr_lowW.transform(xt)[m_nov], yt[m_nov], k=5)

        tr_unbalW = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", class_balanced_w=False).fit(xl, yl, xu)
        p_unbalW = knn_purity(tr_unbalW.transform(xt)[m_nov], yt[m_nov], k=5)

        rows.append({
            "dataset": ds_name,
            "pur5_new_full_LT": p_full,
            "pur5_new_fixW_balT_oracle": p_balT,
            "delta_balT_vs_LT": p_balT - p_full,
            "pur5_new_fixT_lowN_W": p_lowW,
            "delta_lowW_vs_full": p_lowW - p_full,
            "pur5_new_unweighted_W": p_unbalW,
            "delta_unweightedW_vs_cbW": p_unbalW - p_full,
        })
        print(f"[E3 Part C OK] {ds_name}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "e3_lt_perturbation.csv", index=False)
    return df


if __name__ == "__main__":
    # Strictly pretrained (frozen lr=0) DINOv2 features across Near-Pretrain & Domain-Shift
    frozen_datasets = [
        ("IN100-LT_ep0", EVIDENCE_ROOT / "ijcai_step23_modal/dr_bacon_in100_s0_50ep_lr00/final_features.npz"),
        ("Aircraft_ep0", EVIDENCE_ROOT / "ijcai_step23_modal/dr_bacon_air_s0_60ep_lr00/final_features.npz"),
        ("C100-IR50_plain", EVIDENCE_ROOT / "modal_bacon_v2/bacon_v2_c100_ir50_s1_100ep_plain/final_features.npz"),
        ("Cars-IR10_plain", EVIDENCE_ROOT / "kaggle_wave5/cars_s1_200ep_plain/final_features.npz"),
        ("CUB-IR10_plain", EVIDENCE_ROOT / "kaggle_wave5/cub_s2_200ep_plain/final_features.npz"),
    ]
    print("=== E3 PART A: PSEUDO-NOVEL SUBSPACE INTERVENTION ===", flush=True)
    run_part_a_pseudo_novel(frozen_datasets)
    print("\n=== E3 PART B: 8-TRANSFORM PAIRED COMPARISON ===", flush=True)
    run_part_b_8transforms(frozen_datasets)
    print("\n=== E3 PART C: LONG-TAIL W vs T PERTURBATION ===", flush=True)
    run_part_c_lt_perturbation(frozen_datasets)
    print("\nALL E3 ANALYSES COMPLETE!", flush=True)
