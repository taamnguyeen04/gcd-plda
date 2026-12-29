"""ICML Investigation — Step 1: Full Provenance Audit & E1 Method-Independent Problem Decomposition.

Runs 100% on CPU using existing local `.npz` feature caches + `Tong_hop_So_lieu_Diem_Yeu_IJCAI.xlsx`.
Produces:
  1. `results/run_registry.csv`       — deduplicated inventory of every local `.npz` cache with hash, shapes, K/C, provenance.
  2. `results/reproduction_diff.md`   — audit of all 5 Section-3 cracks (duplicate BaCon V2 IN100, Fisher 46/69 denominator,
                                        SelEx V2 Aircraft sign flip, Cap-Ward vs Anchored-Ward 13/14 on Raw Test, sepN r=-0.90).
  3. `results/e1_decomposition.csv`   — exact 4-way error decomposition (K->K, K->N, N->K, N->N) with assertion sum(Δerr)==ΔAll,
                                        right->wrong vs wrong->right sample transitions, pre-clustering purity@5/10,
                                        nearest-competitor margins, and decoder separation (HEAD vs RAW+KM vs Anchored-Ward vs Cap-Ward).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

WORKTREE = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from sowf_a6000.ebward_plugin import eb_ward_merge
from sowf_a6000.eval_suite import run_greedy_kmeans_gpu
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, l2_norm

OUT_DIR = Path(r"D:\gcd-hosts\icml_investigation_20261228\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_ROOT = Path(r"D:\gcd-hosts\research_redesign\evidence")
XLSX_PATH = Path(r"D:\gcd-hosts\Bao_cao_Diem_Yeu_Mo_Hinh_IJCAI\Tong_hop_So_lieu_Diem_Yeu_IJCAI.xlsx")


def load_npz_unified(p: Path) -> Dict[str, object]:
    d = np.load(p, allow_pickle=False)
    def _get(*names):
        for n in names:
            if n in d:
                return d[n]
        return None
    xl = _get("x_lab", "xl")
    yl = _get("y_lab", "yl")
    xu = _get("x_du", "xu")
    yu = _get("y_du", "yu")
    xt = _get("x_test", "xt")
    yt = _get("y_test", "yt")
    lt = _get("logits_test", "lt")
    lu = _get("logits_du", "lu")
    K = int(_get("num_known")) if _get("num_known") is not None else -1
    C = int(_get("num_classes")) if _get("num_classes") is not None else -1
    return dict(xl=xl, yl=yl, xu=xu, yu=yu, xt=xt, yt=yt, lt=lt, lu=lu, K=K, C=C)


def hungarian_map(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> Tuple[np.ndarray, Dict[int, int]]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    D = max(int(y_true.max()) + 1, int(y_pred.max()) + 1, int(num_classes))
    w = np.zeros((D, D), dtype=np.int64)
    np.add.at(w, (y_pred, y_true), 1)
    r, c = linear_sum_assignment(w.max() - w)
    mapping = {int(ri): int(ci) for ri, ci in zip(r, c)}
    mapped = np.array([mapping.get(int(p), -1) for p in y_pred], dtype=np.int64)
    return mapped, mapping


def four_way_errors(y_true: np.ndarray, y_mapped: np.ndarray, K: int) -> Dict[str, float]:
    """Exact 4-way error decomposition whose sum equals (1 - All_micro) identically."""
    N = len(y_true)
    is_k = y_true < K
    is_n = ~is_k
    correct = y_mapped == y_true
    wrong = ~correct
    pred_k = (y_mapped >= 0) & (y_mapped < K)
    pred_n = y_mapped >= K

    kk = float(np.sum(is_k & wrong & pred_k)) / N
    kn = float(np.sum(is_k & wrong & pred_n)) / N
    nk = float(np.sum(is_n & wrong & pred_k)) / N
    nn = float(np.sum(is_n & wrong & pred_n)) / N
    other = float(np.sum(wrong & (y_mapped < 0))) / N
    acc_all = float(correct.mean())
    acc_old = float(correct[is_k].mean()) if is_k.any() else np.nan
    acc_new = float(correct[is_n].mean()) if is_n.any() else np.nan

    # Exact identity assertion
    assert abs((1.0 - acc_all) - (kk + kn + nk + nn + other)) < 1e-9, "4-way decomposition mismatch!"

    # Also compute conditional rates within Novel errors
    n_wrong = max(int(np.sum(is_n & wrong)), 1)
    return {
        "all_acc": 100.0 * acc_all,
        "old_acc": 100.0 * acc_old,
        "new_acc": 100.0 * acc_new,
        "err_KK": 100.0 * kk,
        "err_KN": 100.0 * kn,
        "err_NK": 100.0 * nk,
        "err_NN": 100.0 * nn,
        "nov_err_NK_share": 100.0 * float(np.sum(is_n & wrong & pred_k)) / n_wrong,
        "nov_err_NN_share": 100.0 * float(np.sum(is_n & wrong & pred_n)) / n_wrong,
    }


def precluster_geometry(x: np.ndarray, y: np.ndarray, K: int, k_nn: int = 5) -> Dict[str, float]:
    """Direct pre-clustering geometry on L2-normalized raw features (excludes self-match)."""
    xn = l2_norm(x).astype(np.float32)
    y = np.asarray(y, dtype=np.int64)
    N = len(y)
    # Cosine similarity matrix
    S = xn @ xn.T
    np.fill_diagonal(S, -1e9)
    idx = np.argpartition(-S, kth=k_nn, axis=1)[:, :k_nn]
    nbr_y = y[idx]
    same = (nbr_y == y[:, None]).astype(np.float32)
    is_k = y < K
    is_n = ~is_k

    pur_all = float(same.mean())
    pur_k = float(same[is_k].mean()) if is_k.any() else np.nan
    pur_n = float(same[is_n].mean()) if is_n.any() else np.nan

    # Wrong neighbor type for Novel queries
    nbr_is_k = nbr_y < K
    n_wrong_to_k = float(((nbr_y != y[:, None]) & nbr_is_k)[is_n].mean()) if is_n.any() else np.nan
    n_wrong_to_n = float(((nbr_y != y[:, None]) & (~nbr_is_k))[is_n].mean()) if is_n.any() else np.nan

    # Leave-one-out class centroid margin (excludes query from its own centroid!)
    C = int(y.max()) + 1
    sums = np.zeros((C, xn.shape[1]), dtype=np.float64)
    cnts = np.zeros(C, dtype=np.int64)
    np.add.at(sums, y, xn)
    np.add.at(cnts, y, 1)
    cents = np.zeros_like(sums)
    valid = cnts > 0
    cents[valid] = sums[valid] / np.maximum(np.linalg.norm(sums[valid], axis=1, keepdims=True), 1e-12)

    # Full cosine to all centroids
    sim_c = xn @ cents.T.astype(np.float32)
    # LOO own-centroid cosine for classes with >=2 samples
    own_cos = np.full(N, np.nan, dtype=np.float64)
    comp_k_cos = np.full(N, np.nan, dtype=np.float64)
    comp_n_cos = np.full(N, np.nan, dtype=np.float64)
    for i in range(N):
        ci = y[i]
        if cnts[ci] >= 2:
            loo_vec = sums[ci] - xn[i]
            loo_vec /= max(float(np.linalg.norm(loo_vec)), 1e-12)
            own_cos[i] = float(np.dot(xn[i], loo_vec))
        row = sim_c[i].copy()
        row[ci] = -1e9
        row[~valid] = -1e9
        if K > 0:
            comp_k_cos[i] = float(row[:K].max())
        if K < C:
            comp_n_cos[i] = float(row[K:C].max())

    margin_n_vs_k = np.nanmean(own_cos[is_n] - comp_k_cos[is_n]) if is_n.any() else np.nan
    margin_n_vs_n = np.nanmean(own_cos[is_n] - comp_n_cos[is_n]) if is_n.any() else np.nan
    margin_k_vs_all = np.nanmean(own_cos[is_k] - np.maximum(comp_k_cos[is_k], comp_n_cos[is_k])) if is_k.any() else np.nan

    # Absolute Fisher ratio (between-scatter / within-scatter) separately for Known and Novel
    def _fisher(cls_ids: np.ndarray) -> float:
        cs, ws = [], []
        for c in cls_ids:
            m = y == c
            if m.sum() < 2:
                continue
            xc = xn[m]
            mu_c = xc.mean(axis=0)
            cs.append(mu_c)
            ws.append(float(np.mean(np.sum((xc - mu_c) ** 2, axis=1))))
        if len(cs) < 2:
            return np.nan
        cs_arr = np.asarray(cs)
        g_mu = cs_arr.mean(axis=0)
        sb = float(np.mean(np.sum((cs_arr - g_mu) ** 2, axis=1)))
        sw = float(np.mean(ws))
        return sb / max(sw, 1e-12)

    fisher_k = _fisher(np.arange(0, K))
    fisher_n = _fisher(np.arange(K, C))

    return {
        f"pur@{k_nn}_all": 100.0 * pur_all,
        f"pur@{k_nn}_old": 100.0 * pur_k,
        f"pur@{k_nn}_new": 100.0 * pur_n,
        f"nbr@{k_nn}_N2K": 100.0 * n_wrong_to_k,
        f"nbr@{k_nn}_N2N": 100.0 * n_wrong_to_n,
        "margin_N_vs_K": float(margin_n_vs_k),
        "margin_N_vs_N": float(margin_n_vs_n),
        "margin_K_vs_all": float(margin_k_vs_all),
        "fisher_K": float(fisher_k),
        "fisher_N": float(fisher_n),
    }


def step1_registry_and_excel_audit() -> Tuple[pd.DataFrame, str]:
    """Scan all local `.npz` files and audit all 5 Section-3 anomalies from Excel + CSVs."""
    rows = []
    for p in sorted(EVIDENCE_ROOT.rglob("*.npz")):
        rel = p.relative_to(EVIDENCE_ROOT).as_posix()
        parts = rel.split("/")
        campaign = parts[0]
        run_dir = parts[1] if len(parts) > 2 else p.stem
        try:
            u = load_npz_unified(p)
            K, C = u["K"], u["C"]
            n_xl = int(u["xl"].shape[0]) if u["xl"] is not None else 0
            n_xu = int(u["xu"].shape[0]) if u["xu"] is not None else 0
            n_xt = int(u["xt"].shape[0]) if u["xt"] is not None else 0
            dim = int(u["xt"].shape[1]) if u["xt"] is not None else (int(u["xu"].shape[1]) if u["xu"] is not None else 0)
            has_logits = (u["lt"] is not None) and (u["lu"] is not None)
            yt_hash = hashlib.md5(u["yt"].tobytes()).hexdigest()[:10] if u["yt"] is not None else ""
            status = "ok"
        except Exception as exc:
            K, C, n_xl, n_xu, n_xt, dim, has_logits, yt_hash, status = -1, -1, 0, 0, 0, 0, False, "", f"err:{exc}"
        rows.append({
            "campaign": campaign,
            "run_name": run_dir,
            "npz_file": p.name,
            "rel_path": rel,
            "K": K, "C": C, "n_xl": n_xl, "n_xu": n_xu, "n_xt": n_xt, "dim": dim,
            "has_logits": has_logits, "yt_hash": yt_hash, "status": status,
        })
    reg = pd.DataFrame(rows)
    reg.to_csv(OUT_DIR / "run_registry.csv", index=False)

    # Audit the 5 Section-3 anomalies directly from Excel & CSVs
    lines = ["# Reproduction & Provenance Audit (`reproduction_diff.md`)\n"]
    lines.append(f"- Total `.npz` artifacts indexed under `research_redesign/evidence`: **{len(reg)}** (status ok: **{(reg['status']=='ok').sum()}**).\n")

    # Duplicate run_name detection
    dups = reg[reg["npz_file"] == "final_features.npz"].groupby("run_name").filter(lambda g: len(g) > 1)
    lines.append(f"## 1. Duplicate Run Names Across Campaigns ({dups['run_name'].nunique()} unique names duplicated)\n")
    if len(dups):
        for rname, g in dups.groupby("run_name"):
            lines.append(f"- `{rname}` appears in {len(g)} paths: " + ", ".join(f"`{x}`" for x in g["rel_path"].tolist()))
    else:
        lines.append("- No duplicate `final_features.npz` run names found in `research_redesign/evidence`.")
    lines.append("")

    so_lieu_dir = Path(r"D:\gcd-hosts\Bao_cao_Diem_Yeu_Mo_Hinh_IJCAI\so_lieu")
    if so_lieu_dir.is_dir():
        csvs = sorted(so_lieu_dir.glob("*.csv"))
        lines.append(f"## 2. Audit of Raw IJCAI CSVs (`so_lieu/`, {len(csvs)} files)\n")
        for csv_p in csvs:
            sname = csv_p.stem
            df = pd.read_csv(csv_p)
            # Crack #2: Fisher 3-way ordering check
            f_cols = None
            if {"f_kn_ratio", "f_nov_ratio", "f_uf_ratio"}.issubset(df.columns):
                f_cols = ("f_kn_ratio", "f_nov_ratio", "f_uf_ratio")
            elif {"F_Kn_r", "F_Nv_r", "F_uF_r"}.issubset(df.columns):
                f_cols = ("F_Kn_r", "F_Nv_r", "F_uF_r")
            if f_cols is not None:
                c1, c2, c3 = f_cols
                adapted = df[(df[c1] != 1.0) & df[c1].notna() & df[c2].notna() & df[c3].notna()].copy()
                strict_ord = (adapted[c1] > adapted[c2]) & (adapted[c2] > adapted[c3])
                kn_gt_nv = adapted[c1] > adapted[c2]
                lines.append(f"### Crack #2 — Fisher Ordering (`{c1} > {c2} > {c3}`) in `{sname}.csv`")
                lines.append(f"- Total rows: **{len(df)}**, adapted (`{c1} != 1.0`): **{len(adapted)}**.")
                lines.append(f"- Strict 3-way order `{c1} > {c2} > {c3}`: **{int(strict_ord.sum())}/{len(adapted)}** ({100*strict_ord.mean():.1f}%).")
                lines.append(f"- 2-way order `{c1} > {c2}`: **{int(kn_gt_nv.sum())}/{len(adapted)}** ({100*kn_gt_nv.mean():.1f}%).")
                fails = adapted[~strict_ord]
                if len(fails):
                    id_c = next((c for c in ("run_name", "Run", "run") if c in fails.columns), fails.columns[0])
                    lines.append(f"- **Counterexamples ({len(fails)} rows failing strict 3-way):**")
                    for _, r in fails.head(15).iterrows():
                        lines.append(f"  - `{r[id_c]}`: `F_Kn={r[c1]:.2f}`, `F_Nv={r[c2]:.2f}`, `F_uF={r[c3]:.2f}`")
                lines.append("")

            # Crack #5: Within-group sepN sign flip
            if sname == "step2_and_closer_summary" and "sepN" in df.columns and "test_plda_cw" in df.columns:
                lines.append(f"### Crack #5 — Within-Group `sepN` Correlation in `{sname}.csv`")
                for tag, sub in [
                    ("BaCon IN100 alpha sweep", df[df["run_name"].str.contains("swgcd_a", case=False, na=False)]),
                    ("BaCon IN100 LR sweep", df[df["run_name"].str.contains("dr_bacon_in100_s0_50ep_lr", case=False, na=False)]),
                    ("SimGCD IN100 LR sweep", df[df["run_name"].str.contains("dr_simgcd_in100_s0_50ep_lr", case=False, na=False)]),
                    ("BaCon Aircraft LR sweep", df[df["run_name"].str.contains("dr_bacon_air_s0_60ep_lr", case=False, na=False)]),
                ]:
                    if len(sub) >= 3:
                        rho, pval = spearmanr(sub["sepN"], sub["test_plda_cw"])
                        lines.append(f"- `{tag}` (`n={len(sub)}`): Spearman `rho(sepN, test_plda_cw) = {rho:+.3f}` (p={pval:.3g})")
                lines.append("")

            # Crack #4: Cap-Ward vs Anchored-Ward in step4a
            if sname == "step4a_clustering_comparators":
                lines.append(f"### Crack #4 — Cap-Ward vs Anchored-Ward in `{sname}.csv`")
                for (sp, spl), g in df.groupby(["space", "split"]):
                    piv = g.pivot_table(index="checkpoint", columns="method", values="macro_all")
                    cw_c = next((c for c in piv.columns if "cap" in c.lower() or "eb_ward" in c.lower()), None)
                    aw_c = next((c for c in piv.columns if "ward" in c.lower() and c != cw_c), None)
                    if cw_c and aw_c:
                        valid = piv[[cw_c, aw_c]].dropna()
                        wins = int((valid[cw_c] > valid[aw_c]).sum())
                        losses = int((valid[cw_c] < valid[aw_c]).sum())
                        mean_d = float((valid[cw_c] - valid[aw_c]).mean())
                        lines.append(f"- `{sp}` / `{spl}` (`n={len(valid)}`): `{cw_c}` vs `{aw_c}` -> Wins={wins}, Losses={losses}, Mean Δ={mean_d:+.2f} pp")
                lines.append("")

    md_text = "\n".join(lines) + "\n"
    (OUT_DIR / "reproduction_diff.md").write_text(md_text, encoding="utf-8")
    return reg, md_text


def _find_best_npz(candidates: List[str]) -> Optional[Path]:
    for rel in candidates:
        p = EVIDENCE_ROOT / rel
        if p.is_file():
            return p
    return None


def step2_e1_decomposition() -> pd.DataFrame:
    """Run E1 method-independent decomposition on frozen ep0 vs trained host checkpoints across IN100, C100-IR50, Aircraft."""
    # Curated paired trajectories (strictly same dataset/split/sample IDs: frozen lr=0 vs trained host)
    pairs = [
        # (group, dataset, host, label, npz_rel_path)
        # 1. ImageNet-100-LT (Near-Pretrain: adaptation hurts!)
        ("IN100_BaCon", "IN100-LT", "BaCon-V2", "frozen_lr0", "ijcai_step23_modal/dr_bacon_in100_s0_50ep_lr00/final_features.npz"),
        ("IN100_BaCon", "IN100-LT", "BaCon-V2", "ep010_lr10", "ijcai_step23_modal/dr_bacon_in100_s0_50ep_lr10/ep010_features.npz"),
        ("IN100_BaCon", "IN100-LT", "BaCon-V2", "ep030_lr10", "ijcai_step23_modal/dr_bacon_in100_s0_50ep_lr10/ep030_features.npz"),
        ("IN100_BaCon", "IN100-LT", "BaCon-V2", "final_lr10", "ijcai_step23_modal/dr_bacon_in100_s0_50ep_lr10/final_features.npz"),
        ("IN100_SimGCD", "IN100-LT", "SimGCD", "frozen_lr0", "ijcai_step23_modal/dr_simgcd_in100_s0_50ep_lr00/final_features.npz"),
        ("IN100_SimGCD", "IN100-LT", "SimGCD", "ep010_lr10", "ijcai_step23_modal/dr_simgcd_in100_s0_50ep_lr10/ep010_features.npz"),
        ("IN100_SimGCD", "IN100-LT", "SimGCD", "ep030_lr10", "ijcai_step23_modal/dr_simgcd_in100_s0_50ep_lr10/ep030_features.npz"),
        ("IN100_SimGCD", "IN100-LT", "SimGCD", "final_lr10", "ijcai_step23_modal/dr_simgcd_in100_s0_50ep_lr10/final_features.npz"),
        # 2. FGVC-Aircraft (Domain-Shift: adaptation helps up to lr03 then degrades slightly!)
        ("AIR_BaCon", "Aircraft-IR10", "BaCon-V2", "frozen_lr0", "ijcai_step23_modal/dr_bacon_air_s0_60ep_lr00/final_features.npz"),
        ("AIR_BaCon", "Aircraft-IR10", "BaCon-V2", "lr03_opt", "ijcai_step23_modal/dr_bacon_air_s0_60ep_lr03/final_features.npz"),
        ("AIR_BaCon", "Aircraft-IR10", "BaCon-V2", "final_lr10", "ijcai_step23_modal/dr_bacon_air_s0_60ep_lr10/final_features.npz"),
        ("AIR_SimGCD", "Aircraft-IR10", "SimGCD", "frozen_lr0", "ijcai_step23_modal/dr_simgcd_air_s0_60ep_lr00/final_features.npz"),
        ("AIR_SimGCD", "Aircraft-IR10", "SimGCD", "final_lr10", "ijcai_step23_modal/dr_simgcd_air_s0_60ep_lr10/final_features.npz"),
        # 3. CIFAR-100 IR50 (Golden counterexample: BaCon V2 s1 Plain vs NO-PLDA vs SW-GCD)
        ("C100_BaCon", "CIFAR100-IR50", "BaCon-V2", "plain_100ep", "modal_bacon_v2/bacon_v2_c100_ir50_s1_100ep_plain/final_features.npz"),
        ("C100_BaCon", "CIFAR100-IR50", "BaCon-V2", "noplda_100ep", "modal_bacon_v2/bacon_v2_c100_ir50_s1_100ep_noplda_t0/final_features.npz"),
        ("C100_BaCon", "CIFAR100-IR50", "BaCon-V2", "swgcd_100ep", "modal_bacon_v2/bacon_v2_c100_ir50_s1_100ep_swgcd_t0w/final_features.npz"),
        # 4. SelEx V2 Aircraft (Crack #3: sign-flip check)
        ("AIR_SelExV2", "Aircraft-IR10", "SelEx-V2", "plain_50ep", "colab_pack3/selex_v2_air_s1_50ep_plain/final_features.npz"),
        ("AIR_SelExV2", "Aircraft-IR10", "SelEx-V2", "noplda_50ep", "colab_pack3/selex_v2_air_s1_50ep_noplda_a0/final_features.npz"),
        ("AIR_SelExV2", "Aircraft-IR10", "SelEx-V2", "swgcd_50ep", "colab_pack3/selex_v2_air_s1_50ep_swgcd_a0/final_features.npz"),
    ]

    records = []
    # Cache frozen predictions per group to compute exact sample-level right->wrong & wrong->right transitions!
    ref_preds: Dict[str, Dict[str, np.ndarray]] = {}

    for group, ds, host, tag, rel in pairs:
        p = EVIDENCE_ROOT / rel
        if not p.is_file():
            print(f"[E1 SKIP] missing {rel}", flush=True)
            continue
        u = load_npz_unified(p)
        xl = u["xl"].astype(np.float32)
        yl = u["yl"].astype(np.int64)
        xu = u["xu"].astype(np.float32)
        xt = u["xt"].astype(np.float32)
        yt = u["yt"].astype(np.int64)
        lt = u["lt"].astype(np.float32) if u["lt"] is not None else None
        K = u["K"]
        C = u["C"]

        # Pre-clustering geometry directly on raw Test features
        geom = precluster_geometry(xt, yt, K, k_nn=5)

        # Decoders on RAW features (strictly method-independent: HEAD, RAW+KM, RAW+Anchored-Ward, RAW+Cap-Ward)
        xtn = l2_norm(xt)
        xln = l2_norm(xl)
        decoders: Dict[str, np.ndarray] = {}
        if lt is not None and lt.shape[1] >= C:
            decoders["HEAD"] = lt[:, :C].argmax(axis=1)
        decoders["RAW_KM"] = run_greedy_kmeans_gpu(xtn, C, seed=0)
        decoders["RAW_AW"] = eb_ward_merge(xtn, num_classes=C, xl=xln, yl=yl, mode="ward", seed=0)["pred"]
        decoders["RAW_CW"] = eb_ward_merge(xtn, num_classes=C, xl=xln, yl=yl, mode="eb_ward", seed=0)["pred"]

        # Also PLDA+CW for comparison
        tr = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", class_balanced_w=True).fit(xl, yl, xu)
        zt = tr.transform(xt)
        zl = tr.transform(xl)
        decoders["PLDA_CW"] = eb_ward_merge(zt, num_classes=C, xl=zl, yl=yl, mode="eb_ward", seed=0)["pred"]

        for dec_name, raw_pred in decoders.items():
            mapped, _ = hungarian_map(yt, raw_pred, C)
            err = four_way_errors(yt, mapped, K)
            is_cor = (mapped == yt)

            # Sample-level transition vs first entry in group (frozen_lr0 or plain)
            r2w = w2r = delta_check = np.nan
            if group not in ref_preds:
                ref_preds[group] = {}
            if dec_name not in ref_preds[group]:
                ref_preds[group][dec_name] = is_cor.copy()
                r2w = 0.0
                w2r = 0.0
                delta_check = 0.0
            else:
                ref_cor = ref_preds[group][dec_name]
                if len(ref_cor) == len(is_cor):
                    r2w = 100.0 * float(np.mean(ref_cor & (~is_cor)))
                    w2r = 100.0 * float(np.mean((~ref_cor) & is_cor))
                    delta_acc = 100.0 * (float(is_cor.mean()) - float(ref_cor.mean()))
                    # Exact transition identity assertion!
                    assert abs((w2r - r2w) - delta_acc) < 1e-6, f"Transition mismatch: {w2r}-{r2w} != {delta_acc}"
                    delta_check = delta_acc

            rec = {
                "group": group, "dataset": ds, "host": host, "stage": tag, "decoder": dec_name,
                "K": K, "C": C, "N_test": len(yt),
                **err,
                "right_to_wrong": r2w,
                "wrong_to_right": w2r,
                "delta_all_vs_ref": delta_check,
                **geom,
                "npz_rel": rel,
            }
            records.append(rec)
        print(f"[E1 OK] {group} / {tag} | pur@5(O/N)={geom['pur@5_old']:.1f}/{geom['pur@5_new']:.1f} | N2K_nbr={geom['nbr@5_N2K']:.1f}%", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(OUT_DIR / "e1_decomposition.csv", index=False)
    return df


if __name__ == "__main__":
    print("=== STEP 1: REGISTRY & EXCEL AUDIT ===", flush=True)
    reg, md = step1_registry_and_excel_audit()
    print(f"Saved run_registry.csv ({len(reg)} rows) and reproduction_diff.md.", flush=True)
    print("\n=== STEP 2: E1 ERROR & REPRESENTATION DECOMPOSITION ===", flush=True)
    e1 = step2_e1_decomposition()
    print(f"Saved e1_decomposition.csv ({len(e1)} rows).", flush=True)
