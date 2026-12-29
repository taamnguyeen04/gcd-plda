"""ICML Investigation — Cross-Backbone Generality Check on Modal L4 (tam06).

Proves that BOTH core ICML findings generalize BEYOND DINOv2-B/14 to TWO completely different
vision foundation backbones:
  1. DINOv1 ViT-B/16 (`facebookresearch/dino`, self-supervised ViT-B/16, 768-dim)
  2. CLIP ViT-B/16 (`open_clip` OpenAI CLIP visual encoder, language-supervised, 512/768-dim)

Tests on TWO benchmarks (`FGVC-Aircraft-100` Domain-Shift + `CIFAR-100-LT IR=50` Near-Pretrain):
  - **E3-A (Pseudo-Novel Subspace Intervention, zero true-Novel GT):**
    Split K Known classes 50/50 (3 seeds); fit Sigma_W on Source only; measure unseen Pseudo-Novel
    Q1..Q4 Fisher SNR, plus `drop_low_gamma` (gamma<=1) vs `drop_random_matched` vs `restore_half`
    vs `drop_high_gamma`.
  - **E3-B (Paired 8-Transform Comparison on true held-out Test):**
    Raw, ZCA, Within-Only, Wiener, Dual-Pow, Shuffled-Known, Random-Basis.
  - **E2-H3 (5-Epoch Causal Gradient Replay on CIFAR-100 IR=50, locked init/RNG/batch):**
    Tests on BOTH DINOv1 ViT-B/16 and CLIP ViT-B/16 whether directional Known gradients
    (`sup_only`, `full_simgcd`) shatter held-out Novel `pur@5` far more than exact L2-norm-matched
    `random_norm_ctrl`, and whether `swgcd_dual_pow` rescues Novel geometry!

Saves CSVs to `/bacon-storage/outputs/icml_cross_backbone_20261228/` and returns them directly.
"""
from __future__ import annotations

import json
import os
import random
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import modal

APP_NAME = "icml-cross-backbone-l4"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/icml_cross_backbone_20261228"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "loguru",
        "numpy<2",
        "pandas",
        "scikit-learn",
        "scipy",
        "tqdm",
        "pillow",
        "torch",
        "torchvision",
        "open-clip-torch",
    )
    .add_local_dir(
        str(WORKTREE_ROOT),
        remote_path=REMOTE_REPO,
        ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"],
    )
)

storage_volume = modal.Volume.from_name("bacon-storage", create_if_missing=True)


@app.function(
    image=image,
    gpu="L4",
    volumes={STORAGE_DIR: storage_volume},
    cpu=4.0,
    memory=16384,
    timeout=3600,
)
def run_cross_backbone_suite() -> Dict[str, str]:
    import sys
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    import open_clip
    from scipy.optimize import linear_sum_assignment

    storage_volume.reload()
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.environ["TORCH_HOME"] = TORCH_CACHE_DIR
    os.environ["HF_HOME"] = f"{TORCH_CACHE_DIR}/hf"
    os.environ["SIMGCD_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    os.environ["SIMGCD_AIRCRAFT_ROOT"] = (
        f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b"
        if os.path.isdir(f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b/data/images")
        else f"{DATA_DIR}/aircraft"
    )
    os.chdir(REMOTE_REPO)
    sys.path.insert(0, REMOTE_REPO)

    from data.augmentations import get_transform
    from data.get_datasets import get_class_splits, get_datasets
    from model import DINOHead, DistillLoss, SupConLoss, info_nce_logits
    from sowf_a6000.ebward_plugin import eb_ward_merge
    from sowf_a6000.eval_suite import run_greedy_kmeans_gpu
    from sowf_a6000.spectral_filter import (
        SpectralOpenWorldFilter,
        l2_norm,
        _oas_shrinkage_alpha,
    )
    from sowf_a6000.swgt_losses import (
        OnlineSOWFBuffer,
        spectral_relational_distill_loss,
    )
    from sowf_a6000.train_simgcd_killtest import (
        ContrastiveLearningViewGenerator,
        _DictRemap,
        _build_cifar100_lt_datasets,
    )

    device = torch.device("cuda")

    def knn_purity(x: np.ndarray, y: np.ndarray, k: int = 5) -> float:
        xn = l2_norm(x).astype(np.float32)
        S = xn @ xn.T
        np.fill_diagonal(S, -1e9)
        idx = np.argpartition(-S, kth=min(k, len(y) - 2), axis=1)[:, :k]
        return 100.0 * float((y[idx] == y[:, None]).mean())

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
            100.0 * float(cor[is_k].mean()) if is_k.any() else float("nan"),
            100.0 * float(cor[~is_k].mean()) if (~is_k).any() else float("nan"),
        )

    def subspace_snr(x: np.ndarray, y: np.ndarray, basis: np.ndarray) -> float:
        proj = x @ basis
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
            return float("nan")
        mus_arr = np.asarray(mus)
        g_mu = mus_arr.mean(axis=0)
        sb = float(np.mean(np.sum((mus_arr - g_mu) ** 2, axis=1)))
        sw = float(np.mean(ws))
        return sb / max(sw, 1e-12)

    def fit_generalized_eig(xl: np.ndarray, yl: np.ndarray, xu: np.ndarray):
        xl = l2_norm(xl).astype(np.float64)
        xu = l2_norm(xu).astype(np.float64)
        D = xl.shape[1]
        xa = np.concatenate([xl, xu], axis=0)
        mu = xa.mean(axis=0, keepdims=True)
        dt = xa - mu
        st = (dt.T @ dt) / max(len(xa) - 1, 1)
        sw = np.zeros((D, D), dtype=np.float64)
        tot_w, n_eff = 0.0, 0.0
        for k in np.unique(yl):
            m = yl == k
            nk = int(m.sum())
            if nk < 2:
                continue
            xk = xl[m]
            dk = xk - xk.mean(axis=0, keepdims=True)
            cov_k = (dk.T @ dk) / float(nk - 1)
            wk = (nk - 1.0) / ((nk - 1.0) + 5.0)
            sw += wk * cov_k
            tot_w += wk
            n_eff += float(nk - 1)
        sw /= max(tot_w, 1e-12)
        tr_w = float(np.trace(sw)) / D
        tr_t = float(np.trace(st)) / D
        rho = _oas_shrinkage_alpha(sw, n_eff=max(n_eff, 2.0))
        sw_reg = (1.0 - rho) * sw + rho * max(tr_w, 1e-8) * np.eye(D)
        st_reg = st + 1e-6 * max(tr_t, 1e-8) * np.eye(D)
        ew, vw = np.linalg.eigh(sw_reg)
        ew = np.maximum(ew, 1e-12)
        sw_ih = (vw * (ew ** -0.5)[None, :]) @ vw.T
        M = sw_ih @ st_reg @ sw_ih
        M = 0.5 * (M + M.T)
        gamma, U = np.linalg.eigh(M)
        return mu, sw_ih, np.maximum(gamma, 1e-12), U

    def load_backbone(bb_name: str):
        """Returns (model, feat_dim, last_block_params_fn, forward_cls_fn)."""
        if bb_name == "dinov1_vitb16":
            torch.hub.set_dir(f"{TORCH_CACHE_DIR}/hub")
            m = torch.hub.load("facebookresearch/dino:main", "dino_vitb16", pretrained=True, trust_repo=True)
            m = m.to(device).eval()
            for p in m.parameters():
                p.requires_grad = False
            for p in m.blocks[-1].parameters():
                p.requires_grad = True
            for p in m.norm.parameters():
                p.requires_grad = True
            return m, 768, lambda mod, x: mod(x)
        elif bb_name == "clip_vitb16":
            clip_m, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai", cache_dir=f"{TORCH_CACHE_DIR}/openclip")
            vis = clip_m.visual.to(device).eval()
            for p in vis.parameters():
                p.requires_grad = False
            for p in vis.transformer.resblocks[-1].parameters():
                p.requires_grad = True
            for p in vis.ln_post.parameters():
                p.requires_grad = True
            if vis.proj is not None:
                vis.proj.requires_grad = True
            return vis, int(vis.output_dim), lambda mod, x: mod(x)
        else:
            raise ValueError(bb_name)

    @torch.no_grad()
    def extract_loader(model, fwd_fn, loader):
        model.eval()
        feats, ys = [], []
        for batch in loader:
            imgs, y = batch[0].to(device, non_blocking=True), batch[1]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z = fwd_fn(model, imgs)
            feats.append(F.normalize(z.float(), dim=-1).cpu().numpy())
            ys.append(np.asarray(y.cpu() if torch.is_tensor(y) else y, dtype=np.int64).reshape(-1))
        return np.concatenate(feats, axis=0).astype(np.float32), np.concatenate(ys, axis=0).astype(np.int64)

    def build_dataset_bundle(ds_name: str):
        import argparse
        s_args = argparse.Namespace(
            dataset_name=ds_name,
            imb_ratio=50 if ds_name == "cifar100" else 10,
            use_ssb_splits=True,
            prop_train_labels=0.5,
            interpolation=3,
            crop_pct=0.875,
            image_size=224,
            n_views=2,
        )
        train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)
        train_tf_2v = ContrastiveLearningViewGenerator(base_transform=train_tf, n_views=2)
        if ds_name == "cifar100":
            train_ds, test_ds, du_ds, lab_ds, K, C = _build_cifar100_lt_datasets(train_tf_2v, test_tf, 50)
        else:
            s_args = get_class_splits(s_args)
            K = len(s_args.train_classes)
            C = K + len(s_args.unlabeled_classes)
            train_ds, test_ds, du_ds, datasets = get_datasets(ds_name, train_tf_2v, test_tf, s_args)
            remap = _DictRemap({int(cls): i for i, cls in enumerate(list(s_args.train_classes) + list(s_args.unlabeled_classes))})
            for ds in (train_ds.labelled_dataset, train_ds.unlabelled_dataset, test_ds, du_ds, datasets["train_labelled"]):
                if ds is not None:
                    ds.target_transform = remap
            lab_ds = deepcopy(datasets["train_labelled"])
            lab_ds.transform = test_tf
        return train_ds, lab_ds, du_ds, test_ds, K, C

    e3a_rows, e3b_rows, h3_rows = [], [], []

    for bb_name in ["dinov1_vitb16", "clip_vitb16"]:
        print(f"\n================ BACKBONE: {bb_name} ================", flush=True)
        model, feat_dim, fwd_fn = load_backbone(bb_name)

        # ---- PART 1: E3-A & E3-B on Aircraft & CIFAR-100 IR50 ----
        for ds_name in ["aircraft", "cifar100"]:
            train_ds, lab_ds, du_ds, test_ds, K, C = build_dataset_bundle(ds_name)
            xl, yl = extract_loader(model, fwd_fn, DataLoader(lab_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))
            xu, yu = extract_loader(model, fwd_fn, DataLoader(du_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))
            xt, yt = extract_loader(model, fwd_fn, DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))
            D = xl.shape[1]

            # E3-A: Pseudo-Novel 3 splits (zero true-Novel GT!)
            known_classes = np.arange(K)
            for split_seed in range(3):
                rng = np.random.default_rng(100 + split_seed)
                perm = rng.permutation(known_classes)
                src_cls = set(perm[: K // 2].tolist())
                pn_cls = set(perm[K // 2 :].tolist())
                m_l_src = np.isin(yl, list(src_cls))
                m_u_known = yu < K
                m_t_pn = np.isin(yt, list(pn_cls))
                mu, sw_ih, gamma, U = fit_generalized_eig(xl[m_l_src], yl[m_l_src], xu[m_u_known])
                zt_w = (l2_norm(xt[m_t_pn]).astype(np.float64) - mu) @ sw_ih
                yt_pn = yt[m_t_pn]
                q_edges = np.array_split(np.arange(D), 4)
                q_snrs = [subspace_snr(zt_w, yt_pn, U[:, idx]) for idx in q_edges]

                keep_hi = gamma > 1.0
                n_drop = int((~keep_hi).sum())
                p_all = knn_purity(zt_w @ U, yt_pn, k=5)
                p_drop_low = knn_purity((zt_w @ U[:, keep_hi]), yt_pn, k=5) if keep_hi.sum() >= 5 else float("nan")
                low_idx = np.where(~keep_hi)[0]
                half_idx = low_idx[len(low_idx) // 2 :]
                keep_rest = np.concatenate([np.where(keep_hi)[0], half_idx])
                p_restore_half = knn_purity(zt_w @ U[:, keep_rest], yt_pn, k=5)
                keep_lo = ~keep_hi
                p_drop_hi = knn_purity(zt_w @ U[:, keep_lo], yt_pn, k=5) if keep_lo.sum() >= 5 else float("nan")
                rand_keep = rng.choice(D, size=max(5, D - n_drop), replace=False)
                p_drop_rand = knn_purity(zt_w @ U[:, rand_keep], yt_pn, k=5)

                e3a_rows.append({
                    "backbone": bb_name, "dataset": ds_name, "split_seed": split_seed,
                    "feat_dim": D, "n_gamma_le1": n_drop,
                    "Q1_fisher": q_snrs[0], "Q2_fisher": q_snrs[1], "Q3_fisher": q_snrs[2], "Q4_fisher": q_snrs[3],
                    "ratio_Q4_over_Q12": q_snrs[3] / max(0.5 * (q_snrs[0] + q_snrs[1]), 1e-12),
                    "pur5_within_whiten": p_all,
                    "pur5_drop_low_gamma": p_drop_low,
                    "pur5_restore_half_low": p_restore_half,
                    "pur5_drop_random_matched": p_drop_rand,
                    "pur5_drop_high_gamma": p_drop_hi,
                    "gain_drop_low_vs_rand": p_drop_low - p_drop_rand,
                })
            sub_a = [r for r in e3a_rows if r["backbone"] == bb_name and r["dataset"] == ds_name]
            print(
                f"  [E3-A {bb_name} | {ds_name}] Q4/Q12={np.mean([r['ratio_Q4_over_Q12'] for r in sub_a]):.1f}x | "
                f"drop_low={np.mean([r['pur5_drop_low_gamma'] for r in sub_a]):.2f} vs rand={np.mean([r['pur5_drop_random_matched'] for r in sub_a]):.2f} "
                f"(wins {sum(r['gain_drop_low_vs_rand'] > 0 for r in sub_a)}/3)",
                flush=True,
            )

            # E3-B: 7 Paired Transforms on True Test (including Shuffled-Known & Random-Basis)
            m_kn, m_nov = yt < K, yt >= K
            tr_dp = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", dual_beta=0.20).fit(xl, yl, xu)
            tr_w = SpectralOpenWorldFilter(mode="w_nuis", shrinkage="oas").fit(xl, yl, xu)
            tr_wi = SpectralOpenWorldFilter(mode="wiener", shrinkage="oas").fit(xl, yl, xu)
            tr_zca = SpectralOpenWorldFilter(mode="zca_total", shrinkage="oas").fit(xl, yl, xu)
            rng_c = np.random.default_rng(777)
            tr_shuf = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", dual_beta=0.20).fit(xl, rng_c.permutation(yl), xu)
            _, svals, _ = np.linalg.svd(tr_dp.T.astype(np.float64), full_matrices=False)
            Q_rand, _ = np.linalg.qr(rng_c.standard_normal((D, D)))
            T_rand = ((Q_rand * svals[None, :]) @ Q_rand.T).astype(np.float32)

            tf_list = [
                ("1_Raw", np.zeros((1, D), dtype=np.float32), np.eye(D, dtype=np.float32)),
                ("2_Total_ZCA", tr_zca.mu, tr_zca.T),
                ("3_Shuffled_Known", tr_shuf.mu, tr_shuf.T),
                ("4_Random_Basis", tr_dp.mu, T_rand),
                ("5_Within_Only", tr_w.mu, tr_w.T),
                ("6_Wiener_b0", tr_wi.mu, tr_wi.T),
                ("7_DualPow_b02", tr_dp.mu, tr_dp.T),
            ]
            for t_name, mu_t, T_t in tf_list:
                zt = l2_norm((l2_norm(xt) - mu_t) @ T_t)
                zl = l2_norm((l2_norm(xl) - mu_t) @ T_t)
                pred_km = run_greedy_kmeans_gpu(zt, C, seed=0)
                km_all, km_old, km_new = cluster_acc_all_old_new(yt, pred_km, K)
                pred_cw = eb_ward_merge(zt, num_classes=C, xl=zl, yl=yl, mode="eb_ward", seed=0)["pred"]
                cw_all, cw_old, cw_new = cluster_acc_all_old_new(yt, pred_cw, K)
                e3b_rows.append({
                    "backbone": bb_name, "dataset": ds_name, "transform": t_name,
                    "pur5_old": knn_purity(zt[m_kn], yt[m_kn], k=5),
                    "pur5_new": knn_purity(zt[m_nov], yt[m_nov], k=5),
                    "KM_all": km_all, "CW_all": cw_all, "CW_old": cw_old, "CW_new": cw_new,
                })
            sub_b = {r["transform"]: r["CW_all"] for r in e3b_rows if r["backbone"] == bb_name and r["dataset"] == ds_name}
            print(
                f"  [E3-B {bb_name} | {ds_name}] CW_all: Raw={sub_b['1_Raw']:.1f} ZCA={sub_b['2_Total_ZCA']:.1f} "
                f"Shuf={sub_b['3_Shuffled_Known']:.1f} RandB={sub_b['4_Random_Basis']:.1f} "
                f"Within={sub_b['5_Within_Only']:.1f} DualPow={sub_b['7_DualPow_b02']:.1f}",
                flush=True,
            )

        # ---- PART 2: E2-H3 5-Epoch Causal Gradient Replay on CIFAR-100 IR=50 ----
        print(f"  [E2-H3 {bb_name}] Running 5-epoch locked gradient replay on CIFAR-100 IR=50...", flush=True)
        train_ds, lab_ds, du_ds, test_ds, K, C = build_dataset_bundle("cifar100")
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
        lab_loader = DataLoader(lab_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
        du_loader = DataLoader(du_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

        # Extract ep0 features for SOWF buffer & locked init state
        xl0, yl0 = extract_loader(model, fwd_fn, lab_loader)
        xu0, _ = extract_loader(model, fwd_fn, du_loader)
        sowf_buf = OnlineSOWFBuffer(dim=feat_dim, mode="dual_pow", dual_beta=0.20).to(device)
        sowf_buf.refresh(xl0, yl0, xu0, is_epoch0=True)

        label_len = len(train_ds.labelled_dataset)
        unlab_len = len(train_ds.unlabelled_dataset)
        sw_list = [1.0 if i < label_len else label_len / unlab_len for i in range(len(train_ds))]
        gen = torch.Generator().manual_seed(0)
        sampler = torch.utils.data.WeightedRandomSampler(sw_list, num_samples=len(train_ds), replacement=True, generator=gen)
        train_loader = DataLoader(train_ds, batch_size=128, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

        # Materialize exact same 125 batches (5 epochs x 25 steps) for EVERY branch
        cached_batches = []
        for ep in range(5):
            for step_i, batch in enumerate(train_loader):
                if step_i >= 25:
                    break
                cached_batches.append((batch[0][0], batch[0][1], batch[1], batch[3].squeeze(-1).bool()))
        n_steps = len(cached_batches)

        # Save frozen ep0 backbone state + locked projector init
        init_bb_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.manual_seed(0)
        base_proj = DINOHead(in_dim=feat_dim, out_dim=C, nlayers=3).to(device)
        init_proj_state = {k: v.detach().cpu().clone() for k, v in base_proj.state_dict().items()}
        ep0_model = deepcopy(model).eval()
        for p in ep0_model.parameters():
            p.requires_grad = False

        def eval_novel_pur5(mod):
            xt_e, yt_e = extract_loader(mod, fwd_fn, test_loader)
            m_n = yt_e >= K
            m_k = yt_e < K
            return knn_purity(xt_e[m_k], yt_e[m_k], k=5), knn_purity(xt_e[m_n], yt_e[m_n], k=5)

        def get_trainable_vec(mod):
            return torch.cat([p.detach().float().reshape(-1) for p in mod.parameters() if p.requires_grad])

        init_vec = get_trainable_vec(model)
        full_step_l2 = {}
        eval_steps = {0, 1, 25, 75, n_steps}

        for branch in ["full_simgcd", "sup_only", "unsup_only", "swgcd_dual_pow", "random_norm_ctrl"]:
            model.load_state_dict(init_bb_state)
            proj = DINOHead(in_dim=feat_dim, out_dim=C, nlayers=3).to(device)
            proj.load_state_dict(init_proj_state)
            opt = torch.optim.SGD(
                [p for p in model.parameters() if p.requires_grad] + list(proj.parameters()),
                lr=0.1, momentum=0.9, weight_decay=5e-5,
            )
            cluster_crit = DistillLoss(warmup_teacher_temp_epochs=5, nepochs=100, ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04)
            sup_con = SupConLoss()

            pk0, pn0 = eval_novel_pur5(model)
            h3_rows.append({"backbone": bb_name, "branch": branch, "step": 0, "pur5_old": pk0, "pur5_new": pn0, "l2_drift": 0.0})

            if branch == "random_norm_ctrl":
                rng_r = torch.Generator(device=device).manual_seed(999)
                direction = torch.randn(init_vec.shape, generator=rng_r, device=device)
                direction = direction / direction.norm().clamp_min(1e-12)
                for st in sorted(s for s in eval_steps if s > 0):
                    tgt_norm = full_step_l2[st]
                    vec = init_vec + tgt_norm * direction
                    offset = 0
                    with torch.no_grad():
                        for p in model.parameters():
                            if p.requires_grad:
                                num = p.numel()
                                p.copy_(vec[offset : offset + num].view_as(p).to(p.dtype))
                                offset += num
                    pk, pn = eval_novel_pur5(model)
                    h3_rows.append({"backbone": bb_name, "branch": branch, "step": st, "pur5_old": pk, "pur5_new": pn, "l2_drift": tgt_norm})
                continue

            for st_idx, (v1, v2, y_b, m_lab) in enumerate(cached_batches, start=1):
                model.train()
                proj.train()
                imgs = torch.cat([v1, v2], dim=0).to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True)
                m_lab = m_lab.to(device, non_blocking=True)
                ep_idx = (st_idx - 1) // 25

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s_cls = fwd_fn(model, imgs)
                    z_proj, logits = proj(s_cls)
                    if branch == "swgcd_dual_pow":
                        with torch.no_grad():
                            e0_cls = fwd_fn(ep0_model, imgs)
                    else:
                        e0_cls = None

                logits_f = logits.float()
                proj_f = F.normalize(z_proj.float(), dim=-1)
                sup_logits = torch.cat([f[m_lab] for f in (logits_f / 0.1).chunk(2)], dim=0)
                cls_loss = F.cross_entropy(sup_logits, y_b[m_lab].repeat(2)) if m_lab.any() else logits_f.new_tensor(0.0)
                sup_p = torch.cat([f[m_lab].unsqueeze(1) for f in proj_f.chunk(2)], dim=1)
                sup_loss = sup_con(sup_p, labels=y_b[m_lab]) if m_lab.sum() >= 2 else logits_f.new_tensor(0.0)

                clu_loss = cluster_crit(logits_f, logits_f.detach(), ep_idx)
                avg_p = (logits_f / 0.1).softmax(dim=1).mean(dim=0)
                me_max = -torch.sum(torch.log(avg_p.clamp_min(1e-12) ** (-avg_p))) + float(np.log(len(avg_p)))
                clu_loss = clu_loss + 2.0 * me_max
                con_l, con_y = info_nce_logits(features=proj_f, device=device)
                con_loss = F.cross_entropy(con_l, con_y)

                if branch == "sup_only":
                    loss = 0.35 * (cls_loss + sup_loss)
                elif branch == "unsup_only":
                    loss = 0.65 * (clu_loss + con_loss)
                else:
                    loss = 0.35 * (cls_loss + sup_loss) + 0.65 * (clu_loss + con_loss)
                    if branch == "swgcd_dual_pow":
                        srd_l = spectral_relational_distill_loss(
                            s_cls.float(), z_ref=e0_cls.float(), sowf_buf=sowf_buf, z_ep0=e0_cls.float(),
                            n_views=2, tau_student=0.15, tau_teacher=0.10, anchor_alpha=1.0, cross_view=True,
                        )
                        loss = loss + 2.0 * srd_l

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                if st_idx in eval_steps:
                    drift = float((get_trainable_vec(model) - init_vec).norm().item())
                    if branch == "full_simgcd":
                        full_step_l2[st_idx] = drift
                    pk, pn = eval_novel_pur5(model)
                    h3_rows.append({"backbone": bb_name, "branch": branch, "step": st_idx, "pur5_old": pk, "pur5_new": pn, "l2_drift": drift})
            final_r = h3_rows[-1]
            print(f"    [{bb_name} | {branch:16s}] step={final_r['step']:3d} | Old={final_r['pur5_old']:.2f} New={final_r['pur5_new']:.2f} L2={final_r['l2_drift']:.2f}", flush=True)

    df_a = pd.DataFrame(e3a_rows)
    df_b = pd.DataFrame(e3b_rows)
    df_h = pd.DataFrame(h3_rows)
    df_a.to_csv(f"{OUT_ROOT}/cross_backbone_e3a.csv", index=False)
    df_b.to_csv(f"{OUT_ROOT}/cross_backbone_e3b.csv", index=False)
    df_h.to_csv(f"{OUT_ROOT}/cross_backbone_e2h3.csv", index=False)
    storage_volume.commit()
    return {
        "e3a": df_a.to_csv(index=False),
        "e3b": df_b.to_csv(index=False),
        "e2h3": df_h.to_csv(index=False),
    }


@app.local_entrypoint()
def main() -> None:
    out_local = Path(r"D:\gcd-hosts\icml_investigation_20261228\results")
    out_local.mkdir(parents=True, exist_ok=True)
    res = run_cross_backbone_suite.remote()
    (out_local / "cross_backbone_e3a.csv").write_text(res["e3a"], encoding="utf-8")
    (out_local / "cross_backbone_e3b.csv").write_text(res["e3b"], encoding="utf-8")
    (out_local / "cross_backbone_e2h3.csv").write_text(res["e2h3"], encoding="utf-8")
    print("[SAVED ALL 3 CROSS-BACKBONE CSVs LOCALLY!]", flush=True)
