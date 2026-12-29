"""ICML Investigation — E2-H3: Single-Step & Short-Run (5-Epoch) Gradient Intervention on Laptop RTX 4050.

Strictly lightweight (~2–4 min total on RTX 4050, batch_size=64, 5 epochs max, never stresses battery):
From the EXACT same DINOv2-B/14 ep0 checkpoint, locked RNG, locked minibatch sequence, and locked optimizer state:
  Runs 6 isolated branches on CIFAR-100-LT IR=50 (K=80 Known, 20 unseen Novel):
    1. `full_simgcd`        : Standard SimGCD loss (Sup CE + SupCon + Unsup Distill + Unsup Con + Me-Max)
    2. `sup_only`           : ONLY Supervised Known losses (Sup CE + SupCon on D_L)
    3. `unsup_only`         : ONLY Unsupervised losses (Unsup Distill + Unsup Con + Me-Max, zero Known CE/SupCon)
    4. `no_memax`           : Full SimGCD WITHOUT Me-Max entropy regularizer
    5. `random_norm_ctrl`   : Random Gaussian update to trainable block 11 matched to EXACT L2 update norm of `full_simgcd`!
    6. `swgcd_dual_pow`     : Full SimGCD + SW-GCD (dual_pow, ep0 anchor)

Measures on an independent held-out Test probe (80 Known + 20 unseen Novel) at:
  - Step 0 (frozen ep0)
  - Step 1 (single minibatch gradient step!)
  - Epoch 1, 3, 5 (short-run cumulative effect)
Metrics: `pur@5_old`, `pur@5_new`, `nbr@5_N2K`, `nbr@5_N2N`, `margin_N_vs_K`, `margin_N_vs_N`, `update_l2_norm`.
"""
from __future__ import annotations

import copy
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

WORKTREE = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from backbone_adapter import forward_blocks_from, forward_frozen_prefix, iter_blocks, load_backbone, set_finetune_blocks, split_cls_patches
from data.augmentations import get_transform
from data.cifar import CustomCIFAR100
from data.data_utils import MergedDataset
from model import ContrastiveLearningViewGenerator, DINOHead, DistillLoss, SupConLoss, get_params_groups, info_nce_logits
from sowf_a6000.spectral_filter import l2_norm
from sowf_a6000.swgt_losses import OnlineSOWFBuffer, spectral_relational_distill_loss

OUT_DIR = Path(r"D:\gcd-hosts\icml_investigation_20261228\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(s: int = 0) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


@torch.no_grad()
def extract_feats(backbone: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    was_tr = backbone.training
    backbone.eval()
    xs, ys = [], []
    for b in loader:
        x = b[0].to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            f = backbone(x)
        xs.append(F.normalize(f.float(), dim=-1).cpu().numpy())
        ys.append(np.asarray(b[1], dtype=np.int64).reshape(-1))
    backbone.train(was_tr)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def probe_metrics(x: np.ndarray, y: np.ndarray, K: int, k_nn: int = 5) -> Dict[str, float]:
    xn = l2_norm(x).astype(np.float32)
    S = xn @ xn.T
    np.fill_diagonal(S, -1e9)
    idx = np.argpartition(-S, kth=k_nn, axis=1)[:, :k_nn]
    nbr_y = y[idx]
    same = (nbr_y == y[:, None]).astype(np.float32)
    is_k = y < K
    is_n = ~is_k
    n2k = float(((nbr_y != y[:, None]) & (nbr_y < K))[is_n].mean())
    n2n = float(((nbr_y != y[:, None]) & (nbr_y >= K))[is_n].mean())

    # LOO margin to nearest Known vs nearest Novel centroid
    C = int(y.max()) + 1
    sums = np.zeros((C, xn.shape[1]), dtype=np.float64)
    cnts = np.zeros(C, dtype=np.int64)
    np.add.at(sums, y, xn)
    np.add.at(cnts, y, 1)
    cents = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)
    sim_c = xn @ cents.T.astype(np.float32)
    m_nk, m_nn = [], []
    for i in np.where(is_n)[0]:
        ci = y[i]
        loo = sums[ci] - xn[i]
        loo /= max(float(np.linalg.norm(loo)), 1e-12)
        own = float(np.dot(xn[i], loo))
        row = sim_c[i].copy()
        row[ci] = -1e9
        m_nk.append(own - float(row[:K].max()))
        m_nn.append(own - float(row[K:C].max()))
    return {
        "pur5_old": 100.0 * float(same[is_k].mean()),
        "pur5_new": 100.0 * float(same[is_n].mean()),
        "nbr5_N2K": 100.0 * n2k,
        "nbr5_N2N": 100.0 * n2n,
        "margin_N_vs_K": float(np.mean(m_nk)),
        "margin_N_vs_N": float(np.mean(m_nn)),
    }


def flat_trainable_params(backbone: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().float().reshape(-1) for p in backbone.parameters() if p.requires_grad])


def main() -> None:
    t0 = time.time()
    print(f"[E2-H3] Running lightweight gradient replay on {DEVICE}...", flush=True)
    c_root = Path(r"D:\data\cifar100")
    need_dl = not (c_root / "cifar-100-python").is_dir()

    import argparse
    s_args = argparse.Namespace(interpolation=3, crop_pct=0.875, image_size=224)
    train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)
    train_tf = ContrastiveLearningViewGenerator(base_transform=train_tf, n_views=2)

    tr_tr = CustomCIFAR100(root=str(c_root), train=True, transform=train_tf, download=need_dl)
    tr_ev = CustomCIFAR100(root=str(c_root), train=True, transform=test_tf, download=False)
    te_full = CustomCIFAR100(root=str(c_root), train=False, transform=test_tf, download=False)

    sp_dir = WORKTREE / "data_uq_idxs_bacon" / "cifar100_k80_imb50"
    lk = [int(x) for x in torch.load(sp_dir / "l_k_uq_idxs.pt", map_location="cpu", weights_only=False)]
    uk = [int(x) for x in torch.load(sp_dir / "unl_k_uq_idxs.pt", map_location="cpu", weights_only=False)]
    un = [int(x) for x in torch.load(sp_dir / "unl_unk_uq_idxs.pt", map_location="cpu", weights_only=False)]
    du = uk + un

    all_t = np.asarray(tr_tr.targets, dtype=np.int64)
    known_cls = sorted(int(c) for c in np.unique(all_t[lk]))
    novel_cls = sorted(int(c) for c in range(100) if c not in set(known_cls))
    K, C = len(known_cls), 100
    mp = {cls: i for i, cls in enumerate(known_cls + novel_cls)}
    for ds in (tr_tr, tr_ev, te_full):
        ds.target_transform = lambda x, _m=mp: _m[int(x)]

    # Use compact balanced test probe (25 samples/class = 2500 images) for fast <5s probe evals!
    te_targets = np.array([mp[int(t)] for t in te_full.targets])
    probe_idx = []
    for c in range(C):
        probe_idx.extend(np.where(te_targets == c)[0][:25].tolist())
    probe_loader = DataLoader(Subset(te_full, probe_idx), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    lab_loader = DataLoader(Subset(tr_ev, lk), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    du_loader = DataLoader(Subset(tr_ev, du), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)

    train_ds = MergedDataset(labelled_dataset=Subset(tr_tr, lk), unlabelled_dataset=Subset(tr_tr, du))

    # Load base DINOv2-B/14 once & save exact initial state
    seed_all(0)
    base_bb = load_backbone("dinov2_vitb14", pretrained=True).to(DEVICE)
    set_finetune_blocks(base_bb, 11)
    base_head = DINOHead(in_dim=768, out_dim=C, nlayers=3).to(DEVICE)
    base_bb_state = copy.deepcopy(base_bb.state_dict())
    base_head_state = copy.deepcopy(base_head.state_dict())
    theta0 = flat_trainable_params(base_bb)

    # Precompute ep0 SOWF buffer & ep0 probe metrics
    xl0, yl0 = extract_feats(base_bb, lab_loader)
    xu0, _ = extract_feats(base_bb, du_loader)
    xp0, yp0 = extract_feats(base_bb, probe_loader)
    ep0_m = probe_metrics(xp0, yp0, K, k_nn=5)
    print(f"[E2-H3 ep0] pur5(O/N)={ep0_m['pur5_old']:.2f}/{ep0_m['pur5_new']:.2f} | N2K={ep0_m['nbr5_N2K']:.2f}% | margin(N-K)={ep0_m['margin_N_vs_K']:.4f}", flush=True)

    sowf_buf = OnlineSOWFBuffer(dim=768, mode="dual_pow", shrinkage="oas", dual_beta=0.20).to(DEVICE)
    sowf_buf.refresh(xl0, yl0, xu0, is_epoch0=True)
    ep0_tail = nn.ModuleList([copy.deepcopy(blk) for i, blk in enumerate(iter_blocks(base_bb)) if i >= 11]).to(DEVICE).eval()
    ep0_norm = copy.deepcopy(base_bb.norm).to(DEVICE).eval()
    for p in list(ep0_tail.parameters()) + list(ep0_norm.parameters()):
        p.requires_grad = False

    # Run all 6 branches under IDENTICAL RNG & batch stream (max 25 steps/epoch x 5 epochs = 125 steps/branch!)
    branches = ["full_simgcd", "sup_only", "unsup_only", "no_memax", "swgcd_dual_pow", "random_norm_ctrl"]
    full_norms: Dict[int, float] = {}
    records = []

    for br in branches:
        seed_all(0)
        bb = base_bb
        bb.load_state_dict(base_bb_state)
        set_finetune_blocks(bb, 11)
        head = DINOHead(in_dim=768, out_dim=C, nlayers=3).to(DEVICE)
        head.load_state_dict(base_head_state)

        opt = torch.optim.SGD(get_params_groups(bb) + get_params_groups(head), lr=0.1, momentum=0.9, weight_decay=5e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
        distill_crit = DistillLoss(5, 5, 2, 0.07, 0.04)
        sup_con_crit = SupConLoss()

        # Deterministic balanced sampler (identical order across all branches!)
        label_len = len(train_ds.labelled_dataset)
        unl_len = len(train_ds.unlabelled_dataset)
        sw = [1.0 if i < label_len else label_len / unl_len for i in range(len(train_ds))]
        gen = torch.Generator().manual_seed(0)
        sampler = torch.utils.data.WeightedRandomSampler(torch.DoubleTensor(sw), num_samples=len(train_ds), generator=gen)
        loader = DataLoader(train_ds, batch_size=64, sampler=sampler, drop_last=True, num_workers=0, pin_memory=True)

        records.append({"branch": br, "step": 0, "epoch": 0, "update_l2_norm": 0.0, **ep0_m})

        if br == "random_norm_ctrl":
            # Apply random Gaussian direction perturbation matched to EXACT update norm of `full_simgcd` at each milestone
            rng_r = torch.Generator(device=DEVICE).manual_seed(777)
            rand_dir = torch.randn(theta0.shape, generator=rng_r, device=DEVICE)
            rand_dir = rand_dir / rand_dir.norm().clamp_min(1e-12)
            for step_key, norm_val in sorted(full_norms.items()):
                bb.load_state_dict(base_bb_state)
                set_finetune_blocks(bb, 11)
                offset = 0
                with torch.no_grad():
                    for p in bb.parameters():
                        if p.requires_grad:
                            n = p.numel()
                            p.add_((norm_val * rand_dir[offset : offset + n]).view_as(p).to(p.dtype))
                            offset += n
                xp, yp = extract_feats(bb, probe_loader)
                m = probe_metrics(xp, yp, K, k_nn=5)
                records.append({"branch": br, "step": step_key, "epoch": step_key // 25, "update_l2_norm": norm_val, **m})
            print(f"[E2-H3 OK] {br}", flush=True)
            continue

        step = 0
        for ep in range(5):
            bb.train()
            head.train()
            for bi, batch in enumerate(loader):
                if bi >= 25:  # 25 steps/epoch = fast & super light on RTX 4050!
                    break
                imgs, cls_y, _, mask_lab = batch
                mask_lab = mask_lab[:, 0].to(DEVICE, non_blocking=True).bool()
                cls_y = cls_y.to(DEVICE, non_blocking=True).long()
                x = torch.cat(imgs, dim=0).to(DEVICE, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                    if br == "swgcd_dual_pow":
                        with torch.no_grad():
                            pref = forward_frozen_prefix(bb, x, 11)
                        h = bb.norm(forward_blocks_from(pref, bb, start=11))
                        raw_cls, _ = split_cls_patches(h, bb)
                    else:
                        raw_cls = bb(x)
                    proj, out = head(raw_cls)
                    proj, out = proj.float(), out.float()

                    # Supervised terms (Known D_L only)
                    if mask_lab.any():
                        sup_logits = torch.cat([f[mask_lab] for f in (out / 0.1).chunk(2)], dim=0)
                        sup_labels = torch.cat([cls_y[mask_lab], cls_y[mask_lab]], dim=0)
                        cls_loss = F.cross_entropy(sup_logits, sup_labels)
                        sp_pair = F.normalize(torch.cat([f[mask_lab].unsqueeze(1) for f in proj.chunk(2)], dim=1), dim=-1)
                        sc_loss = sup_con_crit(sp_pair, labels=cls_y[mask_lab])
                    else:
                        cls_loss = out.new_tensor(0.0)
                        sc_loss = out.new_tensor(0.0)

                    # Unsupervised terms
                    cl_loss = distill_crit(out, out.detach(), ep)
                    avg_p = (out / 0.1).softmax(dim=1).mean(dim=0)
                    memax = -torch.sum(torch.log(avg_p.clamp_min(1e-8) ** (-avg_p))) + math.log(float(len(avg_p)))
                    nce_log, nce_lab = info_nce_logits(proj)
                    con_loss = F.cross_entropy(nce_log, nce_lab)

                    if br == "full_simgcd":
                        loss = 0.35 * (cls_loss + sc_loss) + 0.65 * (cl_loss + 4.0 * memax + con_loss)
                    elif br == "sup_only":
                        loss = 0.35 * (cls_loss + sc_loss)
                    elif br == "unsup_only":
                        loss = 0.65 * (cl_loss + 4.0 * memax + con_loss)
                    elif br == "no_memax":
                        loss = 0.35 * (cls_loss + sc_loss) + 0.65 * (cl_loss + con_loss)
                    elif br == "swgcd_dual_pow":
                        loss = 0.35 * (cls_loss + sc_loss) + 0.65 * (cl_loss + 4.0 * memax + con_loss)
                        with torch.no_grad():
                            h0 = pref
                            for blk in ep0_tail:
                                h0 = blk(h0)
                            z0, _ = split_cls_patches(ep0_norm(h0), bb)

                if br == "swgcd_dual_pow":
                    l_srd = spectral_relational_distill_loss(
                        raw_cls.float(), z0.float(), sowf_buf, z_ep0=z0.float(), n_views=2, anchor_alpha=1.0
                    )
                    loss = loss + 2.0 * l_srd

                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                step += 1

                if step in (1, 25, 75, 125):
                    unorm = float((flat_trainable_params(bb) - theta0).norm().item())
                    if br == "full_simgcd":
                        full_norms[step] = unorm
                    xp, yp = extract_feats(bb, probe_loader)
                    m = probe_metrics(xp, yp, K, k_nn=5)
                    records.append({"branch": br, "step": step, "epoch": step // 25, "update_l2_norm": unorm, **m})
        pd.DataFrame(records).to_csv(OUT_DIR / "e2_h3_gradient_replay.csv", index=False)
        print(f"[E2-H3 OK] {br} ({(time.time()-t0)/60:.1f}m)", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(OUT_DIR / "e2_h3_gradient_replay.csv", index=False)
    print(f"[DONE] Saved e2_h3_gradient_replay.csv ({len(df)} rows) in {(time.time()-t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
