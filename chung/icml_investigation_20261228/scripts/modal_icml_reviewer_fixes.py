"""ICML Reviewer-Killer Experiments on Modal L4 (tam04 & tam12):

1. `tam04_matched_n`:
   - E2-H2 Matched-N Balanced Control on CUB-200: subsamples balanced `cub200_k100_imb1` uniformly across all 100 Known
     and 100 Novel classes to the EXACT sample counts of `cub200_k100_imb50` (D_L=635, D_U=1149), then runs
     `frozen (bb_lr=0)` vs `trained (bb_lr=1)` for 50 ep (SimGCD, seed 0).
     Completely eliminates the sample-size N confound from `effect_LT`!
   - E2-H3 Cross-Host (`BaCon-V2`) + Direct Subspace Gradient Intervention (`grad_proj_sowf`, ZERO distillation!)
     on CIFAR-100 IR50 (5 epochs / 125 steps, locked RNG & minibatch).

2. `tam12_air_s2`:
   - Seed 2 of Aircraft E4 (`Random-Basis`, `Shuffled-Known`, `Within-Only`, `Dual-Pow`) -> completes FULL 3-seed
     (s0, s1, s2) Mean ± SD on Domain-Shift (pairing with C100 IR50 3-seed on tam10/tam11)!
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, List

import modal

APP_NAME = "icml-reviewer-fixes-l4"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/icml_reviewer_20261228"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(
        str(WORKTREE_ROOT),
        remote_path=REMOTE_REPO,
        ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"],
    )
)
storage_volume = modal.Volume.from_name("bacon-storage", create_if_missing=True)


def _detect_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["TORCH_HOME"] = TORCH_CACHE_DIR
    dino_repo = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    dino_weights = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    if os.path.isfile(f"{dino_repo}/hubconf.py"):
        env["SIMGCD_DINO_REPO"] = dino_repo
    if os.path.isfile(dino_weights):
        env["SIMGCD_DINO_WEIGHTS"] = dino_weights
    env["SIMGCD_CUB_ROOT"] = f"{DATA_DIR}/cub" if os.path.isdir(f"{DATA_DIR}/cub/CUB_200_2011") else DATA_DIR
    env["SIMGCD_SCARS_ROOT"] = f"{DATA_DIR}/cars"
    env["SIMGCD_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    env["SIMGCD_AIRCRAFT_ROOT"] = (
        f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b"
        if os.path.isdir(f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b/data/images")
        else f"{DATA_DIR}/aircraft"
    )
    return env


MATCHED_N_BUILD_SCRIPT = r"""
import os, numpy as np, torch
from pathlib import Path

repo = Path("/root/simgcd")
ir1_dir = repo / "data_uq_idxs_bacon" / "cub200_k100_imb1"
ir50_dir = repo / "data_uq_idxs_bacon" / "cub200_k100_imb50"
out_dir = repo / "data_uq_idxs_bacon" / "cub200_k100_imb99"
out_dir.mkdir(parents=True, exist_ok=True)

# Read CUB ground-truth labels for train ordering (exact match with data/cub.py)
cub_root = os.environ["SIMGCD_CUB_ROOT"]
txt_dir = os.path.join(cub_root, "CUB_200_2011")
labels, is_train = {}, {}
with open(os.path.join(txt_dir, "image_class_labels.txt")) as f:
    for line in f:
        k, v = line.split()
        labels[int(k)] = int(v) - 1
with open(os.path.join(txt_dir, "train_test_split.txt")) as f:
    for line in f:
        k, v = line.split()
        is_train[int(k)] = int(v)
targets = np.array([labels[i] for i in sorted(labels) if is_train.get(i) == 1])

def load_pt(d, fn):
    return np.asarray(torch.load(d / fn, map_location="cpu", weights_only=False), dtype=np.int64)

# Target EXACT counts of IR=50 split!
n_lk_tgt = len(load_pt(ir50_dir, "l_k_uq_idxs.pt"))
n_uk_tgt = len(load_pt(ir50_dir, "unl_k_uq_idxs.pt"))
n_un_tgt = len(load_pt(ir50_dir, "unl_unk_uq_idxs.pt"))

lk1 = load_pt(ir1_dir, "l_k_uq_idxs.pt")
uk1 = load_pt(ir1_dir, "unl_k_uq_idxs.pt")
un1 = load_pt(ir1_dir, "unl_unk_uq_idxs.pt")

def balanced_subsample(idxs, target_n, seed):
    rng = np.random.default_rng(seed)
    cls_list = sorted(np.unique(targets[idxs]).tolist())
    C = len(cls_list)
    base, rem = divmod(target_n, C)
    # Give +1 to random `rem` classes
    extra = set(rng.choice(cls_list, size=rem, replace=False).tolist())
    chosen = []
    for c in cls_list:
        c_idxs = idxs[targets[idxs] == c]
        take = min(len(c_idxs), base + (1 if c in extra else 0))
        chosen.extend(rng.choice(c_idxs, size=take, replace=False).tolist())
    return np.sort(np.asarray(chosen, dtype=np.int64))

lk_m = balanced_subsample(lk1, n_lk_tgt, seed=101)
uk_m = balanced_subsample(uk1, n_uk_tgt, seed=102)
un_m = balanced_subsample(un1, n_un_tgt, seed=103)

# Verify exact match of N and class balance (IR ~ 1.17 instead of 50!)
print(f"[MATCHED-N BALANCED] target=(lk={n_lk_tgt}, uk={n_uk_tgt}, un={n_un_tgt}) -> built=(lk={len(lk_m)}, uk={len(uk_m)}, un={len(un_m)})")
cnt_lk = [int((targets[lk_m] == c).sum()) for c in np.unique(targets[lk_m])]
cnt_un = [int((targets[un_m] == c).sum()) for c in np.unique(targets[un_m])]
print(f"  Known D_L per-class min/max={min(cnt_lk)}/{max(cnt_lk)} | Novel D_U per-class min/max={min(cnt_un)}/{max(cnt_un)}")

torch.save(torch.from_numpy(lk_m), out_dir / "l_k_uq_idxs.pt")
torch.save(torch.from_numpy(uk_m), out_dir / "unl_k_uq_idxs.pt")
torch.save(torch.from_numpy(un_m), out_dir / "unl_unk_uq_idxs.pt")
"""

BACON_E2H3_SCRIPT = r"""
import copy, math, os, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, "/root/simgcd")
from backbone_adapter import forward_blocks_from, forward_frozen_prefix, iter_blocks, load_backbone, set_finetune_blocks, split_cls_patches
from data.augmentations import get_transform
from data.cifar import CustomCIFAR100
from data.data_utils import MergedDataset
from model import ContrastiveLearningViewGenerator, DINOHead, DistillLoss, SupConLoss, get_params_groups, info_nce_logits
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, l2_norm
from sowf_a6000.swgt_losses import OnlineSOWFBuffer, spectral_relational_distill_loss

DEVICE = torch.device("cuda")
OUT_CSV = Path(os.environ["OUT_CSV"])
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

def seed_all(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

@torch.no_grad()
def extract_feats(bb, loader):
    w = bb.training; bb.eval()
    xs, ys = [], []
    for b in loader:
        x = b[0].to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            f = bb(x)
        xs.append(F.normalize(f.float(), dim=-1).cpu().numpy())
        ys.append(np.asarray(b[1], dtype=np.int64).reshape(-1))
    bb.train(w)
    return np.concatenate(xs), np.concatenate(ys)

def probe_metrics(x, y, K, k_nn=5):
    xn = l2_norm(x).astype(np.float32)
    S = xn @ xn.T; np.fill_diagonal(S, -1e9)
    idx = np.argpartition(-S, kth=k_nn, axis=1)[:, :k_nn]
    nbr_y = y[idx]; same = (nbr_y == y[:, None]).astype(np.float32)
    is_k = y < K; is_n = ~is_k
    n2k = float(((nbr_y != y[:, None]) & (nbr_y < K))[is_n].mean())
    n2n = float(((nbr_y != y[:, None]) & (nbr_y >= K))[is_n].mean())
    C = int(y.max()) + 1
    sums = np.zeros((C, xn.shape[1]), dtype=np.float64); cnts = np.zeros(C, dtype=np.int64)
    np.add.at(sums, y, xn); np.add.at(cnts, y, 1)
    cents = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)
    sim_c = xn @ cents.T.astype(np.float32)
    m_nk, m_nn = [], []
    for i in np.where(is_n)[0]:
        ci = y[i]
        loo = sums[ci] - xn[i]; loo /= max(float(np.linalg.norm(loo)), 1e-12)
        own = float(np.dot(xn[i], loo))
        row = sim_c[i].copy(); row[ci] = -1e9
        m_nk.append(own - float(row[:K].max())); m_nn.append(own - float(row[K:C].max()))
    return dict(
        pur5_old=100.0*float(same[is_k].mean()), pur5_new=100.0*float(same[is_n].mean()),
        nbr5_N2K=100.0*n2k, nbr5_N2N=100.0*n2n,
        margin_N_vs_K=float(np.mean(m_nk)), margin_N_vs_N=float(np.mean(m_nn)),
    )

def flat_p(bb):
    return torch.cat([p.detach().float().reshape(-1) for p in bb.parameters() if p.requires_grad])

import argparse
s_args = argparse.Namespace(interpolation=3, crop_pct=0.875, image_size=224)
train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)
train_tf = ContrastiveLearningViewGenerator(base_transform=train_tf, n_views=2)
c_root = os.environ["SIMGCD_CIFAR100_ROOT"]
tr_tr = CustomCIFAR100(root=c_root, train=True, transform=train_tf, download=False)
tr_ev = CustomCIFAR100(root=c_root, train=True, transform=test_tf, download=False)
te_full = CustomCIFAR100(root=c_root, train=False, transform=test_tf, download=False)

sp_dir = Path("/root/simgcd/data_uq_idxs_bacon/cifar100_k80_imb50")
lk = [int(x) for x in torch.load(sp_dir/"l_k_uq_idxs.pt", map_location="cpu", weights_only=False)]
uk = [int(x) for x in torch.load(sp_dir/"unl_k_uq_idxs.pt", map_location="cpu", weights_only=False)]
un = [int(x) for x in torch.load(sp_dir/"unl_unk_uq_idxs.pt", map_location="cpu", weights_only=False)]
du = uk + un

all_t = np.asarray(tr_tr.targets, dtype=np.int64)
known_cls = sorted(int(c) for c in np.unique(all_t[lk]))
novel_cls = sorted(int(c) for c in range(100) if c not in set(known_cls))
K, C = len(known_cls), 100
mp = {cls: i for i, cls in enumerate(known_cls + novel_cls)}
for ds in (tr_tr, tr_ev, te_full):
    ds.target_transform = lambda x, _m=mp: _m[int(x)]

te_targets = np.array([mp[int(t)] for t in te_full.targets])
probe_idx = [i for c in range(C) for i in np.where(te_targets == c)[0][:25].tolist()]
probe_loader = DataLoader(Subset(te_full, probe_idx), batch_size=128, shuffle=False, num_workers=2, pin_memory=True)
lab_loader = DataLoader(Subset(tr_ev, lk), batch_size=128, shuffle=False, num_workers=2, pin_memory=True)
du_loader = DataLoader(Subset(tr_ev, du), batch_size=128, shuffle=False, num_workers=2, pin_memory=True)
train_ds = MergedDataset(labelled_dataset=Subset(tr_tr, lk), unlabelled_dataset=Subset(tr_tr, du))

seed_all(0)
base_bb = load_backbone("dinov2_vitb14", pretrained=True).to(DEVICE)
set_finetune_blocks(base_bb, 11)
base_head = DINOHead(in_dim=768, out_dim=C, nlayers=3).to(DEVICE)
base_bb_state = copy.deepcopy(base_bb.state_dict())
base_head_state = copy.deepcopy(base_head.state_dict())
theta0 = flat_p(base_bb)

xl0, yl0 = extract_feats(base_bb, lab_loader)
xu0, _ = extract_feats(base_bb, du_loader)
xp0, yp0 = extract_feats(base_bb, probe_loader)
ep0_m = probe_metrics(xp0, yp0, K)

# Compute ep0 Fisher-LDA Known subspace P_kn (K-1 directions of Known separation) and SOWF high-gamma projector!
sowf_buf = OnlineSOWFBuffer(dim=768, mode="dual_pow", shrinkage="oas", dual_beta=0.20).to(DEVICE)
sowf_buf.refresh(xl0, yl0, xu0, is_epoch0=True)
# Build orthogonal projector onto the HIGH-gamma (gamma > 1.5) semantic subspace directly on raw features!
tr_dp = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", class_balanced_w=True).fit(xl0, yl0, xu0)
# Top right singular vectors of T_dp span the high-SNR semantic subspace (top 128 dims vs nuisance!)
_, sv_t, vt_t = np.linalg.svd(tr_dp.T.astype(np.float64), full_matrices=False)
V_sem = torch.tensor(vt_t[:128, :].T, dtype=torch.float32, device=DEVICE)  # [768, 128]
P_sem = V_sem @ V_sem.T  # [768, 768] projector onto semantic subspace
P_nuis = torch.eye(768, device=DEVICE) - P_sem  # orthogonal complement (nuisance directions)

ep0_tail = nn.ModuleList([copy.deepcopy(blk) for i, blk in enumerate(iter_blocks(base_bb)) if i >= 11]).to(DEVICE).eval()
ep0_norm = copy.deepcopy(base_bb.norm).to(DEVICE).eval()
for p in list(ep0_tail.parameters()) + list(ep0_norm.parameters()):
    p.requires_grad = False

# Branches:
# 1. full_simgcd (reference)
# 2. grad_proj_sem_only : DIRECT GRADIENT INTERVENTION (ZERO DISTILLATION!) — projects dL/d(raw_cls) onto P_sem
#    so supervised Known + Me-Max gradients CANNOT push representations along nuisance directions!
# 3. grad_proj_nuis_only : OPPOSITE CONTROL — projects dL/d(raw_cls) onto P_nuis (nuisance directions ONLY)!
# 4. swgcd_dual_pow : SW-GCD reference
# 5. bacon_ce_cl_full : BaCon-style dual-optimizer (CE + InfoNCE + SupCon without Me-Max)
# 6. bacon_sup_only : BaCon Supervised CE + SupCon only
branches = ["full_simgcd", "grad_proj_sem_only", "grad_proj_nuis_only", "swgcd_dual_pow", "bacon_ce_cl_full", "bacon_sup_only"]
records = []

for br in branches:
    seed_all(0)
    bb = base_bb; bb.load_state_dict(base_bb_state); set_finetune_blocks(bb, 11)
    head = DINOHead(in_dim=768, out_dim=C, nlayers=3).to(DEVICE); head.load_state_dict(base_head_state)
    opt = torch.optim.SGD(get_params_groups(bb) + get_params_groups(head), lr=0.1, momentum=0.9, weight_decay=5e-5)
    scaler = torch.amp.GradScaler("cuda")
    distill_crit = DistillLoss(5, 5, 2, 0.07, 0.04)
    sup_con_crit = SupConLoss()

    label_len = len(train_ds.labelled_dataset); unl_len = len(train_ds.unlabelled_dataset)
    sw = [1.0 if i < label_len else label_len / unl_len for i in range(len(train_ds))]
    sampler = torch.utils.data.WeightedRandomSampler(torch.DoubleTensor(sw), num_samples=len(train_ds), generator=torch.Generator().manual_seed(0))
    loader = DataLoader(train_ds, batch_size=64, sampler=sampler, drop_last=True, num_workers=2, pin_memory=True)

    records.append({"branch": br, "step": 0, "epoch": 0, "update_l2_norm": 0.0, **ep0_m})
    step = 0
    for ep in range(5):
        bb.train(); head.train()
        for bi, batch in enumerate(loader):
            if bi >= 25:
                break
            imgs, cls_y, _, mask_lab = batch
            mask_lab = mask_lab[:, 0].to(DEVICE, non_blocking=True).bool()
            cls_y = cls_y.to(DEVICE, non_blocking=True).long()
            x = torch.cat(imgs, dim=0).to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                if br == "swgcd_dual_pow":
                    with torch.no_grad():
                        pref = forward_frozen_prefix(bb, x, 11)
                    h = bb.norm(forward_blocks_from(pref, bb, start=11))
                    raw_cls, _ = split_cls_patches(h, bb)
                else:
                    raw_cls = bb(x)

                # Direct gradient hook on raw_cls for non-distillation subspace gradient interventions!
                if br == "grad_proj_sem_only" and raw_cls.requires_grad:
                    raw_cls.register_hook(lambda g: (g.float() @ P_sem).to(g.dtype))
                elif br == "grad_proj_nuis_only" and raw_cls.requires_grad:
                    raw_cls.register_hook(lambda g: (g.float() @ P_nuis).to(g.dtype))

                proj, out = head(raw_cls)
                proj, out = proj.float(), out.float()

                if mask_lab.any():
                    sup_logits = torch.cat([f[mask_lab] for f in (out / 0.1).chunk(2)], dim=0)
                    sup_labels = torch.cat([cls_y[mask_lab], cls_y[mask_lab]], dim=0)
                    cls_loss = F.cross_entropy(sup_logits, sup_labels)
                    sp_pair = F.normalize(torch.cat([f[mask_lab].unsqueeze(1) for f in proj.chunk(2)], dim=1), dim=-1)
                    sc_loss = sup_con_crit(sp_pair, labels=cls_y[mask_lab])
                else:
                    cls_loss = out.new_tensor(0.0); sc_loss = out.new_tensor(0.0)

                cl_loss = distill_crit(out, out.detach(), ep)
                avg_p = (out / 0.1).softmax(dim=1).mean(dim=0)
                memax = -torch.sum(torch.log(avg_p.clamp_min(1e-8) ** (-avg_p))) + math.log(float(len(avg_p)))
                nce_log, nce_lab = info_nce_logits(proj)
                con_loss = F.cross_entropy(nce_log, nce_lab)

                if br in ("full_simgcd", "grad_proj_sem_only", "grad_proj_nuis_only", "swgcd_dual_pow"):
                    loss = 0.35 * (cls_loss + sc_loss) + 0.65 * (cl_loss + 4.0 * memax + con_loss)
                elif br == "bacon_ce_cl_full":
                    loss = cls_loss + 0.35 * sc_loss + 0.65 * con_loss + 1.0 * memax
                elif br == "bacon_sup_only":
                    loss = cls_loss + 0.35 * sc_loss

            if br == "swgcd_dual_pow":
                with torch.no_grad():
                    h0 = pref
                    for blk in ep0_tail:
                        h0 = blk(h0)
                    z0, _ = split_cls_patches(ep0_norm(h0), bb)
                l_srd = spectral_relational_distill_loss(raw_cls.float(), z0.float(), sowf_buf, z_ep0=z0.float(), n_views=2, anchor_alpha=1.0)
                loss = loss + 2.0 * l_srd

            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            step += 1
            if step in (1, 25, 75, 125):
                unorm = float((flat_p(bb) - theta0).norm().item())
                xp, yp = extract_feats(bb, probe_loader)
                m = probe_metrics(xp, yp, K)
                records.append({"branch": br, "step": step, "epoch": step // 25, "update_l2_norm": unorm, **m})
    print(f"[DONE BR] {br}: step125 pur5(O/N)={records[-1]['pur5_old']:.2f}/{records[-1]['pur5_new']:.2f} N2K={records[-1]['nbr5_N2K']:.2f}% norm={records[-1]['update_l2_norm']:.2f}", flush=True)

pd.DataFrame(records).to_csv(OUT_CSV, index=False)
print("[ALL DONE] saved ->", OUT_CSV, flush=True)
"""


@app.function(image=image, gpu="L4", volumes={STORAGE_DIR: storage_volume}, cpu=4.0, memory=16384, timeout=2 * 3600)
def run_matched_n_cub(bb_lr_scale: float) -> str:
    storage_volume.reload()
    os.makedirs(OUT_ROOT, exist_ok=True)
    env = _detect_env()
    # Build balanced matched-N split (imb_ratio=99 tag, exact D_L=635, D_U=1149)
    subprocess.run(["python", "-c", MATCHED_N_BUILD_SCRIPT], cwd=REMOTE_REPO, env=env, check=True)
    tag = "frozen" if bb_lr_scale == 0.0 else "trained"
    rname = f"e2h2_cub_matchedN_bal_{tag}"
    cmd = [
        "python", "-u", "sowf_a6000/train_simgcd_killtest.py",
        "--run_name", rname, "--dataset", "cub", "--imb_ratio", "99",
        "--seed", "0", "--epochs", "50", "--num_workers", "4",
        "--srd_weight", "0.0", "--bb_lr_scale", str(bb_lr_scale),
        "--eval_epochs", "50", "--out_root", OUT_ROOT,
    ]
    print(f"[MATCHED-N] Running {rname}...", flush=True)
    rc = subprocess.run(cmd, cwd=REMOTE_REPO, env=env).returncode
    storage_volume.commit()
    if rc != 0:
        raise RuntimeError(f"{rname} failed rc={rc}")
    return f"DONE: {rname}"


@app.function(image=image, gpu="L4", volumes={STORAGE_DIR: storage_volume}, cpu=4.0, memory=16384, timeout=2 * 3600)
def run_grad_proj_and_bacon_h3() -> str:
    storage_volume.reload()
    os.makedirs(OUT_ROOT, exist_ok=True)
    env = _detect_env()
    env["OUT_CSV"] = f"{OUT_ROOT}/e2_h3_gradproj_and_bacon.csv"
    rc = subprocess.run(["python", "-c", BACON_E2H3_SCRIPT], cwd=REMOTE_REPO, env=env).returncode
    storage_volume.commit()
    if rc != 0:
        raise RuntimeError(f"grad_proj_and_bacon_h3 failed rc={rc}")
    return "DONE: e2_h3_gradproj_and_bacon"


@app.local_entrypoint()
def launch_tam04_reviewer() -> None:
    print("[TAM04 REVIEWER FIXES] Spawning Matched-N CUB (frozen + trained) + GradProj/BaCon E2-H3 in parallel...", flush=True)
    h1 = run_matched_n_cub.spawn(0.0)
    h2 = run_matched_n_cub.spawn(1.0)
    h3 = run_grad_proj_and_bacon_h3.spawn()
    for name, h in [("matchedN_frozen", h1), ("matchedN_trained", h2), ("gradproj_bacon_h3", h3)]:
        print(f"  [FINISHED] {name}: {h.get()}", flush=True)
