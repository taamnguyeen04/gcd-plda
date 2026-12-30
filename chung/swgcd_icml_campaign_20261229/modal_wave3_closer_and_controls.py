"""SW-GCD ICML Campaign — Wave-3 Strong Controls (Modal L4):
  1. Stage-C Competitor: CloSeR (Stage-1 Closed-Set Teacher + Stage-2 URD)
     on SimGCD x CUB IR10 (s0-s2) and SimGCD x Aircraft IR10 (s0-s2).
  2. Matched anchor_alpha ablation on SimGCD x CUB IR10 (dual_pow, alpha=0.0 & 0.35, s0-s2).
  3. Complete missing 5 SimGCD x Cars IR10 runs (plain_s2, lr02_s0, dual_pow s0-s2).
Zero leakage, Final Epoch 100, saves config_resolved.json + checkpoints.
Never touches tam01, tam02, tam03, tam05.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List
import modal

APP_NAME = "swgcd-icml-wave3-controls-20261230"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/swgcd_icml_p1_20261230"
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
    env["TORCH_HOME"] = TORCH_CACHE_DIR
    dino_repo = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    dino_weights = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    if os.path.isfile(f"{dino_repo}/hubconf.py"):
        env["SIMGCD_DINO_REPO"] = dino_repo
    if os.path.isfile(dino_weights):
        env["SIMGCD_DINO_WEIGHTS"] = dino_weights
    env["SIMGCD_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    env["SIMGCD_CUB_ROOT"] = f"{DATA_DIR}/cub"
    env["SIMGCD_SCARS_ROOT"] = f"{DATA_DIR}/cars"
    env["SIMGCD_AIRCRAFT_ROOT"] = (
        f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b"
        if os.path.isdir(f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b/data/images")
        else f"{DATA_DIR}/aircraft"
    )
    return env


@app.function(image=image, gpu="L4", volumes={STORAGE_DIR: storage_volume}, cpu=4.0, memory=24576, timeout=14400)
def run_job(spec: Dict[str, object]) -> str:
    env = _detect_env()
    run_dir = Path(OUT_ROOT) / str(spec["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd: List[str] = [
        "python3", "-u", "sowf_a6000/train_simgcd_killtest.py",
        "--dataset", str(spec["dataset"]),
        "--imb_ratio", str(spec["imb_ratio"]),
        "--seed", str(spec["seed"]),
        "--epochs", "100",
        "--batch_size", "128",
        "--num_workers", "4",
        "--grad_from_block", "11",
        "--bb_lr_scale", str(spec.get("bb_lr_scale", 1.0)),
        "--sowf_mode", str(spec.get("sowf_mode", "dual_pow")),
        "--sowf_beta", str(spec.get("sowf_beta", 0.20)),
        "--srd_weight", str(spec["srd_weight"]),
        "--srd_tau_t", "0.10",
        "--srd_tau_s", "0.15",
        "--anchor_alpha", str(spec.get("anchor_alpha", 1.0)),
        "--sowf_refresh", "10",
        "--out_root", OUT_ROOT,
        "--run_name", str(spec["run_name"]),
        "--eval_epochs", "50,100",
        "--save_ckpt",
        "--overwrite",
    ]
    if spec.get("closer_teacher", False):
        cmd.extend(["--closer_teacher", "--closer_epochs", "20"])
    (run_dir / "config_resolved.json").write_text(
        json.dumps({"campaign": APP_NAME, "spec": spec, "command": " ".join(cmd)}, indent=2),
        encoding="utf-8",
    )
    print(f"[W3] Starting {spec['run_name']} ({spec['dataset']} s{spec['seed']} closer={spec.get('closer_teacher',False)} alpha={spec.get('anchor_alpha',1.0)})", flush=True)
    subprocess.run(cmd, cwd=REMOTE_REPO, env=env, check=True)
    storage_volume.commit()
    return f"DONE: {spec['run_name']}"


PACKS: Dict[str, List[Dict[str, object]]] = {
    "closer_cub_and_air": [
        {"run_name": f"w3_cub_simgcd_closer_s{s}", "dataset": "cub", "imb_ratio": 10, "seed": s, "srd_weight": 2.0, "closer_teacher": True}
        for s in (0, 1, 2)
    ] + [
        {"run_name": f"w3_air_simgcd_closer_s{s}", "dataset": "aircraft", "imb_ratio": 10, "seed": s, "srd_weight": 2.0, "closer_teacher": True}
        for s in (0, 1, 2)
    ],
    "cub_alpha_ablation": [
        {"run_name": f"w3_cub_simgcd_dp_a00_s{s}", "dataset": "cub", "imb_ratio": 10, "seed": s, "srd_weight": 2.0, "sowf_mode": "dual_pow", "anchor_alpha": 0.0}
        for s in (0, 1, 2)
    ] + [
        {"run_name": f"w3_cub_simgcd_dp_a035_s{s}", "dataset": "cub", "imb_ratio": 10, "seed": s, "srd_weight": 2.0, "sowf_mode": "dual_pow", "anchor_alpha": 0.35}
        for s in (0, 1, 2)
    ],
    "cars_simgcd_missing5": [
        {"run_name": "w2_cars_simgcd_plain_s2", "dataset": "scars", "imb_ratio": 10, "seed": 2, "srd_weight": 0.0, "bb_lr_scale": 1.0},
        {"run_name": "w2_cars_simgcd_lr02_s0", "dataset": "scars", "imb_ratio": 10, "seed": 0, "srd_weight": 0.0, "bb_lr_scale": 0.2},
    ] + [
        {"run_name": f"w2_cars_simgcd_dual_pow_s{s}", "dataset": "scars", "imb_ratio": 10, "seed": s, "srd_weight": 2.0, "sowf_mode": "dual_pow", "anchor_alpha": 1.0}
        for s in (0, 1, 2)
    ],
}


@app.local_entrypoint()
def launch_pack(pack: str):
    specs = PACKS[pack]
    print(f"[W3] Launching {len(specs)} parallel L4 jobs for pack={pack}", flush=True)
    for r in run_job.map(specs):
        print(" ", r)
