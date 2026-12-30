"""Fixed Herbarium-19 launcher (drops --imb_ratio since Herbarium-19 is naturally long-tailed).
Dual-volume: reads bacon-storage, writes swgcd-out-20261230.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List
import modal

APP_NAME = "swgcd-icml-herb19-w4-20261230"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
STORAGE_DIR = "/bacon-storage"
OUT_MOUNT = "/out-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{OUT_MOUNT}/swgcd_icml_w4_20261230"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(
        str(WORKTREE_ROOT),
        remote_path="/root/simgcd",
        ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"],
    )
)
data_volume = modal.Volume.from_name("bacon-storage", create_if_missing=False)
out_volume = modal.Volume.from_name("swgcd-out-20261230", create_if_missing=True)


@app.function(
    image=image,
    gpu="L4",
    volumes={STORAGE_DIR: data_volume, OUT_MOUNT: out_volume},
    cpu=4.0,
    memory=24576,
    timeout=21600,
)
def run_herb(spec: Dict[str, object]) -> str:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["TORCH_HOME"] = TORCH_CACHE_DIR
    env["SIMGCD_DINO_REPO"] = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    env["SIMGCD_DINO_WEIGHTS"] = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    if os.path.isdir(f"{DATA_DIR}/herbarium/small-train"):
        env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA_DIR}/herbarium"
    elif os.path.isdir(f"{DATA_DIR}/herbarium19/small-train"):
        env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA_DIR}/herbarium19"
    else:
        env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA_DIR}/herbarium" if os.path.isdir(f"{DATA_DIR}/herbarium") else f"{DATA_DIR}/herbarium19"

    run_dir = Path(OUT_ROOT) / str(spec["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd: List[str] = [
        "python3", "-u", "sowf_a6000/train_simgcd_killtest.py",
        "--dataset", "herbarium_19",
        "--seed", str(spec["seed"]),
        "--epochs", "100",
        "--batch_size", "128",
        "--num_workers", "4",
        "--grad_from_block", "11",
        "--bb_lr_scale", str(spec.get("bb_lr_scale", 1.0)),
        "--sowf_mode", "dual_pow",
        "--sowf_beta", "0.20",
        "--srd_weight", str(spec["srd_weight"]),
        "--srd_tau_t", "0.10",
        "--srd_tau_s", "0.15",
        "--anchor_alpha", str(spec.get("anchor_alpha", 0.35)),
        "--sowf_refresh", "10",
        "--out_root", OUT_ROOT,
        "--run_name", str(spec["run_name"]),
        "--eval_epochs", "50,100",
        "--save_ckpt",
        "--overwrite",
    ]
    (run_dir / "config_resolved.json").write_text(
        json.dumps({"campaign": APP_NAME, "out_volume": "swgcd-out-20261230", "spec": spec, "command": " ".join(cmd)}, indent=2),
        encoding="utf-8",
    )
    print(f"[HERB19] Starting {spec['run_name']} root={env['SIMGCD_HERBARIUM_ROOT']}", flush=True)
    subprocess.run(cmd, cwd="/root/simgcd", env=env, check=True)
    out_volume.commit()
    return f"DONE: {spec['run_name']}"


@app.local_entrypoint()
def launch_herb19():
    specs = (
        [{"run_name": f"w4_herb19_simgcd_plain_s{s}", "seed": s, "srd_weight": 0.0, "bb_lr_scale": 1.0} for s in (0, 1, 2)]
        + [{"run_name": f"w4_herb19_simgcd_lr02_s{s}", "seed": s, "srd_weight": 0.0, "bb_lr_scale": 0.2} for s in (0, 1, 2)]
        + [{"run_name": f"w4_herb19_simgcd_dp_a035_s{s}", "seed": s, "srd_weight": 2.0, "anchor_alpha": 0.35} for s in (0, 1, 2)]
    )
    print(f"[HERB19] Launching {len(specs)} parallel L4 jobs", flush=True)
    for r in run_herb.map(specs):
        print(" ", r)
