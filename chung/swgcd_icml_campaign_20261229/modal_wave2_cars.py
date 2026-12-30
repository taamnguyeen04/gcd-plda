"""SW-GCD ICML Campaign — Wave-2 Stanford Cars (IR=10) Launcher (Modal L4).
Supports both SEAL (6 runs: plain vs dual_pow, s0-s2) and SimGCD (9 runs: plain, lr02, dual_pow, s0-s2).
Never modifies D:\\gcd-hosts\\Alo_SEAL or a6000_worktree, and never touches tam01, tam02, tam03, tam05.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List
import modal

APP_NAME = "swgcd-icml-wave2-cars-20261230"
SEAL_ROOT = Path(r"D:\gcd-hosts\Alo_SEAL")
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/swgcd_icml_seal_w1_20261230"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

app = modal.App(APP_NAME)
seal_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(
        str(SEAL_ROOT),
        remote_path="/root/alo_seal",
        ignore=["dev_outputs", "build_kaggle_seal", "seal_kaggle_dryrun", "__pycache__", ".git", "venv", ".venv", "outputs"],
    )
)
storage_volume = modal.Volume.from_name("bacon-storage", create_if_missing=True)


def _seal_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["TORCH_HOME"] = TORCH_CACHE_DIR
    env["SIMGCD_DINO_REPO"] = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    env["SIMGCD_DINO_WEIGHTS"] = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    env["SEAL_SCARS_ROOT"] = f"{DATA_DIR}/cars"
    env["SIMGCD_SCARS_ROOT"] = f"{DATA_DIR}/cars"
    return env


@app.function(image=seal_image, gpu="L4", volumes={STORAGE_DIR: storage_volume}, cpu=4.0, memory=24576, timeout=14400)
def run_seal_job(spec: Dict[str, object]) -> str:
    storage_volume.reload()
    run_dir = Path(OUT_ROOT) / str(spec["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    env = _seal_env()
    cmd: List[str] = [
        "python3", "-u", "sowf_a6000/train_seal_sowf.py",
        "--run_name", str(spec["run_name"]),
        "--dataset", "scars",
        "--imb_ratio", "10",
        "--seed", str(spec["seed"]),
        "--epochs", "100",
        "--batch_size", "128",
        "--num_workers", "4",
        "--grad_from_block", "11",
        "--backbone_lr", "0.05",
        "--lr", "0.1",
        "--model_name", "dinov2_vitb14",
        "--srd_weight", str(spec["srd_weight"]),
        "--sowf_mode", "dual_pow",
        "--sowf_beta", "0.20",
        "--sowf_refresh", "10",
        "--anchor_alpha", "0.35",
        "--srd_tau_s", "0.15",
        "--srd_tau_t", "0.10",
        "--val_frac", "0.0",
        "--eval_epochs", "50,100",
        "--out_root", OUT_ROOT,
        "--overwrite",
    ]
    (run_dir / "config_resolved.json").write_text(
        json.dumps({"campaign": APP_NAME, "host": "SEAL", "spec": spec, "command": " ".join(cmd)}, indent=2),
        encoding="utf-8",
    )
    print(f"[SEAL-CARS] Starting {spec['run_name']} (scars IR10 s{spec['seed']} srd={spec['srd_weight']})", flush=True)
    subprocess.run(cmd, cwd="/root/alo_seal", env=env, check=True)
    storage_volume.commit()
    return f"DONE: {spec['run_name']}"


@app.local_entrypoint()
def launch_seal_cars():
    specs = [
        {"run_name": f"w2_cars_seal_plain_s{s}", "seed": s, "srd_weight": 0.0} for s in (0, 1, 2)
    ] + [
        {"run_name": f"w2_cars_seal_dual_pow_s{s}", "seed": s, "srd_weight": 2.0} for s in (0, 1, 2)
    ]
    print(f"[SEAL-CARS] Launching {len(specs)} parallel L4 jobs", flush=True)
    for r in run_seal_job.map(specs):
        print(" ", r)
