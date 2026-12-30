"""Test anchor_alpha=1.0 (pure epoch-0 DINOv2+SOWF anchor) on SEAL (CUB IR10 & Aircraft IR10, 3 seeds each).
Uses dual-volume (reads bacon-storage, writes swgcd-out-20261230) and never touches tam01, tam02, tam03, tam05.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List
import modal

APP_NAME = "swgcd-icml-seal-alpha1-20261230"
SEAL_ROOT = Path(r"D:\gcd-hosts\Alo_SEAL")
STORAGE_DIR = "/bacon-storage"
OUT_MOUNT = "/out-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{OUT_MOUNT}/swgcd_icml_seal_a1_20261230"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(
        str(SEAL_ROOT),
        remote_path="/root/alo_seal",
        ignore=["dev_outputs", "build_kaggle_seal", "seal_kaggle_dryrun", "__pycache__", ".git", "venv", ".venv", "outputs"],
    )
)
data_volume = modal.Volume.from_name("bacon-storage", create_if_missing=False)
out_volume = modal.Volume.from_name("swgcd-out-20261230", create_if_missing=True)


def _env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["TORCH_HOME"] = TORCH_CACHE_DIR
    env["SIMGCD_DINO_REPO"] = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    env["SIMGCD_DINO_WEIGHTS"] = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    env["SEAL_CUB_ROOT"] = f"{DATA_DIR}/cub"
    env["SEAL_AIRCRAFT_ROOT"] = f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b" if os.path.isdir(f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b/data/images") else f"{DATA_DIR}/aircraft"
    env["SIMGCD_CUB_ROOT"] = env["SEAL_CUB_ROOT"]
    env["SIMGCD_AIRCRAFT_ROOT"] = env["SEAL_AIRCRAFT_ROOT"]
    return env


@app.function(
    image=image,
    gpu="L4",
    volumes={STORAGE_DIR: data_volume, OUT_MOUNT: out_volume},
    cpu=4.0,
    memory=24576,
    timeout=14400,
)
def run_job(spec: Dict[str, object]) -> str:
    env = _env()
    run_dir = Path(OUT_ROOT) / str(spec["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd: List[str] = [
        "python3", "-u", "sowf_a6000/train_seal_sowf.py",
        "--run_name", str(spec["run_name"]),
        "--dataset", str(spec["dataset"]),
        "--imb_ratio", "10",
        "--seed", str(spec["seed"]),
        "--epochs", "100",
        "--batch_size", "128",
        "--num_workers", "4",
        "--grad_from_block", "11",
        "--backbone_lr", "0.05",
        "--lr", "0.1",
        "--model_name", "dinov2_vitb14",
        "--srd_weight", "2.0",
        "--sowf_mode", "dual_pow",
        "--sowf_beta", "0.20",
        "--sowf_refresh", "10",
        "--anchor_alpha", "1.0",
        "--srd_tau_s", "0.15",
        "--srd_tau_t", "0.10",
        "--val_frac", "0.0",
        "--eval_epochs", "50,100",
        "--out_root", OUT_ROOT,
        "--overwrite",
    ]
    (run_dir / "config_resolved.json").write_text(
        json.dumps({"campaign": APP_NAME, "host": "SEAL", "out_volume": "swgcd-out-20261230", "spec": spec, "command": " ".join(cmd)}, indent=2),
        encoding="utf-8",
    )
    print(f"[SEAL-A1] Starting {spec['run_name']} ({spec['dataset']} IR10 s{spec['seed']} alpha=1.0)", flush=True)
    subprocess.run(cmd, cwd="/root/alo_seal", env=env, check=True)
    out_volume.commit()
    return f"DONE: {spec['run_name']}"


@app.local_entrypoint()
def launch_seal_a1():
    specs = [
        {"run_name": f"w3_cub_seal_dp_a10_s{s}", "dataset": "cub", "seed": s} for s in (0, 1, 2)
    ] + [
        {"run_name": f"w3_air_seal_dp_a10_s{s}", "dataset": "aircraft", "seed": s} for s in (0, 1, 2)
    ]
    print(f"[SEAL-A1] Launching {len(specs)} parallel L4 jobs -> vol=swgcd-out-20261230", flush=True)
    for r in run_job.map(specs):
        print(" ", r)
