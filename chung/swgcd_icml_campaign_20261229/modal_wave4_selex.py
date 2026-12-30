"""SW-GCD ICML Campaign — Wave-4 Host #4: SelEx (--official_selex) (Dual-Volume Modal L4).
Uses exact official SelEx settings (euclidean -cdist, 65536-d DINOHead, per-dataset
smoothing/temp/grad_from_block/epochs). Reads bacon-storage, writes swgcd-out-20261230.
Never touches tam01, tam02, tam03, tam05.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List
import modal

APP_NAME = "swgcd-icml-selex-w4-20261230"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
STORAGE_DIR = "/bacon-storage"
OUT_MOUNT = "/out-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{OUT_MOUNT}/swgcd_icml_selex_w4_20261230"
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


def _env() -> Dict[str, str]:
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


@app.function(
    image=image,
    gpu="L4",
    volumes={STORAGE_DIR: data_volume, OUT_MOUNT: out_volume},
    cpu=4.0,
    memory=24576,
    timeout=14400,
)
def run_selex(spec: Dict[str, object]) -> str:
    env = _env()
    run_dir = Path(OUT_ROOT) / str(spec["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    ep = int(spec["epochs"])
    eval_ep = f"{ep // 2},{ep}"
    cmd: List[str] = [
        "python3", "-u", "sowf_a6000/train_selex_killtest.py",
        "--run_name", str(spec["run_name"]),
        "--dataset", str(spec["dataset"]),
        "--imb_ratio", str(spec["imb_ratio"]),
        "--seed", str(spec["seed"]),
        "--official_selex",
        "--srd_weight", str(spec["srd_weight"]),
        "--sowf_mode", "dual_pow",
        "--sowf_beta", "0.20",
        "--sowf_refresh", "10",
        "--anchor_alpha", str(spec["anchor_alpha"]),
        "--eval_epochs", eval_ep,
        "--save_ckpt",
        "--out_root", OUT_ROOT,
        "--overwrite",
    ]
    (run_dir / "config_resolved.json").write_text(
        json.dumps({"campaign": APP_NAME, "host": "SelEx", "out_volume": "swgcd-out-20261230", "spec": spec, "command": " ".join(cmd)}, indent=2),
        encoding="utf-8",
    )
    print(f"[W4-SELEX] Starting {spec['run_name']} ({spec['dataset']} IR{spec['imb_ratio']} s{spec['seed']} srd={spec['srd_weight']} a={spec['anchor_alpha']})", flush=True)
    subprocess.run(cmd, cwd="/root/simgcd", env=env, check=True)
    out_volume.commit()
    return f"DONE: {spec['run_name']}"


PACKS: Dict[str, List[Dict[str, object]]] = {
    "selex_cub_and_air": (
        [{"run_name": f"w4_cub_selex_plain_s{s}", "dataset": "cub", "imb_ratio": 10, "seed": s, "epochs": 50, "srd_weight": 0.0, "anchor_alpha": 1.0} for s in (0, 1, 2)]
        + [{"run_name": f"w4_cub_selex_dp_a10_s{s}", "dataset": "cub", "imb_ratio": 10, "seed": s, "epochs": 50, "srd_weight": 2.0, "anchor_alpha": 1.0} for s in (0, 1, 2)]
        + [{"run_name": f"w4_air_selex_plain_s{s}", "dataset": "aircraft", "imb_ratio": 10, "seed": s, "epochs": 50, "srd_weight": 0.0, "anchor_alpha": 0.35} for s in (0, 1, 2)]
        + [{"run_name": f"w4_air_selex_dp_a035_s{s}", "dataset": "aircraft", "imb_ratio": 10, "seed": s, "epochs": 50, "srd_weight": 2.0, "anchor_alpha": 0.35} for s in (0, 1, 2)]
    ),
    "selex_c100_ir50": (
        [{"run_name": f"w4_c100ir50_selex_plain_s{s}", "dataset": "cifar100", "imb_ratio": 50, "seed": s, "epochs": 20, "srd_weight": 0.0, "anchor_alpha": 1.0} for s in (0, 1, 2)]
        + [{"run_name": f"w4_c100ir50_selex_dp_a10_s{s}", "dataset": "cifar100", "imb_ratio": 50, "seed": s, "epochs": 20, "srd_weight": 2.0, "anchor_alpha": 1.0} for s in (0, 1, 2)]
    ),
}


@app.local_entrypoint()
def launch_pack(pack: str):
    specs = PACKS[pack]
    print(f"[W4-SELEX] Launching {len(specs)} parallel L4 jobs for pack={pack}", flush=True)
    for r in run_selex.map(specs):
        print(" ", r)
