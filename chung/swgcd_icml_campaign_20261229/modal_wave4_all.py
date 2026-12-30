"""SW-GCD ICML Campaign — Wave-4 Full Expansion (Dual-Volume Modal L4).
Reads bacon-storage, writes fresh swgcd-out-20261230 (zero deletions, zero inode errors).
Covers:
  - w4_seal_c100_ir50     : SEAL x CIFAR-100 IR50 (plain vs dual_pow a=0.35, s0-s2) -> 6 runs
  - w4_bacon_cub_ir10     : BaCon x CUB IR10 (plain, dp a=0.0, dp a=1.0, s0-s2) -> 9 runs
  - w4_closer_air_cars    : CloSeR Stage-C on SimGCD x Aircraft & Cars IR10 (s0-s2) -> 6 runs
  - w4_simgcd_cub_200ep   : Long-horizon 200ep SimGCD x CUB IR10 (plain, lr02, dp a=1.0, s0-s2) -> 9 runs
  - w4_bacon_c100_ir50    : BaCon x CIFAR-100 IR50 (plain, dp a=0.0, dp a=1.0, s0-s2) -> 9 runs
  - w4_simgcd_herb19      : SimGCD x Herbarium-19 (plain, lr02, dp a=0.35, s0-s2) -> 9 runs
  - w4_simgcd_in100_ir50  : SimGCD x ImageNet-100 IR50 (plain, lr02, dp a=1.0, s0-s2) -> 9 runs
  - w4_simgcd_cub_bal     : Balanced GCD SimGCD x CUB IR1 (plain, lr02, dp a=1.0, s0-s2) -> 9 runs
  - w4_simgcd_air_bal     : Balanced GCD SimGCD x Aircraft IR1 (plain, lr02, dp a=0.35, s0-s2) -> 9 runs
Never touches tam01, tam02, tam03, tam05.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List
import modal

APP_NAME = "swgcd-icml-wave4-20261230"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
SEAL_ROOT = Path(r"D:\gcd-hosts\Alo_SEAL")
STORAGE_DIR = "/bacon-storage"
OUT_MOUNT = "/out-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{OUT_MOUNT}/swgcd_icml_w4_20261230"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

app = modal.App(APP_NAME)

simgcd_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(
        str(WORKTREE_ROOT),
        remote_path="/root/simgcd",
        ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"],
    )
)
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
    if os.path.isdir(f"{DATA_DIR}/imagenet100"):
        env["SIMGCD_IMAGENET_ROOT"] = f"{DATA_DIR}/imagenet100"
    elif os.path.isdir(f"{DATA_DIR}/imagenet"):
        env["SIMGCD_IMAGENET_ROOT"] = f"{DATA_DIR}/imagenet"
    if os.path.isdir(f"{DATA_DIR}/herbarium"):
        env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA_DIR}/herbarium"
    elif os.path.isdir(f"{DATA_DIR}/herbarium19"):
        env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA_DIR}/herbarium19"
    # Mirror for SEAL
    for k in ("CUB", "SCARS", "CIFAR100", "AIRCRAFT", "IMAGENET", "HERBARIUM"):
        if f"SIMGCD_{k}_ROOT" in env:
            env[f"SEAL_{k}_ROOT"] = env[f"SIMGCD_{k}_ROOT"]
    return env


@app.function(
    image=simgcd_image,
    gpu="L4",
    volumes={STORAGE_DIR: data_volume, OUT_MOUNT: out_volume},
    cpu=4.0,
    memory=24576,
    timeout=21600,
)
def run_simgcd_or_bacon(spec: Dict[str, object]) -> str:
    env = _env()
    run_dir = Path(OUT_ROOT) / str(spec["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    host = str(spec["host"])
    script = {
        "simgcd": "sowf_a6000/train_simgcd_killtest.py",
        "bacon": "sowf_a6000/train_bacon_killtest.py",
        "selex": "sowf_a6000/train_selex_killtest.py",
    }[host]
    epochs = int(spec.get("epochs", 100))
    eval_ep = "50,100,200" if epochs >= 200 else "50,100"
    cmd: List[str] = [
        "python3", "-u", script,
        "--dataset", str(spec["dataset"]),
        "--imb_ratio", str(spec["imb_ratio"]),
        "--seed", str(spec["seed"]),
        "--epochs", str(epochs),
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
        "--eval_epochs", eval_ep,
        "--save_ckpt",
        "--overwrite",
    ]
    if host == "bacon":
        cmd.extend(["--backbone", "dinov2_vitb14"])
    if spec.get("closer_teacher", False):
        cmd.extend(["--closer_teacher", "--closer_epochs", "20"])
    (run_dir / "config_resolved.json").write_text(
        json.dumps({"campaign": APP_NAME, "out_volume": "swgcd-out-20261230", "spec": spec, "command": " ".join(cmd)}, indent=2),
        encoding="utf-8",
    )
    print(f"[W4] Starting {spec['run_name']} ({host} | {spec['dataset']} IR{spec['imb_ratio']} | ep={epochs} | s{spec['seed']})", flush=True)
    subprocess.run(cmd, cwd="/root/simgcd", env=env, check=True)
    out_volume.commit()
    return f"DONE: {spec['run_name']}"


@app.function(
    image=seal_image,
    gpu="L4",
    volumes={STORAGE_DIR: data_volume, OUT_MOUNT: out_volume},
    cpu=4.0,
    memory=24576,
    timeout=21600,
)
def run_seal(spec: Dict[str, object]) -> str:
    env = _env()
    run_dir = Path(OUT_ROOT) / str(spec["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(spec.get("epochs", 100))
    eval_ep = "50,100,200" if epochs >= 200 else "50,100"
    cmd: List[str] = [
        "python3", "-u", "sowf_a6000/train_seal_sowf.py",
        "--run_name", str(spec["run_name"]),
        "--dataset", str(spec["dataset"]),
        "--imb_ratio", str(spec["imb_ratio"]),
        "--seed", str(spec["seed"]),
        "--epochs", str(epochs),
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
        "--anchor_alpha", str(spec.get("anchor_alpha", 0.35)),
        "--srd_tau_s", "0.15",
        "--srd_tau_t", "0.10",
        "--val_frac", "0.0",
        "--eval_epochs", eval_ep,
        "--out_root", OUT_ROOT,
        "--overwrite",
    ]
    (run_dir / "config_resolved.json").write_text(
        json.dumps({"campaign": APP_NAME, "host": "SEAL", "out_volume": "swgcd-out-20261230", "spec": spec, "command": " ".join(cmd)}, indent=2),
        encoding="utf-8",
    )
    print(f"[W4-SEAL] Starting {spec['run_name']} ({spec['dataset']} IR{spec['imb_ratio']} | ep={epochs} | s{spec['seed']})", flush=True)
    subprocess.run(cmd, cwd="/root/alo_seal", env=env, check=True)
    out_volume.commit()
    return f"DONE: {spec['run_name']}"


def _sb(prefix: str, host: str, dataset: str, ir: int, arm: str, s: int, **kw) -> Dict[str, object]:
    return {"run_name": f"{prefix}_{arm}_s{s}", "host": host, "dataset": dataset, "imb_ratio": ir, "seed": s, **kw}


PACKS: Dict[str, List[Dict[str, object]]] = {
    "w4_seal_c100_ir50": [
        {"run_name": f"w4_c100ir50_seal_plain_s{s}", "dataset": "cifar100", "imb_ratio": 50, "seed": s, "srd_weight": 0.0, "anchor_alpha": 0.35}
        for s in (0, 1, 2)
    ] + [
        {"run_name": f"w4_c100ir50_seal_dp_a035_s{s}", "dataset": "cifar100", "imb_ratio": 50, "seed": s, "srd_weight": 2.0, "anchor_alpha": 0.35}
        for s in (0, 1, 2)
    ],
    "w4_bacon_cub_ir10": (
        [_sb("w4_cub_bacon", "bacon", "cub", 10, "plain", s, srd_weight=0.0, anchor_alpha=0.0) for s in (0, 1, 2)]
        + [_sb("w4_cub_bacon", "bacon", "cub", 10, "dp_a00", s, srd_weight=2.0, anchor_alpha=0.0) for s in (0, 1, 2)]
        + [_sb("w4_cub_bacon", "bacon", "cub", 10, "dp_a10", s, srd_weight=2.0, anchor_alpha=1.0) for s in (0, 1, 2)]
    ),
    "w4_closer_air_cars": (
        [_sb("w4_air_simgcd", "simgcd", "aircraft", 10, "closer", s, srd_weight=2.0, closer_teacher=True) for s in (0, 1, 2)]
        + [_sb("w4_cars_simgcd", "simgcd", "scars", 10, "closer", s, srd_weight=2.0, closer_teacher=True) for s in (0, 1, 2)]
    ),
    "w4_simgcd_cub_200ep": (
        [_sb("w4_cub200e_simgcd", "simgcd", "cub", 10, "plain", s, epochs=200, srd_weight=0.0) for s in (0, 1, 2)]
        + [_sb("w4_cub200e_simgcd", "simgcd", "cub", 10, "lr02", s, epochs=200, srd_weight=0.0, bb_lr_scale=0.2) for s in (0, 1, 2)]
        + [_sb("w4_cub200e_simgcd", "simgcd", "cub", 10, "dp_a10", s, epochs=200, srd_weight=2.0, anchor_alpha=1.0) for s in (0, 1, 2)]
    ),
    "w4_bacon_c100_ir50": (
        [_sb("w4_c100ir50_bacon", "bacon", "cifar100", 50, "plain", s, srd_weight=0.0, anchor_alpha=0.0) for s in (0, 1, 2)]
        + [_sb("w4_c100ir50_bacon", "bacon", "cifar100", 50, "dp_a00", s, srd_weight=2.0, anchor_alpha=0.0) for s in (0, 1, 2)]
        + [_sb("w4_c100ir50_bacon", "bacon", "cifar100", 50, "dp_a10", s, srd_weight=2.0, anchor_alpha=1.0) for s in (0, 1, 2)]
    ),
    "w4_simgcd_cub_bal": (
        [_sb("w4_cub_bal_simgcd", "simgcd", "cub", 1, "plain", s, srd_weight=0.0) for s in (0, 1, 2)]
        + [_sb("w4_cub_bal_simgcd", "simgcd", "cub", 1, "lr02", s, srd_weight=0.0, bb_lr_scale=0.2) for s in (0, 1, 2)]
        + [_sb("w4_cub_bal_simgcd", "simgcd", "cub", 1, "dp_a10", s, srd_weight=2.0, anchor_alpha=1.0) for s in (0, 1, 2)]
    ),
    "w4_simgcd_herb19": (
        [_sb("w4_herb19_simgcd", "simgcd", "herbarium_19", 1, "plain", s, srd_weight=0.0) for s in (0, 1, 2)]
        + [_sb("w4_herb19_simgcd", "simgcd", "herbarium_19", 1, "lr02", s, srd_weight=0.0, bb_lr_scale=0.2) for s in (0, 1, 2)]
        + [_sb("w4_herb19_simgcd", "simgcd", "herbarium_19", 1, "dp_a035", s, srd_weight=2.0, anchor_alpha=0.35) for s in (0, 1, 2)]
    ),
}


@app.local_entrypoint()
def launch_pack(pack: str):
    specs = PACKS[pack]
    print(f"[W4] Launching {len(specs)} parallel L4 jobs for pack={pack} -> vol=swgcd-out-20261230", flush=True)
    fn = run_seal if pack == "w4_seal_c100_ir50" else run_simgcd_or_bacon
    for r in fn.map(specs):
        print(" ", r)
