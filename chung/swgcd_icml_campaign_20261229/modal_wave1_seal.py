"""SW-GCD ICML Campaign — SEAL Wave-1 Launcher (Modal L4).
Cleanly runs 3-seed paired Plain vs SW-GCD (dual_pow, srd=2.0) on SEAL
with dinov2_vitb14 (matching SimGCD & BaCon for fair Table 1 comparison).
Never modifies D:\\gcd-hosts\\Alo_SEAL and never touches tam01, tam02, tam03, tam05.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List
import modal

APP_NAME = "swgcd-icml-seal-w1-20261230"
REPO_ROOT = Path(r"D:\gcd-hosts\Alo_SEAL")
REMOTE_REPO = "/root/alo_seal"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/swgcd_icml_seal_w1_20261230"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(
        str(REPO_ROOT),
        remote_path=REMOTE_REPO,
        ignore=["dev_outputs", "build_kaggle_seal", "seal_kaggle_dryrun", "__pycache__", ".git", "venv", ".venv", "outputs"],
    )
)
storage_volume = modal.Volume.from_name("bacon-storage", create_if_missing=True)


def _base_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["TORCH_HOME"] = TORCH_CACHE_DIR
    env["SIMGCD_DINO_REPO"] = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    env["SIMGCD_DINO_WEIGHTS"] = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    env["SEAL_CUB_ROOT"] = f"{DATA_DIR}/cub"
    env["SEAL_SCARS_ROOT"] = f"{DATA_DIR}/cars"
    env["SEAL_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    env["SEAL_AIRCRAFT_ROOT"] = f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b" if os.path.isdir(f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b/data/images") else f"{DATA_DIR}/aircraft"
    env["SIMGCD_CUB_ROOT"] = env["SEAL_CUB_ROOT"]
    env["SIMGCD_SCARS_ROOT"] = env["SEAL_SCARS_ROOT"]
    env["SIMGCD_CIFAR100_ROOT"] = env["SEAL_CIFAR100_ROOT"]
    env["SIMGCD_AIRCRAFT_ROOT"] = env["SEAL_AIRCRAFT_ROOT"]
    return env


@app.function(image=image, gpu="L4", volumes={STORAGE_DIR: storage_volume}, cpu=4.0, memory=24576, timeout=14400)
def run_job(spec: Dict[str, object]) -> str:
    storage_volume.reload()
    run_dir = Path(OUT_ROOT) / str(spec["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    env = _base_env()

    cmd: List[str] = [
        "python3", "-u", "sowf_a6000/train_seal_sowf.py",
        "--run_name", str(spec["run_name"]),
        "--dataset", str(spec["dataset"]),
        "--imb_ratio", str(spec["imb_ratio"]),
        "--seed", str(spec["seed"]),
        "--epochs", str(spec.get("epochs", 100)),
        "--batch_size", "128",
        "--num_workers", "4",
        "--grad_from_block", "11",
        "--backbone_lr", str(spec.get("backbone_lr", 0.05)),
        "--lr", "0.1",
        "--model_name", "dinov2_vitb14",
        "--srd_weight", str(spec["srd_weight"]),
        "--sowf_mode", str(spec["sowf_mode"]),
        "--sowf_beta", str(spec.get("sowf_beta", 0.20)),
        "--sowf_refresh", "10",
        "--anchor_alpha", str(spec.get("anchor_alpha", 0.35)),
        "--srd_tau_s", "0.15",
        "--srd_tau_t", "0.10",
        "--val_frac", "0.0",
        "--eval_epochs", "50,100",
        "--out_root", OUT_ROOT,
        "--overwrite",
    ]
    cfg = {
        "campaign": "swgcd_icml_seal_w1_20261230",
        "host": "SEAL",
        "spec": spec,
        "command": " ".join(cmd),
    }
    (run_dir / "config_resolved.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[SEAL-W1] Starting {spec['run_name']} ({spec['dataset']} IR{spec['imb_ratio']} s{spec['seed']} srd={spec['srd_weight']} mode={spec['sowf_mode']})", flush=True)
    subprocess.run(cmd, cwd=REMOTE_REPO, env=env, check=True)
    storage_volume.commit()
    return f"DONE: {spec['run_name']}"


PACKS: Dict[str, List[Dict[str, object]]] = {
    "seal_air_ir10": [
        {"run_name": f"w1_air_seal_plain_s{s}", "dataset": "aircraft", "imb_ratio": 10, "seed": s, "sowf_mode": "dual_pow", "srd_weight": 0.0}
        for s in (0, 1, 2)
    ] + [
        {"run_name": f"w1_air_seal_dual_pow_s{s}", "dataset": "aircraft", "imb_ratio": 10, "seed": s, "sowf_mode": "dual_pow", "srd_weight": 2.0, "sowf_beta": 0.20}
        for s in (0, 1, 2)
    ],
    "seal_cub_ir10": [
        {"run_name": f"w1_cub_seal_plain_s{s}", "dataset": "cub", "imb_ratio": 10, "seed": s, "sowf_mode": "dual_pow", "srd_weight": 0.0}
        for s in (0, 1, 2)
    ] + [
        {"run_name": f"w1_cub_seal_dual_pow_s{s}", "dataset": "cub", "imb_ratio": 10, "seed": s, "sowf_mode": "dual_pow", "srd_weight": 2.0, "sowf_beta": 0.20}
        for s in (0, 1, 2)
    ],
}


@app.local_entrypoint()
def launch_pack(pack: str):
    specs = PACKS[pack]
    print(f"[SEAL-W1] Launching {len(specs)} parallel L4 jobs for pack={pack}", flush=True)
    results = list(run_job.map(specs))
    for r in results:
        print(" ", r)
