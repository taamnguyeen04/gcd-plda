"""SW-GCD ICML Campaign — Overnight Wave-1 Extension Packs (Modal L4).
Never touches tam01, tam02, tam03, tam05, or actively running tam04/tam07.
Reuses exact trainer & patch logic from modal_p1_campaign.py, saving BOTH
checkpoints (last.pt, best_du.pt, best_test.pt) AND config_resolved.json + summary.json.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List
import modal

APP_NAME = "swgcd-icml-wave1-overnight-20261230"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/swgcd_icml_p1_20261230"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

PATCH_SCRIPT = r"""
from pathlib import Path
for fn in ("train_simgcd_killtest.py", "train_bacon_killtest.py"):
    p = Path("/root/simgcd/sowf_a6000") / fn
    s = p.read_text(encoding="utf-8")
    old_c = 'choices=["raw", "wiener", "dual_pow", "eb_sat"]'
    new_c = 'choices=["raw", "wiener", "dual_pow", "eb_sat", "w_nuis", "zca_total"]'
    if old_c in s:
        s = s.replace(old_c, new_c)
        p.write_text(s, encoding="utf-8")
print("[PATCH] Trainers ready for Wave-1 Overnight Campaign.", flush=True)
"""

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


def _detect_data_env() -> Dict[str, str]:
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
    if os.path.isdir(f"{DATA_DIR}/herbarium"):
        env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA_DIR}/herbarium"
    elif os.path.isdir(f"{DATA_DIR}/herbarium19"):
        env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA_DIR}/herbarium19"
    return env


@app.function(image=image, volumes={STORAGE_DIR: storage_volume}, gpu="L4", cpu=4.0, memory=24576, timeout=14400)
def run_one_job(spec: Dict[str, object]) -> str:
    env = _detect_data_env()
    run_dir = Path(OUT_ROOT) / str(spec["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["python3", "-c", PATCH_SCRIPT], check=True, env=env)

    script = "sowf_a6000/train_bacon_killtest.py" if spec["host"] == "bacon" else "sowf_a6000/train_simgcd_killtest.py"
    cmd: List[str] = [
        "python3", "-u", script,
        "--dataset", str(spec["dataset"]),
        "--imb_ratio", str(spec["imb_ratio"]),
        "--seed", str(spec["seed"]),
        "--epochs", str(spec.get("epochs", 100)),
        "--batch_size", "128",
        "--num_workers", "4",
        "--grad_from_block", "11",
        "--bb_lr_scale", str(spec.get("bb_lr_scale", 1.0)),
        "--sowf_mode", str(spec["sowf_mode"]),
        "--sowf_beta", str(spec.get("sowf_beta", 0.20 if spec["sowf_mode"] == "dual_pow" else 0.0)),
        "--srd_weight", str(spec["srd_weight"]),
        "--srd_tau_t", str(spec.get("srd_tau_t", 0.10)),
        "--srd_tau_s", "0.15",
        "--anchor_alpha", str(spec.get("anchor_alpha", 1.0)),
        "--sowf_refresh", str(spec.get("sowf_refresh", 10)),
        "--out_root", OUT_ROOT,
        "--run_name", str(spec["run_name"]),
        "--eval_epochs", "50,100",
        "--save_ckpt",
        "--overwrite",
    ]
    if spec["host"] == "bacon":
        cmd.extend(["--backbone", "dinov2_vitb14"])

    cfg_resolved = {
        "campaign": "swgcd_icml_wave1_overnight_20261230",
        "base_commit_sha": "81d6093e692bd74bc91c627aa96d4d97477af6d9",
        "spec": spec,
        "command": " ".join(cmd),
        "save_checkpoints": True,
        "runtime_patch": "choices expanded with w_nuis, zca_total",
    }
    (run_dir / "config_resolved.json").write_text(json.dumps(cfg_resolved, indent=2), encoding="utf-8")

    print(f"[W1] Starting {spec['run_name']} ({spec['host']} | {spec['dataset']} | s{spec['seed']} | mode={spec['sowf_mode']} | srd={spec['srd_weight']} | alpha={spec.get('anchor_alpha',1.0)})", flush=True)
    subprocess.run(cmd, cwd=REMOTE_REPO, env=env, check=True)
    storage_volume.commit()
    return f"DONE: {spec['run_name']}"


def _job(prefix: str, host: str, dataset: str, ir: int, arm: str, seed: int, **kw) -> Dict[str, object]:
    return {"run_name": f"{prefix}_{arm}_s{seed}", "host": host, "dataset": dataset, "imb_ratio": ir, "seed": seed, **kw}


PACKS: Dict[str, List[Dict[str, object]]] = {
    # Pairs directly with tam07's SimGCD x CIFAR-100 IR50
    "wave1_c100_bacon_a0": [
        _job("p1_c100ir50_bacon_a0", "bacon", "cifar100", 50, "plain", s, sowf_mode="dual_pow", srd_weight=0.0, bb_lr_scale=1.0, anchor_alpha=0.0) for s in (0, 1, 2)
    ] + [
        _job("p1_c100ir50_bacon_a0", "bacon", "cifar100", 50, "lr02", s, sowf_mode="dual_pow", srd_weight=0.0, bb_lr_scale=0.2, anchor_alpha=0.0) for s in (0, 1, 2)
    ] + [
        _job("p1_c100ir50_bacon_a0", "bacon", "cifar100", 50, "dual_pow", s, sowf_mode="dual_pow", sowf_beta=0.2, srd_weight=2.0, bb_lr_scale=1.0, anchor_alpha=0.0) for s in (0, 1, 2)
    ],
    # Full 3-seed SimGCD x CUB IR10
    "wave1_cub_simgcd": [
        _job("p1_cub_simgcd", "simgcd", "cub", 10, "plain", s, sowf_mode="dual_pow", srd_weight=0.0, bb_lr_scale=1.0) for s in (0, 1, 2)
    ] + [
        _job("p1_cub_simgcd", "simgcd", "cub", 10, "lr02", s, sowf_mode="dual_pow", srd_weight=0.0, bb_lr_scale=0.2) for s in (0, 1, 2)
    ] + [
        _job("p1_cub_simgcd", "simgcd", "cub", 10, "dual_pow", s, sowf_mode="dual_pow", sowf_beta=0.2, srd_weight=2.0, bb_lr_scale=1.0) for s in (0, 1, 2)
    ],
    # Completes ALL arms of SimGCD x Aircraft IR10 alongside tam04
    "wave1_air_simgcd_ext": [
        _job("p1_air_simgcd", "simgcd", "aircraft", 10, "dual_pow", s, sowf_mode="dual_pow", sowf_beta=0.2, srd_weight=2.0, bb_lr_scale=1.0) for s in (0, 1, 2)
    ] + [
        _job("p1_air_simgcd", "simgcd", "aircraft", 10, "within_only", s, sowf_mode="w_nuis", srd_weight=2.0, bb_lr_scale=1.0) for s in (0, 1, 2)
    ] + [
        _job("p1_air_simgcd", "simgcd", "aircraft", 10, "zca_total", s, sowf_mode="zca_total", srd_weight=2.0, bb_lr_scale=1.0) for s in (0, 1, 2)
    ],
}


@app.local_entrypoint()
def launch_pack(pack: str):
    specs = PACKS[pack]
    print(f"[W1] Launching {len(specs)} parallel L4 jobs for pack={pack} (checkpoints ON)", flush=True)
    results = list(run_one_job.map(specs))
    for r in results:
        print(" ", r)
