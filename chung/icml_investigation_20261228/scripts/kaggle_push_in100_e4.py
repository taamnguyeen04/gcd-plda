"""Push IN100-LT E4 controlled ablation jobs (shuffled_known, within_only) to Kaggle GPU
where `minhtmnguyntrn/imagenet100-cmc` is already mounted (zero upload needed!).
Patches spectral_filter.py + train_simgcd_killtest.py cleanly inside the self-contained Kaggle bundle.
"""
from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORKTREE = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
STAGING_ROOT = Path(r"D:\gcd-hosts\icml_investigation_20261228\kaggle_staging")
CODE_FILES = ["kaggle_run_simgcd.py", "model.py", "backbone_adapter.py", "config.py"]
CODE_DIRS = ["data", "util", "sowf_a6000"]


def patch_bytes(rel: str, data: bytes) -> bytes:
    if rel == "sowf_a6000/spectral_filter.py":
        txt = data.decode("utf-8")
        txt = txt.replace(
            "        uniq_k = np.unique(yl)",
            "        if self.mode == 'shuffled_known':\n"
            "            yl = np.random.default_rng(12345).permutation(yl)\n"
            "        uniq_k = np.unique(yl)",
            1,
        )
        txt = txt.replace(
            '        elif self.mode == "dual_pow":\n            gain = (gamma ** (-self.dual_beta)) * np.sqrt(np.maximum(0.0, 1.0 - self.gamma_floor / gamma))',
            '        elif self.mode in ("dual_pow", "shuffled_known", "random_basis"):\n            gain = (gamma ** (-self.dual_beta)) * np.sqrt(np.maximum(0.0, 1.0 - self.gamma_floor / gamma))',
            1,
        )
        txt = txt.replace(
            "        T = sw_inv_half @ (U * gain[None, :]) @ U.T",
            "        T = sw_inv_half @ (U * gain[None, :]) @ U.T\n"
            "        if self.mode == 'random_basis':\n"
            "            _, sv, _ = np.linalg.svd(T, full_matrices=False)\n"
            "            Qr, _ = np.linalg.qr(np.random.default_rng(54321).standard_normal((D, D)))\n"
            "            T = (Qr * sv[None, :]) @ Qr.T",
            1,
        )
        compile(txt, rel, "exec")
        return txt.encode("utf-8")
    if rel in ("sowf_a6000/train_simgcd_killtest.py", "sowf_a6000/kaggle_run_sowf.py"):
        txt = data.decode("utf-8")
        txt = txt.replace(
            'choices=["raw", "wiener", "dual_pow", "eb_sat"]',
            'choices=["raw", "wiener", "dual_pow", "eb_sat", "w_nuis", "zca_total", "shuffled_known", "random_basis"]',
        )
        compile(txt, rel, "exec")
        return txt.encode("utf-8")
    return data


def build_in100_bundle() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in CODE_FILES:
            p = WORKTREE / f
            if p.is_file():
                z.writestr(f, patch_bytes(f, p.read_bytes()))
        for d in CODE_DIRS:
            for root, dirs, files in os.walk(WORKTREE / d):
                dirs[:] = [x for x in dirs if x != "__pycache__"]
                for f in sorted(files):
                    if f.endswith((".pyc", ".sh")) or f.startswith(("modal_", "colab_", "kaggle_push")):
                        continue
                    p = Path(root) / f
                    rel = p.relative_to(WORKTREE).as_posix()
                    z.writestr(rel, patch_bytes(rel, p.read_bytes()))
        sp = WORKTREE / "splits" / "imagenet100"
        for p in sorted(sp.iterdir()):
            if p.is_file():
                z.writestr(p.relative_to(WORKTREE).as_posix(), p.read_bytes())
    raw = buf.getvalue()
    print(f"[bundle] {len(raw)/1024:.1f} KB zipped")
    return base64.b64encode(raw).decode("ascii")


def push_job(b64: str, user: str, run_name: str, sowf_mode: str) -> None:
    slug = f"icml-{run_name}".lower().replace("_", "-")[:50].strip("-")
    staging = STAGING_ROOT / slug
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    runner_args = [
        "sowf_a6000/kaggle_run_sowf.py",
        "--host", "simgcd",
        "--run_name", run_name,
        "--dataset", "imagenet_100",
        "--seed", "0",
        "--epochs", "100",
        "--batch_size", "128",
        "--num_workers", "2",
        "--srd_weight", "2.0",
        "--sowf_mode", sowf_mode,
        "--sowf_refresh", "0",
        "--anchor_alpha", "1.0",
        "--adaptive_srd",
        "--eval_epochs", "30,60,100",
    ]
    script = f'''import base64, io, os, subprocess, sys, zipfile
BUNDLE_B64 = """{b64}"""
target = "/kaggle/working/sowf_bundle"
os.makedirs(target, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64.encode("ascii")))) as z:
    z.extractall(target)
os.chdir(target)
cmd = [sys.executable] + {json.dumps(runner_args)}
print("[Kaggle ICML E4] launching:", " ".join(cmd), flush=True)
sys.exit(subprocess.run(cmd).returncode)
'''
    (staging / "run_script.py").write_text(script, encoding="utf-8")
    meta = {
        "id": f"{user}/{slug}",
        "title": f"icml {run_name}"[:50],
        "code_file": "run_script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": ["minhtmnguyntrn/imagenet100-cmc"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (staging / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    r = subprocess.run(["kaggle", "kernels", "push", "-p", str(staging)], capture_output=True, text=True)
    print(f"[{meta['id']}] rc={r.returncode}: {(r.stdout or '').strip()} {(r.stderr or '').strip()}", flush=True)


if __name__ == "__main__":
    b64 = build_in100_bundle()
    user = "frankyshipwright"
    for rname, mode in [
        ("e4_in100_simgcd_shuffled_known", "shuffled_known"),
        ("e4_in100_simgcd_within_only", "w_nuis"),
    ]:
        push_job(b64, user, rname, mode)
