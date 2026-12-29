"""Wrapper chạy lệnh huấn luyện / chấm điểm và tự động lưu dấu vết từng lượt.

Mỗi lần chạy tạo thư mục:
  runs/<YYYYMMDD_HHMMSS>_<model>_<dataset>_<method>_s<seed>/
    - code.zip   : toàn bộ code (.py, .sh, .yaml, .json) trong repo tại thời điểm chạy (bỏ .git, runs, __pycache__, file lớn)
    - info.json  : lệnh, cấu hình, seed, mã commit git, trạng thái dirty, nơi chạy, đường dẫn checkpoint, mã thoát, thời gian
    - log.txt    : toàn bộ stdout + stderr của lệnh
    - ket_qua/   : thư mục rỗng (hoặc chép --result vào nếu có)
Đồng thời nối thêm một dòng vào runs.csv (kể cả khi lượt chạy bị lỗi). Không bao giờ ghi đè lượt cũ.

Ví dụ:
  python chung/chay_va_luu.py --model bacon --dataset in100 --method mng --seed 0 -- python -c "print('ok')"
"""

import argparse
import csv
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_EXTS = {".py", ".sh", ".yaml", ".yml", ".json", ".toml", ".txt", ".md"}
SKIP_DIRS = {".git", "__pycache__", "runs", ".venv", "venv", "venv-hosts", "node_modules"}
SKIP_EXTS = {".pt", ".pth", ".ckpt", ".npz", ".npy", ".safetensors", ".jpg", ".jpeg", ".png", ".zip", ".tar", ".gz"}
CSV_FIELDS = [
    "run_id",
    "timestamp",
    "model",
    "dataset",
    "method",
    "seed",
    "git_commit",
    "git_dirty",
    "host",
    "command",
    "checkpoint_path",
    "exit_code",
    "duration_sec",
    "status",
    "run_dir",
]


def git_info(repo: Path):
    commit, dirty = "unknown", "unknown"
    try:
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        pass
    try:
        st = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(st)
    except Exception:
        pass
    return commit, dirty


def pack_code(repo: Path, out_zip: Path) -> int:
    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in repo.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(repo)
            if any(part in SKIP_DIRS for part in rel.parts):
                continue
            if p.suffix.lower() in SKIP_EXTS:
                continue
            if p.suffix.lower() in CODE_EXTS and p.stat().st_size <= 5 * 1024 * 1024:
                zf.write(p, rel.as_posix())
                count += 1
    return count


def make_run_dir(runs_root: Path, ts: str, model: str, dataset: str, method: str, seed: str) -> Path:
    base = f"{ts}_{model}_{dataset}_{method}_s{seed}"
    cand = runs_root / base
    idx = 1
    while cand.exists():
        idx += 1
        cand = runs_root / f"{base}_{idx}"
    cand.mkdir(parents=True, exist_ok=False)
    (cand / "ket_qua").mkdir(exist_ok=True)
    return cand


def main():
    ap = argparse.ArgumentParser(description="Chạy lệnh và lưu code.zip, info.json, log.txt, runs.csv")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--seed", default="0")
    ap.add_argument("--config", default="", help="Chuỗi JSON hoặc đường dẫn file cấu hình")
    ap.add_argument("--checkpoint", default="", help="Đường dẫn checkpoint (nếu có)")
    ap.add_argument("--result", default="", help="File/thư mục kết quả cần chép vào ket_qua/")
    ap.add_argument("--host", default=platform.node())
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Lệnh cần chạy (sau dấu --)")
    args = ap.parse_args()

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Cần truyền lệnh chạy sau dấu --")

    now = dt.datetime.now()
    ts = now.strftime("%Y%m%d_%H%M%S")
    runs_root = Path(args.runs_dir)
    runs_root.mkdir(parents=True, exist_ok=True)
    run_dir = make_run_dir(runs_root, ts, args.model, args.dataset, args.method, str(args.seed))
    run_id = run_dir.name

    commit, dirty = git_info(REPO_ROOT)
    code_files = pack_code(REPO_ROOT, run_dir / "code.zip")

    log_path = run_dir / "log.txt"
    t0 = time.time()
    exit_code = 1
    with log_path.open("w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
        exit_code = proc.wait()
    dur = round(time.time() - t0, 3)

    if args.result:
        src = Path(args.result)
        if src.is_file():
            shutil.copy2(src, run_dir / "ket_qua" / src.name)
        elif src.is_dir():
            shutil.copytree(src, run_dir / "ket_qua" / src.name, dirs_exist_ok=True)

    status = "ok" if exit_code == 0 else "error"
    info = {
        "run_id": run_id,
        "timestamp": now.isoformat(timespec="seconds"),
        "model": args.model,
        "dataset": args.dataset,
        "method": args.method,
        "seed": args.seed,
        "config": args.config,
        "command": cmd,
        "git_commit": commit,
        "git_dirty": dirty,
        "host": args.host,
        "cwd": os.getcwd(),
        "checkpoint_path": args.checkpoint,
        "code_zip_files": code_files,
        "exit_code": exit_code,
        "duration_sec": dur,
        "status": status,
    }
    (run_dir / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = runs_root / "runs.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8-sig") as cf:
        w = csv.DictWriter(cf, fieldnames=CSV_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(
            {
                "run_id": run_id,
                "timestamp": info["timestamp"],
                "model": args.model,
                "dataset": args.dataset,
                "method": args.method,
                "seed": args.seed,
                "git_commit": commit,
                "git_dirty": dirty,
                "host": args.host,
                "command": " ".join(cmd),
                "checkpoint_path": args.checkpoint,
                "exit_code": exit_code,
                "duration_sec": dur,
                "status": status,
                "run_dir": str(run_dir),
            }
        )

    print(f"[chay_va_luu] {run_id} -> {status} (exit={exit_code}, {dur}s)")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
