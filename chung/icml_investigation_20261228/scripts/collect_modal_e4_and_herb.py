"""Collect completed summary.json files from all 5 Modal profiles (tam04, tam06, tam10, tam11, tam12)
into `results/e4_modal_summary.csv` and generate Figure 3 (`fig3_e4_training_ablation_and_herbarium.png`).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path(r"D:\gcd-hosts\icml_investigation_20261228\results")
FIG = Path(r"D:\gcd-hosts\icml_investigation_20261228\figures")
DL = RES / "modal_pulled"
DL.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SOURCES = [
    ("tam04", "/outputs/icml_e4_20261228"),
    ("tam10", "/outputs/icml_e4_20261228"),
    ("tam11", "/outputs/icml_e4_20261228"),
    ("tam12", "/outputs/icml_e4_20261228"),
    ("tam06", "/outputs/seal_sowf"),
    ("tam06", "/outputs/sowf_modal_v1"),
]


def pull_summaries() -> pd.DataFrame:
    rows: List[Dict] = []
    for prof, rdir in SOURCES:
        env = os.environ.copy()
        env["MODAL_PROFILE"] = prof
        ls = subprocess.run(["modal", "volume", "ls", "bacon-storage", rdir], env=env, capture_output=True, text=True)
        if ls.returncode != 0:
            continue
        for line in (ls.stdout or "").splitlines():
            p = line.strip()
            if not p or p.endswith(".csv") or p.endswith(".json"):
                continue
            rname = Path(p).name
            local_dir = DL / f"{prof}_{rname}"
            local_dir.mkdir(parents=True, exist_ok=True)
            remote_sum = f"{rdir}/{rname}/summary.json"
            dst = local_dir / "summary.json"
            g = subprocess.run(["modal", "volume", "get", "--force", "bacon-storage", remote_sum, str(dst)], env=env, capture_output=True, text=True)
            if g.returncode == 0 and dst.is_file():
                try:
                    data = json.loads(dst.read_text(encoding="utf-8"))
                except Exception:
                    continue
                fm = data.get("final_metrics", data)
                rows.append({
                    "profile": prof,
                    "run_name": data.get("run_name", rname),
                    "host": data.get("host", "BaCon" if "bacon" in rname else ("SEAL" if "seal" in rname else "SimGCD")),
                    "dataset": data.get("dataset", ""),
                    "sowf_mode": data.get("sowf_mode", ""),
                    "srd_weight": data.get("srd_weight", np.nan),
                    "head_te_mac": fm.get("head_te_mac", np.nan),
                    "raw_te_km": fm.get("raw_te_km", np.nan),
                    "raw_te_cw": fm.get("raw_te_cw", np.nan),
                    "plda_te_cw": fm.get("plda_te_cw", np.nan),
                    "hyb50_te_cw": fm.get("hyb50_te_cw", np.nan),
                    "plda_du_cw_mac": fm.get("plda_du_cw_mac", np.nan),
                    "raw_du_cw_mac": fm.get("raw_du_cw_mac", np.nan),
                })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(subset=["profile", "run_name"]).sort_values(["dataset", "host", "run_name"])
    df.to_csv(RES / "e4_modal_summary.csv", index=False)
    print(f"[COLLECT] Pulled {len(df)} completed Modal runs -> e4_modal_summary.csv")
    return df


if __name__ == "__main__":
    df = pull_summaries()
    if len(df):
        print(df[["profile", "run_name", "head_te_mac", "raw_te_km", "plda_te_cw", "plda_du_cw_mac"]].to_string(index=False))
