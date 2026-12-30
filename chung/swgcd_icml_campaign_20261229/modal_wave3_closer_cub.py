"""Launch CloSeR Stage-1+2 URD strictly on CUB IR10 (3 seeds) via dual-volume."""
from __future__ import annotations

import modal
from modal_wave3_dualvol import APP_NAME, app, run_job


@app.local_entrypoint()
def launch_closer_cub():
    specs = [
        {"run_name": f"w3_cub_simgcd_closer_s{s}", "dataset": "cub", "imb_ratio": 10, "seed": s, "srd_weight": 2.0, "closer_teacher": True}
        for s in (0, 1, 2)
    ]
    print(f"[W3-CLOSER-CUB] Launching {len(specs)} parallel L4 jobs -> vol=swgcd-out-20261230", flush=True)
    for r in run_job.map(specs):
        print(" ", r)
