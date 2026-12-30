"""Run CloSeR Cars-only (3 seeds) on intact cars volume, and Aircraft-only (3 seeds) on intact aircraft volume."""
from __future__ import annotations

import modal
from modal_wave4_all import app, run_simgcd_or_bacon


@app.local_entrypoint()
def launch_cars():
    specs = [
        {"run_name": f"w4_cars_simgcd_closer_s{s}", "host": "simgcd", "dataset": "scars", "imb_ratio": 10, "seed": s, "srd_weight": 2.0, "closer_teacher": True}
        for s in (0, 1, 2)
    ]
    print("[W4-CLOSER-CARS] Launching 3 jobs", flush=True)
    for r in run_simgcd_or_bacon.map(specs):
        print(" ", r)


@app.local_entrypoint()
def launch_air():
    specs = [
        {"run_name": f"w4_air_simgcd_closer_s{s}", "host": "simgcd", "dataset": "aircraft", "imb_ratio": 10, "seed": s, "srd_weight": 2.0, "closer_teacher": True}
        for s in (0, 1, 2)
    ]
    print("[W4-CLOSER-AIR] Launching 3 jobs", flush=True)
    for r in run_simgcd_or_bacon.map(specs):
        print(" ", r)
