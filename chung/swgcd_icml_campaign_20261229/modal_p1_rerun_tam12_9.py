"""Rerun the 9 incomplete BaCon Aircraft IR10 (anchor_alpha=0.0) jobs from tam12
on another enabled Modal account (e.g., tam04) without modifying modal_p1_campaign.py.
Excludes p1_air_bacon_a0_dual_pow_s0 which already completed on tam12.
"""
from __future__ import annotations

import modal
from modal_p1_campaign import APP_NAME, PACKS, app, run_one_job

SKIP = {"p1_air_bacon_a0_dual_pow_s0"}


@app.local_entrypoint()
def launch_missing_tam12():
    specs = [s for s in PACKS["tam12_air_bacon_a0"] if s["run_name"] not in SKIP]
    print(f"[P1-RERUN] Launching {len(specs)} parallel L4 jobs (missing tam12 BaCon Aircraft a0; skipped={sorted(SKIP)})", flush=True)
    results = list(run_one_job.map(specs))
    for r in results:
        print(" ", r)
