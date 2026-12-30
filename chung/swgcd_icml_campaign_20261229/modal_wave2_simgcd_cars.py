"""SW-GCD ICML Campaign — Wave-2 SimGCD x Stanford Cars (IR=10) Launcher (Modal L4).
9 runs: plain, lr02, dual_pow x 3 seeds (s0, s1, s2), dinov2_vitb14, 100 epochs.
Never modifies a6000_worktree and never touches tam01, tam02, tam03, tam05.
"""
from __future__ import annotations

import modal
from modal_wave1_overnight import APP_NAME, app, run_one_job

@app.local_entrypoint()
def launch_simgcd_cars():
    def _j(arm: str, s: int, **kw):
        return {
            "run_name": f"w2_cars_simgcd_{arm}_s{s}",
            "host": "simgcd",
            "dataset": "scars",
            "imb_ratio": 10,
            "seed": s,
            **kw,
        }
    specs = (
        [_j("plain", s, sowf_mode="dual_pow", srd_weight=0.0, bb_lr_scale=1.0) for s in (0, 1, 2)]
        + [_j("lr02", s, sowf_mode="dual_pow", srd_weight=0.0, bb_lr_scale=0.2) for s in (0, 1, 2)]
        + [_j("dual_pow", s, sowf_mode="dual_pow", sowf_beta=0.2, srd_weight=2.0, bb_lr_scale=1.0) for s in (0, 1, 2)]
    )
    print(f"[W2-CARS] Launching {len(specs)} parallel L4 jobs (SimGCD x scars IR10)", flush=True)
    for r in run_one_job.map(specs):
        print(" ", r)
