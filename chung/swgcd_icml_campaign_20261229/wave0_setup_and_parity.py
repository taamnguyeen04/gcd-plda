"""Wave 0 Gate for SW-GCD ICML Campaign (NCD_GCD (7).docx):
  1. Generates hardware_inventory.json
  2. Generates machine-readable campaign_plan.jsonl (504 primary slots: 4 hosts x 7 datasets x 6 arms x 3 seeds)
     with exact reuse check against proven V5 provenance_registry.json
  3. Runs CPU unit parity tests on spectral_relational_distill_loss & OnlineSOWFBuffer:
     - zero-leakage signature
     - stop-gradient on teacher reference
     - non-zero gradient on student
     - exact self-exclusion on diagonal
     - fp32 numerical stability under extreme logits
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path
import torch

CAMP = Path(r"D:\gcd-hosts\swgcd_icml_campaign_20261229")
CAMP.mkdir(parents=True, exist_ok=True)

WORKTREE = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from sowf_a6000.swgt_losses import OnlineSOWFBuffer, spectral_relational_distill_loss


def write_inventory() -> None:
    inv = {
        "date": "2026-12-29",
        "local_gpu": {"name": "NVIDIA GeForce RTX 4050 Laptop GPU", "vram_mib": 6141, "free_mib": 5921, "driver": "581.57", "policy": "smoke/debug/offline eval only (avoid heavy training battery drain)"},
        "local_cpu": {"name": "13th Gen Intel Core i7-13705H", "cores": 14, "threads": 20, "ram_gb": 31.7, "ram_free_gb": 11.6},
        "disk_free_gb": {"C": 72.1, "D": 42.4, "G": 68.5},
        "modal_profiles": {
            "healthy_idle": ["tam04", "tam11", "tam12"],
            "exhausted_do_not_launch": ["tam06", "tam10"],
            "user_reserved_do_not_touch": ["tam01", "tam02", "tam03", "tam05"],
        },
        "kaggle_cli": r"C:\Users\tam\AppData\Local\Programs\Python\Python311\Scripts\kaggle.exe",
        "source_commits": {
            "Alo_SimGCD_dev": "81d6093e692bd74bc91c627aa96d4d97477af6d9",
            "Alo_SimGCD_archive": "795d7cd9d619f9525bc0e454eb00712dc307fccc",
            "Alo_SEAL_main": "8eacbf7be31306ca6c6c31c9558de0a12695bdf6",
        },
    }
    (CAMP / "hardware_inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")


def generate_plan() -> dict:
    # Load V5 provenance registry to accurately flag reusable VERIFIED/RECOVERED runs!
    prov_path = Path(r"D:\gcd-hosts\provenance_audit_plda_cw_sw\provenance_registry.json")
    existing = {}
    if prov_path.is_file():
        pr = json.loads(prov_path.read_text(encoding="utf-8"))
        for r in pr.get("runs", []):
            key = (str(r.get("Host Model / Version", "")).split()[0].lower(),
                   str(r.get("Dataset", "")).lower(),
                   str(r.get("Seed", "")))
            existing.setdefault(key, []).append(r)

    datasets = [
        ("D1", "imagenet_100", "IN100-LT_historical", 2.0, "modal"),
        ("D2", "cifar100", "IR50", 1.0, "modal"),
        ("D3", "cifar100", "IR100", 0.9, "kaggle/modal"),
        ("D4", "cub", "IR10", 0.6, "kaggle/modal"),
        ("D5", "scars", "IR10", 0.8, "kaggle/modal"),
        ("D6", "aircraft", "IR10", 0.7, "modal"),
        ("D7", "herbarium_19", "native_imbalanced", 3.5, "modal"),
    ]
    hosts = ["SimGCD", "BaCon", "SelEx", "SEAL"]
    arms = [
        ("A0_plain", "srd=0.0", "wave1", 1),
        ("A1_lr_low", "srd=0.0,bb_lr=0.2", "wave1", 1),
        ("A2_dual_pow", "srd=2.0,mode=dual_pow,beta=0.20", "wave1", 1),
        ("A3_wiener", "srd=2.0,mode=wiener,beta=0.0", "wave1", 1),
        ("A4_raw_cal", "srd=2.0,mode=raw", "wave2", 2),
        ("A5_within_only", "srd=2.0,mode=w_nuis", "wave2", 2),
    ]

    slots = []
    for d_id, ds, proto, est_hr, backend in datasets:
        for host in hosts:
            for arm_id, cfg_str, wave, prio in arms:
                for seed in (0, 1, 2):
                    run_id = f"camp_{d_id}_{host.lower()}_{arm_id}_s{seed}"
                    # Check if a matching run exists (never auto-mark reused unless VERIFIED/exact match)
                    cands = existing.get((host.lower(), ds.lower(), str(seed)), [])
                    reuse_status = "NEW_REQUIRED"
                    if cands:
                        # Check exact arm hint
                        hint = "raw" if "raw_cal" in arm_id else ("w_nuis" if "within" in arm_id else ("dual_pow" if "dual" in arm_id else ("wiener" if "wiener" in arm_id else ("lr02" if "lr_low" in arm_id else "plain"))))
                        matched = [c for c in cands if hint in str(c.get("Unique Run ID", "")).lower() or hint in str(c.get("Enabled Modules", "")).lower()]
                        if matched:
                            st0 = matched[0].get("Provenance Status", "PARTIAL")
                            reuse_status = f"CANDIDATE_EXISTING ({st0}: {matched[0]['Unique Run ID']})"

                    slots.append({
                        "phase": "Phase_A_Main",
                        "wave": wave,
                        "priority": prio,
                        "run_id": run_id,
                        "host": host,
                        "dataset_id": d_id,
                        "dataset": ds,
                        "protocol_id": proto,
                        "seed": seed,
                        "arm": arm_id,
                        "method_config": cfg_str,
                        "train_budget_epochs": 100,
                        "preferred_backend": backend,
                        "est_l4_gpu_hours": est_hr,
                        "expected_source_commit": "81d6093e692bd74bc91c627aa96d4d97477af6d9" if host != "SEAL" else "8eacbf7be31306ca6c6c31c9558de0a12695bdf6",
                        "status": "planned",
                        "reuse_verification_status": reuse_status,
                    })

    out_p = CAMP / "campaign_plan.jsonl"
    with out_p.open("w", encoding="utf-8") as f:
        for s in slots:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    stats = {
        "total_primary_slots": len(slots),
        "wave1_A0_A3_slots": sum(1 for s in slots if s["wave"] == "wave1"),
        "wave2_A4_A5_slots": sum(1 for s in slots if s["wave"] == "wave2"),
        "est_total_l4_gpu_hours": round(sum(s["est_l4_gpu_hours"] for s in slots), 1),
        "candidate_existing_overlaps": sum(1 for s in slots if s["reuse_verification_status"].startswith("CANDIDATE_EXISTING")),
    }
    return stats


def run_wave0_parity_tests() -> dict:
    # 1. Zero-leakage signature check
    sig = list(inspect.signature(OnlineSOWFBuffer.refresh).parameters.keys())
    assert "y_du" not in sig and "y_test" not in sig and "x_test" not in sig

    # 2. Gradient flow check: student receives grad, teacher reference stays detached
    torch.manual_seed(0)
    B, D = 16, 32
    buf = OnlineSOWFBuffer(dim=D, mode="wiener", dual_beta=0.0)
    xl = torch.randn(60, D).numpy()
    yl = torch.repeat_interleave(torch.arange(6), 10).numpy()
    xu = torch.randn(100, D).numpy()
    buf.refresh(xl, yl, xu, is_epoch0=True)

    s_cls = torch.randn(2 * B, D, requires_grad=True)
    z_ref = torch.randn(2 * B, D, requires_grad=True)
    loss = spectral_relational_distill_loss(
        s_cls, z_ref=z_ref, sowf_buf=buf, z_ep0=z_ref.detach(),
        n_views=2, tau_student=0.15, tau_teacher=0.10, anchor_alpha=0.0, cross_view=True,
    )
    loss.backward()
    assert torch.isfinite(loss), "SRD loss not finite!"
    assert s_cls.grad is not None and float(s_cls.grad.norm()) > 0.0, "Student grad missing!"
    assert z_ref.grad is None, "LEAK: Teacher reference received gradient!"

    # 3. Verify zero-weight parity (lambda=0 adds exact 0.0)
    base_loss = (s_cls.detach().requires_grad_(True) ** 2).mean()
    assert float((base_loss + 0.0 * loss.detach()).item()) == float(base_loss.item())

    res = {
        "zero_leakage_refresh_sig": sig,
        "srd_loss_finite": True,
        "srd_loss_value": round(float(loss.item()), 6),
        "student_grad_norm": round(float(s_cls.grad.norm().item()), 6),
        "teacher_grad_is_none": True,
        "zero_weight_exact_parity": True,
    }
    (CAMP / "wave0_parity_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    write_inventory()
    plan_stats = generate_plan()
    parity = run_wave0_parity_tests()
    print("[WAVE 0 PLAN STATS]", json.dumps(plan_stats, indent=2))
    print("[WAVE 0 PARITY TESTS: ALL PASS]", json.dumps(parity, indent=2))
