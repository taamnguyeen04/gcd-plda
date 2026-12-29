"""Package all Adversarial Investigation v2 reports, audited LaTeX, 11-sheet styled Excel workbook,
raw CSV/JSON artifacts, and reproducible scripts into a brand-new standalone folder:
  D:\gcd-hosts\ICML_2026_ADVERSARIAL_V2_TONG_HOP\
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ADV = Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2")
RES = ADV / "results"
PULLED = ADV / "pulled_artifacts"
ART_VI = Path(r"C:\Users\tam\.gemini\antigravity\brain\913e2f3d-e6e3-4cd2-8c80-416d114fa098\adversarial_report_5_questions.md")
OUT = Path(r"D:\gcd-hosts\ICML_2026_ADVERSARIAL_V2_TONG_HOP")

NAVY_FILL = PatternFill("solid", fgColor="1E3A5F")
SUBHDR_FILL = PatternFill("solid", fgColor="DBEAFE")
ZEBRA_FILL = PatternFill("solid", fgColor="F8FAFC")
GREEN_FILL = PatternFill("solid", fgColor="DCFCE7")
YELLOW_FILL = PatternFill("solid", fgColor="FEF3C7")
RED_FILL = PatternFill("solid", fgColor="FEE2E2")

FONT_TITLE = Font(name="Calibri", size=12.5, bold=True, color="FFFFFF")
FONT_SUBHDR = Font(name="Calibri", size=10.5, bold=True, color="1E3A5F")
FONT_BODY = Font(name="Calibri", size=10, color="0F172A")
FONT_GREEN = Font(name="Calibri", size=10, bold=True, color="14532D")
FONT_YELLOW = Font(name="Calibri", size=10, bold=True, color="92400E")
FONT_RED = Font(name="Calibri", size=10, bold=True, color="991B1B")

THIN_BORDER = Border(
    left=Side(style="thin", color="CBD5E1"),
    right=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
    bottom=Side(style="thin", color="CBD5E1"),
)


def _auto_fit(ws, max_w: int = 46, min_w: int = 10) -> None:
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        best = min_w
        for cell in col:
            if cell.value is None:
                continue
            ln = max((len(line) for line in str(cell.value).splitlines()), default=0)
            best = max(best, ln + 3)
        ws.column_dimensions[col_letter].width = min(max_w, best)


def _write_sheet(wb: Workbook, name: str, df: pd.DataFrame, banner: str, verdict_col: Optional[str] = None) -> None:
    ws = wb.create_sheet(title=name[:31])
    nc = max(len(df.columns), 1)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=nc)
    c1 = ws.cell(row=1, column=1, value=banner)
    c1.fill = NAVY_FILL
    c1.font = FONT_TITLE
    c1.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 25

    for ci, col in enumerate(df.columns, start=1):
        ch = ws.cell(row=2, column=ci, value=str(col))
        ch.fill = SUBHDR_FILL
        ch.font = FONT_SUBHDR
        ch.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ch.border = THIN_BORDER
    ws.row_dimensions[2].height = 22

    for ri, (_, r) in enumerate(df.iterrows(), start=3):
        row_fill, row_font = (ZEBRA_FILL if ri % 2 == 1 else PatternFill(fill_type=None)), FONT_BODY
        if verdict_col and verdict_col in df.columns:
            vtxt = str(r[verdict_col]).upper()
            if "REJECTED" in vtxt:
                row_fill, row_font = RED_FILL, FONT_RED
            elif "PARTIAL" in vtxt or "REVISED" in vtxt:
                row_fill, row_font = YELLOW_FILL, FONT_YELLOW
            elif "SUPPORTED" in vtxt:
                row_fill, row_font = GREEN_FILL, FONT_GREEN
        for ci, col in enumerate(df.columns, start=1):
            val = r[col]
            if isinstance(val, (np.floating, float)):
                val = "" if np.isnan(val) else round(float(val), 4)
            elif isinstance(val, (np.integer,)):
                val = int(val)
            cell = ws.cell(row=ri, column=ci, value=val)
            cell.border = THIN_BORDER
            cell.fill = row_fill
            cell.font = row_font
            cell.alignment = Alignment(horizontal="right" if isinstance(val, (int, float)) else "left", vertical="center", wrap_text=True)
            if isinstance(val, float):
                cell.number_format = "0.00"

    ws.freeze_panes = "A3"
    ws.auto_filter.ref = f"A2:{get_column_letter(nc)}{max(2, len(df) + 2)}"
    _auto_fit(ws)


def build_excel(dst_xlsx: Path) -> None:
    wb = Workbook()
    # Remove default blank sheet at end after adding styled sheets
    default_ws = wb.active

    verdict_df = pd.DataFrame([
        {"Critique": "#1. Directional Gradient Replay (A1)", "Verdict": "PARTIALLY SUPPORTED", "Confidence": "High",
         "Key_Evidence": "rand_per_step/layerwise=83.5-83.9% (0 damage); at equal per-step norm culprits are SupCon (60.8-67.1%), Self-Distill (68.1%), CE (69.7%); InfoNCE/Me-Max mild (76.4-78.5%)",
         "Strongest_Counterexample": "Early -35.8 pp SimGCD drop partially recovers by ep15 (72.6%); shuffled_known_ce (69.0-69.8%) & random_targets_ce (59.9-72.9%) also warp Novel"},
        {"Critique": "#2. Official Dual-Branch BaCon (A2)", "Verdict": "SUPPORTED", "Confidence": "High",
         "Key_Evidence": "Real dual-branch BaCon CL collapses -24.0 pp (83.88->59.88%, N2K=32.6%) vs rand_layerwise (83.81%); driven by CL branch (cl_only=59.91%); SW-GCD rescues +18.2 pp (78.10%)",
         "Strongest_Counterexample": "Earlier bacon_ce_cl_full in v1 was a single-head surrogate with accidental memax (relabeled and replaced)"},
        {"Critique": "#3. E3 21/21 & Hard Drop vs Whitening (A3)", "Verdict": "PARTIALLY SUPPORTED", "Confidence": "High",
         "Key_Evidence": "Progressive restore 0->100% degrades Fisher SNR monotonically 18/18 steps; continuous Wiener/Dual-Pow beats Within (+4.0..+6.2 pp); Rand_Eig_Perm crashes -7.4..-10.7 pp",
         "Strongest_Counterexample": "Hard drop gamma<=1 vs within-whitening is REJECTED on pur@5 (only 9/21, +0.064 pp) because gamma<=1 holds only 5.5-13.7% whitened energy"},
        {"Critique": "#4. Component Necessity in Training (A4)", "Verdict": "PARTIALLY SUPPORTED", "Confidence": "High",
         "Key_Evidence": "Necessary: Known labels, Sigma_W^-1/2 (~80-90% of gain), OAS shrinkage, and Sigma_T+Wiener/Dual-Pow on Domain-Shift (Aircraft +3.97 All / +5.51 New P+CW over Within-Only, 3/3 seeds)",
         "Strongest_Counterexample": "Class-balanced W ties/loses to unweighted W offline on IN100/C100; beta=0.2 is empirical heuristic; Cap-Ward ties/loses to AW on balanced Test"},
        {"Critique": "#5. Known vs Novel & N->K vs N->N (A5)", "Verdict": "PARTIALLY SUPPORTED", "Confidence": "High",
         "Key_Evidence": "Domain-Shift (Aircraft, 3s): Dual-Pow rescues BOTH Known & Novel (New +17.8 KM / +15.2 P+CW vs Raw-Cal, cuts N->N -16.6 pp, 37/48 Novel classes up)",
         "Strongest_Counterexample": "Near-Pretrain (C100 IR50, 3s paired): Dual-Pow KM gain is Known-driven (Old +9.4, New +1.5) and trails 3-seed Host LR=0.2 on PLDA+CW All (81.18+/-0.67 vs 81.56+/-0.15) -> REJECTED on Near-Pretrain"},
        {"Critique": "#6. Passive Gradient Projection (A6)", "Verdict": "REJECTED", "Confidence": "High",
         "Key_Evidence": "Norm- and dim-matched (m=192) proj_sem_normmatched (70.99 / 69.27%) underperforms full_simgcd (72.82 / 71.96%) and proj_nuis (72.17 / 72.80%) across both seeds",
         "Strongest_Counterexample": "Old step-25 +19 pp claim was an effective-LR confound (L2=7.44 vs 12.35) — claim completely removed"},
        {"Critique": "#7. Mathematical Propositions (A7)", "Verdict": "REVISED & AUDITED", "Confidence": "High",
         "Key_Evidence": "Corrected Prop. 2 to exact cross-kernel <xi_1, mu_MMSE(xi_2)> = xi_1^T A xi_2 (NOT xi_1^T A^2 xi_2); separated ideal assumptions from empirical heuristics",
         "Strongest_Counterexample": "beta=0.2 and low-shot threshold (5/cls) cannot be derived from asymptotic O(sqrt(d/N_eff))"},
        {"Critique": "#8. Remaining Claims & Prospective Regime (A8)", "Verdict": "PARTIALLY SUPPORTED", "Confidence": "High",
         "Key_Evidence": "Matched-N JSONs verified (New -8.32 KM / -12.93 P+CW); Pets (95.7%) & Flowers102 (99.8%) degrade Novel as predicted; 3-seed Host LR=0.2 finished (81.56+/-0.15 P+CW All, 78.21+/-0.80 KM All); CloSeR relabeled CloSeR-reimpl",
         "Strongest_Counterexample": "Prospective DTD (LOO=81.3%) drops pur5_new -5.0 pp but jumps +14.9 pp PLDA+CW -> binary 80% threshold too brittle (0 UNRESOLVED items left)"},
    ])
    _write_sheet(wb, "0_Verdict_8_Critiques", verdict_df, "ADVERSARIAL INVESTIGATION v2 — EXECUTIVE VERDICT MATRIX (8 CRITIQUES)", verdict_col="Verdict")

    sheets = [
        ("1_A1_GradReplay_13Arms", RES / "a1_rigorous_gradient_replay.csv", "A1: 13-BRANCH NORM-MATCHED GRADIENT REPLAY (2 SEEDS x 15 EPOCHS = 375 STEPS)"),
        ("2_A2_Official_BaCon", RES / "a2_official_bacon_gradient.csv", "A2: OFFICIAL DUAL-BRANCH BACON CAUSAL INTERVENTION (CL & CE BRANCHES, 15 EPOCHS)"),
        ("3_A3_10Way_E3", RES / "a3_10way_e3_intervention.csv", "A3: 10-WAY CONTROLLED E3 INTERVENTION (RAW/CENTER/WITHIN/BINARY/WIENER/DUALPOW/RAND-DIM/RAND-ENERGY/EIG-PERM)"),
        ("4_A3_ProgRestore", RES / "a3_progressive_restoration.csv", "A3: PROGRESSIVE RESTORATION OF gamma<=1 FROM 0% TO 100% (FISHER SNR MONOTONIC 18/18 STEPS)"),
        ("5_A4_9Components", RES / "a4_9component_isolation.csv", "A4: 9-COMPONENT INDEPENDENT ISOLATION (KNOWN LABELS, SIGMA_W, OAS, CLASS-BAL, SIGMA_T, WIENER, DUALPOW, AW vs CW)"),
        ("6_A5_E4_38Runs_OldNew", RES / "a5_e4_36runs_old_new_exact.csv", "A5: ALL 38 MODAL E4 RUNS DECOMPOSED INTO EXACT OLD vs NEW vs uFEW (INCL. 3-SEED PAIRED HOST LR=0.2)"),
        ("7_A5_E4_4Way_PerClass", RES / "a5_e4_4way_and_perclass.csv", "A5: 4-WAY ERROR DECOMPOSITION (K2K/K2N/N2K/N2N), W2R/R2W & PER-CLASS WIN/LOSS ON AIRCRAFT & C100"),
        ("8_A5_E4_Full_MMF", RES / "a5_all_e4_mmf_combined.csv", "A5: COMPLETE MMF TABLE ACROSS ALL SPLITS & METHODS (MODAL + KAGGLE IN100-LT)"),
        ("9_A6_NormDim_Proj", RES / "a6_norm_dim_matched_proj.csv", "A6: NORM-MATCHED & DIM-MATCHED (m=192) GRADIENT PROJECTION (2 SEEDS x 15 EPOCHS — REJECTED!)"),
        ("10_A8_Prospective_Unseen", RES / "a8_prospective_unseen_regimes.csv", "A8: PROSPECTIVE UNSEEN-DATASET REGIME VALIDATION (OxfordIIITPet, Flowers102, DTD)"),
    ]
    for sname, path, banner in sheets:
        if path.is_file():
            _write_sheet(wb, sname, pd.read_csv(path), banner)

    # Sheet 11: Verified Matched-N JSON summary
    mn_rows = []
    for fn in ("tam04_matchedN_bal_frozen_summary.json", "tam04_matchedN_bal_trained_summary.json"):
        p = PULLED / fn
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            fm = d.get("final_metrics", d)
            mn_rows.append({"artifact": fn, "run_name": d.get("run_name", fn), **{k: v for k, v in fm.items() if isinstance(v, (int, float))}})
    if mn_rows:
        _write_sheet(wb, "11_A8_MatchedN_Verified", pd.DataFrame(mn_rows), "A8: VERIFIED RAW JSON ARTIFACTS FOR CUB-200 MATCHED-N CONTROL (tam04)")

    wb.remove(default_ws)
    wb.save(dst_xlsx)
    print(f"[EXCEL OK] Saved {len(wb.sheetnames)}-sheet workbook -> {dst_xlsx}")


def main() -> None:
    for sub in ("01_Bao_cao_Phan_bien", "02_Excel_Tong_hop_Adversarial_v2", "03_Du_lieu_CSV_Goc", "04_Code_Thuc_nghiem_v2"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    # 1. Reports & Audited LaTeX
    for src_f, dst_name in [
        (ADV / "ADVERSARIAL_REPORT_5_QUESTIONS.md", "ADVERSARIAL_REPORT_5_QUESTIONS_EN.md"),
        (ART_VI, "Bao_cao_Phan_bien_5_Cau_hoi_Tieng_Viet.md"),
        (ADV / "competing_hypotheses.md", "competing_hypotheses_Khoa_Truoc_Khi_Chay.md"),
        (ADV / "ICML_theory_propositions_v2_audited.tex", "ICML_theory_propositions_v2_audited.tex"),
    ]:
        if src_f.is_file():
            shutil.copy2(src_f, OUT / "01_Bao_cao_Phan_bien" / dst_name)

    # 2. 12-Sheet Styled Excel Workbook
    build_excel(OUT / "02_Excel_Tong_hop_Adversarial_v2" / "Adversarial_v2_Tong_hop_Toan_bo_So_lieu.xlsx")

    # 3. All Raw CSVs + Verified Matched-N JSONs
    for f in sorted(RES.glob("*.csv")):
        shutil.copy2(f, OUT / "03_Du_lieu_CSV_Goc" / f.name)
    for fn in ("tam04_matchedN_bal_frozen_summary.json", "tam04_matchedN_bal_trained_summary.json"):
        p = PULLED / fn
        if p.is_file():
            shutil.copy2(p, OUT / "03_Du_lieu_CSV_Goc" / fn)

    # 4. All Reproducible v2 Scripts
    for f in sorted(ADV.glob("*.py")):
        shutil.copy2(f, OUT / "04_Code_Thuc_nghiem_v2" / f.name)

    # 5. Root README / Index
    readme = """# Gói Tổng Hợp Điều Tra Phản Biện Vòng 2 (`D:\\gcd-hosts\\ICML_2026_ADVERSARIAL_V2_TONG_HOP\\`)

Thư mục mới này chứa **toàn bộ báo cáo, file Excel 12 sheet, dữ liệu CSV/JSON gốc và code tái lập** của vòng điều tra phản biện (`A1–A8`) theo đúng yêu cầu Mục 1 → 9 của `NCD_GCD (1).docx`.

## Thứ tự mở xem nhanh
1. **Báo cáo 5 câu hỏi chốt (Tiếng Việt):** `01_Bao_cao_Phan_bien\\Bao_cao_Phan_bien_5_Cau_hoi_Tieng_Viet.md`
2. **Báo cáo kỹ thuật 5 câu hỏi (Tiếng Anh, chuẩn nộp/rebuttal):** `01_Bao_cao_Phan_bien\\ADVERSARIAL_REPORT_5_QUESTIONS_EN.md`
3. **File Excel tổng hợp 12 sheet (tô màu xanh/vàng/đỏ theo Verdict):** `02_Excel_Tong_hop_Adversarial_v2\\Adversarial_v2_Tong_hop_Toan_bo_So_lieu.xlsx`
4. **Bản Toán học Mệnh đề 1–2 đã kiểm toán & sửa lỗi đại số:** `01_Bao_cao_Phan_bien\\ICML_theory_propositions_v2_audited.tex`
5. **10 file CSV gốc + 2 file JSON xác thực Matched-N:** `03_Du_lieu_CSV_Goc\\`
6. **Toàn bộ code thực nghiệm vòng phản biện:** `04_Code_Thuc_nghiem_v2\\`
"""
    (OUT / "00_DOC_TRUOC_MUC_LUC.md").write_text(readme, encoding="utf-8")
    print(f"[DONE] Standalone Adversarial v2 package ready -> {OUT}")


if __name__ == "__main__":
    main()
