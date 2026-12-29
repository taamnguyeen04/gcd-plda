"""Build the unified, self-contained ICML 2026 Master Folder:
  D:\gcd-hosts\ICML_2026_TONG_HOP\

Organizes:
  00_DOC_TRUOC_MUC_LUC.md
  01_Bao_cao_va_Cam_nang/
  02_LaTeX_Paper/
  03_Excel_Tong_hop_Ket_qua/
    - ICML_2026_Tong_hop_Toan_bo_Ket_qua.xlsx (11 styled sheets!)
    - So_lieu_Lich_su/ (historical Excel workbooks)
  04_Hinh_anh_300DPI/ (only the 7 final verified figures + offline gallery .md)
  05_Du_lieu_CSV_Goc/
  06_Code_Thuc_nghiem/
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

SRC = Path(r"D:\gcd-hosts\icml_investigation_20261228")
RES = SRC / "results"
FIG = SRC / "figures"
IJCAI_DIR = Path(r"D:\gcd-hosts\Bao_cao_Diem_Yeu_Mo_Hinh_IJCAI")
OUT = Path(r"D:\gcd-hosts\ICML_2026_TONG_HOP")

# Styling palette (clean ICML navy/slate/mint)
NAVY_FILL = PatternFill("solid", fgColor="1E3A5F")
SUBHDR_FILL = PatternFill("solid", fgColor="DBEAFE")
ZEBRA_FILL = PatternFill("solid", fgColor="F8FAFC")
WIN_FILL = PatternFill("solid", fgColor="DCFCE7")
WARN_FILL = PatternFill("solid", fgColor="FEF3C7")

FONT_TITLE = Font(name="Calibri", size=13, bold=True, color="FFFFFF")
FONT_HDR = Font(name="Calibri", size=10.5, bold=True, color="FFFFFF")
FONT_SUBHDR = Font(name="Calibri", size=10.5, bold=True, color="1E3A5F")
FONT_BODY = Font(name="Calibri", size=10, color="0F172A")
FONT_BOLD = Font(name="Calibri", size=10, bold=True, color="0F172A")
FONT_WIN = Font(name="Calibri", size=10, bold=True, color="14532D")

THIN_BORDER = Border(
    left=Side(style="thin", color="CBD5E1"),
    right=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
    bottom=Side(style="thin", color="CBD5E1"),
)


def _auto_fit_columns(ws, max_w: int = 44, min_w: int = 10) -> None:
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        best = min_w
        for cell in col:
            if cell.value is None:
                continue
            s = str(cell.value)
            # Longest line in multi-line text
            ln = max((len(line) for line in s.splitlines()), default=0)
            best = max(best, ln + 3)
        ws.column_dimensions[col_letter].width = min(max_w, best)


def _write_df_sheet(
    wb: Workbook,
    title: str,
    df: pd.DataFrame,
    banner: str,
    highlight_col: Optional[str] = None,
    highlight_substr: Optional[str] = None,
) -> None:
    ws = wb.create_sheet(title=title[:31])
    ncols = max(len(df.columns), 1)
    # Row 1: Title banner
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncols)
    c1 = ws.cell(row=1, column=1, value=banner)
    c1.fill = NAVY_FILL
    c1.font = FONT_TITLE
    c1.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 26

    # Row 2: Column headers
    for ci, col_name in enumerate(df.columns, start=1):
        c = ws.cell(row=2, column=ci, value=str(col_name))
        c.fill = SUBHDR_FILL
        c.font = FONT_SUBHDR
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = THIN_BORDER
    ws.row_dimensions[2].height = 24

    # Data rows
    for ri, (_, row) in enumerate(df.iterrows(), start=3):
        is_win = False
        if highlight_col and highlight_substr and highlight_col in df.columns:
            if highlight_substr.lower() in str(row[highlight_col]).lower():
                is_win = True
        for ci, col_name in enumerate(df.columns, start=1):
            val = row[col_name]
            if isinstance(val, (np.floating, float)):
                if np.isnan(val):
                    val = ""
                else:
                    val = round(float(val), 4)
            elif isinstance(val, (np.integer,)):
                val = int(val)
            cell = ws.cell(row=ri, column=ci, value=val)
            cell.border = THIN_BORDER
            if is_win:
                cell.fill = WIN_FILL
                cell.font = FONT_WIN
            elif ri % 2 == 1:
                cell.fill = ZEBRA_FILL
                cell.font = FONT_BODY
            else:
                cell.font = FONT_BODY
            if isinstance(val, (int, float)):
                cell.alignment = Alignment(horizontal="right", vertical="center")
                if isinstance(val, float):
                    cell.number_format = "0.00"
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    ws.freeze_panes = "A3"
    ws.auto_filter.ref = f"A2:{get_column_letter(ncols)}{max(2, len(df) + 2)}"
    _auto_fit_columns(ws)


def _collect_kaggle_in100() -> List[Dict]:
    rows = []
    for sub_name in ("kaggle_in100_shuffled_known", "kaggle_in100_within_only"):
        d = RES / sub_name
        if not d.is_dir():
            continue
        for sj in d.rglob("summary.json"):
            try:
                data = json.loads(sj.read_text(encoding="utf-8"))
                fm = data.get("final_metrics", data)
                rows.append({
                    "profile": "kaggle_franky",
                    "run_name": data.get("run_name", sj.parent.name),
                    "host": data.get("host", "SimGCD"),
                    "dataset": data.get("dataset", "imagenet_100"),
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
            except Exception:
                pass
    return rows


def build_master_excel(dst_xlsx: Path) -> None:
    wb = Workbook()
    # Remove default sheet after creating Executive Summary
    ws0 = wb.active
    ws0.title = "0_Tom_tat_Chinh"

    e4 = pd.read_csv(RES / "e4_modal_summary.csv")
    k_rows = _collect_kaggle_in100()
    if k_rows:
        e4 = pd.concat([e4, pd.DataFrame(k_rows)], ignore_index=True).drop_duplicates(subset=["run_name"])

    # --- Sheet 0: Executive Summary Tables ---
    def _agg_table(df_src: pd.DataFrame, specs: List[tuple]) -> pd.DataFrame:
        out = []
        for pat, label in specs:
            sub = df_src[df_src["run_name"].str.contains(pat, regex=True)]
            if len(sub) == 0:
                continue
            n = len(sub)
            def _fmt(col):
                vals = sub[col].dropna().values
                if len(vals) == 0:
                    return ""
                if len(vals) == 1:
                    return f"{vals[0]:.2f}"
                return f"{vals.mean():.2f} ± {vals.std(ddof=1):.2f}"
            out.append({
                "Cau hinh / Baseline": label,
                "So Seed": n,
                "Test HEAD (%)": _fmt("head_te_mac"),
                "Test RAW+KM (%)": _fmt("raw_te_km"),
                "Test PLDA+CW (%)": _fmt("plda_te_cw"),
                "D_U PLDA+CW (%)": _fmt("plda_du_cw_mac"),
            })
        return pd.DataFrame(out)

    air_tbl = _agg_table(e4, [
        (r"e4_air.*random_basis", "Random-Basis (same singular spectrum, random axes)"),
        (r"e4_air.*l2sp_feat", "L2-SP Feature Anchor (direct ep0 anchor, no Sigma_W)"),
        (r"e4_air.*raw_cal", "Raw-Cal (relational KD without Sigma_W)"),
        (r"e4_air.*shuffled_known", "Shuffled-Known (permuted y_lab before Sigma_W)"),
        (r"e4_air.*closer", "CloSeR (ECCV 2026 Closed-Set Teacher + URD)"),
        (r"e4_air.*lr02_tuned", "Host LR=0.2 (low backbone LR, no SW-GCD)"),
        (r"e4_air.*within_only", "Within-Only (Sigma_W^-1/2 only, no Sigma_T)"),
        (r"e4_air.*dual_pow", "Dual-Pow (SW-GCD — Full Proposed)"),
    ])
    c100_tbl = _agg_table(e4, [
        (r"e4_c100ir50.*shuffled_known", "Shuffled-Known"),
        (r"e4_c100ir50.*random_basis", "Random-Basis"),
        (r"e4_c100ir50.*raw_cal", "Raw-Cal (no Sigma_W)"),
        (r"e4_c100ir50.*zca_total", "Total ZCA (Sigma_T whitening)"),
        (r"e4_c100ir50.*wiener", "Wiener (beta=0)"),
        (r"e4_c100ir50.*within_only", "Within-Only"),
        (r"e4_c100ir50.*lr02_tuned", "Host LR=0.2* (honest Near-Pretrain control)"),
        (r"e4_c100ir50.*dual_pow", "Dual-Pow (SW-GCD — Full Proposed)"),
    ])
    cub_tbl = pd.DataFrame([
        {"Che do CUB-200 (SimGCD 50ep, cung 200 lop)": "Full Balanced IR=1 (D_L=1495, D_U=4499)", "Frozen HEAD": 63.70, "Trained HEAD": 75.96, "Delta HEAD": +12.26, "Delta RAW+KM": +6.59, "Delta PLDA+CW": +1.77, "Delta DU PLDA+CW": +3.45},
        {"Che do CUB-200 (SimGCD 50ep, cung 200 lop)": "Matched-N Balanced (D_L=635, D_U=1149, 5-7/cls)", "Frozen HEAD": 47.78, "Trained HEAD": 47.01, "Delta HEAD": -0.77, "Delta RAW+KM": -1.98, "Delta PLDA+CW": -7.46, "Delta DU PLDA+CW": -8.30},
        {"Che do CUB-200 (SimGCD 50ep, cung 200 lop)": "Long-Tail IR=50 (D_L=635, D_U=1149)", "Frozen HEAD": 46.03, "Trained HEAD": 44.16, "Delta HEAD": -1.87, "Delta RAW+KM": -3.43, "Delta PLDA+CW": -8.92, "Delta DU PLDA+CW": -5.86},
    ])
    bb_tbl = pd.DataFrame([
        {"Backbone": "DINOv2 ViT-B/14 (Self-Supervised)", "E3-A Drop gamma<=1 vs Rand": "9/9 splits (Q4/Q12 = 23x-31x)", "C100 Raw KM": 71.2, "C100 RandBasis KM": 71.6, "C100 Dual-Pow KM": 77.4, "E2-H3 Rand-Norm (5ep)": "-3.5 pp (L2=24.1)", "E2-H3 Full SimGCD (5ep)": "-35.8 pp", "E2-H3 SW-GCD Rescue": "+21.2 pp"},
        {"Backbone": "DINOv1 ViT-B/16 (Self-Supervised)", "E3-A Drop gamma<=1 vs Rand": "6/6 splits (+4.9..+7.4 pp)", "C100 Raw KM": 52.9, "C100 RandBasis KM": 53.7, "C100 Dual-Pow KM": 64.8, "E2-H3 Rand-Norm (5ep)": "-0.1 pp (L2=23.7)", "E2-H3 Full SimGCD (5ep)": "-10.8 pp", "E2-H3 SW-GCD Rescue": "+10.8 pp"},
        {"Backbone": "CLIP ViT-B/16 (OpenAI Language)", "E3-A Drop gamma<=1 vs Rand": "6/6 splits (+3.2..+12.2 pp)", "C100 Raw KM": 37.2, "C100 RandBasis KM": 39.2, "C100 Dual-Pow KM": 55.8, "E2-H3 Rand-Norm (5ep)": "+1.2 pp (L2=26.8)", "E2-H3 Full SimGCD (5ep)": "-31.8 pp", "E2-H3 SW-GCD Rescue": "Boundary: SGD lr=0.1 too high for vis.proj"},
    ])

    row_ptr = 1
    def _write_block(title_text: str, df_blk: pd.DataFrame, win_substr: Optional[str] = None) -> None:
        nonlocal row_ptr
        nc = max(len(df_blk.columns), 6)
        ws0.merge_cells(start_row=row_ptr, start_column=1, end_row=row_ptr, end_column=nc)
        c = ws0.cell(row=row_ptr, column=1, value=title_text)
        c.fill = NAVY_FILL
        c.font = FONT_TITLE
        c.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        ws0.row_dimensions[row_ptr].height = 24
        row_ptr += 1

        for ci, cn in enumerate(df_blk.columns, start=1):
            ch = ws0.cell(row=row_ptr, column=ci, value=str(cn))
            ch.fill = SUBHDR_FILL
            ch.font = FONT_SUBHDR
            ch.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            ch.border = THIN_BORDER
        ws0.row_dimensions[row_ptr].height = 22
        row_ptr += 1

        for _, r in df_blk.iterrows():
            is_w = bool(win_substr and win_substr.lower() in str(r.iloc[0]).lower())
            for ci, cn in enumerate(df_blk.columns, start=1):
                val = r[cn]
                cell = ws0.cell(row=row_ptr, column=ci, value=val)
                cell.border = THIN_BORDER
                cell.fill = WIN_FILL if is_w else (ZEBRA_FILL if row_ptr % 2 == 1 else PatternFill(fill_type=None))
                cell.font = FONT_WIN if is_w else FONT_BODY
                cell.alignment = Alignment(horizontal="right" if isinstance(val, (int, float)) else "left", vertical="center")
                if isinstance(val, float):
                    cell.number_format = "0.00"
            row_ptr += 1
        row_ptr += 1

    _write_block("BANG 1: FGVC-AIRCRAFT-100 (Domain-Shift, SimGCD 100ep — 3-Seed Mean +- SD + 4 Baselines Manh)", air_tbl, win_substr="Dual-Pow")
    _write_block("BANG 2: CIFAR-100-LT IR=50 (Near-Pretrain, BaCon-V2 100ep — 3-Seed Confirmed)", c100_tbl, win_substr="Dual-Pow")
    _write_block("BANG 3: E2-H2 MATCHED-N CONTROL TREN CUB-200 (Tach Thieu Mau vs Lech Duoi Dai)", cub_tbl, win_substr="Matched-N")
    _write_block("BANG 4: TONG QUAT HOA XUYEN 3 FOUNDATION BACKBONES (DINOv2 / DINOv1 / CLIP — 21/21 Splits!)", bb_tbl, win_substr="DINOv2")
    _auto_fit_columns(ws0, max_w=48)

    # --- Sheets 1..10: All detailed CSVs ---
    _write_df_sheet(wb, "1_Hypothesis_Ledger", pd.read_csv(SRC / "hypothesis_ledger.csv"),
                    "SO CAI 9 GIA THUYET ICML (Claim | Rival | Intervention | Result | Counterexample | Verdict)",
                    highlight_col="verdict", highlight_substr="SUPPORTED")
    _write_df_sheet(wb, "2_E4_Modal_Raw_Runs", e4,
                    f"TOAN BO {len(e4)} LUOT HUAN LUYEN 100-EPOCH CO KIEM SOAT (Modal L4 + Kaggle)",
                    highlight_col="run_name", highlight_substr="dual_pow")
    _write_df_sheet(wb, "3_E1_Decomposition", pd.read_csv(RES / "e1_decomposition.csv"),
                    "E1: PHAN TACH REPRESENTATION VS DECODER (91 dong — HEAD/RAW_KM/RAW_AW/RAW_CW/PLDA_CW)")

    h3_sim = pd.read_csv(RES / "e2_h3_gradient_replay.csv")
    h3_sim["source"] = "SimGCD_RTX4050"
    h3_ext = pd.read_csv(RES / "e2_h3_gradproj_and_bacon.csv")
    h3_ext["source"] = "BaCon_GradProj_Modal"
    h3_all = pd.concat([h3_sim, h3_ext], ignore_index=True)
    _write_df_sheet(wb, "4_E2H3_Gradient_Replay", h3_all,
                    "E2-H3: PHAT LAI GRADIENT KHOA SEED/BATCH (SimGCD + BaCon + GradProj + Random-Norm)",
                    highlight_col="branch", highlight_substr="swgcd")

    _write_df_sheet(wb, "5_E3A_PseudoNovel", pd.read_csv(RES / "e3_pseudo_novel_intervention.csv"),
                    "E3-A: CAN THIEP KHONG GIAN CON SIGMA_W TREN PSEUDO-NOVEL (0 nhan Novel)")
    _write_df_sheet(wb, "6_E3B_8Transforms", pd.read_csv(RES / "e3_8transform_comparison.csv"),
                    "E3-B: SO SANH 8 PHEP BIEN DOI DOI CHUNG (Raw/ZCA/Shuffled/RandomBasis/Within/Wiener/DualPow)",
                    highlight_col="transform", highlight_substr="DualPow")
    _write_df_sheet(wb, "7_E3C_LT_Perturb", pd.read_csv(RES / "e3_lt_perturbation.csv"),
                    "E3-C: NHIEU DUOI DAI TREN W vs T & BIEN GIOI IT MAU (<=5 anh/lop)")

    cb_a = pd.read_csv(RES / "cross_backbone_e3a.csv")
    cb_b = pd.read_csv(RES / "cross_backbone_e3b.csv")
    cb_h = pd.read_csv(RES / "cross_backbone_e2h3.csv")
    _write_df_sheet(wb, "8A_CrossBB_E3A", cb_a, "DA BACKBONE (DINOv1 + CLIP): E3-A Pseudo-Novel Q1..Q4 & Drop gamma<=1 (12/12 wins!)")
    _write_df_sheet(wb, "8B_CrossBB_E3B", cb_b, "DA BACKBONE (DINOv1 + CLIP): E3-B 7 Phep bien doi doi chung",
                    highlight_col="transform", highlight_substr="DualPow")
    _write_df_sheet(wb, "8C_CrossBB_E2H3", cb_h, "DA BACKBONE (DINOv1 + CLIP): E2-H3 Gradient Replay vs Norm-Matched Random")

    _write_df_sheet(wb, "9_E5_Unknown_K", pd.read_csv(RES / "e5_unknown_k_stress.csv"),
                    "E5: UNKNOWN-K STRESS TEST (K_hat tu 0.8K den 1.2K — PLDA+CW thang 13/15 vs RAW+KM, 15/15 vs RAW+CW)",
                    highlight_col="method", highlight_substr="PLDA+CW")

    reg_df = pd.read_csv(IJCAI_DIR / "so_lieu" / "step5_ep0_regime_predictor.csv")
    _write_df_sheet(wb, "10_Regime_Ep0_7Sets", reg_df, "E5: DU DOAN CHE DO O EPOCH 0 TREN 7/7 BO DU LIEU (Khoang trong 33.4 pp, 0 nhan Novel)")

    herb_p = pd.read_csv(RES / "seal_herb_plain_curve.csv")
    herb_p["variant"] = "SEAL_Plain"
    herb_s = pd.read_csv(RES / "seal_herb_swgcd_curve.csv")
    herb_s["variant"] = "SEAL_SWGCD"
    _write_df_sheet(wb, "11_Herbarium19_Curves", pd.concat([herb_p, herb_s], ignore_index=True),
                    "HERBARIUM-19 (683 lop duoi dai tu nhien): Milestone Curves ep=30 (SEAL Plain vs SW-GCD)")

    wb.save(dst_xlsx)
    print(f"[EXCEL OK] Saved 14-sheet workbook -> {dst_xlsx}")


def build_package() -> None:
    dirs = [
        OUT / "01_Bao_cao_va_Cam_nang",
        OUT / "02_LaTeX_Paper",
        OUT / "03_Excel_Tong_hop_Ket_qua" / "So_lieu_Lich_su",
        OUT / "04_Hinh_anh_300DPI",
        OUT / "05_Du_lieu_CSV_Goc",
        OUT / "06_Code_Thuc_nghiem",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Reports & Guides
    for src_f, dst_name in [
        (SRC / "Cam_nang_Giai_thich_Y_tuong_va_Thuc_nghiem_ICML.md", "Cam_nang_Giai_thich_Y_tuong_va_Thuc_nghiem_ICML.md"),
        (SRC / "ICML_evidence.md", "ICML_evidence.md"),
        (SRC / "prereg.md", "prereg_Ke_hoach_Khoa_Truoc_Khi_Chay.md"),
        (SRC / "problem_before_method.md", "problem_before_method_Chan_doan_Doc_lap.md"),
        (SRC / "journal.md", "Bao_cao_Tien_do_Tong_the_ICML.md"),
        (RES / "reproduction_diff.md", "reproduction_diff_Kiem_toan_So_lieu_Cu.md"),
        (IJCAI_DIR / "Bao_cao_chi_tiet_Diem_yeu_mo_hinh_LT_GCD.md", "Bao_cao_Lich_su_Diem_yeu_IJCAI.md"),
    ]:
        if src_f.is_file():
            shutil.copy2(src_f, OUT / "01_Bao_cao_va_Cam_nang" / dst_name)

    # 2. LaTeX Paper files + Overleaf standalone preview wrapper
    for fn in ("ICML_problem_and_motivation.tex", "ICML_theory_propositions.tex"):
        shutil.copy2(SRC / fn, OUT / "02_LaTeX_Paper" / fn)

    main_tex = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\newtheorem{proposition}{Proposition}
\title{When and Why Adaptation Breaks Novel Category Discovery in Long-Tailed GCD — and Spectral Subspace Anchoring}
\author{ICML 2026 Working Draft (Auto-Packaged)}
\date{\today}
\begin{document}
\maketitle
\input{ICML_problem_and_motivation}
\end{document}
"""
    (OUT / "02_LaTeX_Paper" / "main_preview_overleaf.tex").write_text(main_tex, encoding="utf-8")

    # 3. Master Excel Workbook + Historical Excel backups
    build_master_excel(OUT / "03_Excel_Tong_hop_Ket_qua" / "ICML_2026_Tong_hop_Toan_bo_Ket_qua.xlsx")
    for h_xlsx in (
        IJCAI_DIR / "Tong_hop_So_lieu_Diem_Yeu_IJCAI.xlsx",
        IJCAI_DIR / "Thong_ke_ProtoTail_va_Pseudo_N2K_vs_N2N.xlsx",
    ):
        if h_xlsx.is_file():
            shutil.copy2(h_xlsx, OUT / "03_Excel_Tong_hop_Ket_qua" / "So_lieu_Lich_su" / h_xlsx.name)

    # 4. Only the 7 final verified 300-DPI figures + offline relative gallery
    final_figs = [
        "fig0_concept_mechanism_overview.jpg",
        "fig1_e1_host_failure_independent_of_method.png",
        "fig2_e2_causal_gradient_and_matchedN.png",
        "fig3_e3_known_subspace_intervention.png",
        "fig4_e4_training_ablations_multiseed.png",
        "fig5_regime_map_and_failure_boundaries.png",
        "fig6_cross_backbone_and_unknown_k.png",
    ]
    for fn in final_figs:
        shutil.copy2(FIG / fn, OUT / "04_Hinh_anh_300DPI" / fn)

    gallery_md = """# Bộ 7 Hình Chuẩn ICML (300 DPI — Xem Offline Trực Tiếp)

## Hình 0 — Sơ Đồ Cơ Chế Tổng Quan
![Fig 0](./fig0_concept_mechanism_overview.jpg)

## Hình 1 (E1) — Chẩn Đoán Lỗi Độc Lập Hoàn Toàn Với SW-GCD
![Fig 1](./fig1_e1_host_failure_independent_of_method.png)

## Hình 2 (E2) — Can Thiệp Gradient Xuyên Host & Kiểm Soát Matched-N
![Fig 2](./fig2_e2_causal_gradient_and_matchedN.png)

## Hình 3 (E3) — Không Gian Con Nhiễu Σ_W & 7 Phép Biến Đổi Đối Chứng
![Fig 3](./fig3_e3_known_subspace_intervention.png)

## Hình 4 (E4) — Ablation Huấn Luyện 100 Epoch (3-Seed Mean ± SD + 8 Nhánh Aircraft)
![Fig 4](./fig4_e4_training_ablations_multiseed.png)

## Hình 5 (E5) — Dự Đoán Chế Độ Epoch 0 (7/7 Bộ Dữ Liệu) & 4 Ranh Giới Thất Bại Trung Thực
![Fig 5](./fig5_regime_map_and_failure_boundaries.png)

## Hình 6 — Tổng Quát Hóa Xuyên 3 Backbone (DINOv2 / DINOv1 / CLIP) & Unknown-K Stress Test
![Fig 6](./fig6_cross_backbone_and_unknown_k.png)
"""
    (OUT / "04_Hinh_anh_300DPI" / "XEM_7_HINH_OFFLINE.md").write_text(gallery_md, encoding="utf-8")

    # 5. All Raw Verified CSVs
    shutil.copy2(SRC / "hypothesis_ledger.csv", OUT / "05_Du_lieu_CSV_Goc" / "hypothesis_ledger.csv")
    for csv_f in sorted(RES.glob("*.csv")):
        shutil.copy2(csv_f, OUT / "05_Du_lieu_CSV_Goc" / csv_f.name)
    if (IJCAI_DIR / "so_lieu" / "step5_ep0_regime_predictor.csv").is_file():
        shutil.copy2(IJCAI_DIR / "so_lieu" / "step5_ep0_regime_predictor.csv", OUT / "05_Du_lieu_CSV_Goc" / "step5_ep0_regime_predictor.csv")

    # 6. All Reproducible Python Scripts
    for py_f in sorted((SRC / "scripts").glob("*.py")):
        shutil.copy2(py_f, OUT / "06_Code_Thuc_nghiem" / py_f.name)

    print(f"[PACKAGE COMPLETE] -> {OUT}")


if __name__ == "__main__":
    build_package()
