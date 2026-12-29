# Báo Cáo Tiến Độ Tổng Thể & Nhật Ký Thực Nghiệm ICML 2026

**Cập nhật:** 2026-12-28 11:55 +07:00  
**Thư mục gói tổng hợp chính:** `D:\gcd-hosts\ICML_2026_TONG_HOP\`  
**Thư mục làm việc gốc:** `D:\gcd-hosts\icml_investigation_20261228\`

---

## 1. Bảng Tiến Độ Hoàn Thành Theo Từng Hạng Mục

| Hạng mục | Nội dung chính | Nơi chạy | Trạng thái | Tệp kết quả chính |
|---|---|---|---|---|
| **Giai đoạn 0 — Khóa kế hoạch & Kiểm toán cũ** | Khóa `prereg.md`, lập danh mục 238 `.npz`, kiểm toán 11 CSV lịch sử (phát hiện 5 điểm cần hiệu chính) | CPU cục bộ | **100% XONG** | `reproduction_diff.md`, `run_registry.csv` |
| **E1 — Chẩn đoán độc lập SW-GCD** | Phân rã 4 chiều (`K→K, K→N, N→K, N→N`), `pur@5`, `LOO margin`, 5 decoder (`HEAD/KM/AW/CW/PLDA+CW`), 91 dòng | CPU cục bộ | **100% XONG** | `e1_decomposition.csv`, `fig1` |
| **E2-H2 — Kiểm soát Matched-N (`CUB-200`)** | So 3 nhóm khóa cùng 200 lớp: `Full Bal IR=1` vs `Matched-N Bal (635/1149)` vs `Long-Tail IR=50` (6 runs × 50ep) | Modal `tam04` L4 | **100% XONG** | `e4_modal_summary.csv`, `fig2b` |
| **E2-H3 — Can thiệp Gradient nhân quả** | Phát lại khóa init/RNG/batch (`Random-Norm` cùng chuẩn L2 vs `Sup-Only` vs `Unsup` vs `Grad-Proj` vs `Full` vs `SW-GCD`) xuyên `SimGCD` & `BaCon` | RTX 4050 + Modal `tam04` | **100% XONG** | `e2_h3_gradient_replay.csv`, `e2_h3_gradproj_and_bacon.csv`, `fig2a` |
| **E3 — Can thiệp không gian con $\Sigma_W$** | Pseudo-Novel 3-split (cắt $\gamma \le 1$ vs ngẫu nhiên + khôi phục), 8 phép biến đổi, biên giới ít mẫu `≤5 ảnh/lớp` | CPU cục bộ | **100% XONG** | `e3_*.csv`, `fig3` |
| **E4-Aircraft — Domain-Shift 100ep (8 nhánh)** | Đủ **3 seed (`s0, s1, s2`)** cho 4 nhánh lõi (`Random-Basis`, `Shuffled`, `Within-Only`, `Dual-Pow`) + **4 đối chứng mạnh (`CloSeR`, `Host LR=0.2`, `Raw-Cal`, `L2-SP`)** | Modal `tam12` & `tam04` L4 | **100% XONG** | `e4_modal_summary.csv`, `fig4a` |
| **E4-CIFAR100 — Near-Pretrain 100ep (8 nhánh)** | Đủ **3 seed (`s0, s1, s2`)** cho 4 nhánh lõi (`Shuffled`, `Raw-Cal`, `Within-Only`, `Dual-Pow`) + 4 nhánh (`Random-Basis`, `ZCA`, `Wiener`, `Host LR=0.2`) | Modal `tam10` & `tam11` L4 | **100% XONG** | `e4_modal_summary.csv`, `fig4b` |
| **E4-IN100-LT — Near-Pretrain 100ep** | 2 kernel đối chứng (`shuffled_known`: `81.16 KM / 83.54 P+CW / 68.48 DU` vs `within_only`: **`84.38 KM / 88.53 P+CW / 73.64 DU`**, `+5.0 pp` P+CW & `+6.8 pp` uFew!) | Kaggle (`frankyshipwright`) | **100% XONG (đã gộp vào Excel)** | `results/kaggle_in100_*`, Sheet `2_E4_Modal_Raw_Runs` |
| **Đa Backbone (DINOv1 + CLIP OpenAI)** | Lặp lại trọn bộ E3-A/B và E2-H3 trên **DINOv1 ViT-B/16** & **CLIP ViT-B/16** (tổng 21/21 split thắng xuyên 3 backbone!) | Modal `tam06` L4 | **100% XONG** | `cross_backbone_*.csv`, `fig6a–b` |
| **E5 — Unknown-$K$ Stress Test** | Thử lệch $\hat{K} \in [0.8K, 1.2K]$ trên 3 bộ dữ liệu × 3 seed (45 tổ hợp) — `PLDA+CW` thắng `13/15` vs `RAW+KM`, `15/15` vs `RAW+CW` | CPU cục bộ | **100% XONG** | `e5_unknown_k_stress.csv`, `fig6c` |
| **Lý thuyết toán học (2 Mệnh đề + Chứng minh)** | Mệnh đề 1 (bất đối xứng gradient vs nhiễu đẳng hướng $\mathcal{O}(r^2/p)$) & Mệnh đề 2 (MMSE Wiener + biên ít mẫu $\mathcal{O}(\sqrt{d/N_{\text{eff}}})$) | Tài liệu LaTeX | **100% XONG** | `ICML_theory_propositions.tex` |
| **Herbarium-19 (683 lớp, SimGCD & SEAL)** | Đã có mốc `ep=30` trên `tam06` (xác nhận biên giới ít mẫu SEAL + lợi ích `Cap-Ward +6.92 pp`). 4 lượt 100ep của bạn chạy riêng trên `tam01/02/03/05` | Modal `tam06` + `tam01/02/03/05` | **ep=30 XONG; 100ep chờ `tam01..05`** | `seal_herb_*_curve.csv` |
| **Bộ 7 hình 300 DPI + Cẩm nang + Excel + LaTeX** | Xuất 7 hình đã kiểm mắt không chồng chữ, cẩm nang giải thích từ con số 0, Excel 14 sheet có định dạng, gói LaTeX sẵn chạy Overleaf | Cục bộ | **100% XONG** | `ICML_2026_TONG_HOP\` |

---

## 2. Dòng Thời Gian Thực Hiện Chi Tiết (2026-12-28)

- **01:18 +07:00:** Khởi tạo thư mục điều tra độc lập `icml_investigation_20261228\`, khóa `prereg.md` trước khi mở bất kỳ thí nghiệm mới nào.
- **01:36 +07:00:** Hoàn tất kiểm toán 238 file `.npz` và 11 CSV cũ (`reproduction_diff.md`), hoàn tất **E1** (91 dòng, pass 100% kiểm tra bảo toàn `w2r - r2w == ΔAll`).
- **01:40 +07:00:** Hoàn tất **E3** trên CPU (Pseudo-Novel 3-split + 8 transforms + LT perturbation) và khóa `problem_before_method.md` trước khi xem số liệu E4.
- **02:04 +07:00:** Hoàn tất **E2-H3** SimGCD trên RTX 4050 (6 nhánh, 30 dòng; từ thời điểm này giữ laptop mát, không train nặng trên máy).
- **02:15 – 08:55 +07:00:** Hoàn tất Wave-1 Modal (`tam04` CUB E2-H2 + Matched-N + BaCon/GradProj, `tam10/11` C100 `s0` 8 nhánh, `tam12` Aircraft `s0/s1`, `tam06` Herbarium-19 `ep=30`) và xuất bộ 6 hình đầu tiên.
- **09:15 – 10:15 +07:00:** Hoàn tất Wave-2 & Reviewer-Killer Suite:
  - `tam12` Aircraft Seed 2 → chốt **3-seed Mean ± SD** (`Dual-Pow: 54.69 ± 0.76 KM / 56.49 ± 1.36 P+CW / 52.25 ± 1.15 DU`).
  - `tam10/tam11` CIFAR-100 Seed 1 & 2 → chốt **3-seed Mean ± SD** (`Dual-Pow: 78.34 ± 0.20 KM`, `+7.82 pp` trên `Raw-Cal`).
  - `tam04` 4 đối chứng mạnh trên Aircraft (`CloSeR`, `Host LR=0.2`, `Raw-Cal`, `L2-SP`) → `Dual-Pow` thắng toàn diện cả 4.
  - `tam06` Đa Backbone (**DINOv1 ViT-B/16** & **CLIP ViT-B/16**) → thắng **21/21 split** xuyên 3 backbone.
  - CPU **Unknown-$K$ Stress Test** → `PLDA+CW` thắng `13/15` vs `RAW+KM` & `15/15` vs `RAW+CW`.
  - Hoàn thiện **2 Mệnh đề toán học + Chứng minh** (`ICML_theory_propositions.tex`), **Hình 6**, và **Cẩm nang giải thích từ số 0**.
- **11:50 +07:00:** Đóng gói toàn bộ báo cáo, LaTeX, Excel 14 sheet, 7 hình 300 DPI, CSV gốc và script tái lập vào 1 thư mục duy nhất `D:\gcd-hosts\ICML_2026_TONG_HOP\`.
