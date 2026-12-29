# Bằng Chứng Điều Tra Thực Nghiệm & Lý Thuyết Chuẩn ICML (`ICML_evidence.md`)

**Cập nhật cuối:** 2026-12-28 10:15 +07:00 *(Phiên bản hoàn chỉnh: Đủ 3-seed Mean ± SD trên cả 2 chế độ + 8 nhánh đối chứng Aircraft [gồm CloSeR, L2-SP, Raw-Cal, Host LR=0.2] + 3 Foundation Backbones [DINOv2 / DINOv1 / CLIP] + Unknown-$K$ Stress Test + 2 Mệnh đề Toán học chính quy).*

---

## 0. Kết Luận Khoa Học Cốt Lõi (Độc Lập Với Phương Pháp & Đã Khóa Xuyên Host / Xuyên Backbone)

> **Cơ chế sai hỏng cốt lõi của LT-GCD trên Foundation Models:**
> Trên miền khớp tốt với pretraining (`Near-Pretrain`, như `ImageNet-100-LT`, `CIFAR-100-LT`), **gradient giám sát có hướng từ các lớp Known (`CE + SupCon`) — cộng hưởng với `Me-Max` — trực tiếp phá vỡ hình học lân cận của các lớp Novel ngay từ bước cập nhật đầu tiên (`step=1`) và trong 10 epoch đầu**, *trước mọi bước gom cụm hay đầu phân loại*, và hiện tượng này **lặp lại nhất quán trên cả 3 backbone khác nhau (`DINOv2-B/14`, `DINOv1-B/16`, `CLIP-B/16`) và 2 host độc lập (`SimGCD`, `BaCon`)**.
>
> - **Bác bỏ giả thuyết "chỉ do bước nhảy / drift ngẫu nhiên" trên cả 3 backbone ([e2_h3_gradient_replay.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e2_h3_gradient_replay.csv), [cross_backbone_e2h3.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/cross_backbone_e2h3.csv)):** Nhiễu ngẫu nhiên có **đúng cùng chuẩn cập nhật L2** với `Full SimGCD` hầu như không phá vỡ Novel `purity@5` (**`-3.5 pp`** DINOv2 `L2=24.1`, **`-0.1 pp`** DINOv1 `L2=23.7`, **`+1.2 pp`** CLIP `L2=26.8`), trong khi `Full SimGCD` kéo sụp mạnh (**`-35.8 pp`** DINOv2, **`-10.8 pp`** DINOv1, **`-31.8 pp`** CLIP) và `Full BaCon` kéo sụp **`-39.5 pp`**. Ngay ở **step 1**, chỉ riêng `Sup-Only` đã kéo tụt Novel `-3.5 pp` (SimGCD) / `-6.6 pp` (BaCon), trong khi `Unsup-Only` (`+0.4 pp`) và `Random-Norm` (`-0.1 pp`) không gây hại.
> - **Bằng chứng không gian con nhiễu dùng chung $\Sigma_W$ xuyên 3 backbone ([e3_pseudo_novel_intervention.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e3_pseudo_novel_intervention.csv), [cross_backbone_e3a.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/cross_backbone_e3a.csv)):** Khi chỉ dùng nhãn lớp Known $D_L$ để tính $\Sigma_W$ và tách phổ $(\Sigma_T, \Sigma_W)$, cắt trực tiếp các chiều $\gamma \le 1$ thắng cắt ngẫu nhiên cùng số chiều trên **21 / 21 lượt chia (100%!)** xuyên **DINOv2 (`9/9`, $Q_4/Q_{12} = 23\times\text{--}31\times$)**, **DINOv1 (`6/6`, $+4.9\text{--}+7.4\,\mathrm{pp}$)** và **CLIP (`6/6`, $+3.2\text{--}+12.2\,\mathrm{pp}$)**, đồng thời khôi phục một nửa chiều bị cắt làm đảo ngược lợi ích.
> - **Bằng chứng lý thuyết chính quy ([ICML_theory_propositions.tex](file:///D:/gcd-hosts/icml_investigation_20261228/ICML_theory_propositions.tex)):** **Mệnh đề 1** chứng minh phương sai nhiễu đẳng hướng chỉ cỡ $\mathcal{O}(r^2/p)$ trong khi gradient Known làm co chuẩn trực giao Novel dưới chuẩn hóa cầu đơn vị; **Mệnh đề 2** chứng minh bộ lọc Wiener $\sqrt{(1 - 1/\gamma_j)_+}$ là ước lượng MMSE tối ưu cho lớp chưa thấy dưới giả thiết nhiễu chung $\Sigma_W^{\text{novel}} \approx \Sigma_W^{\text{known}}$, đồng thời tiên đoán chính xác ranh giới sai số mẫu hữu hạn $\mathcal{O}(\sqrt{d/N_{\text{eff}}})$ ở đuôi ít mẫu.

---

## 1. Bảng Tổng Hợp Toàn Bộ Luận Điểm & Kết Quả (`Claim | Evidence | Effect | Counterexample | Verdict`)

| Claim | File Bằng Chứng | So Sánh Kiểm Soát | Kết Quả Định Lượng Chính | Phản Ví Dụ / Ranh Giới Trung Thực | Kết Luận |
|---|---|---|---|---|---|
| **C1. Lỗi Novel xảy ra ngay ở Representation trước clustering** | `E1` ([e1_decomposition.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e1_decomposition.csv)) | `frozen_lr0` vs `ep10/30/final`, 3 decoder độc lập (`HEAD/KM/AW`) | IN100: Novel `pur@5` `-5.3..-7.7 pp` trong 10ep đầu (Known giữ `89.2→89.7%`); margin `N-vs-N` sụp `3.4×` (`0.447→0.132`); tụt trên **mọi decoder** (`RAW_KM -12.4..-15.6`, `RAW_AW -5.8..-10.5`, `HEAD -12.8..-16.7 pp`) | `Aircraft` (Domain-Shift) đảo chiều: `pur@5` tăng `+28..+32 pp` tới `lr=0.3`, rồi mới tụt lại ở `lr=1.0` | **SUPPORTED** |
| **C2. Gradient có hướng của Known (`CE+SupCon`) + `Me-Max` là nguyên nhân nhân quả xuyên host & xuyên backbone** | `E2-H3` ([e2_h3_gradient_replay.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e2_h3_gradient_replay.csv), [e2_h3_gradproj_and_bacon.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e2_h3_gradproj_and_bacon.csv), [cross_backbone_e2h3.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/cross_backbone_e2h3.csv)) | Khóa init/RNG/batch trên `SimGCD`, `BaCon`, `GradProj`, `SW-GCD` và `random_norm_ctrl` trên **3 backbone** | **DINOv2:** `Random-Norm` (`-3.5 pp`) vs `SimGCD Sup (-29.9)` / `Full (-35.8)` / `BaCon Sup (-35.7)` / `Full (-39.5)`. `grad_proj_sem_only` (0 distillation) cứu `+19.0 pp` @ ep1; `SW-GCD (L2=26.5)` giữ cứu `+21.2 pp` @ ep5. **DINOv1:** `Random-Norm (-0.1)` vs `Full (-10.8)`; **`SW-GCD` cứu trọn `+10.8 pp` (`87.50%`)**. **CLIP:** `Random-Norm (+1.2)` vs `Full (-31.8)` | Trên `CLIP-B/16` ở SGD `lr=0.1` (quá lớn cho `vis.proj`), cả `Full (-31.8)` lẫn `SW-GCD (-35.4)` đều mất ổn định nếu không hạ LR về thang CLIP; `Unsup-Only` cũng giảm nhẹ (`-8.2..-16.8 pp`) | **SUPPORTED (Cross-Host & 3-Backbone)** |
| **C3. Tách nhân quả Khan hiếm mẫu ($N$) vs Độ lệch Đuôi dài** | `E2-H2` ([e4_modal_summary.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e4_modal_summary.csv), `tam04` 6 runs CUB-200) | `Full Bal IR=1 (1495/4499)` vs **`Matched-N Bal (635/1149, 5–7/cls)`** vs `Long-Tail IR=50 (635/1149)` | `Full Bal`: `+12.26 HEAD / +6.59 KM / +1.77 P+CW`. **`Matched-N Bal`**: **`-0.77 / -1.98 / -7.46 pp`**. **`IR=50`**: **`-1.87 / -3.43 / -8.92 pp`**. $\Rightarrow$ ~80–85% cú đảo dấu đến từ **ít mẫu/lớp** (`-7.46 pp`), cộng **`-1.10..-1.46 pp` phạt thuần do lệch phân bố** | Trên `D_U PLDA+CW`, `Matched-N Bal (-8.30)` tụt mạnh hơn `IR=50 (-5.86)` do lớp head nhiều ảnh kéo trung bình `D_U` lên | **SUPPORTED & DECOMPOSED** |
| **C4. $\Sigma_W$ cô lập đúng không gian con nhiễu dùng chung xuyên 3 backbone** | `E3-A/B/C` ([e3_8transform_comparison.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e3_8transform_comparison.csv), [cross_backbone_e3b.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/cross_backbone_e3b.csv)) | 7–8 phép biến đổi đối chứng (`Raw`, `ZCA`, `Shuffled`, `Random-Basis`, `Within`, `Wiener`, `Dual-Pow`) trên **DINOv2 / DINOv1 / CLIP** | Bỏ $\gamma \le 1$ thắng ngẫu nhiên **21/21 split**. `Random-Basis ≈ Raw` (0 gain dù cùng phổ trị riêng). `Dual-Pow` nâng K-Means `C100-IR50` **`+6.2 pp` (DINOv2)**, **`+11.9 pp` (DINOv1)**, **`+18.6 pp` (CLIP)**; nâng `Aircraft` KM **`+24.2 pp` (DINOv2)**, **`+11.8 pp` (DINOv1)**, **`+3.8 pp` (CLIP)** | Ép `D_L` còn `≤5 ảnh/lớp` trên `Aircraft` tụt `-3.75 pp` Novel `pur@5` (khớp đúng Mệnh đề 2) | **SUPPORTED (3 Backbones + Boundary)** |
| **C5. Trong training 100ep thực tế (3-Seed Mean ± SD), `Dual-Pow` thắng toàn diện trên Domain-Shift & nâng mạnh hình học thô trên Near-Pretrain** | `E4` ([e4_modal_summary.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e4_modal_summary.csv), 36 runs Modal L4) | **Aircraft (8 nhánh, core 3 seed + 4 baseline mạnh)** & **CIFAR-100 IR50 (8 nhánh, core 3 seed + 4 control)** | **Aircraft (`n=3`):** `Dual-Pow` **`54.69 ± 0.76 KM / 56.49 ± 1.36 P+CW / 52.25 ± 1.15 DU`** thắng `CloSeR` (`+12.3 / +6.8 / +7.1`), `Host LR=0.2` (`+7.9 / +3.9 / +7.9`), `Raw-Cal` (`+18.2 / +6.5 / +9.6`), `L2-SP` (`+27.3 / +10.2 / +11.3`), `Within-Only` (`+1.4 / +4.0 / +3.4`), `Shuffled` (`+15.7 / +5.6 / +7.0`), `Random-Basis` (`+32.0 / +15.5 / +15.2`). **C100-IR50 (`n=3`):** `Dual-Pow` **`78.34 ± 0.20 KM / 81.18 ± 0.67 P+CW`** vượt `Raw-Cal` (`70.52 ± 0.24`, **`+7.82 pp`**) và `Shuffled` (`64.35 ± 0.50`, **`+13.99 pp`**) **3/3 seed** | **Trung thực:** Trên Near-Pretrain `C100-IR50`, `Host LR=0.2` đạt ngang `KM/P+CW` (`78.82/81.72`, dù `HEAD -3.6 pp`) và post-hoc `PLDA+CW` kéo `Raw-Cal` lên `80.62` (chứng tỏ trên Near-Pretrain lợi ích lớn nhất của training với $\Sigma_W$ là ở raw geometry `+7.8 pp`, còn trên Domain-Shift nó thắng cả sau post-hoc `+3.9..+15.5 pp`!) | **SUPPORTED (3-Seed Confirmed)** |
| **C6. Bền vững khi KHÔNG biết trước số lớp $K$ (`Unknown-K`)** | `E5` ([e5_unknown_k_stress.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e5_unknown_k_stress.csv), 45 dòng, 3 seed) | $\hat{K} \in \{0.8K, 0.9K, K, 1.1K, 1.2K\}$ trên `IN100-LT`, `Aircraft`, `C100-IR50` | **`PLDA+CW` thắng `RAW+KM` trên 13/15 ngân sách** (`+3.53 pp` TB) và **thắng `RAW+CW` 15/15** (`+4.61 pp` TB). Trên `Aircraft`, `PLDA+CW` dẫn `+6.7..+8.5 pp` All & `+4.4..+5.3 pp` NMI (ngay cả ở `0.8K`: `50.24%` > `RAW+KM` ở đúng `1.0K`: `44.99%`!) | Trên `IN100-LT (ep0)`, ở 2 biên cực đoan `0.8K (-0.48 pp)` và `1.2K (-0.34 pp)`, `RAW+KM` nhỉnh hơn `PLDA+CW` rất nhẹ (nhưng `PLDA+CW` vẫn thắng ở `0.9K / 1.0K / 1.1K`) | **SUPPORTED** |
| **C7. Tổng quát hóa sang 683 lớp đuôi dài tự nhiên (`Herbarium-19`)** | `tam06` `ep=30` ([seal_herb_plain_curve.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/seal_herb_plain_curve.csv), [seal_herb_swgcd_curve.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/seal_herb_swgcd_curve.csv)) | `Plain` vs `SW-GCD` trên `SimGCD` & `SEAL` *(4 lượt 100ep của bạn đang chạy trên `tam01/02/03/05`)* | **SimGCD:** `RAW+KM 42.24` → `+PLDA+CW 47.37 (+5.13)` → `+SW-GCD 48.39 (+1.02)`. **SEAL:** `HEAD 42.24 / RAW+KM 43.08` → **`RAW+CW 49.16 (+6.92 trên HEAD!)`** | Trên `SEAL Herbarium-19` (`341` lớp Known ít mẫu), `PLDA+CW (45.75)` thua `RAW+CW (49.16, -3.41 pp)` — khớp đúng tiên đoán lý thuyết của Mệnh đề 2! | **BOUNDARY CONFIRMED** |

---

## 2. Bảng Chi Tiết Kết Quả Training 100-Epoch Có Kiểm Soát (E4 — Modal L4, 36 Runs)

### 2A. FGVC-Aircraft-100 (Domain-Shift, SimGCD 100ep — 8 Nhánh Đối Chứng)

| Cấu hình / Baseline | Số Seed | Test `HEAD` | Test `RAW+KM` | Test `PLDA+CW` | `D_U PLDA+CW` |
|---|---:|---:|---:|---:|---:|
| `Random-Basis` (khớp đúng trị riêng Dual-Pow, trục ngẫu nhiên) | 3 (`s0..s2`) | `32.69 ± 2.30` | `22.71 ± 0.84` | `41.03 ± 1.59` | `37.01 ± 0.25` |
| `L2-SP Feature Anchor` (neo trực tiếp đặc trưng về `ep0`, không $\Sigma_W$) | 1 (`s0`) | `36.98` | `27.39` | `46.29` | `40.92` |
| `Raw-Cal` (chưng cất quan hệ không qua $\Sigma_W$) | 1 (`s0`) | `40.29` | `36.52` | `49.96` | `42.66` |
| `Shuffled-Known` (tráo nhãn `y_lab` trước khi ước lượng $\Sigma_W$) | 3 (`s0..s2`) | `41.47 ± 1.43` | `38.96 ± 1.02` | `50.93 ± 2.04` | `45.25 ± 1.83` |
| **`CloSeR` (ECCV 2026 Closed-Set Teacher + URD)** | 1 (`s0`) | `44.47` | `42.43` | `49.72` | `45.17` |
| `Host LR=0.2` (hạ tốc độ học backbone, không dùng SW-GCD) | 1 (`s0`) | `43.38` | `46.75` | `52.60` | `44.36` |
| `Within-Only` (chỉ $\Sigma_W^{-1/2}$, bỏ phổ $\Sigma_T$) | 3 (`s0..s2`) | `50.51 ± 2.39` | `53.28 ± 2.51` | `52.52 ± 2.77` | `48.89 ± 2.57` |
| **`Dual-Pow (SW-GCD)`** | **3 (`s0..s2`)** | **`52.47 ± 1.65`** | **`54.69 ± 0.76`** | **`56.49 ± 1.36`** | **`52.25 ± 1.15`** |

### 2B. CIFAR-100-LT IR=50 (Near-Pretrain, BaCon-V2 100ep — 3-Seed Confirmed)

| Cấu hình / Control | Số Seed | Test `HEAD` | Test `RAW+KM` | Test `PLDA+CW` | `D_U PLDA+CW` |
|---|---:|---:|---:|---:|---:|
| `Shuffled-Known` | 3 (`s0..s2`) | `72.88 ± 1.30` | `64.35 ± 0.50` | `80.31 ± 0.10` | `71.59 ± 1.54` |
| `Random-Basis` | 1 (`s0`) | `70.89` | `70.54` | `80.89` | `71.90` |
| `Raw-Cal` (không $\Sigma_W$) | 3 (`s0..s2`) | `70.63 ± 1.41` | `70.52 ± 0.24` | `80.62 ± 0.14` | `74.26 ± 1.19` |
| `Total ZCA` (whitening $\Sigma_T$) | 1 (`s0`) | `71.17` | `71.75` | `80.97` | `69.99` |
| `Wiener (β=0)` | 1 (`s0`) | `70.41` | `77.21` | `80.87` | `73.77` |
| `Within-Only` | 3 (`s0..s2`) | `70.04 ± 0.95` | `77.61 ± 0.14` | `80.72 ± 0.17` | `74.00 ± 0.34` |
| `Host LR=0.2*` (đối chứng trung thực Near-Pretrain) | 1 (`s0`) | `67.53` | `78.82` | `81.72` | `73.13` |
| **`Dual-Pow (SW-GCD)`** | **3 (`s0..s2`)** | **`69.94 ± 1.09`** | **`78.34 ± 0.20`** | **`81.18 ± 0.67`** | **`74.13 ± 0.26`** |

---

## 3. Hiệu Chính Claim Cũ & Danh Mục Ranh Giới Thất Bại (100% Trung Thực)

Nguồn đối soát: [reproduction_diff.md](file:///D:/gcd-hosts/icml_investigation_20261228/results/reproduction_diff.md) và [hypothesis_ledger.csv](file:///D:/gcd-hosts/icml_investigation_20261228/hypothesis_ledger.csv).

1. **Hiệu chính mẫu số Fisher 3-chiều:** `F_Kn/0 > F_Nv/0 > F_uF/0` chỉ đúng **`46/69` (66.7%)** trên `step1` (2-chiều `F_Kn > F_Nv`: **`62/69` = 89.9%**; `step3` quỹ đạo epoch: `117/119` = 98.3%). Không tuyên bố "100% mọi checkpoint".
2. **Đảo dấu `sepN`:** Trong sweep LR `IN100-LT`, `Spearman(sepN, Test PLDA+CW) = -1.000` → loại bỏ `sepN` làm thước đo đơn điệu phổ quát, thay bằng `purity@5` + LOO margin.
3. **4 giới hạn thất bại đã công khai định lượng (Hình 5b):** (a) `Host LR=0.2` ngang điểm trên Near-Pretrain `C100-IR50` (nhưng thua mạnh `-7.9 pp KM / -3.9 pp P+CW / -7.9 pp DU` trên Domain-Shift `Aircraft`); (b) ước lượng $\Sigma_W$ suy giảm khi `≤5 ảnh/lớp` (`-3.75 pp` Aircraft, `-3.41 pp` trên `SEAL Herbarium-19`, giải thích chặt bằng Mệnh đề 2); (c) `SelEx-V2 Aircraft` sụp ở `w=2.0` cho cả `No-PLDA` lẫn `SW-GCD`; (d) `CLIP-B/16` mất ổn định dưới SGD `lr=0.1` nếu không đổi sang LR chuẩn CLIP.

---

## 4. Bộ Tài Liệu & 7 Hình Ảnh Chuẩn ICML (300 DPI)
- **Trang xem toàn bộ 7 hình trực quan:** [bo_hinh_icml_truc_quan.md](file:///C:/Users/tam/.gemini/antigravity/brain/913e2f3d-e6e3-4cd2-8c80-416d114fa098/bo_hinh_icml_truc_quan.md)
- **Phần Problem & Motivation (LaTeX):** [ICML_problem_and_motivation.tex](file:///D:/gcd-hosts/icml_investigation_20261228/ICML_problem_and_motivation.tex)
- **Phần 2 Mệnh đề Toán học + Chứng minh (LaTeX):** [ICML_theory_propositions.tex](file:///D:/gcd-hosts/icml_investigation_20261228/ICML_theory_propositions.tex)
- **Thư mục 7 hình gốc 300 DPI (`fig0`–`fig6`):** [figures/](file:///D:/gcd-hosts/icml_investigation_20261228/figures)
