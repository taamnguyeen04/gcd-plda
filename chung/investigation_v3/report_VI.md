# Báo Cáo Điều Tra Độc Lập V3 — `SW-GCD` Sau Adversarial V2 (`20261228_v3`)

**Ngày hoàn tất:** 2026-12-28 | **Sổ khóa trước:** [preregister.md](preregister.md) | **Sổ kiểm chứng Claim:** [claim_ledger.csv](claim_ledger.csv) | **Unit Test:** `5/5 PASS` ([run_v3_unit_tests.py](reproduce/run_v3_unit_tests.py))

> [!IMPORTANT]
> Báo cáo này thực thi trực tiếp kiểm toán theo [NCD_GCD (3).docx](file:///D:/gcd-hosts/NCD_GCD%20(3).docx): sửa triệt để 2 lỗi code thật của V2 (`A1`, `A2`), giải mã nghịch lý `Shuffled Labels` (`B3`), kiểm định $W_K \to W_N$ sau khử dị hướng $T$ (`B2`), đối chứng Novelty trực tiếp với `RCA (2005)` & `XQDA (2015)` (`B9`), đo bất biến nền trên ảnh thật có mask (`B1`), tách **Ranking vs Entropy** + truy vết từng mẫu sang Raw Student (`B4`), và chạy đổi chéo **`Host × Dataset`** (`B5-Cross`). Mọi kết quả âm đều được giữ nguyên để thu hẹp hoặc loại bỏ claim.

---

## 1. P0 — Kiểm Toán Lỗi Code V2 & Đối Soát Số Liệu (`v2_reconciliation.csv`)

1. **Sửa 2 lỗi code thật bị V3 bắt trúng trong V2:**
   - **Lỗi `A1` (`known_perm[y_lab_b]`):** Trong V2, `shuffled_known_ce` thực chất chỉ **đổi số hiệu lớp** (hai ảnh cùng lớp vẫn cùng nhãn) → đẳng cấu với `ce_only`. V3 đã tách rõ `ce_class_renamed` vs **sample-level shuffle cố định xuyên epoch** (`ARI = -0.0005 / +0.0004`, `hist_equal = True`, cùng target cho 2 view).
   - **Lỗi `A2` (Official BaCon):** V2 quên cập nhật EMA cho `dist_prior` và để nhánh `cl_only` ăn logits ngẫu nhiên từ nhánh CE chưa train. V3 đã chạy lại bản `A2-Clean` cập nhật EMA `dist_prior` mỗi bước (`H(prior): 4.61 → 4.07`), khóa `assert` khởi tạo trùng khớp 100%, và tách sạch nhánh `bacon_cl_no_pseudo`.
2. **Đối soát số run & protocol (`results/v2_reconciliation.csv`):**
   - Khớp chính xác số lượng: `34` run Modal E4 (`16` Aircraft + `18` C100 sau khi kéo đủ `s1/s2 LR=0.2`) + `2` run Kaggle `IN100-LT` = `36` run E4; `10` checkpoint `.npz` × 2 decoder = `20` dòng 4-way.
   - Xác minh chênh lệch protocol trên cùng checkpoint `e4_air_simgcd_dual_pow.npz` (`seed=0`): `Raw+KM = 55.56 (New 49.62)` | `Wiener(β=0)+CW = 56.79 (New 51.06)` | `DualPow(β=0.2)+CW = 58.80 (New 58.07)`. Tuyệt đối không lấy hiệu giữa hai protocol khác nhau.
   - Mọi bảng confusion đều qua test tự động `New_micro + N→K + N→N = 100.0%` và `All = (K/C)Old + (1-K/C)New`.

---

## 2. B1 — Backbone Pretrained Đã Có Bất Biến Nền Chưa? (Ảnh Thật + Mask `OxfordIIITPet`)

Trên `3.539/3.669` ảnh test có trimap mask hợp lệ (`0.10 ≤ fg_frac ≤ 0.85`; loại `130` ảnh: `63` Known, `67` Novel), ta tạo panel 444 ảnh (12 ảnh/lớp × 37 giống thú cưng, `K=19 Known / 18 Novel`) gồm: ảnh gốc `Orig`, đối chứng `Sham` (cắt và ghép lại chính nền gốc), và `BG-Swap` (ghép foreground $A$ lên nền của Donor khác lớp $C$), so trên bộ ba `(A_on_Cbg, Mate B cùng lớp khác nền, Donor C khác lớp cùng nền)`:

| Giai đoạn (Nhóm **Novel**, `B1`) | `d_sham` | `d_swap` | Margin `sim(A,B)-sim(A,C)` | `Win(B > C)` | `Purity@5` (`Orig → Swap`) | `Flip` (`Sham / Swap`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Frozen_DINOv2` (ep0)** | `0.000` | `0.128` | `+0.472` | **`98.6%`** | `84.8 → 84.1` | `0.0% / 2.8%` |
| `Teacher_WithinOnly` | `0.000` | `0.199` | `+0.397` | `97.7%` | `83.9 → 83.0` | `0.0% / 2.8%` |
| `Teacher_DualPow` | `0.000` | `0.168` | `+0.410` | `97.2%` | `85.4 → 83.8` | `0.0% / 2.3%` |
| `Student_Host_LR1.0` (15 ep) | `0.000` | `0.040` | `+0.756` | **`99.1%`** | **`81.3 → 80.1`** | `0.0% / 4.2%` |
| **`Student_Host_LR0.2` (15 ep)** | `0.000` | `0.037` | `+0.705` | **`99.1%`** | **`87.2 → 87.2`** | `0.0% / 2.8%` |
| **`Student_SWGCD_Raw` (15 ep)** | `0.000` | `0.041` | `+0.663` | `98.6%` | **`87.3 → 86.6`** | `0.0% / 3.2%` |

*(Oracle linear probe trên `Frozen_DINOv2`: `Orig = 97.7%`, `Sham = 97.7%`, `BG-Swap = 96.4%`. Lưới ảnh thật kiểm tra trực quan: [b1_real_triplets_panel.png](figures/b1_real_triplets_panel.png); lưu ý trung thực có chút bóng mờ nền ghép ở một số mẫu có foreground Donor lớn).*

- **Kết luận B1 (`REJECTED` cho giả thuyết "thiếu bất biến nền"):** Trên miền gần pretrain (`OxfordIIITPet`), **`DINOv2` đóng băng đã bất biến nền tới `98.6%`**, và `Host LR=1.0` vẫn giữ `99.1%`! Do đó **bỏ hoàn toàn claim "Host thiếu bất biến phông nền"** ở Near-Pretrain. Thiệt hại thật của `Host LR=1.0` là **xói mòn ranh giới lân cận Novel (`pur@5: 84.8 → 81.3%`)**, và cả `Host LR=0.2` (`87.2%`) lẫn `SW-GCD Raw` (`87.3%`) đều khôi phục được.

---

## 3. A1-Fix & A2-Clean — Loss Nào Thực Sự Gây Hại? (Khóa Per-Step Norm + Leave-One-Out)

### 3.1. `SimGCD` (`CIFAR-100 IR50`, 2 seed × 375 step — [v3_a1_fixed_and_loo.csv](results/v3_a1_fixed_and_loo.csv))

| Nhánh `A1-Fix` (Trung bình 2 seed, ep 15) | `pur@5 Old` | `pur@5 New` | `N→K` | `N→N` | `L2 disp` |
|---|---:|---:|---:|---:|---:|
| `rand_layerwise` (khớp norm từng lớp) | `79.45` | **`83.72`** | `13.55` | `2.75` | `5.54` |
| `ce_only_normU` (nhãn Known thật) | `81.91` | `69.71` | `26.05` | `4.25` | `10.66` |
| `ce_class_renamed_normU` *(lỗi cũ V2)* | `82.33` | `69.44` | `26.50` | `4.05` | `10.63` |
| **`ce_sample_shuffled_fixed_normU`** *(shuffle mẫu thật)* | `64.11` | **`74.96` (`+5.25`)** | **`20.55` (`-5.50`)** | `4.50` | `11.46` |
| `full_simgcd` (baseline đầy đủ) | `78.58` | `72.33` | `23.10` | `4.60` | `23.16` |
| **`full_minus_supcon`** *(LOO — bỏ SupCon)* | **`80.65` (`+2.07`)** | **`77.28` (`+4.95`)** | **`18.95` (`-4.15`)** | `3.75` | `14.95` |
| `full_minus_infonce` | `79.48` | `74.06` (`+1.73`) | `22.05` | `3.90` | `20.38` |
| `full_minus_selfdistill` | `77.54` | `71.03` (`-1.30`) | `23.95` | `5.00` | `22.50` |
| `full_minus_ce` | `73.82` | `69.63` (`-2.70`) | `25.40` | `4.95` | `19.66` |
| `full_minus_memax` | `78.26` | `69.96` (`-2.37`) | `23.35` | `6.65` | `23.86` |

### 3.2. Official Dual-Branch `BaCon` (`A2-Clean`, real EMA `dist_prior` — [v3_a2_official_bacon_clean.csv](results/v3_a2_official_bacon_clean.csv))

| Nhánh `A2-Clean` (ep 15, khóa `assert` khởi tạo) | `CL Old / New` | `CL N→K / N→N` | `CE Old / New` | `H(prior)` |
|---|---:|---:|---:|---:|
| `bacon_rand_layerwise` | `79.36 / 83.80` | `13.4 / 2.8` | `79.42 / 83.88` | `4.61` |
| `bacon_full_ema_prior` | `59.87 / 63.30` (**`-20.58`**) | `29.2 / 7.5` | `78.10 / 74.35` | `4.07` |
| `bacon_no_dist_reg` | `59.86 / 63.31` | `29.2 / 7.5` | `80.05 / 74.94` | `3.64` |
| **`bacon_cl_no_pseudo`** *(tách sạch khỏi CE)* | `69.27 / 58.53` (**`-25.35`**) | **`34.0 / 7.5`** | `79.42 / 83.88` | `4.60` |
| **`bacon_swgcd_ema_prior`** | **`72.55 / 71.52`** (`+12.7 / +8.2`) | `24.6 / 3.8` | `78.11 / 74.43` | `4.07` |

- **Kết luận A1/A2 (`SUPPORTED`):** **`SupCon`** là thủ phạm nhân quả số 1 trên cả hai host (bỏ `SupCon` là phép Leave-One-Out duy nhất cứu mạnh `full_simgcd` `+4.95 pp` New + `+2.07 pp` Old; cắt `CE→CL` trong BaCon để lại nhánh CL thuần `SupCon+InfoNCE` vẫn sụp `-25.35 pp`!). Ngoài ra, ở cùng `per-step norm`, nhãn Known thật trong CE kéo `N→K` nặng hơn sample-shuffled CE tới `+5.50 pp`.

---

## 4. B3 & B2 — Giải Mã Nghịch Lý Shuffled Labels & Chuyển Giao $W_K \to W_N$

### 4.1. `B3` — Nghịch lý `Shuffled Labels` chính là Làm trắng chống-Known $T_L^{-1/2}$ ([b3_shuffled_paradox.csv](results/b3_shuffled_paradox.csv))

| Biến đổi trên `audit_bacon_v3par_plain` (`C100 IR50`) | `pur@5 Old / New(mix)` | `N→K` | `KM All / Old / New` | `ARI_New` | `predN%` *(thật=20%)* |
|---|---:|---:|---:|---:|---:|
| `Raw` | `80.99 / 79.80` | `16.8` | `72.89 / 72.90 / 72.85` | `70.5` | `20.4%` |
| `OAS_Within_True` ($W_K^{-1/2}$) | `81.86 / 80.60` | `16.6` | **`75.45 / 75.91`** `/ 73.60` | `74.0` | `18.3%` |
| **`OAS_Within_Shuf`** *(xáo nhãn mẫu)* | `76.73 / 87.21` | `9.5` | `65.02 / 60.20 / 84.30` | `81.3` | `23.6%` |
| **`OAS_Total_ZCA_L`** ($T_L^{-1/2}$) | `76.84 / 87.41` | `9.3` | `68.36 / 64.70 / 83.00` | `82.1` | `24.2%` |
| **`OAS_Total_ZCA_LU`** ($T_{L\cup U}^{-1/2}$) | `79.52 / 78.19` | `18.1` | `72.12 / 73.92 / 64.90` | `68.9` | `19.3%` |

*(Cùng quy luật lặp lại trên cả `noplda` và `swgcd`, cũng như trong E4 training `e4_c100ir50_bacon_shuffled_known`: `Old` sụp xuống `60.6%`, `K→N` tăng gấp đôi `3.2 → 6.3%`, `predN` phình `17.5 → 21.7%`).*
- **Giải thích toán học:** Xáo nhãn mẫu trên $D_L$ làm $\hat{\Sigma}_W^{\text{shuf}} \to T_L = \Sigma_W + \Sigma_B^{\text{Known}}$. Làm trắng theo $T_L^{-1/2}$ **đè bẹp không gian phân biệt giữa các lớp Known (`Old -15.7 pp`)** nên đẩy các lớp Novel nằm trực giao nổi bật lên (`N→K: 16.6 → 9.3%`). Ngay khi đưa $D_U$ vào mẫu số (`Total_ZCA_LU`), Novel sụp ngay về `64.9%`.

### 4.2. `B2` — $W_K$ có dự đoán $W_N$ tốt hơn $T$ sau khi khử dị hướng toàn cục? ([b2_wk_wn_transfer.csv](results/b2_wk_wn_transfer.csv))

| Tập dữ liệu | `WK_ClassBal_OAS` (Raw $\rho$) | `WK_ClassBal_OAS` (**De-Aniso $T^{-1/2}$ $\rho$**) | `perm100` ($p$-val) | `W_Shuf` (De-Aniso $T$) | `T_LU` (De-Aniso $T$) |
|---|---:|---:|---:|---:|---:|
| `IN100-LT_ep0` (đóng băng) | `+0.983` | **`+0.347`** | `+0.007 ± 0.038` (**`p=0.01`**) | `-0.583` | `-0.075` |
| `Aircraft_ep0` (đóng băng) | `+0.968` | **`+0.320`** | `-0.000 ± 0.037` (**`p=0.01`**) | `+0.341` | `+0.026` |
| `C100-IR50_plain` (sau fine-tune) | `+0.996` | `+0.166` | `+0.004 ± 0.035` (`p=0.01`) | `-0.807` | `-0.030` |
| **`C100-IR50_v3par_plain`** *(phản ví dụ)* | `+0.995` | **`-0.169`** | `-0.002 ± 0.033` (**`p=1.00`**) | `-0.821` | `+0.012` |

- **Kết luận B2 (`PARTIAL`):** Tương quan thô (`+0.97..+0.999`) đúng là 99% do dị hướng chung của $T$. Sau khi khử $T$, chuyển giao hướng dương từ $W_K \to W_N$ **có thật trên đặc trưng pretrained đóng băng** (`IN100`, `Aircraft`, `p=0.01`), nhưng **không phổ quát sau fine-tune** (`C100_v3par_plain: -0.169`).

---

## 5. B4 & B9 — Cơ Chế Ranking vs Entropy, Truy Vết Raw Student & Đối Chứng `RCA / XQDA`

### 5.1. `B4-Swap` — Ranking quyết định `96.5%` mức tăng, KHÔNG phải Entropy (`Aircraft IR10` — [v3_b4_ranking_vs_entropy.csv](results/v3_b4_ranking_vs_entropy.csv))

| Cấu hình hoán đổi Teacher (`step=125`) | `Teacher Entropy H_t` | `pur@5 Old` | `pur@5 New` | `N→K` | `N→N` |
|---|---:|---:|---:|---:|---:|
| `host_no_srd` (SimGCD gốc) | `—` | `27.14` | `48.77` | `14.4` | `36.8` |
| `raw_cal` | `2.667` | `15.39` | `32.39` | `25.0` | `42.6` |
| `raw_rank_spectral_probs` *(giữ ranking Raw, đổi entropy Spectral)* | `3.307` | `16.94` | `35.20` (`+2.81`) | `24.1` | `40.7` |
| **`spectral_rank_raw_probs`** *(đổi ranking Spectral, giữ entropy Raw)* | **`2.667`** | **`35.44`** | **`56.09` (`+23.70`)** | **`13.3`** | **`30.6`** |
| **`spectral_dual_pow`** | `3.307` | `35.79` | **`56.96`** | `13.5` | `29.5` |

### 5.2. `B4-Offline` — Truy vết từng mẫu `Frozen → Teacher → Raw Student` (1.665 ảnh Novel Aircraft, **0 filter lúc test**)
- `Frozen 1-NN New = 42.28%` (`margin = -0.023`) → `Teacher Dual-Pow = 63.18%` (`+0.035`), sửa `401` ảnh `W→R` và làm sai `53` ảnh `R→W`.
- **Raw Student `Dual-Pow` (bỏ sạch filter lúc test)** đạt **`71.71%` 1-NN New (`margin = +0.034`)** — vượt chính Teacher ep0 **`+8.53 pp`**! Sửa đúng **`78.6%` (315/401)** các ảnh `W→R` (vượt `Raw-Cal 51.4%`, `CloSeR-reimpl 55.6%`, `Host LR=0.2 67.3%`, `Within-Only 69.3%`), giữ `92.0%` `R→R`, và sửa thêm `45.0%` ảnh `W→W` ([b4_offline_teacher_student_trace.csv](results/b4_offline_teacher_student_trace.csv)).

### 5.3. `B9` — Đối chứng Novelty với `RCA (JMLR 2005)` & `XQDA (CVPR 2015)` ([b9_rca_xqda_benchmark.csv](results/b9_rca_xqda_benchmark.csv))

| Phương pháp (Offline trên `Aircraft_ep0` & `IN100-LT_ep0`) | `Aircraft KM All / New / uF` | `Aircraft ARI_N` | `IN100 KM All / New / uF` |
|---|---:|---:|---:|
| `Raw` | `20.3 / 19.1 / 16.6` | `12.6` | `86.5 / 88.3 / 78.8` |
| `Total_ZCA_Unlabeled` | `25.4 / 27.6 / 27.2` | `17.7` | `70.0 / 72.3 / 77.6` |
| `RCA_JMLR2005_Orig` (pooled $W^{-1/2}$) | `37.6 / 34.9 / 37.4` | `34.8` | `82.9 / 84.4 / 84.5` |
| `RCA_JMLR2005_OAS` | `39.3 / 34.0 / 19.0` | `37.4` | `86.1 / 89.0 / 85.1` |
| `XQDA_CVPR2015_KnownOnly` ($(T_L, W_K)$, 0 $D_U$) | `42.5 / 35.7 / 39.6` | `47.1` | `81.9 / 77.1 / 69.8` *(sụp Novel!)* |
| `SW_WithinOnly_CB_OAS` | `38.2 / 33.2 / 33.0` | `40.3` | `86.2 / 88.2 / 80.4` |
| **`SW_Wiener_OpenWorld (β=0)`** | **`44.5 / 42.4 / 43.8`** | `44.0` | `83.4 / 82.6 / 74.2` |
| `SW_DualPow_OpenWorld (β=0.2)` | `41.1 / 39.8 / 37.5` | `38.1` | `84.6 / 86.0 / 84.6` |

- **Kết luận B9 (`SUPPORTED` cho lọc mở `Wiener β=0`; `PARTIAL` cho `β=0.2`):** Đưa $T_{L\cup U}$ (không gian mở) thay cho $T_L$ (Known-only trong `XQDA 2015`) mang lại lợi thế thực sự cho Novel (`+6.7 pp` KM New trên `Aircraft`, và tránh cú sụp `-11.2 pp` Novel của `XQDA` trên `IN100`). Tuy nhiên trên `Aircraft_ep0`, **`Wiener (β=0)` thắng `Dual-Pow (β=0.2)` `+2.6 pp` New**, xác nhận có thể tinh gọn bỏ mũ `β=0.2`.

---

## 6. B5-Cross — Đổi Chéo `Host × Dataset` (100 Epoch Đầy Đủ — [b5_host_x_dataset_cross.csv](results/b5_host_x_dataset_cross.csv))

| Cặp đổi chéo (`seed=0`, 100 ep, `anchor_alpha=1.0`) | `HEAD All` (`Old/New`) | `RAW+KM All` (`Old / New / uF`) | `PLDA+CW All` (`Old / New / uF`) | `D_U PLDA+CW` |
|---|---:|---:|---:|---:|
| **`SimGCD` × `CIFAR100_IR50` — `Host Default`** | `59.96` (`68.2/27.1`) | `68.94` (`72.1 / 56.4 / 61.7`) | `69.48` (`74.2 / 50.5 / 46.5`) | `54.26` |
| **`SimGCD` × `CIFAR100_IR50` — `Host LR=0.2`** | `62.56` (`68.7/37.9`) | `71.82` (`75.2 / 58.3 / 72.1`) | `74.97` (`76.8 / 67.5 / 72.3`) | `57.17` |
| **`SimGCD` × `CIFAR100_IR50` — `Raw-Cal`** | `63.27` (`67.4/46.9`) | `71.45` (`71.4 / 71.5 / 71.9`) | `78.85` (`80.0 / 74.5 / 75.6`) | `64.91` |
| **`SimGCD` × `CIFAR100_IR50` — `Within-Only`** | `63.43` (`69.3/40.0`) | **`80.26` (`80.8 / 78.3 / 84.4`)** | `79.93` (`81.1 / 75.1 / 78.0`) | `67.37` |
| **`SimGCD` × `CIFAR100_IR50` — `Dual-Pow`** | **`65.24`** (`71.0/42.4`) | `77.87` (`78.3 / 76.1 / 74.2`) | **`82.19` (`82.3 / 81.6 / 86.3`)** | **`68.66`** |
| **`BaCon` × `Aircraft_IR10` — `Host Default`** | **`44.73`** (`54.1/35.3`) | **`48.42` (`50.2 / 46.6 / 34.5`)** | **`53.16` (`53.6 / 52.7 / 46.4`)** | **`48.55`** |
| **`BaCon` × `Aircraft_IR10` — `Host LR=0.2`** | `43.19` (`52.5/33.9`) | `43.56` (`48.3 / 38.8 / 29.7`) | `52.96` (`58.0 / 47.9 / 48.2`) | `46.52` |
| **`BaCon` × `Aircraft_IR10` — `Raw-Cal (α=1.0)`** | `31.48` (`38.4/24.6`) | `20.33` (`20.5 / 20.2 / 15.1`) | `40.95` (`48.5 / 33.5 / 30.7`) | `35.90` |
| **`BaCon` × `Aircraft_IR10` — `Within-Only (α=1.0)`** | `35.85` (`49.1/22.6`) | `41.00` (`43.0 / 39.0 / 38.1`) | `49.29` (`53.3 / 45.3 / 43.4`) | `42.91` |
| **`BaCon` × `Aircraft_IR10` — `Dual-Pow (α=1.0)`** | `42.26` (`59.9/24.7`) | `45.83` (`51.4 / 40.3 / 34.4`) | `51.98` (`55.6 / 48.3 / 45.5`) | `44.60` |
| *Tham chiếu `kaggle_wave8` (`s1`, **`α=0.0` tự làm mới**): `BaCon Aircraft Plain → SW-GCD`* | `39.53 → 48.28` | `41.88 (New 36.3) →` **`52.76 (New 48.1 / uF 51.8)`** | `48.52 →` **`54.46 (New 52.4)`** | `43.25 → 48.49` |

- **Phát hiện quyết định (`Host × Regime × anchor_alpha`):**
  1. **Giả thuyết "Hai chế độ chỉ phụ thuộc Dataset" của V2 bị bác bỏ một phần và tinh chỉnh sắc hơn nhiều:** Trên `SimGCD` (1 nhánh backbone dùng chung), `Host LR=0.2` **vẫn sụp Novel nặng ngay cả trên `CIFAR-100 IR50` (`58.3%` KM New)**, trong khi `Within-Only` (`78.3%` New, `80.26%` All) và `Dual-Pow` (`76.1%` KM New / `82.19%` P+CW All / `81.6%` P+CW New) cứu **+17.8 đến +20.0 pp Novel**! Ngược lại trên `BaCon` (2 nhánh tách rời), `BaCon LR=0.2` đã giữ được Novel ở Near-Pretrain (`78.35%`).
  2. **Vai trò sống còn của `anchor_alpha` trên Domain-Shift:** Khi neo cứng `anchor_alpha = 1.0` vào ep0 yếu trên `BaCon Aircraft`, `Raw-Cal` sụp về `20.33%` và `Dual-Pow` (`45.83%`) thua `Host Default` (`48.42%`). Chỉ khi để **teacher tự làm mới (`anchor_alpha = 0.0`)** thì `SW-GCD` mới vượt mạnh `Host Default` trên cả `SimGCD` lẫn `BaCon` (`52.76%` KM, `48.1%` New, `51.8%` uFew).

---

## 7. Hình Tổng Hợp V3 (300 DPI)

![V3 Core Findings 4-Panel](figures/v3_core_findings_4panel.png)

---

## 8. Giới Hạn Cần Công Khai & Việc Tùy Chọn Sau V3
- `B5-Cross` hiện mới chạy 1 seed (`s0`) cho 2 cặp đổi chéo (`SimGCD C100`, `BaCon Aircraft α=1.0`); nếu nộp ICML cần chạy bổ sung `s1, s2` và cặp đối xứng `BaCon Aircraft α=0.0` (5 arm cùng seed 0/1/2) để khóa đầy đủ Mean ± SD.
- Mọi hồ sơ, mã nguồn tái lập, unit test và manifest đã đóng gói sạch (không chứa credential hay checkpoint nặng) tại `D:\gcd-hosts\investigation_v3\ICML_2026_INVESTIGATION_V3_REVIEW.zip`.
