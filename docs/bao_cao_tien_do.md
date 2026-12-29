# Báo Cáo Tiến Độ — Hướng 3: `PLDA / SOWF + Cap-Ward + SW-GCD` (`Huong_3_PLDA_CW_SW`)

## 1. Tóm Tắt 5 Dòng
1. **Đang ở đâu:** Đã hoàn tất cả 3 vòng kiểm định thực nghiệm và phản biện đối kháng (`V1 → V2 → V3`), tổng hợp **165 lượt chạy (`1.938` dòng đánh giá)** trên 4 host (`SimGCD`, `BaCon`, `SelEx`, `SEAL`) và 3 backbone (`DINOv2`, `DINOv1`, `CLIP`), qua sạch **5/5 unit test tự động**.
2. **Kết quả tốt nhất (Domain-Shift `FGVC-Aircraft-100 IR10`):** Trên `SimGCD` (3 seed ghép cặp `s0–s2`), `Dual-Pow (SW-GCD)` đạt **`54.69 ± 0.76%` `RAW+KM` (`Old 60.17 / New 49.21`)** và **`56.49 ± 1.36%` `PLDA+CW` (`New 52.78`, `D_U 52.25 ± 1.15`)**, cắt lỗi `N→N` giảm `-16.6 pp` (`40.5% → 23.9%`); trên `BaCon` (`α=0.0`), nhảy từ `41.88 → 52.76%` `RAW+KM` (`New +11.8 pp`, `uFew +21.6 pp`).
3. **Kết quả tốt nhất (Near-Pretrain `CIFAR-100 IR50`):** Trên `SimGCD` (1 seed đổi chéo `B5-Cross`), `Within-Only` đạt **`80.26%` `RAW+KM` (`New 78.25`, `+20.0 pp` so với `Host LR=0.2`)** và `Dual-Pow` đạt **`82.19%` `PLDA+CW` (`New 81.63`, `uFew 86.33`)**; trên `BaCon` (3 seed), `Host LR=0.2 + PLDA+CW` đạt **`81.56 ± 0.15%`** (nhỉnh hơn `Dual-Pow 81.18 ± 0.67%`).
4. **Cơ chế đã chứng minh:** Thủ phạm số 1 làm sụp Novel là **`SupCon`** (Leave-One-Out 2 seed & Official `BaCon` sạch lỗi); **96.5%** hiệu quả `SW-GCD` trên `Aircraft` đến từ **thứ tự hàng xóm phổ (ranking)** chứ không phải entropy, truyền trực tiếp sang **Raw Student** (`71.71%` 1-NN New, không cần filter lúc test, vượt teacher ep0 `63.18%`); lọc mở `SW Wiener (β=0)` vượt `RCA (2005)` (`+7.5..+8.4 pp` New) & `XQDA (2015)` (`+6.7 pp` New).
5. **Vấn đề lớn nhất:** (i) Ranh giới thất bại khi quá nhiều lớp Known ít mẫu (`SEAL Herbarium-19`: 341 lớp Known → `PLDA+CW 45.75 < RAW+CW 49.16`) và trên `SelEx-V2 Aircraft` (`w=2.0` sụp); (ii) Trên `BaCon Aircraft`, `SW-GCD` cần `anchor_alpha=0.0` (tự làm mới), còn neo cứng `α=1.0` lại thua `Host Default`; (iii) Cặp đổi chéo `B5-Cross` hiện mới chạy 1 seed (`s0`), cần thêm `s1–s2` nếu nộp ICML.

---

## 2. Ý Tưởng & Pipeline (Giải Thích Dễ Hiểu)
Hướng 3 giải quyết bài toán **Long-Tailed Generalized Category Discovery (LT-GCD)** bằng 2 module plug-and-play tách bạch:
- **Module 1 (Suy luận — `PLDA / SOWF + Cap-Ward`):**
  1. *Lọc phổ mở (`SOWF / PLDA`):* Ước lượng hiệp phương sai nhiễu nội lớp $\hat{\Sigma}_W$ từ tập có nhãn $D_L$ (có co rút **OAS shrinkage** để không bị suy biến khi lớp ít mẫu) và hiệp phương sai tổng $\hat{\Sigma}_T$ trên toàn bộ $D_L \cup D_U$ (không dùng nhãn Novel). Làm trắng nhiễu nội lớp bằng $\hat{\Sigma}_W^{-1/2}$ rồi lọc phổ mở theo trị riêng tổng quát $\gamma$ của $(\hat{\Sigma}_T, \hat{\Sigma}_W)$ với trọng số **Wiener** $\sqrt{(1 - 1/\gamma)_+}$ (hoặc bản kinh nghiệm **Dual-Pow** $\gamma^{-0.2}\sqrt{(1-1/\gamma)_+}$).
  2. *Gom cụm `Cap-Ward` (`CW`):* Phân cụm mịn vượt số lớp rồi gộp phân cấp theo chi phí Ward có **bão hòa kích thước cụm** nhằm ngăn cụm Head (nhiều ảnh) nuốt cụm Tail/Novel ít ảnh trên phân bố lệch $D_U$.
- **Module 2 (Huấn luyện — `SW-GCD`):**
  - Đưa đặc trưng đã qua bộ lọc phổ mở làm **Teacher quan hệ (không cần train thêm mạng teacher)**, chưng cất ma trận tương đồng cặp mẫu (cross-view KL) sang backbone **Student** trong lúc train host gốc (`SimGCD`, `BaCon`, `SelEx`, `SEAL`), giúp **Raw Student** tự học cấu trúc tách lớp mà không bắt buộc phải giữ bộ lọc lúc suy luận.

---

## 3. Dòng Thời Gian Thực Nghiệm & Quyết Định Giữ / Bỏ

| Giai đoạn (suy ra từ ngày file & git log) | Đã thử gì | Kết quả chính | Vì sao giữ hoặc bỏ |
|---|---|---|---|
| **16–19/12/2026** (Wave 5, Colab Pack 2–4, `sowf-a6000-v1`) | Thử nghiệm `PLDA + CW + SW-GCD` trên `BaCon`, `SimGCD`, `SelEx` (`C100`, `Aircraft`, `IN100`, `Cars`, `CUB`) | `SW-GCD` tăng mạnh trên `Aircraft` (`BaCon` `41.88→52.76%` KM) và `SimGCD`; phát hiện `SelEx-V2 Aircraft` sụp khi `w=2.0`. | **Giữ** core `OAS Σ_W^{-1/2} + Σ_T + SRD`; ghi nhận giới hạn `SelEx-V2`. |
| **20–22/12/2026** (Wave 7–8, `3240834`, IJCAI Step 2–3) | So `DINOv1 vs DINOv2`, thêm đối chứng `CloSeR-reimpl`, `L2-SP`, `Host LR=0.2`, chạy `SEAL` trên `Herbarium-19` | `SEAL Herbarium-19` ep30: `PLDA+CW 45.75 < RAW+CW 49.16`. | **Giữ** làm ranh giới thất bại minh bạch (341 lớp ít mẫu làm $\hat{\Sigma}_W$ nhiễu). |
| **27–28/12/2026 — Vòng 1 (ICML E1–E5)** | Chạy 36+ run Modal/Kaggle (100 ep, 3 seed `Aircraft` & `C100`), `CUB Matched-N`, `E5` lệch $\hat{K}$, `Cross-Backbone` (`CLIP / DINOv1`) | `CUB Matched-N`: ~80–85% cú đảo dấu do khan hiếm mẫu/lớp (`New -8.32 KM / -12.93 P+CW`). `E5`: `PLDA+CW` thắng `RAW+KM` `13/15`. | **Giữ** toàn bộ; mở đường sang kiểm toán phản biện V2. |
| **28/12/2026 — Vòng 2 (Phản biện `NCD_GCD (1).docx`, A1–A8)** | Kiểm tra lại 8 phản biện: norm gradient, Official `BaCon`, 10-way E3, 9 thành phần, 4-way lỗi, chiếu gradient (`A6`), sửa Mệnh đề 2 (`A7`), test tiến cứu `Pets/Flowers/DTD` (`A8`), 3-seed `BaCon LR=0.2` | **Bác bỏ 3 claim:** (1) Chiếu gradient thụ động (`A6`: `proj_sem 70.1% < full 72.4%`); (2) Cắt cứng $\gamma \le 1$ hơn within-whitening (`A3`: chỉ `9/21`, `+0.06 pp`); (3) `SW-GCD` thắng `BaCon LR=0.2` trên `C100` (`81.18` vs `81.56 ± 0.15`). Sửa Mệnh đề 2 thành `x^T A y`. | **Bỏ sạch** 3 claim yếu; thu hẹp đóng góp về phần đứng vững thực sự. |
| **28/12/2026 — Vòng 3 (Kiểm toán cơ chế `NCD_GCD (3).docx`, P0 + B1–B5 + B9)** | Sửa 2 lỗi code thật (`A1` sample-shuffle + LOO, `A2` EMA prior + cắt `CE→CL`), ghép nền ảnh thật (`B1` Pets), $W_K \to W_N$ (`B2`), nghịch lý Shuffled (`B3`), **Ranking vs Entropy** (`B4`), đổi chéo `Host × Dataset` (`B5-Cross`), so `RCA 2005` & `XQDA 2015` (`B9`) | **Bác bỏ** "thiếu bất biến nền ở Near-Pretrain" (`B1`: Frozen `98.6%`, Host `99.1%`). **Chứng minh vững:** `SupCon` #1; `96.5%` nhờ Ranking; Raw Student `71.71% > 63.18%` teacher; giải mã `Shuffled == ZCA(D_L)`; `SW Wiener (β=0)` vượt `RCA` & `XQDA`; chốt tương tác `Host × Regime × α`. | **Chốt bộ bằng chứng cuối cùng** cho báo cáo Thầy & Paper (5/5 unit test PASS). |

---

## 4. Bảng Kết Quả Chính (Có Cả `Test` và `D_U`, Trích Từ File Nguồn)

### 4.1. `FGVC-Aircraft-100 (IR=10)` — Domain-Shift (100 epoch, `DINOv2 ViT-B/14`)

| Host | Cấu hình | Số seed | Test `HEAD` | Test `RAW+KM` (`Old / New`) | Test `PLDA+CW` (`Old / New`) | `D_U PLDA+CW` |
|---|---|---:|---:|---:|---:|---:|
| `SimGCD` | `L2-SP` | 1 (`s0`) | `36.98` | `27.39` (`30.66 / 24.12`) | `46.29` (`54.49 / 38.09`) | `40.92` |
| `SimGCD` | `Raw-Cal` | 1 (`s0`) | `40.29` | `36.52` (`42.06 / 30.98`) | `49.96` (`56.73 / 43.19`) | `42.66` |
| `SimGCD` | `Shuffled-Known` | 3 (`s0–s2`) | `41.47 ± 1.43` | `38.96 ± 1.02` (`36.75 / 41.17`) | `50.93 ± 2.04` (`54.40 / 47.47`) | `45.25 ± 1.83` |
| `SimGCD` | `CloSeR-reimpl` | 1 (`s0`) | `44.47` | `42.43` (`46.58 / 38.28`) | `49.72` (`52.27 / 47.17`) | `45.17` |
| `SimGCD` | `Host LR=0.2` *[dùng chung]* | 1 (`s0`) | `43.38` | `46.75` (`49.70 / 43.80`) | `52.60` (`54.22 / 50.98`) | `44.36` |
| `SimGCD` | `Within-Only` ($\Sigma_W^{-1/2}$) | 3 (`s0–s2`) | `50.51 ± 2.39` | `53.28 ± 2.51` (`58.57 / 47.99`) | `52.52 ± 2.77` (`57.77 / 47.27`) | `48.89 ± 2.57` |
| **`SimGCD`** | **`Dual-Pow (SW-GCD)`** | **3 (`s0–s2`)** | **`52.47 ± 1.65`** | **`54.69 ± 0.76` (`60.17 / 49.21`)** | **`56.49 ± 1.36` (`60.20 / 52.78`)** | **`52.25 ± 1.15`** |
| `BaCon` (`α=1.0`) | `Host Default` *[dùng chung]* | 1 (`s0`) | `44.73` | `48.42` (`50.24 / 46.60`) | `53.16` (`53.64 / 52.68`) | `48.55` |
| `BaCon` (`α=1.0`) | `Host LR=0.2` *[dùng chung]* | 1 (`s0`) | `43.19` | `43.56` (`48.33 / 38.79`) | `52.96` (`57.98 / 47.94`) | `46.52` |
| `BaCon` (`α=1.0`) | `Dual-Pow (α=1.0)` | 1 (`s0`) | `42.26` | `45.83` (`51.40 / 40.26`) | `51.98` (`55.64 / 48.32`) | `44.60` |
| `BaCon` (`α=0.0`) | `Plain` (`kaggle_wave8`) *[dùng chung]* | 1 (`s1`) | `39.53` | `41.88` (`47.48 / 36.28`) | `48.52` (`54.75 / 42.29`) | `43.25` |
| **`BaCon` (`α=0.0`)** | **`SW-GCD (α=0.0)` (`kaggle_wave8`)** | **1 (`s1`)** | **`48.28`** | **`52.76` (`57.44 / 48.08`)** | **`54.46` (`56.50 / 52.42`)** | **`48.49`** |

### 4.2. `CIFAR-100 (IR=50)`, `ImageNet100-LT` & `Herbarium-19` (Ranh Giới Thất Bại)

| Dataset | Host | Cấu hình | Số seed | Test `HEAD` | Test `RAW+KM` (`Old / New`) | Test `PLDA+CW` (`Old / New`) | `D_U PLDA+CW` |
|---|---|---|---:|---:|---:|---:|---:|
| `CIFAR-100 IR50` | `BaCon` | `Raw-Cal` | 3 (`s0–s2`) | `70.63 ± 1.41` | `70.52 ± 0.24` (`69.76 / 73.53`) | `80.62 ± 0.14` (`80.97 / 79.24`) | `73.7` *(s0–s2)* |
| `CIFAR-100 IR50` | `BaCon` | `Within-Only` | 3 (`s0–s2`) | `70.04 ± 0.95` | `77.61 ± 0.14` (`78.42 / 74.40`) | `80.72 ± 0.17` (`81.72 / 76.72`) | `74.3` *(s0)* |
| `CIFAR-100 IR50` | `BaCon` | `Dual-Pow (SW-GCD)` | 3 (`s0–s2`) | `69.94 ± 1.09` | `78.34 ± 0.20` (`79.16 / 75.03`) | `81.18 ± 0.67` (`81.78 / 78.76`) | `74.0` *(s0)* |
| **`CIFAR-100 IR50`** | **`BaCon`** | **`Host LR=0.2`** *[dùng chung]* | **3 (`s0–s2`)** | `67.73 ± 0.22` | `78.21 ± 0.80` (`78.87 / 75.58`) | **`81.56 ± 0.15` (`82.36 / 78.35`)** | `73.1` *(s0)* |
| `CIFAR-100 IR50` | `SimGCD` | `Host Default` *[dùng chung]* | 1 (`s0`) | `59.96` | `68.94` (`72.08 / 56.38`) | `69.48` (`74.22 / 50.53`) | `54.26` |
| `CIFAR-100 IR50` | `SimGCD` | `Host LR=0.2` *[dùng chung]* | 1 (`s0`) | `62.56` | `71.82` (`75.21 / 58.25`) | `74.97` (`76.84 / 67.48`) | `57.17` |
| **`CIFAR-100 IR50`** | **`SimGCD`** | **`Within-Only`** | **1 (`s0`)** | `63.43` | **`80.26` (`80.76 / 78.25`)** | `79.93` (`81.14 / 75.08`) | `67.37` |
| **`CIFAR-100 IR50`** | **`SimGCD`** | **`Dual-Pow (SW-GCD)`** | **1 (`s0`)** | **`65.24`** | `77.87` (`78.33 / 76.05`) | **`82.19` (`82.33 / 81.63`)** | **`68.66`** |
| `ImageNet100-LT` | `SimGCD` | `Shuffled-Known` (Kaggle) | 1 (`s0`) | `—` | `81.16` | `83.54` | `68.48` |
| `ImageNet100-LT` | `SimGCD` | `Within-Only` (Kaggle) | 1 (`s0`) | `—` | `84.38` | `88.53` (`uF 81.92`) | `73.64` |
| `Herbarium-19` | `SEAL` | `Plain` (ep30) *[dùng chung]* | 1 (`s0`) | `42.24` | `43.08` (`New 40.78`) | `45.75` (`RAW+CW 49.16`) | `45.75` |
| `Herbarium-19` | `SEAL` | `SW-GCD` (ep30) | 1 (`s0`) | `42.83` | `41.58` (`New 37.23`) | `45.56` (`RAW+CW 47.44`) | `45.56` |

---

## 5. Điểm Mạnh, Điểm Yếu & Các Thử Nghiệm Thất Bại
- **Điểm mạnh:**
  - Plug-and-play thật, không thêm tham số học mới, chi phí tính toán thấp (fit $\hat{\Sigma}_W, \hat{\Sigma}_T$ đóng dạng mất < 2 giây trên CPU).
  - Bằng chứng cơ chế cực chắc: `SupCon` là thủ phạm #1 (LOO 2 seed + Official `BaCon`), **96.5%** hiệu quả nhờ **ranking** (`B4-Swap`), Raw Student vượt teacher ep0 `+8.5 pp` (`B4-Offline`), vượt `RCA (2005)` & `XQDA (2015)` (`B9`), khái quát sang `CLIP` & `DINOv1`, bền khi lệch $\hat{K}$ ±20% (`13/15`).
- **Điểm yếu & thất bại đã ghi nhận trung thực:**
  - `SEAL Herbarium-19`: `PLDA+CW (45.75) < RAW+CW (49.16)` do 341 lớp Known có quá ít mẫu → $\hat{\Sigma}_W$ ước lượng nhiễu.
  - `SelEx-V2 Aircraft`: sụp nặng khi đặt trọng số `srd_weight = 2.0`.
  - `BaCon Aircraft (α=1.0)`: neo cứng vào ep0 yếu làm `Dual-Pow (45.83)` thua `Host Default (48.42)`; bắt buộc dùng `α=0.0` (tự làm mới).
  - `BaCon C100-IR50`: `Host LR=0.2` (`81.56 ± 0.15`) đơn giản hơn và ngang/hơn nhẹ `Dual-Pow` (`81.18 ± 0.67`).
  - Các ý tưởng đã thử & **bác bỏ**: chiếu gradient thụ động (`A6`), cắt cứng $\gamma \le 1$ (`A3`), ngưỡng cứng `55%/80%` (`DTD` phản ví dụ), và diễn giải "DINOv2 thiếu bất biến nền ở Near-Pretrain" (`B1`).

---

## 6. Việc Đang Dở & Nên Làm Tiếp
1. **Chạy thêm seed `s1, s2` cho cặp đổi chéo `B5-Cross`** (`SimGCD C100-IR50` và `BaCon Aircraft` với **`anchor_alpha=0.0`**) để toàn bộ bảng chính 2×2 (`{SimGCD, BaCon} × {Aircraft, C100}`) đều đủ 3 seed ghép cặp.
2. **Tinh gọn công thức về `Wiener (β=0)`** (bỏ mũ kinh nghiệm `β=0.2` vì trên `Aircraft_ep0` `β=0` thắng `β=0.2` `+2.6 pp` New và khớp sạch với Mệnh đề 2 `x^T A y`).
3. **Viết bản nháp Paper hoàn chỉnh** tập trung vào 3 trụ cột sạch: Chẩn đoán `SupCon` + Chưng cất thứ tự hàng xóm phổ mở `Wiener` + Khuyến nghị theo `Host × Regime × α` kèm ranh giới thất bại.

---

## 7. Các Con Số Chưa Chắc Chắn Hoặc Mâu Thuẫn (Đã Đối Soát)
- **3 lượt trùng tên giữa `colab_pack3` và `colab_pack4_audit`** (`selex_v2_air_s1_50ep_{plain,noplda_a0,swgcd_a0}`): đã giữ cả 2 bản trong `ket_qua.csv` với hậu tố `__colab_pack3` và `__colab_pack4_audit` để đối chiếu.
- **Chênh lệch `Aircraft Novel 58.07` (lượt chấm `adv_e4_perclass_and_4way.py`) vs `52.78` (bảng gộp 3-seed `summary.json`):** Đã giải mã trong `v3_p0_v2_reconciliation.csv` — do khác giao thức chấm (`DualPow β=0.2 + CW seed 0` trên riêng `s0` vs trung bình 3 seed với cấu hình `eval_suite`).
- **`A1` và `A2` bản V2 vs bản V3:** Bản V2 có lỗi `known_perm` (chỉ đổi tên lớp) ở `A1` và quên cập nhật EMA `dist_prior` ở `A2`; **toàn bộ số liệu chuẩn phải lấy theo bản V3 (`v3_a1_fixed_and_loo.csv`, `v3_a2_official_bacon_clean.csv`)**.

---

## 8. Ý Kiến Riêng Về Hướng Này
Đây là hướng **có độ chín khoa học và tính trung thực cao nhất** để viết paper ICML/NeurIPS/IJCAI nếu **tái định vị đúng**: không bán `SW-GCD` như "thuốc bách bệnh thắng mọi nơi", mà bán như một **bài nghiên cứu Chẩn đoán + Phương pháp tinh gọn (Diagnosis + Open-World Spectral Relational Distillation `Wiener β=0`)**. Bộ bằng chứng nhân quả hiện tại (`SupCon` LOO + `B4-Swap` 96.5% Ranking + `B4-Offline` Raw Student vượt teacher + `B3` Shuffled Paradox + `B9` vượt `RCA/XQDA`) đủ sắc để trả lời trực diện những câu hỏi khó nhất của reviewer.
