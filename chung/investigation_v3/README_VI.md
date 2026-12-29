# Investigation V3 — Tóm Tắt 1 Trang (`20261228_v3`)

> **Trả lời trực tiếp 4 câu hỏi cốt lõi (Mục 0 & Mục 7.1 của `NCD_GCD (3).docx`):**
>
> 1. **Pretrained `DINOv2` đã học gì?** Trên miền gần pretrain (`OxfordIIITPet`, `B1` ghép nền thật trên 3.539 ảnh có mask hợp lệ), `DINOv2` đóng băng **đã bất biến nền tới `98.6%`** (`flip=2.8%`, linear probe `96.4%` sau ghép nền). Trên miền dịch chuyển (`Aircraft`, `B9`/`B4`), `DINOv2` đóng băng bị biên âm (`-0.023`, `1-NN New = 42.3%`, `KM New = 19.1%`) do nhiễu nội lớp cực lớn.
> 2. **Fine-tuning thay đổi gì?** Không phải "làm mất bất biến nền" (trên `Pets`, `Host LR=1.0` vẫn giữ `99.1%` bất biến nền!). Thiệt hại thật là **xói mòn ranh giới Novel (`pur@5: 84.8 → 81.3%` trên Pets; `83.9 → 72.3%` trên `SimGCD C100`; `83.9 → 63.3%` trên Official Dual-Branch `BaCon` với EMA `dist_prior` thật)**. Thủ phạm số 1 trong **Leave-One-Out 2-seed (`A1-Fix`)** là **`SupCon`** (bỏ `SupCon` cứu `+4.95 pp` New và tăng cả Old `+2.07 pp`; bỏ `Self-Distill/CE/Me-Max` không cứu được), và trong **Official `BaCon` (`A2-Clean`)** là chính `SupCon+InfoNCE` nhánh CL (`bacon_cl_no_pseudo = 58.53%`, `-25.35 pp`).
> 3. **`SW-GCD` bổ sung gì?** Trên miền cần thích nghi (`Aircraft`), **96.5% hiệu quả đến từ thứ tự hàng xóm phổ (spectral neighbor ranking)** chứ không phải độ nhọn/entropy phân phối (`B4-Swap`: giữ nguyên entropy `Raw H=2.67` và chỉ đổi ranking sang `Spectral` kéo Novel từ `32.4% → 56.1%`, gần bằng `Dual-Pow 57.0%`; đổi entropy mà giữ ranking `Raw` chỉ lên `35.2%`). Bỏ sạch filter lúc test (`B4-Offline`), **Raw Student `Dual-Pow` đạt `71.71%` 1-NN New** (vượt chính teacher ep0 `63.18%`!), sửa đúng **`78.6%` (315/401)** các ảnh `Frozen Sai → Teacher Đúng`. Về Novelty (`B9`), lọc mở `SW Wiener (β=0)` trên `Aircraft_ep0` đạt **`44.5 All / 42.4 New`** — vượt `XQDA Known-Only (2015)` (`+6.7 pp` New) và `RCA (2005)` (`+7.5..+8.4 pp` New).
> 4. **Có cần nhãn Known thật không?** **CÓ cho đồng thời cả Known lẫn Novel!** Nghịch lý `Shuffled-Within` (`B3`) đã được giải mã 100%: xáo nhãn mẫu trên $D_L$ biến $\hat{\Sigma}_W \to T_L = \Sigma_W + \Sigma_B^{\text{Known}}$, tức **làm trắng chống-Known (`OAS_Within_Shuf` trùng khớp `OAS_Total_ZCA_L`: `87.2%` vs `87.4%` New)** — đánh đổi **`-16..-18 pp` Known** (`Old` sụp về `60%`) để Novel nổi lên; còn đưa $D_U$ vào (`OAS_Total_ZCA_LU`) làm Novel sụp ngay về `64.9%`. Đồng thời, sau khi khử dị hướng $T$ (`B2`), $W_K$ dự đoán $W_N$ có ý nghĩa thống kê trên đặc trưng đóng băng (`IN100: +0.347, p=0.01`; `Aircraft: +0.320, p=0.01`), nhưng **gãy sau khi fine-tune (`C100_v3par_plain: -0.169, p=1.0`)**.

---

## Một Claim Mạnh Nhất Có Thể Giữ & Một Claim Bắt Buộc Phải Bỏ

- **CLAIM MẠNH NHẤT GIỮ ĐƯỢC (Đứng vững sau mọi phép phản biện V1→V3):**
  > **Chẩn đoán nhân quả `SupCon` (cả `SimGCD` LOO lẫn Official Dual-Branch `BaCon` sạch lỗi) + Chưng cất thứ tự hàng xóm phổ mở (`OAS Σ_W^{-1/2} + Σ_T`, vượt `RCA 2005` & `XQDA 2015` trên Novel) thật sự truyền tri thức phân tách `N→N` vào chính Raw Student (96.5% nhờ ranking, sửa 78.6% mẫu `W→R`, vượt teacher ep0 `+8.5 pp`)** — hiệu quả tùy thuộc rõ ràng vào tương tác **`Host × Regime × anchor_alpha`** (chi tiết trong [report_VI.md](report_VI.md)).
- **CLAIM BẮT BUỘC PHẢI BỎ:**
  > **Bỏ hoàn toàn 3 hướng diễn giải cũ:** (1) "DINOv2 / Host thiếu bất biến phông nền ở Near-Pretrain" (`B1` bác bỏ: Frozen `98.6%`, Host `99.1%`), (2) "Chiếu gradient thụ động cứu Novel" (`A6` bác bỏ), và (3) "Quy luật Hai Chế Độ chỉ phụ thuộc vào Dataset" (`B5-Cross` bác bỏ: đổi chéo Host cho thấy trên `SimGCD C100`, `SW-GCD` thắng đậm `Host LR=0.2`; còn trên `BaCon Aircraft`, `SW-GCD` chỉ thắng `Host Default` khi `anchor_alpha=0` tự làm mới, không thắng khi neo cứng `anchor_alpha=1.0`).

---

## Chỉ Mục Hồ Sơ Bàn Giao (`D:\gcd-hosts\investigation_v3\20261228_v3\`)
- **Báo cáo chi tiết V3:** `report_VI.md` | **Sổ khóa trước:** `preregister.md`
- **Bảng đối soát & sổ kiểm chứng:** `claim_ledger.csv`, `run_registry.csv`, `results/v2_reconciliation.csv`
- **Hình ảnh thật & 300 DPI:** `figures/b1_real_triplets_panel.png`, `figures/v3_core_findings_4panel.png`
- **Tái lập & Unit Test (5/5 PASS):** `reproduce/run_v3_unit_tests.py`, `reproduce/manifest.json`
- **Gói ZIP gửi Reviewer:** `D:\gcd-hosts\investigation_v3\ICML_2026_INVESTIGATION_V3_REVIEW.zip`
