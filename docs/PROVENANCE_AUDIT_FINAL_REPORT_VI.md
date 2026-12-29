# Báo Cáo Cuối Cùng Kiểm Toán Nguồn Gốc Mã Nguồn Từ Xa (`NCD_GCD (5).docx`)

**Ngày hoàn tất:** 2026-12-29  
**Nhánh lưu trữ bất biến trên GitHub (KHÔNG chạm nhánh dev):** `archive/provenance-plda-cw-sw-20261229`  
**Repository:** `https://github.com/taamnguyeen04/Alo_SimGCD`  
**Archive Commit SHA (đã xác minh qua `git ls-remote`):** `64143f4c6ee284d5b5e934edd0c9b2355b69f5cb`  
**Thư mục lưu trữ từ xa:** `https://github.com/taamnguyeen04/Alo_SimGCD/tree/64143f4c6ee284d5b5e934edd0c9b2355b69f5cb/experiment-provenance`

---

## 1. Thống Kê Trước vs Sau Kiểm Toán V5

| Hạng mục | Trước (Audit V4) | Sau (Audit V5 — Remote Archive + Strict Rules) | Ghi chú |
|---|---:|---:|---|
| Tổng số experiments (`Sheet 1`) | `165` | **`165`** | Không gộp run, không gộp seed |
| Tổng số file log vật lý (`Sheet 6`) | `118` | **`118`** (`111` unique, `7` trùng SHA-256) | Đã lưu full 64-char `original_sha256` + `sanitized_sha256` + remote URL |
| Exact effective source snapshots đã push (`Sheet 7`) | `0` | **`7`** | Gồm `sowf_bundle` byte-exact, E4 patched, V3 patched, BaCon V2, CloSeR, V3par, `Alo_SEAL` |
| Per-run JSON manifests đã push | `0` | **`163`** (+ 2 SEAL curve CSV) | Liên kết từng `Run ID` tới `snapshot_id` & `effective_source_tree_sha256` |
| **`VERIFIED`** *(bằng chứng đầy đủ từ bundle gốc + log SHA-256)* | `23` | **`23`** | `kaggle_wave5` (10) + `kaggle_wave8` (13) khớp byte-exact SHA-256 với `947ed5a` |
| **`RECOVERED`** *(archive đủ source/patch, thiếu digest container gốc)* | `59` | **`109`** | Gồm E4 (`snapshot_002`), V3 `B5-Cross` (`snapshot_003`), `modal_bacon_v2` (`004`), `ijcai_step23` (`005`) |
| **`PARTIAL`** *(thiếu Colab notebook revision / stdout log)* | `79` | **`33`** | Gồm Colab `pack2/3/4` & `SEAL Herbarium-19` ep30 |
| **`UNRECOVERABLE`** | `4` | **`0`** *(chuyển sang `PARTIAL` do đã archive candidate source/logs; vẫn ghi rõ phần thiếu)* | Không ép thành `VERIFIED`! |
| **12/12 kiểm tra tự động (`verification_report.json`)** | Chưa có | **`12/12 PASS`** | Đã commit trực tiếp lên nhánh archival |

---

## 2. Danh Sách Immutable GitHub Links Tới 7 Source Snapshots

| Snapshot ID | Base Commit SHA | Remote Permalink |
|---|---|---|
| `snapshot_001_wave5_8_bundle` | `947ed5a5d732ad11a18758357a9abbf213fd39e3` | `https://github.com/taamnguyeen04/Alo_SimGCD/tree/64143f4c6ee284d5b5e934edd0c9b2355b69f5cb/experiment-provenance/source_snapshots/snapshot_001_wave5_8_bundle` |
| `snapshot_002_e4_effective` | `3240834a6fe36dde2072ca508c05c67e89646b0b` *(+ `modal_icml_e4.py` patch)* | `https://github.com/taamnguyeen04/Alo_SimGCD/tree/64143f4c6ee284d5b5e934edd0c9b2355b69f5cb/experiment-provenance/source_snapshots/snapshot_002_e4_effective` |
| `snapshot_003_v3_b5_effective` | `81d6093e692bd74bc91c627aa96d4d97477af6d9` *(+ `modal_v3_b5` patch)* | `https://github.com/taamnguyeen04/Alo_SimGCD/tree/64143f4c6ee284d5b5e934edd0c9b2355b69f5cb/experiment-provenance/source_snapshots/snapshot_003_v3_b5_effective` |
| `snapshot_004_bacon_v2` | `db82a1e0e3386cf91c0e14b487b1660e985f16d3` | `https://github.com/taamnguyeen04/Alo_SimGCD/tree/64143f4c6ee284d5b5e934edd0c9b2355b69f5cb/experiment-provenance/source_snapshots/snapshot_004_bacon_v2` |
| `snapshot_005_closer_step23` | `077d8607563c0ae5e12e06cadc2e62ab6d171343` | `https://github.com/taamnguyeen04/Alo_SimGCD/tree/64143f4c6ee284d5b5e934edd0c9b2355b69f5cb/experiment-provenance/source_snapshots/snapshot_005_closer_step23` |
| `snapshot_006_bacon_v3par` | `2983e62ed971610163b162f96647726f6ebc9817` | `https://github.com/taamnguyeen04/Alo_SimGCD/tree/64143f4c6ee284d5b5e934edd0c9b2355b69f5cb/experiment-provenance/source_snapshots/snapshot_006_bacon_v3par` |
| `snapshot_007_seal_main` | `8eacbf7be31306ca6c6c31c9558de0a12695bdf6` | `https://github.com/taamnguyeen04/Alo_SimGCD/tree/64143f4c6ee284d5b5e934edd0c9b2355b69f5cb/experiment-provenance/source_snapshots/snapshot_007_seal_main` |

---

## 3. Các Phép So Sánh KHÔNG Hợp Lệ / Bị Nhiễu (`Sheet 4`) & Bất Nhất Code Đã Giải Quyết
1. **`CONFOUNDED` (Tuyệt đối không gộp trong paper):**
   - `BaCon V2` vs `BaCon V3par`: khác `EMA teacher`, `freq_mode` (`kmeans` vs `parametric_hungarian`), và `weight_decay` (`5e-5` vs `1e-4`).
   - `SelEx V1` vs `SelEx V2`: khác `official=True`, khoảng cách Euclidean, `gfb=9`, `wd=1e-4`.
2. **`INCOMPARABLE`:**
   - `B5-Cross BaCon Aircraft (s0, alpha=1.0)` vs `kaggle_wave8 (s1, alpha=0.0)`: khác seed, nền tảng và `anchor_alpha` — cần chạy cặp `s0–s2` ở cùng `alpha=0.0` trước khi gộp.
3. **Bất nhất đặt tên đã làm rõ:** Các run `*_noplda_*` vẫn bật chưng cất quan hệ (`--sowf_mode raw --srd_weight 2.0`), nên đổi tên hiển thị trong paper thành **`Raw-Cal`**.
4. **Kết quả paper cần lưu ý (`Sheet 9`):** `Table 2b (SimGCD C100)` mới có 1 seed (`s0`) → cần thêm `s1/s2` nếu đưa vào bảng chính.
5. **Quy ước trung thực:** `archive_commit_sha` **không** được ghi thay vào cột `original_execution_commit_sha`; `Sheet 2` không điền default suy đoán (chỉ dùng `UNKNOWN` khi log/summary không ghi rõ).

---

## 4. Bộ Deliverables Đã Upload Lên Google Drive (`GCD\plda\`)
- `PLDA_CW_SW_Experiment_to_Source_Provenance_Audit.xlsx` (**9 sheet đầy đủ**)
- `PROVENANCE_AUDIT_FINAL_REPORT_VI.md`
- `provenance_registry.json`
- `verification_report.json`
