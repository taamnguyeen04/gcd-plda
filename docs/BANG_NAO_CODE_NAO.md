# BẢNG NÀO — CODE NÀO (`docs/BANG_NAO_CODE_NAO.md`)

*(Quy ước: Bảng chính **chỉ dùng epoch cuối `final_metrics` / `last.pt`**, tuyệt đối **không dùng `best_test.pt` hay `best_du.pt`**.)*

| Bảng / Kết quả chính | Code tạo ra (trong repo `gcd-plda`) | Commit / Nguồn gốc | Log gốc | Checkpoint / Feature |
|---|---|---|---|---|
| **Bảng 1 (`FGVC-Aircraft-100 IR10`, `SimGCD` 3-seed)** | `chung/icml_investigation_20261228/scripts/modal_icml_e4.py` + `chung/a6000_worktree/sowf_a6000/` | `3240834` + `PATCH_SCRIPT` (đã archive `64143f4`) | Modal `tam04/tam12` (một số lượt thiếu `.log` local) | 5 file `e4_air_simgcd_*.npz` (ghi trong `FILE_NGOAI_GIT.csv`) |
| **Bảng 1 tham chiếu (`BaCon Aircraft α=0.0`, `s1`)** | `chung/a6000_worktree/sowf_a6000/train_bacon_killtest.py` | `947ed5a` (**`VERIFIED` byte-exact** `sowf_bundle`) | `evidence/kaggle_wave8/bacon_air_s1_100ep_*` | Không rõ vị trí `.pt` local (`sowf_bundle` đã thấy) |
| **Bảng 2a (`CIFAR-100 IR50`, `BaCon V2` 3-seed)** | `chung/icml_investigation_20261228/scripts/modal_icml_e4.py` + `chung/a6000_worktree/sowf_a6000/train_bacon_killtest.py` | `3240834` + `PATCH_SCRIPT` | Modal `tam10/tam11/tam12` | 5 file `e4_c100ir50_bacon_*.npz` (trong `FILE_NGOAI_GIT.csv`) |
| **Bảng 2b (`CIFAR-100 IR50`, `SimGCD` đổi chéo `s0`)** | `chung/investigation_v3/scripts/modal_v3_b5_crosscheck.py` | `81d6093` + `PATCH_SCRIPT` | Modal `tam11` | `final_features.npz` trên Modal volume `tam11` (chưa tải về local) |
| **Bảng 3 (`RCA 2005` / `XQDA 2015` vs `SW Wiener β=0`)** | `chung/investigation_v3/scripts/p0_b3_b2_b9_cpu_suite.py` | `archive 64143f4` | Local CPU stdout | `dr_bacon_{air,in100}_s0_*_lr00/final_features.npz` |
| **Bảng 4a (`B4-Swap`: Ranking vs Entropy, `purity@5`)** | `chung/investigation_v3/scripts/modal_v3_b4_swap_aircraft.py` | `archive 64143f4` | Modal `tam12` | Không lưu `.pt` (15 ep diagnostic) |
| **Bảng 4b (`B4-Offline`: Raw Student `W→R`)** | `chung/investigation_v3/scripts/b4_offline_teacher_student_trace.py` | `archive 64143f4` | Local CPU stdout | 5 file `e4_air_simgcd_*.npz` |
| **Bảng 5 (`A1-Fix` LOO 2-seed & `A2-Clean` BaCon)** | `chung/investigation_v3/scripts/modal_v3_a1_a2_b4_fixed.py`, `modal_v3_a2_clean.py` | `archive 64143f4` | Modal `tam04` | Không lưu `.pt` (15 ep diagnostic) |
| **`SEAL Herbarium-19` ep30 (ranh giới thất bại)** | `chung/Alo_SEAL_plda/sowf_a6000/train_seal_sowf.py` | `8eacbf7` + 3 file sửa chưa commit | Không rõ (chỉ còn CSV curve ep30) | Không rõ |
| **Chiến dịch Phương án 1 (`tam04`, `tam12` đang chạy)** | `chung/swgcd_icml_campaign_20261229/modal_p1_campaign.py` | `81d6093` + 2 file `M` | Live trên Modal `tam04`, `tam12` | Đang bật `--save_ckpt` (`last.pt`, chỉ dùng `last.pt` cho bảng chính!) |
