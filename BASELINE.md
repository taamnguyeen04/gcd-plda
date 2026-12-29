# BASELINE_CHUNG — Commit gốc chung cho 3 hướng GCD (`ood`, `mng`, `plda`)

Tài liệu này khóa các **commit gốc sạch** chưa chứa thay đổi của riêng hướng nào (`ProtoTail`, `OOD`, `MNG`, `PLDA`, `Cap-Ward`, `SW-GCD`), để ba repo `D:\gcd-hosts\gcd-ood`, `D:\gcd-hosts\gcd-mng`, `D:\gcd-hosts\gcd-plda` cùng xuất phát từ một mốc chung.

## 1. Bốn repo mô hình gốc

| Mô hình | Repo nguồn trên máy | Commit gốc | Nhánh nguồn tương ứng | Lý do chọn |
|---|---|---|---|---|
| **BaCon** | `D:\gcd-hosts\BaCon` | `f602de5a` | trước nhánh `main` (`8fc987fa`) | Kiểm tra `git diff f602de5a..8fc987fa` phát hiện `8fc987fa` **không sạch** (đã chứa `5936cb8e Add multi-prototype, fix pseudo-label test leakage`, `e71eac6c Mode 1/2 pseudo-labeling`, `86e4fed4 A4 logit-adjust + A1 momentum teacher`, code/tài liệu `ProtoTail`). `f602de5a` là bản BaCon gốc sạch: không có từ khóa `proto/ood/mng/plda/ward/sowf/swgcd`, không có file > 50 MB. |
| **SimGCD** | `D:\gcd-hosts\SimGCD` | `f843f27` | `upstream/main` | Bản gốc sạch từ `CVMI-Lab/SimGCD`, chưa có các chỉnh sửa dự án (`main` `3b2edaf` đã có Modal/dataloader tùy chỉnh). |
| **Alo_SelEx** | `D:\gcd-hosts\Alo_SelEx` | `d8107b5` | `main` / `upstream/main` (tag `v2.0`) | Bản gốc sạch từ `SarahRastegar/SelEx` (PR #12), chưa có `selex-prototail-v1` hay `herb-proto-ablation`. |
| **Alo_SEAL** | `D:\gcd-hosts\Alo_SEAL` | `d49f3c5` | `upstream/main` | Bản gốc sạch từ `Visual-AI/seal`, trước commit `d0d256a` (`feat: add PLDA, Cap-Ward (CW), SW-GCD (sowf_a6000)`). |

> **Lưu ý:** Thư mục `D:\gcd-hosts\ProtoTail` không tồn tại như một repo riêng. `Alo_SEAL` được dùng làm repo mô hình thứ 4.

## 2. Nền trainer chung (tham chiếu lịch sử)

- **Repo:** `D:\gcd-hosts\SimGCD`
- **Worktree:** `D:\gcd-hosts\research_redesign\a6000_worktree`
- **Nhánh:** `sowf-a6000-v1`
- **Commit:** `81d6093` (`feat: save last.pt, best_du.pt, and best_test.pt checkpoints across SimGCD, BaCon, and SelEx trainers`)
- **2 file đang sửa chưa commit ở `a6000_worktree`:**
  1. `sowf_a6000/modal_sowf_t4.py`
  2. `sowf_a6000/train_simgcd_killtest.py`
- **Thư mục untracked ở `a6000_worktree`:** `build_kaggle_sowf/`

*(Ghi chú: do 2 file sửa chưa commit ở trên, `v14/01_make_worktree.py` hiện không còn tái tạo lại `v14/worktree_v8` từ `a6000_worktree` một cách tự động; các hướng cần giữ bản `worktree` lịch sử của mình nguyên trạng.)*
