# gcd-plda — Repo độc lập cho hướng PLDA / SOWF + Cap-Ward + SW-GCD

Repo này tách riêng toàn bộ mã nguồn của hướng **PLDA + Cap-Ward + SW-GCD** khỏi `D:\gcd-hosts` để 3 hướng nghiên cứu (`gcd-ood`, `gcd-mng`, `gcd-plda`) độc lập hoàn toàn.

## Các lượt đang chạy song song tại thời điểm tạo repo (30/12/2026)
- **`tam04` (`ap-87etcyduhIfHN0XkbMC1AE`, 10 run `SimGCD × Aircraft IR10`, 100 ep):** đang chạy bằng code `a6000_worktree` (`81d6093` + 2 file `M`) và `swgcd_icml_campaign_20261229/modal_p1_campaign.py` (không sửa khi đang chạy).
- **`tam12` (`ap-qIG5QJ90qwChGuXeQwHoqX`, 10 run `BaCon × Aircraft IR10, anchor_alpha=0.0`, 100 ep):** đang chạy cùng code trên.
- *(Khi xong sẽ thêm kết quả bằng một commit riêng.)*

## Cấu trúc repo
- `BaCon/` — bản gốc sạch (`f602de5a`) để đối chiếu.
- `SimGCD/` — bản gốc sạch (`f843f27`, `upstream/main`) để đối chiếu.
- `Alo_SelEx/` — bản gốc sạch (`d8107b5`, `upstream/main` tag `v2.0`) để đối chiếu.
- `Alo_SEAL/` — bản gốc sạch (`d49f3c5`, `upstream/main`) để đối chiếu.
- `chung/a6000_worktree/` — toàn bộ file Git theo dõi ở commit `81d6093` (commit trước), sau đó commit riêng 2 file sửa chưa commit (`modal_sowf_t4.py`, `train_simgcd_killtest.py`).
- `chung/Alo_SEAL_plda/` — toàn bộ file Git theo dõi của `Alo_SEAL` ở commit `8eacbf7` (commit trước), sau đó commit riêng 3 file sửa chưa commit.
- `chung/kaggle_da_chay/` — 8 file `run_script.py` duy nhất trích từ `build_kaggle_sowf/`.
- `chung/icml_investigation_20261228/`, `chung/investigation_v3/`, `chung/swgcd_icml_campaign_20261229/` — code/kết quả kiểm định V1–V3 và launcher Phương án 1 (đã loại trừ file nhị phân lớn `.pt/.pth/.npz/.zip`/ảnh, ghi đầy đủ vào `docs/FILE_NGOAI_GIT.csv`).
- `chung/chay_va_luu.py` — wrapper dùng lại từ `gcd-mng`.
- `docs/` — báo cáo chính, bảng kết quả nhỏ, `BANG_NAO_CODE_NAO.md` và `FILE_NGOAI_GIT.csv`.

## Quy tắc chọn checkpoint
- **Bảng chính luôn dùng epoch cuối (`final_metrics` / `last.pt`).** Không dùng `best_test.pt` (rò rỉ GT Test) hay `best_du.pt` (chọn theo `DU PLDA+CW` có dùng nhãn `D_U`) cho bảng chính.

## Môi trường
- Python: `D:\gcd-hosts\venv-hosts\Scripts\python.exe`
- Mốc commit gốc chung: [BASELINE.md](BASELINE.md)
