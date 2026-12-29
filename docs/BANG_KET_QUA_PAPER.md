# Bảng Kết Quả Chính Cho Paper (`PLDA / SOWF + Cap-Ward + SW-GCD`)

*Quy ước: **in đậm** là giá trị tốt nhất, <u>gạch chân</u> là giá trị tốt thứ hai trong từng cột (riêng cột lỗi `N→K`, `N→N` thì nhỏ hơn là tốt hơn). Tất cả số liệu là Macro Accuracy (%) trên `DINOv2 ViT-B/14`.*

---

## Bảng 1. Kết quả chính trên `FGVC-Aircraft-100 (IR=10)` — Domain-Shift (`SimGCD`, 100 epoch)

| Phương pháp | Seeds | `HEAD All` | `RAW+KM All` | `RAW+KM Old` | `RAW+KM New` | `PLDA+CW All` | `PLDA+CW Old` | `PLDA+CW New` | `D_U PLDA+CW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L2-SP | 1 | 36.98 | 27.39 | 30.66 | 24.12 | 46.29 | 54.49 | 38.09 | 40.92 |
| Raw-Cal | 1 | 40.29 | 36.52 | 42.06 | 30.98 | 49.96 | 56.73 | 43.19 | 42.66 |
| Shuffled-Known | 3 | 41.47 ± 1.43 | 38.96 ± 1.02 | 36.75 | 41.17 | 50.93 ± 2.04 | 54.40 | 47.47 | 45.25 ± 1.83 |
| CloSeR-reimpl | 1 | 44.47 | 42.43 | 46.58 | 38.28 | 49.72 | 52.27 | 47.17 | 45.17 |
| Host LR=0.2 | 1 | 43.38 | 46.75 | 49.70 | 43.80 | <u>52.60</u> | 54.22 | <u>50.98</u> | 44.36 |
| Within-Only ($\Sigma_W^{-1/2}$) | 3 | <u>50.51 ± 2.39</u> | <u>53.28 ± 2.51</u> | <u>58.57</u> | <u>47.99</u> | 52.52 ± 2.77 | <u>57.77</u> | 47.27 | <u>48.89 ± 2.57</u> |
| **SW-GCD (Dual-Pow)** | 3 | **52.47 ± 1.65** | **54.69 ± 0.76** | **60.17** | **49.21** | **56.49 ± 1.36** | **60.20** | **52.78** | **52.25 ± 1.15** |

*Tham chiếu `BaCon` trên `FGVC-Aircraft-100 (IR=10)` (`s1`, `anchor_alpha=0.0`, 100 ep): Plain → SW-GCD tăng `HEAD` `39.53 → 48.28`, `RAW+KM` `41.88 → 52.76` (`New: 36.28 → 48.08`, `uFew: 30.22 → 51.84`), `PLDA+CW` `48.52 → 54.46` (`New: 42.29 → 52.42`), `D_U` `43.25 → 48.49`.*

---

## Bảng 2. Kết quả trên `CIFAR-100 (IR=50)` — Tương tác `Host × SW-GCD` (100 epoch)

### 2a. Host `BaCon` (3 seed ghép cặp `s0–s2`)

| Phương pháp | `HEAD All` | `RAW+KM All` | `RAW+KM Old` | `RAW+KM New` | `PLDA+CW All` | `PLDA+CW Old` | `PLDA+CW New` | `PLDA+CW uFew` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw-Cal | **70.63 ± 1.41** | 70.52 ± 0.24 | 69.76 | 73.53 | 80.62 ± 0.14 | 80.97 | **79.24** | **83.71** |
| Within-Only | <u>70.04 ± 0.95</u> | 77.61 ± 0.14 | 78.42 | 74.40 | 80.72 ± 0.17 | 81.72 | 76.72 | 78.97 |
| SW-GCD (Dual-Pow) | 69.94 ± 1.09 | **78.34 ± 0.20** | **79.16** | <u>75.03</u> | <u>81.18 ± 0.67</u> | <u>81.78</u> | <u>78.76</u> | <u>80.63</u> |
| Host LR=0.2 | 67.73 ± 0.22 | <u>78.21 ± 0.80</u> | <u>78.87</u> | **75.58** | **81.56 ± 0.15** | **82.36** | 78.35 | 72.99 |

### 2b. Host `SimGCD` (đổi chéo `s0`)

| Phương pháp | `HEAD All` | `RAW+KM All` | `RAW+KM Old` | `RAW+KM New` | `PLDA+CW All` | `PLDA+CW Old` | `PLDA+CW New` | `D_U PLDA+CW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Host Default | 59.96 | 68.94 | 72.08 | 56.38 | 69.48 | 74.22 | 50.53 | 54.26 |
| Host LR=0.2 | 62.56 | 71.82 | 75.21 | 58.25 | 74.97 | 76.84 | 67.48 | 57.17 |
| Raw-Cal | 63.27 | 71.45 | 71.44 | 71.50 | 78.85 | 79.95 | 74.45 | 64.91 |
| Within-Only | <u>63.43</u> | **80.26** | **80.76** | **78.25** | <u>79.93</u> | <u>81.14</u> | <u>75.08</u> | <u>67.37</u> |
| SW-GCD (Dual-Pow) | **65.24** | <u>77.87</u> | <u>78.33</u> | <u>76.05</u> | **82.19** | **82.33** | **81.63** | **68.66** |

---

## Bảng 3. Đối chứng Novelty với `RCA (2005)` & `XQDA (2015)` (`Aircraft_ep0`, Offline K-Means)

| Phương pháp | `KM All` | `KM Old` | `KM New` | `KM uFew` | `ARI New` |
|---|---:|---:|---:|---:|---:|
| Raw | 20.3 | 21.5 | 19.1 | 16.6 | 12.6 |
| Total ZCA (không nhãn) | 25.4 | 23.1 | 27.6 | 27.2 | 17.7 |
| RCA (JMLR 2005) | 37.6 | 40.3 | 34.9 | 37.4 | 34.8 |
| RCA + OAS | 39.3 | 44.6 | 34.0 | 19.0 | 37.4 |
| XQDA Known-Only (CVPR 2015) | <u>42.5</u> | **49.4** | 35.7 | <u>39.6</u> | **47.1** |
| SW Dual-Pow ($\beta=0.2$) | 41.1 | 42.4 | <u>39.8</u> | 37.5 | 38.1 |
| **SW Wiener ($\beta=0$, Open-World)** | **44.5** | <u>46.6</u> | **42.4** | **43.8** | <u>44.0</u> |

---

## Bảng 4. Chứng minh cơ chế — Ranking vs Entropy (`B4-Swap`) & Truyền sang Raw Student (`B4-Offline`)

### 4a. Hoán đổi 4 chiều Ranking vs Entropy (`Aircraft IR10`, ep 15 — **metric: `purity@5`, KHÔNG phải clustering accuracy**)

| Cấu hình Teacher | Entropy $H_t$ | `pur@5 Old` | `pur@5 New` | `N→K` ↓ | `N→N` ↓ |
|---|---:|---:|---:|---:|---:|
| Raw-Cal | 2.667 | 15.39 | 32.39 | 25.0 | 42.6 |
| Raw-Rank + Spectral-Probs | 3.307 | 16.94 | 35.20 | 24.1 | 40.7 |
| Host No-SRD (SimGCD) | — | 27.14 | 48.77 | 14.4 | 36.8 |
| Spectral-Rank + Raw-Probs | 2.667 | <u>35.44</u> | <u>56.09</u> | **13.3** | <u>30.6</u> |
| **Spectral Dual-Pow** | 3.307 | **35.79** | **56.96** | <u>13.5</u> | **29.5** |

*(Lưu ý: các số trên là `k-NN purity@5` ở epoch 15, không phải `clustering ACC`. Tỷ lệ ~`96.5%` = `(56.09 − 32.39) / (56.96 − 32.39)` là phần phục hồi **so riêng với `Raw-Cal`** trong bối cảnh này; so với `Host No-SRD = 48.77`, mức tăng thêm là `+7.32 pp` / `+8.19 pp` `purity@5`.)*

### 4b. Truy vết từng mẫu sang Raw Student (`1.665` ảnh Novel Aircraft, **0 filter lúc test**)

| Raw Student (100 ep) | `1-NN New` | Sửa đúng `W→R` (`n=401`) | Giữ đúng `R→R` (`n=651`) | Vượt Teacher `W→W` (`n=560`) |
|---|---:|---:|---:|---:|
| Raw-Cal | 56.52 | 51.4 | <u>87.4</u> | 24.3 |
| CloSeR-reimpl | 58.20 | 55.6 | 82.9 | 32.5 |
| Host LR=0.2 | 62.88 | 67.3 | 84.6 | 36.6 |
| Within-Only | <u>64.20</u> | <u>69.3</u> | 81.1 | <u>41.2</u> |
| **SW-GCD (Dual-Pow)** | **71.71** | **78.6** | **92.0** | **45.0** |

*(Tham chiếu: `Frozen DINOv2 = 42.28%`, `Teacher Dual-Pow ep0 = 63.18%` — Raw Student vượt chính Teacher ep0 `+8.53 pp`.)*

---

## Bảng 5. Chẩn đoán nhân quả hàm Loss — Leave-One-Out trên `SimGCD` (`CIFAR-100 IR50`, 2 seed × 15 ep)

| Biến thể Leave-One-Out | `pur@5 Old` | `pur@5 New` | `N→K` ↓ | `N→N` ↓ |
|---|---:|---:|---:|---:|
| Full SimGCD | 78.58 | 72.33 | 23.10 | 4.60 |
| Full − CE | 73.82 | 69.63 | 25.40 | 4.95 |
| Full − Self-Distill | 77.54 | 71.03 | 23.95 | 5.00 |
| Full − Me-Max | 78.26 | 69.96 | 23.35 | 6.65 |
| Full − InfoNCE | <u>79.48</u> | <u>74.06</u> | <u>22.05</u> | <u>3.90</u> |
| **Full − SupCon** | **80.65** | **77.28** | **18.95** | **3.75** |

*(Tham chiếu: `rand_layerwise` cùng bước nhảy đạt `Old 79.45 / New 83.72 / N→K 13.55`; trên Official Dual-Branch `BaCon` có EMA `dist_prior` thật, `bacon_cl_no_pseudo` sụp `83.88 → 58.53%`.)*
