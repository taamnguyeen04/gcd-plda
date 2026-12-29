# Cẩm Nang Giải Thích Ý Tưởng, Toán Học & Quy Trình Thực Nghiệm ICML (Từ Số 0 Đến Báo Cáo Thầy & Viết Paper)

> **Mục tiêu tài liệu này:** Giải thích lại **toàn bộ dự án nghiên cứu Long-Tailed GCD** bằng ngôn ngữ đời thường, ví dụ số tính nhẩm được, giải nghĩa từng ký hiệu toán học & thuật ngữ tiếng Anh, lý do đằng sau từng thí nghiệm `E1 → E5`, kèm **kịch bản trình bày 5 phút cho thầy** và **khung ghép thành bài báo ICML**.

---

## Phần 1. Hiểu Toàn Bộ Ý Tưởng Trong 2 Phút (Ngôn Ngữ Đời Thường)

### 1.1. Bài toán Long-Tailed GCD là gì?
Hãy tưởng tượng bạn là nhà sinh vật học có một chiếc kính lúp AI rất thông minh (ví dụ **DINOv2** — một *Foundation Model* đã học nhìn hàng trăm triệu bức ảnh). Bạn cần phân loại 100 loài máy bay (hoặc 200 loài chim), trong đó:
- **50 loài đã biết tên (Known classes — tập $D_L$):** bạn có ảnh **kèm nhãn tên loài**.
- **50 loài hoàn toàn mới (Novel classes):** nằm lẫn lộn trong kho ảnh **không có nhãn ($D_U$)** cùng với ảnh của 50 loài đã biết.
- **Đuôi dài (Long-Tailed — LT):** thực tế tự nhiên không bao giờ đều nhau; có loài rất phổ biến (50–100 ảnh, gọi là **Head / Many**), có loài cực hiếm chỉ có 2–5 ảnh (gọi là **Tail / Few**).

**Nhiệm vụ của GCD (Generalized Category Discovery):** Từ $D_L$ (có nhãn) và $D_U$ (không nhãn), vừa nhận đúng các loài cũ (**Old**), vừa tự gom cụm phát hiện ra các loài mới (**New**), đặc biệt không được bỏ sót các loài hiếm ở đuôi (**Few**).

### 1.2. Tại sao cách làm chuẩn hiện nay bị "bệnh", và ý tưởng của chúng ta khác gì?
Các phương pháp hiện tại (`SimGCD`, `BaCon`, `SEAL`) mặc định đem mạng DINOv2 đi **fine-tune** (huấn luyện tinh chỉnh block cuối cùng) bằng cách kết hợp:
- Nhánh có giám sát trên $D_L$ (ép ảnh của 50 loài Known phải tách thật xa nhau và bám chặt vào 50 tâm Known),
- Nhánh tự giám sát trên $D_U$ (tự đoán nhãn giả và ép xác suất phân bố đều bằng hàm `Me-Max`).

**Nghịch lý phát hiện được:**
1. Trên những bộ dữ liệu mà DINOv2 vốn đã nhìn rất tốt từ đầu (**Near-Pretrain**, như `ImageNet-100-LT`, `CIFAR-100-LT`), hễ bạn bấm nút train tinh chỉnh thì **chỉ sau 10 epoch đầu, độ chính xác trên loài mới (Novel) rớt thảm hại (`-6.6` đến `-15.6 pp`)** — tệ hơn cả lúc đứng yên không train!
2. Ngược lại, trên những bộ dữ liệu chuyên ngành mà DINOv2 lúc đầu còn mù mờ (**Domain-Shift**, như `FGVC-Aircraft`, `Herbarium-19`), bạn **bắt buộc phải train** thì mạng mới học được chi tiết máy bay/thực vật — nhưng train mạnh quá lại làm hư loài mới!

**Điểm khiến bài báo này đạt chuẩn hội nghị hàng đầu (ICML) thay vì chỉ là "ghép mẹo cho lên điểm":**
Chúng ta không đoán mò. Chúng ta đi theo đúng quy trình bác sĩ khoa học 5 bước:

```mermaid
flowchart LR
    A["E1: Chẩn đoán bệnh độc lập\n(Lỗi ở đặc trưng trước khi gom cụm)"] --> B["E2: Chứng minh nguyên nhân nhân quả\n(Hướng Gradient Known + Thiếu mẫu/Lệch)"]
    B --> C["E3: Khám phá không gian nhiễu chung\n(Ma trận Sigma_W từ Known cô lập nhiễu cho Novel)"]
    C --> D["Lý thuyết: 2 Mệnh đề Toán học\n(Chứng minh MMSE + tiên đoán giới hạn ít mẫu)"]
    D --> E["E4 & E5: Giải pháp SW-GCD + Cap-Ward\n(3-Seed, 3-Backbone, Unknown-K & Ranh giới trung thực)"]
```

---

## Phần 2. Từ Điển Ký Hiệu Toán Học & Thuật Ngữ (Tra Nhanh Khi Đọc/Viết)

### 2.1. Bảng Ký Hiệu Toán Học

| Ký hiệu | Đọc là gì | Ý nghĩa đời thường trong bài |
|---|---|---|
| $D_L, D_U$ | Tập có nhãn / Tập không nhãn | $D_L$ chỉ chứa lớp Known có nhãn; $D_U$ chứa lẫn cả Known và Novel không nhãn |
| $K, C$ | Số lớp Known / Tổng số lớp | Ví dụ `Aircraft`: $K=50$ lớp đã biết, $C=100$ tổng cộng (tức 50 lớp mới) |
| $\hat{K}$ | Số lớp ước lượng (Unknown-$K$) | Khi thực tế không biết đúng $C$, ta thử đoán lệch từ $0.8C$ đến $1.2C$ |
| $z = f_\theta(x) \in \mathbb{S}^{d-1}$ | Vector đặc trưng đã chuẩn hóa L2 | Mỗi bức ảnh $x$ đi qua ViT biến thành 1 vector dài $d$ chiều ($d=768$ với DINO, $512$ với CLIP) có độ dài bằng đúng $1$ (nằm trên mặt cầu đơn vị $\mathbb{S}^{d-1}$) |
| $\mu_c$ | Tâm lớp (Class centroid) | Vector trung bình đại diện cho loài thứ $c$ |
| $\Sigma_W$ | Hiệp phương sai **nội lớp** (Within-class covariance) | Đo độ biến thiên của ảnh **trong cùng 1 loài** (ánh sáng, nền, góc chụp). Chỉ tính từ $D_L$ (0 dùng nhãn Novel!) |
| $\Sigma_T$ | Hiệp phương sai **toàn phần** (Total covariance) | Đo độ biến thiên của **tất cả ảnh $D_L \cup D_U$** (gồm cả nhiễu lẫn sự khác biệt giữa mọi loài Known + Novel) |
| $\Sigma_B^{\text{all}}$ | Hiệp phương sai **liên lớp mở** (Open-world between-class) | Phần chênh lệch $\Sigma_T - \Sigma_W$: chính là sự khác biệt giữa tâm của **tất cả** các loài (cả cũ lẫn mới!) |
| $\gamma_j$ | Trị riêng tổng quát thứ $j$ | Tỷ số $\frac{\text{Phương sai tổng}}{\text{Phương sai nhiễu}}$ theo trục $u_j$. Nếu $\gamma_j \le 1$ thì trục đó toàn nhiễu; $\gamma_j$ càng lớn thì tín hiệu phân loại càng mạnh |
| $Q_1, Q_2, Q_3, Q_4$ | 4 nhóm tứ phân vị theo $\gamma$ | Chia 768 chiều thành 4 nhóm từ $\gamma$ thấp nhất ($Q_1$: nhiễu nhất) đến cao nhất ($Q_4$: tín hiệu rõ nhất) |
| $g_\beta(\gamma)$ | Hàm lọc phổ **Dual-Pow** | Hệ số nhân vào từng trục $u_j$ để xóa trục nhiễu ($\gamma \le 1 \Rightarrow 0$) và hãm nhẹ trục lớp đông ảnh nhờ mũ $-\beta$ ($\beta=0.2$) |
| $\rho_{\text{OAS}}$ | Hệ số co rút OAS | Hệ số trộn $\hat{\Sigma}_W$ với ma trận đơn vị $I$ để tránh ma trận bị méo/không nghịch đảo được khi ít ảnh |
| $N_{\text{eff}}$ | Bậc tự do hiệu dụng | Tổng số mẫu dư $\sum_{k}(n_k - 1)$ dùng để ước lượng $\Sigma_W$. $N_{\text{eff}}$ càng nhỏ, $\hat{\Sigma}_W$ càng nhiễu |
| $\|\Delta \theta\|_2$ | Chuẩn L2 độ trôi trọng số | Tổng độ lớn thay đổi của tham số mô hình so với lúc khởi tạo `ep0` |

### 2.2. Bảng Thuật Ngữ Thí Nghiệm & Tên Các Phương Pháp Đối Chứng

| Thuật ngữ | Nghĩa & Vai trò trong bài báo |
|---|---|
| **`pur@5` (5-NN Purity)** | Lấy 5 ảnh gần nhất của 1 ảnh test trong không gian đặc trưng thô: bao nhiêu % cùng loài thật? **Ưu điểm:** đo chất lượng đặc trưng **trước khi gom cụm**, không bị ảnh hưởng bởi K-Means hay Head |
| **`LOO Margin`** | Khoảng cách từ 1 ảnh Novel tới tâm loài thật của nó trừ đi khoảng cách tới tâm loài Known gần nhất (Leave-One-Out). Margin $> 0$: tách tốt; Margin $< 0$: bị hút sang loài khác |
| **`N→K` Encroachment** | Hiện tượng "Known nuốt Novel": ảnh của lớp mới bị gán nhầm sang nhãn của lớp đã biết |
| **`HEAD`** | Đầu phân loại tuyến tính gắn sẵn của mô hình (`SimGCD / BaCon / SEAL`) |
| **`RAW+KM`** | Chạy `K-Means` trực tiếp trên vector đặc trưng thô (không qua bộ lọc PLDA) |
| **`RAW+CW`** | Chạy gom cụm `Cap-Ward` (tách $2K$ cụm rồi gộp về $K$ có trần kích thước) trên đặc trưng thô |
| **`PLDA+CW`** | Lọc đặc trưng bằng bộ lọc phổ mở (`Dual-Pow` / Open-World PLDA) rồi gom cụm bằng `Cap-Ward` (**Module 1**) |
| **`SW-GCD`** | *Spectral Open-World Guided Training* (**Module 2**): dùng quan hệ ảnh trong không gian đã lọc $T$ làm "thầy giáo" chưng cất quan hệ lúc huấn luyện |
| **`Within-Only` (`w_nuis`)** | Đối chứng chỉ khử nhiễu $\Sigma_W^{-1/2}$, **bỏ qua** phổ mở $\Sigma_T$ |
| **`Total ZCA`** | Đối chứng làm trắng toàn bộ $\Sigma_T^{-1/2}$ (không phân biệt nhiễu vs tín hiệu) |
| **`Shuffled-Known`** | Đối chứng **tráo ngẫu nhiên nhãn `y_lab`** trước khi tính $\Sigma_W$ — kiểm tra xem nhãn Known đúng có thật sự quan trọng không |
| **`Random-Basis`** | Đối chứng giữ **y hệt dãy hệ số co giãn trị riêng** của `Dual-Pow` nhưng xoay sang **hệ trục ngẫu nhiên** — bác bỏ giả thuyết "tăng chỉ do co phổ ngẫu nhiên" |
| **`Raw-Cal`** | Chưng cất quan hệ trên đặc trưng **thô** ($T = I$, có cân chỉnh nhiệt độ $\tau$ công bằng) — bỏ hẳn $\Sigma_W$ |
| **`L2-SP Feature Anchor`** | Baseline chống quên kinh điển: ép trực tiếp vector đặc trưng $z_t$ không được rời xa $z_0$ ở `ep0` |
| **`CloSeR` (ECCV 2026)** | Đối thủ SOTA gần nhất: huấn luyện thầy giáo closed-set trên $D_L$ rồi chưng cất quan hệ vào GCD |
| **`Matched-N Balanced`** | Kiểm soát khoa học: lấy tập cân bằng nhưng **cắt giảm đúng bằng tổng số ảnh** của tập Long-Tail (`635/1149`) để tách rạch ròi "ít ảnh" vs "lệch phân bố" |
| **`NMI` / `ARI`** | Hai thước đo chất lượng gom cụm chuẩn (không phụ thuộc số cụm dự đoán có khớp đúng $K$ hay không), dùng cho bài test **Unknown-$K$** |

---

## Phần 3. Giải Thích Toàn Bộ Công Thức Toán Bằng Ví Dụ Tính Nhẩm Được

### 3.1. Tại sao chỉ từ lớp Known ($D_L$) lại lọc được nhiễu cho lớp Novel chưa từng thấy?

Giả sử mỗi bức ảnh loài chim được mô tả đơn giản chỉ bằng **2 con số** $z = (x_1, x_2)$:
- **Trục $x_1$ = Độ sáng & góc chụp (Nhiễu chung):** Ảnh cùng 1 loài chim có thể chụp lúc nắng gắt hoặc lúc râm mát, nên độ trải rộng **trong cùng 1 loài** rất lớn: phương sai nội lớp $\sigma_{W,1}^2 = 10$. Vì mọi loài chim đều chịu cùng kiểu nắng/mưa như nhau, tổng độ trải rộng trên toàn kho ảnh cũng là $\sigma_{T,1}^2 = 10$.
- **Trục $x_2$ = Hình dạng mỏ & màu lông (Tín hiệu loài):** Ảnh cùng 1 loài có mỏ rất giống nhau nên phương sai nội lớp nhỏ: $\sigma_{W,2}^2 = 1$. Nhưng giữa 100 loài chim (cả 50 loài cũ lẫn 50 loài mới trong $D_U$), hình dạng mỏ rất khác nhau nên tổng phương sai trên $D_L \cup D_U$ rất lớn: $\sigma_{T,2}^2 = 25$.

Bây giờ, ta lập phương trình mô hình hỗn hợp Gaussian thế giới mở:
$$
\Sigma_T = \Sigma_W + \Sigma_B^{\text{all}}
$$
Trong đó:
- $\Sigma_W$ đo từ **$D_L$** (biết được $\sigma_{W,1}^2 = 10$, $\sigma_{W,2}^2 = 1$).
- $\Sigma_T$ đo từ **$D_L \cup D_U$** (không cần bất kỳ nhãn Novel nào! Biết được $\sigma_{T,1}^2 = 10$, $\sigma_{T,2}^2 = 25$).

Tiếp theo ta tính **tỷ số phương sai tổng trên phương sai nhiễu** (chính là **trị riêng tổng quát** $\gamma_j$ của ma trận $M = \Sigma_W^{-1/2} \Sigma_T \Sigma_W^{-1/2}$):
$$
\gamma_j = \frac{u_j^\top \Sigma_T u_j}{u_j^\top \Sigma_W u_j} = 1 + \underbrace{\frac{u_j^\top \Sigma_B^{\text{all}} u_j}{u_j^\top \Sigma_W u_j}}_{\text{SNR}_j^{\text{all}} \ge 0}
$$
Thay số ví dụ 2 chiều của chúng ta vào:
- Ở trục nhiễu ánh sáng $x_1$: $\gamma_1 = \frac{10}{10} = 1.0 \implies \text{SNR}_1 = 1 - 1 = 0$ (**0% tín hiệu loài, 100% nhiễu chung** → vứt bỏ!).
- Ở trục hình dạng mỏ $x_2$: $\gamma_2 = \frac{25}{1} = 25.0 \implies \text{SNR}_2 = 25 - 1 = 24$ (**tín hiệu cực sạch** → giữ lại!).

> **Điểm vi diệu cần nhấn mạnh khi báo cáo thầy:**
> Ngay cả khi loài chim thứ 51 (loài Novel) có 1 kiểu màu lông đặc biệt mà 50 loài Known không có, miễn là nhiễu ánh sáng/góc chụp trên nó giống nhiễu của 50 loài Known ($\Sigma_W^{\text{novel}} \approx \Sigma_W^{\text{known}}$), thì trục màu lông mới đó vẫn tạo ra phương sai lớn trong $\Sigma_T$ (vì ảnh loài 51 có mặt trong $D_U$!) nên $\gamma$ của nó vẫn lớn hơn $1$ và **được bảo toàn tự động mà không cần 1 nhãn Novel nào!**

---

### 3.2. Công thức bộ lọc phổ Wiener & Dual-Pow ($T$ và $g_\beta(\gamma)$)

Sau khi tìm được các trục riêng $U = [u_1, \dots, u_d]$ và các trị riêng $\gamma_1 \le \dots \le \gamma_d$, phép chiếu biến đổi đặc trưng có dạng:
$$
T = \Sigma_W^{-1/2} \, U \, \operatorname{diag}\big(g(\gamma_1), \dots, g(\gamma_d)\big) \, U^\top,
\qquad
z_{\text{filtered}} = \frac{(z - \bar{\mu}) T}{\|(z - \bar{\mu}) T\|_2}
$$

Hãy hiểu trực giác của từng công thức hàm lọc $g(\gamma)$:

1. **Bộ lọc Wiener tối ưu theo nghĩa Bayes / MMSE (Mệnh đề 2):**
$$
g_{\text{Wiener}}(\gamma_j) = \sqrt{\max\!\left(0, \, 1 - \frac{1}{\gamma_j}\right)}
$$
   - Thay $\gamma_1 = 1.0$ (nhiễu): $g_{\text{Wiener}}(1) = \sqrt{1 - 1} = 0$ → **xóa sạch trục nhiễu!**
   - Thay $\gamma_2 = 25.0$ (tín hiệu mạnh): $g_{\text{Wiener}}(25) = \sqrt{24/25} = 0.98$ → **giữ gần như nguyên vẹn!**
   - Thay $\gamma_3 = 2.0$ (tín hiệu yếu, một nửa là nhiễu): $g_{\text{Wiener}}(2) = \sqrt{0.5} \approx 0.71$ → **giảm nhẹ độ tin cậy một cách mượt mà**.
   - **Ý nghĩa toán học (Mệnh đề 2):** Trong không gian đã làm trắng nhiễu, nếu tâm lớp có phương sai tiên nghiệm $\tau_j^2 = \gamma_j - 1$, thì ước lượng kỳ vọng hậu nghiệm ít sai số bình phương nhất (MMSE) chính xác là $\frac{\gamma_j - 1}{\gamma_j} = 1 - \frac{1}{\gamma_j}$! Lấy căn bậc hai để tích vô hướng giữa 2 ảnh khớp đúng với độ tương đồng hậu nghiệm PLDA.

2. **Bộ lọc Dual-Pow (bản mở rộng chuyên trị Long-Tail):**
$$
g_{\beta}(\gamma_j) = \gamma_j^{-\beta}\sqrt{\max\!\left(0, \, 1 - \frac{1}{\gamma_j}\right)}, \qquad (\beta = 0.2)
$$
   - **Tại sao cần thêm $\gamma_j^{-0.2}$?** Ở bài toán đuôi dài, các lớp **Head** chiếm rất nhiều ảnh trong $D_U$, khiến một vài trục đặc trưng của lớp Head có $\gamma$ khổng lồ (ví dụ $\gamma_{\text{head}} = 400$), trong khi trục phân biệt lớp **Tail** chỉ có $\gamma_{\text{tail}} = 5$. Nếu dùng Wiener thuần ($\beta=0$), các trục Head lấn át hoàn toàn khoảng cách cosine.
   - Nhân thêm $\gamma_j^{-0.2}$: với $\gamma = 400$ thì $400^{-0.2} \approx 0.30$ (hãm bớt độ phình của Head), còn với $\gamma = 5$ thì $5^{-0.2} \approx 0.72$ (ưu tiên bảo vệ lớp hiếm Tail!).

3. **Ước lượng $\hat{\Sigma}_W$ cân bằng lớp + Co rút OAS (và Giới hạn ít mẫu — Mệnh đề 2):**
$$
\hat{\Sigma}_W = \frac{\sum_{k=1}^K w_k \, \hat{\Sigma}_k}{\sum_{k=1}^K w_k}, \qquad w_k = \frac{n_k - 1}{(n_k - 1) + m},
\qquad
\hat{\Sigma}_W^{\text{reg}} = (1 - \rho)\hat{\Sigma}_W + \rho \bar{\sigma}^2 I_d
$$
   - **Tại sao có trọng số $w_k$?** Nếu không chia theo lớp, lớp Head 100 ảnh sẽ áp đảo hoàn toàn $\hat{\Sigma}_W$ so với lớp Tail 5 ảnh. Trọng số $w_k$ (Empirical Bayes, $m=5$) giúp các lớp đóng góp cân bằng hơn nhưng vẫn giảm trọng số của lớp quá ít mẫu (2–3 ảnh) để đỡ nhiễu.
   - **Tại sao có OAS Shrinkage $\rho$?** Khi số chiều $d = 768$ lớn mà tổng số mẫu ước lượng $N_{\text{eff}} = \sum_k (n_k - 1)$ nhỏ, ma trận hiệp phương sai mẫu sẽ bị sai số cỡ:
$$
\|\hat{\Sigma}_W - \Sigma_W\|_{\text{op}} = \mathcal{O}\!\left(\|\Sigma_W\|_{\text{op}} \sqrt{\frac{d}{N_{\text{eff}}}}\right)
$$
   - **Công thức này tiên đoán ĐÚNG ranh giới thất bại thực tế:** Khi $n_k$ quá nhỏ trên đa số lớp (ví dụ thử nghiệm cắt `Aircraft` còn $\le 5$ ảnh/lớp bị tụt `-3.75 pp`, hay `SEAL Herbarium-19` có tới `341` lớp Known cực ít mẫu nên `PLDA+CW` kém `RAW+CW` `-3.41 pp`), việc nghịch đảo $\hat{\Sigma}_W$ lại khuếch đại nhiễu ước lượng → lúc đó chỉ nên giữ `RAW+CW`!

---

### 3.3. Giải thích Mệnh đề 1: Tại sao Gradient lớp Known phá hủy lớp Novel nhanh hơn nhiễu ngẫu nhiên gấp 10 lần?

Hãy tưởng tượng một quả bóng (mặt cầu đơn vị $\mathbb{S}^{d-1}$ trong không gian 768 chiều):
- Giả sử 50 loài **Known** nằm chủ yếu trong mặt phẳng ngang ($P_{\text{kn}}$), còn 50 loài **Novel** cần thêm chiều thẳng đứng ($P_\perp$) để phân biệt nhau.
- **Trường hợp 1 — Nhiễu ngẫu nhiên có đúng cùng độ lớn $\|\Delta \theta\|_2 = r$:**
  Mạng ViT-B block cuối có tới $p \approx 7.1 \text{ triệu}$ tham số. Một cú đẩy ngẫu nhiên trong không gian 7 triệu chiều hầu như **vuông góc với mọi hướng quan trọng**, nên kỳ vọng làm lệch biên Novel bằng $0$ và phương sai nhỏ xíu cỡ $\mathcal{O}(r^2 / p)$!
  → **Thực nghiệm chứng minh:** Ở cùng chuẩn $L_2 = 24.1$, nhiễu ngẫu nhiên chỉ làm giảm Novel `pur@5` đúng **`-3.5 pp`** trên DINOv2 (`-0.1 pp` DINOv1, `+1.2 pp` CLIP).
- **Trường hợp 2 — Gradient có giám sát trên Known (`CE + SupCon`):**
  Hàm loss có nhãn chỉ quan tâm đẩy các lớp Known tách rộng ra trên mặt phẳng ngang $P_{\text{kn}}$, nên nó kéo dài thành phần ngang lên $(1 + \alpha)$ lần mà không giữ thành phần đứng $P_\perp$. Khi ta **chuẩn hóa L2** (chia vector cho độ dài mới $\sqrt{(1+\alpha)^2\|P_{\text{kn}}\tilde{z}\|^2 + \|P_\perp \tilde{z}\|^2}$), **thành phần đứng phân biệt các loài Novel lập tức bị nén co lại theo tỷ lệ:**
$$
\frac{\|P_\perp (z_n' - z_{n'}')\|_2}{\|P_\perp (z_n - z_{n'})\|_2} \approx \frac{1}{\sqrt{1 + (2\alpha + \alpha^2)\|P_{\text{kn}} z\|_2^2}} < 1
$$
  Đồng thời, mọi ảnh Novel nào hơi có nét giống 1 loài Known ($\langle z, \mu_{k^*}\rangle > 0$) lập tức bị kéo tuột về phía tâm loài Known đó (**xâm lấn `N→K` tăng vọt từ `17.6% → 46–49%`**!).
  → **Thực nghiệm chứng minh:** Chỉ sau **1 bước cập nhật duy nhất**, `Sup-Only` đã kéo tụt Novel `-3.5 pp` (SimGCD) / `-6.6 pp` (BaCon), và sau 5 epoch kéo sụp **`-35.8` đến `-39.5 pp`**!

---

### 3.4. Giải thích Giải pháp: `SW-GCD`, Hai Chế Độ, và `Cap-Ward`

1. **Tại sao `SW-GCD` thắng `L2-SP` (neo vector trực tiếp) và `Raw-Cal` (chưng cất thô)?**
   - `L2-SP` bắt $z_t \approx z_0$ → quá cứng nhắc, bóp nghẹt khả năng học đặc trưng mới ở miền Domain-Shift (`Aircraft` chỉ đạt `27.4 KM / 46.3 P+CW`).
   - `Raw-Cal` (hay `CloSeR`) giữ quan hệ hàng xóm trong không gian **thô** → vô tình **bảo tồn luôn cả nhiễu ánh sáng/nền** (`Aircraft`: `Raw-Cal 36.5 KM`, `CloSeR 42.4 KM`).
   - **`SW-GCD` (Module 2):** Lọc ảnh giáo viên qua bộ lọc phổ $T$ (chỉ giữ lại quan hệ ngữ nghĩa sạch, bỏ nhiễu $\gamma \le 1$) rồi dùng phân bố xác suất hàng xóm (KL divergence) để **neo cấu trúc quan hệ** của mạng sinh viên:
$$
\mathcal{L}_{\text{SW-GCD}} = \text{KL}\!\left(\operatorname{softmax}\!\left(\frac{S(T z_{\text{ref}})}{\tau_t}\right) \;\Big\|\; \operatorname{softmax}\!\left(\frac{S(z_{\text{student}})}{\tau_s}\right)\right)
$$
   - Kết quả trên `Aircraft`: **`Dual-Pow` vọt lên `54.7 KM / 56.5 P+CW`** (vượt `L2-SP +27.3 KM`, `Raw-Cal +18.2 KM`, `CloSeR +12.3 KM`!).

2. **Tự động phân 2 chế độ ở Epoch 0 không cần nhãn Novel (`Epoch-0 Known LOO 1-NN`):**
   - Trước khi train, chỉ lấy tập có nhãn $D_L$ tự kiểm tra độ chính xác 1-láng giềng gần nhất (Leave-One-Out):
     - Nếu `LOO 1-NN > 80%` (`IN100`, `C100`, `CUB`): DINOv2 đã hiểu miền này rất tốt (**Near-Pretrain**) → neo chặt vào bộ lọc $T_0$ ở epoch 0 (`anchor_alpha = 1.0`, không refresh).
     - Nếu `LOO 1-NN < 55%` (`Aircraft`, `Cars`, `Herbarium-19`): DINOv2 còn yếu (**Domain-Shift**) → làm mới bộ lọc $T_t$ mỗi 10 epoch (`anchor_alpha = 0.35`) để mạng vừa học đặc trưng mới vừa không bị lệch hướng.
   - Trên cả **7/7 tập dữ liệu**, hai vùng này cách nhau một khoảng trống sạch tới **`33.4 pp`** (Hình 5a)!

3. **Tại sao `Cap-Ward` (Module 1) chống được hiện tượng "đói tâm" trên đuôi dài?**
   - `K-Means` có thói quen cắt đều các cụm: gặp lớp Head 500 ảnh và lớp Tail 5 ảnh, `K-Means` thường chia đôi lớp Head (tốn 2 tâm) và gộp chung 2–3 lớp Tail vào 1 cụm!
   - **`Cap-Ward`** làm 2 bước: (i) tách mịn ra $2K$ cụm con (để lớp Head có nhiều cụm con, lớp Tail vẫn giữ được cụm riêng nhỏ xíu của nó); (ii) gộp dần từ $2K \to K$ bằng chi phí Ward nhưng **chặn trần trọng số kích thước cụm** $\tilde{n}_i = \min(n_i, q)$. Nhờ có trần $q$, các cụm con của lớp Head không bị phạt nặng khi gộp lại với nhau, còn cụm lớp Tail nhỏ xíu được giữ nguyên vẹn!

---

## Phần 4. Quy Trình Thực Nghiệm Từng Bước (E1 → E5): Tại Sao Phải Test Như Vậy?

Ở hội nghị **ICML**, mỗi thí nghiệm không phải để "khoe số cao", mà để **loại bỏ từng giả thuyết đối thủ (rival hypothesis)** mà reviewer chắc chắn sẽ nêu ra:

| Giai đoạn | Giả thuyết đối thủ cần "giết" | Cách chúng ta thiết kế thí nghiệm | Bằng chứng thực tế chốt được |
|---|---|---|---|
| **Audit cũ** | *"Số liệu trước đây có phóng đại hay chọn mẫu số đẹp không?"* | Tự kiểm toán lại toàn bộ 11 file CSV cũ ([reproduction_diff.md](file:///D:/gcd-hosts/icml_investigation_20261228/results/reproduction_diff.md)) | Sửa chuẩn mẫu số Fisher 3-chiều (`46/69 = 66.7%`, 2-chiều `62/69 = 89.9%`); loại bỏ `sepN` vì đảo dấu (`ρ = -1.000`) trong LR sweep |
| **E1** | *"Chắc do đầu phân loại HEAD hoặc K-Means kém chứ đặc trưng có hỏng đâu?"* | Đo `pur@5` & `LOO Margin` trước khi gom cụm, rồi test song song 3 decoder (`HEAD`, `RAW+KM`, `RAW+AW`) | `IN100-LT` tụt `-6.6..-7.7 pp` `pur@5` ngay 10ep đầu, margin sụp `3.4×`, và tụt trên **cả 3 decoder** → lỗi nằm ở biểu diễn! |
| **E2-H2** | *"CUB IR=50 thua IR=1 là do ít ảnh hơn chứ đâu phải do lệch đuôi dài?"* | Tạo thêm tập đối chứng **`Matched-N Balanced`** có đúng `635/1149` ảnh giống `IR=50` nhưng chia đều 5–7 ảnh/lớp | Phát hiện cực trung thực: ~80–85% cú đảo dấu do **thiếu mẫu/lớp** (`-7.46 pp`), cộng thêm **`-1.10..-1.46 pp` phạt thuần do lệch phân bố** |
| **E2-H3** | *"Train làm trọng số đi xa khỏi ep0 (L2 drift lớn) nên hỏng, chứ không phải do hướng gradient Known!"* | Khóa y hệt điểm khởi tạo, seed, thứ tự minibatch; cộng thêm nhánh **nhiễu ngẫu nhiên đúng cùng chuẩn L2** (`random_norm_ctrl`), kiểm tra xuyên host (`SimGCD + BaCon`) & chiếu gradient trực tiếp | Nhiễu cùng chuẩn L2 chỉ rớt `-3.5 pp` (DINOv2), `-0.1 pp` (DINOv1), `+1.2 pp` (CLIP); trong khi `Full SimGCD` rớt `-35.8 / -10.8 / -31.8 pp`, `BaCon -39.5 pp`! Chiếu gradient lên trục $\gamma$ cao (0 distillation) cứu ngay `+19 pp` ở ep 1 |
| **E3** | *"Lỡ bộ lọc chỉ tăng nhờ làm trắng (whitening) hay bóp trị riêng ngẫu nhiên chứ chẳng liên quan gì đến $\Sigma_W$ của Known?"* | (A) Chia đôi Known thành `Source` & `Pseudo-Novel` (0 nhãn Novel thật), cắt $\gamma \le 1$ vs cắt ngẫu nhiên rồi khôi phục lại; (B) Đối chứng `Random-Basis` (cùng dãy trị riêng!) & `Shuffled-Known` trên **3 backbone (`DINOv2 / DINOv1 / CLIP`)** | Cắt $\gamma \le 1$ thắng ngẫu nhiên **21/21 split** trên cả 3 backbone; `Random-Basis ≈ Raw` (`0 gain`), `Shuffled-Known` phá nát lớp Old → xác nhận 100% vai trò định hướng ngữ nghĩa của $\Sigma_W$ |
| **E4** | *"Test offline trên feature tĩnh thì dễ, train thật 100 epoch có thắng `Host LR=0.2`, `L2-SP`, `Raw-Cal`, `CloSeR` qua nhiều seed không?"* | Chạy 36 lượt 100 epoch khóa seed trên Modal L4: **3 seed Mean ± SD** trên cả `Aircraft` (8 nhánh) và `CIFAR-100 IR50` (8 nhánh) | Trên `Aircraft (3s)`: `Dual-Pow` (`54.7 ± 0.8 KM / 56.5 ± 1.4 P+CW`) thắng **tất cả 7 đối thủ** (`CloSeR +6.8`, `LR=0.2 +3.9`, `L2-SP +10.2`, `Raw-Cal +6.5`). Trên `C100 (3s)`: `Dual-Pow` nâng `RAW+KM` `+7.82 pp` trên `Raw-Cal` (`3/3 seed`), đồng thời báo cáo trung thực `LR=0.2` ngang trên Near-Pretrain |
| **E5** | *"Không biết trước số lớp $K$ thì `Cap-Ward` có sập không? Và khi nào phương pháp thất bại?"* | Stress test **Unknown-$K$** ($\hat{K} \in [0.8K, 1.2K]$, 45 tổ hợp) + kiểm tra thực tế `Herbarium-19` & `SelEx-V2` | `PLDA+CW` thắng `RAW+KM` **13/15** ngân sách (`Aircraft +6.7..+8.5 pp`), thắng `RAW+CW` **15/15**. Công khai minh bạch 4 giới hạn thất bại (Hình 5b) khớp đúng Mệnh đề 2 |

---

## Phần 5. Kịch Bản Báo Cáo Cho Thầy (5 Phút Dễ Hiểu) & Cách Trả Lời Câu Hỏi Khó

### 5.1. Kịch bản 5 slide (Mỗi slide 1 phút, đi đúng mạch hình đã vẽ)

1. **Slide 1 — Đặt vấn đề & Bức tranh lớn (Chiếu [Hình 0](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig0_concept_mechanism_overview.jpg)):**
   > *"Thưa thầy, thay vì chỉ ghép thêm module để tăng điểm, em đi theo hướng bài báo cơ chế chuẩn ICML: (1) chẩn đoán nguyên nhân gốc rễ khiến các mô hình LT-GCD hiện tại làm hỏng lớp Novel khi fine-tune Foundation Model, (2) chứng minh toán học & thực nghiệm nhân quả, và (3) đề xuất cơ chế neo phổ hai chế độ giải quyết trúng nguyên nhân đó."*
2. **Slide 2 — Bệnh & Nguyên nhân nhân quả (Chiếu [Hình 1](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig1_e1_host_failure_independent_of_method.png) & [Hình 2](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig2_e2_causal_gradient_and_matchedN.png)):**
   > *"Ở Hình 1, lỗi Novel xảy ra ngay trong 10 epoch đầu ở đặc trưng thô trước mọi thuật toán gom cụm. Ở Hình 2a, em chứng minh không phải do trọng số đi xa (nhiễu ngẫu nhiên cùng chuẩn L2 chỉ giảm 3.5%), mà chính hướng gradient của tập Known kết hợp Me-Max đã kéo sụp lớp Novel tới 36–40% trên cả SimGCD lẫn BaCon. Ở Hình 2b, kiểm soát Matched-N tách rõ 80–85% cú đảo dấu đến từ việc mỗi lớp quá ít mẫu ở đuôi dài, cộng thêm 15–20% từ độ lệch phân bố."*
3. **Slide 3 — Khám phá không gian nhiễu $\Sigma_W$ & Tổng quát hóa 3 Backbone (Chiếu [Hình 3](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig3_e3_known_subspace_intervention.png) & [Hình 6](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig6_cross_backbone_and_unknown_k.png)):**
   > *"Em chứng minh chỉ dùng nhãn lớp Known để ước lượng $\Sigma_W$ là tách được trục nhiễu chung ($\gamma \le 1$) cho cả lớp Novel chưa từng thấy: cắt bỏ nhóm chiều này thắng cắt ngẫu nhiên **21/21 lượt chia** trên cả **DINOv2, DINOv1 và CLIP**; còn xoay sang trục ngẫu nhiên (`Random-Basis`) hay tráo nhãn (`Shuffled-Known`) thì hoàn toàn mất tác dụng. Em cũng chứng minh toán học bộ lọc Wiener là ước lượng MMSE tối ưu (Mệnh đề 2)."*
4. **Slide 4 — Hiệu quả huấn luyện 3-Seed & Đối đầu SOTA (Chiếu [Hình 4](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig4_e4_training_ablations_multiseed.png)):**
   > *"Trong training 100 epoch đủ 3 seed, trên miền Domain-Shift (`Aircraft`), `Dual-Pow (SW-GCD)` đạt `54.7 ± 0.8 RAW+KM / 56.5 ± 1.4 PLDA+CW`, vượt hẳn đối thủ gần nhất là **CloSeR (ECCV'26)** `+12.3 KM / +6.8 P+CW`, vượt `Host LR=0.2` `+7.9 KM / +3.9 P+CW`, và vượt `L2-SP` `+27.3 KM`. Trên Near-Pretrain (`CIFAR-100`), `Dual-Pow` nâng hình học thô `+7.8 pp` so với `Raw-Cal` trên 3/3 seed."*
5. **Slide 5 — Tính ứng dụng thực tế & Trung thực khoa học (Chiếu [Hình 5](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig5_regime_map_and_failure_boundaries.png) & [Hình 6c](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig6_cross_backbone_and_unknown_k.png)):**
   > *"Cuối cùng, chỉ số `LOO 1-NN` ở epoch 0 tách sạch 7/7 bộ dữ liệu mà không cần nhãn Novel; khi không biết đúng số lớp $K$ (lệch ±20%), `PLDA+CW` vẫn thắng `RAW+KM` 13/15 cấu hình. Đồng thời em công khai rõ 4 ranh giới thất bại — đặc biệt là khi lớp Known quá ít mẫu như `SEAL Herbarium-19` (`-3.4 pp` PLDA, trong khi `Cap-Ward` vẫn tăng `+6.9 pp`) — khớp đúng tiên đoán lý thuyết $\mathcal{O}(\sqrt{d/N_{\text{eff}}})$."*

### 5.2. 6 Câu Hỏi Khó Thầy / Reviewer Hay Hỏi Nhất & Cách Trả Lời

1. **"Sao PLDA có từ 2006 (Ioffe) mà bây giờ em mới làm? Đóng góp mới là gì?"**
   - *Trả lời:* Đóng góp của bài **không phải** "phát minh lại PLDA 2006", mà là: (i) **chẩn đoán nhân quả cơ chế sụp đổ Novel do hướng gradient Known** trên Foundation Model (E1–E2 + Mệnh đề 1); (ii) **chứng minh can thiệp** rằng không gian nhiễu $\Sigma_W$ của Known dùng chung xuyên lớp sang Novel trên cả 3 backbone (E3); (iii) đưa bộ lọc phổ mở cân bằng lớp (`Dual-Pow`) vào **neo quan hệ lúc huấn luyện (`SW-GCD`)** kết hợp gom cụm đuôi dài **`Cap-Ward`** và **cơ chế chọn chế độ ở epoch 0 không cần nhãn Novel**.
2. **"Trên CIFAR-100 em nói hạ `LR=0.2` cũng gần ngang điểm, vậy cần `SW-GCD` làm gì?"**
   - *Trả lời:* Đúng là trên miền dễ (Near-Pretrain), hạ LR nhỏ đủ ngăn mạng khỏi phá DINOv2 (dù `HEAD` vẫn thấp hơn `-3.6 pp`). Nhưng trên thực tế bạn **không thể hạ LR nhỏ trên Domain-Shift (`Aircraft`)**: ở cùng seed 0, `Host LR=0.2` thua `SW-GCD` tới **`-7.9 pp` RAW+KM, `-3.9 pp` PLDA+CW và `-7.9 pp` D_U**! `SW-GCD` là khung thống nhất hoạt động tốt ở **cả hai chế độ** nhờ dự đoán ở Epoch 0.
3. **"So với bài `CloSeR` (ECCV 2026) cũng chưng cất quan hệ thì hơn gì?"**
   - *Trả lời:* `CloSeR` dùng thầy giáo closed-set huấn luyện trên $D_L$ và chưng cất trong không gian thô (giữ cả nhiễu và thiên lệch Known). Khi chạy đối đầu khóa cùng seed/recipe 100 epoch trên `Aircraft`, `Dual-Pow (SW-GCD)` vượt `CloSeR` **`+12.3 pp` RAW+KM, `+6.8 pp` PLDA+CW, `+7.1 pp` D_U và `+8.0 pp` HEAD**, lại không tốn thêm 20 epoch huấn luyện thầy giáo closed-set.
4. **"Làm sao biết trước lúc nào dùng được `PLDA` mà không bị tụt như `SEAL Herbarium-19`?"**
   - *Trả lời:* Mệnh đề 2 chỉ rõ lỗi ước lượng tỷ lệ với $\sqrt{d/N_{\text{eff}}}$ và số mẫu trung vị mỗi lớp $n_k$. Khi đa số lớp Known rơi vào vùng cực ít mẫu ($n_k \le 5$), ta đo được ngay từ $D_L$ trước khi chạy và chỉ bật `Cap-Ward` trên đặc trưng thô (`RAW+CW`, vốn tự nó đã tăng `+6.92 pp` trên `SEAL Herbarium-19`!).
5. **"Nếu không biết trước số lớp $K$ thì `Cap-Ward` gộp $2K \to K$ chạy kiểu gì?"**
   - *Trả lời:* Em đã chạy stress test lệch $\hat{K} \in [0.8K, 1.2K]$ trên 3 bộ dữ liệu (Hình 6c): `PLDA+CW` vẫn thắng `RAW+KM` **13/15** cấu hình (`Aircraft` vượt `+6.7..+8.5 pp`, thậm chí đoán hụt `0.8K` vẫn thắng `RAW+KM` biết đúng `1.0K`!) và thắng `RAW+CW` **15/15**.
6. **"Chuyện này có phải chỉ đúng riêng với DINOv2 không?"**
   - *Trả lời:* Không! Em đã lặp lại cả thí nghiệm không gian con $\Sigma_W$ (E3) lẫn thí nghiệm gradient nhân quả (E2-H3) trên **3 backbone hoàn toàn khác nhau**: **DINOv2-B/14**, **DINOv1-B/16** và **CLIP-B/16 (OpenAI)** — cắt $\gamma \le 1$ thắng ngẫu nhiên **21/21 lượt chia**, và sụp đổ hướng gradient so với nhiễu cùng chuẩn L2 lặp lại y hệt trên cả 3 backbone (Hình 6a–b).

---

## Phần 6. Khung Ghép Thành Bài Báo ICML (Ánh Xạ Từng Mục → File Có Sẵn)

Khi bắt tay viết bản thảo LaTeX hoàn chỉnh, bạn chỉ cần lắp ráp theo đúng bản đồ 6 mục sau:

| Mục Paper ICML | Nội dung chính | File nguồn sẵn sàng copy/nhúng | Hình đính kèm |
|---|---|---|---|
| **Section 1: Introduction** | Nghịch lý fine-tune LT-GCD, 4 câu hỏi nghiên cứu, tóm tắt đóng góp | Mở đầu của [ICML_problem_and_motivation.tex](file:///D:/gcd-hosts/icml_investigation_20261228/ICML_problem_and_motivation.tex) | [fig0_concept_mechanism_overview.jpg](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig0_concept_mechanism_overview.jpg) |
| **Section 2: Diagnosing LT-GCD Failure (E1 & E2)** | Sụp đổ trước clustering, tách Matched-N, gradient replay xuyên host & 3 backbone | Mục `E1` & `E2` trong [ICML_problem_and_motivation.tex](file:///D:/gcd-hosts/icml_investigation_20261228/ICML_problem_and_motivation.tex) + [e1_decomposition.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e1_decomposition.csv), [e2_h3_gradient_replay.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e2_h3_gradient_replay.csv) | [fig1](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig1_e1_host_failure_independent_of_method.png), [fig2](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig2_e2_causal_gradient_and_matchedN.png) |
| **Section 3: Shared Nuisance Subspace & Theory (E3 + Prop. 1–2)** | Can thiệp Pseudo-Novel 21/21 split + 2 Mệnh đề toán học + chứng minh | Mục `E3` + [ICML_theory_propositions.tex](file:///D:/gcd-hosts/icml_investigation_20261228/ICML_theory_propositions.tex) | [fig3](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig3_e3_known_subspace_intervention.png) |
| **Section 4: Method (Two-Regime SW-GCD + Cap-Ward)** | Epoch-0 LOO 1-NN, Dual-Pow filter, SW-GCD loss, Cap-Ward merging | Phần 3.2 & 3.4 của cẩm nang này + code chuẩn trong `sowf_a6000/spectral_filter.py` & `ebward_plugin.py` | [fig0](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig0_concept_mechanism_overview.jpg), [fig5a](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig5_regime_map_and_failure_boundaries.png) |
| **Section 5: Controlled Experiments (E4, Cross-Backbone, Unknown-K)** | Bảng 3-Seed Aircraft (8 nhánh gồm CloSeR/L2-SP/LR=0.2), C100 (3-seed), 3 Backbones, Unknown-$K$, Herbarium-19 | [ICML_evidence.md](file:///D:/gcd-hosts/icml_investigation_20261228/ICML_evidence.md) + [e4_modal_summary.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e4_modal_summary.csv) + [e5_unknown_k_stress.csv](file:///D:/gcd-hosts/icml_investigation_20261228/results/e5_unknown_k_stress.csv) | [fig4](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig4_e4_training_ablations_multiseed.png), [fig6](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig6_cross_backbone_and_unknown_k.png) |
| **Section 6: Limitations & Failure Boundaries** | 4 ranh giới thất bại trung thực (`LR=0.2`, low-shot $\Sigma_W$, `SelEx-V2`, `CLIP LR`) + kiểm toán lại số liệu cũ | [hypothesis_ledger.csv](file:///D:/gcd-hosts/icml_investigation_20261228/hypothesis_ledger.csv) + [reproduction_diff.md](file:///D:/gcd-hosts/icml_investigation_20261228/results/reproduction_diff.md) | [fig5b](file:///D:/gcd-hosts/icml_investigation_20261228/figures/fig5_regime_map_and_failure_boundaries.png) |
