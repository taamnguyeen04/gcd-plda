# Mô Tả Ý Tưởng — Hướng 3: `PLDA / SOWF + Cap-Ward + SW-GCD`
*(Lọc Phổ Mở Không Giám Sát + Gộp Cụm Bão Hòa Kích Thước + Chưng Cất Quan Hệ Phổ cho Long-Tailed GCD)*

---

## 1. Bài Toán & Động Lực (Vấn Đề Cốt Lõi Cần Giải Quyết)

Trong **Long-Tailed Generalized Category Discovery (LT-GCD)**, ta có:
- Một **pretrained backbone** (như `DINOv2`, `DINOv1`, `CLIP`),
- Tập có nhãn $D_L$ chỉ chứa các lớp **Known** (lệch đuôi dài: lớp đầu nhiều ảnh, lớp đuôi rất ít ảnh),
- Tập không nhãn $D_U$ trộn lẫn cả lớp **Known** và lớp **Novel** (chưa từng thấy nhãn), cũng lệch đuôi dài.

Khi huấn luyện các mô hình GCD hiện tại (`SimGCD`, `BaCon`, `SelEx`, `SEAL`) theo cách tiêu chuẩn, qua kiểm định thực nghiệm 3 vòng (`V1 → V3`), ta phát hiện **hai vấn đề gốc rễ tách theo chế độ**:

1. **Khi fine-tune mạnh trên miền gần pretrain (`CIFAR-100-LT`, `ImageNet100-LT`, `CUB`):**
   - Các hàm loss phân biệt mạnh trên $D_L$ — đứng đầu là **`SupCon`** (xác nhận bằng Leave-One-Out trên `SimGCD` và trên nhánh CL của Official Dual-Branch `BaCon` sạch lỗi) — kéo mạnh không gian đặc trưng theo ranh giới lớp Known, làm **xói mòn lân cận Novel** (`N→K` tăng vọt, độ tinh khiết Novel giảm `-6` đến `-25 pp`), trong khi random SGD cùng bước nhảy (`rand_layerwise`) hoàn toàn vô hại (`0` thiệt hại).
2. **Trên miền dịch chuyển chuyên sâu (`FGVC-Aircraft-100`):**
   - Đặc trưng pretrained ban đầu bị **nhiễu nội lớp** (góc chụp, hãng bay, ánh sáng, phông nền) lấn át tín hiệu phân biệt mẫu máy bay (`margin` Novel âm `-0.023`, `K-Means` ban đầu chỉ ~`20%`, lỗi nhầm lẫn nội bộ giữa các lớp Novel `N→N` lên tới `39–41%`).
   - Nếu hạ learning rate nhỏ (`Host LR=0.2`) hoặc neo đặc trưng thô (`L2-SP`, `Raw-Cal`) thì mô hình bị thiếu thích nghi; ngược lại nếu fine-tune tự do thì mô hình overfit Known và vẫn không tách được các lớp Novel.

**Câu hỏi trung tâm của Hướng 3:**
> *Làm sao tận dụng **đúng tập nhãn Known sẵn có ($D_L$)** cộng với **cấu trúc toàn cục của dữ liệu không nhãn ($D_L \cup D_U$)** để: (1) khử nhiễu nội lớp ở bước suy luận mà không phá hỏng không gian Novel, và (2) truyền trực tiếp cấu trúc tách lớp sạch đó vào chính backbone Student trong lúc huấn luyện — theo dạng **plug-and-play**, không cần train thêm mạng phụ?*

---

## 2. Kiến Trúc Tổng Thể & Sơ Đồ Mermaid (Mô Tả Chi Tiết Từng Khối)

### 2.1. Sơ đồ tổng thể 2 giai đoạn (Huấn luyện `SW-GCD` & Suy luận `PLDA + Cap-Ward`)

```mermaid
%%{init: {'theme': 'neutral', 'flowchart': {'nodeSpacing': 40, 'rankSpacing': 45}}}%%
flowchart TD
    classDef box fill:#ffffff,stroke:#333333,stroke-width:1px,color:#111111
    classDef grp fill:#ffffff,stroke:#666666,stroke-width:1px,stroke-dasharray: 4 3,color:#111111

    IN["Dữ liệu: D_L (Known, có nhãn) + D_U (Known + Novel, không nhãn)"]:::box
    BB["Khối 1: Backbone ViT (DINOv2 / DINOv1 / CLIP) — mở khóa block 11"]:::box
    IN --> BB

    subgraph M1["GIAI ĐOẠN 1 — MODULE 1: LỌC PHỔ MỞ PLDA / SOWF (0 tham số học)"]
        direction TB
        K2["Khối 2: Trích đặc trưng z_L, z_U (eval, không grad)"]:::box
        K3["Khối 3: Ước lượng Σ_W (từ D_L + OAS) và Σ_T (từ D_L U D_U)"]:::box
        K4["Khối 4: Làm trắng Σ_W^-1/2 + Lọc phổ Wiener √(1 - 1/γ)_+ -> Ma trận T"]:::box
        K2 --> K3 --> K4
    end

    subgraph M2["GIAI ĐOẠN 2 — MODULE 2: HUẤN LUYỆN SW-GCD"]
        direction TB
        K5["Khối 5: 2 view (v1, v2) qua Student (có grad) & Reference (stop-grad)"]:::box
        K6["Khối 6: Nhân T lên Reference -> Quan hệ Teacher p^(T)"]:::box
        K7["Khối 7: Tổng Loss = L_host + λ_SRD * KL(p^(T) || p^(S)) -> Cập nhật Student"]:::box
        K5 --> K6 --> K7
    end

    subgraph INF["GIAI ĐOẠN 3 — SUY LUẬN (TEST / D_U)"]
        direction TB
        K8["Khối 8: Trích đặc trưng Raw Student (hoặc áp thêm T)"]:::box
        K9["Khối 9: Gom cụm K-Means hoặc Cap-Ward (bão hòa kích thước q)"]:::box
        OUT["Đầu ra: Nhãn cụm Known + Novel (All / Old / New / uFew)"]:::box
        K8 --> K9 --> OUT
    end

    BB --> K2
    K4 -->|"Truyền ma trận lọc T"| K5
    K7 -->|"Backbone Student sau khi train xong"| K8

    class M1,M2,INF grp
```

---

### 2.2. Sơ đồ chi tiết bên trong Module 1 (`PLDA / SOWF + Cap-Ward`)

```mermaid
%%{init: {'theme': 'neutral', 'flowchart': {'nodeSpacing': 35, 'rankSpacing': 40}}}%%
flowchart TD
    classDef box fill:#ffffff,stroke:#333333,stroke-width:1px,color:#111111

    A["Đặc trưng thô z (N x d)"]:::box --> B["Chuẩn hóa L2 & Trừ tâm chung μ"]:::box
    B --> C1["Từ D_L (biết y_L): Phần dư nội lớp -> Σ_W + OAS"]:::box
    B --> C2["Từ D_L U D_U (không nhãn): Hiệp phương sai tổng Σ_T"]:::box
    C1 --> D["Làm trắng nhiễu nội lớp: Σ_W^(-1/2)"]:::box
    C2 --> E["Ma trận tổng đã làm trắng: M = Σ_W^(-1/2) Σ_T Σ_W^(-1/2)"]:::box
    D --> E
    E --> F["Phân rã trị riêng M = U diag(γ) U^T & nhân Wiener g(γ)"]:::box
    F --> G["Đặc trưng sạch h(z) = L2((z - μ) T)"]:::box
    G --> H["Chia mịn ~2C cụm nhỏ (neo theo D_L)"]:::box
    H --> I["Gộp phân cấp Cap-Ward: thay n bằng min(n, q) về đúng C cụm"]:::box
    I --> J["Nhãn cụm cuối cùng"]:::box
```

---

### 2.3. Sơ đồ chi tiết bên trong Module 2 (`SW-GCD` — 1 Bước Huấn Luyện)

```mermaid
%%{init: {'theme': 'neutral', 'flowchart': {'nodeSpacing': 35, 'rankSpacing': 40}}}%%
flowchart TD
    classDef box fill:#ffffff,stroke:#333333,stroke-width:1px,color:#111111

    X["Mini-batch B ảnh x 2 view (v1, v2)"]:::box
    X --> S["Nhánh Student (có grad) -> z_S^(1), z_S^(2)"]:::box
    X --> R["Nhánh Reference (stop-grad, trộn α·ep0 + (1-α)·hiện tại)"]:::box
    R --> F["Nhân ma trận lọc phổ T -> h^(1), h^(2)"]:::box
    F --> PT["Quan hệ Teacher p^(T) = softmax(h^(1) h^(2)^T / τ_t)"]:::box
    S --> PS["Quan hệ Student p^(S) = softmax(z_S^(1) z_S^(2)^T / τ_s)"]:::box
    S --> LH["Loss gốc của Host (SimGCD / BaCon / SelEx / SEAL)"]:::box
    PT --> KL["Chưng cất đối xứng L_SRD = 0.5*(KL(1->2) + KL(2->1))"]:::box
    PS --> KL
    KL --> TOT["Tổng Loss = L_host + λ_SRD * L_SRD -> Backprop chỉ vào Student"]:::box
    LH --> TOT
```

---

### 2.4. Giải thích từng khối làm gì, như thế nào và vì sao cần thiết

| Khối | Đầu vào | Bên trong làm gì (Cơ chế) | Đầu ra | Vai trò / Bằng chứng cần thiết |
|---|---|---|---|---|
| **Khối 1 — Backbone ViT** | Ảnh RGB (224×224) | Trích vector đặc trưng `CLS` ($d=768$) từ `DINOv2` (hoặc `DINOv1`, `CLIP`), chỉ mở khóa block cuối (`block 11`) để tiết kiệm và giảm trôi biểu diễn. | Vector đặc trưng thô $z \in \mathbb{R}^{768}$ | Nền tảng biểu diễn; ở miền chuyên sâu (`Aircraft`), $z$ ban đầu bị nhiễu nội lớp rất mạnh. |
| **Khối 2 — Trích đặc trưng gom thống kê** | Tập $D_L$ (có nhãn $y_L$) và $D_U$ (không nhãn) | Chạy forward chế độ `eval` (không gradient) để lấy toàn bộ ma trận đặc trưng $Z_L, Z_U$ và chuẩn hóa L2. **Tuyệt đối không đụng nhãn Novel hay tập Test.** | $Z_L, y_L, Z_U$ | Cung cấp dữ liệu sạch để ước lượng thống kê phân bố mở. |
| **Khối 3 — Ước lượng $\hat{\Sigma}_W$ & $\hat{\Sigma}_T$** | $Z_L, y_L, Z_U$ | Tính $\hat{\Sigma}_W$ từ phần dư nội lớp của $D_L$ (trọng số Empirical-Bayes $w_k = \frac{n_k-1}{n_k-1+5}$ + co rút **OAS** để chống suy biến ma trận); tính $\hat{\Sigma}_T$ trên toàn bộ $D_L \cup D_U$. | Ma trận $(\hat{\Sigma}_W^{\text{reg}}, \hat{\Sigma}_T)$ | Bỏ OAS làm sụp `-4..-5 pp` (`A4`); bỏ $D_U$ (như `XQDA`) làm sụp Novel `-11.2 pp` trên `IN100` (`B9`). |
| **Khối 4 — Làm trắng & Lọc phổ mở** | $(\hat{\Sigma}_W^{\text{reg}}, \hat{\Sigma}_T)$ | Tính $(\hat{\Sigma}_W^{\text{reg}})^{-1/2}$ để nén mọi hướng nhiễu nội lớp về phương sai bằng 1, phân rã trị riêng $M = U \operatorname{diag}(\gamma) U^\top$, rồi nhân trọng số liên tục `Wiener` $g(\gamma)=\sqrt{(1-1/\gamma)_+}$ (nén trục nhiễu $\gamma \le 1$, giữ trục tín hiệu $\gamma > 1$). | Ma trận chiếu tuyến tính $T \in \mathbb{R}^{768 \times 768}$ | Chiếm **~80–90%** mức tăng (từ $\Sigma_W^{-1/2}$) cộng thêm phần lọc phổ $\Sigma_T$ vượt `RCA` `+7.5..+8.4 pp` & `XQDA` `+6.7 pp` trên `Aircraft` (`B9`). |
| **Khối 5 — Hai nhánh Student & Reference** | Mini-batch 2 view $(v_1, v_2)$ | Cho 2 view qua Student (tính gradient) và Reference (`stop-gradient`, pha trộn giữa backbone `ep0` và backbone hiện tại theo tỷ lệ `anchor_alpha`). | $z_S^{(1,2)}$ và $z_{\text{ref}}^{(1,2)}$ | Trên Domain-Shift (`Aircraft`), `anchor_alpha=0` (tự làm mới) bắt buộc để Reference tiến hóa cùng Student. |
| **Khối 6 — Sinh ma trận quan hệ Teacher $p^{(T)}$** | $z_{\text{ref}}^{(1,2)}$ và ma trận lọc $T$ | Chiếu $h^{(v)} = \mathrm{L2}((z_{\text{ref}}^{(v)}-\mu)T)$, tính ma trận cosine chéo view $h^{(1)} {h^{(2)}}^\top / \tau_t$, che đường chéo chính, rồi lấy `softmax` theo từng hàng. | Ma trận xác suất lân cận $p^{(T)} \in \mathbb{R}^{B \times B}$ | Sửa lại **thứ tự hàng xóm** trong batch (chứng minh `B4-Swap`: riêng ranking quyết định **96.5%** hiệu quả!). |
| **Khối 7 — Chưng cất Cross-View KL (`SW-GCD`)** | $p^{(T)}$, $p^{(S)}$, $\mathcal{L}_{\text{host}}$ | Tính KL hai chiều giữa quan hệ cặp mẫu của Teacher và Student rồi cộng $\lambda_{\text{SRD}} \mathcal{L}_{\text{SRD}}$ vào loss gốc của host (`SimGCD / BaCon / SelEx / SEAL`). | Gradient cập nhật trực tiếp backbone Student | Kéo **Raw Student** học được hình học sạch mà không cần filter lúc test (`71.71%` > teacher ep0 `63.18%`, sửa `78.6%` mẫu `W→R`). |
| **Khối 8 — Trích đặc trưng lúc suy luận** | Tập `Test` hoặc `D_U` | Chạy backbone Student đã train để lấy đặc trưng thô $z_{\text{test}}$ (`RAW+KM`), hoặc nhân thêm ma trận lọc $T$ ở bước cuối (`PLDA+CW`). | Vector biểu diễn cuối của tập đánh giá | Tách bạch rõ phần lợi ích học được của backbone (`RAW+KM`) với phần hỗ trợ hậu xử lý (`PLDA+CW`). |
| **Khối 9 — Gom cụm `Cap-Ward`** | Vector biểu diễn + neo Known $D_L$ | Phân cụm mịn thành $\sim 2C$ cụm nhỏ, sau đó gộp phân cấp theo khoảng cách Ward nhưng **chặn trần kích thước cụm** $\tilde{n}_a = \min(n_a, q)$ cho đến khi còn đúng $C$ cụm. | Nhãn cụm dự đoán cuối cho từng ảnh | Ngăn các lớp Head đông ảnh nuốt ngân sách tâm của các lớp Novel/Tail trên tập lệch $D_U$, đồng thời bền khi cấp sai $\hat{K}$ ±20% (`13/15`). |

---

## 3. Giải Thích Từng Thành Phần (Trực Giác & Công Thức)

### 3.1. Module 1a — Lọc Phổ Mở Không Giám Sát (`PLDA / SOWF`)
Thay vì chỉ dùng khoảng cách cosine thô trên đặc trưng $z \in \mathbb{R}^d$, ta xây dựng một phép biến đổi tuyến tính dạng đóng $h(z) = \mathrm{L2}\big((z - \mu) T\big)$ chỉ dùng $(x_L, y_L)$ và $x_U$ (**tuyệt đối không đụng nhãn Novel hay tập Test**):

1. **Ước lượng hiệp phương sai nhiễu nội lớp $\hat{\Sigma}_W$ từ tập Known $D_L$:**
   - Trừ tâm từng lớp Known $k \in \{1,\dots,K\}$ để lấy phần dư nội lớp, dùng trọng số cân bằng Empirical-Bayes $w_k = \frac{n_k - 1}{(n_k - 1) + m}$ (với $m=5$) để lớp Head đông ảnh không lấn át hoàn toàn lớp Tail.
   - Áp dụng **OAS Shrinkage** (Oracle Approximating Shrinkage):
     $$\hat{\Sigma}_W^{\text{reg}} = (1 - \rho)\hat{\Sigma}_W + \rho \frac{\operatorname{tr}(\hat{\Sigma}_W)}{d} I_d$$
     *(Cực kỳ quan trọng: nếu bỏ OAS, ma trận bị suy biến ở các miền ít mẫu làm kết quả sụp `-4` đến `-5 pp`.)*
2. **Ước lượng hiệp phương sai tổng mở $\hat{\Sigma}_T$ trên toàn bộ $D_L \cup D_U$:**
   - Đây là điểm mấu chốt phân biệt với các phương pháp closed-set (`LDA`, `XQDA` chỉ dùng $D_L$): vì $D_U$ chứa các lớp Novel, $\hat{\Sigma}_T \approx \Sigma_W + \Sigma_B^{\text{Known}} + \Sigma_B^{\text{Novel}}$ **giữ nguyên các trục phân biệt giữa các lớp Novel**!
3. **Làm trắng nhiễu nội lớp & Lọc phổ mở (Bài toán trị riêng tổng quát):**
   - Đưa không gian về hệ tọa độ đã làm trắng nhiễu nội lớp $\xi = (\hat{\Sigma}_W^{\text{reg}})^{-1/2}(z - \mu)$, rồi phân rã trị riêng của ma trận tổng đã làm trắng:
     $$M = (\hat{\Sigma}_W^{\text{reg}})^{-1/2} \hat{\Sigma}_T (\hat{\Sigma}_W^{\text{reg}})^{-1/2} = U \operatorname{diag}(\gamma_1, \dots, \gamma_d) U^\top$$
   - **Ý nghĩa trực giác của trị riêng $\gamma_j$:** $\gamma_j$ là tỉ số *Tổng phương sai (tín hiệu Known + tín hiệu Novel + nhiễu)* chia cho *Phương sai nhiễu nội lớp* dọc theo hướng $u_j$:
     - Nếu $\gamma_j \le 1$: hướng đó chủ yếu là nhiễu nội lớp (tín hiệu giữa các lớp $\approx 0$) → nén về `0`.
     - Nếu $\gamma_j > 1$: hướng đó mang tín hiệu phân biệt thật (của Known hoặc Novel) → giữ lại theo trọng số liên tục:
       - **Bản lý thuyết chuẩn — `Wiener (β = 0)`:** $g_j = \sqrt{\max(0,\, 1 - 1/\gamma_j)}$
       - **Bản kinh nghiệm mở rộng — `Dual-Pow (β = 0.2)`:** $g_j = \gamma_j^{-\beta}\sqrt{\max(0,\, 1 - 1/\gamma_j)}$ *(làm phẳng nhẹ các trục quá trội)*
   - Phép chiếu cuối: $T = (\hat{\Sigma}_W^{\text{reg}})^{-1/2} U \operatorname{diag}(g_1, \dots, g_d) U^\top$.

> **Cơ sở toán học đã kiểm toán (Mệnh đề 2 — bản sửa lỗi V2/V3):**
> Dưới mô hình Gaussian chia sẻ hiệp phương sai $\Sigma_W$, với $A = \operatorname{diag}((1 - 1/\gamma_j)_+)$ và ánh xạ căn bậc hai $\phi(\xi) = A^{1/2}\xi$, tích vô hướng giữa hai mẫu đã lọc bằng đúng **cross-kernel giữa mẫu thứ nhất và kỳ vọng hậu nghiệm MMSE của mẫu thứ hai**:
> $$\langle \phi(\xi^{(1)}),\, \phi(\xi^{(2)}) \rangle = (\xi^{(1)})^\top A \xi^{(2)} = \langle \xi^{(1)},\, \hat{\mu}_{\text{MMSE}}(\xi^{(2)}) \rangle$$
> *(Lưu ý: là $\xi_1^\top A \xi_2$, không phải $\xi_1^\top A^2 \xi_2$; phần $\beta=0.2$ là tham số kinh nghiệm và thực nghiệm `B9` cho thấy `Wiener β=0` đã đủ mạnh, thậm chí hơn `β=0.2` trên `Aircraft_ep0`.)*

---

### 3.2. Module 1b — Gộp Cụm Bão Hòa Kích Thước (`Cap-Ward / CW`)
- **Vấn đề của `K-Means` và `Ward` chuẩn trên dữ liệu đuôi dài:** `Ward` tiêu chuẩn dùng hệ số khối lượng $\frac{n_a n_b}{n_a + n_b}$, nên phạt rất nặng việc gộp hai cụm lớn và có xu hướng **xé nhỏ lớp Head** đồng thời **gộp bừa các lớp Tail/Novel ít ảnh lại với nhau**.
- **Ý tưởng `Cap-Ward`:**
  1. Chia mịn dữ liệu thành số cụm lớn hơn $C$ (ví dụ $\sim 2C$ cụm nhỏ) có neo theo các lớp Known từ $D_L$.
  2. Khi gộp phân cấp hai cụm $(a, b)$, thay kích thước thật $n_a, n_b$ bằng kích thước bão hòa $\tilde{n}_a = \min(n_a, q)$, $\tilde{n}_b = \min(n_b, q)$ trong chi phí gộp Ward.
  3. Nhờ ngưỡng bão hòa $q$, các cụm Head lớn vẫn có thể gộp lại về đúng 1 cụm duy nhất thay vì cướp ngân sách tâm của các lớp Novel/Tail ít ảnh.
- *Lưu ý trung thực:* `Cap-Ward` phát huy tác dụng rõ nhất trên tập lệch đuôi dài ($D_U$) và khi cấp sai số cụm $\hat{K}$ (±20%: thắng `RAW+KM` `13/15`); trên tập Test cân bằng, `Anchored-Ward` thường ngang ngửa `Cap-Ward`.

---

### 3.3. Module 2 — Chưng Cất Quan Hệ Phổ (`SW-GCD`)
- **Động lực:** Module 1 chỉ là phép biến đổi tuyến tính lúc suy luận — nó không dạy lại backbone cách nhìn ảnh tốt hơn. Muốn **chính Raw Student** (bỏ sạch bộ lọc lúc test) tự tách được các lớp Novel, ta đưa Module 1a vào vòng lặp huấn luyện:
  1. Với mỗi mini-batch gồm 2 view tăng cường $(v_1, v_2)$, ta tính phân phối quan hệ cặp mẫu của **Teacher** (đã qua bộ lọc phổ $h(\cdot)$, `stop-gradient`, nhiệt độ $\tau_t = 0.10$, bỏ đường chéo):
     $$p_i^{(T)}(j) = \frac{\exp\big(\langle h(z_i^{(1)}), h(z_j^{(2)})\rangle / \tau_t\big)}{\sum_{l \neq i} \exp\big(\langle h(z_i^{(1)}), h(z_l^{(2)})\rangle / \tau_t\big)}$$
  2. Tính phân phối quan hệ tương ứng của **Student** trên đặc trưng thô $z_{\text{student}}$ (nhiệt độ $\tau_s = 0.15$) và tối ưu tổng loss:
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{host}} + \lambda_{\text{SRD}} \cdot \frac{1}{2}\Big(\mathrm{KL}\big(p^{(T)}_{1\to 2} \,\|\, p^{(S)}_{1\to 2}\big) + \mathrm{KL}\big(p^{(T)}_{2\to 1} \,\|\, p^{(S)}_{2\to 1}\big)\Big)$$
  3. **Cơ chế làm mới (`anchor_alpha`):**
     - `anchor_alpha` trộn giữa đặc trưng ep0 đóng băng và đặc trưng hiện tại để xây Teacher.
     - Trên **Domain-Shift (`Aircraft`)**, bắt buộc dùng **`anchor_alpha = 0.0` (hoặc thấp)** để Teacher tự cập nhật theo backbone đang tiến bộ; neo cứng `alpha = 1.0` vào ep0 yếu sẽ kìm chân Student (đã chứng minh trên `BaCon Aircraft`).
- **Tại sao `SW-GCD` hoạt động (đã kiểm chứng nhân quả ở V3):**
  - Thí nghiệm hoán đổi 4 chiều `B4-Swap` chứng minh **96.5% hiệu quả đến từ việc bộ lọc phổ sửa đúng THỨ TỰ HÀNG XÓM (neighbor ranking)** chứ không phải do độ nhọn hay entropy phân phối!
  - Truy vết từng mẫu `B4-Offline` chứng minh **Raw Student (0 filter lúc test)** sửa đúng **`78.6%` (315/401)** các ảnh Novel mà `Frozen Sai → Teacher Đúng` và đạt **`71.71%` 1-NN New** (vượt chính Teacher ep0 `63.18%` tới `+8.53 pp`!).

---

## 4. Điểm Mới Thực Sự So Với Tiền Lệ (`RCA`, `XQDA`, `PLDA`, `CloSeR`)

| Phương pháp tiền lệ | Làm gì | Hạn chế trong LT-GCD | Khác biệt cốt lõi của Hướng 3 (`PLDA + CW + SW`) |
|---|---|---|---|
| **RCA (JMLR 2005)** | Làm trắng $\hat{\Sigma}_W^{-1/2}$ trên dữ liệu có nhãn | Không có OAS shrinkage cho đuôi dài, không có lọc phổ mở $\Sigma_T$ từ $D_U$, chỉ dùng offline | Thêm **OAS + lọc phổ mở $(\hat{\Sigma}_W, \hat{\Sigma}_T)$** vượt `RCA` **`+7.5..+8.4 pp` KM Novel** trên `Aircraft_ep0`, đồng thời chưng cất vào backbone lúc train |
| **XQDA (CVPR 2015)** | Bài toán trị riêng tổng quát $(T_L, W_K)$ với trọng số $1-1/\gamma$ | **Closed-set** (chỉ dùng $D_L$, bỏ qua $D_U$) → loại bỏ mất các trục phân biệt lớp Novel (`IN100` Novel sụp `-11.2 pp` dưới Raw!) | Thay $T_L$ bằng **$T_{L\cup U}$ (mở)** → giữ trọn trục Novel, vượt `XQDA` **`+6.7 pp` KM Novel** trên `Aircraft_ep0` và tránh cú sụp `-11.2 pp` trên `IN100` |
| **CloSeR (arXiv 2608)** | Chưng cất quan hệ từ teacher closed-set sang student GCD | Phải train thêm adapter teacher closed-set; trên `Aircraft` vẫn bị nhiễu nội lớp (`42.4%` KM) | Teacher **dạng đóng không cần train**, khử nhiễu nội lớp bằng lọc phổ mở → vượt `CloSeR-reimpl` **`+12.3 pp` KM All / `+10.9 pp` KM New** trên `Aircraft` |
| **GCA / SEE-K / Ward** | Phân cụm mịn rồi gộp phân cấp | Ward chuẩn ưu tiên cụm đều nhau → bất lợi cho đuôi dài | Trọng số **bão hòa kích thước `Cap-Ward`** cho phép cụm Head gộp tiếp mà không nuốt cụm Tail/Novel trên $D_U$ |

---

## 5. Phạm Vi Áp Dụng & Ranh Giới Thất Bại (Minh Bạch Khi Viết Paper)

- **Khi nào nên dùng `SW-GCD + PLDA/CW` (hiệu quả mạnh nhất):**
  1. **Domain-Shift Fine-Grained (`FGVC-Aircraft-100`):** Dùng **`SW-GCD` (`anchor_alpha = 0.0`, `Wiener β=0` hoặc `Dual-Pow`)** — thắng mạnh trên cả `SimGCD` (3/3 seed: `54.69 KM / 56.49 P+CW`) lẫn `BaCon` (`52.76 KM / 54.46 P+CW`).
  2. **Host 1 nhánh backbone dùng chung (`SimGCD`) kể cả trên Near-Pretrain (`CIFAR-100 IR50`):** `Within-Only / Dual-Pow` cứu mạnh **`+17.8` đến `+20.0 pp` RAW+KM Novel** so với `Host LR=0.2` (`76.1–78.3%` vs `58.3%`).
- **Khi nào KHÔNG cần `SW-GCD` hoặc cần cẩn trọng (Ranh giới thất bại):**
  1. **Dual-branch `BaCon` trên Near-Pretrain (`CIFAR-100 IR50`):** Đơn giản hạ `Host LR=0.2 + PLDA+CW` (`81.56 ± 0.15%`) đã mạnh và ổn định hơn `SW-GCD` (`81.18 ± 0.67%`).
  2. **Quá nhiều lớp Known rất ít mẫu (`SEAL Herbarium-19`, 341 lớp Known):** $\hat{\Sigma}_W$ ước lượng bị nhiễu khiến `PLDA+CW (45.75) < RAW+CW (49.16)`.
  3. **Mở rộng đa block trên `SelEx-V2 Aircraft`:** Trọng số `srd_weight = 2.0` làm mô hình sụp, cần giảm trọng số chưng cất.
