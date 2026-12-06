# AxisRefine: đề xuất incremental cho Stage 6

**Tinh chỉnh bản đồ nắn theo hai trục ở lúc suy luận, không cần huấn luyện, dùng được cho mọi mô hình.**

> **Trạng thái: đã có code, chưa có kết quả.** Gói `experiments/axisrefine/` đã cài đặt S0–S5, CLI chạy E7 và phần tổng hợp thống kê, kèm test tổng hợp (mục 5.7). Chưa chạy trên dữ liệu thật. Các mức cải thiện nêu ở đây vẫn là giả thuyết, sẽ được kiểm chứng ở thí nghiệm E7 (mục 6).

| Thông tin | Chi tiết |
|---|---|
| Nhánh | `deeplearning/experiments` |
| Dựa trên | [Báo cáo Stage 5](../reports/stage5_dewarp_diagnostics_E0_E6-vi.md) và [thiết kế E0–E6](dewarp_diagnostics_design-vi.md), lần chạy `dewarp_diag_20261130T024657Z` |
| Phạm vi | Chỉ hình học (backward map). Giữ nguyên trọng số DocTr (GeoTr), DocGeoNet và UVDoc. Không làm khử bóng, tăng cường ảnh hay OCR. |
| Sản phẩm dự kiến | Gói `experiments/axisrefine/`, cấu hình `configs/experiments/axisrefine.yaml`, thí nghiệm E7, báo cáo Stage 6 |

## Tóm tắt

- **Vấn đề.** Stage 5 cho thấy cả ba mô hình nắn đường dọc (V) kém hơn đường ngang (H) trên 76–90% số ảnh. Xoay ảnh để "biến dọc thành ngang" làm kết quả tệ đi. Chạy lại mạng trên ảnh đã nắn cũng làm kết quả tệ đi. Lỗi còn lại là những đường cong mượt trên toàn trang, không phải các vết gấp cục bộ.
- **Đề xuất.** AxisRefine là một lớp bọc quanh bất kỳ mô hình nào trả về backward map. Nó có bốn khối nối tiếp:
  1. **Front-end:** crop theo kiểu AADD, rồi ensemble `flips4` trên ảnh đã crop.
  2. **Dò tín hiệu:** dò tín hiệu ngang và dọc bằng thị giác máy tính cổ điển trên ảnh *đã gần phẳng*. Tín hiệu ngang là dòng chữ, đường kẻ và biên trên/dưới. Tín hiệu dọc là lề khối chữ, đường kẻ dọc và biên trái/phải.
  3. **Giải phần dư:** giải một trường hiệu chỉnh nhỏ và mượt bằng bình phương tối thiểu. Độ bất đồng giữa các bản đồ quyết định mức tin vào mạng ở từng vùng.
  4. **Cổng chấp nhận:** mỗi trục có một cổng riêng. Hiệu chỉnh chỉ được dùng khi đủ tín hiệu và kiểm tra chéo cho thấy nó thật sự tốt hơn.

  Đầu ra là **một** backward map dày, và ảnh gốc chỉ được lấy mẫu **một lần**.
- **Vì sao gọi là thống nhất.** Mọi thành phần cùng phục vụ một mục tiêu đo được: làm cho đường ngang và đường dọc thẳng. Các thành phần dùng chung một hàm năng lượng. Mỗi phát hiện của Stage 5 ứng với đúng một thành phần (xem [mục 4](#4-vì-sao-đây-là-một-khối-thống-nhất)).
- **Đắp lên hệ thống hiện tại.** AxisRefine dùng lại các hàm crop, compose, dispersion, Jacobian, `LineScorer` và thống kê trong `experiments/`. Nó trả về `MethodResult`, nên chạy được bằng `scripts/run_method.py` và evaluator chung **mà không phải sửa code chung**.
- **Tiêu chí chính.** Với DocTr và DocGeoNet, so với chạy gốc: trung vị ΔV ≤ −0.3 px, CI nằm hẳn về phía cải thiện, và H không tăng quá 0.1 px. Đây là tiêu chí mà chưa cấu hình nào ở Stage 5 đạt được.

## 1. Bối cảnh: Stage 5 cho thấy gì và đòi hỏi gì

### 1.1 Các phát hiện dùng làm đầu vào thiết kế

Số liệu tính theo px trên canvas 1000×1000 của phép đo đường UVDoc, trên 50 ảnh UVDoc Benchmark. Δ âm nghĩa là cải thiện. Thứ tự mô hình là DocTr / DocGeoNet / UVDoc.

| # | Phát hiện | Số liệu | Hệ quả cho thiết kế |
|---|---|---|---|
| F1 | V là điểm yếu chung | V − H = +0.90 / +1.66 / +0.66. V > H ở 78% / 90% / 76% số ảnh. | Cần tín hiệu dọc tường minh. |
| F2 | Mô hình quen với chữ nằm ngang, xoay ảnh không giúp | Xoay 90°: +1.30 / +2.10 / +3.11. Ghép thành phần V từ lượt xoay: +0.28 / +0.51 / +1.21. | Không xoay ảnh. Lấy tín hiệu dọc ngay trong khung đúng hướng. |
| F3 | Chữ đóng góp chủ yếu cho H. V của DocTr và DocGeoNet không thay đổi rõ khi xoá chữ. | Trang trắng: H tăng 49–54%. V thay đổi +0.23 / −0.10 với DocTr / DocGeoNet, không có ý nghĩa thống kê. Lưới kẻ ô vẫn làm H của DocTr/DocGeoNet tăng khoảng 0.87. | Mạng chưa khai thác lề khối chữ và đường kẻ. Đây là nguồn thông tin mới cho V và H. |
| F4 | Lỗi là cong mượt toàn cục, không phải gấp | Vùng gấp ≤ 0.55% số điểm. Sửa gấp chỉ đổi lỗi ≤ 0.02 px/ảnh. SDlogJ cao hơn GT 50–65%. | Hiệu chỉnh bằng một trường mượt, ít bậc tự do. Không cần sửa cục bộ. |
| F5 | Ensemble `flips4` có ích | −0.38 / −0.29 / −0.26, tức giảm 9–13% | Dùng làm front-end. |
| F6 | Crop kiểu AADD có ích cho DocTr và DocGeoNet | Δ trung bình −0.33 / −0.45 / −0.10. Riêng V của DocGeoNet: −0.70 trung bình, trung vị −0.38, tốt hơn ở 37/50 ảnh. Với UVDoc chưa thấy hiệu ứng rõ. | Dùng làm front-end. Crop chưa từng được thử cùng với `flips4`. |
| F7 | Chạy lại mạng trên ảnh đã nắn làm kết quả hỏng | `compose_2pass`: +7.24 / +7.80 / +5.09 | Lần hiệu chỉnh thứ hai không dựa vào mạng mà dùng tín hiệu hình học cổ điển. |
| F8 | Lấy mẫu ảnh nhiều lần làm ảnh mờ | Lấy mẫu hai lần: độ nét (phương sai Laplacian) chỉ còn khoảng 0.59 lần, ảnh lệch khoảng 1.0–1.1 mức xám. | Ghép các bản đồ, lấy mẫu ảnh đúng một lần. |
| F9 | Độ bất đồng chỉ đáng tin ở cấp ảnh | ρ cấp ảnh 0.62, ρ trong cùng ảnh 0.17 (UVDoc + TTA6) | Dùng độ bất đồng làm trọng số mềm và cờ cấp ảnh. Không dùng nó để ra quyết định cục bộ. |
| F10 | Bộ lấy mẫu ảnh ảnh hưởng OCR, không ảnh hưởng hình học | Bicubic so với bilinear: CER trung bình −0.024 / −0.018 / −0.023. Trung vị của UVDoc là 0, p ≈ 0.41. | Xuất ảnh bằng bicubic. Khi so hình học, dùng cùng một bộ lấy mẫu. |
| F11 | Có nhiễu nền | Lệch tới khoảng 0.2 px/ảnh giữa hai môi trường suy luận | Ngưỡng "có hại" và dung sai của cổng đặt ≥ 0.2 px. Tắt TF32 khi chạy. |

F6, F7, F8 và F10 đến từ E4/E6. Hai mục này chưa có trong bản báo cáo Stage 5 hiện tại, nên số liệu lấy thẳng từ các bảng CSV của lần chạy (xem [Phụ lục A](#phụ-lục-a--nguồn-số-liệu)).

### 1.2 Yêu cầu thiết kế

- **R1.** Không huấn luyện, không đổi trọng số. Dùng được cho cả ba mô hình.
- **R2.** Bổ sung đúng thông tin về trục dọc mà mạng đang bỏ qua (F1–F3).
- **R3.** Hiệu chỉnh mượt, toàn cục, ít bậc tự do (F4).
- **R4.** Không chạy lại mạng trên ảnh đã nắn. Lấy mẫu ảnh gốc đúng một lần (F7, F8).
- **R5.** Biết tự từ chối. Khi không có tín hiệu hoặc tín hiệu mâu thuẫn, giữ nguyên kết quả của front-end (F3 với trang trắng, F9).
- **R6.** Xuất đúng hợp đồng `MethodResult`: backward map dày ở `normalized_minus1_plus1`, để evaluator chung đọc được.

### 1.3 Vì sao không làm từng mẹo riêng lẻ

Stage 5 đã thử nhiều hướng riêng lẻ. Mỗi hướng hoặc không có tác dụng, hoặc chỉ giúp một phần:

| Hướng | Kết quả Stage 5 | Kết luận |
|---|---|---|
| Xoay ảnh, ghép theo trục | Tệ hơn rõ rệt (F2) | Loại |
| Chạy mạng lần hai | Tệ hơn +5 đến +8 px (F7) | Loại |
| Sửa vùng gấp | Thay đổi gần 0 (F4) | Loại |
| Chọn mô hình tốt nhất cho từng ảnh | Trần oracle 2.006 px, thấp hơn UVDoc chạy riêng (2.152) khoảng 0.15 px. Còn cần thêm một bộ chọn không dùng GT. | Lợi ích nhỏ, để sau |
| Fine-tune với loss trục dọc (kiểu AADD) | Cần GT và cần huấn luyện | Xem như hướng mở rộng ([mục 9](#9-hướng-mở-rộng-sau-e7)) |
| `flips4`, crop | Có ích nhưng chưa đủ cho V. Chưa thử kết hợp. | Giữ lại làm front-end |

AxisRefine giữ lại hai thành phần có ích. Nó thêm phần còn thiếu: một bước hiệu chỉnh hình học dựa trên tín hiệu trục dọc nhìn thấy được trong ảnh. Kèm theo là một cơ chế tự từ chối, để cả khối an toàn khi dùng cho mọi ảnh.

## 2. Tài liệu liên quan

### 2.1 Các công trình và phần AxisRefine kế thừa

| Công trình | Ý tưởng chính | AxisRefine mượn gì | Khác ở đâu |
|---|---|---|---|
| **RDGR**: Jiang et al., CVPR 2022 | Mạng dò dòng chữ và điểm biên. Đường dọc được ghép từ đầu mút các dòng chữ. Giải toàn bộ lưới biến dạng bằng QP (ADMM). Năng lượng gồm số hạng biên, số hạng dòng chữ thẳng và điều chuẩn bi-harmonic. | Dạng năng lượng (dòng chữ thẳng, neo biên, điều chuẩn bi-harmonic). Ý tưởng lấy đường dọc từ đầu mút dòng. | RDGR dò trên ảnh còn méo bằng mạng đã huấn luyện và giải toàn bộ biến dạng. AxisRefine dò trên ảnh đã gần phẳng bằng CV cổ điển, chỉ giải phần dư nhỏ, và có prior từ mạng. |
| **AADD**: Wang et al., AAAI 2026 | Loss căn trục: phương sai tọa độ dọc theo từng hàng và cột của lưới. Tiền xử lý bằng minAreaRect, crop rồi chạy lại mạng. Đề xuất metric AAD. | Bước crop (S0). Dạng "phương sai theo trục" của E_H và E_V. | Loss của AADD cần GT và cần huấn luyện. AxisRefine áp nguyên lý này lúc suy luận, trên tín hiệu nhìn thấy trong ảnh. |
| **D2Dewarp**: Li et al., arXiv 2025 | Học đồng thời tập đường ngang và tập đường dọc: biên trên/dưới so với biên trái/phải của trang, bảng, hình, đoạn văn. Hợp nhất H–V. Có bộ dữ liệu DocDewarpHV. Chỉ ra rằng các phương pháp trước chủ yếu khai thác chiều ngang. | Danh mục tín hiệu dọc (biên khối chữ, bảng, hình). | Cần huấn luyện và nhãn H/V. |
| **MataDoc**: arXiv 2023 | Ràng buộc nhất quán theo chiều dọc trên điểm điều khiển của dòng chữ, kèm số hạng lề | Dùng lề làm tín hiệu | Là loss huấn luyện |
| **Marior**: ACM MM 2022 | Bỏ lề, sau đó nắn nội dung qua nhiều vòng, số vòng tự điều chỉnh | Ý tưởng "căn lề trước, tinh chỉnh sau" và dừng thích nghi (tương ứng cổng S5) | Các vòng lặp dùng mạng. E6 cho thấy chạy lại các mô hình đang dùng trên ảnh đã nắn bị lệch phân phối. |
| **DocScanner**: arXiv 2021 | Tinh chỉnh lặp hồi quy bên trong mạng | Tinh chỉnh từng bước | Học được, không dùng lại cho mô hình khác |
| **FTDR** (ICCV 2023), **ForCenNet** (ICCV 2025), **LA-DocFlatten** (TOG 2023) | Dùng tiền cảnh: chữ, đường thẳng, bố cục. ForCenNet có thêm loss nhất quán độ cong. | Danh mục tín hiệu tiền cảnh | Học được, cần huấn luyện |
| **PaperEdge**: SIGGRAPH 2022 | Giám sát yếu bằng biên trang trên ảnh thật (bộ DIW). Đề xuất metric AD. | Neo biên (E_bd). Dùng AD để đánh giá. | Cần huấn luyện |
| **Kil, Seo, Koo, Cho**: ICDAR 2017 | Dùng dòng chữ và đoạn thẳng, giả định chúng nằm ngang hoặc dọc. Loại dần các đoạn khớp kém. | IRLS và loại tín hiệu sai. Đoạn thẳng từ LSD. | Tối ưu toàn bộ mô hình bề mặt từ ảnh méo |
| **Kim, Koo, Cho**: Pattern Recognition 2015 | Nắn trang bằng tối ưu dựa trên dòng chữ | Số hạng dòng chữ | Như trên |
| **Tian & Narasimhan**: CVPR 2011 | Cấu trúc dòng chữ, cộng với thống kê nét chữ để suy ra hướng dọc | Số hạng nét dọc, dạng tùy chọn ([mục 9](#9-hướng-mở-rộng-sau-e7)) | Dựng lại bề mặt 3D từ ảnh méo |
| **Meng et al.**: TPAMI 2012 | Mô hình bề mặt trụ tổng quát (GCS) | Tham khảo về giả định bề mặt | Mô hình tham số toàn cục |
| **Page Dewarp**: Zucker 2016, tài liệu nhánh classical của nhóm | Ngưỡng thích nghi → hình thái học → contour → PCA → các đoạn dòng chữ (span). Khớp bề mặt bậc ba bằng Powell. | Pipeline dò span dòng chữ (tín hiệu H1) | Mô hình bề mặt tham số, tối ưu phi tuyến trên ảnh méo |

Bộ ba mô hình nền là DocTr (Feng et al., ACM MM 2021), DocGeoNet (Feng et al., ECCV 2022) và UVDoc (Verhoeven et al., SIGGRAPH Asia 2023). Cả ba đã có adapter được ghim phiên bản trong repo.

### 2.2 Khoảng trống mà AxisRefine nhắm tới

Trong phạm vi nhóm tìm được, chưa có công trình nào làm đồng thời cả bốn việc sau:

1. Lấy backward map của một mạng đã huấn luyện làm điểm xuất phát.
2. Dò tín hiệu **cả hai trục** bằng CV cổ điển trên ảnh **đã nắn sơ bộ**.
3. Giải phần dư bằng bình phương tối thiểu có cổng chấp nhận.
4. Không cần huấn luyện, và dùng chung được cho nhiều mô hình.

Nhóm cũng chưa thấy công trình nào kết hợp test-time adaptation với dewarping.

**Giới hạn của phần tìm hiểu.** Nhóm tìm theo từ khóa trên arXiv và trang của các hội nghị, không đọc toàn văn mọi bài. Các số liệu công bố bên dưới chưa được nhóm tái lập. Vì vậy, nhận định "chưa có công trình nào" chỉ đúng trong phạm vi đã tìm.

### 2.3 Số liệu công bố đáng chú ý (theo bảng trong bài, chưa tái lập)

| Nguồn | Tập | Trước → sau | Ý nghĩa với AxisRefine |
|---|---|---|---|
| AADD, UVDoc → AADD | DocUNet | MS-SSIM 0.545 → 0.543, LD 6.827 → 6.249, AD 0.316 → 0.278, AAD 0.125 → 0.099, CER 0.193 → 0.150 | Ràng buộc căn trục giúp rõ ở LD, AD và CER. MS-SSIM gần như đứng yên. |
| AADD, UVDoc → AADD | DIR300 | LD 7.730 → 4.261, CER 0.237 → 0.132 | Hiệu ứng lớn trên ảnh chụp thật |
| RDGR | DocUNet | CER 0.2068, ED 896.48, MS-SSIM 0.4922, LD 9.36 | Một phương pháp chủ yếu dựa trên tối ưu tín hiệu vẫn cạnh tranh được |

Hệ quả: E7 phải báo cáo **LD, AD và CER**, không chỉ MS-SSIM, vì cải thiện về độ thẳng có thể không hiện ra trong MS-SSIM.

## 3. Phương pháp AxisRefine

### 3.1 Ký hiệu và quy ước

- Quy ước tọa độ theo [geometry_conventions.md](../reference/geometry_conventions.md): tọa độ `(x, y)`, backward map lưu *vị trí nguồn* cho mỗi pixel đầu ra, `align_corners=True`.
- **Đơn vị làm việc** là px trên canvas 1000×1000, giống đơn vị của H/V. Nhờ vậy, ngưỡng của bộ giải và của cổng so trực tiếp được với metric.
- $\Omega$ là khung đầu ra. $B_{ens}: \Omega \to$ ảnh nguồn là bản đồ của front-end.
- $R_0 = I \circ B_{ens}$ là ảnh đã nắn sơ bộ. $R_0^{+}$ là cùng ảnh đó, render trên khung mở rộng thêm $\delta$ = 5% mỗi phía, để nhìn thấy biên trang nếu nó nằm ngoài khung.
- AxisRefine tìm một **hiệu chỉnh ngược** $C: \Omega \to \Omega$. Bản đồ cuối cùng là $B = B_{ens} \circ C$, tức `compose(B_ens, C)` trong [iterative.py](../../experiments/iterative.py).
- Bộ giải làm việc với **nghịch đảo** của nó, $F = C^{-1}$, với $F(p) = p + f(p)$ ánh xạ điểm $p$ trên $R_0$ về khung phẳng.

**Vì sao giải $F$ thay vì $C$.** Tín hiệu được dò trên $R_0$. Ràng buộc "sau hiệu chỉnh, các điểm này nằm trên một đường ngang" viết thành $F_y(p_k) = y_\ell$, và ràng buộc này **tuyến tính** theo $f$. Nếu tham số hóa $C$ thì ràng buộc chứa $C^{-1}(p_k)$ và trở thành phi tuyến. RDGR cũng giải ánh xạ thuận rồi mới suy ra ánh xạ ngược.

**Tham số hóa.** Mỗi thành phần $f_c$, với $c \in \{x, y\}$, là tổ hợp tuyến tính của các hàm cơ sở song tuyến tính $\varphi_j$ trên lưới điều khiển $n \times n$ (mặc định $n = 32$, phủ cả khung mở rộng):

$$f_c(p) = \sum_j \varphi_j(p)\,\theta_{c,j} = \Phi(p)\,\theta_c .$$

### 3.2 Sơ đồ

```
ảnh gốc I
  │
  ├─[S0] mạng, 1 lượt ─► B1 ─► minAreaRect quanh vùng trang ─► ảnh crop I_c
  │
  └─[S1] mạng trên I_c × {identity, hflip, vflip, rot180} ─► 4 bản đồ (đưa về khung gốc)
              │                                        │
              ▼                                        ▼
       B_ens = trung bình                      U = độ phân tán (px)
              │                                        │
  [S2] R0+ = I lấy mẫu bằng B_ens mở rộng 5%           │
       tín hiệu H: dòng chữ, đường kẻ ngang, biên trên/dưới
       tín hiệu V: lề khối chữ, đường kẻ dọc, biên trái/phải
              │                                        │
  [S3] giải f_y từ tín hiệu H và f_x từ tín hiệu V ◄─── prior mạnh/yếu theo U
              │
  [S4] đảo f → C bằng lặp điểm bất động; B = B_ens ∘ C
              │
  [S5] cổng riêng từng trục: đủ tín hiệu? kiểm tra chéo tốt lên? Jacobian ổn?
         │ nhận trục a                 │ từ chối trục a
         ▼                             ▼
      giữ f_a                       f_a = 0
              │
  lấy mẫu I đúng một lần bằng B (bicubic) ─► MethodResult(image, B, metadata)
```

### 3.3 S0: căn trục bằng crop

- **Đầu vào:** ảnh gốc $I$. **Đầu ra:** phép biến đổi affine $A$ (pixel crop → pixel nguồn) và ảnh crop $I_c$.
- Chạy mạng một lượt để có $B_1$. Dựng hình chữ nhật diện tích nhỏ nhất quanh vùng trang mà $B_1$ trỏ tới, mở rộng thêm một lề, rồi crop và xoay ảnh. Code đã có sẵn: `crop_affine(B1, source_size, margin)` và `crop_image` trong [iterative.py](../../experiments/iterative.py). Góc xoay được giới hạn trong ±45°, nên trang không bao giờ bị lật ngang.
- Ở E6, lề là 0.05. AADD dùng 0.03 cho UVDoc và 0.06 cho DocUNet. Giá trị lề và việc bật S0 cho từng mô hình sẽ được **chọn trên tập dev**, không chọn trên tập test. Lý do: F6 cho thấy UVDoc gần như không được lợi từ crop.

### 3.4 S1: ensemble và độ bất đồng

- Chạy mạng trên $I_c$ với bốn biến đổi `identity`, `hflip`, `vflip`, `rot180` bằng `predict_canonical`. Đưa các bản đồ về khung chuẩn, lấy trung bình bằng `ensemble.combine(maps, "mean")`, rồi đưa về tọa độ ảnh gốc bằng `lift_crop_map`. Kết quả là $B_{ens}$.
- Độ bất đồng tại từng pixel: $U = \texttt{dispersion}(maps, crop\_size)$, quy đổi sang px canvas.
- Tổng cộng **5 lượt suy luận** mỗi ảnh: 1 lượt cho S0 và 4 lượt cho S1. Mọi biến thể ablation phía sau dùng lại cache bản đồ (`MapStore`), nên không phải chạy thêm mạng.
- E2 chỉ đo ρ cấp ảnh với TTA6, chưa đo với `flips4` trên ảnh crop. M1 sẽ đo lại.

### 3.5 S2: dò tín hiệu trên ảnh đã gần phẳng

**Vì sao dò trên $R_0$ mà không dò trên ảnh gốc.** Trên $R_0$, dòng chữ đã gần thẳng và gần nằm ngang, các lề đã gần thẳng đứng. Hình thái học theo trục và LSD hoạt động tốt nhất trong tình huống này. Đây cũng là điều kiện mà các phương pháp cổ điển (Kim 2015, Kil 2017) giả định. E6 cho thấy *mạng* bị lệch phân phối khi chạy trên $R_0$. CV cổ điển không có vấn đề đó, vì nó chỉ dựa trên giả định hình học chứ không dựa trên phân phối dữ liệu huấn luyện.

**Tiền xử lý.** Render $R_0^{+}$ với cạnh dài khoảng 1600 px (tham số). Chuyển sang ảnh xám. Chuẩn hóa bóng bằng cách chia cho nền đã làm mờ mạnh. Nhị phân hóa bằng ngưỡng thích nghi theo trung bình cục bộ (`cv2.adaptiveThreshold`) trên ảnh đã chuẩn hóa bóng. $h_c$ là trung vị chiều cao các thành phần liên thông nhỏ. Mặt nạ trang tách giấy khỏi nền bằng ngưỡng Otsu trên ảnh xám đã làm mờ, giữ thành phần chiếm ưu thế ở giữa khung rồi lấp lỗ.

| Mã | Trục | Tín hiệu | Cách dò | Bộ lọc chính |
|---|---|---|---|---|
| H1 | H | Dòng chữ | Giãn ảnh nhị phân theo chiều ngang (rộng khoảng $h_c$). Các thành phần liên thông thành span, theo kiểu Page Dewarp. Ghép các span thẳng hàng thành dòng. Lấy điểm tâm dòng mỗi 10 px canvas. | Tỉ lệ rộng/cao > 4, chiều cao dòng trong $[0.5, 3]\,h_c$, góc PCA < 20° |
| H2 | H | Đường kẻ ngang | LSD (`cv2.createLineSegmentDetector`), gộp các đoạn thẳng hàng | Dài ≥ 15% chiều rộng, góc < 15° |
| H3 | H | Biên trên và dưới | Hai chuỗi trên/dưới của đường viền mặt nạ trang | Chỉ dùng khi mặt nạ rõ (độ tương phản giữa giấy và nền đủ lớn) |
| V1 | V | Lề khối chữ | Lấy đầu mút trái (và phải) của các dòng H1. Gom cụm 1D theo $x$ (băng thông khoảng $h_c$). Trong mỗi cụm, khớp đường $x = a + b\,y$ bằng RANSAC. | Ít nhất 4 điểm inlier, phủ ≥ 15% chiều cao, độ dốc < tan 15°. Lề phải chỉ dùng khi tỉ lệ inlier cao (chữ căn đều hai bên). |
| V2 | V | Đường kẻ dọc | LSD gần thẳng đứng: kẻ bảng, vạch chia cột, khung hình | Dài ≥ 10% chiều cao, lệch < 15° so với phương dọc |
| V3 | V | Biên trái và phải | Hai chuỗi trái/phải của đường viền mặt nạ trang | Như H3 |
| HV | H + V | Khung hình, khung bảng | Contour xấp xỉ được bằng tứ giác (`approxPolyDP`) | Diện tích ≥ 1% trang |

- Mỗi tín hiệu là một `Cue(axis, kind, points, weight)`. Trọng số ban đầu tùy loại: dòng chữ 1.0, đường kẻ 1.5, biên $\gamma$. Trọng số nhân thêm theo độ dài tín hiệu.
- V1 khác RDGR ở cách nối đầu mút. RDGR nối đầu mút các dòng liền kề bằng cửa sổ tìm kiếm và ngưỡng góc (Algorithm 1). V1 gom cụm toàn cục rồi khớp RANSAC. Đoạn thụt đầu dòng tự tạo thành một cột riêng, mà cột đó vẫn thẳng đứng, nên vẫn là tín hiệu đúng.
- Mỗi ảnh lưu thêm một ảnh chồng lớp hiển thị các tín hiệu đã dò, để kiểm tra bằng mắt ở M2.

### 3.6 S3: giải phần dư

Hai trục được giải **tách rời**. Tín hiệu H chỉ ràng buộc $f_y$, tín hiệu V chỉ ràng buộc $f_x$. Phần điều chuẩn cũng tách theo từng thành phần. Nhờ vậy, mỗi trục có thể được bật, tắt hoặc đi qua cổng độc lập, và ablation A5 ("chỉ V") đo đúng đóng góp của trục dọc.

Năng lượng cho trục $y$, với $\mathcal{H}$ là tập tín hiệu ngang, $y_\ell$ là mức (tự do) của đường $\ell$, và $\mathcal{B}_y$ là các điểm biên trên/dưới có đích $\bar y_b \in \{0, 999\}$:

$$
E_y(\theta_y,\{y_\ell\}) =
\underbrace{\sum_{\ell\in\mathcal{H}}\sum_{k} w_{\ell k}\big(p^{y}_{\ell k} + f_y(p_{\ell k}) - y_\ell\big)^2}_{E_H:\ \text{đường ngang thẳng}}
+ \gamma\underbrace{\sum_{b\in\mathcal{B}_y} w_b\big(p^{y}_{b} + f_y(p_b) - \bar y_b\big)^2}_{E_{bd}:\ \text{biên về mép khung}}
+ \lambda\underbrace{\theta_y^{\top} L\,\theta_y}_{E_{bend}}
+ \underbrace{\sum_j \mu_j\,\theta_{y,j}^2}_{E_{prior}}
$$

Năng lượng $E_x$ viết đối xứng, với tín hiệu dọc $\mathcal{V}$, mức $x_m$ và biên trái/phải.

- **$E_H$, $E_V$: phương sai theo trục.** Mỗi đường có một mức tự do, nên năng lượng chỉ phạt độ *cong*, không ép đường về một vị trí định trước. Đây chính là phương sai theo hàng/cột trong loss của AADD, nhưng đo trên tín hiệu nhìn thấy trong ảnh thay vì trên lưới GT.
- **$E_{bend}$: điều chuẩn bi-harmonic.** $L = D_{xx}^{\top}D_{xx} + 2D_{xy}^{\top}D_{xy} + D_{yy}^{\top}D_{yy}$ trên lưới điều khiển, tức năng lượng tấm mỏng. RDGR dùng dạng $(\varphi_{xx}+\varphi_{yy})^2 + \beta\varphi_{xy}^2$. Cả hai dạng có thể thử như một lựa chọn trong config.
- **$E_{prior}$: tin mạng ở đâu.** $\mu_j = \mu / (1 + U_j/U_0)$, trong đó $U_j$ là độ bất đồng trung bình trong vùng ảnh hưởng của nút $j$ và $U_0$ là trung vị của $U$ trên trang. Nơi mạng chắc chắn thì prior mạnh, $f$ gần 0. Nơi các bản đồ bất đồng thì cho phép hiệu chỉnh nhiều hơn. Vì ρ trong cùng ảnh chỉ 0.17 (F9), trọng số theo $U$ được tách riêng thành ablation A7, không coi là phần lõi.
- **Chuẩn hóa.** Mỗi số hạng chia cho số hàng của nó, để $\lambda, \mu, \gamma$ không phụ thuộc vào số tín hiệu dò được.

**Tránh suy biến.** Trường affine $f_y = -p_y + c$ có năng lượng uốn bằng 0 và làm mọi đường "thẳng" bằng cách dồn chúng về cùng một mức. Ba cơ chế ngăn điều này:

1. $E_{prior}$ phạt $\|\theta\|^2$.
2. Neo biên cố định vị trí và tỉ lệ.
3. Khi một trục không có tín hiệu biên, thêm hai ràng buộc mềm: trung bình $f$ bằng 0 và trung bình $\partial f_c/\partial c$ bằng 0, tức không đổi tỉ lệ toàn cục.

Ngoài ra, $|\theta|$ không được vượt $f_{max}$: nếu nghiệm vượt, prior được làm cứng dần (nhân 4 mỗi lần) cho tới khi vừa, sau đó cắt ở $\pm f_{max}$.

**Bộ giải.** Mỗi trục là một bài toán bình phương tối thiểu tuyến tính với khoảng $n^2 + |\mathcal{H}| \approx 1.1$ nghìn ẩn. Ma trận thiết kế được dựng một lần; mỗi vòng IRLS chỉ đổi trọng số hàng rồi giải hệ phương trình chuẩn bằng Cholesky (dạng dense, vì các cột mức $y_\ell$ làm phân rã thưa bị lấp đầy).

**Chống tín hiệu sai** (IRLS, theo tinh thần Kil 2017):

- Sau mỗi lần giải, đặt lại trọng số theo Huber: $w \leftarrow w^{0}\min(1, \delta/|r|)$, với $\delta$ = 1.5 px. Lặp 5 vòng.
- Tín hiệu nào có trung vị $|r| > 3\delta$ sau khi khớp thì bị loại hẳn, vì nhiều khả năng đó là nội dung cong thật: đồ thị, logo, chữ nghệ thuật.

### 3.7 S4: đảo ngược và ghép bản đồ

- **Đảo $F$ thành $C$** bằng lặp điểm bất động: $c^{(0)}(u) = u - f(u)$, rồi $c^{(t+1)}(u) = u - f(c^{(t)}(u))$, với $T = 10$ vòng. Phép lặp hội tụ khi $\sup\|\nabla f\| < 1$. Với phần dư nhỏ và mượt, điều kiện này luôn thỏa (cổng S5 kiểm tra lại). Kiểm tra cuối: $\max_u \|F(c(u)) - u\| < 0.05$ px.
- **Ghép:** $B = $ `compose(B_ens, C)`. Hàm `compose` hiện dùng padding `border`. Nếu $C$ trỏ ra ngoài khung quá 1%, dùng bản $B_{ens}$ mở rộng bằng ngoại suy tuyến tính (`extend_map`, chính hàm dùng để render $R_0^{+}$) thay cho kẹp biên.
- **Lấy mẫu ảnh một lần** bằng $B$. Ảnh giao cho người dùng dùng bicubic (F10). Khi so ablation hình học, mọi biến thể dùng cùng bilinear theo kiểu upstream (`iterative.rectify`), để tách tác động của hình học khỏi tác động của bộ lấy mẫu.

### 3.8 S5: cổng chấp nhận theo từng trục

Mỗi trục $a \in \{x, y\}$ được xét độc lập. Trục bị từ chối thì $f_a = 0$.

1. **Đủ tín hiệu.**
   - Trục $y$: ít nhất 3 tín hiệu H, phủ ≥ 30% chiều cao trang.
   - Trục $x$: ít nhất 2 tín hiệu V (tính cả biên), phủ ≥ 30% chiều rộng.
2. **Kiểm tra chéo không cần GT.**
   - Chia tín hiệu thành 2 phần theo thứ tự vị trí xen kẽ. Khớp trên một phần, đo độ thẳng trên phần còn lại, rồi đổi vai.
   - Độ thẳng của một tín hiệu là $s_\ell(f) = \operatorname{std}_k\big(p^{a}_{\ell k} + f_a(p_{\ell k})\big)$, cùng tinh thần với độ lệch chuẩn pixel trên đường của phép đo H/V. $S(Q; f)$ là trung bình có trọng số của $s_\ell$ trên tập $Q$.
   - Mức cải thiện là $g = 1 - S(Q; f_{\text{khớp trên } Q^c}) / S(Q; 0)$. Trục được nhận khi $\min(g_1, g_2) \ge g_{min}$. Sau đó giải lại trên toàn bộ tín hiệu.
3. **Hình học lành mạnh** (dùng `jacobian_stats`).
   - `foldover_fraction(B)` không vượt quá `foldover_fraction(B_ens)`.
   - `anisotropy_p95` không tăng quá 5%.
   - Phép đảo ở S4 hội tụ.
   - $\max|f| < f_{max}$.
4. **Cờ cấp ảnh.**
   - Lưu $\bar U$, độ bất đồng trung bình trên trang, vào metadata cùng một cờ `review_flag` khi $\bar U$ vượt phân vị 90 của tập dev.
   - Cờ này **không** thay đổi bản đồ. Nó phục vụ việc xếp hạng ảnh cần xem lại, đúng chỗ E2 cho thấy độ bất đồng có ích.

Nhờ cổng, trang trắng hoặc trang chỉ có hình tự động quay về $B_{ens}$. Khi đó, kết quả xấu nhất của AxisRefine bằng kết quả của front-end.

### 3.9 Tham số khởi điểm

Đây là giá trị ban đầu, chưa tune. Giá trị cuối cùng được chọn trên tập dev rồi khóa lại, kèm digest của config.

| Tham số | Khởi điểm | Dải thử trên dev |
|---|---|---|
| Lề crop S0 | 0.05 (như E6) | {0.03, 0.05, 0.08}, bật/tắt theo mô hình |
| Lưới điều khiển $n$ | 32 | {16, 24, 32} |
| $\lambda$ (uốn) | 10 | lưới log, 5 mức |
| $\mu$ (prior) | 0.001 | lưới log, 5 mức |
| $\gamma$ (biên) | 1.0 | {0, 0.5, 1} |
| $\delta$ (Huber) | 1.5 px | cố định |
| $f_{max}$ | 30 px (3% canvas) | {20, 30, 50} |
| $g_{min}$ | 0.10 | {0.05, 0.10, 0.20} |
| Bước lấy điểm trên tín hiệu | 10 px | cố định |
| Cạnh dài khi render $R_0^{+}$ | 1600 px | {1200, 1600, 2000} |
| Số vòng đảo $T$ | 10 | cố định |

### 3.10 Chi phí tính toán

- **GPU:** 5 lượt suy luận mỗi ảnh, so với 1 lượt khi chạy gốc. Đây là phần tốn nhất.
- **CPU:**
  - Render $R_0^{+}$ và dò tín hiệu: tỉ lệ với số pixel.
  - Bộ giải: hai bài toán thưa khoảng 1.1 nghìn ẩn, 5 vòng IRLS. Phần này nhỏ so với dò tín hiệu.
  - Đảo bản đồ: 10 lần `grid_sample` ở độ phân giải đầu ra.
- Thời gian thật sẽ được đo ở M4 và ghi theo từng bước trong `metadata["timings"]`. Báo cáo sẽ có thêm cấu hình "lite" (crop + identity, 2 lượt suy luận) để thấy đánh đổi giữa chi phí và chất lượng.

## 4. Vì sao đây là một khối thống nhất

Mọi thành phần cùng phục vụ một mục tiêu: **đường ngang và đường dọc của trang phải thẳng.** Mục tiêu này cũng là thứ mà phép đo H/V chấm. Bảng dưới cho thấy mỗi phát hiện của Stage 5 được xử lý ở đâu.

| Phát hiện | Thành phần xử lý | Cách xử lý |
|---|---|---|
| F1: V yếu | S2 (V1–V3), S3 ($E_V$), cổng riêng cho trục $x$ | Thêm tín hiệu dọc tường minh, giải riêng $f_x$ |
| F2: xoay ảnh làm hỏng | S2 | Không xoay. Tín hiệu dọc lấy ngay trong khung đúng hướng. |
| F3: mạng bỏ qua lề và đường kẻ | S2 (V1, H2, V2) | Đưa đúng thông tin mạng đang bỏ qua vào bộ giải |
| F4: lỗi mượt, toàn cục | S3 | Trường mượt trên lưới thưa, điều chuẩn bi-harmonic |
| F5: `flips4` có ích | S1 | Front-end |
| F6: crop có ích | S0 | Front-end, bật theo mô hình |
| F7: chạy mạng lần hai làm hỏng | S2–S3 | Lần hiệu chỉnh thứ hai dùng CV cổ điển và tối ưu, không dùng mạng |
| F8: lấy mẫu nhiều lần làm mờ | S4 | Ghép bản đồ, lấy mẫu ảnh một lần |
| F9: bất đồng có ích ở cấp ảnh | S3 ($\mu_j$), S5 (cờ cấp ảnh) | Trọng số mềm và cờ xem lại, không ra quyết định cục bộ |
| F10: bộ lấy mẫu ảnh hưởng OCR | S4 | Bicubic cho ảnh xuất ra |
| F11: nhiễu nền 0.2 px | S5 và E7 | Dung sai cổng và ngưỡng "có hại" ≥ 0.2 px, tắt TF32 |

Một hàm năng lượng duy nhất ($E_H + E_V + E_{bd} + E_{bend} + E_{prior}$) vừa là mục tiêu tối ưu ở S3, vừa là thước đo không cần GT ở S5. Sau này, cùng hàm đó có thể làm loss tự giám sát nếu nhóm chuyển sang fine-tune ([mục 9](#9-hướng-mở-rộng-sau-e7)).

## 5. Tích hợp vào hệ thống hiện có

### 5.1 Nguyên tắc

- **Không sửa code chung** (`data/`, `geometry/`, `evaluation/`, `models/`, `scripts/`, các config chung, `documentation/README.md`). AxisRefine chỉ *import* các thành phần này.
- Code riêng nằm trong `experiments/axisrefine/`, theo tiền lệ của Stage 5.
- Không đụng các nhánh khác. Tài liệu Page Dewarp trên nhánh `research/classical-document-unwarping` chỉ dùng để tham khảo.
- GitHub và Drive phải giống nhau. Mỗi lần đổi code thì dựng lại zip release bằng `python -m experiments.release` và thay file trên Drive.

### 5.2 Bố cục module

```
experiments/axisrefine/
  __init__.py
  frontend.py   S0 + S1: crop, flips4, B_ens, U, cache bằng MapStore
  cues.py       S2: Cue, extract_cues(), vẽ ảnh chồng lớp
  energy.py     S3: basis_matrix(), bending_operator(), solve_axis() có IRLS, straightness()
  warp.py       S4: extend_map(), field_at(), invert_residual(), compose_extended()
  gate.py       S5: coverage(), holdout_gains(), geometry_check()
  method.py     Variant, AxisRefineMethod: ảnh RGB uint8 -> MethodResult
  run.py        CLI: nạp mô hình và records, mỗi biến thể một inference run qua scripts.run_method.run_method
  analyze.py    CLI: bảng so sánh theo cặp (Wilcoxon, bootstrap, Holm, tỉ lệ làm hỏng) từ các evaluation run
configs/experiments/axisrefine.yaml
tests/test_axisrefine.py
```

### 5.3 Các hàm có sẵn sẽ được dùng lại

| Hàm | Vị trí | Dùng ở |
|---|---|---|
| `crop_affine`, `crop_image`, `lift_crop_map` | [experiments/iterative.py](../../experiments/iterative.py) | S0 |
| `compose`, `rectify`, `sharpness` | [experiments/iterative.py](../../experiments/iterative.py) | S4, kiểm tra độ nét |
| `predict_canonical`, `doctr_family_predictor`, `uvdoc_predictor` | [experiments/predictors.py](../../experiments/predictors.py) | S0, S1 |
| `canonicalize_map`, `apply_image` | [experiments/transforms.py](../../experiments/transforms.py) | S1 |
| `dense_map`, `common_maps`, `combine` | [experiments/ensemble.py](../../experiments/ensemble.py) | S1 |
| `dispersion` | [experiments/uncertainty.py](../../experiments/uncertainty.py) | S1 ($U$) |
| `dense_from_native`, `resample_map`, `to_pixels`, `MapStore` | [experiments/maps.py](../../experiments/maps.py) | S1, cache |
| `jacobian_stats` | [experiments/jacobian.py](../../experiments/jacobian.py) | S5 |
| `render_with_map`, `ocr_text`, `cer` | [experiments/resampling.py](../../experiments/resampling.py) | Ảnh xuất ra, E7 OCR |
| `LineScorer` | [experiments/linescore.py](../../experiments/linescore.py) | E7: H/V nhanh |
| `paired_summary`, `holm`, `bootstrap_ci`, `spearman` | [experiments/stats.py](../../experiments/stats.py) | E7: thống kê |
| `ExperimentRun` | [experiments/common.py](../../experiments/common.py) | Chạy tiếp được khi bị ngắt, digest của config |
| `smooth_map` | [experiments/testing.py](../../experiments/testing.py) | Test: tạo biến dạng tổng hợp |
| `MethodResult` (chỉ dùng) | [models/interfaces.py](../../models/interfaces.py) | Hợp đồng đầu ra |
| `run_method` (chỉ dùng) | [scripts/run_method.py](../../scripts/run_method.py) | Lưu inference run |
| `evaluate_inference_run` (chỉ dùng) | [evaluation/runner.py](../../evaluation/runner.py) | Chấm bằng evaluator chung |

### 5.4 Hợp đồng đầu ra

`AxisRefineMethod(image_rgb)` trả về:

- `status="OK"`.
- `image`: ảnh nắn với kích thước bằng ảnh nguồn, giống quy ước của các adapter hiện có. Bộ lấy mẫu theo config.
- `backward_map = B`, mảng float32 H×W×2, khớp kích thước ảnh và toàn giá trị hữu hạn. `map_space="normalized_minus1_plus1"`.
- `metadata` gồm:
  - trạng thái chấp nhận của từng trục;
  - số tín hiệu mỗi loại;
  - $g_1, g_2$;
  - $\bar U$ và `review_flag`;
  - ma trận affine của crop;
  - thời gian từng bước;
  - digest của config.

Khi bước hiệu chỉnh gặp lỗi, phương thức vẫn trả `OK` với $B_{ens}$ và ghi `metadata["refine_status"] = "fallback:<lý do>"`, vì $B_{ens}$ là một đầu ra hợp lệ. Chỉ khi chính mô hình lỗi thì trả `FAILED` kèm `failure_reason`.

Evaluator chung đọc được kết quả mà không cần sửa gì. Protocol UVDoc chọn bản đồ dày đã chuẩn hóa khi không có lưới thô 45×31 (`evaluation.runner.uvdoc_backward_map`), và `samples.csv` ghi lại nguồn bản đồ đã dùng. `run_method` lưu bản đồ bằng `npz` nén. Một bản đồ 2000×1500×2 float32 không nén nặng khoảng 24 MB, nên chỉ lưu bản đồ dày cho những tập cần chấm H/V.

Mỗi biến thể ablation là một `method_id` riêng, vì vậy mỗi biến thể có một inference run và một evaluation run riêng, không ghi đè lên nhau.

### 5.5 Chạy trên Colab

Không tạo notebook mới để tải lên. Code đến từ zip release đã đồng bộ. Chạy bằng một cell `!python -m experiments.axisrefine.run ...` trong notebook Stage 5 đang có (lệnh đầy đủ ở mục 5.7). CLI tự tắt TF32 (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`) để giảm nhiễu giữa các lần chạy.

### 5.6 Kiểm thử

Mọi test dùng dữ liệu tổng hợp, không cần dataset hay trọng số thật, theo quy ước của `tests/conftest.py`.

| Test | Nội dung | Đạt khi |
|---|---|---|
| T1 | Front-end với một predictor giả trả về lưới đã biết | Bản đồ đưa về ảnh gốc khớp với lưới thật, sai số < 1e-4 |
| T2 | Dò tín hiệu trên trang tổng hợp (các thanh giả dòng chữ, đường kẻ, lề trái thẳng), được làm cong nhẹ bằng `smooth_map` | Đủ số dòng, có cụm lề trái, góc nằm trong ngưỡng |
| T3 | Bộ giải: tạo điểm tín hiệu từ một $f^{*}$ đã biết | Khôi phục $f^{*}$ trong dung sai. Không có tín hiệu thì $f = 0$. Không bị sập về trường affine. |
| T4 | Đảo bản đồ và ghép | Sai số vòng $F(C(u)) - u$ < 0.05 px khi $\|\nabla f\| < 0.3$ |
| T5 | Cổng | Tín hiệu nhiễu hoặc trang trắng thì trả về $B_{ens}$ |
| T6 | `AxisRefineMethod` | `MethodResult` hợp lệ: kích thước khớp, giá trị hữu hạn, `map_space` đúng |

Toàn bộ `python -m pytest -q tests/` phải vẫn xanh.

### 5.7 Trạng thái cài đặt

**Đã có:**

- **Code S0–S5:** `frontend`, `cues`, `energy`, `warp`, `gate`, `method`.
- **CLI chạy E7** (`run.py`): mỗi biến thể A0–A9 thành một inference run riêng. Cache lượt suy luận được dùng chung giữa các biến thể.
- **CLI tổng hợp** (`analyze.py`): đọc `metrics/per_sample.csv` của evaluator chung.
- **Config** `configs/experiments/axisrefine.yaml`.
- **Test:** `tests/test_axisrefine.py`, 19 test tổng hợp, bao gồm một lần chạy đầu-cuối qua `run_method`.

Cách chạy trên Colab (repo root, GPU):

```bash
python -m experiments.axisrefine.run --model doctr_geotr_official --dataset uvdoc_benchmark --all \
    --source-dir /content/baseline_sources/doctr_geotr_official --checkpoint checkpoints/doctr_geotr_official
python scripts/evaluate.py --inference-run runs/inference/<run in ra> --protocol uvdoc_lines_official_n25_v1
python -m experiments.axisrefine.analyze --eval A0=runs/evaluation/<id> --eval A8=runs/evaluation/<id> \
    --out runs/experiments/axisrefine_e7/<model>_<dataset>.csv
```

Với UVDoc, `--checkpoint` là đường dẫn tới file checkpoint. Với DocTr/DocGeoNet, đó là thư mục chứa checkpoint.

**Chạy trên máy local, tự chạy tiếp khi bị ngắt** (`local_e7.py`). Một lệnh chạy cả ba bước: suy luận cho mọi mô hình và biến thể, đánh giá bằng evaluator chung (`uvdoc_lines_official_n25_v1`, CPU), rồi tổng hợp thành bảng so cặp.

```bash
python -m experiments.axisrefine.local_e7 --supervise --tag local_v1 --sources ../baseline_sources --device cuda
```

- **Tên thư mục cố định.** Mỗi run có tên cố định theo tag, dạng `runs/inference/ar_<biến thể>_<mô hình>_<tập>_<tag>`. Tên được rút gọn để đường dẫn không vượt 260 ký tự trên Windows, vì `cv2.imwrite` không ghi được đường dẫn dài hơn.
- **Chạy lại để tiếp tục.** Run nào đã có `summary.json` thì bỏ qua. Run bị ngắt giữa chừng được chuyển sang `_incomplete/` rồi chạy lại. Kết quả mạng và lời giải hiệu chỉnh của từng ảnh đều được cache, nên chạy lại rất nhanh. Phần đánh giá cũng bỏ qua như vậy.
- **`--supervise`** tự khởi động lại worker nếu nó lỗi và giữ Windows không ngủ trong lúc chạy.
- **Theo dõi** qua `runs/experiments/axisrefine_e7_<tag>/`: `progress.log`, `state.json`, `console.log`. File `summary.md` và `<mô hình>_comparisons.csv` được ghi lại sau mỗi mô hình.

**Lỗi phát hiện khi chạy thử 2 ảnh thật, đã sửa.** Phép đo đường UVDoc gọi `grid_sample` với padding bằng 0. Vì vậy pixel nào của backward map nằm ngoài [−1, 1] sẽ đọc ra màu đen và bị tính là pixel của đường thẳng. Phần hiệu chỉnh được ngoại suy ra ngoài khung trang, nên vài pixel ở mép trỏ ra ngoài ảnh nguồn.

- **Mức ảnh hưởng:** với UVDoc, chỉ 0.01–0.07% số pixel nằm ngoài, nhưng đủ đẩy độ lệch lên 111–355 px.
- **Cách sửa:** bản đồ *đã hiệu chỉnh* được kẹp vào [−1, 1], nghĩa là lấy mẫu ở mép ảnh thay vì nền đen. Tỉ lệ pixel bị kẹp được ghi vào `clamped_fraction` trong metadata.
- **Phạm vi:** bản đồ gốc của mạng (A0–A3) không bị đụng tới.
- **Sau khi kẹp:** số đo trở về bình thường, ví dụ ảnh 00001 với A5 đo được H 0.81, V 2.02.

**Kiểm tra trên trang tổng hợp.**

- **Thiết lập:** trang 1500×1900 có 26 dòng chữ giả và một đường kẻ dọc, bị uốn bằng một trường mượt đã biết. Predictor giả trả về bản đồ đồng nhất, nên toàn bộ phần uốn là phần dư mà AxisRefine phải sửa. Kết quả đo bằng độ lệch chuẩn tọa độ theo hàng/cột của bản đồ ghép, tính bằng px canvas.
- **Kết quả với bộ tham số khởi điểm hiện tại:**
  - A9 (bỏ front-end): H giảm từ 2.42 xuống 0.11, V từ 1.92 xuống 0.51.
  - A8 (đủ bước): H còn 0.23, V còn 0.50.
- **Vì sao đổi λ và μ:** bộ cũ ($\lambda$ = 1, $\mu$ = 0.1) chỉ đưa V xuống 1.65. Prior quá mạnh làm phần hiệu chỉnh không lan ra giữa các tín hiệu dọc.
- **Giới hạn:** đây chỉ là kiểm tra cài đặt, không phải kết quả thí nghiệm. Tham số vẫn phải được chọn trên tập dev.
- **Thời gian trên CPU** cho một ảnh cỡ này, mỗi biến thể có hiệu chỉnh: dò tín hiệu khoảng 1.1 s, giải khoảng 2 s, đảo và ghép bản đồ khoảng 0.8 s.

**Chưa làm:**

- M0: shim Octave cho E0b, đường Octave cho DocUNet/DIR300, loader uvmap cho UVDoc Final.
- Kết quả E7 đầy đủ: đang chạy local trên UVDoc Benchmark với tag `local_v1`, 3 mô hình × 11 biến thể.
- Bộ tham số chọn trên tập dev.

## 6. Thí nghiệm E7

### 6.1 Câu hỏi nghiên cứu

- **Q1.** Crop và `flips4` có cộng dồn hiệu quả không?
- **Q2.** Tín hiệu cổ điển dò trên ảnh gần phẳng có giảm V, và cả H, thêm nữa so với front-end không?
- **Q3.** Cổng có chặn được những ca bị hiệu chỉnh làm hỏng không?
- **Q4.** Hiệu quả có chuyển sang ảnh chụp thật (DocUNet, DIR300) không?

### 6.2 Dữ liệu và cách chia

| Tập | Vai trò | Số ảnh | Metric dùng được |
|---|---|---:|---|
| UVDoc Final, 200 ảnh chọn ngẫu nhiên với seed cố định | **Dev**: chọn tham số, quyết định bật S0 | 200 | H/V, sau khi có loader uvmap riêng (M0) |
| UVDoc Benchmark | **Test chính** cho H/V. Cũng là nơi kiểm chứng proxy không cần GT. | 50 | H/V, MS-SSIM/LD/AD (sau M0), CER |
| DocUNet (crop) | Test trên ảnh chụp thật | 130 | MS-SSIM/LD/AD (sau M0), CER/ED |
| DIR300 | Test trên ảnh chụp thật | 300 | MS-SSIM/LD/AD (sau M0), CER/ED |

- **Dev chỉ dùng DocTr và DocGeoNet.** UVDoc được huấn luyện trên dữ liệu UVDoc, nên kết quả của nó trên UVDoc Final không đại diện cho dữ liệu mới. Cần kiểm tra lại split huấn luyện của UVDoc trước khi quyết định có loại hẳn UVDoc khỏi dev hay không. Bộ tham số chọn trên dev được dùng nguyên cho cả ba mô hình ở test.
- Hàm `load_uvmap` của protocol chung đọc cố định thư mục `UVDoc_benchmark/uvmap`. Dev cần một loader riêng trong `experiments/`, dựa trên `data.uvdoc.auxiliary_path` và `read_auxiliary`. Loader này phải kiểm tra lại quy ước trục bằng bản đồ GT, giống phép kiểm tra 0.013 px ở E0, trước khi dùng.
- OCR trên DocUNet và DIR300 dùng tập con theo quy ước công bố. Danh sách ảnh cụ thể cần được xác nhận từ code công bố trước khi chạy. Phiên bản Tesseract phải được ghi lại, vì CER không so được giữa các phiên bản.
- **Tập test không bao giờ được dùng để chọn tham số.** Config được khóa bằng digest trước khi chạy test.

### 6.3 Metric

| Nhóm | Metric | Ghi chú |
|---|---|---|
| Độ thẳng | H, V, trung bình | Đã đối chiếu 12/12 với code chính thức (E0) |
| Ảnh | MS-SSIM, LD, AD | Phụ thuộc SIFT flow, cần xong M0 |
| Văn bản | CER, ED | Tesseract, cùng bộ lấy mẫu giữa các biến thể |
| Proxy không cần GT | $S$ trên tín hiệu giữ lại | Báo cáo trên mọi tập, kiểm chứng trên UVDoc Benchmark |
| Hình học | `foldover_fraction`, SDlogJ, anisotropy p95 | Đảm bảo hiệu chỉnh không tạo gấp |
| Cổng | Tỉ lệ chấp nhận theo trục, tỉ lệ ảnh bị làm hỏng | "Hỏng" là tệ hơn > 0.2 px (F11) |
| Chi phí | Số lượt suy luận, giây/ảnh theo từng bước | |

### 6.4 Bậc thang ablation

| ID | Cấu hình | Trả lời câu hỏi |
|---|---|---|
| A0 | Mô hình gốc, 1 lượt | Mốc so sánh |
| A1 | + crop (S0) | Tái lập E6 |
| A2 | + `flips4` (S1) | Tái lập E1 |
| A3 | crop + `flips4` | Q1 |
| A4 | A3 + hiệu chỉnh H ($f_y$) | Q2 |
| A5 | A3 + hiệu chỉnh V ($f_x$) | Q2, trọng tâm |
| A6 | A3 + H + V | Q2 |
| A7 | A6 + prior theo $U$ | Giá trị của độ bất đồng |
| A8 | A7 + cổng (AxisRefine đầy đủ) | Q3 |
| A9 | A0 + S2–S5 (bỏ front-end) | Bước hiệu chỉnh có tác dụng độc lập với front-end không |

- Ablation phụ trên A8, chạy trên dev và UVDoc Benchmark: bỏ V1 (lề chữ), bỏ LSD (H2, V2), bỏ biên (H3, V3, $\gamma = 0$).
- Mọi so sánh hình học dùng ảnh bilinear theo kiểu upstream. Riêng dòng "A8 + bicubic" chỉ dùng cho CER.

### 6.5 Thống kê

- So theo cặp trên cùng ảnh. Kiểm định Wilcoxon, khoảng tin cậy bootstrap 95% (10000 lần, seed 0) cho trung bình và trung vị.
- Hiệu chỉnh Holm trong từng nhóm (mô hình × tập dữ liệu), trên các phép so đã định trước: A1−A0, A2−A0, A3−A0, A4−A3, A5−A3, A6−A3, A7−A6, A8−A7, A8−A0, A9−A0.
- Báo cáo thêm tỉ lệ ảnh bị làm hỏng (> 0.2 px) và số ảnh tốt lên trên tổng 50.
- Chạy A0 hai lần trong môi trường mới để đo lại mức nhiễu nền.
- Dùng các hàm có sẵn trong [experiments/stats.py](../../experiments/stats.py).

### 6.6 Tiêu chí thành công (đặt trước khi chạy)

| Mã | Tiêu chí | Phạm vi |
|---|---|---|
| C1 (chính) | A8 so với A0: trung vị ΔV ≤ −0.3 px, CI bootstrap của trung vị nằm hẳn dưới 0, trung vị ΔH ≤ +0.1 px | DocTr và DocGeoNet, UVDoc Benchmark |
| C2 | A8 so với A3 (giá trị riêng của bước hiệu chỉnh): ΔV trung bình < 0 với p Holm < 0.05 cho ít nhất một trong hai mô hình DocTr/DocGeoNet. ΔH trung bình ≤ +0.05 px cho cả ba mô hình. | UVDoc Benchmark |
| C3 | Không làm hại UVDoc: A8 so với A0 có ΔH và ΔV trung bình ≤ +0.05 px, tỉ lệ ảnh bị làm hỏng ≤ 10% | UVDoc Benchmark |
| C4 | Ảnh thật: LD và AD của A8 không tệ hơn A0 (cận trên CI của Δ trung bình ≤ 0), MS-SSIM giảm không quá 0.005, CER (cùng bộ lấy mẫu) tăng không quá 0.005 | DocUNet, DIR300, cả ba mô hình |
| C5 | Cổng có ích: trong các ảnh được chấp nhận, tỉ lệ bị làm hỏng ≤ 10%, và A8 không tệ hơn A7 về trung bình | Mọi tập có H/V |

Thiếu tiêu chí nào thì báo cáo đúng như vậy. Với 50 ảnh, mức hiệu ứng phát hiện được là khoảng 0.3 px. Đạt C1 nhưng trượt C2 nghĩa là phần lớn lợi ích đến từ front-end. Đó vẫn là một kết luận có giá trị.

### 6.7 Kiểm chứng proxy

- Trên UVDoc Benchmark, với A6 (chưa có cổng), tính Spearman giữa mức cải thiện proxy $g$ của từng ảnh và ΔH, ΔV thật.
- Mục tiêu là ρ ≥ 0.3 trên mỗi trục. Nếu không đạt, cổng chỉ dựa vào điều kiện đủ tín hiệu và kiểm tra hình học, và điều này được ghi rõ trong báo cáo.

### 6.8 Hình và bảng dự kiến trong báo cáo Stage 6

1. Biểu đồ forest của bậc thang A0–A9, tách ΔH và ΔV, cho từng mô hình.
2. Biểu đồ phân tán V theo từng ảnh, A0 so với A8.
3. Ảnh chồng lớp tín hiệu: vài ca tốt và vài ca thất bại.
4. Tỉ lệ chấp nhận của cổng so với mức cải thiện thật.
5. Bảng DocUNet/DIR300: MS-SSIM, LD, AD, CER, ED.
6. Bảng chi phí theo từng bước.

## 7. Lộ trình

M0 độc lập với phần còn lại, có thể làm song song với M1–M3.

| Mốc | Việc | Đầu ra | Xong khi |
|---|---|---|---|
| M0. Công cụ đánh giá | (a) Thêm shim `imfilter` cho Octave: ép mảng SIFT sang `double`, hoặc lọc từng kênh. Đặt trong `SHIMS` của [octave_eval.py](../../experiments/octave_eval.py); protocol được gắn hậu tố `_shimmed` như cơ chế hiện có. (b) Mở rộng đường Octave riêng cho DocUNet và DIR300, giữ quy ước của từng protocol. (c) Loader uvmap cho UVDoc Final, kèm kiểm tra GT. (d) Cờ tắt TF32. | Số E0b cho ba mô hình. Loader dev. | So GT với chính nó cho MS-SSIM ≈ 1 và LD ≈ 0. Số UVDoc gần với số công bố. Lỗi GT map trên UVDoc Final ≤ 0.05 px. |
| M1. Front-end | `frontend.py`, cache bản đồ. Chạy A0–A3 trên dev và UVDoc Benchmark. Đo lại ρ cấp ảnh của $U$ với `flips4`. | Bảng A0–A3 | A1 và A2 tái lập E6 và E1 trong phạm vi nhiễu (Δ trung bình lệch ≤ 0.05 px) |
| M2. Tín hiệu | `cues.py`, ảnh chồng lớp, test T2. Kiểm tra bằng mắt 30 ảnh dev. | Bảng kiểm tra tín hiệu | Phần lớn tín hiệu V được đánh giá là đúng khi xem bằng mắt. Các loại lỗi chính được ghi lại. |
| M3. Bộ giải | `energy.py`, `warp.py`, test T3 và T4. Chạy A4–A6 trên dev. | Bảng A4–A6 trên dev | Trên dữ liệu tổng hợp, phần dư giảm ≥ 70%. Sai số đảo < 0.05 px. |
| M4. Cổng và E7 | `gate.py`, `method.py`, `run.py`. Tìm tham số trên dev rồi khóa config. Chạy A0–A9 trên ba tập test với ba mô hình. Chấm bằng evaluator chung. | Các inference run và evaluation run | Đủ mọi run. Tiêu chí C1–C5 được đánh giá. |
| M5. Báo cáo | `documentation/reports/stage6_axisrefine_E7-vi.md` và hình minh họa. Cập nhật zip release và Drive. | Báo cáo | Số trong báo cáo khớp CSV. GitHub và Drive giống nhau. |

## 8. Rủi ro và cách giảm thiểu

| Rủi ro | Biểu hiện | Giảm thiểu |
|---|---|---|
| Tín hiệu sai | Chữ cong thật, logo, đồ thị, công thức, chữ nghiêng bị coi là đường thẳng | Lọc theo góc và tỉ lệ. Dùng Huber/IRLS và loại cả tín hiệu có phần dư lớn. Cổng kiểm tra chéo. |
| Trang ít chữ hoặc trắng | Không đủ tín hiệu | Điều kiện đủ tín hiệu của cổng, quay về $B_{ens}$. Biên trang vẫn có thể cho một hiệu chỉnh nhỏ. |
| Lề không thẳng | Chữ căn giữa, danh sách, chữ chảy quanh hình | RANSAC cần ≥ 4 inlier phủ đủ chiều cao. Lề phải chỉ dùng khi chữ căn đều. |
| Hiệu chỉnh quá tay | Méo phần nội dung đúng | Prior $\mu$, cận $f_{max}$, kiểm tra Jacobian, cổng |
| Biên trang dò sai | Nền lộn xộn, trang bị che | $\gamma$ chỉ áp khi mặt nạ rõ. Có ablation bỏ biên. |
| Ảnh thật khác ảnh render | Mờ, bóng, nhiễu nén | Chuẩn hóa bóng, ngưỡng thích nghi cục bộ. Kiểm tra trên DocUNet và DIR300 (Q4). |
| Chi phí gấp 5 lần | Chậm | Báo cáo chi phí theo bước. Có chế độ lite 2 lượt. Ablation dùng cache. |
| Overfit tham số | Tốt trên dev, kém trên test | Dev tách biệt, lưới tham số nhỏ, khóa config bằng digest |
| Đo lường hạn chế | H/V chỉ có trên 50 ảnh render. SIFT flow phụ thuộc Octave. | Báo cáo CI và tỉ lệ ảnh bị làm hỏng. Không gộp số giữa các protocol. Ghi rõ những gì chưa đo được. |
| Phép đảo không hội tụ | $\|\nabla f\|$ lớn | Cận $f_{max}$, cổng kiểm tra sự hội tụ |

## 9. Hướng mở rộng (sau E7)

Chỉ làm khi E7 cho thấy bước hiệu chỉnh có giá trị.

1. **Tự giám sát.**
   - Dùng AxisRefine làm "thầy": bản đồ $B$ sau khi qua cổng là nhãn giả cho ảnh chụp thật không có nhãn.
   - Fine-tune DocTr hoặc DocGeoNet bằng loss khoảng cách tới $B$, cộng với một số hạng neo về mô hình gốc để tránh trôi.
   - Cùng hàm năng lượng ở S3 có thể dùng trực tiếp làm loss, với điểm tín hiệu được giữ cố định (stop-gradient).
   - So sánh với loss căn trục có giám sát của AADD.
2. **Bộ dò tín hiệu học được.** Khi CV cổ điển thất bại trên ảnh khó, thay S2 bằng mạng dò dòng chữ và biên kiểu RDGR, hoặc dò đường ngang/dọc kiểu D2Dewarp (bộ DocDewarpHV). Bộ giải và cổng giữ nguyên.
3. **Số hạng nét dọc** (theo Tian & Narasimhan). Với nét chữ gần thẳng đứng có hướng $t$ dò trên $R_0$, yêu cầu ảnh của nó sau hiệu chỉnh thẳng đứng: $t_x + \nabla f_x \cdot t = 0$. Ràng buộc này vẫn tuyến tính theo $f_x$, nên ghép thẳng được vào bộ giải S3 cho những trang không có lề rõ.
4. **Dùng chung với nhánh classical.** Khi nhánh classical có cài đặt Page Dewarp, phần dò span ở H1 có thể dùng chung code với nhánh đó, thông qua một lần merge có thống nhất trong nhóm.

## 10. Tài liệu tham khảo

1. Jiang et al. *Revisiting Document Image Dewarping by Grid Regularization* (RDGR). CVPR 2022. [arXiv:2203.16850](https://arxiv.org/abs/2203.16850)
2. Wang et al. *Axis-Aligned Document Dewarping* (AADD). AAAI 2026. [arXiv:2507.15000](https://arxiv.org/abs/2507.15000), code: [github.com/chaoyunwang/AADD](https://github.com/chaoyunwang/AADD)
3. Li et al. *D2Dewarp: Dual Dimensions Geometric Representation Learning Based Document Image Dewarping*. [arXiv:2507.08492](https://arxiv.org/abs/2507.08492)
4. *MataDoc: Margin and Text Aware Document Dewarping for Arbitrary Boundary*. [arXiv:2307.12571](https://arxiv.org/abs/2307.12571)
5. *Marior: Margin Removal and Iterative Content Rectification for Document Dewarping in the Wild*. ACM MM 2022. [arXiv:2207.11515](https://arxiv.org/abs/2207.11515)
6. Feng et al. *DocScanner: Robust Document Image Rectification with Progressive Learning*. [arXiv:2110.14968](https://arxiv.org/abs/2110.14968)
7. *ForCenNet: Foreground-Centric Network for Document Image Rectification*. ICCV 2025. [arXiv:2507.19804](https://arxiv.org/abs/2507.19804)
8. Li et al. *Foreground and Text-lines Aware Document Image Rectification* (FTDR). ICCV 2023.
9. Li et al. *Layout-Aware Single-Image Document Flattening* (LA-DocFlatten). ACM TOG 2023.
10. Ma et al. *Learning From Documents in the Wild to Improve Document Unwarping* (PaperEdge). SIGGRAPH 2022.
11. Kil, Seo, Koo, Cho. *Robust Document Image Dewarping Method Using Text-Lines and Line Segments*. ICDAR 2017.
12. Kim, Koo, Cho. *Document Dewarping via Text-Line Based Optimization*. Pattern Recognition, 2015.
13. Meng et al. *Metric Rectification of Curved Document Images*. IEEE TPAMI, 2012.
14. Tian, Narasimhan. *Rectification and 3D Reconstruction of Curved Document Images*. CVPR 2011.
15. Zucker. *Page dewarping*, 2016. [mzucker.github.io](https://mzucker.github.io/2016/08/15/page-dewarping.html). Xem thêm tài liệu Page Dewarp trên nhánh `research/classical-document-unwarping`.
16. Feng et al. *DocTr: Document Image Transformer for Geometric Unwarping and Illumination Correction*. ACM MM 2021.
17. Feng et al. *Geometric Representation Learning for Document Image Rectification* (DocGeoNet). ECCV 2022.
18. Verhoeven et al. *UVDoc: Neural Grid-based Document Unwarping*. SIGGRAPH Asia 2023.

## Phụ lục A — Nguồn số liệu

- F1–F5, F9 và F11 lấy từ [báo cáo Stage 5](../reports/stage5_dewarp_diagnostics_E0_E6-vi.md).
- F6–F8 và F10 lấy từ các bảng của lần chạy `dewarp_diag_20261130T024657Z` trên Drive, vì bản báo cáo Stage 5 hiện tại chưa có mục E4/E6:
  - `tables/e6_samples.csv` và `tables/e6_summary.csv`: crop (`aadd_crop`) và chạy mạng lần hai (`compose_2pass`). Mốc so sánh là `tta:identity` trong `tables/e1_samples.csv`.
  - `tables/e6_images.csv`: tỉ số độ nét giữa lấy mẫu hai lần và một lần, sai khác ảnh tính bằng mức xám.
  - `tables/e4_cer.csv`: CER khi dùng bộ lấy mẫu bicubic so với bilinear, 48 ảnh mỗi mô hình.
- p-value của F6 và F10 là Wilcoxon theo cặp, **chưa hiệu chỉnh**, xấp xỉ chuẩn. Ví dụ: crop với DocGeoNet có V p ≈ 0.001, với UVDoc p ≈ 0.08. Báo cáo Stage 6 sẽ tính lại p đầy đủ cùng hiệu chỉnh Holm.
- Số liệu của AADD và RDGR lấy theo bảng trong bài báo gốc, nhóm chưa tái lập.
