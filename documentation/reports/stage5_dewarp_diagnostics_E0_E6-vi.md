# Stage 5 — Vì sao ảnh tài liệu vẫn bị cong sau khi nắn?

Stage 4 cho thấy DocTr và DocGeoNet nắn đường dọc kém hơn đường ngang. Stage 5 thêm UVDoc và tìm hiểu ba việc. Mô hình dựa vào tín hiệu nào để nắn trang? Lỗi còn lại có dạng gì? Có cách nào cải thiện kết quả mà vẫn giữ nguyên trọng số mô hình?

| Thông tin | Chi tiết |
|---|---|
| Lần chạy | `dewarp_diag_20261130T024657Z` |
| Mã nguồn | Commit `77857b1`, nhánh `deeplearning/experiments`. Gói release được kiểm tra bằng SHA-256. |
| Dữ liệu | 50 ảnh render của UVDoc Benchmark. DocTr (GeoTr), DocGeoNet và UVDoc đều dùng checkpoint chính thức. |
| Thiết kế | [Thiết kế thí nghiệm](../experiments/dewarp_diagnostics_design-vi.md) |
| Số liệu gốc | 22 bảng CSV trên Drive, trong `runs/experiments/dewarp_diag_20261130T024657Z/tables/` |

## Cách đọc báo cáo

Mỗi mô hình trả về một **bản đồ nắn ảnh** (*backward map*). Tại mỗi điểm trên trang phẳng đầu ra, bản đồ chỉ vị trí cần lấy màu từ ảnh gốc. Có hai bước riêng. Bước thứ nhất dự đoán **lấy màu ở đâu**. Bước thứ hai tính **màu tại vị trí đó**, có thể nằm giữa các pixel.

Để đo độ thẳng, benchmark tạo **25 đường ngang và 25 đường dọc** trên mỗi ảnh. Các đường được làm cong theo hình học chuẩn của trang, rồi được nắn bằng bản đồ dự đoán. Evaluator đo mức dao động của các pixel trên mỗi đường sau khi nắn, tính bằng pixel trên lưới 1000×1000.

- **H** là lỗi của đường ngang. Nếu dòng chạy từ trái sang phải mà võng lên xuống, H tăng.
- **V** là lỗi của đường dọc. Nếu đường chạy từ trên xuống dưới mà cong sang hai bên, V tăng.
- **Δ** là điểm của phương án thử trừ điểm của cách chạy làm mốc. Ví dụ, giảm từ 2.87 xuống 2.49 px thì Δ = −0.38 px. **Δ âm nghĩa là cải thiện.**

Hai phương án được so trên **cùng một ảnh** trước khi tính kết quả chung. Báo cáo dùng kiểm định Wilcoxon theo cặp và khoảng tin cậy (CI) bootstrap 95%. Khi thử nhiều phương án trong cùng nhóm, p-value được hiệu chỉnh Holm ở những chỗ có ghi. Mức 0.3 px là ước lượng dùng khi thiết kế thí nghiệm trên 50 ảnh. Khả năng phát hiện một thay đổi cụ thể còn phụ thuộc vào việc hiệu ứng có lặp lại nhất quán giữa các ảnh hay không.

## 1. E0 — Ba mô hình có đang được chấm theo cùng một cách?

### Kiểm tra cách chấm

Nhóm đưa cùng một bản đồ vào evaluator của dự án và code chấm chính thức của UVDoc, chạy ở tiến trình riêng. Cả **12/12 phép đối chiếu đều khớp**, sai khác lớn nhất bằng 0. Các ca kiểm tra gồm cả bản đồ chạy một lần và bản đồ ghép (`axis_rot90`, `tta6_mean`, `xmodel:mean`).

Sau đó nhóm đảo `uvmap` của benchmark để tạo bản đồ hình học chuẩn (*ground truth*, viết tắt là **GT**). Khi dùng bản đồ chuẩn để nắn, độ lệch đường chỉ **0.013 px**. Đây là phép kiểm tra cả chuỗi xử lý tọa độ, gồm thứ tự x/y, chuẩn hóa về [−1, 1] và quy ước `align_corners`.

### Kết quả chạy gốc

| Mô hình hoặc cách ghép | H (px) | V (px) | Trung bình (px) | V − H (px) | Ảnh có V > H | Số ảnh mô hình đứng đầu |
|---|---:|---:|---:|---:|---:|---:|
| DocTr | 2.420 | 3.323 | 2.872 | +0.90 | 78% | 10/50 |
| DocGeoNet | 2.248 | 3.910 | 3.079 | +1.66 | 90% | 3/50 |
| UVDoc | **1.820** | **2.484** | **2.152** | +0.66 | 76% | **37/50** |
| Trung bình ba bản đồ | 1.680 | 2.646 | 2.163 | | | |
| Trung vị ba bản đồ | 1.980 | 2.863 | 2.421 | | | |

![E0. Độ lệch đường ngang và dọc của ba mô hình](figures/stage5/fig01_e0_overview.png)

**DocGeoNet cho thấy vì sao cần nhìn riêng H và V.** H của nó thấp hơn DocTr, nhưng V cao hơn khoảng 0.59 px, kéo điểm chung lên. Việc DocGeoNet được giám sát bằng nhãn đường chữ ngang phù hợp với quan sát này. UVDoc có điểm thấp nhất ở cả hai hướng trong ba mô hình chạy riêng. Dữ liệu huấn luyện của UVDoc được tạo theo cùng quy trình với benchmark, nên kết quả có lợi thế về mức độ phù hợp với dữ liệu thử.

Ở ảnh `00004`, hãy nhìn vào viền khối đen vốn phải là hình chữ nhật. DocTr làm các cạnh vừa nghiêng vừa cong. DocGeoNet giữ cạnh ngang khá tốt, nhưng hai cạnh bên phình ra. UVDoc giữ được hình gần chữ nhật hơn. Lỗi dọc trên ảnh này lần lượt là **13.43**, **12.69** và **2.87 px**.

![Ảnh 00004 sau khi nắn bằng từng mô hình](figures/stage5/fig10_example_00004.png)

Lấy trung bình ba bản đồ giúp H xuống **1.680 px**, nhưng V tăng so với UVDoc chạy riêng. Điểm chung vì vậy gần ngang UVDoc (Δ **+0.01 px**, CI **[−0.17, +0.23]**), dù thấp hơn DocTr và DocGeoNet khoảng **0.71** và **0.92 px**. Các mô hình cũng thường gặp khó trên cùng những ảnh (Spearman khoảng **0.55–0.65**). Nếu dùng GT để chọn mô hình tốt nhất cho từng ảnh, điểm đạt **2.006 px**, thấp hơn UVDoc khoảng **0.15 px**. Cách chọn dùng GT này gọi là *oracle*. Nó cho biết lợi ích tối đa của việc chọn trong ba đầu ra đã có.

### Vì sao đối chiếu Stage 4 lại báo `DIFFERS`?

Hai lần chạy dùng môi trường suy luận khác nhau. Khi đối chiếu 100 giá trị H/V, sai khác lớn nhất là **0.199 px** với DocGeoNet và **0.046 px** với DocTr. Trung bình toàn tập chỉ lệch tối đa **0.004 px**.

Stage 5 chạy trên A100. Khác biệt về TF32 và kernel GPU là một cách giải thích cho sai khác nhỏ trong bản đồ dự đoán. Phép đo đường dùng ngưỡng 0.5, nên giá trị pixel chỉ cần nhích qua ngưỡng là có thể đổi việc pixel được tính vào đường hay bị bỏ ra. **Khoảng 0.2 px là mức lệch lớn nhất theo từng ảnh quan sát được trong lần đối chiếu này.** Nó giúp đặt các thay đổi nhỏ trên một ảnh vào đúng bối cảnh.

### E0b — Vì sao thiếu MS-SSIM, LD và AD?

Cả ba lượt đánh giá bằng Octave đều dừng ở `SIFTflowc2f.m` dòng 70. Hàm `imfilter` báo `first input argument must be an image` khi lọc mảng đặc trưng SIFT 128 kênh từ `mexDenseSIFT` đã biên dịch lại cho Octave. Báo cáo nghi ngờ khác biệt về cách Octave và MATLAB nhận mảng đầu vào. Giả thuyết này chưa được kiểm tra lại vì phiên Colab đã kết thúc.

Do đó, lần chạy này chưa có **MS-SSIM, LD và AD** từ nhánh Octave. H và V trong các mục khác đến từ phép đo đường đã kiểm chứng riêng. Các số công bố ghi trong cấu hình cũng chưa được đối chiếu với bài gốc.

## 2. E1 — Xoay trang để biến đường dọc thành đường ngang có giúp không?

Ý tưởng ban đầu là nếu mô hình giỏi nắn đường ngang, ta có thể xoay cả ảnh 90° để đường dọc thành đường ngang, chạy mô hình rồi đưa bản đồ về hướng gốc. Việc thử các bản lật hoặc xoay ở lúc suy luận gọi là **TTA** (*test-time augmentation*). Sau khi chạy, nhóm đưa cả vị trí trên lưới lẫn tọa độ trỏ về ảnh nguồn về cùng hệ tọa độ để so sánh hoặc lấy trung bình.

| Phương án | DocTr Δ (px) | DocGeoNet Δ (px) | UVDoc Δ (px) |
|---|---:|---:|---:|
| Xoay 90°, chạy riêng | +1.30 (p < 0.001) | +2.10 (p < 0.001) | +3.11 (p < 0.001) |
| Xoay 270°, chạy riêng | +1.54 (p < 0.001) | +2.66 (p < 0.001) | +3.04 (p < 0.001) |
| Chỉ lấy thành phần liên quan đến V từ lượt xoay 90° | +0.28 (p = 0.17) | +0.51 (p = 0.06) | +1.21 (p < 0.001) |
| Lật ngang, lật dọc hoặc xoay 180°, chạy riêng | +0.28 đến +0.34 | +0.28 đến +0.43 | +0.10 đến +0.24 |
| **flips4** | **−0.38** (p = 0.001), 36/50 ảnh tốt hơn | **−0.29** (p = 0.049), 33/50 | **−0.26** (p < 0.001), 41/50 |
| TTA6, trung bình sáu bản đồ | −0.26 (p = 0.17) | xấp xỉ 0 (p = 0.92) | +0.46 (p = 0.04) |
| Oracle chọn lượt TTA tốt nhất cho mỗi ảnh | −0.56 | −0.58 | −0.23 |

Bảng ghi Δ của điểm H và V gộp. Các p-value của E1 đã được hiệu chỉnh Holm. Oracle dùng GT để chọn lượt chạy riêng tốt nhất cho từng ảnh.

![E1. Chênh lệch điểm khi lật, xoay hoặc ghép bản đồ](figures/stage5/fig02_e1_forest.png)

**Xoay 90° hoặc 270° làm kết quả xấu đi rõ rệt.** Chẳng hạn, với UVDoc, xoay 90° làm trung vị ΔH tăng **2.67 px** và trung vị ΔV tăng **1.20 px**. Ghép thành phần liên quan đến V từ lượt xoay cũng làm điểm chung tăng. Khi xoay cả ảnh, chữ, viền và bóng đều đổi hướng. E5 sẽ đổi riêng nội dung chữ để kiểm tra vai trò của nó.

**`flips4` lấy trung bình bản đồ của ảnh gốc, lật ngang, lật dọc và xoay 180°.** Từng lượt biến đổi đứng riêng có điểm trung bình kém hơn ảnh gốc, nhưng ghép bốn bản đồ lại giúp cả ba mô hình giảm lỗi **9–13%**. Một cách hiểu là ở một số vùng, lượt này dự đoán lệch sang một phía, còn lượt khác lệch về phía đối diện. Lấy trung bình tọa độ có thể triệt bớt phần sai khác đó. TTA6 thêm hai lượt xoay 90° và 270°. Những lượt xoay này làm trung bình sáu bản đồ kém hơn `flips4` trong lần chạy này.

![Mỗi chấm là một ảnh. Chấm dưới đường chéo nghĩa là flips4 giảm lỗi](figures/stage5/fig03_e1_flips4_scatter.png)

**Cải thiện điểm chung và cải thiện riêng V là hai mục tiêu khác nhau.** Với UVDoc, `flips4` giảm H **0.28 px** (p < 0.001) và V **0.23 px** (p = 0.015). Với DocTr, phần cải thiện chủ yếu đến từ H (**−0.43 px**). Tiêu chí E1 đặt trước yêu cầu trung vị ΔV ≤ −0.3 px, CI của trung vị nằm về phía cải thiện và H tăng tối đa 0.1 px. DocGeoNet + `flips4` gần nhất với trung vị ΔV **−0.344 px**, nhưng CI **[−0.63, +0.05]** còn đi qua 0. Vì vậy, dù `flips4` giảm được điểm chung, chưa có cấu hình nào thỏa đủ tiêu chí đặt riêng cho V.

## 3. E2 — Bản đồ bất đồng có chỉ ra chỗ nắn sai không?

E1 **gộp các bản đồ** để tạo ảnh nắn. E2 **đo các bản đồ khác nhau bao nhiêu** để xem mức bất đồng có báo trước lỗi hay không.

Hãy nhìn vào một điểm cạnh gáy sách trên trang phẳng. Nếu sáu lần chạy đều chỉ về gần cùng một vị trí trên ảnh gốc để lấy màu, điểm đó có **bất đồng thấp**. Nếu mỗi lần chỉ về một chỗ khác nhau, điểm đó có **bất đồng cao**. Nhóm đo độ phân tán của các tọa độ theo x và y, lấy trung bình dọc theo từng đường chuẩn rồi đối chiếu với lỗi đường thực tế. Nhiều lượt chạy có thể cùng đồng ý ở một vị trí sai, nên E2 cần đối chiếu với lỗi do benchmark đo được.

### Tìm ảnh khó và tìm đường sai trong ảnh

Giả sử trang A dễ nắn nên hầu hết đường của nó có cả lỗi thấp lẫn bất đồng thấp. Trang B khó nắn nên các đường thường có cả hai số cao hơn. Lúc đó mức bất đồng có thể giúp chọn **trang B để kiểm tra trước**. Khi đã mở trang B, đường bất đồng cao nhất vẫn có thể khác đường bị cong nhiều nhất. Muốn biết tín hiệu có chỉ đúng vị trí không, phải so các đường **trong cùng một ảnh**.

| Tập bản đồ dùng để đo bất đồng | Bản đồ được chấm lỗi | ρ gộp mọi đường | ρ trong cùng ảnh | ρ giữa các ảnh | AUSE: bất đồng / mép trang / ngẫu nhiên |
|---|---|---:|---:|---:|---:|
| UVDoc, TTA6 | Trung bình TTA6 | **0.48** [0.33, 0.60] | **0.17** | **0.62** [0.39, 0.79] | **0.50** / 1.33 / 1.04 |
| UVDoc, TTA6 | Ảnh gốc, một lượt | 0.26 | 0.06 | 0.37 | 0.53 / 0.83 / 0.77 |
| Ba mô hình | Trung bình ba bản đồ | 0.21 [0.06, 0.36] | 0.04 | 0.33 | 0.62 / 0.90 / 0.85 |
| DocTr, TTA6 | Trung bình TTA6 | 0.07 | 0.10 | | 0.88 / 1.03 / 1.07 |
| DocGeoNet, TTA6 | Trung bình TTA6 | 0.22 | 0.15 | | 0.94 / 1.38 / 1.18 |

**ρ là tương quan thứ hạng Spearman.** Ví dụ, ρ = 0.62 nghĩa là khi xếp các ảnh theo độ bất đồng và xếp lại theo lỗi thực tế, hai thứ tự có xu hướng giống nhau. Khoảng tin cậy của ρ gộp được tính bằng cách lấy mẫu lại theo **cụm ảnh** để các đường trong cùng một ảnh đi cùng nhau.

Cột **AUSE** đánh giá cách chọn đường để bỏ. Nhóm lần lượt bỏ những đường có bất đồng cao nhất rồi đo lỗi trung bình của số đường còn lại. Nếu bỏ đúng những đường sai nhất, lỗi giảm nhanh. Đường *oracle* trong hình biết trước lỗi thật và luôn bỏ đường sai nhất trước. **AUSE càng thấp thì kết quả càng gần oracle.** Hai cách so đơn giản là ưu tiên bỏ đường gần mép hoặc bỏ ngẫu nhiên.

![E2. Lỗi của các đường còn lại khi lần lượt bỏ những đường bị nghi sai](figures/stage5/fig04_e2_sparsification.png)

Chỉ **UVDoc + trung bình TTA6** đạt cả hai tiêu chí đặt trước. Ước lượng ρ gộp **0.48** vượt ngưỡng **0.40**, và AUSE **0.50** thấp hơn baseline mép trang **1.33**. CI của ρ gộp vẫn chứa 0.40. Kết quả rõ nhất nằm ở **xếp hạng ảnh cần xem lại** (ρ = **0.62**), còn khả năng chỉ ra đường cần sửa trong một ảnh khá yếu (ρ = **0.17**).

Cần đọc đúng cột **bản đồ được chấm lỗi**. Nếu hệ thống xuất bản đồ UVDoc chạy một lần trên ảnh gốc, cùng tín hiệu bất đồng TTA6 chỉ đạt ρ cấp ảnh **0.37**. Với DocTr, độ bất đồng trung bình là **8.8 px** trong khi lỗi đường trung bình khoảng **2.6 px**. Hai đại lượng đo ở hai hệ tọa độ khác nhau. Điều đáng chú ý là tương quan thấp dù các bản đồ tản ra nhiều. Hai lượt xoay vốn làm mô hình nắn sai có thể góp phần tạo độ phân tán đó. Giá trị ρ gộp của DocTr ở đây lấy theo bảng (**0.07**). Chú thích hình ghi **0.06**. Cần đối chiếu CSV để xác nhận số chính xác.

### Che một phần trang thì chuyện gì xảy ra?

Nhóm dùng màu giấy để che 10%, 20% hoặc 30% diện tích trang. Che **10%** chưa làm độ bất đồng thay đổi rõ. Khi che **20%** và **30%**, độ bất đồng trong vùng che tăng **1.09** và **1.71 px**, so với **0.30** và **0.82 px** ở ngoài. Mức tăng trong vùng che lớn hơn trên **31/50** và **33/50** ảnh, với p lần lượt khoảng **0.016** và **0.015**.

![E2. Độ bất đồng và độ dịch bản đồ khi che một phần trang](figures/stage5/fig05_e2_occlusion.png)

Khi che 30%, bản đồ của DocGeoNet dịch **12.1 px** trong vùng che, còn UVDoc dịch **7.9 px**. Ngay cả phần ngoài vùng che cũng dịch **4.7–7.1 px** tùy mô hình. Vì vậy, mất thông tin ở một chỗ có thể thay đổi dự đoán cho cả những phần trang vẫn nhìn thấy. Kết quả này đến từ một lần đặt vùng che theo seed đã chọn.

## 4. E3 — Đường còn cong vì bản đồ bị gấp ở một số chỗ?

Hãy hình dung bản đồ nắn ảnh như một lưới các ô nhỏ. **Jacobian** mô tả một ô bị kéo giãn, nén hoặc đổi hướng ra sao. Khi định thức Jacobian **det J < 0**, ô bị đảo hướng. Đó là dấu hiệu của một vùng gấp cục bộ (*foldover*). Một đường vẫn có thể bị uốn cong trên phần lớn trang dù các ô dọc theo đường đều giữ đúng hướng. Nhóm sửa vùng gấp rồi chấm lại để biết nó đóng góp bao nhiêu vào lỗi đường.

| Bản đồ | Ảnh có gấp | Tỉ lệ điểm gấp trung bình / lớn nhất | SDlogJ | Anisotropy p95 | Δ lỗi sau sửa |
|---|---:|---:|---:|---:|---:|
| DocTr | 36/50 | 0.14% / 0.49% | 0.190 | 1.33 | −0.001 px |
| DocGeoNet | 35/50 | 0.10% / 0.55% | 0.214 | 1.37 | −0.001 px |
| UVDoc | 0/50 | 0 / 0 | 0.116 | 1.24 | |
| Ground truth | 20/50 | 0.002% / 0.02% | 0.129 | 1.29 | |

![E3. Tỉ lệ vùng gấp và thay đổi độ lệch đường sau khi sửa](figures/stage5/fig06_e3_jacobian.png)

DocTr và DocGeoNet có nhiều ảnh xuất hiện vùng gấp, nhưng phần diện tích gấp rất nhỏ. Tỉ lệ gấp có tương quan yếu với lỗi đường (ρ **0.03–0.26**), và sửa gấp chỉ thay đổi lỗi tối đa **0.02 px** trên từng ảnh. Vì vậy, phép sửa cục bộ này tác động rất ít lên phần đường còn cong. UVDoc có **0/50** bản đồ xuất hiện vùng gấp trong lần chạy này. Các điểm gấp rất nhỏ của GT có thể đến từ sai số khi đảo `uvmap`.

**SDlogJ** đo mức thay đổi co giãn diện tích giữa các vùng. DocTr và DocGeoNet cao hơn GT khoảng **50–65%** theo chỉ số này. **Anisotropy p95** cho biết ở phần đuôi phân bố, lưới bị kéo lệch theo một hướng mạnh đến đâu. Cả hai mô hình cũng cao hơn GT ở cột này.

Trong `report.md` tự sinh, `repaired_line_mean` lấy trung bình trên ảnh **có gấp**, còn `line_mean` lấy trên **toàn bộ 50 ảnh**. Cột Δ ở trên so trước và sau trên chính những ảnh được sửa.

## 5. E5 — Mô hình cần chữ trên trang để nắn theo hướng nào?

Nhóm giữ nguyên hình học, nền và bóng đổ rồi thay riêng nội dung. Hình dưới là cùng một tờ giấy ở ảnh `00022`, lần lượt mang nội dung gốc, để trắng, có chữ thưa, chữ xoay 90° hoặc lưới kẻ ô.

![E5. Cùng một hình dạng trang với năm kiểu nội dung](figures/stage5/fig11_e5_inputs_00022.png)

Ảnh **đối chứng** dùng lại nội dung gốc và đi qua cùng quy trình ghép như các ảnh biến thể. So với ảnh benchmark gốc, điểm đường thay đổi tối đa khoảng **0.24 px** và sai khác ảnh khi warp lại khoảng **1.8 mức xám**. Các hiệu ứng nội dung bên dưới được so với **ảnh đối chứng**, để giảm ảnh hưởng của riêng bước ghép.

![E5. Mỗi ô là thay đổi độ lệch sau khi thay nội dung. Màu đỏ là tệ hơn](figures/stage5/fig08_e5_texture.png)

- **Trang trắng.** H tăng **1.16 px** với DocTr, **1.28 px** với DocGeoNet và **0.88 px** với UVDoc, tức khoảng **49–54%**. Cả ba mức tăng có p < 0.001. Ở V, DocTr thay đổi **+0.23 px**, DocGeoNet **−0.10 px** và UVDoc **+0.60 px**. Chỉ UVDoc có thay đổi rõ ở V (p < 0.001).
- **Chữ thưa.** H tăng **0.86**, **1.32** và **0.41 px** theo cùng thứ tự. DocGeoNet gặp khó gần như khi trang trắng. UVDoc vẫn nắn đường ngang tốt hơn trường hợp bỏ hết chữ.
- **Chữ xoay 90°.** H đều tăng. V tăng rõ với DocTr (**+0.96 px**, p < 0.05) và UVDoc (**+0.39 px**, p < 0.01). DocGeoNet tăng **0.51 px** ở V, với bằng chứng thống kê yếu hơn. Chữ dọc trong cách thử này chưa giúp mô hình nắn đường dọc.
- **Lưới kẻ ô.** Lưới có đường theo cả hai hướng, nhưng H của DocTr và DocGeoNet vẫn tăng khoảng **0.87 px**. H của UVDoc giảm **0.23 px** (p = 0.051). V thay đổi ít ở cả ba mô hình.

**Thông tin từ chữ giúp rõ nhất ở H.** Kết hợp với E1, kết quả phù hợp với việc mô hình tận dụng bố cục chữ ngang quen thuộc. Riêng V của DocTr và DocGeoNet, phép thử chưa phát hiện thay đổi rõ khi xoá chữ. Vì thí nghiệm giữ nguyên viền và bóng đổ, muốn biết mô hình dùng mỗi tín hiệu đó bao nhiêu cần thay từng yếu tố riêng.

## 6. Các kết quả liên quan thế nào đến mục tiêu nghiên cứu?

| Nếu mục tiêu là | Kết quả có thể dùng để định hướng |
|---|---|
| Giảm lỗi đường nói chung | `flips4` giảm 9–13% ở cả ba mô hình, với bốn lượt suy luận. |
| Giảm riêng lỗi đường dọc | V cao hơn H ở phần lớn ảnh. Xoay 90°/270° chưa giúp. `flips4` giảm điểm chung, nhưng chưa có cấu hình nào đạt đủ tiêu chí đặt riêng cho V. |
| Hiểu mô hình lấy thông tin từ đâu | E5 cho thấy xoá chữ ảnh hưởng rõ tới H. Để đo vai trò của viền và bóng đối với V, cần thay riêng các tín hiệu đó. |
| Tự động chọn ảnh để xem lại | E2 cho thấy độ bất đồng của UVDoc + TTA6 có thể xếp hạng ảnh khó trong thiết lập đã thử. Tín hiệu trong cùng ảnh còn yếu nếu mục tiêu là tự tìm vùng cần sửa. |

## 7. Giới hạn của các kết quả

- **Dữ liệu.** Chỉ có 50 ảnh render của UVDoc Benchmark. UVDoc có lợi thế vì dữ liệu huấn luyện và benchmark được tạo theo cùng quy trình. Cần đánh giá riêng trên ảnh chụp thật như DocUNet và DIR300.
- **Thống kê.** Mức hiệu ứng dùng để định hướng là khoảng 0.3 px. Holm được áp dụng trong từng nhóm so sánh. Khi chạy lại, có thể tắt TF32 để giảm một nguồn sai khác giữa các lần chạy. Mức lệch theo ảnh lớn nhất quan sát được khi đối chiếu hai môi trường suy luận là khoảng 0.2 px.
- **Thiết lập từng thí nghiệm.** E2 che trang chỉ dùng một seed. E5 dùng ảnh ghép có đối chứng. Các ví dụ ảnh khó được chọn sau khi xem kết quả và dùng để minh họa.
- **Phép đo còn thiếu.** E0b dừng ở Octave. Các số công bố ghi trong cấu hình chưa được kiểm chứng với bài gốc.

## 8. Bước tiếp theo

1. **Khôi phục E0b.** Kiểm tra kiểu và kích thước mảng SIFT ở đầu vào `imfilter`. Có thể thử ép kiểu `double` ở bước nối với Octave và ghi lại thay đổi. Một hướng khác là triển khai MS-SSIM/LD bằng Python với mã định danh phép đo riêng.
2. **Lặp lại trên DocUNet và DIR300.** Kiểm tra chênh lệch H/V và hiệu ứng nội dung trên ảnh chụp thật.
3. **Nếu huấn luyện lại, kiểm tra thêm tín hiệu dọc.** Lề trang, cột chữ hoặc đường dọc tổng hợp có thể cung cấp giám sát trực tiếp cho lỗi V. Dữ liệu có chữ ở nhiều hướng giúp kiểm tra xem mô hình có học được cách dùng hướng dòng chữ tổng quát hơn không.

## Phụ lục — Tìm số liệu và tái tạo hình

- Các biểu đồ lấy từ các bảng CSV trong thư mục `tables/` của lần chạy trên Drive.
- Hai hình định tính lấy từ `e0/octave/<model>/pred/00004.png` và `e5/inputs/<texture>/00022.png`.
- Các phân tích bổ sung dùng Wilcoxon theo cặp, bootstrap CI và đường cong bỏ dần các đường từ `e2_lines.csv`. Seed dùng để tái tạo các phân tích này là 0.
