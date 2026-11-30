# Stage 4: DocTr (GeoTr) và DocGeoNet trên UVDoc Benchmark

**Run:** `stage4_personal_20261125T123928Z_f8e0c3` · Colab Tesla T4 · PyTorch 2.14.1+cu130 · 25/11/2026

## Tóm tắt

- Cả hai model chạy trên **đủ 50/50 ảnh**, không mất đường kẻ nào. Mọi bước kiểm chứng đều PASS, sai khác bằng 0.
- **DocTr (GeoTr)** có độ lệch đường kẻ trung bình thấp hơn: **2.87 px**, so với **3.08 px** của DocGeoNet. Tuy vậy, chênh lệch tổng thể **chưa có ý nghĩa thống kê** (Wilcoxon p = 0.11; khoảng tin cậy 95% của hiệu là [−0.09, +0.49] px).
- Khác biệt rõ nhất nằm ở **đường dọc**. DocTr tốt hơn **0.59 px**, khoảng tin cậy 95% là [0.19, 1.01] px, paired t p = 0.008, và thắng ở 30/50 ảnh.
- Ở **đường ngang**, hai model gần như ngang nhau. DocGeoNet nhỉnh hơn 0.18 px, nhưng phần lớn chênh lệch đến từ một ảnh: `00004`, nơi DocTr lỗi nặng.
- **DocGeoNet nhanh và nhẹ hơn:** forward 97.7 ms so với 113.5 ms, peak VRAM 252 MB so với 299 MB.
- **Bài học về phương pháp:** khi tính trên GPU, metric UVDoc **không khớp** với code chính thức. Hai bước nhạy nhất là ngưỡng 0.5 của line metric và bước ép `uint8` của texture. Từ nay hai bước này luôn chạy trên CPU (xem [mục 6](#6-bài-học-về-phương-pháp-gpu-và-cpu)).

## 1. Thiết lập

| | DocTr (GeoTr) | DocGeoNet |
|---|---|---|
| Model ID | `doctr_geotr_official` | `docgeonet_official` |
| Code tác giả | `fh2019ustc/DocTr` @ `0446489` | `fh2019ustc/DocGeoNet` @ `ead1d37` |
| Input mạng | 288×288 | 256×256 |
| Mask tài liệu | U2NETP (`seg.pth`) | U2NETP (`preprocess.pth`, cùng file với `seg.pth`) |
| Hậu xử lý map | `cv2.resize` về kích thước ảnh gốc, blur 3×3 | như DocTr |
| Checkpoint chính | `geotr.pth`, SHA-256 `83379101…bccb` | `DocGeoNet.pth`, SHA-256 `27d7a379…6146` |
| Checkpoint mask | SHA-256 `cb79fdec…9dd4` | SHA-256 `cb79fdec…9dd4` |

- **Dataset:** UVDoc Benchmark, 50 ảnh `rendered`, tải từ nguồn chính thức của ETH Zürich.
- **Metric:** `uvdoc_lines_official_n25_v1`. Mỗi ảnh dùng 25 đường ngang và 25 đường dọc. Điểm là độ lệch chuẩn (px) của đường kẻ sau khi biến dạng bằng UV ground-truth rồi unwarp bằng backward map dự đoán. **Càng thấp càng tốt.**
- **Cách chấm:** cả hai model được chấm từ **backward map dày cuối cùng** của chính model, bằng cùng một evaluator. Evaluator này được đối chiếu với `uvdocBenchmark_metric.py` chính thức (UVDoc @ `4c9b82b`).
- **MS-SSIM / AD:** chưa tính được vì cần MATLAB. Ảnh texture đã unwarp được lưu sẵn trong `uvdoc_texture_prepare_v1/prepared_predictions/uwp_texture/`.

## 2. Chuỗi kiểm chứng

| Bước | Đối chiếu với | DocTr | DocGeoNet |
|---|---|---|---|
| Suy luận (ảnh `00010`) | `inference.py` của tác giả, chạy ở process riêng | PASS, `max_abs_diff = 0` | PASS, `max_abs_diff = 0` |
| Line metric (`00010`, `00011`) | `uvdocBenchmark_metric.py` chính thức | PASS, 0/50 đường lệch, `max_abs = 0.0` | PASS, 0/50 đường lệch, `max_abs = 0.0` |
| Unwarp texture (`00010`, `00011`) | `utils.bilinear_unwarping` chính thức | PASS, 0% pixel lệch | PASS, 0% pixel lệch |

Như vậy adapter tái tạo **chính xác từng pixel** output của tác giả, và evaluator của nhóm cho **đúng từng giá trị** như code chính thức.

Cần nói rõ phạm vi: việc đối chiếu với code chính thức chỉ chạy trên **2/50 ảnh**. 48 ảnh còn lại dùng cùng code path, nhưng chưa được đối chiếu riêng từng ảnh. Vì thế trong `summary.json`, cờ `reference_verified` của từng metric là `false`, còn cờ của cả run là `true`.

## 3. Kết quả tổng hợp

Độ lệch đường kẻ (px, càng thấp càng tốt), n = 50:

| Model | Ngang: mean (median) | Dọc: mean (median) | **Trung bình** | Coverage | Forward (ms) | Peak VRAM (MB) |
|---|---|---|---|---|---|---|
| DocTr (GeoTr) | 2.42 (1.99) | **3.32** (2.89) | **2.87** | 50/50 | 113.5 | 299.2 |
| DocGeoNet | **2.24** (1.90) | 3.91 (3.63) | 3.08 | 50/50 | **97.7** | **252.2** |

Khoảng tin cậy 95% của giá trị trung bình (bootstrap, 20 000 lần lấy mẫu):

| Model | Ngang | Dọc | Trung bình |
|---|---|---|---|
| DocTr | [2.02, 2.91] | [2.84, 3.91] | [2.46, 3.39] |
| DocGeoNet | [1.94, 2.57] | [3.40, 4.50] | [2.72, 3.46] |

Khoảng tin cậy của hai model chồng lên nhau ở cả ba cột. Chênh lệch giữa hai model phải được đánh giá bằng so sánh **cặp trên từng ảnh** (mục 4), không thể kết luận chỉ từ hai giá trị trung bình.

Phân bố điểm trung bình (ngang và dọc gộp lại) theo từng ảnh:

| Model | Q1 | Median | Q3 | Max | Số ảnh > 5 px |
|---|---|---|---|---|---|
| DocTr | 1.96 | 2.56 | 3.25 | 11.62 (`00004`) | 3 |
| DocGeoNet | 2.20 | 2.91 | 3.72 | 8.03 (`00004`) | 4 |

DocTr có median thấp hơn, nhưng **đuôi phân bố dài hơn**: độ lệch chuẩn của điểm ngang là 1.62 so với 1.15. Nói cách khác, DocTr thường tốt hơn, nhưng khi hỏng thì hỏng nặng hơn.

## 4. So sánh cặp trên từng ảnh

Hiệu được tính là DocGeoNet − DocTr. Hiệu dương nghĩa là DocTr tốt hơn.

| Hướng | Hiệu mean [CI 95%] | Hiệu median | DocTr thắng | Wilcoxon p | Paired t p | Spearman ρ |
|---|---|---|---|---|---|---|
| Ngang | −0.18 [−0.54, +0.12] | −0.07 | 22/50 | 0.34 | 0.30 | 0.75 |
| **Dọc** | **+0.59 [+0.19, +1.01]** | +0.32 | **30/50** | **0.024** | **0.008** | 0.51 |
| Trung bình | +0.21 [−0.09, +0.49] | +0.17 | 29/50 | 0.11 | 0.17 | 0.65 |

Nếu bỏ ảnh `00004` (ngoại lệ, xem mục 5):

| Hướng | DocTr | DocGeoNet | Hiệu | Wilcoxon p |
|---|---|---|---|---|
| Ngang | 2.27 | 2.22 | −0.05 | 0.47 |
| Dọc | 3.12 | 3.73 | +0.61 | 0.017 |
| Trung bình | 2.69 | 2.98 | +0.28 | 0.056 |

**Diễn giải:**
- **Dọc:** DocTr tốt hơn một cách nhất quán. Kết quả giữ nguyên khi bỏ ngoại lệ. Có ba phép kiểm định trên cùng dữ liệu, nên ngưỡng Bonferroni là 0.05/3 ≈ 0.017. Paired t (p = 0.008) vượt qua ngưỡng này, còn Wilcoxon (p = 0.024) thì sát ngưỡng. Kết luận hợp lý: **có bằng chứng DocTr tốt hơn ở hướng dọc, mức khoảng 0.3–0.6 px.**
- **Ngang:** không có khác biệt đáng kể. Lợi thế 0.18 px của DocGeoNet gần như biến mất (còn 0.05 px) khi bỏ `00004`.
- **Tổng thể:** DocTr nhỉnh hơn khoảng 0.2–0.3 px, nhưng **chưa đủ để khẳng định** với n = 50. Báo cáo nên viết rằng DocTr và DocGeoNet tương đương, và DocTr tốt hơn ở hướng dọc. Không nên viết rằng DocTr tốt hơn DocGeoNet.
- **Hai model gặp khó trên cùng các ảnh**, nhất là ở hướng ngang (ρ = 0.75). Ở hướng dọc, mức tương quan thấp hơn (ρ = 0.51), tức là mỗi model sai ở những ảnh khác nhau. Đây là điểm đáng xem trực quan.

### Đường dọc khó hơn đường ngang ở cả hai model

| Model | Ảnh có điểm dọc > điểm ngang | Tỉ lệ dọc/ngang trung bình | Wilcoxon (dọc vs ngang) |
|---|---|---|---|
| DocTr | 39/50 | 1.54× | p = 2.1·10⁻⁶ |
| DocGeoNet | 45/50 | 1.92× | p = 7.2·10⁻¹¹ |

Cả hai model đều sửa đường dọc kém hơn rõ rệt. Khoảng cách này lớn hơn ở DocGeoNet.

Có một giả thuyết, **chưa được kiểm chứng**. Line metric dọc đo độ lệch theo trục x của các đường dọc, nên nó nhạy với độ cong theo chiều ngang của trang, như kiểu gáy sách hay trang cuộn. Nếu đúng như vậy, DocGeoNet xử lý kém dạng biến dạng này hơn. Muốn kiểm tra, cần nhóm các ảnh theo loại biến dạng trong `metadata_sample/` rồi so sánh từng nhóm.

## 5. Các ảnh đáng chú ý

**Ảnh khó nhất với cả hai model** (điểm trung bình, px):

| Ảnh | DocTr | DocGeoNet | Ghi chú |
|---|---|---|---|
| `00004` | **11.62** (ngang 9.85, dọc 13.38) | 8.03 (ngang 3.35, dọc 12.71) | Cả hai đều hỏng ở hướng dọc. DocTr hỏng thêm cả hướng ngang |
| `00016` | 7.69 | 6.08 | |
| `00035` | 5.55 | 5.18 | |
| `00013` | 4.71 | 4.23 | |
| `00046` | 3.89 | 4.97 | |
| `00044` | 3.12 | 5.27 | DocGeoNet có điểm dọc 8.66 |

**Ảnh DocTr thắng rõ nhất**, đều nhờ hướng dọc (điểm dọc DocTr → DocGeoNet): `00029` (1.52 → 7.35), `00044` (4.73 → 8.66), `00041` (2.59 → 6.05), `00031` (2.12 → 5.55), `00009` (2.78 → 5.43), `00015` (2.54 → 5.14).

**Ảnh DocGeoNet thắng rõ nhất**, chủ yếu nhờ hướng ngang (điểm ngang DocTr → DocGeoNet): `00004` (9.85 → 3.35), `00016` (8.13 → 5.37), `00008` (3.13 → 1.74), `00033` (2.80 → 1.43), `00024` (2.43 → 1.29).

**Ảnh dễ nhất** (cả hai model dưới 1.9 px): `00042`, `00032`, `00037`, `00002`, `00020`.

Ở 27/50 ảnh, điểm trung bình của hai model chênh nhau dưới 0.5 px, và ở 15/50 ảnh là dưới 0.25 px. Phần lớn chênh lệch tổng thể đến từ khoảng mười ảnh kể trên. Nên xem trực quan các ảnh này trước khi kết luận về điểm mạnh và điểm yếu của từng model, nhất là `00004`, `00029` và `00044`.

## 6. Bài học về phương pháp: GPU và CPU

Lần chạy đầu tiên tính metric trên CUDA, và cả hai bước đối chiếu với code chính thức đều **FAIL** trên 2/2 ảnh được kiểm tra:

| Bước | Triệu chứng | Nguyên nhân |
|---|---|---|
| Line metric | Độ lệch vượt ngưỡng `atol = 1e-5` | Metric nhị phân hoá ảnh ở ngưỡng 0.5. Sai khác cỡ 1 ulp giữa `grid_sample`/`interpolate` trên CUDA và trên CPU làm vài pixel nhảy qua ngưỡng, kéo `np.std` lệch đi |
| Texture | Pixel lệch đúng 1 mức xám (`max_abs = 1`) | Code chính thức cắt phần thập phân bằng `astype(uint8)`, nên một sai khác float rất nhỏ cũng làm pixel tụt một bậc |

Hiện tượng này chỉ lộ ra với **map dày** của DocTr và DocGeoNet. Grid 45×31 của UVDoc từng PASS trên CUDA vào ngày 21/11, nhưng có thể đó chỉ là may mắn.

**Đã sửa:** [evaluation/runner.py](../../evaluation/runner.py) luôn tính line metric và unwarp texture của UVDoc trên CPU, bất kể giá trị `device` truyền vào. Thiết bị thực dùng được ghi vào `config.json` của mỗi run, ở trường `uvdoc_compute_device`. Kết quả GPU lỗi vẫn được giữ lại ở `.../uvdoc_texture_prepare_v1__failed_gpu_<giờ>/` làm bằng chứng.

**Hệ quả:** mọi số liệu UVDoc line tính trên GPU trước đây cần được **tính lại trên CPU** trước khi đặt cạnh kết quả này, kể cả số liệu UVDoc ở Stage 3. Nếu không, phép so sánh không còn cùng một evaluator.

## 7. Giới hạn

1. **Chưa có UVDoc trong cùng bảng.** Notebook cá nhân này chỉ chạy DocTr và DocGeoNet. Số liệu UVDoc ở Stage 3 tính trên GPU, nên phải chấm lại trên CPU (mục 6) rồi mới so sánh được. Tốt nhất là chạy notebook `Stage_4_UVDoc_Benchmark_Baseline_Comparison` với `INCLUDE_UVDOC = True`.
2. **Mới có line metric.** Bộ đánh giá chuẩn của UVDoc còn gồm MS-SSIM, AD (cần MATLAB), CER và ED (cần OCR). Thứ hạng giữa các model có thể thay đổi khi dùng các metric này.
3. **n = 50, chỉ ảnh rendered.** Đây là ảnh tổng hợp, chưa phải ảnh chụp thật. Kết luận chưa áp dụng được cho DocUNet hay DIR300.
4. **Đối chiếu từng ảnh mới làm trên 2/50 ảnh** (mục 2).
5. **Thời gian forward** chỉ tính bước chạy mạng trên T4, batch 1. Thời gian end-to-end, tức là cả warp full-resolution trên CPU, không được đo ở đây.
6. **Kiểm định thống kê là hậu nghiệm.** Không có giả thuyết đăng ký trước, nên cần xem các giá trị p ở trên là chỉ dấu, không phải kết luận chắc chắn.

## 8. Bước tiếp theo

1. Chấm lại UVDoc 50 ảnh bằng evaluator CPU để có bảng ba model trên cùng một evaluator.
2. Tính MS-SSIM và AD bằng MATLAB từ các ảnh texture đã lưu sẵn (protocol `uvdoc_visual_matlab_v1`).
3. So sánh trực quan `00004`, `00029`, `00044`, `00016` để hiểu vì sao hai model hỏng khác nhau ở hướng ngang và hướng dọc.
4. Nhóm kết quả theo loại biến dạng trong metadata để kiểm tra giả thuyết ở mục 4.
5. Mở rộng việc đối chiếu với code chính thức ra nhiều ảnh hơn, ví dụ 10/50, nếu thời gian CPU cho phép.

## Phụ lục: dữ liệu và cách tái lập

Kết quả trên Drive, trong thư mục `MyDrive/DocUnwarping_Stage4/project/runs/`:
- `inference/stage4_personal_20261125T123928Z_f8e0c3/`: `report.md`, `comparison_summary.csv`, `comparison_per_sample.csv`, `parity/<model>/parity.json`
- `evaluation/stage4_personal_20261125T123928Z_f8e0c3/<model>/<protocol>/`: `summary.json`, `metrics/per_sample.csv`, `metrics/per_line.csv`, `reference_validation/numerical_parity.csv`

Các con số thống kê trong tài liệu này được tính từ `comparison_per_sample.csv`:
- khoảng tin cậy 95%: bootstrap 20 000 lần lấy mẫu, seed 0;
- Wilcoxon signed-rank và paired t: hai phía, cặp theo ảnh;
- Spearman ρ: giữa điểm của hai model trên cùng ảnh.
