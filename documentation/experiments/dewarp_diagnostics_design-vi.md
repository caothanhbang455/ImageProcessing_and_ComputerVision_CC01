# Thiết kế thí nghiệm E0–E6: chẩn đoán dewarping không cần train

Branch `deeplearning/experiments`. Notebook: `notebooks/[30.11] Stage_5_Personal_Dewarp_Diagnostics_E0_E6.ipynb`. Config: `configs/experiments/dewarp_diagnostics.yaml`.

Bộ thí nghiệm này tiếp nối kết quả Stage 4 ([báo cáo](../reports/stage4_doctr_docgeonet_uvdoc_benchmark-vi.md)). Ở Stage 4, DocTr và DocGeoNet tương đương nhau về tổng thể, nhưng **đường dọc khó hơn đường ngang** ở cả hai model, và DocGeoNet bị nặng hơn. Mọi thí nghiệm ở đây đều không cần train và chạy được trên Colab T4.

## 1. Code riêng và code chung

| Loại | Thư mục / file | Quy tắc |
|---|---|---|
| **Riêng** (branch này) | `experiments/`, `configs/experiments/`, `tests/test_experiments_*.py`, notebook Stage 5, `documentation/experiments/` | Tự do thay đổi |
| **Chung** (kế thừa) | `data/`, `geometry/`, `evaluation/`, `models/`, `scripts/`, `configs/*.yaml` | **Chỉ import, không sửa** |

Phần nào cần hành vi khác với code chung thì được viết lại trong `experiments/` dưới tên riêng, kèm test chứng minh nó khớp code chung:

| Viết lại trong `experiments/` | Khớp với code chung thế nào |
|---|---|
| `linescore.LineScorer` (line metric chạy theo batch) | Test cho kết quả **trùng từng bit** với `evaluation.protocols.uvdoc.compute_sample_lines` |
| `maps.dense_from_native` | **Trùng từng bit** với phần xử lý map của `models.deep.doctr_family.warp_upstream`, và với `geometry.grids.upsample_coarse_grid` của UVDoc |
| `resampling.render_with_map` (bản baseline) | **Trùng từng bit** với `unwarp_texture_from_grid` |
| `iterative.compose` (padding `border`) | Là một biến thể lấy mẫu riêng. Docstring của `geometry.composition` cho phép tạo biến thể như vậy với tên riêng |

Các branch khác không bị đụng tới:
- `main` và `bangdeptrai` chỉ có EDA;
- `research/classical-document-unwarping` là nền chung của Phát.

## 2. Luồng chạy

```
manifest ──► GPU: mỗi model nạp 1 lần ──► maps/<condition>/<model>/<transform>/<sample>.npz
                                         (map ở độ phân giải mạng, khung ảnh gốc)
maps ──► CPU: line metric / Jacobian / OCR ──► tables/*.csv (mỗi dòng một phép đo, ghi nối)
tables ──► analyze_* (so sánh cặp, Holm, bootstrap) ──► *_summary.csv ──► report.md
```

- **Chạy lại được giữa chừng:** run nào đã có thì bỏ qua (theo key của map và của dòng trong bảng). Mở lại một run với config khác sẽ **bị từ chối**, vì kiểm tra SHA-256 của config.
- **Lưu map gốc của mạng:** map được lưu ở độ phân giải gốc (288², 256², 45×31). Map dày được tính lại bằng đúng bước hậu xử lý chính thức, nên tiết kiệm dung lượng Drive.
- **Map dùng cho line metric giống hệt Stage 3/4:** UVDoc dùng grid thô, DocTr/DocGeoNet dùng map dày. Ensemble dùng map dày ở kích thước ảnh gốc. Với UVDoc có thêm biến thể kiểm soát `dense:identity` để đo riêng ảnh hưởng của bước nội suy thêm này.

## 3. Các thí nghiệm

Quy ước chung:
- hiệu = ứng viên − baseline; giá trị **âm nghĩa là tốt hơn**;
- so sánh cặp theo từng ảnh: Wilcoxon, khoảng tin cậy bootstrap 95% của hiệu trung bình và hiệu median, hiệu chỉnh Holm trong mỗi nhóm so sánh;
- với n = 50, chỉ phát hiện được hiệu ứng từ khoảng 0.3 px trở lên.

### E0: Một evaluator cho cả ba model

- **Mục tiêu:** đặt DocTr, DocGeoNet và UVDoc trên cùng một evaluator chạy CPU.
- **Kiểm chứng:** có ba lớp.
  1. Parity với `uvdocBenchmark_metric.py` chính thức, chạy trong một process riêng. Kiểm tra trên `00010` và `00011`, cho cả map đơn lẻ (identity) lẫn map ensemble (`axis_rot90`, `tta6_mean`, `xmodel:mean`).
  2. So với giá trị Stage 4 trên từng ảnh. Trong cùng một phiên phải trùng chính xác. Sang phiên Colab khác, cuDNN có thể làm lệch vài ulp; khi đó trạng thái là `DIFFERS_LE_0.01PX` hoặc `DIFFERS`.
  3. Bảng tổng hợp `e0_overview`.
- **E0b (Octave):** chạy nguyên văn `evalScriptUVDoc.m` của UVDoc, gồm MS-SSIM, LD và AD với SIFT flow, trên các ảnh texture đã unwarp.
  - Protocol ID riêng là `uvdoc_visual_octave_v1`, và đổi thành `..._shimmed` nếu phải dùng shim.
  - Số công bố trong config được chép lại từ bài AADD qua bản tổng quan tài liệu, **chưa được kiểm chứng**. Phải đối chiếu với bài báo trước khi trích dẫn.
  - Chỉ được viết là "khớp MATLAB trong ngưỡng X" khi kết quả nằm trong ngưỡng đó.
- **Lưu ý:** UVDoc được train trên dữ liệu cùng quy trình với benchmark, nên có lợi thế in-distribution. Báo cáo phải ghi rõ điều này khi đặt UVDoc cạnh hai model kia.

### E1: TTA đổi trục và ensemble theo trục

- **Giả thuyết:** điểm yếu ở đường dọc là bias hướng của model, nhất là DocGeoNet với nhãn textline chỉ theo hướng ngang. Nếu đúng, xoay ảnh 90° (biến đường dọc thành đường ngang) rồi đảo map sẽ làm giảm V.
- **Thiết kế:**
  - Các phép biến đổi T ∈ {identity, hflip, vflip, rot180, rot90, rot270}.
  - Map dự đoán được đưa về khung ảnh gốc bằng `B(u) = t⁻¹(B_T(t′(u)))`: đảo phép biến đổi trên **vị trí** lưới, rồi đảo trên **giá trị** toạ độ (`experiments/transforms.py`).
  - Đã có test cho thấy với model "identity" và với một model đồng biến, map khôi phục đúng ở cả 6 phép biến đổi.
- **Các ensemble:**
  - `flips4` và `tta6` (trung bình và median);
  - `axis_rot90` / `axis_rot270`: thành phần x lấy từ lần chạy xoay, thành phần y lấy từ lần chạy gốc;
  - `xmodel:mean` / `xmodel:median`: kết hợp identity của các model.
- **Oracle:** với mỗi ảnh, chọn phép TTA tốt nhất. Chọn như vậy là có dùng ground truth, nên đây là **trần trên**, không phải một phương pháp.
- **Thành công:** median ΔV ≤ −0.3 px, khoảng tin cậy không chứa 0, và H không xấu đi quá 0.1 px.
- **Cách đọc kết quả:**

| Kết quả | Ý nghĩa |
|---|---|
| rot90 làm hỏng cả H lẫn V | Model phụ thuộc vào chữ đứng thẳng (prior nội dung). Bản thân đây đã là một kết quả |
| Chỉ V giảm | Ủng hộ giả thuyết bias hướng |
| Lật giúp mà xoay không giúp | Bias nằm ở bất đối xứng hình học |

### E2: Bất đồng giữa các map làm uncertainty

- **Giả thuyết:** độ phân tán theo pixel giữa các map (6 map TTA của một model, hoặc identity của 3 model) tương quan với lỗi thật.
- **Đo:** độ phân tán `U = sqrt(var_x + var_y)` (px), lấy trung bình dọc theo vị trí lý tưởng của từng đường kẻ trên canvas 1000×1000 của metric.
- **Phân tích:**
  - Spearman gộp trên mọi đường kẻ, với khoảng tin cậy bootstrap **theo cụm ảnh** để tránh pseudo-replication;
  - Spearman tính trong từng ảnh rồi lấy trung bình;
  - đường cong sparsification và AUSE, so với hai baseline: "khoảng cách tới mép trang" và ngẫu nhiên;
  - tỉ lệ "lỗi đồng thuận": lỗi lớn nhưng U thấp.
- **Thí nghiệm che trang:**
  - che 10, 20 và 30% diện tích trang bằng màu giấy;
  - so U ở vùng output trỏ vào phần bị che với U của chính vùng đó khi không che;
  - đo độ dịch của map ở vùng không bị che.
- **Thành công:** Spearman trên từng đường ≥ 0.4, và AUSE tốt hơn baseline "mép trang".

### E3: Jacobian và foldover

- **Chỉ số trên map chuẩn hoá:**
  - tỉ lệ det J ≤ 0 (foldover);
  - SDlogJ, chỉ số chuẩn của Learn2Reg;
  - p95 của anisotropy;
  - tỉ lệ toạ độ ra ngoài ảnh.
- **Map GT:** đảo `uvmap` để có backward map ground truth (`gt_backward_map`). Line metric chạy trên map GT phải xấp xỉ 0, nên đây cũng là một phép kiểm tra cả chuỗi quy ước toạ độ.
- **Sửa cục bộ:** chỉ làm mượt những vùng có det ≤ ε, rồi đo ΔH/ΔV cùng tỉ lệ foldover còn lại.
- **Nếu không tìm thấy foldover:** khả năng này cao, vì DocTr có blur 3×3. Kết quả âm tính vẫn có giá trị: nó cho thấy lỗi là "cong mượt sai" chứ không phải lỗi topo. Khi đó xem anisotropy.

### E4: Tách lỗi hình học khỏi lỗi lấy mẫu (OCR)

- **Ảnh vào:** `warped_textures`, tức texture **không có shading**, nên shading không lấn át CER.
- **Tham chiếu:** kết quả OCR của `texture_sample`.
- **Biến thể:** mỗi lần chỉ đổi một yếu tố.
  - Cách nội suy map: bicubic.
  - Blur: tắt (không áp dụng cho UVDoc, nên ghi `NOT_APPLICABLE`).
  - Sampler: bicubic hoặc Lanczos.
- **Sàn do lấy mẫu:** áp map GT với từng sampler.
- **Lưu ý:** sampler bên trong line metric chính thức **không** bị đổi, vì ngưỡng 0.5 rất nhạy.
- **Giới hạn:** chỉ dùng Tesseract (`eng`, `psm 3`). Muốn có engine thứ hai (PaddleOCR) thì phải thêm sau.

### E5: Cùng hình học, khác nội dung

- **Nội dung thử:** original (đối chứng), blank, sparse_text, rotated_text (chữ xoay dọc) và grid (kẻ ô cả hai chiều).
- **Cách tạo ảnh:** warp texture mới bằng chính UV của benchmark, rồi ghép vào ảnh chụp, nhân với tỉ lệ shading tần số thấp.
- **Đối chứng:** texture original cũng đi qua đúng quy trình ghép này. Hiệu ứng nội dung được so với **đối chứng**, còn đối chứng so với ảnh thật cho biết mức sai lệch do chính bước ghép. Đây là biến thể của benchmark, có protocol ID riêng.
- **Điểm mấu chốt:** `rotated_text` tách được hai giả thuyết. Nếu V cải thiện còn H xấu đi, model đang dựa vào hướng của dòng chữ.

### E6: Lần chạy thứ hai

- **compose_2pass:** chạy model lần hai trên ảnh đã nắn, rồi hợp hai map `B1∘B2` để chỉ lấy mẫu RGB một lần. Có so thêm với cách lấy mẫu hai lần (MAE, độ nét).
- **aadd_crop:** lấy minAreaRect của vùng trang dự đoán, xoay và crop ảnh gốc theo đó, chạy lại model, rồi đưa map về khung ảnh gốc.
- **Rủi ro:** ảnh gần phẳng là ngoài phân phối (OOD) với model train trên Doc3D, nên model có thể "bịa" thêm biến dạng.

## 4. Đồng bộ GitHub và Drive

Colab không clone được repo private, nên code lên Colab qua một file zip trên Drive. Quy trình đảm bảo **zip đúng bằng commit đã push**:

1. Commit, rồi push branch lên GitHub.
2. Chạy `python -m experiments.release --out <thư mục>/document_unwarping_code.zip`. Lệnh này từ chối chạy nếu working tree còn thay đổi chưa commit, hoặc nếu HEAD khác `origin/<branch>`. Zip được tạo bằng `git archive` với `core.autocrlf=false`, nên giữ đúng từng byte của các blob trên GitHub, và kèm `SOURCE_VERSION.json` ghi commit cùng SHA-256 của từng file.
3. Upload zip vào `MyDrive/DocUnwarping_Stage4/`, chỉ giữ **một** file `document_unwarping_code.zip`. Thư mục `notebooks/` không nằm trong zip vì output lưu sẵn làm zip quá giới hạn upload; notebook được upload riêng. `SOURCE_VERSION.json` vẫn ghi lại SHA-256 của từng notebook bị loại, nên đối chiếu được với bản trên Drive.
4. Cell 01 của notebook tải zip qua Drive API (không qua bản mount), kiểm tra md5, giải nén, rồi chạy `verify_release`: băm lại từng file và in ra commit. So commit này với GitHub.

## 5. Thời gian ước tính trên T4 (50 ảnh, 3 model)

| Bước | Ước tính |
|---|---|
| Suy luận GPU (E1 × 6, E2 × 3, E5 × 5, E6 × 2, mỗi model) | 10–20 phút |
| Line metric trên CPU (khoảng 3000 map) | 1–2 giờ |
| E4 OCR (khoảng 900 lần chạy Tesseract) | 30–60 phút |
| E0b Octave (cài đặt và biên dịch khoảng 10 phút, mỗi model 50 ảnh SIFT flow) | 1–3 giờ |

Nếu phiên Colab bị ngắt, chạy tiếp bằng `RUN_LABEL`.

## 6. Giới hạn đã biết

- Chỉ dùng UVDoc Benchmark (ảnh rendered, n = 50). Kết luận chưa áp dụng được cho DocUNet hay DIR300.
- Các nhận định về độ mới dựa trên tìm kiếm tài liệu có giới hạn ("không tìm thấy" không có nghĩa là "không tồn tại"). Cần quét thêm Scholar trước khi viết bài.
- Phân tích theo nhóm (loại biến dạng, nội dung) là hậu nghiệm, chỉ mang tính khám phá.
- Shim của Octave (nếu dùng) làm thay đổi cách tính tham chiếu, nên kết quả được gắn protocol ID riêng.
