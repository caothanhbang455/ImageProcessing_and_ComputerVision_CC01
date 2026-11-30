# Page Dewarp: Phân tích thuật toán và hướng cải tiến

## 1. Tổng quan phương pháp

### 1.1. Bài toán document unwarping

Khi chụp một trang sách hoặc một tờ giấy bằng camera, hình dạng của tài liệu trong ảnh thường khác với hình dạng ban đầu. Có hai nguyên nhân chính về mặt hình học:

- **Perspective distortion:** trang giấy có thể vẫn phẳng, nhưng góc chụp khiến các cạnh và tỷ lệ của tài liệu thay đổi.
- **Nonrigid deformation:** bản thân trang giấy bị uốn cong, gấp hoặc nhăn. Các dòng chữ vốn thẳng trên giấy trở thành những đường cong trong ảnh.

![Trang giấy phẳng, biến dạng phối cảnh và biến dạng do độ cong](assets/page_dewarp/document_distortion.svg)

*Hình 1. Hai dạng biến dạng hình học thường gặp khi chụp tài liệu.*

Homography có thể hiệu chỉnh phối cảnh của một bề mặt phẳng. Tuy nhiên, phép biến đổi này bảo toàn tính thẳng của đường thẳng, nên không thể đưa một dòng chữ cong bất kỳ về đường thẳng. Với tài liệu bị uốn cong, cần một mô hình mô tả được sự thay đổi hình học tại những vị trí khác nhau trên trang giấy.

### 1.2. Ý tưởng của Page Dewarp

Page Dewarp là phương pháp classical computer vision do Matt Zucker phát triển, sau đó được chuyển thành package Python trong repository [`lmmx/page-dewarp`](https://github.com/lmmx/page-dewarp). Phương pháp không sử dụng neural network và không cần một mô hình đã được training trên dataset.

Thông tin về hình dạng trang giấy thực ra có sẵn trong ảnh: các dòng chữ. Trên tài liệu phẳng, những dòng chữ thông thường chạy theo phương ngang. Khi trang giấy bị cong hoặc camera thay đổi góc nhìn, vị trí của các ký tự trên cùng một dòng cũng thay đổi theo. Page Dewarp khai thác sự thay đổi đó để ước lượng hình dạng bề mặt và camera pose (vị trí và hướng tương đối của camera so với trang giấy).

Để bài toán có thể giải được từ một ảnh duy nhất, phương pháp đặt ra một số giả định. Các dòng chữ cần cung cấp đủ thông tin hình học, mỗi dòng được xem là nằm tại một tọa độ dọc cố định trên trang giấy phẳng, và độ cong của bề mặt chủ yếu thay đổi theo một trục. Giả định cuối cho phép biểu diễn trang giấy bằng một cubic surface, tức bề mặt có tiết diện là đa thức bậc ba.

Page Dewarp có cùng hướng tiếp cận khai thác cấu trúc văn bản với nghiên cứu của Tian và Narasimhan [3], nhưng sử dụng mô hình bề mặt và cách tối ưu khác. Đây không phải implementation của paper đó.

### 1.3. Pipeline tổng thể

![Pipeline của Page Dewarp](assets/page_dewarp/overall_pipeline.svg)

*Hình 2. Ba giai đoạn xử lý của Page Dewarp. Input đi vào giai đoạn feature extraction; kết quả cuối là rectified image.*

Giai đoạn **feature extraction** chuyển thông tin pixel thành các điểm đại diện cho hình dạng dòng chữ. Giai đoạn **geometry estimation** tìm mô hình trang giấy có thể giải thích những điểm quan sát được. Cuối cùng, **image reconstruction** sử dụng mô hình này để xác định cách lấy mẫu ảnh nguồn và tạo ảnh đã hiệu chỉnh hình học (rectified image).

Trong source code, class `WarpedImage` tại [`image.py`](../external/page-dewarp/src/page_dewarp/image.py) điều phối toàn bộ pipeline. Các phần dưới đây đi theo thứ tự xử lý của class này, đồng thời giải thích các hàm được gọi từ những module khác. Các thông số mặc định được lấy từ `options/core.py` trong source `page_dewarp.zip` đã cung cấp. Hình minh họa trong tài liệu là sơ đồ nguyên lý, không phải kết quả inference trên benchmark.

## 2. Quy trình thuật toán và implementation

### 2.1. Feature extraction

Trước khi ước lượng được hình dạng trang giấy, thuật toán phải tìm ra những cấu trúc trong ảnh có thể dùng làm thông tin hình học. Page Dewarp không cần biết từng ký tự là chữ gì. Nó cần biết các ký tự và đoạn văn bản nằm ở đâu, có hướng như thế nào và những đoạn nào có thể thuộc cùng một dòng chữ.

#### 2.1.1. Image resizing và page mask

**Source:** `image.py`, `WarpedImage.resize_to_screen()` và `WarpedImage.calculate_page_extents()`.

Ảnh chụp có thể chứa hàng triệu pixel. Dùng toàn bộ ảnh cho contour detection và surface fitting sẽ làm tăng chi phí xử lý, trong khi các dòng chữ vẫn có thể được phát hiện ở độ phân giải thấp hơn. Vì vậy, Page Dewarp giữ ảnh gốc trong `self.cv2_img` và tạo một working image (`self.small`) để trích xuất đặc trưng.

Hệ số giảm kích thước được tính từ chiều rộng $W$ và chiều cao $H$ của ảnh:

$$
k=\left\lceil\max\left(\frac{W}{W_{\max}},\frac{H}{H_{\max}}\right)\right\rceil.
$$

Khi $k>1$, thuật toán dùng `cv2.resize()` với `INTER_AREA` để giảm kích thước theo tỷ lệ $1/k$. Mặc định, `SCREEN_MAX_W = 1280` và `SCREEN_MAX_H = 700`.

Ví dụ, ảnh có kích thước $2400\times1600$ pixel sẽ có $k=3$ và working image xấp xỉ $800\times533$. Do sử dụng hệ số nguyên, kích thước working image có thể nhỏ hơn đáng kể so với giới hạn đặt ra. Việc giảm resolution cũng làm thay đổi kích thước chữ và khoảng cách giữa các ký tự tính theo pixel.

Tiếp theo, thuật toán tạo `pagemask` bằng cách bỏ qua các margin cố định ở bốn phía của working image. Các margin mặc định là 50 pixel theo chiều ngang và 20 pixel theo chiều dọc. `page_outline` là bốn góc của vùng chữ nhật này.

Page mask chỉ xác định vùng được phép dùng cho contour detection. Nó không phải kết quả phân đoạn trang giấy thực tế. Ảnh gốc vẫn được giữ lại để thực hiện backward mapping ở cuối pipeline.

#### 2.1.2. Adaptive thresholding

**Source:** `mask.py`, `Mask.calculate()`.

Một ảnh tài liệu thường có chữ tối trên nền sáng, nhưng độ sáng của nền có thể thay đổi do bóng đổ, ánh sáng hoặc độ cong của giấy. Nếu sử dụng cùng một threshold cho toàn bộ ảnh, một ngưỡng phù hợp với vùng sáng có thể làm mất chữ ở vùng tối hoặc nhận nhầm nền thành chữ.

Page Dewarp chuyển working image sang grayscale và tính threshold riêng cho từng vùng lân cận. Với mean adaptive thresholding, ngưỡng tại pixel $(x,y)$ được xác định gần đúng bởi:

$$
T(x,y)=\mu_{\mathcal N(x,y)}-C,
$$

trong đó $\mu_{\mathcal N(x,y)}$ là cường độ trung bình trong cửa sổ lân cận và $C$ là một hằng số. Với binary inverse thresholding, các pixel có cường độ không lớn hơn threshold được gán giá trị 255 (foreground), còn lại được gán 0 (background).

![Adaptive thresholding và local window](assets/page_dewarp/adaptive_thresholding.svg)

*Hình 3. Threshold được tính dựa trên vùng lân cận thay vì toàn bộ ảnh. Mask bên phải minh họa mục tiêu của bước xử lý.*

Đoạn code trong `Mask.calculate()` cho thấy các tham số được sử dụng:

```python
mask = adaptiveThreshold(
    src=sgray,
    maxValue=255,
    adaptiveMethod=ADAPTIVE_THRESH_MEAN_C,
    thresholdType=THRESH_BINARY_INV,
    blockSize=cfg.ADAPTIVE_WINSZ,
    C=25 if self.text else 7,
)
```

`ADAPTIVE_WINSZ` mặc định bằng 55, tức cửa sổ $55\times55$ trên working image. Cửa sổ nhỏ nhạy hơn với những thay đổi cục bộ, nhưng có thể chịu ảnh hưởng của từng nét chữ và nhiễu. Cửa sổ lớn lấy thông tin từ một vùng rộng hơn, đôi khi trộn lẫn nền sáng, vùng tối và chữ. Do đó, lựa chọn window size cần xét đến cả kích thước chữ và điều kiện ánh sáng.

Kết quả của bước này là binary mask. Các ký tự vẫn có thể nằm rời rạc, nên chưa thể sử dụng trực tiếp để xác định hướng của dòng chữ.

#### 2.1.3. Morphological processing

**Source:** `mask.py`, `parse_morph_spec()`, `box()` và `Mask.calculate()`.

Một ký tự đơn lẻ thường không cung cấp đủ thông tin để xác định hướng dòng chữ. Nếu kết nối được các ký tự lân cận thành những vùng dài hơn, phương chính của mỗi vùng sẽ phản ánh tốt hơn hướng của đoạn văn bản. Page Dewarp dùng morphology để thực hiện việc này.

![Morphology trên binary mask](assets/page_dewarp/morphology.svg)

*Hình 4. Horizontal dilation nối các thành phần foreground nằm gần nhau; vertical erosion làm mỏng vùng foreground theo chiều dọc. Hình sử dụng mask và kernel nhỏ để dễ quan sát.*

Trong chế độ phát hiện chữ (text mask), cấu hình mặc định là `TEXT_MORPH_OPS = "d_9_1,e_1_3"`. Chuỗi này tương ứng với horizontal dilation bằng kernel rộng 9, cao 1, sau đó vertical erosion bằng kernel rộng 1, cao 3. Cả hai được thực hiện một lần.

Horizontal dilation lấp các khoảng trống ngắn theo chiều ngang, giúp nối ký tự thành text segment. Vertical erosion thu hẹp foreground theo chiều dọc và có thể loại bỏ những vùng quá mỏng. Đây là hai phép toán khác hướng, không phải một phép closing với cùng một structuring element.

Package còn có chế độ line mask, phù hợp khi tài liệu chứa đường kẻ ngang như đường viền bảng. Cấu hình mặc định `LINE_MORPH_OPS = "e_3_1_3,d_8_2"` thực hiện horizontal erosion ba lần với kernel $3\times1$, rồi dilation bằng kernel $8\times2$. Threshold offset trong chế độ này cũng nhỏ hơn (7 thay vì 25).

Sau morphology, thuật toán giới hạn mask theo page mask đã tạo ở bước trước:

```python
self.value = np.minimum(mask, self.pagemask)
```

Vùng nằm ngoài page mask trở thành background. Binary mask sau cùng được đưa sang contour detection. Cả hai chế độ text và line dùng chung pipeline xử lý contour phía sau.

#### 2.1.4. Contour detection và filtering

**Source:** `contours.py`, `get_contours()` và `make_tight_mask()`.

`cv2.findContours()` với `RETR_EXTERNAL` tìm các đường bao ngoài của những vùng foreground trong binary mask. Mỗi contour có thể là một text segment, nhưng cũng có thể là bóng đổ, họa tiết, đường viền hoặc nhiễu. Page Dewarp loại bỏ những contour không phù hợp với hình dạng thường gặp của text segment.

Các điều kiện trong `get_contours()` dựa trên bounding rectangle và độ dày của vùng:

| Tham số | Mặc định | Điều kiện giữ lại |
| --- | ---: | --- |
| `TEXT_MIN_WIDTH` | 15 | Chiều rộng ít nhất 15 pixel |
| `TEXT_MIN_HEIGHT` | 2 | Chiều cao ít nhất 2 pixel |
| `TEXT_MIN_ASPECT` | 1.5 | Tỷ lệ width/height ít nhất 1.5 |
| `TEXT_MAX_THICKNESS` | 10 | Tổng số pixel foreground lớn nhất trên một cột của tight mask không vượt quá 10 |

Độ dày ở đây không phải chiều cao bounding rectangle. `make_tight_mask()` tạo một mask nhỏ có giá trị 0 hoặc 1, tô kín contour trong bounding rectangle. Thuật toán đo `tight_mask.sum(axis=0).max()` trên mask này. Nhờ vậy, một text segment hơi nghiêng vẫn có thể được giữ lại dù bounding rectangle của nó cao hơn ngưỡng độ dày.

Các ngưỡng đều tính theo pixel của working image. Khi ảnh bị resize, cùng một text segment có thể vượt qua hoặc không vượt qua bộ lọc. Contour có diện tích bằng 0 cũng bị bỏ qua vì không thể tính centroid và covariance một cách hợp lệ.

#### 2.1.5. Image moments và PCA

**Source:** `contours.py`, `blob_mean_and_tangent()` và `ContourInfo`.

Sau filtering, mỗi contour cần được biểu diễn bằng những thông tin đủ để xác định vị trí và hướng của nó. Page Dewarp sử dụng image moments để tính centroid (tâm của vùng), sau đó dùng SVD để tìm principal direction tương đương phương chính trong PCA.

Với các spatial moments $m_{00}$, $m_{10}$ và $m_{01}$, centroid là:

$$
\bar x=\frac{m_{10}}{m_{00}},\qquad \bar y=\frac{m_{01}}{m_{00}}.
$$

Các central moments bậc hai mô tả sự phân bố của vùng quanh centroid. Từ đó, thuật toán xây dựng covariance matrix:

$$
\mathbf C=\frac{1}{m_{00}}
\begin{bmatrix}
\mu_{20}&\mu_{11}\\
\mu_{11}&\mu_{02}
\end{bmatrix}.
$$

Principal direction là vector ứng với phương có độ phân tán lớn nhất. Với một vùng dài, hẹp, hướng này thường gần với hướng của text segment. Trong code, `SVDecomp(covariance_matrix)` trả về các singular vectors; `svd_u[:, 0]` được dùng làm tangent.

![Centroid, principal direction và endpoints](assets/page_dewarp/contour_pca.svg)

*Hình 5. Biểu diễn hình học của một text segment bằng centroid, tangent và hai đầu mút theo tangent.*

`ContourInfo` lưu centroid, tangent, góc của tangent, bounding rectangle, tight mask và hai đầu mút. Để tìm hai đầu mút, thuật toán chiếu các điểm trên contour lên tangent, lấy giá trị nhỏ nhất và lớn nhất rồi đưa chúng trở lại hệ tọa độ ảnh. Hai đầu mút này là các điểm ước lượng theo phương chính, không nhất thiết là hai pixel biên thực tế.

Việc biểu diễn contour bằng centroid và tangent giúp bước sau so sánh các đoạn chữ dựa trên hình học mà không cần nhận dạng nội dung văn bản.

#### 2.1.6. Text-span construction

**Source:** `spans.py`, `generate_candidate_edge()` và `assemble_spans()`.

Một text segment có thể chỉ chứa một từ hoặc một phần của dòng chữ. Để ước lượng được độ cong của cả dòng, thuật toán cần nối các đoạn phù hợp thành text span, tức chuỗi contour được giả định thuộc cùng một dòng.

`generate_candidate_edge()` xét một cặp contour $A$ và $B$. Với hướng nối hai centroid, thuật toán tính độ lệch góc giữa hướng nối và tangent của mỗi contour. Gọi giá trị lệch lớn nhất (tính bằng độ) là $\Delta\theta$, khoảng cách giữa hai đầu mút cần nối là $d$, và overlap lớn nhất trên trục tangent của hai contour là $o$.

Một candidate edge được giữ lại nếu:

$$
d\le d_{\max},\qquad o\le o_{\max},\qquad
\Delta\theta\le\theta_{\max}.
$$

Mặc định, các giới hạn lần lượt là 100 pixel, 1 pixel và $7.5^\circ$. Khi vượt qua các điều kiện, edge nhận một score:

$$
E_{\mathrm{edge}}=d+\lambda_\theta\Delta\theta,
$$

với `EDGE_ANGLE_COST = 10.0`. Score thấp được ưu tiên. Công thức này kết hợp cả khoảng cách và sự nhất quán về hướng, thay vì chỉ nối hai vùng ở gần nhau nhất.

`assemble_spans()` tạo candidate edge cho các cặp contour, sắp xếp theo score, rồi nối theo chiến lược greedy:

```python
for _, cinfo_a, cinfo_b in candidate_edges:
    if cinfo_a.succ is None and cinfo_b.pred is None:
        cinfo_a.succ = cinfo_b
        cinfo_b.pred = cinfo_a
```

`pred` và `succ` biểu diễn contour đứng trước và đứng sau trong chuỗi. Mỗi contour chỉ có tối đa một predecessor và một successor. Sau khi nối, thuật toán duyệt các chuỗi để lấy spans. Span chỉ được giữ lại nếu tổng độ dài các contour theo tangent lớn hơn `SPAN_MIN_WIDTH` (mặc định 30 pixel). Một span đủ dài cũng có thể chỉ gồm một contour.

![Nối contour và lấy mẫu keypoint](assets/page_dewarp/text_spans_keypoints.svg)

*Hình 6. Bên trái: các contour được nối thành span, với một liên kết sai được minh họa bằng nét đứt đỏ. Bên phải: các keypoint được lấy mẫu từ mỗi span.*

Trong `image.py`, `iteratively_assemble_spans()` sử dụng text mask trước. Nếu có ít hơn ba spans, thuật toán thử lại với line mask, sau đó chọn tập spans có số lượng lớn hơn (nếu bằng nhau, giữ tập ban đầu). Điều kiện bỏ qua ảnh là không còn span nào, không phải ít hơn ba spans. Một hoặc hai spans vẫn được đưa sang bước tiếp theo, dù số quan sát ít có thể làm bài toán hình học kém ổn định.

```mermaid
flowchart TD
    A[Text mask] --> B[Detect contours and assemble spans]
    B --> C{Fewer than 3 spans?}
    C -->|Yes| D[Try line mask and assemble spans]
    D --> E[Keep the larger span set]
    C -->|No| F{No span remaining?}
    E --> F
    F -->|Yes| G[Skip image]
    F -->|No| H[Sample keypoints]
```

Greedy grouping không đảm bảo mọi span đều là một dòng chữ thật. Hai đoạn thuộc hai dòng khác nhau có thể bị nối nhầm, hoặc một dòng cong mạnh có thể bị chia thành nhiều span do không vượt qua angular threshold.

#### 2.1.7. Keypoint sampling

**Source:** `spans.py`, `sample_spans()`.

Khi đã có text spans, thuật toán không cần sử dụng toàn bộ pixel foreground. Thay vào đó, nó lấy mẫu các điểm đại diện cho vị trí của dòng chữ. Với tight mask $M(x,y)$ của một contour, tọa độ dọc đại diện cho mỗi cột $x$ được tính bằng trung bình có trọng số:

$$
\bar y(x)=\frac{\sum_y yM(x,y)}{\sum_y M(x,y)}.
$$

Công thức giả định cột đang xét chứa foreground. Sau khi tính trung bình, code lấy các cột cách nhau `SPAN_PX_PER_STEP` (mặc định 20 pixel), chọn điểm bắt đầu sao cho các mẫu tương đối cân đối trong contour và cộng lại offset của bounding rectangle để thu được tọa độ trên working image. Các điểm từ những contour thuộc cùng span được tập hợp lại với nhau.

Đây là điểm khác với keypoint detector như Harris hoặc SIFT. Keypoint của Page Dewarp là điểm lấy mẫu từ cấu trúc text span, không phải điểm góc hoặc điểm dùng để so khớp descriptor giữa hai ảnh. Tập keypoint này mô tả hình dạng dòng chữ và được chuyển sang normalized image coordinates bằng `pix2norm()`.

Sau giai đoạn feature extraction, thông tin cần thiết cho geometry estimation là một danh sách các mảng tọa độ, mỗi mảng ứng với một text span. Thuật toán đã chuyển bài toán từ xử lý toàn bộ ảnh sang ước lượng hình học dựa trên một số lượng nhỏ hơn các quan sát.

### 2.2. Geometry estimation

Những keypoint vừa tìm được đều nằm trên ảnh chụp đã biến dạng. Page Dewarp cần tìm một mô hình 3D mà khi chiếu qua camera sẽ tạo ra những vị trí gần với các keypoint quan sát được. Để hiểu quá trình này, trước hết cần phân biệt các hệ tọa độ và cách biểu diễn bề mặt trang giấy.

#### 2.2.1. Coordinate normalization

**Source:** `normalisation.py`, `pix2norm()` và `norm2pix()`.

Pixel coordinates phụ thuộc vào độ phân giải của ảnh. Cùng một vị trí tương đối trên trang giấy sẽ có tọa độ khác nhau nếu ảnh được resize. Page Dewarp dùng hệ tọa độ ảnh có gốc tại tâm ảnh, với một hệ số scale chung cho cả hai trục để giữ tỷ lệ hình học.

Với pixel $(u_p,v_p)$ trong ảnh kích thước $W\times H$:

$$
q=\frac{2}{\max(H,W)},\qquad
u=q(u_p-W/2),\quad v=q(v_p-H/2).
$$

`norm2pix()` thực hiện phép biến đổi ngược:

$$
u_p=\frac{u}{q}+\frac{W}{2},\qquad
v_p=\frac{v}{q}+\frac{H}{2}.
$$

Ví dụ, ảnh $800\times400$ có tâm tại $(400,200)$. Pixel $(600,300)$ tương ứng với normalized image coordinates $(0.5,0.25)$. Cả hai trục dùng cùng scale $q=2/800$.

Trong các phần tiếp theo, $(u,v)$ là normalized image coordinates của ảnh chụp; $(x,y)$ là flat-page coordinates của trang giấy; $(X_c,Y_c,Z_c)$ là tọa độ sau khi chuyển sang hệ camera. Ba hệ tọa độ này có ý nghĩa khác nhau. Đặc biệt, flat-page coordinates không nhất thiết nằm trong $[0,1]$ và cách chuẩn hóa ảnh của Page Dewarp không giống normalized sampling grid của UVDoc.

#### 2.2.2. Cubic surface model

**Source:** `projection.py`, `project_xy()`.

Một trang giấy phẳng có thể được mô tả bằng các điểm $(x,y,0)$. Khi trang giấy bị cong, Page Dewarp giả định độ sâu thay đổi theo chiều ngang $x$, nhưng không thay đổi theo chiều dọc $y$ tại cùng vị trí $x$:

$$
\mathbf P(x,y)=\begin{bmatrix}x&y&f(x)\end{bmatrix}^{T}.
$$

Có thể hình dung bề mặt như một đường cong được kéo dài dọc theo trục $y$. Giả định này phù hợp với nhiều trường hợp trang sách uốn cong về phía gáy sách. Nó giảm số lượng tham số cần ước lượng so với việc tìm độ sâu riêng cho từng điểm trên trang giấy.

Page Dewarp chọn $f(x)$ là một đa thức bậc ba:

$$
f(x)=ax^3+bx^2+cx+d.
$$

Bốn điều kiện biên được đặt trên khoảng chuẩn $[0,1]$:

$$
f(0)=f(1)=0,\qquad f'(0)=\alpha,\qquad f'(1)=\beta.
$$

Hai điều kiện đầu xác định độ cao của hai đầu tiết diện. Hai điều kiện sau xác định độ dốc tại hai đầu. Từ $f(0)=0$ và $f'(0)=\alpha$, có $d=0$ và $c=\alpha$. Hai điều kiện tại $x=1$ cho:

$$
a+b=-\alpha,\qquad 3a+2b=\beta-\alpha.
$$

Giải hệ thu được $a=\alpha+\beta$ và $b=-2\alpha-\beta$. Hàm độ sâu cuối cùng là:

$$
\boxed{f(x)=(\alpha+\beta)x^3-(2\alpha+\beta)x^2+\alpha x.}
$$

![Các dạng cubic surface theo alpha và beta](assets/page_dewarp/cubic_surface.svg)

*Hình 7. Một số dạng bề mặt ứng với các giá trị alpha và beta. Hình được tính từ phương trình cubic trên miền minh họa $0\le x\le1$.*

Khi $\alpha=\beta=0$, bề mặt trở thành mặt phẳng. Hai độ dốc trái dấu có thể tạo một tiết diện cong lên hoặc xuống; hai độ dốc cùng dấu có thể tạo dạng chữ S. Như vậy, chỉ cần hai curvature parameters đã có thể biểu diễn một họ các bề mặt một chiều.

Công thức trên tương ứng trực tiếp với code trong `project_xy()`:

```python
alpha = np.clip(alpha, -0.5, 0.5)
beta = np.clip(beta, -0.5, 0.5)
poly = np.array([alpha + beta, -2 * alpha - beta, alpha, 0])
xy_coords = xy_coords.reshape((-1, 2))
z_coords = np.polyval(poly, xy_coords[:, 0])
```

Hai giá trị được clipping khi thực hiện projection. Điều này giới hạn độ dốc sử dụng trong mô hình, nhưng không đồng nghĩa optimizer đặt hard bounds lên toàn bộ parameter vector. Một chi tiết khác là code đánh giá polynomial trực tiếp tại `xy_coords[:, 0]`. Khi chiều rộng ước lượng của trang giấy khác 1, điều kiện $f(1)=0$ không nhất thiết nằm đúng tại cạnh phải thực tế. Các giá trị $\alpha$ và $\beta$ là độ dốc của hàm trên khoảng chuẩn, không phải hai góc nghiêng đo trực tiếp từ mép ảnh.

#### 2.2.3. Camera model và perspective projection

**Source:** `projection.py`, `project_xy()`; `options/k_opt.py`, `K()`.

Hình dạng bề mặt chưa đủ để giải thích vị trí các keypoint trong ảnh. Một trang giấy phẳng cũng có thể xuất hiện dưới dạng hình thang nếu camera được đặt nghiêng. Page Dewarp phải xét đồng thời curvature và camera pose.

Điểm 3D trên trang giấy được chuyển sang hệ camera bằng rotation matrix $R$ và translation vector $\mathbf t$:

$$
\mathbf P_c=R\mathbf P+\mathbf t.
$$

Trong OpenCV, rotation được lưu bằng rotation vector gồm ba phần tử (`rvec`) và có thể chuyển sang rotation matrix bằng Rodrigues. Translation được lưu bằng `tvec`, cũng gồm ba phần tử.

Với $\mathbf P_c=(X_c,Y_c,Z_c)^T$, phép chiếu perspective cho normalized image coordinates:

$$
u=f_c\frac{X_c}{Z_c},\qquad v=f_c\frac{Y_c}{Z_c}.
$$

Ở đây, $f_c$ là focal length trong hệ tọa độ đã chuẩn hóa. Page Dewarp dùng camera matrix:

$$
K=\begin{bmatrix}
f_c&0&0\\0&f_c&0\\0&0&1
\end{bmatrix},\qquad f_c=1.2\quad\text{(mặc định)}.
$$

Principal point nằm tại gốc của normalized image coordinates. `projectPoints()` nhận lens distortion coefficients bằng 0. Đây là giả định của mô hình camera, không phải kết quả calibration riêng cho camera đã chụp tài liệu.

![Các hệ tọa độ và camera projection](assets/page_dewarp/camera_projection.svg)

*Hình 8. Từ flat-page coordinates, thuật toán tạo điểm trên cubic surface và chiếu điểm đó vào ảnh camera.*

Trong `project_xy()`, phần tọa độ $z$ được ghép với $x,y$ thành `objpoints`, sau đó truyền vào `cv2.projectPoints()`. Đầu ra có shape `(N, 1, 2)`, chứa normalized image coordinates dự đoán cho $N$ điểm trên trang giấy. Hàm này được sử dụng nhiều lần trong optimization và một lần nữa khi tạo backward map.

#### 2.2.4. Ước lượng hệ trục và kích thước ban đầu

**Source:** `spans.py`, `keypoints_from_samples()`.

Để bắt đầu optimization, thuật toán cần một ước lượng ban đầu của hệ trục trang giấy. Các keypoint hiện tại chỉ mô tả các dòng chữ trong ảnh; chưa có tọa độ tương ứng trên trang giấy phẳng.

Page Dewarp thực hiện PCA trên các keypoint của từng span để tìm phương chính. Các principal vectors được lấy trung bình có trọng số, với trọng số là khoảng cách giữa keypoint đầu và cuối của span. Span dài hơn đóng góp nhiều hơn vào hướng tổng thể. Vector trung bình được dùng làm `x_dir`, đổi dấu nếu thành phần ngang âm. `y_dir` được tạo bằng cách xoay `x_dir` một góc 90 độ. Code không chuẩn hóa lại độ dài của vector trung bình sau phép tính này.

Sau đó, thuật toán chuyển `page_outline` sang normalized image coordinates, chiếu các góc lên hai hướng trên và lấy các giá trị min/max để tạo bốn góc ước lượng. Các góc được xây dựng theo thứ tự trên trái, trên phải, dưới phải, dưới trái trong hệ trục ước lượng. Chúng xuất phát từ fixed-margin page mask, không phải bốn corner được phát hiện chính xác trên biên tài liệu thật.

Mỗi keypoint cũng được chiếu lên hệ trục vừa ước lượng. Tọa độ $x$ riêng của từng điểm được giữ lại, còn tọa độ $y$ được lấy trung bình theo span. Code trừ các giá trị offset của page outline để tạo `xcoords` và `ycoords` tương đối với gốc trang giấy. Đây là những flat-page coordinates ban đầu, sẽ tiếp tục thay đổi trong optimization.

#### 2.2.5. Parameter initialization

**Source:** `solve.py`, `get_default_params()`.

Từ bốn góc ước lượng, Page Dewarp tính chiều rộng $w_0$ và chiều cao $h_0$ ban đầu bằng khoảng cách giữa các góc kề nhau. Thuật toán giả định trang giấy lúc đầu là phẳng, tức $\alpha=\beta=0$. Bốn object points 3D được xây dựng là:

$$
(0,0,0),\quad(w_0,0,0),\quad(w_0,h_0,0),\quad(0,h_0,0).
$$

Với bốn object points và bốn image points tương ứng, `cv2.solvePnP()` ước lượng rotation vector và translation vector ban đầu. Đây là bước khởi tạo pose từ các correspondences gần đúng. Nó không xác định chính xác hình dạng trang giấy cong, nhưng cung cấp điểm xuất phát cho optimization phi tuyến phía sau.

Sau đó, `get_default_params()` ghép `rvec`, `tvec`, hai cubic slopes, `ycoords` và `xcoords` vào một vector duy nhất. Đồng thời, hàm trả về `rough_dims` theo thứ tự `(width, height)` và `span_counts`, tức số keypoint của từng span.

#### 2.2.6. Parameter vector và keypoint indexing

**Source:** `keypoints.py`, `make_keypoint_index()` và `project_keypoints()`; `solve.py`.

Khi làm phẳng một text span, các keypoint của nó cần nằm trên cùng một dòng ngang. Tuy nhiên, vị trí dọc thực sự của dòng đó và vị trí ngang của từng keypoint đều chưa biết. Page Dewarp biểu diễn chúng bằng các biến cần tối ưu, thay vì cố định trước tọa độ đích của mỗi điểm.

Giả sử có $M$ spans và $N$ keypoint. Parameter vector có cấu trúc:

$$
\theta=[\underbrace{\mathbf r}_{3},\underbrace{\mathbf t}_{3},
\underbrace{\alpha,\beta}_{2},\underbrace{y_1,\ldots,y_M}_{M},
\underbrace{x_{11},\ldots,x_{M n_M}}_{N}].
$$

![Cấu trúc parameter vector](assets/page_dewarp/parameter_vector.svg)

*Hình 9. Tám global parameters và các latent page coordinates của spans, keypoints.*

Ví dụ, nếu có hai spans, mỗi span chứa ba keypoint, parameter vector có $8+2+6=16$ phần tử. Sau tám phần tử global là $y_1,y_2$, tiếp theo là sáu tọa độ $x$ của các điểm. Ba keypoint trong span đầu lần lượt có tọa độ $(x_{11},y_1)$, $(x_{12},y_1)$ và $(x_{13},y_1)$; span thứ hai dùng chung $y_2$. Cả hai giá trị $y$ và sáu giá trị $x$ đều được tối ưu.

`make_keypoint_index()` xây dựng mảng chỉ số có shape `(N + 1, 2)` để lấy đúng cặp $(x,y)$ từ parameter vector. Với ví dụ trên, sau dòng dành cho gốc tọa độ, các cặp chỉ số (đánh số từ 0) là `(10, 8), (11, 8), (12, 8), (13, 9), (14, 9), (15, 9)`. `project_keypoints()` dùng mảng này để lấy tọa độ bằng `pvec[keypoint_index]`, đặt dòng đầu thành $(0,0)$, sau đó gọi `project_xy()`.

Điểm $(0,0)$ này được đưa vào cùng với các keypoint để ràng buộc gốc trang giấy. Nhờ cách đánh chỉ số, điều kiện các điểm trong một span có chung $y$ được đảm bảo ngay trong cấu trúc tham số, không cần thêm một loss riêng chỉ để ép các điểm thẳng hàng.

Với 20 spans và 300 keypoint, optimizer phải tìm 328 tham số, dù cubic surface chỉ có hai curvature parameters. Số lượng keypoint ảnh hưởng trực tiếp đến độ lớn của bài toán tối ưu.

#### 2.2.7. Reprojection error và Powell optimization

**Source:** `optimise/_base.py`, `make_objective()`; `optimise/_scipy.py`, `optimise_params_scipy()`; `image.py`.

Các keypoint phát hiện được từ ảnh là những quan sát cố định. Với parameter vector hiện tại, thuật toán xây dựng các điểm 3D trên cubic surface, áp dụng camera pose và chiếu chúng trở lại ảnh. Nếu mô hình phù hợp, các projected keypoint sẽ nằm gần observed keypoint tương ứng.

Gọi $\mathbf p_i$ là observed keypoint trong normalized image coordinates và $\hat{\mathbf p}_i(\theta)$ là projected keypoint. Reprojection error được định nghĩa như sau:

$$
L(\theta)=\sum_{i=0}^{N}\left\|\mathbf p_i-\hat{\mathbf p}_i(\theta)\right\|_2^2.
$$

Chỉ số $i=0$ là quan sát tại góc trên trái ước lượng, tương ứng với gốc trang giấy. Các điểm còn lại được lấy từ `span_points`. Objective sử dụng tổng bình phương sai số, không phải trung bình hay sai số tính trực tiếp bằng pixel.

![Observed và projected keypoints](assets/page_dewarp/reprojection_error.svg)

*Hình 10. Minh họa khoảng cách giữa các keypoint quan sát được và keypoint được chiếu từ mô hình trước, sau optimization. Đây không phải kết quả fitting thực tế.*

Trong `make_objective()`, hai dòng thực hiện phép chiếu và tính loss là:

```python
ppts = project_keypoints(pvec, keypoint_index)
error = np.sum((dstpoints - ppts) ** 2)
```

Code còn hỗ trợ cộng penalty `shear_cost * rvec[0] ** 2` nếu `SHEAR_COST > 0`. Giá trị mặc định là 0, nên objective của baseline chỉ gồm squared reprojection error.

Mục tiêu của optimizer là tìm $\theta^*=\arg\min_\theta L(\theta)$. Trong project, nhóm chọn backend SciPy với phương pháp Powell. Powell không cần gradient: nó thực hiện các phép tìm kiếm một chiều theo những hướng trong không gian tham số, cập nhật tập hướng và lặp lại để giảm objective.

Trong `_scipy.py`, `minimize()` được gọi với objective, vector tham số ban đầu và giới hạn iteration từ `OPT_MAX_ITER`. Kết quả `result.x` chứa parameter vector sau optimization. Vì đây là một bài toán phi tuyến, kết quả phụ thuộc vào dữ liệu quan sát và điểm khởi tạo; Powell không đảm bảo tìm được global optimum.

Có thể liên hệ cách làm này với machine learning: cubic surface và camera model đóng vai trò như một mô hình, `project_xy()` thực hiện phép dự đoán, còn observed keypoints cung cấp mục tiêu để tính loss. Khác với supervised learning, optimizer tìm một parameter vector mới cho từng ảnh mà không cần ảnh phẳng ground truth tại thời điểm inference. Hyperparameter calibration trên dataset là một quá trình riêng, dùng để chọn các tham số cấu hình chung.

Giá trị reprojection error nhỏ cho biết mô hình khớp với các điểm đã phát hiện. Nó không đảm bảo các điểm đó được nhóm đúng, toàn bộ nội dung trang giấy được giữ lại hoặc tỷ lệ ký tự đã được khôi phục chính xác. Geometry estimation vẫn cần được đánh giá độc lập với objective dùng để fitting.

### 2.3. Image reconstruction

Sau optimization, mô hình đã có camera pose và cubic slopes phù hợp với các keypoint theo objective. Các tham số này cho phép xác định vị trí trong ảnh chụp của bất kỳ điểm nào trên bề mặt mô hình. Giai đoạn image reconstruction sử dụng khả năng đó để xây dựng ảnh đầu ra.

#### 2.3.1. Page dimension estimation

**Source:** `image.py`, `get_page_dims()`.

Surface optimization tìm camera pose, cubic slopes và tọa độ các text keypoint, nhưng chưa trực tiếp tối ưu chiều rộng và chiều cao của vùng đầu ra. Nếu chọn phạm vi trang giấy quá nhỏ, ảnh rectified có thể mất nội dung; nếu quá lớn, ảnh có thể chứa background hoặc vùng nằm ngoài ảnh nguồn.

`get_page_dims()` thực hiện một bài toán Powell optimization riêng. Gọi $(w,h)$ là kích thước cần tìm và $\mathbf c_{11}$ là góc dưới phải ước lượng trong normalized image coordinates (`corners[2]`). Với parameter vector $\theta^*$ đã được cố định, objective là:

$$
L_{\mathrm{dim}}(w,h)=\left\|\mathbf c_{11}-\operatorname{project}_{\theta^*}(w,h)\right\|_2^2.
$$

Optimizer bắt đầu từ `rough_dims`, thay đổi hai tham số $w,h$ sao cho góc $(w,h)$ khi chiếu qua cubic surface gần với góc dưới phải quan sát được. Nếu bất kỳ kích thước nào là số âm, `WarpedImage` quay về `rough_dims`.

Trong implementation, `page_dims[0]` là width và `page_dims[1]` là height, dù một số docstring trong `image.py` mô tả thứ tự ngược lại. Hai giá trị này là kích thước trong hệ tọa độ mô hình, chưa phải kích thước ảnh tính theo pixel.

#### 2.3.2. Sampling grid và backward map

**Source:** `dewarp.py`, `RemappedImage.__init__()`.

Backward mapping trả lời câu hỏi: để tạo một pixel tại vị trí $(j,i)$ trong ảnh output, cần lấy giá trị pixel ở đâu trong ảnh source?

Page Dewarp xác định kích thước output dựa trên `page_dims`, chiều cao ảnh gốc, `OUTPUT_ZOOM` và `REMAP_DECIMATE`. Cụ thể, height được tính từ $0.5h\times\text{OUTPUT\_ZOOM}\times H_{\mathrm{source}}$, rồi làm tròn lên bội số của `REMAP_DECIMATE`. Width được tính từ height đã làm tròn nhân với $w/h$, sau đó cũng làm tròn lên bội số. Hàm làm tròn chuyển đầu vào sang số nguyên trước khi xử lý bội số.

Để giảm chi phí projection, code không chiếu từng pixel output ngay từ đầu. Nó tạo một coarse sampling grid có số hàng và cột bằng output height và width chia cho `REMAP_DECIMATE` (mặc định 16). `np.linspace()` sinh các tọa độ đều nhau trên miền $[0,w]\times[0,h]$, sau đó `np.meshgrid()` tạo các cặp $(x,y)$.

![Backward map từ output về source](assets/page_dewarp/backward_mapping.svg)

*Hình 11. Mỗi điểm trên lưới output được ánh xạ về một vị trí lấy mẫu trên ảnh source. Các đường trong hình chỉ hướng ánh xạ, không phải hướng chuyển pixel của forward warping.*

Mỗi điểm trên grid được chiếu qua mô hình 3D bằng `project_xy()`, sau đó chuyển từ normalized image coordinates về pixel coordinates của ảnh gốc bằng `norm2pix()`:

```python
image_points = project_xy(page_xy_coords, params)
image_points = norm2pix(img.shape, image_points, False)
image_x_coords = image_points[:, 0, 0].reshape(page_x_coords.shape)
image_y_coords = image_points[:, 0, 1].reshape(page_y_coords.shape)
```

Hai ma trận `image_x_coords` và `image_y_coords` chứa tọa độ lấy mẫu trên ảnh source. Đây là coarse backward map. Mô hình có thể tạo ánh xạ theo hướng output-to-source một cách trực tiếp vì `project_xy()` vốn biến đổi tọa độ trang giấy thành tọa độ ảnh chụp. Không cần ước lượng một forward map rồi tìm nghịch đảo của nó.

#### 2.3.3. Interpolation và image remapping

**Source:** `dewarp.py`, `RemappedImage.__init__()`.

Coarse backward map chỉ chứa một số điểm lấy mẫu. Để tạo ảnh output ở resolution đầy đủ, `cv2.resize()` nội suy từng ma trận tọa độ bằng `INTER_CUBIC`, tạo dense backward map có cùng height và width với ảnh output.

Sau bước này, mỗi vị trí $(i,j)$ trong hai ma trận chứa một cặp tọa độ nguồn $(u_s,v_s)$. Các tọa độ có thể là số thực, chẳng hạn $(217.4,135.8)$, nên cần nội suy giá trị từ những pixel lân cận trong ảnh gốc.

Upstream chuyển ảnh gốc sang grayscale rồi gọi `cv2.remap()` như sau:

```python
remapped = remap(
    img_gray,
    image_x_coords,
    image_y_coords,
    INTER_CUBIC,
    None,
    BORDER_REPLICATE,
)
```

Nếu ký hiệu dense backward map là $B(i,j)=(u_s,v_s)$, phép tạo ảnh có thể viết gọn:

$$
I_{\mathrm{out}}(i,j)=I_{\mathrm{source}}(B(i,j)),
$$

với vế phải được tính bằng interpolation. `BORDER_REPLICATE` sử dụng giá trị tại biên ảnh khi tọa độ lấy mẫu vượt ra ngoài ảnh source. Do vậy, ảnh output vẫn có thể tồn tại dù một phần mapping nằm ngoài miền hợp lệ.

Có hai lần interpolation khác nhau trong quá trình này. Map interpolation nội suy **tọa độ** từ coarse map thành dense map. Image interpolation nội suy **giá trị pixel** tại tọa độ nguồn đã xác định. Cả hai sử dụng cubic interpolation trong implementation hiện tại, nhưng giải quyết hai bài toán khác nhau.

#### 2.3.4. Output image

**Source:** `dewarp.py`, `RemappedImage.__init__()`.

Khi remapping hoàn tất, ảnh grayscale đã được hiệu chỉnh về mặt hình học. Upstream mặc định thực hiện thêm mean adaptive thresholding với `THRESH_BINARY` và $C=25$, sau đó chuyển ảnh sang chế độ 1-bit để tạo tài liệu đen trắng. Nếu bật `NO_BINARY`, bước binarization được bỏ qua và đầu ra vẫn là grayscale image.

Binarization giúp tạo ảnh phù hợp cho một số ứng dụng đọc văn bản, nhưng làm mất thông tin màu và thay đổi độ sáng. Nếu mục tiêu là đánh giá riêng geometric rectification, có thể áp dụng cùng backward map lên ảnh RGB gốc. Cách làm này được sử dụng trong phần tích hợp của nhóm.

## 3. Triển khai hiện tại trong project

Nhóm giữ implementation gốc tại `external/page-dewarp/` và viết adapter trong `models/classical/page_dewarp.py`. Worker tại `models/classical/page_dewarp_worker.py` gọi upstream bằng SciPy/Powell trên CPU, ghi lại thông tin từ `scipy.optimize.minimize()` và lấy hai ma trận tọa độ thực tế được truyền vào `cv2.remap()`. Nhờ đó, nhóm sử dụng được cùng geometric mapping mà không cần viết lại thuật toán fitting.

Adapter áp dụng mapping này lên ảnh màu gốc, chuyển kết quả về RGB và trả về `MethodResult` gồm rectified image, backward map có shape `(H_out, W_out, 2)`, valid mask và metadata. Notebook `[30.11] Classical_Page_Dewarp.ipynb` dùng adapter cho calibration, inference và evaluation. Những thiết lập như working resolution, threshold window hay angular threshold có thể được thay đổi qua cấu hình, trong khi thuật toán hình học gốc được giữ nguyên.

Một lần chạy có trạng thái `OK` chỉ cho biết implementation tạo được output đáp ứng các kiểm tra kỹ thuật; nó chưa cho biết output có chính xác hay không. Các giới hạn về mặt thiết kế xuất phát từ các heuristic trong feature extraction, fixed-margin page mask, giả định cubic surface một chiều và quá trình fitting riêng cho từng ảnh. Ngoài ra, source được cung cấp đọc ảnh bằng `cv2.imread()` (BGR) nhưng dùng `COLOR_RGB2GRAY` ở `mask.py` và `dewarp.py`; sự không nhất quán này cần được kiểm tra riêng trên ảnh màu. Không nên sửa âm thầm khi đang thiết lập baseline.

Phần kết quả thực nghiệm được trình bày trong báo cáo evaluation riêng sau khi run hoàn tất.

## 4. Đề xuất hướng cải tiến và mở rộng

Các hướng dưới đây xuất phát từ giả định và implementation đã phân tích, chưa phải những cải tiến được kiểm chứng. Có thể phát triển từng thành phần riêng để xác định ảnh hưởng của nó đến toàn bộ pipeline.

### 4.1. Adaptive preprocessing

Page Dewarp dùng threshold window, working resolution và morphology kernels cố định. Khi kích thước chữ thay đổi, một kernel có thể nối chữ quá ít hoặc nối nhiều dòng không liên quan. Nếu ảnh bị bóng đổ hoặc có contrast thấp, adaptive thresholding cũng có thể tạo binary mask thiếu thông tin.

Một hướng cải tiến là ước lượng illumination và text scale của từng ảnh, sau đó chọn working resolution, threshold window và kernel size dựa trên những đặc điểm đó. Illumination normalization, gamma correction hoặc CLAHE có thể được thử nghiệm ở đầu pipeline. Nghiên cứu của Tian và Narasimhan [3] cũng cung cấp ý tưởng ước lượng characteristic text scale từ gradient magnitude trên image pyramid, có thể khai thác để tránh các kích thước kernel hoàn toàn cố định.

Việc tăng độ phân giải đồng thời thay đổi quan hệ giữa kích thước chữ và tất cả ngưỡng tính theo pixel, nên cần kiểm soát yếu tố này trong ablation. Có thể tách ảnh dùng cho feature extraction khỏi ảnh dùng cho reconstruction: ảnh được tăng contrast chỉ phục vụ phát hiện cấu trúc, còn backward map vẫn được áp dụng lên RGB source ban đầu.

### 4.2. Document localization

Fixed-margin page mask không xét vị trí thật của tài liệu trong ảnh. Nếu có nhiều background, thuật toán có thể nhận các vùng không liên quan thành text segment. Nếu trang giấy nằm sát biên, margin cố định có thể loại mất chữ. Page outline sai còn ảnh hưởng đến việc ước lượng corner, khởi tạo camera pose và xác định page dimensions.

Có thể thay thế page mask bằng vùng tài liệu được ước lượng từ edge detection, morphology và contour analysis. Với trang giấy cong, boundary không nhất thiết là một tứ giác; do đó, không nên mặc định bốn đường thẳng mô tả đầy đủ biên của mọi tài liệu. Việc xác định document region và việc ước lượng các corner đại diện cần được xem là hai bước có liên hệ nhưng không đồng nhất.

### 4.3. Robust feature extraction

Contour filtering hiện tại loại bỏ vùng dựa trên một số ngưỡng hình học. Greedy span grouping tiếp tục nối contour dựa trên distance, overlap và angular agreement. Nếu một contour bị bỏ sót hoặc nối sai, keypoint của nó sẽ không cung cấp thông tin hình học đúng cho optimization.

Có thể nghiên cứu các ngưỡng phụ thuộc text scale, đánh giá độ tin cậy của từng contour, kiểm tra tính liên tục của một span và loại các liên kết bất thường trước khi sampling. Thay vì chỉ nới rộng `EDGE_MAX_ANGLE`, một phương pháp grouping tốt hơn có thể tận dụng xu hướng cong của nhiều đoạn liên tiếp để tránh nối nhầm hai dòng.

Với tài liệu ít chữ, có thể bổ sung thông tin từ document boundary, đường kẻ bảng hoặc cấu trúc hình ảnh có hình học phù hợp. Mỗi loại feature cần có cách kiểm tra riêng để tránh đưa thêm outlier vào bài toán fitting.

### 4.4. Robust geometric optimization

Squared reprojection error làm cho những keypoint có residual lớn đóng góp nhiều vào objective. Nếu một text span bị nhóm sai, optimization có thể cố gắng điều chỉnh toàn bộ camera pose và cubic surface để giải thích một quan sát không đáng tin cậy.

Có thể thử confidence weighting, outlier rejection hoặc robust loss như Huber loss. Confidence có thể dựa trên độ dài span, tính liên tục hoặc mức nhất quán với các span khác. Ngoài reprojection error, có thể xem xét geometric constraints để hạn chế các mapping bất hợp lý. Các ràng buộc cần được thiết kế và kiểm tra cẩn thận vì chúng có thể làm mất khả năng fitting các biến dạng hợp lệ.

Một vấn đề khác là bài toán Powell có nhiều biến hơn khi số lượng spans và keypoint tăng, nên thường tốn nhiều thời gian hơn. Cần phân biệt cải tiến objective với cải tiến solver: thay đổi solver có thể giảm runtime nhưng không nhất thiết giải quyết hạn chế của mô hình. Việc so sánh nên giữ nguyên dữ liệu quan sát và objective khi chỉ nghiên cứu solver.

### 4.5. Surface model extension

Giả định $z=f(x)$ mô tả những bề mặt có cùng tiết diện dọc theo trục $y$. Các dạng nhăn, xoắn hoặc độ cong thay đổi ở nhiều vùng trên giấy không nằm hoàn toàn trong họ bề mặt này. Kể cả khi keypoint được phát hiện đúng, mô hình vẫn có thể để lại residual distortion.

Một hướng mở rộng là bivariate surface $z=f(x,y)$ hoặc mesh-based representation. Mô hình linh hoạt hơn cần nhiều tham số và thông tin hình học hơn. Chỉ ràng buộc các điểm thuộc cùng một dòng chữ có chung tọa độ $y$ có thể không đủ để xác định duy nhất một bề mặt phức tạp. Cần bổ sung thông tin theo chiều dọc, boundary constraints hoặc smoothness regularization.

Phương pháp reconstruct mesh bằng các local parallelogram constraints trong nghiên cứu của Tian và Narasimhan [3] là một tài liệu tham khảo cho hướng này. Việc kết hợp các ý tưởng của paper với Page Dewarp sẽ tạo thành một phương pháp mới, cần được thiết kế và đánh giá riêng.

### 4.6. Improved image reconstruction

Ngay cả khi cubic surface đã mô tả đúng độ cong, việc lấy mẫu đều theo $x$ không đồng nghĩa với lấy mẫu đều theo chiều dài thực của bề mặt. Tại những vùng có độ dốc lớn, khoảng cách dọc theo trang giấy lớn hơn khoảng cách theo trục $x$. Đây là nguyên nhân có thể khiến ký tự còn bị nén theo chiều ngang sau khi các dòng chữ đã thẳng.

![Khoảng cách ngang và chiều dài cung](assets/page_dewarp/arc_length.svg)

*Hình 12. Các khoảng chia đều theo $x$ ứng với những khoảng chiều dài cung khác nhau trên tiết diện cong.*

Với tiết diện $z=f(x)$, arc length từ đầu trang đến vị trí $x$ là:

$$
s(x)=\int_0^x\sqrt{1+[f'(t)]^2}\,dt.
$$

Trong cubic model, có thể tính gần đúng $s(x)$ bằng numerical integration, sau đó lấy mẫu đều theo $s$ và tìm ngược vị trí $x$ tương ứng. Output width cũng cần được xác định theo miền arc length mới. Các bước projection và remapping vẫn có thể được giữ nguyên. Đây là hướng cải tiến tương đối độc lập với feature extraction, nhằm khôi phục tỷ lệ hình học chứ không chỉ làm thẳng text spans.

Trước khi mở rộng surface model, nhóm có thể ưu tiên nghiên cứu adaptive preprocessing, text-scale-aware morphology và document localization vì chúng trực tiếp ảnh hưởng đến dữ liệu đầu vào của geometry estimation. Robust fitting và arc-length-aware reconstruction có thể được đánh giá riêng để xác định giới hạn của cubic model hiện tại. Thứ tự này là đề xuất triển khai; quyết định cuối cùng cần dựa trên failure analysis và các controlled experiments sau khi baseline hoàn tất.

## Tài liệu tham khảo và source code

1. Matt Zucker (2016). [Page dewarping](https://mzucker.github.io/2016/08/15/page-dewarping.html). Mô tả ý tưởng mô hình cubic sheet, camera projection, optimization và hạn chế về tỷ lệ hình học.
2. lmmx và các contributors. [lmmx/page-dewarp](https://github.com/lmmx/page-dewarp), [documentation](https://page-dewarp.vercel.app/). Phần mô tả implementation trong tài liệu được đối chiếu với package source trong `page_dewarp.zip` do nhóm cung cấp, thay vì suy diễn từ README. ZIP không kèm Git metadata; commit cụ thể của source cần được xác nhận từ `external/page-dewarp/UPSTREAM.json` trong project nếu dùng cho báo cáo tái lập thực nghiệm.
3. Yuandong Tian, Srinivasa G. Narasimhan (2011). *Rectification and 3D Reconstruction of Curved Document Images*. Tham khảo cho text-scale estimation và 3D mesh reconstruction; không phải nguồn implementation trực tiếp của Page Dewarp.
4. Slide môn Image Processing and Computer Vision: Chapter 2 (Point Processing and Filtering), Chapter 3 (Derivative), Chapter 4 (Warping and Morphing), Chapters 6 và 7 (Morphological Image Processing), Chapter 8 (Features Detector).

Các module upstream được giải thích ở trên nằm trong [`external/page-dewarp/src/page_dewarp/`](../external/page-dewarp/src/page_dewarp/). Các file tích hợp của nhóm nằm trong [`models/classical/`](../models/classical/) và cấu hình tại [`configs/models/page_dewarp.yaml`](../configs/models/page_dewarp.yaml).
