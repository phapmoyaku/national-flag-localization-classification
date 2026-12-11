# Giải thích tường tận code nhận diện quốc kỳ ASEAN

> **Cập nhật bố cục:** Các công thức đặc trưng, tăng cường, fit SVM, chọn cấu hình và benchmark đã được đưa trực tiếp vào notebook31cell. Những đoạn đối chiếu nhắc tên script bên dưới được giữ làm giải thích nguồn thuật toán; bản chạy hiện tại nằm ở các cell, không gọi các script đó. Các tham số và số liệu giữ nguyên.

Tài liệu dành cho người muốn hiểu và giải thích được từng bước của [notebook chính](hog_hsv_svm/flag_recognition.ipynb), các file xử lý và ứng dụng. Nội dung đối chiếu trực tiếp với cấu trúc bản chốt: `models/flag_classifier.joblib` và `models/flag_localizer.joblib`.

Đọc tài liệu này để trả lời **code nhận gì, làm gì, trả gì, tại sao phải làm như vậy và kết quả có giới hạn gì**. [Hướng dẫn báo cáo](HUONG_DAN_BAO_CAO_HOG_HSV_SVM.md) đi theo hướng trình bày đề tài, viết báo cáo và trả lời câu hỏi của giảng viên. Hai tài liệu bổ sung cho nhau.

## Mục lục

1. [Luồng đọc và bức tranh toàn hệ thống](#code-overview)
2. [Dữ liệu, ảnh, nhãn và bounding box](#code-data)
3. [Tiền xử lý và quy ước mảng](#code-image)
4. [HOG từ gradient đến vector](#code-hog)
5. [HSV từ histogram đến bố cục không gian](#code-hsv)
6. [Ghép và chuẩn hóa đặc trưng](#code-transform)
7. [SVM phân loại quốc gia và hai góc nhìn](#code-classifier)
8. [Huấn luyện và tăng cường dữ liệu](#code-training)
9. [Tạo ứng viên và chấm thô](#code-proposals)
10. [PCA, SVM cờ/nền và xếp hạng](#code-localizer)
11. [Mở biên và thu gọn nền](#code-boundary)
12. [Đánh giá, lựa chọn và giới hạn số liệu](#code-evaluation)
13. [Giải thích đủ 31 cell code](#code-cells)
14. [Giải thích từng hàm theo file](#code-functions)
15. [Luồng ứng dụng và nhánh ResNet](#code-app)
16. [Cache, model, hash, runner và tái lập](#code-reproduce)
17. [Ví dụ tính tay và câu hỏi dễ nhầm](#code-examples)
18. [Từ điển biến, thuật ngữ và lỗi thường gặp](#code-glossary)
19. [Mã nguồn đầy đủ để đối chiếu](#code-source)

<a id="code-overview"></a>
## 1. Luồng đọc và bức tranh toàn hệ thống

### 1.1. Hai bài toán nối tiếp nhau

**Phân loại** trả lời “vùng ảnh này là quốc kỳ nước nào?”. Đầu vào phù hợp là crop đã chứa phần lớn lá cờ. Đầu ra là một trong 11 lớp đã học.

**Định vị** trả lời “lá cờ nằm ở đâu trong ảnh?”. Đầu vào là ảnh có nền, đầu ra là một bounding box và trạng thái có chấp nhận vùng đó là cờ hay không. Chỉ khi vùng được chấp nhận, ứng dụng mới gọi classifier quốc gia.

```mermaid
flowchart TD
    A[Ảnh đầu vào] --> B{Chế độ nhập}
    B -->|Ảnh đã cắt sát cờ| H[Đặc trưng hai góc nhìn]
    B -->|Ảnh có nền| C[Tạo vùng ứng viên]
    C --> D[HOG và HSV của từng vùng]
    D --> E[Biến đổi đặc trưng và PCA]
    E --> F[SVM cờ hoặc nền, xếp hạng, kiểm tra biên]
    F --> G{Có vùng được chấp nhận?}
    G -->|Có| H
    G -->|Không| N[Không ép dự đoán quốc gia]
    H --> I[SVM quốc gia và chọn nhánh điểm số]
    I --> J[Nhãn, khung, crop, bảng điểm và thông tin cờ]
```

Chỉ nhìn một phép `pipeline.predict` sẽ không thấy toàn bộ công việc: trước nó đã có đọc ảnh, tạo crop, trích đặc trưng, chuẩn hóa và có thể định vị. Một ảnh được dự đoán đúng quốc gia nhưng khung sai vẫn có thể là kết quả toàn cảnh sai.

### 1.2. Hệ thống thực sự học những gì?

HOG, histogram, ngưỡng HSV, sinh cửa sổ, các điều kiện hình học là phép xử lý được lập trình. Các trọng số SVM, thống kê StandardScaler, trục PCA và các bộ hồi quy chất lượng là thành phần được học. Không gọi toàn bộ hệ thống là “chỉ dùng ngưỡng màu”; màu chỉ giúp sinh ứng viên, còn ứng viên phải qua mô hình đã học.

Ngược lại, không nói HOG/HSV “tự học đặc trưng” như mạng CNN. Đây là đặc trưng thủ công, còn thuật toán học quyết định từ vector đó.

### 1.3. Bản đồ file

| Nguồn | Vai trò chính | Khi nào dùng? |
| --- | --- | --- |
| [features.py](hog_hsv_svm/features.py) | HOG/HSV, batch, IoU, cửa sổ, điểm thô, mở biên | Trích đặc trưng và định vị |
| [localization.py](hog_hsv_svm/localization.py) | Ghép mảng cùng màu, định vị cuối, thu gọn nền | Ảnh có nền |
| [country_lighting.py](hog_hsv_svm/country_lighting.py) | GrabCut, gamma, bộ so sánh hai góc nhìn nền | Tăng cường và thí nghiệm tiền xử lý |
| [country_portrait_features.py](hog_hsv_svm/country_portrait_features.py) | Chuẩn hóa ảnh dựng dọc và tạo vector hai góc nhìn | Classifier chốt |
| [country_classifier.py](hog_hsv_svm/country_classifier.py) | Kết hợp SVM gốc và SVM bổ sung bằng điều kiện margin | Classifier chốt |
| [workflow.py](hog_hsv_svm/workflow.py) | Chọn đường dẫn ZIP, hash, xác thực tài nguyên, cắt ảnh | Notebook và script |
| [train_country.py](hog_hsv_svm/flag_recognition.ipynb) | Tạo mẫu bổ sung, gọi fit LinearSVC nếu chưa có model | Huấn luyện nhánh bổ sung |
| [evaluate_country.py](hog_hsv_svm/flag_recognition.ipynb) | Tạo cache validation và bộ phát triển, xét tiền xử lý | Đánh giá phát triển |
| [select_country.py](hog_hsv_svm/flag_recognition.ipynb) | Chọn model và cổng chuyển nhánh bằng validation | Xuất classifier ứng viên |
| [benchmark_country.py](hog_hsv_svm/flag_recognition.ipynb) | Khóa cấu hình rồi chấm benchmark test | Khi chủ động bật test |
| [run_training_notebook.py](hog_hsv_svm/flag_recognition.ipynb) | Chạy các cell và nhúng chữ/PNG vào notebook | Chạy bằng dòng lệnh |
| [app.py](app.py) | Nạp model, chuẩn bị ảnh, suy luận và giao diện | Minh họa cho người dùng |

### 1.4. Lộ trình học

Nếu chưa học xử lý ảnh: đọc mục 2–5, tự tính số chiều HOG/HSV, rồi đọc mục 6–8. Khi đã hiểu classifier, đọc mục 9–11 để biết vì sao ảnh có nền khó hơn. Sau đó đối chiếu 31 cell ở mục 13. Mục 14 là tra cứu từng hàm; mục 19 có nguyên mã hiện tại để tìm ngay phép tính đang được giải thích.

<a id="code-data"></a>
## 2. Dữ liệu, ảnh, nhãn và bounding box

### 2.1. Một dòng annotation nghĩa là gì?

ZIP có ba thư mục `train`, `valid`, `test`. Mỗi thư mục chứa ảnh và `_annotations.csv`. CSV có các trường `filename`, `width`, `height`, `class`, `xmin`, `ymin`, `xmax`, `ymax`.

Ví dụ một dòng nói ảnh có kích thước 512 × 512, lớp Malaysia, khung `[136,136,376,376]`: góc trên trái là (136,136), góc dưới phải là (376,376). Chiều rộng và chiều cao vùng cắt đều bằng 240 pixel. Không diễn giải hai số cuối thành chiều rộng/chiều cao; chúng là tọa độ.

### 2.2. Ảnh và annotation không phải cùng một đơn vị

| Split | Số ảnh khác nhau | Số annotation | Ý nghĩa |
| --- | ---: | ---: | --- |
| Train | 1.607 | 1.612 | Có ảnh chứa nhiều annotation |
| Validation | 200 | 200 | Bộ hiện tại có một annotation trên mỗi ảnh |
| Test | 201 | 202 | Có ảnh có nhiều vùng cờ được gán nhãn |

Danh sách `splits['train']` dài 1.612, không phải 1.607. Mỗi phần tử mô tả một annotation. `len({r['file'] for r in rows})` mới đếm số ảnh khác nhau. Gộp annotation theo ảnh khi chấm định vị giúp không bỏ sót nhãn thứ hai trên cùng ảnh.

### 2.3. Đọc trực tiếp từ ZIP

`zipfile.ZipFile(DATA)` mở container; `archive.read('train/...jpg')` lấy bytes; `np.frombuffer(..., np.uint8)` tạo mảng byte; `cv2.imdecode(..., cv2.IMREAD_COLOR)` giải mã thành mảng BGR. Đường dẫn ảnh trong ZIP dùng dấu `/`, độc lập dấu phân cách thư mục của Windows.

`csv.DictReader` biến mỗi dòng thành dictionary. `decode('utf-8-sig')` đọc được CSV UTF-8 có hoặc không có BOM; nếu bỏ BOM sai cách, tên cột đầu tiên có thể mang ký tự lạ. Nhãn được chuyển qua bảng `names` theo chữ thường để thống nhất cách viết lớp.

Các tọa độ đi qua `int(float(...))` vì CSV có thể lưu `136.0` dưới dạng chuỗi. Việc này không phải chuẩn hóa tọa độ về [0,1]. `size=[width,height]` giữ thông tin kích thước ảnh để tính phần diện tích lá cờ.

### 2.4. Tách train/validation/test

Train dùng học trọng số. Validation dùng so sánh C, điều kiện đổi nhánh và tham số xếp hạng. Test chỉ dùng sau khi cấu hình đã khóa. Nếu xem test rồi sửa ngưỡng để tốt hơn trên chính test, test không còn là đánh giá độc lập của quyết định trước đó.

Notebook đối chiếu phần tên ảnh trước `.rf.` giữa các split. Đây là kiểm tra trùng **tên gốc**, không phải chứng minh toàn diện rằng ảnh trùng nội dung hoặc cùng cảnh đã bị loại hết. Muốn kiểm tra mạnh hơn cần hash ảnh, perceptual hash và/hoặc rà soát theo cảnh/nguồn chụp. Tài liệu không mặc định có những kiểm tra chưa được code thực hiện.

### 2.5. Tại sao kiểm tra hash dataset?

Cache và model nền đã được học từ một ZIP xác định. `validate_inputs` so hash ZIP với provenance và kiểm tra hash các model nền. Dùng ảnh mới nhưng giữ cache cũ có thể cho kết quả sai mà không có lỗi kích thước mảng; vì vậy cần chặn sớm.

Hash ZIP gắn với **bytes container**, không chỉ ảnh. Cùng các ảnh nhưng nén lại ZIP cũng có thể đổi hash. Đây là giới hạn của cách kiểm tra hiện tại. Hàm không tự chuyển thư mục dataset đã giải nén thành ZIP và không tự chứng minh hai ZIP khác hash có nội dung tương đương.

<a id="code-image"></a>
## 3. Tiền xử lý và quy ước mảng

### 3.1. BGR, RGB và HSV

OpenCV đọc ảnh màu theo BGR. PIL và Matplotlib thường hiển thị RGB. Trước `imshow`, notebook gọi `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)`. Nếu thiếu bước này, đỏ và xanh dương đổi chỗ, làm ảnh cờ nhìn sai dù dữ liệu số trong pipeline chưa chắc sai.

HSV tách hue (sắc màu), saturation (độ bão hòa) và value (độ sáng). Ở ảnh OpenCV 8 bit đang dùng, H thuộc 0–179, S và V thuộc 0–255. Đây không phải miền H 0–360 của mọi cách diễn giải màu khác.

### 3.2. Thứ tự kích thước

`cv2.resize(image, (128,96))` nhận `(width,height)`. Mảng kết quả có shape `(96,128,3)` vì NumPy dùng hàng trước, cột sau. `image[y1:y2,x1:x2]` là cắt theo y rồi x. Nhiều lỗi bounding box đến từ việc đảo hai quy ước này.

`INTER_AREA` dùng trong các phép resize của đặc trưng nhằm cho kết quả ổn định khi thu nhỏ. Trong một số bước chuẩn hóa crop dựng dọc, code còn phóng ảnh nhỏ lên cùng kích thước chuẩn; không nên diễn giải mọi lời gọi `INTER_AREA` là chỉ làm ảnh nhỏ đi.

### 3.3. Ba kích thước phục vụ ba nhiệm vụ

| Kích thước | Nơi dùng | Lý do |
| --- | --- | --- |
| 128 × 96 | Vector HOG/HSV chi tiết | Đầu vào thống nhất của classifier và verifier chi tiết |
| 64 × 48 | Đặc trưng chấm cửa sổ thô | Rẻ hơn khi có hàng nghìn ứng viên |
| Cạnh dài tối đa 480 | Ảnh làm việc cho sinh cửa sổ và màu | Giảm chi phí định vị, sau đó đổi tọa độ về ảnh gốc |
| Cạnh dài chuẩn 576 | Góc nhìn crop dựng dọc | Giữ hình học GrabCut tương đối nhất quán giữa các độ phân giải |

Ảnh gốc không bị thay bằng ảnh 128 × 96 để vẽ kết quả cuối. Khung được trả trong hệ tọa độ ảnh đầu vào. Tỉ lệ `scale=(width_original/width_small,height_original/height_small)` dùng đổi qua lại giữa hai hệ.

### 3.4. Ảnh minh họa được chọn như thế nào?

Notebook chọn annotation train đầu tiên có diện tích khung chiếm 5–35% ảnh và còn khoảng cách hơn 8 pixel tới các mép. Quy tắc này chọn ảnh có nền rõ, không chọn theo model có dự đoán đúng hay không. Bộ hiện tại chọn ảnh Malaysia, khung thật `[136,136,376,376]`.

Đây là cách chọn ví dụ trực quan, không phải lấy mẫu đánh giá đại diện. Ảnh train giúp giảng viên thấy crop khác ảnh gốc; không dùng một ảnh này để chứng minh accuracy.

![Ảnh có nền và crop theo annotation train](reports/figures/01_train_crop.png)

### 3.5. Vì sao trước đây có lỗi font?

Ký tự bị thay thành `?` ngay trong file là lỗi mã hóa lúc ghi văn bản, không chữa được chỉ bằng đổi font. File Markdown/notebook cần lưu UTF-8. Với biểu đồ, notebook đặt `font.family='DejaVu Sans'` và `axes.unicode_minus=False`, rồi xuất lại PNG. Output PNG cũ cần được tạo lại vì thay mã nguồn tiêu đề không tự sửa chữ đã raster hóa trong ảnh.

`bbox_inches='tight'` và padding giúp tiêu đề nhiều dòng không bị cắt. Đây là sửa hiển thị, không thay vector đặc trưng hay trọng số model.

<a id="code-hog"></a>
## 4. HOG: từ gradient đến vector mô tả hình dạng

### 4.1. Trực giác

HOG là Histogram of Oriented Gradients: đếm phân bố hướng biến thiên sáng trong các vùng nhỏ. Một dải ngang tạo biên gần ngang, một ngôi sao hoặc biểu tượng tạo nhiều hướng cạnh. HOG mô tả dạng và vị trí tương đối của những cạnh đó thay vì lưu nguyên pixel màu.

HOG không nhận ra “ngôi sao Việt Nam” bằng tên gọi. Nó tạo vector số; SVM học mối quan hệ giữa vector và nhãn qua train. Đổi vị trí, xoay, nếp gấp hoặc che khuất có thể làm vector thay đổi.

### 4.2. Các phép toán chính

Với ảnh xám I, gradient gần đúng dùng chênh lệch hai pixel:

$$G_x(y,x)=I(y,x+1)-I(y,x-1),\quad G_y(y,x)=I(y+1,x)-I(y-1,x).$$

Biên độ và hướng:

$$m=\sqrt{G_x^2+G_y^2},\quad \theta=\operatorname{atan2}(G_y,G_x).$$

Trong cấu hình unsigned 9 hướng, trục hướng phủ khoảng 0–180°. Các gradient được gom thành histogram trong từng cell. 9 hướng nghĩa là 9 bin hướng, không phải 9 loại cạnh được gán nhãn sẵn.

`transform_sqrt=True` áp dụng biến đổi căn bậc hai cường độ trước tính gradient, làm dịu một phần thay đổi độ sáng. Nó khác phép căn histogram màu ở HSV enhanced; hai phép toán nằm trên hai đối tượng khác nhau.

### 4.3. Cell và block

Cell là vùng gom hướng. Block trong cấu hình này gồm 2 × 2 cell. Chuẩn hóa trên block làm HOG bớt phụ thuộc độ tương phản cục bộ. Block trượt từng cell nên các block chồng lấn; nếu tính số chiều bằng cách chia ảnh thành các block rời nhau sẽ sai.

Với vector block v và epsilon nhỏ, L2-Hys thực hiện dạng:

$$u=\frac{v}{\sqrt{\sum_i v_i^2+\epsilon^2}},\quad \tilde u_i=\min(u_i,0.2),\quad z=\frac{\tilde u}{\sqrt{\sum_i\tilde u_i^2+\epsilon^2}}.$$

Chặn 0,2 giảm việc một hướng quá mạnh lấn át cả block. Đừng nhầm đây là ngưỡng xác suất hay ngưỡng quyết định SVM.

### 4.4. Tính 5.940 chiều HOG fine

Ảnh 128 × 96, cell 8 × 8 → 16 cột và 12 hàng cell. Block 2 × 2 trượt một cell → `(16−1)×(12−1)=15×11=165` block. Mỗi block có `2×2×9=36` số.

$$D_{fine}=15\times11\times36=5940.$$

### 4.5. Tính 1.260 chiều HOG coarse

cell 20 × 16 → 8 cột và 6 hàng cell. Có 7 × 5 block, mỗi block 36 số:

$$D_{coarse}=7\times5\times36=1260.$$

Hai mức cell nhìn cấu trúc ở hai độ chi tiết. Fine giữ cạnh nhỏ; coarse mô tả hình lớn hơn. “Coarse HOG” trong vector 128 × 96 không đồng nghĩa với toàn bộ bộ chấm cửa sổ thô 64 × 48, dù tình cờ phần HOG của cửa sổ thô cũng có 1.260 chiều.

### 4.6. Hình HOG trong notebook cho biết gì?

`extract_hog(..., visualize=True)` trả `(vector, hog_image)`. Hình gradient giúp thấy hướng cạnh, không phải ảnh mà SVM trực tiếp “nhìn” như người. SVM nhận vector đã ghép và biến đổi; không train từ PNG minh họa HOG.

![Crop train và ảnh gradient HOG fine](reports/figures/02_hog.png)

### 4.7. Vì sao cần bản batch?

Một ảnh có nhiều cửa sổ. Gọi resize, HOG và histogram riêng từng vùng tạo nhiều overhead. `_batch_candidate_features` xếp nhiều crop thành tensor, tính gradient/HOG và histogram theo lô nhưng giữ cùng thứ tự chiều với bản scalar.

`candidate_features` chỉ dùng nhánh tối ưu khi có ít nhất 8 box và cấu hình đúng mẫu hỗ trợ; nếu cấu hình khác hoặc ít box, nó quay lại hàm scalar. Thay `hue_min_s`, số bin hoặc cấu hình HOG không được phép vẫn đi qua batch cứng mặc định. Các kiểm thử đối chiếu hai đường tính, không chỉ so thời gian.

<a id="code-hsv"></a>
## 5. HSV: từ histogram màu đến bố cục không gian

### 5.1. Một histogram là gì?

Histogram chia miền giá trị thành bin rồi đếm số pixel rơi vào mỗi bin. Với hue 18 bin trên 0–180, mỗi bin rộng 10 đơn vị OpenCV. S và V có 16 bin trên 0–256, rộng 16 đơn vị.

Sau đếm, mỗi histogram được chuẩn hóa:

$$p_i=\frac{h_i}{\max(\sum_j h_j,1)}.$$

Một crop lớn và crop nhỏ có phân bố màu giống nhau sẽ có histogram chuẩn hóa gần nhau. `max(...,1)` tránh chia 0 khi histogram Hue có mask không giữ pixel nào.

### 5.2. Histogram toàn ảnh chưa biết màu nằm ở đâu

Hai lá cờ có cùng lượng đỏ, trắng, xanh nhưng sắp xếp khác nhau có thể có histogram toàn ảnh giống nhau. Vì vậy dùng spatial pyramid: chia ảnh theo lưới 1 × 1, 2 × 2 và 4 × 4, tính histogram ở từng vùng rồi ghép theo thứ tự cố định.

Số vùng:

$$N=1^2+2^2+4^2=21.$$

Mỗi vùng có `18+16+16=50` số. Tổng HSV baseline:

$$D_{HSV,baseline}=21\times50=1050.$$

Hàm `extract_hsv` trong notebook chỉ tính **50 chiều toàn crop để minh họa**. Không nói model chỉ dùng 50 chiều HSV; hàm khai triển dùng cho model có nhiều vùng và histogram bổ sung.

### 5.3. HSV enhanced có 3.738 chiều

Mỗi vùng có 5 histogram: H 18 bin, S 16 bin, V 16 bin, H–S 8 × 8=64 bin, S–V 8 × 8=64 bin. Tổng mỗi vùng là `18+16+16+64+64=178`.

$$D_{HSV,enhanced}=21\times178=3738.$$

Histogram H–S lưu đồng xuất hiện giữa hue và độ bão hòa, S–V lưu đồng xuất hiện giữa độ bão hòa và độ sáng. Hai histogram một chiều riêng biệt không giữ đủ quan hệ “màu nào xuất hiện với độ bão hòa nào”.

### 5.4. Mask Hue

Hue ở vùng gần xám hoặc rất tối có thể kém ổn định. Enhanced HSV chỉ dùng pixel `S ≥ 30` và `V ≥ 32` để tính histogram H. S, V và các histogram 2D vẫn dùng các pixel trong vùng theo code. Không diễn giải mask này thành xóa mọi vùng trắng khỏi toàn bộ đặc trưng: vùng trắng vẫn góp vào S, V, H–S và S–V.

Ngưỡng 30/32 này khác các ngưỡng S/V dùng **sinh ứng viên màu** như 60/40. Một nhóm phục vụ tính đặc trưng của crop, nhóm còn lại phục vụ tìm vùng trên ảnh.

### 5.5. Căn histogram và chia theo lưới

Mỗi histogram enhanced được chuẩn hóa L1, lấy căn rồi chia `grid`:

$$q_i=\frac{\sqrt{p_i}}{g}.$$

Nếu p đã có tổng 1, vector căn có bình phương norm bằng 1. Một mức lưới g×g có g² vùng; chia mỗi vùng cho g giúp năng lượng tổng của cả mức không tăng đơn thuần vì có nhiều vùng hơn. Đây là lý do chia cho g, không chia cho g².

HSV baseline trong `extract_spatial_hsv` chỉ L1 từng histogram, không áp đúng bước chia g và căn như enhanced. Cần tách hai công thức khi giải thích.

### 5.6. Màu đỏ và tính vòng của Hue

Hue có tính vòng. Một giá trị gần 0 và một giá trị gần 179 có thể cùng nhóm đỏ, không phải hai màu cách xa nhất. Các mask màu dùng khoảng cách `min(abs(H−center),180−abs(H−center))`. Công thức này tránh sai ở mép vòng Hue.

Tạo ứng viên có một mask đỏ riêng trong bước cửa sổ nền, đồng thời cũng có mask màu rộng và quét nhiều tâm Hue. Vì vậy không nói bộ định vị chỉ biết tìm cờ đỏ.

![Histogram toàn crop dùng để minh họa Hue, Saturation và Value](reports/figures/03_hsv.png)

<a id="code-transform"></a>
## 6. Ghép và biến đổi đặc trưng: 11.988, 10.938 và 23.976 khác nhau thế nào?

### 6.1. Layout vector thô

| Khoảng chỉ số Python | Thành phần | Số chiều |
| --- | --- | ---: |
| `[0:5940]` | HOG fine | 5.940 |
| `[5940:6990]` | HSV baseline | 1.050 |
| `[6990:8250]` | HOG coarse | 1.260 |
| `[8250:11988]` | HSV enhanced | 3.738 |
| Toàn bộ | Một góc nhìn thô | **11.988** |

`np.concatenate` nối các nhóm theo đúng thứ tự này và đổi sang `float32`. Đổi thứ tự nhưng vẫn giữ cùng tổng số chiều sẽ không nhất thiết gây lỗi shape, nhưng trọng số model sẽ nhân nhầm đặc trưng.

### 6.2. Pipeline đã chọn không dùng mọi nhóm của vector thô

Model nền hiện có `ColumnTransformer` chọn HOG fine, HOG coarse và **HSV enhanced**; bỏ slice HSV baseline. Kích thước sau chọn là:

$$5940+1260+3738=10938.$$

Vì vậy code tạo mảng `z` shape `(9672,10938)` là phù hợp, không mâu thuẫn với hàm trích xuất trả 11.988 số. HSV baseline vẫn tồn tại trong vector chung để tương thích layout và các cấu hình/thí nghiệm khác.

### 6.3. StandardScaler và Normalizer không làm cùng việc

StandardScaler tính thống kê theo **từng cột đặc trưng trên train**:

$$z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}.$$

Normalizer chuẩn hóa theo **từng hàng mẫu**:

$$\hat z_i=\frac{z_i}{\max(\|z_i\|_2,\epsilon)}.$$

Trong pipeline đang lưu, hai nhóm HOG đi qua StandardScaler rồi Normalizer. HSV enhanced đi qua Normalizer. Các hệ số nhóm là `sqrt(0.5)` cho mỗi nhóm HOG và `2.0` cho HSV. Hệ số không biến thành xác suất; nó thay đóng góp tương đối vào phép phân loại và khoảng cách đặc trưng.

Không fit lại StandardScaler hay PCA trên validation/test. `pre.transform` dùng thống kê đã học; `pre.fit_transform` trên validation sẽ đổi không gian đầu vào và làm rò rỉ thông tin.

### 6.4. Vì sao classifier nhận 23.976 số?

`country_portrait_features.features` tạo hai vector thô mỗi vector 11.988 số, rồi ghép `[original,normalized]`. Tổng là 23.976. Wrapper classifier tách đúng nửa đầu/nửa sau và chuyển từng nửa vào pipeline tương ứng. Nó không có một StandardScaler được fit trực tiếp trên 23.976 cột rồi bỏ qua cấu trúc hai nhánh.

Với crop không cần xử lý dựng dọc hoặc xử lý không hợp lệ, hai nửa được lặp giống nhau. Khi đó `changed=False`, classifier chốt giữ nhánh gốc. Hai góc nhìn không có nghĩa mọi ảnh phải bị chỉnh sáng.

### 6.5. Khi nào dùng số chiều nào?

| Đối tượng | Shape thường gặp | Vai trò |
| --- | --- | --- |
| Crop RGB/BGR | `(h,w,3)` | Ảnh pixel |
| Feature một crop | `(11988,)` | Vector thô chi tiết |
| Batch vùng ứng viên | `(K,11988)` | Định vị chi tiết và classifier nền |
| Feature qua preprocessor | `(K,10938)` | Đầu vào LinearSVC / đầu vào PCA |
| Feature hai góc nhìn | `(N,23976)` | Wrapper classifier cuối |
| Embedding PCA | `(K,128)` | Verifier RBF và bộ chất lượng khung |
| Feature cửa sổ thô | `(K,1430)` | Sàng lọc rẻ trước bước chi tiết |

<a id="code-classifier"></a>
## 7. SVM phân loại quốc gia và điều kiện chọn góc nhìn

### 7.1. SVM tuyến tính tính một điểm cho mỗi lớp

Với đặc trưng đã biến đổi z, một bộ phân loại tuyến tính có dạng `f_k(z)=w_kᵀz+b_k`. Dự đoán lấy lớp có điểm lớn nhất. Bài toán 11 lớp trong LinearSVC được giải theo cơ chế nhiều bộ quyết định; không có quy tắc trong code “thấy màu đỏ và sao vàng thì trả Vietnam”.

Để hiểu C, có thể nhìn dạng mục tiêu L2/squared-hinge của bài toán nhị phân:

$$\min_{w,b}\frac12\|w\|^2+C\sum_i\max(0,1-y_i(w^Tz_i+b))^2.$$

Đây là diễn giải mục tiêu nền tảng, không phải nói script tự tối ưu biểu thức bằng vòng lặp Python. Solver trong scikit-learn thực hiện fit. `class_weight='balanced'` thay đổi trọng số lớp theo tần suất, không tạo thêm ảnh của lớp hiếm.

C lớn hơn thường đặt trọng số lớn hơn cho phạt sai lệch/margin trên train, nhưng không bảo đảm tốt hơn trên ảnh mới. Trong nhánh bổ sung đã chọn, C=0,05; pipeline nền dùng C=0,1.

### 7.2. `AdaptedLightingSVM` làm gì?

Đầu vào X phải có shape `(N,23976)`. Nhánh `base` chấm nửa đầu; nhánh `enhanced` chấm nửa sau. Hai nhánh phải có cùng thứ tự `classes_`; nếu không, cùng cột điểm có thể chỉ hai quốc gia khác nhau nên constructor chủ động báo lỗi.

Gọi `a=max(scores_original)`, `b=max(scores_normalized)`. Nhánh bổ sung được dùng khi đồng thời:

1. Hai nửa đặc trưng thực sự khác nhau (`changed=True`).
2. `a < max_base_margin`.
3. `b >= a + min_gain`.

Cấu hình đã chọn là `max_base_margin=0.25`, `min_gain=0.2`. Điều kiện dùng `max` điểm của mỗi nhánh, không phải khoảng cách top-1 trừ top-2. `margin_gap` trên giao diện là đại lượng khác, chỉ để giúp quan sát mức sát điểm của hai lớp đầu.

Khi điều kiện thỏa, code lấy **toàn bộ vector điểm của nhánh bổ sung**, không cộng điểm hai nhánh, không lấy trung bình xác suất và không sửa riêng một tên quốc gia.

### 7.3. Ví dụ cổng chọn nhánh

| a gốc | b bổ sung | Hai nửa khác nhau? | Kết luận |
| ---: | ---: | --- | --- |
| 0,10 | 0,35 | Có | Dùng bổ sung: gốc < 0,25 và tăng ≥ 0,20 |
| 0,30 | 0,90 | Có | Giữ gốc vì điều kiện điểm gốc không thỏa |
| 0,10 | 0,25 | Có | Giữ gốc vì tăng chỉ 0,15 |
| 0,10 | 0,35 | Không | Giữ gốc vì ảnh không tạo góc nhìn khác |

Không kết luận “0,35 nghĩa là đúng 35%”. SVM margin phụ thuộc model, chuẩn hóa và bài toán.

### 7.4. GrabCut, gamma và ảnh dựng dọc

`foreground_gamma` chỉ xử lý crop có tỉ lệ chiều cao/rộng ít nhất 1,5 và cạnh nhỏ ít nhất 12. Nó khởi tạo GrabCut bằng hình chữ nhật lùi vào mép, chạy 5 vòng với seed OpenCV 42. Mask giữ pixel foreground hoặc probable foreground. Nếu phần giữ ≤ 10% hoặc ≥ 98%, hàm trả ảnh cũ để tránh biến đổi thiếu cơ sở.

Gamma dùng `I'=255×(I/255)^0.7`. Với I/255 nằm giữa 0 và 1, mũ nhỏ hơn 1 làm sáng vùng tối. Ví dụ 0,25^0,7 ≈ 0,379. Pixel ngoài tiền cảnh được thay bằng màu trung vị của vùng giữ, nhằm giảm góc nền trong crop.

Trong đường suy luận chốt, `country_portrait_features` đưa crop dựng dọc về cạnh dài 576 trước bước này, gồm cả phóng ảnh nhỏ lên. Điều đó giữ tỉ lệ border/chi tiết của GrabCut nhất quán hơn giữa ảnh cùng nội dung ở nhiều độ phân giải. Ảnh ngang thường giữ nguyên hai góc nhìn.

`country_lighting.features` là đường hai góc nhìn trực tiếp phục vụ tiện ích/thí nghiệm; `country_portrait_features.features` mới là đường classifier trong ứng dụng khi config có `country_preprocessing`. Hai hàm tên `features` nằm ở hai file khác nhau, không mặc nhiên là cùng công thức resize.

<a id="code-training"></a>
## 8. Huấn luyện: từ annotation đến 9.672 mẫu

### 8.1. Đầu vào và tài nguyên nền

Script không bắt đầu từ một model hoàn toàn rỗng. Nó cần classifier nền, các nhãn `cache/baseline/train_country.npy` và đặc trưng `train_X.npy`. Những hàng nhãn khác chuỗi rỗng được chọn làm mẫu quốc gia: hiện là 4.836 hàng. Các cửa sổ nền phục vụ bài toán định vị không được mặc định gán thành một lớp quốc gia.

### 8.2. Mỗi annotation train tạo thêm ba mẫu

Sau cắt bounding box thật từ train, script tạo:

- Một mẫu qua `foreground_gamma` rồi trích đặc trưng.
- Hai mẫu biến đổi ánh sáng/phối cảnh và xoay, mỗi mẫu được trích cùng công thức HOG/HSV.

Với 1.612 annotation: `1612×3=4836` mẫu bổ sung. Ghép với 4.836 mẫu nền thành 9.672 mẫu train. Đây là số **mẫu đặc trưng**, không phải có 9.672 ảnh chụp độc lập.

### 8.3. Chi tiết biến đổi bổ sung

Crop được resize về 192 × 144 cho bước dựng hình học. Một RNG NumPy seed 582 lấy góc xoay theo bội 90°, gain kênh màu từ phân phối log-normal thông qua `exp(normal(0,0.18))`, gamma trong [0,65;1,5], và bốn điểm tứ giác trong các miền tọa độ đã định. Homography từ hình chữ nhật sang tứ giác tạo phối cảnh; nền phát sinh điền bằng màu trung vị của ảnh biến đổi.

Các phép này mô phỏng một số biến dạng, không tái tạo đầy đủ vật lý vải bay. Xoay và đổi phối cảnh không có nghĩa tạo ra cảnh nền thật mới độc lập. Toàn bộ nhãn vẫn lấy từ annotation train ban đầu.

### 8.4. Không fit lại preprocessor

`pre=base['pipeline'].named_steps['features']` lấy bộ biến đổi nền đã học. Script gọi `pre.transform` theo batch 256, ghi vào z với 10.938 cột. Việc giữ scaler có nghĩa nhánh bổ sung học trong một không gian đã cố định; không nói pipeline đã học lại toàn bộ scaler trên 9.672 mẫu.

`mmap_mode='r'` giúp đọc ma trận nền lớn từ đĩa mà không cần nạp toàn bộ ngay vào RAM. Tuy vậy z, feature bổ sung và các mảng trung gian vẫn tốn bộ nhớ. Chỉ riêng z float32 cần khoảng `9672×10938×4` byte, xấp xỉ 423 M B theo đơn vị thập phân.

### 8.5. Fit hai SVM

Tham số nhánh bổ sung: `C∈{0.05,0.1}`, `class_weight='balanced'`, `dual='auto'`, `tol=0.001`, `max_iter=6000`, `random_state=582`. Mỗi C xuất một pipeline gồm preprocessor đã giữ và LinearSVC vừa fit.

Nếu `country_C*.joblib` đã có, vòng lặp bỏ qua fit của model đó. Nếu `augmented_train.npz` đã có, phần tạo mẫu cũng được bỏ qua. Vì thế log `TRAIN completed` có thể là **chạy lại quy trình và dùng cache**, không chứng minh solver vừa fit lại từ đầu trong lần bấm Run All.

### 8.6. Seed không phải một con số duy nhất

| Seed | Nơi có ý nghĩa |
| ---: | --- |
| 582 | RNG tăng cường và SVM nhánh bổ sung |
| 42 | GrabCut, các model/PCA nền theo metadata |
| 314 | Biến khai báo trong notebook; không tự thay seed bên trong các estimator đã lưu |

Tái lập còn phụ thuộc version NumPy, OpenCV, scikit-learn, thứ tự dữ liệu, kiểu số và giới hạn luồng. Chỉ ghi seed không bảo đảm giống từng bit ở mọi môi trường.

<a id="code-proposals"></a>
## 9. Định vị giai đoạn thô: sinh cửa sổ và giảm số vùng phải xét

### 9.1. Tại sao không chỉ phân loại toàn ảnh?

Khi lá cờ chỉ chiếm 10% ảnh, bầu trời/cây/cột có thể chiếm phần lớn histogram và HOG. SVM quốc gia có thể phản ứng với nền. Định vị tìm crop tập trung hơn vào lá cờ trước khi phân loại; tuy vậy khung sai có thể làm classifier kém hơn, nên ứng dụng cho xem crop thực tế.

### 9.2. Cửa sổ nhiều kích thước và tỉ lệ

Ảnh được thu về cạnh dài tối đa 480. Các tỉ lệ diện tích trong `LOC_CONFIG['scales']` gồm 0,0015; 0,003; 0,006; 0,012; 0,025; 0,05; 0,10; 0,20; 0,40; 0,70. Tỉ lệ rộng/cao gồm 0,5; 0,75; 1; 1,5; 2; 3.

Với diện tích ảnh A, phần diện tích f và tỉ lệ r:

$$w_b\approx\sqrt{A f r},\quad h_b\approx\sqrt{A f/r}.$$

Cửa sổ quá nhỏ, lớn hơn ảnh hoặc không đạt cạnh tối thiểu được bỏ. Vị trí trượt có bước khoảng một phần ba kích thước cửa sổ, tối thiểu 3 pixel, và có thêm vị trí sát biên cuối.

### 9.3. Integral image và điểm rẻ

Mask màu dùng S>55, V>35; mask cạnh dùng Canny(60,150). Integral image cho phép tính tổng mask trong một cửa sổ bằng bốn phép truy cập, thay vì duyệt toàn bộ pixel mỗi lần.

Gọi c là phần pixel màu, e là phần pixel cạnh, điểm rẻ là `sqrt(c)×min(e/0.10,1)`. Điểm này chỉ giúp ưu tiên cửa sổ có thông tin. Mỗi dạng cửa sổ giữ tối đa khoảng 95 ứng viên, kết hợp hạng cao với một số vị trí lấy đều, tránh tất cả vùng dồn vào một phần ảnh.

### 9.4. Contour màu bổ sung

Code thêm contour từ mask đỏ và mask màu rộng qua các kernel đóng 3, 7, 13; mở rộng khung theo padding 0;0,15;0,35 và một số khung chiều dọc. Toàn ảnh cũng được thêm làm dự phòng. Danh sách loại trùng và giới hạn tối đa 6.500 cửa sổ theo cấu hình sinh thô.

Các hằng số như `n_trees` trong `LOC_CONFIG` không tự tạo cây khi suy luận. Model coarse được nạp từ joblib; thông số thực của estimator phải đọc trong bundle, không suy ra từ mọi trường cấu hình lịch sử còn tồn tại.

### 9.5. Đặc trưng thô 1.430 chiều

Mỗi vùng resize 64 × 48: HOG cell 8/block 2 có 1.260 chiều. Histogram HSV dùng các grid 1 và 2, tổng 5 vùng; mỗi vùng 18+8+8=34 số →170 chiều. HOG và màu được chuẩn hóa L2 riêng, màu nhân 2. Vector coarse là 1.430 chiều.

Đây là bộ đặc trưng rẻ để chấm số lượng lớn vùng. Nó khác vector chi tiết 11.988 chiều dùng ở verifier phía sau.

### 9.6. `coarse_scores` và ngân sách 96

Margin của coarse foreground được chia `margin_scale`, clip rồi đổi sigmoid. Điểm thô:

$$s_{coarse}=0.25\,\sigma(m/m_{scale})+0.75\,\operatorname{clip}(q_{coarse},0,1).$$

`q_coarse` do ExtraTreesRegressor trong bundle dự đoán. Chọn lần lượt ứng viên điểm cao, tránh ứng viên có IoU với khung đã chọn ≥ 0,65, cho đến ngân sách 96. Sau đó vẫn thêm vùng màu và toàn ảnh. Vì vậy số box sau `propose` **có thể lớn hơn 96**; 96 không phải giới hạn cứng của toàn bộ danh sách cuối.

### 9.7. Ghép hai mảng cùng màu

Một dải màu của cờ có thể bị ngắt bởi dải màu khác hoặc nếp gấp. `paired_color_proposals` quét nhiều tâm Hue, lấy tối đa 4 vùng đủ lớn mỗi tâm, xét từng cặp có độ rộng/chiều cao, phần chồng và khoảng cách phù hợp như các dải ngang/dọc. Bao cặp bằng khung chung, thêm 5% lề và đổi về ảnh gốc.

Không gán nhãn nước nào ở bước này. Một cặp contour không tự được chấp nhận là cờ; nó chỉ được thêm vào tập ứng viên để SVM và bộ chất lượng đánh giá.

<a id="code-localizer"></a>
## 10. Định vị chi tiết: PCA, SVM cờ/nền và xếp hạng

### 10.1. Pipeline của một danh sách K ứng viên

`candidate_features` tạo `(K,11988)`. `embedding.transform` thực hiện preprocessor chọn/chuẩn hóa nhóm thành 10.938 chiều rồi PCA 128. `verifier.decision_function` chấm mỗi vector 128 chiều. `box_quality.predict` ước lượng chất lượng khung trên cùng không gian embedding.

Embedding có `PCA(n_components=128, svd_solver='randomized', iterated_power=3, random_state=42)` theo model đang lưu. PCA học các trục biến thiên từ train, không dùng nhãn quốc gia để chọn từng trục. 128 là cấu hình trong bundle, không phải số lớp hay số vùng ứng viên.

### 10.2. Vì sao dùng PCA trước RBF SVM?

RBF phụ thuộc khoảng cách giữa vector. Không gian HOG/HSV nhiều chiều có thể tốn thời gian/bộ nhớ khi so với nhiều support vector. PCA giảm chiều, đồng thời gộp tương quan. Điều đó không bảo đảm “giữ nguyên mọi thông tin”; giảm chiều có thể bỏ tín hiệu hữu ích. Chất lượng cần xác nhận bằng validation.

Verifier hiện là `SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced')`. Kernel có dạng:

$$K(z_i,z_j)=\exp(-\gamma\|z_i-z_j\|^2).$$

Quốc gia không phải đầu ra của verifier. Đây là bài toán cờ/nền hoặc vùng khung phù hợp theo cách huấn luyện nền. Bundle ghi 43.842 hàng train; notebook cuối nạp các estimator này, không gọi fit lại toàn bộ verifier trong 31 cell hiện tại.

Trong snapshot huấn luyện nền ở [training_sources.zip](archive/training_sources.zip), cửa sổ có IoU ≥ 0,7 được lấy làm dương và IoU ≤ 0,2 làm âm cho verifier. Vùng trung gian không được ép thành nhãn nhị phân ở bước đó nhưng có thể góp vào học hồi quy chất lượng. Hard-negative mining lấy thêm các cửa sổ nền model dễ nhầm trên train. Các điều kiện này mô tả nguồn gốc model nền, không phải một vòng fit mới trong notebook cuối.

### 10.3. Bộ chấm chất lượng khác bộ phân loại cờ/nền

Verifier cho margin xác định có chấp nhận ứng viên. `box_quality` trong model chi tiết là `HistGradientBoostingRegressor`, không phải cùng ExtraTreesRegressor ở coarse stage. Giá trị hồi quy được clip về [0,1], dùng như ước lượng chất lượng; không phải IoU thật khi chưa có nhãn.

Mô hình có thể dự đoán quality 0,8 nhưng IoU thật 0,5. IoU thật chỉ tính được khi có bounding box gán nhãn để so sánh.

### 10.4. Điều kiện chấp nhận và điểm xếp hạng

Ứng viên hợp lệ khi `foreground_margin ≥ min_margin`; model chốt dùng `min_margin=0`. Trong cấu hình `rank='foreground'`:

$$s=(1-w)\sigma(m)+w\,s_{coarse},\quad w=0.5.$$

Nếu dùng loại rank theo quality thì thành phần chính đổi sang q theo hàm `ranking_scores`. Lọc margin và chọn điểm xếp hạng là hai việc riêng. Ứng viên margin âm không được tự chấp nhận chỉ vì điểm coarse đẹp.

Code chọn khung điểm cao nhất trong tập hợp lệ. Nếu không có khung hợp lệ, vẫn có thể trả tọa độ ứng viên tốt nhất cho chẩn đoán nhưng `detected=False`. Ứng dụng phải đọc cờ `detected`, không suy ra “đã có bbox nên chắc có cờ”.

### 10.5. Một khung mỗi ảnh

Model trả một vùng tốt nhất. Ảnh có nhiều lá cờ có thể được chấm đúng nếu vùng trả về khớp ít nhất một annotation tương thích theo tiêu chí đánh giá, nhưng hệ thống không cố tìm hết mọi cờ. Vì vậy không gọi các chỉ số ở đây là mAP của bộ phát hiện nhiều đối tượng.

<a id="code-boundary"></a>
## 11. Hai thao tác sửa biên: mở rộng và thu gọn

### 11.1. Mở rộng vùng bị cắt thiếu

`expanded_boundary` đổi khung sang ảnh nhỏ, gọi `complete_boundary`, rồi đổi về ảnh gốc. Trong vùng tìm kiếm mở thêm khoảng 0,65 kích thước khung mỗi phía, code quét tâm Hue, tìm thành phần màu có giao đủ lớn với khung cũ, tránh nối vùng chạy ra nhiều biên vùng tìm kiếm.

Các điều kiện gồm diện tích thành phần đủ lớn, giao với lõi cũ ít nhất 15% diện tích khung cũ, và diện tích khung mới tăng trong khoảng hơn 1,02 đến 2,5 lần. Đây là sinh đề xuất mở biên, chưa phải quyết định cuối.

Khung mở rộng được trích lại feature, PCA, verifier và quality. Nó được dùng khi margin vẫn đạt ngưỡng và quality mới không giảm quá `completion_tolerance=0.4` so với khung đang chọn. Điểm xếp hạng cũng được tính lại.

Hàm `_complete_color_boundary` còn tồn tại như một cách xử lý màu nền/tiện ích trong file, nhưng đường `expanded_boundary` của bản chốt gọi `complete_boundary`. Khi trả lời code thực chạy, phải lần theo lời gọi thay vì chọn hàm có tên tương tự.

### 11.2. Tại sao mở biên có thể lấy dư nền?

Nếu bầu trời hoặc vùng nền có màu gần với phần cờ, thành phần màu có thể kéo khung rộng hơn cần thiết. Vì vậy model chốt có bước thu gọn bảo thủ sau mở biên. Hai bước giải quyết hai loại lỗi đối nghịch: thiếu vải cờ và dư nền.

### 11.3. Điều kiện tạo ứng viên thu gọn

`compact_boundary_candidates` chỉ xét ROI đủ lớn, quét màu bão hòa và contour. Một ứng viên cần các bằng chứng chính:

| Điều kiện | Giá trị trong code | Mục đích |
| --- | ---: | --- |
| Cạnh nhỏ ROI | ≥ 24 pixel | Tránh kết luận mạnh từ vùng quá nhỏ |
| Diện tích contour | ≥ 20% ROI | Không cắt theo đốm nhỏ |
| Diện tích khung giữ lại | 55–80% khung cũ | Chỉ sửa khi loại được nền đáng kể, vẫn giữ phần lớn vùng |
| Pixel ngoài đủ màu hợp lệ | ≥ 15% phần ngoài | Có dữ liệu màu để kiểm tra nền |
| Đồng thuận màu nền | ≥ 90% pixel ngoài hợp lệ | Phần bỏ đi tương đối đồng nhất |
| Mép cùng ủng hộ nền | Ít nhất 2 mép | Tránh cắt một dải màu của cờ chỉ dựa một phía |

Tâm màu nền được chọn bằng nhóm ba bin Hue lân cận trên vòng màu. Bằng chứng lưu trong `tightening_evidence` gồm `background_agreement` và `retained_area`.

### 11.4. Chấp nhận bằng model đã học

Ứng viên thu gọn phải được trích lại feature và đi qua verifier. Margin phải đạt ngưỡng, quality phải ≥ quality cũ−0,08. Trong các ứng viên đạt, ưu tiên quality rồi margin. Nếu không có ứng viên đạt, giữ khung cũ.

Thao tác này không đọc nhãn Vietnam/Malaysia, không đọc tên ảnh và không lấy tọa độ annotation làm khung dự đoán. Các tọa độ cố định trong cell hồi quy là nhãn để **chấm sau suy luận**, nằm ở đường đánh giá khác.

### 11.5. Candidate đánh giá trong notebook và localizer cài đặt không hoàn toàn cùng đường

Các cell 18–22 đánh giá ứng viên theo cache, classifier nền, đề xuất ghép màu và mở biên. `evaluate_cached` không thực hiện toàn bộ bước thu gọn nền trong `FlagLocalizer._detect` đang cài. Bởi vậy số 72,5% trong báo cáo ứng viên không thể tự gắn nhãn “accuracy cuối cùng của toàn bộ app sau mọi sửa biên”.

cell 27 gọi localizer đã cài trên ảnh có nền và cho thấy kết quả thật trên ảnh minh họa. Một ví dụ đúng không thay thế benchmark 200 ảnh của đường xử lý đó. Đây là giới hạn phạm vi đánh giá hiện tại, cần nói rõ trong báo cáo.

<a id="code-evaluation"></a>
## 12. Đánh giá, lựa chọn và nguồn của từng con số

### 12.1. Precision, recall, F1 và accuracy

Với một lớp k theo cách one-vs-rest: TP là mẫu lớp k dự đoán đúng, FP là mẫu lớp khác bị đoán thành k, FN là mẫu k bị đoán sang lớp khác.

$$P=TP/(TP+FP),\quad R=TP/(TP+FN),\quad F1=2PR/(P+R).$$

Accuracy multiclass là tổng đường chéo ma trận nhầm lẫn chia tổng mẫu. Macro average lấy trung bình đều theo lớp, weighted average cân theo support. Lớp có support nhiều đóng góp lớn hơn vào weighted average.

`classification_report` mặc định in làm tròn hai chữ số nên 0,915 có thể hiển thị 0,92. Báo cáo phần trăm chính xác dùng 183/200=91,5%, không suy ra “92% chính xác tuyệt đối” từ dòng làm tròn.

![Ma trận nhầm lẫn trên 200 cropvalidation theo bounding box thật](reports/figures/06_validation_confusion.png)

### 12.2. IoU

$$IoU(A,B)=\frac{|A\cap B|}{|A|+|B|-|A\cap B|}.$$

Trong `_bbox_iou_many`, chiều rộng/cao phần giao được chặn dưới bằng 0, mẫu số chặn nhỏ tránh chia 0. Khi có nhiều GT, đánh giá proposal/các vùng dùng max IoU hoặc điều kiện khớp một GT phù hợp theo từng chỉ số.

IoU không đo nhãn quốc gia. Một khung ôm đúng cờ nhưng classifier gọi sai nước có thể IoU cao và kết quả end-to-end vẫn sai.

### 12.3. Ba nhóm kết quả cần tách rõ

| Kết quả | Số đã lưu | Nó thực sự đo gì? |
| --- | --- | --- |
| Crop validation |183/200=91,5%| Classifier nhận crop theo GT |
| Classifier trên khung validation tham chiếu |147/200=73,5%| Khung tham chiếu đã lưu đạt IoU ≥ 0,5 và nhãn classifier đúng |
| Ứng viên định vị trong notebook |145/200=72,5%| Đường cache proposal/mở biên, dùng classifier nền để tính end-to-end |
| Mean IoU ứng viên | ≈ 0,6971| Trung bình IoU theo báo cáo ứng viên |
| Recall IoU ≥ 0,5 ứng viên |81%| Khung được chọn đạt ngưỡng trên ảnh validation |
| Recall IoU ≥ 0,75 ứng viên |50%| Tiêu chí khung chặt hơn |
| Proposal recall IoU ≥ 0,5 |99%| Trong tập ứng viên có một khung đủ tốt, không bảo đảm bộ xếp hạng chọn được |

Nguồn: [selection classifier](reports/training/selection.json), [báo cáo ứng viên định vị](reports/localization/validation_results.json), và output notebook. Không cộng, lấy trung bình hay chọn số lớn nhất trong các hàng rồi gọi chung là “độ chính xác hệ thống”.

### 12.4. Hai vòng lựa chọn classifier khác nhau

`evaluate_country.py` thử `LightingViewSVM` với gain {0;0,1;0,2;0,3}, limit {0;0,25} để đánh giá tiền xử lý dùng pipeline nền ở hai góc nhìn. Nó tạo cache `val_scene`, `val_crop`, `regression` và một báo cáo phát triển.

`select_country.py` mới chọn wrapper `AdaptedLightingSVM` có SVM bổ sung được train:2 model C × 4 gain {−0,25;0;0,1;0,2} × 2 limit {0;0,25}=16 cấu hình. Điều kiện chấp nhận: scene ≥ 0,725; crop ≥ 0,91; đúng toàn bộ bộ hồi quy. Sau đó ưu tiên scene, crop, limit nhỏ hơn rồi gain lớn hơn theo tuple trong code.

Cấu hình đã chọn là `country_C0.05_gain0.2_limit0.25`, hồi quy 42/42. 42 trường hợp gồm các biến thể độ phân giải/phương pháp nội suy của 3 ảnh,11 ảnh tham chiếu và 1 crop Thái Lan. Không gọi 42 là 42 ảnh chụp độc lập ngẫu nhiên.

### 12.5. Lựa chọn ứng viên localizer

Notebook thử trọng số coarse 0,5 và 0,6, giữ verifier nền. Điều kiện: end-to-end ≥ 0,71; recall IoU ≥ 0,5 ít nhất 0,795; tất cả 20 trường hợp hồi quy định vị đúng. Bộ 20 là biến thể của 2 ảnh phát triển. Chọn theo end-to-end, recall rồi mean IoU.

Lựa chọn classifier và lựa chọn localizer dùng các bảng/đầu vào khác nhau; chúng không phải một grid search duy nhất ghép tất cả tham số đồng thời.

### 12.6. Benchmark test đã lưu

File [test_results.json](reports/training/test_results.json) lưu 184/202 crop=91,0891% và 148/201 scene=73,6318%, dựa trên các khung test tham chiếu. File tồn tại từ lần benchmark trước; chạy notebook mặc định không tái đo các giá trị này. Trường `localizer_changed=False` trong report mô tả lần benchmark đó, không tự chứng minh mọi sửa biên hiện tại đã được chấm lại.

Notebook chỉ mở đường test khi `FLAG_FINAL_TEST=1` (runner `--final-test`). Khóa `selection_lock.json` đối chiếu cấu hình và hash trước khi chấm. Có test lock không làm tập test trở thành mới: tập này từng được xem ở các lần trước.

### 12.7. Khác biệt giữa kiểm thử và đánh giá model

36 unit/acceptance tests đã qua kiểm tra công thức, ứng dụng, hồi quy và output notebook ở thời điểm chốt. `verify_release.py` đối chiếu 15 ảnh giữa trước/sau tổ chức lại và yêu cầu nhãn/khung khớp chính xác. Những kiểm tra này chứng minh các điều kiện cụ thể, không phải accuracy 36/36 hoặc 15/15 trên phân phối ảnh mới.

<a id="code-cells"></a>
## 13. Giải thích31cell code hiện tại

Phần huấn luyện và đánh giá được thực thi trực tiếp. Các module Python còn lại là runtime dùng chung với web server, gồm thuật toán tối ưu và lớp cần cho joblib. Không có script train/evaluate/select bên ngoài notebook.

<a id="cell-1"></a>
### Cell code 1: Phần 1 — Chuẩn bị dữ liệu

Xác định thư mục app, import các module Python, chọn ZIP và cấu hình đặc trưng. CLASSES quy định thứ tự tên lớp, còn names giúp đọc nhãn không phụ thuộc chữ hoa/thường. Giới hạn luồng và font chỉ phục vụ môi trường chạy. Hàm show_figure lưu PNG, đăng ký đường dẫn cho runner rồi đóng hình. Cell này không fit model nên có thể không in output.

```python
from pathlib import Path
import os, sys, json, hashlib, csv, io, zipfile, time, shutil
import numpy as np
import cv2, joblib
from PIL import Image
import matplotlib.pyplot as plt
from skimage.feature import hog
from threadpoolctl import threadpool_limits

ROOT = Path.cwd()
if ROOT.name == 'hog_hsv_svm':
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from hog_hsv_svm import features as rt, localization as localizer
from hog_hsv_svm.country_portrait_features import features as extract_country_views
from hog_hsv_svm.workflow import dataset_path, sha, validate_inputs, crop_flag

DATA = dataset_path()
CFG = json.loads((ROOT / 'hog_hsv_svm/feature_config.json').read_text(encoding='utf-8'))
CLASSES = ['Brunei','Cambodia','Indonesia','Laos','Malaysia','Myanmar','Philippines','Singapore','Thailand','Timor_Leste','Vietnam']
names = {name.lower(): name for name in CLASSES}
SEED = 314
_limits = threadpool_limits(limits=4)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.unicode_minus': False})
FIGURES = ROOT / 'reports/figures'
FIGURES.mkdir(parents=True, exist_ok=True)
_NOTEBOOK_FIGURES = []

def show_figure(figure, filename):
    figure.tight_layout()
    figure.savefig(FIGURES / filename, dpi=120, bbox_inches='tight', pad_inches=0.15)
    _NOTEBOOK_FIGURES.append(str(FIGURES / filename))
    if plt.get_backend().lower() != 'agg':
        plt.show()
    plt.close(figure)
```

<a id="cell-2"></a>
### Cell code 2: Đọc nhãn và kiểm tra split

Đọc ba CSV trong ZIP, giữ mỗi dòng thành một annotation với filename, label, bbox và size. Đếm ảnh bằng tập filename để không nhầm số ảnh với số annotation. Assert kiểm tra tên gốc giữa các split. Hash ZIP và validate_inputs chặn dùng cache/model nền với dữ liệu khác nguồn. Kiểm tra tên không thay thế kiểm tra ảnh trùng nội dung.

```python
archive=zipfile.ZipFile(DATA)
splits={}
for split,folder in [('train','train'),('val','valid'),('test','test')]:
    records=list(csv.DictReader(io.StringIO(archive.read(folder+'/_annotations.csv').decode('utf-8-sig'))))
    splits[split]=[dict(file=folder+'/'+r['filename'],label=names[r['class'].lower()],
        bbox=[int(float(r[k])) for k in ('xmin','ymin','xmax','ymax')],size=[int(r['width']),int(r['height'])]) for r in records]
    print(split,'images',len({r['file'] for r in splits[split]}),'annotations',len(records),flush=True)
for a,b in [('train','val'),('train','test'),('val','test')]:
    assert not {r['file'].split('/')[-1].split('.rf.')[0] for r in splits[a]}&{r['file'].split('/')[-1].split('.rf.')[0] for r in splits[b]}
DATA_SHA = sha(DATA)
validate_inputs(DATA_SHA)
```

<a id="cell-3"></a>
### Cell code 3: Ảnh gốc và vùng cờ theo nhãn thật

load giải mã bytes thành ảnh BGR. Predicate chọn ví dụ train có bbox chiếm 5–35% ảnh và còn khoảng cách tới mép, không chọn theo dự đoán model. Hình so sánh ảnh gốc và crop theo nhãn thật dùng để giải thích dữ liệu. Crop dự đoán sẽ xuất hiện ở cell23, với nguồn tọa độ khác.

```python
def load(name):
    image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(name)
    return image

# Chọn ví dụ train có nền theo diện tích và khoảng cách đến mép ảnh.
# Không chọn theo dự đoán của model; không dùng ví dụ này để báo cáo accuracy.
def has_visible_background(record):
    x1, y1, x2, y2 = record['bbox']
    width, height = record['size']
    fraction = (x2 - x1) * (y2 - y1) / (width * height)
    return 0.05 <= fraction <= 0.35 and min(x1, y1, width - x2, height - y2) > 8

sample_record = next(r for r in splits['train'] if has_visible_background(r))
sample_image = load(sample_record['file'])
sample_crop = crop_flag(sample_image, sample_record['bbox'])
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, image, title in zip(axes, [sample_image, sample_crop], ['Ảnh train có nền', 'Crop theo bounding box thật']):
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.axis('off')
show_figure(fig, '01_train_crop.png')
print('Ảnh minh họa:', sample_record['file'])
print('Quốc gia:', sample_record['label'], '| Bounding box thật:', sample_record['bbox'])
```

<a id="cell-4"></a>
### Cell code 4: Trích HOG từ ảnh xám

Resize crop về128×96, đổi sang ảnh xám rồi gọi HOG với cell8/block2 và9 hướng. visualize=True trả thêm ảnh gradient. Hàm này chỉ minh họa một nhóm HOG; model thực tế còn dùng HOG coarse và HSV.

```python
def extract_hog(image_bgr, visualize=False):
    resized = cv2.resize(image_bgr, (128, 96), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return hog(gray, **rt.HOG_DEFAULT_CONFIG, feature_vector=True, visualize=visualize)
```

<a id="cell-5"></a>
### Cell code 5: Minh họa gradient HOG

Trích HOG trên crop train, assert vector có5940 phần tử và lưu hình gradient cạnh crop. Assert giúp phát hiện thay đổi size/cell/block. SVM không train trực tiếp từ ảnh PNG HOG đang hiển thị; nó nhận vector đặc trưng đã biến đổi.

```python
hog_vector, hog_image = extract_hog(sample_crop, visualize=True)
assert hog_vector.shape == (5940,)
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
axes[0].imshow(cv2.cvtColor(sample_crop, cv2.COLOR_BGR2RGB))
axes[0].set_title('Crop train')
axes[1].imshow(hog_image, cmap='gray')
axes[1].set_title('Minh họa HOG fine: 5.940 chiều')
for ax in axes:
    ax.axis('off')
show_figure(fig, '02_hog.png')
print('Số chiều HOG fine:', hog_vector.size)
```

<a id="cell-6"></a>
### Cell code 6: Công thức HSV theo lưới và histogram mở rộng

Hai công thức HSV xuất hiện trực tiếp: histogram theo21vùng và bản enhanced có mask Hue cùng histogram joint. Kết quả lần lượt1050 và3738chiều. Các hàm không fit hay đọc nhãn quốc gia.

```python
def extract_spatial_hsv(
    image_bgr: np.ndarray,
    image_size: tuple[int, int] = rt.HOG_DEFAULT_IMAGE_SIZE,
    hsv_bins: tuple[int, int, int] = rt.HSV_DEFAULT_BINS,
    hsv_grids: tuple[int, ...] = rt.HSV_DEFAULT_GRIDS,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Trích histogram HSV riêng từng kênh trên các vùng không gian."""
    if hsv is None:
        resized = cv2.resize(image_bgr, image_size, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    parts = []
    for grid in hsv_grids:
        for row in range(grid):
            for col in range(grid):
                region = np.ascontiguousarray(
                    hsv[
                        row * height // grid : (row + 1) * height // grid,
                        col * width // grid : (col + 1) * width // grid,
                    ]
                )
                for channel, bins, upper in zip(range(3), hsv_bins, (180, 256, 256)):
                    histogram = cv2.calcHist(
                        [region], [channel], None, [bins], [0, upper]
                    ).ravel()
                    histogram /= max(float(histogram.sum()), 1.0)
                    parts.append(histogram)
    return np.concatenate(parts).astype(np.float32)

def extract_enhanced_hsv(
    hsv: np.ndarray,
    hsv_bins: tuple[int, int, int] = rt.HSV_DEFAULT_BINS,
    hsv_grids: tuple[int, ...] = rt.HSV_DEFAULT_GRIDS,
    joint_bins: tuple[int, int] = rt.HSV_DEFAULT_JOINT_BINS,
    hue_min_s: int = rt.HSV_DEFAULT_HUE_MIN_S,
    hue_min_v: int = rt.HSV_DEFAULT_HUE_MIN_V,
) -> np.ndarray:
    """Trích histogram HSV mở rộng (mask Hue + 2D H-S, S-V + căn bậc hai)."""
    height, width = hsv.shape[:2]
    parts = []
    for grid in hsv_grids:
        for row in range(grid):
            for col in range(grid):
                region = np.ascontiguousarray(
                    hsv[
                        row * height // grid : (row + 1) * height // grid,
                        col * width // grid : (col + 1) * width // grid,
                    ]
                )
                hue_mask = (
                    (region[:, :, 1] >= hue_min_s) & (region[:, :, 2] >= hue_min_v)
                ).astype(np.uint8) * 255
                histograms = []
                for channel, bins, upper in zip(range(3), hsv_bins, (180, 256, 256)):
                    mask = hue_mask if channel == 0 else None
                    histograms.append(
                        cv2.calcHist([region], [channel], mask, [bins], [0, upper]).ravel()
                    )
                histograms.append(
                    cv2.calcHist(
                        [region], [0, 1], None, list(joint_bins), [0, 180, 0, 256]
                    ).ravel()
                )
                histograms.append(
                    cv2.calcHist(
                        [region], [1, 2], None, list(joint_bins), [0, 256, 0, 256]
                    ).ravel()
                )
                for histogram in histograms:
                    histogram /= max(float(histogram.sum()), 1.0)
                    parts.append(np.sqrt(histogram) / grid)
    return np.concatenate(parts).astype(np.float32)
```

<a id="cell-7"></a>
### Cell code 7: Công thức HSV theo lưới và histogram mở rộng

Định nghĩa bản minh họa50 chiều gồm H18, S16, V16 bin. Mỗi histogram được chia tổng trước khi ghép. H của ảnh OpenCV8bit dùng miền0–180, S/V dùng0–256. Hàm này chưa biểu diễn màu theo nhiều vị trí không gian.

```python
def extract_hsv(image_bgr):
    resized = cv2.resize(image_bgr, (128, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    parts = []
    for channel, bins, upper in [(0, 18, 180), (1, 16, 256), (2, 16, 256)]:
        hist = cv2.calcHist([hsv], [channel], None, [bins], [0, upper]).ravel()
        parts.append(hist / max(float(hist.sum()), 1.0))
    return np.concatenate(parts)
```

<a id="cell-8"></a>
### Cell code 8: Phân bố màu và histogram không gian

Tính histogram toàn ảnh50 chiều, spatial1050 chiều và enhanced3738 chiều; assert kích thước rồi vẽ H/S/V toàn crop. Histogram toàn crop cho biết lượng màu, còn việc màu ở đâu được bổ sung bởi lưới1×1,2×2,4×4 trong feature thật.

```python
hsv_vector = extract_hsv(sample_crop)
spatial_hsv = rt.extract_spatial_hsv(sample_crop)
sample_hsv = cv2.cvtColor(cv2.resize(sample_crop, (128, 96)), cv2.COLOR_BGR2HSV)
enhanced_hsv = rt.extract_enhanced_hsv(sample_hsv)
assert (hsv_vector.size, spatial_hsv.size, enhanced_hsv.size) == (50, 1050, 3738)
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, values, name in zip(axes, np.split(hsv_vector, [18, 34]), ['H: 18 bin', 'S: 16 bin', 'V: 16 bin']):
    ax.bar(np.arange(len(values)), values)
    ax.set_title(name)
show_figure(fig, '03_hsv.png')
print('HSV minh họa / spatial / enhanced:', hsv_vector.size, spatial_hsv.size, enhanced_hsv.size)
```

<a id="cell-9"></a>
### Cell code 9: Ghép HOG fine, HSV và HOG coarse

Đọc config, resize, trích HOG fine/coarse và HSV rồi ghép11988chiều. Công thức scalar hiện rõ; đường batch tối ưu vẫn dùng runtime chung để đối chiếu. Bộ biến đổi trong model chọn10938chiều trước SVM/PCA.

```python
def _normalize_hog_cfg(raw_cfg: dict[str, Any], default_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(default_cfg)
    if isinstance(raw_cfg, dict):
        for k, v in raw_cfg.items():
            if k in ("pixels_per_cell", "cells_per_block") and isinstance(v, (list, tuple)):
                cfg[k] = tuple(int(x) for x in v)
            else:
                cfg[k] = v
    return cfg

def extract_hog_hsv_features(
    image_bgr: np.ndarray,
    feature_config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Trích vector đặc trưng 11988 chiều (hog_fine, hsv_baseline, hog_coarse, hsv_enhanced)."""
    cfg = feature_config if isinstance(feature_config, dict) else {}
    raw_size = cfg.get("image_size", rt.HOG_DEFAULT_IMAGE_SIZE)
    image_size = (int(raw_size[0]), int(raw_size[1]))
    hog_cfg = _normalize_hog_cfg(cfg.get("hog_config"), rt.HOG_DEFAULT_CONFIG)
    hog_coarse_cfg = _normalize_hog_cfg(
        cfg.get("hog_coarse_config"), rt.HOG_DEFAULT_COARSE_CONFIG
    )
    hsv_bins = tuple(int(x) for x in cfg.get("hsv_bins", rt.HSV_DEFAULT_BINS))
    hsv_grids = tuple(int(x) for x in cfg.get("hsv_grids", rt.HSV_DEFAULT_GRIDS))
    joint_bins = tuple(int(x) for x in cfg.get("joint_bins", rt.HSV_DEFAULT_JOINT_BINS))
    hue_min_s = int(cfg.get("hue_min_s", rt.HSV_DEFAULT_HUE_MIN_S))
    hue_min_v = int(cfg.get("hue_min_v", rt.HSV_DEFAULT_HUE_MIN_V))

    resized = cv2.resize(image_bgr, image_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    return np.concatenate(
        [
            hog(gray, **hog_cfg, feature_vector=True, visualize=False),
            extract_spatial_hsv(image_bgr, image_size, hsv_bins, hsv_grids, hsv=hsv),
            hog(gray, **hog_coarse_cfg, feature_vector=True, visualize=False),
            extract_enhanced_hsv(
                hsv, hsv_bins, hsv_grids, joint_bins, hue_min_s, hue_min_v
            ),
        ]
    ).astype(np.float32)
```

<a id="cell-10"></a>
### Cell code 10: Ghép HOG fine, HSV và HOG coarse

Tạo vector11988 chiều, so sánh kết quả batch trên8box lặp với8 bản vector scalar, rồi nạp cấu hình classifier để tạo vector23976 chiều. Các box lặp chỉ là kiểm tra tính nhất quán của phép tính, không phải8 ảnh train độc lập. Cell không gọi fit.

```python
extract_hog_hsv = extract_hog_hsv_features
single_view = extract_hog_hsv(sample_crop, CFG)
assert single_view.shape == (11988,)
print('HOG fine / HSV baseline / HOG coarse / HSV enhanced:', 5940, 1050, 1260, 3738)

# Kiểm tra đường batch trên tám vùng: dùng trong suy luận, không fit model.
sample_boxes = [tuple(sample_record['bbox'])] * 8
batch_features = rt.candidate_features(sample_image, sample_boxes, CFG)
np.testing.assert_allclose(batch_features, np.tile(single_view, (8, 1)), rtol=1e-5, atol=1e-6)
country_config = joblib.load(ROOT / 'models/flag_classifier.joblib')['feature_config']
two_views = extract_country_views(sample_crop, country_config)
assert two_views.shape == (23976,)
print('Vector một view:', single_view.shape, '| Batch:', batch_features.shape, '| Hai view:', two_views.shape)
```

<a id="cell-11"></a>
### Cell code 11: Nạp dữ liệu và model nền cho huấn luyện

Bước huấn luyện thực thi trực tiếp trong notebook: nạp tài nguyên và annotation train. Giữ nguyên tham số, không fit bằng validation/test; cache được thông báo rõ khi dùng lại.

```python
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from hog_hsv_svm import country_lighting as lighting
cv2.setNumThreads(4)
out=ROOT/'reports/training';out.mkdir(parents=True,exist_ok=True)
base=joblib.load(ROOT/'training_assets/baseline_classifier.joblib');cfg=base['feature_config']
canonical={s.lower():s for s in base['classes']};dataset=dataset_path()
validate_inputs(hashlib.sha256(dataset.read_bytes()).hexdigest())
data=zipfile.ZipFile(dataset);records=list(csv.DictReader(io.StringIO(data.read('train/_annotations.csv').decode('utf-8-sig'))))
```

<a id="cell-12"></a>
### Cell code 12: Tạo hoặc đọc mẫu tăng cường ánh sáng, xoay và phối cảnh

Bước huấn luyện thực thi trực tiếp trong notebook: tạo hoặc dùng cache tăng cường ánh sáng, xoay và phối cảnh. Giữ nguyên tham số, không fit bằng validation/test; cache được thông báo rõ khi dùng lại.

```python
path=out/'augmented_train.npz'
if path.exists():
    with np.load(path) as saved:extra=saved['features'];extra_y=saved['labels']
else:
    features=[];labels=[];rng=np.random.default_rng(582);start=time.perf_counter()
    for i,r in enumerate(records):
        image=cv2.imdecode(np.frombuffer(data.read('train/'+r['filename']),np.uint8),cv2.IMREAD_COLOR)
        x,y,z,t=[int(float(r[k])) for k in ('xmin','ymin','xmax','ymax')];crop=image[y:t,x:z]
        # Foreground normalization is fitted alongside untouched old samples.
        changed=lighting.foreground_gamma(crop)
        features.append(extract_hog_hsv_features(changed,cfg));labels.append(canonical[r['class'].lower()])
        # A slanted fabric view: retained full quadrilateral, shadows and
        # channel gains; identical sampling rules for all eleven countries.
        source=cv2.resize(crop,(192,144),interpolation=cv2.INTER_AREA)
        for _ in range(2):
            rotated=np.ascontiguousarray(np.rot90(source,int(rng.integers(0,4))))
            rotated=cv2.resize(rotated,(192,144),interpolation=cv2.INTER_AREA)
            gains=np.exp(rng.normal(0,.18,3));gamma=rng.uniform(.65,1.5)
            cast=np.clip(255*np.power(np.clip(rotated.astype(float)*gains,0,255)/255.,gamma),0,255).astype(np.uint8)
            quad=np.array([[rng.uniform(0,55),rng.uniform(0,30)],
                [rng.uniform(135,191),rng.uniform(0,45)],
                [rng.uniform(135,191),rng.uniform(100,143)],
                [rng.uniform(0,55),rng.uniform(100,143)]],np.float32)
            matrix=cv2.getPerspectiveTransform(np.array([[0,0],[191,0],[191,143],[0,143]],np.float32),quad)
            fill=tuple(float(v) for v in np.median(cast.reshape(-1,3),axis=0))
            warped=cv2.warpPerspective(cast,matrix,(192,144),borderMode=cv2.BORDER_CONSTANT,borderValue=fill)
            features.append(extract_hog_hsv_features(warped,cfg));labels.append(canonical[r['class'].lower()])
        if (i+1)%200==0:print('TRAIN',i+1,'/',len(records),'seconds',round(time.perf_counter()-start),flush=True)
    extra=np.stack(features);extra_y=np.array(labels);np.savez(path,features=extra,labels=extra_y)
```

<a id="cell-13"></a>
### Cell code 13: Ghép mẫu train và chuẩn hóa đặc trưng

Bước huấn luyện thực thi trực tiếp trong notebook: ghép mẫu và transform bằng preprocessor nền. Giữ nguyên tham số, không fit bằng validation/test; cache được thông báo rõ khi dùng lại.

```python
old_y=np.load(ROOT/'cache/baseline/train_country.npy');indices=np.flatnonzero(old_y!='')
old_x=np.load(ROOT/'cache/baseline/train_X.npy',mmap_mode='r');pre=base['pipeline'].named_steps['features']
total=len(indices)+len(extra);z=np.empty((total,10938),np.float32)
for start in range(0,len(indices),256):
    b=pre.transform(old_x[indices[start:start+256]]);z[start:start+len(b)]=b
for start in range(0,len(extra),256):
    b=pre.transform(extra[start:start+256]);z[len(indices)+start:len(indices)+start+len(b)]=b
y=np.r_[old_y[indices],extra_y]
```

<a id="cell-14"></a>
### Cell code 14: Huấn luyện LinearSVC và lưu từng cấu hình C

Bước huấn luyện thực thi trực tiếp trong notebook: khởi tạo LinearSVC, gọi svm.fit khi model chưa có và lưu từng C. Giữ nguyên tham số, không fit bằng validation/test; cache được thông báo rõ khi dùng lại.

```python
for C in (.05,.1):
    model_path=out/f'country_C{C}.joblib'
    if model_path.exists():
        print('Dùng lại model đã lưu:', model_path.name, flush=True)
        continue
    print('FIT country',C,'rows',len(y),flush=True)
    svm=LinearSVC(C=C,class_weight='balanced',dual='auto',tol=.001,max_iter=6000,random_state=582)
    svm.fit(z,y);joblib.dump(Pipeline([('features',pre),('svm',svm)]),model_path)
```

<a id="cell-15"></a>
### Cell code 15: Lưu nguồn gốc và thống kê huấn luyện

Bước huấn luyện thực thi trực tiếp trong notebook: ghi provenance, tổng mẫu và nguồn dữ liệu. Giữ nguyên tham số, không fit bằng validation/test; cache được thông báo rõ khi dùng lại.

```python
provenance=dict(train_annotations=len(records),original_train_samples=len(indices),added_train_samples=len(extra),
    total_samples=total,user_images_used_for_fitting=False,validation_used_for_fitting=False,test_used_for_fitting=False,
    dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),seed=582)
(out/'provenance.json').write_text(json.dumps(provenance,indent=2))
(ROOT/'reports/training/latest.json').write_text(json.dumps(dict(directory=str(out.relative_to(ROOT))),indent=2))
print('TRAIN completed',out,flush=True)
```

<a id="cell-16"></a>
### Cell code 16: Thống kê mẫu huấn luyện

Theo latest.json lấy thư mục train, đọc provenance rồi in số annotation, số mẫu nền, mẫu tăng cường, tổng mẫu và seed. 9672 là số mẫu đặc trưng đã đưa vào bài toán học, không phải9672 ảnh chụp độc lập. Các cờ nguồn dữ liệu mô tả quy trình đã ghi nhận.

```python
train_directory = ROOT / json.loads((ROOT / 'reports/training/latest.json').read_text())['directory']
training_summary = json.loads((train_directory / 'provenance.json').read_text())
print(json.dumps(training_summary, ensure_ascii=False, indent=2))
```

<a id="cell-17"></a>
### Cell code 17: Chuẩn bị crop và bộ kiểm tra phát triển

Hàm prepare_country_views được định nghĩa đầy đủ ngay trong cell, sau đó gọi thực hiện. Đọc/tạo cache validation crop, khung tham chiếu và bộ phát triển; các import trong hàm chỉ lấy thư viện và runtime model phục vụ web, không nạp script đánh giá bên ngoài.

```python
def prepare_country_views():
    from pathlib import Path
    import csv,hashlib,io,json,sys,zipfile
    from hog_hsv_svm.workflow import dataset_path, validate_inputs
    import cv2,joblib,numpy as np
    from PIL import Image
    from threadpoolctl import threadpool_limits
    from hog_hsv_svm import country_portrait_features as lighting
    from hog_hsv_svm.country_lighting import LightingViewSVM
    from hog_hsv_svm.localization import FlagLocalizer
    getattr(sys.stdout,'reconfigure',lambda **kw:None)(encoding='utf-8');threadpool_limits(4);cv2.setNumThreads(4)
    base=joblib.load(ROOT/'training_assets/baseline_classifier.joblib');cfg=base['feature_config']
    digest=hashlib.sha256(Path(lighting.__file__).read_bytes()).hexdigest()[:12]
    out=ROOT/'reports/evaluation';out.mkdir(parents=True,exist_ok=True)
    dataset = dataset_path()
    validate_inputs(hashlib.sha256(dataset.read_bytes()).hexdigest())
    data=zipfile.ZipFile(dataset)
    def load(name):return cv2.imdecode(np.frombuffer(data.read(name),np.uint8),cv2.IMREAD_COLOR)
    def extract(name,cases):
        path=out/(name+'.npz')
        if path.exists():
            with np.load(path) as saved:
                return dict(features=saved['features'],cases=saved['cases'],
                    target=np.full(len(saved['features']),'') if name=='val_scene' else saved['target'])
        rows=[];labels=[];names=[]
        for i,(image,label,case) in enumerate(cases):
            rows.append(lighting.features(image,cfg));labels.append(label);names.append(case)
            if (i+1)%40==0:print(name,i+1,flush=True)
        result=dict(features=np.stack(rows),target=np.array(labels,dtype=str),cases=np.array(names));np.savez(path,**result);return result
    # Locked reference localizer boxes, never chosen using country classifier scores.
    scenes=json.loads((ROOT/'reports/reference/validation_results.json').read_text())['rows']
    annotations={}
    records=list(csv.DictReader(io.StringIO(data.read('valid/_annotations.csv').decode('utf-8-sig'))))
    for r in records:annotations.setdefault('valid/'+r['filename'],[]).append(r)
    scene_cases=[];truth=[]
    for r in scenes:
        image=load(r['file']);x,y,z,t=r['bbox'];scene_cases.append((image[y:t,x:z],r['country'],r['file']))
        truth.append(annotations[r['file']][0]['class'])
    val=extract('val_scene',scene_cases)
    gt_cases=[]
    canonical={s.lower():s for s in base['classes']}
    for r in records:
        image=load('valid/'+r['filename']);x,y,z,t=[int(float(r[k])) for k in ('xmin','ymin','xmax','ymax')]
        gt_cases.append((image[y:t,x:z],canonical[r['class'].lower()],r['filename']))
    gt=extract('val_crop',gt_cases)
    regression=[]
    previous=json.loads((ROOT/'reports/reference/regression_weight_0.5.json').read_text())
    lookup={r['file']:r for r in previous}
    detector=FlagLocalizer(joblib.load(ROOT/'models/flag_localizer.joblib'))
    for filename,label,widths in [
        ('vietnam_backlit.png','Vietnam',(339,480,678,1024,1356)),
        ('thailand_waving_sky.png','Thailand',(281,411,563,750,1126)),
        ('myanmar_vertical_scene.png','Myanmar',(320,480,640,960,1280))]:
        original=Image.open(ROOT/'tests/fixtures'/filename).convert('RGB')
        for method in ('area','lanczos'):
            for width in widths:
                height=round(original.height*width/original.width)
                if method=='area':im=cv2.cvtColor(cv2.resize(np.array(original),(width,height),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR)
                else:im=cv2.cvtColor(np.array(original.resize((width,height),Image.Resampling.LANCZOS)),cv2.COLOR_RGB2BGR)
                name=f'regression/{label}_{method}_{width}'
                box=lookup[name]['bbox'] if name in lookup else detector.detect(im)['bbox']
                x,y,z,t=box;regression.append((im[y:t,x:z],label,name))
    for path in sorted((ROOT/'flag_images').glob('*.webp')):
        regression.append((cv2.imread(str(path)),path.stem,path.stem+'_reference'))
    thai=cv2.imread(str(ROOT/'tests/fixtures/thailand_waving_sky.png'));regression.append((thai[228:513,170:512],'Thailand','thailand_cropped'))
    reg=extract('regression',regression);search=[]
    scene_target=np.array([canonical[s.lower()] for s in truth]);detected=np.array([r['detected'] for r in scenes]);iou=np.array([r['iou'] for r in scenes])
    for gain in (0.,.1,.2,.3):
        for limit in (0.,.25):
            model=LightingViewSVM(base['pipeline'],min_gain=gain,max_base_margin=limit)
            sp=model.predict(val['features']);gp=model.predict(gt['features']);rp=model.predict(reg['features'])
            row=dict(min_gain=gain,max_base_margin=limit,scene_accuracy=float(np.mean(detected&(iou>=.5)&(sp==scene_target))),
                crop_accuracy=float(np.mean(gp==gt['target'])),regression_correct=int(np.sum(rp==reg['target'])),regression_total=len(rp),
                regression_failures=reg['cases'][rp!=reg['target']].tolist())
            search.append(row);print('VALIDATION',row,flush=True)
    eligible=[r for r in search if r['scene_accuracy']>=.725 and r['crop_accuracy']>=.91 and r['regression_correct']==r['regression_total']]
    selected=max(eligible,key=lambda r:(r['scene_accuracy'],r['crop_accuracy'],-r['max_base_margin'],r['min_gain'])) if eligible else None
    report=dict(candidates=search,selected=selected,user_images_used_for_fitting=False,test_used_for_selection=False)
    (out/'selection.json').write_text(json.dumps(report,indent=2));(ROOT/'reports/evaluation/latest.json').write_text(json.dumps(dict(directory=str(out.relative_to(ROOT)),selected=selected),indent=2))
    print('SELECTED',selected,flush=True)

prepare_country_views()
```

<a id="cell-18"></a>
### Cell code 18: Chọn cấu hình bằng validation

Hàm select_country hiện đầy đủ vòng lặp16cấu hình, tiêu chí validation/hồi quy và bước xuất candidate. Lớp custom dùng chung với web được import để model serialize có đúng tên lớp khi server nạp.

```python
def select_country():
    from pathlib import Path
    import csv,hashlib,io,json,sys,zipfile
    from hog_hsv_svm.workflow import dataset_path, validate_inputs
    import joblib,numpy as np
    from threadpoolctl import threadpool_limits
    from hog_hsv_svm.country_classifier import AdaptedLightingSVM
    from hog_hsv_svm import country_portrait_features, country_lighting
    getattr(sys.stdout,'reconfigure',lambda **kw:None)(encoding='utf-8');threadpool_limits(4)
    base_path=ROOT/'training_assets/baseline_classifier.joblib';bundle=joblib.load(base_path)
    dataset = dataset_path()
    validate_inputs(hashlib.sha256(dataset.read_bytes()).hexdigest())
    data=zipfile.ZipFile(dataset)
    records=list(csv.DictReader(io.StringIO(data.read('valid/_annotations.csv').decode('utf-8-sig'))))
    canonical={s.lower():s for s in bundle['classes']};truth={'valid/'+r['filename']:canonical[r['class'].lower()] for r in records}
    scenes=json.loads((ROOT/'reports/reference/validation_results.json').read_text())['rows']
    source=ROOT/json.loads((ROOT/'reports/evaluation/latest.json').read_text())['directory']
    with np.load(source/'val_scene.npz') as saved:val_x=saved['features']
    with np.load(source/'val_crop.npz') as saved:crop_x=saved['features'];crop_y=saved['target']
    with np.load(source/'regression.npz') as saved:reg_x=saved['features'];reg_y=saved['target'];cases=saved['cases']
    labels=np.array([truth[r['file']] for r in scenes]);valid=np.array([r['detected'] and r['iou']>=.5 for r in scenes])
    train_dir=ROOT/json.loads((ROOT/'reports/training/latest.json').read_text())['directory']
    search=[];models={}
    for path in sorted(train_dir.glob('country_C*.joblib')):
        trained=joblib.load(path)
        for gain in (-.25,0.,.1,.2):
            for limit in (0.,.25):
                name=path.stem+f'_gain{gain}_limit{limit}'
                model=AdaptedLightingSVM(bundle['pipeline'],trained,min_gain=gain,max_base_margin=limit);models[name]=model
                pred=model.predict(val_x);crop=model.predict(crop_x);reg=model.predict(reg_x)
                row=dict(name=name,trained_model=path.name,min_gain=gain,max_base_margin=limit,
                    scene_accuracy=float(np.mean(valid&(pred==labels))),crop_accuracy=float(np.mean(crop==crop_y)),
                    regression_correct=int(np.sum(reg==reg_y)),regression_total=len(reg),regression_failures=cases[reg!=reg_y].tolist())
                search.append(row);print('VALIDATION',row,flush=True)
    eligible=[r for r in search if r['scene_accuracy']>=.725 and r['crop_accuracy']>=.91 and r['regression_correct']==r['regression_total']]
    selected=max(eligible,key=lambda r:(r['scene_accuracy'],r['crop_accuracy'],-r['max_base_margin'],r['min_gain'])) if eligible else None
    (train_dir/'selection.json').write_text(json.dumps(dict(candidates=search,selected=selected),indent=2))
    if selected is not None:
        cfg=dict(bundle['feature_config'],country_preprocessing=dict(recipe='portrait_canonical_gamma',gamma=.7,max_side=576,min_portrait_ratio=1.5))
        release=dict(bundle,pipeline=models[selected['name']],feature_config=cfg,schema='hog_hsv_svm_country',
            best_feature_recipe='enhanced_portrait_lighting',best_model_kind='linear_two_views',validation_accuracy=selected['crop_accuracy'],
            best_C=float(models[selected['name']].enhanced.named_steps['svm'].C),base_C=.1,
            validation_selection=selected,training_summary=json.loads((train_dir/'provenance.json').read_text()),
            evaluation_cache_directory=str(source.relative_to(ROOT)),
            source_country_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
            country_preprocessing_sha256=hashlib.sha256(Path(country_portrait_features.__file__).read_bytes()).hexdigest(),
            training_lighting_sha256=hashlib.sha256(Path(country_lighting.__file__).read_bytes()).hexdigest(),
            country_classifier_sha256=hashlib.sha256((ROOT/'hog_hsv_svm/country_classifier.py').read_bytes()).hexdigest())
        joblib.dump(release,train_dir/'classifier_candidate.joblib')
    (ROOT/'reports/training/selected.json').write_text(json.dumps(dict(directory=str(train_dir.relative_to(ROOT)),selected=selected),indent=2))
    print('SELECTED',selected,flush=True)

select_country()
country_selection=json.loads((ROOT/'reports/training/selected.json').read_text())
assert country_selection['selected'] is not None, 'No configuration passes validation acceptance'
```

<a id="cell-19"></a>
### Cell code 19: Báo cáo phân loại và ma trận nhầm lẫn

Nạp classifier ứng viên đã chọn và val_crop.npz, predict rồi đối chiếu target. CLASSES giữ thứ tự11 lớp. Có183/200 crop đúng và17 sai. classification_report làm tròn nên in0,92; giá trị chính xác là0,915. Hình confusion matrix được lưu và nhúng vào notebook.

```python
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

country_directory = ROOT / country_selection['directory']
selected_country = joblib.load(country_directory / 'classifier_candidate.joblib')
country_pipeline = selected_country['pipeline']
evaluation_directory = ROOT / selected_country['evaluation_cache_directory']
with np.load(evaluation_directory / 'val_crop.npz') as saved:
    validation_x, validation_y = saved['features'], saved['target']
validation_pred = country_pipeline.predict(validation_x)
print('Cấu hình đã chọn:', country_selection['selected'])
print(classification_report(validation_y, validation_pred, labels=CLASSES, zero_division=0))
fig, ax = plt.subplots(figsize=(10, 8))
ConfusionMatrixDisplay.from_predictions(validation_y, validation_pred, labels=CLASSES, ax=ax, xticks_rotation=90, colorbar=False)
ax.set_title('Validation crop — BB thật, không phải accuracy scene')
show_figure(fig, '06_validation_confusion.png')
errors = np.flatnonzero(validation_pred != validation_y)
print('Số crop validation sai:', len(errors), '/', len(validation_y))
```

<a id="cell-20"></a>
### Cell code 20: Nhóm annotation theo ảnh

Dùng defaultdict(list) để ánh xạ filename sang danh sách annotation của ảnh. Không gộp các bbox thành một khung lớn. Bước này giữ khả năng chấm với nhiều cờ thật trên cùng ảnh và tránh mất annotation thứ hai.

```python
from collections import defaultdict
from types import SimpleNamespace
def grouped(rows):
    result=defaultdict(list)
    for r in rows:result[r['file']].append(r)
    return result
```

<a id="cell-21"></a>
### Cell code 21: Nạp model nền và cache vùng ứng viên

Xác thực dataset, nạp localizer nền, embedding/quality và classifier nền. OUT, CACHE và BASE_CACHE lần lượt là báo cáo ứng viên, cache proposal và cache nền. Các dictionary giữ feature/dự đoán đã đọc để thử nhiều cấu hình không tính lại. GT ở đây phục vụ đánh giá, không truyền vào detect của ứng dụng.

```python
validate_inputs(DATA_SHA)
LOC_PATH=ROOT/'training_assets/baseline_localizer.joblib'
LOC_SHA=sha(LOC_PATH)
localizer_bundle=joblib.load(LOC_PATH)
assert localizer_bundle['training_data_sha256']==DATA_SHA
OUT=ROOT/'reports/localization'
OUT.mkdir(parents=True,exist_ok=True)
data=SimpleNamespace(splits=splits,load=load)
FEATURE_CONFIG=CFG;DATA_SHA256=DATA_SHA
coarse=localizer_bundle['coarse']
embedding_quality=joblib.load(ROOT/'training_assets/box_quality.joblib')
country=joblib.load(ROOT/'training_assets/baseline_classifier.joblib')['pipeline']
assert json.loads((ROOT/'reports/baseline/cache_provenance.json').read_text())['dataset_sha256']==DATA_SHA
BASE_CACHE=ROOT/'cache/baseline'
CACHE=ROOT/'cache/proposals';CACHE.mkdir(parents=True,exist_ok=True)
_eval_cases={};_eval_predictions={};_eval_quality={};_expanded_cases={};_expanded_predictions={};_eval_images={}
_evaluation_annotations=grouped(splits['val']+splits['test'])
_exp_folder=CACHE/'expanded';_exp_folder.mkdir(exist_ok=True)
```

<a id="cell-22"></a>
### Cell code 22: Trích đặc trưng cho vùng ứng viên

Nếu có cache nền, giữ các box cũ và thêm proposal ghép màu chưa trùng; nếu không thì sinh cả tập. Với mỗi box, lưu embedding, nhãn classifier nền, IoU lớn nhất với GT, cờ đúng end-to-end và coarse score. Box vẫn do thuật toán sinh; GT chỉ giúp chấm và lưu nhãn đánh giá.

```python
def prepare_scene(image,name,recs,path,base_path=None):
    if path.exists():return
    if base_path is not None and base_path.exists():
        with np.load(base_path) as saved:base={k:saved[k] for k in saved.files}
        existing={tuple(b) for b in base['boxes']}
        boxes=[b for b in localizer.paired_color_proposals(image) if tuple(b) not in existing]
    else:base=None;boxes=localizer.propose(image,coarse,96)
    if boxes:
        features=rt.candidate_features(image,boxes,CFG);embedded=embedding_quality['embedding'].transform(features)
        pred=country.predict(features);ious=np.max(np.stack([rt._bbox_iou_many(r['bbox'],boxes) for r in recs]),axis=0)
        correct=np.array([any(pred[j]==r['label'] and float(rt._bbox_iou_many(b,[r['bbox']])[0])>=.5 for r in recs) for j,b in enumerate(boxes)])
        extra=dict(boxes=np.array(boxes),embedded=embedded,country=pred,ious=ious,end_to_end=correct,
            coarse_scores=rt.candidate_coarse_scores(image,boxes,coarse))
        if base is not None:
            for key,value in extra.items():base[key]=np.concatenate([base[key],value])
        else:base=extra
    assert base is not None
    base['image_file']=np.array(name);np.savez(path,**base)
```

<a id="cell-23"></a>
### Cell code 23: Chuẩn bị cache đánh giá

Gộp theo ảnh, dùng hash filename làm tên NPZ, xử lý ảnh chưa có cache và in tiến độ. Test bị khóa trừ khi FLAG_FINAL_TEST=1. Hash filename không băm toàn bộ thuật toán; khi đổi công thức feature hoặc cách tạo box cần quản lý cache mới.

```python
def prepare_evaluation_cache(split):
    assert split=='val' or os.environ.get('FLAG_FINAL_TEST')=='1','Test is locked'
    folder=CACHE/split;folder.mkdir(exist_ok=True)
    for i,(name,recs) in enumerate(sorted(grouped(splits[split]).items())):
        key=hashlib.sha256(name.encode()).hexdigest()[:16]
        path=folder/(key+'.npz')
        if not path.exists():prepare_scene(load(name),name,recs,path,BASE_CACHE/split/(key+'.npz'))
        if (i+1)%40==0:print(split,'complete-color proposals',i+1,flush=True)
    return folder
```

<a id="cell-24"></a>
### Cell code 24: Kiểm tra mở rộng biên

Kiểm tra một box có thể mở biên hay không. Nếu không đổi thì lưu changed=False. Nếu đổi thì tính lại feature, PCA, quality, nhãn và IoU để thử tham số nhanh. Khóa cache dựa tên ảnh và chỉ số box; nó không tự phát hiện mọi thay đổi mã nguồn.

```python
def expanded_case(d,j):
    name=str(d['image_file']);key=(name,j)
    if key in _expanded_cases:return _expanded_cases[key]
    key_file=hashlib.sha256((name+':'+str(j)).encode()).hexdigest()[:20]
    path=_exp_folder/(key_file+'.npz')
    if path.exists():
        with np.load(path) as saved:result={k:saved[k] for k in saved.files}
        _expanded_cases[key]=result;return result
    if name not in _eval_images:_eval_images[name]=data.load(name)
    image=_eval_images[name];base=d['boxes'][j].tolist();box=list(rt.expanded_boundary(image,base))
    if box==base:
        result=dict(changed=np.array(False));_expanded_cases[key]=result;return result
    features=rt.candidate_features(image,[box],FEATURE_CONFIG);e=embedding_quality['embedding'].transform(features)
    q=float(np.clip(embedding_quality['box_quality'].predict(e)[0],0,1));pred=str(country.predict(features)[0])
    recs=_evaluation_annotations[name];ious=rt._bbox_iou_many(box,[r['bbox'] for r in recs])
    correct=any(pred==r['label'] and float(ious[k])>=.5 for k,r in enumerate(recs))
    result=dict(changed=np.array(True),bbox=np.array(box),embedded=e,quality=np.array(q),country=np.array(pred),
        iou=np.array(float(ious.max())),end_to_end=np.array(correct),
        coarse=np.array(float(rt.candidate_coarse_scores(image,[box],coarse)[0])))
    np.savez(path,**result);_expanded_cases[key]=result;return result
```

<a id="cell-25"></a>
### Cell code 25: Tính chỉ số IoU và độ chính xác toàn cảnh

Chấm margin, quality và coarse score, lọc ứng viên hợp lệ, chọn box và có thể dùng bản mở biên. Trả summary cùng từng dòng kết quả ảnh. Tính mean IoU, recall50/75, end-to-end và proposal oracle. Hàm không chạy đầy đủ bước compact boundary của localizer ứng dụng; phải giữ đúng phạm vi số liệu.

```python
def evaluate_cached(folder,verifier,min_margin=0.,rank='quality',coarse_weight=0.,complete_boundary=False):
    rows=[]
    for path in sorted(folder.glob('*.npz')):
        case_key=str(path)
        if case_key not in _eval_cases:
            with np.load(path) as saved:_eval_cases[case_key]={k:saved[k] for k in saved.files}
        d=_eval_cases[case_key];e=d['embedded'];key=(case_key,id(verifier))
        if key not in _eval_predictions:_eval_predictions[key]=verifier.decision_function(e)
        if case_key not in _eval_quality:_eval_quality[case_key]=np.clip(embedding_quality['box_quality'].predict(e),0,1)
        m=_eval_predictions[key];q=_eval_quality[case_key];eligible=np.flatnonzero(m>=min_margin)
        score=rt.ranking_scores(m,q,d['coarse_scores'],coarse_weight,rank)
        j=int(eligible[np.argmax(score[eligible])]) if len(eligible) else int(np.argmax(m))
        row=dict(file=str(d['image_file']),bbox=d['boxes'][j].tolist(),detected=bool(len(eligible)),
            country=str(d['country'][j]) if len(eligible) else None,iou=float(d['ious'][j]) if len(eligible) else 0.,
            end_to_end=bool(d['end_to_end'][j]) if len(eligible) else False,margin=float(m[j]),quality=float(q[j]),
            proposal_oracle_iou=float(d['ious'].max()),boundary_completed=False)
        if len(eligible) and complete_boundary:
            expanded=expanded_case(d,j)
            if bool(expanded['changed']):
                exp_key=(row['file'],j,id(verifier))
                if exp_key not in _expanded_predictions:_expanded_predictions[exp_key]=float(verifier.decision_function(expanded['embedded'])[0])
                em=_expanded_predictions[exp_key]
                if em>=min_margin and float(expanded['quality'])>=q[j]-.4:
                    row.update(bbox=expanded['bbox'].tolist(),country=str(expanded['country']),iou=float(expanded['iou']),
                        end_to_end=bool(expanded['end_to_end']),margin=em,quality=float(expanded['quality']),boundary_completed=True)
        rows.append(row)
    summary=dict(images=len(rows),mean_iou=float(np.mean([r['iou'] for r in rows])),
        recall_iou50=float(np.mean([r['iou']>=.5 for r in rows])),recall_iou75=float(np.mean([r['iou']>=.75 for r in rows])),
        end_to_end_accuracy=float(np.mean([r['end_to_end'] for r in rows])),
        proposal_recall_iou50=float(np.mean([r['proposal_oracle_iou']>=.5 for r in rows])))
    return summary,rows


val_folder=prepare_evaluation_cache('val')
```

<a id="cell-26"></a>
### Cell code 26: Chuẩn bị bộ hồi quy

Tạo thư mục regression và hàm thêm một ảnh phát triển với nhãn cùng bbox tham chiếu. Dữ liệu đi qua prepare_scene như các ảnh khác. Tọa độ có sẵn ở đây là GT để chấm, không phải bbox được model trả về do đọc trực tiếp nhãn.

```python
regression_folder=CACHE/'regression';regression_folder.mkdir(exist_ok=True)
def add_regression(image,box,label,name,base_path=None):
    _eval_images[name]=image;recs=[dict(bbox=list(box),label=label)];_evaluation_annotations[name]=recs
    key=hashlib.sha256(name.encode()).hexdigest()[:16]
    prepare_scene(image,name,recs,regression_folder/(key+'.npz'),base_path)
```

<a id="cell-27"></a>
### Cell code 27: Chọn trọng số bằng validation

Tạo5 kích thước ×2 phương pháp nội suy cho mỗi ảnh Việt Nam ngược sáng và Thái Lan, tổng20 trường hợp phát triển. Thử weight0,5 và0,6, áp ngưỡng end-to-end/recall/hồi quy và chọn cấu hình. Không fit lại verifier trong bước này.

```python
for filename,label,reference,widths in [
    ('vietnam_backlit.png','Vietnam',[260,98,391,221],(339,480,678,1024,1356)),
    ('thailand_waving_sky.png','Thailand',[170,228,512,513],(281,411,563,750,1126))]:
    original=cv2.imread(str(ROOT/'tests/fixtures'/filename))
    for method in ('area','lanczos'):
        for width in widths:
            height=round(original.shape[0]*width/original.shape[1])
            if method=='area':image=cv2.resize(original,(width,height),interpolation=cv2.INTER_AREA)
            else:image=cv2.cvtColor(np.array(Image.fromarray(cv2.cvtColor(original,cv2.COLOR_BGR2RGB)).resize((width,height),Image.Resampling.LANCZOS)),cv2.COLOR_RGB2BGR)
            box=np.array(reference)*np.array([width/original.shape[1],height/original.shape[0]]*2)
            name=f'regression/{label}_{method}_{width}'
            base_path=BASE_CACHE/'regression_backlit'/f'{method}_{width}.npz' if label=='Vietnam' else None
            add_regression(image,box,label,name,base_path)
verifier=localizer_bundle['verifier'];search=[]
for weight in (.5,.6):
    summary,rows=evaluate_cached(val_folder,verifier,0.,'foreground',weight,True)
    reg_summary,reg_rows=evaluate_cached(regression_folder,verifier,0.,'foreground',weight,True)
    candidate=dict(rank='foreground',coarse_weight=weight,**summary,regression_passed=all(r['end_to_end'] for r in reg_rows),
        regression_correct=sum(r['end_to_end'] for r in reg_rows),regression_total=len(reg_rows))
    search.append(candidate)
    (OUT/f'regression_weight_{weight}.json').write_text(json.dumps(reg_rows,indent=2))
    print('VALIDATION',candidate,flush=True)
eligible=[r for r in search if r['end_to_end_accuracy']>=.71 and r['recall_iou50']>=.795 and r['regression_passed']]
selected=max(eligible,key=lambda r:(r['end_to_end_accuracy'],r['recall_iou50'],r['mean_iou'])) if eligible else None
(OUT/'validation_selection.json').write_text(json.dumps(dict(candidates=search,selected=selected),indent=2))
print('SELECTED',selected,flush=True)
```

<a id="cell-28"></a>
### Cell code 28: Xuất ứng viên bộ định vị

Đóng gói từ model nền với cấu hình đã chọn, lưu candidate và validation report. Test chỉ chạy khi được bật và khóa hash/cấu hình. Candidate không tự thay model trong models/. Bundle xuất từ nền không tự mang mọi metadata thu gọn nền của model ứng dụng đang cài.

```python
if selected is not None:
    bundle=dict(localizer_bundle,schema='hog_hsv_svm_localizer',rank=selected['rank'],coarse_weight=selected['coarse_weight'],
        validation_selection=selected,proposal_revision='same_hue_pairs',source_localizer_sha256=LOC_SHA,
        localization_sha256=sha(Path(localizer.__file__)))
    joblib.dump(bundle,OUT/'localizer_candidate.joblib')
    summary,rows=evaluate_cached(val_folder,verifier,0.,selected['rank'],selected['coarse_weight'],True)
    (OUT/'validation_results.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2))
    if os.environ.get('FLAG_FINAL_TEST')=='1':
        lock=dict(selection=selected,localizer_sha256=sha(OUT/'localizer_candidate.joblib'),localization_sha256=sha(Path(localizer.__file__)),
            country_sha256=sha(ROOT/'training_assets/baseline_classifier.joblib'),dataset_sha256=DATA_SHA)
        lock_path=OUT/'selection_lock.json'
        if lock_path.exists():assert json.loads(lock_path.read_text())==lock
        else:lock_path.write_text(json.dumps(lock,indent=2))
        folder=prepare_evaluation_cache('test')
        summary,rows=evaluate_cached(folder,verifier,0.,selected['rank'],selected['coarse_weight'],True)
        report=dict(summary=summary,rows=rows,benchmark_note='Previously evaluated test split; not used to fit or select the candidate')
        (OUT/'test_results.json').write_text(json.dumps(report,indent=2));print('LOCKED BENCHMARK',summary,flush=True)
    else:print('Test deferred; installed model files unchanged.',flush=True)
else:print('No complete-color configuration passes acceptance. Keep the installed model.',flush=True)
print('Candidate localizer saved in', OUT, flush=True)
```

<a id="cell-29"></a>
### Cell code 29: Ảnh có nền, khung dự đoán và crop thực tế

Gọi localizer đã cài với ảnh gốc, cắt theo bbox dự đoán và dùng classifier được chọn ở cell13. Sau suy luận mới lấy GT để tính IoU/vẽ. Hiển thị ảnh gốc, GT xanh/pred đỏ và crop dự đoán. Ví dụ hiện tại là Malaysia, bbox[121,185,390,378], IoU0,7199. Đây là ảnh train minh họa.

```python
scene_localizer = localizer.FlagLocalizer(joblib.load(ROOT / 'models/flag_localizer.joblib'))
# Bộ định vị chỉ nhận ảnh có nền; classifier dùng crop theo khung dự đoán.
scene_result = scene_localizer.detect(sample_image)
scene_label = None
detected_crop = None
if scene_result['detected']:
    detected_crop = crop_flag(sample_image, scene_result['bbox'])
    detected_features = extract_country_views(detected_crop, selected_country['feature_config'])
    scene_label = str(country_pipeline.predict(detected_features[None, :])[0])

# Đọc nhãn thật sau suy luận để đối chiếu, không đưa vào model.
sample_truth = [r['bbox'] for r in splits['train'] if r['file'] == sample_record['file']]
sample_iou = float(rt._bbox_iou_many(scene_result['bbox'], sample_truth).max()) if scene_result['detected'] else 0.0
canvas = sample_image.copy()
for x1, y1, x2, y2 in sample_truth:
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 190, 0), 4)
if scene_result['detected']:
    x1, y1, x2, y2 = scene_result['bbox']
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
axes[0].imshow(cv2.cvtColor(sample_image, cv2.COLOR_BGR2RGB))
axes[0].set_title('1. Ảnh đầu vào có nền')
axes[1].imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
axes[1].set_title(f'2. Khung thật: xanh / dự đoán: đỏ\nIoU = {sample_iou:.3f}')
if detected_crop is not None:
    axes[2].imshow(cv2.cvtColor(detected_crop, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f'3. Crop theo khung dự đoán\nQuốc gia dự đoán: {scene_label}')
else:
    axes[2].text(0.5, 0.5, 'Không phát hiện được cờ', ha='center', va='center')
    axes[2].set_title('3. Kết quả định vị')
for ax in axes:
    ax.axis('off')
show_figure(fig, '07_localization.png')
print('Ảnh:', sample_record['file'])
print('Nhãn thật:', sample_record['label'], '| Nhãn dự đoán:', scene_label)
print('Bounding box thật:', sample_truth)
print('Bounding box dự đoán:', scene_result.get('bbox'), '| IoU:', round(sample_iou, 4))
print('Đây là ảnh train minh họa, không phải phép đo tổng quát hóa trên tập test.')
```

<a id="cell-30"></a>
### Cell code 30: Benchmark đã khóa khi được bật

Mã benchmark được định nghĩa trực tiếp trong cell, có khóa selection/model/dataset. Chỉ chạy khi FLAG_FINAL_TEST=1. Mặc định không chấm lại test và không cài đè model ứng dụng.

```python
def benchmark_country():
    from pathlib import Path
    import csv,hashlib,io,json,sys,zipfile
    from hog_hsv_svm.workflow import dataset_path, validate_inputs
    import cv2,joblib,numpy as np
    from threadpoolctl import threadpool_limits
    from hog_hsv_svm.country_portrait_features import features
    from hog_hsv_svm.features import _bbox_iou_many
    getattr(sys.stdout,'reconfigure',lambda **kw:None)(encoding='utf-8');threadpool_limits(4);cv2.setNumThreads(4)
    selection=json.loads((ROOT/'reports/training/selected.json').read_text())
    assert selection['selected'] is not None,'No candidate passed validation and every development case'
    out=ROOT/selection['directory'];path=out/'classifier_candidate.joblib';bundle=joblib.load(path);model=bundle['pipeline']
    dataset=dataset_path()
    lock=dict(selected=selection['selected'],classifier_sha256=sha(path),localizer_sha256=sha(ROOT/'models/flag_localizer.joblib'),
        feature_sha256=bundle['country_preprocessing_sha256'],dataset_sha256=sha(dataset))
    lock_path=out/'selection_lock.json'
    if lock_path.exists():assert json.loads(lock_path.read_text())==lock,'Locked release changed; do not retune on test'
    else:lock_path.write_text(json.dumps(lock,indent=2))
    data=zipfile.ZipFile(dataset);records=list(csv.DictReader(io.StringIO(data.read('test/_annotations.csv').decode('utf-8-sig'))))
    canonical={s.lower():s for s in bundle['classes']};annotations={}
    for r in records:annotations.setdefault('test/'+r['filename'],[]).append(r)
    cache=ROOT/bundle['evaluation_cache_directory']
    def load(name):return cv2.imdecode(np.frombuffer(data.read(name),np.uint8),cv2.IMREAD_COLOR)
    def prepare(split,cases):
        target=cache/(split+'.npz')
        if target.exists():
            with np.load(target) as saved:return saved['features'],saved['target']
        x=[];y=[]
        for i,(name,box,label) in enumerate(cases):
            im=load(name);a,b,c,d=box;x.append(features(im[b:d,a:c],bundle['feature_config']));y.append(label)
            if (i+1)%40==0:print(split,i+1,flush=True)
        x=np.stack(x);y=np.array(y,dtype=str);np.savez(target,features=x,target=y);return x,y
    previous=json.loads((ROOT/'reports/reference/test_results.json').read_text())['rows']
    x,_=prepare('test_scene',[(r['file'],r['bbox'],'') for r in previous]);pred=model.predict(x);rows=[]
    for r,label in zip(previous,pred):
        recs=annotations[r['file']];boxes=[[int(float(a[k])) for k in ('xmin','ymin','xmax','ymax')] for a in recs]
        overlaps=_bbox_iou_many(r['bbox'],boxes)
        correct=bool(r['detected'] and any(canonical[a['class'].lower()]==label and overlaps[i]>=.5 for i,a in enumerate(recs)))
        rows.append(dict(r,country=str(label) if r['detected'] else None,end_to_end=correct,
            previous_country=r['country'],previous_correct=r['end_to_end'],expected_countries=[canonical[a['class'].lower()] for a in recs],gt_boxes=boxes))
    gt_cases=[('test/'+r['filename'],[int(float(r[k])) for k in ('xmin','ymin','xmax','ymax')],canonical[r['class'].lower()]) for r in records]
    gx,gy=prepare('test_crop',gt_cases);gp=model.predict(gx)
    report=dict(scene_images=len(rows),scene_correct=sum(r['end_to_end'] for r in rows),scene_accuracy=float(np.mean([r['end_to_end'] for r in rows])),
        crop_samples=len(gy),crop_correct=int(np.sum(gp==gy)),crop_accuracy=float(np.mean(gp==gy)),
        fixed=sum(r['end_to_end'] and not r['previous_correct'] for r in rows),regressed=sum(not r['end_to_end'] and r['previous_correct'] for r in rows),
        localizer_changed=False,benchmark_note='Previously evaluated test split; not used to fit or select the final classifier',rows=rows)
    (out/'test_results.json').write_text(json.dumps(report,indent=2));(out/'test_failures.json').write_text(json.dumps([r for r in rows if not r['end_to_end']],indent=2))
    print('LOCKED BENCHMARK',{k:v for k,v in report.items() if k!='rows'},flush=True)

if os.environ.get('FLAG_FINAL_TEST') == '1':
    benchmark_country()
else:
    print('Ứng viên và báo cáo đã lưu; model ứng dụng giữ theo bản chốt trong models/.')
```

<a id="cell-31"></a>
### Cell code 31: Danh sách kết quả đã lưu

Ghi reports/last_notebook_summary.json với đường dẫn provenance, selection, validation, benchmark và figures. Đây chỉ là chỉ mục, không đóng gói dataset hay model. Benchmark có thể là file lịch sử nếu lần chạy không bật test; cần đọc log và phạm vi report để biết nó có vừa được đo lại không.

```python
summary_paths = {
    'training': str(train_directory / 'provenance.json'),
    'country_selection': str(country_directory / 'selection.json'),
    'localizer_validation': str(OUT / 'validation_results.json'),
    'country_benchmark': str(country_directory / 'test_results.json'),
    'figures': str(FIGURES),
}
(FIGURES.parent / 'last_notebook_summary.json').write_text(json.dumps(summary_paths, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(summary_paths, ensure_ascii=False, indent=2))
print('Các đường dẫn benchmark có thể là kết quả đã lưu trước đó nếu chưa bật --final-test.')
```

<a id="code-functions"></a>
## 14. Tra cứu từng hàm và lớp theo mã hiện tại

### File `hog_hsv_svm/workflow.py`

[Nguồn đầy đủ](hog_hsv_svm/workflow.py). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `dataset_path` — [dòng 10](hog_hsv_svm/workflow.py#L10)

```python
dataset_path()
```

Ưu tiên FLAG_DATASET, tiếp đến ZIP ở cha thư mục app rồi Downloads. Kiểm tra is_file nên không nhận trực tiếp một thư mục dataset Kaggle. Tồn tại file chưa bảo đảm đúng cấu trúc ZIP; bước đọc CSV kiểm tra điều đó tiếp.

#### `sha` — [dòng 20](hog_hsv_svm/workflow.py#L20)

```python
sha(path)
```

Băm SHA-256 theo block 8 Mi B để không giữ nguyên file lớn trong RAM. Chuỗi hex định danh bytes, không phải mã hóa để che giấu dữ liệu. Hai ZIP có cùng ảnh nhưng nén lại có thể khác hash.

#### `validate_inputs` — [dòng 28](hog_hsv_svm/workflow.py#L28)

```python
validate_inputs(dataset_sha)
```

Đối chiếu hash ZIP với provenance và các asset nền với manifest. Không tự kiểm tra mọi NPZ hay mọi source file, cũng không tự fit lại khi đổi dataset. Thay công thức/dữ liệu cần quản lý lại cache phù hợp.

#### `crop_flag` — [dòng 38](hog_hsv_svm/workflow.py#L38)

```python
crop_flag(image, bbox)
```

Cắt image[y 1: y 2, x 1: x 2]. Không tự clip hoặc tìm bbox. Caller phải đưa GT hợp lệ khi minh họa dữ liệu, hoặc bbox dự đoán đã clip khi suy luận.

### File `hog_hsv_svm/features.py`

[Nguồn đầy đủ](hog_hsv_svm/features.py). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `coarse_scores` — [dòng 22](hog_hsv_svm/features.py#L22)

```python
coarse_scores(coarse, features)
```

Đầu vào là bundle coarse và ma trận 1430 chiều. Chuẩn hóa margin bằng margin_scale, clip và sigmoid; trộn 25% điểm foreground với 75% quality. Trả điểm mỗi cửa sổ. n_jobs của quality đổi theo số mẫu để giảm overhead, không làm thành một thuật toán học mới.

#### `propose` — [dòng 29](hog_hsv_svm/features.py#L29)

```python
propose(image, coarse, budget=96)
```

Thu nhỏ ảnh, sinh cửa sổ và chấm coarse. Chọn các vùng điểm cao nhưng không quá trùng, sau đó thêm contour màu và toàn ảnh, đổi về tọa độ gốc và loại trùng. Budget 96 chỉ giới hạn giai đoạn chọn cửa sổ thô, không giới hạn cứng mọi proposal sau bổ sung.

Ghi chú trực tiếp trong source:

> Diverse learned windows plus color components, without a country-specific mask.

#### `candidate_features` — [dòng 60](hog_hsv_svm/features.py#L60)

```python
candidate_features(image, boxes, config)
```

Nhận ảnh, list box và cấu hình. Trả ma trận(K,11988); trường hợp rỗng trả(0,11988). Nhánh batch chỉ chạy khi đủ 8 box và đúng cấu hình được hỗ trợ. Các cấu hình khác dùng scalar, tránh âm thầm tính theo tham số mặc định khi người dùng đã đổi config.

#### `_batch_candidate_features` — [dòng 75](hog_hsv_svm/features.py#L75)

```python
_batch_candidate_features(image, boxes)
```

Tạo tensor crop, tính gradient và HOG hai mức, rồi HSV qua bincount có offset theo ảnh. Offset ngăn pixel của mẫu này cộng vào histogram mẫu khác. Ghép đúng layout 11988 và giữ thứ tự box. Bản batch được kiểm tra với bản scalar để tránh đổi công thức khi tối ưu tốc độ.

Ghi chú trực tiếp trong source:

> Vectorize the sa me HOG/HSV for mu la; preserve the scalar feature layout.

#### `candidate_coarse_scores` — [dòng 121](hog_hsv_svm/features.py#L121)

```python
candidate_coarse_scores(image, boxes, coarse)
```

Đổi các box trên ảnh gốc sang hệ tọa độ ảnh nhỏ, trích feature 1430 và gọi coarse_scores. Dùng lại được cho khung đã có và khung sau chỉnh biên, không chỉ cửa sổ sinh ban đầu.

#### `ranking_scores` — [dòng 127](hog_hsv_svm/features.py#L127)

```python
ranking_scores(margin, quality, coarse, weight, kind)
```

Tính điểm trộn giữa primary và coarse. Primary là sigmoid margin nếu kind=foreground, ngược lại là quality. Hàm không lọc margin âm; caller phải tạo eligible riêng. Điểm xếp hạng khác điều kiện chấp nhận một vùng là cờ.

#### `expanded_boundary` — [dòng 132](hog_hsv_svm/features.py#L132)

```python
expanded_boundary(image, box)
```

Đổi box về ảnh nhỏ, gọi complete_boundary rồi đổi về ảnh gốc và clip. Chỉ trả đề xuất mở biên. Caller phải chấm lại margin/quality trước khi dùng nó làm kết quả cuối.

#### `BaseFlagLocalizer` — [dòng 139](hog_hsv_svm/features.py#L139)

Lớp Python; các phương thức được liệt kê ngay sau mục này.

Bao bundle mô hình nền, có giao diện detect và score_features. detect giới hạn luồng rồi gọi _detect. Lớp FlagLocalizer ở module localization kế thừa giao diện, bổ sung proposal ghép màu và bước thu gọn nền.

#### `BaseFlagLocalizer.__init__` — [dòng 140](hog_hsv_svm/features.py#L140)

```python
__init__(self, bundle)
```

Lưu bundle và training_summary. Không gọi fit; các estimator đã được học trước khi serialize. Tạo đối tượng wrapper không phải huấn luyện lại các model trong bundle.

#### `BaseFlagLocalizer.score_features` — [dòng 144](hog_hsv_svm/features.py#L144)

```python
score_features(self, features)
```

Gọi decision_function của verifier. Đầu vào cần đúng không gian của verifier, tức embedding 128 chiều trong bundle hiện tại. Hàm không tự biến đổi vector 11988; đường detect gọi embedding.transform trước bước này.

#### `BaseFlagLocalizer.detect` — [dòng 147](hog_hsv_svm/features.py#L147)

```python
detect(self, image, return_candidates=False)
```

Bọc _detect trong threadpool_limits(4). Không nhận GT, nhãn quốc gia hay tên ảnh để quyết định khung. return_candidates chỉ điều khiển dữ liệu chẩn đoán được trả thêm.

#### `BaseFlagLocalizer._detect` — [dòng 151](hog_hsv_svm/features.py#L151)

```python
_detect(self, image, return_candidates=False)
```

Thực hiện proposal, feature, PCA, margin/quality, lọc và xếp hạng, rồi thử mở biên. Nếu không có ứng viên đạt margin, trả detected=False dù có thể kèm box tốt nhất để chẩn đoán. Đường nền này không chạy compact boundary.

#### `_bbox_iou_many` — [dòng 209](hog_hsv_svm/features.py#L209)

```python
_bbox_iou_many(box: list[float] | tuple[float, ...], boxes: Any) -> np.ndarray
```

Tính IoU một box với nhiều box bằng NumPy. Chặn phần giao âm về 0 và mẫu số nhỏ để tránh chia 0; mảng rỗng trả mảng rỗng. Không cộng 1 vào chiều rộng/cao, nhất quán với cách cắt ảnh của Python.

#### `_clip_box` — [dòng 220](hog_hsv_svm/features.py#L220)

```python
_clip_box(box: list[float] | tuple[float, ...] | np.ndarray, width: int, height: int) -> tuple[int, int, int, int]
```

Làm tròn và ràng tọa độ trong ảnh, bảo đảm góc dưới phải lớn hơn góc trên trái ít nhất 1 pixel. Trả tuple số nguyên để crop và loại trùng. Hàm không tìm lá cờ, chỉ chuẩn hóa một box đã có.

#### `_resize_for_localization` — [dòng 232](hog_hsv_svm/features.py#L232)

```python
_resize_for_localization(image: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]
```

Chỉ thu ảnh nếu cạnh dài vượt 480, không phóng ảnh nhỏ. Trả ảnh nhỏ và hai hệ số đổi tọa độ lấy từ kích thước thực sau làm tròn. Dùng riêng scale theo x/y tránh sai nhỏ do resize làm tròn.

#### `_localization_features` — [dòng 243](hog_hsv_svm/features.py#L243)

```python
_localization_features(crop: np.ndarray) -> np.ndarray
```

Đường scalar 1430 chiều cho chấm thô: HOG1260 và HSV170 trên ảnh 64 × 48. Hai nhóm chuẩn hóa L2 riêng, màu nhân 2. Nó không trả vector 11988 của bộ chấm chi tiết.

#### `_extract_loc_chunk` — [dòng 276](hog_hsv_svm/features.py#L276)

```python
_extract_loc_chunk(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray
```

Đường batch của feature 1430. Tạo tensor xám/HSV, vector hóa HOG và histogram; grid 1 được tính từ tổng bốn góc phần tư. Chuẩn hóa, ghép và kiểm tra sai khác số thực với bản scalar.

Ghi chú trực tiếp trong source:

> Trích đặc trưng định vị HOG (64 x 48) + HSV grid (1,2) theo batch cho một nhóm cửa sổ.
>
> Giữ đúng công thức toán học như `localization_features` trong notebook
> (sai khác < 1 e-7), đồng thời vector hóa toàn bộ phép tính theo lô.

#### `_window_feature_matrix` — [dòng 386](hog_hsv_svm/features.py#L386)

```python
_window_feature_matrix(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray
```

Không có box thì trả(0,1430); ít hơn 64 box dùng một chunk; nhiều hơn chia tối đa 4 chunk cho ThreadPoolExecutor. map giữ thứ tự chunk, concatenate khôi phục đúng thứ tự hàng so với danh sách box.

#### `_generate_localization_windows` — [dòng 403](hog_hsv_svm/features.py#L403)

```python
_generate_localization_windows(image: np.ndarray) -> list[tuple[int, int, int, int]]
```

Sinh cửa sổ theo diện tích/tỉ lệ, dùng integral image màu/cạnh để ưu tiên, thêm contour và padding, toàn ảnh, loại trùng rồi giới hạn 6500. Đây là khâu tạo giả thuyết, chưa phải kết luận đã phát hiện cờ.

#### `_normalize_hog_cfg` — [dòng 476](hog_hsv_svm/features.py#L476)

```python
_normalize_hog_cfg(raw_cfg: dict[str, Any], default_cfg: dict[str, Any]) -> dict[str, Any]
```

Ghép config với mặc định và đổi các trường cell/block từ list JSON sang tuple. Việc chuẩn hóa cấu trúc giúp truyền vào HOG và so sánh cấu hình khi quyết định có dùng nhánh batch tối ưu không.

#### `extract_spatial_hsv` — [dòng 486](hog_hsv_svm/features.py#L486)

```python
extract_spatial_hsv(image_bgr: np.ndarray, image_size: tuple[int, int]=HOG_DEFAULT_IMAGE_SIZE, hsv_bins: tuple[int, int, int]=HSV_DEFAULT_BINS, hsv_grids: tuple[int, ...]=HSV_DEFAULT_GRIDS, hsv: np.ndarray | None=None) -> np.ndarray
```

Dùng HSV đã chuẩn bị nếu caller truyền, nếu không tự resize/chuyển màu. Duyệt grid, row, col, channel, tính và L1 từng histogram. Trả 1050 chiều mặc định; không dùng mask Hue, căn histogram hoặc chia theo grid như enhanced.

Ghi chú trực tiếp trong source:

> Trích histogram HSV riêng từng kênh trên các vùng không gian.

#### `extract_enhanced_hsv` — [dòng 516](hog_hsv_svm/features.py#L516)

```python
extract_enhanced_hsv(hsv: np.ndarray, hsv_bins: tuple[int, int, int]=HSV_DEFAULT_BINS, hsv_grids: tuple[int, ...]=HSV_DEFAULT_GRIDS, joint_bins: tuple[int, int]=HSV_DEFAULT_JOINT_BINS, hue_min_s: int=HSV_DEFAULT_HUE_MIN_S, hue_min_v: int=HSV_DEFAULT_HUE_MIN_V) -> np.ndarray
```

Mỗi vùng tính H có mask, S, V, joint H–S và joint S–V; L1, căn và chia grid rồi ghép 3738 số. Chỉ histogram Hue một chiều dùng mask S/V. Không diễn giải nó thành xóa màu trắng khỏi mọi đặc trưng.

Ghi chú trực tiếp trong source:

> Trích histogram HSV mở rộng (mask Hue + 2 D H-S, S-V + căn bậc hai).

#### `extract_hog_hsv_features` — [dòng 560](hog_hsv_svm/features.py#L560)

```python
extract_hog_hsv_features(image_bgr: np.ndarray, feature_config: dict[str, Any] | None=None) -> np.ndarray
```

Hàm một góc nhìn: đọc cấu hình, resize 128 × 96, đổi xám/HSV và ghép HOG fine, HSV baseline, HOG coarse, HSV enhanced. Trả float32 có 11988 chiều. Không fit, không chọn nhãn và không tự tạo vector hai góc nhìn.

Ghi chú trực tiếp trong source:

> Trích vector đặc trưng 11988 chiều (hog_fine, hsv_baseline, hog_coarse, hsv_enhanced).

#### `_complete_color_boundary` — [dòng 594](hog_hsv_svm/features.py#L594)

```python
_complete_color_boundary(image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]
```

Một tiện ích mở biên dựa mask S/V rộng còn trong module. Đường expanded_boundary của bản chốt gọi complete_boundary, không gọi trực tiếp hàm có tiền tố gạch dưới này. Cần lần theo call graph để phân biệt mã đang dùng và tiện ích nền.

#### `complete_boundary` — [dòng 646](hog_hsv_svm/features.py#L646)

```python
complete_boundary(image, box)
```

Quét tâm Hue trong ROI nới rộng, xét thành phần có diện tích/giao với lõi đủ lớn, không dính quá nhiều mép và cho khung mới tăng hợp lý. Trả đề xuất mở biên dựa hình học/màu, không đọc quốc gia.

Ghi chú trực tiếp trong source:

> Recover connected flag-colored material without join ing all foliage/poles.
>
> Hue bins cover the en ti re hue circle. No country or image lo cat ion is used.
> The caller must verify the expanded crop with the learned models.

### File `hog_hsv_svm/localization.py`

[Nguồn đầy đủ](hog_hsv_svm/localization.py). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `paired_color_proposals` — [dòng 14](hog_hsv_svm/localization.py#L14)

```python
paired_color_proposals(image)
```

Ghép hai mảng cùng màu theo điều kiện độ rộng/cao, phần chồng và khoảng cách tương thích dải ngang/dọc. Thêm 5% lề, đổi về ảnh gốc và loại trùng. Box ghép vẫn phải qua model cờ/nền và xếp hạng.

#### `propose` — [dòng 47](hog_hsv_svm/localization.py#L47)

```python
propose(image, coarse, budget=96)
```

Hợp nhất proposal nền với proposal ghép cặp, loại trùng nhưng giữ thứ tự. Các ứng viên bổ sung đi qua cùng feature/PCA/verifier như những ứng viên khác.

#### `FlagLocalizer` — [dòng 51](hog_hsv_svm/localization.py#L51)

Lớp Python; các phương thức được liệt kê ngay sau mục này.

Lớp localizer dùng trong ứng dụng, kế thừa giao diện của BaseFlagLocalizer và ghi đè _detect. Giữ kiểm tra mở biên, thêm proposal ghép màu và compact boundary theo cờ trong bundle.

#### `FlagLocalizer._detect` — [dòng 52](hog_hsv_svm/localization.py#L52)

```python
_detect(self, image, return_candidates=False)
```

Đường cuối: proposal hợp, feature 11988, PCA 128, margin/quality, eligible/ranking, mở biên và có thể thu gọn nền. Trả bbox, detected, foreground_margin, quality, localization_score và cờ điều chỉnh biên. GT không là tham số.

#### `compact_boundary_candidates` — [dòng 95](hog_hsv_svm/localization.py#L95)

```python
compact_boundary_candidates(image, box)
```

Sinh box thu gọn chỉ khi có bằng chứng màu nền ở phần bỏ đi, đủ 90% đồng thuận và ít nhất 2 mép, đồng thời giữ 55–80% diện tích khung cũ. Trả box cùng evidence; chưa được coi là khung cuối trước kiểm tra model.

Ghi chú trực tiếp trong source:

> Keep a substantial fabric component only when discarded borders agree in hue.

#### `refine_compact_boundary` — [dòng 150](hog_hsv_svm/localization.py#L150)

```python
refine_compact_boundary(image, box, bundle, previous_quality)
```

Chấm lại các box thu gọn bằng feature/PCA/verifier/quality. Margin phải đạt ngưỡng và quality không giảm quá 0,08. Chọn quality rồi margin, tính lại ranking; không có ứng viên đạt thì trả None để giữ khung trước đó.

### File `hog_hsv_svm/country_lighting.py`

[Nguồn đầy đủ](hog_hsv_svm/country_lighting.py). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `foreground_gamma` — [dòng 13](hog_hsv_svm/country_lighting.py#L13)

```python
foreground_gamma(image, gamma=0.7, max_side=576, min_portrait_ratio=1.5)
```

Chỉ xử lý crop dựng dọc đủ lớn. GrabCut 5 vòng/seed 42, mask giữ 10–98%, gamma 0,7 và thay nền bằng median tiền cảnh. Nếu điều kiện không đạt, trả chính ảnh cũ để caller biết không có góc nhìn mới.

#### `features` — [dòng 34](hog_hsv_svm/country_lighting.py#L34)

```python
features(image, config)
```

Ghép feature gốc với feature sau foreground_gamma trực tiếp. Khác module portrait, hàm không luôn chuẩn hóa crop dựng dọc nhỏ lên cạnh dài 576 trước GrabCut. Đây là tiện ích hai góc nhìn, không phải đường cuối được app chọn khi có country_preprocessing.

#### `LightingViewSVM` — [dòng 43](hog_hsv_svm/country_lighting.py#L43)

Lớp Python; các phương thức được liệt kê ngay sau mục này.

Wrapper thí nghiệm dùng cùng pipeline nền chấm hai nửa đặc trưng. So sánh gain/limit để chọn nhánh; không có SVM bổ sung riêng. Khác AdaptedLightingSVM của classifier đã chốt.

#### `LightingViewSVM.__init__` — [dòng 44](hog_hsv_svm/country_lighting.py#L44)

```python
__init__(self, base, min_gain=0.0, max_base_margin=0.0)
```

Wrapper thí nghiệm dùng cùng pipeline nền chấm hai nửa đặc trưng. So sánh gain/limit để chọn nhánh; không có SVM bổ sung riêng. Khác AdaptedLightingSVM của classifier đã chốt.

#### `LightingViewSVM.decision_function` — [dòng 48](hog_hsv_svm/country_lighting.py#L48)

```python
decision_function(self, x)
```

Kiểm tra ma trận 23976 cột, tách hai nửa và chấm bằng cùng base. Điều kiện so sánh max điểm quyết định lấy cả vector điểm của góc nhìn nào. Không cộng hay lấy trung bình hai vector.

#### `LightingViewSVM.predict` — [dòng 55](hog_hsv_svm/country_lighting.py#L55)

```python
predict(self, x)
```

Wrapper thí nghiệm dùng cùng pipeline nền chấm hai nửa đặc trưng. So sánh gain/limit để chọn nhánh; không có SVM bổ sung riêng. Khác AdaptedLightingSVM của classifier đã chốt.

### File `hog_hsv_svm/country_portrait_features.py`

[Nguồn đầy đủ](hog_hsv_svm/country_portrait_features.py). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `features` — [dòng 8](hog_hsv_svm/country_portrait_features.py#L8)

```python
features(image, config)
```

Tạo góc gốc 11988; crop dựng dọc được đưa về cạnh dài 576 rồi foreground_gamma. Nếu không đổi, lặp lại góc gốc; nếu đổi, ghép feature ảnh mới. Kết quả 23976 chiều phục vụ wrapper quốc gia.

### File `hog_hsv_svm/country_classifier.py`

[Nguồn đầy đủ](hog_hsv_svm/country_classifier.py). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `AdaptedLightingSVM` — [dòng 5](hog_hsv_svm/country_classifier.py#L5)

Lớp Python; các phương thức được liệt kê ngay sau mục này.

Wrapper cuối dùng pipeline nền và pipeline bổ sung. Constructor kiểm tra thứ tự classes_, khai báo 23976 chiều; decision_function chọn nhánh; predict lấy argmax và ánh xạ tên lớp.

#### `AdaptedLightingSVM.__init__` — [dòng 6](hog_hsv_svm/country_classifier.py#L6)

```python
__init__(self, base, enhanced, min_gain=0.0, max_base_margin=0.0)
```

Lưu hai estimator cùng gain/limit, chặn trường hợp hai model có thứ tự lớp khác nhau. Không fit hoặc chỉnh trọng số ở constructor. Toàn bộ học diễn ra trong các bước trước khi đóng gói.

#### `AdaptedLightingSVM.decision_function` — [dòng 11](hog_hsv_svm/country_classifier.py#L11)

```python
decision_function(self, x)
```

Base chấm nửa đầu, enhanced chấm nửa sau. Cổng gồm hai góc thực sự khác nhau, điểm gốc dưới limit và điểm mới tăng ít nhất gain. np.where chọn nguyên hàng điểm của nhánh phù hợp.

#### `AdaptedLightingSVM.predict` — [dòng 19](hog_hsv_svm/country_classifier.py#L19)

```python
predict(self, x)
```

Chọn chỉ số argmax trên điểm được decision_function trả rồi tra classes_. Không đọc nhãn thật, tên ảnh hay màu theo một quy tắc gán tên quốc gia.

### File `scripts/train_country.py`

[Nguồn đầy đủ](hog_hsv_svm/flag_recognition.ipynb). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `main` — [dòng 18](hog_hsv_svm/flag_recognition.ipynb)

```python
main()
```

Đọc train và xác thực nguồn, tạo/tải feature tăng cường, chọn nhãn nền không rỗng, transform bằng preprocessor giữ nguyên rồi fit các C chưa có. Ghi provenance/latest. Không chọn tham số theo test và không cài đè hai model ứng dụng.

### File `scripts/evaluate_country.py`

[Nguồn đầy đủ](hog_hsv_svm/flag_recognition.ipynb). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `main` — [dòng 14](hog_hsv_svm/flag_recognition.ipynb)

```python
main()
```

Tạo/tải cache crop GT, scene tham chiếu và regression bằng hai góc nhìn; thử LightingViewSVM trên pipeline nền. Các khung validation đọc từ report tham chiếu, không phải đo lại đủ mọi bước định vị hiện tại trên 200 ảnh.

### File `scripts/select_country.py`

[Nguồn đầy đủ](hog_hsv_svm/flag_recognition.ipynb). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `main` — [dòng 12](hog_hsv_svm/flag_recognition.ipynb)

```python
main()
```

Từ feature validation/regression và các SVM đã train, xét 16 wrapper theo ngưỡng và tie-breaker. Xuất candidate, cấu hình, nguồn train/evaluation và hash source. Chọn model ở đây khác việc gọi fit trong train_country.

### File `scripts/benchmark_country.py`

[Nguồn đầy đủ](hog_hsv_svm/flag_recognition.ipynb). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `sha` — [dòng 12](hog_hsv_svm/flag_recognition.ipynb)

```python
sha(path)
```

Băm file bằng read_bytes để khóa benchmark. Có cùng ý nghĩa định danh bytes như workflow.sha nhưng đọc cả file một lần, nên dùng nhiều RAM hơn với file lớn.

#### `main` — [dòng 15](hog_hsv_svm/flag_recognition.ipynb)

```python
main()
```

Đọc selection/candidate/dataset, kiểm tra lock rồi chấm test trên crop GT và khung tham chiếu. Có thể dùng feature cache. Ghi summary, từng dòng ảnh và lỗi; không dùng test để chọn lại gain, limit hoặc C.

### File `scripts/run_training_notebook.py`

[Nguồn đầy đủ](hog_hsv_svm/flag_recognition.ipynb). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `Tee` — [dòng 14](hog_hsv_svm/flag_recognition.ipynb)

Lớp Python; các phương thức được liệt kê ngay sau mục này.

Text stream ghi đồng thời ra con so le, bộ capture và log đĩa. Cho phép vừa xem tiến độ thật vừa lưu chữ vào output notebook. Hàm reconfigure chuyển tiếp nếu stream hỗ trợ, giúp chạy khác môi trường.

#### `Tee.__init__` — [dòng 15](hog_hsv_svm/flag_recognition.ipynb)

```python
__init__(self, stream, capture, log)
```

Text stream ghi đồng thời ra con so le, bộ capture và log đĩa. Cho phép vừa xem tiến độ thật vừa lưu chữ vào output notebook. Hàm reconfigure chuyển tiếp nếu stream hỗ trợ, giúp chạy khác môi trường.

#### `Tee.write` — [dòng 16](hog_hsv_svm/flag_recognition.ipynb)

```python
write(self, value)
```

Text stream ghi đồng thời ra con so le, bộ capture và log đĩa. Cho phép vừa xem tiến độ thật vừa lưu chữ vào output notebook. Hàm reconfigure chuyển tiếp nếu stream hỗ trợ, giúp chạy khác môi trường.

#### `Tee.flush` — [dòng 19](hog_hsv_svm/flag_recognition.ipynb)

```python
flush(self)
```

Text stream ghi đồng thời ra con so le, bộ capture và log đĩa. Cho phép vừa xem tiến độ thật vừa lưu chữ vào output notebook. Hàm reconfigure chuyển tiếp nếu stream hỗ trợ, giúp chạy khác môi trường.

#### `Tee.reconfigure` — [dòng 20](hog_hsv_svm/flag_recognition.ipynb)

```python
reconfigure(self, **kwargs)
```

Text stream ghi đồng thời ra con so le, bộ capture và log đĩa. Cho phép vừa xem tiến độ thật vừa lưu chữ vào output notebook. Hàm reconfigure chuyển tiếp nếu stream hỗ trợ, giúp chạy khác môi trường.

#### `main` — [dòng 24](hog_hsv_svm/flag_recognition.ipynb)

```python
main()
```

Đọc JSON, tạo namespace, compile/exec từng cell code, capture chữ, nhúng PNG mới qua base 64 và lưu sau mỗi cell. Khi lỗi lưu traceback rồi dừng. --from-code-cell không khôi phục namespace cũ; chỉ bỏ qua cell trước nên không dùng tùy tiện cho cell cần biến đã tạo ở đầu.

### File `scripts/verify_release.py`

[Nguồn đầy đủ](hog_hsv_svm/flag_recognition.ipynb). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `main` — [dòng 13](hog_hsv_svm/flag_recognition.ipynb)

```python
main()
```

Chạy 11 cờ tham chiếu và 4 fixture, đối chiếu detected/nhãn/bbox với expected_predictions.json. Chạy mặc định mới là so sánh. --record ghi baseline nên chỉ dùng khi có chủ đích xác lập mốc đã kiểm chứng, không dùng để che một thay đổi sai.

### File `app.py`

[Nguồn đầy đủ](app.py). Các số dòng dưới lấy từ file này lúc dựng tài liệu.

#### `_hog_source_sha256` — [dòng 57](app.py#L57)

```python
_hog_source_sha256(name)
```

Băm bytes file Python của module đã import để đối chiếu metadata model. Đây là một helper ngắn, không phải bộ ghép/nạp code từ các cell notebook.

#### `_hog_get_module` — [dòng 61](app.py#L61)

```python
_hog_get_module(name)
```

Trả module đã có trong sys.modules, chủ yếu cho tiện ích và kiểm thử. Không tạo module từ chuỗi code và không thực thi notebook khi app khởi động.

#### `ResNetFlagLocalizer` — [dòng 149](app.py#L149)

Lớp Python; các phương thức được liệt kê ngay sau mục này.

Backbone ResNet chung cho hai head: phân loại và hồi quy box. Box head qua sigmoid rồi ghép vị trí/kích thước thành hai góc chuẩn hóa. Nhánh này là phương pháp khác; không thuộc bước fit HOG trong notebook hiện tại.

Ghi chú trực tiếp trong source:

> Mô hình ResNet-18 hai nhánh (phân loại + định vị) khớp với notebook huấn luyện.

#### `ResNetFlagLocalizer.__init__` — [dòng 152](app.py#L152)

```python
__init__(self, backbone: nn.Module, channels: int, n_classes: int, dropout: float=0.2) -> None
```

Backbone ResNet chung cho hai head: phân loại và hồi quy box. Box head qua sigmoid rồi ghép vị trí/kích thước thành hai góc chuẩn hóa. Nhánh này là phương pháp khác; không thuộc bước fit HOG trong notebook hiện tại.

#### `ResNetFlagLocalizer.forward` — [dòng 179](app.py#L179)

```python
forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]
```

Chạy backbone, classifier, regressor; sigmoid bốn số thành vị trí tương đối và size. top_left=position×(1−size), bottom_right=top_left+size. Trả logits quốc gia và box chuẩn hóa, không trả IoU thật.

#### `make_model` — [dòng 197](app.py#L197)

```python
make_model(n_classes: int, pretrained: bool=False, dropout: float=0.2) -> ResNetFlagLocalizer
```

Tạo ResNet 18, bỏ avgpool/fc của backbone và gắn hai head của ResNetFlagLocalizer. Tham số pretrained chỉ quyết định khởi tạo weights backbone; load checkpoint đã học là bước riêng trong loader.

Ghi chú trực tiếp trong source:

> Khởi tạo ResNetFlagLocalizer dùng backbone ResNet-18 (bỏ AvgPool và F C cuối).

#### `_bbox_iou_many` — [dòng 215](app.py#L215)

```python
_bbox_iou_many(box: list[float] | tuple[float, ...], boxes: Any) -> np.ndarray
```

Tính IoU một box với nhiều box bằng NumPy. Chặn phần giao âm về 0 và mẫu số nhỏ để tránh chia 0; mảng rỗng trả mảng rỗng. Không cộng 1 vào chiều rộng/cao, nhất quán với cách cắt ảnh của Python.

#### `_clip_box` — [dòng 227](app.py#L227)

```python
_clip_box(box: list[float] | tuple[float, ...] | np.ndarray, width: int, height: int) -> tuple[int, int, int, int]
```

Làm tròn và ràng tọa độ trong ảnh, bảo đảm góc dưới phải lớn hơn góc trên trái ít nhất 1 pixel. Trả tuple số nguyên để crop và loại trùng. Hàm không tìm lá cờ, chỉ chuẩn hóa một box đã có.

#### `_resize_for_localization` — [dòng 240](app.py#L240)

```python
_resize_for_localization(image: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]
```

Chỉ thu ảnh nếu cạnh dài vượt 480, không phóng ảnh nhỏ. Trả ảnh nhỏ và hai hệ số đổi tọa độ lấy từ kích thước thực sau làm tròn. Dùng riêng scale theo x/y tránh sai nhỏ do resize làm tròn.

#### `_localization_features` — [dòng 252](app.py#L252)

```python
_localization_features(crop: np.ndarray) -> np.ndarray
```

Đường scalar 1430 chiều cho chấm thô: HOG1260 và HSV170 trên ảnh 64 × 48. Hai nhóm chuẩn hóa L2 riêng, màu nhân 2. Nó không trả vector 11988 của bộ chấm chi tiết.

#### `_extract_loc_chunk` — [dòng 286](app.py#L286)

```python
_extract_loc_chunk(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray
```

Đường batch của feature 1430. Tạo tensor xám/HSV, vector hóa HOG và histogram; grid 1 được tính từ tổng bốn góc phần tư. Chuẩn hóa, ghép và kiểm tra sai khác số thực với bản scalar.

Ghi chú trực tiếp trong source:

> Trích đặc trưng định vị HOG (64 x 48) + HSV grid (1,2) theo batch cho một nhóm cửa sổ.
>
> Giữ đúng công thức toán học như `localization_features` trong notebook
> (sai khác < 1 e-7), đồng thời vector hóa toàn bộ phép tính theo lô.

#### `_window_feature_matrix` — [dòng 397](app.py#L397)

```python
_window_feature_matrix(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray
```

Không có box thì trả(0,1430); ít hơn 64 box dùng một chunk; nhiều hơn chia tối đa 4 chunk cho ThreadPoolExecutor. map giữ thứ tự chunk, concatenate khôi phục đúng thứ tự hàng so với danh sách box.

#### `_generate_localization_windows` — [dòng 415](app.py#L415)

```python
_generate_localization_windows(image: np.ndarray) -> list[tuple[int, int, int, int]]
```

Sinh cửa sổ theo diện tích/tỉ lệ, dùng integral image màu/cạnh để ưu tiên, thêm contour và padding, toàn ảnh, loại trùng rồi giới hạn 6500. Đây là khâu tạo giả thuyết, chưa phải kết luận đã phát hiện cờ.

#### `_complete_color_boundary` — [dòng 489](app.py#L489)

```python
_complete_color_boundary(image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]
```

Một tiện ích mở biên dựa mask S/V rộng còn trong module. Đường expanded_boundary của bản chốt gọi complete_boundary, không gọi trực tiếp hàm có tiền tố gạch dưới này. Cần lần theo call graph để phân biệt mã đang dùng và tiện ích nền.

#### `HogFlagLocalizer` — [dòng 541](app.py#L541)

Lớp Python; các phương thức được liệt kê ngay sau mục này.

Lớp nền/tương thích còn trong app, khác lớp localization.FlagLocalizer mà loader chọn cho bundle chốt. Khi trình bày tham số đang chạy cần lần theo loader và schema, không lấy mọi trường của lớp nền làm cấu hình cuối.

Ghi chú trực tiếp trong source:

> Bộ định vị HOG + HSV + LinearSVC + ExtraTrees khớp với notebook huấn luyện.

#### `HogFlagLocalizer.__init__` — [dòng 544](app.py#L544)

```python
__init__(self) -> None
```

Lớp nền/tương thích còn trong app, khác lớp localization.FlagLocalizer mà loader chọn cho bundle chốt. Khi trình bày tham số đang chạy cần lần theo loader và schema, không lấy mọi trường của lớp nền làm cấu hình cuối.

#### `HogFlagLocalizer.score_features` — [dòng 550](app.py#L550)

```python
score_features(self, X: np.ndarray) -> np.ndarray
```

Lớp nền/tương thích còn trong app, khác lớp localization.FlagLocalizer mà loader chọn cho bundle chốt. Khi trình bày tham số đang chạy cần lần theo loader và schema, không lấy mọi trường của lớp nền làm cấu hình cuối.

#### `HogFlagLocalizer.detect` — [dòng 561](app.py#L561)

```python
detect(self, image: np.ndarray, return_candidates: bool=False) -> dict[str, Any]
```

Lớp nền/tương thích còn trong app, khác lớp localization.FlagLocalizer mà loader chọn cho bundle chốt. Khi trình bày tham số đang chạy cần lần theo loader và schema, không lấy mọi trường của lớp nền làm cấu hình cuối.

#### `_normalize_hog_cfg` — [dòng 679](app.py#L679)

```python
_normalize_hog_cfg(raw_cfg: dict[str, Any], default_cfg: dict[str, Any]) -> dict[str, Any]
```

Ghép config với mặc định và đổi các trường cell/block từ list JSON sang tuple. Việc chuẩn hóa cấu trúc giúp truyền vào HOG và so sánh cấu hình khi quyết định có dùng nhánh batch tối ưu không.

#### `extract_spatial_hsv` — [dòng 690](app.py#L690)

```python
extract_spatial_hsv(image_bgr: np.ndarray, image_size: tuple[int, int]=HOG_DEFAULT_IMAGE_SIZE, hsv_bins: tuple[int, int, int]=HSV_DEFAULT_BINS, hsv_grids: tuple[int, ...]=HSV_DEFAULT_GRIDS, hsv: np.ndarray | None=None) -> np.ndarray
```

Dùng HSV đã chuẩn bị nếu caller truyền, nếu không tự resize/chuyển màu. Duyệt grid, row, col, channel, tính và L1 từng histogram. Trả 1050 chiều mặc định; không dùng mask Hue, căn histogram hoặc chia theo grid như enhanced.

Ghi chú trực tiếp trong source:

> Trích histogram HSV riêng từng kênh trên các vùng không gian.

#### `extract_enhanced_hsv` — [dòng 721](app.py#L721)

```python
extract_enhanced_hsv(hsv: np.ndarray, hsv_bins: tuple[int, int, int]=HSV_DEFAULT_BINS, hsv_grids: tuple[int, ...]=HSV_DEFAULT_GRIDS, joint_bins: tuple[int, int]=HSV_DEFAULT_JOINT_BINS, hue_min_s: int=HSV_DEFAULT_HUE_MIN_S, hue_min_v: int=HSV_DEFAULT_HUE_MIN_V) -> np.ndarray
```

Mỗi vùng tính H có mask, S, V, joint H–S và joint S–V; L1, căn và chia grid rồi ghép 3738 số. Chỉ histogram Hue một chiều dùng mask S/V. Không diễn giải nó thành xóa màu trắng khỏi mọi đặc trưng.

Ghi chú trực tiếp trong source:

> Trích histogram HSV mở rộng (mask Hue + 2 D H-S, S-V + căn bậc hai).

#### `extract_hog_hsv_features` — [dòng 766](app.py#L766)

```python
extract_hog_hsv_features(image_bgr: np.ndarray, feature_config: dict[str, Any] | None=None) -> np.ndarray
```

Hàm một góc nhìn: đọc cấu hình, resize 128 × 96, đổi xám/HSV và ghép HOG fine, HSV baseline, HOG coarse, HSV enhanced. Trả float32 có 11988 chiều. Không fit, không chọn nhãn và không tự tạo vector hai góc nhìn.

Ghi chú trực tiếp trong source:

> Trích HOG + HSV; model có thể yêu cầu thêm một góc nhìn chuẩn hóa ánh sáng.

#### `_format_model_choice` — [dòng 808](app.py#L808)

```python
_format_model_choice(path: Path) -> str
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Định dạng đường dẫn hiển thị gọn gàng trong dropdown.

#### `_resolve_model_choice` — [dòng 826](app.py#L826)

```python
_resolve_model_choice(choice: str | None) -> Path | None
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Chuyển tên lựa chọn trong dropdown về đường dẫn file thực tế.

#### `_scan_candidate_files` — [dòng 840](app.py#L840)

```python
_scan_candidate_files(search_dirs: list[Path], predicate: Any, preferred_names: tuple[str, ...]=()) -> list[str]
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Quét file hợp lệ qua danh sách thư mục ưu tiên, loại bỏ trùng lặp.

#### `find_resnet_weight_files` — [dòng 873](app.py#L873)

```python
find_resnet_weight_files() -> list[str]
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Tìm các file trọng số ResNet-18 (.pth / .pt).

#### `find_hog_classifier_files` — [dòng 891](app.py#L891)

```python
find_hog_classifier_files() -> list[str]
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Tìm model phân loại HOG+HSV+SVM đã chốt.

#### `find_hog_localizer_files` — [dòng 909](app.py#L909)

```python
find_hog_localizer_files() -> list[str]
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Tìm model định vị cờ HOG+HSV đã chốt.

#### `_build_val_transform` — [dòng 927](app.py#L927)

```python
_build_val_transform(image_size: int, mean: list[float], std: list[float]) -> T.Compose
```

Tạo pipeline tiền xử lý ảnh đầu vào giống hệt `val_transform` lúc train/eval.

#### `_load_checkpoint_bundle` — [dòng 942](app.py#L942)

```python
_load_checkpoint_bundle(weight_path: Path, device: torch.device) -> dict[str, Any]
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Đọc file checkpoint ResNet theo đúng định dạng lưu ở notebook.

#### `load_resnet_model` — [dòng 959](app.py#L959)

```python
load_resnet_model(weight_choice: str | None) -> tuple[ResNetFlagLocalizer, list[str], T.Compose, torch.device, str]
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Nạp mô hình ResNet-18 từ checkpoint.

#### `load_hog_classifier` — [dòng 1039](app.py#L1039)

```python
load_hog_classifier(classifier_choice: str | None) -> tuple[Any, list[str], dict[str, Any], str]
```

Tìm đúng file, tái dùng cache RAM nếu path/mtime không đổi, joblib.load và kiểm tra cấu trúc cùng hash source custom. Lấy classes/config/pipeline và chuỗi trạng thái. Không fit khi mở app.

Ghi chú trực tiếp trong source:

> Nạp pipeline phân loại quốc gia HOG + HSV + SVM (.joblib).

#### `load_hog_localizer` — [dòng 1116](app.py#L1116)

```python
load_hog_localizer(localizer_choice: str | None) -> tuple[HogFlagLocalizer, str]
```

Nạp dict hoặc đối tượng tương thích, theo schema tạo lớp localizer thích hợp. Với model chốt dùng localization.FlagLocalizer và kiểm tra source hash. Cache path/mtime hạn chế nạp file lớn lặp lại.

Ghi chú trực tiếp trong source:

> Nạp model định vị HOG + HSV đã chốt.

#### `pixel_box` — [dòng 1189](app.py#L1189)

```python
pixel_box(coords: list[float] | tuple[float, ...], size: tuple[int, int]) -> tuple[int, int, int, int]
```

Chuyển bbox chuẩn hóa [0, 1] (`xmin, ymin, xmax, ymax`) sang tọa độ pixel ảnh gốc.

#### `norm_box_from_pixels` — [dòng 1202](app.py#L1202)

```python
norm_box_from_pixels(bbox_px: tuple[int, int, int, int], size: tuple[int, int]) -> list[float]
```

Quy đổi bbox pixel `(x1, y1, x2, y2)` sang tọa độ chuẩn hóa `[0, 1]`.

#### `compute_iou` — [dòng 1216](app.py#L1216)

```python
compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float
```

Tính IoU giữa 2 bounding box pixel.

#### `_get_font` — [dòng 1233](app.py#L1233)

```python
_get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont
```

Tìm font chữ rõ nét hỗ trợ tiếng Việt trên Windows/Linux.

#### `_draw_bbox_on_image` — [dòng 1249](app.py#L1249)

```python
_draw_bbox_on_image(image: Image.Image, bbox_px: tuple[int, int, int, int], label_text: str, box_color: tuple[int, int, int]=(22, 163, 74)) -> Image.Image
```

Vẽ khung bounding box và nhãn dự đoán lên bản sao ảnh gốc.

#### `_load_flag_info` — [dòng 1305](app.py#L1305)

```python
_load_flag_info() -> dict[str, Any]
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Đọc file flag_info.json (trong app/ hoặc fallback sang data/).

#### `_get_display_name` — [dòng 1322](app.py#L1322)

```python
_get_display_name(cls_name: str, flag_info: dict[str, Any]) -> str
```

Lấy tên hiển thị tiếng Việt từ flag_info.json nếu có.

#### `_find_flag_image_by_class` — [dòng 1332](app.py#L1332)

```python
_find_flag_image_by_class(class_name: str) -> Path | None
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Tìm ảnh quốc kỳ chuẩn trong app/flag_images/ theo tên class.

#### `_resolve_flag_reference` — [dòng 1360](app.py#L1360)

```python
_resolve_flag_reference(top_class: str, flag_info: dict[str, Any]) -> tuple[Image.Image | None, str]
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Lấy ảnh quốc kỳ chuẩn và thẻ HTML mô tả ý nghĩa biểu tượng cho quốc gia dự đoán.

#### `_render_summary_html` — [dòng 1410](app.py#L1410)

```python
_render_summary_html(*, method_label: str='Phương pháp', accent_color: str='#16a34a', badge_bg: str='rgba(22, 163, 74, 0.12)', badge_border: str='rgba(22, 163, 74, 0.35)', top_display: str | None=None, top_class: str | None=None, badge_title: str='Độ tin cậy', badge_value: str | None=None, orig_size: tuple[int, int] | None=None, bbox_px: tuple[int, int, int, int] | None=None, bbox_norm: list[float] | None=None, extra_note: str | None=None, elapsed_ms: float | None=None, message: str | None=None, is_error: bool=False) -> str
```

Hàm dựng HTML từ dữ liệu kết quả đã có; xử lý nhãn/điểm/trạng thái để hiển thị. Không fit model hoặc tạo nhãn thật. Xem mục 15 để biết dữ liệu đi từ suy luận đến giao diện; mã đầy đủ ở phụ lục cho biết từng trường được dùng.

Ghi chú trực tiếp trong source:

> Tạo thẻ HTML hiển thị kết quả phân loại & bounding box cho từng phương pháp.

#### `_render_meaning_html` — [dòng 1499](app.py#L1499)

```python
_render_meaning_html(*, display_name: str | None=None, top_class: str | None=None, meaning_text: str | None=None, has_ref_image: bool=True, placeholder: str | None=None) -> str
```

Hàm dựng HTML từ dữ liệu kết quả đã có; xử lý nhãn/điểm/trạng thái để hiển thị. Không fit model hoặc tạo nhãn thật. Xem mục 15 để biết dữ liệu đi từ suy luận đến giao diện; mã đầy đủ ở phụ lục cho biết từng trường được dùng.

Ghi chú trực tiếp trong source:

> Tạo thẻ HTML hiển thị ý nghĩa biểu tượng quốc kỳ.

#### `_render_comparison_html` — [dòng 1553](app.py#L1553)

```python
_render_comparison_html(resnet_res: dict[str, Any] | None=None, hog_res: dict[str, Any] | None=None, placeholder: str | None=None) -> str
```

Hàm dựng HTML từ dữ liệu kết quả đã có; xử lý nhãn/điểm/trạng thái để hiển thị. Không fit model hoặc tạo nhãn thật. Xem mục 15 để biết dữ liệu đi từ suy luận đến giao diện; mã đầy đủ ở phụ lục cho biết từng trường được dùng.

Ghi chú trực tiếp trong source:

> Hiển thị thanh so sánh nhanh kết quả giữa ResNet-18 và HOG+HSV+SVM.

#### `_run_resnet_inference` — [dòng 1644](app.py#L1644)

```python
_run_resnet_inference(rgb_image: Image.Image, flag_info: dict[str, Any], weight_choice: str | None) -> dict[str, Any]
```

Nạp checkpoint, transform ảnh theo config, inference_mode, softmax và đổi box về pixel. Tạo cùng kiểu dictionary hiển thị như nhánh HOG. Không dùng số accuracy của HOG để mô tả nhánh này.

Ghi chú trực tiếp trong source:

> Chạy suy luận ResNet-18 và trả về dictionary kết quả chuẩn hóa cho UI.

#### `rank_svm_predictions` — [dòng 1738](app.py#L1738)

```python
rank_svm_predictions(pipeline: Any, features: np.ndarray) -> list[tuple[str, float, float]]
```

Giữ nhãn predict của estimator, đọc decision_function, xử lý bi na ry margin và kiểm tra số lớp/giá trị hữu hạn. Tính softmax để hiển thị điểm tương đối, không tự hiệu chuẩn xác suất đúng. Xem mục 15.4 và kiểm thử bi na ry/non-finite.

Ghi chú trực tiếp trong source:

> Giữ nhãn predict của SVM; Softmax chỉ là điểm tương đối, không phải xác suất.

#### `_run_hog_inference` — [dòng 1759](app.py#L1759)

```python
_run_hog_inference(rgb_image: Image.Image, flag_info: dict[str, Any], classifier_choice: str | None, localizer_choice: str | None, input_mode: str=HOG_INPUT_SCENE) -> dict[str, Any]
```

Wrapper bắt lỗi toàn bộ suy luận và trả dictionary lỗi phù hợp UI. Xóa crop/bảng nhãn khi lỗi, tránh giữ kết quả ảnh trước. Phần tính chính ở _run_hog_inference_impl.

Ghi chú trực tiếp trong source:

> Trả lỗi có thể đọc được trên UI cả khi suy luận thất bại sau lúc nạp model.

#### `_run_hog_inference_impl` — [dòng 1785](app.py#L1785)

```python
_run_hog_inference_impl(rgb_image: Image.Image, flag_info: dict[str, Any], classifier_choice: str | None, localizer_choice: str | None, input_mode: str=HOG_INPUT_SCENE) -> dict[str, Any]
```

Nạp model theo mode, đổi BGR, kiểm tra ảnh, detect hoặc dùng toàn ảnh, dừng nếu không phát hiện, crop theo pred, trích feature đúng config và phân loại. Có thêm chẩn đoán bất đồng crop/toàn ảnh nhưng không sửa nhãn theo cảm tính. Trả dictionary chứa ảnh, crop, bbox, nhãn, bảng điểm và trạng thái.

Ghi chú trực tiếp trong source:

> Chạy suy luận HOG + HSV + SVM (định vị + phân loại) và trả về dictionary kết quả.

#### `_get_initial_status` — [dòng 1997](app.py#L1997)

```python
_get_initial_status(selected_method: str, resnet_choice: str | None, hog_clf_choice: str | None, hog_loc_choice: str | None, hog_input_mode: str=HOG_INPUT_SCENE) -> str
```

Hàm hỗ trợ trong luồng ứng dụng; đọc chữ ký và mã nguồn đầy đủ bên dưới để đối chiếu các tham số, thao tác và giá trị trả.

#### `_compact_compare_entry` — [dòng 2031](app.py#L2031)

```python
_compact_compare_entry(res: dict[str, Any]) -> dict[str, Any]
```

Lưu thông tin gọn nhẹ vào gr.State để phục vụ thanh đối chiếu 2 phương pháp.

#### `_empty_resnet_outputs` — [dòng 2047](app.py#L2047)

```python
_empty_resnet_outputs() -> tuple[Any, ...]
```

Hàm hỗ trợ trong luồng ứng dụng; đọc chữ ký và mã nguồn đầy đủ bên dưới để đối chiếu các tham số, thao tác và giá trị trả.

#### `_empty_hog_outputs` — [dòng 2064](app.py#L2064)

```python
_empty_hog_outputs() -> tuple[Any, ...]
```

Hàm hỗ trợ trong luồng ứng dụng; đọc chữ ký và mã nguồn đầy đủ bên dưới để đối chiếu các tham số, thao tác và giá trị trả.

#### `_skip_column_outputs` — [dòng 2081](app.py#L2081)

```python
_skip_column_outputs() -> tuple[Any, ...]
```

Hàm hỗ trợ trong luồng ứng dụng; đọc chữ ký và mã nguồn đầy đủ bên dưới để đối chiếu các tham số, thao tác và giá trị trả.

#### `prepare_input_image` — [dòng 2085](app.py#L2085)

```python
prepare_input_image(image: Image.Image) -> Image.Image
```

Sửa hướng E XI F, ghép transparency lên nền trắng rồi đổi RGB. Ảnh chuẩn bị được dùng nhất quán cho kích thước, hash trạng thái và suy luận. Xem mục 15.2 để phân biệt bước này với BGR/HSV trong OpenCV.

Ghi chú trực tiếp trong source:

> Hiển thị đúng hướng E XI F và ghép ảnh trong suốt lên nền trắng.

#### `run_selected_method` — [dòng 2095](app.py#L2095)

```python
run_selected_method(selected_method: str, image: Image.Image | None, resnet_choice: str | None, hog_clf_choice: str | None, hog_loc_choice: str | None, compare_state: dict[str, Any] | None, hog_input_mode: str=HOG_INPUT_SCENE, *, reset_other: bool=False) -> tuple[Any, ...]
```

Điều phối chỉ một phương pháp đang chọn, chuẩn bị ảnh và hash image_key. Đổi ảnh xóa state nhánh còn lại. Ghép đúng 16 output cho Gradio, gồm hai nhóm kết quả, trạng thái, state và crop.

Ghi chú trực tiếp trong source:

> Chỉ chạy suy luận cho phương pháp đang chọn (không chạy cả 2 cùng lúc).

#### `on_new_image_upload` — [dòng 2180](app.py#L2180)

```python
on_new_image_upload(selected_method: str, image: Image.Image | None, resnet_choice: str | None, hog_clf_choice: str | None, hog_loc_choice: str | None, compare_state: dict[str, Any] | None, hog_input_mode: str=HOG_INPUT_SCENE) -> tuple[Any, ...]
```

Gọi run_selected_method với re set_other=True. Mục đích là không so sánh dự đoán modelA của ảnh cũ với modelB của ảnh vừa tải. Không thêm một bước fit hay chọn model bằng nhãn người dùng.

Ghi chú trực tiếp trong source:

> Khi tải/dán ảnh mới: xóa kết quả ảnh cũ của nhánh kia và chỉ chạy mô hình đang chọn.

#### `on_method_change` — [dòng 2202](app.py#L2202)

```python
on_method_change(selected_method: str, resnet_choice: str | None, hog_clf_choice: str | None, hog_loc_choice: str | None, hog_input_mode: str=HOG_INPUT_SCENE) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]
```

Chuyển đổi hiển thị cấu hình trọng số theo mô hình đang chọn.

#### `refresh_all_weights` — [dòng 2221](app.py#L2221)

```python
refresh_all_weights(selected_method: str, cur_resnet: str | None, cur_hog_clf: str | None, cur_hog_loc: str | None, hog_input_mode: str=HOG_INPUT_SCENE) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]
```

Nhóm tìm đường dẫn, nạp tài nguyên hoặc cập nhật lựa chọn giao diện. Nguồn thực và thứ tự ưu tiên cần đọc cùng loader model ở mục 15. Không mặc định việc tìm thấy file đồng nghĩa model đúng cấu hình hoặc đã được fit lại.

Ghi chú trực tiếp trong source:

> Quét lại danh sách tất cả file trọng số của cả 2 phương pháp.

#### `build_ui` — [dòng 2436](app.py#L2436)

```python
build_ui() -> gr.Blocks
```

Tạo component Gradio, lựa chọn phương pháp/mode/model, output, state và liên kết các event. Inference event có concurrency limit 1. Hàm dựng giao diện không huấn luyện SVM hay ResNet.

Ghi chú trực tiếp trong source:

> Xây dựng giao diện Gradio cho phép chọn mô hình để chạy và đối chiếu 2 phương pháp.


<a id="code-app"></a>
## 15. Đường chạy trong ứng dụng và nhánh ResNet

### 15.1. Nạp model và tìm file

`find_hog_classifier_files` chỉ nhận tên `flag_classifier.joblib`; `find_hog_localizer_files` chỉ nhận `flag_localizer.joblib`. Tài nguyên huấn luyện ở `training_assets` và các candidate trong `reports` không được đưa vào danh sách mặc định của ứng dụng.

`load_hog_classifier` đọc dictionary chứa `pipeline`, `classes`, `feature_config` và metadata. Nó kiểm tra hash các source tiền xử lý/classifier với metadata đã lưu. `load_hog_localizer` đọc bundle rồi tạo `localization.FlagLocalizer`; hash mã định vị cũng được kiểm tra. Thông tin đường dẫn và mtime được giữ trong cache RAM để không nạp lại model nặng khi liên tục xử lý ảnh.

Cache RAM khác cache đặc trưng trên đĩa. Cache RAM tránh joblib.load lặp; cache đặc trưng tránh trích HOG/HSV/PCA lại cho các thí nghiệm. Đổi file trên đĩa có thể làm mtime đổi để loader nạp lại; sửa code model cần xuất metadata phù hợp và kiểm tra, không chỉ giữ nguyên file weights rồi bỏ kiểm tra hash.

### 15.2. Chuẩn bị ảnh người dùng

`prepare_input_image` sửa hướng E XI F trước khi đo kích thước và vẽ khung. Với ảnh RGBA/LA hoặc có transparency, ứng dụng ghép lên nền trắng rồi đổi RGB. Nếu bỏ qua, vùng trong suốt thường thành đen và histogram màu có thể thay đổi mạnh.

Ứng dụng đổi RGB sang BGR cho OpenCV. Ảnh có cạnh nhỏ hơn 8 pixel bị từ chối. Không có bước tự đọc annotation của ảnh người dùng để crop; model phải tự tìm box trong chế độ ảnh có nền.

### 15.3. Hai chế độ HOG

**Ảnh có nền:** nạp localizer, gọi detect, clip box. Nếu `detected=False`, trả trạng thái không tìm được cờ, bảng nhãn rỗng và không ép chọn quốc gia. Nếu có cờ, crop theo box dự đoán rồi trích hai góc nhìn và phân loại.

**Ảnh cắt sát cờ:** bỏ qua localizer, dùng bbox toàn ảnh và chạy classifier. Vì đã giả định đầu vào là một lá cờ, classifier vẫn phải chọn trong 11 lớp. Chế độ này chưa có lớp quốc gia “không phải cờ” hoặc cơ chế từ chối mọi đối tượng lạ được hiệu chuẩn.

Không nói ứng dụng “luôn chống được nền không phải cờ”: khả năng từ chối phụ thuộc verifier ở chế độ có nền. Trực tiếp đưa một hình nền vào chế độ crop vẫn có thể nhận một quốc gia.

### 15.4. Xử lý kết quả classifier

`app.extract_hog_hsv_features` xem config có `country_preprocessing` không. Có thì chuyển sang `country_portrait_features.features` để trả 23976 chiều; không có thì dùng công thức một góc nhìn 11988. Hai hàm cùng tên ở app và module features có thể trả kích thước khác khi config yêu cầu hai góc nhìn; các kiểm thử phải dùng đúng config.

`rank_svm_predictions` gọi `predict` để giữ nhãn được estimator quyết định, rồi lấy `decision_function` để giải thích/xếp hạng. Với bài toán nhị phân có một margin, nó tạo cặp `[-margin,+margin]` thay vì bịa vector xác suất một cột 100%. Nó kiểm tra hữu hạn và số điểm khớp số lớp, tránh hiển thị kết quả từ vector lỗi.

Softmax quy đổi:

$$p_k=\frac{e^{s_k-\max_j s_j}}{\sum_i e^{s_i-\max_j s_j}}.$$

Trừ max tránh tràn số khi lấy mũ. p có tổng 1 nhưng không tự được hiệu chuẩn thành xác suất ảnh đúng. Điểm 90% trên bảng một ảnh không đồng nghĩa accuracy 90% trên dataset. Với model nhị phân, nhãn predict vẫn được giữ theo estimator ngay cả khi cách biểu diễn score cần xử lý đặc biệt.

### 15.5. So sánh crop với toàn ảnh

Nếu có localizer và box không phủ toàn ảnh, ứng dụng phân loại thêm toàn ảnh để phát hiện bất đồng. Ví dụ crop ra Indonesia còn toàn ảnh ra Thailand, UI yêu cầu kiểm tra crop. Code không tự thay nhãn crop bằng nhãn toàn ảnh hoặc nhãn “hợp lý” hơn theo cảm nhận.

Tác vụ chính của chế độ scene vẫn là crop dự đoán. Toàn ảnh là một góc kiểm tra chẩn đoán, không phải GT. Hai nhánh khác nhau không đủ chứng minh nhánh nào đúng nếu không có nhãn thật.

### 15.6. Vẽ khung và trả dữ liệu cho giao diện

Khung pixel được đổi sang khung chuẩn hóa bằng chia tọa độ cho chiều rộng/cao; khi đổi ngược thì nhân theo từng trục và clip. `compute_iou` dùng khi so sánh hai box trên giao diện, còn `_bbox_iou_many` thuận tiện để chấm một box với nhiều GT.

Dictionary kết quả chứa các trường như `ok`, `detected`, `top_class`, `bbox_px`, `crop_image`, `loc_score`, `top_svm_score`, `margin_gap`, `table_rows`. `ok=True` chỉ nghĩa xử lý không lỗi; ảnh có thể `detected=False`. `detected=True` không bảo đảm tên quốc gia đúng.

`_run_hog_inference` bọc try/except quanh phần triển khai để UI trả thông báo đọc được và xóa crop/nhãn cũ khi có lỗi. Không giữ ảnh crop từ lần trước dưới một thông báo lỗi của ảnh mới.

### 15.7. Trạng thái so sánh và sự kiện Gradio

`run_selected_method` chỉ chạy phương pháp đang chọn. Nó băm kích thước và bytes ảnh đã chuẩn bị thành image_key. Đổi ảnh hoặc upload ảnh mới xóa kết quả của nhánh còn lại để tránh so sánh modelA trên ảnh 1 với modelB trên ảnh 2.

Hàm trả 16 output theo thứ tự giao diện: banner so sánh,6 thành phần ResNet,6 thành phần HOG, trạng thái, state và crop pre view. Lệch thứ tự/đếm output là lỗi giao diện, không phải lỗi accuracy của model. Các inference event dùng concurrency limit 1 để tránh tranh bộ nhớ và trộn trạng thái khi người dùng thao tác nhanh.

`flag_info.json` cùng `flag_images/` chỉ phục vụ tên hiển thị, ảnh tham chiếu và ý nghĩa quốc kỳ sau dự đoán. Không dùng việc tìm ảnh tham chiếu để quyết định lớp. Metadata có thể thiếu mà classifier vẫn có lớp nội bộ theo model.

### 15.8. Nhánh ResNet-18 đang có trong app

ResNet là phương pháp minh họa khác; notebook HOG không huấn luyện lại mạng này. Backbone lấy phần con vo lu tion của ResNet-18, bỏ avgpool/fc cuối. Nhánh phân loại dùng adaptive average pool 1 × 1, flatten, dropout và linear tới số lớp. Nhánh định vị dùngconv 1 × 1, ReLU, pool 3 × 3, linear 128 và linear 4.

Output 4 số đi qua sigmoid. Hai số đầu biểu diễn vị trí tương đối t, hai số sau biểu diễn size s. Code tạo góc trên trái `t×(1−s)`, góc dưới phải `top_left+s`, giữ box chuẩn hóa trong miền phù hợp. Đây không phải đầu ra bốn tọa độ không ràng buộc rồi tùy tiện sort lại.

Đường suy luận resize và normalize theo config checkpoint, dùng `torch.inference_mode`, softmax logits phân loại và đổi bbox về pixel ảnh gốc. Các con số 91,5% hoặc 73,5% của tài liệu HOG không được gắn cho ResNet. So sánh ResNet/HOG trên một ảnh của UI chỉ là đối chiếu hai dự đoán.

### 15.9. IoU giữa hai model không phải IoU với GT

Banner so sánh lấy IoU(box ResNet, box HOG). Hai model có thể cùng sai một vị trí nên IoU với nhau cao nhưng IoU với GT thấp. Khi báo cáo độ chính xác định vị phải dùng annotation thật, không dùng mức đồng thuận hai model làm nhãn thật thay thế.

### 15.10. Mã nền còn trong app

App vẫn có một số hàm scalar và lớp `HogFlagLocalizer` phục vụ tương thích/đối chiếu công thức. Với dictionary schema của model cuối, loader chọn `localization.FlagLocalizer`, không tự mặc định mọi tham số của lớp nền còn tồn tại là tham số đang chạy.

Ví dụ ngưỡng `LOC_CONFIG['min_score']=0.40` của mã nền khác `min_margin=0` trong verifier đang dùng. Đọc kết luận định vị từ `detected` và `foreground_margin` của model thực tế; không diễn giải mọi dòng chú thích hoặc placeholder UI như một ngưỡng học máy duy nhất.

<a id="code-reproduce"></a>
## 16. Cache, model, hash, runner và tái lập

### 16.1. Những gì cần để xem và để chạy lại

Để **xem** kết quả, mở notebook đã có output; PNG đã được nhúng và có bản rời trong reports/figures. Để **suy luận app**, cần hai model chốt, mã nguồn và thư viện. Để **chạy lại huấn luyện/đánh giá**, còn cần ZIP, model nền, cache nền và các report/fixture mà quy trình lựa chọn sử dụng.

| Tài nguyên | Vai trò | Tái tạo được từ notebook cuối một mình không? |
| --- | --- | --- |
| `models/flag_classifier.joblib` | Classifier cài đặt | Notebook xuất candidate; không tự cài đè |
| `models/flag_localizer.joblib` | Localizer cài đặt, có xử lý biên cuối | Không chỉ lấy candidate rồi mặc định giống hoàn toàn |
| `training_assets/baseline_classifier.joblib` | Classifier và preprocessor nền | Cần quy trình nền |
| `training_assets/baseline_localizer.joblib` | Coarse/PCA/verifier nền | Cần quy trình nền |
| `training_assets/box_quality.joblib` | Embedding/quality dùng đánh giá | Cần quy trình nền |
| `cache/baseline/train_X.npy`, `train_country.npy` | Feature và nhãn nền cho phần train tiếp | Cần quy trình nền/dữ liệu gốc |
| `reports/training/augmented_train.npz` | Feature tăng cường | Có thể tạo nếu đủ đầu vào nền |
| `reports/evaluation/*.npz` | Feature validation/regression/test | Có thể tạo khi đủ ảnh/model/report tham chiếu |
| `cache/proposals/` | Feature các box và bản mở biên | Có thể tạo khi đủ dữ liệu nền |
| `archive/training_sources.zip` | Snapshot mã huấn luyện nền | Cần đọc và chuẩn bị lại đường dẫn/tài nguyên nếu phục dựng |

File joblib chứa cấu trúc estimator, trọng số và metadata, không chỉ một ảnh hay vector đơn. Khi load cần module chứa các lớp custom có đúng tên import. Không tùy ý chuyển `AdaptedLightingSVM` sang một package khác rồi mong pickle cũ tự biết nơi mới.

### 16.2. Chạy từ thư mục app

```powershell
python -m pip install -r requirements-training.txt
$env:FLAG_DATASET = 'D:\CS231\test.v1i.tensorflow.zip'
jupyter notebook hog_hsv_svm/flag_recognition.ipynb
python -m unittest discover -s tests -v
python app.py
```

Đường dẫn ví dụ cần sửa theo máy. Việc install phụ thuộc các package/phiên bản ghi trong requirements; không khẳng định một Kaggle runtime bất kỳ đã có đúng tất cả phiên bản. Các model có lịch sử serialize khác version sklearn có thể cảnh báo; kết quả cần được kiểm tra trong môi trường chạy thực tế.

### 16.3. Trên Kaggle

`/kaggle/input/datasets/nguy3n12/asean-nation-flag` là vị trí dataset đã được người dùng cung cấp. Hàm `dataset_path` hiện yêu cầu **file ZIP**, nên phải đặt FLAG_DATASET vào file ZIP thực sự bên trong input nếu có. Chỉ dán đường dẫn thư mục này vào biến chưa đủ.

Ngoài ảnh/CSV còn cần mã project, model và tài nguyên nền nêu trên. Nếu clone GitHub không có weights/cache thì chỉ có dataset sẽ chưa chạy hết 31 cell. Đầu ra và các thư mục được tạo phải ở vùng có quyền ghi; input read-only không phù hợp làm ROOT ghi reports/cache. Đây là yêu cầu của code hiện tại, không phải một notebook Kaggle huấn luyện hoàn toàn từ dataset đơn lẻ.

### 16.4. Một lần Run All làm gì?

Runner đặtcwd về app và backendAgg để không mở cửa sổ đồ thị trên desktop. Nó tạo namespace chung, thực thi theo thứ tự, capture stdout/stderr và so danh sách figure trước/sau cell. Mỗi PNG được base 64 đặt vào `display_data`, execution_count tăng theo cell code và execution_seconds ghi thời gian.

Do output nằm trong JSON notebook, chỉ chạy một script train riêng không tự làm notebook có hình. Cần runner hoặc chạy cell trongJupyter. Nếu editor còn mở bản cũ trong RAM, nạp lại từ đĩa; không lưu đè tab cũ làm mất output vừa tạo.

### 16.5. Giới hạn của `--from-code-cell`

Runner tạo namespace mới mỗi lần. Tham số này bỏ qua cell trước số chỉ định, không deserialize toàn bộ biến của kernel cũ. Nếu bắt đầu từ cell 17 mà chưa có ROOT, country_selection, plt..., sẽ lỗi. Nó chỉ dùng khi người chạy hiểu dep end en cy và cell được chạy tự đủ ngữ cảnh; cách an toàn thông thường là chạy từ đầu và tận dụng cache.

### 16.6. Hash bảo vệ gì và không bảo vệ gì?

`validate_inputs` bảo vệ danh tính data set ZIP và ba tài nguyên nền theo manifest. App kiểm tra sourcehash của các lớp tiền xử lý/classifier và localizer theo bundle. Hash không chứng minh model không bias, ảnh không rò rỉ hoặc dataset được gán nhãn đúng.

Cache theo filename không tự hết hạn khi mọi công thức bị sửa. Khi đổi tham số feature, augmentation, scaler/PCA hoặc quy tắc box, cần thiết kế cache mới/khóa nguồn phù hợp rồi kiểm tra. Không chỉ xóa một dòng assert và báo model vẫn “tái lập” vì code chạy không exception.

### 16.7. Ứng viên và model cài đặt

`reports/training/classifier_candidate.joblib` là kết quả quy trình lựa chọn. `reports/localization/localizer_candidate.joblib` là kết quả nhánh ứng viên định vị. `models/` là hai file đang dùng trong app. Mặc định notebook không thay chúng. `--final-test` chấm benchmark theo khóa; cell cuối không có bước tự copy/cài weights.

Giữ tách vai trò giúp một thí nghiệm không vô tình thay bản dùng để demo. Khi muốn phát hành model mới, phải xác minh thông số, nguồn và kết quả rồi cập nhật cặp model/manifest nhất quán.

### 16.8. GitHub và lưu trữ cục bộ

`.gitignore` bỏ weights, NPY, NPZ, cache, log, byte code và `archive/previous_project/`. Notebook, mã, tài liệu và các report nhỏ có thể đưa lê nGit. Clone mới cần thêm tài nguyên nền để tái chạy; việc bỏ weights khỏi Git không có nghĩa chúng đã được nhúng trong notebook.

Kho previous_project giữ dữ liệu cũ có thể khôi phục và chưa được coi là đầu vào của bản chốt. Việc cập nhật hai tài liệu này không yêu cầu xóa kho đó.

<a id="code-examples"></a>
## 17. Ví dụ tính tay để tự kiểm tra hiểu bài

### 17.1. Kiểm tra vector

Hãy tự viết bốn số 5940,1050,1260,3738 và cộng được 11988. Bỏ nhóm 1050 theo ColumnTransformer được 10938. Ghép hai vector **thô**11988 được 23976, không phải 2 × 10938 vì wrapper tách thô trước khi mỗi pipeline transform.

Nếu một lỗi báo `(12,11988)` khác `(12,23976)`, hãy kiểm tra đang so feature ứng viên một góc nhìn với feature classifier hai góc nhìn hay không. Không sửa bằng reshape để nhân bản/ghép bừa; cần đúng hàm và config.

### 17.2. Tính IoU cho ảnh Malaysia

GT `[136,136,376,376]` có diện tích 57600. Pred `[121,185,390,378]` có diện tích 269 × 193=51917. Giao có rộng 240 và cao 191, diện tích 45840. Hợp=57600+51917−45840=63677. IoU=45840/63677 ≈ 0,7199.

Khung đỏ đã bỏ một phần trên cờ nhưng vẫn đạt IoU ≥ 0,5. Do đó hình minh hoạ vừa cho thấy model làm được gì vừa cho thấy box chưa hoàn hảo; không cần chỉnh GT theo pred để làm số đẹp.

![Ảnh có nền, box thật/dự đoán và crop dự đoán của ví dụ Malaysia](reports/figures/07_localization.png)

### 17.3. Proposal tốt nhưng xếp hạng sai

Giả sử có 3 box có IoU thật `[0.10,0.80,0.40]`, và điểm xếp hạng `[0.90,0.70,0.60]`. Proposal oracle đạt 0,80 vì tồn tại box tốt; box được chọn là đầu tiên, IoU0,10. Đây là lỗi chọn/ranking, không phải thiếu mọi ứng viên tốt. Proposal recall 99% vì thế không phải accuracy 99%.

### 17.4. Quốc gia đúng nhưng khung sai

Với GT là Malaysia, model trả Malaysia như ngIoU0,2: classifier trên crop có thể đúng tên nhưng end-to-end sai theo điều kiện IoU ≥ 0,5. Ngược lại IoU0,9 nhưng trả Singapore cũng sai end-to-end. Cần đúng cả hai, không lấyO R.

### 17.5. Margin âm có nghĩa model lỗi không?

Trong bi na ry verifier, margin<0 thường nghiêng về phía âm lớp cờ/nền theo cấu hình, nên box bị loại bởi min_margin 0. Trong classifier 11 lớp, max điểm âm vẫn có thể chọn lớp lớn nhất theo argmax. Dấu điểm ở hai bài toán không diễn giải giống nhau.

### 17.6. Vì sao hai ảnh cùng cờ ở độ phân giải khác có thể khác kết quả?

Resize, làm tròn box, nội suy, biên GrabCut, kích thước vùng và lượng chi tiết khác đều làm feature thay đổi. Chuẩn hóa cạnh dài 576 và bộ test nhiều kích thước giảm một số trường hợp không ổn định, không chứng minh bất biến tuyệt đối với mọi độ phân giải.

<a id="code-glossary"></a>
## 18. Từ điển thuật ngữ, biến và chẩn đoán lỗi

| Tên | Nghĩa trong dự án |
| --- | --- |
| annotation | Một nhãn quốc gia kèm một bounding box trong một ảnh |
| GT / ground truth | Nhãn/box thật đã gán, chỉ dùng đúng phạm vi train hoặc chấm |
| crop | Vùng ảnh cắt theo một box; nguồn box quyết định đó là crop GT hay crop dự đoán |
| proposal | Một box giả thuyết, chưa chắc là cờ |
| coarse | Giai đoạn chấm thô rẻ trước feature chi tiết |
| embedding | Ở bundle định vị: preprocessor và PCA đưa feature về 128 chiều |
| verifier | SVM RBF phân biệt vùng cờ/nền trong không gian PCA |
| quality | Ước lượng chất lượng khung từ hồi quy, không phải IoU thật |
| margin | Điểm decision_function, không phải phần trăm đúng |
| min_gain | Mức tăng max điểm nhánh bổ sung cần đạt |
| max_base_margin | Giới hạn max điểm nhánh gốc cho phép xét đổi nhánh |
| margin_gap | Chênh lệch hai lớp dẫn đầu khi hiển thị, khác min_gain |
| softmax | Quy đổi vector điểm thành các số tổng 1, chưa được tự hiệu chuẩn |
| fit / transform / predict | Học tham số / biến đổi theo tham số đã học / suy luận |
| candidate | Model ứng viên trong reports, chưa tự thành model cài đặt |
| cache | Kết quả trung gian đã lưu để tránh tính lại |
| provenance | Thông tin nguồn gốc, tham số và phạm vi quy trình đã ghi |
| regression test | Trường hợp đã biết dùng phát hiện hành vi bị hỏng sau sửa |
| ROOT / DATA / CFG | Thư mục dự án / ZIP / cấu hình feature |
| OUT / CACHE / BASE_CACHE | Báo cáo ứng viên / cache proposal / cache đặc trưng nền |
| splits / grouped | Danh sách annotation theo split / nhóm annotation theo ảnh |
| eligible | Chỉ số ứng viên đạt margin cờ/nền |
| rank / weight | Kiểu thành phần chính và trọng số coarse khi xếp hạng |

### 18.1. Những lỗi thường gặp

| Triệu chứng | Nguyên nhân cần kiểm tra | Xử lý phù hợp |
| --- | --- | --- |
| Dataset ZIP not found | FLAG_DATASET là thư mục/sai đường dẫn | Chỉ rõ ZIP thật; kiểm tra quyền đọc |
| Dataset changed | Hash khác nguồn cache | Đối chiếu data set; không reuse cache không hợp lệ |
| Frozen training input changed | Model nền khác manifest | Khôi phục bộ asset phù hợp hoặc làm thí nghiệm nguồn mới |
| Key Error _annotations.csv | ZIP có nested folder/khác cấu trúc | Kiểm tra danh sách thành viên ZIP, trỏ đúng bộ dữ liệu |
| Can not load custom class | Thiếu module Python/đổi import path | Cung cấp country_classifier, country_lighting đúng với model |
| 11988/23976 mismatch | Dùng nhầm hàm feature/config | Phân biệt một và hai góc nhìn; không reshape để giấu lỗi |
| Bảng ảnh đỏ/xanh sai | BGR chưa đổi RGB khi imshow | Đổi màu ở đường hiển thị, giữ pipeline BGR nhất quán |
| Chữ thành? | Văn bản đã mất mã Unicode | Ghi lại UTF-8; đổi font không khôi phục chữ đã mất |
| Chữ hình còn sai dù code sửa | PNG output cũ | Chạy lại cell vẽ/lưu; nhúng lại PNG |
| Notebook chỉ thấy code đầu | Import/hàm nhiều cell hoặc tab cũ | Xem phần kết quả đầu và cell thực hiện; nạp bản từ đĩa |
| No detection nhưng có bbox | Box chẩn đoán không đạt margin cờ | Đọc detected, không ép phân loại |
| Điểm SVM cao, mà vẫn sai | Margin chưa hiệu chuẩn, crop nền/ngoài phân phối | Xem crop, nhãn GT nếu có; không đồng nhất điểm với accuracy |
| Re run chạy rất nhanh | Đang reuse cache/model | Đọc log FIT và file provenance, tránh báo fit model from scratch |

Các khuyến nghị ở đây dựa trên code đang có. Chúng không thay thế việc đọc traceback thực tế; cùng một triệu chứng có thể có nhiều nguyên nhân.

<a id="code-source"></a>
## 19. Mã nguồn đầy đủ để đối chiếu

Các khối dưới là snapshot tự động lấy từ file hiện tại khi xây tài liệu. Chúng giúp tra cứu ngay trong file M D; file Python vẫn là nguồn chạy thật. Tên hàm, dòng và source ở mục 14 cũng được lấy từ AST để tránh nhầm số dòng sau khi chuyển cấu trúc.

Mã ứng dụng có thêm phần giao diện và nhánh ResNet; các mục 15.8–15.10 giải thích phạm vi của chúng. Hãy bắt đầu từ hàm ở callgraph, không coi mọi lớp còn trong file là lớp được model chốt sử dụng.

### `hog_hsv_svm/workflow.py`

<details>
<summary>Mở mã nguồn đầy đủ (40 dòng)</summary>

```python
"""Shared paths and input checks for the final flag recognition workflow."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def dataset_path():
    candidate = ROOT.parent / 'test.v1i.tensorflow.zip'
    if not candidate.is_file():
        candidate = Path.home() / 'Downloads/test.v1i.tensorflow.zip'
    result = Path(os.environ.get('FLAG_DATASET', str(candidate)))
    if not result.is_file():
        raise FileNotFoundError(f'Dataset ZIP not found: {result}. Set FLAG_DATASET.')
    return result


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_inputs(dataset_sha):
    provenance = json.loads((ROOT / 'reports/baseline/cache_provenance.json').read_text(encoding='utf-8'))
    if provenance['dataset_sha256'] != dataset_sha:
        raise ValueError('Dataset changed: existing training caches cannot be reused.')
    manifest = json.loads((ROOT / 'reports/model_manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['training_assets'].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f'Frozen training input changed: {name}')


def crop_flag(image, bbox):
    x1, y1, x2, y2 = bbox
    return image[y1:y2, x1:x2]
```

</details>

### `hog_hsv_svm/features.py`

<details>
<summary>Mở mã nguồn đầy đủ (676 dòng)</summary>

```python
"""Shared HOG/HSV feature extraction and candidate inference."""
from __future__ import annotations
from typing import Any
import os
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from skimage.feature import hog
from skimage.feature._hoghistogram import hog_histograms
from threadpoolctl import threadpool_limits
_CPU_WORKERS = min(os.cpu_count() or 4, 4)
_LOC_EXECUTOR = ThreadPoolExecutor(max_workers=_CPU_WORKERS)


HOG_DEFAULT_IMAGE_SIZE = (128, 96)
HSV_DEFAULT_BINS = (18, 16, 16)
HSV_DEFAULT_GRIDS = (1, 2, 4)
HSV_DEFAULT_JOINT_BINS = (8, 8)
HSV_DEFAULT_HUE_MIN_S = 30
HSV_DEFAULT_HUE_MIN_V = 32

def coarse_scores(coarse, features):
    margin = coarse['foreground'].decision_function(features) / coarse['margin_scale']
    flag = 1 / (1 + np.exp(-np.clip(margin, -20, 20)))
    coarse['quality'].n_jobs = 2 if len(features) > 128 else 1
    return .25 * flag + .75 * np.clip(coarse['quality'].predict(features), 0, 1)


def propose(image, coarse, budget=96):
    """Diverse learned windows plus color components, without a country-specific mask."""
    small, scale = _resize_for_localization(image)
    boxes = _generate_localization_windows(small)
    scores = coarse_scores(coarse, _window_feature_matrix(small, boxes))
    chosen = []
    for i in np.argsort(-scores, kind='stable'):
        if not chosen or _bbox_iou_many(boxes[i], chosen).max() < .65:
            chosen.append(boxes[i])
        if len(chosen) >= budget:
            break
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    masks = [((hsv[:,:,1]>55)&(hsv[:,:,2]>40)).astype(np.uint8)]
    for center in range(0,180,22):
        distance = np.abs(hsv[:,:,0].astype(float)-center)
        masks.append(((np.minimum(distance,180-distance)<18)&(hsv[:,:,1]>60)&(hsv[:,:,2]>40)).astype(np.uint8))
    h,w = small.shape[:2]
    for mask in masks:
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:2]:
            x,y,bw,bh=cv2.boundingRect(contour)
            if min(bw,bh)<8 or bw*bh<.001*h*w or not .25<bw/bh<5:
                continue
            for pad in (0.,.12,.3):
                chosen.append(_clip_box((x-pad*bw,y-pad*bh,x+(1+pad)*bw,y+(1+pad)*bh),w,h))
    chosen.append((0,0,w,h))
    original=list(dict.fromkeys(_clip_box(np.array(b)*np.array([*scale,*scale]),image.shape[1],image.shape[0]) for b in chosen))
    return original


def candidate_features(image, boxes, config):
    config=config or {}
    if len(boxes)==0:return np.empty((0,11988),np.float32)
    supported=(tuple(config.get('image_size',(128,96)))==(128,96)
        and _normalize_hog_cfg(config.get('hog_config'),HOG_DEFAULT_CONFIG)==HOG_DEFAULT_CONFIG
        and _normalize_hog_cfg(config.get('hog_coarse_config'),HOG_DEFAULT_COARSE_CONFIG)==HOG_DEFAULT_COARSE_CONFIG
        and tuple(config.get('hsv_bins',(18,16,16)))==(18,16,16)
        and tuple(config.get('hsv_grids',(1,2,4)))==(1,2,4)
        and tuple(config.get('joint_bins',(8,8)))==(8,8)
        and config.get('hue_min_s',30)==30 and config.get('hue_min_v',32)==32)
    if len(boxes)<8 or not supported:
        return np.stack([extract_hog_hsv_features(image[y1:y2,x1:x2],config) for x1,y1,x2,y2 in boxes])
    return _batch_candidate_features(image,boxes)


def _batch_candidate_features(image,boxes):
    """Vectorize the same HOG/HSV formula; preserve the scalar feature layout."""
    n=len(boxes)
    bgr=np.stack([cv2.resize(image[y1:y2,x1:x2],(128,96),interpolation=cv2.INTER_AREA)
                  for x1,y1,x2,y2 in boxes])
    gray=cv2.cvtColor(bgr.reshape(n*96,128,3),cv2.COLOR_BGR2GRAY).reshape(n,96,128).astype(np.float64)
    np.sqrt(gray,out=gray)
    grow=np.zeros_like(gray);gcol=np.zeros_like(gray)
    grow[:,1:-1,:]=gray[:,2:,:]-gray[:,:-2,:]
    gcol[:,:,1:-1]=gray[:,:,2:]-gray[:,:,:-2]
    def batch_hog(cell):
        rows,cols=96//cell,128//cell
        histogram=np.zeros((n*rows,cols,9),np.float64)
        hog_histograms(gcol.reshape(n*96,128),grow.reshape(n*96,128),cell,cell,
                       128,n*96,cols,n*rows,9,histogram)
        cells=histogram.reshape(n,rows,cols,9)
        blocks=np.concatenate([cells[:,:-1,:-1],cells[:,:-1,1:],cells[:,1:,:-1],cells[:,1:,1:]],axis=3)
        norm=np.sqrt(np.sum(blocks*blocks,axis=3,keepdims=True)+1e-10)
        values=np.minimum(blocks/norm,.2)
        values/=np.sqrt(np.sum(values*values,axis=3,keepdims=True)+1e-10)
        return values.reshape(n,-1).astype(np.float32)
    fine=batch_hog(8);coarse=batch_hog(16)
    hsv=cv2.cvtColor(bgr.reshape(n*96,128,3),cv2.COLOR_BGR2HSV).reshape(n,96,128,3)
    hue=(hsv[:,:,:,0]//10).astype(np.int32)
    saturation=(hsv[:,:,:,1]>>4).astype(np.int32);value=(hsv[:,:,:,2]>>4).astype(np.int32)
    joint_hs=(hsv[:,:,:,0].astype(np.int32)*8//180)*8+(hsv[:,:,:,1]>>5)
    joint_sv=(hsv[:,:,:,1].astype(np.int32)>>5)*8+(hsv[:,:,:,2]>>5)
    valid=(hsv[:,:,:,1]>=30)&(hsv[:,:,:,2]>=32)
    base=[];enhanced=[]
    def counts(a,bins,r0,r1,c0,c1,mask=None):
        indices=a[:,r0:r1,c0:c1].reshape(n,-1)+np.arange(n,dtype=np.int32)[:,None]*bins
        weights=mask[:,r0:r1,c0:c1].reshape(-1) if mask is not None else None
        return np.bincount(indices.ravel(),weights=weights,minlength=n*bins).reshape(n,bins).astype(np.float32)
    def normalize(a):return a/np.maximum(a.sum(axis=1,keepdims=True),1.)
    for grid in (1,2,4):
        for row in range(grid):
            for col in range(grid):
                r0,r1=row*96//grid,(row+1)*96//grid;c0,c1=col*128//grid,(col+1)*128//grid
                h=counts(hue,18,r0,r1,c0,c1);s=counts(saturation,16,r0,r1,c0,c1);v=counts(value,16,r0,r1,c0,c1)
                base.extend([normalize(h),normalize(s),normalize(v)])
                mh=counts(hue,18,r0,r1,c0,c1,valid)
                hs=counts(joint_hs,64,r0,r1,c0,c1);sv=counts(joint_sv,64,r0,r1,c0,c1)
                enhanced.extend([np.sqrt(normalize(a))/grid for a in (mh,s,v,hs,sv)])
    return np.concatenate([fine,np.concatenate(base,axis=1),coarse,np.concatenate(enhanced,axis=1)],axis=1)


def candidate_coarse_scores(image,boxes,coarse):
    small,scale=_resize_for_localization(image)
    mapped=[_clip_box(np.array(b)/np.array([*scale,*scale]),small.shape[1],small.shape[0]) for b in boxes]
    return coarse_scores(coarse,_window_feature_matrix(small,mapped))


def ranking_scores(margin,quality,coarse,weight,kind):
    primary=1/(1+np.exp(-np.clip(margin,-30,30))) if kind=='foreground' else quality
    return (1-weight)*primary+weight*coarse


def expanded_boundary(image,box):
    small,scale=_resize_for_localization(image)
    mapped=_clip_box(np.array(box)/np.array([*scale,*scale]),small.shape[1],small.shape[0])
    expanded=complete_boundary(small,mapped)
    return _clip_box(np.array(expanded)*np.array([*scale,*scale]),image.shape[1],image.shape[0])


class BaseFlagLocalizer:
    def __init__(self, bundle):
        self.bundle=bundle
        self.training_summary=bundle.get('training_summary',{})

    def score_features(self, features):
        return self.bundle['verifier'].decision_function(features)

    def detect(self, image, return_candidates=False):
        with threadpool_limits(limits=4):
            return self._detect(image,return_candidates)

    def _detect(self, image, return_candidates=False):
        b=self.bundle
        boxes=propose(image,b['coarse'],b.get('proposal_budget',96))
        features=candidate_features(image,boxes,b['feature_config'])
        embedded=b['embedding'].transform(features)
        margin=b['verifier'].decision_function(embedded)
        quality=np.clip(b['box_quality'].predict(embedded),0,1) if b.get('box_quality') is not None else 1/(1+np.exp(-margin))
        eligible=np.flatnonzero(margin>=b.get('min_margin',0.))
        # IoU quality ranks only proposals accepted by the flag/background SVM.
        weight=b.get('coarse_weight',0.)
        low=candidate_coarse_scores(image,boxes,b['coarse']) if weight else np.zeros(len(boxes))
        ranking=ranking_scores(margin,quality,low,weight,b.get('rank','quality'))
        best=int(eligible[np.argmax(ranking[eligible])]) if len(eligible) else int(np.argmax(margin))
        box=boxes[best];final_margin=float(margin[best]);final_quality=float(quality[best]);final_score=float(ranking[best]);completed=False
        if len(eligible) and b.get('complete_boundary',False):
            expanded=expanded_boundary(image,box)
            if expanded!=box:
                f=candidate_features(image,[expanded],b['feature_config']);e=b['embedding'].transform(f)
                em=float(b['verifier'].decision_function(e)[0]);eq=float(np.clip(b['box_quality'].predict(e)[0],0,1))
                if em>=b.get('min_margin',0.) and eq>=final_quality-b.get('completion_tolerance',.4):
                    ec=float(candidate_coarse_scores(image,[expanded],b['coarse'])[0]) if weight else 0.
                    final_score=float(ranking_scores(np.array([em]),np.array([eq]),np.array([ec]),weight,b.get('rank','quality'))[0])
                    box=expanded;final_margin=em;final_quality=eq;completed=True
        result=dict(bbox=list(box),localization_score=final_score,box_quality=final_quality,
                    detected=bool(len(eligible)),foreground_margin=final_margin,boundary_completed=completed)
        if not len(eligible):
            result['rejection_reason']='SVM cờ/nền chưa chấp nhận vùng ứng viên nào; không ép phân loại nền thành quốc gia.'
        if return_candidates:
            result.update(candidate_boxes=[list(x) for x in boxes],candidate_margins=margin.tolist(),candidate_quality=quality.tolist())
        return result

HOG_DEFAULT_CONFIG: dict[str, Any] = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": True,
}

HOG_DEFAULT_COARSE_CONFIG: dict[str, Any] = {
    **HOG_DEFAULT_CONFIG,
    "pixels_per_cell": (16, 16),
}

LOC_CONFIG: dict[str, Any] = {
    "version": "flag_localizer_v1",
    "seed": 42,
    "max_side": 480,
    "min_side": 12,
    "max_candidates": 6500,
    "per_shape": 95,
    "scales": (0.0015, 0.003, 0.006, 0.012, 0.025, 0.05, 0.10, 0.20, 0.40, 0.70),
    "ratios": (0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
    "min_score": 0.40,
    "n_trees": 80,
    "hard_negative_images": 100,
}

def _bbox_iou_many(box: list[float] | tuple[float, ...], boxes: Any) -> np.ndarray:
    arr = np.asarray(boxes, np.float32).reshape(-1, 4)
    if len(arr) == 0:
        return np.zeros(0, np.float32)
    b = np.asarray(box, np.float32)
    wh = np.maximum(0, np.minimum(b[2:], arr[:, 2:]) - np.maximum(b[:2], arr[:, :2]))
    inter = wh[:, 0] * wh[:, 1]
    area = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    other = np.maximum(0, arr[:, 2] - arr[:, 0]) * np.maximum(0, arr[:, 3] - arr[:, 1])
    return inter / np.maximum(area + other - inter, 1e-8)

def _clip_box(
    box: list[float] | tuple[float, ...] | np.ndarray,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = np.rint(box).astype(int)
    x1 = int(np.clip(x1, 0, width - 1))
    y1 = int(np.clip(y1, 0, height - 1))
    x2 = int(np.clip(x2, x1 + 1, width))
    y2 = int(np.clip(y2, y1 + 1, height))
    return (x1, y1, x2, y2)

def _resize_for_localization(image: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    h, w = image.shape[:2]
    s = min(1.0, LOC_CONFIG["max_side"] / max(h, w))
    if s < 1.0:
        image = cv2.resize(
            image,
            (max(1, round(w * s)), max(1, round(h * s))),
            interpolation=cv2.INTER_AREA,
        )
    return image, (w / image.shape[1], h / image.shape[0])

def _localization_features(crop: np.ndarray) -> np.ndarray:
    a = cv2.resize(crop, (64, 48), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    h = hog(
        g,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    ).astype(np.float32)
    h /= max(float(np.linalg.norm(h)), 1e-8)

    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    parts = []
    for grid in (1, 2):
        for row in range(grid):
            for col in range(grid):
                region = np.ascontiguousarray(
                    hsv[
                        row * 48 // grid : (row + 1) * 48 // grid,
                        col * 64 // grid : (col + 1) * 64 // grid,
                    ]
                )
                for c, bins, upper in [(0, 18, 180), (1, 8, 256), (2, 8, 256)]:
                    v = cv2.calcHist([region], [c], None, [bins], [0, upper]).ravel()
                    v = np.sqrt(v / max(float(v.sum()), 1.0))
                    parts.append(v / grid)
    color = np.concatenate(parts)
    color /= max(float(np.linalg.norm(color)), 1e-8)
    return np.concatenate([h, 2 * color]).astype(np.float32)

def _extract_loc_chunk(
    image: np.ndarray, boxes: list[tuple[int, int, int, int]]
) -> np.ndarray:
    """Trích đặc trưng định vị HOG (64x48) + HSV grid (1,2) theo batch cho một nhóm cửa sổ.

    Giữ đúng công thức toán học như `localization_features` trong notebook
    (sai khác < 1e-7), đồng thời vector hóa toàn bộ phép tính theo lô.
    """
    n = len(boxes)
    grays = np.empty((n, 48, 64), dtype=np.float64)
    hsvs = np.empty((n, 48, 64, 3), dtype=np.uint8)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        a = cv2.resize(image[y1:y2, x1:x2], (64, 48), interpolation=cv2.INTER_AREA)
        grays[i] = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        hsvs[i] = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    np.multiply(grays, 1.0 / 255.0, out=grays)
    np.sqrt(grays, out=grays)

    g_row = np.zeros_like(grays)
    g_row[:, 1:-1, :] = grays[:, 2:, :] - grays[:, :-2, :]
    g_col = np.zeros_like(grays)
    g_col[:, :, 1:-1] = grays[:, :, 2:] - grays[:, :, :-2]

    orient_hist = np.zeros((n * 6, 8, 9), dtype=np.float64)
    hog_histograms(
        g_col.reshape(n * 48, 64),
        g_row.reshape(n * 48, 64),
        8,
        8,
        64,
        n * 48,
        8,
        n * 6,
        9,
        orient_hist,
    )

    cells = orient_hist.reshape(n, 6, 8, 9)
    blocks = np.concatenate(
        [
            cells[:, :-1, :-1, :],
            cells[:, :-1, 1:, :],
            cells[:, 1:, :-1, :],
            cells[:, 1:, 1:, :],
        ],
        axis=3,
    )
    eps2 = 1e-5**2
    norm1 = np.sqrt(np.sum(blocks * blocks, axis=3, keepdims=True) + eps2)
    out = np.minimum(blocks / norm1, 0.2)
    norm2 = np.sqrt(np.sum(out * out, axis=3, keepdims=True) + eps2)
    hog_vecs = (out / norm2).reshape(n, -1).astype(np.float32)
    hog_vecs /= np.maximum(np.linalg.norm(hog_vecs, axis=1, keepdims=True), 1e-8)

    # Histogram grid=1 chính là tổng 4 góc phần tư của grid=2
    qh = (hsvs[:, :, :, 0] // 10).astype(np.int32)
    qs = (hsvs[:, :, :, 1] >> 5).astype(np.int32)
    qv = (hsvs[:, :, :, 2] >> 5).astype(np.int32)
    h_offsets = (np.arange(n, dtype=np.int32) * 18)[:, None]
    sv_offsets = (np.arange(n, dtype=np.int32) * 8)[:, None]

    quad_h, quad_s, quad_v = [], [], []
    for r0, r1 in ((0, 24), (24, 48)):
        for c0, c1 in ((0, 32), (32, 64)):
            quad_h.append(
                np.bincount(
                    (qh[:, r0:r1, c0:c1].reshape(n, -1) + h_offsets).ravel(),
                    minlength=n * 18,
                )
                .reshape(n, 18)
                .astype(np.float32)
            )
            quad_s.append(
                np.bincount(
                    (qs[:, r0:r1, c0:c1].reshape(n, -1) + sv_offsets).ravel(),
                    minlength=n * 8,
                )
                .reshape(n, 8)
                .astype(np.float32)
            )
            quad_v.append(
                np.bincount(
                    (qv[:, r0:r1, c0:c1].reshape(n, -1) + sv_offsets).ravel(),
                    minlength=n * 8,
                )
                .reshape(n, 8)
                .astype(np.float32)
            )

    def _norm_hist(arr: np.ndarray, scale: float) -> np.ndarray:
        return (
            np.sqrt(arr / np.maximum(arr.sum(axis=1, keepdims=True), 1.0)) * scale
        ).astype(np.float32)

    color_parts = [
        _norm_hist(quad_h[0] + quad_h[1] + quad_h[2] + quad_h[3], 1.0),
        _norm_hist(quad_s[0] + quad_s[1] + quad_s[2] + quad_s[3], 1.0),
        _norm_hist(quad_v[0] + quad_v[1] + quad_v[2] + quad_v[3], 1.0),
    ]
    for bh, bs, bv in zip(quad_h, quad_s, quad_v):
        color_parts.extend(
            [_norm_hist(bh, 0.5), _norm_hist(bs, 0.5), _norm_hist(bv, 0.5)]
        )

    color_vecs = np.concatenate(color_parts, axis=1)
    color_vecs /= np.maximum(np.linalg.norm(color_vecs, axis=1, keepdims=True), 1e-8)
    return np.concatenate([hog_vecs, np.float32(2.0) * color_vecs], axis=1).astype(
        np.float32
    )

def _window_feature_matrix(
    image: np.ndarray, boxes: list[tuple[int, int, int, int]]
) -> np.ndarray:
    n = len(boxes)
    if n == 0:
        return np.empty((0, 1430), dtype=np.float32)
    if n < 64:
        return _extract_loc_chunk(image, boxes)
    chunk = (n + _CPU_WORKERS - 1) // _CPU_WORKERS
    slices = [
        boxes[i * chunk : min(n, (i + 1) * chunk)]
        for i in range(_CPU_WORKERS)
        if i * chunk < n
    ]
    parts = list(_LOC_EXECUTOR.map(lambda b: _extract_loc_chunk(image, b), slices))
    return np.concatenate(parts, axis=0)

def _generate_localization_windows(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colored = ((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 35)).astype(np.uint8)
    edges = (cv2.Canny(image, 60, 150) > 0).astype(np.uint8)
    ci = cv2.integral(colored)
    ei = cv2.integral(edges)
    proposals: list[tuple[int, int, int, int]] = []

    def sums(integral: np.ndarray, b: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = b.T
        return integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]

    for fraction in LOC_CONFIG["scales"]:
        for ratio in LOC_CONFIG["ratios"]:
            bw = round(np.sqrt(width * height * fraction * ratio))
            bh = round(np.sqrt(width * height * fraction / ratio))
            if min(bw, bh) < LOC_CONFIG["min_side"] or bw > width or bh > height:
                continue
            xs = np.unique(np.r_[np.arange(0, width - bw + 1, max(3, bw // 3)), width - bw])
            ys = np.unique(np.r_[np.arange(0, height - bh + 1, max(3, bh // 3)), height - bh])
            xx, yy = np.meshgrid(xs, ys)
            b = np.c_[
                xx.ravel(), yy.ravel(), xx.ravel() + bw, yy.ravel() + bh
            ].astype(int)
            color = sums(ci, b) / (bw * bh)
            edge = sums(ei, b) / (bw * bh)
            cheap = np.sqrt(color) * np.minimum(edge / 0.10, 1.0)
            cap = LOC_CONFIG["per_shape"]
            if len(b) > cap:
                ranked = np.argsort(-cheap, kind="stable")[: max(1, cap - 15)]
                uniform = np.linspace(0, len(b) - 1, 15, dtype=int)
                b = b[np.unique(np.r_[ranked, uniform])]
            proposals.extend(map(tuple, b))

    red = (
        ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168))
        & (hsv[:, :, 1] > 65)
        & (hsv[:, :, 2] > 45)
    ).astype(np.uint8) * 255
    for mask in [red, colored * 255]:
        for kernel_size in (3, 7, 13):
            m = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8)
            )
            contours, _ = cv2.findContours(
                m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:45]
            for contour in contours:
                x, y, bw, bh = cv2.boundingRect(contour)
                if bw * bh < 35 or min(bw, bh) < 4:
                    continue
                for padding in (0.0, 0.15, 0.35):
                    proposals.append(
                        _clip_box(
                            (
                                x - padding * bw,
                                y - padding * bh,
                                x + bw * (1 + padding),
                                y + bh * (1 + padding),
                            ),
                            width,
                            height,
                        )
                    )
                proposals.append(_clip_box((x, y, x + bw, y + 2 * bh), width, height))
                proposals.append(_clip_box((x, y - bh, x + bw, y + bh), width, height))

    proposals.append((0, 0, width, height))
    proposals = list(dict.fromkeys(proposals))
    return proposals[: LOC_CONFIG["max_candidates"]]

def _normalize_hog_cfg(raw_cfg: dict[str, Any], default_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(default_cfg)
    if isinstance(raw_cfg, dict):
        for k, v in raw_cfg.items():
            if k in ("pixels_per_cell", "cells_per_block") and isinstance(v, (list, tuple)):
                cfg[k] = tuple(int(x) for x in v)
            else:
                cfg[k] = v
    return cfg

def extract_spatial_hsv(
    image_bgr: np.ndarray,
    image_size: tuple[int, int] = HOG_DEFAULT_IMAGE_SIZE,
    hsv_bins: tuple[int, int, int] = HSV_DEFAULT_BINS,
    hsv_grids: tuple[int, ...] = HSV_DEFAULT_GRIDS,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Trích histogram HSV riêng từng kênh trên các vùng không gian."""
    if hsv is None:
        resized = cv2.resize(image_bgr, image_size, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    parts = []
    for grid in hsv_grids:
        for row in range(grid):
            for col in range(grid):
                region = np.ascontiguousarray(
                    hsv[
                        row * height // grid : (row + 1) * height // grid,
                        col * width // grid : (col + 1) * width // grid,
                    ]
                )
                for channel, bins, upper in zip(range(3), hsv_bins, (180, 256, 256)):
                    histogram = cv2.calcHist(
                        [region], [channel], None, [bins], [0, upper]
                    ).ravel()
                    histogram /= max(float(histogram.sum()), 1.0)
                    parts.append(histogram)
    return np.concatenate(parts).astype(np.float32)

def extract_enhanced_hsv(
    hsv: np.ndarray,
    hsv_bins: tuple[int, int, int] = HSV_DEFAULT_BINS,
    hsv_grids: tuple[int, ...] = HSV_DEFAULT_GRIDS,
    joint_bins: tuple[int, int] = HSV_DEFAULT_JOINT_BINS,
    hue_min_s: int = HSV_DEFAULT_HUE_MIN_S,
    hue_min_v: int = HSV_DEFAULT_HUE_MIN_V,
) -> np.ndarray:
    """Trích histogram HSV mở rộng (mask Hue + 2D H-S, S-V + căn bậc hai)."""
    height, width = hsv.shape[:2]
    parts = []
    for grid in hsv_grids:
        for row in range(grid):
            for col in range(grid):
                region = np.ascontiguousarray(
                    hsv[
                        row * height // grid : (row + 1) * height // grid,
                        col * width // grid : (col + 1) * width // grid,
                    ]
                )
                hue_mask = (
                    (region[:, :, 1] >= hue_min_s) & (region[:, :, 2] >= hue_min_v)
                ).astype(np.uint8) * 255
                histograms = []
                for channel, bins, upper in zip(range(3), hsv_bins, (180, 256, 256)):
                    mask = hue_mask if channel == 0 else None
                    histograms.append(
                        cv2.calcHist([region], [channel], mask, [bins], [0, upper]).ravel()
                    )
                histograms.append(
                    cv2.calcHist(
                        [region], [0, 1], None, list(joint_bins), [0, 180, 0, 256]
                    ).ravel()
                )
                histograms.append(
                    cv2.calcHist(
                        [region], [1, 2], None, list(joint_bins), [0, 256, 0, 256]
                    ).ravel()
                )
                for histogram in histograms:
                    histogram /= max(float(histogram.sum()), 1.0)
                    parts.append(np.sqrt(histogram) / grid)
    return np.concatenate(parts).astype(np.float32)

def extract_hog_hsv_features(
    image_bgr: np.ndarray,
    feature_config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Trích vector đặc trưng 11988 chiều (hog_fine, hsv_baseline, hog_coarse, hsv_enhanced)."""
    cfg = feature_config if isinstance(feature_config, dict) else {}
    raw_size = cfg.get("image_size", HOG_DEFAULT_IMAGE_SIZE)
    image_size = (int(raw_size[0]), int(raw_size[1]))
    hog_cfg = _normalize_hog_cfg(cfg.get("hog_config"), HOG_DEFAULT_CONFIG)
    hog_coarse_cfg = _normalize_hog_cfg(
        cfg.get("hog_coarse_config"), HOG_DEFAULT_COARSE_CONFIG
    )
    hsv_bins = tuple(int(x) for x in cfg.get("hsv_bins", HSV_DEFAULT_BINS))
    hsv_grids = tuple(int(x) for x in cfg.get("hsv_grids", HSV_DEFAULT_GRIDS))
    joint_bins = tuple(int(x) for x in cfg.get("joint_bins", HSV_DEFAULT_JOINT_BINS))
    hue_min_s = int(cfg.get("hue_min_s", HSV_DEFAULT_HUE_MIN_S))
    hue_min_v = int(cfg.get("hue_min_v", HSV_DEFAULT_HUE_MIN_V))

    resized = cv2.resize(image_bgr, image_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    return np.concatenate(
        [
            hog(gray, **hog_cfg, feature_vector=True, visualize=False),
            extract_spatial_hsv(image_bgr, image_size, hsv_bins, hsv_grids, hsv=hsv),
            hog(gray, **hog_coarse_cfg, feature_vector=True, visualize=False),
            extract_enhanced_hsv(
                hsv, hsv_bins, hsv_grids, joint_bins, hue_min_s, hue_min_v
            ),
        ]
    ).astype(np.float32)


def _complete_color_boundary(
    image: np.ndarray, box: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    rx1, ry1, rx2, ry2 = _clip_box(
        (x1 - 0.65 * bw, y1 - 0.65 * bh, x2 + 0.65 * bw, y2 + 0.65 * bh),
        width,
        height,
    )
    roi = image[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 40)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best: tuple[int, tuple[int, int, int, int]] | None = None
    for label in range(1, count):
        cx, cy, cw, ch, area = stats[label]
        if area < 0.10 * bw * bh:
            continue
        core = components[y1 - ry1 : y2 - ry1, x1 - rx1 : x2 - rx1]
        overlap = int((core == label).sum())
        if overlap < 0.15 * bw * bh:
            continue
        touches = sum(
            [
                cx == 0 and rx1 > 0,
                cy == 0 and ry1 > 0,
                cx + cw >= roi.shape[1] and rx2 < width,
                cy + ch >= roi.shape[0] and ry2 < height,
            ]
        )
        if touches >= 2:
            continue
        candidate = _clip_box(
            (
                min(x1, rx1 + cx - 0.04 * cw),
                min(y1, ry1 + cy - 0.04 * ch),
                max(x2, rx1 + cx + 1.04 * cw),
                max(y2, ry1 + cy + 1.04 * ch),
            ),
            width,
            height,
        )
        ratio = (candidate[2] - candidate[0]) * (candidate[3] - candidate[1]) / (bw * bh)
        if 1.02 < ratio <= 2.5 and (best is None or overlap > best[0]):
            best = (overlap, candidate)
    return best[1] if best is not None else box


def complete_boundary(image,box):
    """Recover connected flag-colored material without joining all foliage/poles.

    Hue bins cover the entire hue circle. No country or image location is used.
    The caller must verify the expanded crop with the learned models.
    """
    h,w=image.shape[:2];x1,y1,x2,y2=box;bw=x2-x1;bh=y2-y1
    rx1,ry1,rx2,ry2=_clip_box((x1-.65*bw,y1-.65*bh,x2+.65*bw,y2+.65*bh),w,h)
    roi=image[ry1:ry2,rx1:rx2];hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    saturated=(hsv[:,:,1]>=55)&(hsv[:,:,2]>=40)
    best=None
    for center in range(0,180,22):
        distance=np.abs(hsv[:,:,0].astype(float)-center)
        original=(saturated&(np.minimum(distance,180-distance)<18)).astype(np.uint8)
        for size in (5,7):
            mask=cv2.morphologyEx(original,cv2.MORPH_OPEN,np.ones((size,size),np.uint8))
            mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            count,components,stats,_=cv2.connectedComponentsWithStats(mask,8)
            core=components[y1-ry1:y2-ry1,x1-rx1:x2-rx1]
            for label in range(1,count):
                cx,cy,cw,ch,area=stats[label]
                overlap=int((core==label).sum())
                if area<.1*bw*bh or overlap<.15*bw*bh:continue
                touches=sum((cx==0 and rx1>0,cy==0 and ry1>0,
                    cx+cw>=roi.shape[1] and rx2<w,cy+ch>=roi.shape[0] and ry2<h))
                if touches>=2:continue
                candidate=_clip_box((min(x1,rx1+cx-.04*cw),min(y1,ry1+cy-.04*ch),
                    max(x2,rx1+cx+1.04*cw),max(y2,ry1+cy+1.04*ch)),w,h)
                ratio=(candidate[2]-candidate[0])*(candidate[3]-candidate[1])/(bw*bh)
                if 1.02<ratio<=2.5 and (best is None or overlap>best[0]):best=(overlap,candidate)
    return best[1] if best else _complete_color_boundary(image,box)
```

</details>

### `hog_hsv_svm/localization.py`

<details>
<summary>Mở mã nguồn đầy đủ (170 dòng)</summary>

```python
"""Propose complete flags when a fabric color has disconnected visible regions.

All proposals are still accepted and ranked by the trained binary SVM and box
models. This module never reads country labels or regression annotations.
"""
from itertools import combinations

import cv2
import numpy as np

from . import features as rt


def paired_color_proposals(image):
    small,scale=rt._resize_for_localization(image)
    hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
    height,width=small.shape[:2];boxes=[]
    for center in range(0,180,22):
        delta=np.abs(hsv[:,:,0].astype(float)-center)
        mask=((np.minimum(delta,180-delta)<18)&(hsv[:,:,1]>60)&(hsv[:,:,2]>40)).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        regions=[]
        for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:4]:
            x,y,w,h=cv2.boundingRect(contour)
            if min(w,h)>=8 and cv2.contourArea(contour)>=.003*height*width:
                regions.append((x,y,x+w,y+h))
        for a,b in combinations(regions,2):
            aw,ah=a[2]-a[0],a[3]-a[1];bw,bh=b[2]-b[0],b[3]-b[1]
            overlap_x=max(0,min(a[2],b[2])-max(a[0],b[0]))
            overlap_y=max(0,min(a[3],b[3])-max(a[1],b[1]))
            gap_x=max(0,max(a[0],b[0])-min(a[2],b[2]))
            gap_y=max(0,max(a[1],b[1])-min(a[3],b[3]))
            horizontal_bands=(min(aw,bw)>=.5*max(aw,bw) and overlap_x>=.5*min(aw,bw) and gap_y<=max(aw,bw))
            vertical_bands=(min(ah,bh)>=.5*max(ah,bh) and overlap_y>=.5*min(ah,bh) and gap_x<=max(ah,bh))
            if not (horizontal_bands or vertical_bands):continue
            x,y=min(a[0],b[0]),min(a[1],b[1])
            z,t=max(a[2],b[2]),max(a[3],b[3]);w,h=z-x,t-y
            if .3<w/h<5:
                # A small border retains folds and edges lost by color masks.
                box=np.array([x-.05*w,y-.05*h,z+.05*w,t+.05*h])*np.array([*scale,*scale])
                boxes.append(rt._clip_box(box,image.shape[1],image.shape[0]))
    return list(dict.fromkeys(boxes))


def propose(image,coarse,budget=96):
    return list(dict.fromkeys(rt.propose(image,coarse,budget)+paired_color_proposals(image)))


class FlagLocalizer(rt.BaseFlagLocalizer):
    def _detect(self,image,return_candidates=False):
        b=self.bundle
        boxes=propose(image,b['coarse'],b.get('proposal_budget',96))
        features=rt.candidate_features(image,boxes,b['feature_config'])
        embedded=b['embedding'].transform(features)
        margin=b['verifier'].decision_function(embedded)
        quality=np.clip(b['box_quality'].predict(embedded),0,1)
        eligible=np.flatnonzero(margin>=b.get('min_margin',0.))
        weight=b.get('coarse_weight',0.)
        low=rt.candidate_coarse_scores(image,boxes,b['coarse']) if weight else np.zeros(len(boxes))
        ranking=rt.ranking_scores(margin,quality,low,weight,b.get('rank','foreground'))
        best=int(eligible[np.argmax(ranking[eligible])]) if len(eligible) else int(np.argmax(margin))
        box=boxes[best];final_margin=float(margin[best]);final_quality=float(quality[best]);final_score=float(ranking[best]);completed=False
        if len(eligible) and b.get('complete_boundary',False):
            expanded=rt.expanded_boundary(image,box)
            if expanded!=box:
                f=rt.candidate_features(image,[expanded],b['feature_config']);e=b['embedding'].transform(f)
                em=float(b['verifier'].decision_function(e)[0]);eq=float(np.clip(b['box_quality'].predict(e)[0],0,1))
                if em>=b.get('min_margin',0.) and eq>=final_quality-b.get('completion_tolerance',.4):
                    ec=float(rt.candidate_coarse_scores(image,[expanded],b['coarse'])[0]) if weight else 0.
                    final_score=float(rt.ranking_scores(np.array([em]),np.array([eq]),np.array([ec]),weight,b.get('rank','foreground'))[0])
                    box=expanded;final_margin=em;final_quality=eq;completed=True
        tightened = None
        if len(eligible) and b.get('compact_boundary_enabled', False):
            tightened = refine_compact_boundary(image, box, b, final_quality)
            if tightened is not None:
                box = tightened['bbox']; final_margin = tightened['margin']
                final_quality = tightened['quality']; final_score = tightened['score']
        result=dict(bbox=list(box),localization_score=final_score,box_quality=final_quality,
            detected=bool(len(eligible)),foreground_margin=final_margin,boundary_completed=completed)
        if not len(eligible):result['rejection_reason']='SVM cờ/nền chưa chấp nhận vùng ứng viên nào; không ép phân loại nền thành quốc gia.'
        result['boundary_tightened'] = tightened is not None
        if tightened is not None:result['tightening_evidence'] = tightened['evidence']
        if return_candidates:result.update(candidate_boxes=[list(x) for x in boxes],candidate_margins=margin.tolist(),candidate_quality=quality.tolist())
        return result


"""Conservative, country-independent removal of uniform background around a flag."""
import cv2
import numpy as np
from hog_hsv_svm import features as rt


def compact_boundary_candidates(image, box):
    """Keep a substantial fabric component only when discarded borders agree in hue."""
    small, scale = rt._resize_for_localization(image)
    x1, y1, x2, y2 = rt._clip_box(
        np.array(box) / np.array([*scale, *scale]), small.shape[1], small.shape[0])
    roi = small[y1:y2, x1:x2]
    height, width = roi.shape[:2]
    if min(height, width) < 24:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.float32)
    valid = (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 40)
    candidates = {}
    for center in range(0, 180, 22):
        distance = np.abs(hue - center)
        mask = (valid & (np.minimum(distance, 180-distance) < 18)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:2]:
            left, top, bw, bh = cv2.boundingRect(contour)
            if cv2.contourArea(contour) < .20 * width * height:
                continue
            padding = max(1, round(.005 * max(bw, bh)))
            a, b = max(0, left-padding), max(0, top-padding)
            c, d = min(width, left+bw+padding), min(height, top+bh+padding)
            area_fraction = (c-a)*(d-b)/(width*height)
            # Preserve already compact crops; only remove substantial background.
            if not .55 <= area_fraction <= .80:
                continue
            outside = np.ones((height, width), bool)
            outside[b:d, a:c] = False
            outside_valid = outside & valid
            if outside_valid.sum() < .15 * outside.sum():
                continue
            counts = np.bincount((hue[outside_valid] // 10).astype(int), minlength=18)
            background_bin = max(range(18), key=lambda i: sum(counts[(i+j) % 18] for j in (-1, 0, 1)))
            delta = np.abs(hue - (10*background_bin+5))
            background = valid & (np.minimum(delta, 180-delta) < 20)
            agreement = float(background[outside_valid].mean())
            if agreement < .90:
                continue
            # Two discarded borders must support the same background color.
            edges = [(a > 2, background[:, :2]), (b > 2, background[:2, :]),
                     (width-c > 2, background[:, -2:]), (height-d > 2, background[-2:, :])]
            supported_edges = sum(trimmed and float(edge.mean()) >= .35 for trimmed, edge in edges)
            if supported_edges < 2:
                continue
            candidate = rt._clip_box(
                np.array([x1+a, y1+b, x1+c, y1+d])*np.array([*scale, *scale]),
                image.shape[1], image.shape[0])
            candidates[candidate] = dict(background_agreement=agreement, retained_area=area_fraction)
    return [(candidate, evidence) for candidate, evidence in candidates.items()]


def refine_compact_boundary(image, box, bundle, previous_quality):
    candidates = compact_boundary_candidates(image, box)
    if not candidates:
        return None
    boxes = [candidate for candidate, _ in candidates]
    features = rt.candidate_features(image, boxes, bundle['feature_config'])
    embedded = bundle['embedding'].transform(features)
    margin = bundle['verifier'].decision_function(embedded)
    quality = np.clip(bundle['box_quality'].predict(embedded), 0, 1)
    accepted = np.flatnonzero((margin >= bundle.get('min_margin', 0.)) &
                              (quality >= previous_quality-.08))
    if not len(accepted):
        return None
    best = max(accepted, key=lambda i: (quality[i], margin[i]))
    chosen = boxes[best]
    weight = bundle.get('coarse_weight', 0.)
    coarse = float(rt.candidate_coarse_scores(image, [chosen], bundle['coarse'])[0]) if weight else 0.
    score = float(rt.ranking_scores(margin[best:best+1], quality[best:best+1],
                  np.array([coarse]), weight, bundle.get('rank', 'foreground'))[0])
    return dict(bbox=chosen, margin=float(margin[best]), quality=float(quality[best]),
                score=score, evidence=candidates[best][1])
```

</details>

### `hog_hsv_svm/country_lighting.py`

<details>
<summary>Mở mã nguồn đầy đủ (56 dòng)</summary>

```python
"""Two photometric views for the trained HOG/HSV country SVM.

The second view suppresses background and lifts shadows. A country-independent
margin gate keeps the original view unless its SVM score improves. No labels or
fixture coordinates are read at inference time.
"""
import cv2
import numpy as np

from . import features as rt


def foreground_gamma(image, gamma=.7, max_side=576, min_portrait_ratio=1.5):
    h,w=image.shape[:2]
    # Upright narrow crops contain strong perspective distortion and large
    # corner backgrounds. Preserve ordinary landscape flag representations.
    if h/max(w,1)<min_portrait_ratio:return image
    if min(h,w)<12:return image
    scale=min(1.,max_side/max(h,w))
    small=cv2.resize(image,(max(12,round(w*scale)),max(12,round(h*scale))),interpolation=cv2.INTER_AREA)
    h,w=small.shape[:2];border=max(1,min(8,min(h,w)//10))
    mask=np.zeros((h,w),np.uint8)
    bg=np.zeros((1,65),np.float64);fg=np.zeros((1,65),np.float64)
    cv2.setRNGSeed(42)
    try:cv2.grabCut(small,mask,(border,border,w-2*border,h-2*border),bg,fg,5,cv2.GC_INIT_WITH_RECT)
    except cv2.error:return image
    keep=(mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD)
    if not .1<float(keep.mean())<.98:return image
    normalized=np.clip(255*np.power(small.astype(np.float32)/255.,gamma),0,255).astype(np.uint8)
    normalized[~keep]=np.median(normalized[keep],axis=0)
    return normalized


def features(image,config):
    cfg=dict(config);view_cfg=cfg.pop('country_preprocessing',{})
    base=rt.extract_hog_hsv_features(image,cfg)
    normalized=foreground_gamma(image,gamma=view_cfg.get('gamma',.7),max_side=view_cfg.get('max_side',576),
        min_portrait_ratio=view_cfg.get('min_portrait_ratio',1.5))
    if normalized is image:return np.concatenate([base,base])
    return np.concatenate([base,rt.extract_hog_hsv_features(normalized,cfg)])


class LightingViewSVM:
    def __init__(self,base,min_gain=0.,max_base_margin=0.):
        self.base=base;self.min_gain=min_gain;self.max_base_margin=max_base_margin
        self.classes_=base.classes_

    def decision_function(self,x):
        x=np.asarray(x)
        if x.ndim!=2 or x.shape[1]!=23976:raise ValueError('LightingViewSVM requires two 11988-dimensional HOG/HSV views')
        original=self.base.decision_function(x[:,:11988]);enhanced=self.base.decision_function(x[:,11988:])
        use=(original.max(axis=1)<self.max_base_margin)&(enhanced.max(axis=1)>=original.max(axis=1)+self.min_gain)
        return np.where(use[:,None],enhanced,original)

    def predict(self,x):
        return self.classes_[np.argmax(self.decision_function(x),axis=1)]
```

</details>

### `hog_hsv_svm/country_portrait_features.py`

<details>
<summary>Mở mã nguồn đầy đủ (19 dòng)</summary>

```python
"""Resolution-consistent HOG/HSV views for portrait flag photographs."""
import cv2
import numpy as np
from . import features as rt
from .country_lighting import foreground_gamma


def features(image,config):
    cfg=dict(config);view=cfg.pop('country_preprocessing',{})
    base=rt.extract_hog_hsv_features(image,cfg)
    h,w=image.shape[:2];ratio=view.get('min_portrait_ratio',1.5)
    if min(h,w)<12 or h/max(w,1)<ratio:return np.concatenate([base,base])
    # GrabCut's border and neighborhoods must represent the same geometry at
    # every input resolution, including photos smaller than the working size.
    side=view.get('max_side',576);scale=side/max(h,w)
    canonical=cv2.resize(image,(max(12,round(w*scale)),max(12,round(h*scale))),interpolation=cv2.INTER_AREA)
    normalized=foreground_gamma(canonical,gamma=view.get('gamma',.7),max_side=side,min_portrait_ratio=ratio)
    if normalized is canonical:return np.concatenate([base,base])
    return np.concatenate([base,rt.extract_hog_hsv_features(normalized,cfg)])
```

</details>

### `hog_hsv_svm/country_classifier.py`

<details>
<summary>Mở mã nguồn đầy đủ (19 dòng)</summary>

```python
"""An original country SVM with a separately trained portrait-lighting view."""
import numpy as np


class AdaptedLightingSVM:
    def __init__(self,base,enhanced,min_gain=0.,max_base_margin=0.):
        if not np.array_equal(base.classes_,enhanced.classes_):raise ValueError('Country classes differ between trained SVMs')
        self.base=base;self.enhanced=enhanced;self.min_gain=min_gain;self.max_base_margin=max_base_margin
        self.classes_=base.classes_;self.n_features_in_=23976

    def decision_function(self,x):
        x=np.asarray(x)
        if x.ndim!=2 or x.shape[1]!=self.n_features_in_:raise ValueError('Country classifier requires two HOG/HSV views')
        original=self.base.decision_function(x[:,:11988]);normalized=self.enhanced.decision_function(x[:,11988:])
        changed=np.any(x[:,:11988]!=x[:,11988:],axis=1)
        use=changed&(original.max(axis=1)<self.max_base_margin)&(normalized.max(axis=1)>=original.max(axis=1)+self.min_gain)
        return np.where(use[:,None],normalized,original)

    def predict(self,x):return self.classes_[np.argmax(self.decision_function(x),axis=1)]
```

</details>

### `scripts/train_country.py`

<details>
<summary>Mở mã nguồn đầy đủ (80 dòng)</summary>

```python
"""Train country SVM views using only original TRAIN annotations.

Add generic shadow, foreground and perspective examples. No user photograph or
validation/test label is used by fitting. Selection is a separate operation.
"""
from pathlib import Path
import csv,hashlib,io,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hog_hsv_svm.workflow import dataset_path, validate_inputs
import cv2,joblib,numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from hog_hsv_svm import features as rt
from hog_hsv_svm import country_lighting as lighting


def main():
    getattr(sys.stdout,'reconfigure',lambda **kw:None)(encoding='utf-8');threadpool_limits(4);cv2.setNumThreads(4)
    # Avoid Windows native allocation dialogs; propagate failures to the runner.
    import ctypes
    (ctypes.windll.kernel32.SetErrorMode(3) if hasattr(ctypes,'windll') else None)
    digest=hashlib.sha256(Path(__file__).read_bytes()+Path(lighting.__file__).read_bytes()).hexdigest()[:12]
    out=ROOT/'reports/training';out.mkdir(parents=True,exist_ok=True)
    base=joblib.load(ROOT/'training_assets/baseline_classifier.joblib');cfg=base['feature_config']
    canonical={s.lower():s for s in base['classes']};dataset=dataset_path()
    validate_inputs(hashlib.sha256(dataset.read_bytes()).hexdigest())
    data=zipfile.ZipFile(dataset);records=list(csv.DictReader(io.StringIO(data.read('train/_annotations.csv').decode('utf-8-sig'))))
    path=out/'augmented_train.npz'
    if path.exists():
        with np.load(path) as saved:extra=saved['features'];extra_y=saved['labels']
    else:
        features=[];labels=[];rng=np.random.default_rng(582);start=time.perf_counter()
        for i,r in enumerate(records):
            image=cv2.imdecode(np.frombuffer(data.read('train/'+r['filename']),np.uint8),cv2.IMREAD_COLOR)
            x,y,z,t=[int(float(r[k])) for k in ('xmin','ymin','xmax','ymax')];crop=image[y:t,x:z]
            # Foreground normalization is fitted alongside untouched old samples.
            changed=lighting.foreground_gamma(crop)
            features.append(rt.extract_hog_hsv_features(changed,cfg));labels.append(canonical[r['class'].lower()])
            # A slanted fabric view: retained full quadrilateral, shadows and
            # channel gains; identical sampling rules for all eleven countries.
            source=cv2.resize(crop,(192,144),interpolation=cv2.INTER_AREA)
            for _ in range(2):
                rotated=np.ascontiguousarray(np.rot90(source,int(rng.integers(0,4))))
                rotated=cv2.resize(rotated,(192,144),interpolation=cv2.INTER_AREA)
                gains=np.exp(rng.normal(0,.18,3));gamma=rng.uniform(.65,1.5)
                cast=np.clip(255*np.power(np.clip(rotated.astype(float)*gains,0,255)/255.,gamma),0,255).astype(np.uint8)
                quad=np.array([[rng.uniform(0,55),rng.uniform(0,30)],
                    [rng.uniform(135,191),rng.uniform(0,45)],
                    [rng.uniform(135,191),rng.uniform(100,143)],
                    [rng.uniform(0,55),rng.uniform(100,143)]],np.float32)
                matrix=cv2.getPerspectiveTransform(np.array([[0,0],[191,0],[191,143],[0,143]],np.float32),quad)
                fill=tuple(float(v) for v in np.median(cast.reshape(-1,3),axis=0))
                warped=cv2.warpPerspective(cast,matrix,(192,144),borderMode=cv2.BORDER_CONSTANT,borderValue=fill)
                features.append(rt.extract_hog_hsv_features(warped,cfg));labels.append(canonical[r['class'].lower()])
            if (i+1)%200==0:print('TRAIN',i+1,'/',len(records),'seconds',round(time.perf_counter()-start),flush=True)
        extra=np.stack(features);extra_y=np.array(labels);np.savez(path,features=extra,labels=extra_y)
    old_y=np.load(ROOT/'cache/baseline/train_country.npy');indices=np.flatnonzero(old_y!='')
    old_x=np.load(ROOT/'cache/baseline/train_X.npy',mmap_mode='r');pre=base['pipeline'].named_steps['features']
    total=len(indices)+len(extra);z=np.empty((total,10938),np.float32)
    for start in range(0,len(indices),256):
        b=pre.transform(old_x[indices[start:start+256]]);z[start:start+len(b)]=b
    for start in range(0,len(extra),256):
        b=pre.transform(extra[start:start+256]);z[len(indices)+start:len(indices)+start+len(b)]=b
    y=np.r_[old_y[indices],extra_y]
    for C in (.05,.1):
        model_path=out/f'country_C{C}.joblib'
        if model_path.exists():continue
        print('FIT country',C,'rows',len(y),flush=True)
        svm=LinearSVC(C=C,class_weight='balanced',dual='auto',tol=.001,max_iter=6000,random_state=582)
        svm.fit(z,y);joblib.dump(Pipeline([('features',pre),('svm',svm)]),model_path)
    provenance=dict(train_annotations=len(records),original_train_samples=len(indices),added_train_samples=len(extra),
        total_samples=total,user_images_used_for_fitting=False,validation_used_for_fitting=False,test_used_for_fitting=False,
        dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),seed=582)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    (ROOT/'reports/training/latest.json').write_text(json.dumps(dict(directory=str(out.relative_to(ROOT))),indent=2))
    print('TRAIN completed',out,flush=True)


if __name__=='__main__':main()
```

</details>

### `scripts/evaluate_country.py`

<details>
<summary>Mở mã nguồn đầy đủ (87 dòng)</summary>

```python
"""Validate country preprocessing on development data; never select on test."""
from pathlib import Path
import csv,hashlib,io,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hog_hsv_svm.workflow import dataset_path, validate_inputs
import cv2,joblib,numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
from hog_hsv_svm import country_portrait_features as lighting
from hog_hsv_svm.country_lighting import LightingViewSVM
from hog_hsv_svm.localization import FlagLocalizer


def main():
    getattr(sys.stdout,'reconfigure',lambda **kw:None)(encoding='utf-8');threadpool_limits(4);cv2.setNumThreads(4)
    base=joblib.load(ROOT/'training_assets/baseline_classifier.joblib');cfg=base['feature_config']
    digest=hashlib.sha256(Path(lighting.__file__).read_bytes()).hexdigest()[:12]
    out=ROOT/'reports/evaluation';out.mkdir(parents=True,exist_ok=True)
    dataset = dataset_path()
    validate_inputs(hashlib.sha256(dataset.read_bytes()).hexdigest())
    data=zipfile.ZipFile(dataset)
    def load(name):return cv2.imdecode(np.frombuffer(data.read(name),np.uint8),cv2.IMREAD_COLOR)
    def extract(name,cases):
        path=out/(name+'.npz')
        if path.exists():
            with np.load(path) as saved:
                return dict(features=saved['features'],cases=saved['cases'],
                    target=np.full(len(saved['features']),'') if name=='val_scene' else saved['target'])
        rows=[];labels=[];names=[]
        for i,(image,label,case) in enumerate(cases):
            rows.append(lighting.features(image,cfg));labels.append(label);names.append(case)
            if (i+1)%40==0:print(name,i+1,flush=True)
        result=dict(features=np.stack(rows),target=np.array(labels,dtype=str),cases=np.array(names));np.savez(path,**result);return result
    # Locked reference localizer boxes, never chosen using country classifier scores.
    scenes=json.loads((ROOT/'reports/reference/validation_results.json').read_text())['rows']
    annotations={}
    records=list(csv.DictReader(io.StringIO(data.read('valid/_annotations.csv').decode('utf-8-sig'))))
    for r in records:annotations.setdefault('valid/'+r['filename'],[]).append(r)
    scene_cases=[];truth=[]
    for r in scenes:
        image=load(r['file']);x,y,z,t=r['bbox'];scene_cases.append((image[y:t,x:z],r['country'],r['file']))
        truth.append(annotations[r['file']][0]['class'])
    val=extract('val_scene',scene_cases)
    gt_cases=[]
    canonical={s.lower():s for s in base['classes']}
    for r in records:
        image=load('valid/'+r['filename']);x,y,z,t=[int(float(r[k])) for k in ('xmin','ymin','xmax','ymax')]
        gt_cases.append((image[y:t,x:z],canonical[r['class'].lower()],r['filename']))
    gt=extract('val_crop',gt_cases)
    regression=[]
    previous=json.loads((ROOT/'reports/reference/regression_weight_0.5.json').read_text())
    lookup={r['file']:r for r in previous}
    detector=FlagLocalizer(joblib.load(ROOT/'models/flag_localizer.joblib'))
    for filename,label,widths in [
        ('vietnam_backlit.png','Vietnam',(339,480,678,1024,1356)),
        ('thailand_waving_sky.png','Thailand',(281,411,563,750,1126)),
        ('myanmar_vertical_scene.png','Myanmar',(320,480,640,960,1280))]:
        original=Image.open(ROOT/'tests/fixtures'/filename).convert('RGB')
        for method in ('area','lanczos'):
            for width in widths:
                height=round(original.height*width/original.width)
                if method=='area':im=cv2.cvtColor(cv2.resize(np.array(original),(width,height),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR)
                else:im=cv2.cvtColor(np.array(original.resize((width,height),Image.Resampling.LANCZOS)),cv2.COLOR_RGB2BGR)
                name=f'regression/{label}_{method}_{width}'
                box=lookup[name]['bbox'] if name in lookup else detector.detect(im)['bbox']
                x,y,z,t=box;regression.append((im[y:t,x:z],label,name))
    for path in sorted((ROOT/'flag_images').glob('*.webp')):
        regression.append((cv2.imread(str(path)),path.stem,path.stem+'_reference'))
    thai=cv2.imread(str(ROOT/'tests/fixtures/thailand_waving_sky.png'));regression.append((thai[228:513,170:512],'Thailand','thailand_cropped'))
    reg=extract('regression',regression);search=[]
    scene_target=np.array([canonical[s.lower()] for s in truth]);detected=np.array([r['detected'] for r in scenes]);iou=np.array([r['iou'] for r in scenes])
    for gain in (0.,.1,.2,.3):
        for limit in (0.,.25):
            model=LightingViewSVM(base['pipeline'],min_gain=gain,max_base_margin=limit)
            sp=model.predict(val['features']);gp=model.predict(gt['features']);rp=model.predict(reg['features'])
            row=dict(min_gain=gain,max_base_margin=limit,scene_accuracy=float(np.mean(detected&(iou>=.5)&(sp==scene_target))),
                crop_accuracy=float(np.mean(gp==gt['target'])),regression_correct=int(np.sum(rp==reg['target'])),regression_total=len(rp),
                regression_failures=reg['cases'][rp!=reg['target']].tolist())
            search.append(row);print('VALIDATION',row,flush=True)
    eligible=[r for r in search if r['scene_accuracy']>=.725 and r['crop_accuracy']>=.91 and r['regression_correct']==r['regression_total']]
    selected=max(eligible,key=lambda r:(r['scene_accuracy'],r['crop_accuracy'],-r['max_base_margin'],r['min_gain'])) if eligible else None
    report=dict(candidates=search,selected=selected,user_images_used_for_fitting=False,test_used_for_selection=False)
    (out/'selection.json').write_text(json.dumps(report,indent=2));(ROOT/'reports/evaluation/latest.json').write_text(json.dumps(dict(directory=str(out.relative_to(ROOT)),selected=selected),indent=2))
    print('SELECTED',selected,flush=True)


if __name__=='__main__':main()
```

</details>

### `scripts/select_country.py`

<details>
<summary>Mở mã nguồn đầy đủ (58 dòng)</summary>

```python
"""Select the trained lighting adapter on validation and development cases."""
from pathlib import Path
import csv,hashlib,io,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hog_hsv_svm.workflow import dataset_path, validate_inputs
import joblib,numpy as np
from threadpoolctl import threadpool_limits
from hog_hsv_svm.country_classifier import AdaptedLightingSVM
from hog_hsv_svm import country_portrait_features, country_lighting


def main():
    getattr(sys.stdout,'reconfigure',lambda **kw:None)(encoding='utf-8');threadpool_limits(4)
    base_path=ROOT/'training_assets/baseline_classifier.joblib';bundle=joblib.load(base_path)
    dataset = dataset_path()
    validate_inputs(hashlib.sha256(dataset.read_bytes()).hexdigest())
    data=zipfile.ZipFile(dataset)
    records=list(csv.DictReader(io.StringIO(data.read('valid/_annotations.csv').decode('utf-8-sig'))))
    canonical={s.lower():s for s in bundle['classes']};truth={'valid/'+r['filename']:canonical[r['class'].lower()] for r in records}
    scenes=json.loads((ROOT/'reports/reference/validation_results.json').read_text())['rows']
    source=ROOT/json.loads((ROOT/'reports/evaluation/latest.json').read_text())['directory']
    with np.load(source/'val_scene.npz') as saved:val_x=saved['features']
    with np.load(source/'val_crop.npz') as saved:crop_x=saved['features'];crop_y=saved['target']
    with np.load(source/'regression.npz') as saved:reg_x=saved['features'];reg_y=saved['target'];cases=saved['cases']
    labels=np.array([truth[r['file']] for r in scenes]);valid=np.array([r['detected'] and r['iou']>=.5 for r in scenes])
    train_dir=ROOT/json.loads((ROOT/'reports/training/latest.json').read_text())['directory']
    search=[];models={}
    for path in sorted(train_dir.glob('country_C*.joblib')):
        trained=joblib.load(path)
        for gain in (-.25,0.,.1,.2):
            for limit in (0.,.25):
                name=path.stem+f'_gain{gain}_limit{limit}'
                model=AdaptedLightingSVM(bundle['pipeline'],trained,min_gain=gain,max_base_margin=limit);models[name]=model
                pred=model.predict(val_x);crop=model.predict(crop_x);reg=model.predict(reg_x)
                row=dict(name=name,trained_model=path.name,min_gain=gain,max_base_margin=limit,
                    scene_accuracy=float(np.mean(valid&(pred==labels))),crop_accuracy=float(np.mean(crop==crop_y)),
                    regression_correct=int(np.sum(reg==reg_y)),regression_total=len(reg),regression_failures=cases[reg!=reg_y].tolist())
                search.append(row);print('VALIDATION',row,flush=True)
    eligible=[r for r in search if r['scene_accuracy']>=.725 and r['crop_accuracy']>=.91 and r['regression_correct']==r['regression_total']]
    selected=max(eligible,key=lambda r:(r['scene_accuracy'],r['crop_accuracy'],-r['max_base_margin'],r['min_gain'])) if eligible else None
    (train_dir/'selection.json').write_text(json.dumps(dict(candidates=search,selected=selected),indent=2))
    if selected is not None:
        cfg=dict(bundle['feature_config'],country_preprocessing=dict(recipe='portrait_canonical_gamma',gamma=.7,max_side=576,min_portrait_ratio=1.5))
        release=dict(bundle,pipeline=models[selected['name']],feature_config=cfg,schema='hog_hsv_svm_country',
            best_feature_recipe='enhanced_portrait_lighting',best_model_kind='linear_two_views',validation_accuracy=selected['crop_accuracy'],
            best_C=float(models[selected['name']].enhanced.named_steps['svm'].C),base_C=.1,
            validation_selection=selected,training_summary=json.loads((train_dir/'provenance.json').read_text()),
            evaluation_cache_directory=str(source.relative_to(ROOT)),
            source_country_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
            country_preprocessing_sha256=hashlib.sha256(Path(country_portrait_features.__file__).read_bytes()).hexdigest(),
            training_lighting_sha256=hashlib.sha256(Path(country_lighting.__file__).read_bytes()).hexdigest(),
            country_classifier_sha256=hashlib.sha256((ROOT/'hog_hsv_svm/country_classifier.py').read_bytes()).hexdigest())
        joblib.dump(release,train_dir/'classifier_candidate.joblib')
    (ROOT/'reports/training/selected.json').write_text(json.dumps(dict(directory=str(train_dir.relative_to(ROOT)),selected=selected),indent=2))
    print('SELECTED',selected,flush=True)


if __name__=='__main__':main()
```

</details>

### `scripts/benchmark_country.py`

<details>
<summary>Mở mã nguồn đầy đủ (58 dòng)</summary>

```python
"""Evaluate the previously used test benchmark only after locking selection."""
from pathlib import Path
import csv,hashlib,io,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hog_hsv_svm.workflow import dataset_path, validate_inputs
import cv2,joblib,numpy as np
from threadpoolctl import threadpool_limits
from hog_hsv_svm.country_portrait_features import features
from hog_hsv_svm.features import _bbox_iou_many


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    getattr(sys.stdout,'reconfigure',lambda **kw:None)(encoding='utf-8');threadpool_limits(4);cv2.setNumThreads(4)
    selection=json.loads((ROOT/'reports/training/selected.json').read_text())
    assert selection['selected'] is not None,'No candidate passed validation and every development case'
    out=ROOT/selection['directory'];path=out/'classifier_candidate.joblib';bundle=joblib.load(path);model=bundle['pipeline']
    dataset=dataset_path()
    lock=dict(selected=selection['selected'],classifier_sha256=sha(path),localizer_sha256=sha(ROOT/'models/flag_localizer.joblib'),
        feature_sha256=bundle['country_preprocessing_sha256'],dataset_sha256=sha(dataset))
    lock_path=out/'selection_lock.json'
    if lock_path.exists():assert json.loads(lock_path.read_text())==lock,'Locked release changed; do not retune on test'
    else:lock_path.write_text(json.dumps(lock,indent=2))
    data=zipfile.ZipFile(dataset);records=list(csv.DictReader(io.StringIO(data.read('test/_annotations.csv').decode('utf-8-sig'))))
    canonical={s.lower():s for s in bundle['classes']};annotations={}
    for r in records:annotations.setdefault('test/'+r['filename'],[]).append(r)
    cache=ROOT/bundle['evaluation_cache_directory']
    def load(name):return cv2.imdecode(np.frombuffer(data.read(name),np.uint8),cv2.IMREAD_COLOR)
    def prepare(split,cases):
        target=cache/(split+'.npz')
        if target.exists():
            with np.load(target) as saved:return saved['features'],saved['target']
        x=[];y=[]
        for i,(name,box,label) in enumerate(cases):
            im=load(name);a,b,c,d=box;x.append(features(im[b:d,a:c],bundle['feature_config']));y.append(label)
            if (i+1)%40==0:print(split,i+1,flush=True)
        x=np.stack(x);y=np.array(y,dtype=str);np.savez(target,features=x,target=y);return x,y
    previous=json.loads((ROOT/'reports/reference/test_results.json').read_text())['rows']
    x,_=prepare('test_scene',[(r['file'],r['bbox'],'') for r in previous]);pred=model.predict(x);rows=[]
    for r,label in zip(previous,pred):
        recs=annotations[r['file']];boxes=[[int(float(a[k])) for k in ('xmin','ymin','xmax','ymax')] for a in recs]
        overlaps=_bbox_iou_many(r['bbox'],boxes)
        correct=bool(r['detected'] and any(canonical[a['class'].lower()]==label and overlaps[i]>=.5 for i,a in enumerate(recs)))
        rows.append(dict(r,country=str(label) if r['detected'] else None,end_to_end=correct,
            previous_country=r['country'],previous_correct=r['end_to_end'],expected_countries=[canonical[a['class'].lower()] for a in recs],gt_boxes=boxes))
    gt_cases=[('test/'+r['filename'],[int(float(r[k])) for k in ('xmin','ymin','xmax','ymax')],canonical[r['class'].lower()]) for r in records]
    gx,gy=prepare('test_crop',gt_cases);gp=model.predict(gx)
    report=dict(scene_images=len(rows),scene_correct=sum(r['end_to_end'] for r in rows),scene_accuracy=float(np.mean([r['end_to_end'] for r in rows])),
        crop_samples=len(gy),crop_correct=int(np.sum(gp==gy)),crop_accuracy=float(np.mean(gp==gy)),
        fixed=sum(r['end_to_end'] and not r['previous_correct'] for r in rows),regressed=sum(not r['end_to_end'] and r['previous_correct'] for r in rows),
        localizer_changed=False,benchmark_note='Previously evaluated test split; not used to fit or select the final classifier',rows=rows)
    (out/'test_results.json').write_text(json.dumps(report,indent=2));(out/'test_failures.json').write_text(json.dumps([r for r in rows if not r['end_to_end']],indent=2))
    print('LOCKED BENCHMARK',{k:v for k,v in report.items() if k!='rows'},flush=True)


if __name__=='__main__':main()
```

</details>

### `scripts/run_training_notebook.py`

<details>
<summary>Mở mã nguồn đầy đủ (85 dòng)</summary>

```python
"""Execute the actual notebook cells and persist their real output after each cell."""
import argparse
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback


class Tee(io.TextIOBase):
    def __init__(self,stream,capture,log):self.stream,self.capture,self.log=stream,capture,log
    def write(self,value):
        self.capture.write(value);self.stream.write(value);self.stream.flush()
        self.log.write(value);self.log.flush();return len(value)
    def flush(self):self.stream.flush()
    def reconfigure(self,**kwargs):
        if hasattr(self.stream,'reconfigure'):self.stream.reconfigure(**kwargs)


def main():
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-test',action='store_true')
    parser.add_argument('--notebook',default='hog_hsv_svm/flag_recognition.ipynb')
    parser.add_argument('--from-code-cell',type=int,default=1,help='Resume at a numbered code cell; retain previous recorded outputs')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    os.chdir(root)
    # The CLI saves charts into cell outputs without opening desktop plot windows.
    os.environ.setdefault('MPLBACKEND', 'Agg')
    if args.final_test:os.environ['FLAG_FINAL_TEST']='1'
    path=(root/args.notebook).resolve()
    if not path.is_relative_to(root):raise ValueError('Notebook must be inside the project')
    notebook=json.loads(path.read_text(encoding='utf-8'))
    if not 1<=args.from_code_cell<=sum(c['cell_type']=='code' for c in notebook['cells']):
        raise ValueError('Invalid code cell number')
    log_path=root/notebook.get('metadata',{}).get('artifact_directory','reports/execution')/'training_execution.log'
    if not log_path.resolve().is_relative_to(root):raise ValueError('Log must be inside the project')
    log_path.parent.mkdir(parents=True,exist_ok=True)
    log=log_path.open('a',encoding='utf-8')
    log.write('\nRUN '+time.strftime('%Y-%m-%d %H:%M:%S')+' final_test='+str(args.final_test)+'\n')
    namespace={'__name__':'__main__'}
    counter=0
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        counter+=1
        if counter<args.from_code_cell:continue
        capture=io.StringIO();start=time.time()
        figures_before=len(namespace.get('_NOTEBOOK_FIGURES',[]))
        print(f'Executing notebook cell {counter}',flush=True)
        cell['execution_count']=counter;cell['outputs']=[]
        try:
            with contextlib.redirect_stdout(Tee(sys.stdout,capture,log)),contextlib.redirect_stderr(Tee(sys.stderr,capture,log)):
                source=''.join(cell['source'])
                if cell.get('metadata',{}).get('module_fragment'):
                    header,_,body=source.partition('\n')
                    namespace['_hog_module_magic'](header.removeprefix('%%hog_module '),body)
                else:
                    exec(compile(source,str(path)+f':cell{counter}','exec'),namespace)
        except BaseException as exc:
            cell['outputs']=[dict(output_type='stream',name='stdout',text=capture.getvalue().splitlines(True)),
                dict(output_type='error',ename=type(exc).__name__,evalue=str(exc),traceback=traceback.format_exc().splitlines())]
            path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
            raise
        cell['outputs']=[dict(output_type='stream',name='stdout',text=capture.getvalue().splitlines(True))]
        for figure_path in namespace.get('_NOTEBOOK_FIGURES',[])[figures_before:]:
            figure_path=Path(figure_path).resolve()
            if not figure_path.is_relative_to(root):
                raise ValueError('Notebook figure must be inside the project')
            cell['outputs'].append(dict(output_type='display_data',metadata={},data={
                'image/png':base64.b64encode(figure_path.read_bytes()).decode('ascii'),
                'text/plain':[figure_path.name],
            }))
        cell.setdefault('metadata',{})['execution_seconds']=round(time.time()-start,3)
        path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
    print('Notebook execution complete.',flush=True)
    log.close()


if __name__=='__main__':main()
```

</details>

### `scripts/verify_release.py`

<details>
<summary>Mở mã nguồn đầy đủ (38 dòng)</summary>

```python
"""Check final model predictions against the pre-reorganization baseline."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    target = ROOT / 'tests/fixtures/expected_predictions.json'
    classifier = app.find_hog_classifier_files()[0]
    localizer = app.find_hog_localizer_files()[0]
    paths = sorted((ROOT / 'flag_images').glob('*.webp')) + sorted((ROOT / 'tests/fixtures').glob('*.png'))
    rows = []
    for path in paths:
        image = Image.open(path).convert('RGB')
        result = app._run_hog_inference(image, {}, classifier, localizer, app.HOG_INPUT_SCENE)
        assert result['ok'], result.get('status')
        rows.append(dict(file=path.relative_to(ROOT).as_posix(), detected=result['detected'],
                         country=result.get('top_class'), bbox=list(result['bbox_px']) if result.get('bbox_px') else None))
        print(path.name, result.get('top_class'), flush=True)
    if args.record:
        target.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Recorded', len(rows), 'baseline cases.', flush=True)
    else:
        assert rows == json.loads(target.read_text(encoding='utf-8')), 'Model behavior changed during reorganization'
        print('PASS:', len(rows), 'predictions and bounding boxes match exactly.', flush=True)


if __name__ == '__main__':
    main()
```

</details>

### `app.py`

<details>
<summary>Mở mã nguồn đầy đủ (2681 dòng)</summary>

```python
"""Ứng dụng Gradio demo phân loại và định vị quốc kỳ theo mô hình được chọn:
1. ResNet-18 (FlagLocalizer - Deep Learning).
2. HOG + HSV + SVM: `hog_hsv_svm/flag_recognition.ipynb`.

Hỗ trợ tự động tìm file trọng số trong `app/models/`, `app/`, `checkpoints/`
và thư mục cha lân cận. Chỉ chạy mô hình đang được chọn (không chạy cùng lúc):
    python app/app.py
"""

from __future__ import annotations

import html
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    print(f"[App] Python đang chạy: {sys.executable}", flush=True)
    print(
        "[App] Đang tải thư viện (gradio, torch, torchvision, opencv, scikit-image, scikit-learn)...",
        flush=True,
    )

try:
    import cv2
    import gradio as gr
    import joblib
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    from skimage.feature import hog
    from skimage.feature._hoghistogram import hog_histograms
    from torch import nn
    from torchvision import transforms as T
    from torchvision.models import ResNet18_Weights, resnet18
except ModuleNotFoundError as exc:
    print(
        f"[Lỗi] Thiếu thư viện cần thiết: {exc}\n"
        f"Hãy cài đặt các thư viện trong requirements.txt cho Python này:\n"
        f'    "{sys.executable}" -m pip install -r requirements.txt',
        file=sys.stderr,
        flush=True,
    )
    sys.exit(1)

APP_DIR = Path(__file__).resolve().parent

# Model code is shared through ordinary Python modules.
from hog_hsv_svm import features, localization, country_lighting, country_portrait_features, country_classifier

def _hog_source_sha256(name):
    module = sys.modules[name]
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()

def _hog_get_module(name):
    return sys.modules[name]


PROJECT_ROOT = APP_DIR.parent
FLAG_INFO_PATH = APP_DIR / "flag_info.json"
FLAG_IMAGES_DIR = APP_DIR / "flag_images"

_CPU_WORKERS = min(os.cpu_count() or 4, 8)
_LOC_EXECUTOR = ThreadPoolExecutor(max_workers=_CPU_WORKERS)

DEFAULT_RESNET_CONFIG: dict[str, Any] = {
    "image_size": 224,
    "dropout": 0.2,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}

# Cấu hình đặc trưng HOG + HSV + SVM dùng chung với hog_hsv_svm/features.py
HOG_DEFAULT_IMAGE_SIZE = (128, 96)  # (width, height)
HOG_DEFAULT_CONFIG: dict[str, Any] = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": True,
}
HOG_DEFAULT_COARSE_CONFIG: dict[str, Any] = {
    **HOG_DEFAULT_CONFIG,
    "pixels_per_cell": (16, 16),
}
HSV_DEFAULT_BINS = (18, 16, 16)
HSV_DEFAULT_GRIDS = (1, 2, 4)
HSV_DEFAULT_JOINT_BINS = (8, 8)
HSV_DEFAULT_HUE_MIN_S = 30
HSV_DEFAULT_HUE_MIN_V = 32

# Cấu hình bộ định vị HOG + HSV
LOC_CONFIG: dict[str, Any] = {
    "version": "flag_localizer_v1",
    "seed": 42,
    "max_side": 480,
    "min_side": 12,
    "max_candidates": 6500,
    "per_shape": 95,
    "scales": (0.0015, 0.003, 0.006, 0.012, 0.025, 0.05, 0.10, 0.20, 0.40, 0.70),
    "ratios": (0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
    "min_score": 0.40,
    "n_trees": 80,
    "hard_negative_images": 100,
}

WEIGHT_EXTENSIONS = (".pth", ".pt")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
HOG_INPUT_SCENE = "Ảnh có nền — tự tìm vùng cờ"
HOG_INPUT_CROPPED = "Ảnh đã cắt sát lá cờ — phân loại trực tiếp"

# Cache mô hình đã nạp để không phải nạp lại mỗi lần suy luận
_RESNET_CACHE: dict[str, Any] = {
    "path": None,
    "mtime": None,
    "model": None,
    "classes": None,
    "transform": None,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "status": "",
}
_HOG_CLF_CACHE: dict[str, Any] = {
    "path": None,
    "mtime": None,
    "pipeline": None,
    "classes": None,
    "feature_config": None,
    "status": "",
}
_HOG_LOC_CACHE: dict[str, Any] = {
    "path": None,
    "mtime": None,
    "localizer": None,
    "status": "",
}


# ==============================================================================
# Phần 1: Mô hình ResNet-18 (FlagLocalizer)
# ==============================================================================


class ResNetFlagLocalizer(nn.Module):
    """Mô hình ResNet-18 hai nhánh (phân loại + định vị) khớp với notebook huấn luyện."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: int,
        n_classes: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = backbone

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels, n_classes),
        )

        self.regressor = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(images)
        class_logits = self.classifier(features)

        box_values = torch.sigmoid(self.regressor(features))
        relative_position = box_values[:, :2]
        box_size = box_values[:, 2:]

        top_left = relative_position * (1.0 - box_size)
        bottom_right = top_left + box_size
        boxes = torch.cat([top_left, bottom_right], dim=1)
        return class_logits, boxes


# Giữ alias để tương thích nếu code ngoài import FlagLocalizer từ app.py
FlagLocalizer = ResNetFlagLocalizer


def make_model(
    n_classes: int,
    pretrained: bool = False,
    dropout: float = 0.2,
) -> ResNetFlagLocalizer:
    """Khởi tạo ResNetFlagLocalizer dùng backbone ResNet-18 (bỏ AvgPool và FC cuối)."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    resnet = resnet18(weights=weights)
    channels = resnet.fc.in_features
    backbone = nn.Sequential(*list(resnet.children())[:-2])
    return ResNetFlagLocalizer(backbone, channels, n_classes, dropout)


# ==============================================================================
# Phần 2: Mô hình HOG + HSV + SVM (Phân loại & Bộ định vị)
# ==============================================================================


def _bbox_iou_many(box: list[float] | tuple[float, ...], boxes: Any) -> np.ndarray:
    arr = np.asarray(boxes, np.float32).reshape(-1, 4)
    if len(arr) == 0:
        return np.zeros(0, np.float32)
    b = np.asarray(box, np.float32)
    wh = np.maximum(0, np.minimum(b[2:], arr[:, 2:]) - np.maximum(b[:2], arr[:, :2]))
    inter = wh[:, 0] * wh[:, 1]
    area = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    other = np.maximum(0, arr[:, 2] - arr[:, 0]) * np.maximum(0, arr[:, 3] - arr[:, 1])
    return inter / np.maximum(area + other - inter, 1e-8)


def _clip_box(
    box: list[float] | tuple[float, ...] | np.ndarray,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = np.rint(box).astype(int)
    x1 = int(np.clip(x1, 0, width - 1))
    y1 = int(np.clip(y1, 0, height - 1))
    x2 = int(np.clip(x2, x1 + 1, width))
    y2 = int(np.clip(y2, y1 + 1, height))
    return (x1, y1, x2, y2)


def _resize_for_localization(image: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    h, w = image.shape[:2]
    s = min(1.0, LOC_CONFIG["max_side"] / max(h, w))
    if s < 1.0:
        image = cv2.resize(
            image,
            (max(1, round(w * s)), max(1, round(h * s))),
            interpolation=cv2.INTER_AREA,
        )
    return image, (w / image.shape[1], h / image.shape[0])


def _localization_features(crop: np.ndarray) -> np.ndarray:
    a = cv2.resize(crop, (64, 48), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    h = hog(
        g,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    ).astype(np.float32)
    h /= max(float(np.linalg.norm(h)), 1e-8)

    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    parts = []
    for grid in (1, 2):
        for row in range(grid):
            for col in range(grid):
                region = np.ascontiguousarray(
                    hsv[
                        row * 48 // grid : (row + 1) * 48 // grid,
                        col * 64 // grid : (col + 1) * 64 // grid,
                    ]
                )
                for c, bins, upper in [(0, 18, 180), (1, 8, 256), (2, 8, 256)]:
                    v = cv2.calcHist([region], [c], None, [bins], [0, upper]).ravel()
                    v = np.sqrt(v / max(float(v.sum()), 1.0))
                    parts.append(v / grid)
    color = np.concatenate(parts)
    color /= max(float(np.linalg.norm(color)), 1e-8)
    return np.concatenate([h, 2 * color]).astype(np.float32)


def _extract_loc_chunk(
    image: np.ndarray, boxes: list[tuple[int, int, int, int]]
) -> np.ndarray:
    """Trích đặc trưng định vị HOG (64x48) + HSV grid (1,2) theo batch cho một nhóm cửa sổ.

    Giữ đúng công thức toán học như `localization_features` trong notebook
    (sai khác < 1e-7), đồng thời vector hóa toàn bộ phép tính theo lô.
    """
    n = len(boxes)
    grays = np.empty((n, 48, 64), dtype=np.float64)
    hsvs = np.empty((n, 48, 64, 3), dtype=np.uint8)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        a = cv2.resize(image[y1:y2, x1:x2], (64, 48), interpolation=cv2.INTER_AREA)
        grays[i] = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        hsvs[i] = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    np.multiply(grays, 1.0 / 255.0, out=grays)
    np.sqrt(grays, out=grays)

    g_row = np.zeros_like(grays)
    g_row[:, 1:-1, :] = grays[:, 2:, :] - grays[:, :-2, :]
    g_col = np.zeros_like(grays)
    g_col[:, :, 1:-1] = grays[:, :, 2:] - grays[:, :, :-2]

    orient_hist = np.zeros((n * 6, 8, 9), dtype=np.float64)
    hog_histograms(
        g_col.reshape(n * 48, 64),
        g_row.reshape(n * 48, 64),
        8,
        8,
        64,
        n * 48,
        8,
        n * 6,
        9,
        orient_hist,
    )

    cells = orient_hist.reshape(n, 6, 8, 9)
    blocks = np.concatenate(
        [
            cells[:, :-1, :-1, :],
            cells[:, :-1, 1:, :],
            cells[:, 1:, :-1, :],
            cells[:, 1:, 1:, :],
        ],
        axis=3,
    )
    eps2 = 1e-5**2
    norm1 = np.sqrt(np.sum(blocks * blocks, axis=3, keepdims=True) + eps2)
    out = np.minimum(blocks / norm1, 0.2)
    norm2 = np.sqrt(np.sum(out * out, axis=3, keepdims=True) + eps2)
    hog_vecs = (out / norm2).reshape(n, -1).astype(np.float32)
    hog_vecs /= np.maximum(np.linalg.norm(hog_vecs, axis=1, keepdims=True), 1e-8)

    # Histogram grid=1 chính là tổng 4 góc phần tư của grid=2
    qh = (hsvs[:, :, :, 0] // 10).astype(np.int32)
    qs = (hsvs[:, :, :, 1] >> 5).astype(np.int32)
    qv = (hsvs[:, :, :, 2] >> 5).astype(np.int32)
    h_offsets = (np.arange(n, dtype=np.int32) * 18)[:, None]
    sv_offsets = (np.arange(n, dtype=np.int32) * 8)[:, None]

    quad_h, quad_s, quad_v = [], [], []
    for r0, r1 in ((0, 24), (24, 48)):
        for c0, c1 in ((0, 32), (32, 64)):
            quad_h.append(
                np.bincount(
                    (qh[:, r0:r1, c0:c1].reshape(n, -1) + h_offsets).ravel(),
                    minlength=n * 18,
                )
                .reshape(n, 18)
                .astype(np.float32)
            )
            quad_s.append(
                np.bincount(
                    (qs[:, r0:r1, c0:c1].reshape(n, -1) + sv_offsets).ravel(),
                    minlength=n * 8,
                )
                .reshape(n, 8)
                .astype(np.float32)
            )
            quad_v.append(
                np.bincount(
                    (qv[:, r0:r1, c0:c1].reshape(n, -1) + sv_offsets).ravel(),
                    minlength=n * 8,
                )
                .reshape(n, 8)
                .astype(np.float32)
            )

    def _norm_hist(arr: np.ndarray, scale: float) -> np.ndarray:
        return (
            np.sqrt(arr / np.maximum(arr.sum(axis=1, keepdims=True), 1.0)) * scale
        ).astype(np.float32)

    color_parts = [
        _norm_hist(quad_h[0] + quad_h[1] + quad_h[2] + quad_h[3], 1.0),
        _norm_hist(quad_s[0] + quad_s[1] + quad_s[2] + quad_s[3], 1.0),
        _norm_hist(quad_v[0] + quad_v[1] + quad_v[2] + quad_v[3], 1.0),
    ]
    for bh, bs, bv in zip(quad_h, quad_s, quad_v):
        color_parts.extend(
            [_norm_hist(bh, 0.5), _norm_hist(bs, 0.5), _norm_hist(bv, 0.5)]
        )

    color_vecs = np.concatenate(color_parts, axis=1)
    color_vecs /= np.maximum(np.linalg.norm(color_vecs, axis=1, keepdims=True), 1e-8)
    return np.concatenate([hog_vecs, np.float32(2.0) * color_vecs], axis=1).astype(
        np.float32
    )


def _window_feature_matrix(
    image: np.ndarray, boxes: list[tuple[int, int, int, int]]
) -> np.ndarray:
    n = len(boxes)
    if n == 0:
        return np.empty((0, 1430), dtype=np.float32)
    if n < 64:
        return _extract_loc_chunk(image, boxes)
    chunk = (n + _CPU_WORKERS - 1) // _CPU_WORKERS
    slices = [
        boxes[i * chunk : min(n, (i + 1) * chunk)]
        for i in range(_CPU_WORKERS)
        if i * chunk < n
    ]
    parts = list(_LOC_EXECUTOR.map(lambda b: _extract_loc_chunk(image, b), slices))
    return np.concatenate(parts, axis=0)


def _generate_localization_windows(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colored = ((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 35)).astype(np.uint8)
    edges = (cv2.Canny(image, 60, 150) > 0).astype(np.uint8)
    ci = cv2.integral(colored)
    ei = cv2.integral(edges)
    proposals: list[tuple[int, int, int, int]] = []

    def sums(integral: np.ndarray, b: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = b.T
        return integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]

    for fraction in LOC_CONFIG["scales"]:
        for ratio in LOC_CONFIG["ratios"]:
            bw = round(np.sqrt(width * height * fraction * ratio))
            bh = round(np.sqrt(width * height * fraction / ratio))
            if min(bw, bh) < LOC_CONFIG["min_side"] or bw > width or bh > height:
                continue
            xs = np.unique(np.r_[np.arange(0, width - bw + 1, max(3, bw // 3)), width - bw])
            ys = np.unique(np.r_[np.arange(0, height - bh + 1, max(3, bh // 3)), height - bh])
            xx, yy = np.meshgrid(xs, ys)
            b = np.c_[
                xx.ravel(), yy.ravel(), xx.ravel() + bw, yy.ravel() + bh
            ].astype(int)
            color = sums(ci, b) / (bw * bh)
            edge = sums(ei, b) / (bw * bh)
            cheap = np.sqrt(color) * np.minimum(edge / 0.10, 1.0)
            cap = LOC_CONFIG["per_shape"]
            if len(b) > cap:
                ranked = np.argsort(-cheap, kind="stable")[: max(1, cap - 15)]
                uniform = np.linspace(0, len(b) - 1, 15, dtype=int)
                b = b[np.unique(np.r_[ranked, uniform])]
            proposals.extend(map(tuple, b))

    red = (
        ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168))
        & (hsv[:, :, 1] > 65)
        & (hsv[:, :, 2] > 45)
    ).astype(np.uint8) * 255
    for mask in [red, colored * 255]:
        for kernel_size in (3, 7, 13):
            m = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8)
            )
            contours, _ = cv2.findContours(
                m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:45]
            for contour in contours:
                x, y, bw, bh = cv2.boundingRect(contour)
                if bw * bh < 35 or min(bw, bh) < 4:
                    continue
                for padding in (0.0, 0.15, 0.35):
                    proposals.append(
                        _clip_box(
                            (
                                x - padding * bw,
                                y - padding * bh,
                                x + bw * (1 + padding),
                                y + bh * (1 + padding),
                            ),
                            width,
                            height,
                        )
                    )
                proposals.append(_clip_box((x, y, x + bw, y + 2 * bh), width, height))
                proposals.append(_clip_box((x, y - bh, x + bw, y + bh), width, height))

    proposals.append((0, 0, width, height))
    proposals = list(dict.fromkeys(proposals))
    return proposals[: LOC_CONFIG["max_candidates"]]


def _complete_color_boundary(
    image: np.ndarray, box: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    rx1, ry1, rx2, ry2 = _clip_box(
        (x1 - 0.65 * bw, y1 - 0.65 * bh, x2 + 0.65 * bw, y2 + 0.65 * bh),
        width,
        height,
    )
    roi = image[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 40)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best: tuple[int, tuple[int, int, int, int]] | None = None
    for label in range(1, count):
        cx, cy, cw, ch, area = stats[label]
        if area < 0.10 * bw * bh:
            continue
        core = components[y1 - ry1 : y2 - ry1, x1 - rx1 : x2 - rx1]
        overlap = int((core == label).sum())
        if overlap < 0.15 * bw * bh:
            continue
        touches = sum(
            [
                cx == 0 and rx1 > 0,
                cy == 0 and ry1 > 0,
                cx + cw >= roi.shape[1] and rx2 < width,
                cy + ch >= roi.shape[0] and ry2 < height,
            ]
        )
        if touches >= 2:
            continue
        candidate = _clip_box(
            (
                min(x1, rx1 + cx - 0.04 * cw),
                min(y1, ry1 + cy - 0.04 * ch),
                max(x2, rx1 + cx + 1.04 * cw),
                max(y2, ry1 + cy + 1.04 * ch),
            ),
            width,
            height,
        )
        ratio = (candidate[2] - candidate[0]) * (candidate[3] - candidate[1]) / (bw * bh)
        if 1.02 < ratio <= 2.5 and (best is None or overlap > best[0]):
            best = (overlap, candidate)
    return best[1] if best is not None else box


class HogFlagLocalizer:
    """Bộ định vị HOG + HSV + LinearSVC + ExtraTrees khớp với notebook huấn luyện."""

    def __init__(self) -> None:
        self.foreground: Any = None
        self.quality: Any = None
        self.margin_scale: float = 1.0
        self.training_summary: dict[str, Any] = {}

    def score_features(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float32)
        margin = self.foreground.decision_function(X) / self.margin_scale
        flag_score = 1.0 / (1.0 + np.exp(-np.clip(margin, -20.0, 20.0)))
        if hasattr(self.quality, "n_jobs"):
            # Dùng đa luồng trên lô lớn (6500 ứng viên) và đơn luồng trên lô nhỏ để tránh overhead
            self.quality.n_jobs = _CPU_WORKERS if len(X) >= 128 else 1
        quality = np.clip(self.quality.predict(X), 0.0, 1.0)
        return (0.25 * flag_score + 0.75 * quality).astype(np.float32)

    def detect(self, image: np.ndarray, return_candidates: bool = False) -> dict[str, Any]:
        assert self.foreground is not None, "Bộ định vị chưa được nạp hợp lệ."
        small, scale = _resize_for_localization(image)
        height, width = small.shape[:2]
        boxes = _generate_localization_windows(small)
        if not boxes:
            # Very small or extremely narrow images may have no valid windows.
            return {
                "bbox": [0, 0, image.shape[1], image.shape[0]],
                "localization_score": 0.0, "detected": False,
            }
        features = _window_feature_matrix(small, boxes)
        scores = self.score_features(features)

        # Lưu cache điểm mọi tọa độ đã đánh giá để không bao giờ trích xuất/chấm điểm lặp lại
        score_cache: dict[tuple[int, int, int, int], float] = {
            box: float(sc) for box, sc in zip(boxes, scores)
        }

        seeds: list[tuple[int, int, int, int]] = []
        for index in np.argsort(-scores):
            if not seeds or _bbox_iou_many(boxes[index], seeds).max() < 0.65:
                seeds.append(boxes[index])
            if len(seeds) >= 5:
                break

        # Tinh chỉnh tọa độ theo lô cho tất cả hạt giống cùng lúc
        seed_states = [
            {"box": seed, "score": score_cache[seed]} for seed in seeds
        ]
        for fraction in (0.20, 0.10, 0.05):
            active_indices = list(range(len(seed_states)))
            for _ in range(2):
                if not active_indices:
                    break
                per_seed_trials: dict[int, list[tuple[int, int, int, int]]] = {}
                unseen_boxes: list[tuple[int, int, int, int]] = []
                seen_in_step: set[tuple[int, int, int, int]] = set()

                for s_idx in active_indices:
                    current = seed_states[s_idx]["box"]
                    x1, y1, x2, y2 = current
                    bw = x2 - x1
                    bh = y2 - y1
                    trials = [current]
                    for coordinate in range(4):
                        for sign in (-1, 1):
                            b = list(current)
                            b[coordinate] += sign * fraction * (
                                bw if coordinate % 2 == 0 else bh
                            )
                            if b[2] - b[0] >= 8 and b[3] - b[1] >= 8:
                                clipped = _clip_box(b, width, height)
                                trials.append(clipped)
                                if clipped not in score_cache and clipped not in seen_in_step:
                                    seen_in_step.add(clipped)
                                    unseen_boxes.append(clipped)
                    per_seed_trials[s_idx] = trials

                if unseen_boxes:
                    new_scores = self.score_features(
                        _window_feature_matrix(small, unseen_boxes)
                    )
                    for b, sc in zip(unseen_boxes, new_scores):
                        score_cache[b] = float(sc)

                next_active: list[int] = []
                for s_idx in active_indices:
                    trials = per_seed_trials[s_idx]
                    values = [score_cache[t] for t in trials]
                    best_idx = int(np.argmax(values))
                    best_val = values[best_idx]
                    if best_val > seed_states[s_idx]["score"] + 1e-6:
                        seed_states[s_idx]["box"] = trials[best_idx]
                        seed_states[s_idx]["score"] = best_val
                        next_active.append(s_idx)
                active_indices = next_active

        best_state = max(seed_states, key=lambda item: item["score"])
        score = best_state["score"]
        box = best_state["box"]

        expanded = _complete_color_boundary(small, box)
        if expanded != box:
            if expanded not in score_cache:
                score_cache[expanded] = float(
                    self.score_features(_window_feature_matrix(small, [expanded]))[0]
                )
            expanded_score = score_cache[expanded]
            if expanded_score >= score - 0.20:
                box = expanded
                score = expanded_score

        sx, sy = scale
        original = _clip_box(
            np.array(box) * np.array([sx, sy, sx, sy]),
            image.shape[1],
            image.shape[0],
        )
        result: dict[str, Any] = {
            "bbox": list(original),
            "localization_score": float(score),
            "detected": bool(score >= LOC_CONFIG["min_score"]),
        }
        if return_candidates:
            result["candidate_boxes"] = [
                list(
                    _clip_box(
                        np.array(b) * np.array([sx, sy, sx, sy]),
                        image.shape[1],
                        image.shape[0],
                    )
                )
                for b in boxes
            ]
        return result


def _normalize_hog_cfg(raw_cfg: dict[str, Any], default_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(default_cfg)
    if isinstance(raw_cfg, dict):
        for k, v in raw_cfg.items():
            if k in ("pixels_per_cell", "cells_per_block") and isinstance(v, (list, tuple)):
                cfg[k] = tuple(int(x) for x in v)
            else:
                cfg[k] = v
    return cfg


def extract_spatial_hsv(
    image_bgr: np.ndarray,
    image_size: tuple[int, int] = HOG_DEFAULT_IMAGE_SIZE,
    hsv_bins: tuple[int, int, int] = HSV_DEFAULT_BINS,
    hsv_grids: tuple[int, ...] = HSV_DEFAULT_GRIDS,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Trích histogram HSV riêng từng kênh trên các vùng không gian."""
    if hsv is None:
        resized = cv2.resize(image_bgr, image_size, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    parts = []
    for grid in hsv_grids:
        for row in range(grid):
            for col in range(grid):
                region = np.ascontiguousarray(
                    hsv[
                        row * height // grid : (row + 1) * height // grid,
                        col * width // grid : (col + 1) * width // grid,
                    ]
                )
                for channel, bins, upper in zip(range(3), hsv_bins, (180, 256, 256)):
                    histogram = cv2.calcHist(
                        [region], [channel], None, [bins], [0, upper]
                    ).ravel()
                    histogram /= max(float(histogram.sum()), 1.0)
                    parts.append(histogram)
    return np.concatenate(parts).astype(np.float32)


def extract_enhanced_hsv(
    hsv: np.ndarray,
    hsv_bins: tuple[int, int, int] = HSV_DEFAULT_BINS,
    hsv_grids: tuple[int, ...] = HSV_DEFAULT_GRIDS,
    joint_bins: tuple[int, int] = HSV_DEFAULT_JOINT_BINS,
    hue_min_s: int = HSV_DEFAULT_HUE_MIN_S,
    hue_min_v: int = HSV_DEFAULT_HUE_MIN_V,
) -> np.ndarray:
    """Trích histogram HSV mở rộng (mask Hue + 2D H-S, S-V + căn bậc hai)."""
    height, width = hsv.shape[:2]
    parts = []
    for grid in hsv_grids:
        for row in range(grid):
            for col in range(grid):
                region = np.ascontiguousarray(
                    hsv[
                        row * height // grid : (row + 1) * height // grid,
                        col * width // grid : (col + 1) * width // grid,
                    ]
                )
                hue_mask = (
                    (region[:, :, 1] >= hue_min_s) & (region[:, :, 2] >= hue_min_v)
                ).astype(np.uint8) * 255
                histograms = []
                for channel, bins, upper in zip(range(3), hsv_bins, (180, 256, 256)):
                    mask = hue_mask if channel == 0 else None
                    histograms.append(
                        cv2.calcHist([region], [channel], mask, [bins], [0, upper]).ravel()
                    )
                histograms.append(
                    cv2.calcHist(
                        [region], [0, 1], None, list(joint_bins), [0, 180, 0, 256]
                    ).ravel()
                )
                histograms.append(
                    cv2.calcHist(
                        [region], [1, 2], None, list(joint_bins), [0, 256, 0, 256]
                    ).ravel()
                )
                for histogram in histograms:
                    histogram /= max(float(histogram.sum()), 1.0)
                    parts.append(np.sqrt(histogram) / grid)
    return np.concatenate(parts).astype(np.float32)


def extract_hog_hsv_features(
    image_bgr: np.ndarray,
    feature_config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Trích HOG + HSV; model có thể yêu cầu thêm một góc nhìn chuẩn hóa ánh sáng."""
    cfg = feature_config if isinstance(feature_config, dict) else {}
    if isinstance(cfg.get('country_preprocessing'), dict):
        from hog_hsv_svm.country_portrait_features import features
        return features(image_bgr, cfg)
    raw_size = cfg.get("image_size", HOG_DEFAULT_IMAGE_SIZE)
    image_size = (int(raw_size[0]), int(raw_size[1]))
    hog_cfg = _normalize_hog_cfg(cfg.get("hog_config"), HOG_DEFAULT_CONFIG)
    hog_coarse_cfg = _normalize_hog_cfg(
        cfg.get("hog_coarse_config"), HOG_DEFAULT_COARSE_CONFIG
    )
    hsv_bins = tuple(int(x) for x in cfg.get("hsv_bins", HSV_DEFAULT_BINS))
    hsv_grids = tuple(int(x) for x in cfg.get("hsv_grids", HSV_DEFAULT_GRIDS))
    joint_bins = tuple(int(x) for x in cfg.get("joint_bins", HSV_DEFAULT_JOINT_BINS))
    hue_min_s = int(cfg.get("hue_min_s", HSV_DEFAULT_HUE_MIN_S))
    hue_min_v = int(cfg.get("hue_min_v", HSV_DEFAULT_HUE_MIN_V))

    resized = cv2.resize(image_bgr, image_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    return np.concatenate(
        [
            hog(gray, **hog_cfg, feature_vector=True, visualize=False),
            extract_spatial_hsv(image_bgr, image_size, hsv_bins, hsv_grids, hsv=hsv),
            hog(gray, **hog_coarse_cfg, feature_vector=True, visualize=False),
            extract_enhanced_hsv(
                hsv, hsv_bins, hsv_grids, joint_bins, hue_min_s, hue_min_v
            ),
        ]
    ).astype(np.float32)


# ==============================================================================
# Phần 3: Tìm kiếm và nạp các file trọng số / mô hình
# ==============================================================================


def _format_model_choice(path: Path) -> str:
    """Định dạng đường dẫn hiển thị gọn gàng trong dropdown."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(APP_DIR.resolve()).as_posix()
    except ValueError:
        pass
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        pass
    try:
        rel_parent = resolved.relative_to(PROJECT_ROOT.parent.resolve()).as_posix()
        return f"../{rel_parent}"
    except ValueError:
        return str(resolved)


def _resolve_model_choice(choice: str | None) -> Path | None:
    """Chuyển tên lựa chọn trong dropdown về đường dẫn file thực tế."""
    if not choice:
        return None
    raw = Path(choice)
    if raw.is_absolute():
        return raw if raw.is_file() else None
    for base in (APP_DIR, PROJECT_ROOT):
        candidate = (base / choice).resolve()
        if candidate.is_file():
            return candidate
    return None


def _scan_candidate_files(
    search_dirs: list[Path],
    predicate: Any,
    preferred_names: tuple[str, ...] = (),
) -> list[str]:
    """Quét file hợp lệ qua danh sách thư mục ưu tiên, loại bỏ trùng lặp."""
    seen: set[Path] = set()
    found: list[Path] = []
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for item in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if not item.is_file():
                continue
            resolved = item.resolve()
            if resolved in seen:
                continue
            if predicate(item):
                seen.add(resolved)
                found.append(resolved)

    def _sort_key(p: Path) -> tuple[bool, int, str]:
        name = p.name
        in_app = p.parent == APP_DIR.resolve() or APP_DIR.resolve() in p.parents
        pref_idx = (
            preferred_names.index(name) if name in preferred_names else 999
        )
        return (not in_app, pref_idx, _format_model_choice(p).lower())

    found.sort(key=_sort_key)
    return [_format_model_choice(p) for p in found]


def find_resnet_weight_files() -> list[str]:
    """Tìm các file trọng số ResNet-18 (.pth / .pt)."""
    search_dirs = [
        APP_DIR,
        APP_DIR / "resnet18",
        PROJECT_ROOT / "checkpoints",
        PROJECT_ROOT.parent,
    ]
    return _scan_candidate_files(
        search_dirs,
        lambda p: p.suffix.lower() in WEIGHT_EXTENSIONS,
        preferred_names=("resnet18_best.pth", "resnet18.pth", "best.pth", "model.pth"),
    )


find_weight_files = find_resnet_weight_files


def find_hog_classifier_files() -> list[str]:
    """Tìm model phân loại HOG+HSV+SVM đã chốt."""
    search_dirs = [
        APP_DIR / "models",
        APP_DIR,
        PROJECT_ROOT / "checkpoints",
        PROJECT_ROOT.parent / "hog_hsv_svm",
    ]
    return _scan_candidate_files(
        search_dirs,
        lambda p: (
            p.suffix.lower() == ".joblib"
            and p.name.lower() == "flag_classifier.joblib"
        ),
        preferred_names=("flag_classifier.joblib",),
    )


def find_hog_localizer_files() -> list[str]:
    """Tìm model định vị cờ HOG+HSV đã chốt."""
    search_dirs = [
        APP_DIR / "models",
        APP_DIR,
        PROJECT_ROOT / "checkpoints",
        PROJECT_ROOT.parent / "hog_hsv_svm",
    ]
    return _scan_candidate_files(
        search_dirs,
        lambda p: (
            p.suffix.lower() == ".joblib"
            and p.name.lower() == "flag_localizer.joblib"
        ),
        preferred_names=("flag_localizer.joblib",),
    )


def _build_val_transform(
    image_size: int,
    mean: list[float],
    std: list[float],
) -> T.Compose:
    """Tạo pipeline tiền xử lý ảnh đầu vào giống hệt `val_transform` lúc train/eval."""
    return T.Compose(
        [
            T.Resize((image_size, image_size), antialias=True),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )


def _load_checkpoint_bundle(weight_path: Path, device: torch.device) -> dict[str, Any]:
    """Đọc file checkpoint ResNet theo đúng định dạng lưu ở notebook."""
    try:
        bundle = torch.load(weight_path, map_location=device, weights_only=True)
    except Exception:
        bundle = torch.load(weight_path, map_location=device, weights_only=False)

    if not isinstance(bundle, dict):
        raise ValueError(
            "File checkpoint không đúng định dạng dict như trong notebook "
            "(cần có 'classes', 'config', 'state_dict')."
        )
    if "state_dict" not in bundle or not isinstance(bundle["state_dict"], dict):
        raise ValueError("Không tìm thấy 'state_dict' hợp lệ trong file checkpoint.")
    return bundle


def load_resnet_model(
    weight_choice: str | None,
) -> tuple[ResNetFlagLocalizer, list[str], T.Compose, torch.device, str]:
    """Nạp mô hình ResNet-18 từ checkpoint."""
    if not weight_choice:
        raise FileNotFoundError(
            f"Chưa tìm thấy file trọng số ResNet-18 (.pth/.pt) trong `{APP_DIR}` hoặc `{PROJECT_ROOT / 'checkpoints'}`."
        )

    weight_path = _resolve_model_choice(weight_choice)
    if weight_path is None:
        raise FileNotFoundError(f"Không tìm thấy file trọng số ResNet-18: {weight_choice}")

    mtime = weight_path.stat().st_mtime
    if (
        _RESNET_CACHE["model"] is not None
        and _RESNET_CACHE["path"] == str(weight_path)
        and _RESNET_CACHE["mtime"] == mtime
    ):
        return (
            _RESNET_CACHE["model"],
            _RESNET_CACHE["classes"],
            _RESNET_CACHE["transform"],
            _RESNET_CACHE["device"],
            _RESNET_CACHE["status"],
        )

    device: torch.device = _RESNET_CACHE["device"]
    bundle = _load_checkpoint_bundle(weight_path, device)

    raw_classes = bundle.get("classes")
    if not isinstance(raw_classes, (list, tuple)) or len(raw_classes) == 0:
        raise ValueError("Checkpoint ResNet-18 thiếu danh sách 'classes'.")
    classes = [str(c) for c in raw_classes]

    cfg = bundle.get("config") if isinstance(bundle.get("config"), dict) else {}
    image_size = int(cfg.get("image_size", DEFAULT_RESNET_CONFIG["image_size"]))
    dropout = float(cfg.get("dropout", DEFAULT_RESNET_CONFIG["dropout"]))
    mean = [float(x) for x in cfg.get("mean", DEFAULT_RESNET_CONFIG["mean"])]
    std = [float(x) for x in cfg.get("std", DEFAULT_RESNET_CONFIG["std"])]

    state_dict = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in bundle["state_dict"].items()
    }

    model = make_model(
        n_classes=len(classes),
        pretrained=False,
        dropout=dropout,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    transform = _build_val_transform(image_size, mean, std)

    method_name = str(bundle.get("method", "resnet18"))
    optimizer_name = bundle.get("optimizer")
    opt_text = f" | Optimizer: `{optimizer_name}`" if optimizer_name else ""
    status = (
        f"**ResNet-18:** đã nạp `{weight_choice}` (`{method_name}`, "
        f"`{device}`, `{image_size}x{image_size}`, `{len(classes)}` lớp{opt_text})"
    )

    _RESNET_CACHE.update(
        {
            "path": str(weight_path),
            "mtime": mtime,
            "model": model,
            "classes": classes,
            "transform": transform,
            "status": status,
        }
    )
    return model, classes, transform, device, status


load_model = load_resnet_model


def load_hog_classifier(
    classifier_choice: str | None,
) -> tuple[Any, list[str], dict[str, Any], str]:
    """Nạp pipeline phân loại quốc gia HOG + HSV + SVM (.joblib)."""
    if not classifier_choice:
        raise FileNotFoundError(
            "Chưa tìm thấy model phân loại `app/models/flag_classifier.joblib`."
        )

    clf_path = _resolve_model_choice(classifier_choice)
    if clf_path is None:
        raise FileNotFoundError(f"Không tìm thấy file phân loại HOG+HSV+SVM: {classifier_choice}")

    mtime = clf_path.stat().st_mtime
    if (
        _HOG_CLF_CACHE["pipeline"] is not None
        and _HOG_CLF_CACHE["path"] == str(clf_path)
        and _HOG_CLF_CACHE["mtime"] == mtime
    ):
        return (
            _HOG_CLF_CACHE["pipeline"],
            _HOG_CLF_CACHE["classes"],
            _HOG_CLF_CACHE["feature_config"],
            _HOG_CLF_CACHE["status"],
        )

    bundle = joblib.load(clf_path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError(
            "File classifier .joblib không đúng định dạng dict (cần có 'pipeline' và 'classes')."
        )
    if bundle.get('schema') == 'hog_hsv_svm_country':
        for filename, key in (('country_portrait_features.py','country_preprocessing_sha256'),
                              ('country_lighting.py','training_lighting_sha256'),
                              ('country_classifier.py','country_classifier_sha256')):
            source = APP_DIR / 'hog_hsv_svm' / filename
            if _hog_source_sha256('hog_hsv_svm.' + filename[:-3]) != bundle.get(key):
                raise ValueError('Mã classifier khác bản đã kiểm thử; cần xuất lại model từ notebook.')

    pipeline = bundle["pipeline"]
    raw_classes = bundle.get("classes")
    if raw_classes is None or len(raw_classes) == 0:
        raw_classes = getattr(pipeline, "classes_", None)
    if raw_classes is None or len(raw_classes) == 0:
        raise ValueError("File classifier .joblib thiếu danh sách 'classes'.")
    classes = [str(c) for c in raw_classes]

    feature_config = (
        bundle.get("feature_config")
        if isinstance(bundle.get("feature_config"), dict)
        else {}
    )
    recipe = bundle.get("best_feature_recipe", "enhanced")
    kind = bundle.get("best_model_kind", "linear")
    c_val = bundle.get("best_C", "?")
    hsv_w = bundle.get("best_hsv_weight", "?")
    val_acc = bundle.get("validation_accuracy")
    val_text = f" | Val acc: `{val_acc:.2%}`" if isinstance(val_acc, (int, float)) else ""

    status = (
        f"Classifier `{classifier_choice}` (`{recipe}`, `{kind}`, "
        f"`C={c_val}`, `HSV={hsv_w}`, `{len(classes)}` lớp{val_text})"
    )

    _HOG_CLF_CACHE.update(
        {
            "path": str(clf_path),
            "mtime": mtime,
            "pipeline": pipeline,
            "classes": classes,
            "feature_config": feature_config,
            "status": status,
        }
    )
    return pipeline, classes, feature_config, status


def load_hog_localizer(localizer_choice: str | None) -> tuple[HogFlagLocalizer, str]:
    """Nạp model định vị HOG + HSV đã chốt."""
    if not localizer_choice:
        raise FileNotFoundError(
            "Chưa tìm thấy model định vị `app/models/flag_localizer.joblib`."
        )

    loc_path = _resolve_model_choice(localizer_choice)
    if loc_path is None:
        raise FileNotFoundError(f"Không tìm thấy file bộ định vị HOG+HSV: {localizer_choice}")

    mtime = loc_path.stat().st_mtime
    if (
        _HOG_LOC_CACHE["localizer"] is not None
        and _HOG_LOC_CACHE["path"] == str(loc_path)
        and _HOG_LOC_CACHE["mtime"] == mtime
    ):
        return _HOG_LOC_CACHE["localizer"], _HOG_LOC_CACHE["status"]

    main_mod = sys.modules.get("__main__")
    had_attr = main_mod is not None and hasattr(main_mod, "FlagLocalizer")
    prev_attr = getattr(main_mod, "FlagLocalizer", None) if had_attr else None
    try:
        if main_mod is not None:
            setattr(main_mod, "FlagLocalizer", HogFlagLocalizer)
        localizer = joblib.load(loc_path)
    finally:
        if main_mod is not None:
            if had_attr:
                setattr(main_mod, "FlagLocalizer", prev_attr)
            elif hasattr(main_mod, "FlagLocalizer"):
                delattr(main_mod, "FlagLocalizer")

    if isinstance(localizer, dict) and localizer.get('schema') == 'hog_hsv_svm_base_localizer':
        from hog_hsv_svm.features import BaseFlagLocalizer
        localizer = BaseFlagLocalizer(localizer)
    elif isinstance(localizer, dict) and localizer.get('schema') == 'hog_hsv_svm_localizer':
        from hog_hsv_svm import localization
        expected = localizer.get('localization_sha256')
        if expected and _hog_source_sha256('hog_hsv_svm.localization') != expected:
            raise ValueError('Mã định vị khác bản đã kiểm thử; cần xuất lại model từ notebook.')
        localizer = localization.FlagLocalizer(localizer)

    if not hasattr(localizer, "detect") or not hasattr(localizer, "score_features"):
        raise ValueError(
            f"File `{localizer_choice}` không phải đối tượng FlagLocalizer hợp lệ."
        )

    summary = getattr(localizer, "training_summary", {}) or {}
    windows_n = summary.get("training_windows", summary.get("rows"))
    win_text = f" (`{windows_n}` windows)" if windows_n else ""
    status = f"Localizer `{localizer_choice}`{win_text}"
    if hasattr(localizer, 'bundle') and localizer.bundle.get('schema') == 'hog_hsv_svm_base_localizer':
        status += ' | HOG + HSV + PCA + SVM RBF'
    elif hasattr(localizer, 'bundle') and localizer.bundle.get('schema') == 'hog_hsv_svm_localizer':
        status += ' | HOG + HSV + PCA + SVM RBF'

    _HOG_LOC_CACHE.update(
        {
            "path": str(loc_path),
            "mtime": mtime,
            "localizer": localizer,
            "status": status,
        }
    )
    return localizer, status


# ==============================================================================
# Phần 4: Tiện ích hình ảnh, bounding box và tra cứu thông tin quốc kỳ
# ==============================================================================


def pixel_box(
    coords: list[float] | tuple[float, ...], size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Chuyển bbox chuẩn hóa [0, 1] (`xmin, ymin, xmax, ymax`) sang tọa độ pixel ảnh gốc."""
    width, height = size
    xmin, ymin, xmax, ymax = (float(v) for v in coords)
    left = max(0, min(width - 1, math.floor(xmin * width)))
    top = max(0, min(height - 1, math.floor(ymin * height)))
    right = max(left + 1, min(width, math.ceil(xmax * width)))
    bottom = max(top + 1, min(height, math.ceil(ymax * height)))
    return left, top, right, bottom


def norm_box_from_pixels(
    bbox_px: tuple[int, int, int, int], size: tuple[int, int]
) -> list[float]:
    """Quy đổi bbox pixel `(x1, y1, x2, y2)` sang tọa độ chuẩn hóa `[0, 1]`."""
    width, height = size
    x1, y1, x2, y2 = bbox_px
    return [
        max(0.0, min(1.0, x1 / max(width, 1))),
        max(0.0, min(1.0, y1 / max(height, 1))),
        max(0.0, min(1.0, x2 / max(width, 1))),
        max(0.0, min(1.0, y2 / max(height, 1))),
    ]


def compute_iou(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> float:
    """Tính IoU giữa 2 bounding box pixel."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Tìm font chữ rõ nét hỗ trợ tiếng Việt trên Windows/Linux."""
    candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for font_path in candidates:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _draw_bbox_on_image(
    image: Image.Image,
    bbox_px: tuple[int, int, int, int],
    label_text: str,
    box_color: tuple[int, int, int] = (22, 163, 74),
) -> Image.Image:
    """Vẽ khung bounding box và nhãn dự đoán lên bản sao ảnh gốc."""
    annotated = image.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    x1, y1, x2, y2 = bbox_px

    rect_x2 = max(x1, x2 - 1)
    rect_y2 = max(y1, y2 - 1)

    box_thickness = max(3, int(round(min(w, h) * 0.006)))
    font_size = max(14, int(round(min(w, h) * 0.032)))
    font = _get_font(font_size)

    outline_color = (255, 255, 255)

    draw.rectangle(
        [
            max(0, x1 - 1),
            max(0, y1 - 1),
            min(w - 1, rect_x2 + 1),
            min(h - 1, rect_y2 + 1),
        ],
        outline=outline_color,
        width=box_thickness + 2,
    )
    draw.rectangle([x1, y1, rect_x2, rect_y2], outline=box_color, width=box_thickness)

    text_bbox = draw.textbbox((0, 0), label_text, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    pad_x, pad_y = 8, 5

    label_x1 = max(0, min(x1, w - text_w - 2 * pad_x))
    if y1 - (text_h + 2 * pad_y) >= 0:
        label_y1 = y1 - (text_h + 2 * pad_y)
    else:
        label_y1 = min(y1, max(0, h - text_h - 2 * pad_y))
    label_x2 = min(w, label_x1 + text_w + 2 * pad_x)
    label_y2 = min(h, label_y1 + text_h + 2 * pad_y)

    draw.rectangle([label_x1, label_y1, label_x2, label_y2], fill=box_color)
    draw.text(
        (label_x1 + pad_x, label_y1 + pad_y - text_bbox[1]),
        label_text,
        fill=(255, 255, 255),
        font=font,
    )
    return annotated


def _load_flag_info() -> dict[str, Any]:
    """Đọc file flag_info.json (trong app/ hoặc fallback sang data/)."""
    for path in (FLAG_INFO_PATH, PROJECT_ROOT / "data" / "flag_info.json"):
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {
                        str(k).strip().lower(): v
                        for k, v in data.items()
                        if not str(k).startswith("_")
                    }
            except Exception:
                return {}
    return {}


def _get_display_name(cls_name: str, flag_info: dict[str, Any]) -> str:
    """Lấy tên hiển thị tiếng Việt từ flag_info.json nếu có."""
    entry = flag_info.get(cls_name.strip().lower())
    if isinstance(entry, dict):
        name = entry.get("name") or entry.get("country_name") or entry.get("title")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return cls_name


def _find_flag_image_by_class(class_name: str) -> Path | None:
    """Tìm ảnh quốc kỳ chuẩn trong app/flag_images/ theo tên class."""
    if not FLAG_IMAGES_DIR.is_dir():
        return None

    clean = class_name.strip()
    stems = []
    for candidate in (clean, clean.lower(), clean.lower().replace(" ", "_")):
        if candidate and candidate not in stems:
            stems.append(candidate)

    for stem in stems:
        for ext in IMAGE_EXTENSIONS:
            img_path = FLAG_IMAGES_DIR / f"{stem}{ext}"
            if img_path.is_file():
                return img_path

    lower_stems = {s.lower() for s in stems}
    for file_path in sorted(FLAG_IMAGES_DIR.iterdir()):
        if (
            file_path.is_file()
            and file_path.suffix.lower() in IMAGE_EXTENSIONS
            and file_path.stem.lower() in lower_stems
        ):
            return file_path
    return None


def _resolve_flag_reference(
    top_class: str,
    flag_info: dict[str, Any],
) -> tuple[Image.Image | None, str]:
    """Lấy ảnh quốc kỳ chuẩn và thẻ HTML mô tả ý nghĩa biểu tượng cho quốc gia dự đoán."""
    entry = flag_info.get(top_class.strip().lower())
    display_name = _get_display_name(top_class, flag_info)
    meaning_text = ""
    configured_img_path: Path | None = None

    if isinstance(entry, str):
        meaning_text = entry.strip()
    elif isinstance(entry, dict):
        meaning_text = str(
            entry.get("meaning")
            or entry.get("symbolism")
            or entry.get("description")
            or ""
        ).strip()
        raw_img = entry.get("image") or entry.get("image_path") or entry.get("flag_image")
        if isinstance(raw_img, str) and raw_img.strip():
            p = Path(raw_img.strip())
            for candidate in (p if p.is_absolute() else APP_DIR / p, PROJECT_ROOT / p):
                if candidate.is_file():
                    configured_img_path = candidate
                    break

    final_img_path = configured_img_path or _find_flag_image_by_class(top_class)
    ref_image: Image.Image | None = None
    if final_img_path is not None:
        try:
            with Image.open(final_img_path) as img:
                ref_image = img.convert("RGB")
        except Exception:
            ref_image = None

    meaning_html = _render_meaning_html(
        display_name=display_name,
        top_class=top_class,
        meaning_text=meaning_text,
        has_ref_image=ref_image is not None,
    )
    return ref_image, meaning_html


# ==============================================================================
# Phần 5: Tạo HTML hiển thị kết quả
# ==============================================================================


def _render_summary_html(
    *,
    method_label: str = "Phương pháp",
    accent_color: str = "#16a34a",
    badge_bg: str = "rgba(22, 163, 74, 0.12)",
    badge_border: str = "rgba(22, 163, 74, 0.35)",
    top_display: str | None = None,
    top_class: str | None = None,
    badge_title: str = "Độ tin cậy",
    badge_value: str | None = None,
    orig_size: tuple[int, int] | None = None,
    bbox_px: tuple[int, int, int, int] | None = None,
    bbox_norm: list[float] | None = None,
    extra_note: str | None = None,
    elapsed_ms: float | None = None,
    message: str | None = None,
    is_error: bool = False,
) -> str:
    """Tạo thẻ HTML hiển thị kết quả phân loại & bounding box cho từng phương pháp."""
    if message is not None:
        border = "#dc2626" if is_error else accent_color
        title_color = "#dc2626" if is_error else "var(--body-text-color)"
        title = f"{method_label} — Chưa thể chạy dự đoán" if is_error else method_label
        return f"""
        <div class="flag-info-card" style="border-left: 5px solid {border};">
            <div class="flag-card-kicker" style="color: {title_color};">{html.escape(title)}</div>
            <div class="flag-card-body">{html.escape(message)}</div>
        </div>
        """

    assert top_display is not None and top_class is not None
    assert badge_value is not None and orig_size is not None
    assert bbox_px is not None and bbox_norm is not None

    orig_w, orig_h = orig_size
    xmin_px, ymin_px, xmax_px, ymax_px = bbox_px
    xmin_n, ymin_n, xmax_n, ymax_n = bbox_norm
    box_w = max(0, xmax_px - xmin_px)
    box_h = max(0, ymax_px - ymin_px)

    extra_html = (
        f'<div class="flag-metric-sub" style="margin-top: 10px;">{html.escape(extra_note)}</div>'
        if extra_note
        else ""
    )
    time_html = (
        f'<span class="flag-class-pill">{elapsed_ms:.0f} ms</span>'
        if elapsed_ms is not None
        else ""
    )

    return f"""
    <div class="flag-info-card" style="border-top: 4px solid {accent_color};">
        <div class="flag-result-header">
            <div>
                <div class="flag-card-kicker">{html.escape(method_label)}</div>
                <div class="flag-country-title">
                    {html.escape(top_display)}
                    <span class="flag-class-pill">{html.escape(top_class)}</span>
                    {time_html}
                </div>
            </div>
            <div class="flag-confidence-badge" style="background: {badge_bg}; border-color: {badge_border};">
                <span class="flag-confidence-label" style="color: {accent_color};">{html.escape(badge_title)}</span>
                <span class="flag-confidence-value" style="color: {accent_color};">{html.escape(badge_value)}</span>
            </div>
        </div>

        <div class="flag-metrics-grid">
            <div class="flag-metric-box">
                <div class="flag-metric-label">Bounding Box (pixel — ảnh gốc {orig_w} × {orig_h})</div>
                <div class="flag-metric-value">
                    xmin={xmin_px}, ymin={ymin_px}, xmax={xmax_px}, ymax={ymax_px}
                </div>
                <div class="flag-metric-sub">Kích thước khung: {box_w} px × {box_h} px</div>
            </div>
            <div class="flag-metric-box">
                <div class="flag-metric-label">Bounding Box chuẩn hóa [0, 1]</div>
                <div class="flag-metric-value">
                    ({xmin_n:.4f}, {ymin_n:.4f}, {xmax_n:.4f}, {ymax_n:.4f})
                </div>
                <div class="flag-metric-sub">Thứ tự tọa độ: (xmin, ymin, xmax, ymax)</div>
            </div>
        </div>
        {extra_html}
    </div>
    """


def _render_meaning_html(
    *,
    display_name: str | None = None,
    top_class: str | None = None,
    meaning_text: str | None = None,
    has_ref_image: bool = True,
    placeholder: str | None = None,
) -> str:
    """Tạo thẻ HTML hiển thị ý nghĩa biểu tượng quốc kỳ."""
    if placeholder is not None:
        return f"""
        <div class="flag-meaning-card">
            <div class="flag-card-kicker">Ý nghĩa biểu tượng</div>
            <div class="flag-meaning-body">{html.escape(placeholder)}</div>
        </div>
        """

    assert display_name is not None and top_class is not None

    if meaning_text:
        body_html = f'<div class="flag-meaning-body">{html.escape(meaning_text)}</div>'
    else:
        body_html = (
            '<div class="flag-meaning-body flag-muted">'
            f'Chưa có mô tả ý nghĩa cho lớp <code>{html.escape(top_class)}</code>. '
            f'Bạn có thể thêm mục <code>"{html.escape(top_class)}"</code> vào file '
            f'<code>{html.escape(FLAG_INFO_PATH.name)}</code>.'
            "</div>"
        )

    note_html = ""
    if not has_ref_image:
        expected_path = FLAG_IMAGES_DIR / f"{top_class}.png"
        note_html = (
            '<div class="flag-note-box">'
            f'<strong>Chưa có ảnh quốc kỳ chuẩn cho <code>{html.escape(top_class)}</code>:</strong> '
            f'Hãy đặt ảnh vào <code>{html.escape(str(expected_path))}</code> '
            f'hoặc khai báo trường <code>"image"</code> trong <code>{html.escape(FLAG_INFO_PATH.name)}</code>.'
            "</div>"
        )

    return f"""
    <div class="flag-meaning-card">
        <div class="flag-card-kicker">Ý nghĩa biểu tượng quốc kỳ</div>
        <div class="flag-meaning-title">
            {html.escape(display_name)}
            <span class="flag-class-pill">{html.escape(top_class)}</span>
        </div>
        {body_html}
        {note_html}
    </div>
    """


def _render_comparison_html(
    resnet_res: dict[str, Any] | None = None,
    hog_res: dict[str, Any] | None = None,
    placeholder: str | None = None,
) -> str:
    """Hiển thị thanh so sánh nhanh kết quả giữa ResNet-18 và HOG+HSV+SVM."""
    if placeholder is not None:
        return f"""
        <div class="flag-compare-banner">
            <div class="flag-card-kicker">Đối chiếu kết quả 2 phương pháp</div>
            <div class="flag-card-body">{html.escape(placeholder)}</div>
        </div>
        """

    if resnet_res is None:
        r_text = "Chưa chạy (chọn ResNet-18 rồi bấm Chạy)"
        r_ok = False
    else:
        r_ok = resnet_res.get("ok", False)
        r_text = (
            f"{resnet_res['top_display']} ({resnet_res['top_pct']:.2f}%)"
            if r_ok
            else "Chưa chạy được"
        )

    if hog_res is None:
        h_text = "Chưa chạy (chọn HOG + HSV + SVM rồi bấm Chạy)"
        h_ok = False
        h_detected = False
    else:
        h_ok = hog_res.get("ok", False)
        h_detected = hog_res.get("detected", False)
        if not h_ok:
            h_text = "Chưa chạy được"
        elif not h_detected:
            h_text = (
                f"Không phát hiện cờ (điểm định vị {hog_res['loc_score']:.3f} "
                f"< {LOC_CONFIG['min_score']:.2f})"
            )
        else:
            loc_score = hog_res.get("loc_score")
            loc_text = f"Loc {loc_score:.3f}" if loc_score is not None else "Không dùng Loc"
            h_text = (
                f"{hog_res['top_display']} (SVM {hog_res['top_svm_score']:+.3f} | {loc_text})"
            )

    agreement = "Chờ chạy thêm phương pháp còn lại để đối chiếu"
    agree_color = "var(--body-text-color-subdued)"
    iou_text = "—"

    if r_ok and h_ok and h_detected:
        same_country = (
            resnet_res["top_class"].strip().lower()
            == hog_res["top_class"].strip().lower()
        )
        agreement = "Cùng dự đoán 1 quốc gia" if same_country else "Dự đoán khác quốc gia"
        agree_color = "#16a34a" if same_country else "#d97706"
        iou_val = compute_iou(resnet_res["bbox_px"], hog_res["bbox_px"])
        iou_text = f"{iou_val:.3f} ({iou_val * 100:.1f}%)"
    elif r_ok and h_ok and not h_detected:
        agreement = "HOG+HSV+SVM không tìm thấy vùng cờ đạt ngưỡng"
        agree_color = "#d97706"

    return f"""
    <div class="flag-compare-banner">
        <div class="flag-compare-grid">
            <div class="flag-compare-item">
                <span class="flag-compare-dot" style="background:#16a34a;"></span>
                <strong>ResNet-18:</strong> {html.escape(r_text)}
            </div>
            <div class="flag-compare-item">
                <span class="flag-compare-dot" style="background:#2563eb;"></span>
                <strong>HOG + HSV + SVM:</strong> {html.escape(h_text)}
            </div>
            <div class="flag-compare-item">
                <strong>Đối chiếu nhãn:</strong>
                <span style="color:{agree_color}; font-weight:700;">{html.escape(agreement)}</span>
            </div>
            <div class="flag-compare-item">
                <strong>IoU giữa 2 BBox:</strong> <code>{html.escape(iou_text)}</code>
            </div>
        </div>
    </div>
    """


# ==============================================================================
# Phần 6: Suy luận từng phương pháp và hàm tổng hợp cho Gradio
# ==============================================================================


def _run_resnet_inference(
    rgb_image: Image.Image,
    flag_info: dict[str, Any],
    weight_choice: str | None,
) -> dict[str, Any]:
    """Chạy suy luận ResNet-18 và trả về dictionary kết quả chuẩn hóa cho UI."""
    try:
        model, classes, transform, device, status = load_resnet_model(weight_choice)
    except Exception as exc:
        return {
            "ok": False,
            "status": f"**ResNet-18:** Lỗi nạp mô hình ({exc})",
            "image": rgb_image,
            "summary_html": _render_summary_html(
                method_label="Phương pháp 1: ResNet-18",
                accent_color="#16a34a",
                message=f"Chi tiết lỗi: {exc}. Hãy kiểm tra lại file trọng số (.pth/.pt).",
                is_error=True,
            ),
            "ref_img": None,
            "meaning_html": _render_meaning_html(
                placeholder="Chưa có thông tin ý nghĩa do chưa nạp được mô hình ResNet-18."
            ),
            "label_dict": {},
            "table_rows": [],
        }

    t0 = time.perf_counter()
    orig_w, orig_h = rgb_image.size
    input_tensor = transform(rgb_image).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits, boxes = model(input_tensor)
        probs = logits[0].softmax(dim=0).cpu().tolist()
        bbox_norm = [float(v) for v in boxes[0].cpu().tolist()]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    bbox_px = pixel_box(bbox_norm, (orig_w, orig_h))
    ranked = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
    top_class, top_prob = ranked[0]
    top_pct = top_prob * 100.0
    top_display = _get_display_name(top_class, flag_info)

    annotated_img = _draw_bbox_on_image(
        rgb_image,
        bbox_px,
        f"ResNet-18: {top_display} ({top_pct:.2f}%)",
        box_color=(22, 163, 74),
    )
    summary_html = _render_summary_html(
        method_label="Phương pháp 1: ResNet-18 (FlagLocalizer)",
        accent_color="#16a34a",
        badge_bg="rgba(22, 163, 74, 0.12)",
        badge_border="rgba(22, 163, 74, 0.35)",
        top_display=top_display,
        top_class=top_class,
        badge_title="Độ tin cậy (Softmax)",
        badge_value=f"{top_pct:.2f}%",
        orig_size=(orig_w, orig_h),
        bbox_px=bbox_px,
        bbox_norm=bbox_norm,
        elapsed_ms=elapsed_ms,
    )
    ref_img, meaning_html = _resolve_flag_reference(top_class, flag_info)

    label_dict = {
        _get_display_name(cls_name, flag_info): float(prob)
        for cls_name, prob in ranked
    }
    table_rows = [
        [
            idx + 1,
            _get_display_name(cls_name, flag_info),
            cls_name,
            round(prob * 100.0, 2),
        ]
        for idx, (cls_name, prob) in enumerate(ranked)
    ]

    return {
        "ok": True,
        "status": status,
        "image": annotated_img,
        "summary_html": summary_html,
        "ref_img": ref_img,
        "meaning_html": meaning_html,
        "label_dict": label_dict,
        "table_rows": table_rows,
        "top_class": top_class,
        "top_display": top_display,
        "top_pct": top_pct,
        "bbox_px": bbox_px,
    }


def rank_svm_predictions(pipeline: Any, features: np.ndarray) -> list[tuple[str, float, float]]:
    """Giữ nhãn predict của SVM; Softmax chỉ là điểm tương đối, không phải xác suất."""
    classes = [str(c) for c in pipeline.classes_]
    predicted = str(pipeline.predict(features)[0])
    scores = np.asarray(pipeline.decision_function(features), dtype=np.float64).ravel()
    if len(classes) == 2 and scores.size == 1:
        # Binary decision_function is positive for classes_[1].
        scores = np.array([-scores[0], scores[0]])
    if scores.size != len(classes) or not np.isfinite(scores).all():
        raise ValueError("Điểm SVM không hợp lệ hoặc không khớp số lớp của model.")
    if predicted not in classes:
        raise ValueError("Nhãn dự đoán không có trong danh sách lớp của model.")
    exp_scores = np.exp(scores - scores.max())
    relative_scores = exp_scores / exp_scores.sum()
    return sorted(
        zip(classes, relative_scores.tolist(), scores.tolist()),
        key=lambda row: (row[0] == predicted, row[2]),
        reverse=True,
    )


def _run_hog_inference(
    rgb_image: Image.Image,
    flag_info: dict[str, Any],
    classifier_choice: str | None,
    localizer_choice: str | None,
    input_mode: str = HOG_INPUT_SCENE,
) -> dict[str, Any]:
    """Trả lỗi có thể đọc được trên UI cả khi suy luận thất bại sau lúc nạp model."""
    try:
        return _run_hog_inference_impl(
            rgb_image, flag_info, classifier_choice, localizer_choice, input_mode
        )
    except Exception as exc:
        return {
            "ok": False, "detected": False, "image": rgb_image,
            "status": f"**HOG + HSV + SVM:** Lỗi xử lý ảnh ({exc})",
            "summary_html": _render_summary_html(
                method_label="Phương pháp 2: HOG + HSV + SVM",
                message=f"Không xử lý được ảnh: {exc}", is_error=True,
            ),
            "ref_img": None, "crop_image": None,
            "meaning_html": _render_meaning_html(placeholder="Chưa có kết quả."),
            "label_dict": {}, "table_rows": [],
        }


def _run_hog_inference_impl(
    rgb_image: Image.Image,
    flag_info: dict[str, Any],
    classifier_choice: str | None,
    localizer_choice: str | None,
    input_mode: str = HOG_INPUT_SCENE,
) -> dict[str, Any]:
    """Chạy suy luận HOG + HSV + SVM (định vị + phân loại) và trả về dictionary kết quả."""
    try:
        if input_mode not in (HOG_INPUT_SCENE, HOG_INPUT_CROPPED):
            raise ValueError("Hãy chọn loại ảnh đầu vào cho HOG + HSV + SVM.")
        pipeline, classes, feature_cfg, clf_status = load_hog_classifier(classifier_choice)
        localizer = None
        loc_status = "Phân loại trực tiếp ảnh đã cắt; không chạy bộ định vị."
        if input_mode == HOG_INPUT_SCENE:
            localizer, loc_status = load_hog_localizer(localizer_choice)
        status = f"**HOG + HSV + SVM:** đã nạp {clf_status} | {loc_status}"
    except Exception as exc:
        return {
            "ok": False,
            "detected": False,
            "status": f"**HOG + HSV + SVM:** Lỗi nạp mô hình ({exc})",
            "image": rgb_image,
            "summary_html": _render_summary_html(
                method_label="Phương pháp 2: HOG + HSV + SVM",
                accent_color="#2563eb",
                message=f"Chi tiết lỗi: {exc}. Hãy kiểm tra hai file model trong `app/models/`.",
                is_error=True,
            ),
            "ref_img": None,
            "meaning_html": _render_meaning_html(
                placeholder="Chưa có thông tin ý nghĩa do chưa nạp được mô hình HOG + HSV + SVM."
            ),
            "label_dict": {},
            "table_rows": [],
        }

    t0 = time.perf_counter()
    orig_w, orig_h = rgb_image.size
    image_bgr = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
    if min(orig_w, orig_h) < 8:
        raise ValueError("Ảnh quá nhỏ; chiều rộng và chiều cao phải từ 8 pixel trở lên.")
    loc_result = (
        localizer.detect(image_bgr) if localizer is not None else
        {"bbox": [0, 0, orig_w, orig_h], "localization_score": None, "detected": True}
    )
    loc_ms = (time.perf_counter() - t0) * 1000.0

    bbox_px = _clip_box(loc_result["bbox"], orig_w, orig_h)
    bbox_norm = norm_box_from_pixels(bbox_px, (orig_w, orig_h))
    loc_score = (
        float(loc_result["localization_score"])
        if loc_result["localization_score"] is not None else None
    )
    detected = bool(loc_result["detected"])

    if not detected:
        rejection_reason = loc_result.get('rejection_reason') or (
            f"Không phát hiện được quốc kỳ vượt ngưỡng định vị "
            f"(điểm định vị cao nhất: {loc_score:.3f} < {LOC_CONFIG['min_score']:.2f})."
        )
        return {
            "ok": True,
            "detected": False,
            "loc_score": loc_score,
            "status": status,
            "image": rgb_image.copy(),
            "summary_html": _render_summary_html(
                method_label="Phương pháp 2: HOG + HSV + SVM",
                accent_color="#2563eb",
                message=(
                    f"{rejection_reason} "
                    f"Ứng viên tốt nhất ở pixel {bbox_px} — không ép chọn vùng nền. "
                    f"Thời gian định vị: {loc_ms:.0f} ms."
                ),
                is_error=False,
            ),
            "ref_img": None,
            "meaning_html": _render_meaning_html(
                placeholder="Không có quốc gia được phân loại vì chưa có vùng cờ được chấp nhận."
            ),
            "label_dict": {},
            "table_rows": [],
        }

    x1, y1, x2, y2 = bbox_px
    crop_bgr = image_bgr[y1:y2, x1:x2]
    if crop_bgr.size == 0:
        return {
            "ok": False,
            "detected": False,
            "status": status,
            "image": rgb_image.copy(),
            "summary_html": _render_summary_html(
                method_label="Phương pháp 2: HOG + HSV + SVM",
                accent_color="#2563eb",
                message="Vùng cắt từ bounding box định vị bị rỗng.",
                is_error=True,
            ),
            "ref_img": None,
            "meaning_html": _render_meaning_html(
                placeholder="Không có thông tin ý nghĩa do vùng cắt rỗng."
            ),
            "label_dict": {},
            "table_rows": [],
        }

    t_clf = time.perf_counter()
    feat_vec = extract_hog_hsv_features(crop_bgr, feature_cfg).reshape(1, -1)
    if not np.isfinite(feat_vec).all():
        raise ValueError("Đặc trưng ảnh có giá trị không hợp lệ.")
    ranked = rank_svm_predictions(pipeline, feat_vec)
    full_frame_class = None
    crop_note = ""
    if localizer is not None and bbox_px != (0, 0, orig_w, orig_h):
        full_features = extract_hog_hsv_features(image_bgr, feature_cfg).reshape(1, -1)
        full_frame_class = str(pipeline.predict(full_features)[0])
        if full_frame_class != ranked[0][0]:
            crop_note = (
                f" Cần kiểm tra vùng cắt: phân loại vùng cắt là "
                f"{_get_display_name(ranked[0][0], flag_info)}, còn toàn ảnh là "
                f"{_get_display_name(full_frame_class, flag_info)}. "
                "Nếu ảnh chỉ có lá cờ đã cắt sát mép, hãy chọn chế độ phân loại trực tiếp. "
                "Hai kết quả khác nhau không đủ để tự kết luận kết quả nào đúng."
            )

    clf_ms = (time.perf_counter() - t_clf) * 1000.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    top_class, top_prob, top_svm_score = ranked[0]
    top_pct = top_prob * 100.0
    top_display = _get_display_name(top_class, flag_info)
    loc_text = f"Loc {loc_score:.3f}" if loc_score is not None else "Không dùng Loc"
    margin_gap = ranked[0][2] - ranked[1][2] if len(ranked) > 1 else 0.0
    ambiguity_note = (
        f" Lớp đứng thứ hai: {_get_display_name(ranked[1][0], flag_info)}."
        if len(ranked) > 1 else ""
    )

    annotated_img = _draw_bbox_on_image(
        rgb_image,
        bbox_px,
        f"HOG+SVM: {top_display} (SVM {top_svm_score:+.3f})",
        box_color=(37, 99, 235),
    )
    summary_html = _render_summary_html(
        method_label="Phương pháp 2: HOG + HSV + SVM",
        accent_color="#2563eb",
        badge_bg="rgba(37, 99, 235, 0.12)",
        badge_border="rgba(37, 99, 235, 0.35)",
        top_display=top_display,
        top_class=top_class,
        badge_title="Điểm SVM / định vị",
        badge_value=f"{top_svm_score:+.3f} | {loc_text}",
        orig_size=(orig_w, orig_h),
        bbox_px=bbox_px,
        bbox_norm=bbox_norm,
        extra_note=(
            f"Thời gian xử lý: Định vị {loc_ms:.0f} ms + Phân loại {clf_ms:.0f} ms | "
            f"Điểm SVM = {top_svm_score:+.3f} | "
            f"{loc_text}. Chênh lệch điểm hai lớp đầu = {margin_gap:.3f}. "
            "Softmax chỉ là điểm quy đổi giữa các lớp, không phải xác suất đúng hay accuracy. "
            "Model luôn chọn trong 11 quốc gia đã học; chưa có lớp 'không phải cờ'."
            f"{ambiguity_note}"
            f"{crop_note}"
        ),
        elapsed_ms=elapsed_ms,
    )
    ref_img, meaning_html = _resolve_flag_reference(top_class, flag_info)

    label_dict = {
        _get_display_name(cls_name, flag_info): float(prob)
        for cls_name, prob, _ in ranked
    }
    table_rows = [
        [
            idx + 1,
            _get_display_name(cls_name, flag_info),
            cls_name,
            round(svm_score, 3),
            round(prob * 100.0, 2),
        ]
        for idx, (cls_name, prob, svm_score) in enumerate(ranked)
    ]

    return {
        "ok": True,
        "detected": True,
        "loc_score": loc_score,
        "input_mode": input_mode,
        "top_svm_score": top_svm_score,
        "margin_gap": margin_gap,
        "full_frame_class": full_frame_class,
        "crop_image": Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)),
        "status": status,
        "image": annotated_img,
        "summary_html": summary_html,
        "ref_img": ref_img,
        "meaning_html": meaning_html,
        "label_dict": label_dict,
        "table_rows": table_rows,
        "top_class": top_class,
        "top_display": top_display,
        "top_pct": top_pct,
        "bbox_px": bbox_px,
    }


METHOD_RESNET = "ResNet-18 (FlagLocalizer)"
METHOD_HOG = "HOG + HSV + SVM"


def _get_initial_status(
    selected_method: str,
    resnet_choice: str | None,
    hog_clf_choice: str | None,
    hog_loc_choice: str | None,
    hog_input_mode: str = HOG_INPUT_SCENE,
) -> str:
    if selected_method == METHOD_RESNET:
        if resnet_choice:
            return f"Đang chọn **{METHOD_RESNET}** | Trọng số: `{resnet_choice}`"
        return (
            f"Đang chọn **{METHOD_RESNET}** | Chưa tìm thấy file `.pth`/`.pt` trong "
            f"`{APP_DIR}` hoặc `{PROJECT_ROOT / 'checkpoints'}`."
        )

    if hog_clf_choice and hog_input_mode == HOG_INPUT_CROPPED:
        return (
            f"Đang chọn **{METHOD_HOG}** | Classifier: `{hog_clf_choice}` | "
            "Ảnh đã cắt sát lá cờ; không cần bộ định vị."
        )
    if hog_clf_choice and hog_loc_choice:
        return (
            f"Đang chọn **{METHOD_HOG}** | Classifier: `{hog_clf_choice}` | "
            f"Localizer: `{hog_loc_choice}`"
        )
    missing = []
    if not hog_clf_choice:
        missing.append("`models/flag_classifier.joblib`")
    if not hog_loc_choice:
        if hog_input_mode != HOG_INPUT_CROPPED:
            missing.append("`models/flag_localizer.joblib`")
    return f"Đang chọn **{METHOD_HOG}** | Thiếu {', '.join(missing)}."


def _compact_compare_entry(res: dict[str, Any]) -> dict[str, Any]:
    """Lưu thông tin gọn nhẹ vào gr.State để phục vụ thanh đối chiếu 2 phương pháp."""
    keys = (
        "ok",
        "detected",
        "loc_score",
        "top_class",
        "top_display",
        "top_pct",
        "top_svm_score",
        "input_mode",
        "bbox_px",
    )
    return {k: res[k] for k in keys if k in res}


def _empty_resnet_outputs() -> tuple[Any, ...]:
    return (
        None,
        _render_summary_html(
            method_label="Phương pháp 1: ResNet-18 (FlagLocalizer)",
            accent_color="#16a34a",
            message="Kết quả phân loại và định vị của ResNet-18 sẽ hiển thị tại đây.",
        ),
        None,
        _render_meaning_html(
            placeholder="Ý nghĩa quốc kỳ dự đoán bởi ResNet-18."
        ),
        {},
        [],
    )


def _empty_hog_outputs() -> tuple[Any, ...]:
    return (
        None,
        _render_summary_html(
            method_label="Phương pháp 2: HOG + HSV + SVM",
            accent_color="#2563eb",
            message="Kết quả phân loại và định vị của HOG + HSV + SVM sẽ hiển thị tại đây.",
        ),
        None,
        _render_meaning_html(
            placeholder="Ý nghĩa quốc kỳ dự đoán bởi HOG + HSV + SVM."
        ),
        {},
        [],
    )


def _skip_column_outputs() -> tuple[Any, ...]:
    return tuple(gr.skip() for _ in range(6))


def prepare_input_image(image: Image.Image) -> Image.Image:
    """Hiển thị đúng hướng EXIF và ghép ảnh trong suốt lên nền trắng."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def run_selected_method(
    selected_method: str,
    image: Image.Image | None,
    resnet_choice: str | None,
    hog_clf_choice: str | None,
    hog_loc_choice: str | None,
    compare_state: dict[str, Any] | None,
    hog_input_mode: str = HOG_INPUT_SCENE,
    *,
    reset_other: bool = False,
) -> tuple[Any, ...]:
    """Chỉ chạy suy luận cho phương pháp đang chọn (không chạy cả 2 cùng lúc)."""
    state = dict(compare_state or {"resnet": None, "hog": None})

    if image is None:
        empty_state = {"resnet": None, "hog": None}
        return (
            _render_comparison_html(
                placeholder="Tải lên 1 hình ảnh, chọn mô hình và bấm chạy để xem kết quả."
            ),
            *_empty_resnet_outputs(),
            *_empty_hog_outputs(),
            _get_initial_status(
                selected_method, resnet_choice, hog_clf_choice, hog_loc_choice, hog_input_mode
            ),
            empty_state,
            None,
        )

    rgb_image = prepare_input_image(image)
    image_key = hashlib.sha256(
        str(rgb_image.size).encode("ascii") + rgb_image.tobytes()
    ).hexdigest()
    if reset_other or state.get("image_key") != image_key:
        reset_other = True
        state = {"resnet": None, "hog": None}
    state["image_key"] = image_key
    flag_info = _load_flag_info()

    if selected_method == METHOD_RESNET:
        resnet_res = _run_resnet_inference(rgb_image, flag_info, resnet_choice)
        state["resnet"] = _compact_compare_entry(resnet_res)
        resnet_cols = (
            resnet_res["image"],
            resnet_res["summary_html"],
            resnet_res["ref_img"],
            resnet_res["meaning_html"],
            resnet_res["label_dict"],
            resnet_res["table_rows"],
        )
        hog_cols = _empty_hog_outputs() if reset_other else _skip_column_outputs()
        status_text = resnet_res["status"]
        crop_preview = None if reset_other else gr.skip()
    else:
        hog_res = _run_hog_inference(
            rgb_image, flag_info, hog_clf_choice, hog_loc_choice, hog_input_mode
        )
        state["hog"] = _compact_compare_entry(hog_res)
        resnet_cols = _empty_resnet_outputs() if reset_other else _skip_column_outputs()
        hog_cols = (
            hog_res["image"],
            hog_res["summary_html"],
            hog_res["ref_img"],
            hog_res["meaning_html"],
            hog_res["label_dict"],
            hog_res["table_rows"],
        )
        status_text = hog_res["status"]
        crop_preview = hog_res.get("crop_image")

    comparison_html = _render_comparison_html(
        resnet_res=state.get("resnet"),
        hog_res=state.get("hog"),
    )

    return (
        comparison_html,
        *resnet_cols,
        *hog_cols,
        status_text,
        state,
        crop_preview,
    )


def on_new_image_upload(
    selected_method: str,
    image: Image.Image | None,
    resnet_choice: str | None,
    hog_clf_choice: str | None,
    hog_loc_choice: str | None,
    compare_state: dict[str, Any] | None,
    hog_input_mode: str = HOG_INPUT_SCENE,
) -> tuple[Any, ...]:
    """Khi tải/dán ảnh mới: xóa kết quả ảnh cũ của nhánh kia và chỉ chạy mô hình đang chọn."""
    return run_selected_method(
        selected_method,
        image,
        resnet_choice,
        hog_clf_choice,
        hog_loc_choice,
        compare_state,
        hog_input_mode,
        reset_other=True,
    )


def on_method_change(
    selected_method: str,
    resnet_choice: str | None,
    hog_clf_choice: str | None,
    hog_loc_choice: str | None,
    hog_input_mode: str = HOG_INPUT_SCENE,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    """Chuyển đổi hiển thị cấu hình trọng số theo mô hình đang chọn."""
    is_resnet = selected_method == METHOD_RESNET
    return (
        gr.update(visible=is_resnet),
        gr.update(visible=not is_resnet),
        gr.update(visible=not is_resnet),
        _get_initial_status(
            selected_method, resnet_choice, hog_clf_choice, hog_loc_choice, hog_input_mode
        ),
    )


def refresh_all_weights(
    selected_method: str,
    cur_resnet: str | None,
    cur_hog_clf: str | None,
    cur_hog_loc: str | None,
    hog_input_mode: str = HOG_INPUT_SCENE,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    """Quét lại danh sách tất cả file trọng số của cả 2 phương pháp."""
    resnet_files = find_resnet_weight_files()
    clf_files = find_hog_classifier_files()
    loc_files = find_hog_localizer_files()

    new_resnet = (
        cur_resnet
        if cur_resnet in resnet_files
        else (resnet_files[0] if resnet_files else None)
    )
    new_clf = (
        cur_hog_clf if cur_hog_clf in clf_files else (clf_files[0] if clf_files else None)
    )
    new_loc = (
        cur_hog_loc if cur_hog_loc in loc_files else (loc_files[0] if loc_files else None)
    )

    return (
        gr.update(choices=resnet_files, value=new_resnet),
        gr.update(choices=clf_files, value=new_clf),
        gr.update(choices=loc_files, value=new_loc),
        _get_initial_status(selected_method, new_resnet, new_clf, new_loc, hog_input_mode),
    )


# ==============================================================================
# Phần 7: Giao diện Gradio
# ==============================================================================


CUSTOM_CSS = """
.flag-app-header h1 {
    font-size: 2rem !important;
    line-height: 1.25 !important;
    margin-bottom: 0.35rem !important;
}
.flag-app-header p {
    font-size: 1.05rem !important;
    line-height: 1.6 !important;
}
.flag-status-bar p {
    font-size: 0.98rem !important;
    line-height: 1.5 !important;
}
.flag-compare-banner {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    padding: 16px 20px;
    color: var(--body-text-color);
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
}
.flag-compare-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    font-size: 1.04rem;
    line-height: 1.5;
}
.flag-compare-item {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
}
.flag-compare-dot {
    width: 10px;
    height: 10px;
    border-radius: 999px;
    display: inline-block;
    flex-shrink: 0;
}
.flag-method-col {
    border: 1px solid var(--border-color-primary);
    border-radius: 16px;
    padding: 14px !important;
    background: var(--background-fill-primary);
}
.flag-info-card,
.flag-meaning-card {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    padding: 18px 20px;
    color: var(--body-text-color);
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
}
.flag-card-kicker {
    font-size: 0.9rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--body-text-color-subdued);
    margin-bottom: 6px;
}
.flag-result-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border-color-primary);
    margin-bottom: 14px;
}
.flag-country-title {
    font-size: 1.65rem;
    font-weight: 800;
    line-height: 1.25;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}
.flag-class-pill {
    font-size: 0.9rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--background-fill-primary);
    border: 1px solid var(--border-color-primary);
    color: var(--body-text-color-subdued);
}
.flag-confidence-badge {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    border: 1px solid rgba(22, 163, 74, 0.35);
    border-radius: 12px;
    padding: 8px 14px;
}
.flag-confidence-label {
    font-size: 0.82rem;
    font-weight: 600;
}
.flag-confidence-value {
    font-size: 1.45rem;
    font-weight: 800;
    line-height: 1.2;
}
.flag-metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px;
}
.flag-metric-box {
    background: var(--background-fill-primary);
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 10px 12px;
}
.flag-metric-label {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--body-text-color-subdued);
    margin-bottom: 4px;
}
.flag-metric-value {
    font-size: 1.02rem;
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    line-height: 1.45;
    word-break: break-word;
}
.flag-metric-sub {
    font-size: 0.9rem;
    color: var(--body-text-color-subdued);
    margin-top: 4px;
}
.flag-card-body {
    font-size: 1.06rem;
    line-height: 1.6;
}
.flag-meaning-title {
    font-size: 1.45rem;
    font-weight: 800;
    line-height: 1.3;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
}
.flag-meaning-body {
    font-size: 1.08rem;
    line-height: 1.7;
    color: var(--body-text-color);
}
.flag-muted {
    color: var(--body-text-color-subdued);
}
.flag-note-box {
    margin-top: 12px;
    padding: 10px 12px;
    border-radius: 10px;
    background: var(--background-fill-primary);
    border: 1px dashed var(--border-color-primary);
    font-size: 0.95rem;
    line-height: 1.5;
}
.flag-prob-panel table,
.flag-prob-panel th,
.flag-prob-panel td {
    font-size: 0.96rem !important;
}
"""


def build_ui() -> gr.Blocks:
    """Xây dựng giao diện Gradio cho phép chọn mô hình để chạy và đối chiếu 2 phương pháp."""
    init_resnet = find_resnet_weight_files()
    init_hog_clf = find_hog_classifier_files()
    init_hog_loc = find_hog_localizer_files()

    resnet_val = init_resnet[0] if init_resnet else None
    hog_clf_val = init_hog_clf[0] if init_hog_clf else None
    hog_loc_val = init_hog_loc[0] if init_hog_loc else None

    with gr.Blocks(
        title="Demo Phân loại & Định vị Quốc kỳ (ResNet-18 & HOG + HSV + SVM)",
        analytics_enabled=False,
    ) as demo:
        compare_state = gr.State({"resnet": None, "hog": None})

        gr.Markdown(
            "# Phân loại và Định vị Quốc kỳ — ResNet-18 & HOG + HSV + SVM\n"
            "Chọn **1 phương pháp** để chạy trên ảnh tải lên (không chạy cả 2 cùng lúc). "
            "Khi bạn chuyển sang phương pháp còn lại và bấm chạy trên cùng ảnh đó, "
            "kết quả của cả hai phương pháp sẽ hiển thị song song để đối chiếu.",
            elem_classes=["flag-app-header"],
        )

        with gr.Row():
            method_radio = gr.Radio(
                choices=[METHOD_RESNET, METHOD_HOG],
                value=METHOD_RESNET,
                label="Chọn mô hình / phương pháp để chạy",
                scale=3,
            )
            resnet_dropdown = gr.Dropdown(
                choices=init_resnet,
                value=resnet_val,
                label="Trọng số ResNet-18 (.pth / .pt)",
                visible=True,
                scale=4,
            )
            hog_clf_dropdown = gr.Dropdown(
                choices=init_hog_clf,
                value=hog_clf_val,
                label="Phân loại HOG + HSV + SVM (.joblib)",
                visible=False,
                scale=3,
            )
            hog_loc_dropdown = gr.Dropdown(
                choices=init_hog_loc,
                value=hog_loc_val,
                label="Bộ định vị HOG + HSV",
                visible=False,
                scale=3,
            )
            refresh_btn = gr.Button("Làm mới danh sách", scale=1)

        hog_input_mode = gr.Radio(
            choices=[HOG_INPUT_SCENE, HOG_INPUT_CROPPED],
            value=HOG_INPUT_SCENE,
            label="Loại ảnh đầu vào (chỉ áp dụng cho HOG + HSV + SVM)",
        )
        gr.Markdown(
            "**Ảnh chỉ có lá cờ, đã cắt sát mép:** chọn **phân loại trực tiếp** để tránh "
            "bộ định vị cắt mất họa tiết. **Ảnh chụp có nền:** chọn **tự tìm vùng cờ**, "
            "sau đó kiểm tra ảnh vùng cắt bên dưới. Bộ định vị hiện chọn một vùng cờ mỗi ảnh."
        )

        status_box = gr.Markdown(
            value=_get_initial_status(
                METHOD_RESNET, resnet_val, hog_clf_val, hog_loc_val
            ),
            elem_classes=["flag-status-bar"],
        )

        with gr.Row():
            with gr.Column(scale=2):
                image_input = gr.Image(
                    type="pil",
                    label="Tải hoặc dán (Ctrl+V) hình ảnh quốc kỳ vào đây",
                    sources=["upload", "clipboard"],
                )
            with gr.Column(scale=1):
                predict_btn = gr.Button(
                    "Chạy mô hình đã chọn",
                    variant="primary",
                    size="lg",
                )
                comparison_output = gr.HTML(
                    value=_render_comparison_html(
                        placeholder="Kết quả đối chiếu nhanh giữa ResNet-18 và HOG + HSV + SVM sẽ hiển thị tại đây."
                    )
                )

        with gr.Row(equal_height=False):
            # ---------------- Cột 1: ResNet-18 ----------------
            with gr.Column(scale=1, elem_classes=["flag-method-col"]):
                gr.Markdown("## Phương pháp 1: ResNet-18 (`FlagLocalizer`)")
                resnet_image_out = gr.Image(
                    type="pil",
                    label="ResNet-18 — Ảnh kết quả (Bounding Box & Nhãn)",
                )
                resnet_summary_out = gr.HTML(
                    value=_render_summary_html(
                        method_label="Phương pháp 1: ResNet-18 (FlagLocalizer)",
                        accent_color="#16a34a",
                        message="Kết quả phân loại và bounding box của ResNet-18 sẽ hiển thị tại đây.",
                    )
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        resnet_ref_out = gr.Image(
                            type="pil",
                            label="Quốc kỳ chuẩn (ResNet-18)",
                        )
                    with gr.Column(scale=2):
                        resnet_meaning_out = gr.HTML(
                            value=_render_meaning_html(
                                placeholder="Ý nghĩa quốc kỳ dự đoán bởi ResNet-18."
                            )
                        )
                with gr.Column(elem_classes=["flag-prob-panel"]):
                    resnet_label_out = gr.Label(
                        label="ResNet-18 — Top 5 xác suất cao nhất",
                        num_top_classes=5,
                    )
                    resnet_table_out = gr.Dataframe(
                        headers=[
                            "Hạng",
                            "Quốc gia",
                            "Tên lớp",
                            "Tỉ lệ dự đoán (%)",
                        ],
                        datatype=["number", "str", "str", "number"],
                        label="ResNet-18 — Bảng xác suất chi tiết",
                        interactive=False,
                    )

            # ---------------- Cột 2: HOG + HSV + SVM ----------------
            with gr.Column(scale=1, elem_classes=["flag-method-col"]):
                gr.Markdown("## Phương pháp 2: HOG + HSV + SVM")
                hog_image_out = gr.Image(
                    type="pil",
                    label="HOG + HSV + SVM — Ảnh kết quả (Bounding Box & Nhãn)",
                )
                hog_summary_out = gr.HTML(
                    value=_render_summary_html(
                        method_label="Phương pháp 2: HOG + HSV + SVM",
                        accent_color="#2563eb",
                        message="Kết quả phân loại và bounding box của HOG + HSV + SVM sẽ hiển thị tại đây.",
                    )
                )
                hog_crop_out = gr.Image(
                    type="pil", interactive=False,
                    label="Vùng cờ đã cắt — kiểm tra có đủ lá cờ không",
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        hog_ref_out = gr.Image(
                            type="pil",
                            label="Quốc kỳ chuẩn (HOG + HSV + SVM)",
                        )
                    with gr.Column(scale=2):
                        hog_meaning_out = gr.HTML(
                            value=_render_meaning_html(
                                placeholder="Ý nghĩa quốc kỳ dự đoán bởi HOG + HSV + SVM."
                            )
                        )
                with gr.Column(elem_classes=["flag-prob-panel"]):
                    hog_label_out = gr.Label(
                        label="HOG + HSV + SVM — Softmax tham khảo, không phải xác suất đúng",
                        num_top_classes=5,
                    )
                    hog_table_out = gr.Dataframe(
                        headers=[
                            "Hạng",
                            "Quốc gia",
                            "Tên lớp",
                            "Điểm SVM",
                            "Softmax tham khảo (%)",
                        ],
                        datatype=["number", "str", "str", "number", "number"],
                        label="HOG + HSV + SVM — Bảng điểm SVM chi tiết",
                        interactive=False,
                    )

        method_radio.change(
            fn=on_method_change,
            inputs=[method_radio, resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown, hog_input_mode],
            outputs=[resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown, status_box],
        )

        for dropdown in (resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown):
            dropdown.change(
                fn=_get_initial_status,
                inputs=[method_radio, resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown, hog_input_mode],
                outputs=[status_box],
            )

        refresh_btn.click(
            fn=refresh_all_weights,
            inputs=[method_radio, resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown, hog_input_mode],
            outputs=[resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown, status_box],
        )

        inputs = [
            method_radio,
            image_input,
            resnet_dropdown,
            hog_clf_dropdown,
            hog_loc_dropdown,
            compare_state,
            hog_input_mode,
        ]
        outputs = [
            comparison_output,
            resnet_image_out,
            resnet_summary_out,
            resnet_ref_out,
            resnet_meaning_out,
            resnet_label_out,
            resnet_table_out,
            hog_image_out,
            hog_summary_out,
            hog_ref_out,
            hog_meaning_out,
            hog_label_out,
            hog_table_out,
            status_box,
            compare_state,
            hog_crop_out,
        ]

        # Serialize inference across upload/click/mode events: shared cached models and
        # the localizer's n_jobs must not be modified concurrently by separate events.
        event_options = dict(concurrency_id="flag-inference", concurrency_limit=1)
        predict_btn.click(fn=run_selected_method, inputs=inputs, outputs=outputs, **event_options)
        image_input.input(fn=on_new_image_upload, inputs=inputs, outputs=outputs, **event_options)
        image_input.clear(fn=on_new_image_upload, inputs=inputs, outputs=outputs, **event_options)
        hog_input_mode.change(fn=run_selected_method, inputs=inputs, outputs=outputs, **event_options)

    return demo.queue(max_size=16)


if __name__ == "__main__":
    print(f"[App] Đang khởi tạo giao diện Gradio (thư mục: {APP_DIR})...", flush=True)
    app = build_ui()
    print("[App] Đang khởi động server Gradio (sẽ tự mở trình duyệt nếu hỗ trợ)...", flush=True)
    app.launch(inbrowser=True, css=CUSTOM_CSS)
```

</details>
