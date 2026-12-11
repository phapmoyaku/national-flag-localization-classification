# Hướng dẫn học, viết báo cáo và bảo vệ đồ án nhận diện quốc kỳ ASEAN

> **Cập nhật bố cục:** Các công thức đặc trưng, tăng cường, fit SVM, chọn cấu hình và benchmark đã được đưa trực tiếp vào notebook31cell. Những đoạn đối chiếu nhắc tên script bên dưới được giữ làm giải thích nguồn thuật toán; bản chạy hiện tại nằm ở các cell, không gọi các script đó. Các tham số và số liệu giữ nguyên.

Tài liệu này giải thích đề tài theo cách có thể học để hiểu, viết thành báo cáo và trình bày trước giảng viên. Tên hệ thống được chốt là **Nhận diện quốc kỳ ASEAN bằng HOG, HSV và SVM**. Các tên file và kết quả trong tài liệu ứng với bản hiện tại, không yêu cầu nhớ lịch sử đặt tên phiên bản.

Để xem giải thích từng cell, từng hàm và toàn bộ source, mở [Giải thích code](GIAI_THICH_CODE_HOG_HSV_SVM.md). Để xem hình và output đã chạy, mở [notebook chính](hog_hsv_svm/flag_recognition.ipynb).

## Mục lục

1. [Nên học theo thứ tự nào?](#report-learning)
2. [Mục tiêu, đầu vào và đầu ra](#report-problem)
3. [Dữ liệu và cách chia tập](#report-data)
4. [Nền tảng phương pháp](#report-method)
5. [Quy trình huấn luyện và lựa chọn](#report-training)
6. [Đánh giá và cách đọc đúng số liệu](#report-results)
7. [Các hình cần đưa vào bài](#report-figures)
8. [Dàn ý báo cáo đầy đủ](#report-outline)
9. [Đoạn văn mẫu có thể chỉnh để sử dụng](#report-writing)
10. [Kịch bản trình bày và demo](#report-talk)
11. [Câu hỏi phản biện và câu trả lời](#report-questions)
12. [Tái lập trên máy, Kaggle và GitHub](#report-reproduce)
13. [Hạn chế, hướng phát triển và nội dung cần nói thật](#report-limits)
14. [Bảng kiểm trước khi nộp](#report-checklist)
15. [Bảng số liệu và tham số được đọc từ dự án](#report-evidence)

<a id="report-learning"></a>
## 1. Nên học theo thứ tự nào?

### 1.1. Nếu bắt đầu từ kiến thức cơ bản

Trước tiên phân biệt ảnh, crop, annotation, label và bounding box. Tự cắt một vùng cờ theo tọa độ rồi so với ảnh có nền. Tiếp đến hiểu histogram là phân bố số lượng, gradient là độ thay đổi sáng, và feature là cách biến ảnh thành vector số. Khi đã hiểu đầu vào của SVM mới học cách SVM ra điểm và chọn nhãn.

Sau classifier, học định vị: nhiều cửa sổ giả thuyết, bộ lọc cờ/nền, xếp hạng và sửa biên. Cuối cùng học đánh giá: accuracy trên crop khác với đúng cả khung và quốc gia. Đảo thứ tự học bằng cách đọc ngay hàng trăm dòng tối ưu batch thường làm người mới nhớ câu lệnh nhưng không hiểu bài toán.

### 1.2. Lộ trình đọc theo mục tiêu

| Mục tiêu | Cần đọc | Bài tự kiểm tra |
| --- | --- | --- |
| Nắm ý tưởng trong khoảng 30 phút | Mục 2,4,6 và hình ở mục 7 | Kể được luồng ảnh có nền tới nhãn |
| Chuẩn bị thuyết trình | Mục 3–10 | Giải thích riêng 91,5% và 73,5% |
| Trả lời công thức | Mục 4,6 và giải thích code mục 4–11 | Tính 5940,3738,10938,23976 và IoU |
| Trình bày code | Toàn bộ 31 cell trong file giải thích | Chỉ ra nơi gọi fit và nơi chỉ predict |
| Chạy lại hoặc sửa lỗi | Mục 12, giải thích code mục 16/18 | Tìm đủ ZIP, model, tài nguyên nền |

### 1.3. Năm câu phải tự trả lời trước khi học thuộc slide

Ảnh đang được đưa vào classifier là toàn ảnh hay crop? Crop lấy theo GT hay dự đoán? Dòng code đang fit hay transform/predict? Số được in đo trên train, validation, test hay ảnh phát triển? Model trong app có phải cùng file với candidate vừa xuất không?

Nếu trả lời được năm câu này, phần lớn những nhầm lẫn về kết quả sẽ được tránh. Hãy giải thích bằng luồng dữ liệu trước, rồi mới bổ sung tham số.

<a id="report-problem"></a>
## 2. Mục tiêu, đầu vào và đầu ra

### 2.1. Phát biểu bài toán

Đề tài nhận diện 11 quốc kỳ được gán nhãn trong dataset. Với ảnh đã cắt sát lá cờ, nhiệm vụ là phân loại quốc gia. Với ảnh có nền, nhiệm vụ là tìm một vùng cờ và phân loại quốc gia của vùng đó.

Tên 11 lớp: Brunei, Cambodia, Indonesia, Laos, Malaysia, Myanmar, Philippines, Singapore, Thailand, Timor_Leste, Vietnam. Đây là danh sách lớp của dataset/model, không phải một bước tra cứu thành viên tổ chức theo thời gian.

### 2.2. Đầu vào và đầu ra

| Chế độ | Đầu vào | Đầu ra | Giới hạn |
| --- | --- | --- | --- |
| Phân loại trực tiếp | Crop đã có lá cờ | Nhãn và điểm của 11 lớp | Giả định đầu vào là cờ, chưa có lớp khác |
| Ảnh có nền | Ảnh gốc gồm cờ và nền | Một bbox, trạng thái phát hiện, crop và nhãn nếu có cờ | Không tìm tất cả lá cờ |

Model không nhận tên file hay nhãn GT của ảnh người dùng để quyết định quốc gia. Thông tin cờ và ảnh tham chiếu được tải sau khi có nhãn dự đoán để hiển thị ý nghĩa.

### 2.3. Vì sao bài toán không đơn giản như so màu?

Nhiều cờ dùng cùng nhóm màu nhưng khác bố cục, biểu tượng hoặc thứ tự dải. Cờ ngoài thực tế còn bị gấp, dựng dọc, ngược sáng, phối cảnh, nhỏ và có nền tương tự màu cờ. Histogram toàn ảnh có thể bị nền lấn át. Cần kết hợp hình dạng, màu và vị trí tương đối, đồng thời xử lý vùng ảnh trước khi phân loại.

### 2.4. Các thành phần đã hoàn thành

Hệ thống có đặc trưng HOG nhiều tỉ lệ và HSV theo lưới; classifier Linear SVM với nhánh học ánh sáng/phối cảnh; tạo ứng viên hình học/màu; PCA và SVM cờ/nền; kiểm tra mở rộng/thu gọn biên; đánh giá crop và định vị; notebook có output cùng ứng dụng Gradio minh họa. Phần nhánh ResNet đã có trong ứng dụng được giữ như phương pháp đối chiếu, nhưng không phải model do notebook HOG hiện tại huấn luyện.

<a id="report-data"></a>
## 3. Dữ liệu và cách chia tập

### 3.1. Thống kê cần ghi đúng

| Split | Ảnh | Annotation | Dùng để làm gì? |
| --- | ---: | ---: | --- |
| Train |1607|1612| Học model và tạo mẫu tăng cường |
| Validation |200|200| Chọn tham số và đánh giá phát triển |
| Test |201|202| Benchmark sau khóa cấu hình |

Không cộng annotation thành ảnh. Một filename có thể xuất hiện ở nhiều dòng vì có nhiều vùng cờ. Code giữ các annotation và dùng nhóm theo ảnh khi chấm định vị. Validation hiện có một annotation mỗi ảnh; một số tiện ích lựa chọn classifier dùng ánh xạ một nhãn mỗi filename nên cần rà lại nếu đổi sang dataset validation nhiều cờ.

### 3.2. CSV và tọa độ

`xmin,ymin,xmax,ymax` là hai góc, không phải tâm/rộng/cao. Crop lấy `image[ymin:ymax,xmin:xmax]`. Rộng=cột, cao=hàng; OpenCV resize nhận `(width,height)`, trong khi shape mảng là `(height,width,channels)`.

Ví dụ GT Malaysia `[136,136,376,376]` trên ảnh 512 × 512. Crop 240 × 240 chỉ chứa vùng được gán nhãn; ảnh gốc còn bầu trời và cột. Nhãn có thể không ôm sát từng mép vải, vì vậy IoU cần hiểu theo annotation thực tế, không tự sửa nhãn sau khi xem dự đoán để làm số cao hơn.

### 3.3. Tránh rò rỉ dữ liệu

Không fit classifier, StandardScaler hoặc PCA bằng validation/test. Không chọn tham số sau khi xem test rồi gọi chính test đó là kiểm chứng độc lập. Không đưa ảnh người dùng vào fit ting nếu đang dùng ảnh đó để minh họa khả năng ngoài train.

Kiểm tra tên trước `.rf.` giúp nhận diện trùng tên gốc giữa split. Hash ZIP bảo vệ đồng nhất dữ liệu/cache. Hai kiểm tra này không chứng minh đầy đủ không có ảnh cùng cảnh, crop gần trùng hoặc nội dung giống nhau dưới tên khác. Có thể đề xuất kiểm tra theo ảnh/nguồn chụp như hướng phát triển, không ghi là đã làm nếu code chưa làm.

### 3.4. Bộ phát triển và unit test

Một số ảnh Việt Nam ngược sáng, Thái Lan, Myanmar và Việt Nam nền trời được dùng làm các trường hợp hồi quy. Có nhiều biến thể resize/nội suy từ cùng một ảnh. Chúng giúp phát hiện lỗi sau sửa, nhưng không là tập ảnh độc lập ngẫu nhiên để ước lượng accuracy của mọi người dùng.

42/42 phát triển khi chọn classifier,20/20 phát triển trong nhánh chọn localizer,15 ảnh đối chiếu trước/sau tổ chức lại và 36 bài kiểm thử là những đơn vị khác nhau. Chỉ ghi “đạt điều kiện kiểm thử tương ứng”, không đổi tất cả thành “accuracy 100%”.

<a id="report-method"></a>
## 4. Nền tảng phương pháp để giải thích cho giảng viên

### 4.1. Vì sao chọn HOG + HSV?

HOG mô tả các cạnh/hình dạng, HSV mô tả màu sắc. Hai nhóm bổ sung nhau: cùng màu nhưng bố cục/hình dạng khác có thể cần HOG; cờ có biên đơn giản nhưng màu khác cần HSV. Lưới không gian giữ màu nằm ở phần nào của lá cờ, vượt giới hạn histogram toàn ảnh.

Có thể trình bày ưu điểm là mô hình có công thức rõ, dễ kiểm tra số chiều, chạy CPU và phù hợp việc học các phương pháp thị giác truyền thống. Không khẳng định nó tốt hơn CNN trong mọi dữ liệu; muốn kết luận phải có thí nghiệm cùng protocol và điều kiện so sánh công bằng.

### 4.2. HOG và số chiều

Ảnh crop resize 128 × 96, chuyển xám, transform_sqrt, gradient và histogram 9 hướng. HOG fine dùng cell 8 × 8, block 2 × 2 chồng lấn:15 × 11 block × 36 số=5940. HOG coarse cell 20 × 16 có 7 × 5 block × 36=1260. L2-Hys chuẩn hóa block, chặn giá trị lớn rồi chuẩn hóa lại để giảm phụ thuộc tương phản.

Mẫu trình bày: “HOG không gán tên quốc gia; nó chuyển cấu trúc cạnh thành vector. SVM mới học ranh giới giữa các lớp từ vector đó.”

### 4.3. HSV và số chiều

HSV baseline dùng 21 vùng từ các lưới 1,2,4; mỗi vùng 50 số từ H18/S16/V16 nên 1050 chiều. HSV enhanced dùng 178 số mỗi vùng:18+16+16+64+64, tổng 3738. Hue 1D được mask pixel S ≥ 30, V ≥ 32; histogram joint H–S/S–V giúp giữ quan hệ giữa các kênh.

Histogram enhanced chuẩn hóa L1, lấy căn và chia grid. Chia theo grid làm mức 4 × 4 không tăng năng lượng chỉ vì có 16 vùng. Không nói mọi nhóm HSV đều dùng đúng một chuẩn hóa; baseline và enhanced có công thức khác.

### 4.4. Ba con số kích thước dễ nhầm

| Số chiều | Nguồn | Cách giải thích |
| ---: | --- | --- |
|11988|5940+1050+1260+3738| Vector thô một góc nhìn |
|10938|5940+1260+3738| Preprocessor của model đã chọn bỏ HSV baseline |
|23976|2 × 11988| Wrapper nhận hai góc nhìn thô rồi tách cho hai pipeline |
|128|PCA của bộ định vị| Embedding cho verifier và quality |
|1430|1260 HOG+170 HSV| Feature coarse 64 × 48 để chấm nhiều cửa sổ |

Nếu giảng viên hỏi vì sao train tạo ma trận 10938 cột trong khi notebook assert 11988, chỉ ra ColumnTransformer và các slice, không trả lời đó là lỗi làm tròn hoặc do PCA. PCA 128 là một bước khác của localizer.

### 4.5. StandardScaler, Normalizer và trọng số nhóm

StandardScaler chuẩn hóa mỗi cột theo thống kê train. Normalizer chuẩn hóa mỗi hàng mẫu theo độ dài vector. Pipeline nền dùng HOG fine/HOG coarse qua cả hai, HSV enhanced qua Normalizer. Trọng số nhóm HOG là√0,5 cho mỗi nhóm, HSV là 2,0.

Giải thích bằng ví dụ: một cột đặc trưng thường có giá trị lớn không nên lấn át chỉ vì đơn vị; một mẫu có tổng năng lượng lớn cũng cần được xử lý phù hợp. Tuy nhiên “mọi nhóm đều chia tổng giống nhau” là sai với pipeline này.

### 4.6. SVM quốc gia

LinearSVC học điểm tuyến tính theo từng lớp trong không gian đã chuẩn hóa. C điều chỉnh mức phạt sai lệch/margin so với regularization; chọn bằng validation. `class_weight='balanced'` giúp thay trọng số theo tần suất lớp, không bảo đảm recall mọi lớp bằng nhau.

Hai nhánh có cùng thứ tự 11 lớp. Nhánh nền giữ khả năng trên crop thông thường; nhánh bổ sung học các mẫu ánh sáng/phối cảnh. Cấu hình chọn làC = 0,05 cho nhánh bổ sung, gain 0,2 và limit 0,25. Nhánh nền cóC = 0,1.

### 4.7. Hai góc nhìn và gamma

Crop dựng dọc có cao/rộng ≥ 1,5 được chuẩn về cạnh dài 576 trước tách tiền cảnh. GrabCut 5 vòng tìm vùng giữ, gamma 0,7 làm sáng và vùng nền được thay bằng màu trung vị tiền cảnh. Nếu mask không hợp lý, giữ ảnh cũ. Crop thông thường có thể lặp hai góc giống nhau.

Model đổi sang nhánh bổ sung chỉ khi hai vector khác nhau, max điểm gốc<0,25 và max điểm mới tăng ít nhất 0,2. Đây là cổng so sánh điểm, không phải chọn theo nhãn nước hay theo bbox GT. Không có bước trung bình xác suất hai nhánh.

### 4.8. Định vị với proposal và model

Sinh cửa sổ ở nhiều diện tích/tỉ lệ, thêm contour màu và cặp mảng cùng màu, chấm coarse, tránh nhiều box trùng. Sau đó dùng feature 11988, preprocessor/PCA 128, SVM RBF cờ/nền và bộ hồi quy quality. Giữ ứng viên có margin đạt ngưỡng, xếp hạng và sửa biên có xác minh.

Model coarse quality là ExtraTreesRegressor; model quality chi tiết là HistGradientBoostingRegressor. Verifier RBF dùng C = 1, gamma=scale. Đây là các thành phần khác nhau; không gọi tất cả là một SVM Linear hoặc một ExtraTrees.

### 4.9. Đề xuất mở biên và thu gọn

Mở biên khắc phục crop thiếu, nhưng chỉ chấp nhận khung mới sau verifier/quality. Thu gọn khắc phục lấy dư nền đồng nhất, đòi vùng giữ 55–80% diện tích, đồng thuận màu ≥ 90% và ít nhất 2 mép, rồi model kiểm tra lại margin và quality không giảm quá 0,08.

Điều kiện quét Hue áp cho toàn vòng màu, không gán riêng một cờ theo tên. Các tọa độ cố định trong fixture là nhãn đánh giá, không được phương thức detect đọc để trả khung dự đoán.

### 4.10. Nền đã được học trước

Notebook 31 cell hiện tại tiếp tục từ model/cache nền. Phần train bổ sung không fit lại toàn bộ coarse, PCA, RBF verifier và quality. Khi cần diễn giải cách học nền, snapshot trong archive cho biết verifier dùng cửa sổ dương IoU ≥ 0,7 và âm IoU ≤ 0,2, còn các vùng trung gian phục vụ hồi quy chất lượng; hard-negative mining lấy vùng nền model dễ nhầm trên train. Bundle hiện lưu 43842 hàng train.

Khi nói trước lớp, tách “quy trình nền đã có” với “những gì notebook cuối thực hiện”. Không nói 31 cell vừa dựng toàn bộ model từ ảnh ZIP nếu chúng đang nạp các asset và reuse cache.

<a id="report-training"></a>
## 5. Huấn luyện, tăng cường và lựa chọn cấu hình

### 5.1. Tăng cường dữ liệu thực tế

Mỗi 1612 annotation tạo 3 mẫu bổ sung:1 mẫu tiền xử lý foreground/gamma và 2 mẫu xoay/đổi màu/gamma/phối cảnh. Có 4836 mẫu mới, ghép 4836 mẫu nền thành 9672 mẫu. Nhãn trắng/rỗng trong cache cửa sổ không được tự gán một quốc gia.

Script giữ preprocessor đã fit, transform theo batch 256 rồi fit LinearSVC nếu model C chưa có. `mmap_mode='r'` hỗ trợ đọc mảng nền lớn; RAM vẫn cần cho feature bổ sung và ma trận z. RNG tăng cường/SVM bổ sung dùng seed 582, khác seed 42 của GrabCut/model nền.

### 5.2. Vì sao chạy lại có thể rất nhanh?

Cache NPZ và joblib được kiểm tra tồn tại; nếu đã có thì bỏ qua bước tính/fit tương ứng. Đây là reuse hợp lệ khi dữ liệu và công thức giữ đúng, không phải model học xong hàng nghìn mẫu trong vài giây. Khi báo cáo thời gian cần phân biệt lần cold run và lần reuse cache.

### 5.3. Chọn classifier

Có 2 giá trị C,4 giá trị gain và 2 giá trị limit, tổng 16 cấu hình wrapper. Điều kiện chấp nhận: scene accuracy ≥ 72,5%, crop accuracy ≥ 91%, và đúng toàn bộ 42 trường hợp phát triển. Nếu nhiều cấu hình đạt, thứ tự ưu tiên là scene, crop, limit nhỏ hơn, gain lớn hơn theo code.

Được chọn: C = 0,05, gain 0,2, limit 0,25; crop 91,5%, scene tham chiếu 73,5%, phát triển 42/42. Bộ phát triển không dùng fit trọng số nhưng có tham gia chọn cấu hình, nên không còn là tập kiểm chứng độc lập sau lựa chọn.

### 5.4. Chọn ứng viên localizer

Thử coarse_weight 0,5 và 0,6, với verifier nền và mở biên. Ngưỡng: đúng toàn cảnh ≥ 71%, recall IoU50 ≥ 79,5%, và đúng 20/20 phát triển. Chọn weight 0,5. Đây là đường đánh giá ứng viên trong notebook, có phạm vi dùng classifier nền và không bao đủ bước thu gọn nền của app cuối.

### 5.5. Candidate và model đang chạy

Candidate được ghi ở reports/training hoặc reports/localization. Hai model đã chốt của app ở models/. Notebook mặc định không ghi đè hai file đó; --final-test bật benchmark chứ không tự cài weights. Trong demo cell 27, localizer lấy file models nhưng classifier lấy candidate đã chọn ở cell 17; cần hiểu đúng nguồn khi đổi thí nghiệm sau này.

<a id="report-results"></a>
## 6. Đánh giá và cách đọc đúng số liệu

### 6.1. Các đơn vị và công thức

Accuracy crop= số annotation đúng nhãn / tổng annotation. IoU=diện tích giao / diện tích hợp của 2 khung. End-to-end= số ảnh có box đạt IoU ≥ 0,5 **và** đúng quốc gia / tổng ảnh. Precision/recall/F1 được tính theo lớp từ confusion matrix.

Với TP, FP, FN: precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2 TP/(2 TP+FP+FN). Support là số mẫu thật của lớp đó. Macro average cân đều các lớp; weighted average cân theo support. Không tính F1 bằng trung bình cộng precision và recall.

### 6.2. Ma trận nhầm lẫn đọc theo chiều nào?

Trong hình notebook, hàng là nhãn thật, cột là nhãn dự đoán. Ô đường chéo là dự đoán đúng. Tổng hàng cho biết số mẫu thật của lớp; tổng cột cho biết số mẫu bị model gọi thành lớp đó.

Ví dụ Laos có 16 mẫu thật,11 đúng; recall=11/16=68,75%. Với 13 mẫu được dự đoán Laos, precision=11/13 ≈ 84,62%, F1 ≈ 75,86%. Recall thấp hơn precision nghĩa là model bỏ sót một số mẫu Laos nhiều hơn mức đoán sang Laos từ lớp khác; không thể chỉ nhìn accuracy chung để bỏ qua vấn đề này.

### 6.3. Bảng kết quả chính có ghi phạm vi

| Phép đo | Kết quả | Nguồn và diễn giải |
| --- | --- | --- |
| Crop validation theo GT |183/200=91,5%|Classifier đã chọn; không đo định vị|
| Scene tham chiếu validation |147/200=73,5%|Classifier trên khung tham chiếu đã lưu, khung phải có IoU ≥ 0,5|
| Ứng viên định vị notebook |145/200=72,5%|Cache proposal/mở biên và classifier nền|
| MeanIoU ứng viên |0,6971|Trung bình IoU theo báo cáo ứng viên|
| Recall IoU50/75 ứng viên |81%/50%|Khung được chọn đạt từng ngưỡng|
| Proposal recall IoU50 |99%|Có ít nhất một proposal đủ tốt; chưa bảo đảm được chọn|
| Test crop lịch sử |184/202 ≈ 91,09%|Benchmark đã lưu, không vừa đo trong run mặc định|
| Test scene tham chiếu lịch sử |148/201 ≈ 73,63%|Không tự chứng minh đã đánh giá lại mọi sửa biên hiện tại|

Không trình bày một bảng chỉ ghi mỗi tên “accuracy” kèm 73,5% hay 91,5% mà thiếu đơn vị/phạm vi. Không chọn số 99% proposal oracle làm số đại diện mô hình cuối.

### 6.4. Vì sao báo cáo in 0,92 mà tài liệu ghi 91,5%?

classification_report làm tròn hai chữ số thập phân;0,915 có thể in 0,92. Tổng đúng 183/200 là giá trị gốc. Khi đưa lên slide ghi 183/200(91,5%) để giảng viên kiểm được.

### 6.5. IoU ví dụ Malaysia

GT=[136,136,376,376], Pred=[121,185,390,378]. Giao=240 × 191=45840; diện tích GT=57600, pred=51917; hợp=63677. IoU ≈ 0,7199. Khung pred còn thiếu một phần trên nhưng vẫn đạt ngưỡng 0,5. Ví dụ có giá trị giải thích, không được gọi là test accuracy 71,99%.

### 6.6. Phạm vi chưa được chứng minh

Đường định vị ứng dụng có bước thu gọn nền mà số ứng viên 72,5% không chấm đầy đủ; classifier 73,5% dùng khung tham chiếu. Vì vậy giữ riêng những số đã đo, không tự suy ra một accuracy toàn app mới cho 200 ảnh sau khi đổi code biên.

Những ảnh hồi quy đúng, unit test đạt và 15 bbox khớp sau đổi tên hỗ trợ kiểm tra hành vi, công thức, tính toàn vẹn cấu trúc. Chúng không thay thế đánh giá độc lập về mô hình sau phát triển.

<a id="report-figures"></a>
## 7. Những hình nên đưa vào báo cáo

### 7.1. Ảnh gốc và crop theo GT

![Ảnh train có nền và crop theo nhãn thật](reports/figures/01_train_crop.png)

Chú thích gợi ý: “Ảnh có nền và vùng cờ cắt theo bounding box gán nhãn. Crop GT dùng trong chuẩn bị dữ liệu và đánh giá classifier, không phải kết quả định vị.” Khi nói, chỉ ra vùng trời và cột không nằm trọn trong crop.

### 7.2. HOG

![Gradient HOG của crop train](reports/figures/02_hog.png)

Chú thích: “Minh họa gradient HOG fine trên crop đã resize 128 × 96; vector fine có 5940 chiều.” Đây là hình giải thích đặc trưng, không phải bản đồ nhiệt xác suất quốc gia.

### 7.3. Histogram HSV

![Histogram Hue, Saturation và Value](reports/figures/03_hsv.png)

Chú thích: “Histogram toàn crop dùng minh họa H18/S16/V16 bin; pipeline chi tiết dùng thêm các vùng không gian và joint histogram.” Không ghi ảnh này mô tả toàn bộ 3738 chiều theo 50 cột đang vẽ.

### 7.4. Ma trận nhầm lẫn

![Confusion matrix trên 200 cropvalidation](reports/figures/06_validation_confusion.png)

Chú thích: “Ma trận nhầm lẫn trên 200 crop validation theo GT. Hàng: nhãn thật; cột: nhãn dự đoán;183/200 đúng.” Khi trình bày hãy phân tích ít nhất một lớp khó, chẳng hạn Laos, thay vì chỉ đọc accuracy chung.

### 7.5. Bounding box trên ảnh có nền

![Ảnh gốc, khung thật và khung dự đoán, crop dự đoán](reports/figures/07_localization.png)

Chú thích: “Ảnh train Malaysia có nền; box xanh là GT, đỏ là dự đoán; crop phải được lấy từ box dự đoán. Model trả Malaysia, IoU ≈ 0,72.” Không chỉ dùng ảnh đã cắt sát cờ để minh họa khả năng định vị, vì khi đó bbox gần như trùng toàn ảnh và không giải thích được loại nền.

<a id="report-outline"></a>
## 8. Dàn ý báo cáo đầy đủ

### Chương 1. Giới thiệu

Nêu bài toán, động cơ và mục tiêu cụ thể: phân loại 11 lớp, định vị một cờ trong ảnh có nền, so sánh đúng các phép đo. Nêu phạm vi: một box mỗi ảnh, không mAP, không khẳng định nhận mọi quốc gia hay mọi vật lạ.

### Chương 2. Cơ sở lý thuyết

Giải thích ảnh số, RGB/BGR/HSV, gradient, HOG, histogram không gian, normalization, Linear SVM, RBF, PCA và IoU. Mỗi khái niệm kèm vai trò trong pipeline. Không chép 10 trang lý thuyết mà không nối đến file/hàm đang dùng.

### Chương 3. Dữ liệu và protocol

Trình bày nơi đặt data set, cấu trúc CSV, bảng ảnh/annotation, danh sách lớp, split và kiểm tra trùng tên gốc. Nêu rõ mẫu tăng cường chỉ từ train, validation chọn cấu hình, bộ phát triển tham gia chọn/test hồi quy và test đã được xem trong các lần trước.

### Chương 4. Phương pháp đề xuất/triển khai

Vẽ sơ đồ luồng, giải thích vector các chiều, preprocessor, trọng số nhóm, tăng cường, SVM hai nhánh, proposal/PCA/verifier, mở biên/thu gọn. Đưa đúng tham số từ config/metadata thay vì đoán thường dùng.

### Chương 5. Thực nghiệm

Mô tả môi trường, đầu vào nền cần có, các grid search, ngưỡng chấp nhận, cách reuse cache và điều kiện benchmark. Nếu đo thời gian, phân biệt cold run/cache warm và cùng phần cứng. Không ghi“training from scratch”cho một lần reuse joblib.

### Chương 6. Kết quả và phân tích

Bảng crop/scene tham chiếu/ứng viên định vị tách riêng, confusion matrix, các lớp khó, ví dụ khung đúng/chưa sát, lỗi ảnh nhỏ/biến dạng/nền giống màu. Hạn chế phải liên hệ kết quả thật, không chỉ viết câu chung chung.

### Chương 7. Ứng dụng minh họa

Giới thiệu hai chế độ nhập, cách xem crop, điểm SVM/Loc và thông tin cờ; giải thích không phát hiện cờ và bất đồng crop/toàn ảnh. Nếu demo ResNet, ghi rõ là nhánh khác, không dùng số HOG gắn cho mạng.

### Chương 8. Kết luận và hướng phát triển

Tổng hợp các thành phần đã làm, những phép đo đã có, những điều chưa được chứng minh. Đề xuất đánh giá độc lập, thử nghiệm bỏ từng thành phần, cache có ngữ cảnh mã và dữ liệu, multidetection/unknown class nếu cần.

### Phụ lục

Liên kết code/hàm, tham số, bảng thống kê, phạm vi unit test, các lệnh chạy và tài nguyên không nằm trong Git. Không cần dán mọi dòng C S S giao diện vào phần phương pháp chính; source đầy đủ đã có trong tài liệu giải thích code.

<a id="report-writing"></a>
## 9. Đoạn văn mẫu để chỉnh và đưa vào báo cáo

### 9.1. Tóm tắt đề tài

> Đề tài xây dựng hệ thống nhận diện 11 quốc kỳ bằng phương pháp học máy truyền thống. Ảnh được mô tả bởi đặc trưng HOG nhiều tỉ lệ và histogram HSV theo lưới, sau đó phân loại bằng SVM. Với ảnh có nền, hệ thống tạo và đánh giá các vùng ứng viên trước khi phân loại quốc gia. Nhánh bổ sung ánh sáng/phối cảnh hỗ trợ một số trường hợp crop dựng dọc và bóng tối. Thực nghiệm trên 200 cropvalidation theo nhãn thật đạt 183 mẫu đúng, tương đương 91,5%. Kết quả trên khung tham chiếu và đánh giá ứng viên định vị được báo cáo riêng để tránh đồng nhất chất lượng phân loại với chất lượng toàn cảnh.

### 9.2. Mô tả feature

> Mỗi crop được resize về 128 × 96 và trích vector 11988 chiều gồm HOG fine 5940, HSV baseline 1050, HOG coarse 1260 và HSV enhanced 3738. Pipeline đã chọn sử dụng hai nhóm HOG và HSV enhanced, cho 10938 chiều sau lựa chọn và chuẩn hóa nhóm. Đối với classifier hai góc nhìn, hai vector thô được ghép thành 23976 chiều rồi tách cho pipeline nền và pipeline bổ sung. Cơ chế này khác việc đưa toàn bộ 23976 chiều vào một SVM đơn không phân nhánh.

### 9.3. Mô tả train

> Quy trình huấn luyện nhánh bổ sung dùng 1612 annotation train và các feature train nền đã có. Mỗi annotation tạo ba mẫu bổ sung qua xử lý ánh sáng hoặc biến đổi xoay/phối cảnh, tổng 4836 mẫu mới. Kết hợp với 4836 mẫu nền tạo 9672 mẫu đặc trưng. Bộ biến đổi nền được giữ cố định, còn LinearSVC được học và chọn qua các cấu hình C cùng điều kiện chuyển nhánh theo điểm SVM. Validation, test và ảnh người dùng không được đưa vào bước fit này.

### 9.4. Mô tả localizer

> Bộ định vị tạo vùng giả thuyết từ cửa sổ đa tỉ lệ, contour màu và các cặp mảng cùng màu. Sau sàng lọc thô, từng vùng được mô tả bằng HOG/HSV và biến đổi PCA trước khi được SVM cờ/nền chấp nhận. Các ứng viên đạt ngưỡng được xếp hạng; khung có thể được đề xuất mở rộng hoặc thu gọn nhưng phải được bộ chấm đã học kiểm tra lại. Phương thức suy luận chỉ nhận ảnh, không nhận bounding box thật hay nhãn quốc gia.

### 9.5. Mô tả kết quả có phạm vi

> Classifier đạt 91,5% trên crop validation theo GT. Khi chấm classifier trên các khung validation tham chiếu được cố định trong quy trình lựa chọn,147/200 ảnh thỏa cả nhãn đúng và IoU ≥ 0,5. Các con số này đo các đầu vào khác nhau. Báo cáo ứng viên định vị trong notebook sử dụng classifier nền và không bao phủ toàn bộ bước thu gọn nền của ứng dụng đang cài; do đó không được diễn giải nó thành benchmark mới cho mọi thay đổi xử lý biên.

### 9.6. Kết luận trung thực

> Hệ thống minh họa được quy trình từ tạo đặc trưng đến lựa chọn vùng và phân loại quốc kỳ, đồng thời cho phép quan sát crop và điểm số trong ứng dụng. Các khó khăn còn lại gồm nền tương tự màu cờ, cờ nhỏ/biến dạng, ảnh ngoài phân phối và việc chỉ trả một khung. Cần thêm benchmark độc lập cho toàn bộ pipeline cuối và thí nghiệm loại bỏ thành phần trước khi kết luận mức đóng góp của từng cải tiến.

Các đoạn mẫu cần được chỉnh theo công việc thực sự của người nộp, yêu cầu môn học và hình/bảng chọn đưa vào. Không tự nhận những thí nghiệm hoặc so sánh chưa thực hiện.

<a id="report-talk"></a>
## 10. Kịch bản trình bày và demo

### 10.1. Gợi ý 10 slide

| Slide | Nội dung | Câu hỏi cần trả lời |
| --- | --- | --- |
|1|Tên bài, mục tiêu|Hệ thống làm việc gì?|
|2|Dữ liệu, split|Ảnh và annotation khác nhau ra sao?|
|3|Sơ đồ pipeline|Ảnh có nền đến nhãn quốc gia thế nào?|
|4|HOG+HSV|Vì sao kết hợp hình dạng/màu?|
|5|SVM và hai góc nhìn|Nhánh mới được dùng khi nào?|
|6|Định vị|Ứng viên được sinh và lọc ra sao?|
|7|Protocol|Train/validation/test được dùng đúng chỗ nào?|
|8|Kết quả|91,5%,73,5% đo cái gì?|
|9|Demo/lỗi|Khung và crop thực tế có gì cần kiểm tra?|
|10|Hạn chế/kết luận|Điều gì đã làm và chưa chứng minh?|

### 10.2. Phân bổ khoảng 10 phút

Dành 1 phút cho mục tiêu/dữ liệu,2 phút cho feature và classifier,2 phút cho định vị,2 phút cho protocol/kết quả,2 phút cho demo/phân tích lỗi và 1 phút kết luận. Các tham số chi tiết để ở slide phụ lục; phần chính kể luồng dữ liệu và chỉ ra ảnh/kết quả.

### 10.3. Lời nói mẫu khi giới thiệu

“Bài của em có hai trường hợp đầu vào. Nếu ảnh đã cắt sát lá cờ thì em phân loại trực tiếp bằng SVM trên đặc trưng HOG và HSV. Nếu ảnh còn nền, em tìm vùng cờ trước rồi mới phân loại. Vì vậy em báo cáo riêng độ chính xác trên crop và kết quả vừa đúng khung vừa đúng quốc gia. Phần minh họa sẽ cho xem cả vùng cắt thực tế để không chỉ nhìn một nhãn dự đoán.”

### 10.4. Khi chỉ vào HOG/HSV

“HOG giữ cấu trúc cạnh, còn HSV giữ màu. Em dùng histogram theo nhiều vùng vì cùng lượng màu nhưng vị trí khác nhau có thể là các cờ khác nhau. Vector thô có 11988 chiều, nhưng bộ biến đổi của model đã chọn bỏ nhóm HSV baseline nên SVM nhận 10938 chiều. Classifier cuối ghép hai góc nhìn thô, sau đó wrapper tách cho hai pipeline.”

### 10.5. Khi chỉ vào hình bounding box

“Ảnh này có nền trời và cột. Model chỉ nhận ảnh gốc, sau đó trả khung đỏ. Khung xanh là annotation chỉ được đọc để đối chiếu sau suy luận. Phần bên phải là crop theo khung đỏ, cũng là dữ liệu classifier dùng. Ví dụ này nhận Malaysia và IoU khoảng 0,72, nhưng khung vẫn thiếu một phần trên nên chưa hoàn hảo. Đây là ảnh train minh họa, không phải test độc lập.”

### 10.6. Khi đọc bảng kết quả

“183/200 là kết quả phân loại trên crop validation theo GT. 147/200 là classifier trên các khung validation tham chiếu thỏa IoU ≥ 0,5. Hai số không mâu thuẫn vì một số ảnh bị lỗi định vị hoặc crop khác GT. Em chưa dùng số này để khẳng định toàn bộ xử lý biên hiện tại đã được đo lại trên mọi ảnh.”

### 10.7. Demo theo một trình tự có thể giải thích

1. Mở notebook và chỉ ra 5 hình đã lưu, đặc biệt crop GT và crop dự đoán khác nhau.
2. Chạy app, chọn HOG và chế độ ảnh có nền, dùng một ảnh có lá cờ nhỏ hơn toàn ảnh.
3. Xem khung, crop, nhãn và điểm SVM. Nếu khung chưa đẹp, phân tích phần bị thiếu/dư thay vì chỉ đọc nhãn.
4. Chọn ảnh đã cắt sát cờ và chế độ trực tiếp, giải thích vì sao bỏ định vị.
5. Nếu cho ảnh không phải cờ, vào bối cảnh mode phù hợp; không tuyên bố mọi chế độ đều có unknown class.
6. Nếu đối chiếu ResNet, nói IoU giữa hai bbox khác IoU với GT và không tự là accuracy.

### 10.8. Nếu demo thất bại

Giữ output lỗi để đọc. Kiểm tra model có nạp được, loại ảnh đầu vào, crop và đặc trưng hợp lệ. Không sửa nhãn GT, tên ảnh hay hardcode quốc gia ngay trước lớp để biến case đó thành đúng. Có thể dùng notebook đã lưu để giải thích pipeline và ghi rõ hạn chế của case đang demo.

<a id="report-questions"></a>
## 11. Câu hỏi phản biện thường gặp

### 11.1. Vì sao không chỉ dùng HSV?

HSV toàn ảnh dễ nhầm cờ cùng nhóm màu và nhạy với nền. Spatial HSV giữ vị trí tương đối nhưng vẫn không mô tả đủ biểu tượng/cạnh. HOG bổ sung hình dạng. Muốn định lượng đóng góp riêng HOG/HSV cần ablation cùng protocol; không nói rằng đã chứng minh mỗi thành phần tăng X% khi chưa đo bỏ từng nhóm.

### 11.2. Vì sao không chỉ dùng HOG?

Một số cờ có cấu trúc dải tương tự nhưng màu khác. HOG xám không giữ đủ màu, nên HSV giúp phân biệt. Đây là lý do thiết kế, khác với kết luận định lượng về ablation chưa làm.

### 11.3. 9 hướng HOG là 9 loại cạnh không?

Không. Đó là 9 bin hướng gradient trong miền unsigned. Một ảnh có thể có gradient ở tất cả bin; SVM nhận mảng các tần số/hướng đã chuẩn hóa theo block.

### 11.4. Block 2 × 2 có chồng lấn không?

Có. Block dịch theo một cell trong cách trích đang dùng, nên fine có 15 × 11 block chứ không phải 8 × 6 block rời. Chính điều này giải thích số 5940.

### 11.5. 50 HSV trong hình có phải toàn bộ feature màu không?

Không. 50 là histogram toàn crop minh họa. Vector chung có HSV baseline 1050 và HSV enhanced 3738; preprocessor classifier chọn nhóm enhanced. Phải đọc layout và slice của model.

### 11.6. Vì sao Hue cần mask?

Pixel gần xám hoặc tối có Hue thiếu tin cậy. MaskS ≥ 30, V ≥ 32 chỉ áp cho histogram Hue 1D của enhanced HSV. S, V và joint vẫn giữ thông tin về vùng sáng/tối/trắng; không xóa toàn bộ màu trắng khỏi feature.

### 11.7. Vì sao chuẩn hóa histogram?

Để giảm sự khác biệt do số pixel/kích thước vùng và thay đổi thang đo. L1 cho histogram theo tỉ lệ, căn giảm ưu thế của bin cao và chia grid cân năng lượng mức lưới. StandardScaler/Normalizer của pipeline là các bước khác, có đơn vị chuẩn hóa khác.

### 11.8. Càng nhiều chiều càng tốt phải không?

Không. Nhiều chiều có thể dư thừa, tốn bộ nhớ và quá khớp. Pipeline đã chọn không dùng 1050 chiều HSV baseline; localizer dùng PCA 128. Chỉ số chiều không đủ kết luận chất lượng.

### 11.9. C của SVM càng lớn càng đúng không?

Không. C điều chỉnh penalty so với regularization; C cao có thể fit train mạnh hơn nhưng không bảo đảm validation cao. Thí nghiệm nhánh bổ sung chọn C = 0,05 trong các tùy chọn đã xét, không phải tuyên bố đó là tối ưu toàn cục.

### 11.10. Vì sao LinearSVC cho phân loại nhưng RBF cho cờ/nền?

Đó là cấu hình đã lưu và được thử nghiệm trong pipeline: classifier dùng biểu diễn nhiều chiều, verifier dùng embedding 128 và RBF. Có thể giải thích trade-offtốcđộ/độ phi tuyến, nhưng không khẳng định RBF luôn thắng Linear trên mọi bài toán.

### 11.11. 128 PCA là 128 lớp?

Không. Đó là 128 trục thành phần chính học từ đặc trưng train. Số lớp quốc gia là 11; verifier cho cờ/nền nữa có bài toán khác. PCA không nhận tên quốc gia để tạo một trục cho mỗi lớp.

### 11.12. Điểm quality là IoU thật không?

Không. Đó là hồi quy chất lượng khung, được clip về[0,1]. IoU thật cần GT. Số 0,8 quality có thể khác kết quả IoU sau khi đối chiếu annotation.

### 11.13. Cờ/nền được học như thế nào?

Quy trình nền trong archive gán vùng IoU ≥ 0,7 là dương, ≤ 0,2 là âm cho verifier.Các vùng trung gian có thể được dùng học hồi quy chất lượng. Hard negatives là vùng nền model dễ chấm nhầm lấy trên train. Notebook cuối nạp model nền, không fit lại tất cả trong 31 cell.

### 11.14. Tạo ứng viên theo màu có hardcode quốc gia không?

Các mask quét Hue và hình học tạo box, chưa trả tên lớp. Ứng viên phải qua verifier/ranking. Quyết định quốc gia đến từ classifier. Không có điều kiện trên đường detect“tên ảnh Vietnam thì trả Vietnam”.

### 11.15. Box đỏ trong hình có lấy từ GT không?

Không. cell 27 gọi detect với ảnh gốc, rồi crop/phân loại, sau mới lấy GT tính IoU và vẽ xanh. Hình crop ở phần chuẩn bị lại dùng GT vì mục tiêu khác; phải giải thích đúng hai hình.

### 11.16. Vì sao ảnh minh họa được lấy từ train?

Để trình bày luồng và chọn ảnh có nền rõ bằng hình học. Nó không dùng ước lượng khả năng tổng quát hóa. Nêu rõ train minh họa trong caption; muốn tuyên bố chất lượng phải dựa bộ đánh giá phù hợp.

### 11.17. Vì sao 9672 mẫu khác 1607 ảnh train?

Một ảnh có thể có nhiều annotation, mỗi annotation có tăng cường và nền feature đã có.Train nhánh bổ sung dùng 4836 mẫu nền+4836 mẫu mới. Mẫu có quan hệ nguồn gốc, nên không gọi 9672 là ảnh độc lập.

### 11.18. Gamma 0,7 giúp ảnh nào cũng tốt hơn?

Không. Chỉ áp đường dựng dọc khi đủ điều kiện, mask phải hợp lệ và classifier chỉ đổi nhánh khi đạt gate. Biến đổi sáng có thể làm mất thông tin hoặc sai lệch màu trong trường hợp khác.

### 11.19. Gate hai góc nhìn kiểm tra cái gì?

Hai nửa feature phải khác nhau, max điểm gốc<0,25 và max điểm mới tăng ≥ 0,2. Đây là max score, cần phân biệt với margin_gap top 1 trừ top 2 được hiển thị trên UI. Đạt gate thì lấy nguyên vector điểm nhánh mới.

### 11.20. Đã chạy fit trong lần Run All này hay chỉ đọc cache?

Xem log FIT và file đã tồn tại.Script bỏ qua fit nếu model C đã có, bỏ qua tạo mẫu NPZ nếu cache có. Một lần chạy lại vẫn có output thật của validation/demo dù không học lại trọng số.

### 11.21. Accuracy 91,5% và 73,5% có mâu thuẫn?

Không. 91,5% nhận crop GT,73,5% kết hợp khung tham chiếu đạt hiện diện và nhãn đúng. Đầu vào và tiêu chí khác nhau. Đừng gọi 91,5% là accuracy định vị.

### 11.22. Proposal recall 99% có thể đưa lên slide chính không?

Có thể ghi nhưng phải nói rõ là khả năng tập proposal chứa một box đủ tốt.Cách chọn box tốt nhất và phân loại còn có thể sai. Nên đặt bên recall box được chọn và end-to-end để thấy khoảng cách giữa tạo box và quyết định cuối.

### 11.23. Test 73,63% có vừa chạy lại không?

Chạy mặc định không. Đó là report đã lưu trên khung tham chiếu; chỉ chủ động bật test mới chấm theo quy trình khóa. Test đã từng được xem trước đó nên không gọi là holdout mới chưa bao giờ được dùng.

### 11.24.36/36 test đạt nghĩa model đúng 100%?

Không. Unit/acceptance test kiểm tra công thức, đường nạp mô hình, UI, cache data set và trường hợp hồi quy. Chúng không lấy mẫu độc lập từ mọi ảnh người dùng. 15 ảnh khớp sau thay đổi cấu trúc cũng chỉ chứng minh hành vi trên những ảnh đó được giữ.

### 11.25. Điểm SVM hoặc softmax 90% có là accuracy 90%?

Không. Accuracy tính từ nhiều dự đoán có GT; SVM margin là điểm quyết định; softmax chỉ quy đổi tương đối trong 11 lớp. Mô hình chưa hiệu chuẩn xác suất đúng cho mọi ảnh ngoài phân phối.

### 11.26. Tại sao app không trả một quốc gia khi ảnh không có cờ?

Trong mode scene, verifier có thể không chấp nhận box nào; app dừng và để bảng nhãn rỗng. Nhưng mode crop bỏ verifier, nên vẫn có thể chọn một quốc gia cho ảnh lạ. Cần nói rõ điều kiện mô hình.

### 11.27. Nếu ResNet và HOG cùng nhãn thì chắc đúng?

Không. Hai model có thể cùng sai. IoU giữa hai khung cũng chỉ là đồng thuận, không phải chất lượng với GT. Đánh giá chính xác vẫn cần annotation và protocol phù hợp.

### 11.28. Có thể đưa mọi weights lên GitHub để clone chạy ngay?

Bản hiện tại đã ignore weights/cache vì dung lượng, tách model cài đặt và tài nguyên train. Clone đọc kết quả notebook được nhưng muốn chạy cần cung cấp riêng files đầu vào. Không tuyên bố chỉ clone và bấm Run All là train được chưa kiểm tra.

### 11.29. Đổi tên data set ZIP tại sao Hash không đổi?

Đổi tên file không đổi bytes nội dung nên SHA-256 có thể giữ nguyên.Nén lại cùng ảnh thì bytes container thường khác nên hash có thể đổi. Hàm hiện tại so ZIP nguyên bytes, không tự xác thực tương đương từng ảnh.

### 11.30. Đổi code feature mà vẫn giữ cache cũ có sao?

Có thể sai âm thầm. Cache file name không băm mọi công thức; validate_inputs chủ yếu khóa data set/assets nền. Cần cache mới hoặc cơ chế khóa theo mã và tham số, đối chiếu feature/chất lượng sau thay đổi, không chỉ bỏ assert.

### 11.31. Có nhận được nhiều cờ trong một ảnh?

Hệ thống trả một box tốt nhất. Có thể chấm khớp với một GT trong nhiều annotation, nhưng không tìm đủ tất cả cờ. Muốn multidetection cần thiết kế đầu ra và đánh giá khác.

### 11.32. Đề tài có điểm cải tiến gì để trình bày?

Có thể trình bày việc ghép HOG/HSV theo nhiều mức, nhánh train ánh sáng/phối cảnh, chọn view bằng điểm, ghép mảng màu và kiểm tra biên, đồng thời cho xem crop thực tế. Chỉ nói là các thành phần triển khai/cải thiện cụ thể; không gán mức đóng góp định lượng cho từng bước khi chưa có ablation.

### 11.33. Nếu cần chứng minh toàn bộ model cuối tốt hơn thì làm gì?

Cố định data set đánh giá độc lập, chạy lại từng ảnh qua đúng cặp model và mọi bước định vị của app, tính theo GT, ghi cấu hình/source hash và phân tích lỗi. Lập thí nghiệm bỏ từng thành phần để đo đóng góp. Không lấy report khung tham chiếu cũ để thay thế bước đó.

### 11.34. Phương pháp có resize ảnh không, và resize ở đâu?

Có bốn vị trí cần phân biệt. Khi trích đặc trưng chi tiết, crop được resize cố định về **128 × 96**, nên có thể thay đổi tỉ lệ hình gốc. Khi chấm các cửa sổ thô, từng crop về **64 × 48**. Khi sinh proposal, toàn ảnh chỉ được thu nhỏ nếu cạnh dài vượt **480**, giữ tỉ lệ và ghi hệ số đổi tọa độ. Với crop dựng dọc thỏa điều kiện, đường hai góc nhìn chuẩn hóa cạnh dài **576** trước GrabCut/gamma, có thể phóng crop nhỏ lên.

Bounding box cuối được đổi về tọa độ ảnh gốc; không vẽ khung 128 × 96 lên ảnh người dùng. Resize giúp thống nhất số chiều feature và giảm chi phí, nhưng không tạo lại chi tiết đã mất trong ảnh quá nhỏ. Mỗi kích thước có vai trò riêng, không nói mọi bước đều resize toàn ảnh về 128 × 96.

<a id="report-reproduce"></a>
## 12. Tái lập trên máy, Kaggle và GitHub

### 12.1. Trên máy hiện tại

Từ thư mục app:

```powershell
python -m pip install -r requirements-training.txt
$env:FLAG_DATASET = 'D:\CS231\test.v1i.tensorflow.zip'
jupyter notebook hog_hsv_svm/flag_recognition.ipynb
python -m unittest discover -s tests -v
python scripts/verify_release.py
python app.py
```

Lệnh verify_release đối chiếu mốc thực tế đã ghi, không dùng--record khi đang muốn phát hiện sai lệch. Runner--from-code-cell không khôi phục toàn bộ namespace cũ, nên chạy từ đầu để biến phụ thuộc được chuẩn bị; cache giúp giảm bước tính toán lặp.

### 12.2. Những tài nguyên không được quên

Hai weights chốt phục vụ app. Train/eval còn cần baseline_classifier, baseline_localizer, box_quality, train_X, train_country, các report tham chiếu và fixture. Dữ liệu ZIP đơn độc không thay thế model nền/PCA/quality đã học. Tài liệu nộp bài phải nói rõ điều kiện này.

### 12.3. Trên Kaggle

Đường data set được cung cấp là`/kaggle/input/datasets/nguy3n12/asean-nation-flag`. Code hiện tại dùng ZipFile và is_file, nên FLAG_DATA SET cần trỏ đúng ZIP thật trong input, nếu có.Chỉ đường dẫn thư mục không đủ. Cần đưa mã project và các tài nguyên nền vào môi trường, chọn thư mục có quyền ghi để tạo reports/cache và cài thư viện phù hợp.

Không ghi“notebook Kaggle độc lập chỉ cần AddInput ảnh”khi quy trình vẫn nạp joblib và feature cache từ ngoài. Nếu muốn thiết kế bản train from scratch chỉ data set, đó là công việc bổ sung, chưa tự được hoàn thành bằng việc đổi đường dẫn.

### 12.4. Khi nộp GitHub

Dùng Git để.gitignore được tôn trọng. Kiểm tra notebook có execution count và 5 PNG; M D trỏ đúng reports/figures; README liệt kê đầu vào. Không kéo đẩy toàn bộ cache nguyên gia byte bằng web upload rồi chờ.gitignore loại hộ.

GitHub có thể dùng để đọc source và output; khả năng clone chạy lại phải kèm weights/assets cụ thể. Kho archive/previous_project là thư mục lưu trữ cục bộ không đưa lê nGit, còn archive/training_sources.zip là snapshot mã nền được liệt kê để phục vụ phục dựng.

<a id="report-limits"></a>
## 13. Hạn chế, hướng phát triển và những điều cần nói thật

### 13.1. Hạn chế của mô hình

Ảnh cờ rất nhỏ có mất chi tiết khi resize, biến dạng mạnh làm HOG thay đổi, bóng tối và thời tiết làm HSV khác, hình nền cùng màu gây box dư. Các quy tắc hình học chỉ bao một số dạng cờ, không mô tả mọi cấu trúc vải ngoài thực tế. Classifier chỉ có 11 lớp, không unknown class hoàn chỉnh.

### 13.2. Hạn chế của đánh giá hiện tại

Validation và bộ phát triển được dùng chọn cấu hình; test đã từng được dùng ở lần trước; report scene có khung tham chiếu; nhánh ứng viên khác mọi bước thu gọn app. Chưa có tập ảnh độc lập mới chứng minh toàn bộ pipeline cuối. Không lấy unit test hoặc minh họa train để lấp chỗ trống đánh giá này.

### 13.3. Các thí nghiệm phát triển phù hợp

- Giữ protocol, so HOG riêng, HSV riêng, ghép; đo thực sự ablation.
- Bỏ/bật view chuẩn hóa, gates và augmentation để đo mức đóng góp.
- Bỏ/bật ghép màu, mở biên, compact boundary trên cùng bộ ảnh và classifier.
- Đánh giá cặp model chốt trên toàn bộ ảnh validation/test theo đường app thật.
- Thêm tập holdout mới, có phân nhóm nguồn cảnh để giảm near-dup li ca te.
- Hiệu chuẩn điểm/từ chối ảnh ngoài lớp, nếu mục tiêu sản phẩm cần.
- Thiết kế cache keys bao gồm data set, mã và cấu hình; ghi môi trường, thời gian và RAM.
- Nếu phát hiện nhiều cờ, đổi vấn đề đầu ra và dùng protocol phù hợp, sau đó mới so sánh.

Đây là **hướng phát triển**, không phải danh sách các việc đã thực hiện. Trên slide phải tách rõ hai phần.

<a id="report-checklist"></a>
## 14. Bảng kiểm trước khi nộp và bảo vệ

| Kiểm tra | Dấu hiệu đạt |
| --- | --- |
| Tên bài/model nhất quán | Notebook chính và hai model tên trung tính, không bắt nhớ lịch sử |
| Dữ liệu chính xác | Bảng ảnh và annotation không bị gộp lẫn |
| Feature đúng chiều | Tự tính được 5940/1260/1050/3738/10938/23976 |
| Nguồn fit rõ | Chỉ train fit, validation chọn, test benchmark đã khóa |
| Số liệu có phạm vi | Mọi hàng ghi rõ crop/scene tham chiếu/ứng viên/test lịch sử |
| Hình minh họa đúng | Ảnh có nền và crop dự đoán được chú thích, GT sau detect |
| Không phóng đại test |36 test và 15 ảnh đối chiếu không gọi accuracy 100% |
| Chữ/ảnh đọc được | UTF-8, PNG mới, tiêu đề không bị cắt |
| Model ứng dụng được chốt | Load đúng models/, không nhầm candidate |
| Tái lập có điều kiện | README liệt kê ZIP, weights, cache/assets nền |
| Có phân tích lỗi | Chỉ ra 1–2 trường hợp sai và nguyên nhân khả dĩ |
| Biết giới hạn | Một box mỗi ảnh,11 lớp, chưa đánh giá độc lập mới toàn pipeline |

Trước giờ trình bày, mở file từ đĩa để chắc đang xem bản đã lưu output. Ghi lại đường dẫn project/môi trường và chuẩn bị ảnh demo, hạn chế chạy lại toàn bộ train không cần thiết ngay trước lớp.

<a id="report-evidence"></a>
## 15. Bằng chứng và tham số đọc trực tiếp từ dự án

Các bảng/khối JSON dưới được lấy từ các file báo cáo hiện có khi dựng tài liệu. Chúng thể hiện số liệu đã lưu, không có nghĩa việc viết tài liệu đã chạy lại huấn luyện hoặc benchmark test. Đọc kèm phạm vi ở mục 6.

### [hog_hsv_svm/feature_config.json](hog_hsv_svm/feature_config.json)

```json
{
  "schema": "hog_hsv_multiscale_joint_hist",
  "image_size": [
    128,
    96
  ],
  "hog_config": {
    "orientations": 9,
    "pixels_per_cell": [
      8,
      8
    ],
    "cells_per_block": [
      2,
      2
    ],
    "block_norm": "L2-Hys",
    "transform_sqrt": true
  },
  "hog_coarse_config": {
    "orientations": 9,
    "pixels_per_cell": [
      16,
      16
    ],
    "cells_per_block": [
      2,
      2
    ],
    "block_norm": "L2-Hys",
    "transform_sqrt": true
  },
  "hsv_bins": [
    18,
    16,
    16
  ],
  "hsv_grids": [
    1,
    2,
    4
  ],
  "joint_bins": [
    8,
    8
  ],
  "hue_min_s": 30,
  "hue_min_v": 32,
  "enhanced_histogram": "L1_then_sqrt_each_histogram_then_divide_by_grid",
  "layout": {
    "hog_fine": [
      0,
      5940
    ],
    "hsv_baseline": [
      5940,
      6990
    ],
    "hog_coarse": [
      6990,
      8250
    ],
    "hsv_enhanced": [
      8250,
      11988
    ]
  }
}
```

### [reports/training/provenance.json](reports/training/provenance.json)

```json
{
  "train_annotations": 1612,
  "original_train_samples": 4836,
  "added_train_samples": 4836,
  "total_samples": 9672,
  "user_images_used_for_fitting": false,
  "validation_used_for_fitting": false,
  "test_used_for_fitting": false,
  "dataset_sha256": "02f0aa1c4e1a9a491b671e938aa1888ac0b38c63ef61c25b76bf2d17bccc0b86",
  "seed": 582
}
```

### [reports/training/selected.json](reports/training/selected.json)

```json
{
  "directory": "reports\\training",
  "selected": {
    "name": "country_C0.05_gain0.2_limit0.25",
    "trained_model": "country_C0.05.joblib",
    "min_gain": 0.2,
    "max_base_margin": 0.25,
    "scene_accuracy": 0.735,
    "crop_accuracy": 0.915,
    "regression_correct": 42,
    "regression_total": 42,
    "regression_failures": []
  }
}
```

### [reports/model_manifest.json](reports/model_manifest.json)

```json
{
  "name": "Nhận diện quốc kỳ ASEAN bằng HOG, HSV và SVM",
  "models": {
    "models/flag_classifier.joblib": "32cd1b0d283548d0828f6551d2cf984147ce8d640b9f58e6a42d5d9079403742",
    "models/flag_localizer.joblib": "ea6e9fd44c8bc3d12d9368c43f65c920131bf15277469684b30bc4e0062f7cce"
  },
  "training_assets": {
    "training_assets/baseline_classifier.joblib": "1ac18a760d577c1531388e7b79596d5457d3b512d6a4dc177b708b19194dde1b",
    "training_assets/baseline_localizer.joblib": "5cfbda15110a7b753f1201a999920bee5d58b4a6dfa235c1714384a7a03eb5c3",
    "training_assets/box_quality.joblib": "a1b428bd984717ad6122344db08071f3915418ef2aaaf1d63af3dada9fdfa0a9"
  },
  "estimator_parameters_changed": false
}
```

### Summary ứng viên định vị

```json
{
  "images": 200,
  "mean_iou": 0.6970672606676817,
  "recall_iou50": 0.81,
  "recall_iou75": 0.5,
  "end_to_end_accuracy": 0.725,
  "proposal_recall_iou50": 0.99
}
```

Các file khác cần đối chiếu: [selection classifier](reports/training/selection.json), [benchmark đã lưu](reports/training/test_results.json), [validation định vị](reports/localization/validation_results.json), [khóa benchmark](reports/training/selection_lock.json), [baseline cache provenance](reports/baseline/cache_provenance.json).
