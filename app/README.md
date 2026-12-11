# Nhận diện quốc kỳ ASEAN bằng HOG, HSV và SVM

Hệ thống nhận diện 11 quốc kỳ bằng học máy truyền thống. Với ảnh có nền, hệ thống tìm một vùng lá cờ rồi phân loại quốc gia; với ảnh đã cắt sát cờ, hệ thống phân loại trực tiếp.

## Bản hoàn thiện có những gì?

- Đặc trưng HOG nhiều tỉ lệ và histogram HSV theo lưới, mô tả hình dạng, màu sắc và bố cục lá cờ.
- Linear SVM phân loại 11 quốc gia, bổ sung nhánh học ánh sáng, phối cảnh và góc xoay từ train.
- Bộ định vị tạo ứng viên màu/hình học, lọc cờ/nền bằng PCA + SVM, xếp hạng và kiểm tra biên.
- Chuẩn hóa ảnh cờ dựng dọc trước khi tính nhánh đặc trưng bổ sung.
- Báo cáo precision/recall/F1, ma trận nhầm lẫn validation, IoU và minh họa bounding box trên ảnh có nền.
- Ứng dụng Gradio hiển thị khung dự đoán, vùng cắt, quốc gia và thông tin lá cờ. Nhánh ResNet-18 có sẵn vẫn được giữ trong ứng dụng.

## Notebook và kết quả

Mở [flag_recognition.ipynb](hog_hsv_svm/flag_recognition.ipynb). Notebook gồm 8 phần, có output và hình đã lưu; phần chuẩn bị dữ liệu chỉ có 3 cell code. Các hàm tối ưu nằm trong file Python dùng chung, không còn cell ghép/nạp module đặc biệt.

Phân loại crop validation: **183/200 = 91,5%**. Classifier trên các khung validation tham chiếu dùng khi chọn cấu hình đạt **147/200 = 73,5%** đúng cả vị trí và quốc gia. Hai phép đo có đầu vào khác nhau. Khung tham chiếu không thay thế benchmark đầy đủ cho mọi bước xử lý biên hiện tại. Ví dụ trong notebook là ảnh train, không phải accuracy trên ảnh độc lập.

## Cấu trúc dự án

| Thư mục/file | Vai trò |
| --- | --- |
| `hog_hsv_svm/flag_recognition.ipynb` | Notebook chính |
| `hog_hsv_svm/features.py` | Công thức đặc trưng và tạo vùng ứng viên |
| `hog_hsv_svm/localization.py` | Ghép vùng cùng màu và kiểm tra biên |
| `hog_hsv_svm/country_*.py` | Chuẩn hóa ánh sáng/cờ dựng dọc, classifier hai nhánh |
| `models/flag_classifier.joblib` | Model phân loại đã chốt |
| `models/flag_localizer.joblib` | Model định vị đã chốt |
| `training_assets/` | Model nền và bộ chấm chất lượng dùng khi huấn luyện lại |
| `cache/` | Đặc trưng đã tính để tránh xử lý lại |
| `reports/` | Báo cáo train, validation, tham chiếu và hình minh họa |
| `app.py`, `tests/` | Ứng dụng và kiểm thử |

## Chạy lại

Từ thư mục `app`:

```powershell
python -m pip install -r requirements-training.txt
jupyter notebook hog_hsv_svm/flag_recognition.ipynb
python app.py
```

Đặt ZIP tại `../test.v1i.tensorflow.zip`, hoặc cấu hình biến môi trường `FLAG_DATASET`. ZIP phải có `train`, `valid`, `test`, mỗi split có `_annotations.csv` và ảnh tương ứng. Train gồm 1.607 ảnh / 1.612 annotation, validation 200 / 200, test 201 / 202.

**Quy trình hiện tại cần tài nguyên nền, không dựng toàn bộ từ thư mục trống.** Cần `training_assets/baseline_classifier.joblib`, `baseline_localizer.joblib`, `box_quality.joblib`, `cache/baseline/train_X.npy`, `train_country.npy`, các báo cáo tham chiếu và ảnh kiểm tra trong dự án. Cache huấn luyện bổ sung và cache đánh giá được giữ để chạy lại nhanh. Snapshot quy trình nền nằm trong `archive/training_sources.zip`.

Chạy mặc định xuất ứng viên vào `reports/`, không tự thay hai model ứng dụng đã chốt. `--final-test` bật benchmark test đã khóa; tập test từng được dùng ở các lần đánh giá trước và không dùng để chọn lại tham số.

Kiểm thử: `python -m unittest discover -s tests -v`. Đối chiếu hành vi model trước/sau tổ chức lại: `python -m unittest discover -s tests -v`.

## Đưa lên GitHub

`.gitignore` loại dataset, cache, trọng số và file tạm khỏi Git. Người xem có thể đọc kết quả notebook mà không chạy lại. Bản clone mới cần bổ sung riêng model và tài nguyên nền nếu muốn tái chạy. Đẩy bằng Git để áp dụng `.gitignore`.

Các thành phần cũ đã được chuyển vào `archive/previous_project/` để có thể khôi phục, không dùng khi chạy bản cuối và không đưa lên GitHub.

## Bố cục dùng để nộp bài

Notebook chứa trực tiếp mã đặc trưng, train, chọn cấu hình, đánh giá và lưu candidate. Mở bằng Jupyter/VS Code và Run All. Các file Python trong `hog_hsv_svm/` là runtime dùng chung cho server và tương thích model; `app.py`/`demo.py` khởi động web. `tests/` chỉ phục vụ kiểm thử. Các script thao tác notebook/train/evaluate trước đây đã chuyển vào kho lưu cục bộ.
