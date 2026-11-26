# Định vị và phân loại quốc kỳ | CS231

Cho một ảnh nguyên cảnh có **một lá cờ thuộc các lớp đã học**, hệ thống trả về khóa quốc gia, điểm dự đoán và khung bao trên ảnh gốc. Web demo cho phép chọn một trong ba mô hình và hiển thị ý nghĩa lá cờ nếu có trong bảng tra cứu.

## Chạy đồ án từ đầu

1. Từ thư mục chứa README này, tạo môi trường Python và mở JupyterLab theo [hướng dẫn cài đặt](docs/setup/README.md).
2. Điền ảnh, danh sách lớp, nhãn bbox và ba tập train/val/test theo [định dạng dataset](docs/dataset/README.md). Các file trong bản khung là mẫu rỗng.
3. Chạy **Run All Cells** trong từng notebook ở bảng dưới. Có thể chạy ba phương pháp theo thứ tự bất kỳ. Ô 2 hiển thị ảnh có bbox thật để kiểm tra, ô cuối nạp lại checkpoint tốt nhất và vẽ dự đoán trên một ảnh validation.
4. Sau khi chốt tham số bằng validation và có đủ ba checkpoint, chạy `python -m src.evaluate`. Mở `results/comparison.csv` để so sánh mô hình và CSV dự đoán từng ảnh để phân tích lỗi. [Cách đọc chỉ số](docs/evaluation/README.md)
5. Chạy `python app_demo.py`, mở `http://127.0.0.1:5000`, tải ảnh rồi chọn một mô hình hoặc **So sánh cả ba mô hình**. Nếu đã được cung cấp checkpoint, có thể bắt đầu ở bước này sau khi cài thư viện. [Cách chạy app và CLI](docs/demo/README.md)

## Notebook, tham số khởi đầu và tài liệu từng ô

| Phương pháp | Cách học vị trí | Tham số chính | Thực hành |
|---|---|---|---|
| HOG + HSV + SVM | Cắt vùng dương từ bbox, học thêm lớp nền, quét cửa sổ trên ảnh mới | Patch 64 × 48, tối đa 5 mẫu nền/ảnh, thử C bằng 0,1 và 1 | [Notebook](notebooks/hog_hsv_svm.ipynb) · [Giải thích từng ô](docs/methods/hog_hsv_svm/README.md) |
| MobileNetV2 | Backbone MobileNetV2 và hai nhánh dự đoán lớp, bbox | 224 × 224, batch 16, 25 epoch, 3 epoch đầu đóng băng backbone | [Notebook](notebooks/mobilenetv2.ipynb) · [Giải thích từng ô](docs/methods/mobilenetv2/README.md) |
| ResNet-18 | Backbone ResNet-18 và cùng thiết kế hai nhánh | Cùng cấu hình với MobileNetV2 để so sánh trên cùng điều kiện | [Notebook](notebooks/resnet18.ipynb) · [Giải thích từng ô](docs/methods/resnet18/README.md) |

## Bounding box tham gia huấn luyện ở đâu?

Ví dụ ảnh rộng 640, cao 480 có bbox thật `(160, 120, 480, 360)`. SVM dùng đúng hình chữ nhật này để cắt một mẫu cờ. Khi suy luận, SVM thử nhiều vị trí và kích thước để tìm vùng có đặc trưng giống cờ. Hai CNN nhận **toàn bộ ảnh**, đồng thời học nhãn lớp và bốn tọa độ chuẩn hóa `(0.25, 0.25, 0.75, 0.75)`. Khi người dùng tải ảnh mới, cả ba phương pháp tự suy ra khung.

## Đầu ra của một lần chạy

| File | Nội dung |
|---|---|
| `checkpoints/*.joblib`, `checkpoints/*.pth` | Mô hình được chọn bằng validation, thứ tự lớp và cấu hình suy luận. [Quy ước lưu và tải](checkpoints/README.md) |
| `results/<method>/validation.csv` | Một dòng cho mỗi giá trị C hoặc mỗi epoch |
| `results/<method>/test_predictions.csv` | Tên ảnh, lớp thật/dự đoán, bbox thật/dự đoán và IoU |
| `results/comparison.csv` | Accuracy, mean IoU và tỷ lệ vừa đúng lớp vừa có IoU ≥ 0,5 trên cùng tập test |
| `results/examples/<method>/` | Ảnh ví dụ đúng/sai có khung thật màu xanh và dự đoán màu cam, nếu tập test có trường hợp tương ứng |

Điểm thực nghiệm được tạo khi chạy trên dataset của nhóm. Danh sách quốc gia do `data/classes.json` quyết định. Phạm vi đánh giá là một cờ/ảnh. Với ảnh không có cờ, nhiều cờ hoặc cờ ngoài danh sách, mô hình vẫn cố chọn một lớp đã học và một khung.
