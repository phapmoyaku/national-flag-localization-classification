# Mô hình đã huấn luyện

Đường dẫn lưu được đặt trong train.py của từng phương pháp. Quy ước tính từ thư mục gốc:

- `checkpoints/hog_hsv_svm.joblib` lưu SVM, bộ chuẩn hóa nếu có, cấu hình HOG/HSV và nhãn lớp nền.
- `checkpoints/mobilenetv2_best.pth` lưu trọng số MobileNetV2.
- `checkpoints/resnet18_best.pth` lưu trọng số ResNet-18.

Với CNN, lưu kèm thứ tự lớp, kích thước ảnh, cách chuẩn hóa và quy ước bbox. Khi dự đoán, dựng lại kiến trúc trong model.py rồi nạp checkpoint. Khi phát hành mô hình, thêm liên kết tải tại đây.
