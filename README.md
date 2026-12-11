# Định vị và phân loại quốc kỳ | CS231

Đầu vào là ảnh nguyên cảnh có một lá cờ thuộc một trong các quốc gia đã huấn luyện. Đầu ra gồm tên quốc gia và khung bao theo pixel trên ảnh gốc. Ứng dụng tra cứu thông tin biểu tượng theo nhãn dự đoán.

## Bắt đầu

1. Đọc [hướng dẫn cài đặt](docs/setup/README.md).
2. Chuẩn bị [dữ liệu chung](docs/dataset/README.md).
3. Chọn phương pháp trong [mục lục tài liệu](docs/README.md).
4. Xem [hướng dẫn demo](docs/demo/README.md) và [quy trình đánh giá](docs/evaluation/README.md).

Đây là bộ khung phát triển. Các module Python đánh dấu vị trí triển khai. Dữ liệu, mô hình đã huấn luyện và kết quả thực nghiệm sẽ được bổ sung trong quá trình thực hiện.

## HOG + HSV + SVM

- [Notebook](app/hog_hsv_svm/flag_recognition.ipynb)
- [Setup and project overview](app/README.md)
- [Code explanation](app/GIAI_THICH_CODE_HOG_HSV_SVM.md)
- [Presentation guide](app/HUONG_DAN_BAO_CAO_HOG_HSV_SVM.md)

The current HOG + HSV + SVM implementation is in `app/`. The notebook includes saved outputs and figures. Model weights, datasets and feature caches must be supplied separately to run it again.
