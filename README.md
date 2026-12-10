# Định vị và phân loại quốc kỳ | CS231

Đầu vào là ảnh nguyên cảnh có một lá cờ thuộc một trong các quốc gia đã huấn luyện. Đầu ra gồm tên quốc gia và khung bao theo pixel trên ảnh gốc. Ứng dụng tra cứu thông tin biểu tượng theo nhãn dự đoán.

## Bản HOG + HSV + SVM đã hoàn thiện — nhánh End

Bản triển khai nằm trong [`app/`](app/README.md). Bắt đầu với [notebook đã có kết quả và hình](app/hog_hsv_svm/flag_recognition.ipynb), [giải thích code chi tiết](app/GIAI_THICH_CODE_HOG_HSV_SVM.md) và [hướng dẫn báo cáo](app/HUONG_DAN_BAO_CAO_HOG_HSV_SVM.md).

Notebook gồm 25 cell code; phần chuẩn bị dữ liệu có 3 cell. Mã xử lý dùng module Python thông thường, kèm ứng dụng Gradio và bộ kiểm thử. Xem `app/README.md` để biết cách chạy và danh sách model/cache nền cần bổ sung; các tài nguyên nặng không được đưa vào Git.

## Tài liệu bộ khung ban đầu

1. Đọc [hướng dẫn cài đặt](docs/setup/README.md).
2. Chuẩn bị [dữ liệu chung](docs/dataset/README.md).
3. Chọn phương pháp trong [mục lục tài liệu](docs/README.md).
4. Xem [hướng dẫn demo](docs/demo/README.md) và [quy trình đánh giá](docs/evaluation/README.md).

Các thư mục `src/` và tài liệu phía trên giữ bộ khung phương pháp ban đầu. Bản HOG + HSV + SVM hoàn thiện được trình bày và chạy từ thư mục `app/`.
