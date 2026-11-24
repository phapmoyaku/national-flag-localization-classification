# HOG + HSV + SVM

Từ bbox thật cắt mẫu dương, lấy vùng nền làm mẫu âm. Ghép HOG với histogram HSV và huấn luyện SVM. Khi dự đoán, quét cửa sổ đa tỉ lệ, trích cùng đặc trưng rồi chọn khung có điểm lớp cờ cao nhất.

Mã nguồn đặt tại `src/methods/hog_hsv_svm/`. train.py lưu mô hình theo [quy ước checkpoint](../../../checkpoints/README.md). predict.py trả về country và bbox theo pixel ảnh gốc.
