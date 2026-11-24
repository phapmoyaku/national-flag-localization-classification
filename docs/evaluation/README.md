# Đánh giá

Chọn mô hình bằng tập validation. Chạy mỗi phương pháp trên cùng danh sách `test.txt` với ảnh nguyên cảnh. Ghép kết quả theo image_id với nhãn trong annotations.csv. Báo cáo độ chính xác phân loại, IoU trung bình và tỉ lệ ảnh vừa đúng quốc gia vừa có IoU ≥ 0,5. Ảnh thiếu dự đoán tính là sai và có IoU bằng 0. Lưu bảng vào `results/comparison.csv` và ví dụ đúng/sai trong `results/examples/`.
