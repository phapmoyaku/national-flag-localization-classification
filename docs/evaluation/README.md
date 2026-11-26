# Đánh giá trên tập test

Sau khi ba notebook hoàn tất và nhóm đã chốt tham số, chạy từ thư mục gốc:

```powershell
python -m src.evaluate
```

Hàm `run` trong [evaluate.py](../../src/evaluate.py) lần lượt nạp ba checkpoint và gọi cùng đường suy luận như app cho mọi ảnh trong `test.txt`. Hàm `evaluate` chỉ truyền **ảnh nguyên cảnh** vào predictor. Nhãn và bbox thật được dùng sau khi predictor trả kết quả. Toàn bộ ảnh trong danh sách đều thuộc mẫu số. Lỗi đọc ảnh hoặc checkpoint cần được sửa để hoàn thành phép đo.

| Cột trong comparison.csv | Cách tính trên N ảnh | Ý nghĩa |
|---|---|---|
| `classification_accuracy` | Số ảnh dự đoán đúng quốc gia / N | Tách riêng khả năng gọi đúng tên |
| `mean_iou` | Tổng IoU của từng ảnh / N, gồm cả ảnh dự đoán sai lớp | Độ khớp vị trí, IoU = diện tích giao / diện tích hợp |
| `correct_class_and_iou_at_least_0_5` | Số ảnh đúng quốc gia **và** IoU ≥ 0,5 / N | Cả hai yêu cầu của hệ thống cùng đạt trên bao nhiêu ảnh |

Ví dụ test có 3 ảnh. Ảnh A đúng lớp với IoU 0,8. Ảnh B đúng lớp với IoU 0,3. Ảnh C sai lớp với IoU 0,7. Khi đó accuracy = 2/3, mean IoU = 0,6 và tỷ lệ kết hợp = 1/3. Đây là ví dụ tính tay.

`results/<method>/test_predictions.csv` ghi image_id, nhãn thật, nhãn dự đoán, hai bbox và IoU để đối chiếu từng trường hợp. Trong `results/examples/<method>/`, script lưu ví dụ đầu tiên của mỗi loại đạt/chưa đạt chỉ số kết hợp, nếu có. Khung xanh là nhãn, khung cam là dự đoán. Dùng các trường hợp đúng lớp nhưng IoU thấp để phân tích lỗi định vị. Dùng các trường hợp IoU cao nhưng sai lớp để phân tích nhầm quốc gia.

Cả ba mô hình giải bài toán một lá cờ trong mỗi ảnh. Các bảng thực nghiệm có ý nghĩa khi các phương pháp dùng cùng lớp, cùng split và cùng quy tắc bounding box.
