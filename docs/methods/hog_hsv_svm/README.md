# HOG + HSV + SVM

[Notebook huấn luyện](../../../notebooks/hog_hsv_svm.ipynb) nhận ảnh nguyên cảnh và bbox thật. Khi train, mỗi dòng đầu vào SVM biểu diễn **một vùng ảnh**. Khi dự đoán, phải tìm vùng ứng viên trên ảnh gốc trước khi đưa đặc trưng vào SVM.

## Đọc từng ô code

| Bước trong notebook | Đoạn code và đầu ra | Vì sao cần bước này |
|---|---|---|
| 1 · Đường dẫn | `ROOT` tìm thư mục chứa mã dự án. `DATA`, `CHECKPOINTS`, `RESULTS` chỉ nơi đọc ảnh, lưu mô hình và bảng đo. | Notebook và app đọc cùng định dạng file dù khởi chạy từ thư mục khác nhau. |
| 2 · Kiểm tra dataset | `load_data` tạo danh sách lớp và ba tập ảnh. `Counter` đếm số ảnh mỗi lớp. `draw_box` vẽ khung xanh trên ảnh train. | Kiểm tra thứ tự nhãn, lớp hiếm, bbox lệch hoặc thiếu ảnh trước khi tính đặc trưng. |
| 3 · Thiết lập | `CONFIG` mô tả đặc trưng và cửa sổ. `C_VALUES` là các mức phạt SVM sẽ thử. `SEED` cố định cách chọn nền. | Cùng cấu hình tạo đặc trưng được lưu trong checkpoint để app dùng lại. |
| 4 · Chuẩn bị X, y | `training_features` crop bbox thật thành một mẫu dương, chọn tối đa 5 vùng nền cho mỗi ảnh, rồi gọi `describe`. Hàm trả `X_train` dạng (số vùng, số đặc trưng) và nhãn tương ứng. | Cần học cả vùng có cờ lẫn phần ảnh dễ bị nhầm với cờ. |
| 5 · Fit và chọn C | `select_model` fit một pipeline cho mỗi C, chạy trên ảnh val nguyên cảnh, in chỉ số và lưu pipeline thắng. `write_csv` ghi một dòng cho mỗi C vào `results/hog_hsv_svm/validation.csv`. | Chất lượng cần đo bao gồm cả khả năng tìm khung khi chưa biết vị trí thật. |
| 6 · Kiểm tra checkpoint | `load_predictor` nạp lại file joblib. `predict(image)` trả quốc gia, bbox và điểm. Vẽ hai khung rồi tính IoU. | Kiểm tra con đường suy luận mà web và CLI sẽ sử dụng. |

## Ô 4 biến một vùng ảnh thành vector như thế nào?

1. `training_features` đọc ảnh RGB. Vùng `image.crop(row.box)` nhận nhãn từ 0 đến K−1. Với vùng nền, tính diện tích giao với bbox thật chia cho **diện tích vùng ứng viên**. Chỉ lấy vùng có tỷ lệ ≤ 5% và gán nhãn K. Điều kiện này loại một cửa sổ nhỏ nằm hoàn toàn trong lá cờ dù IoU của nó với cả lá cờ có thể rất thấp.
2. `describe` resize patch về 64 × 48 (rộng × cao). HOG dùng ảnh xám, chia ô 8 × 8 pixel, block 2 × 2 ô, 9 hướng gradient và chuẩn hóa L2-Hys. Có 7 × 5 block, mỗi block 36 số, tổng cộng **1.260 giá trị** mô tả cạnh và hướng.
3. Trên ảnh HSV, chia patch thành 2 × 2 vùng. Mỗi vùng có histogram ba chiều 8 × 4 × 4 = 128 bin và được chia cho tổng số pixel của vùng. Bốn histogram tạo **512 giá trị**. Thứ tự vùng giúp phân biệt màu đỏ ở nửa trên với cùng màu đỏ ở nửa dưới.
4. Ghép hai phần thành **1.772 giá trị/patch**. `StandardScaler.fit` học trung bình và độ lệch chuẩn từng đặc trưng từ train. Pipeline tự dùng lại các giá trị đó cho validation, test và app.

## Ô 5 tìm lá cờ trên một ảnh mới như thế nào?

`windows` thử cả toàn ảnh, sau đó tạo các kích thước ứng viên theo chiều rộng ảnh và tỉ lệ rộng/cao. Mỗi kích thước trượt từ trái qua phải và từ trên xuống dưới, có bổ sung điểm cuối để chạm mép ảnh. `WindowPredictor` xử lý từng nhóm 64 cửa sổ để giới hạn bộ nhớ. Với từng cửa sổ, SVM tính điểm cho K quốc gia và nền. Điểm xếp hạng bằng **điểm quốc gia trừ điểm nền**. Cặp (cửa sổ, quốc gia) có điểm lớn nhất xác định bbox và lớp trên ảnh gốc. Mỗi ảnh trả một kết quả.

| Tham số | Mặc định | Ảnh hưởng |
|---|---|---|
| `patch_size`, `orientations`, `hsv_bins` | (64,48), 9, (8,4,4) | Quyết định độ dài vector và chi tiết hình dạng, màu sắc giữ lại |
| `width_fractions` | 0,20 / 0,35 / 0,50 / 0,70 / 0,90 | Tỷ lệ **chiều rộng** ứng viên trên chiều rộng ảnh. Nếu cờ thường rất nhỏ, thử thêm mức nhỏ trên validation |
| `ratios`, `stride` | 1 / 1,5 / 2 và 0,5 | Tỷ lệ rộng/cao và bước dịch bằng một nửa kích thước cửa sổ trên mỗi trục. Bước nhỏ hơn tăng số vị trí và thời gian chạy |
| `negatives`, `max_flag_fraction`, `SEED` | 5, 0,05, 42 | Số nền tối đa/ảnh, phần diện tích cờ cho phép và seed lấy mẫu. Ảnh cờ kín khung chỉ cung cấp mẫu dương |
| `C_VALUES` | 0,1 và 1 | C lớn phạt lỗi train mạnh hơn. `class_weight="balanced"` điều chỉnh trọng số các lớp theo tần suất vùng train |
| Chọn checkpoint | Tỷ lệ đúng lớp và IoU ≥ 0,5 trên val | Hòa thì xét mean IoU, sau đó accuracy. Lưu tại `checkpoints/hog_hsv_svm.joblib` |

Mã nguồn theo thứ tự thực hiện gồm [features.py](../../../src/methods/hog_hsv_svm/features.py), [train.py](../../../src/methods/hog_hsv_svm/train.py) và [predict.py](../../../src/methods/hog_hsv_svm/predict.py).
