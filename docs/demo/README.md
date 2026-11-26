# Chạy web demo và CLI

Đặt checkpoint của phương pháp muốn thử vào `checkpoints/`. Chạy từ thư mục gốc:

```powershell
python app_demo.py
```

Mở `http://127.0.0.1:5000`, chọn ảnh, chọn mô hình rồi nhấn **Bắt đầu nhận diện**. Thẻ kết quả hiển thị quốc gia, điểm dự đoán và ảnh vẽ khung màu cam. Tọa độ khung tính theo pixel của ảnh sau khi áp dụng hướng xoay EXIF. Web nhận JPG, PNG và WebP, giới hạn 12 MB cho yêu cầu tải lên và 24 megapixel/ảnh. Khi thiếu trọng số, giao diện cho biết tên file cần có.

Ở cột trái, kéo thả ảnh, chọn một trong bốn ảnh mẫu hoặc mở **Camera trực tiếp**. Camera gửi từng khung hình sau khi lần suy luận trước kết thúc. Chọn **Chụp ảnh** để giữ một khung hình và thử nhiều mô hình trên cùng ảnh. Ở cột phải, chuyển giữa **Phân loại trực tiếp**, **Hiển thị Top 3** và **Tất cả các lớp** để xem các mức chi tiết từ cùng một lần suy luận.

**Mã nguồn giao diện.** Trong `app/frontend/src/`, `App.tsx` quản lý ảnh và mô hình được chọn. Ba component `ImageUploader`, `PredictionStrategy` và `PredictionResult` phụ trách nhập ảnh, cài đặt và trình bày kết quả. `services/predictionService.ts` gửi ảnh và phương pháp tới `POST /api/predict`. Flask trả về JSON gồm điểm từng lớp, ảnh định vị, thông tin từ SQLite và thời gian suy luận từng mô hình.

Flask phục vụ bản React đã biên dịch trong `app/static/ui/`. Để sửa và biên dịch lại TypeScript, chạy từ thư mục gốc:

```powershell
cd app/frontend
npm install
npm run build
```

**Kết quả nhận diện.** App đọc thứ tự lớp từ checkpoint của từng mô hình. Ảnh có khung màu cam, bảng xếp hạng và phần ý nghĩa cùng dùng kết quả của một lần suy luận. Khi chọn so sánh, hai mô hình có thể hiển thị hai quốc kỳ khác nhau cho cùng một ảnh.

**Cách đọc bảng điểm.** MobileNetV2 và ResNet-18 hiển thị phần trăm softmax cho từng quốc gia, xếp từ cao xuống thấp. Với HOG + HSV + SVM, mọi lớp được so sánh tại cùng khung thắng. Điểm bằng điểm quyết định của quốc gia trừ điểm nền. Ví dụ, −0,2 nghĩa là điểm quốc gia thấp hơn điểm nền 0,2 đơn vị. Để so sánh chất lượng giữa các phương pháp, dùng chỉ số trên tập test.

**Cơ sở dữ liệu ý nghĩa quốc kỳ.** Sửa tên tiếng Việt, mô tả và đường dẫn nguồn trong `data/flag_info.json`. Khóa của mỗi bản ghi phải trùng tên lớp trong checkpoint, ví dụ `vietnam`. Khi nhận ảnh, `app/flag_database.py` tự tạo `instance/flags.sqlite3` và đồng bộ bảng `flags` nếu nội dung JSON đã đổi. SQLite có sẵn trong Python. Bạn có thể cập nhật nội dung khi app đang chạy. Nếu lớp chưa có mô tả, giao diện vẫn hiển thị nhãn và điểm của mô hình.

Chọn **So sánh cả ba mô hình** để chạy cả ba phương pháp trên cùng một ảnh tải lên. Mỗi phương pháp có khung và điểm riêng. Nếu mới huấn luyện một phần, web hiển thị kết quả của những checkpoint đã có và tên file còn thiếu.

Dự đoán bằng terminal với cùng một hàm suy luận:

```powershell
python predict.py --method mobilenetv2 --image samples/demo.jpg
python predict.py --method resnet18 --image samples/demo.jpg --output results/predictions/demo_resnet.png
python predict.py --method hog_hsv_svm --image samples/demo.jpg
```

Thay đường dẫn ảnh bằng ảnh của bạn. CLI in JSON chứa `country`, `box`, `score`, `score_type`, `class_scores`, `output` và ghi ảnh vẽ khung. Mặc định file đầu ra là `results/predictions/<method>/<tên ảnh>.png`.
