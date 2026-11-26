# Trọng số cho app và CLI

| Notebook | File sinh ra trong thư mục này | Nội dung |
|---|---|---|
| HOG + HSV + SVM | `hog_hsv_svm.joblib` | Pipeline StandardScaler + LinearSVC, danh sách quốc gia, cấu hình trích đặc trưng/quét cửa sổ, C đã chọn |
| MobileNetV2 | `mobilenetv2_best.pth` | State dict, tên kiến trúc, thứ tự lớp, cấu hình ảnh và chuẩn hóa, epoch và điểm validation |
| ResNet-18 | `resnet18_best.pth` | Cùng định dạng CNN, dùng đúng kiến trúc ResNet-18 |

Ô 5 của mỗi notebook chọn checkpoint theo tỷ lệ vừa đúng lớp vừa có IoU ≥ 0,5 trên validation. Nếu bằng nhau, xét mean IoU rồi accuracy. File được thay bằng phiên bản ghi hoàn tất. Khi huấn luyện lại, checkpoint tốt nhất của **lần chạy mới** thay cho checkpoint cũ. Muốn giữ một thí nghiệm để đối chiếu, sao lưu checkpoint và validation.csv trước khi chạy lại.

Repo bỏ qua file trọng số trong Git. Khi phát hành, nhóm có thể tải các file đã huấn luyện lên Google Drive rồi chia sẻ liên kết tải cùng phiên bản repo và thư viện. Người chạy demo tải file từ nhóm, giữ đúng tên và đặt trực tiếp tại đây. Chỉ nạp file joblib từ nguồn tin cậy. Hiện repo chưa kèm checkpoint huấn luyện trên ảnh thật.
