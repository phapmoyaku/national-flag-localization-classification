# ResNet-18

Dùng ResNet-18 pretrained làm bộ trích đặc trưng. Huấn luyện nhánh phân loại quốc gia và nhánh hồi quy bbox. Dùng cùng quy ước bbox, tập test và chỉ số đánh giá như MobileNetV2.

Mã nguồn đặt tại `src/methods/resnet18/`. train.py lưu mô hình theo [quy ước checkpoint](../../../checkpoints/README.md). predict.py trả về country và bbox theo pixel ảnh gốc.
