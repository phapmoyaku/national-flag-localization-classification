# MobileNetV2

Dùng MobileNetV2 pretrained làm bộ trích đặc trưng. Thêm nhánh phân loại quốc gia và nhánh hồi quy bbox. Huấn luyện hai nhánh, sau đó fine-tune backbone trên ảnh nguyên cảnh.

Mã nguồn đặt tại `src/methods/mobilenetv2/`. train.py lưu mô hình theo [quy ước checkpoint](../../../checkpoints/README.md). predict.py trả về country và bbox theo pixel ảnh gốc.
