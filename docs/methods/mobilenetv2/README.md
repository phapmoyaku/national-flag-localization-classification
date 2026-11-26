# MobileNetV2 cho phân loại và định vị một lá cờ

[Notebook MobileNetV2](../../../notebooks/mobilenetv2.ipynb) học từ ảnh nguyên cảnh. MobileNetV2 dùng các khối inverted residual với depthwise convolution. Trong `make_model`, `net.features` giữ phần trích đặc trưng, cho bản đồ 1.280 kênh khi dùng kiến trúc mặc định. Với ảnh 224 × 224, kích thước điển hình là 1.280 × 7 × 7. [Định nghĩa backbone](../../../src/methods/mobilenetv2/model.py)

## Đọc từng ô code

| Bước trong notebook | Đoạn code và đầu ra | Mục đích |
|---|---|---|
| 1 · Đường dẫn | `ROOT` xác định repo, `DATA` trỏ tới dữ liệu, `CHECKPOINTS` và `RESULTS` xác định đầu ra. | Dùng chung đường dẫn mô hình với CLI và app. |
| 2 · Dữ liệu | `load_data(DATA)` kiểm tra danh sách lớp, bbox, file ảnh và ba split. `Counter` in phân bố lớp, `draw_box` vẽ bbox mẫu trên ảnh train. | Phát hiện nhầm lớp hoặc hệ tọa độ trước khi train. |
| 3 · Tham số | `CONFIG` gom các siêu tham số ở bảng dưới. `torch.manual_seed` đặt seed. `device` chọn CUDA hoặc CPU. | Tạo cấu hình thí nghiệm và lưu lại cùng trọng số để suy luận đúng. |
| 4 · DataLoader và backbone | `make_loaders` chỉ tạo loader cho train và val. `make_model` dựng MobileNetV2 với hai đầu ra. `next(iter(loaders["val"]))` lấy một batch kiểm tra shape và bbox. | Với batch B, ảnh có shape (B,3,224,224), nhãn (B,), bbox (B,4). Dữ liệu test dành cho lần đánh giá cuối. |
| 5 · Huấn luyện | `train` gọi vòng lặp chung `fit`. `history` chứa một bản ghi mỗi epoch. `write_csv` lưu `results/mobilenetv2/validation.csv`. | Theo dõi loss, accuracy, IoU và chọn trọng số tại `checkpoints/mobilenetv2_best.pth`. |
| 6 · Suy luận | `load_predictor` dựng lại kiến trúc và nạp trọng số đã chọn. `predict(image)` trả lớp có softmax cao nhất và bbox đổi về pixel. `iou` so với khung thật của ảnh val. | Đọc kết quả bằng đúng hàm của web, đối chiếu khung xanh (thật) và cam (dự đoán). |

## Cấu hình huấn luyện ở ô 3

| Tham số | Mặc định | Vai trò và cách điều chỉnh |
|---|---|---|
| `pretrained` | True | Khởi tạo backbone bằng ImageNet. Hai nhánh tác vụ được khởi tạo mới. |
| `image_size`, `batch_size` | 224, 16 | Resize toàn cảnh về 224 × 224 và gom 16 ảnh/lần cập nhật. Nếu thiếu bộ nhớ GPU, thử batch 8. |
| `epochs`, `warmup_epochs` | 25, 3 | Epoch 1–3 chỉ học hai nhánh. Epoch 4–25 cập nhật cả backbone. |
| `lr_heads`, `lr_backbone` | 0,001 và 0,0001 | AdamW cập nhật các tầng mới nhanh hơn các tầng đã học từ ImageNet. |
| `weight_decay`, `dropout` | 0,0001 và 0,2 | Weight decay tác động lên tham số của optimizer. Dropout áp dụng ở nhánh phân loại khi train. |
| `box_weight` | 5 | Nhân loss bbox trước khi cộng vào loss phân loại. Khi đổi, xem cả IoU và accuracy trên validation. |
| `jitter` | 0,12 | Khi train, độ sáng và độ tương phản được thay đổi nhẹ, mỗi hệ số trong khoảng 0,88–1,12. Tọa độ bbox giữ nguyên. |
| `mean`, `std` | [0,485, 0,456, 0,406] và [0,229, 0,224, 0,225] | Sau khi đưa RGB về [0,1], mỗi kênh được trừ trung bình rồi chia độ lệch chuẩn ImageNet. |
| `seed` | 42 | Cố định khởi tạo ngẫu nhiên của Torch và thứ tự xáo trộn dữ liệu train để dễ lặp lại thí nghiệm. |

## Bên trong một batch của ô 5

1. **Đọc đầu vào.** `FlagDataset.__getitem__` trả tensor ảnh, chỉ số quốc gia, bbox chuẩn hóa và kích thước gốc. Ảnh W × H trở thành hình vuông. Chia tọa độ x cho W, y cho H giúp bbox vẫn đúng sau phép resize này. Val/test và app chỉ resize, chuyển tensor, chuẩn hóa.
2. **Tách hai đầu ra.** `FlagLocalizer.forward` chạy backbone một lần. Nhánh lớp lấy trung bình toàn bản đồ đặc trưng, qua dropout và lớp tuyến tính để cho K logits với K là số quốc gia. Nhánh bbox dùng convolution 1 × 1 giảm còn 64 kênh, pooling về lưới 3 × 3 và hai lớp tuyến tính. Giữ lưới giúp nhánh bbox phân biệt tín hiệu ở các vị trí khác nhau.
3. **Tạo khung hợp lệ.** Qua sigmoid, hai số đầu là offset và hai số sau là kích thước (w, h), mỗi số nằm trong [0,1]. Góc trái trên là `offset * (1 - size)`, góc phải dưới là `top_left + size`. Nhánh trả về đúng thứ tự xmin, ymin, xmax, ymax.
4. **Tính sai số.** `cross_entropy(logits, labels)` đo sai số lớp. `smooth_l1_loss(boxes, targets, beta=0.1)` đo sai số bốn cạnh. Tổng loss mặc định là `loss_lớp + 5 × loss_bbox`. Với mẫu có lớp đúng nhưng khung lệch, nhánh bbox vẫn tạo gradient để mô hình học sửa vị trí.
5. **Cập nhật trọng số.** `zero_grad` xóa gradient của batch trước, `backward` tính gradient, `optimizer.step` cập nhật tham số. Trong ba epoch đầu backbone ở chế độ eval để cố định cả thống kê BatchNorm. Khi fine-tune, backbone trở lại train. Validation luôn dùng eval và tắt gradient.
6. **Chọn mô hình.** Mỗi epoch ghi train loss, val loss, accuracy, mean IoU và tỷ lệ vừa đúng lớp vừa đạt IoU ≥ 0,5. Chọn tỷ lệ kết hợp cao nhất, nếu bằng nhau ưu tiên mean IoU rồi accuracy. Ô 6 nạp **epoch thắng** từ đĩa. Chỉ sau khi chốt cấu hình mới đánh giá tập test.

Các hàm dùng chung ở [cnn.py](../../../src/common/cnn.py) và [cnn_training.py](../../../src/common/cnn_training.py).
