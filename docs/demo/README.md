# Dự đoán một ảnh

Giao diện dự kiến sau khi triển khai `predict.py`:

```bash
python predict.py --method mobilenetv2 --image samples/demo.jpg
```

Đặt ảnh cần thử trong `samples/` hoặc truyền đường dẫn riêng. Chọn `hog_hsv_svm`, `mobilenetv2` hoặc `resnet18`. Chương trình cần nạp mô hình tương ứng từ `checkpoints/`, gọi hàm dự đoán của phương pháp và lưu ảnh đã vẽ khung vào `results/predictions/<method>/`. Đổi tọa độ về ảnh gốc trước khi vẽ. Ảnh demo không cần nhãn. `app/demo.py` dùng lại logic dự đoán để hiển thị ảnh và thông tin quốc kỳ.
