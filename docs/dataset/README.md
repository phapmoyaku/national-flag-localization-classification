# Chuẩn bị dữ liệu

Lưu ảnh nguyên cảnh vào `data/images/`. Mỗi ảnh chứa một lá cờ. Trong `data/annotations.csv`, ghi một dòng cho mỗi ảnh. `image_id` là đường dẫn tương đối từ `data/images/`. `country` là khóa quốc gia dùng chung trong `classes.json` và `flag_info.json`.

Ví dụ minh họa: `vn_001.jpg,vietnam,120,60,360,210`. Vẽ khung ôm sát phần vải cờ nhìn thấy. Tọa độ pixel có gốc trên trái, cạnh phải và dưới là biên ngoài. Khi resize ảnh phải biến đổi khung tương ứng.

Trong `classes.json`, lưu danh sách khóa quốc gia theo thứ tự chỉ số lớp. Trong `flag_info.json`, ánh xạ mỗi khóa sang thông tin hiển thị. Ghi từng image_id trên một dòng trong `data/splits/train.txt`, `val.txt` hoặc `test.txt`. Tách theo cảnh gốc trước khi tăng cường dữ liệu. Cả ba phương pháp dùng chung các tập này.
