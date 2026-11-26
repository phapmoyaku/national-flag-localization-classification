# Chuẩn bị dataset dùng chung

Mỗi ảnh chứa một quốc kỳ mục tiêu. Giữ ảnh **nguyên cảnh**, lưu trong `data/images/`. Các ảnh có thể khác kích thước. Chuẩn hóa hướng ảnh theo EXIF trước khi gán nhãn và lưu ảnh cùng chiều pixel với công cụ gán nhãn. Pipeline đọc chiều pixel đã lưu trong file.

| File | Quy ước |
|---|---|
| `classes.json` | Mảng khóa quốc gia duy nhất. Ví dụ `["vietnam", "thailand"]` sẽ ánh xạ lần lượt thành lớp 0 và 1. Dùng ít nhất 2 lớp. |
| `annotations.csv` | Mỗi ảnh đúng một dòng. `image_id` là đường dẫn tương đối từ `images/`, ví dụ `vietnam/vn_001.jpg`. |
| `splits/train.txt`, `val.txt`, `test.txt` | Mỗi dòng ghi đúng một `image_id` như trong CSV. Mỗi ảnh thuộc đúng một tập, mỗi tập có ít nhất một ảnh, mỗi quốc gia có mặt trong train. |
| `flag_info.json` | Bảng tra cứu tùy chọn theo khóa quốc gia. App hiển thị khóa dự đoán nếu chưa có mô tả. |

Ví dụ một dòng nhãn cho ảnh rộng 640, cao 480:

```csv
image_id,country,xmin,ymin,xmax,ymax
vietnam/vn_001.jpg,vietnam,120,60,360,210
```

Tọa độ là **số nguyên pixel** với gốc ở trên trái, `xmin < xmax ≤ chiều rộng` và `ymin < ymax ≤ chiều cao`. Hai cạnh cuối là biên ngoài. Khung trên có kích thước 240 × 150. Với ảnh cờ kín khung 640 × 480, bbox là `0,0,640,480`. Với cờ bay, vẽ hình chữ nhật ôm phần vải nhìn thấy. Nếu nhãn ban đầu ở định dạng YOLO `(cx, cy, w, h)` chuẩn hóa, đổi về pixel bằng `(cx ± w/2) × W` và `(cy ± h/2) × H`, lấy sàn trái/trên, trần phải/dưới và chặn theo biên ảnh trước khi ghi CSV.

Web đã có thông tin và nguồn tham khảo cho 11 khóa: `brunei`, `cambodia`, `indonesia`, `laos`, `malaysia`, `myanmar`, `philippines`, `singapore`, `thailand`, `timor_leste`, `vietnam`. Chọn các khóa tương ứng với dataset trong `classes.json`. Nếu dùng cách viết khác, hãy đổi khóa trong `flag_info.json` cho trùng với nhãn. Các lớp khác vẫn có thể huấn luyện và hiển thị tên lớp.

Ví dụ bản ghi khi nhóm bổ sung một quốc gia vào bảng tra cứu:

```json
{"vietnam": {"name_vi": "Việt Nam", "meaning": "Mô tả màu sắc và biểu tượng do nhóm biên soạn."}}
```

Chia tập theo **cảnh hoặc nguồn gốc** trước khi sinh biến thể. Các khung liên tiếp từ cùng video, ảnh gốc và các bản chỉnh sáng của nó phải cùng tập. Có thể bắt đầu với tỷ lệ 70/15/15 theo nhóm cảnh, kiểm tra phân bố mỗi nước và kích thước cờ ở cả ba tập. Chỉ tăng cường ảnh train. HOG cần cả ảnh còn khoảng nền để lấy mẫu âm. CNN cần ví dụ cờ ở nhiều vị trí để học hồi quy bbox.

Ô 2 của mỗi notebook kiểm tra nhãn có trong danh sách lớp, ảnh có tồn tại, bbox có nằm trong ảnh và các split có trùng hoặc bỏ sót ảnh. Sau đó ô này in số ảnh theo lớp và hiển thị một ảnh train để người dùng kiểm tra trực quan.
