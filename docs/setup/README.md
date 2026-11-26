# Cài môi trường và mở notebook

Dùng Python 3.11 cho môi trường mới. Từ thư mục gốc của repo, chạy trong PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name flag-cs231 --display-name "Python (flag-cs231)"
.\.venv\Scripts\python.exe -m jupyterlab
```

Trong JupyterLab chọn kernel **Python (flag-cs231)** rồi mở một file trong `notebooks/`. Có thể chọn chính interpreter của môi trường trong VS Code. Những lệnh `python` trong README còn lại giả sử môi trường đã kích hoạt. Nếu PowerShell hạn chế kích hoạt, thay `python` bằng `.\.venv\Scripts\python.exe`.

Trên Linux hoặc Colab có bản repo đầy đủ, chạy các lệnh tương đương từ thư mục gốc. Trên Linux, interpreter của môi trường là `.venv/bin/python`. Trên Colab, đặt thư mục làm việc tại repo trước khi chạy ô 1, cài `requirements.txt` trong kernel và chép checkpoint/kết quả ra nơi lưu lâu dài trước khi ngắt phiên.

CNN tự chọn CUDA khi PyTorch nhận GPU, nếu không sẽ chạy CPU. Lần đầu tạo backbone với `pretrained=True` cần tải trọng số ImageNet hoặc đã có sẵn trong cache của Torch. Chạy thử ngoại tuyến với `pretrained=False` và `warmup_epochs=0` sẽ học từ khởi tạo ngẫu nhiên. App có checkpoint đầy đủ thì dựng lại kiến trúc và nạp trực tiếp trên CPU.

Nếu dataset nằm ngoài repo, thư mục đó cần chứa `images/`, `classes.json`, `annotations.csv` và `splits/`. Trước khi mở Jupyter trên PowerShell có thể đặt `$env:FLAG_DATA_DIR = 'D:\datasets\flags'`. Khi đánh giá truyền cùng đường dẫn bằng `python -m src.evaluate --data D:\datasets\flags`. Bảng thông tin dùng cho web nằm ở `data/flag_info.json` của repo.
