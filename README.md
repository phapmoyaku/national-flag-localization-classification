# Nhận diện và Định vị Quốc kỳ ASEAN (CS231)

Đồ án môn học **CS231 — Nhập môn Thị giác Máy tính** (Trường ĐH Công nghệ Thông tin, ĐHQG-HCM).  
Sinh viên thực hiện: **Lương Cao Pháp** (`24521288`), **Ông Trí Nguyên** (`24521201`) — GVHD: **Mai Tiến Dũng**.

## Cấu trúc thư mục

```text
.
├── hog_hsv_svm.ipynb                     # Notebook phương pháp HOG + HSV + SVM
├── resnet18-national-flags-v2 (8).ipynb  # Notebook phương pháp ResNet-18 Multi-Task
├── BAO_CAO_DO_AN.tex                     # Báo cáo đồ án (LaTeX, biên dịch trên Overleaf)
├── CS231_Slide_National_Flags.pptx       # Slide thuyết trình đồ án
├── web_demo/                             # Ứng dụng Web Demo Gradio
│   ├── app.py                            # File khởi động server Web Demo
│   ├── requirements.txt                  # Thư viện cần thiết
│   ├── flag_info.json                    # Thông tin 11 quốc kỳ ASEAN
│   ├── flag_images/                      # Ảnh quốc kỳ chuẩn (.webp)
│   └── models/                           # Trọng số model (giữ cục bộ, bỏ qua trên Git)
├── .gitignore
├── .gitattributes
└── README.md
```

## Tóm tắt hai phương pháp

1. **HOG + HSV + SVM ([notebooks/hog_hsv_svm.ipynb](notebooks/hog_hsv_svm.ipynb)):**
   - **Định vị:** Sliding Window đa tỉ lệ (10 tỉ lệ diện tích x 6 tỉ lệ khung hình) kết hợp vùng màu HSV → SVM cờ/nền thô + ExtraTreesRegressor chấm điểm IoU (NMS top 96) → PCA + SVC xác minh và tinh chỉnh biên.
   - **Phân loại:** Cắt vùng cờ (`128 x 96 px`) → trích HOG đa tỉ lệ (`8x8`, `16x16`) + Histogram HSV 21 vùng → LinearSVC (`C = 0.05`, có nhánh xử lý ánh sáng/cờ dựng dọc).
2. **ResNet-18 Multi-Task ([resnet18-national-flags-v2 (8).ipynb](resnet18-national-flags-v2%20(8).ipynb)):**
   - Backbone `ResNet-18` pretrained ImageNet (`224 x 224 px`) chia hai nhánh song song: phân loại 11 quốc gia (`CrossEntropyLoss`) và hồi quy khung bao (`SmoothL1Loss`, trọng số `5x`).
   - Cấu hình tốt nhất: `AdamW`, `LR_Head = 1e-3`, `LR_Backbone = 1e-4` (3 epoch warmup + 22 epoch fine-tune, đạt tốt nhất ở Epoch 22).

## So sánh kết quả trên tập Test

Bộ dữ liệu gồm 2.014 mẫu thuộc 11 quốc kỳ ASEAN (1.612 Train / 200 Validation / 202 Test):

| Chỉ số (Tập Test) | HOG + HSV + SVM | ResNet-18 Multi-Task |
| --- | :-: | :-: |
| Classification Accuracy | **91,09%** (184/202 crop thật) | **91,09%** (184/202 toàn cảnh) |
| Precision (Macro) | 91,53% | 91,77% |
| Recall (Macro) | 90,72% | 91,41% |
| F1-score (Macro) | 90,76% | **91,21%** |
| Mean IoU (mIoU) | 0,7457 | **0,7757** |
| **Joint Accuracy (IoU >= 0,5)** | 73,63% (148/201 ảnh) | **83,66%** (169/202 mẫu) |

## Chạy Web Demo

```powershell
python -m pip install -r web_demo/requirements.txt
python web_demo/app.py
```

Đặt 3 file trọng số (`flag_classifier.joblib`, `flag_localizer.joblib`, `resnet18_best.pth`) trong `web_demo/models/` rồi mở trình duyệt tại `http://127.0.0.1:7860`.

## Nguồn tham khảo

1. N. Dalal and B. Triggs, *"Histograms of Oriented Gradients for Human Detection,"* IEEE CVPR, 2005.
2. A. R. Smith, *"Color Gamut Transform Pairs,"* ACM SIGGRAPH Computer Graphics, 1978.
3. C. Cortes and V. Vapnik, *"Support-Vector Networks,"* Machine Learning, 1995.
4. P. Geurts, D. Ernst, and L. Wehenkel, *"Extremely Randomized Trees,"* Machine Learning, 2006.
5. K. He, X. Zhang, S. Ren, and J. Sun, *"Deep Residual Learning for Image Recognition,"* IEEE CVPR, 2016.
6. R. Girshick, *"Fast R-CNN,"* IEEE ICCV, 2015.
7. I. Loshchilov and F. Hutter, *"Decoupled Weight Decay Regularization,"* ICLR, 2019.
8. Thư viện & công cụ: OpenCV, Scikit-learn, Scikit-image, PyTorch, Roboflow, Gradio.
9. Bài giảng môn học CS231 — Nhập môn Thị giác Máy tính, Trường ĐH Công nghệ Thông tin, ĐHQG-HCM.
