# 🚀 Quick Start Guide

## Bước 1: Cài đặt dependencies

```bash
cd backend
pip install -r requirements.txt
```

## Bước 2: Đặt model weights

Đặt các file model vào thư mục `backend/weights/`:
- `best_finetune_model.h5`
- `best_swinS_food.pth`
- `Final_resunet.keras`
- `Food_depth_anything_v2_vits.pth`
- `classes.csv` (đã có sẵn file mẫu)

## Bước 3: Chạy backend

```bash
cd backend
python run.py
```

Hoặc:
```bash
uvicorn main:app --reload
```

Backend sẽ chạy tại: **http://localhost:8000**

## Bước 4: Mở frontend

### Cách 1: Mở trực tiếp (cần web server)
```bash
cd frontend
python -m http.server 8080
```
Truy cập: **http://localhost:8080**

### Cách 2: Sử dụng FastAPI static files
Truy cập: **http://localhost:8000/static/index.html**

## Bước 5: Test API

Upload ảnh qua giao diện web hoặc test bằng curl:

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@your_image.jpg"
```

## ⚠️ Lưu ý

- Nếu model files không tồn tại, hệ thống sẽ sử dụng fallback models (đơn giản hơn)
- Đảm bảo Python version >= 3.8
- Cần GPU để chạy nhanh hơn (không bắt buộc)

