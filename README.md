# Food Volume & Calorie Estimation

Ứng dụng web demo để ước tính thể tích và calo của món ăn từ ảnh sử dụng Deep Learning.

Dataset: https://www.kaggle.com/datasets/mleodut/food-dataset
Báo cáo: https://drive.google.com/drive/folders/10JJyjnp4vOG2d6N1kJyEN7nTrFJqg1DM?usp=sharing

## 🏗️ Cấu trúc Project

```
App/
├── backend/
│   ├── main.py                 # FastAPI application
│   ├── models/
│   │   ├── __init__.py
│   │   ├── classification.py  # EfficientNet + Swin Transformer
│   │   ├── segmentation.py    # ResUNet
│   │   ├── depth.py           # Depth Anything V2
│   │   └── volume.py          # Volume & calorie calculation
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── preprocess.py       # Image preprocessing
│   │   └── postprocess.py      # Image postprocessing
│   ├── weights/                # Model weights (cần đặt các file model vào đây)
│   │   ├── best_finetune_model.h5
│   │   ├── best_swinS_food.pth
│   │   ├── Final_resunet.keras
│   │   ├── Food_depth_anything_v2_vits.pth
│   │   └── classes.csv
│   ├── outputs/                # Generated mask and depth images
│   └── requirements.txt
└── frontend/
    ├── index.html
    ├── script.js
    └── style.css
```

## 🚀 Cài đặt

### 1. Cài đặt Python dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Đặt model weights vào thư mục `backend/weights/`

Bạn cần đặt các file model sau vào thư mục `backend/weights/`:

- `best_finetune_model.h5` - EfficientNet model
- `best_swinS_food.pth` - Swin Transformer model
- `Final_resunet.keras` - ResUNet segmentation model
- `Food_depth_anything_v2_vits.pth` - Depth Anything V2 model
- `classes.csv` - Danh sách các class (mỗi dòng một tên class)

### 3. Chạy backend

```bash
cd backend
uvicorn main:app --reload
```

Backend sẽ chạy tại: `http://localhost:8000`

### 4. Mở frontend

Mở file `frontend/index.html` trong trình duyệt, hoặc sử dụng một web server đơn giản:

```bash
# Python
cd frontend
python -m http.server 8080

# Hoặc Node.js
npx http-server frontend -p 8080
```

Sau đó truy cập: `http://localhost:8080`

## 📡 API Endpoints

### POST /predict

Upload ảnh để dự đoán thể tích và calo.

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body: `file` (image file)

**Response:**
```json
{
  "class_name": "food_item_1",
  "confidence": 0.95,
  "cal_per_cm3": 2.5,
  "total_volume": 150.5,
  "total_calories": 376.25,
  "debug": {
    "pixel_count": 5000,
    "pixel_area_min": 0.01,
    "pixel_area_max": 0.05,
    "pixel_volume_min": 0.001,
    "pixel_volume_max": 0.1
  },
  "mask_url": "/outputs/mask_abc123.png",
  "depth_url": "/outputs/depth_abc123.png"
}
```

## 🔄 Pipeline xử lý

1. **Classification**: Sử dụng EfficientNet + Swin Transformer để phân loại món ăn
2. **Segmentation**: Sử dụng ResUNet để tạo mask
3. **Depth Estimation**: Sử dụng Depth Anything V2 để ước tính độ sâu
4. **Volume Calculation**: Tính thể tích từ mask và depth map
5. **Calorie Calculation**: Tính calo từ thể tích và calo/cm³

## 📝 Công thức tính toán

- **Pixel Area**: `area = Z² / (fx · fy)`
- **Pixel Volume**: `volume = area × depth`
- **Total Volume**: Tổng các pixel volume trong mask
- **Total Calories**: `calories = total_volume × cal_per_cm3`

## 🛠️ Công nghệ sử dụng

- **Backend**: FastAPI, TensorFlow, PyTorch
- **Frontend**: HTML, CSS, JavaScript (vanilla)
- **Models**: EfficientNet, Swin Transformer, ResUNet, Depth Anything V2

## 📄 License

MIT

