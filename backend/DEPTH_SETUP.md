# Depth Anything V2 Setup

## Vị trí đặt thư mục

Đặt thư mục `Depth_Anything_V2` vào trong thư mục `backend/`:

```
backend/
├── Depth_Anything_V2/     ← Đặt thư mục này ở đây
│   ├── depth_anything_v2/
│   │   ├── dpt.py
│   │   └── ...
│   └── ...
├── models/
├── utils/
└── ...
```

## Cấu trúc thư mục mong đợi

Thư mục `Depth_Anything_V2` nên có cấu trúc như sau:

```
Depth_Anything_V2/
├── depth_anything_v2/
│   ├── __init__.py
│   ├── dpt.py          ← File này chứa class DepthAnythingV2
│   └── ...
├── requirements.txt
└── ...
```

## Kiểm tra

Sau khi đặt thư mục, code sẽ tự động tìm và import từ:
- `backend/Depth_Anything_V2/depth_anything_v2/dpt.py`

Nếu không tìm thấy, hệ thống sẽ sử dụng fallback model đơn giản hơn.

