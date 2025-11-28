"""
FastAPI backend for food volume and calorie estimation
"""
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
from pathlib import Path
from PIL import Image
import uuid

from models.classification import ClassificationModel
from models.segmentation import SegmentationModel
from models.depth import DepthModel
from models.volume import VolumeCalculator
from utils.preprocess import load_image_from_bytes
from utils.postprocess import save_mask, save_depth

# Initialize FastAPI app
app = FastAPI(title="Food Volume & Calorie Estimation API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
BASE_DIR = Path(__file__).parent
WEIGHTS_DIR = BASE_DIR / "weights"
STATIC_DIR = BASE_DIR.parent / "frontend"
OUTPUT_DIR = BASE_DIR / "outputs"

# Create output directory
OUTPUT_DIR.mkdir(exist_ok=True)

# Initialize models
classification_model = None
segmentation_model = None
depth_model = None
volume_calculator = None


def initialize_models():
    """Initialize all models"""
    global classification_model, segmentation_model, depth_model, volume_calculator
    
    # Model paths
    efficientnet_path = WEIGHTS_DIR / "Model_EfficientNet.h5"
    swin_path = WEIGHTS_DIR / "Model_Swin_Transformer.pth"
    resunet_path = WEIGHTS_DIR / "Final_resunet.keras"
    unet_path = WEIGHTS_DIR / "Final_unet.keras"
    depth_path = WEIGHTS_DIR / "depth_anything_v2_vits.pth"
    classes_path = WEIGHTS_DIR / "classes.csv"
    convnext_path = WEIGHTS_DIR / "Model_ConvNeXt.pth"
    
    # Initialize models
    try:
        classification_model = ClassificationModel(
            str(efficientnet_path),
            str(swin_path),
            str(classes_path),
            convnext_path=str(convnext_path),
        )
        print("✓ Classification model loaded")
    except Exception as e:
        print(f"Warning: Classification model initialization failed: {e}")
    
    try:
        segmentation_model = SegmentationModel(str(resunet_path), str(unet_path))
        print("✓ Segmentation models loaded (ResUNet + UNet nếu có)")
    except Exception as e:
        print(f"Warning: Segmentation model initialization failed: {e}")
    
    try:
        depth_model = DepthModel(str(depth_path))
        print("✓ Depth model loaded")
    except Exception as e:
        print(f"Warning: Depth model initialization failed: {e}")
    
    volume_calculator = VolumeCalculator(fx=700.0, fy=700.0, Z_cam=15.0)
    print("✓ Volume calculator initialized")


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    initialize_models()


@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Food Volume & Calorie Estimation API"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    clf_model: str = Form("auto"),
    seg_model: str = Form("resunet"),
):
    """
    Predict food volume and calories from image
    
    Returns:
        JSON response with predictions and image paths
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image
        image_bytes = await file.read()
        image = load_image_from_bytes(image_bytes)
        
        # Generate unique filename
        filename = f"{uuid.uuid4().hex[:8]}"
        
        # Pipeline: Classification → Segmentation → Depth → Volume → Calories
        
        # 1. Classification
        if classification_model is None:
            raise HTTPException(status_code=500, detail="Classification model not loaded")
        
        classification_result = classification_model.predict(image, model_choice=clf_model)
        class_name = classification_result['class_name']
        confidence = classification_result['confidence']
        cal_per_cm3 = classification_result['cal_per_cm3']
        clf_model_used = classification_result.get('model_used', clf_model)
        
        # 2. Segmentation
        if segmentation_model is None:
            raise HTTPException(status_code=500, detail="Segmentation model not loaded")
        
        mask, original_size, seg_model_used = segmentation_model.predict(
            image,
            model_choice=seg_model,
        )
        
        # 3. Depth estimation
        if depth_model is None:
            raise HTTPException(status_code=500, detail="Depth model not loaded")
        
        depth_map, _ = depth_model.predict(image)
        
        # 4. Volume calculation
        volume_result = volume_calculator.calculate_volume(mask, depth_map)
        total_volume = volume_result['total_volume']
        
        # 5. Calories calculation
        total_calories = volume_calculator.calculate_calories(total_volume, cal_per_cm3)
        
        # 6. Save mask and depth images
        mask_path = OUTPUT_DIR / f"mask_{filename}.png"
        depth_path = OUTPUT_DIR / f"depth_{filename}.png"
        
        save_mask(mask, str(mask_path))
        save_depth(depth_map, str(depth_path))
        
        # Prepare response
        response = {
            "class_name": class_name,
            "confidence": confidence,
            "cal_per_cm3": cal_per_cm3,
            "total_volume": total_volume,
            "total_calories": total_calories,
            "debug": {
                "pixel_count": volume_result['pixel_count'],
                "pixel_area_min": volume_result['pixel_area_min'],
                "pixel_area_max": volume_result['pixel_area_max'],
                "pixel_volume_min": volume_result['pixel_volume_min'],
                "pixel_volume_max": volume_result['pixel_volume_max']
            },
            "classification_model": clf_model_used,
            "segmentation_model": seg_model_used,
            "mask_url": f"/outputs/mask_{filename}.png",
            "depth_url": f"/outputs/depth_{filename}.png"
        }
        
        return JSONResponse(content=response)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


# Serve static files (mask and depth images)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

# Serve frontend files
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

