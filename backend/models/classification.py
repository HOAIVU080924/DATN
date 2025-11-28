"""
Classification module using EfficientNet and Swin Transformer
"""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
import torchvision.models as tv_models
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from typing import Dict, Tuple, Optional
import os
import pandas as pd


class ClassificationModel:
    """Classification model combining EfficientNet, Swin Transformer, and ConvNeXt.

    Hỗ trợ chọn model phân loại:
    - "efficientnet": chỉ dùng EfficientNet
    - "swin": chỉ dùng Swin Transformer
    - "convnext": chỉ dùng ConvNeXt
    - "auto": dùng tất cả và chọn model có confidence cao nhất
    """
    
    def __init__(
        self,
        efficientnet_path: str,
        swin_path: str,
        classes_path: str,
        convnext_path: Optional[str] = None,
    ):
        """
        Initialize classification models
        
        Args:
            efficientnet_path: Path to EfficientNet model (.h5)
            swin_path: Path to Swin Transformer model (.pth)
            classes_path: Path to classes.csv
            convnext_path: Path to ConvNeXt checkpoint (.pth)
        """
        self.efficientnet_path = efficientnet_path
        self.swin_path = swin_path
        self.classes_path = classes_path
        self.convnext_path = convnext_path
        self.efficientnet_model = None
        self.swin_model = None
        self.convnext_model = None
        self.classes_df = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self._load_classes()
        self._load_models()
    
    def _load_classes(self):
        """Load class names from CSV"""
        if os.path.exists(self.classes_path):
            try:
                self.classes_df = pd.read_csv(self.classes_path)
                # Ensure required columns exist
                if 'class_name' not in self.classes_df.columns:
                    raise ValueError("CSV must have 'class_name' column")
                if 'calories_per_cm3' not in self.classes_df.columns:
                    raise ValueError("CSV must have 'calories_per_cm3' column")
            except Exception as e:
                print(f"Warning: Could not load classes CSV: {e}")
                self.classes_df = None
        else:
            print(f"Warning: Classes file not found: {self.classes_path}")
            self.classes_df = None
    
    def _load_models(self):
        """Load both EfficientNet and Swin Transformer models"""
        # Load EfficientNet (TensorFlow/Keras)
        if os.path.exists(self.efficientnet_path):
            try:
                self.efficientnet_model = load_model(self.efficientnet_path)
                print("✅ Loaded EfficientNet model")
            except Exception as e:
                print(f"Warning: Could not load EfficientNet: {e}")
                self.efficientnet_model = None
        
        # Load Swin Transformer (PyTorch)
        if os.path.exists(self.swin_path):
            try:
                import timm
                num_classes = len(self.classes_df) if self.classes_df is not None else 30
                self.swin_model = timm.create_model(
                    'swin_small_patch4_window7_224', 
                    pretrained=False, 
                    num_classes=num_classes
                )
                checkpoint = torch.load(self.swin_path, map_location=self.device)
                self.swin_model.load_state_dict(checkpoint)
                self.swin_model = self.swin_model.to(self.device).eval()
                print("✅ Loaded Swin Transformer model")
            except Exception as e:
                print(f"Warning: Could not load Swin Transformer: {e}")
                self.swin_model = None
        else :
            print(f"Warning: Swin model file not found: {self.swin_path}")
            self.swin_model = None
        
        # Load ConvNeXt (PyTorch)
        if self.convnext_path and os.path.exists(self.convnext_path):
            try:
                num_classes = len(self.classes_df) if self.classes_df is not None else 30
                self.convnext_model = tv_models.convnext_tiny(weights=None)
                self.convnext_model.classifier[2] = torch.nn.Linear(
                    self.convnext_model.classifier[2].in_features,
                    num_classes,
                )
                checkpoint = torch.load(self.convnext_path, map_location=self.device)
                if isinstance(checkpoint, dict):
                    if 'state_dict' in checkpoint:
                        checkpoint = checkpoint['state_dict']
                    elif 'model_state_dict' in checkpoint:
                        checkpoint = checkpoint['model_state_dict']
                    checkpoint = {k.replace("module.", "", 1): v for k, v in checkpoint.items()}
                self.convnext_model.load_state_dict(checkpoint)
                self.convnext_model = self.convnext_model.to(self.device).eval()
                print("✅ Loaded ConvNeXt model")
            except Exception as e:
                print(f"Warning: Could not load ConvNeXt: {e}")
                self.convnext_model = None
        elif self.convnext_path:
            print(f"Warning: ConvNeXt model file not found: {self.convnext_path}")
            self.convnext_model = None
    
    def classify_efficientnet(self, image: Image.Image) -> Tuple[str, float, float]:
        """
        Predict EfficientNet (name, confidence, cal/cm³)
        
        Returns:
            Tuple of (class_name, confidence_percent, cal_per_cm3)
        """
        img = image.convert("RGB").resize((224, 224))
        img_arr = np.array(img, dtype=np.float32)
        img_batch = np.expand_dims(img_arr, 0)
        
        pred = self.efficientnet_model.predict(img_batch, verbose=0)[0]
        pred_class = np.argmax(pred)
        confidence = float(pred[pred_class] * 100)
        
        if self.classes_df is not None:
            class_name = self.classes_df.iloc[pred_class]["class_name"]
            cal_per_cm3 = float(self.classes_df.iloc[pred_class]["calories_per_cm3"])
        else:
            class_name = f"class_{pred_class}"
            cal_per_cm3 = 2.0
        
        return class_name, confidence, cal_per_cm3
    
    def classify_swin(self, image: Image.Image) -> Tuple[str, float, float]:
        """
        Predict Swin Transformer (name, confidence, cal/cm³)
        
        Returns:
            Tuple of (class_name, confidence_percent, cal_per_cm3)
        """
        img = image.convert("RGB").resize((224, 224))
        img_arr = np.array(img) / 255.0
        img_tensor = torch.tensor(img_arr).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        
        with torch.no_grad():
            pred = self.swin_model(img_tensor)
            pred_class = torch.argmax(pred, dim=1).item()
            confidence = F.softmax(pred, dim=1)[0][pred_class].item() * 100
        
        if self.classes_df is not None:
            class_name = self.classes_df.iloc[pred_class]["class_name"]
            cal_per_cm3 = float(self.classes_df.iloc[pred_class]["calories_per_cm3"])
        else:
            class_name = f"class_{pred_class}"
            cal_per_cm3 = 2.0
        
        return class_name, confidence, cal_per_cm3

    def classify_convnext(self, image: Image.Image) -> Tuple[str, float, float]:
        """
        Predict ConvNeXt (name, confidence, cal/cm³)
        
        Returns:
            Tuple of (class_name, confidence_percent, cal_per_cm3)
        """
        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        img_tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)

        with torch.no_grad():
            pred = self.convnext_model(img_tensor)
            pred_class = torch.argmax(pred, dim=1).item()
            confidence = F.softmax(pred, dim=1)[0][pred_class].item() * 100

        if self.classes_df is not None:
            class_name = self.classes_df.iloc[pred_class]["class_name"]
            cal_per_cm3 = float(self.classes_df.iloc[pred_class]["calories_per_cm3"])
        else:
            class_name = f"class_{pred_class}"
            cal_per_cm3 = 2.0

        return class_name, confidence, cal_per_cm3
    
    def predict(self, image: Image.Image, model_choice: str = "auto") -> Dict:
        """
        Predict class using selected model.

        Args:
            image: PIL Image
            model_choice: "auto" | "efficientnet" | "swin" | "convnext"

        Returns:
            Dict with 'class_name', 'confidence', 'cal_per_cm3', 'model_used'
        """
        model_choice = (model_choice or "auto").lower()

        eff_name, eff_conf, eff_cal = None, 0.0, 0.0
        swin_name, swin_conf, swin_cal = None, 0.0, 0.0
        convnext_name, convnext_conf, convnext_cal = None, 0.0, 0.0

        # EfficientNet prediction
        if self.efficientnet_model is not None and model_choice in ("auto", "efficientnet"):
            try:
                eff_name, eff_conf, eff_cal = self.classify_efficientnet(image)
            except Exception as e:
                print(f"EfficientNet prediction error: {e}")

        # Swin Transformer prediction
        if self.swin_model is not None and model_choice in ("auto", "swin"):
            try:
                swin_name, swin_conf, swin_cal = self.classify_swin(image)
            except Exception as e:
                print(f"Swin Transformer prediction error: {e}")

        # ConvNeXt prediction
        if self.convnext_model is not None and model_choice in ("auto", "convnext"):
            try:
                convnext_name, convnext_conf, convnext_cal = self.classify_convnext(image)
            except Exception as e:
                print(f"ConvNeXt prediction error: {e}")

        predictions = []
        if eff_name is not None:
            predictions.append(("Efficientnet", eff_name, eff_conf, eff_cal))
        if swin_name is not None:
            predictions.append(("Swin Transformer", swin_name, swin_conf, swin_cal))
        if convnext_name is not None:
            predictions.append(("ConvNeXt", convnext_name, convnext_conf, convnext_cal))

        # Decide which result to use
        chosen_model = "auto"
        if model_choice == "Efficientnet" and eff_name is not None:
            chosen_name, chosen_conf, chosen_cal = eff_name, eff_conf, eff_cal
            chosen_model = "Efficientnet"
        elif model_choice == "Swin Transformer" and swin_name is not None:
            chosen_name, chosen_conf, chosen_cal = swin_name, swin_conf, swin_cal
            chosen_model = "Swin Transformer"
        elif model_choice == "ConvNeXt" and convnext_name is not None:
            chosen_name, chosen_conf, chosen_cal = convnext_name, convnext_conf, convnext_cal
            chosen_model = "ConvNeXt"
        else:
            available = predictions
            if available:
                chosen_model, chosen_name, chosen_conf, chosen_cal = max(
                    available, key=lambda item: item[2]
                )
            else:
                chosen_name, chosen_conf, chosen_cal = "unknown", 0.0, 2.0
                chosen_model = "none"

        return {
            'class_name': chosen_name,
            'confidence': chosen_conf / 100.0,  # Convert to 0-1 range
            'cal_per_cm3': chosen_cal,
            'model_used': chosen_model
        }

