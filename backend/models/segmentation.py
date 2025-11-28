"""
Segmentation module using ResUNet
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import load_model
import cv2
from PIL import Image
from typing import Tuple, Optional
import os

# Custom loss functions for ResUNet
def dice_coef(y_true, y_pred, smooth=1.):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.*intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

def tversky_index(y_true, y_pred, alpha=0.7, beta=0.3, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    TP = tf.reduce_sum(y_true_f * y_pred_f)
    FN = tf.reduce_sum(y_true_f * (1 - y_pred_f))
    FP = tf.reduce_sum((1 - y_true_f) * y_pred_f)
    return (TP + smooth) / (TP + alpha * FN + beta * FP + smooth)

def tversky_loss(y_true, y_pred, alpha=0.7, beta=0.3, smooth=1e-6):
    return 1.0 - tversky_index(y_true, y_pred, alpha, beta, smooth)

def focal_tversky_loss(y_true, y_pred, alpha=0.7, beta=0.3, gamma=0.75, smooth=1e-6):
    t_idx = tversky_index(y_true, y_pred, alpha, beta, smooth)
    return tf.pow((1.0 - t_idx), gamma)

def combo_loss(y_true, y_pred):
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    dice_l = 1.0 - dice_coef(y_true, y_pred)
    ftv = focal_tversky_loss(y_true, y_pred)
    return bce + dice_l + ftv


class SegmentationModel:
    """Segmentation model wrapper supporting multiple backends (ResUNet, UNet)."""
    
    def __init__(self, resunet_path: str, unet_path: Optional[str] = None):
        """
        Initialize segmentation models.
        
        Args:
            resunet_path: Path to ResUNet model (.keras)
            unet_path: Optional path to UNet model (.keras)
        """
        self.resunet_path = resunet_path
        self.unet_path = unet_path

        self.resunet_model: Optional[tf.keras.Model] = None
        self.unet_model: Optional[tf.keras.Model] = None

        self.IMG_SIZE = 128
        self._load_models()
    
    def _load_models(self):
        """Load segmentation models (ResUNet + optional UNet)."""
        # ResUNet with custom objects
        if os.path.exists(self.resunet_path):
            try:
                self.resunet_model = load_model(
                    self.resunet_path,
                    custom_objects={
                        'dice_coef': dice_coef,
                        'tversky_loss': tversky_loss,
                        'focal_tversky_loss': focal_tversky_loss,
                        'combo_loss': combo_loss
                    },
                    compile=False
                )
                print("✅ Loaded ResUNet segmentation model")
            except Exception as e:
                print(f"Warning: Could not load ResUNet model: {e}")
                self.resunet_model = None
        else:
            print(f"Warning: ResUNet model file not found: {self.resunet_path}")

        # Plain UNet (no custom loss) - optional
        if self.unet_path and os.path.exists(self.unet_path):
            try:
                self.unet_model = load_model(self.unet_path, compile=False)
                print("✅ Loaded UNet segmentation model")
            except Exception as e:
                print(f"Warning: Could not load UNet model: {e}")
                self.unet_model = None
        elif self.unet_path:
            print(f"Warning: UNet model file not found: {self.unet_path}")
    
    def _get_model(self, model_choice: str) -> Tuple[Optional[tf.keras.Model], str]:
        """Select underlying keras model based on choice and availability."""
        choice = (model_choice or "resunet").lower()

        if choice == "unet" and self.unet_model is not None:
            return self.unet_model, "UNet"
        if choice == "resunet" and self.resunet_model is not None:
            return self.resunet_model, "ResUNet"

        # Fallback: first available
        if self.resunet_model is not None:
            return self.resunet_model, "ResUNet"
        if self.unet_model is not None:
            return self.unet_model, "UNet"

        return None, "none"
    
    def predict(
        self,
        image: Image.Image,
        threshold: float = 0.5,
        model_choice: str = "ResUNet",
    ) -> Tuple[np.ndarray, Tuple[int, int], str]:
        """
        Predict segmentation mask.
        
        Args:
            image: PIL Image
            threshold: Threshold for binarization (default 0.5)
            model_choice: "ResUNet" | "UNet"
            
        Returns:
            Tuple of (mask, original_size, model_used)
            mask: Binary mask array (0-255)
            original_size: (width, height) of original image
            model_used: actual model used ("ResUNet" | "UNet" | "none")
        """
        # Convert PIL to numpy RGB
        img_rgb = np.array(image.convert('RGB'))
        H, W = img_rgb.shape[:2]
        original_size = (W, H)  # (width, height)

        model, model_used = self._get_model(model_choice)

        if model is None:
            # Fallback: create a simple mask (center region)
            mask = np.zeros((H, W), dtype=np.uint8)
            mask[H//4:3*H//4, W//4:3*W//4] = 255
            return mask, original_size, model_used
        
        try:
            # Preprocess: resize to IMG_SIZE and normalize
            inp = cv2.resize(img_rgb, (self.IMG_SIZE, self.IMG_SIZE)).astype(np.float32) / 255.0
            inp = np.expand_dims(inp, 0)  # add batch dimension
            
            # Predict
            pred = model.predict(inp, verbose=0)
            
            # Handle output shape
            if isinstance(pred, list) or len(pred.shape) > 3:
                pred = pred[0, ..., 0]  # chỉ lấy output 1 channel
            else:
                pred = pred[0]  # remove batch dimension
            
            pred = pred.astype(np.float32)
            
            # Resize back to original size
            pred_resized = cv2.resize(pred, (W, H), interpolation=cv2.INTER_LINEAR)
            
            # Binarize mask (threshold 0.5)
            mask_bin = (pred_resized > threshold).astype(np.uint8) * 255
            
            return mask_bin, original_size, model_used
            
        except Exception as e:
            print(f"Segmentation prediction error ({model_used}): {e}")
            # Fallback mask
            mask = np.zeros((H, W), dtype=np.uint8)
            mask[H//4:3*H//4, W//4:3*W//4] = 255
            return mask, original_size, model_used

