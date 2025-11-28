"""
Depth estimation module using Depth Anything V2
"""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from typing import Tuple, Optional
import os
import cv2
import sys
from pathlib import Path

# Add Depth-Anything-V2 to path if it exists
BASE_DIR = Path(__file__).parent.parent
DEPTH_ANYTHING_DIR = BASE_DIR / "Depth-Anything-V2"
if DEPTH_ANYTHING_DIR.exists() and str(DEPTH_ANYTHING_DIR) not in sys.path:
    sys.path.insert(0, str(DEPTH_ANYTHING_DIR))


class DepthModel:
    """Depth Anything V2 model for depth estimation"""
    
    def __init__(self, model_path: str):
        """
        Initialize Depth Anything V2 model
        
        Args:
            model_path: Path to depth model (.pth)
        """
        self.model_path = model_path
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._load_model()
    
    def _load_model(self):
        """Load Depth Anything V2 model"""
        if os.path.exists(self.model_path):
            try:
                # Create model structure (Depth Anything V2 ViT-S)
                self.model = self._create_depth_model()
                
                # Load weights - directly load state_dict like in test code
                depth_weights = torch.load(self.model_path, map_location=self.device)
                self.model.load_state_dict(depth_weights)
                
                self.model = self.model.to(self.device).eval()
                print("✓ Depth Anything V2 model loaded successfully")
            except Exception as e:
                print(f"Warning: Could not load depth model: {e}")
                import traceback
                traceback.print_exc()
                self.model = None
        else:
            print(f"Warning: Model file not found: {self.model_path}")
    
    def _create_depth_model(self):
        """Create Depth Anything V2 model structure"""
        try:
            # Try to import DepthAnythingV2
            # Method 1: Direct import (if installed as package)
            try:
                from depth_anything_v2.dpt import DepthAnythingV2  # type: ignore
            except ImportError:
                # Method 2: Import from local Depth_Anything_V2 directory
                if DEPTH_ANYTHING_DIR.exists():
                    # Check if depth_anything_v2 subdirectory exists
                    depth_module_path = DEPTH_ANYTHING_DIR / "depth_anything_v2"
                    if depth_module_path.exists() and (depth_module_path / "dpt.py").exists():
                        # Import using importlib
                        import importlib.util
                        spec = importlib.util.spec_from_file_location(
                            "dpt",
                            depth_module_path / "dpt.py"
                        )
                        if spec is None or spec.loader is None:
                            raise ImportError("Could not load dpt module")
                        dpt_module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(dpt_module)
                        DepthAnythingV2 = dpt_module.DepthAnythingV2
                    else:
                        raise ImportError(f"depth_anything_v2 module not found in {DEPTH_ANYTHING_DIR}")
                else:
                    raise ImportError(f"Depth_Anything_V2 directory not found at {DEPTH_ANYTHING_DIR}")
            
            model = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
            return model
        except (ImportError, Exception) as e:
            print(f"Warning: depth_anything_v2 not found ({e}), using fallback model")
            # Fallback: simple depth estimation network
            class SimpleDepthNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.encoder = nn.Sequential(
                        nn.Conv2d(3, 64, 3, padding=1),
                        nn.ReLU(),
                        nn.Conv2d(64, 64, 3, padding=1),
                        nn.ReLU(),
                        nn.MaxPool2d(2),
                        nn.Conv2d(64, 128, 3, padding=1),
                        nn.ReLU(),
                        nn.Conv2d(128, 128, 3, padding=1),
                        nn.ReLU(),
                    )
                    self.decoder = nn.Sequential(
                        nn.ConvTranspose2d(128, 64, 2, stride=2),
                        nn.ReLU(),
                        nn.Conv2d(64, 1, 3, padding=1),
                        nn.Sigmoid()
                    )
                
                def forward(self, x):
                    x = self.encoder(x)
                    x = self.decoder(x)
                    return x
            
            return SimpleDepthNet()
    
    def predict(self, image: Image.Image, target_size: Tuple[int, int] = (518, 518)) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Predict normalized depth map - following the test code approach
        
        Args:
            image: PIL Image
            target_size: Target size for model input (height, width)
            
        Returns:
            Tuple of (depth_map, original_size)
            depth_map: Normalized depth map (0-1)
            original_size: (width, height) of original image
        """
        img = image.convert("RGB")
        orig_W, orig_H = img.size
        original_size = (orig_W, orig_H)
        
        if self.model is None:
            # Fallback: create synthetic depth map
            depth = np.ones((orig_H, orig_W), dtype=np.float32) * 0.5
            return depth, original_size
        
        try:
            # Follow test code: Resize + ToTensor (no ImageNet normalization)
            from torchvision import transforms
            tfm = transforms.Compose([
                transforms.Resize(target_size),
                transforms.ToTensor()
            ])
            img_tensor = tfm(img).unsqueeze(0).to(self.device)
            
            # Predict with model
            with torch.no_grad():
                depth_pred = self.model(img_tensor).squeeze().cpu().numpy()
            
            # Normalize depth to 0-1 (like test code)
            depth_norm = (depth_pred - depth_pred.min()) / (depth_pred.max() - depth_pred.min() + 1e-8)
            
            # Resize back to original size
            depth_resized = cv2.resize(depth_norm, (orig_W, orig_H), interpolation=cv2.INTER_CUBIC)
            
            print(f"DEBUG: Depth range: min={depth_resized.min():.4f}, max={depth_resized.max():.4f}, mean={depth_resized.mean():.4f}")
            
            return depth_resized.astype(np.float32), original_size
                
        except Exception as e:
            print(f"Depth prediction error: {e}")
            import traceback
            traceback.print_exc()
            # Fallback depth map
            depth = np.ones((orig_H, orig_W), dtype=np.float32) * 0.5
            return depth, original_size

