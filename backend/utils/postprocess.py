"""
Postprocessing utilities
"""
import numpy as np
from PIL import Image
from typing import Tuple


def save_mask(mask: np.ndarray, output_path: str):
    """
    Save mask as PNG image
    
    Args:
        mask: Mask array (0-255)
        output_path: Output file path
    """
    mask_img = Image.fromarray(mask.astype(np.uint8), mode='L')
    mask_img.save(output_path, 'PNG')


def save_depth(depth: np.ndarray, output_path: str):
    """
    Save depth map as PNG image (grayscale - white/black)
    
    Args:
        depth: Depth map (normalized 0-1)
        output_path: Output file path
    """
    # Ensure depth is in 0-1 range
    depth_clean = depth.copy()
    if depth_clean.max() > 1.0 or depth_clean.min() < 0.0:
        depth_min = depth_clean.min()
        depth_max = depth_clean.max()
        if depth_max > depth_min:
            depth_clean = (depth_clean - depth_min) / (depth_max - depth_min + 1e-8)
        else:
            depth_clean = np.ones_like(depth_clean) * 0.5
    
    # Invert depth for better visualization (closer = brighter/white, farther = darker/black)
    depth_inverted = 1.0 - depth_clean
    
    # Convert to uint8 (0-255) for grayscale
    depth_uint8 = (depth_inverted * 255).astype(np.uint8)
    
    # Save as grayscale image
    depth_img = Image.fromarray(depth_uint8, mode='L')
    depth_img.save(output_path, 'PNG')


def create_colored_depth(depth: np.ndarray) -> np.ndarray:
    """
    Create colored depth map for visualization
    
    Args:
        depth: Depth map (in meters)
        
    Returns:
        Colored depth map (RGB)
    """
    import cv2
    
    # Normalize depth
    depth_normalized = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    depth_uint8 = (depth_normalized * 255).astype(np.uint8)
    
    # Apply colormap
    depth_colored = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_JET)
    
    return depth_colored

