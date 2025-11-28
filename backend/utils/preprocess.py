"""
Preprocessing utilities
"""
import numpy as np
from PIL import Image
from typing import Tuple


def load_image(image_path: str) -> Image.Image:
    """
    Load image from file path
    
    Args:
        image_path: Path to image file
        
    Returns:
        PIL Image
    """
    return Image.open(image_path).convert('RGB')


def load_image_from_bytes(image_bytes: bytes) -> Image.Image:
    """
    Load image from bytes
    
    Args:
        image_bytes: Image bytes
        
    Returns:
        PIL Image
    """
    from io import BytesIO
    return Image.open(BytesIO(image_bytes)).convert('RGB')


def resize_image(image: Image.Image, max_size: Tuple[int, int] = (1024, 1024)) -> Image.Image:
    """
    Resize image while maintaining aspect ratio
    
    Args:
        image: PIL Image
        max_size: Maximum (width, height)
        
    Returns:
        Resized PIL Image
    """
    image.thumbnail(max_size, Image.Resampling.LANCZOS)
    return image

