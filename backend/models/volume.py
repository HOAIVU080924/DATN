"""
Volume calculation module
"""
import numpy as np
from typing import Dict, Tuple
from PIL import Image


class VolumeCalculator:
    """Calculate volume and calories from mask and depth"""
    
    def __init__(self, fx: float = 700.0, fy: float = 700.0, Z_cam: float = 15.0):
        """
        Initialize volume calculator
        
        Args:
            fx: Focal length in x direction (pixels)
            fy: Focal length in y direction (pixels)
            Z_cam: Camera distance constant (cm)
        """
        self.fx = fx
        self.fy = fy
        self.Z_cam = Z_cam
    
    def compute_pixel_area(self, depth_map: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute area of each pixel in mask (cm²)
        
        Args:
            depth_map: Normalized depth map (0-1)
            mask: Binary mask (0-255)
            
        Returns:
            Tuple of (area_pixels, Z_masked)
            area_pixels: Area of each pixel in mask (cm²)
            Z_masked: Real depth values for masked pixels (cm)
        """
        # Convert normalized depth to real depth: Z_real = depth_map * Z_cam
        Z_real = depth_map * self.Z_cam
        
        # Get masked depth values
        mask_binary = (mask > 0).astype(bool)
        Z_masked = Z_real[mask_binary]
        
        if Z_masked.size == 0:
            print("⚠️ Mask trống, không tính được diện tích")
            return np.array([]), np.array([])
        
        # Diện tích từng pixel: area = Z² / (f_x * f_y)
        area_pixels = (Z_masked ** 2) / (self.fx * self.fy)
        
        return area_pixels, Z_masked
    
    def compute_pixel_volume(self, area_pixels: np.ndarray, depth_pixels: np.ndarray) -> np.ndarray:
        """
        Compute volume for each pixel
        
        Args:
            area_pixels: Area of each pixel (cm²)
            depth_pixels: Depth of each pixel (cm)
            
        Returns:
            Volume per pixel (cm³)
        """
        if area_pixels.size == 0 or depth_pixels.size == 0:
            return np.array([])
        
        volume_pixels = area_pixels * depth_pixels
        return volume_pixels
    
    def calculate_volume(self, mask: np.ndarray, depth_map: np.ndarray) -> Dict:
        """
        Calculate total volume from mask and depth map
        
        Args:
            mask: Binary mask (0-255)
            depth_map: Normalized depth map (0-1)
            
        Returns:
            Dict with volume calculations and debug info
        """
        # Compute pixel area and depth
        area_pixels, depth_pixels = self.compute_pixel_area(depth_map, mask)
        
        if area_pixels.size == 0:
            return {
                'total_volume': 0.0,
                'pixel_count': 0,
                'pixel_area_min': 0.0,
                'pixel_area_max': 0.0,
                'pixel_volume_min': 0.0,
                'pixel_volume_max': 0.0
            }
        
        # Compute pixel volume
        volume_pixels = self.compute_pixel_volume(area_pixels, depth_pixels)
        
        # Sum total volume
        total_volume = float(np.sum(volume_pixels))
        
        # Calculate statistics
        pixel_count = int(area_pixels.size)
        pixel_area_min = float(np.min(area_pixels))
        pixel_area_max = float(np.max(area_pixels))
        pixel_volume_min = float(np.min(volume_pixels))
        pixel_volume_max = float(np.max(volume_pixels))
        
        return {
            'total_volume': total_volume,
            'pixel_count': pixel_count,
            'pixel_area_min': pixel_area_min,
            'pixel_area_max': pixel_area_max,
            'pixel_volume_min': pixel_volume_min,
            'pixel_volume_max': pixel_volume_max
        }
    
    def calculate_calories(self, total_volume: float, cal_per_cm3: float) -> float:
        """
        Calculate total calories
        
        Args:
            total_volume: Total volume in cm³
            cal_per_cm3: Calories per cm³
            
        Returns:
            Total calories
        """
        return total_volume * cal_per_cm3

