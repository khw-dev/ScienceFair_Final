"""
Image Obfuscation Operations - Educational/Research Use Only

ETHICAL DISCLAIMER: This code is intended for educational, research, and legitimate 
document protection purposes only. Do not use for illegal activities.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple
import math

try:
    import numpy as np
    import PIL.Image
    import PIL.ImageFilter
    import PIL.ImageEnhance
    from PIL import ImageOps
except ImportError as e:
    raise ImportError(f"Required dependency missing: {e}. Please install with: uv pip install -e .")

from .utils import logger, make_rng

log = logger(__name__)


@dataclass(frozen=True)
class ImageObfuscationConfig:
    """Configuration for image obfuscation parameters."""
    hsv_saturation_range: Tuple[float, float] = (0.97, 1.03)
    hsv_brightness_range: Tuple[float, float] = (0.97, 1.03)
    noise_sigma: float = 0.015  # 1.5% noise
    scramble_tile_size: int = 4
    scramble_max_shift: int = 1
    optical_distortion_strength: float = 0.001  # Very subtle
    seed: int = 42


def obfuscate_embedded_image(img: PIL.Image.Image, cfg: ImageObfuscationConfig, rng: np.random.Generator) -> PIL.Image.Image:
    """Apply subtle obfuscation to embedded images."""
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    result = img.copy()
    
    # 1. HSV color modulation
    result = _apply_hsv_modulation(result, cfg, rng)
    
    # 2. Add subtle noise
    result = _apply_noise(result, cfg.noise_sigma, rng)
    
    # 3. Micro-scramble (tile-based displacement)
    result = _apply_micro_scramble(result, cfg.scramble_tile_size, cfg.scramble_max_shift, rng)
    
    # 4. Subtle optical distortion
    if cfg.optical_distortion_strength > 0:
        result = _apply_optical_distortion(result, cfg.optical_distortion_strength, rng)
    
    return result


def _apply_hsv_modulation(img: PIL.Image.Image, cfg: ImageObfuscationConfig, rng: np.random.Generator) -> PIL.Image.Image:
    """Apply subtle HSV color adjustments."""
    # Convert to HSV
    hsv_img = img.convert('HSV')
    hsv_array = np.array(hsv_img, dtype=np.float32)
    
    # Modify saturation
    sat_factor = rng.uniform(*cfg.hsv_saturation_range)
    hsv_array[:, :, 1] = np.clip(hsv_array[:, :, 1] * sat_factor, 0, 255)
    
    # Modify brightness (value)
    bright_factor = rng.uniform(*cfg.hsv_brightness_range)
    hsv_array[:, :, 2] = np.clip(hsv_array[:, :, 2] * bright_factor, 0, 255)
    
    # Convert back to RGB
    hsv_modified = PIL.Image.fromarray(hsv_array.astype(np.uint8), mode='HSV')
    return hsv_modified.convert('RGB')


def _apply_noise(img: PIL.Image.Image, sigma: float, rng: np.random.Generator) -> PIL.Image.Image:
    """Add subtle Gaussian noise."""
    if sigma <= 0:
        return img
    
    img_array = np.array(img, dtype=np.float32)
    
    # Generate noise
    noise = rng.normal(0, sigma * 255, img_array.shape)
    
    # Add noise and clip
    noisy = img_array + noise
    noisy = np.clip(noisy, 0, 255)
    
    return PIL.Image.fromarray(noisy.astype(np.uint8))


def _apply_micro_scramble(img: PIL.Image.Image, tile_size: int, max_shift: int, rng: np.random.Generator) -> PIL.Image.Image:
    """Apply micro-scrambling with small tile displacements."""
    if max_shift <= 0 or tile_size <= 0:
        return img
    
    width, height = img.size
    img_array = np.array(img)
    result_array = img_array.copy()
    
    # Process in tiles
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            # Define tile boundaries
            x1 = min(x + tile_size, width)
            y1 = min(y + tile_size, height)
            
            # Random displacement
            dx = rng.integers(-max_shift, max_shift + 1)
            dy = rng.integers(-max_shift, max_shift + 1)
            
            # Source and destination coordinates
            src_x0, src_y0 = x, y
            src_x1, src_y1 = x1, y1
            dst_x0 = max(0, min(x + dx, width - (x1 - x)))
            dst_y0 = max(0, min(y + dy, height - (y1 - y)))
            dst_x1 = dst_x0 + (src_x1 - src_x0)
            dst_y1 = dst_y0 + (src_y1 - src_y0)
            
            # Copy tile with displacement
            if (dst_x1 <= width and dst_y1 <= height and 
                dst_x0 >= 0 and dst_y0 >= 0):
                tile = img_array[src_y0:src_y1, src_x0:src_x1]
                result_array[dst_y0:dst_y1, dst_x0:dst_x1] = tile
    
    result = PIL.Image.fromarray(result_array)
    
    # Apply slight blur to seams
    result = result.filter(PIL.ImageFilter.GaussianBlur(radius=0.5))
    
    return result


def _apply_optical_distortion(img: PIL.Image.Image, strength: float, rng: np.random.Generator) -> PIL.Image.Image:
    """Apply very subtle barrel/pincushion distortion."""
    if strength <= 0:
        return img
    
    width, height = img.size
    if width < 20 or height < 20:  # Skip very small images
        return img
    
    # Random distortion type and strength
    distortion_type = rng.choice(['barrel', 'pincushion'])
    k = strength * rng.uniform(0.5, 1.5)
    if distortion_type == 'pincushion':
        k = -k
    
    img_array = np.array(img)
    result_array = np.zeros_like(img_array)
    
    # Center coordinates
    cx, cy = width / 2, height / 2
    
    # Apply distortion
    for y in range(height):
        for x in range(width):
            # Normalize coordinates
            nx = (x - cx) / width
            ny = (y - cy) / height
            
            # Calculate radius
            r = math.sqrt(nx * nx + ny * ny)
            
            # Apply distortion
            r_distorted = r * (1 + k * r * r)
            
            if r > 0:
                scale = r_distorted / r
                src_x = int(cx + nx * width * scale)
                src_y = int(cy + ny * height * scale)
                
                # Check bounds
                if 0 <= src_x < width and 0 <= src_y < height:
                    result_array[y, x] = img_array[src_y, src_x]
                else:
                    result_array[y, x] = img_array[y, x]  # Keep original
            else:
                result_array[y, x] = img_array[y, x]
    
    return PIL.Image.fromarray(result_array)

