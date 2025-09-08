"""
Text Obfuscation Operations - Educational/Research Use Only

ETHICAL DISCLAIMER: This code is intended for educational, research, and legitimate 
document protection purposes only. Do not use for illegal activities.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Tuple
import io
import math

try:
    import numpy as np
    import PIL.Image
    import PIL.ImageFilter
    import PIL.ImageEnhance
    import PIL.ImageDraw
    from PIL import ImageOps
except ImportError as e:
    raise ImportError(f"Required dependency missing: {e}. Please install with: uv pip install -e .")

from .utils import logger, make_rng

log = logger(__name__)


@dataclass(frozen=True)
class TextObfuscationConfig:
    """Configuration for text obfuscation parameters."""
    dpi: int = 360
    max_shift_pt: float = 0.7
    elastic_alpha_px: float = 1.0
    blur_sigma: float = 0.25
    jpeg_quality: int = 87
    dot_overlay_alpha: float = 0.03
    local_gamma: float = 1.0
    seed: int = 42


def obfuscate_span_image(img: PIL.Image.Image, cfg: TextObfuscationConfig, rng: np.random.Generator) -> PIL.Image.Image:
    """Apply micro-distortions to a text span image."""
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Apply transformations in sequence
    result = img.copy()
    
    # 1. Elastic warp (subtle)
    result = _apply_elastic_warp(result, cfg.elastic_alpha_px, rng)
    
    # 2. Tiny geometric distortion
    result = _apply_micro_geometric_transform(result, rng)
    
    # 3. Gaussian blur
    if cfg.blur_sigma > 0:
        result = result.filter(PIL.ImageFilter.GaussianBlur(radius=cfg.blur_sigma))
    
    # 4. JPEG-like compression artifacts
    result = _apply_jpeg_compression(result, cfg.jpeg_quality)
    
    # 5. Dot overlay (blue noise pattern)
    result = _apply_dot_overlay(result, cfg.dot_overlay_alpha, rng)
    
    # 6. Local gamma adjustment
    if abs(cfg.local_gamma - 1.0) > 0.01:
        result = _apply_gamma_correction(result, cfg.local_gamma)
    
    return result


def place_span(canvas: PIL.Image.Image, span_img: PIL.Image.Image, bbox: Tuple[float, float, float, float], 
               delta_xy: Tuple[float, float]) -> None:
    """Place a span image on canvas at specified position with offset."""
    x0, y0, x1, y1 = bbox
    dx, dy = delta_xy
    
    # Calculate target position
    target_x = int(x0 + dx)
    target_y = int(y0 + dy)
    
    # Ensure we don't go out of bounds
    target_x = max(0, min(target_x, canvas.width - span_img.width))
    target_y = max(0, min(target_y, canvas.height - span_img.height))
    
    # Paste the span image
    try:
        canvas.paste(span_img, (target_x, target_y))
    except Exception as e:
        log.warning(f"Failed to place span at ({target_x}, {target_y}): {e}")


def _apply_elastic_warp(img: PIL.Image.Image, alpha: float, rng: np.random.Generator) -> PIL.Image.Image:
    """Apply subtle elastic warping using flow field."""
    if alpha <= 0:
        return img
    
    width, height = img.size
    if width < 10 or height < 10:  # Skip very small images
        return img
    
    # Create low-frequency noise field
    grid_size = min(32, width // 4, height // 4)
    if grid_size < 4:
        return img
    
    # Generate flow field
    flow_x = rng.normal(0, alpha, (grid_size, grid_size))
    flow_y = rng.normal(0, alpha, (grid_size, grid_size))
    
    # Resize flow field to image dimensions
    flow_x_img = PIL.Image.fromarray(flow_x.astype(np.float32), mode='F')
    flow_y_img = PIL.Image.fromarray(flow_y.astype(np.float32), mode='F')
    
    flow_x_resized = flow_x_img.resize((width, height), PIL.Image.BILINEAR)
    flow_y_resized = flow_y_img.resize((width, height), PIL.Image.BILINEAR)
    
    # Convert back to numpy arrays
    flow_x_arr = np.array(flow_x_resized)
    flow_y_arr = np.array(flow_y_resized)
    
    # Create coordinate grids
    y_coords, x_coords = np.mgrid[0:height, 0:width]
    
    # Apply flow
    new_x = np.clip(x_coords + flow_x_arr, 0, width - 1)
    new_y = np.clip(y_coords + flow_y_arr, 0, height - 1)
    
    # Sample from original image
    img_array = np.array(img)
    result_array = np.zeros_like(img_array)
    
    # Simple nearest neighbor sampling
    for i in range(height):
        for j in range(width):
            src_x = int(round(new_x[i, j]))
            src_y = int(round(new_y[i, j]))
            result_array[i, j] = img_array[src_y, src_x]
    
    return PIL.Image.fromarray(result_array)


def _apply_micro_geometric_transform(img: PIL.Image.Image, rng: np.random.Generator) -> PIL.Image.Image:
    """Apply tiny rotation and skew."""
    # Small rotation (±0.1 to ±0.4 degrees)
    angle = rng.uniform(-0.4, 0.4)
    
    if abs(angle) > 0.05:
        # Rotate with high-quality resampling
        img = img.rotate(angle, resample=PIL.Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    
    return img


def _apply_jpeg_compression(img: PIL.Image.Image, quality: int) -> PIL.Image.Image:
    """Apply JPEG compression artifacts."""
    if quality >= 95:
        return img
    
    # Save to bytes buffer and reload
    buffer = io.BytesIO()
    img.save(buffer, format='JPEG', quality=quality, optimize=True)
    buffer.seek(0)
    
    compressed = PIL.Image.open(buffer)
    if compressed.mode != 'RGB':
        compressed = compressed.convert('RGB')
    
    return compressed


def _apply_dot_overlay(img: PIL.Image.Image, alpha: float, rng: np.random.Generator) -> PIL.Image.Image:
    """Apply subtle dot pattern overlay."""
    if alpha <= 0:
        return img
    
    width, height = img.size
    overlay = PIL.Image.new('RGB', (width, height), (255, 255, 255))
    draw = PIL.ImageDraw.Draw(overlay)
    
    # Blue noise-like pattern (simplified)
    dot_radius = rng.uniform(0.3, 0.6)
    num_dots = int(width * height * alpha * 0.001)  # Sparse dots
    
    for _ in range(num_dots):
        x = rng.uniform(0, width)
        y = rng.uniform(0, height)
        
        # Draw small dot
        draw.ellipse(
            [x - dot_radius, y - dot_radius, x + dot_radius, y + dot_radius],
            fill=(rng.integers(200, 256), rng.integers(200, 256), rng.integers(200, 256))
        )
    
    # Blend with original
    alpha_int = int(alpha * 255)
    overlay.putalpha(alpha_int)
    
    result = PIL.Image.alpha_composite(img.convert('RGBA'), overlay.convert('RGBA'))
    return result.convert('RGB')


def _apply_gamma_correction(img: PIL.Image.Image, gamma: float) -> PIL.Image.Image:
    """Apply local gamma correction."""
    if abs(gamma - 1.0) < 0.01:
        return img
    
    # Convert to numpy array for gamma correction
    img_array = np.array(img, dtype=np.float32) / 255.0
    
    # Apply gamma
    corrected = np.power(img_array, gamma)
    
    # Convert back to image
    corrected = np.clip(corrected * 255, 0, 255).astype(np.uint8)
    return PIL.Image.fromarray(corrected)

