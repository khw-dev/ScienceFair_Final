"""
Layout Disturbance Operations - Educational/Research Use Only

ETHICAL DISCLAIMER: This code is intended for educational, research, and legitimate 
document protection purposes only. Do not use for illegal activities.
"""

from __future__ import annotations

import logging
from typing import Tuple
import math

try:
    import numpy as np
    import PIL.Image
    from PIL import ImageOps
except ImportError as e:
    raise ImportError(f"Required dependency missing: {e}. Please install with: uv pip install -e .")

from .utils import logger, make_rng

log = logger(__name__)


def jitter_bbox(bbox: Tuple[float, float, float, float], max_shift_pt: float, rng: np.random.Generator) -> Tuple[float, float, float, float]:
    """Apply random jitter to bounding box coordinates."""
    x0, y0, x1, y1 = bbox
    
    # Generate random offsets
    dx = rng.uniform(-max_shift_pt, max_shift_pt)
    dy = rng.uniform(-max_shift_pt, max_shift_pt)
    
    # Apply offsets
    new_x0 = x0 + dx
    new_y0 = y0 + dy
    new_x1 = x1 + dx
    new_y1 = y1 + dy
    
    return (new_x0, new_y0, new_x1, new_y1)


def tiny_affine(img: PIL.Image.Image, max_deg: float, rng: np.random.Generator) -> PIL.Image.Image:
    """Apply tiny affine transformation (rotation, skew)."""
    if max_deg <= 0:
        return img
    
    # Random rotation angle
    angle = rng.uniform(-max_deg, max_deg)
    
    if abs(angle) > 0.01:  # Only apply if meaningful
        # Apply rotation
        result = img.rotate(angle, resample=PIL.Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
        return result
    
    return img


def calculate_layout_strength_factor(bbox: Tuple[float, float, float, float], font_size: float) -> float:
    """Calculate strength reduction factor based on element characteristics."""
    x0, y0, x1, y1 = bbox
    width = x1 - x0
    height = y1 - y0
    area = width * height
    
    # Reduce strength for small elements (likely tables, formulas, etc.)
    if font_size < 10 or area < 100:  # Small text or small elements
        return 0.3
    elif font_size < 12 or area < 500:  # Medium-small elements
        return 0.5
    else:
        return 1.0  # Normal strength


def generate_layout_distraction_points(page_width: float, page_height: float, 
                                       density: float, rng: np.random.Generator) -> list[Tuple[float, float]]:
    """Generate sparse distraction points across the page."""
    num_points = int(page_width * page_height * density / 10000)  # Points per 10k square points
    
    points = []
    for _ in range(num_points):
        x = rng.uniform(0, page_width)
        y = rng.uniform(0, page_height)
        points.append((x, y))
    
    return points


def apply_line_spacing_variation(line_bboxes: list[Tuple[float, float, float, float]], 
                                 max_variation_pt: float, rng: np.random.Generator) -> list[Tuple[float, float, float, float]]:
    """Apply subtle variations to line spacing."""
    if not line_bboxes or max_variation_pt <= 0:
        return line_bboxes
    
    result = []
    cumulative_offset = 0.0
    
    for i, bbox in enumerate(line_bboxes):
        x0, y0, x1, y1 = bbox
        
        if i > 0:  # Don't move first line
            # Add small random variation to spacing
            variation = rng.uniform(-max_variation_pt, max_variation_pt)
            cumulative_offset += variation
        
        # Apply cumulative offset
        new_y0 = y0 + cumulative_offset
        new_y1 = y1 + cumulative_offset
        
        result.append((x0, new_y0, x1, new_y1))
    
    return result


def is_likely_table_or_formula(bbox: Tuple[float, float, float, float], text: str, font_size: float) -> bool:
    """Heuristic to detect tables, formulas, or structured content."""
    x0, y0, x1, y1 = bbox
    width = x1 - x0
    height = y1 - y0
    
    # Check for table-like characteristics
    has_numbers = any(c.isdigit() for c in text)
    has_symbols = any(c in "+-*/=()[]{}|" for c in text)
    is_short_wide = width > height * 3
    is_small_font = font_size < 10
    
    # More conservative detection
    if (has_numbers and has_symbols) or is_small_font or is_short_wide:
        return True
    
    # Check for common table/formula indicators
    table_indicators = ["table", "figure", "eq.", "formula", "|", "±", "≤", "≥", "∞"]
    text_lower = text.lower()
    
    return any(indicator in text_lower for indicator in table_indicators)


def add_invisible_layout_markers(canvas: PIL.Image.Image, points: list[Tuple[float, float]], 
                                 alpha: float = 0.02) -> PIL.Image.Image:
    """Add nearly invisible markers to confuse layout parsers."""
    if not points or alpha <= 0:
        return canvas
    
    # Convert to RGBA for alpha blending
    if canvas.mode != 'RGBA':
        canvas = canvas.convert('RGBA')
    
    # Create overlay
    overlay = PIL.Image.new('RGBA', canvas.size, (255, 255, 255, 0))
    
    from PIL import ImageDraw
    draw = ImageDraw.Draw(overlay)
    
    alpha_int = int(alpha * 255)
    
    for x, y in points:
        # Draw tiny, barely visible elements
        if int(x) < canvas.width and int(y) < canvas.height:
            # Tiny dot
            draw.point((int(x), int(y)), fill=(128, 128, 128, alpha_int))
            
            # Occasionally add tiny line
            if len(points) < 20:  # Don't add too many lines
                end_x = min(int(x) + 2, canvas.width - 1)
                draw.line([(int(x), int(y)), (end_x, int(y))], fill=(128, 128, 128, alpha_int))
    
    # Composite with original
    result = PIL.Image.alpha_composite(canvas, overlay)
    
    # Convert back to RGB
    return result.convert('RGB')

