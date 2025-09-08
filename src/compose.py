"""
PDF Composition from Processed Elements - Educational/Research Use Only

ETHICAL DISCLAIMER: This code is intended for educational, research, and legitimate 
document protection purposes only. Do not use for illegal activities.
"""

from __future__ import annotations

import logging
from typing import List, Tuple, Any, Optional
import io
import tempfile

try:
    import fitz  # PyMuPDF
    import PIL.Image
    import PIL.ImageFilter
    import numpy as np
    import reportlab
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.utils import ImageReader
except ImportError as e:
    raise ImportError(f"Required dependency missing: {e}. Please install with: uv pip install -e .")

from .utils import logger, px_to_pt, pt_to_px

log = logger(__name__)


def compose_page(base_size_px: Tuple[int, int], background_img: Optional[PIL.Image.Image],
                 span_layers: List[dict], image_layers: List[dict]) -> PIL.Image.Image:
    """Compose a page from background and layers."""
    width, height = base_size_px
    
    # Create base canvas
    if background_img is not None:
        canvas = background_img.copy()
        if canvas.size != (width, height):
            canvas = canvas.resize((width, height), PIL.Image.LANCZOS)
    else:
        canvas = PIL.Image.new('RGB', (width, height), (255, 255, 255))
    
    # Ensure RGB mode
    if canvas.mode != 'RGB':
        canvas = canvas.convert('RGB')
    
    log.debug(f"Composing page: {width}x{height}, {len(span_layers)} spans, {len(image_layers)} images")
    
    # Layer images first (they go under text)
    for img_layer in image_layers:
        try:
            _composite_image_layer(canvas, img_layer)
        except Exception as e:
            log.warning(f"Failed to composite image layer: {e}")
    
    # Layer text spans on top
    for span_layer in span_layers:
        try:
            _composite_span_layer(canvas, span_layer)
        except Exception as e:
            log.warning(f"Failed to composite span layer: {e}")
    
    return canvas


def pdf_from_page_images(page_images: List[PIL.Image.Image], dst_path: str) -> None:
    """Create PDF from list of page images."""
    if not page_images:
        raise ValueError("No page images provided")
    
    log.info(f"Creating PDF with {len(page_images)} pages: {dst_path}")
    
    try:
        # Use PyMuPDF for better quality
        _create_pdf_with_pymupdf(page_images, dst_path)
    except Exception as e:
        log.warning(f"PyMuPDF PDF creation failed: {e}, trying ReportLab")
        _create_pdf_with_reportlab(page_images, dst_path)


def _composite_span_layer(canvas: PIL.Image.Image, span_layer: dict) -> None:
    """Composite a text span layer onto canvas."""
    span_img = span_layer.get('image')
    bbox = span_layer.get('bbox')  # (x0, y0, x1, y1) in points
    offset = span_layer.get('offset', (0, 0))  # (dx, dy) in points
    dpi = span_layer.get('dpi', 360)
    
    if span_img is None or bbox is None:
        return
    
    # Convert coordinates to pixels
    x0_px = pt_to_px(bbox[0], dpi)
    y0_px = pt_to_px(bbox[1], dpi)
    dx_px = pt_to_px(offset[0], dpi)
    dy_px = pt_to_px(offset[1], dpi)
    
    # Calculate target position
    target_x = int(x0_px + dx_px)
    target_y = int(y0_px + dy_px)
    
    # Ensure bounds
    if (target_x >= 0 and target_y >= 0 and 
        target_x + span_img.width <= canvas.width and 
        target_y + span_img.height <= canvas.height):
        
        # Paste with alpha blending if needed
        if span_img.mode == 'RGBA':
            canvas.paste(span_img, (target_x, target_y), span_img)
        else:
            canvas.paste(span_img, (target_x, target_y))


def _composite_image_layer(canvas: PIL.Image.Image, img_layer: dict) -> None:
    """Composite an image layer onto canvas."""
    img = img_layer.get('image')
    bbox = img_layer.get('bbox')  # (x0, y0, x1, y1) in points
    offset = img_layer.get('offset', (0, 0))  # (dx, dy) in points
    dpi = img_layer.get('dpi', 360)
    
    if img is None or bbox is None:
        return
    
    # Convert coordinates to pixels
    x0_px = pt_to_px(bbox[0], dpi)
    y0_px = pt_to_px(bbox[1], dpi)
    w_px = pt_to_px(bbox[2] - bbox[0], dpi)
    h_px = pt_to_px(bbox[3] - bbox[1], dpi)
    dx_px = pt_to_px(offset[0], dpi)
    dy_px = pt_to_px(offset[1], dpi)
    
    # Resize image to target size
    target_size = (max(1, int(w_px)), max(1, int(h_px)))
    if img.size != target_size:
        img = img.resize(target_size, PIL.Image.LANCZOS)
    
    # Calculate target position
    target_x = int(x0_px + dx_px)
    target_y = int(y0_px + dy_px)
    
    # Ensure bounds
    if (target_x >= 0 and target_y >= 0 and 
        target_x + img.width <= canvas.width and 
        target_y + img.height <= canvas.height):
        
        if img.mode == 'RGBA':
            canvas.paste(img, (target_x, target_y), img)
        else:
            canvas.paste(img, (target_x, target_y))


def _create_pdf_with_pymupdf(page_images: List[PIL.Image.Image], dst_path: str) -> None:
    """Create PDF using PyMuPDF (preferred method)."""
    doc = fitz.open()
    
    for i, img in enumerate(page_images):
        log.debug(f"Adding page {i+1}/{len(page_images)}")
        
        # Convert PIL image to bytes
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG', optimize=True)
        img_bytes.seek(0)
        
        # Create page with image dimensions
        img_width, img_height = img.size
        page_width = img_width * 72 / 300  # Assume 300 DPI for conversion
        page_height = img_height * 72 / 300
        
        page_rect = fitz.Rect(0, 0, page_width, page_height)
        page = doc.new_page(width=page_width, height=page_height)
        
        # Insert image
        page.insert_image(page_rect, stream=img_bytes.getvalue())
    
    # Add metadata
    metadata = {
        "title": "AI-Obfuscated Document",
        "subject": "Educational/Research AI Obfuscation",
        "creator": "PDF Obfuscator (Educational Tool)",
        "producer": "PyMuPDF + PDF Obfuscator",
    }
    doc.set_metadata(metadata)
    
    # Save
    doc.save(dst_path, garbage=4, deflate=True)
    doc.close()


def _create_pdf_with_reportlab(page_images: List[PIL.Image.Image], dst_path: str) -> None:
    """Create PDF using ReportLab (fallback method)."""
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    
    # Use letter size as default
    c = canvas.Canvas(dst_path, pagesize=letter)
    
    for i, img in enumerate(page_images):
        log.debug(f"Adding page {i+1}/{len(page_images)} (ReportLab)")
        
        if i > 0:
            c.showPage()  # Start new page
        
        # Calculate page size based on image
        img_width, img_height = img.size
        page_width = img_width * 72 / 300  # Convert to points (assume 300 DPI)
        page_height = img_height * 72 / 300
        
        # Set page size
        c.setPageSize((page_width, page_height))
        
        # Convert PIL image to ImageReader
        img_buffer = io.BytesIO()
        img.save(img_buffer, format='PNG')
        img_buffer.seek(0)
        img_reader = ImageReader(img_buffer)
        
        # Draw image to fill page
        c.drawImage(img_reader, 0, 0, width=page_width, height=page_height)
    
    c.save()


def create_background_texture(page_rect: Tuple[float, float, float, float], 
                              dpi: int = 150) -> PIL.Image.Image:
    """Create a subtle background texture for page composition."""
    x0, y0, x1, y1 = page_rect
    width_px = pt_to_px(x1 - x0, dpi)
    height_px = pt_to_px(y1 - y0, dpi)
    
    # Create white background with very subtle texture
    background = PIL.Image.new('RGB', (int(width_px), int(height_px)), (255, 255, 255))
    
    # Add minimal texture (very light noise)
    bg_array = np.array(background, dtype=np.float32)
    noise = np.random.normal(0, 1, bg_array.shape)
    bg_array += noise
    bg_array = np.clip(bg_array, 0, 255)
    
    textured = PIL.Image.fromarray(bg_array.astype(np.uint8))
    
    # Apply very light blur for integration
    textured = textured.filter(PIL.ImageFilter.GaussianBlur(radius=0.3))
    
    return textured

