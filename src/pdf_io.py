"""
PDF I/O Operations - Educational/Research Use Only

ETHICAL DISCLAIMER: This code is intended for educational, research, and legitimate 
document protection purposes only. Do not use for illegal activities.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
import tempfile
import io

try:
    import fitz  # PyMuPDF
    import PIL.Image
    import numpy as np
except ImportError as e:
    raise ImportError(f"Required dependency missing: {e}. Please install with: uv pip install -e .")

from .utils import logger

log = logger(__name__)


def load_document(path: str) -> fitz.Document:
    """Load a PDF document using PyMuPDF."""
    try:
        doc = fitz.open(path)
        log.debug(f"Loaded PDF: {path} ({doc.page_count} pages)")
        return doc
    except Exception as e:
        log.error(f"Failed to load PDF {path}: {e}")
        raise


def extract_page_struct(doc: fitz.Document, page_idx: int) -> Dict[str, Any]:
    """Extract structural information from a page."""
    if page_idx >= doc.page_count:
        raise IndexError(f"Page {page_idx} does not exist (document has {doc.page_count} pages)")
    
    page = doc[page_idx]
    
    # Extract text spans with detailed information
    text_dict = page.get_text("dict")
    text_spans = []
    
    for block in text_dict.get("blocks", []):
        if "lines" in block:  # Text block
            for line in block["lines"]:
                for span in line["spans"]:
                    text_spans.append({
                        "bbox": span["bbox"],
                        "text": span["text"],
                        "font": span["font"],
                        "size": span["size"],
                        "flags": span["flags"],
                        "color": span.get("color", 0),
                    })
    
    # Extract images
    images = []
    image_list = page.get_images(full=True)
    for img_index, img in enumerate(image_list):
        try:
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            if pix.n - pix.alpha < 4:  # Skip CMYK images for simplicity
                img_data = pix.tobytes("png")
                img_rect = page.get_image_bbox(img)
                images.append({
                    "index": img_index,
                    "xref": xref,
                    "bbox": img_rect,
                    "data": img_data,
                    "width": pix.width,
                    "height": pix.height,
                })
            pix = None  # Free memory
        except Exception as e:
            log.warning(f"Failed to extract image {img_index}: {e}")
            continue
    
    return {
        "page_number": page_idx,
        "page_rect": page.rect,
        "text_spans": text_spans,
        "images": images,
        "rotation": page.rotation,
    }


def render_span_to_image(page: fitz.Page, span: Dict[str, Any], dpi: int) -> PIL.Image.Image:
    """Render a text span to a PIL Image at specified DPI."""
    bbox = fitz.Rect(span["bbox"])
    
    # Add small padding to avoid edge clipping
    padding = 2
    bbox.x0 -= padding
    bbox.y0 -= padding
    bbox.x1 += padding
    bbox.y1 += padding
    
    # Render the span area
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, clip=bbox, alpha=False)
    
    try:
        img_data = pix.tobytes("png")
        pil_image = PIL.Image.open(io.BytesIO(img_data))
        
        # Convert to RGB if necessary
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        return pil_image
    finally:
        pix = None  # Free memory


def new_document() -> fitz.Document:
    """Create a new empty PDF document."""
    return fitz.open()


def save_document(doc: fitz.Document, path: str) -> None:
    """Save document to file with metadata."""
    try:
        # Add metadata indicating obfuscation
        metadata = doc.metadata.copy() if doc.metadata else {}
        metadata.update({
            "title": metadata.get("title", ""),
            "subject": "AI-obfuscated document (educational/research use)",
            "creator": "PDF Obfuscator (Educational Tool)",
            "producer": "PyMuPDF + PDF Obfuscator",
        })
        doc.set_metadata(metadata)
        
        doc.save(path, garbage=4, deflate=True)
        log.info(f"Saved PDF: {path}")
    except Exception as e:
        log.error(f"Failed to save PDF {path}: {e}")
        raise


def extract_text_all_pages(path: str) -> str:
    """Extract all text from PDF for evaluation."""
    try:
        doc = load_document(path)
        text_parts = []
        
        for page_num in range(doc.page_count):
            page = doc[page_num]
            text = page.get_text()
            if text.strip():
                text_parts.append(text)
        
        doc.close()
        return "\n\n".join(text_parts)
    except Exception as e:
        log.error(f"Failed to extract text from {path}: {e}")
        return ""


def render_page_to_image(page: fitz.Page, dpi: int = 150) -> PIL.Image.Image:
    """Render entire page to PIL Image at specified DPI."""
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    
    try:
        img_data = pix.tobytes("png")
        pil_image = PIL.Image.open(io.BytesIO(img_data))
        
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        return pil_image
    finally:
        pix = None

