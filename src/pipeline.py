"""
Main Processing Pipeline - Educational/Research Use Only

ETHICAL DISCLAIMER: This code is intended for educational, research, and legitimate 
document protection purposes only. Do not use for illegal activities.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Any
import time

from . import pdf_io, eval_gpt2, text_ops, image_ops, layout_ops, compose
from .utils import Config, set_global_seeds, logger, make_rng, ensure_dir, pt_to_px

log = logger(__name__)


def run_convert(input_path: Path, output_path: Path, config: Config) -> None:
    """Convert/obfuscate PDF with comprehensive processing pipeline."""
    log.info(f"Starting convert: {input_path} -> {output_path}")
    log.info(f"Config: preset={_get_preset_name(config)}, seed={config.seed}, dpi={config.dpi}")
    
    start_time = time.time()
    set_global_seeds(config.seed)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Input PDF not found: {input_path}")
    
    # Ensure output directory exists
    ensure_dir(output_path.parent)
    
    # Create debug directory if needed
    debug_dir = None
    if config.debug_dumps:
        debug_dir = Path(tempfile.mkdtemp(prefix="pdf_obfuscator_debug_"))
        log.info(f"Debug dumps will be saved to: {debug_dir}")
    
    try:
        # Load document
        doc = pdf_io.load_document(str(input_path))
        log.info(f"Loaded document with {doc.page_count} pages")
        
        # Process each page
        processed_pages = []
        rng = make_rng(config.seed)
        
        for page_idx in range(doc.page_count):
            log.info(f"Processing page {page_idx + 1}/{doc.page_count}")
            page_start = time.time()
            
            try:
                processed_page = _process_page(doc, page_idx, config, rng, debug_dir)
                processed_pages.append(processed_page)
                
                page_time = time.time() - page_start
                log.info(f"Page {page_idx + 1} completed in {page_time:.2f}s")
                
            except Exception as e:
                log.error(f"Failed to process page {page_idx + 1}: {e}")
                if config.safe_mode:
                    log.warning(f"Safe mode: creating fallback page {page_idx + 1}")
                    fallback_page = _create_fallback_page(doc, page_idx, config.dpi)
                    processed_pages.append(fallback_page)
                else:
                    raise
        
        # Create output PDF
        log.info("Composing final PDF...")
        compose.pdf_from_page_images(processed_pages, str(output_path))
        
        total_time = time.time() - start_time
        log.info(f"Conversion completed in {total_time:.2f}s: {output_path}")
        
        if debug_dir:
            log.info(f"Debug files saved to: {debug_dir}")
        
    finally:
        doc.close()


def run_eval(before_path: Path, after_path: Path, config: Config) -> Dict:
    """Evaluate semantic change before/after obfuscation."""
    log.info(f"Starting evaluation: {before_path} vs {after_path}")
    set_global_seeds(config.seed)
    
    if not before_path.exists():
        raise FileNotFoundError(f"Before PDF not found: {before_path}")
    if not after_path.exists():
        raise FileNotFoundError(f"After PDF not found: {after_path}")
    
    # Run comprehensive evaluation
    result = eval_gpt2.evaluate(str(before_path), str(after_path), config.qa_questions)
    
    # Add configuration info
    result.update({
        "config": {
            "seed": config.seed,
            "qa_questions": config.qa_questions,
            "dpi": config.dpi,
        },
        "evaluation_complete": True,
    })
    
    log.info("Evaluation completed successfully")
    return result


def _process_page(doc, page_idx: int, config: Config, rng, debug_dir: Path = None) -> Any:
    """Process a single page with full obfuscation pipeline."""
    page = doc[page_idx]
    
    # Extract page structure
    page_struct = pdf_io.extract_page_struct(doc, page_idx)
    
    log.debug(f"Page {page_idx + 1}: {len(page_struct['text_spans'])} text spans, "
              f"{len(page_struct['images'])} images")
    
    # Calculate page dimensions in pixels
    page_rect = page_struct['page_rect']
    page_width_px = pt_to_px(page_rect.width, config.dpi)
    page_height_px = pt_to_px(page_rect.height, config.dpi)
    
    # Create background
    background = None
    if not config.keep_vector_text:
        # Render page background at lower resolution for texture
        background = pdf_io.render_page_to_image(page, dpi=150)
        # Apply light blur for texture
        import PIL.ImageFilter
        background = background.filter(PIL.ImageFilter.GaussianBlur(radius=0.3))
    
    # Process text spans
    text_layers = []
    for span_idx, span in enumerate(page_struct['text_spans']):
        try:
            processed_span = _process_text_span(
                page, span, span_idx, config, rng, debug_dir, page_idx
            )
            if processed_span:
                text_layers.append(processed_span)
        except Exception as e:
            log.warning(f"Failed to process text span {span_idx}: {e}")
    
    # Process images
    image_layers = []
    for img_idx, img_info in enumerate(page_struct['images']):
        try:
            processed_img = _process_image(
                img_info, img_idx, config, rng, debug_dir, page_idx
            )
            if processed_img:
                image_layers.append(processed_img)
        except Exception as e:
            log.warning(f"Failed to process image {img_idx}: {e}")
    
    # Apply layout disturbances
    text_layers = _apply_layout_disturbances(text_layers, config, rng)
    image_layers = _apply_layout_disturbances(image_layers, config, rng)
    
    # Add layout distraction points
    if not config.keep_vector_text:
        distraction_points = layout_ops.generate_layout_distraction_points(
            page_rect.width, page_rect.height, density=0.1, rng=rng
        )
    else:
        distraction_points = []
    
    # Compose final page
    page_image = compose.compose_page(
        base_size_px=(int(page_width_px), int(page_height_px)),
        background_img=background,
        span_layers=text_layers,
        image_layers=image_layers
    )
    
    # Add layout distractions
    if distraction_points:
        page_image = layout_ops.add_invisible_layout_markers(
            page_image, distraction_points, alpha=0.02
        )
    
    # Save debug snapshot
    if debug_dir:
        debug_path = debug_dir / f"page_{page_idx + 1}_final.png"
        page_image.save(debug_path)
        log.debug(f"Saved debug image: {debug_path}")
    
    return page_image


def _process_text_span(page, span: Dict, span_idx: int, config: Config, rng, 
                       debug_dir: Path = None, page_idx: int = 0) -> Dict:
    """Process a single text span."""
    if config.keep_vector_text:
        # Skip text rasterization
        return None
    
    # Render span to image
    span_img = pdf_io.render_span_to_image(page, span, config.dpi)
    
    # Save debug image before processing
    if debug_dir:
        before_path = debug_dir / f"page_{page_idx + 1}_span_{span_idx}_before.png"
        span_img.save(before_path)
    
    # Create obfuscation config for this span
    span_config = _create_text_config_for_span(span, config, rng)
    
    # Apply text obfuscation
    obfuscated_img = text_ops.obfuscate_span_image(span_img, span_config, rng)
    
    # Save debug image after processing
    if debug_dir:
        after_path = debug_dir / f"page_{page_idx + 1}_span_{span_idx}_after.png"
        obfuscated_img.save(after_path)
    
    # Calculate offset
    max_shift = config.max_shift_pt
    offset_x = rng.uniform(-max_shift, max_shift)
    offset_y = rng.uniform(-max_shift, max_shift)
    
    return {
        'image': obfuscated_img,
        'bbox': span['bbox'],
        'offset': (offset_x, offset_y),
        'dpi': config.dpi,
        'span_info': span,
    }


def _process_image(img_info: Dict, img_idx: int, config: Config, rng,
                   debug_dir: Path = None, page_idx: int = 0) -> Dict:
    """Process an embedded image."""
    try:
        # Load image from data
        import io
        from PIL import Image
        img_data = img_info['data']
        img = Image.open(io.BytesIO(img_data))
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Save debug image before processing
        if debug_dir:
            before_path = debug_dir / f"page_{page_idx + 1}_img_{img_idx}_before.png"
            img.save(before_path)
        
        # Create obfuscation config
        img_config = image_ops.ImageObfuscationConfig(seed=config.seed)
        
        # Apply image obfuscation
        obfuscated_img = image_ops.obfuscate_embedded_image(img, img_config, rng)
        
        # Save debug image after processing
        if debug_dir:
            after_path = debug_dir / f"page_{page_idx + 1}_img_{img_idx}_after.png"
            obfuscated_img.save(after_path)
        
        # Calculate offset
        max_shift = config.max_shift_pt * 0.5  # Smaller shifts for images
        offset_x = rng.uniform(-max_shift, max_shift)
        offset_y = rng.uniform(-max_shift, max_shift)
        
        return {
            'image': obfuscated_img,
            'bbox': img_info['bbox'],
            'offset': (offset_x, offset_y),
            'dpi': config.dpi,
            'img_info': img_info,
        }
        
    except Exception as e:
        log.warning(f"Failed to process embedded image {img_idx}: {e}")
        return None


def _create_text_config_for_span(span: Dict, config: Config, rng) -> text_ops.TextObfuscationConfig:
    """Create obfuscation config tailored for specific span."""
    font_size = span.get('size', 12)
    bbox = span.get('bbox', (0, 0, 100, 100))
    text = span.get('text', '')
    
    # Reduce strength for small text, tables, formulas
    strength_factor = layout_ops.calculate_layout_strength_factor(bbox, font_size)
    is_special = layout_ops.is_likely_table_or_formula(bbox, text, font_size)
    
    if is_special:
        strength_factor *= 0.3  # Very conservative for tables/formulas
    
    # Sample parameters from ranges with strength adjustment
    blur_sigma = rng.uniform(*config.blur_sigma_range) * strength_factor
    jpeg_quality = int(rng.uniform(*config.jpeg_quality_range))
    elastic_alpha = rng.uniform(*config.elastic_alpha_range) * strength_factor
    dot_alpha = rng.uniform(*config.dot_alpha_range) * strength_factor
    local_gamma = rng.uniform(*config.local_gamma_range)
    
    return text_ops.TextObfuscationConfig(
        dpi=config.dpi,
        max_shift_pt=config.max_shift_pt * strength_factor,
        elastic_alpha_px=elastic_alpha,
        blur_sigma=blur_sigma,
        jpeg_quality=jpeg_quality,
        dot_overlay_alpha=dot_alpha,
        local_gamma=local_gamma,
        seed=config.seed,
    )


def _apply_layout_disturbances(layers: List[Dict], config: Config, rng) -> List[Dict]:
    """Apply layout disturbances to layers."""
    if not layers:
        return layers
    
    result = []
    for layer in layers:
        bbox = layer.get('bbox')
        if bbox:
            # Apply bbox jitter
            jittered_bbox = layout_ops.jitter_bbox(bbox, config.max_shift_pt * 0.3, rng)
            layer = layer.copy()
            layer['bbox'] = jittered_bbox
        
        result.append(layer)
    
    return result


def _create_fallback_page(doc, page_idx: int, dpi: int):
    """Create fallback page by simple rasterization."""
    page = doc[page_idx]
    return pdf_io.render_page_to_image(page, dpi=dpi)


def _get_preset_name(config: Config) -> str:
    """Determine preset name from config."""
    if config.max_shift_pt <= 0.4:
        return "mild"
    else:
        return "medium"

